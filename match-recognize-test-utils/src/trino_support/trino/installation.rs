// Licensed under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

//! Prepares the extracted Trino installation used by local runs.

use anyhow::Context;
use log::info;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use super::EXTRACT_TIMEOUT;
use super::artifact_cache::{ArtifactCache, extract_tarball, remove_empty_plugin_dirs};
use crate::trino_support::TrinoResult;

/// The single extracted Trino installation reused by local managed runs.
#[derive(Clone)]
pub(super) struct TrinoInstallation {
    directory: PathBuf,
}

impl TrinoInstallation {
    pub(super) fn for_workspace(root: &Path) -> Self {
        Self {
            directory: root.join("target/trino-helper/trino"),
        }
    }

    pub(super) fn directory(&self) -> &Path {
        &self.directory
    }

    pub(super) fn launcher(&self) -> PathBuf {
        self.directory.join("bin/launcher")
    }

    pub(super) async fn lock_startup(&self) -> TrinoResult<Arc<fs::File>> {
        // Keep this file beside the installation, which prepare can replace.
        // Leave it in place so all contenders lock the same file.
        let path = self.directory.with_file_name(".trino-start.lock");
        let parent = path
            .parent()
            .expect("startup lock has a workspace directory");
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
        let file = fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .with_context(|| {
                format!("Failed to open Trino startup lock {}", path.display())
            })?;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(Arc::new(file)),
                Err(fs::TryLockError::WouldBlock) => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                Err(fs::TryLockError::Error(error)) => {
                    return Err(error).with_context(|| {
                        format!("Failed to acquire Trino startup lock {}", path.display())
                    });
                }
            }
        }
    }

    pub(super) async fn prepare(
        &self,
        artifacts: &ArtifactCache,
        startup_lock: &Arc<fs::File>,
    ) -> TrinoResult<()> {
        let version = artifacts.version();
        let version_marker = self.directory.join(".trino-version");
        let cached_version = fs::read_to_string(&version_marker).ok();
        let needs_extraction =
            !self.launcher().exists() || cached_version.as_deref() != Some(version);

        if needs_extraction {
            info!(
                "[trino] extraction needed (cached={cached_version:?}, current={version})"
            );
            let tarball = artifacts.server_tarball().await?;
            if self.directory.exists() {
                info!("Clearing previous Trino instance at {:?}", self.directory);
                fs::remove_dir_all(&self.directory)
                    .with_context(|| format!("Failed to clear {:?}", self.directory))?;
            }
            extract_tarball(&tarball, &self.directory, EXTRACT_TIMEOUT, startup_lock)
                .await
                .with_context(|| format!("Failed to extract {}", tarball.display()))?;
            fs::write(&version_marker, version).with_context(|| {
                format!("Failed to write version marker {version_marker:?}")
            })?;
        } else {
            info!(
                "[trino] skipping extraction, using cached installation (version {version})"
            );
        }

        for relative in [
            "etc/catalog",
            "var/data",
            "var/log",
            "var/run",
            "var/data/var/log",
            "plugin",
        ] {
            fs::create_dir_all(self.directory.join(relative))?;
        }
        remove_empty_plugin_dirs(&self.directory.join("plugin"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn current_installation_does_not_need_the_core_archive() -> TrinoResult<()> {
        let workspace = tempfile::tempdir()?;
        let artifacts = ArtifactCache::for_workspace(workspace.path());
        let installation = TrinoInstallation::for_workspace(workspace.path());
        let startup_lock = installation.lock_startup().await?;
        let launcher = installation.launcher();
        fs::create_dir_all(installation.directory().join("bin"))?;
        fs::write(&launcher, b"existing launcher")?;
        fs::write(
            installation.directory().join(".trino-version"),
            artifacts.version(),
        )?;

        // A misplaced file at the cache directory makes archive lookup fail
        // locally. Reusing the current installation never needs that directory.
        let cache = artifacts.directory();
        fs::create_dir_all(cache.parent().expect("workspace artifact parent"))?;
        fs::write(cache, b"unavailable cache")?;

        installation.prepare(&artifacts, &startup_lock).await?;
        assert_eq!(fs::read(launcher)?, b"existing launcher");
        assert!(installation.directory().join("etc/catalog").is_dir());
        Ok(())
    }
}
