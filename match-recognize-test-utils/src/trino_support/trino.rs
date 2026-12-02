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

//! Trino process launcher used by tests and benchmarks.
//!
//! This module handles tarball and connector downloads, extraction,
//! configuration, startup, and shutdown without invoking an external helper
//! script.
//!
//! Startup path is platform-aware:
//! - Linux/macOS: Trino's native `bin/launcher`
//! - Android/Termux: direct `java` startup (`io.trino.server.TrinoServer`)
//!   with the same required JVM module and native-access flags as the launcher

use anyhow::{Context, anyhow};
use glob::glob;
use log::{info, warn};
use sha2::{Digest, Sha256};
use std::env;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Seek};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tar::Archive;
use tokio::process::Command;
use tokio::time::{Instant, sleep, timeout};
use uuid::Uuid;
use zip::ZipArchive;

use crate::trino_support::TrinoResult;

mod artifact_cache;
mod configuration;
mod endpoint;
mod installation;
mod process;

pub use endpoint::{TrinoEndpoint, TrinoEndpointInput};
pub use process::force_stop_trino;

use artifact_cache::ArtifactCache;
use configuration::{TrinoConfiguration, spawn_direct_java, start_launcher};
use installation::TrinoInstallation;
use process::{LocalJvm, is_trino_responding, start_trino_auto_port};

const TRINO_VERSION_FILE: &str = include_str!("../../trino-version");

fn trino_version() -> &'static str {
    TRINO_VERSION_FILE.trim()
}
const RELEASE_BASE: &str = "https://github.com/trinodb/trino/releases/download";
const READY_TIMEOUT: Duration = Duration::from_secs(180);
const LAUNCH_TIMEOUT: Duration = Duration::from_secs(120);
const EXTRACT_TIMEOUT: Duration = Duration::from_secs(180);
const IO_TIMEOUT_SECS: u64 = 60;
const REQUIRED_JAVA_MAJOR_VERSION: u32 = 25;
const REQUIRED_CONNECTORS: &[&str] = &["memory", "tpch", "tpcds"];
const DIRECT_JAVA_LAUNCHER_JVM_ARGS: &[&str] = &[
    "--add-modules=jdk.incubator.vector",
    "--enable-native-access=ALL-UNNAMED",
    "--sun-misc-unsafe-memory-access=allow",
];

// Port range for random port selection (ephemeral/dynamic port range)
const PORT_RANGE_START: u16 = 49152;
const PORT_RANGE_END: u16 = 65535;
const PORT_FILE_NAME: &str = ".trino-port";

/// Detect hosts where Trino's native launcher wrapper is not executable.
fn should_use_direct_java_launch() -> bool {
    cfg!(target_os = "android") || env::var_os("TERMUX_VERSION").is_some()
}

fn sha256_hex(digest: Sha256) -> String {
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(hex, "{byte:02x}").expect("writing to a String succeeds");
    }
    hex
}

/// Connection details plus any local Trino process started for one command.
///
/// Dropping this value does not stop Trino. Consume it with
/// [`ManagedTrino::shutdown`] to stop a process this acquisition started, or
/// [`ManagedTrino::keep_running`] to make the decision explicit. Timed-out query
/// commands instead use [`ManagedTrino::retire_after_timeout`].
pub struct ManagedTrino {
    endpoint: TrinoEndpoint,
    // Unlike normal shutdown ownership, timeout retirement includes local reuse.
    local_jvm: Option<LocalJvm>,
}

impl ManagedTrino {
    /// Validate an external server or start or reuse the local installation.
    ///
    /// External endpoints never carry process ownership. A local acquisition
    /// owns a process only when this call launched it; reusing an existing
    /// local server is non-owning.
    pub async fn acquire(input: TrinoEndpointInput) -> TrinoResult<Self> {
        match input {
            TrinoEndpointInput::External(endpoint) => {
                if !is_trino_responding(endpoint.as_str()).await {
                    return Err(anyhow!(
                        "External Trino endpoint '{endpoint}' is not responding"
                    ));
                }
                Ok(Self {
                    endpoint,
                    local_jvm: None,
                })
            }
            TrinoEndpointInput::LocalManaged {
                label,
                memory_limit,
            } => start_trino_auto_port(&label, &memory_limit).await,
        }
    }

    /// Return the validated endpoint selected by this acquisition.
    pub fn endpoint(&self) -> &TrinoEndpoint {
        &self.endpoint
    }

    /// Return whether this value owns a process launched by its acquisition.
    pub fn started_process(&self) -> bool {
        self.local_jvm
            .as_ref()
            .is_some_and(|jvm| jvm.started_process)
    }

    /// Stop only the local process held by this value.
    ///
    /// Shutdown of an external or reused local endpoint is a no-op.
    pub async fn shutdown(self) -> TrinoResult<()> {
        if let Some(jvm) = &self.local_jvm
            && jvm.started_process
        {
            jvm.stop(Duration::from_secs(30)).await?;
        }
        Ok(())
    }

    /// Retire a timed-out local JVM, including a reused managed installation.
    ///
    /// Query cancellation does not prove that Trino's matcher workers stopped.
    /// This overrides keep-running policy. An explicit external endpoint remains
    /// unowned and must be restarted by its operator before another benchmark.
    pub async fn retire_after_timeout(self) -> TrinoResult<()> {
        match &self.local_jvm {
            Some(jvm) => jvm.stop(Duration::from_secs(2)).await,
            None => Err(anyhow!(
                "External Trino endpoint '{}' timed out; worker termination cannot be verified. Stop this benchmark and restart the external server before reusing it",
                self.endpoint
            )),
        }
    }

    /// Consume the owner without stopping its process so a later command can
    /// reuse it.
    pub fn keep_running(self) {}
}
