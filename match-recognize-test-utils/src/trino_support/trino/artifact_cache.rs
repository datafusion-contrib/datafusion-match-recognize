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

//! Locates, downloads, verifies, and extracts pinned Trino archives.
//!
//! Cached, pre-seeded, and downloaded artifacts are checked against the
//! versioned checksum manifest before use. Verified replacements are published
//! atomically over rejected workspace-cache entries.

use std::sync::Arc;

use super::*;
use flate2::read::MultiGzDecoder;
use tokio::io::AsyncWriteExt;

/// Cache paths and checksum information for the pinned Trino files.
pub(super) struct ArtifactCache {
    directory: PathBuf,
    checksum_file: PathBuf,
    preseeded_directory: Option<PathBuf>,
    version: String,
    release_base: String,
}

impl ArtifactCache {
    pub(super) fn for_workspace(root: &Path) -> Self {
        let preseeded_directory = env::var("TRINO_ARTIFACT_DIR")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                let bundled = PathBuf::from("/opt/trino");
                bundled.is_dir().then_some(bundled)
            });

        Self {
            directory: root
                .join("match-recognize-testing-e2e/test_files/shared/trino-artifacts"),
            checksum_file: root
                .join("ci")
                .join(format!("trino-artifacts-{}.sha256", trino_version())),
            preseeded_directory,
            version: trino_version().to_string(),
            release_base: RELEASE_BASE.to_string(),
        }
    }

    #[cfg(test)]
    pub(super) fn directory(&self) -> &Path {
        &self.directory
    }

    pub(super) fn version(&self) -> &str {
        &self.version
    }

    pub(super) async fn server_tarball(&self) -> TrinoResult<PathBuf> {
        let tarball_name = format!("trino-server-core-{}.tar.gz", self.version);
        let default_tarball = self.directory.join(&tarball_name);
        if default_tarball.exists() {
            match verify_artifact_checksum(&default_tarball, &self.checksum_file) {
                Ok(()) => {
                    info!(
                        "[trino] using cached core tarball at {}",
                        default_tarball.display()
                    );
                    return Ok(default_tarball);
                }
                Err(err) => {
                    warn!(
                        "[trino] cached core tarball failed checksum verification: {err}"
                    );
                }
            }
        }

        if let Some(preseeded) = &self.preseeded_directory {
            let bundled = preseeded.join(&tarball_name);
            if bundled.exists() {
                let (_staging, staged) = stage_artifact(&default_tarball)?;
                info!(
                    "[trino] copying pre-seeded core tarball from {}",
                    bundled.display()
                );
                fs::copy(&bundled, &staged)
                    .with_context(|| format!("Failed to copy {}", bundled.display()))?;
                match verify_artifact_checksum(&staged, &self.checksum_file) {
                    Ok(()) => {
                        fs::rename(&staged, &default_tarball).with_context(|| {
                            format!(
                                "Failed to publish artifact {}",
                                default_tarball.display()
                            )
                        })?;
                        return Ok(default_tarball);
                    }
                    Err(err) => {
                        warn!(
                            "[trino] pre-seeded core tarball failed checksum verification: {err}"
                        );
                    }
                }
            }
        }

        let url = format!(
            "{}/{}/trino-server-core-{}.tar.gz",
            self.release_base, self.version, self.version
        );

        download_artifact(&url, &default_tarball, IO_TIMEOUT_SECS, &self.checksum_file)
            .await?;
        info!(
            "[trino] downloaded core tarball to {}",
            default_tarball.display()
        );
        Ok(default_tarball)
    }

    pub(super) async fn seed_connectors(
        &self,
        installation_dir: &Path,
        startup_lock: &Arc<fs::File>,
    ) -> TrinoResult<()> {
        fs::create_dir_all(installation_dir.join("plugin"))?;

        for connector in REQUIRED_CONNECTORS {
            let dest = installation_dir.join("plugin").join(connector);
            if dest.is_dir()
                && dest
                    .read_dir()
                    .map(|mut rd| rd.next().is_some())
                    .unwrap_or(false)
            {
                info!(
                    "[trino] using existing {connector} connector at {}",
                    dest.display()
                );
                continue;
            }

            let zip_path = find_connector_zip(self, connector).await?;

            info!(
                "[trino] seeding {connector} connector from {}",
                zip_path.display()
            );
            extract_zip(&zip_path, &dest, EXTRACT_TIMEOUT, startup_lock)
                .await
                .with_context(|| format!("Failed to extract connector {connector}"))?;
        }

        Ok(())
    }
}

fn expected_artifact_checksum(
    checksum_file: &Path,
    artifact_name: &str,
) -> TrinoResult<String> {
    let manifest = fs::read_to_string(checksum_file)
        .with_context(|| format!("Failed to read {}", checksum_file.display()))?;
    for line in manifest.lines() {
        let mut parts = line.split_whitespace();
        let Some(checksum) = parts.next() else {
            continue;
        };
        let Some(name) = parts.next() else {
            continue;
        };
        if name == artifact_name {
            return Ok(checksum.to_ascii_lowercase());
        }
    }

    Err(anyhow!(
        "No pinned checksum for Trino artifact {artifact_name} in {}",
        checksum_file.display()
    ))
}

fn sha256_file(path: &Path) -> TrinoResult<String> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("Failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let bytes_read = file
            .read(&mut buffer)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);
    }

    Ok(sha256_hex(hasher))
}

fn verify_artifact_checksum(path: &Path, checksum_file: &Path) -> TrinoResult<()> {
    let artifact_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow!("Artifact path has no file name: {}", path.display()))?;
    let expected = expected_artifact_checksum(checksum_file, artifact_name)?;
    let actual = sha256_file(path)?;
    if actual != expected {
        return Err(anyhow!(
            "Checksum mismatch for {}: expected {}, got {}",
            path.display(),
            expected,
            actual
        ));
    }

    info!("[trino] checksum verified for {}", path.display());
    Ok(())
}

fn stage_artifact(dest: &Path) -> TrinoResult<(tempfile::TempDir, PathBuf)> {
    let parent = dest.parent().ok_or_else(|| {
        anyhow!("Artifact destination has no parent: {}", dest.display())
    })?;
    let filename = dest.file_name().ok_or_else(|| {
        anyhow!("Artifact destination has no file name: {}", dest.display())
    })?;
    fs::create_dir_all(parent).with_context(|| format!("Failed to create {parent:?}"))?;
    let staging = tempfile::tempdir_in(parent)?;
    // Keep the canonical file name for the manifest lookup.
    let staged = staging.path().join(filename);
    Ok((staging, staged))
}

fn publish_artifact(staged: &Path, dest: &Path, checksum_file: &Path) -> TrinoResult<()> {
    verify_artifact_checksum(staged, checksum_file)?;
    fs::rename(staged, dest)
        .with_context(|| format!("Failed to publish artifact {}", dest.display()))
}

async fn download_artifact(
    url: &str,
    dest: &Path,
    timeout_secs: u64,
    checksum_file: &Path,
) -> TrinoResult<()> {
    info!("[trino] downloading {} -> {}", url, dest.display());
    let (_staging, staged) = stage_artifact(dest)?;

    let client = crate::trino_support::client::http_client(timeout_secs)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut response = client.get(url).send().await?;
    if !response.status().is_success() {
        return Err(anyhow!(
            "Failed to download {} (status {})",
            url,
            response.status()
        ));
    }
    let mut file = tokio::fs::File::create(&staged).await?;
    while let Some(chunk) = response.chunk().await? {
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    drop(file);
    publish_artifact(&staged, dest, checksum_file)?;
    info!(
        "[trino] download complete ({} bytes) -> {}",
        dest.metadata().map(|m| m.len()).unwrap_or(0),
        dest.display()
    );
    Ok(())
}

async fn find_connector_zip(
    cache: &ArtifactCache,
    connector: &str,
) -> TrinoResult<PathBuf> {
    let version = cache.version();
    let filename = format!("trino-{connector}-{version}.zip");
    let dest = cache.directory.join(&filename);
    let mut candidates = vec![dest.clone()];
    if let Some(preseeded) = &cache.preseeded_directory {
        candidates.push(preseeded.join(&filename));
    }

    for entry in candidates {
        if entry.exists() {
            match verify_artifact_checksum(&entry, &cache.checksum_file) {
                Ok(()) => return Ok(entry),
                Err(err) => {
                    warn!(
                        "[trino] connector artifact {} failed checksum verification: {err}",
                        entry.display()
                    );
                }
            }
        }
    }

    let download_url = format!("{}/{version}/{filename}", cache.release_base);
    info!("[trino] downloading {connector} connector from {download_url}");
    download_artifact(&download_url, &dest, IO_TIMEOUT_SECS, &cache.checksum_file)
        .await?;
    Ok(dest)
}

pub(super) async fn extract_tarball(
    tarball: &Path,
    dest: &Path,
    timeout_secs: Duration,
    startup_lock: &Arc<fs::File>,
) -> TrinoResult<()> {
    let tarball = tarball.to_path_buf();
    let dest = dest.to_path_buf();
    let tarball_display = tarball.display().to_string();
    let dest_display = dest.display().to_string();
    info!("[trino] extracting tarball {tarball_display} -> {dest_display}");
    let startup_lock = Arc::clone(startup_lock);
    let extraction = timeout(
        timeout_secs,
        tokio::task::spawn_blocking(move || {
            // The blocking worker can still write after its await times out.
            let _startup_lock = startup_lock;
            let parent = dest
                .parent()
                .ok_or_else(|| anyhow!("Extraction destination has no parent"))?;
            let temp_dir = tempfile::tempdir_in(parent)?;
            let file = fs::File::open(&tarball)?;
            let decoder = MultiGzDecoder::new(file);
            let mut archive = Archive::new(decoder);
            archive.unpack(temp_dir.path())?;

            let source = archive_contents_root(temp_dir.path())?;
            fs::rename(&source, &dest).with_context(|| {
                format!("Failed to publish Trino installation {}", dest.display())
            })
        }),
    )
    .await
    .map_err(|_| anyhow!("Tarball extraction timed out"))??;
    extraction?;
    info!("[trino] finished extracting {tarball_display}");
    Ok(())
}

async fn extract_zip(
    zip_path: &Path,
    dest_dir: &Path,
    timeout_secs: Duration,
    startup_lock: &Arc<fs::File>,
) -> TrinoResult<()> {
    let zip_path = zip_path.to_path_buf();
    let dest_dir = dest_dir.to_path_buf();
    let dest_display = dest_dir.display().to_string();
    let startup_lock = Arc::clone(startup_lock);
    let extraction = timeout(
        timeout_secs,
        tokio::task::spawn_blocking(move || {
            let _startup_lock = startup_lock;
            let parent = dest_dir
                .parent()
                .ok_or_else(|| anyhow!("Connector destination has no parent"))?;
            fs::create_dir_all(parent)?;
            info!(
                "[trino] extracting connector zip {} -> {}",
                zip_path.display(),
                dest_dir.display()
            );

            let file = fs::File::open(&zip_path)
                .with_context(|| format!("Failed to open {}", zip_path.display()))?;
            let mut archive = ZipArchive::new(file).with_context(|| {
                format!("Failed to read zip archive {}", zip_path.display())
            })?;

            let staging = tempfile::tempdir_in(parent)?;
            // Keep connector files one level down so plugin cleanup can remove abandoned staging.
            let extracted = staging.path().join("extracted");
            fs::create_dir(&extracted)?;
            extract_zip_archive(&mut archive, &extracted)?;

            let source = archive_contents_root(&extracted)?;
            // A directory rename cannot replace an empty destination on every platform.
            if dest_dir.is_dir() {
                fs::remove_dir(&dest_dir).with_context(|| {
                    format!(
                        "Failed to remove empty connector directory {}",
                        dest_dir.display()
                    )
                })?;
            }
            fs::rename(&source, &dest_dir).with_context(|| {
                format!("Failed to publish connector {}", dest_dir.display())
            })
        }),
    )
    .await
    .map_err(|_| anyhow!("Connector extraction timed out"))??;
    extraction?;
    info!("[trino] finished extracting connector {dest_display}");
    Ok(())
}

/// Extract a zip archive to the given destination directory (pure Rust implementation)
fn extract_zip_archive<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    dest: &Path,
) -> TrinoResult<()> {
    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let Some(path) = file.enclosed_name() else {
            continue;
        };
        if path.as_os_str().is_empty() {
            continue;
        }
        let outpath = dest.join(path);

        if file.is_dir() {
            fs::create_dir_all(&outpath)?;
        } else {
            if let Some(parent) = outpath.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut outfile = fs::File::create(&outpath)?;
            std::io::copy(&mut file, &mut outfile)?;

            // Set permissions on Unix
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Some(mode) = file.unix_mode() {
                    fs::set_permissions(&outpath, fs::Permissions::from_mode(mode))?;
                }
            }
        }
    }
    Ok(())
}

/// Flatten a lone wrapping directory and preserve root entries in other layouts.
fn archive_contents_root(staging: &Path) -> TrinoResult<PathBuf> {
    let mut entries = fs::read_dir(staging)?;
    let first = entries.next().transpose()?.map(|entry| entry.path());
    match first {
        Some(path) if path.is_dir() && entries.next().transpose()?.is_none() => Ok(path),
        _ => Ok(staging.to_path_buf()),
    }
}

/// Remove empty plugin directories (stubs from core tarball that cause plugin load errors)
pub(super) fn remove_empty_plugin_dirs(plugin_dir: &Path) -> TrinoResult<()> {
    if !plugin_dir.exists() {
        return Ok(());
    }

    for entry in fs::read_dir(plugin_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            // Check if directory is empty (no files, only potentially empty subdirs)
            let has_files = fs::read_dir(&path)?
                .filter_map(|e| e.ok())
                .any(|e| e.path().is_file());

            if !has_files {
                info!(
                    "[trino] removing empty plugin directory: {}",
                    path.display()
                );
                fs::remove_dir_all(&path)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{ErrorKind, Write};

    #[test]
    fn artifact_publication_preserves_the_cache_on_checksum_mismatch() {
        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("trino-test.zip");
        let manifest = temp.path().join("trino.sha256");
        fs::write(
            &manifest,
            format!(
                "{}  trino-test.zip\n",
                sha256_hex(Sha256::new_with_prefix(b"verified"))
            ),
        )
        .unwrap();
        fs::write(&dest, b"verified").unwrap();
        {
            let (_staging, staged) = stage_artifact(&dest).unwrap();
            fs::write(&staged, b"unexpected transfer").unwrap();
            let error = publish_artifact(&staged, &dest, &manifest).unwrap_err();
            assert!(error.to_string().contains("Checksum mismatch"), "{error}");
            assert_eq!(fs::read(&dest).unwrap(), b"verified");
        }
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);

        fs::write(&dest, b"stale entry").unwrap();
        let (_staging, staged) = stage_artifact(&dest).unwrap();
        fs::write(&staged, b"verified").unwrap();
        publish_artifact(&staged, &dest, &manifest).unwrap();
        verify_artifact_checksum(&dest, &manifest).unwrap();
    }

    #[tokio::test]
    async fn invalid_core_seed_falls_through_to_download() {
        let temp = tempfile::tempdir().unwrap();
        let filename = "trino-server-core-484.tar.gz";
        let seed = temp.path().join(filename);
        let cache = ArtifactCache {
            directory: temp.path().join("cache"),
            checksum_file: temp.path().join("trino.sha256"),
            preseeded_directory: Some(temp.path().to_path_buf()),
            version: "484".to_string(),
            // Reject the download URL locally before making a network request.
            release_base: "invalid relative URL".to_string(),
        };
        fs::write(&seed, b"invalid seed").unwrap();
        fs::write(
            &cache.checksum_file,
            format!(
                "{}  {filename}\n",
                sha256_hex(Sha256::new_with_prefix(b"verified"))
            ),
        )
        .unwrap();

        let error = cache.server_tarball().await.unwrap_err();
        assert!(error.downcast_ref::<reqwest::Error>().unwrap().is_builder());
        assert!(!cache.directory.join(filename).exists());
        assert_eq!(fs::read(seed).unwrap(), b"invalid seed");
    }

    #[tokio::test]
    async fn artifact_download_publishes_complete_chunked_response() {
        use tokio::io::{AsyncBufReadExt, BufReader};

        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("trino-test.zip");
        let manifest = temp.path().join("trino.sha256");
        let contents = b"archive data";
        fs::write(
            &manifest,
            format!(
                "{}  trino-test.zip\n",
                sha256_hex(Sha256::new_with_prefix(contents))
            ),
        )
        .unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/trino-test.zip", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(socket.read_line(&mut request).await.unwrap(), 0);
            }
            socket
                .get_mut()
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n\
                      7\r\narchive\r\n5\r\n data\r\n0\r\n\r\n",
                )
                .await
                .unwrap();
        });

        download_artifact(&url, &dest, IO_TIMEOUT_SECS, &manifest)
            .await
            .unwrap();
        server.await.unwrap();
        assert_eq!(fs::read(&dest).unwrap(), contents);
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    }

    #[tokio::test]
    async fn connector_download_evicts_bad_cache_entry_and_preserves_nested_seed() {
        use tokio::io::{AsyncBufReadExt, BufReader};

        let temp = tempfile::tempdir().unwrap();
        let directory = temp.path().join("cache");
        let seed_dir = directory.join("seed");
        fs::create_dir_all(&seed_dir).unwrap();

        let filename = "trino-memory-484.zip";
        let dest = directory.join(filename);
        let seed = seed_dir.join(filename);
        let manifest = temp.path().join("trino.sha256");
        let contents = b"archive data";
        fs::write(
            &manifest,
            format!(
                "{}  {filename}\n",
                sha256_hex(Sha256::new_with_prefix(contents))
            ),
        )
        .unwrap();
        fs::write(&seed, b"invalid seed").unwrap();
        fs::write(&dest, b"invalid cache entry").unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cache = ArtifactCache {
            directory,
            checksum_file: manifest,
            preseeded_directory: Some(seed_dir),
            version: "484".to_string(),
            release_base: format!("http://{}", listener.local_addr().unwrap()),
        };
        let server_dest = dest.clone();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(socket.read_line(&mut request).await.unwrap(), 0);
            }
            assert_eq!(
                fs::read(&server_dest).unwrap(),
                b"invalid cache entry",
                "the rejected entry must stay in place until replacement"
            );
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                contents.len()
            );
            socket
                .get_mut()
                .write_all(headers.as_bytes())
                .await
                .unwrap();
            socket.get_mut().write_all(contents).await.unwrap();
        });

        let downloaded = find_connector_zip(&cache, "memory").await.unwrap();
        server.await.unwrap();
        assert_eq!(downloaded, dest);
        assert_eq!(fs::read(&dest).unwrap(), contents);
        assert_eq!(fs::read(&seed).unwrap(), b"invalid seed");
    }

    #[tokio::test]
    async fn tarball_extraction_preserves_contents_and_worker_errors() {
        let temp = tempfile::tempdir().unwrap();
        let startup_lock = TrinoInstallation::for_workspace(temp.path())
            .lock_startup()
            .await
            .unwrap();
        let archive_path = temp.path().join("server.tar.gz");
        let mut archive = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(8);
        header.set_mode(0o755);
        header.set_cksum();
        archive
            .append_data(&mut header, "server/bin/launcher", &b"launcher"[..])
            .unwrap();
        let mut file = fs::File::create(&archive_path).unwrap();
        // Trino 484 splits its tar stream across concatenated gzip members.
        for chunk in archive.into_inner().unwrap().chunks(512) {
            let mut gzip =
                flate2::write::GzEncoder::new(&mut file, flate2::Compression::default());
            gzip.write_all(chunk).unwrap();
            gzip.finish().unwrap();
        }

        let dest = temp.path().join("installed");
        extract_tarball(&archive_path, &dest, EXTRACT_TIMEOUT, &startup_lock)
            .await
            .unwrap();
        assert_eq!(fs::read(dest.join("bin/launcher")).unwrap(), b"launcher");

        let error = extract_tarball(
            &temp.path().join("missing.tar.gz"),
            &dest,
            EXTRACT_TIMEOUT,
            &startup_lock,
        )
        .await
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            ErrorKind::NotFound
        );

        let blocked = temp.path().join("blocked");
        fs::write(&blocked, b"keep").unwrap();
        let error =
            extract_tarball(&archive_path, &blocked, EXTRACT_TIMEOUT, &startup_lock)
                .await
                .unwrap_err();
        assert!(error.downcast_ref::<std::io::Error>().is_some());
        assert_eq!(fs::read(blocked).unwrap(), b"keep");
    }

    #[tokio::test]
    async fn zip_extraction_preserves_contents_and_worker_errors() {
        let temp = tempfile::tempdir().unwrap();
        let startup_lock = TrinoInstallation::for_workspace(temp.path())
            .lock_startup()
            .await
            .unwrap();
        let archive_path = temp.path().join("connector.zip");
        let cases: [(&[&str], &[&str]); 4] = [
            (&[], &[]),
            (&["root.jar"], &["root.jar"]),
            (&["plugin/connector.jar"], &["connector.jar"]),
            (
                &["config.txt", "lib/helper.jar"],
                &["config.txt", "lib/helper.jar"],
            ),
        ];
        for (index, (input, expected)) in cases.into_iter().enumerate() {
            let mut archive =
                zip::ZipWriter::new(fs::File::create(&archive_path).unwrap());
            for &name in input {
                archive
                    .start_file(name, zip::write::SimpleFileOptions::default())
                    .unwrap();
                archive.write_all(name.as_bytes()).unwrap();
            }
            archive.finish().unwrap();

            let dest = temp.path().join(format!("installed-{index}"));
            extract_zip(&archive_path, &dest, EXTRACT_TIMEOUT, &startup_lock)
                .await
                .unwrap();
            for (original, installed) in input.iter().zip(expected) {
                assert_eq!(fs::read(dest.join(installed)).unwrap(), original.as_bytes());
            }
            assert_eq!(fs::read_dir(&dest).unwrap().count(), expected.len());
        }

        let dest = temp.path().join("installed-0");
        let error = extract_zip(
            &temp.path().join("missing.zip"),
            &dest,
            EXTRACT_TIMEOUT,
            &startup_lock,
        )
        .await
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            ErrorKind::NotFound
        );

        let blocked = temp.path().join("blocked");
        fs::write(&blocked, b"keep").unwrap();
        let parent_entries = fs::read_dir(temp.path()).unwrap().count();
        let error = extract_zip(&archive_path, &blocked, EXTRACT_TIMEOUT, &startup_lock)
            .await
            .unwrap_err();
        assert!(error.to_string().starts_with("Failed to publish connector"));
        assert!(error.downcast_ref::<std::io::Error>().is_some());
        assert_eq!(fs::read(&blocked).unwrap(), b"keep");
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), parent_entries);

        fs::remove_file(&blocked).unwrap();
        fs::create_dir(&blocked).unwrap();
        extract_zip(&archive_path, &blocked, EXTRACT_TIMEOUT, &startup_lock)
            .await
            .unwrap();
        assert_eq!(fs::read(blocked.join("config.txt")).unwrap(), b"config.txt");
        assert_eq!(
            fs::read(blocked.join("lib/helper.jar")).unwrap(),
            b"lib/helper.jar"
        );
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), parent_entries);
    }
}
