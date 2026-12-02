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

//! Java discovery, generated Trino configuration, and platform launch commands.

use std::ffi::OsStr;

use super::process::wait_for_launcher;
use super::*;

const JAVA_VERSION_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Validated JVM and memory settings written for one local Trino process.
pub(super) struct TrinoConfiguration {
    memory_limit: String,
    required_java_major_version: u32,
}

impl TrinoConfiguration {
    pub(super) fn new(memory_limit: &str) -> Self {
        Self {
            memory_limit: memory_limit.to_string(),
            required_java_major_version: REQUIRED_JAVA_MAJOR_VERSION,
        }
    }

    /// Write a complete configuration and return the selected Java home.
    pub(super) async fn write_to(
        &self,
        installation_dir: &Path,
        port: u16,
    ) -> TrinoResult<PathBuf> {
        let memory_limit = normalize_datasize(&self.memory_limit);
        let memory_bytes = datasize_to_bytes(&memory_limit)?;
        let current_java_home = env::var_os("JAVA_HOME").map(PathBuf::from);
        let java_home =
            choose_java_binary(self.required_java_major_version, current_java_home)
                .await?;

        // Trino best practice: 30% headroom for GC and internal structures
        let headroom_bytes = (memory_bytes as f64 * 0.30) as u64;
        let heap_headroom = format!("{headroom_bytes}B");
        let query_memory = format!("{}B", memory_bytes - headroom_bytes);

        info!(
            "[trino] selected JAVA_HOME={} (Java {})",
            java_home.display(),
            self.required_java_major_version
        );
        info!("Writing Trino configuration into {installation_dir:?}");
        write_node_properties(installation_dir)?;
        write_jvm_config(installation_dir, &memory_limit)?;
        write_config_properties(installation_dir, port, &query_memory, &heap_headroom)?;
        write_catalogs(installation_dir, &query_memory)?;
        Ok(java_home)
    }
}

async fn choose_java_binary(
    required_version: u32,
    current_java_home: Option<PathBuf>,
) -> TrinoResult<PathBuf> {
    // First, check if current JAVA_HOME is already suitable
    let mut current_version: Option<u32> = None;

    if let Some(ref java_home) = current_java_home {
        let java_bin = java_home.join("bin/java");
        if java_bin.exists()
            && let Ok(version) = java_major_version(&java_bin).await
        {
            current_version = Some(version);
            if version == required_version {
                println!(
                    "[trino] using JAVA_HOME={} (Java {})",
                    java_home.display(),
                    version
                );
                // Both launchers switch to the installation directory.
                return Ok(std::path::absolute(java_home)?);
            }
            println!(
                "  Current JAVA_HOME has Java {version}, need Java {required_version}, searching..."
            );
        }
    }

    // Collect candidate directories to search for Java installations
    let mut search_dirs: Vec<PathBuf> = Vec::new();

    // Check sibling directories of JAVA_HOME (for sdkman, jabba, etc.)
    // e.g., if JAVA_HOME=/path/to/java/current, also check /path/to/java/*
    if let Some(ref java_home) = current_java_home {
        // Resolve symlinks to find the real parent
        let resolved = java_home
            .canonicalize()
            .unwrap_or_else(|_| java_home.clone());
        for home in [resolved.as_path(), java_home.as_path()] {
            if let Some(parent) = home.parent()
                && let Ok(entries) = fs::read_dir(parent)
            {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() && path.as_path() != home {
                        search_dirs.push(path);
                    }
                }
            }
        }
    }

    // Add common Java installation directories
    let common_patterns = [
        // Linux
        "/usr/lib/jvm/jdk-*",
        "/usr/lib/jvm/java-*-openjdk*",
        "/usr/lib/jvm/temurin-*",
        "/usr/lib/jvm/zulu-*",
        // macOS
        "/Library/Java/JavaVirtualMachines/*/Contents/Home",
        "/opt/homebrew/opt/openjdk*/libexec/openjdk.jdk/Contents/Home",
        // sdkman (common location)
        &format!(
            "{}/.sdkman/candidates/java/*",
            env::var("HOME").unwrap_or_default()
        ),
    ];

    for pattern in common_patterns {
        if let Ok(entries) = glob(pattern) {
            for entry in entries.flatten() {
                if entry.is_dir() {
                    search_dirs.push(entry);
                }
            }
        }
    }

    // Also check PATH for java binaries and derive their homes
    if let Some(path_env) = env::var_os("PATH") {
        for dir in env::split_paths(&path_env) {
            let java_bin = dir.join("java");
            if java_bin.exists() {
                let home = java_home_from_bin(&java_bin);
                if home.is_dir() {
                    search_dirs.push(home);
                }
            }
        }
    }

    // Deduplicate by canonicalizing paths
    let mut seen = std::collections::HashSet::new();
    search_dirs.retain(|path| {
        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
        seen.insert(canonical)
    });

    // Find a Java installation with the required major version.
    let mut selected: Option<PathBuf> = None;
    let mut found_versions: Vec<(u32, PathBuf)> = Vec::new();

    for dir in &search_dirs {
        let java_bin = dir.join("bin/java");
        if !java_bin.exists() {
            continue;
        }

        if let Ok(version) = java_major_version(&java_bin).await {
            found_versions.push((version, dir.clone()));
            if version == required_version {
                selected = Some(dir.clone());
                break;
            }
        }
    }

    if let Some(ref home) = selected {
        // Log that we're overriding JAVA_HOME (use println for visibility)
        if let Some(ref orig_home) = current_java_home {
            if orig_home.canonicalize().ok() != home.canonicalize().ok() {
                println!("  Using Java {required_version} at {}", home.display());
            } else {
                info!(
                    "[trino] using JAVA_HOME={} (Java {})",
                    home.display(),
                    required_version
                );
            }
        } else {
            println!("  Using Java {required_version} at {}", home.display());
        }
        return Ok(std::path::absolute(home)?);
    }

    // Build a helpful error message
    let mut msg = format!(
        "Trino requires Java {required_version}, but no suitable installation was found.\n"
    );

    if let Some(version) = current_version {
        msg.push_str(&format!(
            "  Current JAVA_HOME has Java {version} (unsupported)\n"
        ));
    }

    if !found_versions.is_empty() {
        msg.push_str("  Found Java versions:\n");
        for (version, path) in &found_versions {
            msg.push_str(&format!("    ✗ Java {version} at {}\n", path.display()));
        }
    } else {
        msg.push_str("  No Java installations found in:\n");
        msg.push_str("    - JAVA_HOME environment variable\n");
        msg.push_str("    - PATH directories\n");
        msg.push_str("    - /usr/lib/jvm/\n");
        msg.push_str("    - /Library/Java/JavaVirtualMachines/\n");
        msg.push_str("    - ~/.sdkman/candidates/java/\n");
    }

    msg.push_str(&format!(
        "\nTo fix this, install Java {required_version} and either:\n"
    ));
    msg.push_str("  - Set JAVA_HOME to point to it, or\n");
    msg.push_str("  - Add it to your PATH, or\n");
    msg.push_str("  - Install via sdkman: sdk install java 25.0.1-tem\n");

    Err(anyhow!(msg))
}

fn java_home_from_bin(java_bin: &Path) -> PathBuf {
    let canonical = java_bin
        .canonicalize()
        .unwrap_or_else(|_| java_bin.to_path_buf());

    if let Some(parent) = canonical.parent() {
        if parent.file_name().map(|f| f == "bin").unwrap_or(false) {
            return parent
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| parent.to_path_buf());
        }
        return parent.to_path_buf();
    }

    canonical
}

pub(super) fn java_search_path(java_home: &Path, inherited: &OsStr) -> OsString {
    let mut path = java_home.join("bin").into_os_string();
    // Local Trino launch uses the Unix PATH separator. Keep the inherited bytes.
    path.push(":");
    path.push(inherited);
    path
}

async fn java_major_version(java_bin: &Path) -> TrinoResult<u32> {
    let mut command = Command::new(java_bin);
    command
        .arg("-version")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    let output = timeout(JAVA_VERSION_PROBE_TIMEOUT, command.output())
        .await
        .with_context(|| format!("Timed out running {} -version", java_bin.display()))?
        .with_context(|| format!("Failed to run {} -version", java_bin.display()))?;
    if !output.status.success() {
        return Err(anyhow!(
            "{} -version failed with {}",
            java_bin.display(),
            output.status
        ));
    }
    let text = String::from_utf8_lossy(&output.stderr);
    parse_java_major_version(&text).ok_or_else(|| {
        anyhow!("Unable to parse Java version from {}", java_bin.display())
    })
}

fn parse_java_major_version(output: &str) -> Option<u32> {
    output.lines().find_map(|line| {
        let version = line
            .strip_prefix("openjdk version ")
            .or_else(|| line.strip_prefix("java version "))?
            .trim_start_matches('"');
        let digits: String = version.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok()
    })
}

pub(super) fn normalize_datasize(value: &str) -> String {
    let mut value = value.to_ascii_uppercase();
    if !value.ends_with('B')
        && value
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_alphabetic())
    {
        value.push('B');
    }
    value
}

fn datasize_to_bytes(value: &str) -> TrinoResult<u64> {
    let digits: String = value.chars().take_while(|c| c.is_ascii_digit()).collect();
    let number: u64 = digits
        .parse()
        .map_err(|_| anyhow!("Invalid datasize: {value}"))?;
    let suffix = value
        .chars()
        .skip(digits.len())
        .collect::<String>()
        .to_lowercase();
    let multiplier = match suffix.as_str() {
        "k" | "kb" => 1024u64,
        "m" | "mb" => 1024u64 * 1024,
        "g" | "gb" => 1024u64 * 1024 * 1024,
        "b" | "" => 1,
        other => {
            return Err(anyhow!("Unsupported unit in datasize: {other}"));
        }
    };
    number
        .checked_mul(multiplier)
        .ok_or_else(|| anyhow!("Invalid datasize: {value}"))
}

/// Data directory shared by the native launcher and direct Java lifecycle.
pub(super) fn managed_data_dir(instance_dir: &Path) -> PathBuf {
    instance_dir.join("var/data")
}

pub(super) fn write_node_properties(instance_dir: &Path) -> TrinoResult<()> {
    let contents = format!(
        "node.environment=testing\nnode.id={}\nnode.data-dir={}\nnode.internal-address=127.0.0.1\n",
        Uuid::new_v4(),
        managed_data_dir(instance_dir).display()
    );
    fs::write(instance_dir.join("etc/node.properties"), contents)?;
    Ok(())
}

pub(super) fn write_jvm_config(
    instance_dir: &Path,
    memory_limit: &str,
) -> TrinoResult<()> {
    let heap = normalize_heap_flag(memory_limit);
    let contents = format!(
        "-server\n-Xms{heap}\n-Xmx{heap}\n-XX:+UseG1GC\n-XX:MaxGCPauseMillis=500\n-XX:+UseStringDeduplication\n-XX:+UseGCOverheadLimit\n-XX:+ExplicitGCInvokesConcurrent\n-XX:+ExitOnOutOfMemoryError\n"
    );
    fs::write(instance_dir.join("etc/jvm.config"), contents)?;
    Ok(())
}

fn normalize_heap_flag(value: &str) -> String {
    let upper = value.to_uppercase();
    if upper.ends_with('B') {
        upper[..upper.len() - 1].to_string()
    } else {
        upper
    }
}

pub(super) fn write_config_properties(
    instance_dir: &Path,
    port: u16,
    query_memory: &str,
    headroom: &str,
) -> TrinoResult<()> {
    // The native launcher links plugin into its data directory before starting Java.
    // Direct Java resolves plugin from the installation directory.
    let contents = format!(
        concat!(
            "coordinator=true\n",
            "node-scheduler.include-coordinator=true\n",
            "http-server.http.port={port}\n",
            "discovery.uri=http://127.0.0.1:{port}\n",
            "query.max-memory={query_memory}\n",
            "query.max-memory-per-node={query_memory}\n",
            "memory.heap-headroom-per-node={headroom}\n",
            "plugin.dir=plugin\n"
        ),
        port = port,
        query_memory = query_memory,
        headroom = headroom,
    );
    fs::write(instance_dir.join("etc/config.properties"), contents)?;
    Ok(())
}

pub(super) fn write_catalogs(instance_dir: &Path, query_memory: &str) -> TrinoResult<()> {
    let tpch = "connector.name=tpch\ntpch.splits-per-node=4\n";
    let tpcds = "connector.name=tpcds\n";
    let memory =
        format!("connector.name=memory\nmemory.max-data-per-node={query_memory}\n");
    fs::write(instance_dir.join("etc/catalog/tpch.properties"), tpch)?;
    fs::write(instance_dir.join("etc/catalog/tpcds.properties"), tpcds)?;
    fs::write(instance_dir.join("etc/catalog/memory.properties"), memory)?;
    Ok(())
}

fn read_property_file_value(properties_path: &Path, key: &str) -> TrinoResult<String> {
    let contents = fs::read_to_string(properties_path)
        .with_context(|| format!("Failed to read {}", properties_path.display()))?;

    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == key
        {
            return Ok(v.trim().to_string());
        }
    }

    Err(anyhow!(
        "Missing required property '{}' in {}",
        key,
        properties_path.display()
    ))
}

fn read_jvm_args(instance_dir: &Path) -> TrinoResult<Vec<String>> {
    let jvm_config = instance_dir.join("etc/jvm.config");
    let contents = fs::read_to_string(&jvm_config)
        .with_context(|| format!("Failed to read {}", jvm_config.display()))?;

    Ok(contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(ToOwned::to_owned)
        .collect())
}

fn direct_java_jvm_args(config_args: Vec<String>) -> Vec<String> {
    DIRECT_JAVA_LAUNCHER_JVM_ARGS
        .iter()
        .copied()
        .map(String::from)
        .chain(config_args)
        .collect()
}

fn build_classpath(instance_dir: &Path) -> TrinoResult<OsString> {
    let lib_dir = instance_dir.join("lib");
    let mut jars = Vec::new();
    for entry in fs::read_dir(&lib_dir)
        .with_context(|| format!("Failed to read {}", lib_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("jar"))
            .unwrap_or(false)
        {
            jars.push(path);
        }
    }

    jars.sort();
    if jars.is_empty() {
        return Err(anyhow!("No JAR files found in {}", lib_dir.display()));
    }

    env::join_paths(&jars).map_err(|e| {
        anyhow!(
            "Failed to construct classpath from {}: {}",
            lib_dir.display(),
            e
        )
    })
}

pub(super) fn spawn_direct_java(
    instance_dir: &Path,
    java_home: &Path,
) -> TrinoResult<tokio::process::Child> {
    let java_bin = java_home.join("bin/java");
    if !java_bin.exists() {
        return Err(anyhow!("Java binary not found at {}", java_bin.display()));
    }

    let classpath = build_classpath(instance_dir)?;
    let jvm_args = direct_java_jvm_args(read_jvm_args(instance_dir)?);
    let node_properties = instance_dir.join("etc/node.properties");
    let node_environment =
        read_property_file_value(&node_properties, "node.environment")?;
    let node_id = read_property_file_value(&node_properties, "node.id")?;
    let node_data_dir = read_property_file_value(&node_properties, "node.data-dir")?;
    let node_internal_address =
        read_property_file_value(&node_properties, "node.internal-address")?;

    let config_path = instance_dir.join("etc/config.properties");
    let log_path = instance_dir.join("var/log/server.log");
    let stdout_log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("Failed to open {}", log_path.display()))?;
    let stderr_log = stdout_log
        .try_clone()
        .with_context(|| format!("Failed to clone {}", log_path.display()))?;

    info!(
        "[trino] starting direct Java process with JAVA_HOME={}",
        java_home.display()
    );
    let mut cmd = std::process::Command::new(&java_bin);
    cmd.current_dir(instance_dir)
        .stdout(Stdio::from(stdout_log))
        .stderr(Stdio::from(stderr_log))
        .env("JAVA_HOME", java_home)
        .env(
            "PATH",
            java_search_path(java_home, &env::var_os("PATH").unwrap_or_default()),
        );

    for arg in jvm_args {
        cmd.arg(arg);
    }
    cmd.arg(format!("-Dconfig={}", config_path.display()))
        .arg(format!("-Dnode.environment={node_environment}"))
        .arg(format!("-Dnode.id={node_id}"))
        .arg(format!("-Dnode.data-dir={node_data_dir}"))
        .arg(format!("-Dnode.internal-address={node_internal_address}"))
        .arg("-cp")
        .arg(classpath)
        .arg("io.trino.server.TrinoServer");

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Detach from the parent process group so the JVM survives CLI exit.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    Command::from(cmd)
        .spawn()
        .with_context(|| "Failed to spawn direct Java Trino process")
}

pub(super) async fn start_launcher(
    launcher: &Path,
    instance_dir: &Path,
    java_home: &Path,
    timeout_secs: Duration,
) -> TrinoResult<()> {
    info!(
        "[trino] starting launcher {} with JAVA_HOME={}",
        launcher.display(),
        java_home.display()
    );
    let mut cmd = Command::new(launcher);
    cmd.current_dir(instance_dir)
        .arg("start")
        .kill_on_drop(true)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .env("JAVA_HOME", java_home)
        .env(
            "PATH",
            java_search_path(java_home, &env::var_os("PATH").unwrap_or_default()),
        );

    let child = cmd.spawn().context("Failed to start Trino launcher")?;
    wait_for_launcher(child, timeout_secs, "Trino launcher start timed out")
        .await?
        .success()
        .then_some(())
        .ok_or_else(|| anyhow!("Trino launcher exited with failure"))?;

    info!("[trino] launcher reported successful start");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        TrinoConfiguration, datasize_to_bytes, direct_java_jvm_args, normalize_datasize,
        normalize_heap_flag, parse_java_major_version,
    };

    #[test]
    fn direct_java_args_place_required_flags_before_caller_options() {
        assert_eq!(
            direct_java_jvm_args(vec!["-server".into(), "-Xmx2G".into()]),
            [
                "--add-modules=jdk.incubator.vector",
                "--enable-native-access=ALL-UNNAMED",
                "--sun-misc-unsafe-memory-access=allow",
                "-server",
                "-Xmx2G",
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn java_search_path_preserves_non_unicode_entries() {
        use super::{OsStr, Path, java_search_path};
        use std::os::unix::ffi::OsStrExt;

        let java_home = Path::new(OsStr::from_bytes(b"/jdk-\xfe"));
        let inherited = OsStr::from_bytes(b"/usr/bin:/tools/\xff:/bin");
        let path = java_search_path(java_home, inherited);
        assert_eq!(path.as_bytes(), b"/jdk-\xfe/bin:/usr/bin:/tools/\xff:/bin");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn relative_java_home_is_resolved_for_launch() -> super::TrinoResult<()> {
        use super::{choose_java_binary, fs};
        use std::os::unix::fs::PermissionsExt;

        let current_dir = std::env::current_dir()?;
        let java_home = tempfile::tempdir_in(&current_dir)?;
        let bin_dir = java_home.path().join("bin");
        fs::create_dir(&bin_dir)?;
        let java_bin = bin_dir.join("java");
        fs::write(
            &java_bin,
            "#!/bin/sh\nprintf 'openjdk version \"25.0.3\"\\n' >&2\n",
        )?;
        fs::set_permissions(java_bin, fs::Permissions::from_mode(0o700))?;

        let relative_home = java_home.path().strip_prefix(&current_dir)?;
        assert_eq!(
            choose_java_binary(25, Some(relative_home.to_path_buf())).await?,
            java_home.path(),
        );
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn java_version_probe_times_out_and_kills_child() -> super::TrinoResult<()> {
        use super::{
            Duration, JAVA_VERSION_PROBE_TIMEOUT, fs, java_major_version, sleep, timeout,
        };
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let java = dir.path().join("java");
        fs::write(
            &java,
            r#"#!/bin/sh
printf '%s\n' "$$" > "$0.pid"
exec sleep 30
"#,
        )?;
        fs::set_permissions(&java, fs::Permissions::from_mode(0o700))?;

        let error = timeout(
            JAVA_VERSION_PROBE_TIMEOUT + Duration::from_secs(2),
            java_major_version(&java),
        )
        .await?
        .unwrap_err();
        assert!(error.to_string().contains("Timed out running"), "{error:#}");
        let pid: libc::pid_t = fs::read_to_string(java.with_extension("pid"))?
            .trim()
            .parse()?;
        let errno = timeout(Duration::from_secs(2), async {
            // Tokio reaps the killed child when its runtime next polls the reaper.
            loop {
                if unsafe { libc::kill(pid, 0) } == -1 {
                    return std::io::Error::last_os_error().raw_os_error();
                }
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await?;
        assert_eq!(errno, Some(libc::ESRCH));
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn java_version_probe_rejects_nonzero_exit() -> super::TrinoResult<()> {
        use super::{fs, java_major_version};
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let java = dir.path().join("java");
        fs::write(
            &java,
            "#!/bin/sh\nprintf 'openjdk version \"25.0.3\"\\n' >&2\nexit 1\n",
        )?;
        fs::set_permissions(&java, fs::Permissions::from_mode(0o700))?;

        let error = java_major_version(&java).await.unwrap_err();
        assert!(
            error.to_string().contains("-version failed with"),
            "{error:#}"
        );
        Ok(())
    }

    #[test]
    fn java_version_ignores_numeric_option_and_warning_banners() {
        for (output, expected) in [
            ("openjdk version \"25.0.3\" 2026-04-21 LTS", Some(25)),
            ("java version \"26.0.1\" 2026-10-20", Some(26)),
            ("openjdk version 25-ea 2025-09-16", Some(25)),
            (
                concat!(
                    "Picked up JAVA_TOOL_OPTIONS: -Xmx512m\n",
                    "openjdk version \"25.0.3\" 2026-04-21 LTS"
                ),
                Some(25),
            ),
            (
                concat!(
                    "NOTE: Picked up JDK_JAVA_OPTIONS: -XX:ActiveProcessorCount=4\n",
                    "java version \"25.0.3\" 2026-04-21"
                ),
                Some(25),
            ),
            (
                "Picked up JAVA_TOOL_OPTIONS: -Xmx512m\nWARNING: option 25 is deprecated",
                None,
            ),
            ("openjdk version \"not-a-version\"", None),
        ] {
            assert_eq!(parse_java_major_version(output), expected, "{output}");
        }
    }

    #[test]
    fn memory_units_are_case_insensitive() {
        for value in ["8GB", "8gb", "8Gb", "8gB", "8G", "8g"] {
            let normalized = normalize_datasize(value);
            assert_eq!(normalized, "8GB", "{value}");
            assert_eq!(datasize_to_bytes(&normalized).unwrap(), 8 * 1024_u64.pow(3));
        }
        for value in ["8589934592B", "8589934592b"] {
            assert_eq!(normalize_datasize(value), "8589934592B");
            assert_eq!(normalize_heap_flag(value), "8589934592");
            assert_eq!(datasize_to_bytes(value).unwrap(), 8 * 1024_u64.pow(3));
        }
    }

    #[tokio::test]
    async fn overflowing_memory_sizes_fail_before_writing_configuration() {
        let installation = tempfile::tempdir().unwrap();
        let config_dir = installation.path().join("etc");
        std::fs::create_dir(&config_dir).unwrap();
        for value in ["17179869184GB", "17592186044416mb", "18014398509481984k"] {
            let error = TrinoConfiguration::new(value)
                .write_to(installation.path(), 8080)
                .await
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("Invalid datasize: {}", normalize_datasize(value))
            );
            assert!(std::fs::read_dir(&config_dir).unwrap().next().is_none());
        }
    }
}
