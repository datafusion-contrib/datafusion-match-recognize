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

//! Ephemeral single-use direct-JVM Trino launcher, `TRINO_JAVA_HOME`/`JAVA_HOME`/`PATH`
//! Java resolution, memory/config rendering, and `/v1/info` readiness polling.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, anyhow};
use tokio::process::Command;
use tokio::time::{Instant, sleep, timeout};

use crate::staging::reserve_local_port;

use super::{
    DIRECT_JAVA_LAUNCHER_JVM_ARGS, ManagedTrino, ManagedTrinoLifecycle, TrinoConfig,
    TrinoEndpoint, TrinoResult,
};

const JAVA_VERSION_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) struct EphemeralJvm {
    child: Option<std::process::Child>,
    _run_dir: tempfile::TempDir,
}

impl EphemeralJvm {
    pub(super) fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub(super) fn is_running(&self) -> bool {
        self.child.is_some()
    }
}

impl Drop for EphemeralJvm {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Derived JVM heap and Trino query/headroom memory budget (30% GC headroom).
struct MemoryBudget {
    heap_flag: String,
    query_memory: String,
    heap_headroom: String,
}

fn compute_memory_budget(memory_limit: &str) -> TrinoResult<MemoryBudget> {
    let normalized = normalize_datasize(memory_limit);
    let memory_bytes = datasize_to_bytes(&normalized)?;
    // Trino best practice: 30% headroom for GC and internal structures.
    let headroom_bytes = (memory_bytes as f64 * 0.30) as u64;
    Ok(MemoryBudget {
        heap_flag: normalize_heap_flag(&normalized),
        query_memory: format!("{}B", memory_bytes - headroom_bytes),
        heap_headroom: format!("{headroom_bytes}B"),
    })
}

fn normalize_datasize(value: &str) -> String {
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
        other => return Err(anyhow!("Unsupported unit in datasize: {other}")),
    };
    number
        .checked_mul(multiplier)
        .ok_or_else(|| anyhow!("Invalid datasize: {value}"))
}

fn normalize_heap_flag(value: &str) -> String {
    let upper = value.to_uppercase();
    upper.strip_suffix('B').unwrap_or(&upper).to_string()
}

fn direct_java_jvm_args(heap: &str) -> Vec<String> {
    DIRECT_JAVA_LAUNCHER_JVM_ARGS
        .iter()
        .copied()
        .map(String::from)
        .chain([
            "-server".to_string(),
            format!("-Xms{heap}"),
            format!("-Xmx{heap}"),
            "-XX:+UseG1GC".to_string(),
            "-XX:MaxGCPauseMillis=500".to_string(),
            "-XX:+UseStringDeduplication".to_string(),
            "-XX:+UseGCOverheadLimit".to_string(),
            "-XX:+ExplicitGCInvokesConcurrent".to_string(),
            "-XX:+ExitOnOutOfMemoryError".to_string(),
        ])
        .collect()
}

fn render_config_properties(
    port: u16,
    budget: &MemoryBudget,
    plugin_dir: &Path,
    catalog_config_dir: &Path,
) -> String {
    format!(
        concat!(
            "coordinator=true\n",
            "node-scheduler.include-coordinator=true\n",
            "http-server.http.port={port}\n",
            "discovery.uri=http://127.0.0.1:{port}\n",
            "query.max-memory={query_memory}\n",
            "query.max-memory-per-node={query_memory}\n",
            "memory.heap-headroom-per-node={headroom}\n",
            "plugin.dir={plugin_dir}\n",
            "catalog.config-dir={catalog_dir}\n",
        ),
        port = port,
        query_memory = budget.query_memory,
        headroom = budget.heap_headroom,
        plugin_dir = plugin_dir.display(),
        catalog_dir = catalog_config_dir.display(),
    )
}

fn render_memory_catalog(budget: &MemoryBudget) -> String {
    format!(
        "connector.name=memory\nmemory.max-data-per-node={}\n",
        budget.query_memory
    )
}

fn build_classpath(install_dir: &Path) -> TrinoResult<OsString> {
    let lib_dir = install_dir.join("lib");
    let mut jars = Vec::new();
    for entry in fs::read_dir(&lib_dir)
        .with_context(|| format!("Failed to read {}", lib_dir.display()))?
    {
        let path = entry?.path();
        if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jar"))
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
            "Failed to construct classpath from {}: {e}",
            lib_dir.display()
        )
    })
}

/// Resolve the `java` executable from `TRINO_JAVA_HOME`, `JAVA_HOME`, or `PATH`,
/// enforcing major version `>= required_java_major` when `required_java_major > 0`.
async fn resolve_java_binary(required_java_major: u32) -> TrinoResult<PathBuf> {
    if let Some(trino_home) = env::var_os("TRINO_JAVA_HOME").filter(|v| !v.is_empty()) {
        let bin = PathBuf::from(&trino_home).join("bin/java");
        if !bin.is_file() {
            return Err(anyhow!(
                "TRINO_JAVA_HOME={} does not contain bin/java",
                Path::new(&trino_home).display()
            ));
        }
        return validate_java_candidate(bin, required_java_major, "TRINO_JAVA_HOME")
            .await;
    }

    let mut candidates: Vec<(&'static str, PathBuf)> = Vec::new();
    if let Some(java_home) = env::var_os("JAVA_HOME").filter(|v| !v.is_empty()) {
        let bin = PathBuf::from(java_home).join("bin/java");
        if bin.is_file() {
            candidates.push(("JAVA_HOME", bin));
        }
    }
    candidates.push(("PATH", PathBuf::from("java")));

    let mut diagnostics = Vec::new();
    for (source, bin) in candidates {
        match validate_java_candidate(bin, required_java_major, source).await {
            Ok(valid) => return Ok(valid),
            Err(err) => diagnostics.push(err.to_string()),
        }
    }

    Err(anyhow!(
        "Trino requires Java {required_java_major}+, but no suitable `java` executable was found ({}). \
         Install Java {required_java_major}+ and set TRINO_JAVA_HOME or JAVA_HOME, or ensure `java` is on PATH.",
        diagnostics.join("; ")
    ))
}

async fn validate_java_candidate(
    java_bin: PathBuf,
    required_java_major: u32,
    source: &str,
) -> TrinoResult<PathBuf> {
    let version = java_major_version(&java_bin).await?;
    if required_java_major > 0 && version < required_java_major {
        return Err(anyhow!(
            "{source} ({}) has Java {version}, need Java {required_java_major}+",
            java_bin.display()
        ));
    }
    Ok(java_bin)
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
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_java_major_version(&stderr)
        .or_else(|| parse_java_major_version(&stdout))
        .ok_or_else(|| {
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

/// Poll `{base_url}/v1/info` once and return `true` when Trino reports
/// `starting == false`.
pub(super) async fn is_trino_info_ready(
    client: &reqwest::Client,
    base_url: &str,
) -> bool {
    let info_url = format!("{base_url}/v1/info");
    let Ok(resp) = client.get(&info_url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(body) = resp.json::<serde_json::Value>().await else {
        return false;
    };
    body.get("starting")
        .and_then(serde_json::Value::as_bool)
        .is_some_and(|starting| !starting)
}

/// Check whether an external Trino server responds on `/v1/info`.
pub(super) async fn is_trino_responding(
    client: &reqwest::Client,
    base_url: &str,
) -> bool {
    let info_url = format!("{base_url}/v1/info");
    let Ok(resp) = client.get(&info_url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    resp.json::<serde_json::Value>()
        .await
        .ok()
        .is_some_and(|body| body.get("nodeVersion").is_some())
}

fn validate_install_dir(cfg: &TrinoConfig) -> TrinoResult<PathBuf> {
    let hint = cfg
        .setup_hint
        .as_deref()
        .map(|h| format!(" ({h})"))
        .unwrap_or_default();
    if !cfg.install_dir.join("lib").is_dir() {
        return Err(anyhow!(
            "Trino installation not found at {} (expected lib/){hint}",
            cfg.install_dir.display()
        ));
    }
    for connector in std::iter::once("memory")
        .chain(cfg.required_connectors.iter().map(String::as_str))
    {
        if !cfg.install_dir.join("plugin").join(connector).is_dir() {
            return Err(anyhow!(
                "Trino connector plugin '{connector}' not found at {}{hint}",
                cfg.install_dir.join("plugin").join(connector).display()
            ));
        }
    }
    Ok(fs::canonicalize(&cfg.install_dir)?)
}

pub(super) async fn start_ephemeral_trino(
    cfg: &TrinoConfig,
) -> TrinoResult<ManagedTrino> {
    let install_dir = validate_install_dir(cfg)?;
    let budget = compute_memory_budget(&cfg.memory_limit)?;
    let java_bin = resolve_java_binary(cfg.required_java_major).await?;

    let port = reserve_local_port().map_err(|e| anyhow!("{e}"))?;
    let run_dir = tempfile::tempdir()?;
    let etc_dir = run_dir.path().join("etc");
    let catalog_dir = etc_dir.join("catalog");
    let data_dir = run_dir.path().join("data");
    fs::create_dir_all(&catalog_dir)?;
    fs::create_dir(&data_dir)?;

    let plugin_dir = install_dir.join("plugin");
    fs::write(
        etc_dir.join("config.properties"),
        render_config_properties(port, &budget, &plugin_dir, &catalog_dir),
    )?;
    fs::write(
        catalog_dir.join("memory.properties"),
        render_memory_catalog(&budget),
    )?;
    for (name, properties) in &cfg.extra_catalogs {
        fs::write(catalog_dir.join(format!("{name}.properties")), properties)?;
    }

    let classpath = build_classpath(&install_dir)?;
    let log_path = run_dir.path().join("server.log");
    let stdout_log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    let stderr_log = stdout_log.try_clone()?;

    let jvm_args = direct_java_jvm_args(&budget.heap_flag);
    let node_id = format!("df-trino-{}-{port}", std::process::id());

    let mut cmd = std::process::Command::new(&java_bin);
    cmd.current_dir(run_dir.path())
        .stdout(Stdio::from(stdout_log))
        .stderr(Stdio::from(stderr_log));
    for arg in jvm_args {
        cmd.arg(arg);
    }
    cmd.arg(format!(
        "-Dconfig={}",
        etc_dir.join("config.properties").display()
    ))
    .arg("-Dnode.environment=benchmark")
    .arg(format!("-Dnode.id={node_id}"))
    .arg(format!("-Dnode.data-dir={}", data_dir.display()))
    .arg("-Dnode.internal-address=127.0.0.1")
    .arg("-cp")
    .arg(classpath)
    .arg("io.trino.server.TrinoServer");

    let client = super::client::http_client(120).map_err(|e| anyhow!("{e}"))?;
    let base_url = format!("http://127.0.0.1:{port}");
    let endpoint = TrinoEndpoint::try_new(&base_url)?;
    let child = cmd.spawn().context("Failed to spawn ephemeral Trino JVM")?;

    let mut managed = ManagedTrino {
        endpoint,
        lifecycle: ManagedTrinoLifecycle::Ephemeral(EphemeralJvm {
            child: Some(child),
            _run_dir: run_dir,
        }),
        client: Some(client.clone()),
    };

    wait_ephemeral_ready(&mut managed, &client, &log_path, Duration::from_secs(90))
        .await?;
    Ok(managed)
}

async fn wait_ephemeral_ready(
    managed: &mut ManagedTrino,
    client: &reqwest::Client,
    log_path: &Path,
    timeout_dur: Duration,
) -> TrinoResult<()> {
    let deadline = Instant::now() + timeout_dur;
    let base_url = managed.endpoint.as_str().to_string();
    loop {
        if let ManagedTrinoLifecycle::Ephemeral(jvm) = &mut managed.lifecycle
            && let Some(child) = &mut jvm.child
            && let Ok(Some(status)) = child.try_wait()
        {
            let tail = read_log_tail(log_path);
            return Err(anyhow!(
                "Trino JVM exited prematurely with {status}.\nLog tail:\n{tail}"
            ));
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            let tail = read_log_tail(log_path);
            return Err(anyhow!(
                "Timed out waiting for Trino at {base_url} after {timeout_dur:?}.\nLog tail:\n{tail}"
            ));
        };
        let probe = async {
            is_trino_info_ready(client, &base_url).await
                && super::client::execute_trino_statement(
                    client, &base_url, "SELECT 1", "default",
                )
                .await
                .is_ok()
        };
        if timeout(remaining, probe).await.unwrap_or(false) {
            return Ok(());
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            let tail = read_log_tail(log_path);
            return Err(anyhow!(
                "Timed out waiting for Trino at {base_url} after {timeout_dur:?}.\nLog tail:\n{tail}"
            ));
        };
        sleep(remaining.min(Duration::from_millis(250))).await;
    }
}

fn read_log_tail(path: &Path) -> String {
    let Ok(text) = fs::read_to_string(path) else {
        return "<no server.log>".to_string();
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(40);
    lines[start..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_version_parser_handles_warning_banners() {
        for (output, expected) in [
            ("openjdk version \"25.0.3\" 2026-04-21 LTS", Some(25)),
            ("java version \"26.0.1\" 2026-10-20", Some(26)),
            ("openjdk version 25-ea 2025-09-16", Some(25)),
            (
                "Picked up JAVA_TOOL_OPTIONS: -Xmx512m\nopenjdk version \"25.0.3\"\n",
                Some(25),
            ),
            ("WARNING: option 25 is deprecated", None),
            ("openjdk version \"not-a-version\"", None),
        ] {
            assert_eq!(parse_java_major_version(output), expected, "{output}");
        }
    }

    #[test]
    fn memory_units_and_overflows_are_validated() {
        for value in ["8GB", "8gb", "8Gb", "8G", "8g"] {
            let normalized = normalize_datasize(value);
            assert_eq!(normalized, "8GB", "{value}");
            assert_eq!(datasize_to_bytes(&normalized).unwrap(), 8 * 1024_u64.pow(3));
        }
        assert_eq!(normalize_heap_flag("8589934592B"), "8589934592");
        for overflow in ["17179869184GB", "17592186044416mb", "18014398509481984k"] {
            assert!(compute_memory_budget(overflow).is_err(), "{overflow}");
        }
    }

    #[test]
    fn validate_install_dir_checks_required_connectors_with_setup_hint() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("lib")).unwrap();
        fs::create_dir_all(dir.path().join("plugin/memory")).unwrap();

        let cfg = TrinoConfig::new(dir.path(), "2GB")
            .with_required_connectors(["memory", "tpch"])
            .with_setup_hint("run download_trino.sh");
        let err = validate_install_dir(&cfg).unwrap_err().to_string();
        assert!(
            err.contains("tpch") && err.contains("download_trino.sh"),
            "{err}"
        );

        fs::create_dir_all(dir.path().join("plugin/tpch")).unwrap();
        assert!(validate_install_dir(&cfg).is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn validate_java_candidate_checks_minimum_major_and_nonzero_exit() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let ok_java = dir.path().join("java26");
        fs::write(
            &ok_java,
            "#!/bin/sh\nprintf 'openjdk version \"26.0.1\"\\n' >&2\n",
        )
        .unwrap();
        fs::set_permissions(&ok_java, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(
            validate_java_candidate(ok_java.clone(), 25, "TEST")
                .await
                .is_ok()
        );
        let err = validate_java_candidate(ok_java, 27, "TEST")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("Java 26") && err.contains("Java 27+"), "{err}");

        let fail_java = dir.path().join("java_fail");
        fs::write(&fail_java, "#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(&fail_java, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(
            validate_java_candidate(fail_java, 25, "TEST")
                .await
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn retire_after_timeout_kills_owned_child_and_is_noop_for_external() {
        let run_dir = tempfile::tempdir().unwrap();
        let child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut owned = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
            lifecycle: ManagedTrinoLifecycle::Ephemeral(EphemeralJvm {
                child: Some(child),
                _run_dir: run_dir,
            }),
            client: None,
        };
        assert!(owned.started_process());
        owned.retire_after_timeout();
        assert!(!owned.started_process());

        let mut external = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
            lifecycle: ManagedTrinoLifecycle::External,
            client: None,
        };
        assert!(!external.started_process());
        external.retire_after_timeout();
        assert!(!external.started_process());
    }
}
