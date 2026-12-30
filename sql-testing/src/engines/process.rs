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

//! Persistent newline-delimited JSON subprocess worker transport, embedded
//! `worker_common.py` materialization, and recursive descendant cleanup.

use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use datafusion::common::{Result, exec_datafusion_err, exec_err};
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::TempDir;

/// Embedded `worker_common.py` source materialized alongside custom Python
/// workers so git-checked-out crates never depend on `CARGO_MANIFEST_DIR`.
const WORKER_COMMON_PY: &str = include_str!("worker_common.py");

/// Materialize an embedded Python script (plus `worker_common.py`) into a fresh
/// temporary directory that stays alive for the returned [`TempDir`]'s lifetime.
fn materialize_python_worker(
    script_name: &str,
    script_source: &str,
) -> Result<(TempDir, PathBuf)> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("worker_common.py"), WORKER_COMMON_PY)?;
    let script_path = dir.path().join(script_name);
    fs::write(&script_path, script_source)?;
    Ok((dir, script_path))
}

/// Resolve a Python interpreter: `env_var` override → `venv_python` → optional
/// system `"python3"` fallback.
pub fn resolve_python_bin(
    env_var: Option<&str>,
    venv_python: Option<&Path>,
    allow_system_fallback: bool,
) -> Result<PathBuf> {
    if let Some(var) = env_var
        && let Some(raw) = std::env::var_os(var).filter(|v| !v.is_empty())
    {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Ok(path);
        }
        return exec_err!("{var} not found at {}", path.display());
    }
    if let Some(venv) = venv_python
        && venv.is_file()
    {
        return Ok(venv.to_path_buf());
    }
    if allow_system_fallback {
        return Ok(PathBuf::from("python3"));
    }
    match venv_python {
        Some(venv) => exec_err!(
            "Python virtualenv interpreter not found at {}",
            venv.display()
        ),
        None => exec_err!("No Python interpreter configured for external engine worker"),
    }
}

/// JSON-line response emitted by external Python engine workers.
#[derive(Debug, Deserialize)]
pub struct WorkerResp {
    /// Whether the operation succeeded.
    pub ok: bool,
    /// True when the query was aborted due to timeout.
    #[serde(default)]
    pub timed_out: bool,
    /// True when the engine reported out-of-memory exhaustion.
    #[serde(default)]
    pub oom: bool,
    /// Optional error message when `ok == false`.
    pub error: Option<String>,
    /// Reported engine version string (populated on `{"op": "version"}`).
    pub version: Option<String>,
    /// Returned column names.
    pub columns: Option<Vec<String>>,
    /// Returned text-formatted rows (`None` = SQL `NULL`).
    pub rows: Option<Vec<Vec<Option<String>>>>,
    /// Total observed row count (valid even when `return_rows == false`).
    pub row_count: Option<usize>,
    /// In-engine execution duration in nanoseconds.
    pub elapsed_nanos: Option<u64>,
}

impl WorkerResp {
    /// Require `self.ok == true`, returning an error prefixed with `display_name`.
    pub fn check_ok(self, display_name: &str) -> Result<Self> {
        if !self.ok {
            return exec_err!(
                "{display_name} error: {}",
                self.error.unwrap_or_else(|| "unknown".to_string())
            );
        }
        Ok(self)
    }

    /// Convert into `(EngineQueryResult, row_count)`.
    pub fn into_query_result(self) -> (crate::compare::EngineQueryResult, usize) {
        let rows = self.rows.unwrap_or_default();
        let row_count = self.row_count.unwrap_or(rows.len());
        (
            crate::compare::EngineQueryResult {
                columns: self.columns.unwrap_or_default(),
                rows,
                elapsed: Duration::from_nanos(self.elapsed_nanos.unwrap_or(0)),
            },
            row_count,
        )
    }
}

/// Configuration for spawning a persistent [`JsonLineWorker`].
#[derive(Debug, Clone)]
pub struct JsonLineWorkerConfig {
    /// Short identifier used in error messages (e.g., `"duckdb"`, `"sqlite"`).
    pub tag: String,
    /// Human-readable engine name (e.g., `"DuckDB"`).
    pub display_name: String,
    /// Fallback version string if the worker omits `version`.
    pub default_version: String,
    /// Request JSON key carrying the query text (e.g., `"sql"`).
    pub query_field: String,
    /// Python interpreter path.
    pub python_bin: PathBuf,
    /// Worker script path.
    pub script_path: PathBuf,
    /// Extra command-line arguments passed to the worker script.
    pub args: Vec<OsString>,
    /// Optional extra directory prepended to `PYTHONPATH` (e.g. materialized `worker_common.py`).
    pub pythonpath_prefix: Option<PathBuf>,
    /// Graceful shutdown wait duration on [`Drop`] before killing descendants (default 10s).
    pub drop_timeout: Duration,
}

/// Persistent newline-delimited JSON subprocess worker with graceful EOF
/// shutdown and recursive descendant cleanup on [`Drop`].
pub struct JsonLineWorker {
    tag: String,
    display_name: String,
    query_field: String,
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    version: String,
    drop_timeout: Duration,
    _materialized_dir: Option<TempDir>,
}

impl JsonLineWorker {
    /// Spawn a worker described by `cfg` and immediately query `{"op": "version"}`.
    pub fn spawn(cfg: JsonLineWorkerConfig) -> Result<Self> {
        Self::spawn_internal(cfg, None)
    }

    /// Materialize an embedded script (alongside `worker_common.py`) and spawn it.
    pub fn spawn_embedded(
        mut cfg: JsonLineWorkerConfig,
        script_name: &str,
        script_source: &str,
    ) -> Result<Self> {
        let (dir, script_path) = materialize_python_worker(script_name, script_source)?;
        cfg.script_path = script_path;
        cfg.pythonpath_prefix = Some(dir.path().to_path_buf());
        Self::spawn_internal(cfg, Some(dir))
    }

    fn spawn_internal(
        cfg: JsonLineWorkerConfig,
        materialized_dir: Option<TempDir>,
    ) -> Result<Self> {
        if !cfg.script_path.is_file() {
            return exec_err!("worker script not found at {}", cfg.script_path.display());
        }

        let mut cmd = Command::new(&cfg.python_bin);
        cmd.arg("-u")
            .arg(&cfg.script_path)
            .args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(prefix) = &cfg.pythonpath_prefix {
            let mut paths = vec![prefix.clone()];
            if let Some(existing) = std::env::var_os("PYTHONPATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PYTHONPATH", joined);
            }
        }

        let mut child = cmd.spawn().map_err(|e| {
            exec_datafusion_err!("failed to spawn {} worker: {e}", cfg.tag)
        })?;

        let stdin =
            BufWriter::new(child.stdin.take().ok_or_else(|| {
                exec_datafusion_err!("{} worker stdin missing", cfg.tag)
            })?);
        let stdout =
            BufReader::new(child.stdout.take().ok_or_else(|| {
                exec_datafusion_err!("{} worker stdout missing", cfg.tag)
            })?);

        let mut worker = Self {
            tag: cfg.tag,
            display_name: cfg.display_name,
            query_field: cfg.query_field,
            child,
            stdin: Some(stdin),
            stdout,
            version: String::new(),
            drop_timeout: cfg.drop_timeout,
            _materialized_dir: materialized_dir,
        };
        let resp = worker.rpc(&json!({"op": "version"}))?;
        worker.version = resp.version.unwrap_or(cfg.default_version);
        Ok(worker)
    }

    /// Reported engine version string.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// OS process ID of the worker subprocess (usable with [`crate::perf::ProcessInstrCounter::start_pid`]).
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Send one JSON request and decode the raw [`WorkerResp`].
    pub fn rpc_raw(&mut self, req: &Value) -> Result<WorkerResp> {
        let line = serde_json::to_string(req)
            .map_err(|e| exec_datafusion_err!("{} serialize error: {e}", self.tag))?;
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| exec_datafusion_err!("{} worker stdin closed", self.tag))?;
        writeln!(stdin, "{line}")
            .and_then(|_| stdin.flush())
            .map_err(|e| exec_datafusion_err!("{} write error: {e}", self.tag))?;

        let mut resp_line = String::new();
        let n = self
            .stdout
            .read_line(&mut resp_line)
            .map_err(|e| exec_datafusion_err!("{} read error: {e}", self.tag))?;
        if n == 0 {
            return exec_err!("{} worker exited unexpectedly", self.tag);
        }
        serde_json::from_str(&resp_line)
            .map_err(|e| exec_datafusion_err!("{} JSON parse error: {e}", self.tag))
    }

    /// Send one JSON request and require `resp.ok == true`.
    pub fn rpc(&mut self, req: &Value) -> Result<WorkerResp> {
        let name = self.display_name.clone();
        self.rpc_raw(req)?.check_ok(&name)
    }

    /// Send `{"op": "reset"}`.
    pub fn reset(&mut self) -> Result<()> {
        self.rpc(&json!({"op": "reset"}))?;
        Ok(())
    }

    /// Execute one or more setup/DDL statements via `{"op": "exec", "statements": ...}`.
    pub fn exec_statements(&mut self, statements: &[String]) -> Result<()> {
        self.rpc(&json!({"op": "exec", "statements": statements}))?;
        Ok(())
    }

    /// Execute one query and return all rows + in-engine latency.
    pub fn execute(&mut self, query: &str) -> Result<crate::compare::EngineQueryResult> {
        let mut req = json!({"op": "query"});
        req[&self.query_field] = Value::String(query.to_string());
        Ok(self.rpc(&req)?.into_query_result().0)
    }

    /// Execute one query with optional row retention and per-query timeout.
    pub fn execute_with_options(
        &mut self,
        query: &str,
        return_rows: bool,
        timeout_ms: Option<u64>,
    ) -> Result<crate::compare::EngineExecOutcome> {
        let mut req = json!({
            "op": "query",
            "return_rows": return_rows,
            "timeout_ms": timeout_ms.unwrap_or(0),
        });
        req[&self.query_field] = Value::String(query.to_string());
        let resp = self.rpc_raw(&req)?;
        if resp.timed_out {
            return Ok(crate::compare::EngineExecOutcome::TimedOut);
        }
        if resp.oom {
            return Ok(crate::compare::EngineExecOutcome::Oom);
        }
        let name = self.display_name.clone();
        let (result, row_count) = resp.check_ok(&name)?.into_query_result();
        Ok(crate::compare::EngineExecOutcome::Completed { result, row_count })
    }
}

/// Forward the standard [`JsonLineWorker`] methods (`version`, `pid`, `reset`,
/// `exec_statements`, `execute`, `execute_with_options`) on a wrapper struct
/// holding a `worker: JsonLineWorker` field.
#[macro_export]
macro_rules! delegate_json_line_worker {
    ($ty:ty) => {
        impl $ty {
            /// Return the reported engine version string.
            pub fn version(&self) -> &str {
                self.worker.version()
            }

            /// Return the OS process ID of the persistent worker subprocess.
            pub fn pid(&self) -> u32 {
                self.worker.pid()
            }

            /// Reset the engine worker to a fresh state.
            pub fn reset(&mut self) -> ::datafusion::common::Result<()> {
                self.worker.reset()
            }

            /// Execute one or more DDL/DML statements.
            pub fn exec_statements(
                &mut self,
                statements: &[String],
            ) -> ::datafusion::common::Result<()> {
                self.worker.exec_statements(statements)
            }

            /// Execute one query and return rows + in-engine elapsed latency.
            pub fn execute(
                &mut self,
                query: &str,
            ) -> ::datafusion::common::Result<$crate::compare::EngineQueryResult> {
                self.worker.execute(query)
            }

            /// Execute one query with optional row return and per-query timeout.
            pub fn execute_with_options(
                &mut self,
                query: &str,
                return_rows: bool,
                timeout_ms: Option<u64>,
            ) -> ::datafusion::common::Result<$crate::compare::EngineExecOutcome> {
                self.worker
                    .execute_with_options(query, return_rows, timeout_ms)
            }
        }
    };
}

#[cfg(target_os = "linux")]
fn collect_descendant_pids(root_pid: u32) -> Vec<u32> {
    let mut descendants = Vec::new();
    let mut stack = vec![root_pid];
    while let Some(pid) = stack.pop() {
        let Ok(tasks) = fs::read_dir(format!("/proc/{pid}/task")) else {
            continue;
        };
        for entry in tasks.flatten() {
            let Ok(children) = fs::read_to_string(entry.path().join("children")) else {
                continue;
            };
            for token in children.split_whitespace() {
                if let Ok(child_pid) = token.parse::<u32>()
                    && child_pid != root_pid
                    && !descendants.contains(&child_pid)
                {
                    descendants.push(child_pid);
                    stack.push(child_pid);
                }
            }
        }
    }
    descendants
}

/// Terminate all descendant processes of `root_pid` (leaves before parents on
/// Linux) so orphaned child daemons cannot leak after a worker hang.
#[cfg(target_os = "linux")]
pub fn kill_descendant_processes(root_pid: u32) {
    let mut descendants = collect_descendant_pids(root_pid);
    if descendants.is_empty() {
        return;
    }
    descendants.reverse();
    let mut cmd = Command::new("kill");
    cmd.arg("-KILL");
    for pid in descendants {
        cmd.arg(pid.to_string());
    }
    let _ = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Terminate descendant processes of `root_pid` via `pkill -KILL -P` on
/// non-Linux Unix systems.
#[cfg(all(unix, not(target_os = "linux")))]
pub fn kill_descendant_processes(root_pid: u32) {
    let _ = Command::new("pkill")
        .args(["-KILL", "-P", &root_pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// No-op descendant cleanup stub on non-Unix platforms.
#[cfg(not(unix))]
pub fn kill_descendant_processes(_root_pid: u32) {}

impl Drop for JsonLineWorker {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.flush();
        }
        let deadline = Instant::now() + self.drop_timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(25));
                }
                Ok(None) | Err(_) => break,
            }
        }
        kill_descendant_processes(self.child.id());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_python_with_fallback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let ok = dir.path().join("python");
        let missing = dir.path().join("missing");
        fs::write(&ok, b"")?;
        assert_eq!(resolve_python_bin(None, Some(&ok), false)?, ok);
        assert_eq!(
            resolve_python_bin(None, Some(&missing), true)?,
            Path::new("python3")
        );
        assert!(resolve_python_bin(None, Some(&missing), false).is_err());
        Ok(())
    }
}
