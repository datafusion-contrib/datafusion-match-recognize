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

//! Unified persistent DuckDB subprocess worker using Arrow IPC over base64 in
//! `full` mode and row counting without serialization in `benchmark` mode.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use base64::Engine as _;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, exec_datafusion_err, exec_err};
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::compare::{EngineExecOutcome, EngineQueryResult, batches_to_text_rows};

/// Embedded unified `duckdb_worker.py` script.
pub const DUCKDB_WORKER_PY: &str = include_str!("duckdb_worker.py");

fn materialize_duckdb_worker() -> Result<(TempDir, PathBuf)> {
    let dir = tempfile::tempdir()?;
    let script_path = dir.path().join("duckdb_worker.py");
    std::fs::write(&script_path, DUCKDB_WORKER_PY)?;
    Ok((dir, script_path))
}

/// Configuration for spawning and initializing a [`ManagedDuckDb`] session.
#[derive(Debug, Clone)]
pub struct DuckDbConfig {
    /// Python interpreter with `duckdb` and `pyarrow` installed.
    pub python_bin: PathBuf,
    /// DuckDB worker thread count (`SET threads = ...`).
    pub threads: usize,
    /// Optional `SET memory_limit = ...` (e.g., `"5GB"`).
    pub memory_limit: Option<String>,
    /// Optional `SET max_temp_directory_size = ...` (e.g., `"2GB"`).
    pub max_temp_size: Option<String>,
    /// Ordered initialization statements (e.g., `SET ...` or `LOAD ...`).
    pub init_sql: Vec<String>,
    /// Optional capability probe SQL run once on setup (e.g., a `MATCH_RECOGNIZE` smoke query).
    pub verify_sql: Option<String>,
    /// Route queries directly through `connection.execute()` instead of the
    /// lazy `connection.sql()` relation API. Needed for DuckDB extensions
    /// whose grammar or table-function rewrites cannot be double-bound by the
    /// relation wrapper. Defaults to `false`.
    pub use_execute_api: bool,
    /// Initial Parquet-backed views (`table_name -> parquet_path`).
    pub tables: BTreeMap<String, PathBuf>,
}

impl DuckDbConfig {
    /// Create a minimal configuration for `python_bin` with `threads` threads.
    pub fn new(python_bin: impl Into<PathBuf>, threads: usize) -> Self {
        Self {
            python_bin: python_bin.into(),
            threads: threads.max(1),
            memory_limit: None,
            max_temp_size: None,
            init_sql: Vec::new(),
            verify_sql: None,
            use_execute_api: false,
            tables: BTreeMap::new(),
        }
    }
}

/// Execution mode for [`ManagedDuckDb::query`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuckDbQueryMode {
    /// Drain Arrow reader counting rows without IPC serialization.
    Benchmark,
    /// Drain Arrow reader and return lossless Arrow IPC over base64.
    Full,
    /// Run `EXPLAIN <sql>` and return formatted plan text.
    Explain,
    /// Run `EXPLAIN ANALYZE <sql>` and return formatted plan text.
    Analyze,
}

impl DuckDbQueryMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Benchmark => "benchmark",
            Self::Full => "full",
            Self::Explain => "explain",
            Self::Analyze => "analyze",
        }
    }
}

/// Reply payload emitted by `duckdb_worker.py`.
#[derive(Debug, Deserialize)]
pub struct DuckDbResponse {
    /// Whether execution succeeded.
    pub ok: bool,
    /// Error message when `ok == false`.
    #[serde(default)]
    pub error: Option<String>,
    /// True when aborted via timeout interrupt.
    #[serde(default)]
    pub timed_out: bool,
    /// True when DuckDB raised an out-of-memory error.
    #[serde(default)]
    pub oom: bool,
    /// Execution time in nanoseconds (excluding IPC/JSON transport).
    #[serde(default)]
    pub elapsed_ns: u64,
    /// Whether the statement produced a result relation.
    #[serde(default)]
    pub has_result: bool,
    /// Total observed row count.
    pub row_count: Option<usize>,
    /// Column names in `full` mode.
    pub columns: Option<Vec<String>>,
    /// DuckDB column type strings in `full` mode.
    pub column_types: Option<Vec<String>>,
    /// Base64-encoded Arrow IPC stream in `full` mode.
    pub ipc_base64: Option<String>,
    /// Formatted `EXPLAIN` / `EXPLAIN ANALYZE` plan text.
    pub explain_output: Option<String>,
    /// Reported DuckDB Python package version.
    pub version: Option<String>,
    /// Reported DuckDB `pragma_version()` source commit hash.
    pub source_id: Option<String>,
}

/// Outcome of a timed query sent to [`ManagedDuckDb`].
#[derive(Debug)]
pub enum DuckDbQueryOutcome {
    /// Worker completed or returned a SQL error.
    Response(DuckDbResponse),
    /// Query exceeded its timeout (check [`ManagedDuckDb::is_alive`] before reuse).
    TimedOut,
    /// DuckDB hit its configured memory ceiling.
    Oom,
}

/// Decode a base64-encoded Arrow IPC stream emitted by `duckdb_worker.py`.
pub fn decode_arrow_ipc_stream(
    ipc_base64: &str,
) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(ipc_base64)
        .map_err(|e| exec_datafusion_err!("invalid base64 Arrow IPC payload: {e}"))?;
    let reader = StreamReader::try_new(Cursor::new(bytes), None)?;
    let schema = reader.schema();
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((schema, batches))
}

/// Persistent async DuckDB subprocess worker backed by embedded `duckdb_worker.py`.
pub struct ManagedDuckDb {
    child: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
    alive: bool,
    version: String,
    source_id: Option<String>,
    _script_dir: TempDir,
}

impl ManagedDuckDb {
    /// Spawn a new DuckDB worker and run initial [`DuckDbConfig`] setup.
    pub async fn start(cfg: &DuckDbConfig) -> Result<Self> {
        let mut worker = Self::spawn(&cfg.python_bin)?;
        let resp = worker.setup(cfg).await?;
        worker.version = resp.version.unwrap_or_else(|| "DuckDB".to_string());
        worker.source_id = resp.source_id;
        Ok(worker)
    }

    /// Spawn a raw worker process without running `setup` yet.
    pub fn spawn(python_bin: &Path) -> Result<Self> {
        let (script_dir, script_path) = materialize_duckdb_worker()?;
        let mut child = Command::new(python_bin)
            .arg("-u")
            .arg(&script_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                exec_datafusion_err!(
                    "starting DuckDB worker with {}: {e}",
                    python_bin.display()
                )
            })?;
        let input = child
            .stdin
            .take()
            .ok_or_else(|| exec_datafusion_err!("DuckDB stdin was not piped"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| exec_datafusion_err!("DuckDB stdout was not piped"))?;
        Ok(Self {
            child,
            input,
            output: BufReader::new(stdout).lines(),
            alive: true,
            version: String::new(),
            source_id: None,
            _script_dir: script_dir,
        })
    }

    /// True while the subprocess pipe is synchronized and safe to reuse.
    pub fn is_alive(&self) -> bool {
        self.alive
    }

    /// OS PID of the Python worker subprocess (for [`crate::perf::ProcessInstrCounter::start_pid`]).
    pub fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    /// Reported DuckDB version string.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Reported DuckDB `source_id` from `pragma_version()`.
    pub fn source_id(&self) -> Option<&str> {
        self.source_id.as_deref()
    }

    /// Send one JSON request and wait for the single-line JSON reply.
    pub async fn request(&mut self, request: &Value) -> Result<DuckDbResponse> {
        let mut message = serde_json::to_vec(request)
            .map_err(|e| exec_datafusion_err!("serialize DuckDB request: {e}"))?;
        message.push(b'\n');
        let result: Result<DuckDbResponse> = async {
            self.input.write_all(&message).await?;
            self.input.flush().await?;
            let line = self.output.next_line().await?.ok_or_else(|| {
                exec_datafusion_err!(
                    "DuckDB worker exited before responding; see its stderr"
                )
            })?;
            serde_json::from_str(&line)
                .map_err(|e| exec_datafusion_err!("invalid DuckDB worker response: {e}"))
        }
        .await;
        if result.is_err() {
            self.alive = false;
        }
        result
    }

    /// Configure threads, memory limits, init SQL, capability probe, and Parquet views.
    pub async fn setup(&mut self, cfg: &DuckDbConfig) -> Result<DuckDbResponse> {
        self.configure("setup", cfg).await
    }

    /// Reopen a fresh in-memory DuckDB connection and re-apply `cfg`.
    pub async fn reset(&mut self, cfg: &DuckDbConfig) -> Result<DuckDbResponse> {
        self.configure("reset", cfg).await
    }

    /// Reset the live DuckDB session when healthy, or respawn a fresh worker
    /// process and re-apply `cfg` if the subprocess exited or lost sync.
    ///
    /// Logical setup/SQL errors on a still-live worker are returned immediately
    /// without respawning.
    pub async fn reset_or_restart(
        &mut self,
        cfg: &DuckDbConfig,
    ) -> Result<DuckDbResponse> {
        if self.is_alive() {
            match self.reset(cfg).await {
                Ok(resp) => return Ok(resp),
                Err(err) if self.is_alive() => return Err(err),
                Err(_) => {}
            }
        }
        let mut fresh = Self::spawn(&cfg.python_bin)?;
        let resp = fresh.setup(cfg).await?;
        fresh.version = resp.version.clone().unwrap_or_else(|| "DuckDB".to_string());
        fresh.source_id = resp.source_id.clone();
        *self = fresh;
        Ok(resp)
    }

    /// Execute one SQL query and return all rows + elapsed latency.
    pub async fn execute(&mut self, sql: &str) -> Result<EngineQueryResult> {
        match self.execute_with_options(sql, true, None).await? {
            EngineExecOutcome::Completed { result, .. } => Ok(result),
            EngineExecOutcome::TimedOut => exec_err!("DuckDB query timed out"),
            EngineExecOutcome::Oom => exec_err!("DuckDB query ran out of memory"),
        }
    }

    /// Execute one SQL query with optional row retention and timeout, matching
    /// `ManagedPostgres::execute_with_options`.
    pub async fn execute_with_options(
        &mut self,
        sql: &str,
        return_rows: bool,
        timeout_ms: Option<u64>,
    ) -> Result<EngineExecOutcome> {
        let mode = if return_rows {
            DuckDbQueryMode::Full
        } else {
            DuckDbQueryMode::Benchmark
        };
        let timeout = timeout_ms.filter(|&ms| ms > 0).map(Duration::from_millis);
        let resp = match self.query(sql, mode, timeout).await? {
            DuckDbQueryOutcome::Response(resp) => resp,
            DuckDbQueryOutcome::TimedOut => return Ok(EngineExecOutcome::TimedOut),
            DuckDbQueryOutcome::Oom => return Ok(EngineExecOutcome::Oom),
        };
        if !resp.ok {
            return exec_err!(
                "DuckDB SQL error: {}",
                resp.error.unwrap_or_else(|| "unknown error".to_string())
            );
        }
        let elapsed = Duration::from_nanos(resp.elapsed_ns);
        if !return_rows || !resp.has_result {
            let row_count = resp.row_count.unwrap_or(0);
            return Ok(EngineExecOutcome::Completed {
                result: EngineQueryResult {
                    columns: Vec::new(),
                    rows: Vec::new(),
                    elapsed,
                },
                row_count,
            });
        }
        let Some(ipc) = resp.ipc_base64.as_deref() else {
            return exec_err!("DuckDB full-mode response missing ipc_base64");
        };
        let (schema, batches) = decode_arrow_ipc_stream(ipc)?;
        let rows = batches_to_text_rows(&batches)?;
        let row_count = resp.row_count.unwrap_or(rows.len());
        let columns = resp.columns.unwrap_or_else(|| {
            schema.fields().iter().map(|f| f.name().clone()).collect()
        });
        Ok(EngineExecOutcome::Completed {
            result: EngineQueryResult {
                columns,
                rows,
                elapsed,
            },
            row_count,
        })
    }

    async fn configure(
        &mut self,
        op: &str,
        cfg: &DuckDbConfig,
    ) -> Result<DuckDbResponse> {
        let payload = json!({
            "op": op,
            "threads": cfg.threads,
            "memory_limit": cfg.memory_limit,
            "max_temp_size": cfg.max_temp_size,
            "init_sql": cfg.init_sql,
            "verify_sql": cfg.verify_sql,
            "use_execute_api": cfg.use_execute_api,
            "tables": cfg.tables,
        });
        let response =
            match tokio::time::timeout(Duration::from_secs(60), self.request(&payload))
                .await
            {
                Ok(Ok(response)) => response,
                Ok(Err(error)) => {
                    self.kill().await;
                    return Err(error);
                }
                Err(_) => {
                    self.kill().await;
                    return exec_err!("DuckDB {op} timed out");
                }
            };
        if !response.ok {
            return exec_err!(
                "DuckDB {op} failed: {}",
                response.error.unwrap_or_default()
            );
        }
        Ok(response)
    }

    /// Execute one or more DDL/DML statements in the live DuckDB connection,
    /// skipping blank statements.
    pub async fn exec_statements(&mut self, statements: &[String]) -> Result<()> {
        let non_empty: Vec<&str> = statements
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if non_empty.is_empty() {
            return Ok(());
        }
        let resp = self
            .request(&json!({"op": "exec", "statements": non_empty}))
            .await?;
        if !resp.ok {
            return exec_err!("DuckDB exec failed: {}", resp.error.unwrap_or_default());
        }
        Ok(())
    }

    /// Execute one SQL query in `mode` with an optional soft interrupt and +5s hard kill.
    pub async fn query(
        &mut self,
        sql: &str,
        mode: DuckDbQueryMode,
        timeout: Option<Duration>,
    ) -> Result<DuckDbQueryOutcome> {
        let request = json!({
            "op": "query",
            "sql": sql,
            "mode": mode.as_str(),
            "timeout_seconds": timeout.map(|t| t.as_secs_f64()),
        });
        let response = if let Some(timeout) = timeout {
            match tokio::time::timeout(
                timeout.saturating_add(Duration::from_secs(5)),
                self.request(&request),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => {
                    self.kill().await;
                    return Ok(DuckDbQueryOutcome::TimedOut);
                }
            }
        } else {
            self.request(&request).await
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                self.kill().await;
                return Err(error);
            }
        };
        if response.timed_out {
            Ok(DuckDbQueryOutcome::TimedOut)
        } else if response.oom {
            Ok(DuckDbQueryOutcome::Oom)
        } else {
            Ok(DuckDbQueryOutcome::Response(response))
        }
    }

    /// Rebind one Parquet-backed view in the live DuckDB session.
    pub async fn rebind_table(&mut self, table: &str, path: &Path) -> Result<()> {
        let path_str = path
            .to_str()
            .ok_or_else(|| exec_datafusion_err!("non-UTF-8 Parquet path for DuckDB"))?;
        let resp = self
            .request(&json!({"op": "rebind_table", "name": table, "path": path_str}))
            .await?;
        if !resp.ok {
            return exec_err!(
                "DuckDB rebind_table failed: {}",
                resp.error.unwrap_or_default()
            );
        }
        Ok(())
    }

    /// Forcefully kill the worker subprocess.
    pub async fn kill(&mut self) {
        self.alive = false;
        let _ = self.child.kill().await;
    }

    /// Deliver EOF on stdin so DuckDB closes cleanly before exiting.
    pub async fn close(self) -> std::io::Result<std::process::ExitStatus> {
        let Self {
            mut child,
            input,
            _script_dir,
            ..
        } = self;
        drop(input);
        match tokio::time::timeout(Duration::from_secs(2), child.wait()).await {
            Ok(status) => status,
            Err(_) => {
                child.kill().await?;
                child.wait().await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_use_execute_api_to_false() {
        let cfg = DuckDbConfig::new("python3", 4);
        assert!(!cfg.use_execute_api);
        assert_eq!(cfg.threads, 4);
    }
}
