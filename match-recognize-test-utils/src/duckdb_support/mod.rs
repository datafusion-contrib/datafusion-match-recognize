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

//! Persistent native DuckDB subprocess transport shared by `matchtool` and SQLTests.

use crate::tpc_data::{
    TpcDataset, tpc_table_paths, workspace_root, workspace_tpc_data_path,
};
use anyhow::{Context, Result};
use base64::Engine as _;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::record_batch::RecordBatch;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

/// Newline-delimited JSON subprocess handle to `duckdb_worker.py`.
pub struct DuckDbWorker {
    child: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
    alive: bool,
}

/// Reply payload emitted by `duckdb_worker.py`.
#[derive(Debug, Deserialize)]
pub struct DuckDbResponse {
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub elapsed_ns: u64,
    #[serde(default)]
    pub has_result: bool,
    pub row_count: Option<usize>,
    pub columns: Option<Vec<String>>,
    pub column_types: Option<Vec<String>>,
    pub ipc_base64: Option<String>,
    pub explain_output: Option<String>,
    pub version: Option<String>,
    pub source_id: Option<String>,
}

/// Outcome of a timed query sent to a [`DuckDbWorker`].
#[derive(Debug)]
pub enum DuckDbQueryOutcome {
    /// The worker completed or returned a DuckDB SQL error.
    Response(DuckDbResponse),
    /// The query exceeded its deadline (via worker interrupt or hard kill).
    /// Check [`DuckDbWorker::is_alive`] before reusing the worker.
    TimedOut,
}

/// Build the table-name to Parquet-path mapping for a local TPC dataset.
pub fn tpc_parquet_tables(
    dataset: TpcDataset,
    scale_factor: f64,
) -> BTreeMap<&'static str, PathBuf> {
    let data_dir = workspace_tpc_data_path(dataset, scale_factor);
    tpc_table_paths(dataset, &data_dir).collect()
}

/// Decode a base64-encoded Arrow IPC stream emitted by `duckdb_worker.py`.
pub fn decode_arrow_ipc_stream(
    ipc_base64: &str,
) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    let bytes = base64::engine::general_purpose::STANDARD.decode(ipc_base64)?;
    let reader = StreamReader::try_new(Cursor::new(bytes), None)?;
    let schema = reader.schema();
    let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((schema, batches))
}

impl DuckDbWorker {
    /// Start a new Python DuckDB worker process.
    pub fn spawn() -> Result<Self> {
        let python = std::env::var_os("DUCKDB_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_root().join("target/duckdb/venv/bin/python"));
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src/duckdb_support/duckdb_worker.py");
        let mut child = Command::new(&python)
            .arg("-u")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "Starting DuckDB with {}. Run bash ci/scripts/setup_duckdb.sh, or set DUCKDB_PYTHON to an interpreter with native DuckDB MATCH_RECOGNIZE and PyArrow",
                    python.display()
                )
            })?;
        Ok(Self {
            input: child.stdin.take().context("DuckDB stdin was not piped")?,
            output: BufReader::new(
                child.stdout.take().context("DuckDB stdout was not piped")?,
            )
            .lines(),
            child,
            alive: true,
        })
    }

    /// True while the subprocess pipe is synchronized and safe to reuse.
    pub fn is_alive(&self) -> bool {
        self.alive
    }

    /// Send one JSON request and wait for the single-line JSON reply.
    pub async fn request(&mut self, request: &Value) -> Result<DuckDbResponse> {
        let mut message = serde_json::to_vec(request)?;
        message.push(b'\n');
        let result: Result<DuckDbResponse> = async {
            self.input.write_all(&message).await?;
            self.input.flush().await?;
            let line = self
                .output
                .next_line()
                .await?
                .context("DuckDB worker exited before responding; see its stderr")?;
            serde_json::from_str(&line).context("Invalid DuckDB worker response")
        }
        .await;
        if result.is_err() {
            self.alive = false;
        }
        result
    }

    /// Configure threads, verify `MATCH_RECOGNIZE`, and bind Parquet table views.
    pub async fn setup(
        &mut self,
        tables: &BTreeMap<&str, PathBuf>,
        threads: usize,
    ) -> Result<DuckDbResponse> {
        self.configure("setup", tables, threads).await
    }

    /// Open a fresh in-memory connection in this worker and re-apply setup.
    pub async fn reset(
        &mut self,
        tables: &BTreeMap<&str, PathBuf>,
        threads: usize,
    ) -> Result<DuckDbResponse> {
        self.configure("reset", tables, threads).await
    }

    async fn configure(
        &mut self,
        op: &str,
        tables: &BTreeMap<&str, PathBuf>,
        threads: usize,
    ) -> Result<DuckDbResponse> {
        let response = match tokio::time::timeout(
            Duration::from_secs(60),
            self.request(&json!({"op": op, "tables": tables, "threads": threads})),
        )
        .await
        {
            Ok(Ok(response)) => response,
            Ok(Err(error)) => {
                self.kill().await;
                return Err(error);
            }
            Err(_) => {
                self.kill().await;
                anyhow::bail!("DuckDB {op} timed out");
            }
        };
        anyhow::ensure!(
            response.ok,
            "DuckDB {op} failed: {}",
            response.error.unwrap_or_default()
        );
        Ok(response)
    }

    /// Execute one SQL query with an optional soft interrupt and hard process deadline.
    pub async fn query_with_timeout(
        &mut self,
        sql: &str,
        mode: &str,
        timeout: Option<Duration>,
    ) -> Result<DuckDbQueryOutcome> {
        let request = json!({
            "op": "query",
            "sql": sql,
            "mode": mode,
            "timeout_seconds": timeout.map(|t| t.as_secs_f64()),
        });
        // The worker first interrupts the native query. A hard deadline also bounds
        // a stuck native call, retaining five seconds for interrupt/response delivery.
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
        } else {
            Ok(DuckDbQueryOutcome::Response(response))
        }
    }

    /// Rebind one Parquet-backed view in the live DuckDB session.
    pub async fn rebind_table(&mut self, table: &str, path: &Path) -> Result<()> {
        let path_str = path.to_str().context("non-UTF-8 Parquet path for DuckDB")?;
        let response = self
            .request(&json!({"op": "rebind_table", "name": table, "path": path_str}))
            .await?;
        anyhow::ensure!(
            response.ok,
            "DuckDB rebind_table failed: {}",
            response.error.unwrap_or_default()
        );
        Ok(())
    }

    /// Forcefully terminate the worker process after an unrecoverable failure.
    pub async fn kill(&mut self) {
        self.alive = false;
        let _ = self.child.kill().await;
    }

    /// Close stdin so the worker closes its DuckDB connection cleanly before exit.
    pub async fn close(self) -> std::io::Result<std::process::ExitStatus> {
        // EOF closes the in-memory connection and its native resources normally.
        let Self {
            mut child, input, ..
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

    #[tokio::test]
    async fn cleanup_delivers_eof_instead_of_killing_a_responsive_worker() -> Result<()> {
        let mut child = Command::new("python3")
            .args(["-c", "import sys; sys.stdin.read()"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let worker = DuckDbWorker {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()).lines(),
            child,
            alive: true,
        };
        assert!(worker.is_alive());
        assert!(worker.close().await?.success());
        Ok(())
    }
}
