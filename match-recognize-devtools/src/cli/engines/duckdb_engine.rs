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

//! Native DuckDB in an optional Python process, without a second Arrow Rust dependency.

use super::{OutputFormat, collect_record_batches_to_rows};
use crate::cli::results::{CellKind, QueryResult};
use anyhow::{Context, Result};
use match_recognize_test_utils::duckdb_support::{
    DuckDbQueryMode, DuckDbQueryOutcome, ManagedDuckDb, decode_arrow_ipc_stream,
    mr_duckdb_config, spawn_mr_duckdb, tpc_parquet_tables,
};
use match_recognize_test_utils::tpc_data::TpcDataset;
use std::time::Duration;
use tokio::sync::Mutex;

/// Persistent DuckDB session used by the contributor CLI.
pub struct DuckDbEngine {
    worker: Mutex<Option<Box<ManagedDuckDb>>>,
    version: Option<String>,
}

impl Default for DuckDbEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DuckDbEngine {
    /// Construct a session without starting Python or acquiring data.
    pub fn new() -> Self {
        Self {
            worker: Mutex::new(None),
            version: None,
        }
    }

    pub(super) async fn setup(
        &mut self,
        dataset: TpcDataset,
        scale_factor: f64,
        partitions: usize,
    ) -> Result<()> {
        let tables = tpc_parquet_tables(dataset, scale_factor);
        let cfg = mr_duckdb_config(&tables, partitions);
        let mut worker = spawn_mr_duckdb()?;
        let response = worker.setup(&cfg).await?;
        self.version = Some(format!(
            "{} (source {})",
            response.version.context("DuckDB version is missing")?,
            response.source_id.context("DuckDB source ID is missing")?
        ));
        *self.worker.get_mut() = Some(Box::new(worker));
        println!("  DuckDB {}", self.version.as_deref().unwrap());
        Ok(())
    }

    pub(super) async fn execute_query(
        &self,
        sql: &str,
        format: OutputFormat,
        query_name: Option<&str>,
        timeout: Option<Duration>,
    ) -> Result<QueryResult> {
        let mode = match &format {
            OutputFormat::Benchmark => DuckDbQueryMode::Benchmark,
            OutputFormat::FullData => DuckDbQueryMode::Full,
            OutputFormat::Explain { analyze, options } => {
                anyhow::ensure!(
                    !options.uses_native_options(),
                    "PGJSON and native metric selection require DataFusion or Substrait; DuckDB supports text EXPLAIN only"
                );
                if *analyze {
                    DuckDbQueryMode::Analyze
                } else {
                    DuckDbQueryMode::Explain
                }
            }
        };
        let mut session = self.worker.lock().await;
        let worker = session.as_mut().context(
            "DuckDB session is unavailable; rerun the command after a worker failure",
        )?;
        let response = match worker.query(sql, mode, timeout).await {
            Ok(DuckDbQueryOutcome::Response(response)) => response,
            Ok(DuckDbQueryOutcome::TimedOut) => {
                if !worker.is_alive() {
                    *session = None;
                }
                return Ok(QueryResult::new(Duration::MAX).with_query_name(query_name));
            }
            Ok(DuckDbQueryOutcome::Oom) => {
                if !worker.is_alive() {
                    *session = None;
                }
                anyhow::bail!("DuckDB ran out of memory");
            }
            Err(error) => {
                *session = None;
                return Err(error.into());
            }
        };
        anyhow::ensure!(
            response.ok,
            "DuckDB: {}",
            response.error.unwrap_or_default()
        );
        let mut result = QueryResult::new(Duration::from_nanos(response.elapsed_ns))
            .with_query_name(query_name);
        result.row_count = response.row_count;
        result.columns = response.columns;
        result.column_types = response.column_types;
        if let Some(ipc) = response.ipc_base64 {
            let (schema, batches) = decode_arrow_ipc_stream(&ipc)?;
            result.column_kinds = Some(
                schema
                    .fields()
                    .iter()
                    .map(|field| CellKind::from_arrow_type(field.data_type()))
                    .collect(),
            );
            let (rows, kinds) = collect_record_batches_to_rows(&batches).await?;
            result.rows = Some(rows);
            result.cell_kinds = Some(kinds);
        }
        result.explain_output = response.explain_output;
        Ok(result)
    }

    pub(super) async fn rebind_parquet_table(
        &mut self,
        table: &str,
        path: &std::path::Path,
    ) -> Result<()> {
        let mut session = self.worker.lock().await;
        let worker = session.as_mut().context(
            "DuckDB session is unavailable; rerun the command after a worker failure",
        )?;
        let result = worker.rebind_table(table, path).await.map_err(Into::into);
        if !worker.is_alive() {
            *session = None;
        }
        result
    }

    pub(super) fn engine_name(&self) -> &str {
        "DuckDB"
    }

    pub(super) fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    pub(super) async fn cleanup(&mut self) {
        if let Some(worker) = self.worker.get_mut().take() {
            let _ = worker.close().await;
        }
    }
}
