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

//! Workspace-specific DuckDB configuration and TPC table binding on top of
//! [`datafusion_sql_testing::engines::duckdb`].

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
pub use datafusion_sql_testing::engines::duckdb::{
    DuckDbConfig, DuckDbQueryMode, DuckDbQueryOutcome, DuckDbResponse, ManagedDuckDb,
    decode_arrow_ipc_stream,
};

use crate::tpc_data::{
    TpcDataset, tpc_table_paths, workspace_root, workspace_tpc_data_path,
};

const MR_VERIFY_SQL: &str = "SELECT * FROM (VALUES (1)) t(x) MATCH_RECOGNIZE (MEASURES COUNT(*) AS n PATTERN (A) DEFINE A AS x = 1)";

/// Resolve the Python interpreter used to launch the native DuckDB worker.
pub fn mr_duckdb_python() -> PathBuf {
    std::env::var_os("DUCKDB_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("target/duckdb/venv/bin/python"))
}

/// Build a [`DuckDbConfig`] configured with this workspace's `MATCH_RECOGNIZE`
/// capability probe and Parquet table views.
pub fn mr_duckdb_config(
    tables: &BTreeMap<&str, PathBuf>,
    threads: usize,
) -> DuckDbConfig {
    let mut cfg = DuckDbConfig::new(mr_duckdb_python(), threads);
    cfg.verify_sql = Some(MR_VERIFY_SQL.to_string());
    cfg.tables = tables
        .iter()
        .map(|(&name, path)| (name.to_string(), path.clone()))
        .collect();
    cfg
}

/// Spawn a raw [`ManagedDuckDb`] worker using [`mr_duckdb_python`].
pub fn spawn_mr_duckdb() -> Result<ManagedDuckDb> {
    let python_bin = mr_duckdb_python();
    ManagedDuckDb::spawn(&python_bin).with_context(|| {
        format!(
            "Starting DuckDB with {}. Run bash ci/scripts/setup_duckdb.sh, or set DUCKDB_PYTHON to an interpreter with native DuckDB MATCH_RECOGNIZE and PyArrow",
            python_bin.display()
        )
    })
}

/// Build the table-name to Parquet-path mapping for a local TPC dataset.
pub fn tpc_parquet_tables(
    dataset: TpcDataset,
    scale_factor: f64,
) -> BTreeMap<&'static str, PathBuf> {
    let data_dir = workspace_tpc_data_path(dataset, scale_factor);
    tpc_table_paths(dataset, &data_dir).collect()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[tokio::test]
    async fn cleanup_delivers_eof_instead_of_killing_a_responsive_worker() -> Result<()> {
        let worker = ManagedDuckDb::spawn(Path::new("python3"))?;
        assert!(worker.is_alive());
        assert!(worker.close().await?.success());
        Ok(())
    }
}
