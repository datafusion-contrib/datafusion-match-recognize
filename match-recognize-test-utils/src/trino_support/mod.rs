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

//! Shared Trino client, TPC dataset setup, and repository-configured ephemeral
//! JVM / external `TRINO_URI` configuration for `datafusion-match-recognize`
//! tests and tools.

pub mod setup;

use std::path::PathBuf;

pub use datafusion_sql_testing::engines::trino::{
    ManagedTrino, TrinoCollectedRows, TrinoColumn, TrinoConfig, TrinoEndpoint,
    TrinoResponse, TrinoResult, client, create_trino_headers, execute_trino_statement,
    http_client, trino_page_row_count, walk_trino_statement_pages,
};
pub use setup::{quote_trino_identifier, setup_trino_dataset_tables};

use crate::tpc_data::workspace_root;

/// Resolve the unpacked Trino installation directory from `TRINO_INSTALL_DIR`
/// (if set and non-empty), defaulting to `target/trino/install`.
pub fn mr_trino_install_dir() -> PathBuf {
    std::env::var_os("TRINO_INSTALL_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("target/trino/install"))
}

/// Build this workspace's [`TrinoConfig`] requiring `memory`/`tpch`/`tpcds`
/// connectors, configuring `tpch`/`tpcds` catalogs, and honoring `TRINO_URI`.
pub fn mr_trino_config(memory_limit: impl Into<String>) -> TrinoResult<TrinoConfig> {
    TrinoConfig::new(mr_trino_install_dir(), memory_limit)
        .with_required_connectors(["memory", "tpch", "tpcds"])
        .with_extra_catalog("tpch", "connector.name=tpch\ntpch.splits-per-node=4\n")
        .with_extra_catalog("tpcds", "connector.name=tpcds\n")
        .with_setup_hint(
            "Run ./ci/scripts/download_trino.sh, set TRINO_INSTALL_DIR to an unpacked Trino directory, or set TRINO_URI to an existing server",
        )
        .with_external_uri_from_env("TRINO_URI")
}
