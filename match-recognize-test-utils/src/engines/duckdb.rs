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

//! Runs `MATCH_RECOGNIZE` SQL logic tests against native DuckDB using
//! [`datafusion_sql_testing::slt::duckdb`].

use std::sync::Arc;

use datafusion::common::Result;
use datafusion_sql_testing::slt::TestStats;
use datafusion_sql_testing::slt::duckdb::{DuckDbPool, DuckDbSltDb};
use indicatif::{MultiProgress, ProgressStyle};

use crate::duckdb_support::{mr_duckdb_config, tpc_parquet_tables};
use crate::engines::TestCaseRoots;
use crate::engines::common::{
    SqllogictestFileMode, SqllogictestFileRunInput, finish_suite_result,
    run_sqllogictest_file,
};
use crate::engines::discovery::{TestFile, discover_test_files};
use crate::engines::sqllogic::{result_validator, with_numeric_columns};
use crate::engines::suite::run_test_suite;
use crate::tpc_data::{test_file_tpc_dataset, workspace_root};

const DUCKDB_SETUP_HINT: &str = "Run bash ci/scripts/setup_duckdb.sh, or set DUCKDB_PYTHON to an interpreter with native DuckDB MATCH_RECOGNIZE and PyArrow";

pub async fn run_tests(
    options: &crate::engines::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    env_logger::try_init().ok();

    let test_files = discover_test_files(roots.test_root(), options)?;
    let query_timeout = options.timeout;
    let validator = result_validator(options.exact_numerics);
    let pool = Arc::new(
        DuckDbPool::new(options.test_threads.get()).with_setup_hint(DUCKDB_SETUP_HINT),
    );
    let pool_for_files = Arc::clone(&pool);
    let ws_root = workspace_root();

    let run_single =
        move |test_file: TestFile, mp: MultiProgress, mp_style: ProgressStyle| {
            let pool = Arc::clone(&pool_for_files);
            let ws_root = ws_root.clone();
            with_numeric_columns(async move {
                let dataset =
                    test_file_tpc_dataset(&test_file.path, &test_file.relative_path)?;
                let tables = dataset
                    .map(|dataset| {
                        tpc_parquet_tables(dataset, dataset.default_scale_factor())
                    })
                    .unwrap_or_default();
                let cfg = mr_duckdb_config(&tables, pool.threads_per_worker());
                run_sqllogictest_file(
                    SqllogictestFileRunInput {
                        test_file,
                        mp,
                        mp_style,
                        mode: SqllogictestFileMode::Check,
                        validator,
                    },
                    move |_relative_path, pb| {
                        let pool = Arc::clone(&pool);
                        let cfg = cfg.clone();
                        let ws_root = ws_root.clone();
                        async move {
                            let worker = pool.acquire(&cfg).await?;
                            Ok(DuckDbSltDb::new(worker, pool, query_timeout)
                                .with_workspace_root(ws_root)
                                .with_on_query(move || pb.inc(1)))
                        }
                    },
                )
                .await
            })
        };

    let suite_result = run_test_suite(options, roots, test_files, run_single).await;
    finish_suite_result(suite_result, pool.close_all().await)
}
