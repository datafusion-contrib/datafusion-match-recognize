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

//! File execution, normalization, and re-exports shared by the MR test engines.

pub use super::discovery::{
    TestFile, discover_test_files, discover_test_files_with_filters,
};
use datafusion::common::Result;
pub use datafusion_sql_testing::compare::normalize::{
    format_arrow_day_time_interval, format_arrow_day_time_value,
    format_day_time_interval, format_trino_interval, format_trino_json_value,
    format_trino_timestamp, is_trino_day_time_interval, is_trino_naive_timestamp,
    normalize_number, within_decimal_quantum,
};
pub use datafusion_sql_testing::slt::{
    FileExecutionResult, SltFileMode as SqllogictestFileMode, TestStats,
    finish_suite_result, harness_timeout, record_harness_timeout, run_slt_file,
    scope_harness_timeout, wildcard_column_validator, with_harness_timeout,
};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use sqllogictest::{AsyncDB, Validator};
use std::future::Future;
use std::path::PathBuf;
use std::sync::OnceLock;

/// Lazily computed list of path prefixes that may appear in sqllogictest files
/// for the workspace root directory, ordered from longest to shortest.
static WORKSPACE_ROOT_PATH_PREFIXES: OnceLock<Vec<String>> = OnceLock::new();

fn workspace_root_path_prefixes() -> &'static [String] {
    WORKSPACE_ROOT_PATH_PREFIXES
        .get_or_init(|| {
            datafusion_sql_testing::compare::normalize::workspace_root_prefixes(
                &crate::tpc_data::workspace_root(),
            )
        })
        .as_slice()
}

/// Normalize workspace paths in a string value to `WORKSPACE_ROOT`.
pub fn normalize_workspace_paths(s: &str) -> String {
    datafusion_sql_testing::compare::normalize::normalize_workspace_paths_with_prefixes(
        s,
        workspace_root_path_prefixes(),
    )
}

/// Inputs needed to run one `sqllogictest` file with an `indicatif` progress bar.
pub struct SqllogictestFileRunInput {
    pub test_file: TestFile,
    pub mp: MultiProgress,
    pub mp_style: ProgressStyle,
    pub mode: SqllogictestFileMode,
    pub validator: Validator,
}

/// Run one sqllogictest file through [`run_slt_file`] while tracking per-query
/// progress on an `indicatif` progress bar.
pub async fn run_sqllogictest_file<D, MakeConn, MakeConnFut>(
    input: SqllogictestFileRunInput,
    make_connection: MakeConn,
) -> Result<FileExecutionResult>
where
    D: AsyncDB + 'static,
    MakeConn: Fn(PathBuf, ProgressBar) -> MakeConnFut + Send + Sync + 'static,
    MakeConnFut:
        Future<Output = std::result::Result<D, <D as AsyncDB>::Error>> + Send + 'static,
{
    let SqllogictestFileRunInput {
        test_file,
        mp,
        mp_style,
        mode,
        validator,
    } = input;
    let TestFile {
        path,
        relative_path,
    } = test_file;
    let pb = mp.add(ProgressBar::no_length());
    pb.set_style(mp_style);
    pb.set_message(format!("{relative_path:?}"));

    let pb_for_conn = pb.clone();
    let result = run_slt_file(
        path,
        mode,
        validator,
        wildcard_column_validator,
        move || make_connection(relative_path.clone(), pb_for_conn.clone()),
    )
    .await;

    let executed = pb.position() as usize;
    pb.finish_and_clear();
    result.map(|mut file| {
        if mode == SqllogictestFileMode::Check {
            file.success = executed;
        }
        file
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_path_normalization_has_exact_outputs() {
        let expected = "DataSourceExec: [[WORKSPACE_ROOT/match-recognize-testing-e2e/test_files/shared/data/tpch/sf_0.01/lineitem.parquet]]";
        for prefix in workspace_root_path_prefixes() {
            let input = format!(
                "DataSourceExec: [[{prefix}/match-recognize-testing-e2e/test_files/shared/data/tpch/sf_0.01/lineitem.parquet]]"
            );
            assert_eq!(normalize_workspace_paths(&input), expected, "{prefix}");
        }
        assert_eq!(
            normalize_workspace_paths("/unrelated/input.parquet"),
            "/unrelated/input.parquet"
        );
    }
}
