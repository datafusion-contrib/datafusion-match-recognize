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

//! File execution, normalization, and timeout-safe completion shared by the test engines.

pub use super::discovery::{
    TestFile, discover_test_files, discover_test_files_with_filters,
};
use datafusion::common::{DataFusionError, Result};
pub use datafusion_sql_testing::compare::normalize::{
    format_arrow_day_time_interval, format_arrow_day_time_value,
    format_day_time_interval, format_trino_interval, format_trino_json_value,
    format_trino_timestamp, is_trino_day_time_interval, is_trino_naive_timestamp,
    normalize_number, within_decimal_quantum,
};
pub use datafusion_sql_testing::slt::{
    FileExecutionResult, TestStats, harness_timeout, record_harness_timeout,
    scope_harness_timeout, wildcard_column_validator, with_harness_timeout,
};
use datafusion_sqllogictest::value_normalizer;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use sqllogictest::{
    AsyncDB, Injected, MakeConnection, Record, Validator, parse_file,
    update_record_with_output,
};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

fn file_timeout_error(path: &Path, message: String) -> DataFusionError {
    DataFusionError::Execution(format!("Test file {}: {message}", path.display()))
}

/// Lazily computed list of path prefixes that may appear in sqllogictest files
/// for the workspace root directory. The prefixes are ordered from longest to
/// shortest to avoid partial replacements.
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

/// Normalize workspace paths in a string value.
///
/// Replaces any machine-specific workspace root paths with `WORKSPACE_ROOT`
/// so that EXPLAIN plans are portable across different development environments.
pub fn normalize_workspace_paths(s: &str) -> String {
    datafusion_sql_testing::compare::normalize::normalize_workspace_paths_with_prefixes(
        s,
        workspace_root_path_prefixes(),
    )
}

/// How to run a sqllogictest file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqllogictestFileMode {
    Check,
    Complete,
}

/// Inputs needed to run one `sqllogictest` file.
pub struct SqllogictestFileRunInput {
    pub test_file: TestFile,
    pub mp: MultiProgress,
    pub mp_style: ProgressStyle,
    pub mode: SqllogictestFileMode,
    pub validator: Validator,
}

/// Run one sqllogictest file through a configured engine connection factory.
///
/// All `.slt` engines share this helper for progress reporting, timeout-aware
/// execution via vanilla `sqllogictest::Runner`, validation, and atomic `--complete`.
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
    let path = path.canonicalize()?;
    let pb = mp.add(ProgressBar::no_length());
    pb.set_style(mp_style);
    pb.set_message(format!("{relative_path:?}"));

    let mut runner = sqllogictest::Runner::new({
        let relative_path = relative_path.clone();
        let pb = pb.clone();
        move || make_connection(relative_path.clone(), pb.clone())
    });

    let result = scope_harness_timeout(async {
        match mode {
            SqllogictestFileMode::Check => {
                runner.with_column_validator(wildcard_column_validator);
                runner.with_normalizer(value_normalizer);
                runner.with_validator(validator);
                let run_result = runner.run_file_async(&path).await;
                if let Some(message) = harness_timeout() {
                    return Err(file_timeout_error(&path, message));
                }
                let executed = pb.position() as usize;
                match run_result {
                    Ok(()) => Ok(FileExecutionResult {
                        path,
                        success: executed,
                        errors: 0,
                        failures: Vec::new(),
                    }),
                    Err(err) => Ok(FileExecutionResult {
                        path,
                        success: executed,
                        errors: 1,
                        failures: vec![err.to_string()],
                    }),
                }
            }
            SqllogictestFileMode::Complete => {
                complete_test_file(path, runner, validator).await
            }
        }
    })
    .await;
    pb.finish_and_clear();
    result
}

/// Update a `.slt` file (and its includes) atomically, discarding all staged
/// writes if any query hits a harness timeout.
async fn complete_test_file<D: AsyncDB, M: MakeConnection<Conn = D>>(
    path: PathBuf,
    mut runner: sqllogictest::Runner<D, M>,
    validator: Validator,
) -> Result<FileExecutionResult> {
    let records =
        parse_file(&path).map_err(|error| DataFusionError::External(Box::new(error)))?;

    #[derive(Default)]
    struct FileOutput {
        content: String,
        halted: bool,
    }

    let mut stack = vec![FileOutput::default()];
    let mut pending = Vec::new();
    for record in records {
        match record {
            Record::Injected(Injected::BeginInclude(_)) => {
                stack.push(FileOutput::default());
            }
            Record::Injected(Injected::EndInclude(filename)) => {
                pending.push((PathBuf::from(filename), stack.pop().unwrap().content));
            }
            record => {
                let file = stack.last_mut().unwrap();
                let record = if file.halted {
                    record
                } else if matches!(record, Record::Halt { .. }) {
                    file.halted = true;
                    record
                } else {
                    let output = runner.apply_record(record.clone()).await;
                    if let Some(message) = harness_timeout() {
                        return Err(file_timeout_error(&path, message));
                    }
                    update_record_with_output(
                        &record,
                        &output,
                        " ",
                        validator,
                        value_normalizer,
                        wildcard_column_validator,
                    )
                    .unwrap_or(record)
                };
                use std::fmt::Write as _;
                writeln!(file.content, "{record}")
                    .expect("writing to String cannot fail");
            }
        }
    }
    let content = stack.pop().unwrap().content;
    pending.push((path.clone(), content));
    let staged = pending
        .into_iter()
        .map(|(path, content)| {
            let file = stage_test_file(&path, content.trim_end_matches('\n'))?;
            Ok((path, file))
        })
        .collect::<Result<Vec<_>>>()?;
    for (dest, file) in staged {
        file.persist(dest).map_err(|error| error.error)?;
    }
    Ok(FileExecutionResult {
        path,
        success: 1,
        errors: 0,
        failures: Vec::new(),
    })
}

/// Combine a suite execution result with a cleanup result without losing either error.
pub(super) fn finish_suite_result<T>(
    suite_result: Result<T>,
    cleanup_result: Result<()>,
) -> Result<T> {
    match (suite_result, cleanup_result) {
        (Ok(stats), Ok(())) => Ok(stats),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup_error)) => Err(DataFusionError::Execution(format!(
            "{error}; test_case cleanup also failed: {cleanup_error}"
        ))),
    }
}

fn stage_test_file(path: &Path, content: &str) -> Result<tempfile::NamedTempFile> {
    let parent = path.parent().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "TestHarness has no parent directory: {}",
            path.display()
        ))
    })?;
    let name = path.file_name().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "TestHarness has no filename: {}",
            path.display()
        ))
    })?;
    let mut file = tempfile::Builder::new()
        .prefix(&format!("{}.complete-", name.to_string_lossy()))
        .tempfile_in(parent)?;
    if !content.is_empty() {
        writeln!(file, "{content}")?;
    }
    file.as_file()
        .set_permissions(std::fs::metadata(path)?.permissions())?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::test_tree;
    use sqllogictest::{DBOutput, DefaultColumnType};

    struct TimeoutDb;

    #[async_trait::async_trait]
    impl AsyncDB for TimeoutDb {
        type Error = DataFusionError;
        type ColumnType = DefaultColumnType;

        async fn run(&mut self, sql: &str) -> Result<DBOutput<Self::ColumnType>> {
            if sql == "SELECT timeout;" {
                return with_harness_timeout(
                    std::time::Duration::ZERO,
                    std::future::pending(),
                )
                .await;
            }
            Ok(DBOutput::Rows {
                types: vec![DefaultColumnType::Integer],
                rows: vec![vec!["7".to_string()]],
            })
        }

        async fn shutdown(&mut self) {}
    }

    #[tokio::test]
    async fn complete_timeout_discards_updates_to_selected_file_and_includes() {
        let selected = concat!(
            "query I\nSELECT 7;\n----\n0\n\n",
            "include included.slt.part\n\n",
            "query I\nSELECT timeout;\n----\n0\n",
        );
        let included = "query I\nSELECT 7;\n----\n0\n";
        let tree =
            test_tree(&[("selected.slt", selected), ("included.slt.part", included)]);
        let root = tree.path();
        let path = root.join("selected.slt");
        let error = run_sqllogictest_file(
            SqllogictestFileRunInput {
                test_file: TestFile::new(path.clone(), root).unwrap(),
                mp: MultiProgress::new(),
                mp_style: ProgressStyle::default_spinner(),
                mode: SqllogictestFileMode::Complete,
                validator: sqllogictest::default_validator,
            },
            |_, _| async { Ok(TimeoutDb) },
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("Query timed out"), "{error}");
        assert_eq!(std::fs::read_to_string(path).unwrap(), selected);
        assert_eq!(
            std::fs::read_to_string(root.join("included.slt.part")).unwrap(),
            included
        );
    }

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
