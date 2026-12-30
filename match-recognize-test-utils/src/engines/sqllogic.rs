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

//! Executes `MATCH_RECOGNIZE` SQL logic tests with DataFusion.
//!
//! The engine registers `MatchRecognizePlanner` and the required functions and
//! optimizer rules before passing test_cases to DataFusion's `sqllogictest`
//! support.
//! In non-interactive environments, it also emits periodic text heartbeat
//! progress so long-running suites still stream output. Interactive runs rely
//! on progress bars and do not emit heartbeat text lines.
//!
//! This module is used by the unified SQL test runner.

use datafusion::common::Result;
use datafusion::prelude::SessionContext;
pub(super) use datafusion_sql_testing::slt::numeric::{
    BinaryFloatPrecision, result_validator, with_numeric_columns,
};
use datafusion_sqllogictest::{DFColumnType, DFOutput, DataFusion};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use sqllogictest::{AsyncDB, DBOutput, Validator};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::TestCaseRoots;
use super::common::{
    SqllogictestFileMode, SqllogictestFileRunInput, run_sqllogictest_file,
    with_harness_timeout,
};
use super::discovery::{TestFile, discover_test_files};
use super::suite::{SQL_LOGIC_TEST_SUITE, run_test_suite};
use super::test_location::TestSuiteKind;
use crate::context::setup_datafusion_context_with_mr_config;
use crate::tpc_data::{TpcDataset, register_tpc_tables, test_file_tpc_dataset};
use datafusion_match_recognize::MatchRecognizeConfig;
use datafusion_sql_testing::slt::TestStats;

const ENGINE_NAME: &str = "DataFusion";

fn normalize_rows(types: &[DFColumnType], rows: Vec<Vec<String>>) -> Vec<Vec<String>> {
    normalize_rows_with_precision(types, rows, Vec::new())
}

pub(super) fn normalize_rows_with_precision(
    types: &[DFColumnType],
    rows: Vec<Vec<String>>,
    precision: Vec<Option<BinaryFloatPrecision>>,
) -> Vec<Vec<String>> {
    datafusion_sql_testing::slt::numeric::normalize_rows_with_precision(
        types,
        rows,
        precision,
        Some(&crate::tpc_data::workspace_root()),
    )
}

pub(super) fn validator_for_test_file(
    exact_numerics: bool,
    relative_path: &Path,
) -> Validator {
    result_validator(
        exact_numerics
            || TestSuiteKind::classify(relative_path).requires_exact_numerics(),
    )
}

// -------------------------------------------------------------------------
// Test execution
// -------------------------------------------------------------------------

pub async fn run_tests(
    options: &super::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    // Enable logging
    env_logger::try_init().ok();

    let test_files =
        discover_test_files(roots.test_root(), options, SQL_LOGIC_TEST_SUITE.extensions)?;
    let filters = options.filters.clone();
    let mr_config = options.to_mr_config();
    let complete = options.complete;
    let query_timeout = options.timeout;
    let exact_numerics = options.exact_numerics;
    let run_single =
        move |test_file: TestFile, mp: MultiProgress, mp_style: ProgressStyle| {
            let filters = filters.clone();
            let mr_config = mr_config.clone();
            with_numeric_columns(async move {
                let dataset =
                    test_file_tpc_dataset(&test_file.path, &test_file.relative_path)?;
                let validator =
                    validator_for_test_file(exact_numerics, &test_file.relative_path);
                let mode = if complete {
                    log::info!(
                        "Using complete mode to complete: {}",
                        test_file.path.display()
                    );
                    SqllogictestFileMode::Complete
                } else {
                    SqllogictestFileMode::Check { filters: &filters }
                };
                run_sqllogictest_file(
                    SqllogictestFileRunInput {
                        test_file,
                        mp,
                        mp_style,
                        engine_name: ENGINE_NAME,
                        mode,
                        validator,
                    },
                    move |relative_path, pb| {
                        let mr_config = mr_config.clone();
                        async move {
                            let ctx = setup_test_session(dataset, mr_config).await?;
                            Ok(DataFusionFloatWrapper::new(
                                ctx,
                                relative_path,
                                pb,
                                query_timeout,
                            ))
                        }
                    },
                )
                .await
            })
        };
    run_test_suite(SQL_LOGIC_TEST_SUITE, options, roots, test_files, run_single).await
}

pub(super) async fn setup_test_session(
    dataset: Option<TpcDataset>,
    mr_config: MatchRecognizeConfig,
) -> Result<SessionContext> {
    let ctx = setup_datafusion_context_with_mr_config(None, mr_config).await?;
    if let Some(dataset) = dataset {
        register_tpc_tables(&ctx, dataset, dataset.default_scale_factor()).await?;
    }
    Ok(ctx)
}

pub(super) fn normalize_output(output: DFOutput) -> DFOutput {
    match output {
        DBOutput::Rows { types, rows } => DBOutput::Rows {
            rows: normalize_rows(&types, rows),
            types,
        },
        other => other,
    }
}

/// Wrapper around DataFusion that normalizes float output and fails on
/// swallowed `EXPLAIN` planning errors for sqllogictest.
struct DataFusionFloatWrapper {
    ctx: SessionContext,
    inner: DataFusion,
    query_timeout: Duration,
}

impl DataFusionFloatWrapper {
    fn new(
        ctx: SessionContext,
        relative_path: PathBuf,
        pb: ProgressBar,
        query_timeout: Duration,
    ) -> Self {
        let inner = DataFusion::new(ctx.clone(), relative_path, pb);
        Self {
            ctx,
            inner,
            query_timeout,
        }
    }

    fn validate_explain_output(&self, sql: &str, output: &DFOutput) -> Result<()> {
        datafusion_sql_testing::slt::explain::validate_explain_output(
            &self.ctx, sql, output,
        )
    }
}

#[async_trait::async_trait]
impl AsyncDB for DataFusionFloatWrapper {
    type Error = <DataFusion as AsyncDB>::Error;
    type ColumnType = <DataFusion as AsyncDB>::ColumnType;

    async fn run(
        &mut self,
        sql: &str,
    ) -> std::result::Result<DBOutput<Self::ColumnType>, Self::Error> {
        let output =
            with_harness_timeout(self.query_timeout, self.inner.run(sql)).await??;
        self.validate_explain_output(sql, &output)?;
        Ok(normalize_output(output))
    }

    async fn sleep(duration: Duration) {
        tokio::time::sleep(duration).await;
    }

    async fn shutdown(&mut self) {
        self.inner.shutdown().await;
    }

    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }
}

#[cfg(test)]
mod tests {
    use super::super::common::wildcard_column_validator;
    use super::*;
    use datafusion_sqllogictest::value_normalizer;

    #[tokio::test]
    async fn numeric_types_reach_check_and_complete_callbacks() {
        for exact in [false, true] {
            with_numeric_columns(async move {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("numeric.slt");
                let source = "query T\nSELECT '10';\n----\n10.00\n\nquery T\nSELECT '34 days 0 hours 0 mins 0 secs';\n----\n34\n\nquery R\nSELECT CAST('2000.654321' AS DECIMAL(15, 6));\n----\n2000.65\n";
                std::fs::write(&path, source).unwrap();
                let mut runner = sqllogictest::Runner::new(|| async {
                    Ok(DataFusionFloatWrapper::new(
                        SessionContext::new(),
                        PathBuf::from("numeric.slt"),
                        ProgressBar::hidden(),
                        Duration::from_secs(5),
                    ))
                });
                runner.with_validator(result_validator(exact));
                runner.with_normalizer(value_normalizer);
                let records = sqllogictest::parse::<DFColumnType>(source).unwrap();
                for record in records {
                    if let sqllogictest::Record::Query { ref sql, .. } = record {
                        let error = sql.starts_with("SELECT '") || exact;
                        assert_eq!(runner.run_async(record).await.is_err(), error);
                    }
                }
                runner.update_test_file(&path, " ", result_validator(exact), value_normalizer, wildcard_column_validator).await.unwrap();
                let updated = std::fs::read_to_string(path).unwrap();
                assert!(updated.contains("----\n10\n"));
                assert!(updated.contains("----\n34 days 0 hours 0 mins 0 secs\n"));
                let expected = if exact { "2000.654321" } else { "2000.65" };
                assert!(updated.contains(&format!("----\n{expected}\n")), "{updated}");
            }).await;
        }
    }

    #[tokio::test]
    async fn execution_suite_requires_exact_numerics_by_default() {
        use crate::test_support::{test_options, test_tree};

        let rounded_query =
            "query R\nSELECT CAST('2000.654321' AS DECIMAL(15, 6));\n----\n2000.65\n";
        let compatibility_query = format!("# TPC_DATASET: none\n{rounded_query}");
        let tree = test_tree(&[
            ("execution/synthetic/rounded.slt", rounded_query),
            ("compatibility/execution/rounded.slt", &compatibility_query),
        ]);
        let scratch = tempfile::tempdir().unwrap();
        let roots =
            TestCaseRoots::new(tree.path().to_path_buf(), scratch.path().to_path_buf())
                .unwrap();

        // Cross-engine compatibility suites keep authored-scale tolerance by default
        // and tighten only when --exact-numerics is explicitly requested.
        let mut compat_default =
            test_options(&["compatibility/execution/rounded.slt"], 1);
        compat_default.exact_scope = true;
        let stats = run_tests(&compat_default, &roots).await.unwrap();
        assert_eq!((stats.num_files, stats.num_tests), (1, 1));

        let mut compat_exact = compat_default.clone();
        compat_exact.exact_numerics = true;
        assert!(run_tests(&compat_exact, &roots).await.is_err());

        // DataFusion-owned execution/ suites require exact numerics by default,
        // including in --complete mode.
        let mut exec_default = test_options(&["execution/synthetic/rounded.slt"], 1);
        exec_default.exact_scope = true;
        assert!(run_tests(&exec_default, &roots).await.is_err());

        let mut exec_complete = exec_default.clone();
        exec_complete.complete = true;
        run_tests(&exec_complete, &roots).await.unwrap();
        let updated =
            std::fs::read_to_string(tree.path().join("execution/synthetic/rounded.slt"))
                .unwrap();
        assert!(updated.contains("----\n2000.654321\n"), "{updated}");
        let stats = run_tests(&exec_default, &roots).await.unwrap();
        assert_eq!((stats.num_files, stats.num_tests), (1, 1));
    }

    #[tokio::test]
    async fn interval_comparison_preserves_text_and_mixed_column_values() {
        use DFColumnType::{Another, Float, Text};

        let interval = "34 days 0 hours 0 mins 0 secs";
        let fractional_interval = "34 days 0 hours 0 mins 0.000000000 secs";
        with_numeric_columns(async {
            for (types, cells, expected, rounded, exact) in [
                (vec![Text], vec![interval], "34", false, false),
                (vec![Text], vec!["34"], interval, false, false),
                (
                    vec![Text, Text],
                    vec!["34 days", "0 hours 0 mins 0 secs"],
                    "34",
                    false,
                    false,
                ),
                (vec![Another], vec![interval], "34", false, false),
                (vec![Another], vec!["34"], interval, false, false),
                (vec![Another], vec![interval], interval, true, true),
                (vec![Another], vec![fractional_interval], interval, true, true),
                (vec![Another], vec![interval], fractional_interval, true, true),
                (
                    vec![Another],
                    vec![fractional_interval],
                    "34 days 0 hours 0 mins -0e-200 secs",
                    true,
                    true,
                ),
                (
                    vec![Another],
                    vec!["-34 days 0 hours 0 mins 0.000 secs"],
                    "-34 days 0 hours 0 mins 0 secs",
                    true,
                    true,
                ),
                (
                    vec![Another],
                    vec!["-34 days 0 hours 0 mins 0.000 secs"],
                    interval,
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec!["34 days 0 hours 0 mins 0.00000000000000001 secs"],
                    "34",
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec![interval],
                    "34 days 0 hours 0 mins 1e-400 secs",
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec![fractional_interval],
                    "34 days 0 hours 0 mins 0 secsSuffix",
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec![fractional_interval],
                    "340 days 0 hours 0 mins 0 secs",
                    false,
                    false,
                ),
                (vec![Text], vec![fractional_interval], interval, false, false),
                (
                    vec![Another, Text, Float],
                    vec![fractional_interval, interval, "2000.654321"],
                    "34 days 0 hours 0 mins 0 secs 34 days 0 hours 0 mins 0 secs 2000.65",
                    true,
                    false,
                ),
                (
                    vec![Text, Another, Float],
                    vec![interval, interval, "2000.654321"],
                    "34 days 0 hours 0 mins 0 secs 34 days 0 hours 0 mins 0.000 secs 2000.654321",
                    true,
                    true,
                ),
                (
                    vec![Text, Another, Float],
                    vec![interval, interval, "2000.654321"],
                    "34 34 2000.654321",
                    false,
                    false,
                ),
                (
                    vec![Another, Text],
                    vec![fractional_interval, interval],
                    "34 days 0 hours 0 mins 0 secs 34 days 0 hours 0 mins 0.000 secs",
                    false,
                    false,
                ),
                (
                    vec![Another, Text],
                    vec![fractional_interval, "tail"],
                    "34 days 0 hours 0 mins 0 secsSuffix tail",
                    false,
                    false,
                ),
                (
                    vec![Another, Text],
                    vec![fractional_interval, "days 0 hours 0 mins 0 secs"],
                    "34 days 0 hours 0 mins 0 secs",
                    false,
                    false,
                ),
            ] {
                let actual = normalize_rows(
                    &types,
                    vec![cells.into_iter().map(str::to_string).collect()],
                );
                for (exact_mode, equal) in [(false, rounded), (true, exact)] {
                    assert_eq!(
                        result_validator(exact_mode)(
                            value_normalizer,
                            &actual,
                            &[expected.to_string()],
                        ),
                        equal,
                        "{actual:?} compared with {expected}, exact={exact_mode}"
                    );
                }
            }
        })
        .await;
    }

    #[tokio::test]
    async fn wrapper_rejects_explain_physical_plan_error_and_allows_valid_forms() {
        let failing_sql = "EXPLAIN CREATE TABLE explain_error_t (a INT)";

        // Confirm raw DataFusion embeds physical_plan_error into an Ok result.
        let mut raw = DataFusion::new(
            SessionContext::new(),
            PathBuf::from("explain.slt"),
            ProgressBar::hidden(),
        );
        let DBOutput::Rows { rows, .. } = raw.run(failing_sql).await.unwrap() else {
            panic!("expected EXPLAIN rows");
        };
        assert!(
            rows.iter()
                .any(|row| row.first().map(String::as_str) == Some("physical_plan_error")),
            "expected DataFusion EXPLAIN to embed physical_plan_error, got {rows:?}"
        );

        let mut wrapper = DataFusionFloatWrapper::new(
            SessionContext::new(),
            PathBuf::from("explain.slt"),
            ProgressBar::hidden(),
            Duration::from_secs(5),
        );
        for sql in [
            failing_sql,
            "/* leading comment */ explain create table explain_error_t (a INT)",
        ] {
            let error = wrapper
                .run(sql)
                .await
                .err()
                .expect("wrapper must reject EXPLAIN errors")
                .to_string();
            assert!(
                error.contains("EXPLAIN reported physical_plan_error"),
                "{sql}: {error}"
            );
        }

        // statement ok in sqllogictest must fail when EXPLAIN embeds an error.
        let mut runner = sqllogictest::Runner::new(|| async {
            Ok(DataFusionFloatWrapper::new(
                SessionContext::new(),
                PathBuf::from("explain.slt"),
                ProgressBar::hidden(),
                Duration::from_secs(5),
            ))
        });
        let records = sqllogictest::parse::<DFColumnType>(&format!(
            "statement ok\n{failing_sql};\n"
        ))
        .unwrap();
        let statement = records
            .into_iter()
            .find(|record| matches!(record, sqllogictest::Record::Statement { .. }))
            .expect("parsed statement ok record");
        let error = runner.run_async(statement).await.unwrap_err().to_string();
        assert!(error.contains("physical_plan_error"), "{error}");

        // Valid EXPLAIN variants and session config toggles must continue to pass.
        for sql in [
            "EXPLAIN SELECT 1",
            "EXPLAIN VERBOSE SELECT 1",
            "EXPLAIN FORMAT TREE SELECT 1",
            "EXPLAIN ANALYZE SELECT 1",
            "SET datafusion.explain.physical_plan_only = true",
            "EXPLAIN SELECT 1",
            "SET datafusion.explain.physical_plan_only = false",
            "SET datafusion.explain.logical_plan_only = true",
            "EXPLAIN SELECT 1",
            failing_sql,
            "SET datafusion.explain.logical_plan_only = false",
        ] {
            wrapper
                .run(sql)
                .await
                .unwrap_or_else(|error| panic!("{sql} failed unexpectedly: {error}"));
        }
    }
}
