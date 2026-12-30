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

//! SQL logic execution through the MATCH_RECOGNIZE Substrait adapter.
//!
//! For each SQL test_case, the engine creates a logical plan, exports it with this
//! project's Substrait extension, imports it, and executes the imported plan.
//! JSON test_cases in the Substrait crate test plans produced outside the SQL
//! path.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result};
use datafusion::logical_expr::{LogicalPlan, logical_plan::Statement};
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::execute_stream;
use datafusion::prelude::SessionContext;
use datafusion_sqllogictest::{
    DFColumnType, DFOutput, DFSqlLogicTestError, convert_batches, convert_schema_to_types,
};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use log::info;
use sqllogictest::{AsyncDB, DBOutput};

use super::TestCaseRoots;
use super::common::{
    SqllogictestFileMode, SqllogictestFileRunInput, run_sqllogictest_file,
    with_harness_timeout,
};
use super::discovery::{TestFile, discover_test_files};
use super::sqllogic;
use super::suite::{SQL_LOGIC_TEST_SUITE, run_test_suite};
use crate::tpc_data::test_file_tpc_dataset;
use datafusion_match_recognize::substrait::{
    MATCH_RECOGNIZE_TYPE_URL, from_substrait_plan_with_match_recognize,
    to_substrait_plan_with_match_recognize,
};
use datafusion_match_recognize::test_support::MatchRecognize;
use datafusion_sql_testing::slt::TestStats;

const ENGINE_NAME: &str = "substrait";

#[derive(Debug, Default)]
struct SubstraitRunCounters {
    round_tripped_queries: AtomicUsize,
    mr_extension_exports: AtomicUsize,
    pass_through_plans: AtomicUsize,
}

impl SubstraitRunCounters {
    fn record_round_trip(&self) {
        self.round_tripped_queries.fetch_add(1, Ordering::Relaxed);
    }

    fn record_mr_extension_export(&self) {
        self.mr_extension_exports.fetch_add(1, Ordering::Relaxed);
    }

    fn record_pass_through(&self) {
        self.pass_through_plans.fetch_add(1, Ordering::Relaxed);
    }

    fn print_summary(&self) {
        eprintln!(
            "Substrait round-trip counters: {} query plan{}, {} MATCH_RECOGNIZE extension export{}, {} pass-through plan{}",
            self.round_tripped_queries.load(Ordering::Relaxed),
            plural(self.round_tripped_queries.load(Ordering::Relaxed)),
            self.mr_extension_exports.load(Ordering::Relaxed),
            plural(self.mr_extension_exports.load(Ordering::Relaxed)),
            self.pass_through_plans.load(Ordering::Relaxed),
            plural(self.pass_through_plans.load(Ordering::Relaxed)),
        );
    }
}

fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

pub async fn run_tests(
    options: &super::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    env_logger::try_init().ok();

    let test_files =
        discover_test_files(roots.test_root(), options, SQL_LOGIC_TEST_SUITE.extensions)?;
    let filters = options.filters.clone();
    let mr_config = options.to_mr_config();
    let counters = Arc::new(SubstraitRunCounters::default());
    let counters_for_summary = Arc::clone(&counters);
    let query_timeout = options.timeout;
    let exact_numerics = options.exact_numerics;
    let run_single =
        move |test_file: TestFile, mp: MultiProgress, mp_style: ProgressStyle| {
            let filters = filters.clone();
            let mr_config = mr_config.clone();
            let counters = Arc::clone(&counters);
            sqllogic::with_numeric_columns(async move {
                let dataset =
                    test_file_tpc_dataset(&test_file.path, &test_file.relative_path)?;
                let validator = sqllogic::validator_for_test_file(
                    exact_numerics,
                    &test_file.relative_path,
                );
                run_sqllogictest_file(
                    SqllogictestFileRunInput {
                        test_file,
                        mp,
                        mp_style,
                        engine_name: ENGINE_NAME,
                        mode: SqllogictestFileMode::Check { filters: &filters },
                        validator,
                    },
                    move |relative_path, pb| {
                        let mr_config = mr_config.clone();
                        let counters = Arc::clone(&counters);
                        async move {
                            info!(
                                "Creating Substrait round-trip connection for {}",
                                relative_path.display()
                            );
                            let ctx =
                                sqllogic::setup_test_session(dataset, mr_config).await?;
                            Ok(DataFusionMatchRecognizeSubstraitRoundTrip {
                                ctx,
                                pb,
                                query_timeout,
                                counters,
                            })
                        }
                    },
                )
                .await
            })
        };
    let stats =
        run_test_suite(SQL_LOGIC_TEST_SUITE, options, roots, test_files, run_single)
            .await?;
    counters_for_summary.print_summary();
    Ok(stats)
}

struct DataFusionMatchRecognizeSubstraitRoundTrip {
    ctx: SessionContext,
    pb: ProgressBar,
    query_timeout: Duration,
    counters: Arc<SubstraitRunCounters>,
}

#[async_trait]
impl AsyncDB for DataFusionMatchRecognizeSubstraitRoundTrip {
    type Error = DFSqlLogicTestError;
    type ColumnType = DFColumnType;

    async fn run(&mut self, sql: &str) -> std::result::Result<DFOutput, Self::Error> {
        let output = with_harness_timeout(
            self.query_timeout,
            run_query_substrait_round_trip(&self.ctx, sql, &self.counters),
        )
        .await??;
        let output = sqllogic::normalize_output(output);
        self.pb.inc(1);
        Ok(output)
    }

    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }

    async fn sleep(dur: Duration) {
        tokio::time::sleep(dur).await;
    }

    async fn shutdown(&mut self) {}
}

/// Prepare SQL for the repository's Substrait engine adapters.
///
/// SQL is planned and EXECUTE resolves its prepared plan before admission.
/// Query plans pass through the MATCH_RECOGNIZE exporter and importer. EXPLAIN
/// inputs and non-query plans containing MATCH_RECOGNIZE, including embedded
/// subqueries, are rejected before any setup effects. Allowed ordinary setup
/// runs through [`SessionContext::execute_logical_plan`] to retain its effects.
pub async fn prepare_substrait_plan(
    ctx: &SessionContext,
    sql: &str,
) -> Result<LogicalPlan> {
    prepare_plan(ctx, sql, None).await
}

/// Prepare a plan and retain the exact Substrait input as pretty JSON.
///
/// The JSON is captured immediately before import and remains available if
/// import fails. Ordinary setup statements have no serialized query input.
pub async fn prepare_substrait_plan_with_input(
    ctx: &SessionContext,
    sql: &str,
) -> (Result<LogicalPlan>, Option<String>) {
    let mut input_json = None;
    let plan = prepare_plan_with_input(ctx, sql, None, Some(&mut input_json)).await;
    (plan, input_json)
}

async fn prepare_plan(
    ctx: &SessionContext,
    sql: &str,
    counters: Option<&SubstraitRunCounters>,
) -> Result<LogicalPlan> {
    prepare_plan_with_input(ctx, sql, counters, None).await
}

async fn prepare_plan_with_input(
    ctx: &SessionContext,
    sql: &str,
    counters: Option<&SubstraitRunCounters>,
    input_json: Option<&mut Option<String>>,
) -> Result<LogicalPlan> {
    let state = ctx.state();
    let logical_plan = state.create_logical_plan(sql).await?;
    // EXECUTE only binds a stored plan. Admit that effective root before setup
    // execution, so prepared queries round-trip and prepared CTAS cannot hide MR.
    let logical_plan =
        if matches!(&logical_plan, LogicalPlan::Statement(Statement::Execute(_))) {
            ctx.execute_logical_plan(logical_plan)
                .await?
                .into_unoptimized_plan()
        } else {
            logical_plan
        };
    let has_match_recognize = plan_contains_match_recognize(&logical_plan);
    match &logical_plan {
        LogicalPlan::Explain(_) | LogicalPlan::Analyze(_) => {
            Err(DataFusionError::Execution(
                "Substrait execution does not support EXPLAIN or EXPLAIN ANALYZE input"
                    .to_string(),
            ))
        }
        LogicalPlan::Ddl(_)
        | LogicalPlan::Dml(_)
        | LogicalPlan::Copy(_)
        | LogicalPlan::Show(_)
        | LogicalPlan::Statement(_) => {
            if has_match_recognize {
                return Err(DataFusionError::Execution(
                    "MATCH_RECOGNIZE under a non-query SQL root cannot bypass the Substrait round trip".to_string(),
                ));
            }
            let setup = ctx.execute_logical_plan(logical_plan).await?;
            if let Some(counters) = counters {
                counters.record_pass_through();
            }
            Ok(setup.into_unoptimized_plan())
        }
        plan => {
            let substrait_plan = to_substrait_plan_with_match_recognize(plan, &state)?;
            if let Some(counters) = counters {
                counters.record_round_trip();
            }
            let emitted_match_recognize = substrait_plan
                .expected_type_urls
                .iter()
                .any(|url| url == MATCH_RECOGNIZE_TYPE_URL);
            if has_match_recognize && !emitted_match_recognize {
                return Err(DataFusionError::Execution(
                    "MATCH_RECOGNIZE query did not export a MATCH_RECOGNIZE Substrait extension".to_string(),
                ));
            }
            if emitted_match_recognize && let Some(counters) = counters {
                counters.record_mr_extension_export();
            }
            if let Some(input_json) = input_json {
                *input_json = Some(
                    serde_json::to_string_pretty(&substrait_plan)
                        .map_err(|error| DataFusionError::External(Box::new(error)))?,
                );
            }
            from_substrait_plan_with_match_recognize(&state, &substrait_plan).await
        }
    }
}

async fn run_query_substrait_round_trip(
    ctx: &SessionContext,
    sql: &str,
    counters: &SubstraitRunCounters,
) -> std::result::Result<DFOutput, DFSqlLogicTestError> {
    let executable_plan = prepare_plan(ctx, sql, Some(counters)).await?;
    execute_logical_plan(ctx, executable_plan).await
}

async fn execute_logical_plan(
    ctx: &SessionContext,
    plan: LogicalPlan,
) -> std::result::Result<DFOutput, DFSqlLogicTestError> {
    let state = ctx.state();
    let physical_plan = state.create_physical_plan(&plan).await?;
    let schema = physical_plan.schema();
    let stream = execute_stream(physical_plan, ctx.task_ctx())?;
    let types = convert_schema_to_types(stream.schema().fields());
    let results: Vec<RecordBatch> = collect(stream).await?;
    let rows = convert_batches(&schema, results, false)?;

    if rows.is_empty() && types.is_empty() {
        Ok(DBOutput::StatementComplete(0))
    } else {
        Ok(DBOutput::Rows { types, rows })
    }
}

fn plan_contains_match_recognize(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Extension(extension) = node
            && extension.node.as_any().is::<MatchRecognize>()
        {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::setup_datafusion_context_with_mr_config;
    use datafusion_match_recognize::MatchRecognizeConfig;

    #[tokio::test]
    async fn preparation_preserves_root_admission_and_counters() {
        let ctx = setup_datafusion_context_with_mr_config(
            Some(1),
            MatchRecognizeConfig::default(),
        )
        .await
        .unwrap();
        let counters = SubstraitRunCounters::default();
        for sql in [
            "CREATE TABLE substrait_input (v INT)",
            "SET datafusion.execution.batch_size = 1",
        ] {
            let setup = prepare_plan(&ctx, sql, Some(&counters)).await.unwrap();
            execute_logical_plan(&ctx, setup).await.unwrap();
        }
        assert!(ctx.table_exist("substrait_input").unwrap());
        assert_eq!(ctx.state().config().batch_size(), 1);
        let insert = prepare_plan(
            &ctx,
            "INSERT INTO substrait_input VALUES (1), (2)",
            Some(&counters),
        )
        .await
        .unwrap();
        assert!(matches!(&insert, LogicalPlan::Dml(_)));
        execute_logical_plan(&ctx, insert).await.unwrap();

        let query = "SELECT first_v FROM substrait_input MATCH_RECOGNIZE (
            ORDER BY v MEASURES FIRST(A.v) AS first_v ONE ROW PER MATCH
            PATTERN (A+) DEFINE A AS v > 0)";
        let plan = prepare_plan(&ctx, query, Some(&counters)).await.unwrap();
        assert!(plan_contains_match_recognize(&plan));
        let DBOutput::Rows { rows, .. } = execute_logical_plan(&ctx, plan).await.unwrap()
        else {
            panic!("expected imported query rows")
        };
        assert_eq!(rows, vec![vec!["1".to_string()]]);

        let ordinary_prepare = prepare_plan(
            &ctx,
            "PREPARE substrait_ordinary AS SELECT v FROM substrait_input ORDER BY v",
            Some(&counters),
        )
        .await
        .unwrap();
        execute_logical_plan(&ctx, ordinary_prepare).await.unwrap();
        let ordinary_execute =
            prepare_plan(&ctx, "EXECUTE substrait_ordinary", Some(&counters))
                .await
                .unwrap();
        let DBOutput::Rows { rows, .. } =
            execute_logical_plan(&ctx, ordinary_execute).await.unwrap()
        else {
            panic!("expected ordinary prepared query rows")
        };
        assert_eq!(rows, vec![vec!["1".to_string()], vec!["2".to_string()]]);

        // Host sessions may already contain a prepared MATCH_RECOGNIZE query.
        ctx.sql(&format!("PREPARE substrait_external AS {query}"))
            .await
            .unwrap();
        let prepared_query =
            prepare_plan(&ctx, "EXECUTE substrait_external", Some(&counters))
                .await
                .unwrap();
        assert!(plan_contains_match_recognize(&prepared_query));
        let DBOutput::Rows { rows, .. } =
            execute_logical_plan(&ctx, prepared_query).await.unwrap()
        else {
            panic!("expected imported prepared MATCH_RECOGNIZE rows")
        };
        assert_eq!(rows, vec![vec!["1".to_string()]]);

        // Resolving this EXECUTE must expose the CTAS root before any effect.
        ctx.sql(&format!(
            "PREPARE substrait_external_ctas AS CREATE TABLE substrait_prepared_ctas AS {query}"
        ))
        .await
        .unwrap();
        assert!(!ctx.table_exist("substrait_prepared_ctas").unwrap());

        for (sql, expected) in [
            (format!("EXPLAIN {query}"), "does not support EXPLAIN"),
            (
                format!("EXPLAIN ANALYZE {query}"),
                "does not support EXPLAIN",
            ),
            (
                format!("INSERT INTO substrait_input {query}"),
                "non-query SQL root",
            ),
            (
                format!("CREATE TABLE substrait_ctas AS {query}"),
                "non-query SQL root",
            ),
            (
                format!("CREATE VIEW substrait_view AS {query}"),
                "non-query SQL root",
            ),
            (
                format!("PREPARE substrait_prepared AS {query}"),
                "non-query SQL root",
            ),
            (
                format!("INSERT INTO substrait_input SELECT ({query})"),
                "non-query SQL root",
            ),
            (
                "EXECUTE substrait_external_ctas".to_string(),
                "non-query SQL root",
            ),
        ] {
            let error = prepare_plan(&ctx, &sql, Some(&counters)).await.unwrap_err();
            assert!(
                matches!(&error, DataFusionError::Execution(_)),
                "{sql}: {error}"
            );
            assert!(error.to_string().contains(expected), "{sql}: {error}");
        }
        assert!(!ctx.table_exist("substrait_ctas").unwrap());
        assert!(!ctx.table_exist("substrait_view").unwrap());
        assert!(!ctx.table_exist("substrait_prepared_ctas").unwrap());
        let prepared_error = ctx.sql("EXECUTE substrait_prepared").await.unwrap_err();
        assert!(
            prepared_error
                .to_string()
                .contains("Prepared statement 'substrait_prepared' does not exist"),
            "{prepared_error}"
        );
        assert_eq!(
            ctx.table("substrait_input")
                .await
                .unwrap()
                .count()
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            (
                counters.pass_through_plans.load(Ordering::Relaxed),
                counters.round_tripped_queries.load(Ordering::Relaxed),
                counters.mr_extension_exports.load(Ordering::Relaxed)
            ),
            (4, 3, 2),
        );
    }

    #[tokio::test]
    async fn execution_suite_requires_exact_numerics_by_default() {
        use crate::test_support::{test_options, test_tree};

        let rounded_query =
            "query R\nSELECT CAST(2000.654321 AS DECIMAL(15, 6));\n----\n2000.65\n";
        let exact_query =
            "query R\nSELECT CAST(2000.654321 AS DECIMAL(15, 6));\n----\n2000.654321\n";
        let tree = test_tree(&[
            ("execution/synthetic/rounded.slt", rounded_query),
            ("execution/synthetic/exact.slt", exact_query),
        ]);
        let scratch = tempfile::tempdir().unwrap();
        let roots =
            TestCaseRoots::new(tree.path().to_path_buf(), scratch.path().to_path_buf())
                .unwrap();

        let mut exec_rounded = test_options(&["execution/synthetic/rounded.slt"], 1);
        exec_rounded.substrait = true;
        exec_rounded.exact_scope = true;
        assert!(run_tests(&exec_rounded, &roots).await.is_err());

        let mut exec_exact = test_options(&["execution/synthetic/exact.slt"], 1);
        exec_exact.substrait = true;
        exec_exact.exact_scope = true;
        let stats = run_tests(&exec_exact, &roots).await.unwrap();
        assert_eq!((stats.num_files, stats.num_tests), (1, 1));
    }
}
