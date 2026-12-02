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

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::{ExecutionPlan, Partitioning, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_match_recognize::MatchRecognizeConfig;
use match_recognize_test_utils::engines::test_cases::{
    SqlTestCaseFile, SqlTestCommandHeader, parse_test_case_file,
};

#[path = "support/confidence.rs"]
mod confidence;

use confidence::{
    ConfidenceContextBuilder, TestResult, run_query_lines, run_query_with_plan,
    run_statement,
};

const TEST_CASE: &str = "test_files/execution/synthetic/support/regression_reproducers/regression_reproducers__plan_properties.slt";
const BATCH_SIZE: usize = 7;

// Each oracle uses only ordinary DataFusion SQL. For PATTERN (A) with DEFINE
// TRUE, every row is a match and its match number is the partition's row number.
const ORACLES: [&str; 7] = [
    "SELECT mn, first_o FROM (
        SELECT row_number() OVER (PARTITION BY p ORDER BY o) AS mn, o AS first_o FROM t
     ) ORDER BY mn, first_o LIMIT 2",
    "SELECT mn, first_o FROM (
        SELECT row_number() OVER (PARTITION BY p ORDER BY o) AS mn, o AS first_o FROM t
     ) ORDER BY mn",
    "SELECT mn, count(*) FROM (
        SELECT row_number() OVER (PARTITION BY p ORDER BY o) AS mn FROM t
     ) GROUP BY mn",
    "SELECT o, mn FROM (
        SELECT o, row_number() OVER (PARTITION BY p ORDER BY o) AS mn FROM t
     ) ORDER BY o, mn",
    "SELECT count(*) FROM (
        SELECT a, b, row_number() OVER (PARTITION BY a, b ORDER BY ts) AS mn FROM u
     ) m JOIN probe ON m.a = probe.a AND m.b = probe.b AND m.mn = probe.mn",
    "WITH ji AS (
        SELECT u.a AS a, u.b AS b, u.ts AS ts FROM u JOIN dim ON u.a = dim.a
     ) SELECT count(*) FROM (
        SELECT a, b, row_number() OVER (PARTITION BY a, b ORDER BY ts) AS mn FROM ji
     ) m JOIN probe ON m.a = probe.a AND m.b = probe.b AND m.mn = probe.mn",
    "SELECT count(*) FROM (
        SELECT a, b, mn, count(*) AS c FROM (
            SELECT a, b, row_number() OVER (PARTITION BY a, b ORDER BY ts) AS mn FROM u
        ) GROUP BY a, b, mn
     ) WHERE c = 1",
];

const EXPECTED: [&[&str]; 7] = [
    &["1 1", "1 1"],
    &["1 1", "1 1", "2 2", "2 2", "3 3"],
    &["1 2", "2 2", "3 1"],
    &["1 1", "1 1", "2 2", "2 2", "3 3"],
    &["2000"],
    &["2000"],
    &["2000"],
];

const ARRAY_MEASURE: &str = "
SELECT a, b, mn, ts_values FROM u
MATCH_RECOGNIZE (
    PARTITION BY a, b ORDER BY ts
    MEASURES MATCH_NUMBER() AS mn, ARRAY_AGG(X.ts ORDER BY ts) AS ts_values
    ONE ROW PER MATCH
    PATTERN (X+)
    DEFINE X AS TRUE
)
ORDER BY a, b";

const ARRAY_ORACLE: &str = "
SELECT a, b, 1 AS mn, ARRAY_AGG(ts ORDER BY ts) AS ts_values
FROM u GROUP BY a, b ORDER BY a, b";

fn test_case() -> TestResult<SqlTestCaseFile> {
    Ok(parse_test_case_file(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(TEST_CASE),
    )?)
}

async fn setup(context: &SessionContext, test_case: &SqlTestCaseFile) -> TestResult<()> {
    let commands = test_case
        .unowned_commands
        .iter()
        .chain(test_case.cases.iter().flat_map(|case| &case.commands));
    for command in commands {
        if matches!(
            command.header,
            SqlTestCommandHeader::Statement { ok: true, .. }
        ) && !command
            .sql
            .starts_with("SET datafusion.execution.target_partitions")
        {
            run_statement(context, &command.sql, "plan properties test_case setup")
                .await?;
        }
    }
    Ok(())
}

fn find_plan(
    plan: &Arc<dyn ExecutionPlan>,
    predicate: &impl Fn(&dyn ExecutionPlan) -> bool,
) -> Option<Arc<dyn ExecutionPlan>> {
    if predicate(plan.as_ref()) {
        return Some(Arc::clone(plan));
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_plan(child, predicate))
}

fn assert_parallel_matcher(plan: &Arc<dyn ExecutionPlan>, workers: usize, label: &str) {
    let matcher = find_plan(plan, &|node| node.name() == "MatchRecognizePatternExec")
        .expect("MATCH_RECOGNIZE physical operator");
    let partitioning = matcher.properties().output_partitioning();
    assert_eq!(
        partitioning.partition_count(),
        workers,
        "{label}: {partitioning}"
    );
    if let Partitioning::Hash(expressions, _) = partitioning {
        assert!(
            expressions
                .iter()
                .all(|expr| !expr.to_string().contains("__mr_match_number")),
            "{label}: matcher claims generated hash keys: {partitioning}"
        );
    }
    if workers > 1 {
        // A requested target alone is insufficient: small inputs can stay on a
        // single physical partition. Verify that this query actually spread rows.
        let metrics = matcher.metrics().expect("matcher execution metrics");
        let active = metrics
            .iter()
            .filter(|metric| {
                metric.value().name() == "output_rows" && metric.value().as_usize() > 0
            })
            .filter_map(|metric| metric.partition())
            .collect::<BTreeSet<_>>();
        assert!(
            active.len() > 1,
            "{label}: active matcher partitions: {active:?}"
        );
    }
}

#[tokio::test]
async fn global_operations_match_plain_datafusion_window_oracles() -> TestResult<()> {
    let test_case = test_case()?;
    assert_eq!(test_case.cases.len(), ORACLES.len());
    for workers in [1, 2, 4, 8] {
        let oracle = SessionContext::new_with_config(
            SessionConfig::new()
                .with_target_partitions(workers)
                .with_batch_size(BATCH_SIZE),
        );
        setup(&oracle, &test_case).await?;
        let mut oracle_rows = Vec::new();
        for (index, sql) in ORACLES.iter().enumerate() {
            let mut rows = run_query_lines(&oracle, sql, "row_number oracle").await?;
            if index == 2 {
                rows.sort();
            }
            assert_eq!(
                rows,
                EXPECTED[index],
                "oracle case {}, workers={workers}",
                index + 1
            );
            oracle_rows.push(rows);
        }

        let context = ConfidenceContextBuilder::new(
            BATCH_SIZE,
            workers,
            MatchRecognizeConfig::default(),
        )
        .build()
        .await?;
        setup(&context, &test_case).await?;
        for (index, case) in test_case.cases.iter().enumerate() {
            let query = case
                .commands
                .iter()
                .find(|command| {
                    matches!(command.header, SqlTestCommandHeader::Query { .. })
                })
                .expect("owned result query");
            let label = format!("{}, workers={workers}", case.case_id);
            let (mut rows, plan) =
                run_query_with_plan(&context, &query.sql, &label).await?;
            if index == 2 {
                rows.sort();
            }
            assert_eq!(rows, oracle_rows[index], "{label}");
            if index >= 4 {
                assert_parallel_matcher(&plan, workers, &label);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn unbounded_array_measure_keeps_partitioned_aggregate_fallback() -> TestResult<()>
{
    let test_case = test_case()?;
    for workers in [2, 4, 8] {
        let context = ConfidenceContextBuilder::new(
            BATCH_SIZE,
            workers,
            MatchRecognizeConfig::default(),
        )
        .build()
        .await?;
        setup(&context, &test_case).await?;
        let oracle = SessionContext::new_with_config(
            SessionConfig::new()
                .with_target_partitions(workers)
                .with_batch_size(BATCH_SIZE),
        );
        setup(&oracle, &test_case).await?;
        let expected = run_query_lines(&oracle, ARRAY_ORACLE, "ARRAY_AGG oracle").await?;
        assert_eq!(
            expected.len(),
            21,
            "every logical partition must be present"
        );
        let label = format!("unbounded ARRAY_AGG MEASURES, workers={workers}");
        let (rows, plan) = run_query_with_plan(&context, ARRAY_MEASURE, &label).await?;
        assert_eq!(rows, expected, "{label}");
        assert_parallel_matcher(&plan, workers, &label);
        let aggregate = find_plan(&plan, &|node| {
            node.downcast_ref::<AggregateExec>()
                .is_some_and(|aggregate| {
                    aggregate
                        .aggr_expr()
                        .iter()
                        .any(|expr| expr.fun().name() == "array_agg")
                })
        })
        .expect("ARRAY_AGG must use a real downstream DataFusion aggregate");
        let native = aggregate.downcast_ref::<AggregateExec>().unwrap();
        // DataFusion can retain partial/final stages or fuse them. Both must
        // preserve parallel execution and group by the generated match identity.
        assert!(
            matches!(
                native.mode(),
                AggregateMode::SinglePartitioned | AggregateMode::FinalPartitioned
            ),
            "{label}:\n{}",
            displayable(plan.as_ref()).indent(true)
        );
        assert_eq!(
            aggregate
                .properties()
                .output_partitioning()
                .partition_count(),
            workers,
            "{label}"
        );
        assert!(
            native
                .group_expr()
                .expr()
                .iter()
                .any(|(_, name)| name == "__mr_match_number"),
            "{label}: fallback must group by match identity"
        );
    }
    Ok(())
}
