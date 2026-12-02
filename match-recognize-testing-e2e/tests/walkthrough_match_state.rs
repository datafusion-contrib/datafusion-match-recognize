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

use datafusion::arrow::array::{Int64Array, StringArray};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::physical_plan::{
    ExecutionPlan, display::DisplayableExecutionPlan, displayable,
};
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::MatchRecognizeConfig;
use datafusion_match_recognize::test_support::{
    MatchCompilerOptions, MatchRecognize, PredicateNode, RoutedPredicate, VmBinaryOp,
    VmLiteral, VmSourceRef, compile_match_program, match_recognize_program,
};
use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
use std::path::Path;
use std::sync::Arc;

#[path = "support/confidence.rs"]
mod confidence;
use confidence::{
    ConfidenceContextBuilder, QUERY_TIMEOUT, TestResult, assert_plan_fragments,
    collect_dataframe_with_plan, explain_text, matcher_metric, run_query_lines,
    run_query_lines_sorted, run_query_with_plan,
};

#[tokio::test]
async fn walkthrough_s6_retains_the_documented_typed_sources_and_operations()
-> TestResult<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/smoke/walkthrough_match_state__match_aware.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    let query = test_cases.case_query("EXS-SMK-WALK-STATE-003")?;
    let ctx = ConfidenceContextBuilder::new(2, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    let state = ctx.state();
    let plan = state.optimize(&state.create_logical_plan(query).await?)?;
    let mut found = false;
    plan.apply(|node| {
        if let LogicalPlan::Extension(extension) = node
            && let Some(matcher) =
                extension.node.as_any().downcast_ref::<MatchRecognize>()
        {
            let program = match_recognize_program(matcher);
            let routed = compile_match_program(
                program,
                matcher.input().schema(),
                MatchCompilerOptions::default(),
            )?;
            let warm = program
                .symbols()
                .iter()
                .position(|symbol| symbol.name() == "WARM")
                .expect("WARM symbol");
            let RoutedPredicate::Direct(plan) =
                routed.symbols()[warm].predicate_outcome()
            else {
                panic!("S6 WARM must have a directly compiled predicate");
            };
            let node = |id: u16| &plan.nodes()[usize::from(id)];
            let operands = |id, expected| match node(id) {
                PredicateNode::Binary {
                    op, left, right, ..
                } if *op == expected => (*left, *right),
                other => panic!("expected {expected:?}, found {other:?}"),
            };
            let source = |id| match node(id) {
                PredicateNode::Source(source) => source,
                other => panic!("expected a bound source, found {other:?}"),
            };
            let (guard_and_count, comparison) = operands(plan.root(), VmBinaryOp::And);
            let (guard, count_limit) = operands(guard_and_count, VmBinaryOp::And);
            let (count, three) = operands(count_limit, VmBinaryOp::Le);
            let (temperature, threshold) = operands(comparison, VmBinaryOp::Ge);
            let (first, five) = operands(threshold, VmBinaryOp::Add);
            assert!(matches!(
                source(guard),
                VmSourceRef::StaticPredicate { bool_idx: 0 }
            ));
            assert!(matches!(
                source(count),
                VmSourceRef::ManagedSlot { slot_idx: 0, .. }
            ));
            assert!(matches!(
                source(first),
                VmSourceRef::ManagedSlot { slot_idx: 1, .. }
            ));
            assert!(matches!(
                source(temperature),
                VmSourceRef::RowValue { column_ref: 0, .. }
            ));
            assert!(matches!(
                source(three),
                VmSourceRef::Literal(VmLiteral::Int64(Some(3)))
            ));
            assert!(matches!(
                source(five),
                VmSourceRef::Literal(VmLiteral::Int64(Some(5)))
            ));
            assert_eq!(plan.row_columns(), ["temperature"]);
            assert_eq!(plan.value_slots(), 4);
            found = true;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert!(found, "the optimized plan must contain MATCH_RECOGNIZE");
    let explain = explain_text(&ctx, query, "walkthrough S6").await?;
    assert_plan_fragments(
        "walkthrough S6",
        &explain,
        &[
            "WARM: Incremental{vm:direct-expr}",
            "count(Int64(1))@WARM:Registers",
            "first_value(readings.temperature)@COLD:Registers",
        ],
    );
    Ok(())
}

#[tokio::test]
async fn walkthrough_history_matches_an_independent_partition_query() -> TestResult<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/smoke/walkthrough_match_state__match_aware.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    let cases = [
        ("008", "TRUE", "B: Deferred"),
        ("009", "a_temperature >= 1", "B: Hybrid"),
        ("010", "classified_rows <= 2", "B: Deferred"),
        (
            "011",
            "(temperature >= 20 AND temperature < 24) OR (temperature >= 24 AND a_temperature >= 1)",
            "B: Hybrid",
        ),
    ];
    for batch_size in [1, 4] {
        let config = MatchRecognizeConfig::default();
        let ctx = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        for (suffix, b_condition, route) in cases {
            let case_id = format!("EXS-SMK-WALK-STATE-{suffix}");
            let query = test_cases.case_query(&case_id)?;
            let (input, _) = query
                .split_once("SELECT sensor, match_no,")
                .expect("history test_case input CTE");
            // These test_cases have one disjoint A B+ C sequence per sensor. A
            // regular window and GROUP BY can decide every proposed B without
            // invoking the matcher, its state, or its Deferred evaluator.
            let reference = format!("{input}, oracle_rows AS (
    SELECT *, COUNT(*) OVER (PARTITION BY sensor ORDER BY seq ROWS UNBOUNDED PRECEDING) AS classified_rows,
        SUM(CASE WHEN phase = 'A' THEN temperature ELSE 0 END) OVER (PARTITION BY sensor) AS a_temperature
    FROM events
)
SELECT sensor, CAST(1 AS BIGINT) AS match_no, MIN(seq), MAX(seq),
       COUNT(*) FILTER (WHERE phase = 'B')
FROM oracle_rows GROUP BY sensor
HAVING COUNT(*) FILTER (WHERE phase = 'B') >= 1
   AND COUNT(*) FILTER (WHERE phase = 'B' AND NOT ({b_condition})) = 0
ORDER BY sensor, match_no");
            let expected = run_query_lines_sorted(&ctx, &reference, &case_id).await?;
            let (mut rows, plan) = run_query_with_plan(&ctx, query, &case_id).await?;
            rows.sort();
            assert_eq!(rows, expected, "{case_id}, batch_size={batch_size}");
            let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                .indent(true)
                .to_string();
            assert_plan_fragments(
                &case_id,
                &analyze,
                &["A: Deferred", route, "deferred_evaluator=[stateful]"],
            );
            for metric in ["deferred_requests", "route.evaluator.deferred"] {
                let count = matcher_metric(plan.as_ref(), metric);
                assert!(count > 0, "{case_id} did not exercise {metric}");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn walkthrough_budget_matches_prefix_balances_and_local_state() -> TestResult<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/smoke/walkthrough_match_state__match_aware.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    let test_case = |suffix: &str| {
        let case_id = format!("EXS-SMK-WALK-STATE-{suffix}");
        test_cases.case_query(&case_id)
    };
    let deferred = test_case("016")?;
    let local = test_case("017")?;
    let (input, _) = deferred
        .split_once("SELECT sensor, match_no,")
        .expect("budget test_case input CTE");
    // Each test_case partition is one disjoint fund+ spend+ close sequence.
    // Input phases provide an independent prefix-balance oracle for these
    // test_cases; this does not implement the matcher's general pattern rules.
    let oracle = format!(
        "{input}, oracle_rows AS (
    SELECT *, SUM(CASE
        WHEN phase = 'fund' THEN amount
        WHEN phase = 'spend' THEN -amount
        ELSE 0 END) OVER (
            PARTITION BY sensor ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS balance
    FROM events
)
SELECT sensor, CAST(1 AS BIGINT) AS match_no,
       MIN(seq) FILTER (WHERE phase = 'fund') AS first_seq,
       MAX(seq) FILTER (WHERE phase = 'close') AS last_seq,
       COUNT(*) FILTER (WHERE phase = 'spend') AS b_rows,
       SUM(amount) FILTER (WHERE phase = 'fund') AS funded,
       SUM(amount) FILTER (WHERE phase = 'spend') AS spent
FROM oracle_rows GROUP BY sensor
HAVING COUNT(*) FILTER (WHERE phase = 'spend' AND balance < 0) = 0
ORDER BY sensor, match_no"
    );

    for batch_size in [1, 4] {
        let config = MatchRecognizeConfig::default();
        let context = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        let label = format!("walkthrough budget, batch_size={batch_size}");
        for suffix in ["018", "019"] {
            let case = format!("{label}, exact-budget test_case {suffix}");
            assert_eq!(
                run_query_lines(&context, test_case(suffix)?, &case).await?,
                ["4"],
                "{case}"
            );
        }

        let (expected, _) = collect_budget_batch(&context, &oracle).await?;
        let (actual, deferred_plan) = collect_budget_batch(&context, deferred).await?;
        let (control, local_plan) = collect_budget_batch(&context, local).await?;
        assert_eq!(actual.schema(), control.schema(), "{label}");
        // MATCH_NUMBER metadata is nullable, while the oracle's literal 1 is
        // not. Check declared metadata separately from typed result equality.
        assert!(actual.schema().field_with_name("match_no")?.is_nullable());
        for batch in [&expected, &actual, &control] {
            assert_budget_result(batch, &label);
        }
        for column in 0..actual.num_columns() {
            assert_eq!(
                actual.column(column).to_data(),
                expected.column(column).to_data(),
                "{label}, Deferred column {column}"
            );
            assert_eq!(
                control.column(column).to_data(),
                expected.column(column).to_data(),
                "{label}, local column {column}"
            );
        }

        let state = context.state();
        let plan = state.optimize(&state.create_logical_plan(deferred).await?)?;
        let mut found = false;
        plan.apply(|node| {
            if let LogicalPlan::Extension(extension) = node
                && let Some(matcher) =
                    extension.node.as_any().downcast_ref::<MatchRecognize>()
            {
                let b = match_recognize_program(matcher)
                    .symbols()
                    .iter()
                    .find(|symbol| symbol.name() == "B")
                    .expect("budget B symbol");
                let expr = b.predicate().deferred_expr().expect("Deferred budget");
                assert!(
                    expr.exists(|node| {
                        let args = match node {
                            Expr::AggregateFunction(aggregate) => &aggregate.params.args,
                            Expr::WindowFunction(window) => &window.params.args,
                            _ => return Ok(false),
                        };
                        Ok(args.iter().any(|arg| {
                            arg.exists(|node| {
                                Ok(matches!(node, Expr::Column(column) if column.name == "__mr_classifier"))
                            })
                            .unwrap_or(false)
                        }))
                    })?,
                    "{label}: aggregate lost its per-row classifier input: {expr}"
                );
                found = true;
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert!(found, "{label}: missing matcher");

        let analyze = DisplayableExecutionPlan::with_metrics(deferred_plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(
            &label,
            &analyze,
            &[
                "A: Static",
                "B: Deferred",
                "C: Static",
                "deferred_evaluator=[stateful]",
            ],
        );
        for metric in ["deferred_requests", "route.evaluator.deferred"] {
            let count = matcher_metric(deferred_plan.as_ref(), metric);
            assert!(count > 0, "{label} did not exercise {metric}");
        }
        let local_plan = displayable(local_plan.as_ref()).indent(true).to_string();
        assert_plan_fragments(
            &label,
            &local_plan,
            &["A: Static", "B: Incremental", "C: Static"],
        );
        assert!(
            !local_plan.contains("deferred_evaluator=[stateful]"),
            "{label}: local control retained a Deferred evaluator\n{local_plan}"
        );
    }
    Ok(())
}

async fn collect_budget_batch(
    context: &SessionContext,
    sql: &str,
) -> TestResult<(RecordBatch, Arc<dyn ExecutionPlan>)> {
    let frame = tokio::time::timeout(QUERY_TIMEOUT, context.sql(sql)).await??;
    let schema = Arc::new(frame.schema().as_arrow().clone());
    let (batches, plan) =
        tokio::time::timeout(QUERY_TIMEOUT, collect_dataframe_with_plan(frame)).await??;
    Ok((concat_batches(&schema, &batches)?, plan))
}

fn assert_budget_result(batch: &RecordBatch, label: &str) {
    let names = [
        "sensor",
        "match_no",
        "first_seq",
        "last_seq",
        "b_rows",
        "funded",
        "spent",
    ];
    assert_eq!(batch.num_columns(), names.len(), "{label}");
    assert_eq!(batch.num_rows(), 1, "{label}");
    for (column, name) in names.iter().enumerate() {
        let schema = batch.schema();
        let field = schema.field(column);
        assert_eq!(field.name(), *name, "{label}");
        assert_eq!(
            field.data_type(),
            if column == 0 {
                &DataType::Utf8
            } else {
                &DataType::Int64
            },
            "{label}, {name}"
        );
        assert_eq!(batch.column(column).null_count(), 0, "{label}, {name}");
    }
    let sensor = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(sensor.value(0), "ok", "{label}");
    for (column, expected) in (1..7).zip([1, 1, 4, 1, 6, 5]) {
        let value = batch
            .column(column)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(value.value(0), expected, "{label}, column {column}");
    }
}
