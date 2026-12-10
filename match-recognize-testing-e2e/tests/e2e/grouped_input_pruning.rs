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

//! Whole-partition pruning is observable through real SQL rows, errors and operator work.

use crate::support::confidence;
use confidence::ConfidenceTableSetup;
use confidence::{ConfidenceContextBuilder, TestResult, run_query_with_plan};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion_match_recognize::MatchRecognizeConfig;

const INPUT: &str = "WITH input(p, seq, kind) AS (VALUES
    (2,2,2), (4,1,1), (1,3,2), (2,1,1), (3,1,2), (1,2,0), (1,1,1))";

fn config(disable: bool) -> MatchRecognizeConfig {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_hash_grouped_ordering = disable;
    config.diagnostics.disable_parallel_no_partition = true;
    config
}

fn pruned_groups(plan: &std::sync::Arc<dyn ExecutionPlan>) -> usize {
    let mut groups = 0;
    plan.apply(|node| {
        if let Some(metrics) = node.metrics() {
            for metric in metrics.iter() {
                if metric.value().name() == "hash_groups_pruned_pre_sort" {
                    groups += metric.value().as_usize();
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    groups
}

#[tokio::test]
async fn pre_sort_pruning_keeps_interior_rows_and_empty_or_unmatched_results()
-> TestResult<()> {
    let grouped = ConfidenceContextBuilder::new(2, 1, config(false))
        .build()
        .await?;
    let ordered = ConfidenceContextBuilder::new(2, 1, config(true))
        .build()
        .await?;
    let unmatched = "ALL ROWS PER MATCH WITH UNMATCHED ROWS";
    for (pattern, output, filter, expected, pruned) in [
        ("A B", "ONE ROW PER MATCH", "", Some(1), 2),
        ("A B", unmatched, "", Some(7), 0),
        ("A B", unmatched, "WHERE mn IS NOT NULL", Some(2), 2),
        ("A*", "ONE ROW PER MATCH", "", None, 0),
    ] {
        let sql = format!(
            "{INPUT} SELECT count(*) FROM input MATCH_RECOGNIZE (
             PARTITION BY p ORDER BY seq MEASURES MATCH_NUMBER() AS mn
             {output} PATTERN ({pattern}) DEFINE A AS kind=1 {}) {filter}",
            if pattern.contains('B') {
                ", B AS kind=2"
            } else {
                ""
            }
        );
        let (rows, plan) = run_query_with_plan(&grouped, &sql, pattern).await?;
        let (baseline, baseline_plan) =
            run_query_with_plan(&ordered, &sql, pattern).await?;
        assert_eq!(rows, baseline);
        if let Some(expected) = expected {
            assert_eq!(rows, [expected.to_string()]);
        }
        let text = displayable(plan.as_ref()).indent(false).to_string();
        assert!(text.contains("HashGroupedOrderExec"), "{text}");
        assert!(
            !displayable(baseline_plan.as_ref())
                .indent(false)
                .to_string()
                .contains("HashGroupedOrderExec")
        );
        assert_eq!(pruned_groups(&plan), pruned, "{sql}\n{text}");
    }
    Ok(())
}

#[tokio::test]
async fn grouping_preserves_fallible_order_keys_on_a_match_free_partition()
-> TestResult<()> {
    let sql = "WITH input(p, seq, kind, divisor) AS (VALUES
                (2,1,0,0), (1,2,2,1), (1,1,1,1))
        SELECT count(*) FROM input MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq / divisor ONE ROW PER MATCH
            PATTERN (A B) DEFINE A AS kind=1, B AS kind=2)";
    for disabled in [true, false] {
        let context = ConfidenceContextBuilder::new(1, 1, config(disabled))
            .build()
            .await?;
        let plan = context.sql(sql).await?.create_physical_plan().await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        if disabled {
            assert!(!display.contains("HashGroupedOrderExec"), "{display}");
        } else {
            let producer = display
                .lines()
                .find(|line| line.contains("HashGroupedOrderExec"))
                .unwrap_or_else(|| panic!("{display}"));
            assert!(producer.contains("prune=["), "{producer}");
        }
        let msg = run_query_with_plan(&context, sql, "fallible order")
            .await
            .expect_err("ORDER BY must evaluate even for p=2")
            .to_string();
        assert!(msg.to_lowercase().contains("divide by zero"), "{msg}");
    }
    Ok(())
}

#[tokio::test]
async fn a_fallible_candidate_prevents_pre_sort_pruning() -> TestResult<()> {
    // In the second partition the candidate B divides by zero. Vary whether a
    // later C exists: both routes must preserve the ordinary candidate scope.
    for (last_kind, must_error) in [(0, false), (3, true)] {
        let sql = "SELECT count(*) FROM events MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq ONE ROW PER MATCH PATTERN (A B C)
            DEFINE A AS kind=1, B AS LAST(B.v / (B.v-1))=1, C AS kind=3)";
        let mut outcomes = Vec::new();
        for disabled in [true, false] {
            let table = ConfidenceTableSetup::new(
                "events",
                "CREATE TABLE events(p BIGINT, seq BIGINT, kind BIGINT, v BIGINT)",
                format!("INSERT INTO events VALUES
                    (1,3,3,2),(2,2,2,1),(2,1,1,2),(1,1,1,2),(2,3,{last_kind},2),(1,2,2,3)"),
            );
            let context = ConfidenceContextBuilder::new(2, 1, config(disabled))
                .with_table(table)
                .build()
                .await?;
            let plan = context.sql(sql).await?.create_physical_plan().await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            if !disabled {
                let producer = display
                    .lines()
                    .find(|line| line.contains("HashGroupedOrderExec"))
                    .unwrap_or_else(|| panic!("{display}"));
                assert!(!producer.contains("prune=["), "{producer}");
            }
            let outcome = run_query_with_plan(&context, sql, "fallible candidate")
                .await
                .map(|(rows, _)| rows)
                .map_err(|err| err.to_string());
            if let Err(message) = &outcome {
                assert!(
                    message.to_lowercase().contains("divide by zero"),
                    "{message}"
                );
            } else if must_error {
                panic!("the reachable B candidate must raise division by zero");
            }
            outcomes.push(outcome);
        }
        assert_eq!(outcomes[0], outcomes[1]);
    }
    Ok(())
}

#[tokio::test]
async fn grouped_sql_float_keys_fold_signed_zero_and_preserve_nan_payloads()
-> TestResult<()> {
    use confidence::collect_dataframe_with_plan;
    use datafusion::arrow::array::{AsArray, Float64Array, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Float64Type, Int64Type, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;
    use std::sync::Arc;

    let a = 0x7ff8_0000_0000_0001;
    let b = 0x7ff8_0000_0000_0002;
    let c = 0xfff8_0000_0000_0001;
    let positive = 0.0_f64.to_bits();
    let negative = (-0.0_f64).to_bits();
    // Each group spans batches. The signed zeros must form one group while
    // changing the sign or payload of a NaN must produce a separate match.
    let input = [
        [(b, 31), (positive, 3)],
        [(a, 21), (c, 41)],
        [(negative, 1), (b, 30)],
        [(a, 20), (c, 40)],
        [(negative, 2), (positive, 4)],
    ];
    let expected = [
        (1, 4, 4, negative, positive),
        (20, 21, 2, a, a),
        (30, 31, 2, b, b),
        (40, 41, 2, c, c),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Float64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let sql = "SELECT lo, hi, n, first_key, last_key FROM float_events
        MATCH_RECOGNIZE (PARTITION BY p ORDER BY seq
          MEASURES FIRST(A.seq) AS lo, LAST(A.seq) AS hi, COUNT(*) AS n,
                   FIRST(A.p) AS first_key, LAST(A.p) AS last_key
          ONE ROW PER MATCH PATTERN (A+) DEFINE A AS TRUE)
        ORDER BY lo";
    for workers in [1, 3] {
        let mut partitions = vec![Vec::new(); workers];
        for (i, data) in input.iter().enumerate() {
            let keys = Float64Array::from_iter_values(
                data.iter().map(|row| f64::from_bits(row.0)),
            );
            let seq = Int64Array::from_iter_values(data.iter().map(|row| row.1));
            partitions[i % workers].push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(keys), Arc::new(seq)],
            )?);
        }
        let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);
        for disable in [true, false] {
            let ctx = ConfidenceContextBuilder::new(2, workers, config(disable))
                .build()
                .await?;
            ctx.sql("SET datafusion.optimizer.subset_repartition_threshold = 1")
                .await?
                .collect()
                .await?;
            ctx.register_table("float_events", table.clone())?;
            let (batches, plan) =
                collect_dataframe_with_plan(ctx.sql(sql).await?).await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            assert_eq!(
                display.contains("HashGroupedOrderExec"),
                !disable,
                "{display}"
            );
            let mut actual = Vec::new();
            for batch in batches {
                assert!(batch.columns().iter().all(|col| col.null_count() == 0));
                let first = batch.column(0).as_primitive::<Int64Type>();
                let last = batch.column(1).as_primitive::<Int64Type>();
                let count = batch.column(2).as_primitive::<Int64Type>();
                let first_key = batch.column(3).as_primitive::<Float64Type>();
                let last_key = batch.column(4).as_primitive::<Float64Type>();
                for i in 0..batch.num_rows() {
                    actual.push((
                        first.value(i),
                        last.value(i),
                        count.value(i),
                        first_key.value(i).to_bits(),
                        last_key.value(i).to_bits(),
                    ));
                }
            }
            assert_eq!(actual, expected, "{workers} worker(s)\n{display}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn pre_sort_pruning_uses_required_conjuncts_and_preserves_or_alternatives()
-> TestResult<()> {
    for disable_pruning in [false, true] {
        let mut settings = config(false);
        settings.diagnostics.disable_pre_sort_partition_pruning = disable_pruning;
        let context = ConfidenceContextBuilder::new(2, 1, settings)
            .with_table(ConfidenceTableSetup::new(
                "events",
                "CREATE TABLE events(p BIGINT, seq BIGINT, kind BIGINT)",
                "INSERT INTO events VALUES
                    (3,2,2),(2,2,NULL),(1,2,2),(3,1,0),(1,1,1),(2,1,1)",
            ))
            .build()
            .await?;
        // Group 3 lacks A. In group 2 the B flag is NULL, but its later
        // sequence number satisfies the candidate-dependent alternative.
        for (operator, matches, absent) in [("AND", "1", 2), ("OR", "2", 1)] {
            let sql = format!(
                "SELECT count(*) FROM events MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq ONE ROW PER MATCH PATTERN (A B)
                DEFINE A AS kind=1, B AS kind=2 {operator} seq > FIRST(A.seq))"
            );
            let (rows, plan) = run_query_with_plan(&context, &sql, operator).await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            assert!(display.contains("HashGroupedOrderExec"), "{display}");
            assert_eq!(rows, [matches]);
            assert_eq!(
                pruned_groups(&plan),
                if disable_pruning { 0 } else { absent }
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn grouped_mixed_thresholds_preserve_safe_pruning_and_fallible_funnels()
-> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(2, 1, config(false))
        .build()
        .await?;
    for (middle, guard, pruned) in [
        ("ev <> 2", "10 / (b.ts - FIRST(a.ts)) <= 150", 0),
        ("ev <> 2", "b.ts - FIRST(a.ts) <= 150", 1),
        ("TRUE", "b.ts >= FIRST(a.ts)", 1),
    ] {
        let sql = format!(
            "WITH events(p,seq,ev,ts) AS (VALUES
                (2,2,1,10),(1,2,1,10),(2,1,0,5),(1,3,2,15),(1,1,0,5))
             SELECT COUNT(*) AS cnt, COALESCE(SUM(dt),0) AS total_dt
             FROM events MATCH_RECOGNIZE (PARTITION BY p ORDER BY seq
                 MEASURES LAST(b.ts) - FIRST(a.ts) AS dt
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (a any0* b)
                 DEFINE a AS ev = 0, any0 AS {middle}, b AS ev = 2 AND {guard})"
        );
        let (rows, plan) =
            run_query_with_plan(&ctx, &sql, "grouped mixed funnel").await?;
        assert_eq!(rows, ["1 10"]);
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("static_input=PackedComparisons"),
            "{display}"
        );
        let producer = display
            .lines()
            .find(|line| line.contains("HashGroupedOrderExec"))
            .unwrap_or_else(|| panic!("{display}"));
        assert_eq!(producer.contains("prune=["), pruned > 0, "{display}");
        assert_eq!(pruned_groups(&plan), pruned, "{display}");
    }
    Ok(())
}
