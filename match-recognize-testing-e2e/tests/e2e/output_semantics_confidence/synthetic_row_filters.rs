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

//! The outer WHERE clause is the oracle for matcher-side row suppression.

use super::support::{confidence::run_query_with_plan, *};
use datafusion::arrow::array::{
    Array, ArrayRef, DictionaryArray, Int8Array, Int32Array, RunArray, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Int8Type, Int32Type, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion::prelude::{SessionContext, col};
use std::sync::Arc;

async fn context(batch_size: usize, disabled: bool) -> TestResult<SessionContext> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = disabled;
    config.diagnostics.disable_parallel_no_partition = true;
    let ctx = ConfidenceContextBuilder::new(batch_size, 1, config)
        .build()
        .await?;
    let batch = RecordBatch::try_from_iter([
        (
            "p",
            Arc::new(Int32Array::from(vec![
                None,
                None,
                None,
                None,
                Some(7),
                Some(7),
                Some(9),
                Some(9),
            ])) as ArrayRef,
        ),
        (
            "ord",
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 1, 2, 1, 2])),
        ),
        (
            "opt",
            Arc::new(Int32Array::from(vec![
                None,
                Some(1),
                Some(0),
                Some(1),
                Some(0),
                Some(1),
                Some(1),
                Some(1),
            ])),
        ),
    ])?;
    let batches = (0..batch.num_rows())
        .step_by(batch_size)
        .map(|i| batch.slice(i, (batch.num_rows() - i).min(batch_size)))
        .collect();
    // Preordered input makes small record batches actual open-partition heads.
    let table = MemTable::try_new(batch.schema(), vec![batches])?.with_sort_order(vec![
        vec![col("p").sort(true, true), col("ord").sort(true, true)],
    ]);
    ctx.register_table("events", Arc::new(table))?;
    Ok(ctx)
}

fn query(pattern: &str, mode: &str, define: &str, predicate: &str) -> String {
    format!(
        "SELECT p, ord, mn, cls FROM events MATCH_RECOGNIZE (
        PARTITION BY p ORDER BY ord
        MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
        ALL ROWS PER MATCH {mode} PATTERN ({pattern}) DEFINE A AS {define})
        WHERE {predicate} ORDER BY p NULLS FIRST, mn NULLS LAST, ord NULLS LAST"
    )
}

fn matcher_rows_and_filter(plan: &Arc<dyn ExecutionPlan>) -> (usize, bool) {
    let mut output = None;
    let mut filter = false;
    plan.apply(|node| {
        if node.name() == "MatchRecognizePatternExec" {
            output = node.metrics().and_then(|metrics| metrics.output_rows());
            return Ok(TreeNodeRecursion::Jump);
        }
        filter |= node.name() == "FilterExec";
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    (output.expect("matcher output row count"), filter)
}

#[tokio::test]
async fn filters_preserve_numbering_anchors_and_rows_across_input_heads() -> TestResult<()>
{
    const SHOW: &str = "SHOW EMPTY MATCHES";
    const UNMATCHED: &str = "WITH UNMATCHED ROWS";
    for batch_size in [1, 2, 8192] {
        let optimized = context(batch_size, false).await?;
        let ordinary = context(batch_size, true).await?;
        for define in ["opt > 0", "opt > 0 AND SUM(A.ord) < 100"] {
            for (pattern, mode, predicate, keeps_filter, reduces_rows) in [
                ("A*", SHOW, "ord IS NOT NULL", false, false),
                ("A* $", SHOW, "ord IS NOT NULL", false, false),
                ("^ A* $", SHOW, "ord IS NOT NULL", false, false),
                ("A", UNMATCHED, "mn IS NOT NULL", false, true),
                ("A*", SHOW, "cls IS NOT NULL", false, true),
                ("A*", UNMATCHED, "cls IS NOT NULL", false, true),
                ("A*", SHOW, "opt IS NOT NULL", true, false),
                ("A*", SHOW, "ord IS NOT NULL AND opt > 0", true, false),
                ("A", UNMATCHED, "mn = 1", true, true),
                ("A*", SHOW, "cls = 'A'", true, true),
            ] {
                let sql = query(pattern, mode, define, predicate);
                let (expected, reference) =
                    run_query_with_plan(&ordinary, &sql, "ordinary WHERE").await?;
                let (actual, plan) =
                    run_query_with_plan(&optimized, &sql, "matcher WHERE").await?;
                let text = displayable(plan.as_ref()).indent(false).to_string();
                assert_eq!(actual, expected, "{sql}, batch size {batch_size}\n{text}");
                assert_eq!(reference.schema(), plan.schema());
                let (reference_rows, _) = matcher_rows_and_filter(&reference);
                let (rows, filter) = matcher_rows_and_filter(&plan);
                assert_eq!(filter, keeps_filter, "{sql}\n{text}");
                if reduces_rows {
                    assert!(
                        rows < reference_rows,
                        "{sql}\n{text}\n{rows} vs {reference_rows}"
                    );
                } else {
                    assert_eq!(rows, reference_rows, "{sql}\n{text}");
                }
                if pattern == "^ A* $" {
                    assert_eq!(actual, ["9 1 1 A", "9 2 1 A"]);
                }
                if predicate == "cls IS NOT NULL" {
                    assert_eq!(
                        actual,
                        ["NULL 2 2 A", "NULL 4 4 A", "7 2 2 A", "9 1 1 A", "9 2 1 A"]
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn partition_keys_and_volatile_or_fallible_conjuncts_keep_their_sql_semantics()
-> TestResult<()> {
    let optimized = context(8, false).await?;
    let ordinary = context(8, true).await?;
    for key in ["p", "p + 1"] {
        let sql = query("A*", "SHOW EMPTY MATCHES", "opt > 0", "p IS NOT NULL")
            .replace("PARTITION BY p", &format!("PARTITION BY {key}"));
        let (expected, _) =
            run_query_with_plan(&ordinary, &sql, "partition binding").await?;
        let (actual, _) =
            run_query_with_plan(&optimized, &sql, "partition binding").await?;
        assert_eq!(actual, expected, "{sql}");
        assert!(!actual.iter().any(|row| row.starts_with("7 NULL ")));
    }
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let sql = query(
        "A",
        "WITH UNMATCHED ROWS",
        "opt > 0",
        "observe_number(mn) > 0 AND mn IS NOT NULL",
    );
    let mut observations = Vec::new();
    for ctx in [&ordinary, &optimized] {
        let called = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&called);
        ctx.register_udf(create_udf(
            "observe_number",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Volatile,
            Arc::new(move |args| {
                let count = match &args[0] {
                    ColumnarValue::Array(a) => a.len(),
                    ColumnarValue::Scalar(_) => 1,
                };
                counter.fetch_add(count, Ordering::Relaxed);
                Ok(args[0].clone())
            }),
        ));
        let (rows, plan) = run_query_with_plan(ctx, &sql, "volatile WHERE").await?;
        assert_eq!(matcher_rows_and_filter(&plan), (8, true));
        let calls = called.load(Ordering::Relaxed);
        assert!(calls > 0);
        observations.push((rows, calls));
    }
    assert_eq!(observations[0], observations[1]);

    let sql = query(
        "A",
        "WITH UNMATCHED ROWS",
        "opt > 0",
        "1 / opt > 0 AND mn IS NOT NULL",
    );
    for ctx in [ordinary, optimized] {
        let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
        assert!(
            !displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("synthetic_filter=")
        );
        let result = run_query_with_plan(&ctx, &sql, "fallible WHERE")
            .await
            .unwrap_err();
        assert!(
            result.to_string().to_lowercase().contains("divide by zero"),
            "{result}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn logically_nullable_encoded_columns_keep_their_physical_row_filter()
-> TestResult<()> {
    let dictionary = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0, 1, 0]),
        Arc::new(StringArray::from(vec![Some("v"), None])),
    )?;
    let run_ends = Int32Array::from(vec![1, 2, 3]);
    let runs = RunArray::<Int32Type>::try_new(
        &run_ends,
        &StringArray::from(vec![Some("v"), None, Some("v")]),
    )?;
    for encoded in [Arc::new(dictionary) as ArrayRef, Arc::new(runs)] {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ord", DataType::Int32, false),
            Field::new("v", encoded.data_type().clone(), false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])), encoded],
        )?;
        let sql = "SELECT ord FROM encoded MATCH_RECOGNIZE (ORDER BY ord
            ALL ROWS PER MATCH SHOW EMPTY MATCHES PATTERN (A*) DEFINE A AS ord > 0)
            WHERE v IS NOT NULL ORDER BY ord";
        for disabled in [true, false] {
            let ctx = context(8, disabled).await?;
            ctx.register_batch("encoded", batch.clone())?;
            let (rows, plan) =
                run_query_with_plan(&ctx, sql, "encoded logical null").await?;
            assert_eq!(rows, ["1", "3"]);
            let (raw, filter) = matcher_rows_and_filter(&plan);
            assert!(filter);
            assert_eq!(raw, 3);
        }
    }
    Ok(())
}
