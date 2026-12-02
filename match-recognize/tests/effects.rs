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

use datafusion::arrow::array::Array;
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionConfig;
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};
use std::time::Duration;

#[tokio::test]
async fn shared_graph_preserves_optional_candidate_effects() {
    let count_sql = "WITH input(seq) AS (VALUES (1), (2), (3), (4), (5))
        SELECT first_seq, last_seq, n FROM input MATCH_RECOGNIZE (
          ORDER BY seq MEASURES FIRST(A.seq) AS first_seq, LAST(A.seq) AS last_seq,
            COUNT(A.*) AS n ONE ROW PER MATCH PATTERN (A+)
          DEFINE A AS COUNT(A.*) <= 2) ORDER BY first_seq";
    let guarded_sql = "WITH input(seq, flag) AS
          (VALUES (1, true), (2, true), (3, true), (4, false), (5, true))
        SELECT first_seq, last_seq, n FROM input MATCH_RECOGNIZE (
          ORDER BY seq MEASURES FIRST(A.seq) AS first_seq, LAST(A.seq) AS last_seq,
            COUNT(A.*) AS n ONE ROW PER MATCH PATTERN (A+)
          DEFINE A AS flag AND COUNT(A.*) <= 2) ORDER BY first_seq";
    for batch_size in [1, 2] {
        for (registers, managed) in [(true, true), (false, true), (false, false)] {
            let mut matching = MatchRecognizeConfig::default();
            matching.diagnostics.disable_parallel_no_partition = true;
            matching.limits.yield_slice_micros = 1;
            matching.diagnostics.disable_register_aggregate_backend = !registers;
            matching.diagnostics.disable_managed_aggregates = !managed;
            let mut config = SessionConfig::new()
                .with_batch_size(batch_size)
                .with_target_partitions(1);
            config.options_mut().extensions.insert(matching);
            let ctx = new_match_recognize_context(
                SessionStateBuilder::new()
                    .with_default_features()
                    .with_config(config),
            )
            .unwrap();
            for (sql, expected) in [
                (count_sql, vec!["1 2 2", "3 4 2", "5 5 1"]),
                (guarded_sql, vec!["1 2 2", "3 3 1", "5 5 1"]),
            ] {
                let batches = tokio::time::timeout(Duration::from_secs(15), async {
                    ctx.sql(sql).await.unwrap().collect().await.unwrap()
                })
                .await
                .expect("optional effects must resume and complete");
                let actual = batches
                    .iter()
                    .flat_map(|batch| {
                        (0..batch.num_rows()).map(|row| {
                            batch
                                .columns()
                                .iter()
                                .map(|column| {
                                    if column.is_null(row) {
                                        "NULL".to_owned()
                                    } else {
                                        array_value_to_string(column.as_ref(), row)
                                            .unwrap()
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual, expected,
                    "batch={batch_size}, registers={registers}, managed={managed}"
                );
            }
        }
    }
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE into AND/OR eagerly evaluating volatile branches (fixed in DataFusion 56).
/*
#[tokio::test]
async fn volatile_pair_filter_keeps_one_selection_per_history_row() {
    use datafusion::arrow::array::{BooleanArray, Int64Array};
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    use std::sync::{Arc, Mutex};

    const QUERY_TEMPLATE: &str = "WITH input(seq, x, y) AS (
          VALUES (1, 1.0, 1.0), (2, 2.0, 2.0), (3, 3.0, 3.0))
        SELECT first_seq, last_seq, n FROM input MATCH_RECOGNIZE (
          ORDER BY seq MEASURES FIRST(A.seq) AS first_seq, LAST(B.seq) AS last_seq,
            COUNT(*) AS n ONE ROW PER MATCH PATTERN (A{2} B)
          DEFINE A AS TRUE, B AS
            COALESCE(CORR(x, y) FILTER (WHERE FILTER_CONDITION), 0) > 0
        ) ORDER BY first_seq";
    for batch_size in [1, 8192] {
        let mut matching = MatchRecognizeConfig::default();
        matching.diagnostics.disable_parallel_no_partition = true;
        let mut config = SessionConfig::new()
            .with_batch_size(batch_size)
            .with_target_partitions(1);
        config.options_mut().extensions.insert(matching);
        let ctx = new_match_recognize_context(
            SessionStateBuilder::new()
                .with_default_features()
                .with_config(config),
        )
        .unwrap();
        let visits = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&visits);
        ctx.register_udf(create_udf(
            "observed_pair_filter",
            vec![datafusion::arrow::datatypes::DataType::Int64],
            datafusion::arrow::datatypes::DataType::Boolean,
            Volatility::Volatile,
            Arc::new(move |args| {
                let rows = match &args[0] {
                    ColumnarValue::Array(array) => array.len(),
                    ColumnarValue::Scalar(_) => 1,
                };
                let values = args[0].clone().into_array(rows)?;
                let values = values.as_any().downcast_ref::<Int64Array>().unwrap();
                let mut visits = observed.lock().unwrap();
                let result = (0..rows)
                    .map(|row| {
                        visits.push(values.value(row));
                        visits.len() % 2 == 1
                    })
                    .collect::<Vec<_>>();
                Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(result))))
            }),
        ));

        for (filter, ordinary) in
            [("observed_pair_filter(seq)", false), ("seq <> 2", true)]
        {
            let sql = QUERY_TEMPLATE.replace("FILTER_CONDITION", filter);
            let (batches, plan) = tokio::time::timeout(Duration::from_secs(15), async {
                let frame = ctx.sql(&sql).await.unwrap();
                let physical = frame.create_physical_plan().await.unwrap();
                let plan = datafusion::physical_plan::displayable(physical.as_ref())
                    .indent(false)
                    .to_string();
                let batches =
                    datafusion::physical_plan::collect(physical, ctx.task_ctx())
                        .await
                        .unwrap();
                (batches, plan)
            })
            .await
            .expect("filtered aggregate effects must complete");
            let actual = batches
                .iter()
                .flat_map(|batch| {
                    (0..batch.num_rows()).map(|row| {
                        batch
                            .columns()
                            .iter()
                            .map(|column| {
                                array_value_to_string(column.as_ref(), row).unwrap()
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                })
                .collect::<Vec<_>>();
            assert_eq!(
                actual,
                ["1 3 3"],
                "batch={batch_size}, ordinary={ordinary}, visits={:?}, plan={plan}",
                visits.lock().unwrap()
            );
            if ordinary {
                assert!(plan.contains("B: Incremental"), "{plan}");
            } else {
                assert!(plan.contains("B: Deferred"), "{plan}");
                assert_eq!(
                    *visits.lock().unwrap(),
                    [1, 2, 3],
                    "one FILTER occurrence must visit each history row once; batch={batch_size}, plan={plan}"
                );
            }
        }
    }
}
*/

#[tokio::test]
async fn count_tautology_keeps_reached_volatile_arguments() {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::logical_expr::{Volatility, create_udf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let ctx = new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1)),
    )
    .unwrap();
    let visits = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&visits);
    ctx.register_udf(create_udf(
        "observed_count_value",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let rows = match &args[0] {
                datafusion::logical_expr::ColumnarValue::Array(array) => array.len(),
                datafusion::logical_expr::ColumnarValue::Scalar(_) => 1,
            };
            observed.fetch_add(rows, Ordering::Relaxed);
            Ok(args[0].clone())
        }),
    ));
    for (label, sql, expected) in [
        (
            "ordinary native aggregate",
            "WITH input(v) AS (VALUES (1), (2), (3))
             SELECT COUNT(observed_count_value(v)) >= 0 FROM input",
            "true",
        ),
        (
            "reached match aggregate",
            "WITH input(v) AS (VALUES (1), (2), (3))
             SELECT n FROM input MATCH_RECOGNIZE (
               ORDER BY v MEASURES COUNT(*) AS n ONE ROW PER MATCH
               PATTERN (A{2} B) DEFINE A AS TRUE,
               B AS COUNT(observed_count_value(v)) >= 0)",
            "3",
        ),
    ] {
        visits.store(0, Ordering::Relaxed);
        let batches = tokio::time::timeout(Duration::from_secs(15), async {
            ctx.sql(sql).await.unwrap().collect().await.unwrap()
        })
        .await
        .expect("count effects must complete");
        let values = batches
            .iter()
            .flat_map(|batch| {
                (0..batch.num_rows()).map(move |row| {
                    array_value_to_string(batch.column(0).as_ref(), row).unwrap()
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(values, [expected], "{label}");
        assert_eq!(visits.load(Ordering::Relaxed), 3, "{label}");
    }
}
