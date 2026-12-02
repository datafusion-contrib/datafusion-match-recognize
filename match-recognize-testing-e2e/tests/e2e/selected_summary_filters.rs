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

//! ONE ROW and DEFINE aggregation must apply FILTER before evaluating selected inputs.

use crate::support::confidence;

use confidence::{ConfidenceContextBuilder, TestResult, explain_text, run_query_lines};
use datafusion::arrow::array::{BooleanArray, Int64Array};
use datafusion::arrow::datatypes::DataType;
use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::MatchRecognizeConfig;
use std::sync::{Arc, Mutex};

const INPUT: &str = "WITH input(p, i, tag, n) AS (
    VALUES (1, 1, 'A', 0), (1, 2, 'B', 6), (1, 3, 'B', 8),
           (2, 1, 'A', 0), (2, 2, 'B', 9), (2, 3, 'B', 20))";
const NUMERIC: &str = "SELECT p, first_n, last_n, minimum, ordered, nothing,
      CAST(covariance * 4 AS BIGINT) AS covariance4
    FROM input MATCH_RECOGNIZE (
      PARTITION BY p ORDER BY i
      MEASURES FIRST(B.n / (B.i - 1)) AS first_n,
        LAST(B.n / (B.i - 1)) AS last_n,
        MIN(n / (i - 1)) FILTER (WHERE i > 1) AS minimum,
        ARRAY_AGG(n / (i - 1) ORDER BY i DESC)
          FILTER (WHERE i > 1) AS ordered,
        MIN(n / (i - 1)) FILTER (WHERE i < 0) AS nothing,
        COVAR_POP(n / (i - 1), n ORDER BY i DESC)
          FILTER (WHERE i > 1) AS covariance
      ONE ROW PER MATCH PATTERN (A B{1,2})
      DEFINE A AS tag = 'A', B AS tag = 'B') ORDER BY p";

async fn context(batch_size: usize) -> TestResult<SessionContext> {
    let mut matching = MatchRecognizeConfig::default();
    matching.limits.yield_slice_micros = 1;
    ConfidenceContextBuilder::new(batch_size, 1, matching)
        .build()
        .await
}

async fn run(ctx: &SessionContext, sql: &str) -> TestResult<Vec<String>> {
    let text = explain_text(ctx, sql, "selected-summary filter").await?;
    assert!(!text.contains("selected_summaries=["), "{text}");
    assert!(text.contains("AggregateExec"), "{text}");
    run_query_lines(ctx, sql, "selected-summary filter")
        .await
        .map_err(|error| {
            std::io::Error::other(format!(
                "ordinary aggregation failed: {error}\nSQL:\n{sql}\nPlan:\n{text}"
            ))
            .into()
        })
}

fn reference(sql: &str) -> String {
    // Both bounds select exactly A B B on this input.
    assert_eq!(sql.matches("A B{1,2}").count(), 1);
    sql.replace("A B{1,2}", "A B+")
}

#[tokio::test]
async fn filters_protect_arguments_and_hard_ordering_expressions() -> TestResult<()> {
    for batch_size in [1, 3] {
        let ctx = context(batch_size).await?;
        let sql = format!("{INPUT} {NUMERIC}");
        let bounded = run(&ctx, &sql).await?;
        assert_eq!(
            bounded,
            ["1 6 4 4 [4, 6] NULL -4", "2 9 10 9 [10, 9] NULL 11"]
        );
        assert_eq!(bounded, run(&ctx, &reference(&sql)).await?);

        // COVAR_POP requires input ordering; ARRAY_AGG can order internally.
        // The planner guards fallible sort keys even when SortExec precedes FILTER.
        let fallible_order = sql.replace("ORDER BY i DESC", "ORDER BY 12 / (i - 1) DESC");
        assert_eq!(
            run(&ctx, &fallible_order).await?,
            ["1 6 4 4 [6, 4] NULL -4", "2 9 10 9 [9, 10] NULL 11"]
        );

        // NULL selections must also skip argument and ordering evaluation,
        // including aggregates with no selected rows at all.
        let sql = sql.replace(
            "FILTER (WHERE i > 1)",
            "FILTER (WHERE i < 0 OR CAST(NULL AS BOOLEAN))",
        );
        assert_eq!(run(&ctx, &sql).await?, run(&ctx, &reference(&sql)).await?);
    }
    Ok(())
}

fn observe_argument(ctx: &SessionContext, fail_on: i64) -> Arc<Mutex<Vec<i64>>> {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&trace);
    ctx.register_udf(create_udf(
        "edge_argument",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let count = match &args[0] {
                ColumnarValue::Array(array) => array.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            let array = args[0].clone().into_array(count)?;
            let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
            if values.values().contains(&fail_on) {
                return datafusion::common::exec_err!("selected endpoint argument error");
            }
            observed.lock().unwrap().extend_from_slice(values.values());
            Ok(args[0].clone())
        }),
    ));
    trace
}

#[tokio::test]
async fn filtered_order_evaluates_volatile_keys_once_per_selected_row() -> TestResult<()>
{
    let ctx = context(3).await?;
    let trace = observe_argument(&ctx, 1);
    let sql = format!(
        "{INPUT} SELECT p, covariance4 FROM input MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY i
            MEASURES CAST(COVAR_POP(n, n ORDER BY edge_argument(i))
                FILTER (WHERE i > 1) * 4 AS BIGINT) AS covariance4
            ONE ROW PER MATCH PATTERN (A B{{1,2}})
            DEFINE A AS tag = 'A', B AS tag = 'B') ORDER BY p"
    );
    assert_eq!(run(&ctx, &sql).await?, ["1 4", "2 121"]);
    assert_eq!(*trace.lock().unwrap(), [2, 3, 2, 3]);
    Ok(())
}

#[allow(dead_code)]
fn observe_filter(ctx: &SessionContext) -> Arc<Mutex<Vec<i64>>> {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&trace);
    ctx.register_udf(create_udf(
        "volatile_after_first",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args| {
            let count = match &args[0] {
                ColumnarValue::Array(array) => array.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            let array = args[0].clone().into_array(count)?;
            let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
            observed.lock().unwrap().extend_from_slice(values.values());
            let mask = BooleanArray::from_iter(values.iter().map(|v| v.map(|i| i > 1)));
            Ok(ColumnarValue::Array(Arc::new(mask)))
        }),
    ));
    trace
}

#[tokio::test]
async fn define_aggregate_filters_reject_non_boolean_conditions() -> TestResult<()> {
    let ctx = context(3).await?;
    for aggregate in ["SUM(A.n)", "COUNT(*)", "ARRAY_AGG(n)"] {
        for filter in ["1", "'true'"] {
            let sql = format!(
                "{INPUT} SELECT * FROM input MATCH_RECOGNIZE (
                    PARTITION BY p ORDER BY i
                    MEASURES COUNT(*) AS cnt
                    ONE ROW PER MATCH PATTERN (A+)
                    DEFINE A AS {aggregate} FILTER (WHERE {filter}) IS NOT NULL)"
            );
            let error = ctx.sql(&sql).await.expect_err(
                "non-Boolean DEFINE aggregate FILTER must fail during planning",
            );
            assert!(
                error.to_string().contains("FILTER must be Boolean"),
                "{sql}: {error}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn define_aggregates_reject_presorted_input_requirements() -> TestResult<()> {
    for deferred in [false, true] {
        let mut matching = MatchRecognizeConfig::default();
        matching.diagnostics.disable_managed_aggregates = deferred;
        let ctx = ConfidenceContextBuilder::new(2, 1, matching)
            .build()
            .await?;
        for (aggregate, args) in [
            ("COVAR_POP", "x, x"),
            ("COVAR_SAMP", "x, x"),
            ("COVAR", "x, x"),
            ("REGR_SXY", "x, y"),
        ] {
            // Reversing these inputs changes floating-point covariance. DEFINE
            // must reject the required sort instead of using matcher arrival order.
            let sql = format!(
                "WITH input(i, x, y) AS (
                    VALUES (1, CAST(10000000000000000 AS DOUBLE),
                               CAST(10000000000000000 AS DOUBLE)),
                           (2, CAST(10000000000000002 AS DOUBLE),
                               CAST(10000000000000002 AS DOUBLE)))
                SELECT cnt FROM input MATCH_RECOGNIZE (
                    ORDER BY i MEASURES COUNT(*) AS cnt
                    ONE ROW PER MATCH PATTERN (A+)
                    DEFINE A AS COALESCE(
                        {aggregate}({args} ORDER BY i DESC), 0) >= 0)"
            );
            let error = ctx
                .sql(&sql)
                .await?
                .create_physical_plan()
                .await
                .expect_err("DEFINE cannot supply presorted aggregate input");
            let route = if deferred { "Deferred" } else { "managed" };
            let message = error.to_string();
            assert!(
                message.contains(&format!("MATCH_RECOGNIZE {route} aggregate"))
                    && message.contains(
                        "cannot apply ORDER BY because its accumulator \
                         requires presorted input"
                    ),
                "{sql}: {error}"
            );

            // The same functions remain supported without aggregate ORDER BY.
            let unordered = sql.replace(" ORDER BY i DESC", "");
            assert_eq!(
                run_query_lines(&ctx, &unordered, "define unordered covariance").await?,
                ["2"]
            );
        }
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 Count::order_sensitivity defaults to HardRequirement instead of Insensitive (fixed in DataFusion 56).
/*
#[tokio::test]
async fn define_aggregate_filters_guard_inputs_with_insensitive_order_by()
-> TestResult<()> {
    for batch_size in [1, 3] {
        let ctx = context(batch_size).await?;
        let sql = format!(
            "{INPUT} SELECT p, total, cnt, last_i
            FROM input MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY i
                MEASURES SUM(n) AS total, COUNT(*) AS cnt, LAST(i) AS last_i
                ONE ROW PER MATCH
                PATTERN (A+)
                DEFINE A AS (
                    COALESCE(
                        SUM(n / (i - 1) ORDER BY 12 / (i - 1) DESC)
                            FILTER (WHERE i > 1),
                        0
                    ) <= 19
                    AND COALESCE(
                        MIN(n ORDER BY 12 / (i - 1)) FILTER (WHERE i > 1),
                        6
                    ) >= 6
                    AND COUNT(n ORDER BY 12 / (i - 1)) FILTER (WHERE i > 1) <= 2
                    AND COALESCE(
                        CAST(
                            VAR_POP(n / (i - 1) ORDER BY 12 / (i - 1) DESC)
                                FILTER (WHERE i > 1) * 4
                            AS BIGINT
                        ),
                        0
                    ) <= 12
                )
            ) ORDER BY p"
        );
        let plan = explain_text(&ctx, &sql, "define guarded order_by").await?;
        assert!(plan.contains(":Accumulator"), "{plan}");
        assert!(!plan.contains("deferred_evaluator=["), "{plan}");
        assert_eq!(
            run_query_lines(&ctx, &sql, "define guarded order_by").await?,
            ["1 14 3 3", "2 29 3 3"]
        );

        let null_filtered = sql.replace(
            "FILTER (WHERE i > 1)",
            "FILTER (WHERE i < 0 OR CAST(NULL AS BOOLEAN))",
        );
        assert_eq!(
            run_query_lines(&ctx, &null_filtered, "define null filtered order_by")
                .await?,
            ["1 14 3 3", "2 29 3 3"]
        );
    }

    for fail_on in [1, 3] {
        let ctx = context(3).await?;
        let trace = observe_argument(&ctx, fail_on);
        // VAR_POP drops insensitive ordering keys. Only its selected argument
        // occurrences run, once each; Deferred ARRAY_AGG below covers key evaluation.
        let sql = format!(
            "{INPUT} SELECT p, total, last_i
            FROM input MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY i
                MEASURES SUM(n) AS total, LAST(i) AS last_i
                ONE ROW PER MATCH
                PATTERN (A+)
                DEFINE A AS COALESCE(
                    CAST(
                        VAR_POP(edge_argument(i) ORDER BY edge_argument(i))
                            FILTER (WHERE i > 1) * 4
                        AS BIGINT
                    ),
                    0
                ) <= 1
            ) ORDER BY p"
        );
        let plan = explain_text(&ctx, &sql, "define volatile order_by").await?;
        assert!(plan.contains(":Accumulator"), "{plan}");
        assert!(!plan.contains("deferred_evaluator=["), "{plan}");
        let result = run_query_lines(&ctx, &sql, "define volatile order_by").await;
        if fail_on == 3 {
            let error = result.expect_err("selected row must still evaluate input");
            assert!(
                error
                    .to_string()
                    .contains("selected endpoint argument error"),
                "{error}"
            );
        } else {
            assert_eq!(result?, ["1 14 3", "2 29 3"]);
            assert_eq!(*trace.lock().unwrap(), [2, 3, 2, 3]);
        }
    }
    Ok(())
}
*/

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE into AND/OR eagerly evaluating volatile branches (fixed in DataFusion 56).
/*
#[tokio::test]
async fn define_deferred_aggregate_filters_evaluate_before_inputs_and_order_by()
-> TestResult<()> {
    for batch_size in [1, 3] {
        let ctx = context(batch_size).await?;
        let sql = format!(
            "{INPUT} SELECT p, total, cnt, last_i
            FROM input MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY i
                MEASURES SUM(n) AS total, COUNT(*) AS cnt, LAST(i) AS last_i
                ONE ROW PER MATCH
                PATTERN (A B+)
                DEFINE A AS tag = 'A',
                       B AS COALESCE(
                           ARRAY_ELEMENT(
                               ARRAY_AGG(n / (i - 1) ORDER BY 12 / (i - 1) ASC)
                                   FILTER (WHERE i > 1),
                               1
                           ),
                           0
                       ) <= 9
            ) ORDER BY p"
        );
        let plan = explain_text(&ctx, &sql, "define deferred array_agg filter").await?;
        assert!(plan.contains("B: Deferred"), "{plan}");
        assert!(plan.contains("deferred_evaluator=[stateful]"), "{plan}");
        assert_eq!(
            run_query_lines(&ctx, &sql, "define deferred array_agg filter").await?,
            ["1 14 3 3", "2 9 2 2"]
        );

        let null_filtered = sql.replace(
            "FILTER (WHERE i > 1)",
            "FILTER (WHERE i < 0 OR CAST(NULL AS BOOLEAN))",
        );
        assert_eq!(
            run_query_lines(&ctx, &null_filtered, "define deferred null filter").await?,
            ["1 14 3 3", "2 29 3 3"]
        );
    }

    // Volatile FILTER with a fallible ORDER BY key must stay on Deferred so the
    // filter runs once per row before evaluating arguments or ORDER BY keys.
    let ctx = context(3).await?;
    let filter_trace = observe_filter(&ctx);
    let volatile_filter_sql = format!(
        "{INPUT} SELECT p, total, cnt, last_i
        FROM input MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY i
            MEASURES SUM(n) AS total, COUNT(*) AS cnt, LAST(i) AS last_i
            ONE ROW PER MATCH
            PATTERN (A B+)
            DEFINE A AS tag = 'A',
                   B AS COALESCE(
                       SUM(n / (i - 1) ORDER BY 12 / (i - 1) DESC)
                           FILTER (WHERE volatile_after_first(i)),
                       0
                   ) <= 19
        ) ORDER BY p"
    );
    let plan = explain_text(
        &ctx,
        &volatile_filter_sql,
        "define deferred volatile filter",
    )
    .await?;
    assert!(plan.contains("B: Deferred"), "{plan}");
    assert!(plan.contains("deferred_evaluator=[stateful]"), "{plan}");
    assert_eq!(
        run_query_lines(
            &ctx,
            &volatile_filter_sql,
            "define deferred volatile filter"
        )
        .await?,
        ["1 14 3 3", "2 29 3 3"]
    );
    assert_eq!(*filter_trace.lock().unwrap(), [1, 2, 3, 1, 2, 3]);

    // Deferred volatile arguments skip filtered-out rows and preserve errors on
    // selected rows.
    for fail_on in [1, 3] {
        let ctx = context(3).await?;
        let trace = observe_argument(&ctx, fail_on);
        let sql = format!(
            "{INPUT} SELECT p, total, cnt, last_i
            FROM input MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY i
                MEASURES SUM(n) AS total, COUNT(*) AS cnt, LAST(i) AS last_i
                ONE ROW PER MATCH
                PATTERN (A B+)
                DEFINE A AS tag = 'A',
                       B AS ARRAY_LENGTH(
                           ARRAY_AGG(edge_argument(i) ORDER BY i DESC)
                               FILTER (WHERE i > 1)
                       ) <= 2
            ) ORDER BY p"
        );
        let plan = explain_text(&ctx, &sql, "define deferred volatile arg").await?;
        assert!(plan.contains("B: Deferred"), "{plan}");
        assert!(plan.contains("deferred_evaluator=[stateful]"), "{plan}");
        let result = run_query_lines(&ctx, &sql, "define deferred volatile arg").await;
        if fail_on == 3 {
            let error = result.expect_err("selected row must still evaluate input");
            assert!(
                error
                    .to_string()
                    .contains("selected endpoint argument error"),
                "{error}"
            );
        } else {
            assert_eq!(result?, ["1 14 3 3", "2 29 3 3"]);
            assert_eq!(*trace.lock().unwrap(), [2, 3, 2, 3]);
        }
    }
    Ok(())
}
*/

#[tokio::test]
async fn filters_skip_volatile_calls_but_keep_errors_in_selected_middle_rows()
-> TestResult<()> {
    for fail_on in [1, 3] {
        for unbounded in [false, true] {
            let ctx = context(3).await?;
            let trace = observe_argument(&ctx, fail_on);
            let sql = format!(
                "{INPUT} SELECT p, first_i, nothing, ordered
                FROM input MATCH_RECOGNIZE (PARTITION BY p ORDER BY i
                  MEASURES FIRST(edge_argument(B.i)) AS first_i,
                    MIN(edge_argument(i)) FILTER (WHERE i < 0) AS nothing,
                    ARRAY_AGG(i ORDER BY i) FILTER (WHERE i > 1) AS ordered
                  ONE ROW PER MATCH PATTERN (A B{{1,2}})
                  DEFINE A AS tag = 'A', B AS tag = 'B') ORDER BY p"
            );
            let sql = if unbounded { reference(&sql) } else { sql };
            let result = run(&ctx, &sql).await;
            if fail_on == 3 {
                let error =
                    result.expect_err("FIRST must still evaluate selected B rows");
                assert!(
                    error
                        .to_string()
                        .contains("selected endpoint argument error"),
                    "{error}"
                );
            } else {
                assert_eq!(result?, ["1 2 NULL [2, 3]", "2 2 NULL [2, 3]"]);
                assert_eq!(*trace.lock().unwrap(), [2, 3, 2, 3]);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn hybrid_guard_preserves_errors_and_volatility_in_deferred_operations()
-> TestResult<()> {
    for disable_managed_aggregates in [false, true] {
        for batch_size in [1, 3] {
            let mut matching = MatchRecognizeConfig::default();
            matching.limits.yield_slice_micros = 1;
            matching.diagnostics.disable_managed_aggregates = disable_managed_aggregates;
            let ctx = ConfidenceContextBuilder::new(batch_size, 1, matching)
                .build()
                .await?;

            for (predicate, expect_hybrid) in [
                ("SUM(A.x) >= 0 AND SUM(10 / B.x) > 0 OR ord = 2", true),
                ("SUM(10 / A.x) > 0 OR ord = 2", false),
                ("SUM(A.x) FILTER (WHERE 10 / A.x > 0) > 0 OR ord = 2", false),
                (
                    "ARRAY_AGG(A.x ORDER BY 10 / x) IS NOT NULL OR ord = 2",
                    false,
                ),
            ] {
                let sql = format!(
                    "WITH input(ord, phase, x) AS (VALUES (1, 'A', 0), (2, 'B', 0))
                    SELECT ord FROM input MATCH_RECOGNIZE (
                        ORDER BY ord
                        ALL ROWS PER MATCH
                        PATTERN (A B)
                        DEFINE
                            A AS phase = 'A'
                                AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1,
                            B AS {predicate}
                    ) ORDER BY ord"
                );
                let plan = explain_text(&ctx, &sql, predicate).await?;
                let expected_route = if expect_hybrid && !disable_managed_aggregates {
                    "B: Hybrid"
                } else {
                    "B: Deferred"
                };
                assert!(
                    plan.contains(expected_route),
                    "expected {expected_route} for {predicate}:\n{plan}"
                );
                let error = run_query_lines(&ctx, &sql, predicate)
                    .await
                    .expect_err("fallible deferred operation must not be short-circuited")
                    .to_string()
                    .to_ascii_lowercase();
                assert!(
                    error.contains("divide by zero"),
                    "{predicate} (disable_managed_aggregates={disable_managed_aggregates}, batch_size={batch_size}): {error}"
                );
            }

            let _trace = observe_argument(&ctx, 0);
            let volatile_sql =
                "WITH input(ord, phase, x) AS (VALUES (1, 'A', 0), (2, 'B', 1))
                SELECT ord FROM input MATCH_RECOGNIZE (
                    ORDER BY ord
                    ALL ROWS PER MATCH
                    PATTERN (A B)
                    DEFINE
                        A AS phase = 'A'
                            AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1,
                        B AS SUM(edge_argument(A.x)) > 0 OR ord = 2
                ) ORDER BY ord";
            let error =
                run_query_lines(&ctx, volatile_sql, "hybrid volatile deferred arg")
                    .await
                    .expect_err(
                        "volatile deferred operation error must not be short-circuited",
                    )
                    .to_string();
            assert!(
                error.contains("selected endpoint argument error"),
                "{error}"
            );
        }
    }
    Ok(())
}
