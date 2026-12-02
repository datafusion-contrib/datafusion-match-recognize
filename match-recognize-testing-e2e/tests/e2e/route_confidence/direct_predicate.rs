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

//! SQL-visible results, route selection and demanded errors for direct predicates.

#[allow(unused_imports)]
use super::confidence::{
    ConfidenceContextBuilder, TestResult, collect_dataframe_with_plan, explain_text,
    run_query_lines, run_query_with_plan,
};
#[allow(unused_imports)]
use datafusion::common::{ScalarValue, tree_node::TreeNode};
use datafusion::physical_plan::displayable;
use datafusion_match_recognize::MatchRecognizeConfig;

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE/IN expressions differently from DataFusion 56 (PR #25187), altering vm:direct-expr vs vm:fallback route expectations.
/*
#[tokio::test]
async fn direct_predicate_sql_rows_and_demanded_errors() -> TestResult<()> {
    const INPUT: &str = "WITH raw(part, ord, kind, qty) AS (VALUES \
        (1, 1, 'A', 200), (1, 2, 'B', 300), \
        (2, 1, 'A', NULL), (2, 2, 'B', 400), \
        (3, 1, 'A', -1), (3, 2, 'B', 500)), \
        input AS (SELECT part, ord, kind, CAST(qty AS DECIMAL(9,2)) AS price FROM raw) ";
    let query = |predicate| {
        format!(
            "{INPUT} SELECT part, ord, price FROM input MATCH_RECOGNIZE (\
        PARTITION BY part ORDER BY ord ALL ROWS PER MATCH PATTERN (A B) \
        DEFINE A AS kind = 'A', B AS {predicate}) ORDER BY part, ord"
        )
    };
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    // An exact decimal comparison and nullable COUNT use independent managed slots.
    let sql = query("SUM(A.price) > CAST(100 AS DECIMAL(9,2)) OR COUNT(A.price) = 0");
    let (batches, plan) = collect_dataframe_with_plan(ctx.sql(&sql).await?).await?;
    let display = displayable(plan.as_ref()).indent(true).to_string();
    assert!(display.contains("B: Incremental"), "{display}");
    assert!(display.contains("+DirectPredicateExpr"), "{display}");
    let observed = plan.exists(|node| {
        Ok(node
            .metrics()
            .and_then(|m| m.sum_by_name("route.evaluator.direct_expr"))
            .is_some_and(|value| value.as_usize() > 0))
    })?;
    assert!(observed, "direct evaluations in {display}");
    let mut actual = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            actual.push((
                ScalarValue::try_from_array(batch.column(0), row)?,
                ScalarValue::try_from_array(batch.column(1), row)?,
                ScalarValue::try_from_array(batch.column(2), row)?,
            ));
        }
    }
    let expected = [
        (1, 1, Some(20_000)),
        (1, 2, Some(30_000)),
        (2, 1, None),
        (2, 2, Some(40_000)),
    ]
    .map(|(p, ord, px)| {
        (
            ScalarValue::Int64(Some(p)),
            ScalarValue::Int64(Some(ord)),
            ScalarValue::Decimal128(px, 9, 2),
        )
    });
    assert_eq!(actual, expected);
    for (condition, anchored_first) in [
        (
            "CASE WHEN FIRST(A.price) IS NULL THEN TRUE ELSE FIRST(A.price) > CAST(100 AS DECIMAL(9,2)) END",
            true,
        ),
        (
            "SUM(A.price) IS NULL OR price - SUM(A.price) <= CAST(100 AS DECIMAL(9,2))",
            false,
        ),
    ] {
        let conditional = query(condition);
        let (branches, branch_plan) =
            collect_dataframe_with_plan(ctx.sql(&conditional).await?).await?;
        let display = displayable(branch_plan.as_ref()).indent(true).to_string();
        if anchored_first {
            assert!(display.contains("@A:Registers"), "{display}");
            assert!(!display.contains("StoreFirst"), "{display}");
        }
        let evaluator = if anchored_first {
            "B: Incremental{vm:fallback:"
        } else {
            "+DirectPredicateExpr"
        };
        assert!(display.contains(evaluator), "{display}");
        let selected = branches
            .iter()
            .flat_map(|batch| {
                (0..batch.num_rows()).map(|row| {
                    (
                        ScalarValue::try_from_array(batch.column(0), row).unwrap(),
                        ScalarValue::try_from_array(batch.column(1), row).unwrap(),
                        ScalarValue::try_from_array(batch.column(2), row).unwrap(),
                    )
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(selected, expected);
    }
    for (guard, fault) in [("= 0", false), ("< 0", true)] {
        let sql = format!(
            "WITH input(ord, kind, den) AS (VALUES (1, 'A', 0), (2, 'B', 1)) \
            SELECT ord FROM input MATCH_RECOGNIZE (ORDER BY ord ALL ROWS PER MATCH PATTERN (A B) \
            DEFINE A AS kind = 'A', B AS SUM(A.den) {guard} OR 10 / SUM(A.den) > 0) ORDER BY ord"
        );
        let display = explain_text(&ctx, &sql, "checked RHS").await?;
        assert!(display.contains("B: Incremental{vm:fallback:"), "{display}");
        let rows = run_query_lines(&ctx, &sql, "checked RHS").await;
        if fault {
            let message = rows.expect_err("selected RHS divides by zero").to_string();
            assert!(
                message.to_lowercase().contains("divide by zero"),
                "{message}"
            );
        } else {
            assert_eq!(rows?, ["1", "2"]);
        }
    }
    let fallback = query("LENGTH(CAST(SUM(A.price) AS VARCHAR)) > 0");
    let (rows, plan) = collect_dataframe_with_plan(ctx.sql(&fallback).await?).await?;
    assert_eq!(rows.iter().map(|batch| batch.num_rows()).sum::<usize>(), 4);
    let display = displayable(plan.as_ref()).indent(true).to_string();
    assert!(display.contains("B: Incremental{vm:fallback:"), "{display}");
    Ok(())
}
*/

#[tokio::test]
async fn proposed_last_preserves_nulls_and_only_evaluates_demanded_rows() -> TestResult<()>
{
    let sql = "WITH input(ord, kind, qty) AS (VALUES
        (1,'B',0),(2,'A',-7),(3,'A',10),(4,'B',2),(5,'A',11),(6,'B',NULL))
        SELECT ord FROM input MATCH_RECOGNIZE (ORDER BY ord ALL ROWS PER MATCH
        PATTERN (A+ B) DEFINE A AS kind='A', B AS kind='B' AND LAST(A.qty)>0
        AND CASE WHEN LAST(B.qty) IS NULL THEN TRUE ELSE 10 / LAST(B.qty) = 5 END)
        ORDER BY ord";
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let (rows, plan) = run_query_with_plan(&ctx, sql, "proposed LAST").await?;
    assert_eq!(rows, ["2", "3", "4", "5", "6"]);
    let display = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        display.contains("B: Incremental") && display.contains("@A:Registers"),
        "{display}"
    );
    assert!(
        display.contains("=last_value(") && !display.contains("@B:"),
        "{display}"
    );
    let reachable = sql.replace("(4,'B',2)", "(4,'B',0)");
    let error = run_query_lines(&ctx, &reachable, "demanded proposed LAST")
        .await
        .expect_err("the reached candidate divides by zero");
    assert!(
        error.to_string().to_lowercase().contains("divide by zero"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn selected_measures_agree_with_sql_groups_on_nullable_inputs() -> TestResult<()> {
    use datafusion::arrow::compute::concat_batches;

    for batch_size in [2, 8192] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 2, MatchRecognizeConfig::default())
                .build()
                .await?;
        for ty in [
            "Int32",
            "Int64",
            "Float64",
            "Decimal128(18, 6)",
            "Decimal128(38, 6)",
        ] {
            // Each tenant has two segments. Interleaved NULLs distinguish
            // COUNT(*) from COUNT(x), while the endpoints are ordered and non-NULL.
            let input = format!(
                "WITH readings AS (SELECT value AS seq, value/10 AS tenant,
                 (value%10)/5 AS segment, value%5 AS pos,
                 arrow_cast(CASE WHEN value%5=2 THEN NULL ELSE value%7-3 END, '{ty}') AS x
                 FROM generate_series(0,29))"
            );
            let aggregates = "SUM(x) AS total, AVG(x) AS mean, MIN(x) AS low,
                              MAX(x) AS high, COUNT(*) AS n, COUNT(x) AS present";
            let ordinary = format!(
                "{input} SELECT tenant, MIN(seq) AS lo, {aggregates},
                 FIRST_VALUE(x ORDER BY seq) AS opening, LAST_VALUE(x ORDER BY seq) AS closing
                 FROM readings GROUP BY tenant,segment ORDER BY tenant,lo"
            );
            let reference = ctx.sql(&ordinary).await?.collect().await?;
            let reference = concat_batches(&reference[0].schema(), &reference)?;
            assert_eq!(reference.num_rows(), 6);
            let matcher = format!(
                "{input} SELECT tenant,lo,total,mean,low,high,n,present,opening,closing
                 FROM readings MATCH_RECOGNIZE (PARTITION BY tenant ORDER BY seq MEASURES
                 FIRST(seq) AS lo, {aggregates}, FIRST(x) AS opening, LAST(x) AS closing
                 ONE ROW PER MATCH PATTERN (S R+)
                 DEFINE S AS pos=0, R AS pos>0 AND COUNT(R.seq)<=5)
                 ORDER BY tenant,lo"
            );
            for (disable_registers, backend) in
                [(false, ":Registers"), (true, ":Accumulator")]
            {
                ctx.sql(&format!(
                    "SET match_recognize.diagnostics.disable_register_aggregate_backend = {disable_registers}"
                )).await?;
                let (actual, plan) =
                    collect_dataframe_with_plan(ctx.sql(&matcher).await?).await?;
                let display = displayable(plan.as_ref()).indent(true).to_string();
                assert!(display.contains(backend), "{ty} {display}");
                if ty == "Decimal128(38, 6)" {
                    // AVG widens its intermediate to Decimal256, which the
                    // selected-summary reducer does not support.
                    assert!(display.contains("AggregateExec"), "{ty} {display}");
                } else {
                    assert!(display.contains("selected_summaries=["), "{ty} {display}");
                    assert!(!display.contains("AggregateExec"), "{ty} {display}");
                }
                assert!(!actual.is_empty(), "{ty} {backend}");
                let actual = concat_batches(&actual[0].schema(), &actual)?;
                assert_eq!(
                    actual.columns(),
                    reference.columns(),
                    "{ty} {backend} batch={batch_size}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn abs_sibling_overflow_follows_ordered_acceptance() -> TestResult<()> {
    for route in [
        super::RouteConfig::Default,
        super::RouteConfig::NoManagedAggregates,
    ] {
        let ctx = ConfidenceContextBuilder::new(8, 1, route.match_recognize_config())
            .build()
            .await?;
        for rows in [1, 2] {
            for complete_prefix in [false, true] {
                let tail = if rows == 2 { ", (2, 0)" } else { "" };
                let (pattern, define_c) = if complete_prefix {
                    ("(A | B)+", "")
                } else {
                    ("(A C | B)+", ", C AS TRUE")
                };
                let sql = format!(
                    "WITH t(ord, x) AS (VALUES
                    (1, CAST(-9223372036854775807 AS BIGINT) - 1){tail})
                    SELECT * FROM t MATCH_RECOGNIZE (
                        ORDER BY ord MEASURES COUNT(*) AS n ONE ROW PER MATCH
                        PATTERN ({pattern})
                        DEFINE A AS COUNT(A.*) >= 1,
                               B AS ABS(MIN(B.x)) > 0{define_c}
                    )"
                );
                let result = ctx.sql(&sql).await?.collect().await;
                if complete_prefix {
                    // A accepts before B is reached; even its fallible aggregate
                    // predicate cannot run after the ordered row cutoff.
                    let batches = result?;
                    assert_eq!(
                        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                        1
                    );
                    let batch =
                        batches.iter().find(|batch| batch.num_rows() != 0).unwrap();
                    assert_eq!(
                        ScalarValue::try_from_array(batch.column(0), 0)?,
                        ScalarValue::Int64(Some(rows))
                    );
                } else {
                    // AC has not accepted on the first row. B remains demanded,
                    // including when enough input exists to finish AC later.
                    let error = result
                        .expect_err("a reached sibling ABS(i64::MIN) must overflow");
                    assert!(
                        error.to_string().to_lowercase().contains("overflow"),
                        "{route:?}: {error}"
                    );
                }
            }
        }
    }
    Ok(())
}
