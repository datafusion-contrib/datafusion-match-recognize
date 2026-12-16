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

use super::*;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::{collect, displayable};
use datafusion::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};
use std::path::Path;

#[tokio::test]
async fn streaming_benchmark_windows_match_datafusion() -> TestResult<()> {
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files/benchmarks");
    let files = [
        ("core/c14_all_rows_offset_and_compound_nav.slt.part", 2),
        ("core/c15_all_rows_exclusion_skip_first.slt.part", 6),
        ("core/c16_all_rows_show_empty.slt.part", 7),
        ("core/c21_tiny_partitions_stateful_all_rows.slt.part", 2),
        (
            "tpcds/queries/q09_all_rows_unmatched_wide_passthrough.slt.part",
            2,
        ),
    ];
    for batch_size in [1, 3, 1024] {
        let context =
            ConfidenceContextBuilder::new(batch_size, 4, MatchRecognizeConfig::default())
                .build()
                .await?;
        for sql in [
            "CREATE TABLE orders AS SELECT * FROM (VALUES
                (1, 1, 1, 10.0), (1, 2, 2, 160000.0), (1, 3, 3, 170000.0),
                (1, 4, 4, 180000.0), (2, 1, 5, 10.0), (2, 2, 6, 160000.0), (2, 3, 7, 170000.0)
             ) t(o_custkey, o_orderdate, o_orderkey, o_totalprice)",
            "CREATE TABLE lineitem AS SELECT * FROM (VALUES
                (1, 1, 1, 1, 10, 0.01, 0.02, 10.0),
                (1, 2, 1, 2, 20, 0.08, 0.02, 20.0),
                (1, 3, 1, 3, 35, 0.09, 0.02, 30.0),
                (1, 4, 1, 4, 40, 0.05, 0.00, 40.0),
                (2, 1, 2, 1, 10, 0.01, 0.02, 10.0),
                (2, 2, 2, 2, 35, 0.08, 0.02, 20.0),
                (2, 3, 2, 3, 40, 0.05, 0.00, 30.0)
             ) t(l_orderkey, l_linenumber, l_partkey, l_shipdate, l_quantity, l_discount, l_tax, l_extendedprice)",
            "CREATE TABLE item AS SELECT 1 AS i_item_sk, 'cat' AS i_category, 'brand' AS i_brand",
            "CREATE TABLE store_sales AS SELECT 1 AS ss_customer_sk, n AS ss_sold_date_sk,
                n AS ss_sold_time_sk, n AS ss_ticket_number, 1 AS ss_item_sk,
                1 AS ss_quantity, 2.0 AS ss_sales_price,
                CASE WHEN n BETWEEN 2 AND 5 THEN 3000.0 ELSE 10.0 END AS ss_net_paid,
                1.0 AS ss_net_profit, 0.0 AS ss_coupon_amt FROM generate_series(1, 7) t(n)",
        ] { context.sql(sql).await?.collect().await?; }
        let baseline = DefaultPhysicalPlanner::with_extension_planners(vec![
            datafusion_match_recognize::advanced::physical_extension_planner(),
        ]);
        for (file, expected_row_count) in files {
            let parsed = parse_test_case_file(&root.join(file))?;
            let sql = &parsed.cases[0].commands[0].sql;
            let df = context.sql(sql).await?;
            let logical = df.into_optimized_plan()?;
            let reference = baseline
                .create_physical_plan(&logical, &context.state())
                .await?;
            let actual = context.state().create_physical_plan(&logical).await?;
            let text = displayable(actual.as_ref()).indent(false).to_string();
            assert!(
                text.contains("StreamingMatchWindowExec"),
                "{file}, batch={batch_size}: {text}"
            );
            if file.contains("c14_") {
                assert!(
                    actual.exists(|node| Ok(node.name()
                        == "StreamingMatchWindowExec"
                        && node.schema().fields().len()
                            - node.children()[0].schema().fields().len()
                            == 4))?,
                    "C14 must stream its outer four offset measures: {text}"
                );
            }
            if file.contains("c16_") {
                assert!(
                    !text.lines().any(|line| line.contains("RepartitionExec")
                        && line.contains("__mr_match_number")),
                    "{text}"
                );
            }
            actual.apply(|node| {
                if node.name() == "StreamingMatchWindowExec" {
                    let mut child = node.children()[0].as_ref();
                    while matches!(child.name(), "ProjectionExec" | "FilterExec") {
                        child = child.children()[0].as_ref();
                    }
                    assert!(
                        !matches!(child.name(), "SortExec" | "RepartitionExec"),
                        "{file}: {text}"
                    );
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            let expected = collect(reference, context.task_ctx()).await?;
            let actual = collect(actual, context.task_ctx()).await?;
            for (label, batches) in [("reference", &expected), ("streaming", &actual)] {
                assert_eq!(
                    batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                    expected_row_count,
                    "{file}, batch={batch_size}: {label} row count"
                );
            }
            assert_eq!(
                pretty_format_batches(&actual)?.to_string(),
                pretty_format_batches(&expected)?.to_string(),
                "{file}, batch={batch_size}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn streaming_declines_unmasked_unmatched_and_noncausal_windows() -> TestResult<()> {
    use datafusion::common::tree_node::Transformed;
    use datafusion::logical_expr::{Expr, LogicalPlan, WindowFrame, WindowFrameBound};
    let context = ConfidenceContextBuilder::new(1, 4, MatchRecognizeConfig::default())
        .build()
        .await?;
    let logical = context
        .sql(
            "WITH rows(p, ord, keep) AS (
        VALUES (1, 1, false), (1, 2, true), (1, 3, true), (1, 4, false))
        SELECT p, ord, n FROM rows MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY ord MEASURES COUNT(A.ord) AS n
            ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A+) DEFINE A AS keep)
        ORDER BY p, ord",
        )
        .await?
        .into_optimized_plan()?;
    let admitted = context.state().create_physical_plan(&logical).await?;
    assert!(admitted.exists(|node| Ok(node.name() == "StreamingMatchWindowExec"))?);
    for variant in 0..3 {
        let modified = logical
            .clone()
            .transform_up(|plan| {
                let LogicalPlan::Window(mut w) = plan else {
                    return Ok(Transformed::no(plan));
                };
                w.window_expr = w
                    .window_expr
                    .into_iter()
                    .map(|expr| {
                        expr.transform_up(|expr| {
                            let Expr::WindowFunction(mut fun) = expr else {
                                return Ok(Transformed::no(expr));
                            };
                            match variant {
                                0 => fun.params.filter = None,
                                1 => {
                                    fun.params.null_treatment = Some(
                                        datafusion::logical_expr::expr::NullTreatment::IgnoreNulls,
                                    )
                                }
                                _ => {
                                    fun.params.window_frame = WindowFrame::new_bounds(
                                        fun.params.window_frame.units,
                                        fun.params.window_frame.start_bound.clone(),
                                        WindowFrameBound::Following(
                                            datafusion::common::ScalarValue::UInt64(
                                                Some(1),
                                            ),
                                        ),
                                    )
                                }
                            }
                            Ok(Transformed::yes(Expr::WindowFunction(fun)))
                        })
                        .map(|result| result.data)
                    })
                    .collect::<datafusion::common::Result<_>>()?;
                Ok(Transformed::yes(LogicalPlan::Window(w)))
            })?
            .data;
        let plan = context.state().create_physical_plan(&modified).await?;
        assert!(
            !plan.exists(|node| Ok(node.name() == "StreamingMatchWindowExec"))?,
            "variant {variant}"
        );
        collect(plan, context.task_ctx()).await?;
    }
    Ok(())
}

#[tokio::test]
async fn standard_first_last_value_preserve_selected_nulls() -> TestResult<()> {
    use datafusion::common::tree_node::Transformed;
    use datafusion::functions_window::nth_value::{first_value_udwf, last_value_udwf};
    use datafusion::logical_expr::{Expr, LogicalPlan, WindowFunctionDefinition};
    let context = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let logical = context
        .sql(
            "WITH rows(p, ord, v) AS (
        VALUES (1, 1, CAST(NULL AS BIGINT)), (1, 2, 10), (1, 3, 20),
               (1, 4, CAST(NULL AS BIGINT)))
        SELECT ord, f, l FROM rows MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY ord MEASURES FIRST(v) AS f, LAST(v) AS l
            ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS true) ORDER BY ord",
        )
        .await?
        .into_optimized_plan()?;
    let logical = logical
        .transform_up(|plan| {
            let LogicalPlan::Window(mut window) = plan else {
                return Ok(Transformed::no(plan));
            };
            window.window_expr = window
                .window_expr
                .into_iter()
                .map(|expr| {
                    expr.transform_up(|expr| {
                        let Expr::WindowFunction(mut fun) = expr else {
                            return Ok(Transformed::no(expr));
                        };
                        let first = fun.fun.name() == "first";
                        fun.fun = WindowFunctionDefinition::WindowUDF(if first {
                            first_value_udwf()
                        } else {
                            last_value_udwf()
                        });
                        fun.params.args.truncate(1);
                        Ok(Transformed::yes(Expr::WindowFunction(fun)))
                    })
                    .map(|result| result.data)
                })
                .collect::<datafusion::common::Result<_>>()?;
            Ok(Transformed::yes(LogicalPlan::Window(window)))
        })?
        .data;
    let reference = DefaultPhysicalPlanner::with_extension_planners(vec![
        datafusion_match_recognize::advanced::physical_extension_planner(),
    ])
    .create_physical_plan(&logical, &context.state())
    .await?;
    let plan = context.state().create_physical_plan(&logical).await?;
    assert!(plan.exists(|node| Ok(node.name() == "StreamingMatchWindowExec"))?);
    let expected = collect(reference, context.task_ctx()).await?;
    let schema = plan.schema();
    let actual = collect(plan, context.task_ctx()).await?;
    assert_eq!(
        pretty_format_batches(&actual)?.to_string(),
        pretty_format_batches(&expected)?.to_string()
    );
    let rows = datafusion_sqllogictest::convert_batches(schema.as_ref(), actual, false)?
        .into_iter()
        .map(|row| row.join(" "))
        .collect::<Vec<_>>();
    assert_eq!(
        rows,
        ["1 NULL NULL", "2 NULL 10", "3 NULL 20", "4 NULL NULL"]
    );
    Ok(())
}
