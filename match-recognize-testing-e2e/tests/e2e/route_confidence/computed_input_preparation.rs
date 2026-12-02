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

//! Safe computed values share input preparation without widening backend support.

use super::RouteConfig;
use super::confidence::{
    ConfidenceContextBuilder, TestResult, assert_plan_fragments, evaluator_read_counts,
    run_query_lines, run_query_with_plan,
};

async fn check_preparation(
    query: &str,
    explicit_input: &str,
    expected: &[&str],
    fragments: &[&str],
    label: &str,
) -> TestResult<()> {
    for route in [RouteConfig::Default, RouteConfig::NoManagedAggregates] {
        let ctx = ConfidenceContextBuilder::new(1, 2, route.match_recognize_config())
            .build()
            .await?;
        let (rows, plan) = run_query_with_plan(&ctx, query, label).await?;
        assert_eq!(rows, expected, "{label}/{route:?}");
        let explain = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        if route == RouteConfig::Default {
            assert_plan_fragments(label, &explain, fragments);
            assert!(evaluator_read_counts(&plan)?.1 > 0, "{label}: {explain}");
            assert_eq!(
                run_query_lines(&ctx, explicit_input, label).await?,
                expected,
                "{label}: explicit input column differs"
            );
        } else {
            assert_plan_fragments(label, &explain, &["B: Deferred"]);
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn nested_float_avg_preserves_input_width_and_nulls() -> TestResult<()> {
    for (data_type, expected) in [
        (
            "REAL",
            vec!["1 2 105.249992370605", "2 1 NULL", "3 1 -104.749992370605"],
        ),
        ("DOUBLE", vec!["2 1 NULL", "3 1 -104.75"]),
    ] {
        let expression = "(A.v * A.factor) + A.shift";
        let template = format!(
            "WITH raw(part,ord,kind,v) AS (VALUES \
             (1,1,'A',100),(1,2,'A',100),(1,3,'B',0), \
             (2,1,'A',NULL),(2,2,'B',0),(3,1,'A',-100),(3,2,'B',0)), \
             input AS (SELECT part,ord,kind,CAST(v AS {data_type}) AS v, \
             CAST(1.05 AS {data_type}) AS factor, CAST(0.25 AS {data_type}) AS shift FROM raw), \
             projected AS (SELECT *,{} AS computed FROM input) \
             SELECT part,n,mean FROM {{table}} MATCH_RECOGNIZE (\
             PARTITION BY part ORDER BY ord MEASURES COUNT(A.*) AS n, \
             AVG({{arg}}) AS mean ONE ROW PER MATCH PATTERN(A+ B) \
             DEFINE A AS kind='A', B AS kind='B' AND \
             (AVG({{arg}}) IS NULL OR AVG({{arg}})<105.25)) ORDER BY part",
            expression.replace("A.", "")
        );
        let query = template
            .replace("{table}", "input")
            .replace("{arg}", expression);
        let explicit = template
            .replace("{table}", "projected")
            .replace("{arg}", "A.computed");
        check_preparation(
            &query,
            &explicit,
            &expected,
            &["avg(__mr_expr_0)@A:Registers"],
            data_type,
        )
        .await?;
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): Arrow 59 Decimal display strips trailing scale zeros (fixed in Arrow 60 / DataFusion 56).
/*
#[tokio::test(flavor = "multi_thread")]
async fn decimal_computed_inputs_preserve_aggregate_backend_limits() -> TestResult<()> {
    const TEMPLATE: &str = r#"
WITH raw(part,ord,kind,v,keep) AS (VALUES
    (1,1,'A',2,false),(1,2,'A',NULL,true),(1,3,'A',4,true),(1,4,'B',0,true),
    (2,1,'A',-2,false),(2,2,'A',0,true),(2,3,'B',0,true),
    (3,1,'A',NULL,true),(3,2,'B',0,true)),
input AS (SELECT part,ord,kind,keep,
    CAST(v AS DECIMAL(10,2)) AS value, CAST(3 AS DECIMAL(10,2)) AS factor,
    CAST(v AS DECIMAL(15,2)) AS wide_value, CAST(3 AS DECIMAL(15,2)) AS wide_factor
    FROM raw),
projected AS (SELECT *,value*factor AS net,wide_value*wide_factor AS wide_net FROM input)
SELECT part,n,CAST(minimum AS DECIMAL(12,2)),CAST(maximum AS DECIMAL(12,2)),
    nonnull_count,CAST(mean AS DECIMAL(12,2)),CAST(wide_mean AS DECIMAL(12,2)),
    CAST(filtered_mean AS DECIMAL(12,2))
FROM {table} MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES COUNT(A.*) AS n, MIN({net}) AS minimum, MAX({net}) AS maximum,
        COUNT({net}) AS nonnull_count, AVG({net}) AS mean, AVG({wide}) AS wide_mean,
        AVG({net}) FILTER (WHERE A.keep) AS filtered_mean
    ONE ROW PER MATCH PATTERN(A+ B)
    DEFINE A AS kind='A', B AS kind='B'
        AND (MIN({net}) IS NULL OR MIN({net})>=-6)
        AND (MAX({net}) IS NULL OR MAX({net})<=12) AND COUNT({net})<=2
        AND (AVG({net}) IS NULL OR AVG({net})>=-3)
        AND (AVG({wide}) IS NULL OR AVG({wide})>=-3)
        AND (AVG({net}) FILTER (WHERE A.keep) IS NULL
             OR AVG({net}) FILTER (WHERE A.keep)<=12))
ORDER BY part"#;
    let query = TEMPLATE
        .replace("{table}", "input")
        .replace("{net}", "A.value*A.factor")
        .replace("{wide}", "A.wide_value*A.wide_factor");
    let explicit = TEMPLATE
        .replace("{table}", "projected")
        .replace("{net}", "A.net")
        .replace("{wide}", "A.wide_net");
    check_preparation(
        &query,
        &explicit,
        &[
            "1 3 6.00 12.00 2 9.00 9.00 12.00",
            "2 2 -6.00 0.00 2 -3.00 -3.00 0.00",
            "3 1 NULL NULL 0 NULL NULL NULL",
        ],
        &[
            "min(__mr_expr_0)@A:Registers",
            "max(__mr_expr_0)@A:Registers",
            "count(__mr_expr_0)@A:Registers",
            "avg(__mr_expr_0)@A:Registers",
            "avg(__mr_expr_1)@A:Accumulator",
            "avg(__mr_expr_2)@A:Registers",
        ],
        "computed Decimal aggregate inputs",
    )
    .await
}
*/
