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

//! Standalone match-aware execution through each installed adapter combination.

use super::tests::{static_context, static_spec};
use datafusion::arrow::array::Int64Array;
use datafusion::common::Result;
use datafusion::common::ScalarValue;
use datafusion::logical_expr::{LogicalPlan, Operator, col, lit};
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::planning::{
    BoundMatchExpr, DefaultMatchRecognizePlanningContext, MatchAggregateCall,
    MatchRecognizeMeasure, RowsPerMatch, plan_match_recognize_from_source,
};

fn count() -> BoundMatchExpr {
    BoundMatchExpr::Aggregate(MatchAggregateCall {
        name: "count".into(),
        args: vec![],
        distinct: false,
        filter: None,
        order_by: vec![],
        null_treatment: None,
        wildcard_symbol: Some("A".into()),
    })
}

async fn check_counts(context: &SessionContext, plan: LogicalPlan) -> Result<()> {
    let expected = context
        .execute_logical_plan(plan.clone())
        .await?
        .collect()
        .await?;
    let counts: Vec<_> = expected
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
        })
        .collect();
    assert_eq!(counts, [Some(2), Some(2)]);
    #[cfg(feature = "substrait")]
    {
        use datafusion_match_recognize::substrait::{
            from_substrait_plan_with_match_recognize,
            to_substrait_plan_with_match_recognize,
        };
        let state = context.state();
        for optimized in [false, true] {
            let exported = if optimized {
                state.optimize(&plan)?
            } else {
                plan.clone()
            };
            let encoded = to_substrait_plan_with_match_recognize(&exported, &state)?;
            let imported =
                from_substrait_plan_with_match_recognize(&state, &encoded).await?;
            let actual = context
                .execute_logical_plan(imported)
                .await?
                .collect()
                .await?;
            assert_eq!(
                datafusion::arrow::compute::concat_batches(&actual[0].schema(), &actual)?,
                datafusion::arrow::compute::concat_batches(
                    &expected[0].schema(),
                    &expected
                )?,
                "optimized={optimized}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn programmatic_match_aware_execution() -> Result<()> {
    let context = static_context()?;
    let input = context.table("source_values").await?.logical_plan().clone();
    let residual = BoundMatchExpr::Binary {
        left: Box::new(count()),
        op: Operator::LtEq,
        right: Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(Some(2)))),
    };
    let mut spec = static_spec(BoundMatchExpr::Binary {
        left: Box::new(BoundMatchExpr::InputExpr(col("value").not_eq(lit(0_i32)))),
        op: Operator::And,
        right: Box::new(residual),
    });
    spec.source_rows_per_match = RowsPerMatch::OneRow;
    spec.measures = vec![MatchRecognizeMeasure {
        name: Some("n".into()),
        expression: count(),
    }];
    let mut planning = DefaultMatchRecognizePlanningContext::new();
    let plan = plan_match_recognize_from_source(&mut planning, input, spec)?;
    check_counts(&context, plan).await
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn sql_match_aware_execution() -> Result<()> {
    let context = static_context()?;
    let plan = context
        .sql(
            "SELECT n FROM source_values MATCH_RECOGNIZE (
        MEASURES COUNT(A.*) AS n ONE ROW PER MATCH
        PATTERN (A+) DEFINE A AS value <> 0 AND COUNT(A.*) <= 2)",
        )
        .await?
        .logical_plan()
        .clone();
    check_counts(&context, plan).await
}
