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

//! Parser-independent planning and execution through public source APIs.

#[cfg(test)]
mod stateful;

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::Result;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::{LogicalPlan, col, lit};
    use datafusion::prelude::SessionContext;
    use datafusion_match_recognize::new_match_recognize_context;
    use datafusion_match_recognize::planning::{
        AfterMatchSkip, BoundMatchExpr, BoundMatchSpec,
        DefaultMatchRecognizePlanningContext, EmptyMatchesMode,
        MatchRecognizeDefinition, MatchRecognizeOutputContract, Pattern,
        RepetitionQuantifier, RowsPerMatch, Symbol, plan_match_recognize_from_source,
    };
    use std::sync::Arc;

    pub(super) fn static_context() -> Result<SessionContext> {
        let context = new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        context.register_batch(
            "source_values",
            RecordBatch::try_new(
                schema,
                vec![Arc::new(Int32Array::from(vec![1, 2, -1, 4]))],
            )?,
        )?;
        Ok(context)
    }

    pub(super) fn static_spec(predicate: BoundMatchExpr) -> BoundMatchSpec {
        BoundMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
                RepetitionQuantifier::OneOrMore,
            ),
            symbols: vec!["A".into()],
            definitions: vec![MatchRecognizeDefinition {
                symbol: "A".into(),
                predicate,
            }],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        }
    }

    async fn check_static_plan(
        context: &SessionContext,
        plan: LogicalPlan,
    ) -> Result<()> {
        let batches = context
            .execute_logical_plan(plan.clone())
            .await?
            .collect()
            .await?;
        let values: Vec<_> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(values, [Some(1), Some(2), Some(4)]);
        #[cfg(feature = "substrait")]
        {
            use datafusion_match_recognize::substrait::{
                from_substrait_plan_with_match_recognize,
                to_substrait_plan_with_match_recognize,
            };
            let state = context.state();
            let encoded = to_substrait_plan_with_match_recognize(&plan, &state)?;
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
                    &batches[0].schema(),
                    &batches
                )?
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn programmatic_static_execution() -> Result<()> {
        let context = static_context()?;
        let input = context.table("source_values").await?.logical_plan().clone();
        let spec = static_spec(BoundMatchExpr::InputExpr(col("value").gt(lit(0_i32))));
        let mut planning = DefaultMatchRecognizePlanningContext::new();
        let plan = plan_match_recognize_from_source(&mut planning, input, spec)?;
        check_static_plan(&context, plan).await
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn sql_source_execution_and_optional_substrait() -> Result<()> {
        let context = static_context()?;
        let plan = context.sql("SELECT value FROM source_values MATCH_RECOGNIZE (ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS value > 0) ORDER BY value").await?.logical_plan().clone();
        check_static_plan(&context, plan).await
    }
}
