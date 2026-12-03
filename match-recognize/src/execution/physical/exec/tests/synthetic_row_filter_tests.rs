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

//! Physical predicates and fused filter options that SQL planning may simplify away.

use super::{TestPlanSpec, build_test_exec, test_input_schema};
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, NavigationOffsets,
    RowsPerMatch,
};
use crate::execution::physical::try_absorb_synthetic_row_filter;
use datafusion::arrow::array::{
    Array, BooleanArray, DictionaryArray, Int8Array, Int32Array, StringArray,
};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::{DataType, Field, Int8Type, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::{
    PhysicalExpr,
    expressions::{
        BinaryExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, NotExpr, lit,
    },
    utils::conjunction,
};
use datafusion::physical_plan::{
    ExecutionPlan, collect,
    filter::{FilterExec, FilterExecBuilder},
    limit::LocalLimitExec,
    projection::ProjectionExec,
};
use std::sync::Arc;

fn matcher_spec() -> Result<TestPlanSpec> {
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
            Arc::new(BooleanArray::from(vec![false, true, true, true])),
        ],
    )?;
    matcher_spec_with_batch(batch)
}

fn matcher_spec_with_batch(batch: RecordBatch) -> Result<TestPlanSpec> {
    let schema = batch.schema();
    let source = DataSourceExec::from_data_source(MemorySourceConfig::try_new(
        &[vec![batch]],
        schema,
        None,
    )?);
    let mut spec = TestPlanSpec::new(source);
    spec.rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched);
    spec.output_spec = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![MatchMetadataColumn::MatchNumber],
        vec![],
    );
    Ok(spec)
}

#[tokio::test]
async fn fused_projection_and_fetch_survive_complete_and_partial_absorption() -> Result<()>
{
    let matcher: Arc<dyn ExecutionPlan> = Arc::new(build_test_exec(matcher_spec()?)?);
    let number = Arc::new(Column::new("__mr_match_number", 1)) as Arc<dyn PhysicalExpr>;
    let present =
        Arc::new(IsNotNullExpr::new(Arc::clone(&number))) as Arc<dyn PhysicalExpr>;
    let second_or_later = Arc::new(BinaryExpr::new(number, Operator::Gt, lit(1i64)))
        as Arc<dyn PhysicalExpr>;
    for partial in [false, true] {
        let predicate = if partial {
            conjunction([present.clone(), second_or_later.clone()])
        } else {
            present.clone()
        };
        let filter = FilterExecBuilder::new(predicate, matcher.clone())
            .apply_projection(Some(vec![1, 0]))?
            .with_fetch(Some(1))
            .with_batch_size(2)
            .with_default_selectivity(17)
            .build()?;
        let rewritten = try_absorb_synthetic_row_filter(&filter)?.unwrap();
        assert_eq!(rewritten.schema(), filter.schema());
        assert_eq!(rewritten.fetch(), Some(1));
        if partial {
            let residual = rewritten.downcast_ref::<FilterExec>().unwrap();
            assert_eq!(residual.predicate().as_ref(), second_or_later.as_ref());
            assert_eq!(residual.batch_size(), 2);
            assert_eq!(residual.default_selectivity(), 17);
            assert!(try_absorb_synthetic_row_filter(residual)?.is_none());
        } else {
            assert!(
                rewritten
                    .downcast_ref::<LocalLimitExec>()
                    .unwrap()
                    .input()
                    .is::<ProjectionExec>()
            );
        }
        let ctx = Arc::new(TaskContext::default());
        let schema = filter.schema();
        let expected =
            concat_batches(&schema, &collect(Arc::new(filter), ctx.clone()).await?)?;
        let actual = concat_batches(&schema, &collect(rewritten, ctx).await?)?;
        assert_eq!(actual, expected);
        assert_eq!(actual.num_rows(), 1);
    }
    Ok(())
}

#[tokio::test]
async fn absorbed_filter_keeps_ordered_dictionary_on_projected_batches() -> Result<()> {
    let values = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0, 1, 0]),
        Arc::new(StringArray::from(vec!["a", "b"])),
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("label", values.data_type().clone(), false).with_dict_is_ordered(true),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(values),
            Arc::new(BooleanArray::from(vec![false, true, false])),
        ],
    )?;
    let matcher = Arc::new(build_test_exec(matcher_spec_with_batch(batch)?)?);
    let number = Arc::new(Column::new("__mr_match_number", 1));
    let filter = FilterExecBuilder::new(Arc::new(IsNotNullExpr::new(number)), matcher)
        .apply_projection(Some(vec![0]))?
        .build()?;
    let rewritten = try_absorb_synthetic_row_filter(&filter)?.unwrap();
    let ctx = Arc::new(TaskContext::default());
    let schema = filter.schema();
    assert_eq!(schema.field(0).dict_is_ordered(), Some(true));
    assert_eq!(rewritten.schema().field(0).dict_is_ordered(), Some(true));
    let expected = collect(Arc::new(filter), ctx.clone()).await?;
    let actual = collect(rewritten, ctx).await?;
    assert!(
        actual
            .iter()
            .all(|b| b.schema().field(0).dict_is_ordered() == Some(true))
    );
    let rows = concat_batches(&schema, &actual)?;
    assert_eq!(rows.num_rows(), 1);
    assert_eq!(rows, concat_batches(&schema, &expected)?);
    Ok(())
}

#[tokio::test]
async fn only_strict_predicates_suppress_unmatched_rows() -> Result<()> {
    let matcher: Arc<dyn ExecutionPlan> = Arc::new(build_test_exec(matcher_spec()?)?);
    let n = Arc::new(Column::new("__mr_match_number", 1)) as Arc<dyn PhysicalExpr>;
    let is_null = Arc::new(IsNullExpr::new(n.clone())) as Arc<dyn PhysicalExpr>;
    let gt = Arc::new(BinaryExpr::new(n.clone(), Operator::Gt, lit(1i64)))
        as Arc<dyn PhysicalExpr>;
    let list = |negated, values| -> Result<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(InListExpr::try_new(
            n.clone(),
            values,
            negated,
            &matcher.schema(),
        )?))
    };
    for (predicate, suppresses) in [
        (list(false, vec![lit(2i64)])?, true),
        (list(true, vec![lit(2i64)])?, true),
        (list(true, vec![])?, false),
        (Arc::new(NotExpr::new(is_null.clone())), true),
        (
            Arc::new(BinaryExpr::new(n, Operator::IsDistinctFrom, lit(1i64))),
            false,
        ),
        (Arc::new(BinaryExpr::new(gt, Operator::Or, is_null)), false),
    ] {
        let filter = FilterExec::try_new(predicate, matcher.clone())?;
        let rewrite = try_absorb_synthetic_row_filter(&filter)?;
        assert_eq!(rewrite.is_some(), suppresses, "{}", filter.predicate());
        if let Some(rewritten) = rewrite {
            let ctx = Arc::new(TaskContext::default());
            let schema = filter.schema();
            assert_eq!(
                concat_batches(&schema, &collect(rewritten, ctx.clone()).await?)?,
                concat_batches(&schema, &collect(Arc::new(filter), ctx).await?)?
            );
        }
    }
    Ok(())
}

#[test]
fn keep_filters_on_single_row_navigation_and_halo_streams() -> Result<()> {
    let mut single = matcher_spec()?;
    single.rows_per_match = RowsPerMatch::OneRow;
    let mut padded = matcher_spec()?;
    padded.output_spec = padded
        .output_spec
        .with_navigation_offsets(NavigationOffsets::try_from_raw(1, 0).unwrap());
    let halo = build_test_exec(matcher_spec()?)?
        .with_candidate_start_core_rows(std::num::NonZeroUsize::MIN);
    for matcher in [build_test_exec(single)?, build_test_exec(padded)?, halo] {
        let n = Arc::new(Column::new("__mr_match_number", 1));
        let filter =
            FilterExec::try_new(Arc::new(IsNotNullExpr::new(n)), Arc::new(matcher))?;
        assert!(try_absorb_synthetic_row_filter(&filter)?.is_none());
    }
    Ok(())
}
