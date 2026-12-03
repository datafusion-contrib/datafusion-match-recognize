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
    Pattern, RepetitionQuantifier, RowsPerMatch, Symbol,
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

fn window_matcher(pattern: Pattern) -> Result<Arc<dyn ExecutionPlan>> {
    let labels = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0, 1, 0]),
        Arc::new(StringArray::from(vec!["a", "b"])),
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ord", DataType::Int32, false),
        Field::new("p", DataType::Int32, false),
        Field::new("label", labels.data_type().clone(), false).with_dict_is_ordered(true),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![0, 0, 0])),
            Arc::new(labels),
            Arc::new(BooleanArray::from(vec![true, true, true])),
        ],
    )?;
    let source = DataSourceExec::from_data_source(
        MemorySourceConfig::try_new(&[vec![batch]], schema, None)?
            .try_with_sort_information(vec![
                datafusion::physical_expr::LexOrdering::new([
                    datafusion::physical_expr::PhysicalSortExpr::new_default(Arc::new(
                        Column::new("p", 1),
                    )),
                ])
                .unwrap(),
            ])?,
    );
    let mut spec = TestPlanSpec::new(source);
    spec.pattern = pattern;
    spec.partition_by = vec![Arc::new(Column::new("p", 1))];
    spec.rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
    spec.output_spec = MatchRecognizeOutputSpec::new(
        vec![0, 1, 2],
        vec![
            MatchMetadataColumn::MatchNumber,
            MatchMetadataColumn::MatchSequenceNumber,
        ],
        vec![],
    );
    Ok(Arc::new(build_test_exec(spec)?))
}

// Use real admission so a fallible FILTER exercises the bounded fallback and
// the dictionary regression exercises the streaming route without SQL projection
// optimization changing the Arrow fields before the filter under test.
fn aggregate_window(
    input: Arc<dyn ExecutionPlan>,
    function: Arc<datafusion::logical_expr::AggregateUDF>,
    argument: datafusion::logical_expr::Expr,
    filter: Option<datafusion::logical_expr::Expr>,
) -> Result<Arc<dyn ExecutionPlan>> {
    use crate::execution::physical::running_window;
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{
        EmptyRelation, Expr, LogicalPlan, Window, WindowFrame, WindowFrameBound,
        WindowFrameUnits, WindowFunctionDefinition, expr::WindowFunction,
    };
    use datafusion::physical_planner::DefaultPhysicalPlanner;
    use datafusion::prelude::{SessionContext, col};

    let mut expr = WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(function),
        vec![argument],
    );
    expr.params.partition_by = vec![col("p"), col("__mr_match_number")];
    expr.params.order_by = vec![col("__mr_match_sequence_number").sort(true, false)];
    expr.params.window_frame = WindowFrame::new_bounds(
        WindowFrameUnits::Rows,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
        WindowFrameBound::CurrentRow,
    );
    expr.params.filter = filter.map(Box::new);
    let logical = LogicalPlan::Window(Window::try_new(
        vec![Expr::WindowFunction(Box::new(expr)).alias("running_value")],
        Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(input.schema().as_ref().clone().try_into()?),
        })),
    )?);
    let LogicalPlan::Extension(extension) = running_window::wrap(logical)? else {
        panic!("expected match-scoped window");
    };
    let window = extension
        .node
        .as_any()
        .downcast_ref::<running_window::MatchWindow>()
        .unwrap();
    running_window::plan(
        window,
        input,
        &DefaultPhysicalPlanner::default(),
        &SessionContext::new().state(),
        &Default::default(),
    )
}

#[tokio::test]
async fn fallible_window_filter_keeps_terminal_empty_match_and_error() -> Result<()> {
    use crate::execution::physical::running_window::StreamingMatchWindowExec;
    use datafusion::physical_plan::windows::BoundedWindowAggExec;
    use datafusion::prelude::{col, lit};

    let matcher = window_matcher(Pattern::Symbol(Symbol::End))?;
    let ctx = Arc::new(TaskContext::default());
    let terminal = concat_batches(
        &matcher.schema(),
        &collect(matcher.clone(), ctx.clone()).await?,
    )?;
    assert_eq!(terminal.num_rows(), 1);
    assert!(terminal.column(0).is_null(0));
    // Partition keys survive the terminal row, so division by p really fails.
    assert_eq!(
        terminal
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0),
        0
    );
    // Exercise admission and absorption directly above the matcher. A sort
    // would block traversal before either fallible-FILTER guard is reached.
    let direct_window = aggregate_window(
        matcher.clone(),
        datafusion::functions_aggregate::count::count_udaf(),
        col("ord"),
        Some((lit(1i32) / col("p")).gt(lit(0i32))),
    )?;
    assert!(direct_window.is::<BoundedWindowAggExec>());
    let direct_filter = FilterExec::try_new(
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("ord", 0)))),
        direct_window,
    )?;
    assert!(try_absorb_synthetic_row_filter(&direct_filter)?.is_none());

    let direct_count = aggregate_window(
        matcher.clone(),
        datafusion::functions_aggregate::count::count_udaf(),
        col("ord"),
        None,
    )?;
    assert!(direct_count.is::<StreamingMatchWindowExec>());
    let count_filter = FilterExec::try_new(
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("ord", 0)))),
        direct_count,
    )?;
    assert!(try_absorb_synthetic_row_filter(&count_filter)?.is_some());

    // This helper bypasses the physical optimizer, so supply the ordering
    // required by the bounded fallback explicitly, including both partition keys.
    let ordering = datafusion::physical_expr::LexOrdering::new(
        [
            ("p", 1),
            ("__mr_match_number", 3),
            ("__mr_match_sequence_number", 4),
        ]
        .map(
            |(name, index)| datafusion::physical_expr::PhysicalSortExpr {
                expr: Arc::new(Column::new(name, index)),
                options: datafusion::arrow::compute::SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            },
        ),
    )
    .unwrap();
    let matcher = Arc::new(datafusion::physical_plan::sorts::sort::SortExec::new(
        ordering, matcher,
    ));
    let window = aggregate_window(
        matcher,
        datafusion::functions_aggregate::count::count_udaf(),
        col("ord"),
        Some((lit(1i32) / col("p")).gt(lit(0i32))),
    )?;
    assert!(window.is::<BoundedWindowAggExec>());
    let filter = FilterExec::try_new(
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("ord", 0)))),
        window,
    )?;
    assert!(try_absorb_synthetic_row_filter(&filter)?.is_none());
    let error = collect(Arc::new(filter), ctx).await.unwrap_err();
    assert!(
        error.to_string().to_lowercase().contains("divide by zero"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn absorbed_filter_through_window_keeps_ordered_dictionary_and_fetch() -> Result<()>
{
    use crate::execution::physical::MatchRecognizePatternExec;
    use crate::execution::physical::running_window::StreamingMatchWindowExec;

    let matcher = window_matcher(Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::ZeroOrMore,
    ))?;
    let window = aggregate_window(
        matcher,
        datafusion::functions_aggregate::count::count_udaf(),
        datafusion::logical_expr::col("ord"),
        None,
    )?;
    assert!(window.is::<StreamingMatchWindowExec>());
    let filter = FilterExecBuilder::new(
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("ord", 0)))),
        window,
    )
    .apply_projection(Some(vec![2, 5, 0]))?
    .with_fetch(Some(2))
    .with_batch_size(2)
    .with_default_selectivity(17)
    .build()?;
    let rewritten = try_absorb_synthetic_row_filter(&filter)?.unwrap();
    assert_eq!(rewritten.schema(), filter.schema());
    assert_eq!(rewritten.schema().field(0).dict_is_ordered(), Some(true));
    let residual = rewritten.downcast_ref::<FilterExec>().unwrap();
    assert_eq!(residual.predicate().as_ref(), lit(true).as_ref());
    assert_eq!(residual.projection(), filter.projection());
    assert_eq!(residual.fetch(), Some(2));
    assert_eq!(residual.batch_size(), 2);
    assert_eq!(residual.default_selectivity(), 17);
    let window = residual
        .input()
        .downcast_ref::<StreamingMatchWindowExec>()
        .unwrap();
    let matcher = window
        .input()
        .downcast_ref::<MatchRecognizePatternExec>()
        .unwrap();
    assert!(
        matcher
            .program()
            .output_plan()
            .stream()
            .suppresses_terminal_empty()
    );
    let ctx = Arc::new(TaskContext::default());
    let schema = filter.schema();
    let expected = collect(Arc::new(filter), ctx.clone()).await?;
    let actual = collect(rewritten, ctx).await?;
    assert!(
        actual
            .iter()
            .all(|batch| batch.schema().field(0).dict_is_ordered() == Some(true))
    );
    let rows = concat_batches(&schema, &actual)?;
    assert_eq!(rows.num_rows(), 2);
    assert_eq!(rows, concat_batches(&schema, &expected)?);
    Ok(())
}

#[tokio::test]
async fn streaming_decimal_avg_absorption_requires_safe_singleton_scaling() -> Result<()>
{
    use crate::execution::physical::running_window::StreamingMatchWindowExec;
    use datafusion::common::ScalarValue;

    for scale in [-1, 0] {
        for value in [None, Some(1)] {
            let window = aggregate_window(
                window_matcher(Pattern::Symbol(Symbol::End))?,
                datafusion::functions_aggregate::average::avg_udaf(),
                datafusion::logical_expr::lit(ScalarValue::Decimal128(value, 10, scale)),
                None,
            )?;
            assert!(window.is::<StreamingMatchWindowExec>());
            let filter = FilterExec::try_new(
                Arc::new(IsNotNullExpr::new(Arc::new(Column::new("ord", 0)))),
                window,
            )?;
            let rewritten = try_absorb_synthetic_row_filter(&filter)?;
            assert_eq!(rewritten.is_some(), scale >= 0);
            if let Some(rewritten) = rewritten {
                let ctx = Arc::new(TaskContext::default());
                let schema = filter.schema();
                assert_eq!(
                    concat_batches(&schema, &collect(rewritten, ctx.clone()).await?)?,
                    concat_batches(&schema, &collect(Arc::new(filter), ctx).await?)?
                );
            }
        }
    }
    Ok(())
}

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
