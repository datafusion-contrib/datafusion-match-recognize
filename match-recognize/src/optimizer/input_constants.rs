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

//! Restore cheap constants after the matcher's required input sort.

use std::sync::Arc;

use super::rewrite_is_valid;
use crate::execution::physical::is_match_recognize_exec;
use crate::planning::can_reorder_input_scalar;
use datafusion::common::ScalarValue;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, Result};
use datafusion::logical_expr::Expr;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::equivalence::AcrossPartitions;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::projection::{ProjectionExpr, ProjectionExprs};
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::projection_pushdown::ProjectionPushdown;
use datafusion::physical_plan::buffer::BufferExec;
#[allow(deprecated)]
use datafusion::physical_plan::coalesce_batches::CoalesceBatchesExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    ReplaceChildrenOptions,
};
use datafusion_hash_grouped_order::HashGroupedOrderExec;

pub(super) fn optimize(
    plan: Arc<dyn ExecutionPlan>,
    config: &ConfigOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    let original = Arc::clone(&plan);
    // On DataFusion 55.3, ancestors such as InterleaveExec validate child
    // invariants eagerly inside with_new_children instead of deferring to
    // check_invariants. Roll back to the original plan on reconstruction errors.
    let Ok(transformed) = plan.transform_up(|plan| {
        if !is_match_recognize_exec(plan.as_ref()) || plan.children().len() != 1 {
            return Ok(Transformed::no(plan));
        }
        let Some(input) = narrow_sorted_input(plan.children()[0], config)? else {
            return Ok(Transformed::no(plan));
        };
        let rewritten = plan.replace_children(
            vec![input],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;
        Ok(Transformed::yes(rewritten))
    }) else {
        return Ok(original);
    };
    // ProjectionPushdown visits the whole matcher input. Validate descendants
    // and rebuilt ancestors, including cross-child executable invariants, before
    // accepting a rewrite after the requirement-repair pass has already run.
    if transformed.transformed && rewrite_is_valid(&original, &transformed.data) {
        Ok(transformed.data)
    } else {
        Ok(original)
    }
}

fn narrow_sorted_input(
    input: &Arc<dyn ExecutionPlan>,
    config: &ConfigOptions,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    // A global order usually has a merge above partition-local sorts. Push one
    // projection through both so the merge and its sorted runs share the payload.
    let merge = input.downcast_ref::<SortPreservingMergeExec>();
    let sorted_input = merge.map_or(input, |merge| merge.input());
    let sort = sorted_input.downcast_ref::<SortExec>();
    let grouped = input.downcast_ref::<HashGroupedOrderExec>();
    if sort.is_none() && grouped.is_none() {
        return Ok(None);
    }
    if grouped.is_some_and(|group| group.input().schema() != group.schema()) {
        // An earlier pass already bound the narrower physical payload.
        return Ok(None);
    }
    let schema = input.schema();
    let empty_schema = DFSchema::empty();
    let mut constants = vec![None; schema.fields().len()];
    for constant in input.equivalence_properties().constants() {
        if let Some(column) = constant.expr.downcast_ref::<Column>()
            && let AcrossPartitions::Uniform(Some(value)) = constant.across_partitions
            && column.index() < constants.len()
            && value.data_type() == *schema.field(column.index()).data_type()
            // Rebuilding these infallible values is cheap. Keep non-NULL
            // strings, nested values, and NULL types whose scalar expansion can
            // fail (such as RunEndEncoded or Union) in transport.
            && (matches!(value, ScalarValue::Boolean(_))
                || (value.is_null()
                    && can_reorder_input_scalar(
                        &Expr::Literal(value.clone(), None),
                        &empty_schema,
                    )))
        {
            constants[column.index()] = Some(value);
        }
    }
    // Keep every column referenced by output_partitioning() (Hash or Range) so
    // ProjectionPushdown cannot drop a constant partition key and degrade it to
    // UnKnownColumn or UnknownPartitioning.
    exclude_partitioning_columns(input.output_partitioning(), &mut constants);
    if let Some(group) = grouped {
        // Keep every operand of the grouping, per-key sort and optional filter.
        // Other fields may move even if a preceding constant is removed.
        let roots = group
            .partition_by()
            .iter()
            .cloned()
            .chain(group.order_by().iter().map(|sort| Arc::clone(&sort.expr)));
        let args = ProjectionExprs::new(roots.map(|expr| ProjectionExpr::new(expr, "")));
        for index in args.column_indices().into_iter().chain(
            group
                .partition_filter()
                .into_iter()
                .flat_map(|filter| filter.referenced_columns()),
        ) {
            constants[index] = None;
        }
    }
    let count = constants.iter().filter(|value| value.is_some()).count();
    if count == 0 || count == constants.len() {
        return Ok(None);
    }
    // DataFusion's native projection can mis-map uniqueness constraints when
    // projecting columns. It visits the whole input, so checking only the
    // sort's constraints would not protect descendants.
    // DataFusion 56 also swaps projections through FilterExec without composing
    // with its embedded projection, and BufferExec / CoalesceBatchesExec /
    // CooperativeExec delegate try_swapping_with_projection without rebinding
    // projection.input(), which loops forever on wrapped ProjectionExec and
    // duplicates wrapped CoalescePartitionsExec. Skip the whole rewrite when
    // any descendant has an upstream projection hazard.
    if input.exists(|plan| {
        Ok(!plan.equivalence_properties().constraints().is_empty()
            || plan
                .downcast_ref::<FilterExec>()
                .is_some_and(|filter| filter.projection().is_some())
            || wraps_unsafe_projection_swap_target(plan))
    })? {
        return Ok(None);
    }
    let mut columns: Vec<(Arc<dyn PhysicalExpr>, String)> = Vec::new();
    let mut restore: Vec<(Arc<dyn PhysicalExpr>, String)> = Vec::new();
    for (index, field) in schema.fields().iter().enumerate() {
        let expression: Arc<dyn PhysicalExpr> = if let Some(value) = &constants[index] {
            Arc::new(Literal::new(value.clone()))
        } else {
            let column = Arc::new(Column::new(field.name(), columns.len()));
            columns.push((
                Arc::new(Column::new(field.name(), index)),
                field.name().clone(),
            ));
            column
        };
        restore.push((expression, field.name().clone()));
    }
    // DataFusion owns ordering, partition-key and expression-index remapping.
    let retained = constants
        .iter()
        .enumerate()
        .filter_map(|(index, value)| value.is_none().then_some(index))
        .collect::<Vec<_>>();
    let transport = grouped.map_or(input, |group| group.input());
    let narrower = Arc::new(ProjectionExec::try_new(columns, Arc::clone(transport))?);
    let narrower = ProjectionPushdown::new().optimize(narrower, config)?;
    if let Some(group) = grouped {
        let projection = ProjectionExprs::new(restore.into_iter().map(Into::into));
        let Some(narrowed) =
            group.try_narrow_payload(narrower, &retained, &projection)?
        else {
            return Ok(None);
        };
        if !partitioning_preserved(
            input.output_partitioning(),
            narrowed.properties().output_partitioning(),
        ) {
            return Ok(None);
        }
        return Ok(Some(Arc::new(narrowed) as Arc<dyn ExecutionPlan>));
    }
    let Some(sort) = sort else {
        return Ok(None);
    };
    let narrow_sorted_input = if merge.is_some() {
        let Some(narrow_merge) = narrower.downcast_ref::<SortPreservingMergeExec>()
        else {
            return Ok(None);
        };
        narrow_merge.input()
    } else {
        &narrower
    };
    let Some(narrow_sort) = narrow_sorted_input.downcast_ref::<SortExec>() else {
        return Ok(None);
    };
    if narrower.schema().fields().len() >= schema.fields().len() {
        return Ok(None);
    }
    if let Some(exchange) = sort.input().downcast_ref::<RepartitionExec>() {
        let Some(narrow_exchange) = narrow_sort.input().downcast_ref::<RepartitionExec>()
        else {
            return Ok(None);
        };
        if narrow_exchange.schema().fields().len() >= exchange.schema().fields().len() {
            return Ok(None);
        }
    }
    let restored = Arc::new(ProjectionExec::try_new(restore, narrower)?);
    // Preserve nullability and all field/schema metadata, as well as types,
    // ordinals, and output partitioning. A restoring literal cannot reproduce
    // every field or partitioning contract.
    if restored.schema().as_ref() != schema.as_ref()
        || !partitioning_preserved(
            input.output_partitioning(),
            restored.properties().output_partitioning(),
        )
    {
        return Ok(None);
    }
    Ok(Some(restored))
}

#[allow(deprecated)]
fn delegating_projection_wrapper_input(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<&Arc<dyn ExecutionPlan>> {
    if let Some(buffer) = plan.downcast_ref::<BufferExec>() {
        Some(buffer.input())
    } else if let Some(coalesce) = plan.downcast_ref::<CoalesceBatchesExec>() {
        Some(coalesce.input())
    } else if let Some(coop) = plan.downcast_ref::<CooperativeExec>() {
        Some(coop.input())
    } else {
        None
    }
}

/// DataFusion 56's `BufferExec`, `CoalesceBatchesExec`, and `CooperativeExec`
/// delegate `try_swapping_with_projection(projection)` directly to `self.input`
/// without rebinding `projection.input()`. When any chain of those wrappers
/// sits directly above `ProjectionExec`, `ProjectionPushdown` recurses forever;
/// above `CoalescePartitionsExec`, it duplicates `CoalescePartitionsExec`.
fn wraps_unsafe_projection_swap_target(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let Some(mut child) = delegating_projection_wrapper_input(plan) else {
        return false;
    };
    while let Some(next) = delegating_projection_wrapper_input(child) {
        child = next;
    }
    child.is::<ProjectionExec>() || child.is::<CoalescePartitionsExec>()
}

fn exclude_partitioning_columns(
    partitioning: &Partitioning,
    constants: &mut [Option<ScalarValue>],
) {
    let mut clear_expr = |expr: &Arc<dyn PhysicalExpr>| {
        for column in collect_columns(expr) {
            if let Some(slot) = constants.get_mut(column.index()) {
                *slot = None;
            }
        }
    };
    match partitioning {
        Partitioning::Hash(exprs, _) => {
            for expr in exprs {
                clear_expr(expr);
            }
        }
        Partitioning::Range(range) => {
            for sort in range.ordering() {
                clear_expr(&sort.expr);
            }
        }
        Partitioning::RoundRobinBatch(_) | Partitioning::UnknownPartitioning(_) => {}
    }
}

/// Check that `after` preserves `before`, including `UnknownPartitioning(n)`
/// whose `PartialEq` intentionally returns `false`.
fn partitioning_preserved(before: &Partitioning, after: &Partitioning) -> bool {
    match (before, after) {
        (Partitioning::UnknownPartitioning(a), Partitioning::UnknownPartitioning(b)) => {
            a == b
        }
        _ => before == after,
    }
}

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
mod validation_tests {
    use super::*;
    use crate::compat::sanity_checker::{
        check_input_requirements, input_requirements_hold,
    };
    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};

    #[tokio::test]
    async fn embedded_filter_projection_skips_sort_and_grouped_narrowing() -> Result<()> {
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::BinaryExpr;
        use datafusion::physical_plan::collect;
        use datafusion::physical_plan::filter::FilterExecBuilder;
        use datafusion::prelude::SessionContext;
        use datafusion_hash_grouped_order::HashGroupedOrderConfig;

        let ctx = SessionContext::new();
        let batch = RecordBatch::try_from_iter(vec![
            ("seq", Arc::new(Int32Array::from(vec![2, 0, 1])) as ArrayRef),
            ("discarded", Arc::new(Int32Array::from(vec![200, 900, 100]))),
            ("v", Arc::new(Int32Array::from(vec![22, 99, 11]))),
        ])?;
        let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            MemorySourceConfig::try_new(&[vec![batch.clone()]], batch.schema(), None)?,
        );
        let source: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                (
                    Arc::new(Column::new("seq", 0)) as Arc<dyn PhysicalExpr>,
                    "seq".into(),
                ),
                (Arc::new(Column::new("discarded", 1)), "discarded".into()),
                (Arc::new(Column::new("v", 2)), "v".into()),
                (
                    Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                    "flag".into(),
                ),
            ],
            source,
        )?);
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("seq", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(0)))),
        ));
        for embedded in [false, true] {
            let filter =
                FilterExecBuilder::new(Arc::clone(&predicate), Arc::clone(&source))
                    .apply_projection(embedded.then_some(vec![0, 2, 3]))?
                    .build()?;
            assert_eq!(filter.projection().is_some(), embedded);
            // The predicate's index stays at zero, but v moves from 2 to 1.
            // Swapping a second projection without composing these coordinates
            // can read discarded instead of v, even when all types still match.
            let input: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
                vec![
                    (
                        Arc::new(Column::new("seq", 0)) as Arc<dyn PhysicalExpr>,
                        "seq".into(),
                    ),
                    (
                        Arc::new(Column::new("v", if embedded { 1 } else { 2 })),
                        "v".into(),
                    ),
                    (
                        Arc::new(Column::new("flag", if embedded { 2 } else { 3 })),
                        "flag".into(),
                    ),
                ],
                Arc::new(filter),
            )?);
            let seq: Arc<dyn PhysicalExpr> = Arc::new(Column::new("seq", 0));
            let order =
                LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&seq))])
                    .unwrap();
            let sorted: Arc<dyn ExecutionPlan> = Arc::new(
                SortExec::new(order.clone(), Arc::clone(&input))
                    .with_preserve_partitioning(true),
            );
            let merged: Arc<dyn ExecutionPlan> =
                Arc::new(SortPreservingMergeExec::new(order, Arc::clone(&sorted)));
            let grouped: Arc<dyn ExecutionPlan> =
                Arc::new(HashGroupedOrderExec::try_new(
                    input,
                    vec![Arc::clone(&seq)],
                    vec![PhysicalSortExpr::new_default(seq)],
                    HashGroupedOrderConfig::default(),
                )?);
            for original in [sorted, merged, grouped] {
                let narrowed = narrow_sorted_input(&original, &ConfigOptions::default())?;
                // The control without an embedded projection must still narrow;
                // otherwise a different early exit could hide this regression.
                assert_eq!(narrowed.is_none(), embedded);
                let actual =
                    collect(narrowed.unwrap_or(original), ctx.task_ctx()).await?;
                datafusion::common::assert_batches_sorted_eq!(
                    [
                        "+-----+----+------+",
                        "| seq | v  | flag |",
                        "+-----+----+------+",
                        "| 1   | 11 | true |",
                        "| 2   | 22 | true |",
                        "+-----+----+------+",
                    ],
                    &actual
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn right_join_filter_and_constant_preserve_exact_matcher_rows() -> Result<()> {
        use crate::compat::sanity_checker::check_plan_tree_sanity;
        use datafusion::arrow::array::BooleanArray;
        use datafusion::arrow::compute::concat_batches;
        use datafusion::physical_plan::collect;
        use datafusion::physical_plan::execution_plan::reset_plan_states;

        // This context leaves our physical rule unapplied, providing the reference.
        let ctx = tests::context()?;
        ctx.register_batch(
            "t1",
            RecordBatch::try_from_iter(vec![
                (
                    "seq",
                    Arc::new(Int32Array::from(vec![1, 2, 3, 5])) as ArrayRef,
                ),
                (
                    "v",
                    Arc::new(Int32Array::from(vec![Some(100), Some(-10), None, Some(0)])),
                ),
            ])?,
        )?;
        ctx.register_batch(
            "t2",
            RecordBatch::try_from_iter(vec![
                (
                    "seq",
                    Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef,
                ),
                (
                    "v",
                    Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50, 60])),
                ),
                ("flag", Arc::new(BooleanArray::from(vec![false; 6]))),
            ])?,
        )?;
        let original = ctx
            .sql(
                "WITH joined AS (
                SELECT t2.seq, t2.v, TRUE AS flag
                FROM t1 RIGHT JOIN t2 ON t1.seq = t2.seq
                WHERE t1.v IS NULL OR t1.v > 0
            )
            SELECT seq, v, flag FROM joined
            MATCH_RECOGNIZE (
                ORDER BY seq ALL ROWS PER MATCH
                PATTERN (A+) DEFINE A AS flag
            )
            ORDER BY seq",
            )
            .await?
            .create_physical_plan()
            .await?;
        assert!(original.exists(|node| {
            Ok(node
                .downcast_ref::<FilterExec>()
                .is_some_and(|filter| filter.projection().is_some()))
        })?);
        let state = ctx.state();
        let rewritten = optimize(Arc::clone(&original), state.config_options())?;
        assert!(
            Arc::ptr_eq(&original, &rewritten),
            "projected filter must prevent narrowing"
        );
        check_plan_tree_sanity(&rewritten, &state.config_options().optimizer)?;
        let expected = collect(reset_plan_states(original)?, ctx.task_ctx()).await?;
        let actual = collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?;
        assert_eq!(
            concat_batches(&expected[0].schema(), &expected)?,
            concat_batches(&actual[0].schema(), &actual)?
        );
        datafusion::common::assert_batches_eq!(
            [
                "+-----+----+------+",
                "| seq | v  | flag |",
                "+-----+----+------+",
                "| 1   | 10 | true |",
                "| 3   | 30 | true |",
                "| 4   | 40 | true |",
                "| 6   | 60 | true |",
                "+-----+----+------+",
            ],
            &actual
        );
        Ok(())
    }

    #[test]
    fn rewrite_guard_checks_descendants_and_root_order() -> Result<()> {
        let batch = RecordBatch::try_from_iter(vec![(
            "key",
            Arc::new(Int32Array::from(vec![2, 1])) as ArrayRef,
        )])?;
        let source: Arc<dyn ExecutionPlan> =
            DataSourceExec::from_data_source(MemorySourceConfig::try_new(
                &[vec![batch.clone()], vec![batch.clone()]],
                batch.schema(),
                None,
            )?);
        let order = LexOrdering::new([PhysicalSortExpr::new_default(Arc::new(
            Column::new("key", 0),
        ))])
        .unwrap();
        let project = |input: Arc<dyn ExecutionPlan>| -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(ProjectionExec::try_new(
                vec![(
                    Arc::new(Column::new("key", 0)) as Arc<dyn PhysicalExpr>,
                    "key".into(),
                )],
                input,
            )?))
        };
        let sorted = Arc::new(
            SortExec::new(order.clone(), Arc::clone(&source))
                .with_preserve_partitioning(true),
        );
        let original = project(Arc::new(SortPreservingMergeExec::new(
            order.clone(),
            sorted,
        )))?;
        assert!(rewrite_is_valid(&original, &original));

        let broken = project(Arc::new(SortPreservingMergeExec::new(
            order,
            Arc::clone(&source),
        )))?;
        // The projection itself is valid and still advertises the root order,
        // but the descendant merge no longer receives sorted input.
        check_input_requirements(&broken)?;
        assert!(broken.output_ordering().is_some());
        assert!(!rewrite_is_valid(&original, &broken));

        let unordered = project(source)?;
        assert!(input_requirements_hold(&unordered));
        assert!(!rewrite_is_valid(&original, &unordered));
        Ok(())
    }

    #[test]
    #[allow(deprecated)]
    fn delegating_wrappers_over_projection_or_coalesce_partitions_skip_narrowing()
    -> Result<()> {
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::BinaryExpr;
        use datafusion_hash_grouped_order::HashGroupedOrderConfig;

        let batch = RecordBatch::try_from_iter(vec![
            ("seq", Arc::new(Int32Array::from(vec![2, 0, 1])) as ArrayRef),
            ("v", Arc::new(Int32Array::from(vec![22, 99, 11]))),
        ])?;
        let schema = batch.schema();
        let source: Arc<dyn ExecutionPlan> =
            DataSourceExec::from_data_source(MemorySourceConfig::try_new(
                &[vec![batch.clone()], vec![batch]],
                schema,
                None,
            )?);
        let projected: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                (
                    Arc::new(Column::new("seq", 0)) as Arc<dyn PhysicalExpr>,
                    "seq".into(),
                ),
                (Arc::new(Column::new("v", 1)), "v".into()),
                (
                    Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                    "flag".into(),
                ),
            ],
            source,
        )?);
        let seq: Arc<dyn PhysicalExpr> = Arc::new(Column::new("seq", 0));
        let order =
            LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&seq))]).unwrap();
        let sort_over = |child: Arc<dyn ExecutionPlan>| -> Arc<dyn ExecutionPlan> {
            Arc::new(SortExec::new(order.clone(), child).with_preserve_partitioning(true))
        };
        let config = ConfigOptions::default();

        // Controls: plain ProjectionExec and a BufferExec wrapping an unprojected
        // FilterExec still narrow cleanly without triggering the wrapper guard.
        let control = sort_over(Arc::clone(&projected));
        assert!(narrow_sorted_input(&control, &config)?.is_some());
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&seq),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int32(Some(0)))),
        ));
        let buffered_filter: Arc<dyn ExecutionPlan> = Arc::new(BufferExec::new(
            Arc::new(FilterExec::try_new(predicate, Arc::clone(&projected))?),
            1024,
        ));
        assert!(narrow_sorted_input(&sort_over(buffered_filter), &config)?.is_some());

        let buffered_projection: Arc<dyn ExecutionPlan> =
            Arc::new(BufferExec::new(Arc::clone(&projected), 1024));
        let coalesced_projection: Arc<dyn ExecutionPlan> =
            Arc::new(CoalesceBatchesExec::new(Arc::clone(&projected), 8));
        let nested_wrappers_projection: Arc<dyn ExecutionPlan> = Arc::new(
            BufferExec::new(Arc::new(CooperativeExec::new(Arc::clone(&projected))), 1024),
        );
        let cooperative_coalesce_partitions: Arc<dyn ExecutionPlan> =
            Arc::new(CooperativeExec::new(Arc::new(CoalescePartitionsExec::new(
                Arc::clone(&projected),
            ))));
        let grouped_buffered_projection: Arc<dyn ExecutionPlan> =
            Arc::new(HashGroupedOrderExec::try_new(
                Arc::clone(&buffered_projection),
                vec![Arc::clone(&seq)],
                vec![PhysicalSortExpr::new_default(seq)],
                HashGroupedOrderConfig::default(),
            )?);

        for wrapped in [
            sort_over(buffered_projection),
            sort_over(coalesced_projection),
            sort_over(nested_wrappers_projection),
            sort_over(cooperative_coalesce_partitions),
            grouped_buffered_projection,
        ] {
            assert!(!wrapped.equivalence_properties().constants().is_empty());
            assert!(narrow_sorted_input(&wrapped, &config)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn run_end_encoded_null_literal_is_not_reconstructed() -> Result<()> {
        use datafusion::arrow::datatypes::{DataType, Field};

        let batch = RecordBatch::try_from_iter(vec![(
            "seq",
            Arc::new(Int32Array::from(vec![2, 0, 1])) as ArrayRef,
        )])?;
        let schema = batch.schema();
        let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
            MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
        );
        let seq: Arc<dyn PhysicalExpr> = Arc::new(Column::new("seq", 0));
        let order =
            LexOrdering::new([PhysicalSortExpr::new_default(Arc::clone(&seq))]).unwrap();
        let config = ConfigOptions::default();

        for run_ends_type in [DataType::Int16, DataType::Int32] {
            let run_ends_field = Arc::new(Field::new("run_ends", run_ends_type, false));
            let values_field = Arc::new(Field::new("values", DataType::Int64, true));
            let ree_null = ScalarValue::RunEndEncoded(
                run_ends_field,
                values_field,
                Box::new(ScalarValue::Int64(None)),
            );
            assert!(ree_null.is_null());

            // Sole constant is an unsafe RunEndEncoded NULL: must stay in transport.
            let only_ree: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
                order.clone(),
                Arc::new(ProjectionExec::try_new(
                    vec![
                        (Arc::clone(&seq), "seq".into()),
                        (Arc::new(Literal::new(ree_null.clone())), "ree_nil".into()),
                    ],
                    Arc::clone(&source),
                )?),
            ));
            assert!(only_ree.equivalence_properties().constants().iter().any(
                |constant| {
                    constant
                        .expr
                        .downcast_ref::<Column>()
                        .is_some_and(|col| col.name() == "ree_nil")
                }
            ));
            assert!(narrow_sorted_input(&only_ree, &config)?.is_none());

            // Alongside a safe Boolean constant, only the safe constant is narrowed
            // while the RunEndEncoded NULL column remains in the sorted transport.
            let with_safe_flag: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
                order.clone(),
                Arc::new(ProjectionExec::try_new(
                    vec![
                        (Arc::clone(&seq), "seq".into()),
                        (Arc::new(Literal::new(ree_null)), "ree_nil".into()),
                        (
                            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                            "flag".into(),
                        ),
                    ],
                    Arc::clone(&source),
                )?),
            ));
            let restored = narrow_sorted_input(&with_safe_flag, &config)?
                .expect("safe constant should still narrow alongside REE NULL");
            assert_eq!(restored.schema(), with_safe_flag.schema());
            let restore = restored.downcast_ref::<ProjectionExec>().unwrap();
            let narrow_sort = restore.input().downcast_ref::<SortExec>().unwrap();
            assert_eq!(narrow_sort.schema().fields().len(), 2);
            assert_eq!(narrow_sort.schema().field(0).name(), "seq");
            assert_eq!(narrow_sort.schema().field(1).name(), "ree_nil");
        }
        Ok(())
    }
}
