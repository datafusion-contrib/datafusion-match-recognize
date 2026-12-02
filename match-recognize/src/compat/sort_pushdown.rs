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

//! Backport of DataFusion 56's `sort_pushdown` for `branch-55` (DataFusion 55.3).
//!
//! Includes upstream DataFusion 56 PR #26118 (proving custom-operator sort
//! pushdown validity before pushing sorts below custom `ExecutionPlan` nodes)
//! and PR #27331 (`LimitBehavior`-equivalent fetch-pushdown guards and
//! preserving fetches above already-ordered non-pushdown operators).

use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{HashSet, JoinSide, Result, internal_err};
use datafusion::logical_expr::JoinType;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, add_offset_to_physical_sort_exprs,
};
use datafusion::physical_expr_common::sort_expr::{
    LexOrdering, LexRequirement, OrderingRequirements, PhysicalSortExpr,
    PhysicalSortRequirement,
};
use datafusion::physical_optimizer::utils::{
    add_sort_above_with_distribution, is_sort, is_union, is_window,
};
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::buffer::BufferExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::utils::{
    ColumnIndex, calculate_join_output_ordering,
};
use datafusion::physical_plan::joins::{HashJoinExec, SortMergeJoinExec};
use datafusion::physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::tree_node::PlanContext;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::windows::BoundedWindowAggExec;
use datafusion::physical_plan::{
    ChildSatisfactionOptions, ChildrenPropertiesMode, ExecutionPlan,
    ExecutionPlanProperties, ReplaceChildrenOptions,
};

/// `OFFSET skip LIMIT fetch` on the output of one operator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RowBound {
    skip: usize,
    fetch: Option<usize>,
}

impl RowBound {
    /// `LIMIT fetch` with no offset.
    fn fetch(fetch: Option<usize>) -> Self {
        Self { skip: 0, fetch }
    }

    /// The tighter of two bounds on the same output. Both must have `skip == 0`.
    fn min(self, other: RowBound) -> RowBound {
        debug_assert!(self.skip == 0 && other.skip == 0);
        let fetch = match (self.fetch, other.fetch) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        RowBound::fetch(fetch)
    }

    /// Rows the input must produce so this bound can be applied on top of it:
    /// `skip + fetch`. `None` when there is no row limit.
    fn input_rows(self) -> Option<usize> {
        self.fetch.map(|fetch| fetch.saturating_add(self.skip))
    }
}

/// A limit node applying `bound` to `plan`: a [`GlobalLimitExec`] when it
/// skips rows or `plan` has one output partition, otherwise a per-partition
/// [`LocalLimitExec`].
fn limit_node(plan: Arc<dyn ExecutionPlan>, bound: RowBound) -> Arc<dyn ExecutionPlan> {
    match bound.input_rows() {
        Some(fetch)
            if bound.skip == 0 && plan.output_partitioning().partition_count() > 1 =>
        {
            Arc::new(LocalLimitExec::new(plan, fetch))
        }
        _ => Arc::new(GlobalLimitExec::new(plan, bound.skip, bound.fetch)),
    }
}

/// DataFusion 56 `LimitBehavior` classification reconstructed from DataFusion
/// 55.3 operator types and `ExecutionPlan` traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LimitBehaviorCompat {
    Stops,
    Limit,
    CopyToChildren,
    MoveToInput,
    Merge,
    Window,
}

fn limit_behavior_compat(plan: &Arc<dyn ExecutionPlan>) -> LimitBehaviorCompat {
    if plan.is::<GlobalLimitExec>() || plan.is::<LocalLimitExec>() {
        return LimitBehaviorCompat::Limit;
    }
    if plan.is::<UnionExec>() {
        return LimitBehaviorCompat::CopyToChildren;
    }
    if plan.is::<BoundedWindowAggExec>() {
        return LimitBehaviorCompat::Window;
    }
    if plan.is::<CoalescePartitionsExec>() || plan.is::<SortPreservingMergeExec>() {
        return LimitBehaviorCompat::Merge;
    }
    if plan.is::<CooperativeExec>() || plan.is::<ProjectionExec>() {
        return LimitBehaviorCompat::MoveToInput;
    }
    if let Some(buffer) = plan.downcast_ref::<BufferExec>() {
        return match limit_behavior_compat(buffer.input()) {
            LimitBehaviorCompat::Stops | LimitBehaviorCompat::Window => {
                LimitBehaviorCompat::Stops
            }
            LimitBehaviorCompat::Limit
            | LimitBehaviorCompat::CopyToChildren
            | LimitBehaviorCompat::MoveToInput
            | LimitBehaviorCompat::Merge => LimitBehaviorCompat::MoveToInput,
        };
    }
    if !plan.supports_limit_pushdown() {
        return LimitBehaviorCompat::Stops;
    }
    match plan.cardinality_effect() {
        CardinalityEffect::Equal => LimitBehaviorCompat::MoveToInput,
        _ => LimitBehaviorCompat::CopyToChildren,
    }
}

/// "Data class" used by sort pushdown (driven from `EnsureRequirements`)
/// to push down [`SortExec`] in the plan.
#[derive(Clone, Debug)]
pub(crate) struct ParentRequirements {
    ordering_requirement: Option<OrderingRequirements>,
    fetch: Option<usize>,
    distribution_requirement: Distribution,
}

impl Default for ParentRequirements {
    fn default() -> Self {
        Self {
            ordering_requirement: None,
            fetch: None,
            distribution_requirement: Distribution::UnspecifiedDistribution,
        }
    }
}

pub(crate) type SortPushDown = PlanContext<ParentRequirements>;

/// Input row bound used by the specialized sort-pushdown handlers.
fn input_fetch(
    plan: &Arc<dyn ExecutionPlan>,
    parent_fetch: Option<usize>,
) -> Option<usize> {
    let skip = plan
        .downcast_ref::<GlobalLimitExec>()
        .map_or(0, |limit| limit.skip());
    let output = RowBound::fetch(plan.fetch()).min(RowBound::fetch(parent_fetch));
    RowBound {
        skip,
        fetch: output.fetch,
    }
    .input_rows()
}

/// Assigns the ordering requirement of the root node to its children.
pub(crate) fn assign_initial_requirements(sort_push_down: &mut SortPushDown) {
    let reqs = sort_push_down.plan.required_input_ordering();
    let dists = sort_push_down
        .plan
        .input_distribution_requirements()
        .into_per_child();
    for (idx, (child, requirement)) in
        sort_push_down.children.iter_mut().zip(reqs).enumerate()
    {
        child.data = ParentRequirements {
            ordering_requirement: requirement,
            fetch: child.plan.fetch(),
            distribution_requirement: dists
                .get(idx)
                .cloned()
                .unwrap_or(Distribution::UnspecifiedDistribution),
        };
    }
}

/// Tries to push down the sort requirements as far as possible; removes a
/// `SortExec` when it is unnecessary.
pub(crate) fn pushdown_sorts(sort_push_down: SortPushDown) -> Result<SortPushDown> {
    sort_push_down
        .transform_down(pushdown_sorts_helper)
        .map(|transformed| transformed.data)
}

fn min_fetch(f1: Option<usize>, f2: Option<usize>) -> Option<usize> {
    RowBound::fetch(f1).min(RowBound::fetch(f2)).fetch
}

/// Returns whether a fetch on `plan` can move to its input.
fn can_push_fetch_through(plan: &Arc<dyn ExecutionPlan>) -> bool {
    match limit_behavior_compat(plan) {
        LimitBehaviorCompat::MoveToInput => true,
        LimitBehaviorCompat::Merge => plan.fetch().is_none(),
        LimitBehaviorCompat::Stops
        | LimitBehaviorCompat::Limit
        | LimitBehaviorCompat::CopyToChildren
        | LimitBehaviorCompat::Window => false,
    }
}

/// Returns a plan when the fast path for an already-satisfied ordering can also
/// preserve `parent_fetch` at the current node.
fn try_preserve_fetch_for_satisfied_plan(
    plan: &Arc<dyn ExecutionPlan>,
    parent_fetch: Option<usize>,
) -> Option<Arc<dyn ExecutionPlan>> {
    let Some(parent_fetch) = parent_fetch else {
        return Some(Arc::clone(plan));
    };
    let fetch = min_fetch(plan.fetch(), Some(parent_fetch));

    if plan.fetch() == fetch {
        return Some(Arc::clone(plan));
    }

    plan.with_fetch(fetch)
}

/// Preserves a fetch above an already ordered plan while satisfying the
/// required distribution.
fn preserve_fetch_above_ordered_plan(
    mut node: SortPushDown,
    ordering: LexOrdering,
    fetch: usize,
    required_distribution: &Distribution,
) -> SortPushDown {
    // The new limit carries the fetch, so it is no longer pending on the
    // wrapped plan.
    node.data.fetch = None;

    let input_has_multiple_partitions =
        node.plan.output_partitioning().partition_count() > 1;
    let input = Arc::clone(&node.plan);

    let limit = limit_node(input, RowBound::fetch(Some(fetch)));
    let limit_node = PlanContext::new(limit, ParentRequirements::default(), vec![node]);

    if input_has_multiple_partitions
        && matches!(required_distribution, Distribution::SinglePartition)
    {
        let merge = SortPreservingMergeExec::new(ordering, Arc::clone(&limit_node.plan))
            .with_fetch(Some(fetch));
        PlanContext::new(
            Arc::new(merge),
            ParentRequirements::default(),
            vec![limit_node],
        )
    } else {
        limit_node
    }
}

/// Returns the stricter of two distribution requirements.
/// `SinglePartition` is the strictest.
#[expect(
    deprecated,
    reason = "HashPartitioned is accepted during the KeyPartitioned migration"
)]
fn stronger_distribution(a: &Distribution, b: &Distribution) -> Distribution {
    match (a, b) {
        (Distribution::SinglePartition, _) | (_, Distribution::SinglePartition) => {
            Distribution::SinglePartition
        }
        (Distribution::HashPartitioned(exprs), _)
        | (Distribution::KeyPartitioned(exprs), _) => {
            Distribution::KeyPartitioned(exprs.clone())
        }
        (_, Distribution::HashPartitioned(exprs))
        | (_, Distribution::KeyPartitioned(exprs)) => {
            Distribution::KeyPartitioned(exprs.clone())
        }
        _ => Distribution::UnspecifiedDistribution,
    }
}

fn pushdown_sorts_helper(
    mut sort_push_down: SortPushDown,
) -> Result<Transformed<SortPushDown>> {
    let plan = sort_push_down.plan;
    let parent_fetch = sort_push_down.data.fetch;
    let parent_distribution = sort_push_down.data.distribution_requirement.clone();

    let Some(parent_requirement) = sort_push_down.data.ordering_requirement.clone()
    else {
        if is_sort(&plan) {
            let Some(sort_ordering) = plan.output_ordering().cloned() else {
                return internal_err!("SortExec should have output ordering");
            };
            let fetch = min_fetch(plan.fetch(), parent_fetch);
            sort_push_down = sort_push_down
                .children
                .swap_remove(0)
                .update_plan_from_children()?;
            sort_push_down.data.fetch = fetch;
            sort_push_down.data.ordering_requirement =
                Some(OrderingRequirements::from(sort_ordering));
            return pushdown_sorts_helper(sort_push_down);
        }
        sort_push_down.plan = plan;
        let dists = sort_push_down
            .plan
            .input_distribution_requirements()
            .into_per_child();
        for (idx, child) in sort_push_down.children.iter_mut().enumerate() {
            child.data.distribution_requirement = dists
                .get(idx)
                .cloned()
                .unwrap_or(Distribution::UnspecifiedDistribution);
        }
        return Ok(Transformed::no(sort_push_down));
    };

    let eqp = plan.equivalence_properties();
    let satisfy_parent =
        eqp.ordering_satisfy_requirement(parent_requirement.first().clone())?;

    if is_sort(&plan) {
        let Some(sort_ordering) = plan.output_ordering().cloned() else {
            return internal_err!("SortExec should have output ordering");
        };

        let sort_fetch = plan.fetch();
        let parent_is_stricter = eqp.requirements_compatible(
            parent_requirement.first().clone(),
            sort_ordering.clone().into(),
        );

        sort_push_down = sort_push_down
            .children
            .swap_remove(0)
            .update_plan_from_children()?;
        if !satisfy_parent && !parent_is_stricter {
            sort_push_down = add_sort_above_with_distribution(
                sort_push_down,
                parent_requirement.into_single(),
                parent_fetch,
                &parent_distribution,
            );
            sort_push_down.children[0].data = ParentRequirements {
                ordering_requirement: Some(OrderingRequirements::from(sort_ordering)),
                fetch: sort_fetch,
                distribution_requirement: Distribution::UnspecifiedDistribution,
            };
            return Ok(Transformed::yes(sort_push_down));
        } else {
            sort_push_down.data.fetch = min_fetch(sort_fetch, parent_fetch);
            sort_push_down.data.distribution_requirement =
                Distribution::UnspecifiedDistribution;
            let current_is_stricter = eqp.requirements_compatible(
                sort_ordering.clone().into(),
                parent_requirement.first().clone(),
            );
            sort_push_down.data.ordering_requirement =
                if current_is_stricter || (sort_fetch.is_some() && satisfy_parent) {
                    Some(OrderingRequirements::from(sort_ordering))
                } else {
                    Some(parent_requirement)
                };
            return pushdown_sorts_helper(sort_push_down);
        }
    }

    let can_push_fetch_to_children = can_push_fetch_through(&plan);
    sort_push_down.plan = plan;
    let plan_with_preserved_fetch = if satisfy_parent {
        try_preserve_fetch_for_satisfied_plan(&sort_push_down.plan, parent_fetch)
    } else {
        None
    };
    if let Some(plan) = plan_with_preserved_fetch {
        sort_push_down.plan = plan;
        let reqs = sort_push_down.plan.required_input_ordering();
        let dists = sort_push_down
            .plan
            .input_distribution_requirements()
            .into_per_child();

        let effective_parent_dist =
            if sort_push_down.plan.output_partitioning().partition_count() == 1 {
                Distribution::UnspecifiedDistribution
            } else {
                parent_distribution.clone()
            };
        let child_fetch = if can_push_fetch_to_children {
            parent_fetch
        } else {
            None
        };

        for (idx, (child, order)) in
            sort_push_down.children.iter_mut().zip(reqs).enumerate()
        {
            child.data.ordering_requirement = order;
            child.data.fetch = min_fetch(child_fetch, child.data.fetch);
            child.data.distribution_requirement = stronger_distribution(
                &effective_parent_dist,
                dists
                    .get(idx)
                    .unwrap_or(&Distribution::UnspecifiedDistribution),
            );
        }
    } else if let Some(proposal) = pushdown_requirement_to_children(
        &sort_push_down.plan,
        parent_requirement.clone(),
        parent_fetch,
    )? {
        let dists = sort_push_down
            .plan
            .input_distribution_requirements()
            .into_per_child();
        let effective_dist =
            if sort_push_down.plan.output_partitioning().partition_count() == 1 {
                Distribution::UnspecifiedDistribution
            } else {
                parent_distribution.clone()
            };
        for (idx, (child, order)) in sort_push_down
            .children
            .iter_mut()
            .zip(proposal.child_orderings)
            .enumerate()
        {
            child.data.ordering_requirement = order;
            child.data.fetch = proposal.child_fetch;
            child.data.distribution_requirement = stronger_distribution(
                &effective_dist,
                dists
                    .get(idx)
                    .unwrap_or(&Distribution::UnspecifiedDistribution),
            );
        }
        sort_push_down.data.ordering_requirement = None;
    } else if satisfy_parent && let Some(fetch) = parent_fetch {
        let ordering = sort_push_down
            .plan
            .output_ordering()
            .cloned()
            .unwrap_or_else(|| parent_requirement.into_single().into());
        sort_push_down = preserve_fetch_above_ordered_plan(
            sort_push_down,
            ordering,
            fetch,
            &parent_distribution,
        );
        assign_initial_requirements(&mut sort_push_down);
    } else {
        sort_push_down = add_sort_above_with_distribution(
            sort_push_down,
            parent_requirement.into_single(),
            parent_fetch,
            &parent_distribution,
        );
        assign_initial_requirements(&mut sort_push_down);
    }
    Ok(Transformed::yes(sort_push_down))
}

/// Child orderings and the input row bound that can accompany sort pushdown.
struct SortPushdownProposal {
    child_orderings: Vec<Option<OrderingRequirements>>,
    child_fetch: Option<usize>,
}

/// Calculate the pushdown ordering requirements for children.
/// If sort cannot be pushed down, return `None`.
fn pushdown_requirement_to_children(
    plan: &Arc<dyn ExecutionPlan>,
    parent_required: OrderingRequirements,
    parent_fetch: Option<usize>,
) -> Result<Option<SortPushdownProposal>> {
    if parent_fetch.is_some() && !can_push_fetch_through(plan) {
        return Ok(None);
    }

    let maintains_input_order = plan.maintains_input_order();
    let child_orderings = if is_window(plan) {
        let mut required_input_ordering = plan.required_input_ordering();
        let maybe_child_requirement = required_input_ordering.swap_remove(0);
        let child_plan = plan.children().swap_remove(0);
        let Some(child_req) = maybe_child_requirement else {
            return Ok(None);
        };
        match determine_children_requirement(&parent_required, &child_req, child_plan) {
            RequirementsCompatibility::Satisfy => {
                if !plan
                    .equivalence_properties()
                    .ordering_satisfy_requirement(parent_required.first().clone())?
                {
                    return Ok(None);
                }

                Ok(Some(vec![Some(child_req)]))
            }
            RequirementsCompatibility::Compatible(adjusted) => {
                if !plan
                    .equivalence_properties()
                    .ordering_satisfy_requirement(parent_required.first().clone())?
                {
                    return Ok(None);
                }

                Ok(Some(vec![adjusted]))
            }
            RequirementsCompatibility::NonCompatible => Ok(None),
        }
    } else if let Some(sort_exec) = plan.downcast_ref::<SortExec>() {
        let Some(sort_ordering) = sort_exec.properties().output_ordering().cloned()
        else {
            return internal_err!("SortExec should have output ordering");
        };
        sort_exec
            .properties()
            .eq_properties
            .requirements_compatible(
                parent_required.first().clone(),
                sort_ordering.into(),
            )
            .then(|| Ok(vec![Some(parent_required)]))
            .transpose()
    } else if plan.is::<GlobalLimitExec>() || plan.is::<LocalLimitExec>() {
        let refines_sort_below = plan.children()[0].is::<SortExec>()
            && plan.output_ordering().is_some_and(|ordering| {
                plan.equivalence_properties().requirements_compatible(
                    parent_required.first().clone(),
                    ordering.clone().into(),
                )
            });
        if refines_sort_below {
            Ok(Some(vec![Some(parent_required)]))
        } else {
            Ok(None)
        }
    } else if plan.is::<SortPreservingMergeExec>() {
        Ok(None)
    } else if is_union(plan) {
        Ok(Some(vec![Some(parent_required); plan.children().len()]))
    } else if let Some(smj) = plan.downcast_ref::<SortMergeJoinExec>() {
        let left_columns_len = smj.left().schema().fields().len();
        let parent_ordering: Vec<PhysicalSortExpr> = parent_required
            .first()
            .iter()
            .cloned()
            .map(Into::into)
            .collect();
        let eqp = smj.properties().equivalence_properties();
        match expr_source_side(eqp, parent_ordering, smj.join_type(), left_columns_len) {
            Some((JoinSide::Left, ordering)) => try_pushdown_requirements_to_join(
                smj,
                parent_required.into_single(),
                ordering,
                JoinSide::Left,
            ),
            Some((JoinSide::Right, ordering)) => {
                let right_offset =
                    smj.schema().fields.len() - smj.right().schema().fields.len();
                let ordering = add_offset_to_physical_sort_exprs(
                    ordering,
                    -(right_offset as isize),
                )?;
                try_pushdown_requirements_to_join(
                    smj,
                    parent_required.into_single(),
                    ordering,
                    JoinSide::Right,
                )
            }
            _ => Ok(None),
        }
    } else if let Some(aggregate_exec) = plan.downcast_ref::<AggregateExec>() {
        handle_aggregate_pushdown(aggregate_exec, parent_required)
    } else if let Some(projection_exec) = plan.downcast_ref::<ProjectionExec>() {
        handle_projection_pushdown(projection_exec, &parent_required)
    } else if maintains_input_order.is_empty()
        || !maintains_input_order.iter().any(|maintains| *maintains)
        || plan.is::<RepartitionExec>()
        || plan.is::<FilterExec>()
        || pushdown_would_violate_requirements(&parent_required, plan.as_ref())
    {
        Ok(None)
    } else if let Some(hash_join) = plan.downcast_ref::<HashJoinExec>() {
        handle_hash_join(hash_join, parent_required)
    } else {
        return Ok(handle_custom_pushdown(
            plan,
            parent_required,
            &maintains_input_order,
        )?
        .map(|child_orderings| SortPushdownProposal {
            child_orderings,
            child_fetch: parent_fetch,
        }));
    };

    Ok(
        child_orderings?.map(|child_orderings| SortPushdownProposal {
            child_orderings,
            child_fetch: input_fetch(plan, parent_fetch),
        }),
    )
}

fn remap_requirement_through_projection(
    projection: &ProjectionExec,
    parent_required: &OrderingRequirements,
) -> Option<OrderingRequirements> {
    let exprs = projection.expr();
    let (alternatives, soft) = parent_required.clone().into_alternatives();
    let remapped = alternatives
        .iter()
        .filter_map(|req| remap_lex_requirement_through_projection(exprs, req));
    OrderingRequirements::new_alternatives(remapped, soft)
}

fn remap_lex_requirement_through_projection(
    exprs: &[ProjectionExpr],
    req: &LexRequirement,
) -> Option<LexRequirement> {
    let mut child_reqs = Vec::with_capacity(req.len());
    for sort_req in req.iter() {
        let col = sort_req.expr.downcast_ref::<Column>()?;
        let proj_expr = exprs.get(col.index())?;
        let child_col = proj_expr.expr.downcast_ref::<Column>()?;
        child_reqs.push(PhysicalSortRequirement::new(
            Arc::new(child_col.clone()),
            sort_req.options,
        ));
    }
    LexRequirement::new(child_reqs)
}

fn handle_aggregate_pushdown(
    aggregate_exec: &AggregateExec,
    parent_required: OrderingRequirements,
) -> Result<Option<Vec<Option<OrderingRequirements>>>> {
    if !aggregate_exec
        .maintains_input_order()
        .into_iter()
        .any(|o| o)
    {
        return Ok(None);
    }

    let group_expr = aggregate_exec.group_expr();
    if group_expr.has_grouping_set() {
        return Ok(None);
    }

    let group_input_exprs = group_expr.input_exprs();
    let parent_requirement = parent_required.into_single();
    let mut child_requirement = Vec::with_capacity(parent_requirement.len());

    for req in parent_requirement {
        let Some(column) = req.expr.downcast_ref::<Column>() else {
            return Ok(None);
        };
        if column.index() >= group_input_exprs.len() {
            return Ok(None);
        }
        child_requirement.push(PhysicalSortRequirement::new(
            Arc::clone(&group_input_exprs[column.index()]),
            req.options,
        ));
    }

    let Some(child_requirement) = LexRequirement::new(child_requirement) else {
        return Ok(None);
    };

    if aggregate_exec
        .input()
        .equivalence_properties()
        .ordering_satisfy_requirement(child_requirement.iter().cloned())?
    {
        let child_requirements = OrderingRequirements::new(child_requirement);
        Ok(Some(vec![Some(child_requirements)]))
    } else {
        Ok(None)
    }
}

fn pushdown_would_violate_requirements(
    parent_required: &OrderingRequirements,
    child: &dyn ExecutionPlan,
) -> bool {
    child
        .required_input_ordering()
        .into_iter()
        .flatten()
        .any(|child_required| {
            child_required
                .into_single()
                .iter()
                .zip(parent_required.first().iter())
                .all(|(c, p)| !c.compatible(p))
        })
}

fn determine_children_requirement(
    parent_required: &OrderingRequirements,
    child_requirement: &OrderingRequirements,
    child_plan: &Arc<dyn ExecutionPlan>,
) -> RequirementsCompatibility {
    let eqp = child_plan.equivalence_properties();
    if eqp.requirements_compatible(
        child_requirement.first().clone(),
        parent_required.first().clone(),
    ) {
        RequirementsCompatibility::Satisfy
    } else if eqp.requirements_compatible(
        parent_required.first().clone(),
        child_requirement.first().clone(),
    ) {
        RequirementsCompatibility::Compatible(Some(parent_required.clone()))
    } else {
        RequirementsCompatibility::NonCompatible
    }
}

fn try_pushdown_requirements_to_join(
    smj: &SortMergeJoinExec,
    parent_required: LexRequirement,
    sort_exprs: Vec<PhysicalSortExpr>,
    push_side: JoinSide,
) -> Result<Option<Vec<Option<OrderingRequirements>>>> {
    let mut smj_required_orderings = smj.required_input_ordering();

    let ordering = LexOrdering::new(sort_exprs.clone());
    let (new_left_ordering, new_right_ordering) = match push_side {
        JoinSide::Left => {
            let mut left_eq_properties = smj.left().equivalence_properties().clone();
            left_eq_properties.reorder(sort_exprs)?;
            let Some(left_requirement) = smj_required_orderings.swap_remove(0) else {
                return Ok(None);
            };
            if !left_eq_properties
                .ordering_satisfy_requirement(left_requirement.into_single())?
            {
                return Ok(None);
            }
            (ordering.as_ref(), smj.right().output_ordering())
        }
        JoinSide::Right => {
            let mut right_eq_properties = smj.right().equivalence_properties().clone();
            right_eq_properties.reorder(sort_exprs)?;
            let Some(right_requirement) = smj_required_orderings.swap_remove(1) else {
                return Ok(None);
            };
            if !right_eq_properties
                .ordering_satisfy_requirement(right_requirement.into_single())?
            {
                return Ok(None);
            }
            (smj.left().output_ordering(), ordering.as_ref())
        }
        JoinSide::None => return Ok(None),
    };
    let join_type = smj.join_type();
    let probe_side = SortMergeJoinExec::probe_side(&join_type);
    let new_output_ordering = calculate_join_output_ordering(
        new_left_ordering,
        new_right_ordering,
        join_type,
        smj.left().schema().fields.len(),
        &smj.maintains_input_order(),
        Some(probe_side),
    )?;
    let mut smj_eqs = smj.properties().equivalence_properties().clone();
    if let Some(new_output_ordering) = new_output_ordering {
        smj_eqs.reorder(new_output_ordering)?;
    }
    let should_pushdown = smj_eqs.ordering_satisfy_requirement(parent_required)?;
    Ok(should_pushdown.then(|| {
        let mut required_input_ordering = smj.required_input_ordering();
        let new_req = ordering.map(Into::into);
        match push_side {
            JoinSide::Left => {
                required_input_ordering[0] = new_req;
            }
            JoinSide::Right => {
                required_input_ordering[1] = new_req;
            }
            JoinSide::None => unreachable!(),
        }
        required_input_ordering
    }))
}

fn expr_source_side(
    eqp: &EquivalenceProperties,
    mut ordering: Vec<PhysicalSortExpr>,
    join_type: JoinType,
    left_columns_len: usize,
) -> Option<(JoinSide, Vec<PhysicalSortExpr>)> {
    match join_type {
        JoinType::Inner
        | JoinType::Left
        | JoinType::Right
        | JoinType::Full
        | JoinType::LeftMark
        | JoinType::RightMark => {
            let eq_group = eqp.eq_group();
            let mut right_ordering = ordering.clone();
            let (mut valid_left, mut valid_right) = (true, true);
            for (left, right) in ordering.iter_mut().zip(right_ordering.iter_mut()) {
                let col = left.expr.downcast_ref::<Column>()?;
                let eq_class = eq_group.get_equivalence_class(&left.expr);
                if col.index() < left_columns_len {
                    if valid_right {
                        valid_right = eq_class.is_some_and(|cls| {
                            for expr in cls.iter() {
                                if expr
                                    .downcast_ref::<Column>()
                                    .is_some_and(|c| c.index() >= left_columns_len)
                                {
                                    right.expr = Arc::clone(expr);
                                    return true;
                                }
                            }
                            false
                        });
                    }
                } else if valid_left {
                    valid_left = eq_class.is_some_and(|cls| {
                        for expr in cls.iter() {
                            if expr
                                .downcast_ref::<Column>()
                                .is_some_and(|c| c.index() < left_columns_len)
                            {
                                left.expr = Arc::clone(expr);
                                return true;
                            }
                        }
                        false
                    });
                }
                if !(valid_left || valid_right) {
                    return None;
                }
            }
            if valid_left {
                Some((JoinSide::Left, ordering))
            } else if valid_right {
                Some((JoinSide::Right, right_ordering))
            } else {
                None
            }
        }
        JoinType::LeftSemi | JoinType::LeftAnti => ordering
            .iter()
            .all(|e| e.expr.is::<Column>())
            .then_some((JoinSide::Left, ordering)),
        JoinType::RightSemi | JoinType::RightAnti => ordering
            .iter()
            .all(|e| e.expr.is::<Column>())
            .then_some((JoinSide::Right, ordering)),
    }
}

fn handle_custom_pushdown(
    plan: &Arc<dyn ExecutionPlan>,
    parent_required: OrderingRequirements,
    maintains_input_order: &[bool],
) -> Result<Option<Vec<Option<OrderingRequirements>>>> {
    let plan_children = plan.children();

    if plan_children.is_empty() {
        return Ok(None);
    }

    let output_requirement = parent_required.into_single();
    let Some(columns) = output_requirement
        .iter()
        .map(|sort| sort.expr.downcast_ref::<Column>())
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };

    let children_schema_lengths: Vec<usize> = plan_children
        .iter()
        .map(|c| c.schema().fields().len())
        .collect();

    let Some(maintained_child_idx) = maintains_input_order
        .iter()
        .enumerate()
        .find(|(_, m)| **m)
        .map(|pair| pair.0)
    else {
        return Ok(None);
    };

    let start_idx = children_schema_lengths[..maintained_child_idx]
        .iter()
        .sum::<usize>();
    let end_idx = start_idx + children_schema_lengths[maintained_child_idx];
    let fits_maintained_input = columns
        .iter()
        .all(|col| (start_idx..end_idx).contains(&col.index()));

    if !fits_maintained_input {
        return Ok(None);
    }

    let child_schema = plan_children[maintained_child_idx].schema();
    let mapped_requirement = columns
        .iter()
        .zip(output_requirement.iter())
        .map(|(col, req)| {
            let index = col.index() - start_idx;
            let col = Column::new(child_schema.field(index).name(), index);
            PhysicalSortRequirement::new(Arc::new(col), req.options)
        })
        .collect::<Vec<_>>();

    let child_requirements = maintains_input_order
        .iter()
        .map(|&maintains_order| {
            if maintains_order {
                LexRequirement::new(mapped_requirement.clone())
                    .map(OrderingRequirements::new)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    if !is_custom_sort_pushdown_valid(plan, &child_requirements, output_requirement)? {
        return Ok(None);
    }
    Ok(Some(child_requirements))
}

fn is_custom_sort_pushdown_valid(
    plan: &Arc<dyn ExecutionPlan>,
    child_requirements: &[Option<OrderingRequirements>],
    output_requirement: LexRequirement,
) -> Result<bool> {
    let plan_children = plan.children();

    let selecting_sort = if plan.fetch().is_some() {
        let ([child], [Some(_)]) = (plan_children.as_slice(), child_requirements) else {
            return Ok(false);
        };
        let Some(sort) = child.downcast_ref::<SortExec>() else {
            return Ok(false);
        };
        Some(sort)
    } else {
        None
    };

    let mut probe_children = Vec::with_capacity(plan_children.len());
    for (child, required) in plan_children.iter().zip(child_requirements) {
        let Some(required) = required else {
            probe_children.push(Arc::clone(child));
            continue;
        };
        let input_width = child.schema().fields().len();
        if required.first().iter().any(|sort| {
            collect_columns(&sort.expr)
                .iter()
                .any(|column| column.index() >= input_width)
        }) {
            return Ok(false);
        }
        let ordering: LexOrdering = required.first().clone().into();
        let child_properties = child.equivalence_properties();
        if let Some(sort) = selecting_sort {
            let mut proposed_properties = child_properties.clone();
            proposed_properties.clear_orderings();
            proposed_properties.add_ordering(ordering.clone());
            if !proposed_properties.ordering_satisfy(sort.expr().clone())? {
                return Ok(false);
            }
        }
        if child.boundedness().is_unbounded()
            && !child_properties.ordering_satisfy_requirement(required.first().clone())?
        {
            return Ok(false);
        }
        probe_children.push(Arc::new(
            SortExec::new(ordering, Arc::clone(child)).with_preserve_partitioning(true),
        ));
    }

    let children = probe_children.iter().map(Arc::as_ref).collect::<Vec<_>>();
    if !sort_pushdown_input_orderings_satisfied(plan.as_ref(), &children)? {
        return Ok(false);
    }

    let probe = Arc::clone(plan).replace_children(
        probe_children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )?;

    Ok(sort_pushdown_inputs_satisfied(probe.as_ref())?
        && probe
            .equivalence_properties()
            .ordering_satisfy_requirement(output_requirement)?)
}

fn sort_pushdown_input_orderings_satisfied(
    plan: &dyn ExecutionPlan,
    children: &[&dyn ExecutionPlan],
) -> Result<bool> {
    let ordering = plan.required_input_ordering();
    if ordering.len() != children.len() {
        return Ok(false);
    }
    for (child, required) in children.iter().zip(ordering) {
        if let Some(required) = required
            && !child
                .equivalence_properties()
                .ordering_satisfy_requirement(required.first().clone())?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn sort_pushdown_inputs_satisfied(plan: &dyn ExecutionPlan) -> Result<bool> {
    let children = plan
        .children()
        .into_iter()
        .map(Arc::as_ref)
        .collect::<Vec<_>>();
    let distribution = plan.input_distribution_requirements();
    if distribution.per_child_distributions().len() != children.len()
        || !sort_pushdown_input_orderings_satisfied(plan, &children)?
    {
        return Ok(false);
    }
    let options = ChildSatisfactionOptions::new().with_allow_subset(true);
    for (index, child) in children.iter().enumerate() {
        let satisfaction = distribution.child_satisfaction(index, *child, options)?;
        if !satisfaction.is_satisfied() {
            return Ok(false);
        }
    }
    Ok(distribution
        .unsatisfied_co_partitioned_children(plan.name(), &children)?
        .is_empty())
}

fn handle_hash_join(
    plan: &HashJoinExec,
    parent_required: OrderingRequirements,
) -> Result<Option<Vec<Option<OrderingRequirements>>>> {
    if !plan.maintains_input_order()[1] {
        return Ok(None);
    }

    let requirement = parent_required.into_single();
    let all_indices: HashSet<_> = requirement
        .iter()
        .flat_map(|order| {
            collect_columns(&order.expr)
                .into_iter()
                .map(|col| col.index())
                .collect::<HashSet<_>>()
        })
        .collect();

    let column_indices = build_join_column_index(plan);
    let projected_indices: Vec<_> = if let Some(projection) = plan.projection.as_ref() {
        projection.iter().map(|&i| &column_indices[i]).collect()
    } else {
        column_indices.iter().collect()
    };
    let all_from_right_child = all_indices.iter().all(|i| {
        projected_indices
            .get(*i)
            .is_some_and(|ci| ci.side == JoinSide::Right)
    });

    let plan_children = plan.children();

    if all_from_right_child {
        let updated_parent_req = requirement
            .into_iter()
            .map(|req| {
                let child_schema = plan_children[1].schema();
                let updated_columns = req
                    .expr
                    .transform_up(|expr| {
                        if let Some(col) = expr.downcast_ref::<Column>() {
                            let index = projected_indices[col.index()].index;
                            Ok(Transformed::yes(Arc::new(Column::new(
                                child_schema.field(index).name(),
                                index,
                            ))))
                        } else {
                            Ok(Transformed::no(expr))
                        }
                    })?
                    .data;
                Ok(PhysicalSortRequirement::new(updated_columns, req.options))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Some(vec![
            None,
            LexRequirement::new(updated_parent_req).map(OrderingRequirements::new),
        ]))
    } else {
        Ok(None)
    }
}

fn build_join_column_index(plan: &HashJoinExec) -> Vec<ColumnIndex> {
    let map_fields = |schema: SchemaRef, side: JoinSide| {
        schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, _)| ColumnIndex { index, side })
            .collect::<Vec<_>>()
    };

    match plan.join_type() {
        JoinType::Inner | JoinType::Right => {
            map_fields(plan.left().schema(), JoinSide::Left)
                .into_iter()
                .chain(map_fields(plan.right().schema(), JoinSide::Right))
                .collect::<Vec<_>>()
        }
        JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
            map_fields(plan.right().schema(), JoinSide::Right)
        }
        _ => unreachable!("unexpected join type: {}", plan.join_type()),
    }
}

#[derive(Debug)]
enum RequirementsCompatibility {
    Satisfy,
    Compatible(Option<OrderingRequirements>),
    NonCompatible,
}

fn handle_projection_pushdown(
    projection_exec: &ProjectionExec,
    parent_required: &OrderingRequirements,
) -> Result<Option<Vec<Option<OrderingRequirements>>>> {
    if projection_exec
        .expr()
        .iter()
        .any(|expr| !expr.expr.is::<Column>())
    {
        return Ok(None);
    }

    let Some(requirements) =
        remap_requirement_through_projection(projection_exec, parent_required)
    else {
        return Ok(None);
    };
    let pushed = parent_required.iter().find_map(|required| {
        remap_lex_requirement_through_projection(projection_exec.expr(), required)
            .map(|remapped| (required, remapped))
    });
    if let Some((required, remapped)) = pushed
        && projection_exec
            .input()
            .equivalence_properties()
            .ordering_satisfy_requirement(remapped)?
        && !projection_exec
            .properties()
            .equivalence_properties()
            .ordering_satisfy_requirement(required.clone())?
    {
        return Ok(None);
    }
    Ok(Some(vec![Some(requirements)]))
}
