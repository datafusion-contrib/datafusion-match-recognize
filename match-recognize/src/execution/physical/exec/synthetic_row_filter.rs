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

//! Absorb predicates whose SQL NULL semantics exclude matcher-generated rows.

use super::{BoundMatchPlan, MatchRecognizePatternExec, PlannedRuntimePolicy};
use crate::core::{EmptyMatchesMode, MatchMetadataColumn, RowsPerMatch};
use crate::execution::matching::ExecutableOutputFinalizer;
use crate::planning::can_have_nulls_outside_bitmap;
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::{Result, tree_node::TreeNode};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::{
    PhysicalExpr,
    expressions::{
        BinaryExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, Literal, NotExpr,
    },
    projection::ProjectionExprs,
    utils::{conjunction, split_conjunction},
};
use datafusion::physical_plan::{
    ExecutionPlan,
    filter::{FilterExec, FilterExecBuilder},
    limit::LocalLimitExec,
    projection::ProjectionExec,
};
use std::sync::Arc;

/// Tighten a visible matcher's physical row output using its immediate filter.
/// Returns no replacement when the predicate can observe a discarded row or
/// when evaluating fewer rows could change errors or volatile calls.
pub fn try_absorb_synthetic_row_filter(
    filter: &FilterExec,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(matcher) = filter.input().downcast_ref::<MatchRecognizePatternExec>() else {
        return try_absorb_through_match_windows(filter);
    };
    let program = matcher.program();
    let output = program.output_plan();
    let RowsPerMatch::AllRows(original) = program.rows_per_match() else {
        return Ok(None);
    };
    if !matches!(output.finalizer(), ExecutableOutputFinalizer::Rows)
        || output.stream().emits_navigation_buffer_rows()
        || !output.classifier_bitset_symbol_ids().is_empty()
        || matcher.candidate_start_core_rows.is_some()
    {
        return Ok(None);
    }

    let schema = matcher.schema();
    let input = matcher.bound.layout.input.schema();
    let visible = matcher.bound.layout.output_bindings.visible();
    let passthrough = program.output_spec().passthrough_input_indices();
    let metadata = program.output_spec().metadata_columns();
    let mut mode = original.clone();
    let mut suppress_terminal = false;
    // Return whether IS NOT NULL itself becomes redundant on surviving rows.
    let mut reject_null = |expr: &Arc<dyn PhysicalExpr>| {
        let Some(col) = expr.downcast_ref::<Column>() else {
            return false;
        };
        let slot = col.index();
        if let Some(&source) = passthrough.get(slot) {
            if visible.retains(slot) {
                return false;
            }
            suppress_terminal = true;
            let field = input.field(source);
            return !field.is_nullable()
                && !can_have_nulls_outside_bitmap(field.data_type());
        }
        match metadata.get(slot - passthrough.len()) {
            Some(MatchMetadataColumn::MatchNumber) => {
                if mode == EmptyMatchesMode::WithUnmatched {
                    mode = EmptyMatchesMode::Show;
                }
            }
            Some(MatchMetadataColumn::Classifier) => {
                mode = EmptyMatchesMode::Omit;
                suppress_terminal = true;
            }
            _ => return false,
        }
        true
    };

    let conjuncts = split_conjunction(filter.predicate());
    let mut residual = Vec::new();
    for &expr in &conjuncts {
        if !infallible_filter(expr, &schema) {
            return Ok(None);
        }
        if let Some(check) = expr.downcast_ref::<IsNotNullExpr>() {
            if reject_null(check.arg()) {
                continue;
            }
        } else if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
            && strict_comparison(binary.op())
        {
            reject_null(binary.left());
            reject_null(binary.right());
        } else if let Some(list) = expr.downcast_ref::<InListExpr>()
            && !(list.negated() && list.is_empty())
        {
            reject_null(list.expr());
        } else if let Some(not) = expr.downcast_ref::<NotExpr>()
            && let Some(check) = not.arg().downcast_ref::<IsNullExpr>()
            && reject_null(check.arg())
        {
            continue;
        }
        residual.push(Arc::clone(expr));
    }
    suppress_terminal &= program.compiled_automaton().min_match_rows() == 0
        && output.stream().emits_terminal_empty_match();
    let input: Arc<dyn ExecutionPlan> = if mode != *original || suppress_terminal {
        Arc::new(matcher.with_synthetic_row_filter(mode, suppress_terminal)?)
    } else if residual.len() < conjuncts.len() {
        Arc::clone(filter.input())
    } else {
        return Ok(None);
    };
    Ok(Some(replace_absorbed_filter(filter, input, residual)?))
}

fn replace_absorbed_filter(
    filter: &FilterExec,
    input: Arc<dyn ExecutionPlan>,
    residual: Vec<Arc<dyn PhysicalExpr>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    // An ordinal FilterExec projection retains the original Arrow fields.
    // ProjectionExec rebuilds them, losing top-level IPC dictionary attributes.
    // In that case the indexed projection can run with a constant TRUE filter.
    let keep_indexed_projection = filter.projection().is_some()
        && filter
            .schema()
            .fields()
            .iter()
            .any(|f| matches!(f.data_type(), DataType::Dictionary(_, _)));
    let plan = if residual.is_empty() && !keep_indexed_projection {
        let mut plan = input;
        if let Some(indices) = filter.projection() {
            let exprs = ProjectionExprs::from_indices(indices, &plan.schema());
            plan = Arc::new(ProjectionExec::try_new(exprs.iter().cloned(), plan)?);
        }
        if let Some(fetch) = filter.fetch() {
            plan = Arc::new(LocalLimitExec::new(plan, fetch));
        }
        plan
    } else {
        Arc::new(
            FilterExecBuilder::from(filter)
                .with_input(input)
                .with_predicate(conjunction(residual))
                .build()?,
        )
    };
    Ok(plan)
}

/// Only remove the isolated terminal partition. Filter and key columns pass
/// through infallible projections, and windows group by the matcher keys and match
/// number. Other synthetic-row rewrites cannot cross these windows.
fn try_absorb_through_match_windows(
    filter: &FilterExec,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    use crate::execution::physical::running_window::StreamingMatchWindowExec;
    use datafusion::physical_expr::window::PlainAggregateWindowExpr;
    let Some(check) = filter.predicate().downcast_ref::<IsNotNullExpr>() else {
        return Ok(None);
    };
    let Some(column) = check.arg().downcast_ref::<Column>() else {
        return Ok(None);
    };
    let mut slot = column.index();
    let mut current = filter.input();
    let mut chain = Vec::new();
    let mut window_keys: Vec<Vec<usize>> = Vec::new();
    loop {
        if let Some(projection) = current.downcast_ref::<ProjectionExec>() {
            // Removing even one row must not hide a projection error or call.
            if !projection
                .expr()
                .iter()
                .all(|e| infallible_projection(&e.expr, &projection.input().schema()))
            {
                return Ok(None);
            }
            let map = |i: usize| {
                projection
                    .expr()
                    .get(i)
                    .and_then(|e| e.expr.downcast_ref::<Column>())
                    .map(Column::index)
            };
            let Some(mapped) = map(slot) else {
                return Ok(None);
            };
            slot = mapped;
            for keys in &mut window_keys {
                for key in keys {
                    let Some(mapped) = map(*key) else {
                        return Ok(None);
                    };
                    *key = mapped;
                }
            }
            chain.push(current.clone());
            current = projection.input();
        } else {
            // Streaming admission binds known built-ins, infallible masks and
            // column ordering. General windows are a barrier: expressions()
            // omits FILTER, ordering and the function's own errors/volatility.
            // SUM/AVG may overflow over a match, but the removed partition has
            // just one row: NULL stays NULL, and a valid non-null value fits the
            // admitted output type (decimal AVG admission bounds its precision;
            // negative scales are excluded below).
            let Some(window) = current.downcast_ref::<StreamingMatchWindowExec>() else {
                break;
            };
            let input = window.input();
            let exprs = window.window_expr();
            let width = input.schema().fields().len();
            if slot >= width || window_keys.iter().flatten().any(|&i| i >= width) {
                return Ok(None);
            }
            for expr in exprs {
                // DecimalAverager uses powers of ten for scale conversion.
                // Its unsigned exponents do not cover negative input scales,
                // even for a singleton; keep that evaluation in place.
                if let Some(aggregate) =
                    expr.as_any().downcast_ref::<PlainAggregateWindowExpr>()
                    && aggregate.get_aggregate_expr().fun()
                        == datafusion::functions_aggregate::average::avg_udaf().as_ref()
                    && expr.expressions().iter().any(|arg| {
                        matches!(arg.data_type(&input.schema()),
                            Ok(DataType::Decimal128(_, scale)) if scale < 0)
                    })
                {
                    return Ok(None);
                }
                if !expr
                    .expressions()
                    .iter()
                    .all(|e| infallible_projection(e, &input.schema()))
                {
                    return Ok(None);
                }
                let Some(keys) = expr
                    .partition_by()
                    .iter()
                    .map(|e| e.downcast_ref::<Column>().map(Column::index))
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                window_keys.push(keys);
            }
            chain.push(current.clone());
            current = input;
        }
    }
    if window_keys.is_empty() {
        return Ok(None);
    }
    let Some(matcher) = current.downcast_ref::<MatchRecognizePatternExec>() else {
        return Ok(None);
    };
    let program = matcher.program();
    let spec = program.output_spec();
    let passthrough = spec.passthrough_input_indices();
    let Some(&source) = passthrough.get(slot) else {
        return Ok(None);
    };
    let input_schema = matcher.bound.layout.input.schema();
    let field = input_schema.field(source);
    if field.is_nullable()
        || can_have_nulls_outside_bitmap(field.data_type())
        || matcher.bound.layout.output_bindings.visible().retains(slot)
        || program.compiled_automaton().min_match_rows() != 0
        || !program.output_plan().stream().emits_terminal_empty_match()
    {
        return Ok(None);
    }
    let Some(mut required) = matcher
        .partition_keys()
        .iter()
        .map(|e| {
            let source = e.downcast_ref::<Column>()?.index();
            passthrough.iter().position(|&i| i == source)
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let Some(mn) = spec
        .metadata_columns()
        .iter()
        .position(|m| matches!(m, MatchMetadataColumn::MatchNumber))
    else {
        return Ok(None);
    };
    required.push(passthrough.len() + mn);
    required.sort_unstable();
    required.dedup();
    if window_keys.iter_mut().any(|keys| {
        keys.sort_unstable();
        keys.dedup();
        *keys != required
    }) {
        return Ok(None);
    }
    let RowsPerMatch::AllRows(mode) = program.rows_per_match() else {
        return Ok(None);
    };
    if !matches!(
        program.output_plan().finalizer(),
        ExecutableOutputFinalizer::Rows
    ) || program
        .output_plan()
        .stream()
        .emits_navigation_buffer_rows()
        || matcher.candidate_start_core_rows.is_some()
    {
        return Ok(None);
    }
    // Classifier flags remain valid: only the isolated terminal match is
    // removed, and every consuming or physical empty match is unchanged.
    let mut rewritten: Arc<dyn ExecutionPlan> =
        Arc::new(matcher.with_synthetic_row_filter(mode.clone(), true)?);
    for parent in chain.into_iter().rev() {
        rewritten = parent.replace_children(vec![rewritten], datafusion::physical_plan::execution_plan::ReplaceChildrenOptions::new(datafusion::physical_plan::execution_plan::ChildrenPropertiesMode::Recompute))?;
    }
    Ok(Some(replace_absorbed_filter(filter, rewritten, vec![])?))
}

impl MatchRecognizePatternExec {
    fn with_synthetic_row_filter(
        &self,
        mode: EmptyMatchesMode,
        suppress_terminal: bool,
    ) -> Result<Self> {
        let program =
            Arc::new(self.program().with_synthetic_row_filter(
                RowsPerMatch::AllRows(mode),
                suppress_terminal,
            )?);
        let layout = &self.bound.layout;
        let layout = layout.rebuild_with_input(Arc::clone(&layout.input), &program)?;
        let bound = BoundMatchPlan::from_checked_parts(
            layout,
            program,
            self.bound.display.clone(),
        );
        let policy = PlannedRuntimePolicy::new(
            &bound,
            self.policy.pattern_compile_limits,
            self.policy.compact_paths_disabled,
        );
        Ok(Self::new(bound, policy).with_raw_float_groups(self.raw_float_groups))
    }
}

fn infallible_projection(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    expr.exists(|node| {
        Ok(
            !node.is::<datafusion::physical_expr::expressions::CaseExpr>()
                && !infallible_node(node, schema),
        )
    })
    .is_ok_and(|found| !found)
}

fn strict_comparison(op: &Operator) -> bool {
    matches!(
        op,
        Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
    )
}

// Only admit kernels with known semantics on the bound Arrow types. Casts,
// arithmetic, UDFs and unfamiliar physical expressions keep the filter intact.
fn infallible_filter(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    expr.data_type(schema)
        .is_ok_and(|ty| ty == DataType::Boolean)
        && expr
            .exists(|node| Ok(!infallible_node(node, schema)))
            .is_ok_and(|found| !found)
}

fn infallible_node(node: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    let has_type = |e: &Arc<dyn PhysicalExpr>, ty: &DataType| {
        e.data_type(schema).is_ok_and(|t| &t == ty)
    };
    let comparable_type = |e: &Arc<dyn PhysicalExpr>| {
        e.data_type(schema).ok().filter(|t| {
            t.is_primitive() || t.is_string() || t.is_binary() || *t == DataType::Boolean
        })
    };
    if let Some(binary) = node.downcast_ref::<BinaryExpr>() {
        let op = binary.op();
        if matches!(op, Operator::And | Operator::Or) {
            return has_type(binary.left(), &DataType::Boolean)
                && has_type(binary.right(), &DataType::Boolean);
        }
        return (strict_comparison(op)
            || matches!(op, Operator::IsDistinctFrom | Operator::IsNotDistinctFrom))
            && comparable_type(binary.left())
                .is_some_and(|t| has_type(binary.right(), &t));
    }
    if let Some(list) = node.downcast_ref::<InListExpr>() {
        return comparable_type(list.expr())
            .is_some_and(|t| list.list().iter().all(|e| has_type(e, &t)));
    }
    if let Some(not) = node.downcast_ref::<NotExpr>() {
        return has_type(not.arg(), &DataType::Boolean);
    }
    node.is::<Column>()
        || node.is::<Literal>()
        || node.is::<IsNullExpr>()
        || node.is::<IsNotNullExpr>()
}
