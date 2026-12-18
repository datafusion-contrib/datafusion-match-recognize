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

//! Bind static predicates of every program against ordered input. A Halo
//! worker keeps SQL windows upstream, where they see the full partition.

use crate::core::{MatchRecognizeOutputSpec, StaticPredicateKind, SymbolId};
use crate::execution::classification::{
    ClassifiedPredicate, DemandedPredicate, MatchAwareClassification, PredicateValidity,
};
use crate::execution::classification::{
    Neighbor, OffsetColumns, StaticClassification, StaticRule, is_strict_comparison,
};
use crate::execution::matching::{
    ExecutableMatchProgram, ExecutableOutputFinalizer, ExecutableSymbolEvaluator,
};
use crate::execution::physical::navigation::{
    ShiftMap, bind_rule_excluding, checked_windows_on, flatten_projections,
    is_infallible_physical_expr, reuse_computed_window_args,
};
use crate::planning::boolean_transport_narrows;
use crate::planning::logical::MatchRecognize;
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::{
    expressions::{BinaryExpr, Column, IsNullExpr, Literal},
    projection::ProjectionExpr,
    utils::collect_columns,
};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::{
    ExecutionPlan, PhysicalExpr,
    projection::ProjectionExec,
    windows::{BoundedWindowAggExec, WindowAggExec},
};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

pub(in crate::execution) fn membership(
    expr: &Arc<dyn PhysicalExpr>,
) -> &Arc<dyn PhysicalExpr> {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::IsNotDistinctFrom
        && binary
            .right()
            .downcast_ref::<Literal>()
            .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(true)))
    {
        binary.left()
    } else {
        expr
    }
}

pub(in crate::execution) fn comparison_expr(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(&Arc<dyn PhysicalExpr>, Operator, &ScalarValue)> {
    let binary = membership(expr).downcast_ref::<BinaryExpr>()?;
    let (operand, op, literal) =
        if let Some(literal) = binary.right().downcast_ref::<Literal>() {
            (binary.left(), *binary.op(), literal.value())
        } else {
            (
                binary.right(),
                binary.op().swap()?,
                binary.left().downcast_ref::<Literal>()?.value(),
            )
        };
    (is_strict_comparison(op) && !literal.is_null()).then_some((operand, op, literal))
}

pub(super) fn comparison_type(ty: &DataType) -> Option<&DataType> {
    let underlying = match ty {
        // The string dictionary keeps SQL ordering through its referenced values.
        // Numeric dictionaries can require SQL-specific coercion (e.g. signed zero).
        DataType::Dictionary(_, values)
            if matches!(values.as_ref(), DataType::Utf8 | DataType::Utf8View) =>
        {
            values.as_ref()
        }
        _ => ty,
    };
    if !matches!(
        underlying,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal128(_, _)
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Duration(_)
            | DataType::Timestamp(_, _)
            | DataType::Utf8
            | DataType::Utf8View
    ) {
        return None;
    }
    Some(underlying)
}

pub(in crate::execution) fn typed_literal(
    ty: &DataType,
    literal: &ScalarValue,
) -> Option<ScalarValue> {
    let underlying = comparison_type(ty)?;
    if literal.data_type() == *ty {
        Some(literal.clone())
    } else if matches!(underlying, DataType::Utf8 | DataType::Utf8View)
        && matches!(literal, ScalarValue::Utf8(_) | ScalarValue::Utf8View(_))
    {
        literal.cast_to(ty).ok()
    } else {
        None
    }
}

pub(in crate::execution) fn raw_column(
    raw: &mut Vec<ProjectionExpr>,
    source: &Column,
) -> Option<usize> {
    if let Some(i) = raw
        .iter()
        .position(|e| e.expr.downcast_ref::<Column>() == Some(source))
    {
        return Some(i);
    }
    if raw.iter().any(|e| e.alias == source.name()) {
        return None;
    }
    raw.push(ProjectionExpr::new(Arc::new(source.clone()), source.name()));
    Some(raw.len() - 1)
}

/// Return `true` when `index` names an unshifted column of `source`.
/// When computed window operands are pre-projected onto `source`, `shifts` keys
/// lie below `width` and hold `__mr_window_unused_*` NULL placeholders.
pub(super) fn is_current_column(index: usize, width: usize, shifts: &ShiftMap) -> bool {
    index < width && !shifts.contains_key(&index)
}

pub(in crate::execution) struct BoundInput {
    pub(in crate::execution) input: Arc<dyn ExecutionPlan>,
    pub(in crate::execution) classification: Option<MatchAwareClassification>,
    pub(in crate::execution) offsets: Option<OffsetColumns>,
    pub(in crate::execution) rules: Vec<StaticRule>,
    /// Shifted window columns proven unread after static predicate absorption.
    pub(in crate::execution) unused_window_columns: HashSet<usize>,
}

pub(in crate::execution) fn bind_post_order_input(
    input: &Arc<dyn ExecutionPlan>,
    program: &ExecutableMatchProgram,
    mr: &MatchRecognize,
    partition: &[Arc<dyn PhysicalExpr>],
    order: &[PhysicalSortExpr],
    allow_windows: bool,
    prefer_narrow_booleans: bool,
) -> Result<Option<BoundInput>> {
    let protected =
        protected_columns(program, mr, program.output_plan().spec(), partition, order);
    if let Some(projection) = input.downcast_ref::<ProjectionExec>() {
        // Compose projection expressions without pushing them into a scan. The
        // classifier must see raw comparisons before Parquet projection pushdown
        // or a CSE projection hides them behind Boolean columns.
        let output_schema = projection.schema();
        let (base, flat) = flatten_projections(projection);
        if allow_windows
            && !program.has_deferred_evaluator_factory()
            && let Some((source, shifts, computed)) =
                checked_windows_on(base, &flat, mr, partition, order)
        {
            let rewritten = reuse_computed_window_args(&flat, &computed);
            let source_schema = if computed.is_empty() {
                base.schema()
            } else {
                source.schema()
            };
            if let Some(bound) = bind_projection(
                ProjectionView {
                    schema: Arc::clone(&output_schema),
                    exprs: &rewritten,
                    source_schema,
                },
                program,
                mr.program().symbols(),
                &protected,
                &source,
                &shifts,
            )? {
                return Ok(Some(bound));
            }
        }
        // Ordered window absorption above always takes precedence over retaining
        // a pre-exchange Boolean projection.
        if prefer_narrow_booleans
            && should_keep_narrow_boolean_projection(
                projection, base, &flat, program, mr, &protected,
            )
        {
            if program.base_variant().lane_scan_program().is_some() {
                if let Some(bound) = bind_identity_lane(input, program, mr, &protected)? {
                    return Ok(Some(bound));
                }
            } else if !program.can_skip_candidate_evaluation
                || program
                    .base_variant()
                    .automaton()
                    .required_anchors()
                    .is_empty()
            {
                return Ok(None);
            }
        }
        if let Some(bound) = bind_projection(
            ProjectionView {
                schema: output_schema,
                exprs: &flat,
                source_schema: base.schema(),
            },
            program,
            mr.program().symbols(),
            &protected,
            base,
            &ShiftMap::new(),
        )? {
            return Ok(Some(bound));
        }
        // Composition can expose a cast or function outside the raw adapter's
        // domain. Keep that computation upstream and bind its projected operands.
        if let Some(bound) = bind_projection(
            ProjectionView::from_exec(projection),
            program,
            mr.program().symbols(),
            &protected,
            projection.input(),
            &ShiftMap::new(),
        )? {
            return Ok(Some(bound));
        }
    } else if allow_windows
        && !program.has_deferred_evaluator_factory()
        && (input.is::<BoundedWindowAggExec>() || input.is::<WindowAggExec>())
    {
        let schema = input.schema();
        let identity = identity_projection_exprs(&schema);
        if let Some((source, shifts, computed)) =
            checked_windows_on(input, &identity, mr, partition, order)
        {
            let source_schema = if computed.is_empty() {
                Arc::clone(&schema)
            } else {
                source.schema()
            };
            if let Some(bound) = bind_projection(
                ProjectionView {
                    schema: Arc::clone(&schema),
                    exprs: &identity,
                    source_schema,
                },
                program,
                mr.program().symbols(),
                &protected,
                &source,
                &shifts,
            )? {
                return Ok(Some(bound));
            }
        }
    }
    bind_identity_lane(input, program, mr, &protected)
}

fn identity_projection_exprs(schema: &SchemaRef) -> Vec<ProjectionExpr> {
    schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| ProjectionExpr::new(Arc::new(Column::new(f.name(), i)), f.name()))
        .collect()
}

/// Bind precomputed Arrow Boolean columns in-place so Lane can consume a
/// packed `u64` eligibility column without moving or re-evaluating their
/// expressions across an upstream exchange.
fn bind_identity_lane(
    input: &Arc<dyn ExecutionPlan>,
    program: &ExecutableMatchProgram,
    mr: &MatchRecognize,
    protected: &HashSet<usize>,
) -> Result<Option<BoundInput>> {
    if program.base_variant().lane_scan_program().is_none() {
        return Ok(None);
    }
    let schema = input.schema();
    let identity = identity_projection_exprs(&schema);
    bind_projection(
        ProjectionView {
            schema: schema.clone(),
            exprs: &identity,
            source_schema: schema,
        },
        program,
        mr.program().symbols(),
        protected,
        input,
        &ShiftMap::new(),
    )
}

/// Decide whether keeping a pre-exchange `ProjectionExec` that materializes
/// infallible static Boolean predicates strictly narrows exchange/sort
/// transport compared to flattening those predicates into raw operands.
fn should_keep_narrow_boolean_projection(
    projection: &ProjectionExec,
    base: &Arc<dyn ExecutionPlan>,
    flat: &[ProjectionExpr],
    program: &ExecutableMatchProgram,
    mr: &MatchRecognize,
    protected: &HashSet<usize>,
) -> bool {
    if mr
        .program()
        .symbols()
        .iter()
        .any(|s| s.demanded_expr().is_some())
        || flat.iter().any(|p| is_volatile(&p.expr))
    {
        return false;
    }
    let schema = projection.schema();
    let base_schema = base.schema();
    let mut computed = HashSet::new();
    for out in program
        .base_variant()
        .active_symbol_columns()
        .columns()
        .iter()
        .map(|s| s.column.index())
        .chain(
            program
                .static_extractions()
                .iter()
                .filter(|g| g.kind == StaticPredicateKind::BooleanAnd)
                .map(|g| g.column.index()),
        )
        .filter(|i| !protected.contains(i))
    {
        let Some(projected) = flat.get(out) else {
            return false;
        };
        if schema.field(out).data_type() != &DataType::Boolean
            || !is_infallible_physical_expr(&projected.expr, &base_schema)
        {
            return false;
        }
        if !projected.expr.is::<Column>() {
            computed.insert(out);
        }
    }
    if computed.is_empty() {
        return false;
    }
    let kept: HashSet<usize> = flat
        .iter()
        .enumerate()
        .filter(|(i, _)| !computed.contains(i))
        .flat_map(|(_, p)| collect_columns(&p.expr).into_iter().map(|c| c.index()))
        .collect();
    let retired_indices: HashSet<usize> = computed
        .iter()
        .flat_map(|&out| {
            collect_columns(&flat[out].expr)
                .into_iter()
                .map(|c| c.index())
        })
        .filter(|col| !kept.contains(col))
        .collect();
    let Some(retired_types): Option<Vec<_>> = retired_indices
        .into_iter()
        .map(|col| base_schema.fields().get(col).map(|f| f.data_type()))
        .collect()
    else {
        return false;
    };
    boolean_transport_narrows(&retired_types, computed.len())
}

pub(super) fn protected_columns(
    program: &ExecutableMatchProgram,
    mr: &MatchRecognize,
    primary: &MatchRecognizeOutputSpec,
    partition: &[Arc<dyn PhysicalExpr>],
    order: &[PhysicalSortExpr],
) -> HashSet<usize> {
    let output = program.output_plan();
    let mut protected: HashSet<_> = partition
        .iter()
        .chain(order.iter().map(|s| &s.expr))
        .flat_map(|e| collect_columns(e).into_iter().map(|c| c.index()))
        .chain(
            std::iter::once(primary)
                .chain(mr.program().output().selected_match_summary_input_spec())
                .flat_map(|s| s.passthrough_input_indices().iter().copied()),
        )
        .collect();
    protected.extend(program.history_input_ordinals());
    if let ExecutableOutputFinalizer::DirectCounts { summaries } = output.finalizer() {
        protected.extend(summaries.iter().filter_map(|s| s.input_column()));
    }
    protected
}

struct ProjectionView<'a> {
    schema: SchemaRef,
    exprs: &'a [ProjectionExpr],
    source_schema: SchemaRef,
}

impl<'a> ProjectionView<'a> {
    fn from_exec(projection: &'a ProjectionExec) -> Self {
        Self {
            schema: projection.schema(),
            exprs: projection.expr(),
            source_schema: projection.input().schema(),
        }
    }
}

fn bind_projection(
    projection: ProjectionView<'_>,
    program: &ExecutableMatchProgram,
    logical_symbols: &[crate::planning::logical::LogicalSymbol],
    protected: &HashSet<usize>,
    source: &Arc<dyn ExecutionPlan>,
    shifts: &ShiftMap,
) -> Result<Option<BoundInput>> {
    let schema = &projection.schema;
    let source_schema = &projection.source_schema;
    let width = source.schema().fields().len();
    let base = program.base_variant();
    let execution = base.symbol_execution_plan();
    let required = program.compiled_automaton().required_symbols_mask();
    let bit = |id: SymbolId| 1u64.checked_shl(id.index() as u32).unwrap_or(0);
    let needed = |id: SymbolId| {
        required & 1u64.checked_shl((id.index() - 1) as u32).unwrap_or(0) != 0
    };
    #[derive(Default)]
    struct Target {
        target: ClassifiedPredicate,
        necessary: bool,
        has_and_guard: bool,
    }
    let mut targets = BTreeMap::<usize, Target>::new();
    for s in base.active_symbol_columns().columns() {
        let entry = targets.entry(s.column.index()).or_default();
        entry.target.symbols |= bit(s.id);
        entry.necessary |= needed(s.id);
    }
    let mut complete = program.compiled_automaton().num_symbols() <= 64;
    for guard in program.static_extractions() {
        if guard.kind != StaticPredicateKind::BooleanAnd {
            complete = false;
            continue;
        }
        let entry = targets.entry(guard.column.index()).or_default();
        entry.target.and_guards |= bit(guard.symbol_id);
        entry.has_and_guard = true;
        entry.necessary |= needed(guard.symbol_id);
    }
    let count = targets.len();
    let target_slots: HashSet<usize> = targets.keys().copied().collect();
    let mut raw = projection.exprs.to_vec();
    let mut predicates = Vec::new();
    let mut rules = Vec::new();
    let mut required_bits = 0;
    for (
        out,
        Target {
            mut target,
            necessary,
            has_and_guard,
        },
    ) in targets
    {
        if protected.contains(&out) || rules.len() >= 64 {
            continue;
        }
        let Some(projected) = projection.exprs.get(out) else {
            return Ok(None);
        };
        let expr = membership(&projected.expr);
        let mut candidate_raw = raw.clone();
        let Some(rule) = bind_rule_excluding(
            expr,
            shifts,
            width,
            &mut candidate_raw,
            source_schema,
            &target_slots,
        ) else {
            continue;
        };
        target.passthrough = matches!(&rule, StaticRule::Literal(column, Operator::Eq, ScalarValue::Boolean(Some(true))) if *column == out);
        let bit = 1 << rules.len();
        let is_true = !Arc::ptr_eq(expr, &projected.expr);
        // Pure static symbols use SQL IS TRUE membership, so NULL and FALSE are
        // equivalent even when an optimizer pass widens schema nullability.
        // An unreduced leading AND guard must distinguish UNKNOWN from FALSE,
        // including NULL from a shifted row outside its partition. Only a bare
        // column or strict binary comparison inherits the operand's validity;
        // e.g. `x IN (1, NULL)` collapses to `Literal(x, Eq, 1)` for truth yet
        // evaluates to UNKNOWN on non-matching non-NULL `x`.
        let mut null_rule = None;
        target.validity = if !has_and_guard || is_true || !schema.field(out).is_nullable()
        {
            PredicateValidity::NonNull
        } else if let StaticRule::Literal(column, _, lit) = &rule
            && !matches!(lit.data_type(), DataType::Dictionary(..))
            && (expr.is::<Column>()
                || comparison_expr(expr).is_some_and(|(operand, _, _)| {
                    operand.is::<Column>()
                        || candidate_raw
                            .get(*column)
                            .is_some_and(|slot| slot.expr.eq(operand))
                })
                || candidate_raw
                    .get(*column)
                    .is_some_and(|slot| slot.expr.eq(expr)))
        {
            PredicateValidity::Column(*column)
        } else if rules.len() < 63 {
            let is_null: Arc<dyn PhysicalExpr> = Arc::new(IsNullExpr::new(expr.clone()));
            let Some(nulls) = bind_rule_excluding(
                &is_null,
                shifts,
                width,
                &mut candidate_raw,
                source_schema,
                &target_slots,
            ) else {
                continue;
            };
            null_rule = Some(nulls);
            PredicateValidity::NullBit(bit << 1)
        } else {
            continue;
        };
        raw = candidate_raw;
        target.bit = bit;
        target.output = out;
        if necessary {
            required_bits |= bit;
        }
        predicates.push(target);
        rules.push(rule);
        rules.extend(null_rule);
        let placeholder =
            ScalarValue::Boolean((!schema.field(out).is_nullable()).then_some(false));
        // A bare unshifted Boolean column can itself be the bound source
        // (including for another rule). Keep that physical input available at
        // admission; shifted placeholders (`shifts` keys) are never read directly.
        if !projected
            .expr
            .downcast_ref::<Column>()
            .is_some_and(|c| is_current_column(c.index(), width, shifts))
        {
            raw[out].expr = Arc::new(Literal::new(placeholder));
        }
    }
    let mut demanded = Vec::new();
    let mut demanded_count = 0;
    for logical in logical_symbols {
        if !logical.demanded_expr().is_some_and(|e| !e.is_volatile()) {
            continue;
        }
        if logical.predicate().static_expr().is_none() {
            continue;
        }
        demanded_count += 1;
        let Some((id, _)) = program
            .compiled_automaton()
            .symbols_iter()
            .find(|(_, name)| name.eq_ignore_ascii_case(logical.name()))
        else {
            continue;
        };
        let Some(user) = base.symbol_programs()[id.index()].user() else {
            continue;
        };
        if !user.accumulation_program().ops().is_empty()
            || !user.navigation_program().ops().is_empty()
        {
            continue;
        }
        let Some(source_expr) = user.evaluator().source_expr() else {
            continue;
        };
        use datafusion::common::tree_node::{Transformed, TreeNode};
        let rebound = source_expr
            .clone()
            .transform_up(|node| {
                if let Some(column) = node.downcast_ref::<Column>() {
                    let Some(projected) = projection.exprs.get(column.index()) else {
                        return datafusion::common::internal_err!(
                            "demanded input missing"
                        );
                    };
                    Ok(Transformed::yes(projected.expr.clone()))
                } else {
                    Ok(Transformed::no(node))
                }
            })?
            .data;
        let Some(rule) = super::navigation::expression_rule(
            &rebound,
            shifts,
            width,
            &mut raw,
            source_schema,
            true,
        ) else {
            continue;
        };
        let Some(classifier) = StaticClassification::for_predicates(vec![rule]) else {
            continue;
        };
        let output = raw.len();
        raw.push(ProjectionExpr::new(
            Arc::new(Literal::new(ScalarValue::Boolean(None))),
            format!("__mr_demanded_{}", id.index()),
        ));
        demanded.push(DemandedPredicate {
            classifier: Arc::new(classifier),
            symbol: id,
            output,
        });
    }
    let vm = program.vm_program();
    let b = vm.row_bindings();
    // Skipping `offsets.columns` on clean demanded batches is sound only when
    // no non-demanded runtime consumer reads any emitted offset slot.
    let mut offsets_only_demanded = !demanded.is_empty()
        && demanded_count == demanded.len()
        && program.aggregate_programs().is_empty()
        && program.static_extractions().is_empty()
        && !program.has_deferred_evaluator_factory()
        && vm.bound_state_cells().is_empty()
        && b.row_inputs.is_empty()
        && b.static_scalar_columns.iter().all(Option::is_none)
        && b.nav_columns.is_empty()
        && b.nav_d128_columns.is_empty()
        && logical_symbols.iter().all(|s| {
            s.predicate().static_expr().is_some()
                && s.demanded_expr().is_none_or(|e| !e.is_volatile())
        })
        && program.user_symbol_programs().all(|user| {
            matches!(user.evaluator(), ExecutableSymbolEvaluator::Static)
                || (matches!(user.evaluator(), ExecutableSymbolEvaluator::Incremental(_))
                    && demanded.iter().any(|p| p.symbol == user.id()))
        });
    let mut offsets = OffsetColumns::default();
    let mut unused_window_columns = HashSet::new();
    if !shifts.is_empty() {
        let used = used_runtime_columns(program, protected, &predicates);
        for out in 0..projection.exprs.len() {
            if !collect_columns(&raw[out].expr)
                .iter()
                .any(|c| shifts.contains_key(&c.index()))
            {
                continue;
            }
            let Some(column) = raw[out].expr.downcast_ref::<Column>() else {
                return Ok(None);
            };
            let (src, shift, default) = &shifts[&column.index()];
            let ty = source.schema().field(src.index()).data_type().clone();
            // Physical navigation may clear the parent validity bitmap at a
            // partition edge. Union and run-end arrays encode NULL in children
            // and retain their upstream SQL window evaluator.
            if protected.contains(&out)
                || matches!(ty, DataType::Union(..) | DataType::RunEndEncoded(..))
            {
                return Ok(None);
            }
            let Ok(placeholder) = ScalarValue::try_from(&ty) else {
                return Ok(None);
            };
            if !used.contains(&out) {
                raw[out].expr = Arc::new(Literal::new(placeholder));
                unused_window_columns.insert(out);
                continue;
            }
            let Some(input) = raw_column(&mut raw, src) else {
                return Ok(None);
            };
            let Ok(distance) = usize::try_from(shift.unsigned_abs()) else {
                return Ok(None);
            };
            if *shift < 0 {
                offsets.previous = offsets.previous.max(distance);
            } else {
                offsets.following = offsets.following.max(distance);
            }
            if target_slots.contains(&out)
                || b.static_predicate_columns.iter().any(|c| c.index() == out)
                || [
                    b.match_number_column,
                    b.match_sequence_column,
                    b.excluded_column,
                ]
                .into_iter()
                .flatten()
                .any(|c| c.index() == out)
            {
                offsets_only_demanded = false;
            }
            offsets.columns.push((
                out,
                Neighbor {
                    column: input,
                    shift: *shift,
                    default: default.clone(),
                },
            ));
            raw[out].expr = Arc::new(Literal::new(placeholder));
        }
    }
    let emit_lane_column = complete
        && count == predicates.len()
        && base.lane_outcome().rejection().is_none()
        && !raw.iter().any(|col| col.alias == "__mr_packed_eligible");
    // Lane admission alone does not make passthrough classification useful:
    // incomplete coverage cannot produce packed eligibility. Let the caller
    // retry against the already projected Boolean columns instead.
    if shifts.is_empty()
        && demanded.is_empty()
        && !emit_lane_column
        && predicates.iter().all(|p| p.passthrough)
    {
        return Ok(None);
    }
    let mut classification = None;
    if !rules.is_empty() || !demanded.is_empty() {
        let Some(classifier) =
            StaticClassification::for_predicates(if rules.is_empty() {
                vec![StaticRule::Constant(false)]
            } else {
                rules.clone()
            })
        else {
            return Ok(None);
        };
        if let Some(nav) = &classifier.navigation {
            offsets.previous = offsets.previous.max(nav.previous);
            offsets.following = offsets.following.max(nav.following);
        }
        for p in &demanded {
            if let Some(nav) = &p.classifier.navigation {
                offsets.previous = offsets.previous.max(nav.previous);
                offsets.following = offsets.following.max(nav.following);
            }
        }
        let lane_column = emit_lane_column.then(|| {
            let index = raw.len();
            raw.push(ProjectionExpr::new(
                Arc::new(Literal::new(ScalarValue::UInt64(None))),
                "__mr_packed_eligible",
            ));
            index
        });
        classification = Some(MatchAwareClassification {
            demanded,
            offsets_only_demanded,
            classifier: Arc::new(classifier),
            predicates,
            required: required_bits,
            eager: execution.eager_bitmap,
            lane_column,
        });
    }
    if classification.is_none() && shifts.is_empty() {
        return Ok(None);
    }
    let Ok(input) = ProjectionExec::try_new(raw, source.clone()) else {
        return Ok(None);
    };
    if input.schema().fields()[..schema.fields().len()] != schema.fields()[..] {
        return Ok(None);
    }
    Ok(Some(BoundInput {
        input: Arc::new(input),
        classification,
        offsets: (!shifts.is_empty()).then_some(offsets),
        rules,
        unused_window_columns,
    }))
}

/// Conservative set of projection output columns still read at runtime after
/// absorbing `predicates`. Shifted window columns absent from this set were
/// consumed only by absorbed static rules and do not need offset arrays.
fn used_runtime_columns(
    program: &ExecutableMatchProgram,
    protected: &HashSet<usize>,
    predicates: &[ClassifiedPredicate],
) -> HashSet<usize> {
    let absorbed: HashSet<usize> = predicates.iter().map(|p| p.output).collect();
    let mut used = protected.clone();
    for expr in program.physical_expr_roots() {
        used.extend(collect_columns(&expr).into_iter().map(|c| c.index()));
    }
    for s in program.base_variant().active_symbol_columns().columns() {
        if !absorbed.contains(&s.column.index()) {
            used.insert(s.column.index());
        }
    }
    for guard in program.static_extractions() {
        if !absorbed.contains(&guard.column.index()) {
            used.insert(guard.column.index());
        }
    }
    let vm = program.vm_program();
    let b = vm.row_bindings();
    vm.visit_bound_input_columns(|column| {
        used.insert(column);
    });
    used.extend(
        b.static_predicate_columns
            .iter()
            .map(|c| c.index())
            .filter(|i| !absorbed.contains(i)),
    );
    used.extend(b.match_number_column.map(|c| c.index()));
    used.extend(b.match_sequence_column.map(|c| c.index()));
    used.extend(b.excluded_column.map(|c| c.index()));
    used
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{NormalizedPattern, Pattern, Symbol, symbol_col_name};
    use crate::execution::matching::build_test_executable;
    use crate::nfa::CompiledAutomaton;
    use datafusion::arrow::datatypes::{Field, Schema, TimeUnit};
    use datafusion::physical_plan::empty::EmptyExec;

    #[test]
    fn passthrough_with_or_extraction_does_not_add_identity_projection() -> Result<()> {
        use crate::core::{RepetitionQuantifier, SymbolEvalMode, vm::RegisterLayout};
        use crate::execution::matching::program::contracts::{
            ResolvedStaticExtraction, SymbolProgramTable,
        };
        use crate::execution::matching::{
            ResolvedBoolColumn, predicate_test_helper, test_user_symbol_program,
        };

        // Model the final identity-packing attempt for A B+ after B's LIKE
        // expression has already been projected. A's BooleanOr extraction
        // makes coverage incomplete even though Lane is admitted.
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("__mr_static_predicate_or_0", DataType::Boolean, false),
            Field::new(symbol_col_name("B"), DataType::Boolean, false),
        ]));
        let source: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema));
        let identity = ProjectionExec::try_new(
            identity_projection_exprs(&source.schema()),
            Arc::clone(&source),
        )?;
        let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("B".into()))),
                RepetitionQuantifier::OneOrMore,
            ),
        ]));
        let automaton = Arc::new(CompiledAutomaton::compile(
            &pattern,
            &["A".into(), "B".into()],
        )?);
        let a_id = automaton
            .symbols_iter()
            .find(|(_, name)| *name == "A")
            .unwrap()
            .0;
        let symbols = SymbolProgramTable::try_new(
            automaton
                .symbols_iter()
                .map(|(id, _)| {
                    if id == a_id {
                        test_user_symbol_program(
                            id,
                            SymbolEvalMode::Incremental,
                            Some(Arc::new(Literal::new(ScalarValue::Boolean(Some(
                                true,
                            ))))),
                            None,
                            vec![],
                            Some(predicate_test_helper::compile(
                                datafusion::logical_expr::lit(true),
                                &[],
                                vec![],
                            )),
                        )
                    } else {
                        test_user_symbol_program(
                            id,
                            SymbolEvalMode::Static,
                            None,
                            None,
                            vec![],
                            None,
                        )
                    }
                })
                .collect(),
            RegisterLayout::empty_compact(0),
        )?;
        let program =
            build_test_executable(identity.schema(), pattern, automaton, |input| {
                input.symbols.symbol_programs = symbols;
                input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                    symbol_id: a_id,
                    column: ResolvedBoolColumn::new_validated(1),
                    kind: StaticPredicateKind::BooleanOr,
                    expr_display: "x = 1".into(),
                }];
            })?;
        assert!(program.base_variant().lane_scan_program().is_some());
        assert!(
            bind_projection(
                ProjectionView::from_exec(&identity),
                &program,
                &[],
                &HashSet::new(),
                &source,
                &ShiftMap::new(),
            )?
            .is_none(),
            "incomplete passthrough classification must not wrap the input"
        );
        Ok(())
    }

    #[test]
    fn passthrough_raw_input_retries_post_order_lane_packing() -> Result<()> {
        use crate::core::{AfterMatchSkip, RowsPerMatch, vm::RegisterLayout};
        use crate::execution::matching::test_symbol_programs_with_vm_for_automaton;
        use crate::planning::SymbolRelationships;
        use crate::planning::logical::{
            LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
        };
        use datafusion::logical_expr::{LogicalPlanBuilder, col, lit};
        use datafusion::physical_expr::expressions::{CastExpr, LikeExpr};

        let source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::new(Schema::new(vec![
                Field::new("flag", DataType::Boolean, false),
                Field::new("x", DataType::Int64, false),
            ]))));
        // A's non-null Boolean is already in its output slot. B's LIKE cannot
        // bind against raw input, but its projected Boolean can be packed.
        let input: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(
                    Arc::new(Column::new("flag", 0)),
                    symbol_col_name("A"),
                ),
                ProjectionExpr::new(Arc::new(Column::new("x", 1)), "x"),
                ProjectionExpr::new(
                    Arc::new(LikeExpr::new(
                        false,
                        false,
                        Arc::new(CastExpr::new(
                            Arc::new(Column::new("x", 1)),
                            DataType::Utf8,
                            None,
                        )),
                        Arc::new(Literal::new(ScalarValue::Utf8(Some("1%".into())))),
                    )),
                    symbol_col_name("B"),
                ),
            ],
            source,
        )?);
        let pattern = Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::Named("B".into())),
        ]);
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let automaton = Arc::new(CompiledAutomaton::compile(
            &normalized,
            &["A".into(), "B".into()],
        )?);
        let symbols = test_symbol_programs_with_vm_for_automaton(
            &automaton,
            &[],
            &[],
            vec![vec![]; automaton.num_symbols().saturating_sub(1)],
            RegisterLayout::empty_compact(0),
        );
        let program =
            build_test_executable(input.schema(), normalized, automaton, |input| {
                input.symbols.symbol_programs = symbols;
            })?;
        assert!(program.base_variant().lane_scan_program().is_some());
        let logical_input =
            LogicalPlanBuilder::values(vec![vec![lit(true), lit(1_i64), lit(true)]])?
                .project(vec![
                    col("column1").alias(symbol_col_name("A")),
                    col("column2").alias("x"),
                    col("column3").alias(symbol_col_name("B")),
                ])?
                .build()?;
        let mr = MatchRecognize::try_new(
            logical_input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern,
                symbols: vec![
                    LogicalSymbolInput::static_("A", lit(true)),
                    LogicalSymbolInput::static_("B", lit(true)),
                ],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::OneRow,
                    MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;
        let bound = bind_post_order_input(&input, &program, &mr, &[], &[], false, false)?
            .expect("post-order Boolean columns must remain available for Lane packing");
        let projection = bound.input.downcast_ref::<ProjectionExec>().unwrap();
        assert!(Arc::ptr_eq(projection.input(), &input));
        let classification = bound.classification.expect("packed classification");
        let lane_column = classification
            .lane_column
            .expect("complete Lane eligibility");
        assert_eq!(
            bound.input.schema().field(lane_column).name(),
            "__mr_packed_eligible"
        );
        assert_eq!(classification.predicates.len(), 2);
        assert!(classification.predicates.iter().all(|p| p.passthrough));
        Ok(())
    }

    #[test]
    fn bind_projection_falls_back_when_placeholder_or_projection_fails() -> Result<()> {
        // DataType::Time32(Microsecond) is a valid Arrow type without a ScalarValue
        // NULL conversion; bind_projection must return Ok(None) instead of erroring.
        let unsupported_ty = DataType::Time32(TimeUnit::Microsecond);
        assert!(ScalarValue::try_from(&unsupported_ty).is_err());

        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let automaton = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let shifts = ShiftMap::from([(3, (Column::new("val", 1), -1, None))]);
        let protected = HashSet::from([0, 1]);
        let bind_shifted =
            |val_ty: DataType, extra_cols: &[&str]| -> Result<Option<BoundInput>> {
                let mut fields = vec![
                    Field::new("ord", DataType::Int64, false),
                    Field::new("val", val_ty.clone(), true),
                    Field::new(symbol_col_name("A"), DataType::Boolean, false),
                ];
                let source: Arc<dyn ExecutionPlan> =
                    Arc::new(EmptyExec::new(Arc::new(Schema::new(fields.clone()))));
                fields.extend(
                    extra_cols
                        .iter()
                        .map(|&name| Field::new(name, val_ty.clone(), true)),
                );
                let window_schema = Arc::new(Schema::new(fields));
                let window_plan: Arc<dyn ExecutionPlan> =
                    Arc::new(EmptyExec::new(Arc::clone(&window_schema)));
                let projection = ProjectionExec::try_new(
                    identity_projection_exprs(&window_schema),
                    window_plan,
                )?;
                let program = build_test_executable(
                    window_schema,
                    pattern.clone(),
                    Arc::clone(&automaton),
                    |_| {},
                )?;
                bind_projection(
                    ProjectionView::from_exec(&projection),
                    &program,
                    &[],
                    &protected,
                    &source,
                    &shifts,
                )
            };

        assert!(bind_shifted(unsupported_ty, &["prev_val"])?.is_none());
        // Also verify ProjectionExec::try_new failure falls back to Ok(None) when an
        // unshifted projection column references an index outside `source.schema()`.
        assert!(bind_shifted(DataType::Int64, &["prev_val", "other_win"])?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn direct_window_input_absorbs_prev_window_without_projection() -> Result<()> {
        use crate::core::{
            AfterMatchSkip, EmptyMatchesMode, NavigationOffsets, RowsPerMatch,
        };
        use crate::planning::SymbolRelationships;
        use crate::planning::logical::{
            LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
        };
        use datafusion::datasource::MemTable;
        use datafusion::functions_window::lead_lag::lag_udwf;
        use datafusion::logical_expr::{
            LogicalPlanBuilder, WindowFrame, WindowFrameBound, WindowFrameUnits, col,
            expr::{WindowFunction, WindowFunctionDefinition, WindowFunctionParams},
            lit,
        };
        use datafusion::prelude::SessionContext;

        let ctx = SessionContext::new();
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("ord", DataType::Int64, false),
            Field::new("val", DataType::Int64, false),
            Field::new(symbol_col_name("A"), DataType::Boolean, false),
        ]));
        ctx.register_table(
            "t",
            Arc::new(MemTable::try_new(Arc::clone(&source_schema), vec![vec![]])?),
        )?;
        let base = ctx.table("t").await?.into_unoptimized_plan();
        let prev_val =
            datafusion::logical_expr::Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::WindowUDF(lag_udwf()),
                params: WindowFunctionParams {
                    args: vec![col("val")],
                    partition_by: vec![col("p")],
                    order_by: vec![col("ord").sort(true, false)],
                    window_frame: WindowFrame::new_bounds(
                        WindowFrameUnits::Rows,
                        WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
                        WindowFrameBound::CurrentRow,
                    ),
                    filter: None,
                    distinct: false,
                    null_treatment: None,
                },
            }))
            .alias("__mr_expr_0");
        let windowed = LogicalPlanBuilder::from(base)
            .window(vec![prev_val])?
            .build()?;
        let mr = MatchRecognize::try_new(
            windowed.clone(),
            LogicalMatchProgramInput {
                partition_by: vec![col("p")],
                order_by: vec![col("ord").sort(true, false)],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".into())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                    MatchRecognizeOutputSpec::with_validated_navigation_offsets(
                        vec![0, 1, 2],
                        vec![],
                        vec![],
                        NavigationOffsets::ZERO,
                    ),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;
        let physical_window = ctx.state().create_physical_plan(&windowed).await?;
        assert!(
            physical_window.is::<BoundedWindowAggExec>()
                || physical_window.is::<WindowAggExec>(),
            "expected direct window plan, got {}",
            physical_window.name()
        );
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let automaton = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let program =
            build_test_executable(physical_window.schema(), pattern, automaton, |_| {})?;
        let partition: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("p", 0))];
        let order = vec![PhysicalSortExpr::new(
            Arc::new(Column::new("ord", 1)),
            datafusion::arrow::compute::SortOptions {
                descending: false,
                nulls_first: false,
            },
        )];
        assert!(
            bind_post_order_input(
                &physical_window,
                &program,
                &mr,
                &partition,
                &order,
                false,
                false,
            )?
            .is_none(),
            "General keeps prepared Boolean columns unchanged"
        );
        let bound = bind_post_order_input(
            &physical_window,
            &program,
            &mr,
            &partition,
            &order,
            true,
            false,
        )?
        .expect("direct BoundedWindowAggExec input must be absorbed");
        assert!(
            !bound.input.is::<BoundedWindowAggExec>()
                && !bound.input.is::<WindowAggExec>(),
            "absorbed plan should bypass window exec, got {}",
            bound.input.name()
        );
        let offsets = bound
            .offsets
            .expect("absorbed PREV(val, 1) must populate OffsetColumns");
        assert!(offsets.columns.is_empty());
        assert!(
            bound.unused_window_columns.contains(&4),
            "unused shifted window column must be elided without window exec"
        );
        Ok(())
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum GuardMode {
        AndGuard,
        NullableAndGuard,
        StaticSymbol,
    }

    enum ExpectedRules {
        ColumnFormula(usize),
        Eq(usize, i64),
        EqThenFalse(usize, i64),
        EqThenIsNull(usize, i64, usize),
    }

    impl ExpectedRules {
        fn matches(self, rules: &[StaticRule]) -> bool {
            let eq = |r: &StaticRule, col, val| {
                matches!(
                    r,
                    StaticRule::Literal(c, Operator::Eq, ScalarValue::Int64(Some(v)))
                        if *c == col && *v == val
                )
            };
            match self {
                Self::ColumnFormula(col) => {
                    matches!(rules, [StaticRule::ColumnFormula(c, _)] if *c == col)
                }
                Self::Eq(col, val) => matches!(rules, [r] if eq(r, col, val)),
                Self::EqThenFalse(col, val) => {
                    matches!(rules, [r, StaticRule::Constant(false)] if eq(r, col, val))
                }
                Self::EqThenIsNull(col, val, null_col) => matches!(
                    rules,
                    [r, StaticRule::IsNull(n, true)]
                        if eq(r, col, val) && n.column == null_col && n.shift == 0
                ),
            }
        }
    }

    fn xy_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, true),
        ]))
    }

    fn i64_lit(value: Option<i64>) -> Arc<dyn PhysicalExpr> {
        Arc::new(Literal::new(ScalarValue::Int64(value)))
    }

    fn eq_i64(lhs: Arc<dyn PhysicalExpr>, rhs: i64) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(lhs, Operator::Eq, i64_lit(Some(rhs))))
    }

    fn in_list_x(values: &[Option<i64>]) -> Result<Arc<dyn PhysicalExpr>> {
        use datafusion::physical_expr::expressions::InListExpr;
        let schema = xy_schema();
        Ok(Arc::new(InListExpr::try_new(
            Arc::new(Column::new("x", 0)),
            values.iter().copied().map(i64_lit).collect(),
            false,
            &schema,
        )?))
    }

    fn coalesce_y_eq(fallback: Option<i64>, rhs: i64) -> Result<Arc<dyn PhysicalExpr>> {
        use datafusion::physical_expr::expressions::{CaseExpr, IsNotNullExpr};
        let y: Arc<dyn PhysicalExpr> = Arc::new(Column::new("y", 1));
        let case = Arc::new(CaseExpr::try_new(
            None,
            vec![(Arc::new(IsNotNullExpr::new(Arc::clone(&y))), y)],
            Some(i64_lit(fallback)),
        )?);
        Ok(eq_i64(case, rhs))
    }

    fn bind_and_guard(
        symbols: &[String],
        target: &str,
        expr: Arc<dyn PhysicalExpr>,
        mode: GuardMode,
    ) -> Result<(SymbolId, Option<BoundInput>)> {
        use crate::execution::matching::{
            ResolvedBoolColumn, program::contracts::ResolvedStaticExtraction,
            test_symbol_programs_for_automaton,
        };

        let source_schema = xy_schema();
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&source_schema)));
        let pattern =
            NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named(target.into())));
        let automaton = Arc::new(CompiledAutomaton::compile(&pattern, symbols)?);
        let (target_id, _) = automaton
            .symbols_iter()
            .find(|(_, name)| *name == target)
            .unwrap();
        let alias = match mode {
            GuardMode::StaticSymbol => symbol_col_name(target),
            GuardMode::AndGuard | GuardMode::NullableAndGuard => {
                "__mr_static_predicate_and_0".to_string()
            }
        };
        let mut exprs = identity_projection_exprs(&source_schema);
        exprs.push(ProjectionExpr::new(expr, alias.as_str()));
        let schema = if mode == GuardMode::NullableAndGuard {
            let mut fields = source_schema.fields().to_vec();
            fields.push(Arc::new(Field::new(alias, DataType::Boolean, true)));
            Arc::new(Schema::new(fields))
        } else {
            ProjectionExec::try_new(exprs.clone(), Arc::clone(&source))?.schema()
        };
        let program = build_test_executable(
            Arc::clone(&schema),
            pattern,
            Arc::clone(&automaton),
            |input| {
                if mode != GuardMode::StaticSymbol {
                    let lit_true: Arc<dyn PhysicalExpr> =
                        Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
                    let locals: Vec<_> = automaton
                        .symbols_iter()
                        .map(|(id, _)| (id, Arc::clone(&lit_true)))
                        .collect();
                    input.symbols.symbol_programs =
                        test_symbol_programs_for_automaton(&automaton, &locals, 0);
                    input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                        symbol_id: target_id,
                        column: ResolvedBoolColumn::new_validated(2),
                        kind: StaticPredicateKind::BooleanAnd,
                        expr_display: "guard".into(),
                    }];
                }
            },
        )?;
        let protected = HashSet::from([0, 1]);
        let bound = bind_projection(
            ProjectionView {
                schema,
                exprs: &exprs,
                source_schema,
            },
            &program,
            &[],
            &protected,
            &source,
            &ShiftMap::new(),
        )?;
        Ok((target_id, bound))
    }

    fn assert_guard(
        expr: Arc<dyn PhysicalExpr>,
        mode: GuardMode,
        expected: Option<(PredicateValidity, ExpectedRules)>,
        msg: &str,
    ) -> Result<()> {
        let (_, bound) = bind_and_guard(&["A".into()], "A", expr, mode)?;
        match expected {
            None => assert!(bound.is_none(), "{msg}"),
            Some((validity, rules)) => {
                let bound = bound.expect(msg);
                assert!(rules.matches(&bound.rules), "{msg}");
                assert_eq!(
                    bound.classification.expect("classification").predicates[0].validity,
                    validity,
                    "{msg}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn in_list_with_null_guard_does_not_inherit_column_validity() -> Result<()> {
        let in_list_with_null = in_list_x(&[Some(1), None])?;
        let is_true: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&in_list_with_null),
            Operator::IsNotDistinctFrom,
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ));
        for (expr, mode, expected, msg) in [
            // Unreduced nullable `x IN (1, NULL)` must NOT inherit `Column(x)` validity.
            (
                in_list_with_null,
                GuardMode::AndGuard,
                None,
                "nullable `x IN (1, NULL)` BooleanAnd guard must not collapse to Column validity",
            ),
            // Non-nullable `x IN (1, 2)` stays bound as NonNull ColumnFormula.
            (
                in_list_x(&[Some(1), Some(2)])?,
                GuardMode::AndGuard,
                Some((PredicateValidity::NonNull, ExpectedRules::ColumnFormula(0))),
                "non-nullable `x IN (1, 2)` guard should still bind",
            ),
            // Strict binary comparison `y = 1` still inherits `Column(y)` validity.
            (
                eq_i64(Arc::new(Column::new("y", 1)), 1),
                GuardMode::AndGuard,
                Some((PredicateValidity::Column(1), ExpectedRules::Eq(1, 1))),
                "strict comparison guard should still bind",
            ),
            // Reduced static symbol `(x IN (1, NULL)) IS TRUE` still binds as NonNull Literal.
            (
                is_true,
                GuardMode::StaticSymbol,
                Some((PredicateValidity::NonNull, ExpectedRules::Eq(0, 1))),
                "IS TRUE static symbol should still bind",
            ),
        ] {
            assert_guard(expr, mode, expected, msg)?;
        }
        Ok(())
    }

    #[test]
    fn coalesce_and_guard_preserves_exact_null_validity() -> Result<()> {
        let non_null_cmp = coalesce_y_eq(Some(0), 10)?;
        for (expr, mode, validity, rules, msg) in [
            // 1. Non-null fallback with DataFusion's inferred non-nullable schema.
            (
                Arc::clone(&non_null_cmp),
                GuardMode::AndGuard,
                PredicateValidity::NonNull,
                ExpectedRules::Eq(1, 10),
                "non-null COALESCE comparison guard should bind",
            ),
            // 2. Conservative nullable schema must NOT inherit `Column(y)` validity;
            //    it must emit a `Constant(false)` null bit so `y = NULL` stays FALSE.
            (
                non_null_cmp,
                GuardMode::NullableAndGuard,
                PredicateValidity::NullBit(2),
                ExpectedRules::EqThenFalse(1, 10),
                "nullable-schema COALESCE comparison guard should bind",
            ),
            // 3. NULL fallback (`else_expr: None` after CaseExpr normalization) keeps
            //    `IsNull(y, true)` so `y = NULL` stays UNKNOWN.
            (
                coalesce_y_eq(None, 10)?,
                GuardMode::AndGuard,
                PredicateValidity::NullBit(2),
                ExpectedRules::EqThenIsNull(1, 10, 1),
                "NULL-default COALESCE comparison guard should bind",
            ),
        ] {
            assert_guard(expr, mode, Some((validity, rules)), msg)?;
        }
        Ok(())
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn nullable_in_list_guard_and_fallible_all_null_in_list_preserve_errors()
    -> Result<()> {
        use datafusion::arrow::array::{ArrayRef, Int64Array};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::SessionStateBuilder;
        use datafusion::prelude::SessionContext;

        async fn eval_mr(
            ctx: &SessionContext,
            prefix: &str,
            source: &str,
            define: &str,
        ) -> Result<usize> {
            let sql = format!(
                "{prefix}SELECT seq FROM {source} MATCH_RECOGNIZE (\
                 ORDER BY seq ALL ROWS PER MATCH PATTERN (A) DEFINE A AS {define})"
            );
            let batches = ctx.sql(&sql).await?.collect().await?;
            Ok(batches.iter().map(RecordBatch::num_rows).sum())
        }

        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, false),
        ]));
        for (name, rows) in [
            ("t_err", [1, 2, 0]),
            ("t_ok", [1, 1, 1]),
            ("t_short", [1, 3, 0]),
        ] {
            let cols = rows
                .into_iter()
                .map(|v: i64| Arc::new(Int64Array::from(vec![v])) as ArrayRef)
                .collect();
            ctx.register_batch(name, RecordBatch::try_new(Arc::clone(&schema), cols)?)?;
        }

        let nullable_guard = "x IN (1, NULL) AND (1 / y > 0 OR COUNT(A.x) > 0)";
        for (prefix, source, define, expected) in [
            // `x = 2` makes `x IN (1, NULL)` evaluate to UNKNOWN; SQL 3VL must reach `1 / 0`.
            (
                "",
                "t_err",
                nullable_guard,
                Err("UNKNOWN AND (1 / 0 > 0 OR ...) must raise divide by zero"),
            ),
            ("", "t_ok", nullable_guard, Ok(1)),
            // Non-nullable `x IN (1, 2)` is FALSE for `x = 3` and still short-circuits `1 / 0`.
            (
                "",
                "t_short",
                "x IN (1, 2) AND (1 / y > 0 OR COUNT(A.x) > 0)",
                Ok(0),
            ),
            // Flattened fallible LHS (`1 / y`) in an all-NULL IN list (> 3 items so
            // DataFusion keeps `InListExpr` instead of rewriting a 1-item list to `= NULL`)
            // must not be elided.
            (
                "WITH s AS (SELECT seq, 1 / y AS inv FROM t_err) ",
                "s",
                "inv IN (CAST(NULL AS BIGINT), CAST(NULL AS BIGINT), \
                 CAST(NULL AS BIGINT), CAST(NULL AS BIGINT))",
                Err("fallible LHS in all-NULL IN list must raise divide by zero"),
            ),
        ] {
            match expected {
                Ok(rows) => {
                    assert_eq!(eval_mr(&ctx, prefix, source, define).await?, rows)
                }
                Err(msg) => {
                    let err = eval_mr(&ctx, prefix, source, define).await.expect_err(msg);
                    assert!(
                        err.to_string().to_lowercase().contains("divide by zero"),
                        "{err}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn boolean_and_guard_on_high_symbol_id_preserves_nullable_validity() -> Result<()> {
        let syms: Vec<_> = (1..=64).map(|i| format!("S{i}")).collect();
        // Symbol 64 overflows `1u64.checked_shl(64)` -> 0; verify Column, NullBit, and IN-NULL rejection.
        for (guard, expected) in [
            (
                eq_i64(Arc::new(Column::new("y", 1)), 1),
                Some(PredicateValidity::Column(1)),
            ),
            (
                coalesce_y_eq(None, 10)?,
                Some(PredicateValidity::NullBit(2)),
            ),
            (in_list_x(&[Some(1), None])?, None),
        ] {
            let (s64, bound) = bind_and_guard(&syms, "S64", guard, GuardMode::AndGuard)?;
            assert_eq!(s64.index(), 64);
            let got = bound.map(|b| {
                let p = &b.classification.unwrap().predicates[0];
                assert_eq!(p.and_guards, 0);
                p.validity
            });
            assert_eq!(got, expected);
        }
        Ok(())
    }

    #[test]
    fn offsets_only_demanded_rejects_non_demanded_offset_consumers() -> Result<()> {
        use crate::core::{
            AfterMatchSkip, AggregateId, RowsPerMatch, managed_aggregate_col_name,
        };
        use crate::execution::matching::{
            AggregateProgram, ResolvedInputColumn, test_symbol_programs_for_automaton,
        };
        use crate::planning::logical::{
            LogicalMatchOutput, LogicalMatchProgram, LogicalMatchProgramInput,
            LogicalSymbolInput,
        };
        use crate::planning::{
            AccumulatorInputMode, ManagedAggregateBackend, SymbolRelationships,
        };
        use datafusion::functions_aggregate::count::count_udaf;
        use datafusion::logical_expr::lit;
        use datafusion::physical_expr::aggregate::AggregateExprBuilder;

        let base_fields = vec![
            Field::new("x", DataType::Int64, false),
            Field::new("flag", DataType::Boolean, false),
        ];
        let source_schema = Arc::new(Schema::new(base_fields.clone()));
        let window_schema = Arc::new(Schema::new(
            [
                base_fields,
                vec![
                    Field::new("prev_x", DataType::Int64, true),
                    Field::new("prev_flag", DataType::Boolean, true),
                ],
            ]
            .concat(),
        ));
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&source_schema)));
        let shifts = ShiftMap::from([
            (2, (Column::new("x", 0), -1, None)),
            (3, (Column::new("flag", 1), -1, None)),
        ]);
        let protected = HashSet::from([0, 1]);

        // Control (demanded-only), (a) unabsorbed 65th shifted static symbol,
        // and (b) managed aggregate reading a shifted column.
        for (extra_static, with_agg, offset_slot, expected) in [
            (0_i64, false, 2, true),
            (65, false, 67, false),
            (0, true, 2, false),
        ] {
            let mut names = vec!["D".to_string()];
            let mut logical_inputs = vec![LogicalSymbolInput::demanded("D", lit(true))];
            let mut exprs = identity_projection_exprs(&source_schema);
            exprs.push(ProjectionExpr::new(
                Arc::new(Column::new("prev_x", 2)),
                "prev_x",
            ));
            for i in 1..=extra_static {
                let name = format!("S{i}");
                let expr: Arc<dyn PhysicalExpr> = if i == 65 {
                    Arc::new(Column::new("prev_flag", 3))
                } else {
                    eq_i64(Arc::new(Column::new("x", 0)), i)
                };
                exprs.push(ProjectionExpr::new(expr, symbol_col_name(&name)));
                names.push(name.clone());
                logical_inputs.push(LogicalSymbolInput::static_(name, lit(true)));
            }
            let agg_slot = exprs.len();
            if with_agg {
                exprs.push(ProjectionExpr::new(
                    i64_lit(None),
                    managed_aggregate_col_name(0),
                ));
            }
            let out_schema = ProjectionExec::try_new(
                exprs.clone(),
                Arc::new(EmptyExec::new(Arc::clone(&window_schema))),
            )?
            .schema();
            let pattern = Pattern::Alternation(
                names
                    .iter()
                    .map(|n| Pattern::Symbol(Symbol::Named(n.clone())))
                    .collect(),
            );
            let normalized = NormalizedPattern::Ast(pattern.clone());
            let automaton = Arc::new(CompiledAutomaton::compile(&normalized, &names)?);
            let d_id = automaton.symbols_iter().find(|(_, n)| *n == "D").unwrap().0;
            let agg = if with_agg {
                let expr = Arc::new(
                    AggregateExprBuilder::new(
                        count_udaf(),
                        vec![Arc::new(Column::new("prev_x", 2)) as Arc<dyn PhysicalExpr>],
                    )
                    .schema(Arc::clone(&out_schema))
                    .alias(managed_aggregate_col_name(0))
                    .build()?,
                );
                Some(AggregateProgram::try_new(
                    AggregateId::try_new(0, 1).unwrap(),
                    expr,
                    "count(prev_x)",
                    ManagedAggregateBackend::Accumulator,
                    AccumulatorInputMode::Batch,
                    false,
                    ResolvedInputColumn::new_validated(agg_slot),
                    None,
                    out_schema.as_ref(),
                )?)
            } else {
                None
            };
            let program = build_test_executable(
                Arc::clone(&out_schema),
                normalized,
                Arc::clone(&automaton),
                |input| {
                    input.symbols.symbol_programs = test_symbol_programs_for_automaton(
                        &automaton,
                        &[(d_id, eq_i64(Arc::new(Column::new("prev_x", 2)), 1))],
                        usize::from(with_agg),
                    );
                    input.aggregate_programs.extend(agg);
                },
            )?;
            let logical = LogicalMatchProgram::try_new(LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern,
                symbols: logical_inputs,
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::OneRow,
                    MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                ),
                symbol_relationships: SymbolRelationships::default(),
            })?;
            let bound = bind_projection(
                ProjectionView {
                    schema: out_schema,
                    exprs: &exprs,
                    source_schema: Arc::clone(&window_schema),
                },
                &program,
                logical.symbols(),
                &protected,
                &source,
                &shifts,
            )?
            .expect("demanded shifted projection should bind");
            assert!(
                bound
                    .offsets
                    .expect("offsets")
                    .columns
                    .iter()
                    .any(|(slot, _)| *slot == offset_slot)
            );
            assert_eq!(
                bound.classification.unwrap().offsets_only_demanded,
                expected
            );
        }
        Ok(())
    }
}
