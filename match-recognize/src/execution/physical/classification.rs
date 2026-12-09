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
use crate::execution::matching::ExecutableMatchProgram;
use crate::execution::matching::ExecutableOutputFinalizer;
use crate::execution::physical::navigation::{
    ShiftMap, bind_rule_excluding, checked_windows_on, flatten_projections,
    is_infallible_physical_expr,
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
            && let Some((source, shifts)) =
                checked_windows_on(base, &flat, mr, partition, order)
            && let Some(bound) = bind_projection(
                ProjectionView {
                    schema: Arc::clone(&output_schema),
                    exprs: &flat,
                    source_schema: base.schema(),
                },
                program,
                mr.program().symbols(),
                &protected,
                source,
                &shifts,
            )?
        {
            return Ok(Some(bound));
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
        let identity: Vec<_> = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(i, f)| {
                ProjectionExpr::new(Arc::new(Column::new(f.name(), i)), f.name())
            })
            .collect();
        if let Some((source, shifts)) =
            checked_windows_on(input, &identity, mr, partition, order)
            && let Some(bound) = bind_projection(
                ProjectionView {
                    schema: Arc::clone(&schema),
                    exprs: &identity,
                    source_schema: schema,
                },
                program,
                mr.program().symbols(),
                &protected,
                source,
                &shifts,
            )?
        {
            return Ok(Some(bound));
        }
    }
    bind_identity_lane(input, program, mr, &protected)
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
    let identity: Vec<_> = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| ProjectionExpr::new(Arc::new(Column::new(f.name(), i)), f.name()))
        .collect();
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
        // A bare Boolean column can itself be the bound source (including
        // for another rule). Keep that physical input available at admission.
        if !projected
            .expr
            .downcast_ref::<Column>()
            .is_some_and(|c| c.index() < width)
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
    let offsets_only_demanded = !demanded.is_empty()
        && demanded_count == demanded.len()
        && logical_symbols.iter().all(|s| {
            s.predicate().static_expr().is_some()
                && s.demanded_expr().is_none_or(|e| !e.is_volatile())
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
            source.schema().fields().iter().enumerate().map(|(i, f)| {
                ProjectionExpr::new(Arc::new(Column::new(f.name(), i)), f.name())
            }),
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

        let source_schema = Arc::new(Schema::new(vec![
            Field::new("ord", DataType::Int64, false),
            Field::new("val", unsupported_ty.clone(), true),
            Field::new(symbol_col_name("A"), DataType::Boolean, false),
        ]));
        let window_schema = Arc::new(Schema::new(vec![
            Field::new("ord", DataType::Int64, false),
            Field::new("val", unsupported_ty.clone(), true),
            Field::new(symbol_col_name("A"), DataType::Boolean, false),
            Field::new("prev_val", unsupported_ty, true),
        ]));
        let source: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(source_schema));
        let window_plan: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&window_schema)));
        let projection = ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(Arc::new(Column::new("ord", 0)), "ord"),
                ProjectionExpr::new(Arc::new(Column::new("val", 1)), "val"),
                ProjectionExpr::new(
                    Arc::new(Column::new(&symbol_col_name("A"), 2)),
                    symbol_col_name("A"),
                ),
                ProjectionExpr::new(Arc::new(Column::new("prev_val", 3)), "prev_val"),
            ],
            window_plan,
        )?;
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let automaton = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let program = build_test_executable(
            window_schema,
            pattern.clone(),
            Arc::clone(&automaton),
            |_| {},
        )?;
        let shifts = ShiftMap::from([(3, (Column::new("val", 1), -1, None))]);
        let protected = HashSet::from([0, 1]);
        assert!(
            bind_projection(
                ProjectionView::from_exec(&projection),
                &program,
                &[],
                &protected,
                &source,
                &shifts,
            )?
            .is_none()
        );

        // Also verify ProjectionExec::try_new failure falls back to Ok(None) when an
        // unshifted projection column references an index outside `source.schema()`.
        let ok_source_schema = Arc::new(Schema::new(vec![
            Field::new("ord", DataType::Int64, false),
            Field::new("val", DataType::Int64, true),
            Field::new(symbol_col_name("A"), DataType::Boolean, false),
        ]));
        let ok_window_schema = Arc::new(Schema::new(vec![
            Field::new("ord", DataType::Int64, false),
            Field::new("val", DataType::Int64, true),
            Field::new(symbol_col_name("A"), DataType::Boolean, false),
            Field::new("prev_val", DataType::Int64, true),
            Field::new("other_win", DataType::Int64, true),
        ]));
        let ok_source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(ok_source_schema));
        let ok_window_plan: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&ok_window_schema)));
        let ok_projection = ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(Arc::new(Column::new("ord", 0)), "ord"),
                ProjectionExpr::new(Arc::new(Column::new("val", 1)), "val"),
                ProjectionExpr::new(
                    Arc::new(Column::new(&symbol_col_name("A"), 2)),
                    symbol_col_name("A"),
                ),
                ProjectionExpr::new(Arc::new(Column::new("prev_val", 3)), "prev_val"),
                ProjectionExpr::new(Arc::new(Column::new("other_win", 4)), "other_win"),
            ],
            ok_window_plan,
        )?;
        let ok_program =
            build_test_executable(ok_window_schema, pattern, automaton, |_| {})?;
        assert!(
            bind_projection(
                ProjectionView::from_exec(&ok_projection),
                &ok_program,
                &[],
                &protected,
                &ok_source,
                &shifts,
            )?
            .is_none()
        );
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

    #[test]
    fn in_list_with_null_guard_does_not_inherit_column_validity() -> Result<()> {
        use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
        use crate::execution::matching::{
            ResolvedBoolColumn, test_symbol_programs_for_automaton,
        };
        use datafusion::physical_expr::expressions::InListExpr;

        let source_schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, true),
        ]));
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&source_schema)));
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let automaton = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let a_id = automaton
            .symbols_iter()
            .find(|(_, name)| *name == "A")
            .unwrap()
            .0;
        let protected = HashSet::from([0, 1]);

        let build_and_guard = |guard_expr: Arc<dyn PhysicalExpr>| -> Result<_> {
            let projection = ProjectionExec::try_new(
                vec![
                    ProjectionExpr::new(Arc::new(Column::new("x", 0)), "x"),
                    ProjectionExpr::new(Arc::new(Column::new("y", 1)), "y"),
                    ProjectionExpr::new(guard_expr, "__mr_static_predicate_and_0"),
                ],
                Arc::clone(&source),
            )?;
            let symbol_programs = test_symbol_programs_for_automaton(
                &automaton,
                &[(
                    a_id,
                    Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                )],
                0,
            );
            let program = build_test_executable(
                projection.schema(),
                pattern.clone(),
                Arc::clone(&automaton),
                |input| {
                    input.symbols.symbol_programs = symbol_programs;
                    input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                        symbol_id: a_id,
                        column: ResolvedBoolColumn::new_validated(2),
                        kind: StaticPredicateKind::BooleanAnd,
                        expr_display: "guard".into(),
                    }];
                },
            )?;
            Ok((projection, program))
        };

        // Unreduced nullable `x IN (1, NULL)` must NOT inherit `Column(x)` validity.
        let in_list_with_null: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
            Arc::new(Column::new("x", 0)),
            vec![
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
                Arc::new(Literal::new(ScalarValue::Int64(None))),
            ],
            false,
            &source_schema,
        )?);
        let (projection, program) = build_and_guard(Arc::clone(&in_list_with_null))?;
        assert!(
            bind_projection(
                ProjectionView::from_exec(&projection),
                &program,
                &[],
                &protected,
                &source,
                &ShiftMap::new(),
            )?
            .is_none(),
            "nullable `x IN (1, NULL)` BooleanAnd guard must not collapse to Column validity"
        );

        // Non-nullable `x IN (1, 2)` stays bound as NonNull ColumnFormula.
        let non_null_in_list: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
            Arc::new(Column::new("x", 0)),
            vec![
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
                Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
            ],
            false,
            &source_schema,
        )?);
        let (projection, program) = build_and_guard(non_null_in_list)?;
        let bound = bind_projection(
            ProjectionView::from_exec(&projection),
            &program,
            &[],
            &protected,
            &source,
            &ShiftMap::new(),
        )?
        .expect("non-nullable `x IN (1, 2)` guard should still bind");
        assert!(matches!(
            bound.rules.as_slice(),
            [StaticRule::ColumnFormula(0, _)]
        ));
        let classification = bound.classification.expect("classification");
        assert!(matches!(
            classification.predicates[0].validity,
            PredicateValidity::NonNull
        ));

        // Strict binary comparison `y = 1` still inherits `Column(y)` validity.
        let strict_cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("y", 1)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let (projection, program) = build_and_guard(strict_cmp)?;
        let bound = bind_projection(
            ProjectionView::from_exec(&projection),
            &program,
            &[],
            &protected,
            &source,
            &ShiftMap::new(),
        )?
        .expect("strict comparison guard should still bind");
        assert!(matches!(
            bound.rules.as_slice(),
            [StaticRule::Literal(
                1,
                Operator::Eq,
                ScalarValue::Int64(Some(1))
            )]
        ));
        let classification = bound.classification.expect("classification");
        assert!(matches!(
            classification.predicates[0].validity,
            PredicateValidity::Column(1)
        ));

        // Reduced static symbol `(x IN (1, NULL)) IS TRUE` still binds as NonNull Literal.
        let is_true: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            in_list_with_null,
            Operator::IsNotDistinctFrom,
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ));
        let static_projection = ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(Arc::new(Column::new("x", 0)), "x"),
                ProjectionExpr::new(Arc::new(Column::new("y", 1)), "y"),
                ProjectionExpr::new(is_true, symbol_col_name("A")),
            ],
            Arc::clone(&source),
        )?;
        let static_program = build_test_executable(
            static_projection.schema(),
            pattern,
            automaton,
            |_| {},
        )?;
        let bound = bind_projection(
            ProjectionView::from_exec(&static_projection),
            &static_program,
            &[],
            &protected,
            &source,
            &ShiftMap::new(),
        )?
        .expect("IS TRUE static symbol should still bind");
        assert!(matches!(
            bound.rules.as_slice(),
            [StaticRule::Literal(
                0,
                Operator::Eq,
                ScalarValue::Int64(Some(1))
            )]
        ));
        let classification = bound.classification.expect("classification");
        assert!(matches!(
            classification.predicates[0].validity,
            PredicateValidity::NonNull
        ));
        Ok(())
    }

    #[test]
    fn coalesce_and_guard_preserves_exact_null_validity() -> Result<()> {
        use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
        use crate::execution::matching::{
            ResolvedBoolColumn, test_symbol_programs_for_automaton,
        };
        use datafusion::physical_expr::expressions::{CaseExpr, IsNotNullExpr};

        let source_schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, true),
        ]));
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&source_schema)));
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let automaton = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let a_id = automaton
            .symbols_iter()
            .find(|(_, name)| *name == "A")
            .unwrap()
            .0;
        let protected = HashSet::from([0, 1]);

        let bind_guard = |guard_expr: Arc<dyn PhysicalExpr>,
                          force_nullable: bool|
         -> Result<_> {
            let exprs = vec![
                ProjectionExpr::new(Arc::new(Column::new("x", 0)), "x"),
                ProjectionExpr::new(Arc::new(Column::new("y", 1)), "y"),
                ProjectionExpr::new(guard_expr, "__mr_static_predicate_and_0"),
            ];
            let schema = if force_nullable {
                Arc::new(Schema::new(vec![
                    Field::new("x", DataType::Int64, false),
                    Field::new("y", DataType::Int64, true),
                    Field::new("__mr_static_predicate_and_0", DataType::Boolean, true),
                ]))
            } else {
                ProjectionExec::try_new(exprs.clone(), Arc::clone(&source))?.schema()
            };
            let symbol_programs = test_symbol_programs_for_automaton(
                &automaton,
                &[(
                    a_id,
                    Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                )],
                0,
            );
            let program = build_test_executable(
                Arc::clone(&schema),
                pattern.clone(),
                Arc::clone(&automaton),
                |input| {
                    input.symbols.symbol_programs = symbol_programs;
                    input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                        symbol_id: a_id,
                        column: ResolvedBoolColumn::new_validated(2),
                        kind: StaticPredicateKind::BooleanAnd,
                        expr_display: "guard".into(),
                    }];
                },
            )?;
            bind_projection(
                ProjectionView {
                    schema,
                    exprs: &exprs,
                    source_schema: Arc::clone(&source_schema),
                },
                &program,
                &[],
                &protected,
                &source,
                &ShiftMap::new(),
            )
        };

        let y_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("y", 1));
        let make_cmp = |fallback: ScalarValue| -> Result<Arc<dyn PhysicalExpr>> {
            let case: Arc<dyn PhysicalExpr> = Arc::new(CaseExpr::try_new(
                None,
                vec![(
                    Arc::new(IsNotNullExpr::new(Arc::clone(&y_col))),
                    Arc::clone(&y_col),
                )],
                Some(Arc::new(Literal::new(fallback))),
            )?);
            Ok(Arc::new(BinaryExpr::new(
                case,
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int64(Some(10)))),
            )))
        };

        // 1. Non-null fallback with DataFusion's inferred non-nullable schema.
        let non_null_cmp = make_cmp(ScalarValue::Int64(Some(0)))?;
        let bound = bind_guard(Arc::clone(&non_null_cmp), false)?
            .expect("non-null COALESCE comparison guard should bind");
        assert!(matches!(
            bound.rules.as_slice(),
            [StaticRule::Literal(
                1,
                Operator::Eq,
                ScalarValue::Int64(Some(10))
            )]
        ));
        assert!(matches!(
            bound.classification.expect("classification").predicates[0].validity,
            PredicateValidity::NonNull
        ));

        // 2. Conservative nullable schema must NOT inherit `Column(y)` validity;
        //    it must emit a `Constant(false)` null bit so `y = NULL` stays FALSE.
        let bound = bind_guard(non_null_cmp, true)?
            .expect("nullable-schema COALESCE comparison guard should bind");
        assert!(matches!(
            bound.rules.as_slice(),
            [
                StaticRule::Literal(1, Operator::Eq, ScalarValue::Int64(Some(10))),
                StaticRule::Constant(false),
            ]
        ));
        assert!(matches!(
            bound.classification.expect("classification").predicates[0].validity,
            PredicateValidity::NullBit(2)
        ));

        // 3. NULL fallback (`else_expr: None` after CaseExpr normalization) keeps
        //    `IsNull(y, true)` so `y = NULL` stays UNKNOWN.
        let bound = bind_guard(make_cmp(ScalarValue::Int64(None))?, false)?
            .expect("NULL-default COALESCE comparison guard should bind");
        assert!(matches!(
            bound.rules.as_slice(),
            [
                StaticRule::Literal(1, Operator::Eq, ScalarValue::Int64(Some(10))),
                StaticRule::IsNull(neighbor, true),
            ] if neighbor.column == 1 && neighbor.shift == 0
        ));
        assert!(matches!(
            bound.classification.expect("classification").predicates[0].validity,
            PredicateValidity::NullBit(2)
        ));
        Ok(())
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn nullable_in_list_guard_and_fallible_all_null_in_list_preserve_errors()
    -> Result<()> {
        use datafusion::arrow::array::{ArrayRef, Int64Array};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::SessionStateBuilder;

        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let make_xyz = |seq: i64, x: i64, y: i64| -> Result<RecordBatch> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("seq", DataType::Int64, false),
                Field::new("x", DataType::Int64, false),
                Field::new("y", DataType::Int64, false),
            ]));
            Ok(RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![seq])) as ArrayRef,
                    Arc::new(Int64Array::from(vec![x])) as ArrayRef,
                    Arc::new(Int64Array::from(vec![y])) as ArrayRef,
                ],
            )?)
        };
        ctx.register_batch("t_err", make_xyz(1, 2, 0)?)?;
        ctx.register_batch("t_ok", make_xyz(1, 1, 1)?)?;
        ctx.register_batch("t_short", make_xyz(1, 3, 0)?)?;

        // `x = 2` makes `x IN (1, NULL)` evaluate to UNKNOWN; SQL 3VL must reach `1 / 0`.
        let err = ctx
            .sql(
                "SELECT seq FROM t_err MATCH_RECOGNIZE (
                    ORDER BY seq
                    ALL ROWS PER MATCH
                    PATTERN (A)
                    DEFINE A AS x IN (1, NULL) AND (1 / y > 0 OR COUNT(A.x) > 0)
                )",
            )
            .await?
            .collect()
            .await
            .expect_err("UNKNOWN AND (1 / 0 > 0 OR ...) must raise divide by zero");
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "{err}"
        );

        let matched = ctx
            .sql(
                "SELECT seq FROM t_ok MATCH_RECOGNIZE (
                    ORDER BY seq
                    ALL ROWS PER MATCH
                    PATTERN (A)
                    DEFINE A AS x IN (1, NULL) AND (1 / y > 0 OR COUNT(A.x) > 0)
                )",
            )
            .await?
            .collect()
            .await?;
        assert_eq!(matched.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

        // Non-nullable `x IN (1, 2)` is FALSE for `x = 3` and still short-circuits `1 / 0`.
        let short_circuited = ctx
            .sql(
                "SELECT seq FROM t_short MATCH_RECOGNIZE (
                    ORDER BY seq
                    ALL ROWS PER MATCH
                    PATTERN (A)
                    DEFINE A AS x IN (1, 2) AND (1 / y > 0 OR COUNT(A.x) > 0)
                )",
            )
            .await?
            .collect()
            .await?;
        assert_eq!(
            short_circuited
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            0
        );

        // Flattened fallible LHS (`1 / y`) in an all-NULL IN list (> 3 items so
        // DataFusion keeps `InListExpr` instead of rewriting a 1-item list to `= NULL`)
        // must not be elided.
        let err = ctx
            .sql(
                "WITH s AS (
                    SELECT seq, 1 / y AS inv FROM t_err
                )
                SELECT seq FROM s MATCH_RECOGNIZE (
                    ORDER BY seq
                    ALL ROWS PER MATCH
                    PATTERN (A)
                    DEFINE A AS inv IN (
                        CAST(NULL AS BIGINT),
                        CAST(NULL AS BIGINT),
                        CAST(NULL AS BIGINT),
                        CAST(NULL AS BIGINT)
                    )
                )",
            )
            .await?
            .collect()
            .await
            .expect_err("fallible LHS in all-NULL IN list must raise divide by zero");
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn boolean_and_guard_on_high_symbol_id_preserves_nullable_validity() -> Result<()> {
        use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
        use crate::execution::matching::{
            ResolvedBoolColumn, test_symbol_programs_for_automaton,
        };
        use datafusion::physical_expr::expressions::{
            CaseExpr, InListExpr, IsNotNullExpr,
        };

        let source_schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("y", DataType::Int64, true),
        ]));
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::clone(&source_schema)));
        let declared_symbols: Vec<String> = (1..=64).map(|i| format!("S{i}")).collect();
        let pattern =
            NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("S64".into())));
        let automaton =
            Arc::new(CompiledAutomaton::compile(&pattern, &declared_symbols)?);
        let s64_id = automaton
            .symbols_iter()
            .find(|(_, name)| *name == "S64")
            .unwrap()
            .0;
        assert_eq!(s64_id.index(), 64);
        let protected = HashSet::from([0, 1]);

        let bind_guard = |guard_expr: Arc<dyn PhysicalExpr>| -> Result<_> {
            let projection = ProjectionExec::try_new(
                vec![
                    ProjectionExpr::new(Arc::new(Column::new("x", 0)), "x"),
                    ProjectionExpr::new(Arc::new(Column::new("y", 1)), "y"),
                    ProjectionExpr::new(guard_expr, "__mr_static_predicate_and_0"),
                ],
                Arc::clone(&source),
            )?;
            let local_predicates: Vec<(SymbolId, Arc<dyn PhysicalExpr>)> = automaton
                .symbols_iter()
                .map(|(id, _)| {
                    (
                        id,
                        Arc::new(Literal::new(ScalarValue::Boolean(Some(true))))
                            as Arc<dyn PhysicalExpr>,
                    )
                })
                .collect();
            let symbol_programs =
                test_symbol_programs_for_automaton(&automaton, &local_predicates, 0);
            let program = build_test_executable(
                projection.schema(),
                pattern.clone(),
                Arc::clone(&automaton),
                |input| {
                    input.symbols.symbol_programs = symbol_programs;
                    input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                        symbol_id: s64_id,
                        column: ResolvedBoolColumn::new_validated(2),
                        kind: StaticPredicateKind::BooleanAnd,
                        expr_display: "guard".into(),
                    }];
                },
            )?;
            bind_projection(
                ProjectionView::from_exec(&projection),
                &program,
                &[],
                &protected,
                &source,
                &ShiftMap::new(),
            )
        };

        // 1. Strict comparison on nullable `y` must inherit `Column(1)` validity,
        //    not `NonNull`, even though `1u64.checked_shl(64)` overflows to 0.
        let strict_cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("y", 1)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let bound = bind_guard(strict_cmp)?
            .expect("strict comparison guard on symbol 64 should bind");
        let classification = bound.classification.expect("classification");
        let pred = &classification.predicates[0];
        assert_eq!(pred.and_guards, 0);
        assert_eq!(pred.validity, PredicateValidity::Column(1));

        // 2. Nullable COALESCE comparison must preserve `NullBit(2)` validity, not `NonNull`.
        let y_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("y", 1));
        let coalesce_null_cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(CaseExpr::try_new(
                None,
                vec![(Arc::new(IsNotNullExpr::new(Arc::clone(&y_col))), y_col)],
                Some(Arc::new(Literal::new(ScalarValue::Int64(None)))),
            )?),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(10)))),
        ));
        let bound = bind_guard(coalesce_null_cmp)?
            .expect("nullable COALESCE guard on symbol 64 should bind");
        let classification = bound.classification.expect("classification");
        let pred = &classification.predicates[0];
        assert_eq!(pred.and_guards, 0);
        assert_eq!(pred.validity, PredicateValidity::NullBit(2));

        // 3. Unreduced nullable `x IN (1, NULL)` must be rejected rather than
        //    binding as `NonNull`.
        let in_list_with_null: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
            Arc::new(Column::new("x", 0)),
            vec![
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
                Arc::new(Literal::new(ScalarValue::Int64(None))),
            ],
            false,
            &source_schema,
        )?);
        assert!(
            bind_guard(in_list_with_null)?.is_none(),
            "nullable `x IN (1, NULL)` guard on symbol 64 must not bind as NonNull"
        );
        Ok(())
    }
}
