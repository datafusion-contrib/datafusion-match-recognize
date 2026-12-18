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

//! Bind physical expressions with shifted columns into `StaticRule` predicates.

use super::expression_rule;
use super::windows::ShiftMap;
use crate::execution::classification::{
    ColumnPredicate, Neighbor, StaticAtom, StaticClassification, StaticFormula,
    StaticRule, is_strict_comparison,
};
use crate::execution::physical::classification::{
    comparison_expr, comparison_type, is_current_column, membership, raw_column,
    typed_literal,
};
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::ScalarValue;
use datafusion::functions::core::coalesce::CoalesceFunc;
use datafusion::logical_expr::{ColumnarValue, Operator};
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr,
    Literal,
};
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr_common::datum::apply_cmp;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_plan::PhysicalExpr;
use std::{collections::HashSet, sync::Arc};

pub(super) fn bind_neighbor(
    col: &Column,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
) -> Option<Neighbor> {
    let (source, shift, default) = shifts
        .get(&col.index())
        .map_or((col, 0, None), |(source, shift, default)| {
            (source, *shift, default.clone())
        });
    is_current_column(source.index(), width, shifts).then_some(())?;
    Some(Neighbor {
        column: raw_column(raw, source)?,
        shift,
        default,
    })
}

/// Recognize `COALESCE(inner, lit)` either directly as `ScalarFunctionExpr` or
/// after DataFusion simplifies it to `CASE WHEN inner IS NOT NULL THEN inner
/// ELSE lit END` (or the swapped `CASE WHEN inner IS NULL THEN lit ELSE inner
/// END` form).
fn coalesce_expr_literal(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(&Arc<dyn PhysicalExpr>, &ScalarValue)> {
    if let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>()
        && func.fun().inner().is::<CoalesceFunc>()
        && func.args().len() == 2
        && let Some(lit) = func.args()[1].downcast_ref::<Literal>()
    {
        return Some((&func.args()[0], lit.value()));
    }
    let case = expr.downcast_ref::<CaseExpr>()?;
    if case.expr().is_some() || case.when_then_expr().len() != 1 {
        return None;
    }
    let (when, then) = &case.when_then_expr()[0];
    if let Some(not_null) = when.downcast_ref::<IsNotNullExpr>()
        && not_null.arg().eq(then)
    {
        return match case.else_expr() {
            // `CaseExpr::try_new` strips an explicit `ELSE NULL` to `None`.
            None => Some((then, &ScalarValue::Null)),
            Some(else_expr) => else_expr
                .downcast_ref::<Literal>()
                .map(|lit| (then, lit.value())),
        };
    }
    let else_expr = case.else_expr()?;
    if let Some(is_null) = when.downcast_ref::<IsNullExpr>()
        && is_null.arg().eq(else_expr)
        && let Some(lit) = then.downcast_ref::<Literal>()
    {
        return Some((else_expr, lit.value()));
    }
    None
}

pub(super) fn coalesce_column_literal(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(&Column, &ScalarValue)> {
    let (inner, lit) = coalesce_expr_literal(expr)?;
    Some((inner.downcast_ref::<Column>()?, lit))
}

/// Validate the fallback literal of a physical `COALESCE`/`CASE` against the
/// column's exact Arrow type. Only a stripped `ELSE NULL` carries untyped
/// `DataType::Null`; any other type mismatch errors in DataFusion at runtime.
fn coalesce_default<'a>(
    ty: &DataType,
    lit: &'a ScalarValue,
) -> Option<Option<&'a ScalarValue>> {
    if lit.is_null() {
        (lit.data_type().is_null() || lit.data_type() == *ty).then_some(None)
    } else {
        (lit.data_type() == *ty).then_some(Some(lit))
    }
}

fn has_unsupported_merge_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null
        | DataType::Dictionary(..)
        | DataType::RunEndEncoded(..)
        | DataType::Union(..) => true,
        DataType::List(field)
        | DataType::ListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::LargeList(field)
        | DataType::LargeListView(field)
        | DataType::Map(field, _) => has_unsupported_merge_type(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| has_unsupported_merge_type(f.data_type())),
        _ => false,
    }
}

enum CoalesceOther<'a> {
    Column(&'a Column),
    Literal(&'a ScalarValue),
}

fn coalesce_other(expr: &Arc<dyn PhysicalExpr>) -> Option<CoalesceOther<'_>> {
    expr.downcast_ref::<Column>()
        .map(CoalesceOther::Column)
        .or_else(|| {
            expr.downcast_ref::<Literal>()
                .map(|lit| CoalesceOther::Literal(lit.value()))
        })
}

fn neighbor_literal_atom(
    neighbor: &Neighbor,
    op: Operator,
    value: ScalarValue,
) -> StaticAtom {
    if neighbor.shift == 0 {
        StaticAtom::Literal(neighbor.column, op, value)
    } else {
        StaticAtom::NeighborLiteral(neighbor.clone(), op, value)
    }
}

/// Validate that `col` and `default_lit` from `COALESCE(col, default_lit)` can
/// be lowered without changing physical type or dictionary/container merge errors.
fn validate_coalesce_column<'a>(
    col: &Column,
    default_lit: &'a ScalarValue,
    shifts: &ShiftMap,
    width: usize,
    original: &'a Schema,
) -> Option<(&'a DataType, Option<&'a ScalarValue>)> {
    let source = shifts.get(&col.index()).map_or(col, |(src, ..)| src);
    if !is_current_column(source.index(), width, shifts) {
        return None;
    }
    let ty = original.fields().get(col.index())?.data_type();
    if has_unsupported_merge_type(ty)
        || ty != original.fields().get(source.index())?.data_type()
    {
        return None;
    }
    Some((ty, coalesce_default(ty, default_lit)?))
}

fn eval_strict_cmp(lhs: &ScalarValue, op: Operator, rhs: &ScalarValue) -> Option<bool> {
    match apply_cmp(
        op,
        &ColumnarValue::Scalar(lhs.clone()),
        &ColumnarValue::Scalar(rhs.clone()),
    )
    .ok()?
    {
        ColumnarValue::Scalar(ScalarValue::Boolean(Some(matched))) => Some(matched),
        _ => None,
    }
}

/// Lower `COALESCE(col, default_lit) <op> v` and factored
/// `COALESCE(col, default_lit) [NOT] IN (v1, ..., vk)`. Factoring NULL
/// handling once avoids repeating `OR col IS NULL` per list entry and turns
/// default-matching `NOT IN` into a pure conjunction.
fn bind_coalesce_literals(
    (col, default_lit): (&Column, &ScalarValue),
    op: Operator,
    literals: &[&ScalarValue],
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
) -> Option<StaticFormula> {
    let (ty, default_value) =
        validate_coalesce_column(col, default_lit, shifts, width, original)?;
    comparison_type(ty)?;
    let mut rhs_values = Vec::with_capacity(literals.len());
    for lit in literals {
        let value = typed_literal(ty, lit)?;
        StaticClassification::supports_comparison(op, &value).then_some(())?;
        rhs_values.push(value);
    }
    let conjunctive = op == Operator::NotEq;
    let default_matches = match default_value {
        None => false,
        Some(default_val) => {
            let mut matched = conjunctive;
            for rhs in &rhs_values {
                let cmp = eval_strict_cmp(default_val, op, rhs)?;
                if conjunctive {
                    matched &= cmp;
                } else {
                    matched |= cmp;
                }
            }
            matched
        }
    };
    let neighbor = bind_neighbor(col, shifts, width, raw)?;
    let mut formula = None;
    for rhs in rhs_values {
        let leaf = StaticFormula::Atom(neighbor_literal_atom(&neighbor, op, rhs));
        formula = Some(match formula {
            None => leaf,
            Some(acc) if conjunctive => StaticFormula::And(Box::new(acc), Box::new(leaf)),
            Some(acc) => StaticFormula::Or(Box::new(acc), Box::new(leaf)),
        });
    }
    let formula = formula?;
    if default_matches {
        Some(StaticFormula::Or(
            Box::new(formula),
            Box::new(StaticFormula::Atom(StaticAtom::IsNull(neighbor, true))),
        ))
    } else {
        Some(formula)
    }
}

/// Under SQL three-valued logic, for any strict comparison `P(x)` evaluated in
/// `IS TRUE` polarity, `(P(COALESCE(col, d))) IS TRUE` is equivalent to
/// `P(col) IS TRUE` when `d` is NULL, and
/// `(P(col) IS TRUE) OR (col IS NULL AND (P(d) IS TRUE))` when `d` is non-NULL.
/// Handles `COALESCE(col, d) <op> column|literal` (and swapped) uniformly across
/// nullable inputs, in-partition NULLs, and out-of-partition `PREV`/`NEXT` edges
/// (including 3-arg defaults).
pub(super) fn bind_coalesce_comparison(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
) -> Option<StaticFormula> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let (coalesced, default_lit, op, other) = if let Some((c, lit)) =
        coalesce_column_literal(binary.left())
        && let Some(other) = coalesce_other(binary.right())
    {
        (c, lit, *binary.op(), other)
    } else if let Some((c, lit)) = coalesce_column_literal(binary.right())
        && let Some(other) = coalesce_other(binary.left())
    {
        (c, lit, binary.op().swap()?, other)
    } else {
        return None;
    };
    if !is_strict_comparison(op) {
        return None;
    }
    match other {
        CoalesceOther::Literal(rhs_lit) => bind_coalesce_literals(
            (coalesced, default_lit),
            op,
            &[rhs_lit],
            shifts,
            width,
            raw,
            original,
        ),
        CoalesceOther::Column(other_col) => {
            let (ty, default_value) = validate_coalesce_column(
                coalesced,
                default_lit,
                shifts,
                width,
                original,
            )?;
            comparison_type(ty)?;
            let other_source = shifts
                .get(&other_col.index())
                .map_or(other_col, |(src, ..)| src);
            let coalesced_shift =
                shifts.get(&coalesced.index()).map_or(0, |(_, s, _)| *s);
            let other_shift = shifts.get(&other_col.index()).map_or(0, |(_, s, _)| *s);
            if !is_current_column(other_source.index(), width, shifts)
                || (coalesced_shift != 0 && other_shift != 0)
                || original.fields().get(other_col.index())?.data_type() != ty
                || original.fields().get(other_source.index())?.data_type() != ty
            {
                return None;
            }
            let swapped = op.swap()?;
            let saved = raw.len();
            let coalesced_neighbor = bind_neighbor(coalesced, shifts, width, raw)?;
            let Some(other_neighbor) = bind_neighbor(other_col, shifts, width, raw)
            else {
                raw.truncate(saved);
                return None;
            };
            let (compare, fallback) = if other_neighbor.shift == 0 {
                (
                    StaticAtom::Compare(
                        other_neighbor.column,
                        swapped,
                        coalesced_neighbor.clone(),
                    ),
                    default_value.map(|v| {
                        StaticAtom::Literal(other_neighbor.column, swapped, v.clone())
                    }),
                )
            } else {
                (
                    StaticAtom::Compare(
                        coalesced_neighbor.column,
                        op,
                        other_neighbor.clone(),
                    ),
                    default_value.map(|v| {
                        StaticAtom::NeighborLiteral(other_neighbor, swapped, v.clone())
                    }),
                )
            };
            let compare = StaticFormula::Atom(compare);
            let Some(fallback) = fallback else {
                return Some(compare);
            };
            Some(StaticFormula::Or(
                Box::new(compare),
                Box::new(StaticFormula::And(
                    Box::new(StaticFormula::Atom(StaticAtom::IsNull(
                        coalesced_neighbor,
                        true,
                    ))),
                    Box::new(StaticFormula::Atom(fallback)),
                )),
            ))
        }
    }
}

/// Reuse an already-projected non-target expression in `raw` (for example a CTE
/// cast like `CAST(o_totalprice AS Float64) AS p`) so flattening an outer
/// preparation projection neither duplicates the raw source column nor drops
/// down to `StaticRule::Expr`.
fn existing_raw_column(
    raw: &[ProjectionExpr],
    operand: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    excluded: &HashSet<usize>,
) -> Option<usize> {
    if operand.is::<Literal>() || is_volatile(operand) {
        return None;
    }
    raw.iter().enumerate().position(|(i, e)| {
        !excluded.contains(&i)
            && e.expr.eq(operand)
            && collect_columns(&e.expr)
                .iter()
                .all(|c| is_current_column(c.index(), width, shifts))
    })
}

fn bind_null_atom(
    arg: &Arc<dyn PhysicalExpr>,
    null: bool,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticAtom> {
    if let Some(lit) = arg.downcast_ref::<Literal>() {
        return Some(StaticAtom::Constant(lit.value().is_null() == null));
    }
    if let Some((col, lit)) = coalesce_column_literal(arg) {
        let (_, default_value) =
            validate_coalesce_column(col, lit, shifts, width, original)?;
        let neighbor = bind_neighbor(col, shifts, width, raw)?;
        return Some(if default_value.is_some() {
            // Retain upstream evaluation even when the null test is constant.
            StaticAtom::Constant(!null)
        } else {
            StaticAtom::IsNull(neighbor, null)
        });
    }
    if let Some(col) = arg.downcast_ref::<Column>() {
        let source = shifts.get(&col.index()).map_or(col, |(src, ..)| src);
        if original.fields().get(col.index())?.data_type()
            != original.fields().get(source.index())?.data_type()
        {
            return None;
        }
        return Some(StaticAtom::IsNull(
            bind_neighbor(col, shifts, width, raw)?,
            null,
        ));
    }
    let column = existing_raw_column(raw, arg, shifts, width, excluded)?;
    Some(StaticAtom::IsNull(
        Neighbor {
            column,
            shift: 0,
            default: None,
        },
        null,
    ))
}

/// Mirror `arrow_ord::cmp::compare_op` (`arrow-ord 60.2.0`): unwrap at most one
/// `RunEndEncoded` layer and then at most one `Dictionary` layer over a safe
/// non-nested scalar leaf.
fn strict_comparison_leaf_type(ty: &DataType) -> Option<&DataType> {
    if ty.is_nested() {
        return None;
    }
    let ty = match ty {
        DataType::RunEndEncoded(run_ends, field)
            if matches!(
                run_ends.data_type(),
                DataType::Int16 | DataType::Int32 | DataType::Int64
            ) =>
        {
            field.data_type()
        }
        _ => ty,
    };
    let leaf = match ty {
        DataType::Dictionary(key, value) if key.is_integer() => value.as_ref(),
        _ => ty,
    };
    (!leaf.is_nested()
        && !matches!(
            leaf,
            DataType::Dictionary(_, _) | DataType::RunEndEncoded(_, _)
        )
        && crate::planning::scalar_ordering_type_is_safe(leaf))
    .then_some(leaf)
}

/// Strict SQL comparisons over non-nested columns or literals return NULL iff
/// either operand is NULL. Desugar `IS [NOT] NULL(a op b)` into a Boolean
/// formula over operand nullability so mixed programs can absorb shifted
/// nullable comparisons without materializing their window columns.
pub(super) fn bind_strict_comparison_null_test(
    arg: &Arc<dyn PhysicalExpr>,
    null: bool,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticFormula> {
    let binary = arg.downcast_ref::<BinaryExpr>()?;
    if !is_strict_comparison(*binary.op()) {
        return None;
    }
    let left_ty = binary.left().data_type(original).ok()?;
    let right_ty = binary.right().data_type(original).ok()?;
    if strict_comparison_leaf_type(&left_ty)? != strict_comparison_leaf_type(&right_ty)? {
        return None;
    }
    let left =
        bind_null_atom(binary.left(), null, shifts, width, raw, original, excluded)?;
    let right =
        bind_null_atom(binary.right(), null, shifts, width, raw, original, excluded)?;
    Some(if null {
        match (left, right) {
            (StaticAtom::Constant(true), _) | (_, StaticAtom::Constant(true)) => {
                StaticFormula::Atom(StaticAtom::Constant(true))
            }
            (StaticAtom::Constant(false), other)
            | (other, StaticAtom::Constant(false)) => StaticFormula::Atom(other),
            (left, right) => StaticFormula::Or(
                Box::new(StaticFormula::Atom(left)),
                Box::new(StaticFormula::Atom(right)),
            ),
        }
    } else {
        match (left, right) {
            (StaticAtom::Constant(false), _) | (_, StaticAtom::Constant(false)) => {
                StaticFormula::Atom(StaticAtom::Constant(false))
            }
            (StaticAtom::Constant(true), other) | (other, StaticAtom::Constant(true)) => {
                StaticFormula::Atom(other)
            }
            (left, right) => StaticFormula::And(
                Box::new(StaticFormula::Atom(left)),
                Box::new(StaticFormula::Atom(right)),
            ),
        }
    })
}

pub(super) fn bind_atom(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticAtom> {
    let expr = membership(expr);
    let bind_current = |col: &Column, raw: &mut Vec<ProjectionExpr>| {
        is_current_column(col.index(), width, shifts).then_some(())?;
        raw_column(raw, col)
    };
    Some(if let Some(lit) = expr.downcast_ref::<Literal>() {
        let ScalarValue::Boolean(value) = lit.value() else {
            return None;
        };
        StaticAtom::Constant(value.unwrap_or(false))
    } else if let Some(col) = expr.downcast_ref::<Column>() {
        let source = shifts.get(&col.index()).map_or(col, |(src, ..)| src);
        if original.fields().get(col.index())?.data_type() != &DataType::Boolean
            || original.fields().get(source.index())?.data_type() != &DataType::Boolean
        {
            return None;
        }
        let neighbor = bind_neighbor(col, shifts, width, raw)?;
        neighbor_literal_atom(&neighbor, Operator::Eq, ScalarValue::Boolean(Some(true)))
    } else if let Some(null) = expr.downcast_ref::<IsNullExpr>() {
        bind_null_atom(null.arg(), true, shifts, width, raw, original, excluded)?
    } else if let Some(null) = expr.downcast_ref::<IsNotNullExpr>() {
        bind_null_atom(null.arg(), false, shifts, width, raw, original, excluded)?
    } else if let Some((operand, op, lit)) = comparison_expr(expr)
        && let Some(col) = operand.downcast_ref::<Column>()
    {
        let source = shifts.get(&col.index()).map_or(col, |(src, ..)| src);
        let ty = original.fields().get(col.index())?.data_type();
        if original.fields().get(source.index())?.data_type() != ty {
            return None;
        }
        let value = typed_literal(ty, lit)?;
        StaticClassification::supports_comparison(op, &value).then_some(())?;
        let neighbor = bind_neighbor(col, shifts, width, raw)?;
        neighbor_literal_atom(&neighbor, op, value)
    } else if let Some((operand, op, lit)) = comparison_expr(expr)
        && let Some(column) = existing_raw_column(raw, operand, shifts, width, excluded)
    {
        let ty = raw[column].expr.data_type(original).ok()?;
        let value = typed_literal(&ty, lit)?;
        StaticClassification::supports_comparison(op, &value).then_some(())?;
        StaticAtom::Literal(column, op, value)
    } else if let Some(column) = existing_raw_column(raw, expr, shifts, width, excluded)
        && raw[column].expr.data_type(original).ok() == Some(DataType::Boolean)
    {
        StaticAtom::Literal(column, Operator::Eq, ScalarValue::Boolean(Some(true)))
    } else {
        let binary = expr.downcast_ref::<BinaryExpr>()?;
        let left = binary.left().downcast_ref::<Column>()?;
        let right = binary.right().downcast_ref::<Column>()?;
        let (current, op, shifted) = if is_current_column(left.index(), width, shifts) {
            (left, *binary.op(), right)
        } else {
            (right, binary.op().swap()?, left)
        };
        if !is_strict_comparison(op) {
            return None;
        }
        let source = shifts
            .get(&shifted.index())
            .map_or(shifted, |(src, ..)| src);
        let ty = original.fields().get(current.index())?.data_type();
        comparison_type(ty)?;
        if original.fields().get(shifted.index())?.data_type() != ty
            || original.fields().get(source.index())?.data_type() != ty
        {
            return None;
        }
        StaticAtom::Compare(
            bind_current(current, raw)?,
            op,
            bind_neighbor(shifted, shifts, width, raw)?,
        )
    })
}

fn bind_formula(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
    excluded: &HashSet<usize>,
    budget: &mut usize,
) -> Option<StaticFormula> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let expr = membership(expr);
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && matches!(binary.op(), Operator::And | Operator::Or)
    {
        let left = bind_formula(
            binary.left(),
            shifts,
            width,
            raw,
            original,
            excluded,
            budget,
        )?;
        let right = bind_formula(
            binary.right(),
            shifts,
            width,
            raw,
            original,
            excluded,
            budget,
        )?;
        return Some(match binary.op() {
            Operator::And => StaticFormula::And(Box::new(left), Box::new(right)),
            Operator::Or => StaticFormula::Or(Box::new(left), Box::new(right)),
            _ => unreachable!(),
        });
    }
    if let Some((inner, lit)) = coalesce_expr_literal(expr)
        && !is_volatile(inner)
        && inner.data_type(original).ok() == Some(DataType::Boolean)
    {
        // Under SQL 3VL in IS TRUE polarity:
        //   COALESCE(P, false/NULL) IS TRUE <=> P IS TRUE
        //   COALESCE(P, true) IS TRUE       <=> (P IS TRUE) OR (P IS NULL)
        let default_true = match lit {
            ScalarValue::Boolean(Some(value)) => *value,
            ScalarValue::Boolean(None) | ScalarValue::Null => false,
            _ => return None,
        };
        let truth = bind_formula(inner, shifts, width, raw, original, excluded, budget)?;
        if !default_true {
            return Some(truth);
        }
        let is_null: Arc<dyn PhysicalExpr> = Arc::new(IsNullExpr::new(Arc::clone(inner)));
        let nulls =
            bind_formula(&is_null, shifts, width, raw, original, excluded, budget)?;
        return Some(StaticFormula::Or(Box::new(truth), Box::new(nulls)));
    }
    if let Some(list) = expr.downcast_ref::<InListExpr>()
        && !list.list().is_empty()
        && list.list().len() <= *budget
    {
        let mut items = Vec::with_capacity(list.list().len());
        for value in list.list() {
            let literal = if let Some(lit) = value.downcast_ref::<Literal>() {
                lit.value()
            } else if let Some(cast) = value.downcast_ref::<CastExpr>()
                && let Some(lit) = cast.expr().downcast_ref::<Literal>()
                && lit.value().is_null()
                && lit.value().cast_to(cast.cast_type()).is_ok()
            {
                lit.value()
            } else {
                return None;
            };
            if literal.is_null() {
                if list.negated() {
                    // `x NOT IN (..., NULL)` is never TRUE; keep the probe
                    // expression upstream so fallible/volatile inputs stay live.
                    return None;
                }
                // NULL entries cannot make a positive `IN` formula TRUE.
                continue;
            }
            *budget = budget.checked_sub(1)?;
            items.push((value, literal));
        }
        // Never collapse an all-NULL IN list to `Constant(false)`: doing so
        // drops the probe column reference and lets upstream ProjectionPushdown
        // erase fallible or volatile expressions computing that column.
        if items.is_empty() {
            return None;
        }
        let op = if list.negated() {
            Operator::NotEq
        } else {
            Operator::Eq
        };
        if let Some(coalesced) = coalesce_column_literal(list.expr()) {
            let literals: Vec<&ScalarValue> = items.iter().map(|(_, lit)| *lit).collect();
            return bind_coalesce_literals(
                coalesced, op, &literals, shifts, width, raw, original,
            );
        }
        let mut formula = None;
        for (value, _) in items {
            let comparison: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::clone(list.expr()),
                op,
                Arc::clone(value),
            ));
            let leaf = StaticFormula::Atom(bind_atom(
                &comparison,
                shifts,
                width,
                raw,
                original,
                excluded,
            )?);
            formula = Some(match formula {
                None => leaf,
                Some(acc) if list.negated() => {
                    StaticFormula::And(Box::new(acc), Box::new(leaf))
                }
                Some(acc) => StaticFormula::Or(Box::new(acc), Box::new(leaf)),
            });
        }
        return formula;
    }
    if let Some((arg, null)) = expr
        .downcast_ref::<IsNullExpr>()
        .map(|null| (null.arg(), true))
        .or_else(|| {
            expr.downcast_ref::<IsNotNullExpr>()
                .map(|null| (null.arg(), false))
        })
    {
        let saved = raw.len();
        if let Some(formula) = bind_strict_comparison_null_test(
            arg, null, shifts, width, raw, original, excluded,
        ) {
            return Some(formula);
        }
        raw.truncate(saved);
    }
    let saved = raw.len();
    if let Some(formula) = bind_coalesce_comparison(expr, shifts, width, raw, original) {
        return Some(formula);
    }
    raw.truncate(saved);
    Some(StaticFormula::Atom(bind_atom(
        expr, shifts, width, raw, original, excluded,
    )?))
}

fn rule_from_atom(atom: StaticAtom) -> StaticRule {
    match atom {
        StaticAtom::Constant(v) => StaticRule::Constant(v),
        StaticAtom::Literal(c, op, lit) => StaticRule::Literal(c, op, lit),
        StaticAtom::NeighborLiteral(n, op, lit) => {
            StaticRule::NeighborLiteral(n, op, lit)
        }
        StaticAtom::Compare(c, op, n) => StaticRule::Compare(c, op, n),
        StaticAtom::IsNull(n, null) => StaticRule::IsNull(n, null),
    }
}

/// Bind both static symbols and mixed-program AND guards in projected coordinates.
pub(in crate::execution::physical) fn bind_rule_excluding(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticRule> {
    let saved = raw.len();
    if let Some(atom) = bind_atom(expr, shifts, width, raw, original, excluded) {
        return Some(rule_from_atom(atom));
    }
    raw.truncate(saved);
    let mut budget = 32;
    if let Some(formula) =
        bind_formula(expr, shifts, width, raw, original, excluded, &mut budget)
    {
        return Some(match formula {
            StaticFormula::Atom(atom) => rule_from_atom(atom),
            formula => match column_formula(&formula) {
                Some((column, predicate)) => StaticRule::ColumnFormula(column, predicate),
                None => StaticRule::Formula(formula),
            },
        });
    }
    raw.truncate(saved);
    expression_rule(expr, shifts, width, raw, original, false)
}

#[cfg(test)]
pub(super) fn bind_rule(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &Schema,
) -> Option<StaticRule> {
    bind_rule_excluding(expr, shifts, width, raw, original, &HashSet::new())
}

/// Preserve one typed column pass for compound comparisons and literal IN lists.
fn column_formula(formula: &StaticFormula) -> Option<(usize, ColumnPredicate)> {
    match formula {
        StaticFormula::Atom(StaticAtom::Literal(column, op, literal)) => {
            Some((*column, ColumnPredicate::Compare(*op, literal.clone())))
        }
        StaticFormula::And(left, right) | StaticFormula::Or(left, right) => {
            let (column, left) = column_formula(left)?;
            let (other, right) = column_formula(right)?;
            if column != other {
                return None;
            }
            let predicate = match formula {
                StaticFormula::And(..) => {
                    ColumnPredicate::And(Box::new(left), Box::new(right))
                }
                _ => ColumnPredicate::Or(Box::new(left), Box::new(right)),
            };
            Some((column, predicate))
        }
        _ => None,
    }
}
