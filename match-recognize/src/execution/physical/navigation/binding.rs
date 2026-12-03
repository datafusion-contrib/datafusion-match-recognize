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
    comparison_expr, comparison_type, membership, raw_column, typed_literal,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::ScalarValue;
use datafusion::functions::core::coalesce::CoalesceFunc;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr,
    Literal,
};
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_expr::utils::collect_columns;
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
    (source.index() < width).then_some(())?;
    Some(Neighbor {
        column: raw_column(raw, source)?,
        shift,
        default,
    })
}

/// Recognize `COALESCE(col, lit)` either directly as `ScalarFunctionExpr` or
/// after DataFusion simplifies it to `CASE WHEN col IS NOT NULL THEN col ELSE
/// lit END` (or the swapped `CASE WHEN col IS NULL THEN lit ELSE col END` form).
pub(super) fn coalesce_column_literal(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(&Column, &ScalarValue)> {
    if let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>()
        && func.fun().inner().is::<CoalesceFunc>()
        && func.args().len() == 2
        && let Some(col) = func.args()[0].downcast_ref::<Column>()
        && let Some(lit) = func.args()[1].downcast_ref::<Literal>()
    {
        return Some((col, lit.value()));
    }
    let case = expr.downcast_ref::<CaseExpr>()?;
    if case.expr().is_some() || case.when_then_expr().len() != 1 {
        return None;
    }
    let (when, then) = &case.when_then_expr()[0];
    let else_expr = case.else_expr()?;
    if let Some(not_null) = when.downcast_ref::<IsNotNullExpr>()
        && let Some(when_col) = not_null.arg().downcast_ref::<Column>()
        && let Some(then_col) = then.downcast_ref::<Column>()
        && when_col.index() == then_col.index()
        && let Some(lit) = else_expr.downcast_ref::<Literal>()
    {
        return Some((when_col, lit.value()));
    }
    if let Some(is_null) = when.downcast_ref::<IsNullExpr>()
        && let Some(when_col) = is_null.arg().downcast_ref::<Column>()
        && let Some(lit) = then.downcast_ref::<Literal>()
        && let Some(else_col) = else_expr.downcast_ref::<Column>()
        && when_col.index() == else_col.index()
    {
        return Some((when_col, lit.value()));
    }
    None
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

/// Under SQL three-valued logic, `(lhs op COALESCE(col, d)) IS TRUE` for a
/// strict comparison `op` is equivalent to `lhs op col` when `d` is NULL, and
/// `(lhs op col) OR (col IS NULL AND lhs op d)` when `d` is non-NULL. This
/// holds uniformly for nullable inputs, in-partition NULLs, and out-of-partition
/// `PREV`/`NEXT` edges.
pub(super) fn bind_coalesce_comparison(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &datafusion::arrow::datatypes::Schema,
) -> Option<StaticFormula> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    let (current, op, coalesced, default_lit) = if let Some(col) =
        binary.left().downcast_ref::<Column>()
        && let Some((c, lit)) = coalesce_column_literal(binary.right())
    {
        (col, *binary.op(), c, lit)
    } else if let Some(col) = binary.right().downcast_ref::<Column>()
        && let Some((c, lit)) = coalesce_column_literal(binary.left())
    {
        (col, binary.op().swap()?, c, lit)
    } else {
        return None;
    };
    if current.index() >= width || !is_strict_comparison(op) {
        return None;
    }
    let source = shifts
        .get(&coalesced.index())
        .map_or(coalesced, |(src, ..)| src);
    let ty = original.fields().get(current.index())?.data_type();
    comparison_type(ty)?;
    // COALESCE and CASE merge backing dictionary values, which can overflow
    // the key type even when both operands have the same dictionary type.
    // Keep that evaluation upstream to preserve its errors. comparison_type
    // already excludes the other merge-unsafe types (nested, Union, run-end).
    if matches!(ty, DataType::Dictionary(..))
        || ty != original.fields().get(source.index())?.data_type()
    {
        return None;
    }
    let default_value = if default_lit.is_null() {
        None
    } else {
        let value = typed_literal(ty, default_lit)?;
        StaticClassification::supports_comparison(op, &value).then_some(())?;
        Some(value)
    };
    let saved = raw.len();
    let current_col = raw_column(raw, current)?;
    let Some(neighbor) = bind_neighbor(coalesced, shifts, width, raw) else {
        raw.truncate(saved);
        return None;
    };
    let compare =
        StaticFormula::Atom(StaticAtom::Compare(current_col, op, neighbor.clone()));
    let Some(value) = default_value else {
        return Some(compare);
    };
    Some(StaticFormula::Or(
        Box::new(compare),
        Box::new(StaticFormula::And(
            Box::new(StaticFormula::Atom(StaticAtom::IsNull(neighbor, true))),
            Box::new(StaticFormula::Atom(StaticAtom::Literal(
                current_col,
                op,
                value,
            ))),
        )),
    ))
}

/// Reuse an already-projected non-target expression in `raw` (for example a CTE
/// cast like `CAST(o_totalprice AS Float64) AS p`) so flattening an outer
/// preparation projection neither duplicates the raw source column nor drops
/// down to `StaticRule::Expr`.
fn existing_raw_column(
    raw: &[ProjectionExpr],
    operand: &Arc<dyn PhysicalExpr>,
    width: usize,
    excluded: &HashSet<usize>,
) -> Option<usize> {
    if operand.is::<Literal>() || is_volatile(operand) {
        return None;
    }
    raw.iter().enumerate().position(|(i, e)| {
        !excluded.contains(&i)
            && e.expr.eq(operand)
            && collect_columns(&e.expr).iter().all(|c| c.index() < width)
    })
}

fn bind_null_atom(
    arg: &Arc<dyn PhysicalExpr>,
    null: bool,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &datafusion::arrow::datatypes::Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticAtom> {
    if let Some(lit) = arg.downcast_ref::<Literal>() {
        return Some(StaticAtom::Constant(lit.value().is_null() == null));
    }
    if let Some((col, lit)) = coalesce_column_literal(arg) {
        let valid_col = shifts.contains_key(&col.index()) || col.index() < width;
        let field = original.fields().get(col.index())?;
        if !valid_col || has_unsupported_merge_type(field.data_type()) {
            return None;
        }
        if !lit.is_null() {
            // Retain upstream evaluation even when the null test is constant.
            bind_neighbor(col, shifts, width, raw)?;
            return Some(StaticAtom::Constant(!null));
        }
        return Some(StaticAtom::IsNull(
            bind_neighbor(col, shifts, width, raw)?,
            null,
        ));
    }
    if let Some(col) = arg.downcast_ref::<Column>() {
        return Some(StaticAtom::IsNull(
            bind_neighbor(col, shifts, width, raw)?,
            null,
        ));
    }
    let column = existing_raw_column(raw, arg, width, excluded)?;
    Some(StaticAtom::IsNull(
        Neighbor {
            column,
            shift: 0,
            default: None,
        },
        null,
    ))
}

/// Strict SQL comparisons over non-nested columns or literals return NULL iff
/// either operand is NULL. Desugar `IS [NOT] NULL(a op b)` into a Boolean
/// formula over operand nullability so mixed programs can absorb shifted
/// nullable comparisons without materializing their window columns.
fn bind_strict_comparison_null_test(
    arg: &Arc<dyn PhysicalExpr>,
    null: bool,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &datafusion::arrow::datatypes::Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticFormula> {
    let binary = arg.downcast_ref::<BinaryExpr>()?;
    if !is_strict_comparison(*binary.op()) {
        return None;
    }
    let left_ty = binary.left().data_type(original).ok()?;
    let right_ty = binary.right().data_type(original).ok()?;
    if left_ty.is_nested() || right_ty.is_nested() {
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
    original: &datafusion::arrow::datatypes::Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticAtom> {
    let expr = membership(expr);
    let bind_current = |col: &Column, raw: &mut Vec<ProjectionExpr>| {
        (col.index() < width).then_some(())?;
        raw_column(raw, col)
    };
    Some(if let Some(lit) = expr.downcast_ref::<Literal>() {
        let ScalarValue::Boolean(value) = lit.value() else {
            return None;
        };
        StaticAtom::Constant(value.unwrap_or(false))
    } else if let Some(col) = expr.downcast_ref::<Column>() {
        if original.fields().get(col.index())?.data_type() != &DataType::Boolean {
            return None;
        }
        if col.index() < width {
            StaticAtom::Literal(
                raw_column(raw, col)?,
                Operator::Eq,
                ScalarValue::Boolean(Some(true)),
            )
        } else {
            let (source, ..) = shifts.get(&col.index())?;
            if original.fields().get(source.index())?.data_type() != &DataType::Boolean {
                return None;
            }
            let neighbor = bind_neighbor(col, shifts, width, raw)?;
            if neighbor.shift == 0 {
                StaticAtom::Literal(
                    neighbor.column,
                    Operator::Eq,
                    ScalarValue::Boolean(Some(true)),
                )
            } else {
                StaticAtom::NeighborLiteral(
                    neighbor,
                    Operator::Eq,
                    ScalarValue::Boolean(Some(true)),
                )
            }
        }
    } else if let Some(null) = expr.downcast_ref::<IsNullExpr>() {
        bind_null_atom(null.arg(), true, shifts, width, raw, original, excluded)?
    } else if let Some(null) = expr.downcast_ref::<IsNotNullExpr>() {
        bind_null_atom(null.arg(), false, shifts, width, raw, original, excluded)?
    } else if let Some((operand, op, lit)) = comparison_expr(expr)
        && let Some(col) = operand.downcast_ref::<Column>()
    {
        let ty = original.fields().get(col.index())?.data_type();
        let value = typed_literal(ty, lit)?;
        StaticClassification::supports_comparison(op, &value).then_some(())?;
        if col.index() < width {
            StaticAtom::Literal(raw_column(raw, col)?, op, value)
        } else {
            let (source, ..) = shifts.get(&col.index())?;
            if original.fields().get(source.index())?.data_type() != ty {
                return None;
            }
            let neighbor = bind_neighbor(col, shifts, width, raw)?;
            if neighbor.shift == 0 {
                StaticAtom::Literal(neighbor.column, op, value)
            } else {
                StaticAtom::NeighborLiteral(neighbor, op, value)
            }
        }
    } else if let Some((operand, op, lit)) = comparison_expr(expr)
        && let Some(column) = existing_raw_column(raw, operand, width, excluded)
    {
        let ty = raw[column].expr.data_type(original).ok()?;
        let value = typed_literal(&ty, lit)?;
        StaticClassification::supports_comparison(op, &value).then_some(())?;
        StaticAtom::Literal(column, op, value)
    } else if let Some(column) = existing_raw_column(raw, expr, width, excluded)
        && raw[column].expr.data_type(original).ok() == Some(DataType::Boolean)
    {
        StaticAtom::Literal(column, Operator::Eq, ScalarValue::Boolean(Some(true)))
    } else {
        let binary = expr.downcast_ref::<BinaryExpr>()?;
        let left = binary.left().downcast_ref::<Column>()?;
        let right = binary.right().downcast_ref::<Column>()?;
        let (current, op, shifted) = if left.index() < width {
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
        if ty != original.fields().get(source.index())?.data_type() {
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
    original: &datafusion::arrow::datatypes::Schema,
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
    if let Some(list) = expr.downcast_ref::<InListExpr>()
        && !list.negated()
        && !list.list().is_empty()
        && list.list().len() <= *budget
    {
        let mut formula = None;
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
            // NULL entries cannot make a positive membership formula TRUE.
            if literal.is_null() {
                continue;
            }
            *budget = budget.checked_sub(1)?;
            let comparison: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::clone(list.expr()),
                Operator::Eq,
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
                Some(acc) => StaticFormula::Or(Box::new(acc), Box::new(leaf)),
            });
        }
        // Never collapse an all-NULL IN list to `Constant(false)`: doing so
        // drops the probe column reference and lets upstream ProjectionPushdown
        // erase fallible or volatile expressions computing that column.
        return formula;
    }
    if let Some(null) = expr.downcast_ref::<IsNullExpr>() {
        let saved = raw.len();
        if let Some(formula) = bind_strict_comparison_null_test(
            null.arg(),
            true,
            shifts,
            width,
            raw,
            original,
            excluded,
        ) {
            return Some(formula);
        }
        raw.truncate(saved);
    }
    if let Some(null) = expr.downcast_ref::<IsNotNullExpr>() {
        let saved = raw.len();
        if let Some(formula) = bind_strict_comparison_null_test(
            null.arg(),
            false,
            shifts,
            width,
            raw,
            original,
            excluded,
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
    original: &datafusion::arrow::datatypes::Schema,
    excluded: &HashSet<usize>,
) -> Option<StaticRule> {
    let mut atom_raw = raw.clone();
    if let Some(atom) = bind_atom(expr, shifts, width, &mut atom_raw, original, excluded)
    {
        *raw = atom_raw;
        return Some(rule_from_atom(atom));
    }
    let unwrapped = membership(expr);
    let can_bind_formula = unwrapped
        .downcast_ref::<BinaryExpr>()
        .is_some_and(|binary| {
            matches!(binary.op(), Operator::And | Operator::Or)
                || is_strict_comparison(*binary.op())
        })
        || unwrapped.is::<InListExpr>()
        || unwrapped.is::<IsNullExpr>()
        || unwrapped.is::<IsNotNullExpr>();
    if can_bind_formula {
        let mut formula_raw = raw.clone();
        let mut budget = 32;
        if let Some(formula) = bind_formula(
            expr,
            shifts,
            width,
            &mut formula_raw,
            original,
            excluded,
            &mut budget,
        ) {
            *raw = formula_raw;
            return Some(match formula {
                StaticFormula::Atom(atom) => rule_from_atom(atom),
                formula => match column_formula(&formula) {
                    Some((column, predicate)) => {
                        StaticRule::ColumnFormula(column, predicate)
                    }
                    None => StaticRule::Formula(formula),
                },
            });
        }
    }
    expression_rule(expr, shifts, width, raw, original, false)
}

#[cfg(test)]
pub(super) fn bind_rule(
    expr: &Arc<dyn PhysicalExpr>,
    shifts: &ShiftMap,
    width: usize,
    raw: &mut Vec<ProjectionExpr>,
    original: &datafusion::arrow::datatypes::Schema,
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
