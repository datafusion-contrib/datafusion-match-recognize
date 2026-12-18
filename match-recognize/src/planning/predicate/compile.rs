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

//! Bound source lookup and one-pass lowering with independent work/stack limits.
use super::*;
use datafusion::arrow::array::types::{
    Decimal128Type, Decimal256Type, DecimalType, validate_decimal_precision_and_scale,
};
use datafusion::arrow::datatypes::{DataType, Fields, TimeUnit};
use datafusion::arrow::error::ArrowError;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::binary::BinaryTypeCoercer;
use datafusion::logical_expr::{Expr, Operator};
use std::collections::HashMap;

pub fn validate_decimal_scalar_value(value: &ScalarValue) -> Result<(), ArrowError> {
    match value {
        ScalarValue::Decimal128(value, precision, scale) => {
            validate_decimal_precision_and_scale::<Decimal128Type>(*precision, *scale)?;
            if let Some(value) = value {
                Decimal128Type::validate_decimal_precision(*value, *precision, *scale)?;
            }
        }
        ScalarValue::Decimal256(value, precision, scale) => {
            validate_decimal_precision_and_scale::<Decimal256Type>(*precision, *scale)?;
            if let Some(value) = value {
                Decimal256Type::validate_decimal_precision(*value, *precision, *scale)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Source types remain distinct even when their runtime values share a word.
pub fn vm_scalar_type_from_data_type(ty: &DataType) -> Option<VmScalarType> {
    use VmScalarType as V;
    Some(match ty {
        DataType::Boolean => V::Bool,
        DataType::Int8 => V::Int8,
        DataType::Int16 => V::Int16,
        DataType::Int32 => V::Int32,
        DataType::Int64 => V::Int64,
        DataType::UInt8 => V::UInt8,
        DataType::UInt16 => V::UInt16,
        DataType::UInt32 => V::UInt32,
        DataType::UInt64 => V::UInt64,
        DataType::Float32 => V::Float32,
        DataType::Float64 => V::Float64,
        DataType::Utf8 => V::Utf8,
        DataType::LargeUtf8 => V::LargeUtf8,
        DataType::Utf8View => V::Utf8View,
        DataType::Date32 => V::Date32,
        DataType::Date64 => V::Date64,
        DataType::Time32(u @ (TimeUnit::Second | TimeUnit::Millisecond)) => V::Time32(*u),
        DataType::Time64(u @ (TimeUnit::Microsecond | TimeUnit::Nanosecond)) => {
            V::Time64(*u)
        }
        DataType::Duration(u) => V::Duration(*u),
        DataType::Timestamp(unit, zone) => V::Timestamp {
            unit: *unit,
            timezone_aware: zone.is_some(),
        },
        DataType::Decimal128(p, s) => {
            validate_decimal_precision_and_scale::<Decimal128Type>(*p, *s).ok()?;
            V::Decimal128 {
                precision: *p,
                scale: *s,
            }
        }
        _ => return None,
    })
}

/// Only row columns need a per-predicate index, assigned on first use.
/// A known but unsupported input rejects just the predicates that read it.
pub(crate) enum VmColumn {
    Row(VmScalarType),
    Bound(VmSourceRef),
    Unsupported,
}

#[derive(Default)]
pub struct VmCompileContext {
    pub(crate) columns: HashMap<String, VmColumn>,
    limits: PredicateProgramLimits,
}

impl VmCompileContext {
    pub(crate) fn from_fields(fields: &Fields) -> Self {
        let mut context = Self::default();
        for field in fields {
            // Binding by basename cannot distinguish qualified duplicates.
            context
                .columns
                .entry(field.name().clone())
                .and_modify(|column| *column = VmColumn::Unsupported)
                .or_insert_with(|| {
                    vm_scalar_type_from_data_type(field.data_type())
                        .map_or(VmColumn::Unsupported, VmColumn::Row)
                });
        }
        context
    }

    #[cfg(test)]
    pub fn with_program_limits(mut self, limits: PredicateProgramLimits) -> Self {
        self.limits = limits.bounded();
        self
    }
}

/// Admission always covers the complete expression, before binding any runtime state.
pub fn compile_direct_predicate(
    expr: &Expr,
    context: &VmCompileContext,
) -> Result<DirectPredicatePlan, VmCompileError> {
    let (mut size, mut literals) = (0, 0);
    // Iterative preflight bounds recursion and work even for hostile source trees.
    expr.apply(|e| {
        size += 1;
        literals += usize::from(matches!(e, Expr::Literal(..)));
        Ok(
            if size > context.limits.max_ir_nodes
                || literals > context.limits.max_constants
            {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            },
        )
    })
    .map_err(|_| VmCompileError::EmissionFailure)?;
    if size > context.limits.max_ir_nodes || literals > context.limits.max_constants {
        return Err(VmCompileError::ExpressionTooLarge);
    }
    let mut compiler = Compiler {
        context,
        nodes: vec![],
        rows: vec![],
    };
    let (root, ty, slots, work, _) = compiler.lower(expr)?;
    if ty != VmScalarType::Bool {
        return Err(VmCompileError::TypeResolutionFailure);
    }
    if work + 1 > context.limits.max_operations {
        return Err(VmCompileError::ProgramTooLarge);
    }
    if slots > context.limits.max_eval_stack {
        return Err(VmCompileError::StackDepthExceeded);
    }
    Ok(DirectPredicatePlan {
        nodes: compiler.nodes,
        root,
        row_columns: compiler.rows,
    })
}
/// DataFusion `PhysicalExpr` output shape (`ColumnarValue::Scalar` vs `Array`).
/// `Dynamic` covers expressions that may return either variant depending on
/// batch values or row count (such as `CASE` over mixed column/literal branches).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ColumnarKind {
    Scalar,
    Array,
    Dynamic,
}

// Node, exact type, peak live operands, work, DataFusion PhysicalExpr columnar shape.
type Value = (u16, VmScalarType, usize, usize, ColumnarKind);
struct Compiler<'a> {
    context: &'a VmCompileContext,
    nodes: Vec<PredicateNode>,
    rows: Vec<String>,
}
impl Compiler<'_> {
    fn lower(&mut self, expr: &Expr) -> Result<Value, VmCompileError> {
        use PredicateNode as N;
        use VmCompileError::*;
        use VmScalarType as T;
        let unsupported = UnsupportedNumericTypeCombination;
        let (node, ty, slots, work, kind) = match expr {
            Expr::Alias(a) => return self.lower(&a.expr),
            Expr::Literal(value, _) => {
                let ty = vm_scalar_type_from_data_type(&value.data_type())
                    .ok_or(UnsupportedSourceDomain)?;
                validate_decimal_scalar_value(value)
                    .map_err(|_| UnsupportedSourceDomain)?;
                (
                    N::Source(VmSourceRef::Literal(value.clone())),
                    ty,
                    1,
                    1,
                    ColumnarKind::Scalar,
                )
            }
            Expr::Column(c) => {
                let source = match self.context.columns.get(&c.name) {
                    None => return Err(BindingFailure),
                    Some(VmColumn::Unsupported) => return Err(UnsupportedSourceDomain),
                    Some(VmColumn::Bound(source)) => source.clone(),
                    Some(VmColumn::Row(ty)) => {
                        let id = self
                            .rows
                            .iter()
                            .position(|name| name == &c.name)
                            .unwrap_or_else(|| {
                                self.rows.push(c.name.clone());
                                self.rows.len() - 1
                            });
                        VmSourceRef::RowValue {
                            column_ref: u16::try_from(id).map_err(|_| ProgramTooLarge)?,
                            ty: *ty,
                        }
                    }
                };
                let ty = source.output_type();
                (N::Source(source), ty, 1, 1, ColumnarKind::Array)
            }
            // DataFusion simplifies 2-arg COALESCE(x, y) to
            // `CASE WHEN x IS NOT NULL THEN x ELSE y END`. Lower the shared
            // operand once, preserving short-circuit SQL error timing for `y`.
            Expr::Case(case)
                if case.expr.is_none()
                    && case.when_then_expr.len() == 1
                    && case.else_expr.is_some() =>
            {
                let (when, then) = &case.when_then_expr[0];
                if !matches!(when.as_ref(), Expr::IsNotNull(x) if x == then) {
                    return Err(EmissionFailure);
                }
                let else_expr = case.else_expr.as_deref().expect("checked above");
                self.lower_coalesce(then, else_expr, true)?
            }
            Expr::Not(e)
            | Expr::Negative(e)
            | Expr::IsNull(e)
            | Expr::IsNotNull(e)
            | Expr::Cast(datafusion::logical_expr::expr::Cast { expr: e, .. }) => {
                let (input, mut ty, slots, work, kind) = self.lower(e)?;
                let node = match expr {
                    Expr::IsNull(_) => {
                        ty = T::Bool;
                        N::IsNull { input }
                    }
                    Expr::IsNotNull(_) => {
                        ty = T::Bool;
                        N::IsNotNull { input }
                    }
                    Expr::Cast(c) => {
                        // Arrow identity casts preserve even out-of-precision decimals.
                        if ty.arrow_type() == *c.field.data_type() {
                            return Ok((input, ty, slots, work, kind));
                        }
                        let target = vm_scalar_type_from_data_type(c.field.data_type())
                            .ok_or(UnsupportedCast)?;
                        if !safe_cast(ty, target) {
                            return Err(UnsupportedCast);
                        }
                        ty = target;
                        N::Cast {
                            target_ty: ty,
                            input,
                        }
                    }
                    _ => {
                        let op = if matches!(expr, Expr::Not(_)) {
                            if ty != T::Bool {
                                return Err(unsupported);
                            }
                            VmUnaryOp::Not
                        } else {
                            match ty {
                                // Float negation never overflows.
                                T::Float64 => VmUnaryOp::Neg,
                                T::Int8
                                | T::Int16
                                | T::Int32
                                | T::Int64
                                | T::Decimal128 { .. } => match kind {
                                    ColumnarKind::Scalar => VmUnaryOp::CheckedNeg,
                                    ColumnarKind::Array => VmUnaryOp::Neg,
                                    ColumnarKind::Dynamic => return Err(EmissionFailure),
                                },
                                _ => return Err(unsupported),
                            }
                        };
                        N::Unary {
                            op,
                            out_ty: ty,
                            input,
                        }
                    }
                };
                (node, ty, slots, work + 1, kind)
            }
            Expr::BinaryExpr(b) => {
                if matches!(b.op, Operator::Plus | Operator::Minus)
                    && let Some((base_expr, interval_lit)) =
                        match (b.left.as_ref(), b.right.as_ref()) {
                            (lhs, Expr::Literal(lit, _))
                                if is_fixed_interval_literal(lit) =>
                            {
                                Some((lhs, lit))
                            }
                            (Expr::Literal(lit, _), rhs)
                                if b.op == Operator::Plus
                                    && is_fixed_interval_literal(lit) =>
                            {
                                Some((rhs, lit))
                            }
                            _ => None,
                        }
                {
                    let (left, l, ls, lw, lk) = self.lower(base_expr)?;
                    let delta = fixed_temporal_interval_delta(l, interval_lit)
                        .ok_or(unsupported)?;
                    if self.nodes.len() >= self.context.limits.max_ir_nodes {
                        return Err(ExpressionTooLarge);
                    }
                    let right = self.nodes.len() as u16;
                    self.nodes.push(N::Source(VmSourceRef::Literal(delta)));
                    let op = if b.op == Operator::Plus {
                        VmBinaryOp::AddInterval
                    } else {
                        VmBinaryOp::SubInterval
                    };
                    (
                        N::Binary {
                            op,
                            out_ty: l,
                            left,
                            right,
                        },
                        l,
                        ls.max(2),
                        lw + 2,
                        lk,
                    )
                } else {
                    let (left, l, ls, lw, lk) = self.lower(&b.left)?;
                    let (right, r, rs, rw, rk) = self.lower(&b.right)?;
                    let (op, out_ty) = binary_type(b.op, l, r).ok_or(unsupported)?;
                    (
                        N::Binary {
                            op,
                            out_ty,
                            left,
                            right,
                        },
                        out_ty,
                        ls.max(rs + 1),
                        lw + rw
                            + 1
                            + usize::from(matches!(op, VmBinaryOp::And | VmBinaryOp::Or)),
                        combine_binary_kind(lk, rk),
                    )
                }
            }
            Expr::Like(like) => {
                if like.escape_char.unwrap_or('\\') != '\\' {
                    return Err(EmissionFailure);
                }
                let (left, l, ls, lw, lk) = self.lower(&like.expr)?;
                let (right, r, rs, rw, rk) = self.lower(&like.pattern)?;
                if !l.is_string() || !r.is_string() {
                    return Err(unsupported);
                }
                // DataFusion evaluates scalar LIKE patterns via Arrow's
                // `op_scalar`, which compiles the pattern even when the LHS is
                // NULL. Verify any non-Array pattern (`Scalar` or `Dynamic`) up
                // front so NULL rows cannot mask a `CompiledTooBig` error;
                // dynamic patterns delegate to `PhysicalExpr`.
                if rk != ColumnarKind::Array {
                    let mut pattern_expr = like.pattern.as_ref();
                    loop {
                        match pattern_expr {
                            Expr::Alias(alias) => pattern_expr = alias.expr.as_ref(),
                            Expr::Cast(cast) => pattern_expr = cast.expr.as_ref(),
                            _ => break,
                        }
                    }
                    let safe_literal = match pattern_expr {
                        Expr::Literal(
                            ScalarValue::Null
                            | ScalarValue::Utf8(None)
                            | ScalarValue::LargeUtf8(None)
                            | ScalarValue::Utf8View(None),
                            _,
                        ) => true,
                        Expr::Literal(
                            ScalarValue::Utf8(Some(pat))
                            | ScalarValue::LargeUtf8(Some(pat))
                            | ScalarValue::Utf8View(Some(pat)),
                            _,
                        ) => crate::planning::expr_safety::like_pattern_is_safe(
                            pat,
                            like.case_insensitive,
                        ),
                        _ => false,
                    };
                    if !safe_literal {
                        return Err(EmissionFailure);
                    }
                }
                let op = if like.case_insensitive {
                    VmBinaryOp::ILike
                } else {
                    VmBinaryOp::Like
                };
                let out_ty = T::Bool;
                let binary = N::Binary {
                    op,
                    out_ty,
                    left,
                    right,
                };
                let kind = combine_binary_kind(lk, rk);
                if like.negated {
                    if self.nodes.len() >= self.context.limits.max_ir_nodes {
                        return Err(ExpressionTooLarge);
                    }
                    let like_id = self.nodes.len() as u16;
                    self.nodes.push(binary);
                    (
                        N::Unary {
                            op: VmUnaryOp::Not,
                            out_ty,
                            input: like_id,
                        },
                        out_ty,
                        ls.max(rs + 1),
                        lw + rw + 2,
                        kind,
                    )
                } else {
                    (binary, out_ty, ls.max(rs + 1), lw + rw + 1, kind)
                }
            }
            Expr::TryCast(_) => return Err(UnsupportedCast),
            Expr::ScalarFunction(func)
                if func.func == datafusion::functions::core::coalesce()
                    && func.args.len() == 2 =>
            {
                self.lower_coalesce(&func.args[0], &func.args[1], false)?
            }
            Expr::ScalarFunction(func)
                if func.func == datafusion::functions::math::abs()
                    && func.args.len() == 1 =>
            {
                let (input, ty, slots, work, kind) = self.lower(&func.args[0])?;
                if !matches!(
                    ty,
                    T::Int8
                        | T::Int16
                        | T::Int32
                        | T::Int64
                        | T::Float64
                        | T::Decimal128 { .. }
                ) {
                    return Err(unsupported);
                }
                // `AbsFunc` returns a 1-element `Array` for scalar input, which
                // `ScalarFunctionExpr` keeps as `Array` on 1-row batches and
                // unwraps to `Scalar` on larger batches.
                let out_kind = if kind == ColumnarKind::Array {
                    ColumnarKind::Array
                } else {
                    ColumnarKind::Dynamic
                };
                (
                    N::Unary {
                        op: VmUnaryOp::Abs,
                        out_ty: ty,
                        input,
                    },
                    ty,
                    slots,
                    work + 1,
                    out_kind,
                )
            }
            Expr::ScalarFunction(_) => return Err(UnsupportedFunctionSignature),
            _ => return Err(EmissionFailure),
        };
        if self.nodes.len() >= self.context.limits.max_ir_nodes {
            return Err(ExpressionTooLarge);
        }
        let id = self.nodes.len() as u16;
        self.nodes.push(node);
        Ok((id, ty, slots, work, kind))
    }

    fn lower_coalesce(
        &mut self,
        first: &Expr,
        second: &Expr,
        from_case: bool,
    ) -> Result<(PredicateNode, VmScalarType, usize, usize, ColumnarKind), VmCompileError>
    {
        use PredicateNode as N;
        use VmScalarType as T;

        // Fast path for COALESCE(boolean, false) -> IsTrue(first).
        if matches!(second, Expr::Literal(ScalarValue::Boolean(Some(false)), _)) {
            let (input, ty, slots, work, lk) = self.lower(first)?;
            if ty != T::Bool {
                return Err(VmCompileError::UnsupportedFunctionSignature);
            }
            let kind = coalesce_columnar_kind(
                from_case,
                first,
                second,
                lk,
                ColumnarKind::Scalar,
            );
            return Ok((
                N::Unary {
                    op: VmUnaryOp::IsTrue,
                    out_ty: T::Bool,
                    input,
                },
                T::Bool,
                slots,
                work + 1,
                kind,
            ));
        }

        let (left, l, ls, lw, lk) = self.lower(first)?;
        let (right, r, rs, rw, rk) = self.lower(second)?;
        let out_ty = coalesce_scalar_type(l, r)
            .ok_or(VmCompileError::UnsupportedFunctionSignature)?;
        let kind = coalesce_columnar_kind(from_case, first, second, lk, rk);
        Ok((
            N::Coalesce { left, right },
            out_ty,
            ls.max(rs),
            lw + rw + 2,
            kind,
        ))
    }
}

fn strip_aliases(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn combine_binary_kind(left: ColumnarKind, right: ColumnarKind) -> ColumnarKind {
    use ColumnarKind::{Array, Dynamic, Scalar};
    match (left, right) {
        (Scalar, Scalar) => Scalar,
        (Array, _) | (_, Array) => Array,
        _ => Dynamic,
    }
}

fn coalesce_columnar_kind(
    from_case: bool,
    first: &Expr,
    second: &Expr,
    left: ColumnarKind,
    right: ColumnarKind,
) -> ColumnarKind {
    use ColumnarKind::{Array, Dynamic, Scalar};
    if from_case {
        match (left, right) {
            (Array, Array) => Array,
            // DataFusion's `CaseExpr` selects `EvalMethod::ScalarOrScalar`
            // (always returning `ColumnarValue::Array`) only when both branches
            // lower to `Literal` and `else_expr` is non-null (`CaseExpr::try_new`
            // normalizes a null-literal `else_expr` to `None`, falling back to
            // `ExpressionOrExpression`).
            (Scalar, Scalar)
                if matches!(strip_aliases(first), Expr::Literal(..))
                    && matches!(strip_aliases(second), Expr::Literal(v, _) if !v.is_null()) =>
            {
                Array
            }
            _ => Dynamic,
        }
    } else {
        match (left, right) {
            (Scalar, Scalar) => Scalar,
            (Array, Array) => Array,
            _ => Dynamic,
        }
    }
}

fn is_fixed_interval_literal(value: &ScalarValue) -> bool {
    matches!(
        value,
        ScalarValue::IntervalMonthDayNano(_) | ScalarValue::IntervalDayTime(_)
    )
}

/// Convert a month-free interval literal whose sub-unit remainder is zero into
/// native ticks for `Date32`, `Date64`, or any naive `Timestamp(unit, None)`.
///
/// Runtime `AddInterval` / `SubInterval` enforces Arrow/chrono calendar bounds
/// (and `Date64` midnight normalization) so behavior matches Arrow kernels.
fn fixed_temporal_interval_delta(
    target: VmScalarType,
    interval: &ScalarValue,
) -> Option<ScalarValue> {
    use datafusion::arrow::temporal_conversions::{
        MICROSECONDS_IN_DAY, MILLISECONDS_IN_DAY, NANOSECONDS_IN_DAY, SECONDS_IN_DAY,
    };

    let (days, nanos) = match interval {
        ScalarValue::IntervalMonthDayNano(None) | ScalarValue::IntervalDayTime(None) => {
            return Some(match target {
                VmScalarType::Date32 => ScalarValue::Date32(None),
                VmScalarType::Date64 => ScalarValue::Date64(None),
                VmScalarType::Timestamp {
                    unit: TimeUnit::Second,
                    timezone_aware: false,
                } => ScalarValue::TimestampSecond(None, None),
                VmScalarType::Timestamp {
                    unit: TimeUnit::Millisecond,
                    timezone_aware: false,
                } => ScalarValue::TimestampMillisecond(None, None),
                VmScalarType::Timestamp {
                    unit: TimeUnit::Microsecond,
                    timezone_aware: false,
                } => ScalarValue::TimestampMicrosecond(None, None),
                VmScalarType::Timestamp {
                    unit: TimeUnit::Nanosecond,
                    timezone_aware: false,
                } => ScalarValue::TimestampNanosecond(None, None),
                _ => return None,
            });
        }
        ScalarValue::IntervalMonthDayNano(Some(iv))
            if iv.months == 0
                && ((iv.days >= 0 && iv.nanoseconds >= 0)
                    || (iv.days <= 0 && iv.nanoseconds <= 0)) =>
        {
            (iv.days, iv.nanoseconds)
        }
        ScalarValue::IntervalDayTime(Some(iv))
            if (iv.days >= 0 && iv.milliseconds >= 0)
                || (iv.days <= 0 && iv.milliseconds <= 0) =>
        {
            (iv.days, i64::from(iv.milliseconds).checked_mul(1_000_000)?)
        }
        _ => return None,
    };

    let scaled_ticks = |ticks_per_day: i64, nanos_per_tick: i64| -> Option<i64> {
        if nanos % nanos_per_tick != 0 {
            return None;
        }
        i64::from(days)
            .checked_mul(ticks_per_day)?
            .checked_add(nanos / nanos_per_tick)
    };

    match target {
        VmScalarType::Date32 if nanos == 0 => Some(ScalarValue::Date32(Some(days))),
        VmScalarType::Date64 if nanos == 0 => Some(ScalarValue::Date64(Some(
            i64::from(days).checked_mul(MILLISECONDS_IN_DAY)?,
        ))),
        VmScalarType::Timestamp {
            unit: TimeUnit::Second,
            timezone_aware: false,
        } => Some(ScalarValue::TimestampSecond(
            Some(scaled_ticks(SECONDS_IN_DAY, 1_000_000_000)?),
            None,
        )),
        VmScalarType::Timestamp {
            unit: TimeUnit::Millisecond,
            timezone_aware: false,
        } => Some(ScalarValue::TimestampMillisecond(
            Some(scaled_ticks(MILLISECONDS_IN_DAY, 1_000_000)?),
            None,
        )),
        VmScalarType::Timestamp {
            unit: TimeUnit::Microsecond,
            timezone_aware: false,
        } => Some(ScalarValue::TimestampMicrosecond(
            Some(scaled_ticks(MICROSECONDS_IN_DAY, 1_000)?),
            None,
        )),
        VmScalarType::Timestamp {
            unit: TimeUnit::Nanosecond,
            timezone_aware: false,
        } => Some(ScalarValue::TimestampNanosecond(
            Some(scaled_ticks(NANOSECONDS_IN_DAY, 1)?),
            None,
        )),
        _ => None,
    }
}

fn signed_rank(t: VmScalarType) -> Option<u8> {
    use VmScalarType as T;
    match t {
        T::Int8 => Some(0),
        T::Int16 => Some(1),
        T::Int32 => Some(2),
        T::Int64 => Some(3),
        _ => None,
    }
}

fn unsigned_rank(t: VmScalarType) -> Option<u8> {
    use VmScalarType as T;
    match t {
        T::UInt8 => Some(0),
        T::UInt16 => Some(1),
        T::UInt32 => Some(2),
        T::UInt64 => Some(3),
        _ => None,
    }
}

fn widen_signed(a: VmScalarType, b: VmScalarType) -> Option<VmScalarType> {
    let (ra, rb) = (signed_rank(a)?, signed_rank(b)?);
    Some(if ra >= rb { a } else { b })
}

fn widen_unsigned(a: VmScalarType, b: VmScalarType) -> Option<VmScalarType> {
    let (ra, rb) = (unsigned_rank(a)?, unsigned_rank(b)?);
    Some(if ra >= rb { a } else { b })
}

fn coalesce_scalar_type(a: VmScalarType, b: VmScalarType) -> Option<VmScalarType> {
    use VmScalarType as T;
    if a == b {
        return Some(a);
    }
    if let (
        T::Decimal128 {
            precision: p1,
            scale: s1,
        },
        T::Decimal128 {
            precision: p2,
            scale: s2,
        },
    ) = (a, b)
        && s1 == s2
    {
        return Some(T::Decimal128 {
            precision: p1.max(p2),
            scale: s1,
        });
    }
    if let Some(widened) = widen_signed(a, b).or_else(|| widen_unsigned(a, b)) {
        return Some(widened);
    }
    if a.is_string() && b.is_string() {
        return Some(a);
    }
    None
}

fn safe_cast(a: VmScalarType, b: VmScalarType) -> bool {
    use VmScalarType::*;
    a == b
        || signed_rank(a)
            .zip(signed_rank(b))
            .is_some_and(|(ra, rb)| ra <= rb)
        || unsigned_rank(a)
            .zip(unsigned_rank(b))
            .is_some_and(|(ra, rb)| ra <= rb)
        || matches!((a, b), (Utf8, LargeUtf8 | Utf8View) | (Utf8View, LargeUtf8))
        || matches!(
            (a, b),
            (
                Int8 | Int16
                    | Int32
                    | Int64
                    | UInt8
                    | UInt16
                    | UInt32
                    | UInt64
                    | Float32
                    | Decimal128 { .. },
                Float64
            ) | (Float64, Decimal128 { .. })
        )
        || matches!((a,b),(Decimal128 {scale:a,..},Decimal128 {scale:b,..}) if b>=a && i16::from(b) - i16::from(a) <= 38)
}
fn binary_type(
    op: Operator,
    a: VmScalarType,
    b: VmScalarType,
) -> Option<(VmBinaryOp, VmScalarType)> {
    use VmBinaryOp as O;
    use VmScalarType as T;
    let cmp = match op {
        Operator::Eq => Some(O::Eq),
        Operator::NotEq => Some(O::Ne),
        Operator::Lt => Some(O::Lt),
        Operator::LtEq => Some(O::Le),
        Operator::Gt => Some(O::Gt),
        Operator::GtEq => Some(O::Ge),
        Operator::IsDistinctFrom => Some(O::IsDistinctFrom),
        Operator::IsNotDistinctFrom => Some(O::IsNotDistinctFrom),
        _ => None,
    };
    let same_decimal =
        matches!((a,b),(T::Decimal128 {scale:a,..},T::Decimal128 {scale:b,..}) if a==b);
    if let Some(cmp) = cmp {
        let same = a == b
            || same_decimal
            || (signed_rank(a).is_some() && signed_rank(b).is_some())
            || (unsigned_rank(a).is_some() && unsigned_rank(b).is_some());
        if (same && !a.is_string()) || (a.is_string() && b.is_string()) {
            return Some((cmp, T::Bool));
        }
        return None;
    }
    if a == T::Bool && b == T::Bool {
        return match op {
            Operator::And => Some((O::And, T::Bool)),
            Operator::Or => Some((O::Or, T::Bool)),
            _ => None,
        };
    }
    let binary = match op {
        Operator::Plus => O::Add,
        Operator::Minus => O::Sub,
        Operator::Multiply => O::Mul,
        _ => return None,
    };
    if let Some(widened) = widen_signed(a, b).or_else(|| widen_unsigned(a, b)) {
        return Some((binary, widened));
    }
    if a == b && a == T::Float64 {
        return Some((binary, a));
    }
    if binary != O::Mul {
        match (a, b, binary) {
            (T::Duration(u1), T::Duration(u2), _) if u1 == u2 => {
                return Some((binary, T::Duration(u1)));
            }
            (
                T::Timestamp {
                    unit: u1,
                    timezone_aware: false,
                },
                T::Timestamp {
                    unit: u2,
                    timezone_aware: false,
                },
                O::Sub,
            ) if u1 == u2 => {
                return Some((O::Sub, T::Duration(u1)));
            }
            (
                ts @ T::Timestamp {
                    unit: u1,
                    timezone_aware: false,
                },
                T::Duration(u2),
                _,
            ) if u1 == u2 => {
                return Some((binary, ts));
            }
            (
                T::Duration(u1),
                ts @ T::Timestamp {
                    unit: u2,
                    timezone_aware: false,
                },
                O::Add,
            ) if u1 == u2 => {
                return Some((O::Add, ts));
            }
            _ => {}
        }
    }
    if let (T::Decimal128 { scale: s1, .. }, T::Decimal128 { scale: s2, .. }) = (a, b) {
        let result = BinaryTypeCoercer::new(&a.arrow_type(), &op, &b.arrow_type())
            .get_result_type()
            .ok()?;
        let result = vm_scalar_type_from_data_type(&result)?;
        let T::Decimal128 { scale: s_out, .. } = result else {
            return None;
        };
        if binary == O::Mul {
            if i16::from(s_out) != i16::from(s1) + i16::from(s2) {
                return None;
            }
        } else if s_out != s1.max(s2) {
            // Precision-capped additions/subtractions that reduce output scale require
            // rounding; leave them on Arrow's evaluator.
            return None;
        }
        return Some((binary, result));
    }
    None
}
