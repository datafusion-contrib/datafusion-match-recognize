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

//! Small borrowed values. Numeric errors occur only when an instruction is reached.
use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) enum PrimitiveError {
    TypeMismatch,
    Overflow,
}

impl From<PrimitiveError> for VmError {
    #[inline]
    fn from(err: PrimitiveError) -> Self {
        match err {
            PrimitiveError::TypeMismatch => Self::TypeMismatch,
            PrimitiveError::Overflow => Self::Overflow,
        }
    }
}

/// Compact primitive value kept in registers on the direct-row fast path.
#[derive(Debug, Clone, Copy)]
pub(super) enum PrimitiveValue {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

const _: () = assert!(size_of::<Result<PrimitiveValue, PrimitiveError>>() <= 16);

impl PrimitiveValue {
    pub(super) fn from_scalar(v: &ScalarValue) -> Option<Self> {
        use ScalarValue as S;
        if v.is_null() {
            return Some(Self::Null);
        }
        Some(match v {
            S::Boolean(Some(b)) => Self::Bool(*b),
            S::Int8(Some(n)) => Self::I64((*n).into()),
            S::Int16(Some(n)) => Self::I64((*n).into()),
            S::Int32(Some(n)) => Self::I64((*n).into()),
            S::Int64(Some(n)) => Self::I64(*n),
            S::UInt8(Some(n)) => Self::U64((*n).into()),
            S::UInt16(Some(n)) => Self::U64((*n).into()),
            S::UInt32(Some(n)) => Self::U64((*n).into()),
            S::UInt64(Some(n)) => Self::U64(*n),
            S::Float32(Some(f)) => Self::F32(*f),
            S::Float64(Some(f)) => Self::F64(*f),
            S::Decimal128(..) | S::Utf8(..) | S::LargeUtf8(..) | S::Utf8View(..) => {
                return None;
            }
            other => Self::I64(crate::core::vm::temporal_scalar_to_bits(other)? as i64),
        })
    }

    #[inline(always)]
    pub(super) fn into_value<'a>(self) -> Value<'a> {
        match self {
            Self::Null => Value::Null,
            Self::Bool(v) => Value::Bool(v),
            Self::I64(v) => Value::I64(v),
            Self::U64(v) => Value::U64(v),
            Self::F32(v) => Value::F32(v),
            Self::F64(v) => Value::F64(v),
        }
    }

    #[inline(always)]
    pub(super) fn truth(v: VmTriBool) -> Self {
        match v {
            VmTriBool::True => Self::Bool(true),
            VmTriBool::False => Self::Bool(false),
            VmTriBool::Unknown => Self::Null,
        }
    }

    #[inline(always)]
    pub(super) fn boolean(self) -> Result<VmTriBool, PrimitiveError> {
        match self {
            Self::Null => Ok(VmTriBool::Unknown),
            Self::Bool(true) => Ok(VmTriBool::True),
            Self::Bool(false) => Ok(VmTriBool::False),
            _ => Err(PrimitiveError::TypeMismatch),
        }
    }

    #[inline(always)]
    pub(super) fn word(word: u64, ty: VmScalarType) -> Result<Self, PrimitiveError> {
        use VmScalarType as T;
        Ok(match ty {
            T::Bool => Self::Bool(word != 0),
            T::UInt8 => Self::U64(word as u8 as u64),
            T::UInt16 => Self::U64(word as u16 as u64),
            T::UInt32 => Self::U64(word as u32 as u64),
            T::UInt64 => Self::U64(word),
            T::Float32 => Self::F32(f32::from_bits(word as u32)),
            T::Float64 => Self::F64(f64::from_bits(word)),
            T::Int8 => Self::I64(word as i8 as i64),
            T::Int16 => Self::I64(word as i16 as i64),
            T::Int32 | T::Date32 | T::Time32(_) => Self::I64(word as i32 as i64),
            T::Int64 => Self::I64(word as i64),
            ty if ty.is_temporal() => Self::I64(word as i64),
            _ => return Err(PrimitiveError::TypeMismatch),
        })
    }

    #[inline(always)]
    pub(super) fn cast(self, target: VmScalarType) -> Result<Self, PrimitiveError> {
        use VmScalarType as T;
        Ok(match (self, target) {
            (Self::Null, _) => Self::Null,
            (Self::I64(v), T::Float64) => Self::F64(v as f64),
            (Self::U64(v), T::Float64) => Self::F64(v as f64),
            (Self::F32(v), T::Float32) => Self::F32(v),
            (Self::F32(v), T::Float64) => Self::F64(f64::from(v)),
            (Self::F32(_), _) | (_, T::Float32) => {
                return Err(PrimitiveError::TypeMismatch);
            }
            (v, _) => v,
        })
    }

    #[inline(always)]
    pub(super) fn unary(
        self,
        op: VmUnaryOp,
        ty: VmScalarType,
    ) -> Result<Self, PrimitiveError> {
        Ok(match (self, op) {
            (Self::Null | Self::Bool(false), VmUnaryOp::IsTrue) => Self::Bool(false),
            (Self::Bool(true), VmUnaryOp::IsTrue) => Self::Bool(true),
            (Self::Null, _) => Self::Null,
            (Self::F64(v), VmUnaryOp::Abs) => Self::F64(v.abs()),
            (Self::F64(v), _) => Self::F64(-v),
            (Self::I64(v), VmUnaryOp::Abs) => {
                let n = v.checked_abs().ok_or(PrimitiveError::Overflow)?;
                Self::I64(check_signed_width(n, ty)?)
            }
            (Self::I64(v), _) => {
                // DataFusion's array NegativeExpr wraps at the declared width;
                // literal-only expressions use ScalarValue's checked negation.
                let n = if op == VmUnaryOp::CheckedNeg {
                    v.checked_neg().ok_or(PrimitiveError::Overflow)?
                } else {
                    v.wrapping_neg()
                };
                let narrowed = match ty {
                    VmScalarType::Int8 => n as i8 as i64,
                    VmScalarType::Int16 => n as i16 as i64,
                    VmScalarType::Int32 => n as i32 as i64,
                    _ => n,
                };
                if op == VmUnaryOp::CheckedNeg && narrowed != n {
                    return Err(PrimitiveError::Overflow);
                }
                Self::I64(narrowed)
            }
            _ => return Err(PrimitiveError::TypeMismatch),
        })
    }

    #[inline(always)]
    pub(super) fn compare_order(
        self,
        rhs: Self,
    ) -> Result<std::cmp::Ordering, PrimitiveError> {
        Ok(match (self, rhs) {
            (Self::I64(a), Self::I64(b)) => a.cmp(&b),
            // Pinned DataFusion uses totalOrder for NaNs, with signed zeros equal.
            (Self::F64(a), Self::F64(b)) => {
                let a = if a.to_bits() << 1 == 0 { 0.0 } else { a };
                let b = if b.to_bits() << 1 == 0 { 0.0 } else { b };
                a.total_cmp(&b)
            }
            (Self::U64(a), Self::U64(b)) => a.cmp(&b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(&b),
            (Self::F32(a), Self::F32(b)) => {
                let a = if a.to_bits() << 1 == 0 { 0.0 } else { a };
                let b = if b.to_bits() << 1 == 0 { 0.0 } else { b };
                a.total_cmp(&b)
            }
            _ => return Err(PrimitiveError::TypeMismatch),
        })
    }

    #[inline(always)]
    pub(super) fn binary(
        self,
        op: VmBinaryOp,
        ty: VmScalarType,
        rhs: Self,
    ) -> Result<Self, PrimitiveError> {
        use VmBinaryOp as O;
        match op {
            O::And => return Ok(Self::truth(self.boolean()?.and(rhs.boolean()?))),
            O::Or => return Ok(Self::truth(self.boolean()?.or(rhs.boolean()?))),
            _ => {}
        }
        if let Some(res) = eval_comparison(
            op,
            matches!(self, Self::Null),
            matches!(rhs, Self::Null),
            || self.compare_order(rhs),
        ) {
            return Ok(res?.map_or(Self::Null, Self::Bool));
        }
        macro_rules! wrapping {
            ($a:expr, $b:expr) => {
                match op {
                    O::Add => $a.wrapping_add($b),
                    O::Sub => $a.wrapping_sub($b),
                    O::Mul => $a.wrapping_mul($b),
                    _ => return Err(PrimitiveError::TypeMismatch),
                }
            };
        }
        Ok(match (self, rhs) {
            (Self::I64(a), Self::I64(b)) => Self::I64(match ty {
                // Pinned DataFusion BinaryExpr defaults to `fail_on_overflow = false`
                // and wraps integers at their declared width via Arrow `*_wrapping`
                // kernels; temporal (Duration/Timestamp) arithmetic remains checked.
                VmScalarType::Int8 => i64::from(wrapping!(a as i8, b as i8)),
                VmScalarType::Int16 => i64::from(wrapping!(a as i16, b as i16)),
                VmScalarType::Int32 => i64::from(wrapping!(a as i32, b as i32)),
                VmScalarType::Int64 => wrapping!(a, b),
                _ => {
                    let res = match op {
                        O::Add => a.checked_add(b),
                        O::Sub => a.checked_sub(b),
                        O::Mul => a.checked_mul(b),
                        _ => return Err(PrimitiveError::TypeMismatch),
                    }
                    .ok_or(PrimitiveError::Overflow)?;
                    check_signed_width(res, ty)?
                }
            }),
            (Self::F64(a), Self::F64(b)) => Self::F64(match op {
                O::Add => a + b,
                O::Sub => a - b,
                O::Mul => a * b,
                _ => return Err(PrimitiveError::TypeMismatch),
            }),
            (Self::U64(a), Self::U64(b)) => Self::U64(match ty {
                VmScalarType::UInt8 => u64::from(wrapping!(a as u8, b as u8)),
                VmScalarType::UInt16 => u64::from(wrapping!(a as u16, b as u16)),
                VmScalarType::UInt32 => u64::from(wrapping!(a as u32, b as u32)),
                VmScalarType::UInt64 => wrapping!(a, b),
                _ => return Err(PrimitiveError::TypeMismatch),
            }),
            _ => return Err(PrimitiveError::TypeMismatch),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Value<'a> {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    Decimal(i128, u8, i8),
    Str(&'a str),
}
impl<'a> Value<'a> {
    #[inline(always)]
    fn as_primitive(self) -> Option<PrimitiveValue> {
        Some(match self {
            Self::Null => PrimitiveValue::Null,
            Self::Bool(v) => PrimitiveValue::Bool(v),
            Self::I64(v) => PrimitiveValue::I64(v),
            Self::U64(v) => PrimitiveValue::U64(v),
            Self::F32(v) => PrimitiveValue::F32(v),
            Self::F64(v) => PrimitiveValue::F64(v),
            Self::Decimal(..) | Self::Str(_) => return None,
        })
    }
    #[inline]
    pub(super) fn truth(v: VmTriBool) -> Self {
        PrimitiveValue::truth(v).into_value()
    }
    #[inline]
    pub(super) fn boolean(self) -> Result<VmTriBool, VmError> {
        self.as_primitive()
            .ok_or(VmError::TypeMismatch)?
            .boolean()
            .map_err(VmError::from)
    }
    pub(super) fn owned<'b>(self) -> Result<Value<'b>, VmError> {
        if let Some(primitive) = self.as_primitive() {
            return Ok(primitive.into_value());
        }
        match self {
            Self::Decimal(v, p, s) => Ok(Value::Decimal(v, p, s)),
            _ => Err(VmError::TypeMismatch),
        }
    }
    pub(super) fn scalar(v: &'a ScalarValue) -> Result<Self, VmError> {
        use ScalarValue as S;
        if let Some(primitive) = PrimitiveValue::from_scalar(v) {
            return Ok(primitive.into_value());
        }
        Ok(match v {
            S::Decimal128(Some(v), p, s) => Self::Decimal(*v, *p, *s),
            S::Utf8(Some(v)) | S::LargeUtf8(Some(v)) | S::Utf8View(Some(v)) => {
                Self::Str(v)
            }
            _ => return Err(VmError::TypeMismatch),
        })
    }
    #[inline]
    pub(super) fn word(word: u64, ty: VmScalarType) -> Result<Self, VmError> {
        Ok(PrimitiveValue::word(word, ty)?.into_value())
    }
    // Narrowing casts validate coefficient precision; decimal arithmetic does not.
    pub(super) fn decimal(v: i128, p: u8, s: i8) -> Result<Self, VmError> {
        let bound = 10_i128.checked_pow(p.into()).ok_or(VmError::Overflow)?;
        if v <= -bound || v >= bound {
            return Err(VmError::Overflow);
        }
        Ok(Self::Decimal(v, p, s))
    }
    #[inline]
    pub(super) fn cast(self, target: VmScalarType) -> Result<Self, VmError> {
        use VmScalarType as T;
        if !matches!(target, T::Decimal128 { .. })
            && let Some(primitive) = self.as_primitive()
        {
            return Ok(primitive.cast(target)?.into_value());
        }
        Ok(match (self, target) {
            (Self::Null, _) => Self::Null,
            (Self::Decimal(v, _, s), T::Float64) => Self::F64(f64::from_bits(
                crate::execution::storage::bound_columns::decode_decimal128_to_f64_bits(
                    v, s,
                ),
            )),
            (Self::F64(v), T::Decimal128 { precision, scale }) => {
                let raw = datafusion::arrow::compute::float_to_decimal::<
                    datafusion::arrow::datatypes::Decimal128Type,
                >(v, precision, scale)
                .map_err(VmError::from)?;
                Self::Decimal(raw, precision, scale)
            }
            (Self::Decimal(v, _, s), T::Decimal128 { precision, scale }) => {
                let power = u32::try_from(i16::from(scale) - i16::from(s))
                    .map_err(|_| VmError::TypeMismatch)?;
                // Zero remains zero even when the scale multiplier exceeds i128.
                let v = if v == 0 {
                    0
                } else {
                    v.checked_mul(10_i128.checked_pow(power).ok_or(VmError::Overflow)?)
                        .ok_or(VmError::Overflow)?
                };
                Self::decimal(v, precision, scale)?
            }
            (_, T::Float32) => return Err(VmError::TypeMismatch),
            (v, _) => v,
        })
    }
    #[inline]
    pub(super) fn unary(self, op: VmUnaryOp, ty: VmScalarType) -> Result<Self, VmError> {
        if let Some(primitive) = self.as_primitive() {
            return Ok(primitive.unary(op, ty)?.into_value());
        }
        match (self, op) {
            (Self::Decimal(v, p, s), VmUnaryOp::Abs) => {
                // Pinned DataFusion ABS wraps even for Decimal128's i128::MIN.
                Ok(Self::Decimal(v.wrapping_abs(), p, s))
            }
            (Self::Decimal(v, p, s), _) => Ok(Self::Decimal(
                v.checked_neg().ok_or(VmError::Overflow)?,
                p,
                s,
            )),
            _ => Err(VmError::TypeMismatch),
        }
    }
    #[inline]
    fn compare_order(self, rhs: Self) -> Result<std::cmp::Ordering, VmError> {
        if let (Some(a), Some(b)) = (self.as_primitive(), rhs.as_primitive()) {
            return Ok(a.compare_order(b)?);
        }
        match (self, rhs) {
            (Self::Decimal(a, _, s), Self::Decimal(b, _, t)) if s == t => Ok(a.cmp(&b)),
            (Self::Str(a), Self::Str(b)) => Ok(a.cmp(b)),
            _ => Err(VmError::TypeMismatch),
        }
    }
    #[inline]
    pub(super) fn binary(
        self,
        op: VmBinaryOp,
        ty: VmScalarType,
        rhs: Self,
    ) -> Result<Self, VmError> {
        use VmBinaryOp as O;
        if matches!(op, O::Like | O::ILike) {
            if matches!(self, Self::Null) || matches!(rhs, Self::Null) {
                return Ok(Self::Null);
            }
            let (Self::Str(haystack), Self::Str(pattern)) = (self, rhs) else {
                return Err(VmError::TypeMismatch);
            };
            return eval_like(haystack, pattern, op == O::ILike).map(Self::Bool);
        }
        if matches!(op, O::AddInterval | O::SubInterval) {
            if matches!(self, Self::Null) || matches!(rhs, Self::Null) {
                return Ok(Self::Null);
            }
            let (Self::I64(a), Self::I64(b)) = (self, rhs) else {
                return Err(VmError::TypeMismatch);
            };
            return eval_temporal_interval(a, b, op, ty).map(Self::I64);
        }
        if let (Some(a), Some(b)) = (self.as_primitive(), rhs.as_primitive()) {
            return Ok(a.binary(op, ty, b)?.into_value());
        }
        if let Some(res) = eval_comparison(
            op,
            matches!(self, Self::Null),
            matches!(rhs, Self::Null),
            || self.compare_order(rhs),
        ) {
            return Ok(res?.map_or(Self::Null, Self::Bool));
        }
        let (Self::Decimal(a, _, s), Self::Decimal(b, _, t)) = (self, rhs) else {
            return Err(VmError::TypeMismatch);
        };
        let VmScalarType::Decimal128 { precision, scale } = ty else {
            return Err(VmError::TypeMismatch);
        };
        let (lhs, rhs) = if op == O::Mul {
            if i16::from(scale) != i16::from(s) + i16::from(t) {
                return Err(VmError::TypeMismatch);
            }
            (a, b)
        } else {
            if scale != s.max(t) {
                return Err(VmError::TypeMismatch);
            }
            (rescale_decimal(a, s, scale)?, rescale_decimal(b, t, scale)?)
        };
        let checked = match op {
            O::Add => lhs.checked_add(rhs),
            O::Sub => lhs.checked_sub(rhs),
            O::Mul => lhs.checked_mul(rhs),
            _ => return Err(VmError::TypeMismatch),
        }
        .ok_or(VmError::Overflow)?;
        // Arrow checks native overflow, but only attaches precision metadata.
        Ok(Self::Decimal(checked, precision, scale))
    }
}

#[inline(always)]
fn eval_comparison<E>(
    op: VmBinaryOp,
    lhs_null: bool,
    rhs_null: bool,
    compare: impl FnOnce() -> Result<std::cmp::Ordering, E>,
) -> Option<Result<Option<bool>, E>> {
    use VmBinaryOp as O;
    if matches!(op, O::IsDistinctFrom | O::IsNotDistinctFrom) {
        let eq = match (lhs_null, rhs_null) {
            (true, true) => true,
            (true, false) | (false, true) => false,
            (false, false) => match compare() {
                Ok(order) => order.is_eq(),
                Err(err) => return Some(Err(err)),
            },
        };
        return Some(Ok(Some(eq == (op == O::IsNotDistinctFrom))));
    }
    if lhs_null || rhs_null {
        return Some(Ok(None));
    }
    if matches!(op, O::Eq | O::Ne | O::Lt | O::Le | O::Gt | O::Ge) {
        return Some(compare().map(|o| {
            Some(match op {
                O::Eq => o.is_eq(),
                O::Ne => !o.is_eq(),
                O::Lt => o.is_lt(),
                O::Le => !o.is_gt(),
                O::Gt => o.is_gt(),
                O::Ge => !o.is_lt(),
                _ => unreachable!(),
            })
        }));
    }
    None
}

fn rescale_decimal(value: i128, from_scale: i8, to_scale: i8) -> Result<i128, VmError> {
    if from_scale == to_scale {
        return Ok(value);
    }
    let diff = u32::try_from(i16::from(to_scale) - i16::from(from_scale))
        .map_err(|_| VmError::TypeMismatch)?;
    let factor = 10_i128.checked_pow(diff).ok_or(VmError::Overflow)?;
    value.checked_mul(factor).ok_or(VmError::Overflow)
}

#[inline(always)]
fn check_signed_width(value: i64, ty: VmScalarType) -> Result<i64, PrimitiveError> {
    match ty {
        VmScalarType::Int8 => i8::try_from(value).map(i64::from),
        VmScalarType::Int16 => i16::try_from(value).map(i64::from),
        VmScalarType::Int32 | VmScalarType::Date32 => i32::try_from(value).map(i64::from),
        _ => Ok(value),
    }
    .map_err(|_| PrimitiveError::Overflow)
}

/// Strictly inside chrono's +/-262,000-year `NaiveDate` calendar bounds; dates
/// beyond this threshold (and non-midnight `Date64` values) delegate directly
/// to Arrow's calendar helpers on the cold path. Overflows return
/// `VmError::Overflow` so `transition_eval` replays the bound `PhysicalExpr`
/// and preserves Arrow's exact error message.
const SAFE_CALENDAR_DAYS: i64 = 90_000_000;

#[inline]
fn eval_temporal_interval(
    a: i64,
    b: i64,
    op: VmBinaryOp,
    ty: VmScalarType,
) -> Result<i64, VmError> {
    use datafusion::arrow::temporal_conversions::{
        MICROSECONDS_IN_DAY, MILLISECONDS_IN_DAY, SECONDS_IN_DAY,
    };

    let res = match op {
        VmBinaryOp::AddInterval => a.checked_add(b),
        VmBinaryOp::SubInterval => a.checked_sub(b),
        _ => return Err(VmError::TypeMismatch),
    }
    .ok_or(VmError::Overflow)?;

    let safe_limit = match ty {
        VmScalarType::Date32 => SAFE_CALENDAR_DAYS,
        VmScalarType::Date64 => {
            let safe = SAFE_CALENDAR_DAYS * MILLISECONDS_IN_DAY;
            if a % MILLISECONDS_IN_DAY == 0
                && (-safe..=safe).contains(&a)
                && (-safe..=safe).contains(&res)
            {
                return Ok(res);
            }
            return eval_temporal_interval_cold(a, b, res, op, ty);
        }
        VmScalarType::Timestamp {
            unit: TimeUnit::Second,
            timezone_aware: false,
        } => SAFE_CALENDAR_DAYS * SECONDS_IN_DAY,
        VmScalarType::Timestamp {
            unit: TimeUnit::Millisecond,
            timezone_aware: false,
        } => SAFE_CALENDAR_DAYS * MILLISECONDS_IN_DAY,
        VmScalarType::Timestamp {
            unit: TimeUnit::Microsecond,
            timezone_aware: false,
        } => SAFE_CALENDAR_DAYS * MICROSECONDS_IN_DAY,
        VmScalarType::Timestamp {
            unit: TimeUnit::Nanosecond,
            timezone_aware: false,
        } => return Ok(res),
        _ => return Err(VmError::TypeMismatch),
    };

    if (-safe_limit..=safe_limit).contains(&a)
        && (-safe_limit..=safe_limit).contains(&res)
    {
        return Ok(res);
    }
    eval_temporal_interval_cold(a, b, res, op, ty)
}

#[cold]
fn eval_temporal_interval_cold(
    a: i64,
    b: i64,
    res: i64,
    op: VmBinaryOp,
    ty: VmScalarType,
) -> Result<i64, VmError> {
    use datafusion::arrow::datatypes::{Date32Type, Date64Type, IntervalDayTime};
    use datafusion::arrow::temporal_conversions::{
        MILLISECONDS_IN_DAY, timestamp_ms_to_datetime, timestamp_s_to_datetime,
        timestamp_us_to_datetime,
    };

    match ty {
        VmScalarType::Date32 => {
            let valid = |d: i64| {
                i32::try_from(d)
                    .ok()
                    .and_then(Date32Type::to_naive_date_opt)
                    .is_some()
            };
            (valid(a) && valid(res))
                .then_some(res)
                .ok_or(VmError::Overflow)
        }
        VmScalarType::Date64 => {
            let days =
                i32::try_from(b / MILLISECONDS_IN_DAY).map_err(|_| VmError::Overflow)?;
            let iv = IntervalDayTime::new(days, 0);
            match op {
                VmBinaryOp::AddInterval => Date64Type::add_day_time_opt(a, iv),
                VmBinaryOp::SubInterval => Date64Type::subtract_day_time_opt(a, iv),
                _ => None,
            }
            .ok_or(VmError::Overflow)
        }
        VmScalarType::Timestamp {
            unit: TimeUnit::Second,
            timezone_aware: false,
        } => (timestamp_s_to_datetime(a).is_some()
            && timestamp_s_to_datetime(res).is_some())
        .then_some(res)
        .ok_or(VmError::Overflow),
        VmScalarType::Timestamp {
            unit: TimeUnit::Millisecond,
            timezone_aware: false,
        } => (timestamp_ms_to_datetime(a).is_some()
            && timestamp_ms_to_datetime(res).is_some())
        .then_some(res)
        .ok_or(VmError::Overflow),
        VmScalarType::Timestamp {
            unit: TimeUnit::Microsecond,
            timezone_aware: false,
        } => (timestamp_us_to_datetime(a).is_some()
            && timestamp_us_to_datetime(res).is_some())
        .then_some(res)
        .ok_or(VmError::Overflow),
        _ => Err(VmError::TypeMismatch),
    }
}

/// Patterns within this byte bound cannot trigger Arrow's regex size limit and
/// stay tightly bounded under two-pointer glob matching. Longer patterns (and
/// non-ASCII `ILIKE`, which requires Unicode case folding) delegate to Arrow's
/// `like`/`ilike` kernels to preserve exact semantics and errors.
const MAX_DIRECT_LIKE_PATTERN_BYTES: usize = 256;

#[inline]
pub(super) fn eval_like(
    haystack: &str,
    pattern: &str,
    case_insensitive: bool,
) -> Result<bool, VmError> {
    if pattern.len() > MAX_DIRECT_LIKE_PATTERN_BYTES {
        return eval_like_via_arrow(haystack, pattern, case_insensitive);
    }
    if !case_insensitive {
        return Ok(match_like_pattern::<false>(
            haystack.as_bytes(),
            pattern.as_bytes(),
        ));
    }
    if haystack.is_ascii() && pattern.is_ascii() {
        return Ok(match_like_pattern::<true>(
            haystack.as_bytes(),
            pattern.as_bytes(),
        ));
    }
    eval_like_via_arrow(haystack, pattern, true)
}

#[cold]
fn eval_like_via_arrow(
    haystack: &str,
    pattern: &str,
    case_insensitive: bool,
) -> Result<bool, VmError> {
    // Pass array-vs-array (`op_binary`) so dynamic ILIKE preserves Arrow's
    // `is_ascii = false` regex compilation semantics (e.g. `CompiledTooBig` on
    // huge wildcard-free ASCII patterns); admitted literal patterns were
    // already validated with a non-ASCII probe at compile time.
    let values = LargeStringArray::from(vec![haystack]);
    let patterns = LargeStringArray::from(vec![pattern]);
    let matches = if case_insensitive {
        datafusion::arrow::compute::ilike(&values, &patterns)
    } else {
        datafusion::arrow::compute::like(&values, &patterns)
    }?;
    Ok(matches.value(0))
}

#[inline]
fn utf8_char_width(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first < 0xE0 {
        2
    } else if first < 0xF0 {
        3
    } else {
        4
    }
}

/// Two-pointer SQL `LIKE` matcher operating directly on valid UTF-8 byte
/// slices. ASCII `%`, `_`, and `\` never occur as UTF-8 continuation bytes, and
/// advancing `_` and `%`-backtracking by full UTF-8 character widths keeps both
/// cursors on character boundaries whenever a wildcard is visited.
/// `IGNORE_CASE = true` is only invoked after verifying both slices are ASCII.
fn match_like_pattern<const IGNORE_CASE: bool>(h: &[u8], p: &[u8]) -> bool {
    let eq = |a: u8, b: u8| {
        if IGNORE_CASE {
            a.eq_ignore_ascii_case(&b)
        } else {
            a == b
        }
    };
    let char_step = |b: u8| {
        if IGNORE_CASE { 1 } else { utf8_char_width(b) }
    };
    let (mut hi, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_hi: usize = 0;

    while hi < h.len() {
        if pi < p.len() {
            match p[pi] {
                b'%' => {
                    while pi < p.len() && p[pi] == b'%' {
                        pi += 1;
                    }
                    if pi == p.len() {
                        return true;
                    }
                    star_pi = Some(pi);
                    star_hi = hi;
                    continue;
                }
                b'_' => {
                    hi += char_step(h[hi]);
                    pi += 1;
                    continue;
                }
                b'\\' => {
                    // Trailing '\' matches a literal '\', matching arrow-string.
                    let (expected, advance) = if pi + 1 < p.len() {
                        (p[pi + 1], 2)
                    } else {
                        (b'\\', 1)
                    };
                    if eq(h[hi], expected) {
                        hi += 1;
                        pi += advance;
                        continue;
                    }
                }
                expected => {
                    if eq(h[hi], expected) {
                        hi += 1;
                        pi += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(sp) = star_pi {
            star_hi += char_step(h[star_hi]);
            hi = star_hi;
            pi = sp;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'%' {
        pi += 1;
    }
    pi == p.len()
}
