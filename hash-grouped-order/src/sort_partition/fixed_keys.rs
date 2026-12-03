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

//! Fixed-width sortable key storage, bit-packing, extraction, and small-scratch sorting.

use std::marker::PhantomData;
use std::time::Instant;

use super::{RowRef, SortOutcome};
use crate::config::CooperativeBudget;
use crate::stream::maybe_yield;

use datafusion::arrow::array::{Array, ArrayRef, PrimitiveArray};
use datafusion::arrow::buffer::{NullBuffer, ScalarBuffer};
use datafusion::arrow::datatypes::{
    ArrowNativeType, ArrowPrimitiveType, DataType, Date32Type, Date64Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, Time32MillisecondType, Time32SecondType, Time64MicrosecondType,
    Time64NanosecondType, TimeUnit, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type,
};
use datafusion::common::{Result, internal_err};

/// Supported specialized single-column `ORDER BY` dispatch modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SingleColumnKind {
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Decimal128,
    Utf8,
    LargeUtf8,
    Utf8View,
    Binary,
    LargeBinary,
    BinaryView,
}

impl SingleColumnKind {
    pub(super) fn from_data_type(dt: &DataType) -> Option<Self> {
        match dt {
            DataType::UInt8 => Some(Self::U8),
            DataType::UInt16 => Some(Self::U16),
            DataType::UInt32 => Some(Self::U32),
            DataType::UInt64 => Some(Self::U64),
            DataType::Int8 => Some(Self::I8),
            DataType::Int16 => Some(Self::I16),
            DataType::Int32
            | DataType::Date32
            | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond) => {
                Some(Self::I32)
            }
            DataType::Int64
            | DataType::Date64
            | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
            | DataType::Timestamp(
                TimeUnit::Second
                | TimeUnit::Millisecond
                | TimeUnit::Microsecond
                | TimeUnit::Nanosecond,
                _,
            )
            | DataType::Duration(
                TimeUnit::Second
                | TimeUnit::Millisecond
                | TimeUnit::Microsecond
                | TimeUnit::Nanosecond,
            ) => Some(Self::I64),
            DataType::Float32 => Some(Self::F32),
            DataType::Float64 => Some(Self::F64),
            DataType::Decimal128(_, _) => Some(Self::Decimal128),
            DataType::Utf8 => Some(Self::Utf8),
            DataType::LargeUtf8 => Some(Self::LargeUtf8),
            DataType::Utf8View => Some(Self::Utf8View),
            DataType::Binary => Some(Self::Binary),
            DataType::LargeBinary => Some(Self::LargeBinary),
            DataType::BinaryView => Some(Self::BinaryView),
            _ => None,
        }
    }

    /// Returns `(bit_width, bit_mask)` for <=64-bit fixed-width primitive/temporal
    /// columns that can be directly extracted into zero-copy `ScalarBuffer` slices.
    pub(super) const fn fixed_width(self) -> Option<(u32, u64)> {
        match self {
            Self::U8 | Self::I8 => Some((8, 0xFF)),
            Self::U16 | Self::I16 => Some((16, 0xFFFF)),
            Self::U32 | Self::I32 | Self::F32 => Some((32, 0xFFFF_FFFF)),
            Self::U64 | Self::I64 | Self::F64 => Some((64, u64::MAX)),
            Self::Decimal128
            | Self::Utf8
            | Self::LargeUtf8
            | Self::Utf8View
            | Self::Binary
            | Self::LargeBinary
            | Self::BinaryView => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct FixedColSpec {
    pub(super) kind: SingleColumnKind,
    pub(super) width: u32,
    pub(super) flip: u64,
    pub(super) null_rank: u8,
    pub(super) valid_rank: u8,
    /// Bit shift within a packed `u128` key (used only when `total_bits <= 128`).
    pub(super) u128_shift: u32,
}

/// Storage abstraction unifying single-batch slice access (`BatchFixedCol`) and
/// multi-batch prepared `ScalarBuffer` handles (`PreparedFixedCol`).
pub(super) trait FixedStorage {
    type Buf<T: ArrowNativeType>;
    type Nulls;
    type Pos: Copy;
    fn get<T: ArrowNativeType>(buf: &Self::Buf<T>, pos: Self::Pos) -> T;
    fn is_valid(nulls: &Self::Nulls, pos: Self::Pos) -> bool;
}

pub(super) struct SliceStorage<'a>(PhantomData<&'a ()>);
impl<'a> FixedStorage for SliceStorage<'a> {
    type Buf<T: ArrowNativeType> = &'a [T];
    type Nulls = Option<&'a NullBuffer>;
    type Pos = usize;
    #[inline(always)]
    fn get<T: ArrowNativeType>(buf: &&'a [T], row: usize) -> T {
        buf[row]
    }
    #[inline(always)]
    fn is_valid(nulls: &Option<&'a NullBuffer>, row: usize) -> bool {
        nulls.is_none_or(|nb| nb.is_valid(row))
    }
}

pub(super) struct PreparedStorage;
impl FixedStorage for PreparedStorage {
    type Buf<T: ArrowNativeType> = Vec<ScalarBuffer<T>>;
    type Nulls = Vec<Option<NullBuffer>>;
    type Pos = (usize, usize);
    #[inline(always)]
    fn get<T: ArrowNativeType>(
        buf: &Vec<ScalarBuffer<T>>,
        (batch, row): (usize, usize),
    ) -> T {
        buf[batch][row]
    }
    #[inline(always)]
    fn is_valid(nulls: &Vec<Option<NullBuffer>>, (batch, row): (usize, usize)) -> bool {
        nulls[batch].as_ref().is_none_or(|nb| nb.is_valid(row))
    }
}

/// Fixed-width primitive values parameterized by storage (`&[T]` or `Vec<ScalarBuffer<T>>`).
pub(super) enum FixedValues<S: FixedStorage> {
    U8(S::Buf<u8>),
    U16(S::Buf<u16>),
    U32(S::Buf<u32>),
    U64(S::Buf<u64>),
    I8(S::Buf<i8>),
    I16(S::Buf<i16>),
    I32(S::Buf<i32>),
    I64(S::Buf<i64>),
    F32(S::Buf<f32>),
    F64(S::Buf<f64>),
}

pub(super) struct FixedCol<S: FixedStorage> {
    pub(super) values: FixedValues<S>,
    pub(super) nulls: S::Nulls,
    /// Whether any batch in this column has nulls.
    pub(super) has_nulls: bool,
}

pub(super) type BatchFixedCol<'a> = FixedCol<SliceStorage<'a>>;
pub(super) type PreparedFixedCol = FixedCol<PreparedStorage>;

/// Dispatch a <=64-bit Arrow primitive/temporal `DataType` to its exact
/// `ArrowPrimitiveType` and corresponding `FixedValues` variant.
macro_rules! dispatch_fixed_data_type {
    ($dt:expr, $on:ident) => {
        match $dt {
            DataType::UInt8 => $on!(UInt8Type, U8),
            DataType::UInt16 => $on!(UInt16Type, U16),
            DataType::UInt32 => $on!(UInt32Type, U32),
            DataType::UInt64 => $on!(UInt64Type, U64),
            DataType::Int8 => $on!(Int8Type, I8),
            DataType::Int16 => $on!(Int16Type, I16),
            DataType::Int32 => $on!(Int32Type, I32),
            DataType::Int64 => $on!(Int64Type, I64),
            DataType::Float32 => $on!(Float32Type, F32),
            DataType::Float64 => $on!(Float64Type, F64),
            DataType::Date32 => $on!(Date32Type, I32),
            DataType::Date64 => $on!(Date64Type, I64),
            DataType::Time32(TimeUnit::Second) => $on!(Time32SecondType, I32),
            DataType::Time32(TimeUnit::Millisecond) => $on!(Time32MillisecondType, I32),
            DataType::Time64(TimeUnit::Microsecond) => $on!(Time64MicrosecondType, I64),
            DataType::Time64(TimeUnit::Nanosecond) => $on!(Time64NanosecondType, I64),
            DataType::Timestamp(TimeUnit::Second, _) => $on!(TimestampSecondType, I64),
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                $on!(TimestampMillisecondType, I64)
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                $on!(TimestampMicrosecondType, I64)
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                $on!(TimestampNanosecondType, I64)
            }
            DataType::Duration(TimeUnit::Second) => $on!(DurationSecondType, I64),
            DataType::Duration(TimeUnit::Millisecond) => {
                $on!(DurationMillisecondType, I64)
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                $on!(DurationMicrosecondType, I64)
            }
            DataType::Duration(TimeUnit::Nanosecond) => $on!(DurationNanosecondType, I64),
            _ => internal_err!(
                "HashGroupedOrder expected fixed-width primitive/temporal column"
            ),
        }
    };
}

pub(super) fn cap_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

pub(super) fn checked_scratch_bytes(rows: usize, elem_bytes: usize) -> Result<usize> {
    rows.checked_mul(elem_bytes).ok_or_else(|| {
        datafusion::common::DataFusionError::ResourcesExhausted(
            "HashGroupedOrder sort scratch size overflow".to_string(),
        )
    })
}

impl<S: FixedStorage> FixedCol<S> {
    #[inline(always)]
    pub(super) fn is_valid(&self, pos: S::Pos) -> bool {
        S::is_valid(&self.nulls, pos)
    }

    #[inline(always)]
    pub(super) fn sortable_key(&self, pos: S::Pos, flip: u64) -> u64 {
        let raw = match &self.values {
            FixedValues::U8(b) => u64::from(S::get(b, pos)),
            FixedValues::U16(b) => u64::from(S::get(b, pos)),
            FixedValues::U32(b) => u64::from(S::get(b, pos)),
            FixedValues::U64(b) => S::get(b, pos),
            FixedValues::I8(b) => u64::from((S::get(b, pos) as u8) ^ 0x80),
            FixedValues::I16(b) => u64::from((S::get(b, pos) as u16) ^ 0x8000),
            FixedValues::I32(b) => u64::from((S::get(b, pos) as u32) ^ 0x8000_0000),
            FixedValues::I64(b) => i64_to_sortable_u64(S::get(b, pos)),
            FixedValues::F32(b) => u64::from(f32_to_sortable_u32(S::get(b, pos))),
            FixedValues::F64(b) => f64_to_sortable_u64(S::get(b, pos)),
        };
        raw ^ flip
    }
}

impl<'a> FixedCol<SliceStorage<'a>> {
    pub(super) fn try_from_array(
        kind: SingleColumnKind,
        arr: &'a ArrayRef,
    ) -> Result<Self> {
        if SingleColumnKind::from_data_type(arr.data_type()) != Some(kind) {
            return internal_err!("HashGroupedOrder batch key downcast failed");
        }
        fn downcast<'b, T: ArrowPrimitiveType>(
            arr: &'b ArrayRef,
            wrap: impl FnOnce(&'b [T::Native]) -> FixedValues<SliceStorage<'b>>,
        ) -> Result<BatchFixedCol<'b>> {
            let prim = arr
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "HashGroupedOrder batch key downcast failed"
                    )
                })?;
            let nulls = (prim.null_count() > 0).then(|| prim.nulls()).flatten();
            Ok(FixedCol {
                values: wrap(prim.values().as_ref()),
                has_nulls: nulls.is_some(),
                nulls,
            })
        }
        macro_rules! load {
            ($ty:ty, $var:ident) => {
                downcast::<$ty>(arr, FixedValues::<SliceStorage<'a>>::$var)
            };
        }
        dispatch_fixed_data_type!(arr.data_type(), load)
    }
}

pub(super) fn order_column(batch: &[ArrayRef], col_idx: usize) -> Result<&ArrayRef> {
    batch.get(col_idx).ok_or_else(|| {
        datafusion::common::internal_datafusion_err!(
            "HashGroupedOrder sorter missing ORDER BY column {col_idx} (batch has {} columns)",
            batch.len()
        )
    })
}

async fn extract_prim<T: ArrowPrimitiveType>(
    col_idx: usize,
    order_columns: &[Vec<ArrayRef>],
    mut cooperative: Option<(CooperativeBudget, &mut Instant)>,
    wrap: impl FnOnce(Vec<ScalarBuffer<T::Native>>) -> FixedValues<PreparedStorage> + Send,
) -> Result<PreparedFixedCol> {
    let mut values = Vec::new();
    let mut nulls = Vec::new();
    let mut has_nulls = false;
    values.try_reserve_exact(order_columns.len()).map_err(|e| {
        datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
    })?;
    nulls.try_reserve_exact(order_columns.len()).map_err(|e| {
        datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
    })?;
    let quantum = cooperative
        .as_ref()
        .map_or(usize::MAX, |(budget, _)| budget.rows_per_quantum.max(1));
    for chunk in order_columns.chunks(quantum) {
        for batch in chunk {
            let arr = order_column(batch, col_idx)?
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "HashGroupedOrder sorter primitive downcast failed"
                    )
                })?;
            values.push(arr.values().clone());
            if arr.null_count() > 0 {
                has_nulls = true;
                nulls.push(arr.nulls().cloned());
            } else {
                nulls.push(None);
            }
        }
        if let Some((budget, clock)) = &mut cooperative {
            maybe_yield(*budget, clock).await;
        }
    }
    Ok(FixedCol {
        values: wrap(values),
        nulls,
        has_nulls,
    })
}

impl FixedCol<PreparedStorage> {
    /// Heap bytes owned by this column's per-batch handle vectors (shared Arrow
    /// buffer and null-bitmap payloads are already charged to retained batches).
    pub(super) fn handle_allocated_bytes(&self) -> usize {
        let cap = match &self.values {
            FixedValues::U8(v) => v.capacity(),
            FixedValues::U16(v) => v.capacity(),
            FixedValues::U32(v) => v.capacity(),
            FixedValues::U64(v) => v.capacity(),
            FixedValues::I8(v) => v.capacity(),
            FixedValues::I16(v) => v.capacity(),
            FixedValues::I32(v) => v.capacity(),
            FixedValues::I64(v) => v.capacity(),
            FixedValues::F32(v) => v.capacity(),
            FixedValues::F64(v) => v.capacity(),
        };
        cap * size_of::<ScalarBuffer<u8>>() + cap_bytes(&self.nulls)
    }

    pub(super) async fn try_from_batches(
        kind: SingleColumnKind,
        col_idx: usize,
        order_columns: &[Vec<ArrayRef>],
        cooperative: Option<(CooperativeBudget, &mut Instant)>,
    ) -> Result<Self> {
        if kind.fixed_width().is_none() {
            return internal_err!("PreparedFixedCol called for non-fixed column kind");
        }
        let Some(first_batch) = order_columns.first() else {
            return Ok(FixedCol {
                values: FixedValues::U8(Vec::new()),
                nulls: Vec::new(),
                has_nulls: false,
            });
        };
        let first_dt = order_column(first_batch, col_idx)?.data_type();
        if SingleColumnKind::from_data_type(first_dt) != Some(kind) {
            return internal_err!("HashGroupedOrder sorter primitive downcast failed");
        }
        macro_rules! load {
            ($ty:ty, $var:ident) => {
                extract_prim::<$ty>(
                    col_idx,
                    order_columns,
                    cooperative,
                    FixedValues::<PreparedStorage>::$var,
                )
                .await
            };
        }
        dispatch_fixed_data_type!(first_dt, load)
    }

    pub(super) fn single_key(&self, row: RowRef, flip: u64) -> u64 {
        self.sortable_key((row.batch_idx as usize, row.row_idx as usize), flip)
    }

    pub(super) fn nullable_key(&self, row: RowRef, flip: u64, null_rank: u8) -> [u64; 2] {
        let pos = (row.batch_idx as usize, row.row_idx as usize);
        if self.is_valid(pos) {
            [u64::from(1 - null_rank), self.sortable_key(pos, flip)]
        } else {
            [u64::from(null_rank), 0]
        }
    }

    // A narrow column leaves space for the null rank in the same scratch word.
    pub(super) fn packed_nullable_key(
        &self,
        row: RowRef,
        flip: u64,
        null_rank: u8,
        width: u32,
    ) -> u64 {
        let [rank, key] = self.nullable_key(row, flip, null_rank);
        (rank << width) | key
    }
}

/// Maximum number of fixed-width `ORDER BY` columns handled by the specialized
/// `FixedMultiColumn` strategy (bounded by the 8-bit `order_col_null_mask`).
pub(super) const MAX_FIXED_MULTI_COLS: usize = 8;

/// Packing layout for `FixedMultiColumn` chosen from column widths and actual
/// per-column runtime nullability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MultiPackMode {
    /// Total encoded bits (including 1 null bit per nullable column) <= 64 (`16 bytes/row`).
    PackedU64,
    /// Total encoded bits <= 128 (`24 bytes/row` in `[u64; 2]`).
    PackedU128,
    /// Three columns, each fitting in one `u64` (`width + has_nulls <= 64`),
    /// with 129..=192 total encoded bits (`32 bytes/row` in `[u64; 3]`).
    PerWordU192,
    /// Four columns, each fitting in one `u64` (`width + has_nulls <= 64`),
    /// with 193..=256 total encoded bits (`40 bytes/row` in `[u64; 4]`).
    PerWordU256,
    /// Total encoded bits <= 192 (even with nullable 64-bit columns) (`32 bytes/row` in `[u64; 3]`).
    PackedU192,
    /// Total encoded bits <= 256 (even with nullable 64-bit columns) (`40 bytes/row` in `[u64; 4]`).
    PackedU256,
    PackedU320,
    PackedU384,
    PackedU448,
    PackedU512,
    /// Eight 64-bit columns with null tags exceed 512 bits (up to 520 bits).
    FullNullable,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct WordEncSpec {
    has_nulls: bool,
    flip: u64,
    valid_rank_shifted: u64,
    null_rank_shifted: u64,
}

#[derive(Clone, Copy, Default)]
pub(super) struct PackedNullableFieldSpec {
    has_nulls: bool,
    enc_width: u32,
    flip: u64,
    valid_hi: u128,
    null_hi: u128,
    pub(super) lsb_shift: u32,
}

/// Derive an 8-bit per-column nullability mask from prepared fixed columns.
pub(super) fn prepared_null_mask(
    prepared: &[PreparedFixedCol],
    any_order_nulls: bool,
) -> u8 {
    if !any_order_nulls {
        return 0;
    }
    let mut mask = 0u8;
    for (i, col) in prepared.iter().enumerate() {
        if col.has_nulls {
            mask |= 1u8 << i;
        }
    }
    mask
}

#[inline(always)]
pub(super) fn encode_word<S: FixedStorage>(
    col: &FixedCol<S>,
    pos: S::Pos,
    spec: &WordEncSpec,
) -> u64 {
    if spec.has_nulls {
        if col.is_valid(pos) {
            spec.valid_rank_shifted | col.sortable_key(pos, spec.flip)
        } else {
            spec.null_rank_shifted
        }
    } else {
        col.sortable_key(pos, spec.flip)
    }
}

#[inline(always)]
pub(super) fn packed_field_value<S: FixedStorage>(
    col: &FixedCol<S>,
    spec: &PackedNullableFieldSpec,
    pos: S::Pos,
) -> u128 {
    if spec.has_nulls && !col.is_valid(pos) {
        return spec.null_hi;
    }
    spec.valid_hi | u128::from(col.sortable_key(pos, spec.flip))
}

pub(super) fn build_word_enc_specs(
    cols: &[FixedColSpec],
    null_mask: u8,
) -> [WordEncSpec; MAX_FIXED_MULTI_COLS] {
    let mut specs = [WordEncSpec {
        has_nulls: false,
        flip: 0,
        valid_rank_shifted: 0,
        null_rank_shifted: 0,
    }; MAX_FIXED_MULTI_COLS];
    for (i, spec) in cols.iter().enumerate() {
        let has_nulls = (null_mask & (1u8 << i)) != 0;
        specs[i] = WordEncSpec {
            has_nulls,
            flip: spec.flip,
            valid_rank_shifted: if has_nulls {
                u64::from(spec.valid_rank) << spec.width
            } else {
                0
            },
            null_rank_shifted: if has_nulls {
                u64::from(spec.null_rank) << spec.width
            } else {
                0
            },
        };
    }
    specs
}

pub(super) fn build_packed_u64_spec(
    cols: &[FixedColSpec],
    null_mask: u8,
) -> [(WordEncSpec, u32); MAX_FIXED_MULTI_COLS] {
    let mut enc = build_word_enc_specs(cols, null_mask).map(|spec| (spec, 0));
    let mut shift = 0;
    for (col, (spec, offset)) in cols.iter().zip(&mut enc).rev() {
        *offset = shift;
        shift += col.width + u32::from(spec.has_nulls);
    }
    enc
}

pub(super) fn build_packed_nullable_spec(
    cols: &[FixedColSpec],
    null_mask: u8,
) -> [PackedNullableFieldSpec; MAX_FIXED_MULTI_COLS] {
    let mut fields = [PackedNullableFieldSpec::default(); MAX_FIXED_MULTI_COLS];
    let mut lsb_shift = 0;
    for (i, col) in cols.iter().enumerate().rev() {
        let has_nulls = (null_mask & (1u8 << i)) != 0;
        let enc_width = col.width + u32::from(has_nulls);
        fields[i] = PackedNullableFieldSpec {
            has_nulls,
            enc_width,
            flip: col.flip,
            valid_hi: if has_nulls {
                u128::from(col.valid_rank) << col.width
            } else {
                0
            },
            null_hi: u128::from(col.null_rank) << col.width,
            lsb_shift,
        };
        lsb_shift += enc_width;
    }
    fields
}

pub(super) fn load_batch_cols<'a>(
    cols: &[FixedColSpec],
    ord_arrays: &'a [ArrayRef],
) -> Result<Vec<BatchFixedCol<'a>>> {
    let mut batch_cols = Vec::with_capacity(cols.len());
    for (i, spec) in cols.iter().enumerate() {
        batch_cols.push(BatchFixedCol::try_from_array(
            spec.kind,
            order_column(ord_arrays, i)?,
        )?);
    }
    Ok(batch_cols)
}

pub(super) fn extract_single<K>(
    key: impl Fn(RowRef) -> K,
) -> impl FnMut(&[RowRef], &mut Vec<(K, RowRef)>) {
    move |rows, out| out.extend(rows.iter().map(|&r| (key(r), r)))
}

pub(super) fn sort_single_scratch<K: Copy + Ord>(
    rows: &mut [RowRef],
    scratch: &mut Vec<(K, RowRef)>,
    key: impl Fn(RowRef) -> K,
) -> SortOutcome {
    scratch.clear();
    scratch.reserve(rows.len());
    let mut previous = None;
    let mut ordered = true;
    for &r in rows.iter() {
        let k = key(r);
        ordered &= previous.is_none_or(|prev| prev <= (k, r));
        previous = Some((k, r));
        scratch.push((k, r));
    }
    if ordered {
        return SortOutcome::SkippedAlreadyOrdered;
    }
    sort_and_copy_rows(rows, scratch)
}

pub(super) fn try_sort_scratch<K: Copy + Ord>(
    rows: &mut [RowRef],
    scratch: &mut Vec<(K, RowRef)>,
    extract: impl FnOnce(&[RowRef], &mut Vec<(K, RowRef)>) -> Result<()>,
) -> Result<SortOutcome> {
    scratch.clear();
    scratch.reserve(rows.len());
    extract(rows, scratch)?;
    if scratch.windows(2).all(|w| w[0] <= w[1]) {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    Ok(sort_and_copy_rows(rows, scratch))
}

pub(super) fn sort_scratch<K: Copy + Ord>(
    rows: &mut [RowRef],
    scratch: &mut Vec<(K, RowRef)>,
    extract: impl FnOnce(&[RowRef], &mut Vec<(K, RowRef)>),
) -> SortOutcome {
    try_sort_scratch(rows, scratch, |rows, out| {
        extract(rows, out);
        Ok(())
    })
    .expect("infallible key extraction")
}

fn sort_and_copy_rows<K: Ord>(
    rows: &mut [RowRef],
    scratch: &mut [(K, RowRef)],
) -> SortOutcome {
    scratch.sort_unstable();
    for (dst, &(_, r)) in rows.iter_mut().zip(scratch.iter()) {
        *dst = r;
    }
    SortOutcome::Sorted
}

#[inline]
pub(super) fn extract_packed_u64(
    prepared: &[PreparedFixedCol],
    enc: &[(WordEncSpec, u32)],
    chunk: &[RowRef],
    out: &mut Vec<(u64, RowRef)>,
) {
    out.extend(chunk.iter().map(|&r| {
        let pos = (r.batch_idx as usize, r.row_idx as usize);
        let mut key = 0_u64;
        for (col, (spec, shift)) in prepared.iter().zip(enc) {
            key |= encode_word(col, pos, spec) << shift;
        }
        (key, r)
    }));
}

#[inline]
pub(super) fn extract_packed_u128_non_null(
    prepared: &[PreparedFixedCol],
    cols: &[FixedColSpec],
    chunk: &[RowRef],
    out: &mut Vec<([u64; 2], RowRef)>,
) {
    match cols.len() {
        2 => {
            let (c0, c1) = (&prepared[0], &prepared[1]);
            let (f0, s0, f1) = (cols[0].flip, cols[0].u128_shift, cols[1].flip);
            out.extend(chunk.iter().map(|&r| {
                let pos = (r.batch_idx as usize, r.row_idx as usize);
                let raw = (u128::from(c0.sortable_key(pos, f0)) << s0)
                    | u128::from(c1.sortable_key(pos, f1));
                ([(raw >> 64) as u64, raw as u64], r)
            }));
        }
        3 => {
            let (c0, c1, c2) = (&prepared[0], &prepared[1], &prepared[2]);
            let (f0, s0) = (cols[0].flip, cols[0].u128_shift);
            let (f1, s1) = (cols[1].flip, cols[1].u128_shift);
            let f2 = cols[2].flip;
            out.extend(chunk.iter().map(|&r| {
                let pos = (r.batch_idx as usize, r.row_idx as usize);
                let raw = (u128::from(c0.sortable_key(pos, f0)) << s0)
                    | (u128::from(c1.sortable_key(pos, f1)) << s1)
                    | u128::from(c2.sortable_key(pos, f2));
                ([(raw >> 64) as u64, raw as u64], r)
            }));
        }
        _ => {
            out.extend(chunk.iter().map(|&r| {
                let pos = (r.batch_idx as usize, r.row_idx as usize);
                let mut raw = 0_u128;
                for (col, spec) in prepared.iter().zip(cols.iter()) {
                    raw |=
                        u128::from(col.sortable_key(pos, spec.flip)) << spec.u128_shift;
                }
                ([(raw >> 64) as u64, raw as u64], r)
            }));
        }
    }
}

#[inline]
pub(super) fn extract_packed_u128_nullable(
    prepared: &[PreparedFixedCol],
    enc: &[PackedNullableFieldSpec],
    chunk: &[RowRef],
    out: &mut Vec<([u64; 2], RowRef)>,
) {
    out.extend(chunk.iter().map(|&r| {
        let pos = (r.batch_idx as usize, r.row_idx as usize);
        let mut raw = 0_u128;
        for (col, spec) in prepared.iter().zip(enc) {
            raw |= packed_field_value(col, spec, pos) << spec.lsb_shift;
        }
        ([(raw >> 64) as u64, raw as u64], r)
    }));
}

pub(super) fn extract_per_word_u64<const N: usize>(
    prepared: &[PreparedFixedCol],
    specs: &[WordEncSpec; MAX_FIXED_MULTI_COLS],
    chunk: &[RowRef],
    out: &mut Vec<([u64; N], RowRef)>,
) {
    out.extend(chunk.iter().map(|&r| {
        let pos = (r.batch_idx as usize, r.row_idx as usize);
        let key = std::array::from_fn(|i| encode_word(&prepared[i], pos, &specs[i]));
        (key, r)
    }));
}

/// Pack fields into most-significant-word-first keys for lexicographic comparison.
/// Each field has at most 65 bits, so it touches at most two adjacent words.
#[inline]
pub(super) fn packed_key<const W: usize, S: FixedStorage>(
    cols: &[FixedCol<S>],
    enc: &[PackedNullableFieldSpec],
    pos: S::Pos,
) -> [u64; W] {
    let mut key = [0; W];
    for (col, spec) in cols.iter().zip(enc) {
        let shift = spec.lsb_shift % 64;
        let word = W - 1 - (spec.lsb_shift / 64) as usize;
        let part = packed_field_value(col, spec, pos) << shift;
        key[word] |= part as u64;
        if spec.enc_width + shift > 64 {
            key[word - 1] |= (part >> 64) as u64;
        }
    }
    key
}

#[inline]
pub(super) fn extract_packed<const W: usize>(
    prepared: &[PreparedFixedCol],
    enc: &[PackedNullableFieldSpec],
    chunk: &[RowRef],
    out: &mut Vec<([u64; W], RowRef)>,
) {
    out.extend(chunk.iter().map(|&r| {
        (
            packed_key(prepared, enc, (r.batch_idx as usize, r.row_idx as usize)),
            r,
        )
    }));
}

pub(super) fn select_multi_pack_mode(
    cols: &[FixedColSpec],
    null_mask: u8,
) -> MultiPackMode {
    let mut total_bits = 0u32;
    let mut all_fit_u64_word = true;
    for (i, spec) in cols.iter().enumerate() {
        let col_nullable = (null_mask & (1u8 << i)) != 0;
        let enc_width = spec.width + u32::from(col_nullable);
        total_bits += enc_width;
        if enc_width > 64 {
            all_fit_u64_word = false;
        }
    }
    if total_bits <= 64 {
        MultiPackMode::PackedU64
    } else if total_bits <= 128 {
        MultiPackMode::PackedU128
    } else if all_fit_u64_word && cols.len() == 3 {
        MultiPackMode::PerWordU192
    } else if total_bits <= 192 {
        MultiPackMode::PackedU192
    } else if all_fit_u64_word && cols.len() == 4 {
        MultiPackMode::PerWordU256
    } else if total_bits <= 256 {
        MultiPackMode::PackedU256
    } else if total_bits <= 320 {
        MultiPackMode::PackedU320
    } else if total_bits <= 384 {
        MultiPackMode::PackedU384
    } else if total_bits <= 448 {
        MultiPackMode::PackedU448
    } else if total_bits <= 512 {
        MultiPackMode::PackedU512
    } else {
        MultiPackMode::FullNullable
    }
}

#[inline(always)]
pub(super) const fn i64_to_sortable_u64(v: i64) -> u64 {
    (v as u64) ^ (1_u64 << 63)
}

#[inline(always)]
pub(super) const fn i128_to_sortable_u128(v: i128) -> u128 {
    (v as u128) ^ (1_u128 << 127)
}

/// Order-preserving bijection from `f64` to `u64` matching [`f64::total_cmp`]
/// (and Arrow's total float ordering: `-NaN < -inf < -0.0 < +0.0 < +inf < +NaN`).
#[inline(always)]
pub(super) const fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = v.to_bits();
    let mask = ((bits as i64) >> 63) as u64 | (1_u64 << 63);
    bits ^ mask
}

/// Order-preserving bijection from `f32` to `u32` matching [`f32::total_cmp`].
#[inline(always)]
pub(super) const fn f32_to_sortable_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    let mask = ((bits as i32) >> 31) as u32 | (1_u32 << 31);
    bits ^ mask
}
