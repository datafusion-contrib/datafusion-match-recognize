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

//! L1-cache-friendly per-partition `ORDER BY` sorting with `O(n_g)` already-sorted
//! fast-skip and deterministic arrival-order tie-breaking.

mod batch_scatter;
pub(crate) mod bounded;
mod fixed_keys;
mod row_format;

use std::time::Instant;

use crate::config::CooperativeBudget;
use futures::FutureExt;

use datafusion::arrow::array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, Decimal128Array, LargeBinaryArray,
    LargeStringArray, StringArray, StringViewArray,
};
use datafusion::arrow::buffer::{NullBuffer, ScalarBuffer};
use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::Schema;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::{Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;

#[cfg(test)]
use fixed_keys::extract_single;
use fixed_keys::{
    FixedColSpec, MAX_FIXED_MULTI_COLS, MultiPackMode, PreparedFixedCol,
    SingleColumnKind, build_packed_nullable_spec, build_packed_u64_spec,
    build_word_enc_specs, cap_bytes, checked_scratch_bytes, extract_packed,
    extract_packed_u64, extract_packed_u128_non_null, extract_packed_u128_nullable,
    extract_per_word_u64, i128_to_sortable_u128, order_column, prepared_null_mask,
    select_multi_pack_mode, sort_scratch, sort_single_scratch, try_sort_scratch,
};
use row_format::{estimated_row_encoded_bytes, sort_bytes, sort_with_row_converter};

/// Compact 8-byte reference to a row in a retained [`RecordBatch`](datafusion::arrow::record_batch::RecordBatch).
///
/// Ordering by `(batch_idx, row_idx)` preserves original arrival order and serves
/// as a cheap deterministic tie-breaker when `ORDER BY` keys are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowRef {
    /// Index into the run's retained `batches` vector.
    pub batch_idx: u32,
    /// Row index inside `batches[batch_idx]`.
    pub row_idx: u32,
}

impl RowRef {
    #[inline]
    pub const fn new(batch_idx: u32, row_idx: u32) -> Self {
        Self { batch_idx, row_idx }
    }
}

/// Outcome of sorting one logical partition's [`RowRef`] slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOutcome {
    /// The partition's rows were already monotonic in `ORDER BY` order and
    /// required zero sorting comparisons.
    SkippedAlreadyOrdered,
    /// The partition was sorted in-place.
    Sorted,
}

/// Pre-extracted fixed-width CSR key width supported during Pass 2 scatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreKeyWidth {
    U64,
    U128,
    U192,
    U256,
    U320,
    U384,
}

enum SortStrategy {
    /// No `ORDER BY` expressions: preserve arrival order.
    None,
    /// Specialized single-column sort using reusable L1-resident scratch buffers.
    SingleColumn {
        kind: SingleColumnKind,
        options: SortOptions,
    },
    /// Specialized 2..=8 fixed-width primitive/temporal `ORDER BY` columns.
    /// Avoids per-partition Arrow `interleave` and `RowConverter` heap allocations.
    FixedMultiColumn { cols: Vec<FixedColSpec> },
    /// Multi-column or complex-type sort using a partition-local [`RowConverter`].
    RowFormat {
        converter: RowConverter,
        num_columns: usize,
    },
}

type RowFormatScratchMut<'a> =
    (&'a mut Vec<(usize, usize)>, &'a mut Vec<(usize, RowRef)>);

/// Active reusable scratch buffer for small-partition sorts. At most one key
/// format is active for a given sorter configuration and run.
enum SortScratch {
    Empty,
    /// <=64-bit sortable key scratch (`16 bytes/entry`).
    U64(Vec<(u64, RowRef)>),
    /// 128-bit or nullable 64-bit sortable key scratch (`24 bytes/entry`).
    U128(Vec<([u64; 2], RowRef)>),
    /// 192-bit, 3-word, or nullable `Decimal128` sortable key scratch (`32 bytes/entry`).
    U192(Vec<([u64; 3], RowRef)>),
    /// 256-bit or 4-word sortable key scratch (`40 bytes/entry`).
    U256(Vec<([u64; 4], RowRef)>),
    /// 5-word sortable key scratch (`48 bytes/entry`).
    U320(Vec<([u64; 5], RowRef)>),
    /// 6-word sortable key scratch (`56 bytes/entry`).
    U384(Vec<([u64; 6], RowRef)>),
    /// 7-word sortable key scratch (`64 bytes/entry`).
    U448(Vec<([u64; 7], RowRef)>),
    /// 8-word sortable key scratch (`72 bytes/entry`).
    U512(Vec<([u64; 8], RowRef)>),
    /// Fallback nullable multi-column fixed key scratch.
    FullNullable(Vec<([(u8, u64); MAX_FIXED_MULTI_COLS], RowRef)>),
    /// Interleave coordinate and permutation scratch for `RowFormat` fallback.
    RowFormat {
        indices: Vec<(usize, usize)>,
        perm: Vec<(usize, RowRef)>,
    },
}

macro_rules! scratch_vec_mut {
    ($name:ident, $var:ident, $elem:ty) => {
        fn $name(&mut self) -> &mut Vec<$elem> {
            if !matches!(self, Self::$var(_)) {
                *self = Self::$var(Vec::new());
            }
            let Self::$var(v) = self else { unreachable!() };
            v
        }
    };
}

impl SortScratch {
    fn allocated_bytes(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::U64(v) => cap_bytes(v),
            Self::U128(v) => cap_bytes(v),
            Self::U192(v) => cap_bytes(v),
            Self::U256(v) => cap_bytes(v),
            Self::U320(v) => cap_bytes(v),
            Self::U384(v) => cap_bytes(v),
            Self::U448(v) => cap_bytes(v),
            Self::U512(v) => cap_bytes(v),
            Self::FullNullable(v) => cap_bytes(v),
            Self::RowFormat { indices, perm } => cap_bytes(indices) + cap_bytes(perm),
        }
    }

    scratch_vec_mut!(u64_mut, U64, (u64, RowRef));
    scratch_vec_mut!(u128_mut, U128, ([u64; 2], RowRef));
    scratch_vec_mut!(u192_mut, U192, ([u64; 3], RowRef));
    scratch_vec_mut!(u256_mut, U256, ([u64; 4], RowRef));
    scratch_vec_mut!(u320_mut, U320, ([u64; 5], RowRef));
    scratch_vec_mut!(u384_mut, U384, ([u64; 6], RowRef));
    scratch_vec_mut!(u448_mut, U448, ([u64; 7], RowRef));
    scratch_vec_mut!(u512_mut, U512, ([u64; 8], RowRef));
    scratch_vec_mut!(
        full_nullable_mut,
        FullNullable,
        ([(u8, u64); MAX_FIXED_MULTI_COLS], RowRef)
    );

    fn row_format_mut(&mut self) -> RowFormatScratchMut<'_> {
        if !matches!(self, Self::RowFormat { .. }) {
            *self = Self::RowFormat {
                indices: Vec::new(),
                perm: Vec::new(),
            };
        }
        let Self::RowFormat { indices, perm } = self else {
            unreachable!()
        };
        (indices, perm)
    }

    fn initialize(
        &mut self,
        bytes: usize,
        memory: &MemoryReservation,
        build: impl FnOnce() -> std::result::Result<Self, std::collections::TryReserveError>,
    ) -> Result<()> {
        // Initialize once before output, then reuse the vectors across partitions.
        assert!(matches!(self, Self::Empty));
        memory.try_grow(bytes)?;
        *self = build().map_err(|e| {
            memory.shrink(bytes);
            datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
        })?;
        Ok(())
    }

    fn reserve_vec<T>(
        &mut self,
        rows: usize,
        memory: &MemoryReservation,
        wrap: fn(Vec<T>) -> Self,
    ) -> Result<()> {
        self.initialize(checked_scratch_bytes(rows, size_of::<T>())?, memory, || {
            let mut v = Vec::new();
            v.try_reserve_exact(rows)?;
            Ok(wrap(v))
        })
    }

    fn reserve_row_format(
        &mut self,
        rows: usize,
        memory: &MemoryReservation,
    ) -> Result<()> {
        let bytes = checked_scratch_bytes(
            rows,
            size_of::<(usize, usize)>() + size_of::<(usize, RowRef)>(),
        )?;
        self.initialize(bytes, memory, || {
            let (mut indices, mut perm) = (Vec::new(), Vec::new());
            indices.try_reserve_exact(rows)?;
            perm.try_reserve_exact(rows)?;
            Ok(Self::RowFormat { indices, perm })
        })
    }
}

/// Reusable per-partition sorter whose scratch buffers stay allocated across
/// partitions to keep typical small-partition sorts strictly L1-resident.
pub struct PartitionSorter {
    strategy: SortStrategy,
    /// Zero-copy pre-downcasted primitive slices for the active run's batches.
    prepared_cols: Vec<PreparedFixedCol>,
    /// Reusable small-partition sort scratch for the active key layout.
    scratch: SortScratch,
    /// Admitted byte-key scratch, charged to the caller like the reusable vectors.
    /// Included in engine accounting until the sorter is released.
    byte_scratch_bytes: usize,
}

impl PartitionSorter {
    /// Construct a sorter for `order_by` evaluated against `input_schema`.
    pub fn try_new(order_by: &[PhysicalSortExpr], input_schema: &Schema) -> Result<Self> {
        let strategy = if order_by.is_empty() {
            SortStrategy::None
        } else if order_by.len() == 1 {
            let dt = order_by[0].expr.data_type(input_schema)?;
            if let Some(kind) = SingleColumnKind::from_data_type(&dt) {
                SortStrategy::SingleColumn {
                    kind,
                    options: order_by[0].options,
                }
            } else {
                let converter = RowConverter::new(vec![SortField::new_with_options(
                    dt,
                    order_by[0].options,
                )])?;
                SortStrategy::RowFormat {
                    converter,
                    num_columns: 1,
                }
            }
        } else if order_by.len() <= MAX_FIXED_MULTI_COLS
            && order_by.iter().all(|se| {
                se.expr
                    .data_type(input_schema)
                    .ok()
                    .and_then(|dt| SingleColumnKind::from_data_type(&dt))
                    .and_then(SingleColumnKind::fixed_width)
                    .is_some()
            })
        {
            let mut cols = Vec::with_capacity(order_by.len());
            let mut total_bits = 0u32;
            for se in order_by {
                let dt = se.expr.data_type(input_schema)?;
                let kind = SingleColumnKind::from_data_type(&dt).expect("checked fixed");
                let (width, mask) = kind.fixed_width().expect("checked fixed width");
                total_bits += width;
                let null_rank = if se.options.nulls_first { 0 } else { 1 };
                cols.push(FixedColSpec {
                    kind,
                    width,
                    flip: if se.options.descending { mask } else { 0 },
                    null_rank,
                    valid_rank: 1 - null_rank,
                    u128_shift: 0,
                });
            }
            if total_bits <= 128 {
                let mut rem = total_bits;
                for spec in &mut cols {
                    rem -= spec.width;
                    spec.u128_shift = rem;
                }
            }
            SortStrategy::FixedMultiColumn { cols }
        } else {
            let fields = order_by
                .iter()
                .map(|se| {
                    Ok(SortField::new_with_options(
                        se.expr.data_type(input_schema)?,
                        se.options,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let converter = RowConverter::new(fields)?;
            SortStrategy::RowFormat {
                converter,
                num_columns: order_by.len(),
            }
        };

        Ok(Self {
            strategy,
            prepared_cols: Vec::new(),
            scratch: SortScratch::Empty,
            byte_scratch_bytes: 0,
        })
    }

    /// Pre-extract zero-copy `ScalarBuffer` and `NullBuffer` handles for all
    /// fixed-width `ORDER BY` columns once per run so per-partition sorting
    /// avoids dynamic downcasts. Callers must clear the handles before changing
    /// the source arrays.
    ///
    /// When `memory` is supplied, reserves the handle vector storage before
    /// allocating while leaving the shared Arrow buffer payloads charged once
    /// to retained batches.
    pub(crate) async fn prepare_columns(
        &mut self,
        order_columns: &[Vec<ArrayRef>],
        memory: Option<&MemoryReservation>,
        mut cooperative: Option<(CooperativeBudget, &mut Instant)>,
    ) -> Result<()> {
        if !self.prepared_cols.is_empty() {
            return Ok(());
        }
        let planned_cols: Vec<_> = match &self.strategy {
            SortStrategy::SingleColumn { kind, .. } if kind.fixed_width().is_some() => {
                vec![*kind]
            }
            SortStrategy::FixedMultiColumn { cols } => {
                cols.iter().map(|spec| spec.kind).collect()
            }
            _ => return Ok(()),
        };
        let num_batches = order_columns.len();
        let outer_growth = planned_cols
            .len()
            .saturating_sub(self.prepared_cols.capacity())
            .checked_mul(size_of::<PreparedFixedCol>())
            .ok_or_else(|| {
                datafusion::common::DataFusionError::ResourcesExhausted(
                    "HashGroupedOrder prepared column handle accounting overflow"
                        .to_string(),
                )
            })?;
        let per_batch = size_of::<ScalarBuffer<u8>>() + size_of::<Option<NullBuffer>>();
        let handle_bytes = planned_cols
            .len()
            .checked_mul(num_batches)
            .and_then(|n| n.checked_mul(per_batch))
            .ok_or_else(|| {
                datafusion::common::DataFusionError::ResourcesExhausted(
                    "HashGroupedOrder prepared column handle accounting overflow"
                        .to_string(),
                )
            })?;
        let growth = outer_growth.checked_add(handle_bytes).ok_or_else(|| {
            datafusion::common::DataFusionError::ResourcesExhausted(
                "HashGroupedOrder prepared column handle accounting overflow".to_string(),
            )
        })?;
        if let Some(memory) = memory
            && growth > 0
        {
            memory.try_grow(growth)?;
        }
        // Refund admission on allocation/downcast failure or cancellation at a yield.
        struct RefundOnDrop<'a>(Option<&'a MemoryReservation>, usize);
        impl Drop for RefundOnDrop<'_> {
            fn drop(&mut self) {
                if let Some(memory) = self.0 {
                    memory.shrink(self.1);
                }
            }
        }
        let mut refund = RefundOnDrop(memory, growth);
        let mut prepared = std::mem::take(&mut self.prepared_cols);
        prepared
            .try_reserve_exact(planned_cols.len())
            .map_err(|e| {
                datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
            })?;
        for (col_idx, kind) in planned_cols.into_iter().enumerate() {
            let cooperative = cooperative
                .as_mut()
                .map(|(budget, clock)| (*budget, &mut **clock));
            prepared.push(
                PreparedFixedCol::try_from_batches(
                    kind,
                    col_idx,
                    order_columns,
                    cooperative,
                )
                .await?,
            );
        }
        self.prepared_cols = prepared;
        refund.0 = None;
        Ok(())
    }

    /// Accounted reusable buffers, per-batch fixed-column handles, and admitted
    /// temporary byte-key scratch (excluding shared Arrow payloads).
    pub fn scratch_allocated_bytes(&self) -> usize {
        let prepared_bytes = self.prepared_cols.capacity()
            * size_of::<PreparedFixedCol>()
            + self
                .prepared_cols
                .iter()
                .map(|c| c.handle_allocated_bytes())
                .sum::<usize>();
        prepared_bytes + self.scratch.allocated_bytes() + self.byte_scratch_bytes
    }

    /// Admit retained native scratch before the first output. A denial can
    /// still spill the entire input with no partially published partitions.
    /// The caller owns this charge and must release it when dropping the sorter.
    pub(crate) fn reserve_small(
        &mut self,
        rows: usize,
        nullable: bool,
        memory: &MemoryReservation,
    ) -> Result<()> {
        match &self.strategy {
            SortStrategy::None => Ok(()),
            SortStrategy::RowFormat { .. } => {
                self.scratch.reserve_row_format(rows, memory)
            }
            SortStrategy::FixedMultiColumn { cols } => {
                let null_mask = if self.prepared_cols.is_empty() {
                    if nullable {
                        u8::MAX >> (MAX_FIXED_MULTI_COLS - cols.len())
                    } else {
                        0
                    }
                } else {
                    prepared_null_mask(&self.prepared_cols, nullable)
                };
                match select_multi_pack_mode(cols, null_mask) {
                    MultiPackMode::PackedU64 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U64)
                    }
                    MultiPackMode::PackedU128 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U128)
                    }
                    MultiPackMode::PerWordU192 | MultiPackMode::PackedU192 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U192)
                    }
                    MultiPackMode::PerWordU256 | MultiPackMode::PackedU256 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U256)
                    }
                    MultiPackMode::PackedU320 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U320)
                    }
                    MultiPackMode::PackedU384 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U384)
                    }
                    MultiPackMode::PackedU448 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U448)
                    }
                    MultiPackMode::PackedU512 => {
                        self.scratch.reserve_vec(rows, memory, SortScratch::U512)
                    }
                    MultiPackMode::FullNullable => {
                        self.scratch
                            .reserve_vec(rows, memory, SortScratch::FullNullable)
                    }
                }
            }
            SortStrategy::SingleColumn { kind, .. } => match kind {
                SingleColumnKind::Decimal128 if nullable => {
                    self.scratch.reserve_vec(rows, memory, SortScratch::U192)
                }
                SingleColumnKind::Decimal128 => {
                    self.scratch.reserve_vec(rows, memory, SortScratch::U128)
                }
                SingleColumnKind::Utf8
                | SingleColumnKind::LargeUtf8
                | SingleColumnKind::Utf8View
                | SingleColumnKind::Binary
                | SingleColumnKind::LargeBinary
                | SingleColumnKind::BinaryView => {
                    let bytes = checked_scratch_bytes(
                        rows,
                        size_of::<(Option<&[u8]>, RowRef)>(),
                    )?;
                    if bytes > self.byte_scratch_bytes {
                        memory.try_grow(bytes - self.byte_scratch_bytes)?;
                        self.byte_scratch_bytes = bytes;
                    }
                    Ok(())
                }
                _ if nullable
                    && kind.fixed_width().is_none_or(|(w, _)| w >= 64)
                    && self.prepared_cols.first().is_none_or(|c| c.has_nulls) =>
                {
                    self.scratch.reserve_vec(rows, memory, SortScratch::U128)
                }
                _ => self.scratch.reserve_vec(rows, memory, SortScratch::U64),
            },
        }
    }

    pub(crate) fn uses_row_format(&self) -> bool {
        matches!(self.strategy, SortStrategy::RowFormat { .. })
    }

    pub(crate) fn clear_prepared_columns(&mut self) {
        self.prepared_cols = Vec::new();
    }

    /// Return the fixed-width key container width if this sorter's `ORDER BY`
    /// keys can be extracted sequentially per batch during Pass 2 CSR scatter.
    pub(crate) fn pre_key_width(&self, order_col_null_mask: u8) -> Option<PreKeyWidth> {
        match &self.strategy {
            SortStrategy::SingleColumn {
                kind: SingleColumnKind::Decimal128,
                ..
            } => Some(if order_col_null_mask & 1 == 0 {
                PreKeyWidth::U128
            } else {
                PreKeyWidth::U192
            }),
            SortStrategy::SingleColumn { kind, .. } => {
                let (width, _) = kind.fixed_width()?;
                let col_nullable = (order_col_null_mask & 1) != 0;
                if !col_nullable || width < 64 {
                    Some(PreKeyWidth::U64)
                } else {
                    Some(PreKeyWidth::U128)
                }
            }
            SortStrategy::FixedMultiColumn { cols } => {
                let mut total_bits = 0u32;
                for (i, spec) in cols.iter().enumerate() {
                    let col_nullable = (order_col_null_mask & (1u8 << i)) != 0;
                    total_bits += spec.width + u32::from(col_nullable);
                }
                if total_bits <= 64 {
                    Some(PreKeyWidth::U64)
                } else if total_bits <= 128 {
                    Some(PreKeyWidth::U128)
                } else if total_bits <= 192 {
                    Some(PreKeyWidth::U192)
                } else if total_bits <= 256 {
                    Some(PreKeyWidth::U256)
                } else if total_bits <= 320 {
                    Some(PreKeyWidth::U320)
                } else if total_bits <= 384 {
                    Some(PreKeyWidth::U384)
                } else {
                    None
                }
            }
            SortStrategy::None | SortStrategy::RowFormat { .. } => None,
        }
    }

    /// Sort `rows` in-place according to the pre-evaluated `order_columns`
    /// (`order_columns[batch_idx][order_col_idx]`).
    ///
    /// `any_order_nulls` indicates whether any ingested batch has nulls in any
    /// `ORDER BY` column, allowing non-null inputs to skip validity bit checks
    /// entirely.
    pub fn sort_partition(
        &mut self,
        rows: &mut [RowRef],
        order_columns: &[Vec<ArrayRef>],
        any_order_nulls: bool,
    ) -> Result<SortOutcome> {
        if rows.len() <= 1 {
            return Ok(SortOutcome::SkippedAlreadyOrdered);
        }

        if let SortStrategy::RowFormat { num_columns, .. } = &self.strategy {
            for batch in order_columns {
                if batch.len() != *num_columns {
                    return internal_err!(
                        "HashGroupedOrder sorter expected {num_columns} ORDER BY columns, got {}",
                        batch.len()
                    );
                }
            }
        }

        // A standalone caller may replace arrays in the same outer vector.
        self.prepared_cols.clear();
        self.prepare_columns(order_columns, None, None)
            .now_or_never()
            .expect("handle preparation only yields with a cooperative budget")?;
        self.sort_partition_prepared(rows, order_columns, any_order_nulls, None)
    }

    /// Sort using handles prepared for these unchanged order columns.
    pub(crate) fn sort_partition_prepared(
        &mut self,
        rows: &mut [RowRef],
        order_columns: &[Vec<ArrayRef>],
        any_order_nulls: bool,
        memory: Option<&MemoryReservation>,
    ) -> Result<SortOutcome> {
        match &self.strategy {
            SortStrategy::None => Ok(SortOutcome::SkippedAlreadyOrdered),
            SortStrategy::SingleColumn { kind, options } => {
                let kind = *kind;
                let options = *options;
                if kind.fixed_width().is_some() {
                    return self.sort_prepared_single(
                        rows,
                        kind,
                        options,
                        any_order_nulls,
                    );
                }
                self.sort_single_column(
                    rows,
                    order_columns,
                    kind,
                    options,
                    any_order_nulls,
                )
            }
            SortStrategy::FixedMultiColumn { .. } => {
                self.sort_fixed_multi_column(rows, any_order_nulls)
            }
            SortStrategy::RowFormat { converter, .. } => {
                let (indices, perm) = self.scratch.row_format_mut();
                sort_with_row_converter(
                    rows,
                    order_columns,
                    converter,
                    indices,
                    perm,
                    memory,
                )
            }
        }
    }

    fn sort_prepared_single(
        &mut self,
        rows: &mut [RowRef],
        kind: SingleColumnKind,
        options: SortOptions,
        any_order_nulls: bool,
    ) -> Result<SortOutcome> {
        let (width, mask) = kind.fixed_width().expect("fixed width single column");
        let flip = if options.descending { mask } else { 0_u64 };
        let col = &self.prepared_cols[0];
        let null_rank = u8::from(!options.nulls_first);
        Ok(if !(any_order_nulls && col.has_nulls) {
            sort_single_scratch(rows, self.scratch.u64_mut(), |r| col.single_key(r, flip))
        } else if width < 64 {
            sort_single_scratch(rows, self.scratch.u64_mut(), |r| {
                col.packed_nullable_key(r, flip, null_rank, width)
            })
        } else {
            sort_single_scratch(rows, self.scratch.u128_mut(), |r| {
                col.nullable_key(r, flip, null_rank)
            })
        })
    }

    fn sort_fixed_multi_column(
        &mut self,
        rows: &mut [RowRef],
        any_order_nulls: bool,
    ) -> Result<SortOutcome> {
        let SortStrategy::FixedMultiColumn { cols } = &self.strategy else {
            unreachable!()
        };
        let n_cols = cols.len();
        let null_mask = prepared_null_mask(&self.prepared_cols, any_order_nulls);
        let mode = select_multi_pack_mode(cols, null_mask);

        macro_rules! sort_packed {
            ($scratch:ident) => {{
                let enc = build_packed_nullable_spec(cols, null_mask);
                let prepared = &self.prepared_cols;
                Ok(sort_scratch(rows, self.scratch.$scratch(), |chunk, out| {
                    extract_packed(prepared, &enc[..n_cols], chunk, out);
                }))
            }};
        }

        match mode {
            MultiPackMode::PackedU64 => {
                let enc = build_packed_u64_spec(cols, null_mask);
                let prepared = &self.prepared_cols;
                Ok(sort_scratch(rows, self.scratch.u64_mut(), |chunk, out| {
                    extract_packed_u64(prepared, &enc[..n_cols], chunk, out);
                }))
            }
            MultiPackMode::PackedU128 => {
                let prepared = &self.prepared_cols;
                if null_mask == 0 {
                    Ok(sort_scratch(rows, self.scratch.u128_mut(), |chunk, out| {
                        extract_packed_u128_non_null(prepared, cols, chunk, out);
                    }))
                } else {
                    let enc = build_packed_nullable_spec(cols, null_mask);
                    Ok(sort_scratch(rows, self.scratch.u128_mut(), |chunk, out| {
                        extract_packed_u128_nullable(
                            prepared,
                            &enc[..n_cols],
                            chunk,
                            out,
                        );
                    }))
                }
            }
            MultiPackMode::PerWordU192 => {
                let prepared = &self.prepared_cols;
                let specs = build_word_enc_specs(cols, null_mask);
                Ok(sort_scratch(rows, self.scratch.u192_mut(), |chunk, out| {
                    extract_per_word_u64(prepared, &specs, chunk, out)
                }))
            }
            MultiPackMode::PerWordU256 => {
                let prepared = &self.prepared_cols;
                let specs = build_word_enc_specs(cols, null_mask);
                Ok(sort_scratch(rows, self.scratch.u256_mut(), |chunk, out| {
                    extract_per_word_u64(prepared, &specs, chunk, out)
                }))
            }
            MultiPackMode::PackedU192 => sort_packed!(u192_mut),
            MultiPackMode::PackedU256 => sort_packed!(u256_mut),
            MultiPackMode::PackedU320 => sort_packed!(u320_mut),
            MultiPackMode::PackedU384 => sort_packed!(u384_mut),
            MultiPackMode::PackedU448 => sort_packed!(u448_mut),
            MultiPackMode::PackedU512 => sort_packed!(u512_mut),
            MultiPackMode::FullNullable => {
                let prepared = &self.prepared_cols;
                Ok(sort_scratch(
                    rows,
                    self.scratch.full_nullable_mut(),
                    |chunk, out| {
                        out.extend(chunk.iter().map(|&r| {
                            let pos = (r.batch_idx as usize, r.row_idx as usize);
                            let mut key = [(0_u8, 0_u64); MAX_FIXED_MULTI_COLS];
                            for ((slot, col), spec) in
                                key.iter_mut().zip(prepared.iter()).zip(cols.iter())
                            {
                                *slot = if !col.has_nulls || col.is_valid(pos) {
                                    (spec.valid_rank, col.sortable_key(pos, spec.flip))
                                } else {
                                    (spec.null_rank, 0)
                                };
                            }
                            (key, r)
                        }));
                    },
                ))
            }
        }
    }

    fn sort_single_column(
        &mut self,
        rows: &mut [RowRef],
        order_columns: &[Vec<ArrayRef>],
        kind: SingleColumnKind,
        options: SortOptions,
        any_order_nulls: bool,
    ) -> Result<SortOutcome> {
        match kind {
            SingleColumnKind::Decimal128 => {
                self.sort_decimal128(rows, order_columns, options, any_order_nulls)
            }
            SingleColumnKind::Utf8 => {
                sort_bytes(rows, order_columns, options, |arr, idx| {
                    let a = arr.as_any().downcast_ref::<StringArray>()?;
                    Some(a.is_valid(idx).then(|| a.value(idx).as_bytes()))
                })
            }
            SingleColumnKind::LargeUtf8 => {
                sort_bytes(rows, order_columns, options, |arr, idx| {
                    let a = arr.as_any().downcast_ref::<LargeStringArray>()?;
                    Some(a.is_valid(idx).then(|| a.value(idx).as_bytes()))
                })
            }
            SingleColumnKind::Utf8View => {
                sort_bytes(rows, order_columns, options, |arr, idx| {
                    let a = arr.as_any().downcast_ref::<StringViewArray>()?;
                    Some(a.is_valid(idx).then(|| a.value(idx).as_bytes()))
                })
            }
            SingleColumnKind::Binary => {
                sort_bytes(rows, order_columns, options, |arr, idx| {
                    let a = arr.as_any().downcast_ref::<BinaryArray>()?;
                    Some(a.is_valid(idx).then(|| a.value(idx)))
                })
            }
            SingleColumnKind::LargeBinary => {
                sort_bytes(rows, order_columns, options, |arr, idx| {
                    let a = arr.as_any().downcast_ref::<LargeBinaryArray>()?;
                    Some(a.is_valid(idx).then(|| a.value(idx)))
                })
            }
            SingleColumnKind::BinaryView => {
                sort_bytes(rows, order_columns, options, |arr, idx| {
                    let a = arr.as_any().downcast_ref::<BinaryViewArray>()?;
                    Some(a.is_valid(idx).then(|| a.value(idx)))
                })
            }
            _ => unreachable!("fixed-width kinds are handled by sort_prepared_single"),
        }
    }

    fn sort_decimal128(
        &mut self,
        rows: &mut [RowRef],
        order_columns: &[Vec<ArrayRef>],
        options: SortOptions,
        any_order_nulls: bool,
    ) -> Result<SortOutcome> {
        fn decimal128_col(
            order_columns: &[Vec<ArrayRef>],
            r: RowRef,
        ) -> Result<&Decimal128Array> {
            order_column(&order_columns[r.batch_idx as usize], 0)?
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "HashGroupedOrder sorter expected Decimal128Array"
                    )
                })
        }
        let flip = if options.descending {
            u128::MAX
        } else {
            0_u128
        };
        if !any_order_nulls {
            return try_sort_scratch(rows, self.scratch.u128_mut(), |rows, out| {
                for &r in rows {
                    let arr = decimal128_col(order_columns, r)?;
                    let raw = i128_to_sortable_u128(arr.value(r.row_idx as usize)) ^ flip;
                    out.push(([(raw >> 64) as u64, raw as u64], r));
                }
                Ok(())
            });
        }

        let null_rank = u64::from(!options.nulls_first);
        let valid_rank = 1 - null_rank;
        try_sort_scratch(rows, self.scratch.u192_mut(), |rows, out| {
            for &r in rows {
                let arr = decimal128_col(order_columns, r)?;
                let idx = r.row_idx as usize;
                let key = if arr.is_valid(idx) {
                    let raw = i128_to_sortable_u128(arr.value(idx)) ^ flip;
                    [valid_rank, (raw >> 64) as u64, raw as u64]
                } else {
                    [null_rank, 0, 0]
                };
                out.push((key, r));
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
