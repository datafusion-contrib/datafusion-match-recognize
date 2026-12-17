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

//! Batch-bucketed and single-batch direct scatter gathers for primitives and
//! byte views.

use std::sync::Arc;

use crate::sort_partition::RowRef;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, ByteView, GenericByteViewArray,
    NullBufferBuilder, PrimitiveArray, new_null_array,
};
use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use datafusion::arrow::datatypes::{ArrowPrimitiveType, ByteViewType, DataType};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::bit_util::{get_bit, set_bit, unset_bit};
use datafusion::common::{DataFusionError, Result, ScalarValue};

use super::byte_view::{
    ByteViewColumnPlan, MAX_VIEW_BLOCK_BYTES, SharedViewRemap, share_byte_views,
};

#[derive(Clone, Copy, Default)]
pub(crate) struct BucketEntry {
    pub(crate) src_row: u32,
    pub(crate) dst_pos: u32,
}

/// Reused across columns and output batches. Source batches are visited once per
/// column; random writes target only the small output buffer.
pub(crate) struct BatchBucketPlan {
    offsets: Vec<u32>,
    cursors: Vec<u32>,
    entries: Vec<BucketEntry>,
    non_empty: Vec<u32>,
}

impl BatchBucketPlan {
    pub(crate) fn required_bytes(batches: usize, rows: usize) -> usize {
        (batches * 3 + 1) * size_of::<u32>() + rows * size_of::<BucketEntry>()
    }

    /// The caller reserves these capacities before allocation.
    pub(crate) fn new(batches: usize, rows: usize) -> Self {
        Self {
            offsets: vec![0; batches + 1],
            cursors: vec![0; batches],
            entries: Vec::with_capacity(rows),
            non_empty: Vec::with_capacity(batches),
        }
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        (self.offsets.capacity() + self.cursors.capacity() + self.non_empty.capacity())
            * size_of::<u32>()
            + self.entries.capacity() * size_of::<BucketEntry>()
    }

    pub(crate) fn build(&mut self, batches: usize, rows: &[RowRef]) {
        assert!(rows.len() <= self.entries.capacity() && rows.len() <= u32::MAX as usize);
        debug_assert_eq!(self.offsets.len(), batches + 1);
        self.offsets.fill(0);
        self.non_empty.clear();
        for row in rows {
            self.offsets[row.batch_idx as usize + 1] += 1;
        }
        for b in 0..batches {
            if self.offsets[b + 1] != 0 {
                self.non_empty.push(b as u32);
            }
            self.offsets[b + 1] += self.offsets[b];
        }
        self.cursors.copy_from_slice(&self.offsets[..batches]);
        self.entries.resize(rows.len(), BucketEntry::default());
        for (dst, row) in rows.iter().enumerate() {
            let cursor = &mut self.cursors[row.batch_idx as usize];
            self.entries[*cursor as usize] = BucketEntry {
                src_row: row.row_idx,
                dst_pos: dst as u32,
            };
            *cursor += 1;
        }
    }

    fn non_empty(&self) -> &[u32] {
        &self.non_empty
    }

    fn entries_for(&self, batch: u32) -> &[BucketEntry] {
        let b = batch as usize;
        &self.entries[self.offsets[b] as usize..self.offsets[b + 1] as usize]
    }
}

/// Fuse values and validity while the source batch is hot. Batches without nulls
/// have no per-row validity checks, even within a nullable column.
fn scatter_values<T: Copy>(
    src: &[T],
    nulls: Option<&NullBuffer>,
    entries: &[BucketEntry],
    out: &mut [T],
    validity: &mut [u8],
    mut map: impl FnMut(T) -> T,
) -> bool {
    if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
        let mut any_null = false;
        for entry in entries {
            let dst = entry.dst_pos as usize;
            let row = entry.src_row as usize;
            if nulls.is_null(row) {
                validity[dst >> 3] &= !(1u8 << (dst & 7));
                any_null = true;
            } else {
                out[dst] = map(src[row]);
            }
        }
        any_null
    } else {
        for entry in entries {
            out[entry.dst_pos as usize] = map(src[entry.src_row as usize]);
        }
        false
    }
}

fn gathered_nulls(validity: Vec<u8>, len: usize, any_null: bool) -> Option<NullBuffer> {
    any_null
        .then(|| NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(validity), 0, len)))
}

pub(super) fn gather_primitive_bucketed<T: ArrowPrimitiveType>(
    batches: &[RecordBatch],
    column: usize,
    dt: &DataType,
    plan: &BatchBucketPlan,
) -> ArrayRef {
    let len = plan.entries.len();
    let any_nulls = plan
        .non_empty()
        .iter()
        .any(|&b| batches[b as usize].column(column).null_count() > 0);
    let mut out = vec![T::Native::default(); len];
    let mut validity = if any_nulls {
        vec![0xff; len.div_ceil(8)]
    } else {
        Vec::new()
    };
    let mut any_null = false;
    for &b in plan.non_empty() {
        let arr = batches[b as usize]
            .column(column)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .expect("primitive schema");
        debug_assert_eq!(arr.data_type(), dt);
        any_null |= scatter_values(
            arr.values().as_ref(),
            if any_nulls { arr.nulls() } else { None },
            plan.entries_for(b),
            &mut out,
            &mut validity,
            |v| v,
        );
    }
    let arr = PrimitiveArray::<T>::new(
        ScalarBuffer::from(out),
        gathered_nulls(validity, len, any_null),
    )
    .with_data_type(dt.clone());
    debug_assert!(arr.to_data().validate_full().is_ok());
    Arc::new(arr)
}

pub(super) fn gather_primitive_single<T: ArrowPrimitiveType>(
    source: &dyn Array,
    rows: &[RowRef],
) -> ArrayRef {
    let arr = source
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("primitive schema");
    let src = arr.values().as_ref();
    let mut values = Vec::with_capacity(rows.len());
    let nulls = if let Some(nulls) = arr.nulls().filter(|n| n.null_count() > 0) {
        let mut validity = NullBufferBuilder::new(rows.len());
        for row in rows {
            debug_assert_eq!(row.batch_idx, 0);
            let valid = nulls.is_valid(row.row_idx as usize);
            validity.append(valid);
            values.push(if valid {
                src[row.row_idx as usize]
            } else {
                T::Native::default()
            });
        }
        validity.finish()
    } else {
        values.extend(rows.iter().map(|r| src[r.row_idx as usize]));
        None
    };
    let out = PrimitiveArray::<T>::new(values.into(), nulls)
        .with_data_type(arr.data_type().clone());
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

fn gather_views_shared_bucketed<T: ByteViewType>(
    batches: &[RecordBatch],
    column: usize,
    plan: &BatchBucketPlan,
    any_nulls: bool,
    shared: Option<&SharedViewRemap>,
) -> ArrayRef {
    let len = plan.entries.len();
    let mut views = vec![0u128; len];
    let mut validity = if any_nulls {
        vec![0xff; len.div_ceil(8)]
    } else {
        Vec::new()
    };
    let mut any_null = false;
    let mut any_out_of_line = false;
    for &b in plan.non_empty() {
        let arr = batches[b as usize]
            .column(column)
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
            .expect("byte-view schema");
        let remap = shared.map(|s| &s.flat_remap[s.array_buf_offsets[b as usize]..]);
        any_null |= scatter_values(
            arr.views().as_ref(),
            if any_nulls { arr.nulls() } else { None },
            plan.entries_for(b),
            &mut views,
            &mut validity,
            |raw| {
                if raw as u32 <= 12 {
                    raw
                } else {
                    any_out_of_line = true;
                    let bv = ByteView::from(raw);
                    bv.with_buffer_index(
                        remap.expect("shared out-of-line view")[bv.buffer_index as usize],
                    )
                    .as_u128()
                }
            },
        );
    }
    let buffers = if any_out_of_line {
        Arc::clone(&shared.expect("shared buffers").buffers)
    } else {
        Arc::from([])
    };
    // SAFETY: Inline views are unchanged; out-of-line views only remap buffer
    // indices into identical shared buffers. Null views remain zero.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            views.into(),
            buffers,
            gathered_nulls(validity, len, any_null),
        )
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

fn gather_views_compact_bucketed<T: ByteViewType>(
    batches: &[RecordBatch],
    column: usize,
    plan: &BatchBucketPlan,
    any_nulls: bool,
    live_bytes: usize,
) -> Result<ArrayRef> {
    let len = plan.entries.len();
    let mut views = vec![0u128; len];
    let mut validity = if any_nulls {
        vec![0xff; len.div_ceil(8)]
    } else {
        Vec::new()
    };
    let mut remaining_live = live_bytes;
    let mut data_buffers: Vec<Buffer> = Vec::with_capacity(
        (live_bytes / MAX_VIEW_BLOCK_BYTES)
            .saturating_add(1)
            .min(len),
    );
    let mut cur_buf: Vec<u8> = Vec::new();
    let initial_cap = remaining_live.min(MAX_VIEW_BLOCK_BYTES);
    cur_buf.try_reserve_exact(initial_cap).map_err(|error| {
        DataFusionError::ResourcesExhausted(format!(
            "byte-view gather could not reserve {initial_cap} bytes: {error}"
        ))
    })?;
    let mut any_null = false;
    let copy_view = |raw: u128,
                     src_bufs: &[Buffer],
                     data_buffers: &mut Vec<Buffer>,
                     cur_buf: &mut Vec<u8>,
                     remaining_live: &mut usize|
     -> Result<u128> {
        let len_u32 = raw as u32;
        if len_u32 <= 12 {
            return Ok(raw);
        }
        let len_usize = len_u32 as usize;
        if !cur_buf.is_empty()
            && cur_buf.len().saturating_add(len_usize) > MAX_VIEW_BLOCK_BYTES
        {
            data_buffers.push(Buffer::from_vec(std::mem::take(cur_buf)));
            let next_cap = (*remaining_live).min(MAX_VIEW_BLOCK_BYTES).max(len_usize);
            cur_buf.try_reserve_exact(next_cap).map_err(|error| {
                DataFusionError::ResourcesExhausted(format!(
                    "byte-view gather could not reserve {next_cap} bytes: {error}"
                ))
            })?;
        } else if cur_buf.capacity() - cur_buf.len() < len_usize {
            let need = len_usize - (cur_buf.capacity() - cur_buf.len());
            cur_buf.try_reserve_exact(need).map_err(|error| {
                DataFusionError::ResourcesExhausted(format!(
                    "byte-view gather could not reserve {len_usize} bytes: {error}"
                ))
            })?;
        }
        let bv = ByteView::from(raw);
        let src_off = bv.offset as usize;
        let src =
            &src_bufs[bv.buffer_index as usize].as_slice()[src_off..src_off + len_usize];
        let new_off = cur_buf.len() as u32;
        let new_buf_idx = u32::try_from(data_buffers.len()).map_err(|_| {
            DataFusionError::ResourcesExhausted(
                "byte-view gather exceeded u32 buffer count".into(),
            )
        })?;
        cur_buf.extend_from_slice(src);
        *remaining_live = remaining_live.saturating_sub(len_usize);
        Ok(bv
            .with_buffer_index(new_buf_idx)
            .with_offset(new_off)
            .as_u128())
    };
    for &b in plan.non_empty() {
        let arr = batches[b as usize]
            .column(column)
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
            .expect("byte-view schema");
        let src_views = arr.views().as_ref();
        let src_bufs = arr.data_buffers();
        let entries = plan.entries_for(b);
        if any_nulls && let Some(nulls) = arr.nulls().filter(|n| n.null_count() > 0) {
            for entry in entries {
                let dst = entry.dst_pos as usize;
                let row = entry.src_row as usize;
                if nulls.is_null(row) {
                    validity[dst >> 3] &= !(1u8 << (dst & 7));
                    any_null = true;
                } else {
                    views[dst] = copy_view(
                        src_views[row],
                        src_bufs,
                        &mut data_buffers,
                        &mut cur_buf,
                        &mut remaining_live,
                    )?;
                }
            }
        } else {
            for entry in entries {
                views[entry.dst_pos as usize] = copy_view(
                    src_views[entry.src_row as usize],
                    src_bufs,
                    &mut data_buffers,
                    &mut cur_buf,
                    &mut remaining_live,
                )?;
            }
        }
    }
    if !cur_buf.is_empty() {
        data_buffers.push(Buffer::from_vec(cur_buf));
    }
    // SAFETY: Inline views are copied verbatim from valid source arrays; out-of-line
    // views preserve length and 4-byte prefix while pointing to exact copies in
    // `data_buffers`. Null rows carry 0 views and false validity bits.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            views.into(),
            data_buffers.into(),
            gathered_nulls(validity, len, any_null),
        )
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Ok(Arc::new(out))
}

/// Bucketed byte-view gather returning `(array, reused_source_buffers)`.
pub(super) fn gather_views_bucketed<T: ByteViewType>(
    batches: &[RecordBatch],
    column: usize,
    rows: &[RowRef],
    plan: &BatchBucketPlan,
    view_plan: &ByteViewColumnPlan,
) -> Result<(ArrayRef, bool)> {
    match view_plan {
        ByteViewColumnPlan::InlineOnly { any_nulls } => Ok((
            gather_views_shared_bucketed::<T>(batches, column, plan, *any_nulls, None),
            true,
        )),
        ByteViewColumnPlan::Shared { any_nulls, remap } => Ok((
            gather_views_shared_bucketed::<T>(
                batches,
                column,
                plan,
                *any_nulls,
                Some(remap),
            ),
            true,
        )),
        ByteViewColumnPlan::Compact {
            any_nulls,
            copy_limit,
            remap,
        } => {
            // Pass 1: sum live out-of-line bytes sequentially per source batch
            // (early-exiting past `copy_limit`) before choosing share vs compact.
            let mut live_bytes = 0usize;
            'scan: for &b in plan.non_empty() {
                let arr = batches[b as usize]
                    .column(column)
                    .as_any()
                    .downcast_ref::<GenericByteViewArray<T>>()
                    .expect("byte-view schema");
                let src_views = arr.views().as_ref();
                let entries = plan.entries_for(b);
                if *any_nulls
                    && let Some(nulls) = arr.nulls().filter(|n| n.null_count() > 0)
                {
                    for entry in entries {
                        let row = entry.src_row as usize;
                        if !nulls.is_null(row) {
                            let len = src_views[row] as u32;
                            if len > 12 {
                                live_bytes = live_bytes.saturating_add(len as usize);
                                if live_bytes > *copy_limit {
                                    break 'scan;
                                }
                            }
                        }
                    }
                } else {
                    for entry in entries {
                        let len = src_views[entry.src_row as usize] as u32;
                        if len > 12 {
                            live_bytes = live_bytes.saturating_add(len as usize);
                            if live_bytes > *copy_limit {
                                break 'scan;
                            }
                        }
                    }
                }
            }
            if live_bytes == 0 {
                Ok((
                    gather_views_shared_bucketed::<T>(
                        batches, column, plan, *any_nulls, None,
                    ),
                    true,
                ))
            } else if live_bytes > *copy_limit {
                if let Some(remap) = remap {
                    Ok((
                        gather_views_shared_bucketed::<T>(
                            batches,
                            column,
                            plan,
                            *any_nulls,
                            Some(remap),
                        ),
                        true,
                    ))
                } else {
                    let typed: Vec<&GenericByteViewArray<T>> = batches
                        .iter()
                        .map(|b| {
                            b.column(column)
                                .as_any()
                                .downcast_ref::<GenericByteViewArray<T>>()
                                .expect("byte-view schema")
                        })
                        .collect();
                    let mut views = Vec::new();
                    views.try_reserve_exact(rows.len()).map_err(|error| {
                        DataFusionError::ResourcesExhausted(format!(
                            "byte-view gather could not reserve {} views: {error}",
                            rows.len()
                        ))
                    })?;
                    Ok((
                        share_byte_views::<T>(&typed, rows, *any_nulls, views)?,
                        true,
                    ))
                }
            } else {
                Ok((
                    gather_views_compact_bucketed::<T>(
                        batches, column, plan, *any_nulls, live_bytes,
                    )?,
                    false,
                ))
            }
        }
    }
}

#[inline]
fn copy_boolean_bits(
    arr: &BooleanArray,
    pairs: impl Iterator<Item = (usize, usize)>,
    values: &mut [u8],
    validity: Option<&mut [u8]>,
) -> bool {
    let val_buf = arr.values();
    let (val_bytes, val_off) = (val_buf.values(), val_buf.offset());
    if let (Some(validity), Some(nulls)) =
        (validity, arr.nulls().filter(|n| n.null_count() > 0))
    {
        let (null_bytes, null_off) = (nulls.inner().values(), nulls.inner().offset());
        let mut any_null = false;
        for (dst, row) in pairs {
            if !get_bit(null_bytes, null_off + row) {
                unset_bit(validity, dst);
                any_null = true;
            } else if get_bit(val_bytes, val_off + row) {
                set_bit(values, dst);
            }
        }
        any_null
    } else {
        for (dst, row) in pairs {
            if get_bit(val_bytes, val_off + row) {
                set_bit(values, dst);
            }
        }
        false
    }
}

pub(super) fn gather_boolean_bucketed(
    batches: &[RecordBatch],
    column: usize,
    plan: &BatchBucketPlan,
) -> ArrayRef {
    let len = plan.entries.len();
    let has_nulls = plan
        .non_empty()
        .iter()
        .any(|&b| batches[b as usize].column(column).null_count() > 0);
    let num_bytes = len.div_ceil(8);
    let mut values = vec![0u8; num_bytes];
    let mut validity = has_nulls.then(|| vec![0xff; num_bytes]);
    let mut any_null = false;
    for &b in plan.non_empty() {
        let arr = batches[b as usize]
            .column(column)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("boolean schema");
        let pairs = plan
            .entries_for(b)
            .iter()
            .map(|e| (e.dst_pos as usize, e.src_row as usize));
        any_null |= copy_boolean_bits(arr, pairs, &mut values, validity.as_deref_mut());
    }
    let nulls = validity.and_then(|v| gathered_nulls(v, len, any_null));
    let out =
        BooleanArray::new(BooleanBuffer::new(Buffer::from_vec(values), 0, len), nulls);
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

pub(super) fn gather_boolean_single(source: &dyn Array, rows: &[RowRef]) -> ArrayRef {
    let arr = source
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("boolean schema");
    let len = rows.len();
    let num_bytes = len.div_ceil(8);
    let mut values = vec![0u8; num_bytes];
    let mut validity = (arr.null_count() > 0).then(|| vec![0xff; num_bytes]);
    let pairs = rows.iter().enumerate().map(|(dst, row)| {
        debug_assert_eq!(row.batch_idx, 0);
        (dst, row.row_idx as usize)
    });
    let any_null = copy_boolean_bits(arr, pairs, &mut values, validity.as_deref_mut());
    let nulls = validity.and_then(|v| gathered_nulls(v, len, any_null));
    let out =
        BooleanArray::new(BooleanBuffer::new(Buffer::from_vec(values), 0, len), nulls);
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

/// Whether a bare `PARTITION BY` column type has bit-exact grouping equality
/// and supports dense single-value fill for single-group output chunks.
///
/// Floats are excluded because canonicalized grouping folds `-0.0` and distinct
/// `NaN` bit payloads while output preserves raw source bits.
pub(crate) fn supports_exact_constant_fill(dt: &DataType) -> bool {
    (dt.is_primitive() && !dt.is_floating())
        || matches!(
            dt,
            DataType::Boolean | DataType::Utf8View | DataType::BinaryView
        )
}

/// Materialize `len` copies of a single representative row from an exact-equality
/// `PARTITION BY` column. Returns `None` for out-of-line byte views so the
/// caller falls through to the existing view sharing/compaction path.
pub(crate) fn constant_fill_column(
    batches: &[RecordBatch],
    column: usize,
    rep: RowRef,
    len: usize,
) -> Option<ArrayRef> {
    let source = batches[rep.batch_idx as usize].column(column);
    let row = rep.row_idx as usize;
    let dt = source.data_type();
    debug_assert!(supports_exact_constant_fill(dt));
    if source.is_null(row) {
        return Some(new_null_array(dt, len));
    }
    let is_long_view = match dt {
        DataType::Utf8View => (source.as_string_view().views()[row] as u32) > 12,
        DataType::BinaryView => (source.as_binary_view().views()[row] as u32) > 12,
        _ => false,
    };
    if is_long_view {
        return None;
    }
    ScalarValue::try_from_array(source.as_ref(), row)
        .ok()?
        .to_array_of_size(len)
        .ok()
}
