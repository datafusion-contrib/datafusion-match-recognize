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

//! Planning, sharing, and single-pass compaction for `Utf8View`/`BinaryView`
//! column gathers.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::config::CooperativeBudget;
use datafusion::arrow::array::{
    Array, ArrayRef, ByteView, GenericByteViewArray, NullBufferBuilder, new_empty_array,
};
use datafusion::arrow::buffer::{Buffer, NullBuffer};
use datafusion::arrow::datatypes::{
    BinaryViewType, ByteViewType, DataType, Schema, StringViewType,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::MemoryReservation;

use super::{GatherIndex, ScratchReservation};

/// Maximum compact data-buffer block size when gathering out-of-line byte views
/// across multiple batches. Keeps every `u32` view offset safely within `i32::MAX`.
pub(super) const MAX_VIEW_BLOCK_BYTES: usize = 128 * 1024 * 1024;

/// Cap on the flattened `(batch_idx, src_buf_idx) -> shared_buf_idx` remap
/// table per column (~4 MiB) so pathological batch/buffer products stay bounded.
const MAX_SHARED_REMAP_ENTRIES: usize = 1_048_576;

/// Precomputed deduplicated `(batch_idx, src_buf_idx) -> unique_buf_idx` remap
/// and shared backing-buffer table for one `Utf8View`/`BinaryView` column.
pub(crate) struct SharedViewRemap {
    pub(super) array_buf_offsets: Vec<usize>,
    pub(super) flat_remap: Vec<u32>,
    pub(super) buffers: Arc<[Buffer]>,
}

impl SharedViewRemap {
    fn allocated_bytes(&self) -> usize {
        self.array_buf_offsets.capacity() * size_of::<usize>()
            + self.flat_remap.capacity() * size_of::<u32>()
            + self.buffers.len() * size_of::<Buffer>()
            + 2 * size_of::<usize>()
    }
}

/// Precomputed gather plan for one `Utf8View`/`BinaryView` column, reused
/// across every emitted batch in an [`crate::engine::InMemoryGroupedEngine`] run.
pub(crate) enum ByteViewColumnPlan {
    /// Every retained input batch for this column has zero out-of-line buffers.
    InlineOnly { any_nulls: bool },
    /// Deduplicated backing-buffer set: share `buffers` in O(1) via one
    /// `Arc::clone` and a flat remap table without per-batch `HashMap` work.
    Shared {
        any_nulls: bool,
        remap: SharedViewRemap,
    },
    /// Bounded-memory plan: compact out-of-line payloads when live bytes are at
    /// most `copy_limit`, otherwise share source buffers via `remap` (when
    /// admitted) without aborted copies or per-batch `HashMap` rebuilds.
    Compact {
        any_nulls: bool,
        copy_limit: usize,
        remap: Option<SharedViewRemap>,
    },
}

impl ByteViewColumnPlan {
    fn allocated_bytes(&self) -> usize {
        match self {
            Self::InlineOnly { .. } => 0,
            Self::Shared { remap, .. } => remap.allocated_bytes(),
            Self::Compact { remap, .. } => {
                remap.as_ref().map_or(0, SharedViewRemap::allocated_bytes)
            }
        }
    }
}

/// Heap metadata bytes owned by a precomputed `ByteViewColumnPlan` table
/// (excluding underlying Arrow buffers already accounted in retained batches).
pub(crate) fn byte_view_plans_allocated_bytes(
    plans: &[Option<ByteViewColumnPlan>],
) -> usize {
    let mut bytes = size_of_val(plans);
    for plan in plans.iter().flatten() {
        bytes = bytes.saturating_add(plan.allocated_bytes());
    }
    bytes
}

/// Compact when backing-buffer capacity exceeds 2x live out-of-line bytes.
/// Matching Arrow's `BatchCoalescer` 2x threshold keeps sparse small batches
/// from triggering `InProgressByteViewArray` buffer doubling downstream.
#[inline]
fn should_compact_byte_view(total_buf: usize, live: usize) -> bool {
    total_buf > live.saturating_mul(2)
}

pub(super) async fn build_byte_view_plan_typed<T: ByteViewType>(
    batches: &[RecordBatch],
    col_idx: usize,
    share_views: bool,
    memory: &mut ScratchReservation<'_>,
    budget: CooperativeBudget,
    clock: &mut Instant,
) -> Result<Option<ByteViewColumnPlan>> {
    // Count without allocating, then admit all metadata before constructing it.
    // Four slots per buffer conservatively cover hash-table load factor, rounding,
    // control bytes and alignment. Vectors have fixed capacities; the second
    // Buffer table covers the temporary overlap when converting Vec to Arc.
    let quantum = budget.rows_per_quantum.max(64);
    let mut any_nulls = false;
    let mut buffer_count = 0usize;
    for (i, batch) in batches.iter().enumerate() {
        let array = batch.column(col_idx);
        let view = array
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "expected {} array while planning byte-view gather, got {}",
                    T::DATA_TYPE,
                    array.data_type()
                ))
            })?;
        any_nulls |= view.null_count() > 0;
        buffer_count = buffer_count.saturating_add(view.data_buffers().len());
        if buffer_count > MAX_SHARED_REMAP_ENTRIES {
            return Ok(None);
        }
        if (i + 1) % quantum == 0 {
            crate::stream::maybe_yield(budget, clock).await;
        }
    }
    if buffer_count == 0 {
        return Ok(Some(ByteViewColumnPlan::InlineOnly { any_nulls }));
    }
    let overflow =
        || DataFusionError::ResourcesExhausted("byte-view plan size overflow".into());
    let per_buffer = 4 * (size_of::<((usize, usize), u32)>() + 2)
        + 2 * size_of::<Buffer>()
        + size_of::<u32>()
        + usize::from(!share_views) * 2 * (size_of::<usize>() + 2);
    let shared_bytes = buffer_count
        .max(4)
        .checked_mul(per_buffer)
        .and_then(|bytes| {
            batches
                .len()
                .checked_mul(size_of::<usize>())
                .and_then(|offsets| bytes.checked_add(offsets))
        })
        .and_then(|bytes| bytes.checked_add(2 * size_of::<usize>()))
        .ok_or_else(overflow)?;

    let build_remap = if share_views {
        memory.try_grow(shared_bytes)?;
        true
    } else {
        match memory.try_grow(shared_bytes) {
            Ok(()) => true,
            Err(DataFusionError::ResourcesExhausted(_)) => false,
            Err(err) => return Err(err),
        }
    };

    if !build_remap {
        // Tight bounded pool: fall back to computing only `copy_limit` via a
        // small pointer set; rare > copy_limit batches fall back to lazy sharing.
        let per_ptr = 2 * (size_of::<usize>() + 2);
        let bytes = buffer_count
            .max(4)
            .checked_mul(per_ptr)
            .ok_or_else(overflow)?;
        memory.try_grow(bytes)?;
        let mut seen_ptrs: HashSet<usize> = HashSet::with_capacity(buffer_count);
        let mut total_unique_bytes = 0usize;
        let mut scanned = 0usize;
        for batch in batches {
            scanned += 1;
            if scanned >= quantum {
                crate::stream::maybe_yield(budget, clock).await;
                scanned = 0;
            }
            let view = batch
                .column(col_idx)
                .as_any()
                .downcast_ref::<GenericByteViewArray<T>>()
                .expect("validated byte-view array");
            for b in view.data_buffers().iter() {
                scanned += 1;
                if scanned >= quantum {
                    crate::stream::maybe_yield(budget, clock).await;
                    scanned = 0;
                }
                if seen_ptrs.insert(b.as_ptr() as usize) {
                    total_unique_bytes = total_unique_bytes.saturating_add(b.capacity());
                }
            }
        }
        return Ok(Some(ByteViewColumnPlan::Compact {
            any_nulls,
            copy_limit: total_unique_bytes / 2,
            remap: None,
        }));
    }

    let mut array_buf_offsets = Vec::with_capacity(batches.len());
    let mut flat_remap = Vec::with_capacity(buffer_count);
    let mut unique_buffers = Vec::with_capacity(buffer_count);
    let mut buf_map = HashMap::with_capacity(buffer_count);
    let mut seen_ptrs = (!share_views).then(|| HashSet::with_capacity(buffer_count));
    let mut total_unique_bytes = 0usize;

    let mut scanned = 0usize;
    for batch in batches {
        scanned += 1;
        if scanned >= quantum {
            crate::stream::maybe_yield(budget, clock).await;
            scanned = 0;
        }
        let view = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
            .expect("validated byte-view array");
        array_buf_offsets.push(flat_remap.len());
        for b in view.data_buffers().iter() {
            scanned += 1;
            if scanned >= quantum {
                crate::stream::maybe_yield(budget, clock).await;
                scanned = 0;
            }
            if let Some(seen) = seen_ptrs.as_mut()
                && seen.insert(b.as_ptr() as usize)
            {
                total_unique_bytes = total_unique_bytes.saturating_add(b.capacity());
            }
            let key = (b.as_ptr() as usize, b.len());
            let idx = *buf_map.entry(key).or_insert_with(|| {
                let idx = unique_buffers.len() as u32;
                unique_buffers.push(b.clone());
                idx
            });
            flat_remap.push(idx);
        }
    }

    let remap = SharedViewRemap {
        array_buf_offsets,
        flat_remap,
        buffers: Arc::from(unique_buffers),
    };
    Ok(Some(if share_views {
        ByteViewColumnPlan::Shared { any_nulls, remap }
    } else {
        ByteViewColumnPlan::Compact {
            any_nulls,
            copy_limit: total_unique_bytes / 2,
            remap: Some(remap),
        }
    }))
}

/// Inspect retained batches once before Pass 3 emission and build per-column
/// [`ByteViewColumnPlan`]s for gathered `Utf8View`/`BinaryView` columns.
/// Admits scratch before allocation, retaining only plan bytes in `memory` on
/// success and restoring its original size on error or cancellation.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_byte_view_plans(
    schema: &Schema,
    batches: &[RecordBatch],
    skip_gather: Option<&[bool]>,
    partition_col_indices: &[bool],
    share_views: bool,
    memory: &MemoryReservation,
    budget: CooperativeBudget,
    clock: &mut Instant,
) -> Result<Option<Vec<Option<ByteViewColumnPlan>>>> {
    if batches.len() <= 1 {
        return Ok(None);
    }
    // The existing scratch guard refunds every partial plan on error or when
    // this future is dropped at a cooperative yield.
    let mut scratch = ScratchReservation::new(memory);
    scratch.try_grow(schema.fields().len() * size_of::<Option<ByteViewColumnPlan>>())?;
    let mut any_plan = false;
    let mut plans = Vec::with_capacity(schema.fields().len());
    for (col_idx, field) in schema.fields().iter().enumerate() {
        let skipped = skip_gather.is_some_and(|flags| flags[col_idx])
            && !partition_col_indices[col_idx];
        let before_column = scratch.size();
        let plan = if skipped {
            None
        } else {
            match field.data_type() {
                DataType::Utf8View => {
                    build_byte_view_plan_typed::<StringViewType>(
                        batches,
                        col_idx,
                        share_views,
                        &mut scratch,
                        budget,
                        clock,
                    )
                    .await?
                }
                DataType::BinaryView => {
                    build_byte_view_plan_typed::<BinaryViewType>(
                        batches,
                        col_idx,
                        share_views,
                        &mut scratch,
                        budget,
                        clock,
                    )
                    .await?
                }
                _ => None,
            }
        };
        scratch.try_resize(
            before_column + plan.as_ref().map_or(0, ByteViewColumnPlan::allocated_bytes),
        )?;
        any_plan |= plan.is_some();
        plans.push(plan);
    }
    if !any_plan {
        return Ok(None);
    }
    // Transfer the completed plans' charge to the engine's reservation.
    scratch.disarm();
    Ok(Some(plans))
}

/// Share source backing buffers across multiple byte-view arrays via lazy
/// buffer-index remapping, deduplicating identical `(ptr, len)` buffers with
/// zero byte copies and pinning only buffers referenced by output views.
pub(super) fn share_byte_views<T: ByteViewType>(
    typed: &[&GenericByteViewArray<T>],
    indices: &[impl GatherIndex],
    any_nulls: bool,
    mut views: Vec<u128>,
) -> Result<ArrayRef> {
    let mut array_buf_offsets: Vec<usize> = Vec::with_capacity(typed.len());
    let mut total_src_bufs = 0usize;
    for arr in typed {
        array_buf_offsets.push(total_src_bufs);
        total_src_bufs = total_src_bufs
            .checked_add(arr.data_buffers().len())
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "byte-view gather buffer count overflow".into(),
                )
            })?;
    }
    let mut flat_remap: Vec<u32> = vec![u32::MAX; total_src_bufs];
    let max_shared = total_src_bufs.min(indices.len());
    let mut shared_buffers: Vec<Buffer> = Vec::with_capacity(max_shared);
    let mut buf_map: HashMap<(usize, usize), u32> = HashMap::with_capacity(max_shared);

    let mut nulls = any_nulls.then(|| NullBufferBuilder::new(indices.len()));
    for index in indices {
        let (batch_idx, row_idx) = index.coords();
        let arr = typed[batch_idx];
        if let Some(nulls) = nulls.as_mut() {
            if arr.is_null(row_idx) {
                views.push(0);
                nulls.append_null();
                continue;
            }
            nulls.append_non_null();
        }
        let raw = arr.views()[row_idx];
        if (raw as u32) <= 12 {
            views.push(raw);
        } else {
            let bv = ByteView::from(raw);
            let slot =
                &mut flat_remap[array_buf_offsets[batch_idx] + bv.buffer_index as usize];
            let new_buf_idx = if *slot != u32::MAX {
                *slot
            } else {
                let b = &arr.data_buffers()[bv.buffer_index as usize];
                let key = (b.as_ptr() as usize, b.len());
                let idx = match buf_map.entry(key) {
                    Entry::Occupied(e) => *e.get(),
                    Entry::Vacant(e) => {
                        let idx = u32::try_from(shared_buffers.len())
                            .ok()
                            .filter(|&i| i != u32::MAX)
                            .ok_or_else(|| {
                                DataFusionError::ResourcesExhausted(
                                    "byte-view gather exceeded u32 buffer count".into(),
                                )
                            })?;
                        shared_buffers.push(b.clone());
                        *e.insert(idx)
                    }
                };
                *slot = idx;
                idx
            };
            views.push(bv.with_buffer_index(new_buf_idx).as_u128());
        }
    }
    // SAFETY: Inline views are copied verbatim from valid source arrays; out-of-line
    // views preserve length, 4-byte prefix, and offset while remapping `buffer_index`
    // to a cloned `Buffer` with identical `(ptr, len)` inserted lazily on first
    // reference. Null rows carry 0 views and false validity bits.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            views.into(),
            shared_buffers.into(),
            nulls.and_then(|mut b| b.finish()),
        )
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Ok(Arc::new(out))
}

fn gather_inline_views<T: ByteViewType>(
    typed: &[&GenericByteViewArray<T>],
    indices: &[impl GatherIndex],
    any_nulls: bool,
    mut views: Vec<u128>,
) -> ArrayRef {
    let nulls = if any_nulls {
        let mut builder = NullBufferBuilder::new(indices.len());
        for index in indices {
            let (batch_idx, row_idx) = index.coords();
            let arr = typed[batch_idx];
            if arr.is_null(row_idx) {
                views.push(0);
                builder.append_null();
            } else {
                views.push(arr.views()[row_idx]);
                builder.append_non_null();
            }
        }
        builder.finish()
    } else {
        for index in indices {
            let (batch_idx, row_idx) = index.coords();
            views.push(typed[batch_idx].views()[row_idx]);
        }
        None
    };
    // SAFETY: Every view is copied verbatim from valid inline-only source arrays
    // (or zeroed for nulls), preserving UTF-8/inline invariants.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(views.into(), vec![].into(), nulls)
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

fn compact_byte_views<T: ByteViewType>(
    typed: &[&GenericByteViewArray<T>],
    indices: &[impl GatherIndex],
    any_nulls: bool,
    copy_limit: usize,
    mut views: Vec<u128>,
) -> Result<(ArrayRef, bool)> {
    // Every adjacent pair of completed blocks exceeds the block limit, so
    // this bounds the buffer table even when a single value exceeds that limit.
    let buffer_count = copy_limit.saturating_mul(2) / MAX_VIEW_BLOCK_BYTES;
    let buffer_count = buffer_count.saturating_add(1).min(indices.len());
    let mut data_buffers: Vec<Buffer> = Vec::with_capacity(buffer_count);
    let mut cur_buf: Vec<u8> = Vec::new();
    let mut committed_buf_bytes = 0usize;
    let mut copied_bytes = 0usize;
    let mut nulls = any_nulls.then(|| NullBufferBuilder::new(indices.len()));
    for index in indices {
        let (batch_idx, row_idx) = index.coords();
        let arr = typed[batch_idx];
        if let Some(nulls) = nulls.as_mut() {
            if arr.is_null(row_idx) {
                views.push(0);
                nulls.append_null();
                continue;
            }
            nulls.append_non_null();
        }
        let raw = arr.views()[row_idx];
        let len = raw as u32;
        if len <= 12 {
            views.push(raw);
            continue;
        }
        let len_usize = len as usize;
        copied_bytes = copied_bytes.saturating_add(len_usize);
        if copied_bytes > copy_limit {
            drop(cur_buf);
            drop(data_buffers);
            drop(nulls);
            views.clear();
            return Ok((
                share_byte_views::<T>(typed, indices, any_nulls, views)?,
                true,
            ));
        }
        if !cur_buf.is_empty()
            && cur_buf.len().saturating_add(len_usize) > MAX_VIEW_BLOCK_BYTES
        {
            if should_compact_byte_view(cur_buf.capacity(), cur_buf.len()) {
                cur_buf.shrink_to_fit();
            }
            committed_buf_bytes = committed_buf_bytes.saturating_add(cur_buf.len());
            data_buffers.push(Buffer::from_vec(std::mem::take(&mut cur_buf)));
        }
        if cur_buf.capacity() - cur_buf.len() < len_usize {
            let required = cur_buf.len().saturating_add(len_usize);
            let remaining_limit = copy_limit.saturating_sub(committed_buf_bytes);
            let target_cap = if cur_buf.is_empty() && data_buffers.is_empty() {
                indices
                    .len()
                    .saturating_mul(24)
                    .min(1024 * 1024)
                    .min(remaining_limit)
                    .max(required)
            } else {
                cur_buf
                    .capacity()
                    .saturating_mul(2)
                    .max(4096)
                    .min(remaining_limit)
                    .min(MAX_VIEW_BLOCK_BYTES)
                    .max(required)
            };
            cur_buf
                .try_reserve_exact(target_cap - cur_buf.len())
                .map_err(|error| {
                    DataFusionError::ResourcesExhausted(format!(
                        "byte-view gather could not reserve {target_cap} bytes: {error}"
                    ))
                })?;
        }
        let bv = ByteView::from(raw);
        let src_offset = bv.offset as usize;
        let src = &arr.data_buffers()[bv.buffer_index as usize].as_slice()
            [src_offset..src_offset + len_usize];
        let new_offset = cur_buf.len() as u32;
        let new_buf_idx = u32::try_from(data_buffers.len()).map_err(|_| {
            DataFusionError::ResourcesExhausted(
                "byte-view gather exceeded u32 buffer count".into(),
            )
        })?;
        cur_buf.extend_from_slice(src);
        views.push(
            bv.with_buffer_index(new_buf_idx)
                .with_offset(new_offset)
                .as_u128(),
        );
    }
    if !cur_buf.is_empty() {
        if should_compact_byte_view(cur_buf.capacity(), cur_buf.len()) {
            cur_buf.shrink_to_fit();
        }
        data_buffers.push(Buffer::from_vec(cur_buf));
    }
    // SAFETY: Inline views are copied verbatim from valid source arrays; out-of-line
    // views preserve length and 4-byte prefix while pointing to exact byte copies in
    // `data_buffers`. Null rows carry 0 views and false validity bits.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            views.into(),
            data_buffers.into(),
            nulls.and_then(|mut b| b.finish()),
        )
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Ok((Arc::new(out), false))
}

#[inline(always)]
fn collect_single_owner_views<T: ByteViewType, const SINGLE_ARRAY: bool>(
    typed: &[&GenericByteViewArray<T>],
    sole_owner: usize,
    indices: &[impl GatherIndex],
    any_nulls: bool,
    views: &mut Vec<u128>,
) -> (Option<NullBuffer>, usize) {
    let owner = typed[sole_owner];
    let owner_views = owner.views();
    let mut live = 0usize;
    let nulls = if any_nulls {
        let mut builder = NullBufferBuilder::new(indices.len());
        for index in indices {
            let (batch_idx, row_idx) = index.coords();
            let (arr, src_views) = if SINGLE_ARRAY {
                debug_assert_eq!(batch_idx, 0);
                (owner, owner_views)
            } else {
                let arr = typed[batch_idx];
                (arr, arr.views())
            };
            if arr.is_null(row_idx) {
                views.push(0);
                builder.append_null();
            } else {
                let raw = src_views[row_idx];
                let len = (raw as u32) as usize;
                if len > 12 {
                    debug_assert!(SINGLE_ARRAY || batch_idx == sole_owner);
                    live = live.saturating_add(len);
                }
                views.push(raw);
                builder.append_non_null();
            }
        }
        builder.finish()
    } else {
        for index in indices {
            let (batch_idx, row_idx) = index.coords();
            let raw = if SINGLE_ARRAY {
                debug_assert_eq!(batch_idx, 0);
                owner_views[row_idx]
            } else {
                typed[batch_idx].views()[row_idx]
            };
            let len = (raw as u32) as usize;
            if len > 12 {
                debug_assert!(SINGLE_ARRAY || batch_idx == sole_owner);
                live = live.saturating_add(len);
            }
            views.push(raw);
        }
        None
    };
    (nulls, live)
}

fn gather_with_shared_remap<T: ByteViewType>(
    typed: &[&GenericByteViewArray<T>],
    indices: &[impl GatherIndex],
    any_nulls: bool,
    remap: &SharedViewRemap,
    mut views: Vec<u128>,
) -> ArrayRef {
    let mut nulls = any_nulls.then(|| NullBufferBuilder::new(indices.len()));
    let mut any_out_of_line = false;
    for index in indices {
        let (batch_idx, row_idx) = index.coords();
        let arr = typed[batch_idx];
        if let Some(nulls) = nulls.as_mut() {
            if arr.is_null(row_idx) {
                views.push(0);
                nulls.append_null();
                continue;
            }
            nulls.append_non_null();
        }
        let raw = arr.views()[row_idx];
        if (raw as u32) <= 12 {
            views.push(raw);
        } else {
            any_out_of_line = true;
            let bv = ByteView::from(raw);
            let new_buf_idx = remap.flat_remap
                [remap.array_buf_offsets[batch_idx] + bv.buffer_index as usize];
            views.push(bv.with_buffer_index(new_buf_idx).as_u128());
        }
    }
    let out_buffers: Arc<[Buffer]> = if any_out_of_line {
        Arc::clone(&remap.buffers)
    } else {
        Arc::from([])
    };
    // SAFETY: Inline views are copied verbatim from valid source arrays;
    // out-of-line views remap `buffer_index` through the precomputed
    // `(batch_idx, src_buf_idx) -> unique_buf_idx` table referencing
    // identical `(ptr, len)` buffers in `remap.buffers`. Null rows carry 0 views.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            views.into(),
            out_buffers,
            nulls.and_then(|mut b| b.finish()),
        )
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

/// Planned byte-view gather returning `(array, reused_source_buffers)`.
pub(super) fn gather_byte_views_with_plan<T: ByteViewType>(
    arrays: &[&dyn Array],
    indices: &[impl GatherIndex],
    plan: &ByteViewColumnPlan,
) -> Result<(ArrayRef, bool)> {
    if indices.is_empty() {
        return Ok((new_empty_array(&T::DATA_TYPE), true));
    }
    let mut typed = Vec::with_capacity(arrays.len());
    for &array in arrays {
        let view = array
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "expected {} array during planned byte-view gather, got {}",
                    T::DATA_TYPE,
                    array.data_type()
                ))
            })?;
        typed.push(view);
    }
    let mut views = Vec::new();
    views.try_reserve_exact(indices.len()).map_err(|error| {
        DataFusionError::ResourcesExhausted(format!(
            "byte-view gather could not reserve {} views: {error}",
            indices.len()
        ))
    })?;
    match plan {
        ByteViewColumnPlan::InlineOnly { any_nulls } => Ok((
            gather_inline_views::<T>(&typed, indices, *any_nulls, views),
            true,
        )),
        ByteViewColumnPlan::Shared { any_nulls, remap } => Ok((
            gather_with_shared_remap::<T>(&typed, indices, *any_nulls, remap, views),
            true,
        )),
        ByteViewColumnPlan::Compact {
            any_nulls,
            copy_limit,
            remap,
        } => {
            // Check live out-of-line bytes before allocating or copying so
            // dense batches share via `remap` with zero wasted memmoves.
            let mut live_bytes = 0usize;
            for index in indices {
                let (batch_idx, row_idx) = index.coords();
                let arr = typed[batch_idx];
                if *any_nulls && arr.is_null(row_idx) {
                    continue;
                }
                let len = arr.views()[row_idx] as u32;
                if len > 12 {
                    live_bytes = live_bytes.saturating_add(len as usize);
                    if live_bytes > *copy_limit {
                        break;
                    }
                }
            }
            if live_bytes == 0 {
                Ok((
                    gather_inline_views::<T>(&typed, indices, *any_nulls, views),
                    true,
                ))
            } else if live_bytes > *copy_limit {
                if let Some(remap) = remap {
                    Ok((
                        gather_with_shared_remap::<T>(
                            &typed, indices, *any_nulls, remap, views,
                        ),
                        true,
                    ))
                } else {
                    Ok((
                        share_byte_views::<T>(&typed, indices, *any_nulls, views)?,
                        true,
                    ))
                }
            } else {
                compact_byte_views::<T>(&typed, indices, *any_nulls, *copy_limit, views)
            }
        }
    }
}

/// Single-pass compact gather for `Utf8View`/`BinaryView` columns.
///
/// Avoids Arrow's `interleave_views` buffer deduplication (`BTreeMap` + cloning
/// every input batch's backing buffers) followed by a full second-pass `gc()`,
/// while preventing memory amplification when overlapping rows reference multiple
/// buffer-owning arrays.
pub(super) fn gather_byte_views<T: ByteViewType>(
    arrays: &[&dyn Array],
    indices: &[impl GatherIndex],
    share_views: bool,
) -> Result<ArrayRef> {
    gather_byte_views_tracked::<T>(arrays, indices, share_views).map(|(array, _)| array)
}

/// Variant of [`gather_byte_views`] returning `(array, reused_source_buffers)` so
/// callers that already charge input batches do not double-charge shared `data_buffers`.
pub(super) fn gather_byte_views_tracked<T: ByteViewType>(
    arrays: &[&dyn Array],
    indices: &[impl GatherIndex],
    share_views: bool,
) -> Result<(ArrayRef, bool)> {
    if indices.is_empty() {
        return Ok((new_empty_array(&T::DATA_TYPE), true));
    }
    let mut typed = Vec::with_capacity(arrays.len());
    let mut any_nulls = false;
    let mut owner_count = 0usize;
    let mut sole_owner = 0usize;
    for (idx, &array) in arrays.iter().enumerate() {
        let view = array
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "expected {} array during byte-view gather, got {}",
                    T::DATA_TYPE,
                    array.data_type()
                ))
            })?;
        any_nulls |= view.null_count() > 0;
        if !view.data_buffers().is_empty() {
            owner_count += 1;
            sole_owner = idx;
        }
        typed.push(view);
    }

    let mut views = Vec::new();
    views.try_reserve_exact(indices.len()).map_err(|error| {
        DataFusionError::ResourcesExhausted(format!(
            "byte-view gather could not reserve {} views: {error}",
            indices.len()
        ))
    })?;

    if owner_count == 0 {
        return Ok((
            gather_inline_views::<T>(&typed, indices, any_nulls, views),
            true,
        ));
    }

    if owner_count == 1 {
        let owner = typed[sole_owner];
        let (nulls, live) = if typed.len() == 1 {
            collect_single_owner_views::<T, true>(
                &typed, sole_owner, indices, any_nulls, &mut views,
            )
        } else {
            collect_single_owner_views::<T, false>(
                &typed, sole_owner, indices, any_nulls, &mut views,
            )
        };
        if live == 0 {
            // SAFETY: All non-null gathered views are inline (len <= 12).
            let out = unsafe {
                GenericByteViewArray::<T>::new_unchecked(
                    views.into(),
                    vec![].into(),
                    nulls,
                )
            };
            debug_assert!(out.to_data().validate_full().is_ok());
            return Ok((Arc::new(out), true));
        }
        // SAFETY: Every non-null out-of-line view originates from `owner` and
        // references its buffers; rows from any other array in `typed` are null or
        // inline because those arrays have empty `data_buffers()`.
        let out = unsafe {
            GenericByteViewArray::<T>::new_unchecked(
                views.into(),
                Arc::clone(owner.data_buffers()),
                nulls,
            )
        };
        if !share_views {
            let total_buf = owner
                .data_buffers()
                .iter()
                .fold(0usize, |acc, b| acc.saturating_add(b.capacity()));
            if should_compact_byte_view(total_buf, live) {
                return Ok((Arc::new(out.gc()), false));
            }
        }
        debug_assert!(out.to_data().validate_full().is_ok());
        return Ok((Arc::new(out), true));
    }

    let buffer_count = typed.iter().fold(0usize, |n, array| {
        n.saturating_add(array.data_buffers().len())
    });

    if share_views {
        return Ok((
            share_byte_views::<T>(&typed, indices, any_nulls, views)?,
            true,
        ));
    }

    let mut seen_ptrs = HashSet::with_capacity(buffer_count);
    let mut total_src_buf = 0usize;
    for arr in &typed {
        for b in arr.data_buffers().iter() {
            if seen_ptrs.insert(b.as_ptr() as usize) {
                total_src_buf = total_src_buf.saturating_add(b.capacity());
            }
        }
    }
    let copy_limit = total_src_buf / 2;
    compact_byte_views::<T>(&typed, indices, any_nulls, copy_limit, views)
}

/// Compact backing buffers of `Utf8View`/`BinaryView` arrays when `interleave` or
/// `take` retains more than 2x the live out-of-line bytes referenced by the array.
pub fn compact_byte_view_array(array: ArrayRef) -> ArrayRef {
    fn compact<T: ByteViewType>(array: ArrayRef) -> ArrayRef {
        if let Some(view) = array.as_any().downcast_ref::<GenericByteViewArray<T>>()
            && !view.data_buffers().is_empty()
        {
            let total_buf = view
                .data_buffers()
                .iter()
                .fold(0usize, |acc, b| acc.saturating_add(b.capacity()));
            let live = view.total_buffer_bytes_used();
            if should_compact_byte_view(total_buf, live) {
                return Arc::new(view.gc());
            }
        }
        array
    }
    match array.data_type() {
        DataType::Utf8View => compact::<StringViewType>(array),
        DataType::BinaryView => compact::<BinaryViewType>(array),
        _ => array,
    }
}
