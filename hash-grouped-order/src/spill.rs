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

//! Radix hash-partitioned spilling and heavy-hitter external
//! [`SortExec`](datafusion::physical_plan::sorts::sort::SortExec) fallback.

mod external_sort;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Instant;

use datafusion::arrow::array::{ArrayRef, UInt32Array};
use datafusion::arrow::buffer::ScalarBuffer;
use datafusion::arrow::compute::take;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::hash_utils::{RandomState, create_hashes};
use datafusion::common::utils::memory::RecordBatchMemoryCounter;
use datafusion::common::{Result, internal_err};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::execution::spill_file::SpillFile;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::spill::SpillManager;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryFutureExt};

use crate::config::{CooperativeBudget, SpillConfig};
use crate::gather::{ScratchReservation, contains_dictionary};
use crate::stream::maybe_yield;

#[cfg(test)]
use datafusion::arrow::compute::SortOptions;
#[cfg(test)]
use datafusion::execution::TaskContext;
pub(crate) use external_sort::{ExternalSortAdapter, open_external_sort_stream};

/// Completed IPC files in arrival order, with their dictionary-rotation metadata
/// charged until replay finishes or is cancelled.
pub(crate) struct SpillRun {
    files: Vec<Arc<dyn SpillFile>>,
    // Keep `None` when `file_bytes == 0`. Dictionary runs transfer their
    // handle charge to an unspillable reservation so queued runs do not pin a
    // `can_spill = true` registration in `FairSpillPool` and divide the fair
    // share of downstream replay or external `SortExec`.
    _memory: Option<MemoryReservation>,
}

/// One disk-backed radix partition stored in an ordered sequence of IPC files.
///
/// Every row sharing the same canonical `partition_by` key is guaranteed to reside
/// in the same [`SpillBucket`]. Its reader retains the file during replay.
pub(crate) struct SpillBucket {
    pub(crate) file: Arc<SpillRun>,
    pub(crate) depth: usize,
}

/// Partitions incoming batches into `R` hash-radix buckets backed by DataFusion's
/// [`SpillManager`].
pub(crate) struct RadixSpillPartitioner<'a> {
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    random_state: RandomState,
    shift: u32,
    bucket_mask: usize,
    spill_buffer_rows: usize,
    depth: usize,
    buckets: Vec<SequentialSpillWriter>,
    /// Reusable hash scratch buffer (bounded to `<= spill_buffer_rows`).
    hashes: Vec<u64>,
    /// Per-bucket row counts for the active chunk (`len == R`).
    bucket_counts: Vec<u32>,
    /// CSR bucket offset boundaries for the active chunk (`len == R + 1`).
    bucket_offsets: Vec<u32>,
    /// Reusable flat CSR row-index buffer (bounded to `<= spill_buffer_rows`).
    row_indices: Vec<u32>,
    // FairSpillPool applies its limit per reservation, so input, scratch and all
    // buckets must charge this same reservation. DataFusion uses &self methods.
    memory: &'a MemoryReservation,
    scratch_bytes: usize,
}

fn validate_batch_row_count(num_rows: usize) -> Result<()> {
    if num_rows > u32::MAX as usize {
        return internal_err!(
            "HashGroupedOrder batch count or batch row count exceeded u32 capacity"
        );
    }
    Ok(())
}

impl<'a> RadixSpillPartitioner<'a> {
    pub(crate) fn try_new(
        spill_manager: SpillManager,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        config: SpillConfig,
        depth: usize,
        memory: &'a MemoryReservation,
    ) -> Result<Self> {
        let num_buckets = config.radix_buckets;
        let spill_buffer_rows = config.spill_buffer_rows.max(1);
        let csr_meta_elems = num_buckets
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| {
                datafusion::common::DataFusionError::ResourcesExhausted(
                    "radix bucket storage size overflow".to_owned(),
                )
            })?;
        let fixed_bytes = num_buckets
            .checked_mul(size_of::<SequentialSpillWriter>())
            .and_then(|b| b.checked_add(csr_meta_elems.checked_mul(size_of::<u32>())?))
            .ok_or_else(|| {
                datafusion::common::DataFusionError::ResourcesExhausted(
                    "radix bucket storage size overflow".to_owned(),
                )
            })?;
        memory.try_grow(fixed_bytes)?;
        // Independent deterministic seed per recursion depth so recursive splits
        // re-distribute non-identical keys cleanly.
        let seed = 0x9e37_79b9_7f4a_7c15_u64.wrapping_mul((depth as u64).wrapping_add(1));
        let random_state = RandomState::with_seed(seed);
        // Use upper hash bits at depth 0 to decorrelate from DataFusion's upstream
        // RepartitionExec(Hash(p)) lower bits!
        let shift = if depth == 0 { 32 } else { 0 };
        Ok(Self {
            buckets: (0..num_buckets)
                .map(|_| {
                    SequentialSpillWriter::new(spill_manager.clone(), spill_buffer_rows)
                })
                .collect(),
            partition_by,
            random_state,
            shift,
            bucket_mask: num_buckets - 1,
            spill_buffer_rows,
            depth,
            hashes: Vec::new(),
            bucket_counts: vec![0; num_buckets],
            bucket_offsets: vec![0; num_buckets + 1],
            row_indices: Vec::new(),
            memory,
            scratch_bytes: fixed_bytes,
        })
    }

    fn fixed_scratch_bytes(&self) -> usize {
        self.buckets.capacity() * size_of::<SequentialSpillWriter>()
            + self.bucket_counts.capacity() * size_of::<u32>()
            + self.bucket_offsets.capacity() * size_of::<u32>()
    }

    fn scratch_bytes_for(&self, chunk_rows: usize) -> Result<usize> {
        let overflow = || {
            datafusion::common::DataFusionError::ResourcesExhausted(
                "radix scratch size overflow".to_owned(),
            )
        };
        let hash_cap = self.hashes.capacity().max(chunk_rows);
        let index_cap = self.row_indices.capacity().max(chunk_rows);
        self.fixed_scratch_bytes()
            .checked_add(
                hash_cap
                    .checked_mul(size_of::<u64>())
                    .ok_or_else(overflow)?,
            )
            .and_then(|b| b.checked_add(index_cap.checked_mul(size_of::<u32>())?))
            .ok_or_else(overflow)
    }

    /// Admit scratch for `chunk_rows` before any bucket writes occur.
    /// Returns `Ok(false)` on memory admission failure; spill I/O errors are fatal.
    fn reserve_chunk_scratch(&mut self, chunk_rows: usize) -> Result<bool> {
        let required = self.scratch_bytes_for(chunk_rows)?;
        let additional = required.saturating_sub(self.scratch_bytes);
        if additional == 0 {
            return Ok(true);
        }
        if admit_with_flush(&mut self.buckets, self.memory, |memory| {
            memory.try_grow(additional)
        })? {
            self.scratch_bytes += additional;
            return Ok(true);
        }
        Ok(false)
    }

    /// Hash-partition `batch` by canonical `partition_by` keys and spill full buckets.
    /// Returns `None` on memory admission failure. The caller may retry the
    /// original input through sequential spilling; all other errors are fatal.
    pub(crate) fn append_batch(&mut self, batch: &RecordBatch) -> Result<Option<()>> {
        let num_rows = batch.num_rows();
        validate_batch_row_count(num_rows)?;
        if num_rows == 0 {
            return Ok(Some(()));
        }
        let mut offset = 0;
        while offset < num_rows {
            let len = (num_rows - offset).min(self.spill_buffer_rows);
            if !self.reserve_chunk_scratch(len)? {
                return Ok(None);
            }
            let appended = if offset == 0 && len == num_rows {
                self.append_chunk(batch)?
            } else {
                let slice = batch.slice(offset, len);
                self.append_chunk(&slice)?
            };
            if !appended {
                let actual_scratch = self.scratch_bytes_for(0)?;
                if self.scratch_bytes > actual_scratch {
                    self.memory.shrink(self.scratch_bytes - actual_scratch);
                    self.scratch_bytes = actual_scratch;
                }
                return Ok(None);
            }
            offset += len;
        }
        Ok(Some(()))
    }

    fn append_chunk(&mut self, chunk: &RecordBatch) -> Result<bool> {
        let chunk_rows = chunk.num_rows();
        if chunk_rows == 0 {
            return Ok(true);
        }

        let mut evaluation = ScratchReservation::new(self.memory);
        let mut part_arrays = Vec::with_capacity(self.partition_by.len());
        for expr in &self.partition_by {
            let array = expr.evaluate(chunk)?.into_array(chunk_rows)?;
            if !expr.is::<Column>() {
                let bytes = array.get_array_memory_size();
                if !admit_with_flush(&mut self.buckets, self.memory, |_| {
                    evaluation.try_grow(bytes)
                })? {
                    drop(array);
                    drop(part_arrays);
                    drop(evaluation);
                    return Ok(false);
                }
            }
            part_arrays.push(array);
        }

        self.hashes.clear();
        if self.hashes.capacity() < chunk_rows {
            self.hashes.try_reserve_exact(chunk_rows).map_err(|e| {
                datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
            })?;
        }
        self.hashes.resize(chunk_rows, 0);
        create_hashes(&part_arrays, &self.random_state, &mut self.hashes)?;
        drop(part_arrays);
        drop(evaluation);

        self.row_indices.clear();
        if self.row_indices.capacity() < chunk_rows {
            self.row_indices
                .try_reserve_exact(chunk_rows)
                .map_err(|e| {
                    datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
                })?;
        }
        self.row_indices.resize(chunk_rows, 0);

        // Pass 1: count rows per radix bucket.
        self.bucket_counts.fill(0);
        for &h in &self.hashes {
            let bucket = ((h >> self.shift) as usize) & self.bucket_mask;
            self.bucket_counts[bucket] += 1;
        }

        // Fast path: all rows in this chunk hash to a single bucket.
        let first_bucket = ((self.hashes[0] >> self.shift) as usize) & self.bucket_mask;
        if self.bucket_counts[first_bucket] as usize == chunk_rows {
            return append_to_bucket(
                &mut self.buckets,
                first_bucket,
                chunk.clone(),
                self.memory,
            );
        }

        // Prefix sum into CSR offsets `bucket_offsets[0..=R]`.
        self.bucket_offsets[0] = 0;
        for bucket in 0..self.buckets.len() {
            self.bucket_offsets[bucket + 1] =
                self.bucket_offsets[bucket] + self.bucket_counts[bucket];
        }

        // Pass 2: scatter row indices into flat CSR while restoring exact bucket counts.
        self.bucket_counts.fill(0);
        for (row_idx, &h) in self.hashes.iter().enumerate() {
            let bucket = ((h >> self.shift) as usize) & self.bucket_mask;
            let dst = (self.bucket_offsets[bucket] + self.bucket_counts[bucket]) as usize;
            self.row_indices[dst] = row_idx as u32;
            self.bucket_counts[bucket] += 1;
        }

        let indices = ScalarBuffer::from(std::mem::take(&mut self.row_indices));
        let result = (|| {
            for bucket in 0..self.buckets.len() {
                let start = self.bucket_offsets[bucket] as usize;
                let end = self.bucket_offsets[bucket + 1] as usize;
                if start == end {
                    continue;
                }
                let bucket_indices =
                    UInt32Array::new(indices.slice(start, end - start), None);
                let batch = take_record_batch(chunk, &bucket_indices)?;
                // The writer charges the actual retained batch, or flushes it
                // synchronously when the shared reservation has no headroom.
                if !append_to_bucket(&mut self.buckets, bucket, batch, self.memory)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        // All bucket slices are gone, including on error, so recover the same
        // allocation and retain its scratch charge for the next chunk.
        self.row_indices = indices
            .into_inner()
            .into_vec::<u32>()
            .expect("radix index buffer has no remaining slices");
        result
    }

    pub(crate) async fn finish(
        mut self,
        run_memory: &MemoryReservation,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<Vec<SpillBucket>> {
        // Release chunk scratch before flushing and admitting final file handles;
        // `finish` consumes `self` and never partitions another chunk.
        drop(std::mem::take(&mut self.hashes));
        drop(std::mem::take(&mut self.row_indices));
        drop(std::mem::take(&mut self.bucket_counts));
        drop(std::mem::take(&mut self.bucket_offsets));
        let fixed_buckets = self.buckets.capacity() * size_of::<SequentialSpillWriter>();
        if self.scratch_bytes > fixed_buckets {
            self.memory.shrink(self.scratch_bytes - fixed_buckets);
            self.scratch_bytes = fixed_buckets;
        }

        // Flush every staged bucket before admitting completed dictionary file
        // handles so peer buckets release their staged memory first.
        let mut pending = Vec::new();
        for (idx, bucket) in self.buckets.iter_mut().enumerate() {
            if !bucket.staged.is_empty() {
                if let Some(file) = bucket.flush_staged(None, self.memory)? {
                    pending.push((idx, file));
                }
                maybe_yield(budget, clock).await;
            }
        }
        for (idx, file) in pending {
            self.buckets[idx].push_completed_file(file, self.memory)?;
        }

        let mut output = Vec::new();
        for bucket in &mut self.buckets {
            if let Some(file) = bucket.finish_flushed(self.memory, run_memory)? {
                output.push(SpillBucket {
                    file,
                    depth: self.depth + 1,
                });
            }
            maybe_yield(budget, clock).await;
        }
        Ok(output)
    }
}

impl Drop for RadixSpillPartitioner<'_> {
    fn drop(&mut self) {
        let retained_bytes: usize = self
            .buckets
            .iter()
            .map(|b| b.staged_bytes + b.file_bytes)
            .sum();
        drop(std::mem::take(&mut self.buckets));
        drop(std::mem::take(&mut self.hashes));
        drop(std::mem::take(&mut self.row_indices));
        drop(std::mem::take(&mut self.bucket_counts));
        drop(std::mem::take(&mut self.bucket_offsets));
        self.memory.shrink(self.scratch_bytes + retained_bytes);
    }
}

/// Flush every bucket with staged rows first so all staged memory returns to
/// `memory` before admitting completed dictionary file handles. Returns
/// `Ok(None)` when a completed file handle cannot be admitted, `Ok(Some(flushed))`
/// on success, and `Err` on fatal spill I/O errors.
fn flush_all_buckets(
    buckets: &mut [SequentialSpillWriter],
    extra: Option<(usize, Arc<dyn SpillFile>)>,
    memory: &MemoryReservation,
) -> Result<Option<bool>> {
    let mut pending = Vec::new();
    if let Some(item) = extra {
        pending.push(item);
    }
    let mut flushed = false;
    for (idx, bucket) in buckets.iter_mut().enumerate() {
        if !bucket.staged.is_empty() {
            if let Some(file) = bucket.flush_staged(None, memory)? {
                pending.push((idx, file));
            }
            flushed = true;
        }
    }
    for (idx, file) in pending {
        if let Err(error) = buckets[idx].push_completed_file(file, memory) {
            if crate::engine::is_resources_exhausted(&error) {
                return Ok(None);
            }
            return Err(error);
        }
    }
    Ok(Some(flushed))
}

/// Append `batch` to `buckets[bucket_idx]`. Returns `Ok(false)` only when a
/// completed dictionary spill file handle cannot be admitted even after
/// flushing every sibling bucket's staged rows. Spill I/O errors remain fatal.
fn append_to_bucket(
    buckets: &mut [SequentialSpillWriter],
    bucket_idx: usize,
    batch: RecordBatch,
    memory: &MemoryReservation,
) -> Result<bool> {
    let Some(file) = buckets[bucket_idx].append_or_flush_staged(batch, memory)? else {
        return Ok(true);
    };
    match buckets[bucket_idx].push_completed_file(Arc::clone(&file), memory) {
        Ok(()) => return Ok(true),
        Err(error) if crate::engine::is_resources_exhausted(&error) => {}
        Err(error) => return Err(error),
    }
    Ok(flush_all_buckets(buckets, Some((bucket_idx, file)), memory)?.is_some())
}

/// Try `admit`; on memory exhaustion, flush staged buckets once and retry once.
/// Returns `Ok(false)` on admission denial; spill I/O and non-memory errors
/// remain fatal.
fn admit_with_flush(
    buckets: &mut [SequentialSpillWriter],
    memory: &MemoryReservation,
    mut admit: impl FnMut(&MemoryReservation) -> Result<()>,
) -> Result<bool> {
    match admit(memory) {
        Ok(()) => Ok(true),
        Err(error) if crate::engine::is_resources_exhausted(&error) => {
            if flush_all_buckets(buckets, None, memory)? != Some(true) {
                return Ok(false);
            }
            match admit(memory) {
                Ok(()) => Ok(true),
                Err(error) if crate::engine::is_resources_exhausted(&error) => Ok(false),
                Err(error) => Err(error),
            }
        }
        Err(error) => Err(error),
    }
}

enum SpillSinkOp<'a> {
    Append(&'a RecordBatch),
    Finish,
}

type SpillSink =
    Box<dyn FnMut(SpillSinkOp<'_>) -> Result<Option<Arc<dyn SpillFile>>> + Send>;

fn open_spill_sink(spill_manager: &SpillManager, msg: &str) -> Result<SpillSink> {
    let mut file = spill_manager.create_in_progress_file(msg)?;
    Ok(Box::new(move |op| match op {
        SpillSinkOp::Append(batch) => {
            file.append_batch(batch)?;
            Ok(None)
        }
        SpillSinkOp::Finish => file.finish(),
    }))
}

/// Spill an arbitrary stream + pre-buffered batches straight to disk files so
/// DataFusion's external [`SortExec`](datafusion::physical_plan::sorts::sort::SortExec)
/// can sort them under strict memory bounds.
///
/// Non-dictionary batches share one incremental file. Dictionary schemas rotate
/// at every flush: Arrow's IPC dictionary tracker retains whole input buffers
/// (including keys), even after writing equal dictionaries from newer batches.
/// Finishing releases those buffers before staging charges are refunded.
/// The caller supplies the same reservation on every operation. On cancellation,
/// it must drop the writer before releasing `staged_bytes` and `file_bytes`, either
/// explicitly (the radix partitioner) or by dropping the reservation (the driver).
pub(crate) struct SequentialSpillWriter {
    spill_manager: SpillManager,
    staged: Vec<RecordBatch>,
    staged_rows: usize,
    buffer_row_limit: usize,
    in_progress: Option<SpillSink>,
    counted: RecordBatchMemoryCounter,
    staged_bytes: usize,
    has_dictionaries: bool,
    files: Vec<Arc<dyn SpillFile>>,
    file_bytes: usize,
}

impl SequentialSpillWriter {
    pub(crate) fn new(spill_manager: SpillManager, buffer_row_limit: usize) -> Self {
        let has_dictionaries = spill_manager
            .schema()
            .fields()
            .iter()
            .any(|field| contains_dictionary(field.data_type()));
        Self {
            spill_manager,
            staged: Vec::new(),
            staged_rows: 0,
            buffer_row_limit: buffer_row_limit.max(1),
            in_progress: None,
            counted: RecordBatchMemoryCounter::new(),
            staged_bytes: 0,
            has_dictionaries,
            files: Vec::new(),
            file_bytes: 0,
        }
    }

    pub(crate) fn append_or_flush_staged(
        &mut self,
        batch: RecordBatch,
        memory: &MemoryReservation,
    ) -> Result<Option<Arc<dyn SpillFile>>> {
        if batch.num_rows() == 0 {
            return Ok(None);
        }
        if self.staged_rows.saturating_add(batch.num_rows()) >= self.buffer_row_limit {
            // The current upstream quantum is written before the next await.
            return self.flush_staged(Some(batch), memory);
        }
        let handles = batch.num_columns() * size_of::<ArrayRef>();
        let capacity = if self.staged.len() == self.staged.capacity() {
            self.staged.len().saturating_mul(2).max(1)
        } else {
            self.staged.capacity()
        };
        let bytes = self.counted.count_batch_with_array_overhead(&batch)
            + handles
            + (capacity - self.staged.capacity()) * size_of::<RecordBatch>();
        if let Err(error) = memory.try_grow(bytes) {
            if !crate::engine::is_resources_exhausted(&error) {
                return Err(error);
            }
            // No free staging slot is required to make disk progress under
            // pressure. Spill both the retained prefix and this exact row slice.
            return self.flush_staged(Some(batch), memory);
        }
        self.staged_bytes += bytes;
        self.staged
            .try_reserve_exact(capacity - self.staged.len())
            .map_err(|e| {
                datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
            })?;
        self.staged_rows += batch.num_rows();
        self.staged.push(batch);
        Ok(None)
    }

    pub(crate) fn append_batch(
        &mut self,
        batch: RecordBatch,
        memory: &MemoryReservation,
    ) -> Result<()> {
        if let Some(file) = self.append_or_flush_staged(batch, memory)? {
            self.push_completed_file(file, memory)?;
        }
        Ok(())
    }

    fn flush_staged(
        &mut self,
        next: Option<RecordBatch>,
        memory: &MemoryReservation,
    ) -> Result<Option<Arc<dyn SpillFile>>> {
        let mut completed = None;
        if !self.staged.is_empty() || next.is_some() {
            let mut sink = match self.in_progress.take() {
                Some(sink) => sink,
                None => open_spill_sink(
                    &self.spill_manager,
                    "HashGroupedOrder spill staging",
                )?,
            };
            // Keep staged rows and their charge until all writes succeed. In
            // particular, opening a spill file can fail with ResourcesExhausted.
            for batch in self.staged.iter().chain(next.as_ref()) {
                let rows = batch.num_rows();
                if rows == 0 {
                    continue;
                }
                if rows <= self.buffer_row_limit {
                    sink(SpillSinkOp::Append(batch))?;
                } else {
                    let mut offset = 0;
                    while offset < rows {
                        let len = (rows - offset).min(self.buffer_row_limit);
                        let slice = batch.slice(offset, len);
                        sink(SpillSinkOp::Append(&slice))?;
                        offset += len;
                    }
                }
            }
            if self.has_dictionaries {
                // Drop the encoder on both success and failure, before any
                // batch charge can be released or the caller can yield.
                completed = sink(SpillSinkOp::Finish)?;
            } else {
                self.in_progress = Some(sink);
            }
        }
        drop(next);
        drop(std::mem::take(&mut self.staged));
        self.staged_rows = 0;
        self.counted = RecordBatchMemoryCounter::new();
        memory.shrink(std::mem::take(&mut self.staged_bytes));
        Ok(completed)
    }

    pub(crate) fn push_completed_file(
        &mut self,
        file: Arc<dyn SpillFile>,
        memory: &MemoryReservation,
    ) -> Result<()> {
        if self.files.len() == self.files.capacity() {
            // File handles also need admission; many dictionary quanta must
            // not turn bounded buffer retention into unbounded metadata.
            let slot_bytes = size_of::<Arc<dyn SpillFile>>();
            let additional = self.files.capacity().max(1);
            let bytes = additional.checked_mul(slot_bytes).ok_or_else(|| {
                datafusion::common::DataFusionError::ResourcesExhausted(
                    "spill file handle size overflow".to_owned(),
                )
            })?;
            memory.try_grow(bytes)?;
            self.file_bytes += bytes;
            self.files.try_reserve_exact(additional).map_err(|error| {
                datafusion::common::DataFusionError::ResourcesExhausted(error.to_string())
            })?;
        }
        self.files.push(file);
        Ok(())
    }

    fn flush_with(
        &mut self,
        next: Option<RecordBatch>,
        memory: &MemoryReservation,
    ) -> Result<()> {
        if let Some(file) = self.flush_staged(next, memory)? {
            // The encoder and its batches are gone. Reuse reclaimed headroom
            // for the completed-file handle before retaining it across a yield.
            self.push_completed_file(file, memory)?;
        }
        Ok(())
    }

    fn finish_flushed(
        &mut self,
        memory: &MemoryReservation,
        run_memory: &MemoryReservation,
    ) -> Result<Option<Arc<SpillRun>>> {
        debug_assert!(self.staged.is_empty());
        if let Some(mut sink) = self.in_progress.take()
            && let Some(file) = sink(SpillSinkOp::Finish)?
        {
            self.files = vec![file];
        }
        if self.files.is_empty() {
            return Ok(None);
        }
        let file_bytes = std::mem::take(&mut self.file_bytes);
        Ok(Some(Arc::new(SpillRun {
            files: std::mem::take(&mut self.files),
            _memory: transfer_spill_run_memory(memory, run_memory, file_bytes),
        })))
    }

    pub(crate) fn finish_into(
        &mut self,
        memory: &MemoryReservation,
        run_memory: &MemoryReservation,
    ) -> Result<Option<Arc<SpillRun>>> {
        self.flush_with(None, memory)?;
        self.finish_flushed(memory, run_memory)
    }

    pub(crate) fn finish(
        &mut self,
        memory: &MemoryReservation,
    ) -> Result<Option<Arc<SpillRun>>> {
        self.finish_into(memory, memory)
    }
}

/// Transfer already-admitted dictionary spill-file handle bytes into
/// `run_memory` (typically unspillable) without changing `pool.reserved()`.
fn transfer_spill_run_memory(
    from: &MemoryReservation,
    to: &MemoryReservation,
    bytes: usize,
) -> Option<MemoryReservation> {
    if bytes == 0 {
        return None;
    }
    if from.consumer() == to.consumer() {
        return Some(from.split(bytes));
    }
    let owned = to.new_empty();
    from.shrink(bytes);
    owned.grow(bytes);
    Some(owned)
}

/// Open the unbuffered spill reader on the first poll.
pub(crate) fn open_spill_file_stream(
    spill_manager: SpillManager,
    file: Arc<SpillRun>,
) -> SendableRecordBatchStream {
    let schema = Arc::clone(spill_manager.schema());
    let streams = futures::stream::iter(0..file.files.len()).flat_map(move |index| {
        let spill_manager = spill_manager.clone();
        let file = Arc::clone(&file.files[index]);
        let reader =
            async move { spill_manager.read_spill_as_stream_unbuffered(file, None) };
        reader.try_flatten_stream()
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, streams))
}

fn take_record_batch(batch: &RecordBatch, indices: &UInt32Array) -> Result<RecordBatch> {
    let mut columns = Vec::with_capacity(batch.num_columns());
    for column in batch.columns() {
        columns.push(crate::gather::compact_byte_view_array(take(
            column.as_ref(),
            indices,
            None,
        )?));
    }
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}
