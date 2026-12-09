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

//! Owns accepted nonempty input batches and their DataFusion memory charge
//! until committed work and every live consumer have advanced far enough to
//! release each whole batch.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::utils::memory::RecordBatchMemoryCounter;
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;

use crate::execution::common::compaction::{
    compact_column, estimate_column_bytes, supports_flat_compaction,
};
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::matching::{
    PartitionKeyBatch, PartitionKeyRows, key_memory_overflow,
};

/// Distinguishes a live history batch from a detached pinned-rows batch so
/// `group_bounds`/`key_rows`/`partition_end` never misindex `batches`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HistoryBatchRef {
    Live(usize),
    Pinned(usize),
}

struct PinnedRows {
    batch: Option<RecordBatch>,
    columns: Box<[usize]>,
    row_ids: Box<[usize]>,
    // Declared last so arrays and slices drop before releasing the lease.
    memory: MemoryReservation,
}

/// Resumable preparation state for syncing detached pinned rows.
///
/// Estimates and pre-admits compacted output bytes on a private reservation
/// while existing pins remain intact, then compacts columns via Arrow
/// `take`/`interleave` + byte-view `gc()` in bounded cooperative chunks.
pub(crate) struct PinnedRowsPrep {
    rows: Box<[usize]>,
    cols: Box<[usize]>,
    sources: Vec<HistoryBatchRef>,
    indices: Vec<(usize, usize)>,
    estimated_bytes: usize,
    next_estimate_col: usize,
    admitted: bool,
    compacted_cols: Vec<ArrayRef>,
    // Declared last so compacted arrays drop before releasing the lease on
    // error or cancellation.
    new_memory: MemoryReservation,
}

#[cfg(test)]
impl PinnedRowsPrep {
    pub(crate) fn is_admitted(&self) -> bool {
        self.admitted
    }
}

/// Whole input batches retained with absolute row coordinates and memory
/// accounting.
pub struct SharedHistoryBuffer {
    /// Schema shared by every buffered batch.
    schema: SchemaRef,
    /// Batches and their absolute starting row indices.
    batches: VecDeque<HistoryBatch>,
    /// Compact detached rows preserved across batch evictions.
    pinned: PinnedRows,
    /// Total rows appended since stream start. This never decreases.
    total_rows_appended: usize,
    /// Accounts retained slot capacity and serves as the consumer template for
    /// per-batch reservations.
    reservation: MemoryReservation,
}

struct HistoryBatch {
    batch: RecordBatch,
    /// Absolute start index in the input stream.
    start_row: usize,
    /// Absolute end-exclusive index in the input stream.
    end_row: usize,
    keys: Arc<PartitionKeyBatch>,
    /// Releases this batch's Arrow memory charge when the batch is dropped.
    _reservation: MemoryReservation,
    /// One lease shared by every zero-copy chunk of an oversized input batch.
    _shared_backing: Option<Arc<MemoryReservation>>,
}

impl SharedHistoryBuffer {
    /// Create a new shared history buffer.
    pub fn new(schema: SchemaRef, reservation: MemoryReservation) -> Self {
        let pinned = PinnedRows {
            batch: None,
            columns: Box::default(),
            row_ids: Box::default(),
            memory: reservation.new_empty(),
        };
        Self {
            schema,
            batches: VecDeque::new(),
            pinned,
            total_rows_appended: 0,
            reservation,
        }
    }

    /// Append an accepted batch after reserving its Arrow array memory.
    ///
    /// Empty batches are ignored; nonempty batches must use the buffer schema.
    #[cfg(test)]
    pub fn append(&mut self, batch: RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let memory = self.admit_input(&batch, false)?;
        use datafusion::arrow::datatypes::Schema;
        let keys = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &datafusion::arrow::record_batch::RecordBatchOptions::new()
                .with_row_count(Some(batch.num_rows())),
        )?;
        let key_memory = memory.new_empty();
        let keys = PartitionKeyBatch::new(keys, key_memory);
        self.append_admitted(batch, keys, memory, None)?;
        Ok(())
    }

    pub(crate) fn validate_batch_schema(
        expected: &SchemaRef,
        actual: &SchemaRef,
    ) -> Result<()> {
        // File partition literals may narrow top-level nullability. Keep types
        // and metadata exact: replacing a schema does not retype nested arrays.
        if actual != expected
            && (!expected.contains(actual)
                || expected.metadata() != actual.metadata()
                || expected.fields().iter().zip(actual.fields().iter()).any(
                    |(expected, actual)| {
                        expected.data_type() != actual.data_type()
                            || expected.metadata() != actual.metadata()
                    },
                ))
        {
            return internal_err!(
                "MATCH_RECOGNIZE history batch has schema {actual}, expected {expected}"
            );
        }
        Ok(())
    }

    pub(crate) fn memory(&self) -> &MemoryReservation {
        &self.reservation
    }

    #[cfg(test)]
    pub(crate) fn admit_input(
        &self,
        batch: &RecordBatch,
        shared: bool,
    ) -> Result<MemoryReservation> {
        self.admit_input_with_schema(batch, &self.schema, shared)
    }

    pub(crate) fn admit_input_with_schema(
        &self,
        batch: &RecordBatch,
        expected_schema: &SchemaRef,
        shared: bool,
    ) -> Result<MemoryReservation> {
        Self::validate_batch_schema(expected_schema, batch.schema_ref())?;

        self.total_rows_appended
            .checked_add(batch.num_rows())
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "MATCH_RECOGNIZE absolute history row count exceeds usize"
                        .to_string(),
                )
            })?;
        let memory = self.reservation.new_empty();
        Self::resize_input_admission(batch, &memory, shared)?;
        Ok(memory)
    }

    pub(crate) fn resize_input_admission(
        batch: &RecordBatch,
        memory: &MemoryReservation,
        shared: bool,
    ) -> Result<()> {
        let handles = batch
            .num_columns()
            .checked_mul(size_of::<ArrayRef>())
            .ok_or_else(key_memory_overflow)?;
        let mut counter = RecordBatchMemoryCounter::new();
        let array_bytes = if shared {
            // The shared lease owns buffers; each slice owns new Array objects.
            batch.columns().iter().try_fold(0usize, |bytes, column| {
                bytes
                    .checked_add(
                        column
                            .get_array_memory_size()
                            .saturating_sub(column.get_buffer_memory_size()),
                    )
                    .ok_or_else(key_memory_overflow)
            })?
        } else {
            counter.count_batch_with_array_overhead(batch)
        };
        memory.try_resize(
            array_bytes
                .checked_add(handles)
                .ok_or_else(key_memory_overflow)?,
        )
    }

    pub(crate) fn append_admitted(
        &mut self,
        batch: RecordBatch,
        keys: Arc<PartitionKeyBatch>,
        memory: MemoryReservation,
        shared_backing: Option<Arc<MemoryReservation>>,
    ) -> Result<(RecordBatch, usize)> {
        // Establish field drop order before any fallible operation: arrays and
        // keys must retire before the reservations that account for them.
        let mut entry = HistoryBatch {
            batch,
            start_row: self.total_rows_appended,
            end_row: self.total_rows_appended,
            keys,
            _reservation: memory,
            _shared_backing: shared_backing,
        };
        if entry.batch.schema() != self.schema {
            entry.batch = entry.batch.with_schema(Arc::clone(&self.schema))?;
        }
        entry.end_row = self
            .total_rows_appended
            .checked_add(entry.batch.num_rows())
            .ok_or_else(key_memory_overflow)?;
        if entry.keys.rows() != entry.batch.num_rows() {
            return internal_err!(
                "MATCH_RECOGNIZE cached partition keys do not cover their input batch"
            );
        }
        let moved = if self.batches.len() == self.batches.capacity() {
            let target_capacity = self
                .batches
                .len()
                .checked_add(1)
                .and_then(usize::checked_next_power_of_two)
                .ok_or_else(key_memory_overflow)?;
            let growth = target_capacity
                .checked_sub(self.batches.capacity())
                .and_then(|slots| slots.checked_mul(size_of::<HistoryBatch>()))
                .ok_or_else(key_memory_overflow)?;
            self.reservation.try_grow(growth)?;
            if let Err(error) = self
                .batches
                .try_reserve_exact(target_capacity - self.batches.len())
            {
                self.reservation.shrink(growth);
                return Err(DataFusionError::ResourcesExhausted(format!(
                    "MATCH_RECOGNIZE history metadata allocation failed: {error}"
                )));
            }
            self.reservation
                .resize(self.batches.capacity() * size_of::<HistoryBatch>());
            self.batches.len()
        } else {
            0
        };
        let batch = entry.batch.clone();
        self.total_rows_appended = entry.end_row;
        self.batches.push_back(entry);
        Ok((batch, moved))
    }

    /// Get the absolute start row of the oldest row currently in the buffer.
    pub fn head_index(&self) -> usize {
        self.batches
            .front()
            .map(|b| b.start_row)
            .unwrap_or(self.total_rows_appended)
    }

    pub(crate) fn end_index(&self) -> usize {
        self.total_rows_appended
    }

    pub(crate) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Locate a retained absolute row without cloning unrelated batch columns.
    pub(crate) fn locate(&self, row: usize) -> Result<(usize, usize)> {
        let start = self.head_index();
        if row < start {
            return internal_err!(
                "Required history row {row} was already pruned; retained history starts at {start}"
            );
        }
        if row >= self.total_rows_appended {
            return internal_err!(
                "Required history row {row} extends past appended history end {}",
                self.total_rows_appended
            );
        }
        if self.batches.len() == 1 {
            return Ok((0, row - start));
        }
        let index = self.batches.partition_point(|batch| batch.end_row <= row);
        let batch = &self.batches[index];
        Ok((index, row - batch.start_row))
    }

    pub(crate) fn batch(&self, index: usize) -> &RecordBatch {
        &self.batches[index].batch
    }

    #[cfg(test)]
    #[allow(clippy::used_underscore_binding)]
    pub(crate) fn batch_reserved_bytes(&self, index: usize) -> usize {
        self.batches[index]._reservation.size()
    }

    pub(crate) fn contains_row(&self, row: usize) -> bool {
        (row >= self.head_index() && row < self.total_rows_appended)
            || self.pinned.row_ids.binary_search(&row).is_ok()
    }

    pub(crate) fn locate_any(&self, row: usize) -> Result<(HistoryBatchRef, usize)> {
        if row < self.head_index()
            && let Ok(pos) = self.pinned.row_ids.binary_search(&row)
        {
            return Ok((HistoryBatchRef::Pinned(0), pos));
        }
        self.locate(row).map(|(i, l)| (HistoryBatchRef::Live(i), l))
    }

    pub(crate) fn column_any(
        &self,
        batch: HistoryBatchRef,
        col: usize,
    ) -> Result<&ArrayRef> {
        let arr = match batch {
            HistoryBatchRef::Live(i) => self.batches[i].batch.columns().get(col),
            HistoryBatchRef::Pinned(0) => self.pinned.batch.as_ref().and_then(|b| {
                self.pinned
                    .columns
                    .binary_search(&col)
                    .ok()
                    .map(|p| b.column(p))
            }),
            HistoryBatchRef::Pinned(_) => None,
        };
        arr.ok_or_else(|| DataFusionError::Internal(format!("missing column {col}")))
    }

    /// Exclusive end row of the batch prefix `prune_chunk` would evict under `min_row`.
    pub(crate) fn evict_end(&self, min_row: usize) -> Option<usize> {
        let drop_count = self.batches.partition_point(|b| b.end_row <= min_row);
        drop_count
            .checked_sub(1)
            .map(|last| self.batches[last].end_row)
    }

    /// Initialize resumable pinned-row preparation for expiring batches.
    ///
    /// Clears existing pins and returns `Ok(None)` when `rows` or `cols` is
    /// empty, or returns `Ok(None)` when the pinned set is already up to date.
    pub(crate) fn begin_sync_pinned_rows(
        &mut self,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Option<PinnedRowsPrep>> {
        debug_assert!(rows.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(cols.windows(2).all(|w| w[0] < w[1]));
        if rows.is_empty() || cols.is_empty() {
            if !self.pinned.row_ids.is_empty() {
                self.pinned.batch = None;
                self.pinned.columns = Box::default();
                self.pinned.row_ids = Box::default();
                self.pinned.memory.free();
            }
            return Ok(None);
        }
        if self.pinned.row_ids.as_ref() == rows && self.pinned.columns.as_ref() == cols {
            return Ok(None);
        }
        for &c in cols {
            let Some(field) = self.schema.fields().get(c) else {
                return internal_err!(
                    "MATCH_RECOGNIZE pinned column {c} out of bounds ({})",
                    self.schema.fields().len()
                );
            };
            if !supports_flat_compaction(field.data_type()) {
                return internal_err!(
                    "unsupported flat compaction type: {}",
                    field.data_type()
                );
            }
        }
        let mut sources = Vec::new();
        let mut indices = Vec::with_capacity(rows.len());
        for &row in rows {
            let (src, local) = self.locate_any(row)?;
            if sources.last() != Some(&src) {
                debug_assert!(!sources.contains(&src));
                sources.push(src);
            }
            indices.push((sources.len() - 1, local));
        }
        Ok(Some(PinnedRowsPrep {
            rows: rows.into(),
            cols: cols.into(),
            sources,
            indices,
            estimated_bytes: 0,
            next_estimate_col: 0,
            admitted: false,
            compacted_cols: Vec::new(),
            new_memory: self.reservation.new_empty(),
        }))
    }

    /// Advance pinned-row compaction by at most one cooperative chunk across
    /// estimation/pre-admission (while old pins remain charged) and per-column
    /// compaction via Arrow `take`/`interleave` + byte-view `gc()`.
    pub(crate) fn advance_sync_pinned_chunk(
        &self,
        prep: &mut PinnedRowsPrep,
        work: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        let row_work = prep.indices.len().max(1);
        let mut units = 0usize;
        let mut src_arrays = Vec::with_capacity(prep.sources.len());
        if !prep.admitted {
            while prep.next_estimate_col < prep.cols.len()
                && (units == 0 || units + row_work <= COARSE_WORK_BATCH_SIZE)
            {
                let col = prep.cols[prep.next_estimate_col];
                src_arrays.clear();
                for &src in &prep.sources {
                    src_arrays.push(self.column_any(src, col)?.as_ref());
                }
                let col_bytes = estimate_column_bytes(&src_arrays, &prep.indices)?;
                prep.estimated_bytes = prep
                    .estimated_bytes
                    .checked_add(col_bytes)
                    .ok_or_else(key_memory_overflow)?;
                prep.next_estimate_col += 1;
                units += row_work;
            }
            if prep.next_estimate_col == prep.cols.len() {
                prep.new_memory.try_grow(prep.estimated_bytes)?;
                prep.admitted = true;
                prep.compacted_cols = Vec::with_capacity(prep.cols.len());
            }
            work(units.max(1))?;
            return Ok(false);
        }

        while prep.compacted_cols.len() < prep.cols.len()
            && (units == 0 || units + row_work <= COARSE_WORK_BATCH_SIZE)
        {
            let col = prep.cols[prep.compacted_cols.len()];
            src_arrays.clear();
            for &src in &prep.sources {
                src_arrays.push(self.column_any(src, col)?.as_ref());
            }
            prep.compacted_cols
                .push(compact_column(&src_arrays, &prep.indices)?);
            units += row_work;
        }
        work(units.max(1))?;
        Ok(prep.compacted_cols.len() == prep.cols.len())
    }

    /// Reconcile reservation to actual retained bytes of the compacted pinned
    /// batch and swap atomically so OOM or cancellation leaves existing pins
    /// intact.
    pub(crate) fn finish_sync_pinned_rows(&mut self, prep: PinnedRowsPrep) -> Result<()> {
        // Bind `new_memory` first so locals drop before releasing the lease on error.
        let PinnedRowsPrep {
            new_memory,
            rows,
            cols,
            compacted_cols,
            sources,
            indices,
            ..
        } = prep;
        drop((sources, indices));
        let schema = Arc::new(self.schema.project(&cols)?);
        let batch = RecordBatch::try_new(schema, compacted_cols)?;
        new_memory.try_resize(batch.get_array_memory_size())?;
        self.pinned.batch = Some(batch);
        self.pinned.columns = cols;
        self.pinned.row_ids = rows;
        self.pinned.memory = new_memory;
        Ok(())
    }

    /// Sync compacted pinned rows synchronously (used for clearing pins and tests).
    pub(crate) fn sync_pinned_rows(
        &mut self,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<()> {
        let Some(mut prep) = self.begin_sync_pinned_rows(rows, cols)? else {
            return Ok(());
        };
        while !self.advance_sync_pinned_chunk(&mut prep, &mut |_| Ok(()))? {}
        self.finish_sync_pinned_rows(prep)
    }

    pub(crate) fn group_bounds(
        &self,
        batch: usize,
        row: usize,
    ) -> Option<(usize, Option<usize>)> {
        self.batches[batch]
            .keys
            .grouped
            .as_ref()
            .map(|groups| groups.bounds_at(row))
    }

    pub(crate) fn key_rows(&self, index: usize) -> PartitionKeyRows {
        PartitionKeyRows::full(Arc::clone(&self.batches[index].keys))
    }

    /// Find a partition end in retained lookahead. A later fragment can close
    /// an open group even when its last row still belongs to the anchor.
    pub(crate) fn partition_end(
        &self,
        anchor: usize,
        unchecked: Range<usize>,
        keyed: bool,
    ) -> Result<Option<usize>> {
        let (batch, row) = self.locate(anchor)?;
        let group = self.group_bounds(batch, row);
        if let Some((_, Some(end))) = group {
            return Ok(Some(end));
        }
        if unchecked.is_empty() || (!keyed && group.is_none()) {
            return Ok(None);
        }
        let last = unchecked.end - 1;
        let (b, i) = self.locate(last)?;
        if let Some((start, _)) = group
            && let Some((other, Some(end))) = self.group_bounds(b, i)
            && start == other
        {
            return Ok(Some(end));
        }
        let key = group
            .is_none()
            .then(|| self.key_rows(batch).key(row))
            .transpose()?;
        let equal = |b, i| -> Result<bool> {
            if let Some((start, _)) = group {
                Ok(self
                    .group_bounds(b, i)
                    .is_some_and(|(other, _)| start == other))
            } else {
                key.as_ref()
                    .expect("ordered key")
                    .same_values(self.key_rows(b).key(i)?.as_ref())
            }
        };
        if equal(b, i)? {
            return Ok(None);
        }
        let (mut lo, mut hi) = (unchecked.start, last);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (b, i) = self.locate(mid)?;
            if equal(b, i)? {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(Some(lo))
    }

    /// Prune whole batches that end at or before `min_retained_row`.
    ///
    /// The caller computes this lower bound from unpublished accumulator input,
    /// unfinalized row presence, and every current or suspended scan including
    /// navigation lookbehind.
    #[cfg(test)]
    pub fn prune(&mut self, min_retained_row: usize) {
        let mut completed = |_| Ok(());
        while !self
            .prune_chunk(min_retained_row, &mut completed)
            .expect("infallible history pruning callback must succeed")
        {}
    }

    /// Release a bounded prefix of whole batches below a fixed retained floor.
    ///
    /// Comparisons are reported before mutation; released batches are reported
    /// afterward. A later callback failure does not restore released history.
    /// The caller must keep input and consumers quiescent until this returns true.
    pub(crate) fn prune_chunk(
        &mut self,
        min_retained_row: usize,
        completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        if self.batches.is_empty() {
            return Ok(true);
        }

        let (front, back) = self.batches.as_slices();
        let first = if front.is_empty() { back } else { front };
        // Input and key schemas are fixed. Keep native batch drops atomic,
        // but bound their enclosing loop by the column handles they release.
        let batch_work = first[0]
            .batch
            .num_columns()
            .saturating_add(first[0].keys.values.num_columns())
            .max(1);
        let limit = first
            .len()
            .min((COARSE_WORK_BATCH_SIZE / batch_work).max(1));
        let mut comparisons = 0;
        let prune_count = first[..limit].partition_point(|batch| {
            comparisons += 1;
            batch.end_row <= min_retained_row
        });
        completed(comparisons)?;
        drop(self.batches.drain(..prune_count));
        if self.batches.is_empty() {
            self.batches = VecDeque::new();
            self.reservation.free();
        }
        if prune_count != 0 {
            completed(prune_count * batch_work)?;
        }
        Ok(prune_count < limit || self.batches.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::storage::collection::PreparingReplayCollection;
    use datafusion::arrow::array::{ArrayRef, Int32Array, new_null_array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::sync::Arc;

    fn setup() -> (SchemaRef, SharedHistoryBuffer, Arc<GreedyMemoryPool>) {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let pool = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let reservation = MemoryConsumer::new("history-test")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let buffer = SharedHistoryBuffer::new(Arc::clone(&schema), reservation);
        (schema, buffer, pool)
    }

    fn make_batch(schema: &SchemaRef, rows: Range<i32>) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![Arc::new(Int32Array::from_iter_values(rows))],
        )
        .unwrap()
    }

    #[test]
    fn admission_errors_leave_history_and_memory_unchanged() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let other = Arc::new(Schema::new(vec![Field::new("b", DataType::Int32, false)]));
        let nullable = Field::new("a", DataType::Int32, true);
        let nullable_schema = Arc::new(Schema::new(vec![nullable.clone()]));
        let metadata = std::collections::HashMap::from([("tag".into(), "value".into())]);
        let nested_type =
            DataType::Struct(vec![Field::new("n", DataType::Int32, false)].into());
        let nested_schema = Arc::new(Schema::new(vec![Field::new(
            "a",
            nested_type.clone(),
            true,
        )]));
        let nested_batch =
            RecordBatch::try_new(nested_schema, vec![new_null_array(&nested_type, 1)])
                .unwrap();
        let widened_nested = Arc::new(Schema::new(vec![Field::new(
            "a",
            DataType::Struct(vec![Field::new("n", DataType::Int32, true)].into()),
            true,
        )]));
        for (history_schema, batch, end, limit, resource_error) in [
            (
                Arc::clone(&schema),
                make_batch(&other, 0..1),
                0,
                usize::MAX,
                false,
            ),
            (
                Arc::clone(&schema),
                make_batch(&schema, 0..1),
                usize::MAX,
                usize::MAX,
                true,
            ),
            (Arc::clone(&schema), make_batch(&schema, 0..1), 0, 0, true),
            (
                Arc::clone(&schema),
                make_batch(&nullable_schema, 0..1),
                0,
                usize::MAX,
                false,
            ),
            (
                Arc::new(Schema::new_with_metadata(
                    vec![nullable.clone()],
                    metadata.clone(),
                )),
                make_batch(&schema, 0..1),
                0,
                usize::MAX,
                false,
            ),
            (
                Arc::new(Schema::new(vec![nullable.with_metadata(metadata)])),
                make_batch(&schema, 0..1),
                0,
                usize::MAX,
                false,
            ),
            (widened_nested, nested_batch, 0, usize::MAX, false),
        ] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let memory = MemoryConsumer::new("history-admission-test").register(&pool);
            let mut history = SharedHistoryBuffer::new(history_schema, memory);
            history.total_rows_appended = end;
            let error = history.admit_input(&batch, false).unwrap_err();
            assert_eq!(
                matches!(error, DataFusionError::ResourcesExhausted(_)),
                resource_error
            );
            assert!(matches!(
                error,
                DataFusionError::Internal(_) | DataFusionError::ResourcesExhausted(_)
            ));
            assert!(history.batches.is_empty());
            assert_eq!(history.end_index(), end);
            assert_eq!(history.reservation.size(), 0);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn append_errors_release_admission_without_publishing_history() -> Result<()> {
        for failure in ["schema", "rows", "keys", "metadata"] {
            let schema =
                Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
            let batch = make_batch(&schema, 0..2);
            let source = Arc::downgrade(batch.column(0));
            let bytes = batch.get_array_memory_size() + size_of::<ArrayRef>();
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(if failure == "metadata" {
                    bytes
                } else {
                    1024 * 1024
                }));
            let memory = MemoryConsumer::new("append failure").register(&pool);
            let mut history = SharedHistoryBuffer::new(schema, memory);
            let admitted = history.admit_input(&batch, false)?;
            let values = RecordBatch::try_new_with_options(
                Arc::new(Schema::empty()),
                vec![],
                &datafusion::arrow::record_batch::RecordBatchOptions::new()
                    .with_row_count(Some(if failure == "keys" { 1 } else { 2 })),
            )?;
            let keys = PartitionKeyBatch::new(values, admitted.new_empty());
            if failure == "schema" {
                history.schema =
                    Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
            } else if failure == "rows" {
                history.total_rows_appended = usize::MAX;
            }
            let end = history.end_index();
            assert!(
                history
                    .append_admitted(batch, keys, admitted, None)
                    .is_err(),
                "{failure}"
            );
            assert!(source.upgrade().is_none());
            assert!(history.batches.is_empty());
            assert_eq!(history.end_index(), end);
            assert_eq!(pool.reserved(), 0, "{failure}");
        }
        Ok(())
    }

    #[test]
    fn narrowed_input_nullability_uses_the_history_schema_without_copying() -> Result<()>
    {
        let (source_schema, _, pool) = setup();
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let memory = MemoryConsumer::new("history-nullability-test")
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let mut history = SharedHistoryBuffer::new(Arc::clone(&schema), memory);
        let batch = make_batch(&source_schema, 0..3);
        let values = Arc::clone(batch.column(0));
        history.append(batch)?;
        history.append(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![None, Some(4)]))],
        )?)?;
        for index in 0..2 {
            assert!(Arc::ptr_eq(history.batch(index).schema_ref(), &schema));
        }
        assert!(Arc::ptr_eq(history.batch(0).column(0), &values));
        assert_eq!(history.end_index(), 5);
        assert_eq!(history.batch(1).column(0).null_count(), 1);
        drop(history);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn history_reservations_follow_whole_batch_lifetimes() -> Result<()> {
        let (schema, mut history, pool) = setup();
        let first = make_batch(&schema, 0..3);
        let second = make_batch(&schema, 3..5);
        let first_bytes = first.get_array_memory_size();
        let second_bytes = second.get_array_memory_size();
        let owner_bytes = size_of::<ArrayRef>();
        history.append(first)?;
        history.append(second)?;
        let both =
            first_bytes + second_bytes + 2 * owner_bytes + history.reservation.size();
        assert_eq!(pool.reserved(), both);
        history.prune(2); // A required row inside the first batch retains the whole batch.
        assert_eq!(history.head_index(), 0);
        assert_eq!(pool.reserved(), both);
        history.prune(3);
        assert_eq!(history.head_index(), 3);
        assert_eq!(
            pool.reserved(),
            second_bytes + owner_bytes + history.reservation.size()
        );
        drop(history);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn replay_and_lookup_obey_retained_absolute_bounds() -> Result<()> {
        let (schema, mut history, _) = setup();
        history.append(make_batch(&schema, 0..3))?;
        history.append(make_batch(&schema, 3..6))?;
        for (start, end, expected) in [(1, 5, vec![1, 2, 3, 4]), (6, 6, vec![])] {
            let mut replay = PreparingReplayCollection::try_new(
                &history,
                start,
                end,
                Arc::clone(&schema),
                history.reservation.new_empty(),
            )?;
            while !replay.advance_chunk(&history, &mut |_| Ok(()))? {}
            let (collection, _key_rows, _memory) = replay.into_parts();
            let actual = (0..collection.num_batches())
                .flat_map(|index| {
                    collection
                        .batch(index)
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .values()
                        .to_vec()
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
        for (start, end, diagnostic) in [
            (0, 7, "extends past"),
            (7, 7, "extends past"),
            (4, 3, "reversed"),
        ] {
            let error = PreparingReplayCollection::try_new(
                &history,
                start,
                end,
                Arc::clone(&schema),
                history.reservation.new_empty(),
            )
            .unwrap_err();
            assert!(error.to_string().contains(diagnostic), "{error}");
        }
        history.prune(3);
        let error = PreparingReplayCollection::try_new(
            &history,
            2,
            4,
            schema,
            history.reservation.new_empty(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("already pruned"), "{error}");
        assert_eq!(history.locate(3)?, (0, 0));
        assert_eq!(history.locate(5)?, (0, 2));
        assert!(
            history
                .locate(2)
                .unwrap_err()
                .to_string()
                .contains("already pruned")
        );
        assert!(
            history
                .locate(6)
                .unwrap_err()
                .to_string()
                .contains("extends past")
        );
        Ok(())
    }

    #[test]
    fn pruning_cancellation_distinguishes_preparation_from_committed_release()
    -> Result<()> {
        let (schema, mut history, pool) = setup();
        for row in 0..65 {
            history.append(make_batch(&schema, row..row + 1))?;
        }
        let reserved = pool.reserved();
        let error = history
            .prune_chunk(65, &mut |_| {
                Err(DataFusionError::Execution("before release".into()))
            })
            .unwrap_err();
        assert!(error.to_string().contains("before release"));
        assert_eq!((history.head_index(), history.batches.len()), (0, 65));
        assert_eq!(pool.reserved(), reserved);

        let mut reports = 0;
        let error = history
            .prune_chunk(65, &mut |units| {
                assert!(units <= COARSE_WORK_BATCH_SIZE);
                reports += 1;
                if reports == 2 {
                    Err(DataFusionError::Execution("after release".into()))
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
        assert!(error.to_string().contains("after release"));
        assert_eq!((history.head_index(), history.batches.len()), (64, 1));
        assert_eq!(history.locate(64)?, (0, 0));
        assert!(pool.reserved() < reserved);
        assert!(history.prune_chunk(65, &mut |_| Ok(()))?);
        assert_eq!(history.head_index(), 65);
        assert!(history.batches.is_empty());
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn pruning_wrapped_history_keeps_the_absolute_row_sequence() -> Result<()> {
        let (schema, mut history, pool) = setup();
        for row in 0..8 {
            history.append(make_batch(&schema, row..row + 1))?;
        }
        history.prune(6);
        for row in 8..12 {
            history.append(make_batch(&schema, row..row + 1))?;
        }
        assert!(
            !history.batches.as_slices().1.is_empty(),
            "test_case must cross the deque boundary"
        );
        history.prune(10);
        assert_eq!((history.head_index(), history.batches.len()), (10, 2));
        for (index, expected) in [(0, 10), (1, 11)] {
            let values = history
                .batch(index)
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            assert_eq!(values.values(), &[expected]);
        }
        history.prune(12);
        assert!(history.batches.is_empty());
        assert_eq!(history.head_index(), 12);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn admit_input_deduplicates_shared_column_buffers() -> Result<()> {
        use datafusion::arrow::buffer::{Buffer, ScalarBuffer};

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("c", DataType::Int64, false),
            Field::new("d", DataType::Int64, false),
        ]));
        let shared = Buffer::from_vec(vec![0_u128; 512]);
        let shared_cap = shared.capacity();
        let cols: Vec<ArrayRef> = (0..4)
            .map(|_| {
                Arc::new(datafusion::arrow::array::Int64Array::new(
                    ScalarBuffer::new(shared.clone(), 0, 1024),
                    None,
                )) as ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), cols)?;
        assert!(
            batch.get_array_memory_size() >= 4 * shared_cap,
            "get_array_memory_size overcounts shared buffers across columns"
        );

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
        let memory = MemoryConsumer::new("history-shared-buf-test").register(&pool);
        let history = SharedHistoryBuffer::new(schema, memory);
        let admitted = history.admit_input(&batch, false)?;
        assert!(
            admitted.size() < 2 * shared_cap,
            "admit_input should count shared buffer once, got {} vs 4 * {}",
            admitted.size(),
            shared_cap
        );
        drop(admitted);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn sync_pinned_rows_noop_oom_rollback_and_clear() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8192));
        let mut h = SharedHistoryBuffer::new(
            Arc::clone(&schema),
            MemoryConsumer::new("pinned").register(&pool),
        );
        h.append(make_batch(&schema, 0..4))?;
        h.append(make_batch(&schema, 4..8))?;
        h.sync_pinned_rows(&[1], &[0])?;
        h.prune(4);
        let ptr = Arc::as_ptr(h.pinned.batch.as_ref().unwrap().column(0));
        let before = pool.reserved();
        assert!(before > 0 && h.contains_row(1) && !h.contains_row(2));
        h.sync_pinned_rows(&[1], &[0])?;
        assert_eq!(Arc::as_ptr(h.pinned.batch.as_ref().unwrap().column(0)), ptr);
        let fill = MemoryConsumer::new("fill").register(&pool);
        fill.try_grow(8192 - before)?;
        assert!(h.sync_pinned_rows(&[1, 5], &[0]).is_err());
        assert_eq!(h.pinned.row_ids.as_ref(), &[1]);
        assert_eq!(Arc::as_ptr(h.pinned.batch.as_ref().unwrap().column(0)), ptr);
        assert_eq!(h.batches.len(), 1);
        drop(fill);
        h.sync_pinned_rows(&[], &[])?;
        h.prune(8);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn sync_pinned_rows_multi_source_interleave_detachment_and_oom_rollback() -> Result<()>
    {
        use datafusion::arrow::array::{
            Array, AsArray, BinaryArray, BinaryViewBuilder, StringArray,
        };

        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8, true),
            Field::new("b", DataType::Binary, true),
            Field::new("bv", DataType::BinaryView, true),
            Field::new("id", DataType::Int32, false),
        ]));
        type Row<'a> = (Option<&'a str>, Option<&'a [u8]>, Option<&'a [u8]>, i32);
        let pad = vec![0xABu8; 256 * 1024];
        let mk_batch = |rows: &[Row<'_>]| -> Result<RecordBatch> {
            let s: ArrayRef = Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            ));
            let b: ArrayRef = Arc::new(BinaryArray::from_opt_vec(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            ));
            let mut bv = BinaryViewBuilder::new();
            for r in rows {
                bv.append_option(r.2);
            }
            bv.append_value(&pad);
            let bv: ArrayRef = Arc::new(bv.finish().slice(0, rows.len()));
            let id: ArrayRef =
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.3)));
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![s, b, bv, id],
            )?)
        };

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 << 20));
        let mut h = SharedHistoryBuffer::new(
            Arc::clone(&schema),
            MemoryConsumer::new("pinned-multi-source").register(&pool),
        );
        let b0 = mk_batch(&[
            (
                Some("row0-utf8"),
                Some(b"row0-bin".as_slice()),
                Some(b"non-inline-bv-payload-row0!!".as_slice()),
                0,
            ),
            (None, None, None, 1),
        ])?;
        let src_bv_ptr = b0.column(2).as_binary_view().data_buffers()[0].as_ptr();
        h.append(b0)?;
        h.append(mk_batch(&[(
            Some("row2-utf8"),
            Some(b"row2-bin".as_slice()),
            Some(b"non-inline-bv-payload-row2!!".as_slice()),
            2,
        )])?)?;

        // Initial pin detaches BinaryView from the 256 KiB source batch.
        h.sync_pinned_rows(&[0, 1], &[0, 1, 2, 3])?;
        h.prune(2);
        let pinned_col2 = h.pinned.batch.as_ref().unwrap().column(2);
        assert_ne!(
            pinned_col2.as_binary_view().data_buffers()[0].as_ptr(),
            src_bv_ptr
        );
        assert!(h.pinned.memory.size() < 4096);

        // Tight-pool OOM during re-pinning preserves the existing pin atomically.
        let old_ptr0 = Arc::as_ptr(h.pinned.batch.as_ref().unwrap().column(0));
        let reserved_before = pool.reserved();
        let blocker = MemoryConsumer::new("oom-block").register(&pool);
        blocker.try_grow((2 << 20) - reserved_before)?;
        assert!(matches!(
            h.sync_pinned_rows(&[0, 1, 2], &[0, 1, 2, 3]),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(h.pinned.row_ids.as_ref(), &[0, 1]);
        assert_eq!(
            Arc::as_ptr(h.pinned.batch.as_ref().unwrap().column(0)),
            old_ptr0
        );
        drop(blocker);

        // Re-pin from Pinned(0) + Live(0) via interleave, preserving NULLs.
        h.sync_pinned_rows(&[0, 1, 2], &[0, 1, 2, 3])?;
        h.prune(3);
        assert_eq!(h.locate_any(0)?, (HistoryBatchRef::Pinned(0), 0));
        assert_eq!(h.locate_any(1)?, (HistoryBatchRef::Pinned(0), 1));
        assert_eq!(h.locate_any(2)?, (HistoryBatchRef::Pinned(0), 2));
        let col0 = h
            .column_any(HistoryBatchRef::Pinned(0), 0)?
            .as_string::<i32>();
        let col1 = h
            .column_any(HistoryBatchRef::Pinned(0), 1)?
            .as_binary::<i32>();
        let col2 = h
            .column_any(HistoryBatchRef::Pinned(0), 2)?
            .as_binary_view();
        assert_eq!(col0.value(0), "row0-utf8");
        assert!(col0.is_null(1));
        assert_eq!(col0.value(2), "row2-utf8");
        assert_eq!(col1.value(0), b"row0-bin".as_slice());
        assert!(col1.is_null(1));
        assert_eq!(col1.value(2), b"row2-bin".as_slice());
        assert_eq!(col2.value(0), b"non-inline-bv-payload-row0!!".as_slice());
        assert!(col2.is_null(1));
        assert_eq!(col2.value(2), b"non-inline-bv-payload-row2!!".as_slice());
        assert!(pool.reserved() < 4096);

        h.sync_pinned_rows(&[], &[])?;
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }
}
