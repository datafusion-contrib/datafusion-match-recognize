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

//! Evaluated input keys and private metadata precede joint input publication.

use super::keys::{CoopWork, count_array_bytes, overflow, vector_bytes};
use super::{GroupedRanges, PartitionedBuffer};
use crate::execution::common::memory::{reserved_vec, try_reserve_accounted};
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::common::scheduling::SliceControl;
use crate::execution::common::work::WorkGovernor;
use crate::execution::matching::{
    PartitionKeyBatch, PartitionKeyRows, PartitionKeySchema,
};
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::datatypes::{FieldRef, Schema};
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::Result;
use datafusion::common::heap_size::{DFHeapSize, DFHeapSizeCtx};
use datafusion::common::utils::memory::RecordBatchMemoryCounter;
use datafusion::execution::memory_pool::MemoryReservation;
use std::sync::Arc;

fn prepare_key_schema(
    source: &PartitionedBuffer,
    memory: &MemoryReservation,
) -> Result<Arc<PartitionKeySchema>> {
    let schema_memory = memory.new_empty();
    let width = source.partition_by_sort_keys.len();
    let mut fields = reserved_vec(width, &schema_memory, "replay-key")?;
    for key in source.partition_by_sort_keys.iter() {
        fields.push(key.expr.return_field(&source.schema)?);
    }
    let schema = Arc::new(Schema::new(fields));
    let schema_bytes = size_of::<Schema>()
        .checked_add(4 * size_of::<usize>())
        .and_then(|bytes| bytes.checked_add(width.checked_mul(size_of::<FieldRef>())?))
        .and_then(|bytes| {
            bytes.checked_add(schema.fields().heap_size(&mut DFHeapSizeCtx::default()))
        })
        .ok_or_else(overflow)?;
    schema_memory.try_resize(schema_bytes)?;
    Ok(PartitionKeySchema::new(schema, schema_memory))
}

struct StagingInput {
    // Source handles must drop before the key lease that may cover their buffers.
    batch: Option<RecordBatch>,
    keys: Option<PartitionKeyRows>,
    shared_source: Option<RecordBatch>,
    memory: MemoryReservation,
    shared_backing: Option<Arc<MemoryReservation>>,
}

impl PartitionedBuffer {
    async fn prepare_keys<F: Fn() -> bool>(
        &self,
        staging: &mut StagingInput,
        grouped: &mut Option<Box<GroupedRanges>>,
        width: usize,
        work: &mut CoopWork<'_, F>,
    ) -> Result<Option<Arc<PartitionKeySchema>>> {
        if grouped
            .as_ref()
            .is_some_and(|groups| groups.open_row().is_none())
        {
            // All groups end in this batch. A closed range can publish its
            // actual rows directly without ever evaluating a continuation key.
            if let Some(source) = staging.shared_source.take() {
                let batch = staging.batch.as_ref().expect("input batch present");
                let mut counter = RecordBatchMemoryCounter::new();
                // The lease covers buffers, but this slice owns new array objects.
                counter.count_batch(&source);
                let bytes = counter
                    .count_batch_with_array_overhead(batch)
                    .checked_add(batch.num_columns() * size_of::<ArrayRef>())
                    .ok_or_else(overflow)?;
                drop(source);
                staging.memory.try_resize(bytes)?;
            }
            let key_memory = staging.memory.new_empty();
            staging.keys = Some(PartitionKeyRows::full(
                PartitionKeyBatch::closed_grouped(grouped.take().unwrap(), key_memory),
            ));
            return Ok(self.key_schema.clone());
        }
        let batch = staging.batch.as_ref().expect("input batch present");
        let key_schema = match &self.key_schema {
            Some(schema) => Arc::clone(schema),
            None => prepare_key_schema(self, &staging.memory)?,
        };
        let representative =
            if let Some(row) = grouped.as_ref().and_then(|groups| groups.open_row()) {
                let bytes = batch
                    .num_columns()
                    .checked_mul(size_of::<ArrayRef>())
                    .ok_or_else(overflow)?;
                staging.memory.try_grow(bytes)?;
                Some(batch.slice(row, 1))
            } else {
                None
            };
        let mut columns = reserved_vec(width, &staging.memory, "replay-key")?;
        let mut counter = RecordBatchMemoryCounter::new();
        counter.count_batch_with_array_overhead(batch);
        if let Some(rep) = &representative {
            staging
                .memory
                .try_grow(counter.count_batch_with_array_overhead(rep))?;
        }
        for key in self.partition_by_sort_keys.iter() {
            let values =
                datafusion::physical_expr_common::utils::evaluate_expressions_to_arrays(
                    std::slice::from_ref(&key.expr),
                    representative.as_ref().unwrap_or(batch),
                )?
                .pop()
                .expect("one expression produces one array");
            staging
                .memory
                .try_grow(count_array_bytes(&mut counter, values.as_ref())?)?;
            let rows = values.len();
            columns.push(values);
            work.native_completed(rows.max(1)).await?;
        }
        drop(counter);
        let columns_bytes = vector_bytes(&columns)?;
        let values = RecordBatch::try_new_with_options(
            Arc::clone(&key_schema.schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(
                representative
                    .as_ref()
                    .map_or(batch.num_rows(), RecordBatch::num_rows),
            )),
        )?;
        drop(representative);
        // For slices, the original input is already paid for by the shared
        // lease. Seed only buffers: shared_source clones the slice's array
        // handles, whose object overhead still belongs to keys or history.
        let mut counter = RecordBatchMemoryCounter::new();
        if let Some(source) = &staging.shared_source {
            counter.count_batch(source);
        }
        let standalone_buf_bytes = if staging.shared_source.is_some() {
            RecordBatchMemoryCounter::new().count_batch(&values)
        } else {
            0
        };
        let seeded_buf_bytes = counter.count_batch(&values);
        // Computed-only keys own their buffers and must not pin the input lease.
        let key_shared_backing = if seeded_buf_bytes < standalone_buf_bytes {
            staging.shared_backing.clone()
        } else {
            None
        };
        let key_bytes = seeded_buf_bytes
            .checked_add(counter.count_batch_with_array_overhead(&values))
            .ok_or_else(overflow)?;
        let source_bytes = counter.count_batch_with_array_overhead(batch);
        drop(counter);
        staging.shared_source = None;
        let key_bytes = key_bytes.checked_add(columns_bytes).ok_or_else(overflow)?;
        let source_bytes = source_bytes
            .checked_add(
                batch
                    .num_columns()
                    .checked_mul(size_of::<ArrayRef>())
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?;
        // Both source and final key arrays remain live while the native count is split.
        staging
            .memory
            .try_resize(key_bytes.checked_add(source_bytes).ok_or_else(overflow)?)?;
        let key_memory = staging.memory.split(key_bytes);
        staging.keys = Some(PartitionKeyRows::full(PartitionKeyBatch::new_with_schema(
            values,
            key_memory,
            Arc::clone(&key_schema),
            grouped.take(),
            key_shared_backing,
        )));
        Ok(Some(key_schema))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn admit_ordered_input(
        &mut self,
        batch: RecordBatch,
        memory: MemoryReservation,
        shared_backing: Option<Arc<MemoryReservation>>,
        shared_source: Option<RecordBatch>,
        mut grouped: Option<Box<GroupedRanges>>,
        history: &mut SharedHistoryBuffer,
        governor: &mut WorkGovernor,
        slice: &SliceControl,
        is_aborted: impl Fn() -> bool,
    ) -> Result<(bool, Option<usize>)> {
        let mut work = CoopWork::new(governor, slice, is_aborted);
        let batch_rows = batch.num_rows();
        let buffered_rows = self
            .buffered_rows
            .checked_add(batch_rows)
            .ok_or_else(overflow)?;
        let mut staging = StagingInput {
            batch: Some(batch),
            keys: None,
            memory,
            shared_backing,
            shared_source,
        };
        if let Some(groups) = &mut grouped {
            groups.validate(batch_rows, &mut work).await?;
        }
        let width = self.partition_by_sort_keys.len();
        let key_schema = self
            .prepare_keys(&mut staging, &mut grouped, width, &mut work)
            .await?;
        work.record_sync(width.max(COARSE_WORK_BATCH_SIZE))?;
        let keys = staging.keys.as_ref().expect("input keys are sealed");
        let mut skip_compute = !self.batches.is_empty() && width != 0;
        if let Some(groups) = &keys.batch.grouped {
            skip_compute = groups
                .open_start()
                .is_some_and(|start| start < groups.origin());
        } else if skip_compute {
            let old = self.partition_columns.last().unwrap();
            for column in 0..width {
                let before = old.batch.values.column(column);
                let after = keys.batch.values.column(column);
                skip_compute = super::same_partition_rows(
                    before,
                    old.offset + old.rows - 1,
                    after,
                    0,
                )?;
                work.record_sync(COARSE_WORK_BATCH_SIZE)?;
                if !skip_compute {
                    break;
                }
                skip_compute =
                    super::same_partition_rows(after, 0, after, batch_rows - 1)?;
                work.record_sync(COARSE_WORK_BATCH_SIZE)?;
                if !skip_compute {
                    break;
                }
            }
        }
        work.record_sync(COARSE_WORK_BATCH_SIZE)?;

        // Stream entry bounds admission to one batch. Yield once after key
        // comparisons, while all input remains private. Recheck cancellation
        // on resume before either retained store publishes the batch.
        work.flush().await?;
        work.record_sync(COARSE_WORK_BATCH_SIZE)?;

        let open_group_start = staging
            .keys
            .as_ref()
            .and_then(|k| k.batch.grouped.as_ref())
            .and_then(|g| g.open_start());
        let new_buffer_memory = self
            .selection_memory
            .is_none()
            .then(|| staging.memory.new_empty());
        if let Some(new_mem) = new_buffer_memory {
            self.selection_memory = Some(new_mem);
        }
        let memory = self
            .selection_memory
            .as_mut()
            .expect("input buffer metadata reservation");
        let handle_bytes = staging
            .batch
            .as_ref()
            .expect("input batch present")
            .num_columns()
            .checked_mul(size_of::<ArrayRef>())
            .ok_or_else(overflow)?;
        let old_batches_cap = self.batches.capacity();
        let old_columns_cap = self.partition_columns.capacity();
        try_reserve_accounted(&mut self.batches, memory, 1, "input buffer")?;
        try_reserve_accounted(&mut self.partition_columns, memory, 1, "input buffer")?;
        memory.try_grow(handle_bytes)?;
        let mut moved = usize::from(self.batches.capacity() != old_batches_cap)
            .saturating_mul(self.batches.len())
            .saturating_add(
                usize::from(self.partition_columns.capacity() != old_columns_cap)
                    .saturating_mul(self.partition_columns.len()),
            );
        let keys = staging.keys.take().expect("input keys are sealed");
        let (batch, history_moved) = match history.append_admitted(
            staging.batch.take().expect("input batch present"),
            Arc::clone(&keys.batch),
            staging.memory,
            staging.shared_backing,
        ) {
            Ok(published) => published,
            Err(error) => {
                memory.shrink(handle_bytes);
                return Err(error);
            }
        };
        let old_rows = self.buffered_rows;
        self.key_schema = key_schema;
        self.batches.push(batch);
        self.partition_columns.push(keys);
        self.buffered_rows = buffered_rows;
        if skip_compute && self.guaranteed_safe_rows == old_rows {
            self.guaranteed_safe_rows = buffered_rows;
        }
        moved = moved.saturating_add(history_moved);
        if moved != 0 {
            work.record_sync(moved)?;
        }
        Ok((skip_compute, open_group_start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Array, DictionaryArray, Int32Array, StringArray};
    use datafusion::arrow::datatypes::Int32Type;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool,
    };
    use datafusion::physical_expr::PhysicalSortExpr;
    use datafusion::physical_expr::expressions::Column;
    use std::fmt::{Display, Formatter};
    use std::num::NonZeroUsize;
    use std::sync::Weak;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug)]
    struct ObservedPool {
        inner: GreedyMemoryPool,
        source: Weak<dyn Array>,
        armed: AtomicBool,
        releases: AtomicUsize,
        premature_release: AtomicBool,
    }

    impl Display for ObservedPool {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&self.inner, formatter)
        }
    }

    impl MemoryPool for ObservedPool {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
        }

        fn shrink(&self, reservation: &MemoryReservation, bytes: usize) {
            if self.armed.load(Ordering::Relaxed) {
                self.releases.fetch_add(1, Ordering::Relaxed);
                if self.source.strong_count() == 1 {
                    self.premature_release.store(true, Ordering::Relaxed);
                }
            }
            self.inner.shrink(reservation, bytes);
        }

        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> Result<()> {
            self.inner.try_grow(reservation, additional)
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }

        fn memory_limit(&self) -> MemoryLimit {
            self.inner.memory_limit()
        }
    }

    #[tokio::test]
    async fn cancelled_sealed_input_drops_source_before_key_lease() -> Result<()> {
        let make_batch = || {
            RecordBatch::try_from_iter([(
                "key",
                Arc::new(Int32Array::from(vec![7; 128])) as ArrayRef,
            )])
        };
        let batch = make_batch()?;
        let source = Arc::downgrade(batch.column(0));
        let pool = Arc::new(ObservedPool {
            inner: GreedyMemoryPool::new(64 * 1024),
            source: source.clone(),
            armed: AtomicBool::new(false),
            releases: AtomicUsize::new(0),
            premature_release: AtomicBool::new(false),
        });
        let native_pool: Arc<dyn MemoryPool> = pool.clone();
        let memory = MemoryConsumer::new("input-key-drop-test").register(&native_pool);
        let schema = batch.schema();
        let mut buffer = PartitionedBuffer::new(
            Arc::clone(&schema),
            vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
                "key", 0,
            )))],
            128,
        );
        let mut history = SharedHistoryBuffer::new(schema, memory.new_empty());
        let mut governor = WorkGovernor::default();
        let slice = SliceControl::for_test_budget(NonZeroUsize::MIN);
        let baseline = pool.reserved();
        let input_memory = history.admit_input(&batch, false)?;
        {
            let mut admitting = Box::pin(buffer.admit_ordered_input(
                batch,
                input_memory,
                None,
                None,
                None,
                &mut history,
                &mut governor,
                &slice,
                || false,
            ));
            // Evaluate the key, then seal it on the following poll.
            assert!(futures::poll!(admitting.as_mut()).is_pending());
            assert!(futures::poll!(admitting.as_mut()).is_pending());
            // Only the input batch and its sealed key batch retain this array.
            assert_eq!(source.strong_count(), 2);
            assert!(pool.reserved() > baseline);

            pool.armed.store(true, Ordering::Relaxed);
            drop(admitting);
            pool.armed.store(false, Ordering::Relaxed);
        }
        assert!(pool.releases.load(Ordering::Relaxed) > 0);
        assert!(!pool.premature_release.load(Ordering::Relaxed));
        assert!(source.upgrade().is_none());
        assert_eq!(pool.reserved(), baseline);
        assert_eq!((buffer.buffered_rows(), history.end_index()), (0, 0));
        assert!(buffer.key_schema.is_none());

        let batch = make_batch()?;
        let input_memory = history.admit_input(&batch, false)?;
        buffer
            .admit_ordered_input(
                batch,
                input_memory,
                None,
                None,
                None,
                &mut history,
                &mut governor,
                &SliceControl::default(),
                || false,
            )
            .await?;
        drop(buffer);
        drop(history);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn aliased_keys_share_admission_until_the_last_owner() -> Result<()> {
        let suffix = "x".repeat(128);
        let values: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..128).map(|index| format!("{index:03}-{suffix}")),
        ));
        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, 1]),
            values,
        )?);
        // Each payload is just above the 16KiB metadata headroom: double charging
        // an aliased input cannot fit, while legitimate key owners still can.
        let primitive: ArrayRef = Arc::new(Int32Array::from_iter_values(0..4097));
        for array in [primitive, dictionary] {
            let values_owner = array
                .as_any()
                .downcast_ref::<DictionaryArray<Int32Type>>()
                .map(|array| Arc::downgrade(array.values()));
            let array_bytes = array.get_buffer_memory_size();
            let array_owner = Arc::downgrade(&array);
            let batch = RecordBatch::try_from_iter([("key", array)])?;
            let source_bytes = batch.get_array_memory_size();
            assert!(source_bytes > 16 * 1024);
            let limit = source_bytes + 16 * 1024;
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let memory =
                MemoryConsumer::new("aliased-key-retention-test").register(&pool);
            let schema = batch.schema();
            let key = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
            let mut buffer =
                PartitionedBuffer::new(Arc::clone(&schema), vec![key.clone(), key], 2);
            let mut history = SharedHistoryBuffer::new(schema, memory.new_empty());
            let mut governor = WorkGovernor::default();
            let input_memory = history.admit_input(&batch, false)?;
            buffer
                .admit_ordered_input(
                    batch,
                    input_memory,
                    None,
                    None,
                    None,
                    &mut history,
                    &mut governor,
                    &SliceControl::default(),
                    || false,
                )
                .await?;

            let schema_owner = Arc::downgrade(buffer.key_schema.as_ref().unwrap());
            let before_keys = pool.reserved();
            let first = buffer.partition_columns[0].key(0)?;
            let first_values = first.scalar_values()?;
            let second = buffer.partition_columns[0].key(1)?;
            assert_eq!(pool.reserved(), before_keys);
            assert!(!first.same_values(&second)?);

            drop(buffer);
            drop(history);
            drop(memory);
            assert!(schema_owner.upgrade().is_some());
            let retained = pool.reserved();
            assert!(retained >= array_bytes);
            assert!(array_owner.upgrade().is_some());
            assert_eq!(first.scalar_values()?, first_values);
            if let Some(values_owner) = &values_owner {
                assert_eq!(values_owner.upgrade().unwrap().len(), 128);
            }
            drop(first);
            assert_eq!(pool.reserved(), retained);
            assert!(array_owner.upgrade().is_some());
            if let Some(values_owner) = &values_owner {
                assert!(values_owner.upgrade().is_some());
            }
            drop(second);
            assert!(array_owner.upgrade().is_none());
            if let Some(values_owner) = &values_owner {
                assert!(values_owner.upgrade().is_none());
            }
            assert_eq!(pool.reserved(), 0);
            assert!(schema_owner.upgrade().is_none());
        }
        Ok(())
    }

    #[tokio::test]
    async fn shared_slices_charge_array_objects_in_both_key_preparation_paths()
    -> Result<()> {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field};
        use datafusion_hash_grouped_order::PartitionRange;

        for closed_grouped in [false, true] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let memory = MemoryConsumer::new("slice-array-test").register(&pool);
            let schema =
                Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
            let original = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from_iter_values(0..1024))],
            )?;
            let backing = memory.new_empty();
            backing.try_grow(
                RecordBatchMemoryCounter::new()
                    .count_batch_with_array_overhead(&original),
            )?;
            let batch = original.slice(8, 4);
            let array = batch.column(0);
            let object_bytes =
                array.get_array_memory_size() - array.get_buffer_memory_size();
            assert!(object_bytes > 0);
            // shared_source clones these exact ArrayRefs, unlike the original.
            let mut counter = RecordBatchMemoryCounter::new();
            counter.count_batch(&batch.clone());
            assert_eq!(
                counter.count_batch_with_array_overhead(&batch),
                object_bytes
            );
            let mut staging = StagingInput {
                shared_source: Some(batch.clone()),
                batch: Some(batch),
                keys: None,
                memory: memory.new_empty(),
                shared_backing: Some(Arc::new(backing)),
            };
            let mut grouped = if closed_grouped {
                Some(GroupedRanges::admit(
                    vec![PartitionRange {
                        start: 0,
                        end: 4,
                        is_complete: true,
                    }],
                    0,
                    None,
                    &memory,
                    None,
                )?)
            } else {
                None
            };
            let buffer = PartitionedBuffer::new(schema, vec![], 4);
            let mut governor = WorkGovernor::default();
            let slice = SliceControl::default();
            let mut work = CoopWork::new(&mut governor, &slice, || false);
            buffer
                .prepare_keys(&mut staging, &mut grouped, 0, &mut work)
                .await?;
            assert_eq!(
                staging.memory.size(),
                object_bytes + size_of::<ArrayRef>(),
                "closed_grouped={closed_grouped}"
            );
            drop(staging);
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
    }
}
