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

use super::*;
use crate::config::CancellationPolicy;
use crate::execution::common::scheduling::SliceControl;
use crate::execution::common::work::WorkGovernor;
use crate::execution::matching::static_test_support::CountingBoolExpr;
use datafusion::arrow::array::Int32Array;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::DataFusionError;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool,
};
use datafusion::physical_expr::expressions::Column;
use std::fmt::{Display, Formatter};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::Poll;

#[test]
fn bound_columns_retire_incrementally_before_the_memory_lease() -> Result<()> {
    use datafusion::arrow::array::{Array, NullArray};
    use std::sync::Weak;

    // Checking weak array handles when the lease shrinks also exercises field
    // drop order on cancellation before retirement has drained the bounds.
    #[derive(Debug)]
    struct RetirementPool {
        inner: GreedyMemoryPool,
        arrays: Vec<Weak<dyn Array>>,
    }
    impl Display for RetirementPool {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&self.inner, f)
        }
    }
    impl MemoryPool for RetirementPool {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
        }
        fn shrink(&self, reservation: &MemoryReservation, bytes: usize) {
            assert!(
                self.arrays.iter().all(|array| array.strong_count() == 0),
                "batch and bound handles must drop before their lease"
            );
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

    for finish in [false, true] {
        let schema =
            Arc::new(Schema::new(vec![Field::new("value", DataType::Null, true)]));
        let mut arrays = Vec::new();
        let batches = (0..3)
            .map(|_| {
                // Null columns keep an ArrayRef in BoundBatchColumns, making
                // both owners observable without retaining an extra strong ref.
                let array: ArrayRef = Arc::new(NullArray::new(1));
                arrays.push(Arc::downgrade(&array));
                RecordBatch::try_new(schema.clone(), vec![array]).unwrap()
            })
            .collect();
        let pool = Arc::new(RetirementPool {
            inner: GreedyMemoryPool::new(4096),
            arrays,
        });
        let native_pool: Arc<dyn MemoryPool> = pool.clone();
        let memory = MemoryConsumer::new("retirement-test").register(&native_pool);
        let mut collection = BatchCollection::try_new(batches, schema)?;
        for index in 0..3 {
            assert!(collection.bind_input_chunk(
                index,
                &[0],
                &memory,
                &mut |_| Ok(())
            )?);
        }
        let mut retiring = RetiringHead::new(collection, memory);
        assert!(pool.arrays.iter().all(|array| array.strong_count() == 2));
        let admitted = pool.reserved();
        assert!(admitted > 0);
        let mut work = 0;
        let mut completed = |units| {
            work += units;
            assert_eq!(pool.reserved(), admitted);
            Ok(())
        };
        if finish {
            for index in 0..3 {
                assert!(!retiring.advance_chunk(&mut completed)?);
                for (batch, array) in pool.arrays.iter().enumerate() {
                    assert_eq!(array.strong_count(), if batch <= index { 1 } else { 2 });
                }
            }
            assert!(pool.arrays.iter().all(|array| array.strong_count() == 1));
            for index in 0..3 {
                assert!(!retiring.advance_chunk(&mut completed)?);
                assert_eq!(pool.arrays[index].strong_count(), 0);
            }
            assert!(retiring.advance_chunk(&mut completed)?);
            assert_eq!(work, 12);
            let memory = retiring.into_memory();
            assert_eq!(pool.reserved(), admitted);
            drop(memory);
        } else {
            // An interrupted stream drops the undrained owners and lease.
            drop(retiring);
        }
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

fn make_batch(schema: &SchemaRef, a: i32, b: i32, n: usize) -> RecordBatch {
    make_nullable_batch(schema, Some(a), Some(b), n)
}

fn make_nullable_batch(
    schema: &SchemaRef,
    a: Option<i32>,
    b: Option<i32>,
    n: usize,
) -> RecordBatch {
    let a_vec = vec![a; n];
    let b_vec = vec![b; n];
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int32Array::from(a_vec)),
            Arc::new(Int32Array::from(b_vec)),
        ],
    )
    .unwrap()
}

fn setup() -> (SchemaRef, Vec<PhysicalSortExpr>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]));
    let sort_keys = vec![
        PhysicalSortExpr::new_default(Arc::new(Column::new("a", 0))),
        PhysicalSortExpr::new_default(Arc::new(Column::new("b", 1))),
    ];
    (schema, sort_keys)
}

#[derive(Debug)]
struct EvaluationDenyPool {
    inner: GreedyMemoryPool,
    calls: Arc<AtomicUsize>,
    deny_at: AtomicUsize,
}

impl Display for EvaluationDenyPool {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.inner, formatter)
    }
}

impl MemoryPool for EvaluationDenyPool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, bytes: usize) {
        self.inner.shrink(reservation, bytes);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        if self.calls.load(Ordering::SeqCst) >= self.deny_at.load(Ordering::SeqCst) {
            return Err(DataFusionError::ResourcesExhausted(
                "test denied partition-key admission".into(),
            ));
        }
        self.inner.try_grow(reservation, additional)
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

mod replay_keys;

fn nullable_setup() -> (SchemaRef, Vec<PhysicalSortExpr>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
    ]));
    let sort_keys = vec![
        PhysicalSortExpr::new_default(Arc::new(Column::new("a", 0))),
        PhysicalSortExpr::new_default(Arc::new(Column::new("b", 1))),
    ];
    (schema, sort_keys)
}

fn buffered_state(buffer: &PartitionedBuffer) -> (usize, usize, usize, Vec<(i32, i32)>) {
    let mut rows = Vec::new();
    for batch in &buffer.batches {
        let a = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("buffer test column a");
        let b = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("buffer test column b");
        rows.extend(a.values().iter().copied().zip(b.values().iter().copied()));
    }
    (
        buffer.buffered_rows,
        buffer.batches.len(),
        buffer.guaranteed_safe_rows,
        rows,
    )
}

#[tokio::test]
async fn selection_accounts_for_retained_ranges() -> Result<()> {
    // Uniform keys retain one range, regardless of the number of input rows.
    for limit in [0, 1024] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let memory = MemoryConsumer::new("range-admission").register(&pool);
        let (schema, sort_keys) = setup();
        let mut buffer = PartitionedBuffer::new(schema.clone(), sort_keys, 1024);
        buffer.try_append(make_batch(&schema, 1, 1, 1024))?;
        let before = buffered_state(&buffer);
        let result = buffer
            .select_head(
                true,
                None,
                memory.new_empty(),
                &mut WorkGovernor::default(),
                &SliceControl::default(),
                || false,
            )
            .await;
        if limit == 0 {
            assert!(matches!(
                result,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(buffered_state(&buffer), before);
            assert_eq!(pool.reserved(), 0);
        } else {
            let (head, lease) = result?;
            let head = head.expect("selected head");
            assert_eq!(head.partitions.ranges, vec![0..1024]);
            assert!(lease.size() < 1024);
            drop((head, lease));
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn selection_preparation_rolls_back_and_commit_errors_preserve_publication()
-> Result<()> {
    use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;

    async fn admit_batches(
        buffer: &mut PartitionedBuffer,
        history: &mut SharedHistoryBuffer,
        batches: impl IntoIterator<Item = RecordBatch>,
    ) -> Result<()> {
        let mut governor = WorkGovernor::default();
        for batch in batches {
            let input_memory = history.admit_input(&batch, false)?;
            buffer
                .admit_ordered_input(
                    batch,
                    input_memory,
                    None,
                    None,
                    None,
                    history,
                    &mut governor,
                    &SliceControl::default(),
                    || false,
                )
                .await?;
        }
        Ok(())
    }

    for (final_input, keys, expected_rows, expected_end) in [
        (false, [1, 1], 0, PhysicalHeadEnd::OpenTail),
        (true, [1, 1], 2, PhysicalHeadEnd::InputEnd),
        (false, [1, 2], 1, PhysicalHeadEnd::PartitionBoundary),
    ] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = MemoryConsumer::new("selection-transaction").register(&pool);
        let (schema, sort_keys) = setup();
        let mut buffer = PartitionedBuffer::new(Arc::clone(&schema), sort_keys, 3);
        let mut history =
            SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
        admit_batches(
            &mut buffer,
            &mut history,
            keys.into_iter().map(|key| make_batch(&schema, key, key, 1)),
        )
        .await?;
        let before = buffered_state(&buffer);
        let source_bytes = pool.reserved();
        assert!(source_bytes > 0);
        let mut governor = WorkGovernor::default();
        governor
            .bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 0)?)?;
        assert!(
            buffer
                .select_head(
                    final_input,
                    None,
                    memory.new_empty(),
                    &mut governor,
                    &SliceControl::default(),
                    || true,
                )
                .await
                .is_err()
        );
        assert_eq!(buffered_state(&buffer), before);
        assert_eq!(pool.reserved(), source_bytes);

        let mut governor = WorkGovernor::default();
        let slice = SliceControl::for_test_budget(NonZeroUsize::MIN);
        let (head, lease) = buffer
            .select_head(
                final_input,
                None,
                memory.new_empty(),
                &mut governor,
                &slice,
                || false,
            )
            .await?;
        if expected_rows == 0 {
            assert!(head.is_none());
            assert_eq!(buffer.guaranteed_safe_rows, 2);
        } else {
            let head = head.unwrap();
            assert_eq!((head.num_rows(), head.end()), (expected_rows, expected_end));
            assert_eq!(buffer.buffered_rows(), 2 - expected_rows);
            if final_input {
                assert!(buffer.batches.is_empty());
            } else {
                assert_eq!(buffered_state(&buffer), (1, 1, 1, vec![(2, 2)]));
            }
        }
        drop((buffer, history, lease));
        assert_eq!(pool.reserved(), 0);
    }

    // An unfinished selection owns admitted scratch across batch checkpoints
    // while its source stays intact.
    let limit = 1024 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let memory = MemoryConsumer::new("selection-retry").register(&pool);
    let (schema, sort_keys) = setup();
    let mut buffer = PartitionedBuffer::new(Arc::clone(&schema), sort_keys, 66);
    let mut history = SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
    admit_batches(
        &mut buffer,
        &mut history,
        (0..65).map(|_| make_batch(&schema, 1, 1, 1)),
    )
    .await?;
    let before = buffered_state(&buffer);
    let source_bytes = pool.reserved();
    assert!(source_bytes > 0);
    let mut governor = WorkGovernor::default();
    let slice = SliceControl::for_test_budget(NonZeroUsize::MIN);
    let blocker = memory.new_empty();
    {
        let mut selection = Box::pin(buffer.select_head(
            true,
            None,
            memory.new_empty(),
            &mut governor,
            &slice,
            || false,
        ));
        assert!(futures::poll!(selection.as_mut()).is_pending());
        assert!(pool.reserved() > source_bytes);
        blocker.try_grow(limit - pool.reserved())?;
        let error = loop {
            match futures::poll!(selection.as_mut()) {
                Poll::Pending => {}
                Poll::Ready(Ok(_)) => panic!("selection retained unadmitted metadata"),
                Poll::Ready(Err(error)) => break error,
            }
        };
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        drop(selection);
    }
    assert_eq!(buffered_state(&buffer), before);
    assert_eq!(pool.reserved(), source_bytes + blocker.size());
    drop(blocker);
    {
        let mut selection = Box::pin(buffer.select_head(
            true,
            None,
            memory.new_empty(),
            &mut governor,
            &slice,
            || false,
        ));
        assert!(futures::poll!(selection.as_mut()).is_pending());
        drop(selection);
    }
    assert_eq!(buffered_state(&buffer), before);
    assert_eq!(pool.reserved(), source_bytes);
    drop((buffer, history));
    assert_eq!(pool.reserved(), 0);

    // Once selection publishes the replacement tail, post-commit cancellation
    // or drop preserves that tail and releases retired/head reservations.
    for (head_batches, drop_mid_commit) in [
        (COARSE_WORK_BATCH_SIZE + 1, false),
        (COARSE_WORK_BATCH_SIZE + 1, true),
        (1, false),
    ] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let memory = MemoryConsumer::new("selection-post-commit").register(&pool);
        let (schema, sort_keys) = setup();
        let mut buffer =
            PartitionedBuffer::new(Arc::clone(&schema), sort_keys, head_batches + 2);
        let mut history =
            SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
        admit_batches(
            &mut buffer,
            &mut history,
            (0..head_batches)
                .map(|_| make_batch(&schema, 1, 1, 1))
                .chain(std::iter::once(make_batch(&schema, 2, 2, 1))),
        )
        .await?;
        let source_bytes = pool.reserved();
        let old_buffer_bytes = buffer.selection_memory.as_ref().unwrap().size();
        assert!(source_bytes > old_buffer_bytes && old_buffer_bytes > 0);
        let history_bytes = source_bytes - old_buffer_bytes;
        let first_key = Arc::downgrade(&buffer.partition_columns[0].batch);
        let last_head_key =
            Arc::downgrade(&buffer.partition_columns[head_batches - 1].batch);
        assert_eq!(first_key.strong_count(), 2);

        if drop_mid_commit {
            let mut governor = WorkGovernor::default();
            let slice = SliceControl::for_test_budget(NonZeroUsize::MIN);
            let mut selection = Box::pin(buffer.select_head(
                false,
                None,
                memory.new_empty(),
                &mut governor,
                &slice,
                || false,
            ));
            while first_key.strong_count() > 1 {
                assert!(futures::poll!(selection.as_mut()).is_pending());
            }
            assert_eq!(last_head_key.strong_count(), 2);
            drop(selection);
        } else {
            let mut governor = WorkGovernor::default();
            governor.bind_cancellation_policy(
                CancellationPolicy::try_from_configured(1, 0)?,
            )?;
            let triggered = AtomicBool::new(false);
            let expected_last_count = if head_batches > 1 { 2 } else { 1 };
            let error = buffer
                .select_head(
                    false,
                    None,
                    memory.new_empty(),
                    &mut governor,
                    &SliceControl::default(),
                    || {
                        if first_key.strong_count() == 1 {
                            assert_eq!(last_head_key.strong_count(), expected_last_count);
                            triggered.store(true, Ordering::SeqCst);
                            true
                        } else {
                            false
                        }
                    },
                )
                .await
                .err()
                .expect("post-commit cancellation must return an error");
            assert!(triggered.load(Ordering::SeqCst));
            assert!(
                matches!(error, DataFusionError::Internal(_))
                    && error.to_string().contains("cancelled"),
                "{error}"
            );
        }

        assert_eq!(buffered_state(&buffer), (1, 1, 1, vec![(2, 2)]));
        let tail_buffer_bytes = buffer.selection_memory.as_ref().unwrap().size();
        assert!(tail_buffer_bytes > 0 && tail_buffer_bytes < old_buffer_bytes);
        assert_eq!(pool.reserved(), history_bytes + tail_buffer_bytes);

        let (tail_head, tail_lease) = buffer
            .select_head(
                true,
                None,
                memory.new_empty(),
                &mut WorkGovernor::default(),
                &SliceControl::default(),
                || false,
            )
            .await?;
        let tail_head = tail_head.expect("published tail remains selectable");
        assert_eq!(
            (tail_head.num_rows(), tail_head.end()),
            (1, PhysicalHeadEnd::InputEnd)
        );
        assert_eq!(buffered_state(&buffer), (0, 0, 0, vec![]));
        drop((tail_head, tail_lease, buffer));
        assert_eq!(pool.reserved(), history_bytes);
        drop(history);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn asymmetric_selection_reserves_metadata_for_each_side() -> Result<()> {
    for (head_only, tail_only, shared_batch) in [(129, 1, false), (1, 64, true)] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = MemoryConsumer::new("asymmetric-selection").register(&pool);
        let (schema, sort_keys) = setup();
        let mut buffer = PartitionedBuffer::new_at_logical_partition_boundaries(
            Arc::clone(&schema),
            sort_keys,
        );
        for _ in 0..head_only {
            buffer.try_append(make_batch(&schema, 1, 1, 1))?;
        }
        if shared_batch {
            buffer.try_append(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    Arc::new(Int32Array::from(vec![1, 2])),
                ],
            )?)?;
        }
        for _ in 0..tail_only {
            buffer.try_append(make_batch(&schema, 2, 2, 1))?;
        }
        let head_count = head_only + usize::from(shared_batch);
        let tail_count = tail_only + usize::from(shared_batch);

        let mut governor = WorkGovernor::default();
        let (head, lease) = buffer
            .select_head(
                false,
                None,
                memory.new_empty(),
                &mut governor,
                &SliceControl::default(),
                || false,
            )
            .await?;
        let head = head.expect("the first partition is complete");
        let (collection, partitions) = head.into_parts();
        let end = partitions.end;
        assert!(partitions.open_key.is_none());
        assert_eq!(end, PhysicalHeadEnd::PartitionBoundary);
        assert_eq!(collection.num_rows(), head_count);
        assert_eq!(collection.into_batches().capacity(), head_count);

        assert_eq!(buffer.buffered_rows(), tail_count);
        assert_eq!(buffer.batches.len(), tail_count);
        assert_eq!(buffer.batches.capacity(), tail_count);
        assert_eq!(buffer.partition_columns.capacity(), tail_count);
        drop((partitions, lease));
        assert_eq!(
            pool.reserved(),
            buffer.selection_memory.as_ref().unwrap().size()
        );
        drop(buffer);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn cached_safe_prefix_does_no_reported_selection_work() -> Result<()> {
    let (schema, sort_keys) = setup();
    let mut buffer = PartitionedBuffer::new(Arc::clone(&schema), sort_keys, 3);
    buffer.try_append(make_batch(&schema, 1, 1, 1))?;
    buffer.take_processable(false)?;
    buffer.try_append(make_batch(&schema, 1, 1, 1))?;
    assert_eq!(buffer.guaranteed_safe_rows, 2);
    let mut governor = WorkGovernor::default();
    governor.bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 0)?)?;
    assert!(
        buffer
            .take_processable_plan_with_governor(
                false,
                &mut governor,
                &SliceControl::default(),
                || true,
            )?
            .is_none()
    );
    assert_eq!(governor.progress_epoch_for_observation(), 0);
    assert_eq!(buffered_state(&buffer), (2, 2, 2, vec![(1, 1), (1, 1)]));
    Ok(())
}

#[test]
fn flush_policy_distinguishes_finite_thresholds_from_logical_boundaries() {
    for (policy, rows, full) in [
        (FlushPolicy::RowThreshold(2), 1, false),
        (FlushPolicy::RowThreshold(2), 2, true),
        (FlushPolicy::LogicalPartitionBoundaryOnly, usize::MAX, false),
    ] {
        assert_eq!(policy.threshold_reached(rows), full);
    }
}

#[tokio::test]
async fn append_keys_resume_once_and_publish_input_with_history_atomically() -> Result<()>
{
    let (schema, _) = setup();
    let calls = Arc::new(AtomicUsize::new(0));
    let keys = vec![PhysicalSortExpr::new_default(Arc::new(
        CountingBoolExpr::returning(Arc::clone(&calls), true),
    ))];
    let mut buffer = PartitionedBuffer::new(Arc::clone(&schema), keys, 1);

    buffer.try_append(make_batch(&schema, 1, 1, 1))?;
    buffer.take_processable(false)?;
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let failed_calls = Arc::new(AtomicUsize::new(0));
    let keys = vec![PhysicalSortExpr::new_default(Arc::new(
        CountingBoolExpr::failing(Arc::clone(&failed_calls)),
    ))];
    let mut failing = PartitionedBuffer::new(schema.clone(), keys, 1);
    assert!(failing.try_append(make_batch(&schema, 1, 1, 1)).is_err());
    assert_eq!(failing.buffered_rows(), 0);
    assert_eq!(failed_calls.load(Ordering::SeqCst), 1);

    let calls = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let counts = || calls.each_ref().map(|c| c.load(Ordering::SeqCst));
    let pool = Arc::new(EvaluationDenyPool {
        inner: GreedyMemoryPool::new(1024 * 1024),
        calls: Arc::clone(&calls[1]),
        deny_at: AtomicUsize::new(usize::MAX),
    });
    let native_pool: Arc<dyn MemoryPool> = pool.clone();
    let memory = MemoryConsumer::new("append-suspension-test").register(&native_pool);
    let keys = calls
        .iter()
        .map(|counter| {
            PhysicalSortExpr::new_default(Arc::new(CountingBoolExpr::returning(
                Arc::clone(counter),
                true,
            )))
        })
        .collect();
    let mut buffer = PartitionedBuffer::new(Arc::clone(&schema), keys, 2);
    let mut history = crate::execution::storage::history_buffer::SharedHistoryBuffer::new(
        Arc::clone(&schema),
        memory.new_empty(),
    );
    let mut governor = WorkGovernor::default();
    let slice = SliceControl::for_test_budget(NonZeroUsize::MIN);
    let batch = make_batch(&schema, 1, 1, 1);
    {
        let input_memory = history.admit_input(&batch, false)?;
        let mut preparing = Box::pin(buffer.admit_ordered_input(
            batch.clone(),
            input_memory,
            None,
            None,
            None,
            &mut history,
            &mut governor,
            &slice,
            || false,
        ));
        assert!(futures::poll!(preparing.as_mut()).is_pending());
        assert_eq!(counts(), [1, 0]);
        assert!(futures::poll!(preparing.as_mut()).is_pending());
        assert_eq!(counts(), [1, 1]);
        preparing.await?;
    }
    assert_eq!((buffer.buffered_rows(), history.end_index()), (1, 1));
    assert_eq!(counts(), [1, 1]);
    let published_bytes = pool.reserved();
    // The first expression is admitted, then the second evaluated result is
    // denied before any later expression can run or any input is published.
    pool.deny_at.store(2, Ordering::SeqCst);
    let input_memory = history.admit_input(&batch, false)?;
    let error = buffer
        .admit_ordered_input(
            batch.clone(),
            input_memory,
            None,
            None,
            None,
            &mut history,
            &mut governor,
            &slice,
            || false,
        )
        .await
        .expect_err("the second key result must be denied");
    assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    assert_eq!(counts(), [2, 2]);
    assert_eq!((buffer.buffered_rows(), history.end_index()), (1, 1));
    assert_eq!(pool.reserved(), published_bytes);
    pool.deny_at.store(usize::MAX, Ordering::SeqCst);

    let expected_rows = 2;
    let published_bytes = pool.reserved();
    let buffer_bytes = buffer.selection_memory.as_ref().unwrap().size();
    for deny in [true, false] {
        let blocker = memory.new_empty();
        let input_memory = history.admit_input(&batch, false)?;
        let result = if deny {
            let mut preparing = Box::pin(buffer.admit_ordered_input(
                batch.clone(),
                input_memory,
                None,
                None,
                None,
                &mut history,
                &mut governor,
                &slice,
                || false,
            ));
            // Two native expression boundaries, then one admission boundary.
            // Key comparisons do not suspend within this single batch.
            for _ in 0..3 {
                assert!(futures::poll!(preparing.as_mut()).is_pending());
            }
            blocker.try_grow(1024 * 1024 - pool.reserved())?;
            preparing.await
        } else {
            buffer
                .admit_ordered_input(
                    batch.clone(),
                    input_memory,
                    None,
                    None,
                    None,
                    &mut history,
                    &mut governor,
                    &SliceControl::default(),
                    || false,
                )
                .await
        };
        if deny {
            assert!(matches!(
                result,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(
                (buffer.buffered_rows(), history.end_index()),
                (expected_rows - 1, expected_rows - 1)
            );
            assert_eq!(
                buffer.selection_memory.as_ref().unwrap().size(),
                buffer_bytes
            );
            assert_eq!(pool.reserved(), published_bytes + blocker.size());
        } else {
            result?;
            assert_eq!(
                (buffer.buffered_rows(), history.end_index()),
                (expected_rows, expected_rows)
            );
        }
    }

    let aborted = AtomicBool::new(false);
    let mut cancel_gov = WorkGovernor::default();
    cancel_gov
        .bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 0)?)?;
    let input_memory = history.admit_input(&batch, false)?;
    let mut preparing = Box::pin(buffer.admit_ordered_input(
        batch.clone(),
        input_memory,
        None,
        None,
        None,
        &mut history,
        &mut cancel_gov,
        &slice,
        || aborted.load(Ordering::SeqCst),
    ));
    for _ in 0..3 {
        assert!(futures::poll!(preparing.as_mut()).is_pending());
    }
    aborted.store(true, Ordering::SeqCst);
    let result = preparing.await;
    assert!(result.is_err());
    assert_eq!((buffer.buffered_rows(), history.end_index()), (2, 2));
    drop(batch);
    drop(buffer);
    drop(history);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn test_take_processable_single_partition_full() -> Result<()> {
    let (schema, sort_keys) = setup();
    let mut buffer = PartitionedBuffer::new(schema.clone(), sort_keys, 10);

    buffer.try_append(make_batch(&schema, 1, 1, 10))?;
    // All 10 rows are in one partition. tail_start will be 0.
    // Since it is full (>= 10), it should be processed.
    let head = buffer
        .take_processable_plan(false)?
        .expect("the threshold-sized open partition should be processed");
    assert_eq!(head.num_rows(), 10);
    assert_eq!(head.end(), PhysicalHeadEnd::OpenTail);
    assert!(!head.end().ends_partition());
    assert_eq!(buffer.buffered_rows(), 0);
    Ok(())
}

#[test]
fn cached_prefix_and_retained_tail_keep_exact_partition_ranges() -> Result<()> {
    let (schema, sort_keys) = setup();
    let mut buffer = PartitionedBuffer::new(schema.clone(), sort_keys, 20);

    buffer.try_append(make_batch(&schema, 1, 1, 1))?;
    buffer.take_processable(false)?;
    assert_eq!(buffer.guaranteed_safe_rows, 1);

    buffer.try_append(make_batch(&schema, 1, 1, 1))?;
    assert_eq!(buffer.guaranteed_safe_rows, 2);

    buffer.try_append(make_batch(&schema, 2, 2, 1))?;
    assert_eq!(buffer.take_processable(false)?.unwrap().num_rows(), 2);
    assert_eq!(buffer.buffered_rows(), 1);
    assert_eq!(buffer.guaranteed_safe_rows, 1);

    buffer.try_append(make_batch(&schema, 2, 2, 2))?;
    assert_eq!(buffer.guaranteed_safe_rows, 3);
    for (key, rows) in [(3, 2), (4, 1), (5, 1)] {
        buffer.try_append(make_batch(&schema, key, key, rows))?;
    }
    let head = buffer
        .take_processable_plan(false)?
        .expect("every complete suffix partition belongs to the head");
    assert_eq!(head.num_rows(), 6);
    assert_eq!(head.partitions.ranges, vec![0..3, 3..5, 5..6]);
    assert_eq!(head.end(), PhysicalHeadEnd::PartitionBoundary);
    assert_eq!(buffer.buffered_rows(), 1);
    assert_eq!(buffer.guaranteed_safe_rows, 1);
    assert_eq!(buffered_state(&buffer), (1, 1, 1, vec![(5, 5)]));
    assert_eq!(buffer.batches.len(), buffer.partition_columns.len());
    assert!(
        buffer
            .batches
            .iter()
            .zip(&buffer.partition_columns)
            .all(|(batch, keys)| batch.num_rows() == keys.rows)
    );

    Ok(())
}

#[test]
fn nullable_cached_prefix_joins_continuation_before_complete_suffix() -> Result<()> {
    let (schema, sort_keys) = nullable_setup();
    let mut buffer = PartitionedBuffer::new(schema.clone(), sort_keys, 10);

    buffer.try_append(make_nullable_batch(&schema, None, None, 1))?;
    buffer.take_processable(false)?;
    assert_eq!(buffer.guaranteed_safe_rows, 1);

    buffer.try_append(make_nullable_batch(&schema, None, None, 1))?;
    assert_eq!(buffer.guaranteed_safe_rows, 2);

    buffer.try_append(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![
                None,
                None,
                Some(1),
                Some(1),
                Some(2),
            ])),
            Arc::new(Int32Array::from(vec![None; 5])),
        ],
    )?)?;
    let head = buffer
        .take_processable_plan(false)?
        .expect("the null prefix and complete suffix partitions belong together");
    assert_eq!(head.num_rows(), 6);
    assert_eq!(head.partitions.ranges, vec![0..4, 4..6]);
    assert_eq!(head.end(), PhysicalHeadEnd::PartitionBoundary);
    assert_eq!(
        head.collection.batch(2).column(0).as_ref(),
        &Int32Array::from(vec![None, None, Some(1), Some(1)])
    );
    assert_eq!(buffer.buffered_rows(), 1);
    assert_eq!(buffer.guaranteed_safe_rows, 1);
    assert_eq!(
        buffer.batches[0].column(0).as_ref(),
        &Int32Array::from(vec![Some(2)])
    );

    Ok(())
}
