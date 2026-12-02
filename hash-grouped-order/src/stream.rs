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

//! Cooperative async stream emitting [`GroupedBatch`] with explicit boundaries.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::utils::memory::RecordBatchMemoryTracker;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryReservation,
};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::metrics::BaselineMetrics;
use datafusion::physical_plan::spill::SpillManager;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{Stream, StreamExt};

use crate::config::{CooperativeBudget, GroupEmitOrder, HashGroupedOrderConfig};
use crate::engine::{
    BufferedSpillInput, GroupedBatch, InMemoryGroupedEngine, IngestOutcome,
    is_resources_exhausted,
};
use crate::filter::PartitionMaskExtractor;
use crate::metrics::HashGroupedOrderMetrics;
use crate::spill::{
    ExternalSortAdapter, RadixSpillPartitioner, SequentialSpillWriter, SpillBucket,
    open_external_sort_stream, open_spill_file_stream,
};

/// Stream yielding [`GroupedBatch`] items with explicit logical partition slices.
pub trait GroupedBatchStream: Stream<Item = Result<GroupedBatch>> + Unpin {
    /// Output Arrow schema of batches yielded by this stream.
    fn schema(&self) -> SchemaRef;
}

/// Type-erased [`Send`]able [`GroupedBatchStream`].
pub type SendableGroupedBatchStream = Pin<Box<dyn GroupedBatchStream + Send>>;

/// Cap native expression evaluation, interning and spill partitioning even when
/// an upstream producer returns a single oversized batch. Ordinary batches
/// pass through unchanged; only oversized input creates sliced views.
pub(crate) fn bounded_batches(
    input: SendableRecordBatchStream,
    limit: usize,
) -> SendableRecordBatchStream {
    let schema = input.schema();
    let chunks = futures::stream::try_unfold(
        (input, None),
        move |(mut input, pending): (_, Option<(RecordBatch, usize)>)| async move {
            let (batch, offset) = match pending {
                Some(pending) => pending,
                None => match input.next().await.transpose()? {
                    Some(batch) if batch.num_rows() <= limit => {
                        return Ok(Some((batch, (input, None))));
                    }
                    Some(batch) => (batch, 0),
                    None => return Ok(None),
                },
            };
            let len = (batch.num_rows() - offset).min(limit);
            let slice = batch.slice(offset, len);
            let next = offset + len;
            let pending = (next < batch.num_rows()).then_some((batch, next));
            Ok(Some((slice, (input, pending))))
        },
    );
    Box::pin(RecordBatchStreamAdapter::new(schema, chunks))
}

struct DriverState {
    schema: SchemaRef,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    partition_sort_options: Vec<SortOptions>,
    order_by: Vec<PhysicalSortExpr>,
    config: HashGroupedOrderConfig,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
    needed_columns: Option<Vec<bool>>,
    metrics: HashGroupedOrderMetrics,
    context: Arc<TaskContext>,
    spill_manager: SpillManager,
    target_batch_size: usize,
    partition: usize,

    /// Current input stream being consumed (`Some(input)` initially, or a reloaded
    /// [`SpillBucket`] stream).
    current_input: Option<(SendableRecordBatchStream, usize /* depth */)>,
    /// LIFO stack of disk-backed radix buckets waiting to be processed.
    pending_buckets: VecDeque<SpillBucket>,
    /// In-memory engine currently emitting Pass 3 batches.
    active_engine: Option<InMemoryGroupedEngine>,
    /// External `SortExec` fallback adapter currently emitting batches.
    active_external: Option<ExternalSortAdapter>,
    /// Unspillable reservation backing completed dictionary [`crate::spill::SpillRun`] handles
    /// so queued runs do not pin a `can_spill = true` registration in `FairSpillPool`.
    spill_file_memory: Option<MemoryReservation>,
}

impl DriverState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        input: SendableRecordBatchStream,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        partition_sort_options: Vec<SortOptions>,
        order_by: Vec<PhysicalSortExpr>,
        config: HashGroupedOrderConfig,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
        needed_columns: Option<Vec<bool>>,
        metrics: HashGroupedOrderMetrics,
        context: Arc<TaskContext>,
        partition: usize,
    ) -> Self {
        let schema = input.schema();
        let input = bounded_batches(input, config.cooperative.rows_per_quantum);
        let target_batch_size = config
            .target_batch_size
            .unwrap_or_else(|| context.session_config().batch_size())
            .max(1);
        let spill_manager = SpillManager::new(
            Arc::clone(&context.runtime_env()),
            metrics.spill.clone(),
            Arc::clone(&schema),
        )
        .with_compression_type(context.session_config().spill_compression());

        Self {
            schema,
            partition_by,
            partition_sort_options,
            order_by,
            config,
            filter,
            needed_columns,
            metrics,
            context,
            spill_manager,
            target_batch_size,
            partition,
            current_input: Some((input, 0)),
            pending_buckets: VecDeque::new(),
            active_engine: None,
            active_external: None,
            spill_file_memory: None,
        }
    }

    fn spill_file_memory(&mut self) -> MemoryReservation {
        self.spill_file_memory
            .get_or_insert_with(|| {
                MemoryConsumer::new(format!(
                    "HashGroupedOrderStream[{}] spill files",
                    self.partition
                ))
                .register(self.context.memory_pool())
            })
            .new_empty()
    }

    fn new_engine(&self) -> Result<InMemoryGroupedEngine> {
        let consumer =
            MemoryConsumer::new(format!("HashGroupedOrderStream[{}]", self.partition))
                .with_can_spill(true);
        let reservation = consumer.register(self.context.memory_pool());
        let share_byte_views = matches!(
            self.context.memory_pool().memory_limit(),
            MemoryLimit::Infinite
        );
        Ok(InMemoryGroupedEngine::try_new(
            Arc::clone(&self.schema),
            self.partition_by.clone(),
            self.partition_sort_options.clone(),
            self.order_by.clone(),
            self.config.emit_order,
            self.config.input_order_hint,
            self.filter.clone(),
            self.needed_columns.clone(),
            self.metrics.clone(),
            reservation,
        )?
        .with_share_byte_views(share_byte_views))
    }

    async fn next_batch(&mut self) -> Result<Option<GroupedBatch>> {
        let mut slice_start = Instant::now();
        let budget = self.config.cooperative;

        loop {
            // 1. Drain any active Pass 3 in-memory engine.
            if let Some(engine) = self.active_engine.as_mut() {
                if let Some(gb) = engine.next_grouped_batch(
                    self.target_batch_size.min(budget.rows_per_quantum),
                    budget.rows_per_quantum,
                )? {
                    return Ok(Some(gb));
                }
                self.active_engine = None;
                maybe_yield(budget, &mut slice_start).await;
                continue;
            }

            // 2. Drain any active external SortExec fallback adapter.
            if let Some(adapter) = self.active_external.as_mut() {
                if let Some(gb) = adapter.next_grouped_batch().await? {
                    return Ok(Some(gb));
                }
                self.active_external = None;
                maybe_yield(budget, &mut slice_start).await;
                continue;
            }

            // 3. Acquire the next input stream (either initial input or next spill bucket).
            let Some((mut stream, depth)) = self.take_next_input() else {
                return Ok(None);
            };

            // 4. Pass 1: ingest into an in-memory engine, spilling on memory pressure.
            let mut engine = self.new_engine()?;
            let mut spilled_rejected: Option<RecordBatch> = None;
            let mut hit_memory_pressure = false;
            let mut work_since_yield = 0_usize;

            while let Some(item) = stream.next().await {
                let batch = item?;
                let batch_rows = batch.num_rows();
                match engine.ingest_batch(batch)? {
                    IngestOutcome::Accepted => {
                        // Each ready input also costs a poll, including an empty batch.
                        work_since_yield += batch_rows.max(1);
                        if work_since_yield >= budget.rows_per_quantum {
                            work_since_yield = 0;
                            maybe_yield(budget, &mut slice_start).await;
                        }
                    }
                    IngestOutcome::NeedsSpill { batch } => {
                        spilled_rejected = Some(batch);
                        hit_memory_pressure = true;
                        break;
                    }
                    IngestOutcome::NeedsSpillAfterAccept => {
                        hit_memory_pressure = true;
                        break;
                    }
                }
            }

            if hit_memory_pressure {
                self.handle_overflow(
                    engine,
                    spilled_rejected,
                    Some(stream),
                    depth,
                    &mut slice_start,
                )
                .await?;
                continue;
            }

            // 5. Pass 2: prune dead partitions, build CSR offsets, and scatter in chunks.
            let needs_scatter = match engine
                .prepare_emission(self.target_batch_size, budget, &mut slice_start)
                .await
            {
                Ok(needs) => needs,
                Err(err) if is_resources_exhausted(&err) => {
                    self.handle_overflow(engine, None, None, depth, &mut slice_start)
                        .await?;
                    continue;
                }
                Err(err) => return Err(err),
            };

            if !needs_scatter {
                continue;
            }

            // 6. Charge the first output while the original input can still spill.
            // Later gather denials propagate: replay would duplicate emitted rows.
            let first = match engine.next_grouped_batch(
                self.target_batch_size.min(budget.rows_per_quantum),
                budget.rows_per_quantum,
            ) {
                Ok(first) => first,
                Err(err) if is_resources_exhausted(&err) => {
                    self.handle_overflow(engine, None, None, depth, &mut slice_start)
                        .await?;
                    continue;
                }
                Err(err) => return Err(err),
            };
            self.active_engine = Some(engine);
            if first.is_some() {
                return Ok(first);
            }
        }
    }

    fn take_next_input(&mut self) -> Option<(SendableRecordBatchStream, usize)> {
        if let Some(current) = self.current_input.take() {
            return Some(current);
        }
        let bucket = self.pending_buckets.pop_front()?;
        let stream = open_spill_file_stream(self.spill_manager.clone(), bucket.file);
        Some((stream, bucket.depth))
    }

    async fn handle_overflow(
        &mut self,
        mut engine: InMemoryGroupedEngine,
        rejected_batch: Option<RecordBatch>,
        remaining_stream: Option<SendableRecordBatchStream>,
        depth: usize,
        slice_start: &mut Instant,
    ) -> Result<()> {
        if !self.context.runtime_env().disk_manager.tmp_files_enabled() {
            engine.clear_metadata_and_release();
            return Err(DataFusionError::ResourcesExhausted(
                "HashGroupedOrderExec exceeded MemoryPool limit and disk spilling is disabled"
                    .to_string(),
            ));
        }

        // Choose External SortExec directly when:
        // - PartitionKeyOrder requires global `p` ordering across the entire partition;
        // - Maximum recursive radix split depth has been reached; or
        // - A spilled bucket has at most 1 group (including 0 buffered groups) or
        //   heavy-hitter single-partition skew.
        let num_groups = engine.num_groups();
        let use_external_sort = self.config.emit_order
            == GroupEmitOrder::PartitionKeyOrder
            || depth >= self.config.spill.max_spill_depth
            || (depth > 0
                && (num_groups <= 1
                    || engine
                        .max_group_row_fraction(self.config.cooperative, slice_start)
                        .await
                        >= self.config.spill.heavy_hitter_fraction));
        let buffered = engine.take_spill_input()?;
        // Release `engine.reservation` now so `drop(buffered)` unregisters the
        // spillable `FairSpillPool` consumer before `ExternalSorter` registers.
        drop(engine);
        let buffered_bytes = buffered.memory.size();
        let mut tuning = self.config.spill;
        tuning.spill_buffer_rows = tuning
            .spill_buffer_rows
            .min(self.config.cooperative.rows_per_quantum)
            .min(self.target_batch_size);

        if !use_external_sort {
            // Radix hash-partition buffered + rejected + remaining rows into R spill buckets.
            // Feed both `buffered.batches` and `rejected_batch` while both remain intact so
            // admission denial drops the partial partitioner and falls back to
            // sequential spill + external sort with zero lost rows. Spill I/O
            // errors remain fatal, even if they report ResourcesExhausted.
            let radix_partitioner = match RadixSpillPartitioner::try_new(
                self.spill_manager.clone(),
                self.partition_by.clone(),
                tuning,
                depth,
                &buffered.memory,
            ) {
                Ok(mut partitioner) => {
                    let mut exhausted = false;
                    for b in buffered.batches.iter().chain(rejected_batch.as_ref()) {
                        match partitioner.append_batch(b) {
                            Ok(Some(())) => {
                                maybe_yield(self.config.cooperative, slice_start).await
                            }
                            Ok(None) => {
                                exhausted = true;
                                break;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    if exhausted {
                        drop(partitioner);
                        None
                    } else {
                        Some(partitioner)
                    }
                }
                Err(err) if is_resources_exhausted(&err) => None,
                Err(err) => return Err(err),
            };

            if let Some(mut partitioner) = radix_partitioner {
                drop(buffered.batches);
                buffered.memory.shrink(buffered_bytes);
                // Charging an evaluated key can reject a batch before all ORDER BY
                // expressions ran. Validate after releasing `buffered.batches` and
                // before `remaining_stream` so SQL errors fire in arrival order
                // without OOMing against the pinned buffered prefix.
                if depth == 0
                    && let Some(batch) = &rejected_batch
                {
                    validate_exprs(
                        self.order_by.iter().map(|s| &s.expr),
                        batch,
                        tuning.spill_buffer_rows,
                    )?;
                }
                drop(rejected_batch);
                if let Some(mut rem) = remaining_stream {
                    let budget = self.config.cooperative;
                    while let Some(item) = rem.next().await {
                        let b = item?;
                        // Replayed buckets and the buffered/rejected prefix were
                        // already checked by ingest or above. Only fresh upstream
                        // chunks need this check before any radix bucket can emit rows.
                        if depth == 0 {
                            validate_exprs(
                                self.order_by.iter().map(|s| &s.expr),
                                &b,
                                tuning.spill_buffer_rows,
                            )?;
                        }
                        partitioner.append_batch(&b)?.ok_or_else(|| {
                            DataFusionError::ResourcesExhausted(
                                "HashGroupedOrder cannot admit radix scratch".to_owned(),
                            )
                        })?;
                        maybe_yield(budget, slice_start).await;
                    }
                }
                let run_memory = self.spill_file_memory();
                let buckets = partitioner
                    .finish(&run_memory, self.config.cooperative, slice_start)
                    .await?;
                // Push in reverse so DFS drains bucket 0 first and deletes its temp files early.
                for bucket in buckets.into_iter().rev() {
                    self.pending_buckets.push_front(bucket);
                }
                return Ok(());
            }
        }

        self.spill_to_external_sort(
            buffered,
            rejected_batch,
            remaining_stream,
            tuning.spill_buffer_rows,
            depth == 0,
            slice_start,
        )
        .await
    }

    async fn spill_to_external_sort(
        &mut self,
        mut buffered: BufferedSpillInput,
        rejected_batch: Option<RecordBatch>,
        remaining_stream: Option<SendableRecordBatchStream>,
        spill_buffer_rows: usize,
        validate_remaining_keys: bool,
        slice_start: &mut Instant,
    ) -> Result<()> {
        self.metrics.external_sort_fallbacks.add(1);
        let chunk_rows = self.target_batch_size.min(spill_buffer_rows).max(1);
        let mut tracker = RecordBatchMemoryTracker::new();
        for b in &buffered.batches {
            tracker.count_batch_with_array_overhead(b);
        }
        let mut remaining_buffered = buffered.memory.size();
        let mut writer =
            SequentialSpillWriter::new(self.spill_manager.clone(), chunk_rows);
        for b in buffered.batches.drain(..) {
            let release = tracker
                .uncount_batch_with_array_overhead(&b)
                .min(remaining_buffered);
            let completed = writer.append_or_flush_staged(b, &buffered.memory)?;
            buffered.memory.shrink(release);
            remaining_buffered -= release;
            if let Some(file) = completed {
                writer.push_completed_file(file, &buffered.memory)?;
            }
            maybe_yield(self.config.cooperative, slice_start).await;
        }
        drop(tracker);
        // Staged slices carry their own charge in the same reservation.
        drop(std::mem::take(&mut buffered.batches));
        buffered.memory.shrink(remaining_buffered);
        if let Some(b) = rejected_batch {
            if validate_remaining_keys {
                validate_exprs(
                    self.partition_by
                        .iter()
                        .chain(self.order_by.iter().map(|s| &s.expr)),
                    &b,
                    chunk_rows,
                )?;
            }
            writer.append_batch(b, &buffered.memory)?;
        }
        if let Some(mut rem) = remaining_stream {
            let budget = self.config.cooperative;
            while let Some(item) = rem.next().await {
                let batch = item?;
                if validate_remaining_keys {
                    validate_exprs(
                        self.partition_by
                            .iter()
                            .chain(self.order_by.iter().map(|s| &s.expr)),
                        &batch,
                        chunk_rows,
                    )?;
                }
                writer.append_batch(batch, &buffered.memory)?;
                maybe_yield(budget, slice_start).await;
            }
        }
        let run_memory = self.spill_file_memory();
        let file = writer.finish_into(&buffered.memory, &run_memory)?;
        // Drop the writer and spillable `buffered.memory` before opening `SortExec`
        // so `ExternalSorter` does not share its `FairSpillPool` quota with this run.
        drop(writer);
        drop(buffered);
        if let Some(file) = file {
            let sorted_stream = open_external_sort_stream(
                self.spill_manager.clone(),
                file,
                &self.partition_by,
                &self.partition_sort_options,
                &self.order_by,
                chunk_rows,
                Arc::clone(&self.context),
            )?;
            self.active_external = Some(ExternalSortAdapter::new(
                sorted_stream,
                self.partition_by.clone(),
                self.filter.clone(),
                self.target_batch_size,
                self.config.cooperative,
                self.spill_manager.clone(),
                MemoryConsumer::new("HashGroupedOrder sorted lookahead")
                    .register(self.context.memory_pool()),
            ));
        }
        Ok(())
    }
}

/// Validate key expressions one expression and chunk at a time so overflow
/// spilling preserves SQL error timing without pinning all key arrays at once.
fn validate_exprs<'a>(
    exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>,
    batch: &RecordBatch,
    chunk_rows: usize,
) -> Result<()> {
    let num_rows = batch.num_rows();
    if num_rows == 0 {
        return Ok(());
    }
    let step = chunk_rows.max(1);
    for expr in exprs {
        if expr.is::<Column>() || num_rows <= step {
            let _ = expr.evaluate(batch)?.into_array(num_rows)?;
            continue;
        }
        for offset in (0..num_rows).step_by(step) {
            let len = (num_rows - offset).min(step);
            let slice = batch.slice(offset, len);
            let _ = expr.evaluate(&slice)?.into_array(len)?;
        }
    }
    Ok(())
}

pub(crate) async fn maybe_yield(budget: CooperativeBudget, slice_start: &mut Instant) {
    let should_yield = budget.yield_every_quantum
        || budget
            .poll_time_slice
            .is_some_and(|limit| slice_start.elapsed() >= limit);
    if should_yield {
        tokio::task::yield_now().await;
        *slice_start = Instant::now();
    }
}

/// Cooperative async stream implementing [`GroupedBatchStream`].
pub struct HashGroupedOrderStream {
    schema: SchemaRef,
    baseline: BaselineMetrics,
    inner: Pin<Box<dyn Stream<Item = Result<GroupedBatch>> + Send>>,
}

impl HashGroupedOrderStream {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        input: SendableRecordBatchStream,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        partition_sort_options: Vec<SortOptions>,
        order_by: Vec<PhysicalSortExpr>,
        config: HashGroupedOrderConfig,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
        needed_columns: Option<Vec<bool>>,
        metrics: HashGroupedOrderMetrics,
        context: Arc<TaskContext>,
        partition: usize,
    ) -> Self {
        let schema = input.schema();
        let baseline = metrics.baseline.clone();
        let driver = DriverState::new(
            input,
            partition_by,
            partition_sort_options,
            order_by,
            config,
            filter,
            needed_columns,
            metrics,
            context,
            partition,
        );
        let inner = Box::pin(futures::stream::try_unfold(
            driver,
            |mut state| async move {
                match state.next_batch().await? {
                    Some(gb) => Ok(Some((gb, state))),
                    None => Ok(None),
                }
            },
        ));
        Self {
            schema,
            inner,
            baseline,
        }
    }
}

impl Stream for HashGroupedOrderStream {
    type Item = Result<GroupedBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        let _timer = this.baseline.elapsed_compute().timer();
        let poll = this.inner.as_mut().poll_next(cx);
        match &poll {
            Poll::Ready(Some(Ok(grouped))) => {
                this.baseline.record_output(grouped.batch.num_rows())
            }
            Poll::Ready(None | Some(Err(_))) => this.baseline.done(),
            Poll::Pending => {}
        }
        poll
    }
}

impl GroupedBatchStream for HashGroupedOrderStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::{Wake, Waker};

    #[test]
    fn ready_empty_inputs_wake_and_can_be_cancelled_between_quanta() -> Result<()> {
        #[derive(Default)]
        struct WakeFlag(AtomicBool);
        impl Wake for WakeFlag {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int64, false)]));
        let first = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![7]))],
        )?;
        let empty = RecordBatch::new_empty(Arc::clone(&schema));
        let reads = Arc::new(AtomicUsize::default());
        let read_count = Arc::clone(&reads);
        let batches = (0..32).map(move |i| {
            read_count.fetch_add(1, Ordering::Relaxed);
            Ok(if i == 0 { first.clone() } else { empty.clone() })
        });
        let upstream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches),
        ));
        let task = Arc::new(TaskContext::default());
        let pool = Arc::clone(task.memory_pool());
        let mut stream = HashGroupedOrderStream::new(
            upstream,
            vec![Arc::new(Column::new("p", 0))],
            vec![SortOptions::default()],
            Vec::new(),
            HashGroupedOrderConfig {
                cooperative: CooperativeBudget {
                    rows_per_quantum: 4,
                    poll_time_slice: None,
                    yield_every_quantum: true,
                },
                ..Default::default()
            },
            None,
            None,
            HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            task,
            0,
        );
        let flag = Arc::new(WakeFlag::default());
        let waker = Waker::from(Arc::clone(&flag));
        let mut cx = Context::from_waker(&waker);
        for count in [4, 8] {
            assert!(stream.poll_next_unpin(&mut cx).is_pending());
            assert!(flag.0.swap(false, Ordering::Relaxed));
            assert_eq!(reads.load(Ordering::Relaxed), count);
        }
        assert!(pool.reserved() > 0);
        drop(stream);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(Arc::strong_count(&reads), 1);
        Ok(())
    }

    #[tokio::test]
    async fn radix_append_batch_sub_row_headroom_falls_back_to_external_sort()
    -> Result<()> {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion::prelude::SessionConfig;

        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("seq", DataType::Int64, false),
        ]));
        let make_batch =
            |offset: i64, rows: i64, total_rows: i64| -> Result<RecordBatch> {
                Ok(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(
                            (0..rows).map(|i| (offset + i) % 16),
                        )),
                        Arc::new(Int64Array::from_iter_values(
                            (0..rows).map(|i| ((offset + i) * 37) % total_rows),
                        )),
                    ],
                )?)
            };
        let batch0_rows = 2048_i64;
        let partition_by: Vec<Arc<dyn PhysicalExpr>> =
            vec![Arc::new(Column::new("p", 0))];
        let order_by = vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "seq", 1,
        )))];

        // Measure exact `buffered` lease after `take_spill_input` and exact fixed
        // `RadixSpillPartitioner::try_new` cost so the test pool leaves only 8 B (< 12 B
        // needed for 1-row hash+index scratch) after `try_new` succeeds.
        let probe_batch0 = make_batch(0, batch0_rows, batch0_rows)?;
        let probe_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        let mut probe_engine = InMemoryGroupedEngine::try_new(
            Arc::clone(&schema),
            partition_by.clone(),
            vec![SortOptions::default()],
            order_by.clone(),
            GroupEmitOrder::Unordered,
            crate::config::InputOrderHint::Unsorted,
            None,
            None,
            HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            MemoryConsumer::new("probe engine")
                .with_can_spill(true)
                .register(&probe_pool),
        )?;
        assert!(matches!(
            probe_engine.ingest_batch(probe_batch0)?,
            IngestOutcome::Accepted
        ));
        let ingest_peak = probe_pool.reserved();
        let probe_buffered = probe_engine.take_spill_input()?;
        let buffered_bytes = probe_buffered.memory.size();
        let probe_spill = SpillManager::new(
            TaskContext::default().runtime_env(),
            HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
            Arc::clone(&schema),
        );
        let radix_buckets = 256;
        let probe_radix = RadixSpillPartitioner::try_new(
            probe_spill,
            partition_by.clone(),
            crate::config::SpillConfig {
                radix_buckets,
                ..Default::default()
            },
            0,
            &probe_buffered.memory,
        )?;
        let fixed_bytes = probe_pool.reserved() - buffered_bytes;
        drop(probe_radix);
        drop(probe_buffered);
        drop(probe_engine);
        assert_eq!(probe_pool.reserved(), 0);

        let pool_size = buffered_bytes + fixed_bytes + 8;
        assert!(
            ingest_peak <= pool_size,
            "batch0 ingest ({ingest_peak}) must fit before batch1 triggers overflow ({pool_size})"
        );
        // Size `batch1` strictly inside one cooperative quantum (`<= 8192`) yet
        // larger than `pool_size` so `batch1` overflows immediately while
        // `buffered` still holds only `batch0`.
        let batch1_rows = ((pool_size / 16) + 1024).max(4096) as i64;
        let total_rows = batch0_rows + batch1_rows;
        let batch0 = make_batch(0, batch0_rows, total_rows)?;
        let batch1 = make_batch(batch0_rows, batch1_rows, total_rows)?;
        let cooperative = CooperativeBudget {
            rows_per_quantum: (batch1_rows as usize).max(8192),
            ..Default::default()
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()?;
        let session = SessionConfig::new().with_sort_spill_reservation_bytes(8 * 1024);
        let task = Arc::new(
            TaskContext::default()
                .with_session_config(session)
                .with_runtime(runtime),
        );
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = HashGroupedOrderMetrics::new(&metrics_set, 0);
        let upstream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            futures::stream::iter([Ok(batch0), Ok(batch1)]),
        ));
        let mut stream = HashGroupedOrderStream::new(
            upstream,
            partition_by,
            vec![SortOptions::default()],
            order_by,
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::Unordered,
                target_batch_size: Some(128),
                cooperative,
                spill: crate::config::SpillConfig {
                    radix_buckets,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
            None,
            metrics,
            task,
            0,
        );

        let mut actual_rows = Vec::with_capacity(total_rows as usize);
        let mut open_group: Option<(i64, i64)> = None;
        let mut completed_groups = std::collections::HashSet::new();
        while let Some(item) = stream.next().await {
            let gb = item?;
            let ps = gb
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let seqs = gb
                .batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for r in &gb.partition_ranges {
                let pk = ps.value(r.start);
                assert!(
                    !completed_groups.contains(&pk),
                    "completed partition {pk} reappeared in a later range"
                );
                if let Some((open_pk, prev_seq)) = open_group.take() {
                    assert_eq!(pk, open_pk);
                    assert!(prev_seq <= seqs.value(r.start));
                }
                for i in r.start..r.end {
                    assert_eq!(ps.value(i), pk);
                    if i > r.start {
                        assert!(seqs.value(i - 1) <= seqs.value(i));
                    }
                    actual_rows.push((ps.value(i), seqs.value(i)));
                }
                if r.is_complete {
                    assert!(completed_groups.insert(pk));
                } else {
                    open_group = Some((pk, seqs.value(r.end - 1)));
                }
            }
        }
        assert!(open_group.is_none());
        assert_eq!(pool.reserved(), 0);
        let mut expected_rows: Vec<(i64, i64)> = (0..total_rows)
            .map(|i| (i % 16, (i * 37) % total_rows))
            .collect();
        expected_rows.sort_unstable();
        actual_rows.sort_unstable();
        assert_eq!(actual_rows, expected_rows);
        let fallbacks = metrics_set
            .clone_inner()
            .aggregate_by_name()
            .sum_by_name("hash_group_external_sort_fallbacks")
            .unwrap()
            .as_usize();
        assert_eq!(fallbacks, 1);
        Ok(())
    }
}
