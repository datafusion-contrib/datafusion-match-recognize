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

//! External [`SortExec`] fallback and grouped-batch adapter for heavy-hitter
//! spill runs that do not fit in memory.

use std::fmt::{self, Formatter};
use std::sync::Arc;
use std::time::Instant;

use datafusion::arrow::array::{ArrayRef, make_comparator};
use datafusion::arrow::compute::{SortOptions, partition};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::utils::memory::RecordBatchMemoryCounter;
use datafusion::common::{Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::spill::SpillManager;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use futures::StreamExt;

use crate::config::CooperativeBudget;
use crate::engine::{GroupedBatch, PartitionRange, evaluate_exprs};
use crate::filter::PartitionMaskExtractor;
use crate::gather::ScratchReservation;
use crate::stream::{bounded_batches, maybe_yield};

use super::{SequentialSpillWriter, SpillRun, open_spill_file_stream};

/// Single-partition sort input backed by a completed spill run.
struct SpillFileExec {
    spill_manager: SpillManager,
    file: Arc<SpillRun>,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for SpillFileExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillFileExec").finish_non_exhaustive()
    }
}

impl SpillFileExec {
    fn new(spill_manager: SpillManager, file: Arc<SpillRun>) -> Self {
        let eq_properties =
            EquivalenceProperties::new(Arc::clone(spill_manager.schema()));
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            spill_manager,
            file,
            properties,
        }
    }
}

impl DisplayAs for SpillFileExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        f.write_str("SpillFileExec")
    }
}

impl ExecutionPlan for SpillFileExec {
    fn name(&self) -> &'static str {
        "SpillFileExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("SpillFileExec expects 0 children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("SpillFileExec only has partition 0, got {partition}");
        }
        Ok(open_spill_file_stream(
            self.spill_manager.clone(),
            Arc::clone(&self.file),
        ))
    }
}

/// Execute DataFusion's native external [`SortExec`] over a disk-backed spill file
/// sorted by `[partition_by..., order_by...]`.
pub(crate) fn open_external_sort_stream(
    spill_manager: SpillManager,
    file: Arc<SpillRun>,
    partition_by: &[Arc<dyn PhysicalExpr>],
    partition_sort_options: &[SortOptions],
    order_by: &[PhysicalSortExpr],
    chunk_rows: usize,
    context: Arc<TaskContext>,
) -> Result<SendableRecordBatchStream> {
    let partition_keys = partition_by
        .iter()
        .zip(partition_sort_options)
        .map(|(expr, &options)| PhysicalSortExpr::new(Arc::clone(expr), options));
    let ordering = LexOrdering::new(partition_keys.chain(order_by.iter().cloned()))
        .ok_or_else(|| {
            datafusion::common::DataFusionError::Internal(
                "external sort fallback requires a non-empty ordering".to_string(),
            )
        })?;
    let source: Arc<dyn ExecutionPlan> =
        Arc::new(SpillFileExec::new(spill_manager, file));
    let sort_exec = SortExec::new(ordering, source);
    // Native sort must materialize bounded output itself. Zero-copy slicing
    // after the sort would pin the entire source batch for a one-row lookahead.
    let context = if chunk_rows < context.session_config().batch_size() {
        Arc::new(TaskContext::new(
            context.task_id(),
            context.session_id(),
            context.session_config().clone().with_batch_size(chunk_rows),
            context.scalar_functions().clone(),
            context.higher_order_functions().clone(),
            context.aggregate_functions().clone(),
            context.window_functions().clone(),
            context.runtime_env(),
        ))
    } else {
        context
    };
    sort_exec.execute(0, context)
}

/// Converts a stream already sorted by `[partition_by..., order_by...]` (from
/// external [`SortExec`] fallback) into [`GroupedBatch`] slices with exact
/// [`PartitionRange`] boundaries and optional whole-partition pruning.
pub(crate) struct ExternalSortAdapter {
    stream: SendableRecordBatchStream,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
    current: Option<SortedChunk>,
    following: Option<SortedChunk>,
    exhausted: bool,
    replay: Option<(SendableRecordBatchStream, usize)>,
    spill: SpillManager,
    budget: CooperativeBudget,
    // Covers both chunks (which can share one native sorted Arrow allocation).
    memory: MemoryReservation,
}

struct SortedChunk {
    batch: RecordBatch,
    keys: Vec<ArrayRef>,
    ranges: Vec<PartitionRange>,
    position: usize,
}

impl ExternalSortAdapter {
    pub(crate) fn new(
        stream: SendableRecordBatchStream,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
        target_batch_size: usize,
        budget: CooperativeBudget,
        spill: SpillManager,
        memory: MemoryReservation,
    ) -> Self {
        Self {
            stream: bounded_batches(
                stream,
                target_batch_size.min(budget.rows_per_quantum),
            ),
            partition_by,
            filter,
            current: None,
            following: None,
            exhausted: false,
            replay: None,
            spill,
            budget,
            memory,
        }
    }

    fn charge_chunks(&self) -> Result<()> {
        let mut counter = RecordBatchMemoryCounter::new();
        let mut bytes = 0;
        for chunk in self.current.iter().chain(&self.following) {
            bytes += counter.count_batch_with_array_overhead(&chunk.batch);
            for key in &chunk.keys {
                bytes += counter.count_array(key.as_ref());
            }
            bytes += chunk.keys.capacity() * size_of::<ArrayRef>()
                + chunk.ranges.capacity() * size_of::<PartitionRange>();
        }
        self.memory.try_resize(bytes)
    }

    async fn read_chunk(&mut self) -> Result<Option<SortedChunk>> {
        while !self.exhausted {
            let Some(item) = self.stream.next().await else {
                self.exhausted = true;
                break;
            };
            let batch = item?;
            if batch.num_rows() == 0 {
                continue;
            }
            let mut scratch = ScratchReservation::new(&self.memory);
            let keys = evaluate_exprs(&self.partition_by, &batch, &mut scratch)?;
            let partitions = partition(&keys)?;
            let range_bytes = partitions
                .len()
                .checked_mul(
                    size_of::<std::ops::Range<usize>>() + size_of::<PartitionRange>(),
                )
                .ok_or_else(|| {
                    datafusion::common::DataFusionError::ResourcesExhausted(
                        "HashGroupedOrder spill partition ranges exceed addressable memory"
                            .into(),
                    )
                })?;
            scratch.try_grow(range_bytes)?;
            let ranges = partitions
                .ranges()
                .into_iter()
                .map(|r| PartitionRange {
                    start: r.start,
                    end: r.end,
                    is_complete: true,
                })
                .collect();
            return Ok(Some(SortedChunk {
                batch,
                keys,
                ranges,
                position: 0,
            }));
        }
        Ok(None)
    }

    /// One nonempty lookahead establishes the final range's completeness.
    async fn advance_chunk(&mut self) -> Result<bool> {
        drop(self.current.take());
        self.charge_chunks()?;
        self.current = match self.following.take() {
            Some(chunk) => Some(chunk),
            None => self.read_chunk().await?,
        };
        if self.current.is_none() {
            return Ok(false);
        }
        self.charge_chunks()?;
        self.following = self.read_chunk().await?;
        self.charge_chunks()?;
        let current = self.current.as_mut().unwrap();
        if let Some(next) = &self.following {
            let row = current.batch.num_rows() - 1;
            let mut same = true;
            for (a, b) in current.keys.iter().zip(&next.keys) {
                if !make_comparator(
                    a.slice(row, 1).as_ref(),
                    b.slice(0, 1).as_ref(),
                    SortOptions::default(),
                )?(0, 0)
                .is_eq()
                {
                    same = false;
                    break;
                }
            }
            current.ranges.last_mut().unwrap().is_complete = !same;
        }
        Ok(true)
    }

    async fn next_piece(&mut self) -> Result<Option<(RecordBatch, bool)>> {
        if self
            .current
            .as_ref()
            .is_none_or(|c| c.position == c.ranges.len())
            && !self.advance_chunk().await?
        {
            return Ok(None);
        }
        let chunk = self.current.as_mut().unwrap();
        let range = chunk.ranges[chunk.position];
        chunk.position += 1;
        Ok(Some((
            chunk.batch.slice(range.start, range.end - range.start),
            range.is_complete,
        )))
    }

    pub(crate) async fn next_grouped_batch(&mut self) -> Result<Option<GroupedBatch>> {
        let Some(filter) = self.filter.clone() else {
            if !self.advance_chunk().await? {
                return Ok(None);
            }
            let chunk = self.current.take().unwrap();
            self.charge_chunks()?;
            return Ok(Some(GroupedBatch {
                batch: chunk.batch,
                partition_ranges: chunk.ranges,
            }));
        };
        let mut clock = Instant::now();
        let mut work = 0;
        loop {
            if let Some((reader, remaining)) = &mut self.replay {
                let batch = reader.next().await.transpose()?.ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "HashGroupedOrder truncated filtered group replay"
                    )
                })?;
                *remaining =
                    remaining.checked_sub(batch.num_rows()).ok_or_else(|| {
                        datafusion::common::internal_datafusion_err!(
                            "HashGroupedOrder oversized filtered group replay"
                        )
                    })?;
                let complete = *remaining == 0;
                if complete {
                    self.replay = None;
                }
                return Ok(Some(one_partition(batch, complete)));
            }

            let Some((mut batch, mut complete)) = self.next_piece().await? else {
                return Ok(None);
            };
            let mut mask = [0];
            let mut total = 0usize;
            let file_memory = self.memory.new_empty();
            let mut file: Option<SequentialSpillWriter> = None;
            let max_rows = filter.max_partition_rows();
            let mut oversized = false;
            loop {
                let rows = batch.num_rows();
                work += rows;
                total = total.checked_add(rows).ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "HashGroupedOrder filtered group size exceeds usize"
                    )
                })?;
                if !oversized && max_rows.is_some_and(|max| total > max) {
                    oversized = true;
                    // Drop any staged spill file immediately; this group can never survive.
                    file = None;
                    file_memory.free();
                }
                if !oversized {
                    let required_mask = filter.required_mask();
                    if required_mask != 0 {
                        let mut scratch = ScratchReservation::new(&self.memory);
                        scratch.try_grow(rows * size_of::<usize>())?;
                        filter.accumulate_batch(&batch, &vec![0; rows], &mut mask)?;
                        drop(scratch);
                    }
                    let keep = (required_mask == 0
                        || mask[0] & required_mask == required_mask)
                        && total >= filter.min_partition_rows();
                    if complete && !keep {
                        break;
                    }
                    if complete && file.is_none() {
                        return Ok(Some(one_partition(batch, true)));
                    }
                    // The same writer lifecycle as radix/sequential spilling
                    // releases IPC dictionaries before charge_chunks can forget
                    // this fragment, including across cooperative yields.
                    let writer = file.get_or_insert_with(|| {
                        SequentialSpillWriter::new(
                            self.spill.clone(),
                            self.budget.rows_per_quantum,
                        )
                    });
                    writer.flush_with(Some(batch.clone()), &file_memory)?;
                }
                drop(batch);
                if complete {
                    if oversized {
                        break;
                    }
                    let path = file
                        .take()
                        .expect("non-oversized multi-piece group has staged spill file")
                        .finish(&file_memory)?
                        .ok_or_else(|| {
                            datafusion::common::internal_datafusion_err!(
                                "HashGroupedOrder empty filtered spill"
                            )
                        })?;
                    self.replay =
                        Some((open_spill_file_stream(self.spill.clone(), path), total));
                    break;
                }
                if work >= self.budget.rows_per_quantum {
                    maybe_yield(self.budget, &mut clock).await;
                    work = 0;
                }
                (batch, complete) = self.next_piece().await?.ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "HashGroupedOrder unterminated filtered group"
                    )
                })?;
            }
            if work >= self.budget.rows_per_quantum {
                maybe_yield(self.budget, &mut clock).await;
                work = 0;
            }
        }
    }
}

fn one_partition(batch: RecordBatch, is_complete: bool) -> GroupedBatch {
    GroupedBatch {
        partition_ranges: vec![PartitionRange {
            start: 0,
            end: batch.num_rows(),
            is_complete,
        }],
        batch,
    }
}
