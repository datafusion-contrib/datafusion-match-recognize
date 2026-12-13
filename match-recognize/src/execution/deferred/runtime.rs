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

//! Prepare admitted inputs and replay candidate histories at original update boundaries.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, make_array};
use datafusion::arrow::compute::FilterBuilder;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::cast::as_boolean_array;
use datafusion::common::utils::memory::RecordBatchMemoryCounter;
use datafusion::common::utils::proxy::VecAllocExt;
use datafusion::common::{DataFusionError, Result, ScalarValue, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::logical_expr::Accumulator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr_common::utils::evaluate_expressions_to_arrays;

use crate::core::SymbolId;
use crate::execution::common::coordinates::absolute_row_to_usize;
use crate::execution::common::memory::{reserved_vec, try_reserve_accounted};
use crate::execution::common::progress::{COARSE_WORK_BATCH_SIZE, CoarseWorkCounter};
use crate::execution::matching::path::{PathNode, PathNodeIndex};
use crate::execution::storage::collection::BatchCollection;
use crate::execution::storage::{
    canonical_interleave_type, contains_run_end_encoded, retype_gather_data,
};

use super::compiler::{
    BoundHistoryProgram, DeferredAggregateOperation, DeferredSymbolPredicateProgram,
};
use super::history::{HistoryPreparation, PreparedHistoryBatch};

/// Final path-local input for one Deferred aggregate operation.
#[derive(Debug)]
enum DeferredOperationDelta {
    /// The operation receives no update for this path segment.
    Skipped,
    /// Arguments ready to pass directly to the DataFusion accumulator.
    Values(Vec<ArrayRef>),
}

/// One path-local update delta applied at this node.
#[derive(Debug)]
struct PathDelta {
    /// Final updates aligned with the evaluator's aggregate operations.
    operations: Vec<DeferredOperationDelta>,
    /// Input rows represented by this delta, including rows skipped by every operation.
    row_count: usize,
    /// Capacity of the retained argument vectors and their unique Arrow buffers.
    _local_memory: MemoryReservation,
}

/// Scalars at the proposed row, retained through this check’s result evaluation.
#[derive(Debug)]
struct PredicateExtraState {
    values: Vec<ScalarValue>,
    _memory: MemoryReservation,
}

const WORK_CHECKPOINT_UNITS: usize = 256;

struct HistoryAccumulator {
    accumulator: Box<dyn Accumulator>,
    memory: MemoryReservation,
}

impl HistoryAccumulator {
    fn try_new(
        planned: &DeferredAggregateOperation,
        memory: MemoryReservation,
    ) -> Result<Self> {
        let accumulator = planned.lowered.aggregate.create_accumulator()?;
        memory.try_resize(accumulator.size())?;
        Ok(Self {
            accumulator,
            memory,
        })
    }
}

fn check_type(array: &ArrayRef, expected: &DataType, index: usize) -> Result<()> {
    let actual = array.data_type();
    if actual != expected {
        return Err(ArrowError::InvalidArgumentError(format!(
            "column types must match schema types, expected {expected} but found {actual} at column index {index}"
        )).into());
    }
    Ok(())
}

struct FilteredBatch {
    batch: RecordBatch,
    _memory: MemoryReservation,
}

fn filter_referenced_batch(
    batch: &RecordBatch,
    mask: &BooleanArray,
    exprs: &[Arc<dyn PhysicalExpr>],
    memory: &MemoryReservation,
) -> Result<FilteredBatch> {
    let mut referenced = vec![false; batch.num_columns()];
    let mut referenced_count = 0usize;
    let mut single_referenced = None;
    for expr in exprs {
        for column in collect_columns(expr) {
            if let Some(slot) = referenced.get_mut(column.index())
                && !*slot
            {
                *slot = true;
                referenced_count += 1;
                single_referenced = Some(column.index());
            }
        }
    }
    let mut builder = FilterBuilder::new(mask);
    if referenced_count > 1
        || single_referenced.is_some_and(|index| {
            FilterBuilder::is_optimize_beneficial(
                batch.schema_ref().field(index).data_type(),
            )
        })
    {
        builder = builder.optimize();
    }
    let predicate = builder.build();
    let selected = predicate.count();
    let batch_memory = memory.new_empty();
    let mut columns =
        reserved_vec(batch.num_columns(), &batch_memory, "deferred history")?;
    let mut counter = RecordBatchMemoryCounter::new();
    counter.count_batch(batch);
    for (index, column) in batch.columns().iter().enumerate() {
        let array = if referenced[index] {
            let filtered = if contains_run_end_encoded(column.data_type()) {
                // Arrow FILTER rebuilds REE fields canonically, including
                // children of structs. Normalize before it validates child
                // types, then restore the exact input fields and metadata.
                let canonical = canonical_interleave_type(column.data_type())?;
                let input =
                    make_array(retype_gather_data(column.to_data(), &canonical, false)?);
                let filtered = predicate.filter(input.as_ref())?;
                make_array(retype_gather_data(
                    filtered.to_data(),
                    column.data_type(),
                    true,
                )?)
            } else {
                predicate.filter(column.as_ref())?
            };
            let before = counter.memory_usage();
            counter.count_array(filtered.as_ref());
            batch_memory.try_grow(counter.memory_usage() - before)?;
            filtered
        } else {
            column.slice(0, selected)
        };
        columns.push(array);
    }
    let batch = RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(selected)),
    )?;
    Ok(FilteredBatch {
        batch,
        _memory: batch_memory,
    })
}

struct PreparedInputs {
    delta: PathDelta,
    extras: Option<PredicateExtraState>,
    /// True on the proposal chunk when every operation is immutable,
    /// grouping-invariant, and filtered out on the proposed row, leaving
    /// accumulators at the parent's exact state.
    reuses_excluded_parent: bool,
}

impl BoundHistoryProgram {
    fn prepare_inputs(
        &self,
        predicate: &DeferredSymbolPredicateProgram,
        reservation: &MemoryReservation,
        history: PreparedHistoryBatch,
        completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<PreparedInputs> {
        let memory = reservation.new_empty();
        let PreparedHistoryBatch {
            memory: _input_memory,
            predicate_row,
            batch,
        } = history;
        let mut operations = reserved_vec(
            predicate.operation_indices.len(),
            &memory,
            "deferred history",
        )?;
        // Retained arguments keep counted buffers alive across all operations.
        let mut counter = RecordBatchMemoryCounter::new();
        let mut reuses_excluded_parent = predicate_row.is_some()
            && !predicate.save_history_inputs
            && !predicate.operation_indices.is_empty();

        // Apply each operation's SQL FILTER mask before evaluating its
        // inputs so filtered-out rows never trigger argument or ordering
        // errors or volatile calls, and reject non-Boolean masks directly.
        for &index in &predicate.operation_indices {
            let operation = &self.operations[index];
            reuses_excluded_parent &= operation.grouping_invariant;
            let planned = &operation.planned;
            let entry = if let Some(filter_expr) = &planned.lowered.filter {
                let filter = filter_expr
                    .evaluate(&batch)?
                    .into_array_of_size(batch.num_rows())?;
                check_type(&filter, &operation.types[planned.input_exprs.len()], 0)?;
                let Some(mask) = filter.as_any().downcast_ref::<BooleanArray>() else {
                    return Err(DataFusionError::Execution(format!(
                        "History aggregate expected Boolean filter mask, found {}",
                        filter.data_type()
                    )));
                };
                if planned.input_exprs.is_empty() {
                    DeferredOperationDelta::Skipped
                } else {
                    if let Some(row) = predicate_row
                        && mask.is_valid(row)
                        && mask.value(row)
                    {
                        reuses_excluded_parent = false;
                    }
                    match mask.true_count() {
                        0 => DeferredOperationDelta::Skipped,
                        selected if selected == batch.num_rows() => {
                            let arguments = evaluate_expressions_to_arrays(
                                &planned.input_exprs,
                                &batch,
                            )?;
                            DeferredOperationDelta::Values(arguments)
                        }
                        _ => {
                            let filtered = filter_referenced_batch(
                                &batch,
                                mask,
                                &planned.input_exprs,
                                &memory,
                            )?;
                            let arguments = evaluate_expressions_to_arrays(
                                &planned.input_exprs,
                                &filtered.batch,
                            )?;
                            DeferredOperationDelta::Values(arguments)
                        }
                    }
                }
            } else {
                reuses_excluded_parent = false;
                let arguments =
                    evaluate_expressions_to_arrays(&planned.input_exprs, &batch)?;
                DeferredOperationDelta::Values(arguments)
            };
            if let DeferredOperationDelta::Values(arguments) = &entry {
                memory.try_grow(arguments.allocated_size())?;
                let before = counter.memory_usage();
                for (i, (array, ty)) in arguments.iter().zip(&operation.types).enumerate()
                {
                    check_type(array, ty, i)?;
                    counter.count_array(array.as_ref());
                }
                memory.try_grow(counter.memory_usage() - before)?;
            }
            operations.push(entry);
            // Give the governor a cancellation/deadline checkpoint even when an
            // opaque expression receives only one row.
            completed(batch.num_rows().max(WORK_CHECKPOINT_UNITS))?;
        }

        let delta = PathDelta {
            operations,
            row_count: batch.num_rows(),
            _local_memory: memory,
        };
        let extras = if let Some(row) = predicate_row
            && !predicate.extra_ordinals.is_empty()
        {
            let memory = reservation.new_empty();
            let mut values = reserved_vec(
                predicate.extra_ordinals.len(),
                &memory,
                "deferred history",
            )?;
            let mut counter = CoarseWorkCounter::new();
            let result: Result<()> = (|| {
                for &column in &predicate.extra_ordinals {
                    let array = batch.column(column);
                    let value = ScalarValue::try_from_array(array, row)?;
                    memory.try_grow(value.size() - size_of::<ScalarValue>())?;
                    values.push(value);
                    counter.complete_one(&mut *completed)?;
                }
                Ok(())
            })();
            counter.finish_result(result, completed)?;
            Some(PredicateExtraState {
                values,
                _memory: memory,
            })
        } else {
            None
        };
        Ok(PreparedInputs {
            delta,
            extras,
            reuses_excluded_parent,
        })
    }
}

/// Each accepted prefix owns its already filtered and evaluated UDAF arguments.
/// Accumulators are opaque. At a fork, replay these values in original row
/// order; ordinary extensions use the accumulator state already in place.
struct Prefix {
    node: PathNodeIndex,
    parent: Option<usize>,
    deltas: Vec<PathDelta>,
}

/// Per-symbol live accumulators, update boundaries, and volatile prefixes so
/// alternating deferred symbols keep their own reusable ancestor state.
#[derive(Default)]
struct SymbolHistory {
    operations: Vec<HistoryAccumulator>,
    prefixes: Vec<Prefix>,
    boundaries: Vec<PathNodeIndex>,
    current: Option<PathNodeIndex>,
}

impl SymbolHistory {
    fn clear_live(&mut self) {
        self.current = None;
        self.operations.clear();
    }
}

struct Pending {
    node: PathNodeIndex,
    symbol: SymbolId,
    match_number: u64,
    reused_parent: Option<PathNodeIndex>,
    parent: Option<usize>,
    path: Vec<PathNodeIndex>,
    raw_replay_to: Option<PathNodeIndex>,
    preceding: Range<usize>,
    tail: Range<usize>,
    saved: Vec<PathDelta>,
    phase: Phase,
    extras: Option<PredicateExtraState>,
    ancestors: Vec<usize>,
    memory: MemoryReservation,
}

// The gathered rows and prepared physical inputs survive cooperative pauses.
#[allow(clippy::large_enum_variant)]
enum Phase {
    Start,
    Trace(Option<PathNodeIndex>),
    NextChunk,
    Gather(HistoryPreparation),
    Prepare(PreparedHistoryBatch),
    Ancestors(Option<usize>),
    Reset,
    Replay { prefix: usize, chunk: usize },
    Result,
}

/// Private to one scan and its path arena. One pending verdict owns every
/// intermediate mutation; the caller cannot publish a provisional candidate.
pub(crate) struct CandidateHistory {
    program: Arc<BoundHistoryProgram>,
    symbols: Vec<SymbolHistory>,
    /// Exclusive conservative upper bound on any arena node retained in `symbols`
    /// (`current`, `prefixes`, or `boundaries`), used to skip full-symbol scans
    /// on fresh append-ordered nodes and rejected-proposal discards.
    retained_end: usize,
    match_number: Option<u64>,
    #[cfg(test)]
    gathered_rows: u64,
    #[cfg(test)]
    replayed_rows: u64,
    #[cfg(test)]
    trace_visits: u64,
    #[cfg(test)]
    pub(crate) truncate_scans: u64,
    #[cfg(test)]
    pub(crate) boundary_searches: u64,
    pending: Option<Pending>,
    memory: MemoryReservation,
}

impl fmt::Debug for CandidateHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let prefixes: usize = self.symbols.iter().map(|state| state.prefixes.len()).sum();
        f.debug_struct("CandidateHistory")
            .field("prefixes", &prefixes)
            .field("pending", &self.pending.is_some())
            .finish()
    }
}

impl CandidateHistory {
    pub(super) fn new(
        program: Arc<BoundHistoryProgram>,
        memory: &MemoryReservation,
    ) -> Result<Self> {
        let memory = memory.new_empty();
        memory.try_grow(size_of::<CandidateHistory>())?;
        let mut symbols =
            reserved_vec(program.predicates.len(), &memory, "deferred history")?;
        symbols.resize_with(program.predicates.len(), SymbolHistory::default);
        Ok(Self {
            program,
            symbols,
            retained_end: 0,
            match_number: None,
            #[cfg(test)]
            gathered_rows: 0,
            #[cfg(test)]
            replayed_rows: 0,
            #[cfg(test)]
            trace_visits: 0,
            #[cfg(test)]
            truncate_scans: 0,
            #[cfg(test)]
            boundary_searches: 0,
            pending: None,
            memory,
        })
    }

    #[cfg(test)]
    pub(crate) fn gathered_rows(&self) -> u64 {
        self.gathered_rows
    }
    #[cfg(test)]
    pub(crate) fn replayed_rows(&self) -> u64 {
        self.replayed_rows
    }
    #[cfg(test)]
    pub(crate) fn trace_visits(&self) -> u64 {
        self.trace_visits
    }

    #[cfg(test)]
    pub(crate) fn boundary_storage(&self) -> (usize, usize) {
        self.symbols.iter().fold((0, 0), |(len, bytes), state| {
            (
                len + state.boundaries.len(),
                bytes + state.boundaries.allocated_size(),
            )
        })
    }

    fn apply(
        state: &mut HistoryAccumulator,
        values: &DeferredOperationDelta,
    ) -> Result<()> {
        if let DeferredOperationDelta::Values(arguments) = values {
            state.accumulator.update_batch(arguments)?;
        }
        state.memory.try_resize(state.accumulator.size())
    }

    pub(crate) fn begin(
        &mut self,
        node: PathNodeIndex,
        symbol: SymbolId,
        match_number: u64,
    ) -> Result<()> {
        if self.pending.is_some() {
            return internal_err!("a candidate history check is already active");
        }
        // The arena appends nodes in index order. A truncate/reuse can never
        // inherit the discarded node's volatile values, even at the same row.
        let cutoff = if self.match_number != Some(match_number) {
            self.match_number = Some(match_number);
            0
        } else {
            node as usize
        };
        self.truncate(cutoff);
        self.pending = Some(Pending {
            node,
            symbol,
            match_number,
            reused_parent: None,
            parent: None,
            path: Vec::new(),
            raw_replay_to: None,
            preceding: 0..0,
            tail: 0..0,
            saved: Vec::new(),
            phase: Phase::Start,
            extras: None,
            ancestors: Vec::new(),
            memory: self.memory.new_empty(),
        });
        Ok(())
    }

    pub(crate) fn discard(&mut self, node: PathNodeIndex) {
        self.truncate(node as usize);
    }

    /// Forget every provisional arena index at or after the rollback point.
    /// A fresh arena must receive a fresh CandidateHistory.
    pub(crate) fn truncate(&mut self, first_removed: usize) {
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.node as usize >= first_removed)
            && let Some(pending) = self.pending.take()
            && let Some(state) = self.symbols.get_mut(pending.symbol.index())
        {
            state.clear_live();
        }
        if first_removed >= self.retained_end {
            return;
        }
        #[cfg(test)]
        {
            self.truncate_scans += 1;
        }
        let mut released = 0usize;
        for state in &mut self.symbols {
            state.boundaries.truncate(
                state
                    .boundaries
                    .partition_point(|&node| (node as usize) < first_removed),
            );
            let retained = state
                .prefixes
                .partition_point(|prefix| (prefix.node as usize) < first_removed);
            released += state.prefixes[retained..]
                .iter()
                .map(|prefix| prefix.deltas.allocated_size())
                .sum::<usize>();
            state.prefixes.truncate(retained);
            if state
                .current
                .is_some_and(|node| node as usize >= first_removed)
            {
                state.clear_live();
            }
        }
        self.memory.shrink(released);
        self.retained_end = first_removed;
    }

    pub(crate) fn advance(
        &mut self,
        collection: &BatchCollection,
        arena: &[PathNode],
        head: usize,
        partition_start: usize,
        partition_end: usize,
        completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Option<bool>> {
        let Some(mut check) = self.pending.take() else {
            return internal_err!("no candidate history check to advance");
        };
        let program = Arc::clone(&self.program);
        let predicate = program
            .predicates
            .get(check.symbol.index())
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                datafusion::common::internal_datafusion_err!(
                    "candidate predicate slot {} is outside its program",
                    check.symbol
                )
            })?;
        let lookahead = predicate.max_lookahead_rows;
        let lookbehind = predicate.max_lookbehind_rows;
        let halo_free = lookahead.is_zero() && lookbehind.is_zero();
        let state = &mut self.symbols[check.symbol.index()];
        completed(1)?;
        check.phase = match check.phase {
            Phase::Start => {
                if predicate.save_history_inputs && halo_free {
                    try_reserve_accounted(
                        &mut state.prefixes,
                        &self.memory,
                        1,
                        "candidate history prefixes",
                    )?;
                }
                let node = arena.get(check.node as usize).ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(
                        "candidate node outside its arena"
                    )
                })?;
                let after = absolute_row_to_usize(node.step.row, "candidate lookahead")?
                    .checked_add(1)
                    .ok_or_else(|| {
                        datafusion::common::internal_datafusion_err!(
                            "candidate row overflow"
                        )
                    })?;
                check.tail = after.max(head)
                    ..after
                        .saturating_add(lookahead.as_usize())
                        .min(partition_end);
                Phase::Trace(Some(check.node))
            }
            Phase::Trace(mut next) => {
                // Stop at the live prefix or an accepted saved prefix. An
                // intervening Static/Incremental row need not have requested a
                // check of its own. Read its chosen label from the same arena.
                let mut phase = None;
                for _ in 0..COARSE_WORK_BATCH_SIZE {
                    let Some(index) = next else {
                        if !lookbehind.is_zero()
                            && let Some(&start_node) = check.path.last()
                        {
                            let match_start = absolute_row_to_usize(
                                arena[start_node as usize].step.row,
                                "candidate lookbehind",
                            )?;
                            let floor = partition_start.max(head);
                            let end = match_start.min(partition_end);
                            let start = match_start
                                .saturating_sub(lookbehind.as_usize())
                                .max(floor)
                                .min(end);
                            check.preceding = start..end;
                        }
                        phase = Some(Phase::Reset);
                        break;
                    };
                    #[cfg(test)]
                    {
                        self.trace_visits += 1;
                    }
                    if index != check.node && halo_free {
                        let current = state.current == Some(index);
                        if predicate.save_history_inputs {
                            let saved = state.prefixes.last().and_then(|last| {
                                if last.node == index {
                                    Some(state.prefixes.len() - 1)
                                } else if index < last.node {
                                    state
                                        .prefixes
                                        .binary_search_by_key(&index, |p| p.node)
                                        .ok()
                                } else {
                                    None
                                }
                            });
                            if current || saved.is_some() {
                                check.parent = saved;
                                phase = Some(if current {
                                    Phase::NextChunk
                                } else {
                                    Phase::Ancestors(saved)
                                });
                                break;
                            }
                        } else if current {
                            phase = Some(Phase::NextChunk);
                            break;
                        } else if check.raw_replay_to.is_none()
                            && state.boundaries.last().is_some_and(|&last| index <= last)
                        {
                            #[cfg(test)]
                            {
                                self.boundary_searches += 1;
                            }
                            if state.boundaries.binary_search(&index).is_ok() {
                                check.raw_replay_to = Some(index);
                            }
                        }
                    }
                    let node = arena.get(index as usize).ok_or_else(|| {
                        datafusion::common::internal_datafusion_err!(
                            "candidate ancestor outside its arena"
                        )
                    })?;
                    if let Some(parent) = node.prev
                        && (parent >= index
                            || arena[parent as usize].depth.checked_add(1)
                                != Some(node.depth))
                    {
                        return internal_err!("invalid candidate ancestry at {index}");
                    }
                    try_reserve_accounted(
                        &mut check.path,
                        &check.memory,
                        1,
                        "candidate history path",
                    )?;
                    check.path.push(index);
                    completed(1)?;
                    next = if predicate.operation_indices.is_empty() {
                        None
                    } else {
                        node.prev
                    };
                }
                phase.unwrap_or(Phase::Trace(next))
            }
            Phase::Ancestors(mut next) => {
                for _ in 0..COARSE_WORK_BATCH_SIZE {
                    let Some(index) = next else { break };
                    try_reserve_accounted(
                        &mut check.ancestors,
                        &check.memory,
                        1,
                        "history replay prefix",
                    )?;
                    check.ancestors.push(index);
                    completed(1)?;
                    next = state.prefixes[index].parent;
                }
                if next.is_some() {
                    Phase::Ancestors(next)
                } else {
                    Phase::Reset
                }
            }
            Phase::Reset => {
                state.current = None;
                while state.operations.pop().is_some() {
                    completed(1)?;
                }
                try_reserve_accounted(
                    &mut state.operations,
                    &self.memory,
                    predicate.operation_indices.len(),
                    "deferred accumulators",
                )?;
                for &operation in &predicate.operation_indices {
                    state.operations.push(HistoryAccumulator::try_new(
                        &self.program.operations[operation].planned,
                        self.memory.new_empty(),
                    )?);
                    completed(1)?;
                }
                match check.ancestors.pop() {
                    Some(prefix) => Phase::Replay { prefix, chunk: 0 },
                    None => Phase::NextChunk,
                }
            }
            Phase::Replay { prefix, chunk } => {
                // Saved prefixes always contain nonempty, bounded delta chunks.
                let deltas = &state.prefixes[prefix].deltas;
                let delta = &deltas[chunk];
                #[cfg(test)]
                {
                    self.replayed_rows += delta.row_count as u64;
                }
                for (operation, value) in delta.operations.iter().enumerate() {
                    Self::apply(&mut state.operations[operation], value)?;
                    completed(delta.row_count.max(1))?;
                }
                if chunk + 1 < deltas.len() {
                    Phase::Replay {
                        prefix,
                        chunk: chunk + 1,
                    }
                } else {
                    check.ancestors.pop().map_or(Phase::NextChunk, |prefix| {
                        Phase::Replay { prefix, chunk: 0 }
                    })
                }
            }
            Phase::NextChunk => {
                state.current = None;
                if check.preceding.is_empty()
                    && check.path.is_empty()
                    && check.tail.is_empty()
                {
                    Phase::Result
                } else {
                    let (preceding, start, following) = if !check.preceding.is_empty() {
                        let end = check
                            .preceding
                            .start
                            .saturating_add(COARSE_WORK_BATCH_SIZE)
                            .min(check.preceding.end);
                        let range = check.preceding.start..end;
                        check.preceding.start = end;
                        (range, check.path.len(), 0..0)
                    } else if !check.path.is_empty() {
                        let mut start =
                            check.path.len().saturating_sub(COARSE_WORK_BATCH_SIZE);
                        // Recreate the same update_batch boundaries on a branch switch.
                        // A floating SUM or opaque UDAF can distinguish different
                        // groupings of identical inputs. Four bytes per checked node
                        // suffice for deterministic inputs; volatile inputs own deltas.
                        if let Some(replay_to) = check.raw_replay_to
                            && halo_free
                        {
                            for index in (start..check.path.len()).rev() {
                                let node = check.path[index];
                                if node > replay_to {
                                    break;
                                }
                                #[cfg(test)]
                                {
                                    self.boundary_searches += 1;
                                }
                                if state.boundaries.binary_search(&node).is_ok() {
                                    start = index;
                                    break;
                                }
                            }
                        }
                        (0..0, start, 0..0)
                    } else {
                        let end = check
                            .tail
                            .start
                            .saturating_add(COARSE_WORK_BATCH_SIZE)
                            .min(check.tail.end);
                        let range = check.tail.start..end;
                        check.tail.start = end;
                        (0..0, check.path.len(), range)
                    };
                    let nodes = &check.path[start..];
                    let gather = HistoryPreparation::candidate_chunk(
                        &self.program.history,
                        collection,
                        &self.program.encoder,
                        arena,
                        preceding,
                        nodes,
                        following,
                        check.node,
                        check.match_number,
                        head,
                        partition_start,
                        partition_end,
                        &self.memory,
                        completed,
                    )?;
                    #[cfg(test)]
                    if let Some(previous) = check.raw_replay_to {
                        self.replayed_rows +=
                            nodes.iter().filter(|&&node| node <= previous).count() as u64;
                    }
                    check.path.truncate(start);
                    Phase::Gather(gather)
                }
            }
            Phase::Gather(mut gather) => {
                if let Some(history) =
                    gather.advance(&self.program.history, collection, completed)?
                {
                    let rows = history.batch.num_rows();
                    #[cfg(test)]
                    {
                        self.gathered_rows += rows as u64;
                    }
                    if rows == 0 {
                        Phase::NextChunk
                    } else {
                        Phase::Prepare(history)
                    }
                } else {
                    Phase::Gather(gather)
                }
            }
            Phase::Prepare(history) => {
                let prepared = self.program.prepare_inputs(
                    predicate,
                    &self.memory,
                    history,
                    completed,
                )?;
                if let Some(extras) = prepared.extras {
                    check.extras = Some(extras);
                }
                if prepared.reuses_excluded_parent && halo_free {
                    check.reused_parent = arena[check.node as usize].prev;
                }
                let delta = prepared.delta;
                for (operation, value) in delta.operations.iter().enumerate() {
                    Self::apply(&mut state.operations[operation], value)?;
                    completed(delta.row_count.max(1))?;
                }
                if predicate.save_history_inputs && halo_free {
                    try_reserve_accounted(
                        &mut check.saved,
                        &check.memory,
                        1,
                        "candidate saved input blocks",
                    )?;
                    check.saved.push(delta);
                }
                Phase::NextChunk
            }
            Phase::Result => {
                let mut columns = reserved_vec(
                    predicate.predicate_schema.fields().len(),
                    &check.memory,
                    "deferred history",
                )?;
                let extras = check.extras.iter().flat_map(|state| &state.values);
                let results = state.operations.iter_mut().map(|op| {
                    let value = op.accumulator.evaluate()?;
                    op.memory.try_resize(op.accumulator.size())?;
                    value.to_array()
                });
                for array in results.chain(extras.map(ScalarValue::to_array)) {
                    let array = array?;
                    check.memory.try_grow(array.get_array_memory_size())?;
                    columns.push(array);
                    completed(1)?;
                }
                let batch = RecordBatch::try_new_with_options(
                    Arc::clone(&predicate.predicate_schema),
                    columns,
                    &RecordBatchOptions::new().with_row_count(Some(1)),
                )?;
                let accepted = if let Some(predicate) = &predicate.predicate {
                    let result = predicate.evaluate(&batch)?.into_array(1)?;
                    let values = as_boolean_array(&result)?;
                    !values.is_null(0) && values.value(0)
                } else {
                    true
                };
                if halo_free {
                    // When the proposed row is excluded from every immutable,
                    // grouping-invariant operation, the accumulators remain at
                    // the parent's exact state even for rejected or sibling checks.
                    if let Some(parent) = check.reused_parent {
                        state.current = Some(parent);
                    } else if accepted {
                        if !predicate.save_history_inputs
                            && !predicate.operation_indices.is_empty()
                        {
                            try_reserve_accounted(
                                &mut state.boundaries,
                                &self.memory,
                                1,
                                "history update boundaries",
                            )?;
                            state.boundaries.push(check.node);
                        }
                        if !check.saved.is_empty() {
                            let saved_bytes = check.saved.allocated_size();
                            check.memory.shrink(saved_bytes);
                            self.memory.grow(saved_bytes);
                            state.prefixes.push(Prefix {
                                node: check.node,
                                parent: check.parent,
                                deltas: check.saved,
                            });
                        }
                        state.current = Some(check.node);
                    }
                }
                if let Some(node) = state.current {
                    self.retained_end = self.retained_end.max(node as usize + 1);
                } else {
                    state.operations.clear();
                }
                return Ok(Some(accepted));
            }
        };
        self.pending = Some(check);
        Ok(None)
    }
}

#[cfg(test)]
#[path = "tests/operation_delta.rs"]
mod operation_delta_tests;

#[cfg(test)]
#[path = "tests/preparation_memory.rs"]
mod preparation_memory_tests;

#[cfg(test)]
#[path = "tests/preparation.rs"]
mod preparation_tests;
