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

//! Share Lane failure searches without selecting a match path.
//!
//! At a fixed row and automaton state all starts have the same possible
//! continuations under static eligibility. For stateful predicates this is
//! a superset: we allow every edge whose guard has not ruled it out. Keeping
//! the earliest start per state is safe for this search only. The ordinary
//! scanner evaluates the returned start with its own aggregates and history.

use super::LaneScanProgram;
use crate::config::YieldPolicy;
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::common::{memory::try_reserve_accounted, work::WorkGovernor};
use crate::execution::matching::PatternMatcher;
use crate::execution::matching::row_loop::compiled_program::ExecutablePatternVariant;
use crate::execution::matching::row_loop::symbol_evaluator::LaneRowMasks;
use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
use crate::execution::matching::symbols::BoolColumnProvider;
use crate::execution::storage::collection::BatchCollection;
use crate::nfa::AutomatonStateId;
use datafusion::arrow::{array::AsArray, datatypes::UInt64Type};
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::MemoryReservation;
use std::sync::Arc;

const UNSEEN: usize = usize::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StaticSearchStep {
    Yield,
    /// Earliest possible match or still-live start at the search boundary.
    /// The ordinary scanner resolves its match or input need.
    Found(usize),
    Exhausted,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedFrontier {
    Ordinary,
    Comparing,
    Fixed,
}

/// Setup cost used by the caller to avoid sharing short, inexpensive failures.
pub(crate) fn graph_work_threshold(
    variant: &ExecutablePatternVariant,
    matcher: &PatternMatcher,
) -> Option<usize> {
    let graph = variant.enabled_lane_scan_program(matcher)?;
    if graph.requires_partition_start()
        || graph.requires_partition_end()
        || !matcher.program.can_skip_candidate_evaluation()
    {
        return None;
    }
    let setup = graph
        .closure_accepting
        .len()
        .checked_add(graph.transitions.edge_count())?;
    // A stateful failure can still be a possible match under static guards.
    // Avoid paying for a second pass over short, inconclusive runs.
    if graph.payload_symbols == 0 {
        return Some(setup);
    }
    let plan = variant.symbol_execution_plan();
    if plan.physical_symbols().is_empty() && plan.static_precheck_ids().is_empty() {
        return None;
    }
    Some(setup.max(COARSE_WORK_BATCH_SIZE))
}

/// A search over one fixed readable input window.
///
/// An admitted Lane graph supplies the complete consuming edges and acceptance
/// table. General scans share starts natively and do not use this guard. State
/// tables retain only minimum starts; sparse lists avoid touching the entire
/// graph per row. No provider or borrowed input survives `advance`.
pub(crate) struct StaticStartSearch {
    graph: Arc<LaneScanProgram>,
    current: Vec<usize>,
    next: Vec<usize>,
    active: Vec<AutomatonStateId>,
    next_active: Vec<AutomatonStateId>,
    row: usize,
    // Keep the original window bounds for validating a resumed search.
    start_end: usize,
    end: usize,
    probe_end: usize,
    final_input: bool,
    best: Option<usize>,
    source: usize,
    eligible: u64,
    previous_word: Option<u64>,
    packed_frontier: PackedFrontier,
    // Drop graph and scratch owners before their accounting leases.
    _memory: MemoryReservation,
    variant: Arc<ExecutablePatternVariant>,
}

impl StaticStartSearch {
    /// Admit optional search scratch. A declined allocation leaves the caller's
    /// retained candidate scanner available to advance from its current start.
    pub(crate) fn try_new(
        variant: &Arc<ExecutablePatternVariant>,
        starts: std::ops::Range<usize>,
        end: usize,
        final_input: bool,
        scan_end: usize,
        memory: &MemoryReservation,
    ) -> Result<Option<Self>> {
        let start = starts.start;
        let start_end = starts.end;
        if start > start_end || start_end > end || scan_end < start {
            return Err(invalid("starts beyond its input window"));
        }
        let Some(graph) = variant.lane_scan_program() else {
            return Ok(None);
        };
        if variant.automaton().min_match_rows() == 0
            || graph.requires_partition_start()
            || graph.requires_partition_end()
        {
            return Ok(None);
        }
        // A stateful candidate may fail long before static eligibility runs
        // out. Never walk the remaining partition on each such failure. Treat
        // the end of the attempted span as open, even on a closed partition.
        let probe_end = if graph.payload_symbols == 0 {
            end
        } else {
            scan_end.min(end)
        };
        let states = graph.closure_accepting.len();
        let reservation = memory.new_empty();
        let mut current = Vec::new();
        let mut next = Vec::new();
        let mut active = Vec::new();
        let mut next_active = Vec::new();
        let admission = (|| -> Result<()> {
            try_reserve_accounted(
                &mut current,
                &reservation,
                states,
                "static search starts",
            )?;
            try_reserve_accounted(
                &mut next,
                &reservation,
                states,
                "static search successors",
            )?;
            try_reserve_accounted(
                &mut active,
                &reservation,
                states,
                "static search states",
            )?;
            try_reserve_accounted(
                &mut next_active,
                &reservation,
                states,
                "static search successor states",
            )?;
            Ok(())
        })();
        match admission {
            Ok(()) => {}
            Err(DataFusionError::ResourcesExhausted(_)) => return Ok(None),
            Err(error) => return Err(error),
        }

        current.resize(states, UNSEEN);
        next.resize(states, UNSEEN);
        if start < start_end {
            let initial = graph.transitions.start_state();
            current[initial.index()] = start;
            active.push(initial);
        }
        Ok(Some(Self {
            graph: Arc::clone(graph),
            current,
            next,
            active,
            next_active,
            row: start,
            start_end,
            end,
            probe_end,
            final_input: final_input && probe_end == end,
            best: None,
            source: 0,
            eligible: 0,
            previous_word: None,
            packed_frontier: PackedFrontier::Ordinary,
            _memory: reservation,
            variant: Arc::clone(variant),
        }))
    }

    /// Either admit the mask for one exact transition, or use a previously
    /// verified fixed frontier across equal packed words. Never skip the row
    /// before start_end, where fresh-start injection stops, or the final input
    /// row. Reverify the non-injecting frontier after crossing start_end.
    fn packed_row(
        &mut self,
        words: &[u64],
        governor: &mut WorkGovernor,
        is_aborted: &impl Fn() -> bool,
    ) -> Result<bool> {
        let word = words[0];
        let repeated = self.previous_word.replace(word) == Some(word);
        let boundary = if self.row < self.start_end {
            self.start_end.min(self.probe_end)
        } else {
            self.probe_end
        };
        let interior = boundary - self.row - 1;
        if repeated && self.packed_frontier == PackedFrontier::Fixed && interior > 0 {
            let limit = interior.min(words.len()).min(COARSE_WORK_BATCH_SIZE);
            let same = words[1..limit]
                .iter()
                .take_while(|&&next| next == word)
                .count()
                + 1;
            governor.record_completed(same + usize::from(same < limit), is_aborted)?;
            let seed = self.graph.transitions.start_state().index();
            if self.current[seed] == self.row {
                self.current[seed] += same;
            }
            self.row += same;
            debug_assert_eq!(self.source, 0);
            return Ok(true);
        }
        self.packed_frontier = if repeated
            && interior > 0
            && self.best.is_none()
            && self.active.len() <= COARSE_WORK_BATCH_SIZE
        {
            PackedFrontier::Comparing
        } else {
            PackedFrontier::Ordinary
        };
        // The prepared Lane column reserves bit zero and indexes SymbolId directly.
        self.eligible = word;
        governor.record_completed(1, is_aborted)?;
        Ok(false)
    }

    /// The same mask gives the same transitions. If every non-seed minimum
    /// survives unchanged, future seeds (which only get later) cannot improve
    /// those minima. The sole changing entry may be the injected initial state.
    fn compare_frontiers(
        &mut self,
        governor: &mut WorkGovernor,
        is_aborted: &impl Fn() -> bool,
    ) -> Result<()> {
        let initial = self.graph.transitions.start_state();
        let mut fixed = self.active.len() == self.next_active.len();
        for &state in &self.active {
            let start = std::mem::replace(&mut self.current[state.index()], UNSEEN);
            let expected = if state == initial && start == self.row {
                self.row + 1
            } else {
                start
            };
            fixed &= self.next[state.index()] == expected;
        }
        self.packed_frontier = if fixed {
            PackedFrontier::Fixed
        } else {
            PackedFrontier::Ordinary
        };
        governor.record_completed(self.active.len(), is_aborted)
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn advance(
        &mut self,
        provider: &MultiBatchBoolColumns,
        masks: &mut LaneRowMasks,
        provider_origin: usize,
        start_end: usize,
        packed_input: Option<(&BatchCollection, usize, usize)>,
        governor: &mut WorkGovernor,
        policy: YieldPolicy,
        is_aborted: impl Fn() -> bool,
    ) -> Result<StaticSearchStep> {
        let provider_end = provider_origin
            .checked_add(provider.num_rows())
            .ok_or_else(|| invalid("provider extent overflowed"))?;
        if provider_origin > self.row
            || provider_end != self.end
            || start_end != self.start_end
        {
            return Err(invalid("input window changed across suspension"));
        }
        let mut packed: Option<&[u64]> = Some(&[]);
        loop {
            if self.source == 0 {
                let mut minimum_live = UNSEEN;
                for &state in &self.active {
                    let start = self.current[state.index()];
                    if self.graph.closure_accepting[state.index()].is_some() {
                        self.best = Some(self.best.map_or(start, |best| best.min(start)));
                    }
                    if !self.graph.transitions.sealed_range(state).is_empty() {
                        minimum_live = minimum_live.min(start);
                    }
                    governor.record_completed(1, &is_aborted)?;
                }
                // Same-start continuations affect path preference, which
                // the ordinary scanner will resolve, but cannot beat best.
                if self.best.is_some_and(|best| best <= minimum_live) {
                    return Ok(self
                        .best
                        .map_or(StaticSearchStep::Exhausted, StaticSearchStep::Found));
                }
                if self.row >= self.start_end && minimum_live == UNSEEN {
                    return Ok(StaticSearchStep::Exhausted);
                }
                if self.row == self.probe_end {
                    // An open boundary cannot disprove a live start. Return
                    // it to the exact scanner, which owns input suspension.
                    if !self.final_input && minimum_live != UNSEEN {
                        self.best = Some(
                            self.best
                                .map_or(minimum_live, |best| best.min(minimum_live)),
                        );
                    }
                    return Ok(self
                        .best
                        .map_or(StaticSearchStep::Exhausted, StaticSearchStep::Found));
                }
                if packed.is_some_and(<[u64]>::is_empty) {
                    packed = packed_input.map(|(input, origin, column)| {
                        let (batch, local) = input.locate(self.row - origin);
                        let words = input
                            .batch(batch)
                            .column(column)
                            .as_primitive::<UInt64Type>()
                            .values();
                        &words[local..]
                    });
                }
                if let Some(words) = packed.filter(|s| !s.is_empty()) {
                    let before = self.row;
                    let skipped = self.packed_row(words, governor, &is_aborted)?;
                    packed = Some(&words[(self.row - before).max(1)..]);
                    if skipped {
                        if governor.take_yield_if_due_hot(policy) {
                            return Ok(StaticSearchStep::Yield);
                        }
                        continue;
                    }
                } else {
                    self.previous_word = None;
                    self.packed_frontier = PackedFrontier::Ordinary;
                    self.eligible = masks
                        .evaluate(
                            self.row - provider_origin,
                            self.variant.symbol_execution_plan(),
                            self.variant.symbol_programs(),
                            provider,
                            &mut |units| governor.record_completed(units, &is_aborted),
                        )?
                        .eligible;
                }
            }
            while self.source < self.active.len() {
                let state = self.active[self.source];
                let start = self.current[state.index()];
                let range = self.graph.transitions.sealed_range(state);
                if self.best.is_none_or(|best| start < best) {
                    for edge_id in range {
                        let edge = self.graph.transitions.sealed_edge(edge_id);
                        let bit = 1u64 << edge.symbol_id.index();
                        if self.eligible & bit != 0 {
                            let target = edge.next_state_id;
                            let previous = &mut self.next[target.index()];
                            if *previous == UNSEEN {
                                self.next_active.push(target);
                            }
                            *previous = (*previous).min(start);
                        }
                        governor.record_completed(1, &is_aborted)?;
                    }
                }
                if self.packed_frontier != PackedFrontier::Comparing {
                    self.current[state.index()] = UNSEEN;
                }
                self.source += 1;
                governor.record_completed(1, &is_aborted)?;
                if self.source < self.active.len()
                    && governor.take_yield_if_due_hot(policy)
                {
                    return Ok(StaticSearchStep::Yield);
                }
            }
            // Inject starts only inside the eligible candidate window.
            let next_row = self.row + 1;
            if self.best.is_none() && next_row < self.start_end {
                let initial = self.graph.transitions.start_state();
                if self.next[initial.index()] == UNSEEN {
                    self.next[initial.index()] = next_row;
                    self.next_active.push(initial);
                }
            }
            if self.packed_frontier == PackedFrontier::Comparing {
                self.compare_frontiers(governor, &is_aborted)?;
            }
            std::mem::swap(&mut self.current, &mut self.next);
            std::mem::swap(&mut self.active, &mut self.next_active);
            self.next_active.clear();
            self.row = next_row;
            self.source = 0;
            governor.record_completed(1, &is_aborted)?;
            if governor.take_yield_if_due_hot(policy) {
                return Ok(StaticSearchStep::Yield);
            }
        }
    }
}

fn invalid(detail: &str) -> DataFusionError {
    DataFusionError::Internal(format!("MATCH_RECOGNIZE static start search {detail}"))
}
