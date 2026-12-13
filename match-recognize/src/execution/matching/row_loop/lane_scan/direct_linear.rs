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

//! A single ordered path, kept across physical rows and reset in place at the next start.

use super::direct_history::DirectHistory;
use super::ir::{DirectEdge, DirectSuffixReuse, LaneScanProgram};
use crate::core::vm::MAX_INLINE_REGISTERS;
use crate::core::{AbsoluteRow, PhysicalRowCount};
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::matching::graph::ordered_transitions::OrderedTransitionEdge;
use crate::execution::matching::row_loop::lane_scan::{
    ClassifierDemand, CompactSelection,
};
use crate::nfa::AutomatonStateId;
use datafusion::common::Result;

// Larger packed navigation frames remain in the pool-accounted Lane executor.
const MAX_INLINE_NAVIGATION: usize = MAX_INLINE_REGISTERS;

impl LaneScanProgram {
    pub(crate) fn suffix_symbol(&self, reuse: DirectSuffixReuse, eligible: u64) -> u64 {
        let masked = eligible & reuse.body_mask;
        if masked == 0 || masked.is_power_of_two() {
            return masked >> 1;
        }
        let first = self.direct_edges[reuse.start as usize..]
            [..usize::from(reuse.len.get())]
            .iter()
            .find(|edge| masked & (1u64 << edge.symbol) != 0)
            .unwrap();
        1u64 << (first.symbol - 1)
    }

    pub(crate) fn supports_direct_loop(&self) -> bool {
        !self.state_meta.is_empty()
    }

    #[inline]
    pub(crate) fn supports_static_bitset_probe(&self) -> bool {
        self.supports_direct_loop()
            && self.payload_symbols == 0
            && !self.requires_partition_end()
            && (self.state_meta.len() <= 64 || self.static_probe_remap.is_some())
    }

    #[cfg(test)]
    pub(crate) fn static_probe_continuing_count(&self) -> Option<usize> {
        self.static_probe_remap
            .as_deref()
            .map(super::ir::StaticProbeRemap::continuing_count)
    }

    #[inline]
    pub(crate) fn state_symbols_mask(&self, state: AutomatonStateId) -> u64 {
        self.state_meta[state.index()].symbols
    }

    #[inline]
    pub(crate) fn direct_edge_work(&self, edge_id: usize) -> u8 {
        self.direct_edges
            .get(edge_id)
            .map_or(self.direct_payload_work, |edge| edge.work)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn direct_row_bound(
        &self,
        edges: usize,
        enabled: usize,
        payloads: usize,
    ) -> usize {
        self.direct_row_bound_with_work(
            edges,
            enabled,
            payloads,
            payloads * usize::from(self.direct_payload_work),
        )
    }

    #[inline]
    pub(super) fn direct_row_bound_with_work(
        &self,
        edges: usize,
        enabled: usize,
        payloads: usize,
        payload_work_sum: usize,
    ) -> usize {
        let possible_copies = if enabled > 1 && payloads > 0 {
            payloads + 1
        } else {
            0
        };
        1 + edges
            + enabled
            + payload_work_sum
            + possible_copies * (self.register_words + self.navigation_words)
            + if enabled > 1 {
                2 * self.register_words
            } else {
                self.register_words
            }
            + 1
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StaticProbe {
    NoMatch(usize),
    Boundary(usize),
    FoundWinner,
    NeedLane,
    Yield,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectLinearStep {
    Advanced,
    Finished,
    /// Two viable continuations require the ordinary ordered frontier.
    Ambiguous,
    /// Replay this one unpublished start with ordinary Lane.
    Handoff,
}

enum Choice {
    Edge(usize),
    Stop(DirectLinearStep),
}

#[derive(Default)]
struct TrialWords {
    registers: [u64; MAX_INLINE_REGISTERS],
    navigation: [u64; MAX_INLINE_NAVIGATION],
}

/// Fork probes only live for the current driver invocation. Each payload trial
/// overwrites its active prefix before any read, including after a rejected fork.
#[derive(Default)]
pub(crate) struct DirectScratch {
    preferred: TrialWords,
    sibling: TrialWords,
    terminal: [u64; MAX_INLINE_REGISTERS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SuffixState {
    #[default]
    Idle,
    Discovering,
    /// Closed suffix: capture start, exclusive end, and resumable first-row probe.
    Closed {
        peel: usize,
        end: usize,
        probe: usize,
    },
}

impl SuffixState {
    #[inline]
    pub(crate) fn peel(self) -> Option<usize> {
        match self {
            Self::Closed { peel, .. } => Some(peel),
            _ => None,
        }
    }
}

pub(crate) struct DirectLinearCursor {
    pub(crate) suffix: SuffixState,
    start: usize,
    next_row: usize,
    state: AutomatonStateId,
    registers: [u64; MAX_INLINE_REGISTERS],
    navigation: [u64; MAX_INLINE_NAVIGATION],
    history: DirectHistory,
    winner_end: Option<usize>,
    winner_registers: [u64; MAX_INLINE_REGISTERS],
    register_words: usize,
}

impl DirectLinearCursor {
    pub(crate) fn new(
        program: &LaneScanProgram,
        state: AutomatonStateId,
        start: usize,
    ) -> Option<Self> {
        program.supports_direct_loop().then(|| {
            let mut registers = [0u64; MAX_INLINE_REGISTERS];
            registers[..program.register_words]
                .copy_from_slice(&program.initial_registers[..program.register_words]);
            Self {
                suffix: SuffixState::Idle,
                state,
                start,
                next_row: start,
                registers,
                navigation: [0; MAX_INLINE_NAVIGATION],
                history: DirectHistory::default(),
                winner_end: None,
                winner_registers: [0; MAX_INLINE_REGISTERS],
                register_words: program.register_words,
            }
        })
    }

    pub(crate) fn reset<const TRACK_HISTORY: bool>(
        &mut self,
        program: &LaneScanProgram,
        state: AutomatonStateId,
        start: usize,
    ) {
        debug_assert_eq!(self.register_words, program.register_words);
        self.suffix = SuffixState::Idle;
        self.state = state;
        self.start = start;
        self.next_row = start;
        self.registers[..self.register_words]
            .copy_from_slice(&program.initial_registers[..self.register_words]);
        self.navigation[..program.navigation_words].fill(0);
        self.winner_end = None;
        if TRACK_HISTORY {
            self.history.clear();
        }
    }

    pub(crate) fn configure_history(
        &mut self,
        demand: ClassifierDemand,
        memory: &datafusion::execution::memory_pool::MemoryReservation,
    ) -> Result<()> {
        self.history.configure(demand, memory)
    }

    pub(crate) fn retain_suffix(&mut self) {
        if matches!(self.suffix, SuffixState::Closed { .. }) {
            return;
        }
        self.suffix =
            self.winner_end
                .map_or(SuffixState::Idle, |end| SuffixState::Closed {
                    peel: self.start,
                    end: end + 1,
                    probe: self.start + 1,
                });
    }

    pub(crate) fn clear_suffix(&mut self) {
        self.suffix = SuffixState::Idle;
    }

    pub(crate) fn can_park_suffix(&self) -> bool {
        match self.suffix {
            SuffixState::Closed { .. } => true,
            SuffixState::Discovering => self.next_row > self.start,
            SuffixState::Idle => false,
        }
    }

    pub(crate) fn can_resume_suffix(
        &self,
        partition_start: usize,
        start_row: usize,
        safe_read_end: usize,
        global_offset: usize,
        min_match_rows: usize,
        demand: ClassifierDemand,
    ) -> bool {
        if !self.history.matches_suffix_demand(demand) {
            return false;
        }
        let min_start = partition_start.max(global_offset);
        match self.suffix {
            SuffixState::Closed { peel, end, .. } => {
                peel >= min_start
                    && peel <= start_row
                    && end.saturating_sub(start_row) >= min_match_rows
                    && end <= safe_read_end
            }
            SuffixState::Discovering => {
                self.start >= min_start
                    && self.start == start_row
                    && self.next_row > start_row
                    && self.next_row <= safe_read_end
            }
            SuffixState::Idle => false,
        }
    }

    pub(crate) fn select_suffix_start(&mut self, start: usize) {
        self.start = start;
    }

    pub(crate) fn captures_mut(&mut self) -> Option<&mut super::SymbolCaptures> {
        self.history.captures_mut()
    }

    pub(crate) fn has_no_winner(&self) -> bool {
        self.winner_end.is_none()
    }

    pub(crate) fn next_row(&self) -> usize {
        self.next_row
    }

    /// Transfer this candidate's unambiguous prefix into pool-accounted multi-lane
    /// storage. Returns the next row to scan when the live prefix was preserved,
    /// or `None` when the lane state was initialized fresh at `self.start`.
    pub(crate) fn seed_lane<const TRACK_HISTORY: bool>(
        &self,
        lane: &mut super::state::LaneScanState,
        work: &mut usize,
    ) -> Option<usize> {
        let match_start = AbsoluteRow::new(self.start as u64);
        if TRACK_HISTORY
            && self.history.tracks_runs()
            && self.winner_end.is_none()
            && !self.history.is_full()
            && let Some(copy_work) = lane.seed_from_direct(
                match_start,
                self.state,
                self.history.runs(),
                &self.registers[..self.register_words],
                &self.navigation[..lane.program.navigation_words],
            )
        {
            *work += copy_work;
            return Some(self.next_row);
        }
        *work += lane.start_candidate(match_start);
        None
    }

    /// Called only for a completed start. A later losing suffix may have extended
    /// the same final run as the winner; select restores that exact prefix.
    pub(crate) fn winner<'a, const TRACK_HISTORY: bool>(
        &'a mut self,
        graph: &'a LaneScanProgram,
    ) -> Result<Option<(CompactSelection<'a>, &'a [u64])>> {
        let Some(end) = self.winner_end else {
            return Ok(None);
        };
        let start = AbsoluteRow::new(self.start as u64);
        let acceptance = AbsoluteRow::new((end + 1) as u64);
        let end = AbsoluteRow::new(end as u64);
        let selection = if TRACK_HISTORY {
            self.history.select(graph, start, end, acceptance)?
        } else {
            CompactSelection::from_extent(start, end, acceptance)?
        };
        Ok(Some((
            selection,
            &self.winner_registers[..self.register_words],
        )))
    }

    /// Maximum work before the next safe row boundary, even with rejected siblings.
    /// A row exceeding the atomic budget is handed back before evaluating a DEFINE.
    #[inline]
    pub(crate) fn step_work_bound(&self, program: &LaneScanProgram) -> usize {
        usize::from(program.state_meta[self.state.index()].max_work)
            .min(COARSE_WORK_BATCH_SIZE)
    }

    #[inline]
    pub(crate) fn can_step_static_packed(
        &self,
        program: &LaneScanProgram,
        cached: u64,
    ) -> bool {
        let meta = program.state_meta[self.state.index()];
        meta.can_step_static_packed(
            program.payload_symbols,
            cached,
            program.idempotent_last_symbols,
        )
    }

    /// Reject-only subset simulation. Acceptance always returns to ordered Lane,
    /// which owns path precedence and history. No cursor state is committed.
    pub(crate) fn probe_static_bitset_reject(
        &self,
        program: &LaneScanProgram,
        end: usize,
        eligible: impl FnMut(usize) -> u64,
        work: &mut usize,
        yield_due: impl FnMut(&mut usize, usize) -> Result<bool>,
    ) -> Result<StaticProbe> {
        if program.state_meta.len() <= 64 {
            self.probe_static_bitset_reject_mapped(
                program,
                end,
                self.state.index(),
                eligible,
                work,
                yield_due,
                |state| state,
                |state| state as u8,
            )
        } else if let Some(remap) = program.static_probe_remap.as_deref() {
            let Some(start_dense) = remap.dense_id(self.state) else {
                return Ok(StaticProbe::NeedLane);
            };
            self.probe_static_bitset_reject_mapped(
                program,
                end,
                usize::from(start_dense),
                eligible,
                work,
                yield_due,
                |dense| usize::from(remap.dense_to_raw[dense]),
                |raw| {
                    let next_dense = remap.raw_to_dense[usize::from(raw)];
                    debug_assert!(usize::from(next_dense) < remap.dense_to_raw.len());
                    next_dense
                },
            )
        } else {
            Ok(StaticProbe::NeedLane)
        }
    }

    #[expect(clippy::too_many_arguments)]
    #[inline]
    fn probe_static_bitset_reject_mapped(
        &self,
        program: &LaneScanProgram,
        end: usize,
        start_bit: usize,
        mut eligible: impl FnMut(usize) -> u64,
        work: &mut usize,
        mut yield_due: impl FnMut(&mut usize, usize) -> Result<bool>,
        dense_to_raw: impl Fn(usize) -> usize,
        raw_to_dense: impl Fn(u16) -> u8,
    ) -> Result<StaticProbe> {
        let mut active = 1u64 << start_bit;
        for row in self.next_row..end {
            let mask = eligible(row);
            let mut next_active = 0u64;
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let meta = program.state_meta[dense_to_raw(bit)];
                let len = usize::from(meta.len);
                if mask & meta.symbols != 0 && len >= COARSE_WORK_BATCH_SIZE {
                    return Ok(StaticProbe::NeedLane);
                }
                let cost = 1 + if mask & meta.symbols == 0 { 0 } else { len };
                if yield_due(work, cost)? {
                    return Ok(StaticProbe::Yield);
                }
                *work += cost;
                if mask & meta.symbols == 0 {
                    continue;
                }
                let start = meta.start as usize;
                for edge in &program.direct_edges[start..start + len] {
                    if mask & (1u64 << edge.symbol) == 0 {
                        continue;
                    }
                    if edge.flags & DirectEdge::AFTER_ACCEPT != 0 {
                        return Ok(StaticProbe::NeedLane);
                    }
                    if edge.flags & DirectEdge::ACCEPTING != 0 {
                        return Ok(StaticProbe::FoundWinner);
                    }
                    if edge.flags & DirectEdge::CONTINUING != 0 {
                        next_active |= 1u64 << raw_to_dense(edge.next_state);
                    }
                }
            }
            if next_active == 0 {
                return Ok(StaticProbe::NoMatch(row));
            }
            active = next_active;
        }
        Ok(StaticProbe::Boundary(end))
    }

    /// Consume unambiguous static packed words across consecutive static states,
    /// coalescing self-loops within the caller's batch and work budget. Forks and
    /// dynamic payload states hand back to the ordinary ordered probe.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn step_static_packed<const TRACK_HISTORY: bool>(
        &mut self,
        program: &LaneScanProgram,
        words: &[u64],
        cached_symbols: u64,
        can_retire: bool,
        budget: usize,
        work: &mut usize,
        mut apply_idempotent_last: impl FnMut(u8, usize, &mut [u64]) -> Result<Option<()>>,
    ) -> Result<Option<DirectLinearStep>> {
        let mut pos = 0usize;
        while pos < words.len().min(budget) {
            let meta = program.state_meta[self.state.index()];
            let len = usize::from(meta.len);
            // Saturated metadata does not describe the full fork. Let step()
            // hand it to Lane before probing symbols or committing an edge.
            if len >= COARSE_WORK_BATCH_SIZE {
                return Ok((pos > 0).then_some(DirectLinearStep::Advanced));
            }
            if !self.can_step_static_packed(program, cached_symbols) {
                return Ok((pos > 0).then_some(DirectLinearStep::Advanced));
            }
            let masked = words[pos] & meta.symbols;
            if masked == 0 {
                *work += 1;
                return Ok(Some(DirectLinearStep::Finished));
            }
            let start = meta.start as usize;
            let (offset, direct) = if len == 1 {
                (0, program.direct_edges[start])
            } else {
                let edges = &program.direct_edges[start..start + len];
                let mut enabled = edges
                    .iter()
                    .enumerate()
                    .filter(|(_, edge)| masked & (1u64 << edge.symbol) != 0);
                let Some((offset, &direct)) = enabled.next() else {
                    return Ok((pos > 0).then_some(DirectLinearStep::Advanced));
                };
                let accepting = direct.flags & DirectEdge::ACCEPTING != 0;
                if direct.flags & DirectEdge::AFTER_ACCEPT == 0
                    && !(can_retire
                        && (accepting || self.suffix == SuffixState::Discovering))
                    && enabled.next().is_some()
                {
                    return Ok((pos > 0).then_some(DirectLinearStep::Advanced));
                }
                (offset, direct)
            };
            if direct.flags & DirectEdge::AFTER_ACCEPT != 0 {
                return Ok(if can_retire && self.winner_end.is_some() {
                    *work += 1;
                    Some(DirectLinearStep::Finished)
                } else {
                    (pos > 0).then_some(DirectLinearStep::Advanced)
                });
            }
            let accepting = direct.flags & DirectEdge::ACCEPTING != 0;
            let edge_id = start + offset;
            let idempotent = direct.flags & DirectEdge::IDEMPOTENT_LAST_ONLY != 0;
            let payload_work = if idempotent {
                usize::from(direct.work)
            } else {
                0
            };
            // The physical batch can end before the work quantum. Reserve payload
            // work from the quantum, not from the number of remaining input rows.
            let available =
                (words.len() - pos).min(budget.saturating_sub(pos + payload_work));
            if available == 0 {
                return Ok((pos > 0).then_some(DirectLinearStep::Advanced));
            }
            let next = AutomatonStateId::from_validated(
                usize::from(direct.next_state),
                program.state_meta.len(),
            );
            let count = if next == self.state {
                1 + words[pos + 1..pos + available]
                    .iter()
                    .take_while(|&&word| word & meta.symbols == masked)
                    .count()
            } else {
                1
            };
            let row = self.next_row;
            // Keep the tentative overwrite private until both input binding and
            // compressed history admission succeed, just like ordinary step().
            let updated_navigation = if idempotent {
                let mut navigation = self.navigation;
                if apply_idempotent_last(
                    direct.symbol,
                    row + count - 1,
                    &mut navigation[..program.navigation_words],
                )?
                .is_none()
                {
                    return Ok((pos > 0).then_some(DirectLinearStep::Advanced));
                }
                Some(navigation)
            } else {
                None
            };
            if TRACK_HISTORY {
                if !self.history.push_run(
                    program,
                    edge_id,
                    AbsoluteRow::new(row as u64),
                    PhysicalRowCount::new(count as u64),
                )? {
                    return Ok(Some(DirectLinearStep::Handoff));
                }
                self.history.observe(
                    program,
                    edge_id,
                    row,
                    count,
                    self.winner_end.is_some(),
                    accepting,
                );
            }
            if let Some(navigation) = updated_navigation {
                self.navigation[..program.navigation_words]
                    .copy_from_slice(&navigation[..program.navigation_words]);
            }
            self.next_row += count;
            self.state = next;
            if accepting {
                self.winner_end = Some(self.next_row - 1);
                self.winner_registers[..self.register_words]
                    .copy_from_slice(&self.registers[..self.register_words]);
                if TRACK_HISTORY {
                    self.history.accept();
                }
            }
            *work += count + payload_work;
            pos += count;
            // Payload work also consumes the caller's bounded slice budget.
            if payload_work != 0 && direct.flags & DirectEdge::CONTINUING != 0 {
                return Ok(Some(DirectLinearStep::Advanced));
            }
            if direct.flags & DirectEdge::CONTINUING == 0 {
                return Ok(Some(DirectLinearStep::Finished));
            }
        }
        Ok((pos > 0).then_some(DirectLinearStep::Advanced))
    }

    /// `eligible` is the Lane symbol mask (slot zero reserved). Native effects
    /// use the same sealed edge order as Lane. Only a proved decisive sibling
    /// may suppress another demand. Competing native updates stay private.
    #[inline]
    pub(crate) fn step<const TRACK_HISTORY: bool>(
        &mut self,
        program: &LaneScanProgram,
        eligible: u64,
        can_retire_ordered_siblings: bool,
        scratch: &mut DirectScratch,
        work: &mut usize,
        mut evaluate: impl FnMut(
            OrderedTransitionEdge,
            &mut [u64],
            &mut [u64],
        ) -> Result<Option<bool>>,
    ) -> Result<DirectLinearStep> {
        let row = self.next_row;
        let meta = program.state_meta[self.state.index()];
        *work += 1;
        let len = usize::from(meta.len);
        if len >= COARSE_WORK_BATCH_SIZE {
            return Ok(DirectLinearStep::Handoff);
        }
        if eligible & meta.symbols == 0 {
            return Ok(DirectLinearStep::Finished);
        }
        let start = meta.start as usize;
        let edges = &program.direct_edges[start..start + len];
        *work += len;
        let enabled = if len == 1 {
            if edges[0].flags & DirectEdge::AFTER_ACCEPT != 0 {
                return Ok(
                    if can_retire_ordered_siblings && self.winner_end.is_some() {
                        DirectLinearStep::Finished
                    } else {
                        DirectLinearStep::Handoff
                    },
                );
            }
            if usize::from(meta.max_work) > COARSE_WORK_BATCH_SIZE {
                return Ok(DirectLinearStep::Handoff);
            }
            1
        } else {
            let mut enabled = 0u64;
            let mut payloads = 0;
            let mut payload_work_sum = 0usize;
            for (i, edge) in edges.iter().enumerate() {
                if eligible & (1u64 << edge.symbol) == 0 {
                    continue;
                }
                if edge.flags & DirectEdge::AFTER_ACCEPT != 0 {
                    if can_retire_ordered_siblings && self.winner_end.is_some() {
                        if enabled == 0 {
                            return Ok(DirectLinearStep::Finished);
                        }
                        // Earlier live edges still outrank this acceptance. The
                        // incumbent only retires the edges ordered after it.
                        break;
                    }
                    return Ok(DirectLinearStep::Handoff);
                }
                enabled |= 1 << i;
                if edge.flags & DirectEdge::PAYLOAD != 0 {
                    payloads += 1;
                    payload_work_sum += usize::from(edge.work);
                }
            }
            if usize::from(meta.max_work) > COARSE_WORK_BATCH_SIZE
                && program.direct_row_bound_with_work(
                    len,
                    enabled.count_ones() as usize,
                    payloads,
                    payload_work_sum,
                ) > COARSE_WORK_BATCH_SIZE
            {
                return Ok(DirectLinearStep::Handoff);
            }
            enabled
        };
        let offset = if enabled.is_power_of_two() {
            let offset = enabled.trailing_zeros() as usize;
            *work += 1;
            if edges[offset].flags & DirectEdge::PAYLOAD != 0 {
                let edge = program.transitions.sealed_edge(start + offset);
                *work += usize::from(edges[offset].work);
                match evaluate(
                    edge,
                    &mut self.registers[..self.register_words],
                    &mut self.navigation[..program.navigation_words],
                )? {
                    Some(true) => {}
                    Some(false) => return Ok(DirectLinearStep::Finished),
                    None => return Ok(DirectLinearStep::Handoff),
                }
            }
            offset
        } else {
            match self.choose_fork::<TRACK_HISTORY>(
                program,
                enabled,
                can_retire_ordered_siblings,
                scratch,
                work,
                evaluate,
            )? {
                Choice::Edge(offset) => offset,
                Choice::Stop(step) => return Ok(step),
            }
        };
        let edge_id = start + offset;
        let flags = edges[offset].flags;
        if TRACK_HISTORY
            && !self
                .history
                .push(program, edge_id, AbsoluteRow::new(row as u64))?
        {
            return Ok(DirectLinearStep::Handoff);
        }
        if TRACK_HISTORY {
            self.history.observe(
                program,
                edge_id,
                row,
                1,
                self.winner_end.is_some(),
                flags & DirectEdge::ACCEPTING != 0,
            );
        }
        // The driver validated its exclusive span end before stepping.
        self.next_row = row + 1;
        self.state = AutomatonStateId::from_validated(
            usize::from(edges[offset].next_state),
            program.state_meta.len(),
        );
        if flags & DirectEdge::ACCEPTING != 0 {
            let regs = self.register_words;
            self.winner_registers[..regs].copy_from_slice(&self.registers[..regs]);
            self.winner_end = Some(row);
            if TRACK_HISTORY {
                self.history.accept();
            }
            *work += regs;
        }
        *work += 1;
        Ok(if flags & DirectEdge::CONTINUING == 0 {
            DirectLinearStep::Finished
        } else {
            DirectLinearStep::Advanced
        })
    }

    /// A mask can name several edges even when only one DEFINE succeeds. Keep
    /// the preferred successful transition private until all demanded siblings
    /// resolve. A lower terminal may become the incumbent while that path lives.
    fn choose_fork<const TRACK_HISTORY: bool>(
        &mut self,
        program: &LaneScanProgram,
        mut enabled: u64,
        can_retire: bool,
        scratch: &mut DirectScratch,
        work: &mut usize,
        mut evaluate: impl FnMut(
            OrderedTransitionEdge,
            &mut [u64],
            &mut [u64],
        ) -> Result<Option<bool>>,
    ) -> Result<Choice> {
        let row = self.next_row;
        let start = program.state_meta[self.state.index()].start as usize;
        let edges = &program.direct_edges[start..];
        let regs = self.register_words;
        let nav = program.navigation_words;
        let mut preferred: Option<usize> = None;
        let mut terminal = None;
        while enabled != 0 {
            let offset = enabled.trailing_zeros() as usize;
            enabled &= enabled - 1;
            let flags = edges[offset].flags;
            *work += 1;
            let payload = flags & DirectEdge::PAYLOAD != 0;
            let trial = if preferred.is_none() {
                &mut scratch.preferred
            } else {
                &mut scratch.sibling
            };
            if payload {
                trial.registers[..regs].copy_from_slice(&self.registers[..regs]);
                trial.navigation[..nav].copy_from_slice(&self.navigation[..nav]);
                *work += regs + nav + usize::from(edges[offset].work);
                match evaluate(
                    program.transitions.sealed_edge(start + offset),
                    &mut trial.registers[..regs],
                    &mut trial.navigation[..nav],
                ) {
                    Ok(Some(true)) => {}
                    Ok(Some(false)) => continue,
                    // Lane also decides whether an equivalent successor suppressed
                    // this demand. A private speculative fault cannot be published.
                    Ok(None) | Err(_) => {
                        return Ok(Choice::Stop(DirectLinearStep::Handoff));
                    }
                }
            }
            let accepting = flags & DirectEdge::ACCEPTING != 0;
            let continuing = flags & DirectEdge::CONTINUING != 0;
            if !accepting && !continuing {
                continue;
            }
            if let Some(first) = preferred {
                let higher = edges[first].flags;
                let higher_continues = higher & DirectEdge::CONTINUING != 0;
                if continuing {
                    // With the terminal first, ordinary Lane decides the priority
                    // of this later path. Two live continuations require its banks.
                    return Ok(Choice::Stop(if higher_continues {
                        DirectLinearStep::Ambiguous
                    } else {
                        DirectLinearStep::Handoff
                    }));
                }
                if higher_continues
                    && higher & DirectEdge::ACCEPTING == 0
                    && terminal.is_none()
                {
                    terminal = Some(offset);
                    let words = if payload {
                        &scratch.sibling.registers
                    } else {
                        &self.registers
                    };
                    scratch.terminal[..regs].copy_from_slice(&words[..regs]);
                    *work += regs;
                }
            } else {
                preferred = Some(offset);
            }
            if can_retire && (accepting || self.suffix == SuffixState::Discovering) {
                break;
            }
        }
        let Some(offset) = preferred else {
            return Ok(Choice::Stop(DirectLinearStep::Finished));
        };
        if let Some(lower) = terminal {
            if TRACK_HISTORY {
                let id = start + lower;
                if !self.history.accept_alternative(
                    program,
                    id,
                    AbsoluteRow::new(row as u64),
                )? {
                    return Ok(Choice::Stop(DirectLinearStep::Handoff));
                }
            }
            self.winner_end = Some(row);
            self.winner_registers[..regs].copy_from_slice(&scratch.terminal[..regs]);
            *work += regs;
        }
        if edges[offset].flags & DirectEdge::PAYLOAD != 0 {
            self.registers[..regs].copy_from_slice(&scratch.preferred.registers[..regs]);
            self.navigation[..nav].copy_from_slice(&scratch.preferred.navigation[..nav]);
            *work += regs + nav;
        }
        Ok(Choice::Edge(offset))
    }
}
