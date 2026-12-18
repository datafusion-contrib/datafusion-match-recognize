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

//! Active NFA state-set management for `PatternMatcher`.
//!
//! Active frontiers are maintained in strict SQL:2016 lexical priority order
//! (PikeVM ordered threads). When two paths reach the same NFA state on one
//! row with identical future behavior, the earlier-emitted thread strictly
//! outranks the later arrival by construction, so the later thread is simply
//! discarded.
//!
//! A generation-tagged [`DedupArena`] provides constant-time first-peer lookup
//! per NFA state without clearing every entry after each row. Non-equivalent
//! peers are appended to the same emission-ordered `next_active` vector and
//! indexed in [`OverflowIndex`] by proof hashes.

use super::PatternMatcher;
use crate::core::{AbsoluteRow, AggregateValue};
use crate::execution::common::memory::try_reserve_accounted;
use crate::execution::deferred::DeferredHistoryProjection;
use crate::execution::matching::path::{PathNode, PathNodeIndex};
use crate::execution::matching::row_loop::state::WorkGovernor;
use crate::execution::matching::row_loop::types::ActiveThread;
use crate::nfa::{AutomatonStateId, CompiledAutomaton};
use datafusion::common::{DataFusionError, Result, hash_utils::RandomState};
use datafusion::execution::memory_pool::MemoryReservation;
use std::hash::BuildHasher;

pub(crate) use super::dedup::{DedupArena, OverflowIndex, OverflowKeys};

const HISTORY_EQUIVALENCE_BATCH_SIZE: usize = 64;

/// Candidate filters for both independent thread-equivalence proofs.
/// Hash matches require exact comparison; NaNs cannot satisfy the value proof.
pub(crate) fn overflow_keys(
    state: &ActiveThread,
    supports_value_equivalence: bool,
    deferred_history: bool,
) -> OverflowKeys {
    const HASHER: RandomState = RandomState::with_seed(0);
    let scope = (
        state.state_id().index(),
        state.match_start_row(),
        deferred_history.then_some(state.inner().deferred_history_fingerprint),
    );
    let positions = state.position_tracking().map(|set| set.fingerprint());
    let labeled = state
        .labeled_position_tracking()
        .map(|set| set.fingerprint());
    let history = (positions.is_some() || labeled.is_some())
        .then(|| HASHER.hash_one((scope, positions, labeled)));
    let values = if supports_value_equivalence {
        let primitive = state.primitive_values().map(|values| values.as_slice());
        let has_nan = primitive.is_some_and(|values| {
            values.iter().any(|value| match value {
                AggregateValue::Float32(value) => value.is_nan(),
                AggregateValue::Float64(value) => value.is_nan(),
                _ => false,
            })
        });
        (!has_nan).then(|| {
            HASHER.hash_one((
                scope,
                primitive,
                state.registers(),
                state.navigation_words(),
            ))
        })
    } else {
        None
    };
    OverflowKeys { history, values }
}

/// Return whether two threads at the same state have identical future behavior.
///
/// Threads with different match starts are never equivalent. Once their starts
/// agree, accepting states are equivalent because the match is complete. For
/// non-accepting states, `equivalent_state` compares the state needed by
/// reachable predicates.
#[expect(
    clippy::too_many_arguments,
    reason = "shared equivalence authority keeps accounting explicit"
)]
pub(crate) fn check_state_equivalence<Report, Equivalent>(
    new_start: AbsoluteRow,
    prev_start: AbsoluteRow,
    next_state_id: AutomatonStateId,
    is_accepting: bool,
    compiled: &CompiledAutomaton,
    aggregate_symbols_bitmap: u64,
    expect_unqualified_equivalence: bool,
    completed: &mut Report,
    equivalent_state: Equivalent,
) -> Result<bool>
where
    Report: FnMut(usize) -> Result<()>,
    Equivalent: FnOnce(&mut Report) -> Result<bool>,
{
    // The start row changes empty-match output, skip progression, and
    // MATCH_SEQUENCE_NUMBER, so different starts are never equivalent.
    if new_start != prev_start {
        completed(1)?;
        return Ok(false);
    }

    if is_accepting {
        // At accepting states with the same match start, aggregate values don't
        // affect future behavior because the match is complete.
        completed(1)?;
        return Ok(true);
    }

    if !compiled.has_reachable_symbols(next_state_id, aggregate_symbols_bitmap) {
        log::debug!(
            target: "datafusion_match_recognize::execution::matching::dedup",
            event = "dedup_without_reachable_aggregates",
            state_id = next_state_id.index();
            "state {next_state_id}: no aggregate symbols reachable, treating as equivalent"
        );
        completed(1)?;
        return Ok(true);
    }

    let equivalent = equivalent_state(completed)?;

    // Nonvolatile unqualified aggregates receive the same row range, so
    // threads at the same state and start should agree.
    if cfg!(debug_assertions) && expect_unqualified_equivalence && !equivalent {
        log::error!(
            target: "datafusion_match_recognize::execution::matching::dedup",
            event = "dedup_validation_failure",
            state_id = next_state_id.index(),
            match_start_row:% = new_start;
            "unqualified aggregates at the same match start should be equivalent: state_id={next_state_id}, match_start={new_start}"
        );
    }

    Ok(equivalent)
}

fn push_indexed_successor(
    candidate: &mut Option<ActiveThread>,
    next_active: &mut Vec<ActiveThread>,
    memory: &mut MemoryReservation,
    index: &mut OverflowIndex,
    keys: OverflowKeys,
) -> Result<()> {
    try_reserve_accounted(next_active, memory, 1, "next")?;
    index.try_reserve_append(keys)?;
    let next_slot = next_active.len();
    next_active.push(
        candidate
            .take()
            .expect("state overflow insertion requires an owned candidate"),
    );
    index.append_reserved(keys, next_slot);
    Ok(())
}

/// Return the slot of an equivalent indexed peer in `next_active`, or preserve
/// the candidate at the end of `next_active` when no peer matches.
#[expect(
    clippy::too_many_arguments,
    reason = "overflow storage, equivalence permission, and accounting are independent"
)]
fn find_equivalent_or_preserve<F: FnMut() -> bool>(
    candidate: &mut Option<ActiveThread>,
    next_active: &mut Vec<ActiveThread>,
    memory: &mut MemoryReservation,
    index: &mut OverflowIndex,
    governor: &mut WorkGovernor,
    supports_value_equivalence: bool,
    deferred_history: bool,
    is_aborted: F,
) -> Result<Option<usize>> {
    let new_state = candidate
        .as_ref()
        .expect("overflow lookup requires an owned candidate");
    let keys = overflow_keys(new_state, supports_value_equivalence, deferred_history);
    if let Some(slot) = find_equivalent_in_overflow(
        new_state,
        keys,
        next_active,
        index,
        governor,
        deferred_history,
        is_aborted,
    )? {
        return Ok(Some(slot));
    }

    push_indexed_successor(candidate, next_active, memory, index, keys)?;
    Ok(None)
}

/// Validate the dedup destination before taking or cloning the source.
/// Memory admission waits until a candidate survives evaluation and dedup.
pub(crate) fn preflight_next_state_insert(
    next_state_id: AutomatonStateId,
    arena: &mut DedupArena<'_>,
) -> Result<()> {
    let next_state_slot = next_state_id.index();
    let generation = arena.next_gen_flags.get(next_state_slot).ok_or_else(|| {
        DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE successor state {next_state_id} is outside the generation arena of length {}",
            arena.next_gen_flags.len()
        ))
    })?;
    let primary_slot = arena.next_primary_slot.get(next_state_slot).ok_or_else(|| {
        DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE successor state {next_state_id} is outside the state arena of length {}",
            arena.next_primary_slot.len()
        ))
    })?;

    if *generation == arena.cur_row_gen {
        let Some(existing) = arena.next_active.get(*primary_slot) else {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE current dedup generation primary slot {} exceeds next_active length {}",
                *primary_slot,
                arena.next_active.len()
            );
        };
        if existing.state_id() != next_state_id {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE current dedup generation primary slot {} holds {} instead of {}",
                *primary_slot,
                existing.state_id(),
                next_state_id
            );
        }
    }
    Ok(())
}

pub(crate) enum StateInsertion {
    Complete,
    VerifyingHistory(PathEquivalenceCheck),
}

/// Zero-allocation resumable lockstep check proving exact deferred-history
/// equivalence after a 64-bit fingerprint match.
#[derive(Debug)]
pub(crate) struct PathEquivalenceCheck {
    next_state_id: AutomatonStateId,
    generation: u32,
    existing_slot: usize,
    candidate_path: Option<PathNodeIndex>,
    existing_path: Option<PathNodeIndex>,
    left: Option<PathNodeIndex>,
    right: Option<PathNodeIndex>,
    checked_depth: bool,
}

impl PathEquivalenceCheck {
    pub(crate) const fn new(
        next_state_id: AutomatonStateId,
        generation: u32,
        existing_slot: usize,
        candidate_path: Option<PathNodeIndex>,
        existing_path: Option<PathNodeIndex>,
    ) -> Self {
        Self {
            next_state_id,
            generation,
            existing_slot,
            candidate_path,
            existing_path,
            left: candidate_path,
            right: existing_path,
            checked_depth: false,
        }
    }

    /// Advance up to one work batch. Returns `Ok(Some(true))` when histories
    /// are equivalent, `Ok(Some(false))` when they diverge (hash collision),
    /// or `Ok(None)` when another resume quantum is needed.
    pub(crate) fn advance(
        &mut self,
        node_arena: &[PathNode],
        history: &DeferredHistoryProjection,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<Option<bool>> {
        for _ in 0..HISTORY_EQUIVALENCE_BATCH_SIZE {
            if self.left == self.right {
                completed(1)?;
                return Ok(Some(true));
            }
            let (Some(left_idx), Some(right_idx)) = (self.left, self.right) else {
                completed(1)?;
                return Ok(Some(false));
            };
            let left_node = node_arena.get(left_idx as usize).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE history check node {left_idx} exceeds arena length {}",
                    node_arena.len()
                ))
            })?;
            let right_node = node_arena.get(right_idx as usize).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE history check node {right_idx} exceeds arena length {}",
                    node_arena.len()
                ))
            })?;
            if !self.checked_depth && left_node.depth != right_node.depth {
                completed(1)?;
                return Ok(Some(false));
            }
            completed(1)?;
            self.checked_depth = true;
            if !history.equivalent_steps(&left_node.step, &right_node.step) {
                return Ok(Some(false));
            }
            self.left = left_node.prev;
            self.right = right_node.prev;
        }
        Ok(None)
    }
}

/// Finds a peer with equivalent aggregate state in the indexed successors of `next_active`.
///
/// The union of both proof buckets preserves first-peer emission order.
/// Deferred fingerprint matches require exact verification before discarding.
/// Neither the hashes nor the index establish equivalence or own states.
#[allow(clippy::too_many_arguments)]
fn find_equivalent_in_overflow<F: FnMut() -> bool>(
    new_state: &ActiveThread,
    keys: OverflowKeys,
    next_active: &[ActiveThread],
    index: &OverflowIndex,
    governor: &mut WorkGovernor,
    deferred_history: bool,
    mut is_aborted: F,
) -> Result<Option<usize>> {
    governor.record_completed(
        new_state
            .primitive_values()
            .map_or(0, |values| values.len())
            .saturating_add(new_state.registers().len())
            .saturating_add(new_state.navigation_words().len())
            .saturating_add(2),
        &mut is_aborted,
    )?;
    for slot in index.candidates(keys) {
        let existing = next_active.get(slot).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE overflow index references missing entry {slot} of {}",
                next_active.len()
            ))
        })?;
        let comparable = existing.state_id() == new_state.state_id()
            && existing.match_start_row() == new_state.match_start_row();
        let equivalent = if comparable {
            deferred_fingerprints_match(new_state, existing, deferred_history)
                && new_state.try_thread_equivalent(
                    existing,
                    keys.values.is_some(),
                    &mut |units| governor.record_completed(units, &mut is_aborted),
                )?
        } else {
            governor.record_completed(1, &mut is_aborted)?;
            false
        };
        if equivalent {
            return Ok(Some(slot));
        }
    }
    Ok(None)
}

fn deferred_fingerprints_match(
    left: &ActiveThread,
    right: &ActiveThread,
    required: bool,
) -> bool {
    !required
        || left.inner().deferred_history_fingerprint
            == right.inner().deferred_history_fingerprint
}

fn history_verification(
    candidate: &ActiveThread,
    existing: &ActiveThread,
    existing_slot: usize,
    generation: u32,
    deferred_history: bool,
) -> StateInsertion {
    if deferred_history && candidate.path() != existing.path() {
        StateInsertion::VerifyingHistory(PathEquivalenceCheck::new(
            candidate.state_id(),
            generation,
            existing_slot,
            candidate.path(),
            existing.path(),
        ))
    } else {
        StateInsertion::Complete
    }
}

impl PatternMatcher {
    /// Insert a successor into the emission-ordered staging arena, discarding
    /// it immediately if an equivalent higher-priority peer is already staged.
    ///
    /// On error, suspension, or discard, `candidate` remains owned by the
    /// caller so it can discard the state or roll back.
    #[inline]
    pub(crate) fn insert_or_update_next_state(
        &self,
        compiled: &CompiledAutomaton,
        candidate: &mut Option<ActiveThread>,
        arena: &mut DedupArena<'_>,
        governor: &mut WorkGovernor,
    ) -> Result<StateInsertion> {
        let new_state = candidate
            .as_ref()
            .expect("state insertion requires an owned candidate");
        let next_state_id = new_state.state_id();
        let next_state_slot = next_state_id.index();
        let match_start = new_state.match_start_row();

        // First time we see this successor on this row — highest-priority thread for this state.
        if arena.next_gen_flags[next_state_slot] != arena.cur_row_gen {
            log::trace!(
                target: "datafusion_match_recognize::execution::matching::dedup",
                event = "state_first_insert",
                state_id = next_state_slot,
                match_start_row:% = match_start;
                "state {next_state_id} first insert: match_start={match_start}"
            );
            try_reserve_accounted(arena.next_active, arena.memory, 1, "next")?;
            let slot = arena.next_active.len();
            arena.next_active.push(
                candidate
                    .take()
                    .expect("first insertion requires an owned candidate"),
            );
            arena.next_gen_flags[next_state_slot] = arena.cur_row_gen;
            arena.next_primary_slot[next_state_slot] = slot;
            return Ok(StateInsertion::Complete);
        }

        // Conflict path: the already-staged primary thread was emitted strictly
        // earlier and therefore strictly outranks `candidate` in SQL:2016 order.
        let is_accepting = compiled.nfa().state(next_state_id).is_accepting();
        let primary_slot = arena.next_primary_slot[next_state_slot];
        let prev_state = arena.next_active.get(primary_slot).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE primary slot {primary_slot} exceeds next_active length {}",
                arena.next_active.len()
            ))
        })?;
        let deferred_history = self
            .program
            .has_reachable_path_sensitive_deferred(compiled, next_state_id);

        // Synchronous checks finish before commit, and accepting states have no
        // reachable deferred checks. Still use the same equivalence authority:
        // different starts (or future history-sensitive peers) must survive.
        let equivalent =
            if deferred_fingerprints_match(new_state, prev_state, deferred_history) {
                check_state_equivalence(
                    new_state.match_start_row(),
                    prev_state.match_start_row(),
                    next_state_id,
                    is_accepting,
                    compiled,
                    self.program.aggregate_symbols_bitmap(),
                    !self.program.has_path_dependent_aggregates()
                        && self.program.supports_value_equivalence(),
                    &mut |units| governor.record_completed(units, || self.is_aborted()),
                    |completed| {
                        new_state.try_thread_equivalent(
                            prev_state,
                            self.program.state_supports_value_equivalence(
                                new_state.primitive_values().is_some()
                                    && prev_state.primitive_values().is_some(),
                            ),
                            completed,
                        )
                    },
                )?
            } else {
                false
            };

        if equivalent {
            return Ok(history_verification(
                new_state,
                prev_state,
                primary_slot,
                arena.cur_row_gen,
                deferred_history,
            ));
        }

        // Non-equivalent thread: search indexed peers in emission order or append.
        let has_primitive_values = new_state.primitive_values().is_some();
        let found_slot = find_equivalent_or_preserve(
            candidate,
            arena.next_active,
            arena.memory,
            arena.overflow_index,
            governor,
            self.program
                .state_supports_value_equivalence(has_primitive_values),
            deferred_history,
            || self.is_aborted(),
        )?;

        if let Some(equiv_slot) = found_slot {
            let new_state = candidate
                .as_ref()
                .expect("equivalent candidate stays owned");
            return Ok(history_verification(
                new_state,
                &arena.next_active[equiv_slot],
                equiv_slot,
                arena.cur_row_gen,
                deferred_history,
            ));
        }
        Ok(StateInsertion::Complete)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_history_equivalence(
        &self,
        compiled: &CompiledAutomaton,
        candidate: &mut Option<ActiveThread>,
        check: &mut PathEquivalenceCheck,
        arena: &mut DedupArena<'_>,
        node_arena: &[PathNode],
        governor: &mut WorkGovernor,
    ) -> Result<bool> {
        if arena.cur_row_gen != check.generation {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE pending dedup generation changed"
            );
        }
        let existing = arena.next_active.get(check.existing_slot).ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "MATCH_RECOGNIZE pending dedup target disappeared"
            )
        })?;
        if existing.path() != check.existing_path
            || existing.state_id() != check.next_state_id
            || candidate.as_ref().map(ActiveThread::path) != Some(check.candidate_path)
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE pending dedup owner changed"
            );
        }
        let history = self.program.deferred_history();
        let Some(equivalent) = check.advance(node_arena, history, &mut |units| {
            governor.record_completed(units, || self.is_aborted())
        })?
        else {
            return Ok(false);
        };
        if !equivalent {
            let state = candidate
                .as_ref()
                .expect("distinct-history candidate stays owned");
            let deferred_history = self
                .program
                .has_reachable_path_sensitive_deferred(compiled, check.next_state_id);
            let keys = overflow_keys(
                state,
                self.program
                    .state_supports_value_equivalence(state.primitive_values().is_some()),
                deferred_history,
            );
            push_indexed_successor(
                candidate,
                arena.next_active,
                arena.memory,
                arena.overflow_index,
                keys,
            )?;
        }
        // When equivalent, `candidate` remains `Some` for the caller to discard.
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DedupArena, OverflowIndex, PathEquivalenceCheck, WorkGovernor,
        find_equivalent_in_overflow, find_equivalent_or_preserve, overflow_keys,
        preflight_next_state_insert,
    };
    use crate::core::{
        AbsoluteRow, AggregateValue, AggregationPositions, LabeledAggregationPositions,
        PositionOffset,
    };
    use crate::execution::deferred::DeferredHistoryProjection;
    use crate::execution::matching::path::{PathNode, PathStep, Sym};
    use crate::execution::matching::row_loop::types::ActiveNFAState;
    use crate::execution::matching::row_loop::types::{
        LabeledPositionTrackingSet, PositionTrackingSet, PrimitiveValueSet,
    };
    use datafusion::common::{DataFusionError, Result};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
    };
    use std::sync::Arc;

    fn sid(index: usize) -> crate::nfa::AutomatonStateId {
        crate::execution::test_support::test_automaton_state_id(index)
    }

    type TestState = crate::execution::matching::row_loop::types::ActiveThread;

    fn copy_state(state: &TestState) -> TestState {
        assert!(state.accumulators.is_none());
        let mut copy = TestState::new(
            state.inner,
            None,
            state.position_tracking.clone(),
            state.labeled_position_tracking.clone(),
            state.primitive_values.clone(),
        );
        copy.navigation = state.navigation.clone();
        copy.register_spill = state.register_spill.clone();
        copy
    }

    fn test_state(state_id: usize, values: &[AggregateValue]) -> TestState {
        TestState {
            navigation: None,
            register_spill: None,
            accumulators: None,
            inner: ActiveNFAState {
                state_id: sid(state_id),
                path: None,
                match_start_row: AbsoluteRow::MAX,
                registers: [0; 16],
                deferred_history_fingerprint: 0,
            },
            position_tracking: None,
            labeled_position_tracking: None,
            primitive_values: Some(PrimitiveValueSet::new(
                values.to_vec().into_boxed_slice(),
            )),
            is_consumed: false,
        }
    }

    fn test_position_history_state(labeled: bool, entries: u64) -> TestState {
        let mut state = test_state(3, &[AggregateValue::UInt64(entries)]);
        if labeled {
            let mut history = LabeledAggregationPositions::new();
            for value in 0..entries {
                history
                    .try_push(PositionOffset::try_new(value).unwrap(), (value % 3) as u16)
                    .unwrap();
            }
            state.labeled_position_tracking = Some(LabeledPositionTrackingSet::new(
                vec![history].into_boxed_slice(),
            ));
        } else {
            let mut history = AggregationPositions::new();
            for value in 0..entries {
                history
                    .try_push(PositionOffset::try_new(value).unwrap())
                    .unwrap();
            }
            state.position_tracking =
                Some(PositionTrackingSet::new(vec![history].into_boxed_slice()));
        }
        state
    }

    #[test]
    fn accepting_dedup_keeps_distinct_starts_and_collapses_verified_same_start() {
        use crate::core::vm::RegisterLayout;
        use crate::core::{NormalizedPattern, Pattern, Symbol};
        use crate::execution::matching::{
            build_test_matcher, test_symbol_programs_with_vm_for_automaton,
        };
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let compiled = Arc::new(
            crate::nfa::CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap(),
        );
        let a = compiled
            .symbols_iter()
            .find_map(|(id, name)| (name == "A").then_some(id))
            .unwrap();
        let matcher = build_test_matcher(
            Arc::new(Schema::new(vec![Field::new(
                "__mr_symbol_a",
                DataType::Boolean,
                false,
            )])),
            pattern,
            Arc::clone(&compiled),
            &crate::config::MatchRecognizeConfig::default(),
            |input| {
                input.symbols.symbol_programs =
                    test_symbol_programs_with_vm_for_automaton(
                        &compiled,
                        &[],
                        &[a],
                        vec![vec![]],
                        RegisterLayout::empty_compact(0),
                    );
            },
        )
        .unwrap();
        assert!(matcher.program.has_reachable_path_sensitive_deferred(
            &compiled,
            compiled.nfa().start_state(),
        ));
        let accepting = compiled
            .nfa()
            .states()
            .enumerate()
            .find(|(_, state)| state.is_accepting())
            .map(|(index, _)| compiled.nfa().state_id(index).unwrap())
            .unwrap();
        assert!(
            !matcher
                .program
                .has_reachable_path_sensitive_deferred(&compiled, accepting)
        );
        for same_start in [false, true] {
            let mut primary = test_state(accepting.index(), &[AggregateValue::UInt64(1)]);
            primary.inner.path = Some(0);
            primary.inner.match_start_row = AbsoluteRow::ZERO;
            primary.inner.deferred_history_fingerprint = 1;
            let mut candidate = copy_state(&primary);
            // Completed checks need no deferred-history proof at an accepting sink.
            candidate.inner.deferred_history_fingerprint = 2;
            candidate.inner.path = Some(1);
            candidate.inner.registers[0] = 42;
            candidate.primitive_values = Some(PrimitiveValueSet::new(
                vec![AggregateValue::UInt64(2)].into_boxed_slice(),
            ));
            if !same_start {
                candidate.inner.match_start_row = AbsoluteRow::new(1);
            }
            let mut candidate = Some(candidate);
            let mut next_active = vec![primary];
            let mut primary_slots = vec![0; compiled.nfa().state_count()];
            let mut flags = vec![1; compiled.nfa().state_count()];
            let mut memory = test_reservation();
            let mut index = OverflowIndex::new(&memory);
            let result = matcher
                .insert_or_update_next_state(
                    &compiled,
                    &mut candidate,
                    &mut DedupArena {
                        next_active: &mut next_active,
                        next_primary_slot: &mut primary_slots,
                        next_gen_flags: &mut flags,
                        cur_row_gen: 1,
                        memory: &mut memory,
                        overflow_index: &mut index,
                    },
                    &mut WorkGovernor::default(),
                )
                .unwrap();
            assert!(matches!(result, super::StateInsertion::Complete));
            assert_eq!(candidate.is_some(), same_start);
            assert_eq!(next_active.len(), if same_start { 1 } else { 2 });
        }
    }

    #[test]
    fn equal_position_histories_require_equal_registers_and_navigation() {
        use crate::core::vm::{
            NavSlotInfo, NavigationKind, NavigationLayout, NavigationUpdate,
            NavigationValueDomain,
        };
        use crate::execution::matching::row_loop::types::PackedNavigationLayout;
        let layout = PackedNavigationLayout::try_new(&NavigationLayout {
            num_nav_slots: 1,
            last_slots: vec![NavSlotInfo {
                symbol_idx: None,
                nav_slot: 0,
                value_idx: 0,
                domain: NavigationValueDomain::Primitive,
            }],
            ..Default::default()
        })
        .unwrap();
        let mut different = test_position_history_state(false, 2);
        different
            .nav_mut(&layout, &test_reservation())
            .unwrap()
            .apply_update(
                NavigationUpdate {
                    kind: NavigationKind::Last,
                    storage_idx: 0,
                    value_idx: 0,
                    first_offset: 0,
                    domain: NavigationValueDomain::Primitive,
                },
                [42, 0],
                false,
            )
            .unwrap();
        let state = test_position_history_state(false, 2);
        let mut peer = test_position_history_state(false, 2);
        for supports_values in [false, true] {
            let equivalent = |peer: &TestState| {
                state
                    .try_thread_equivalent(peer, supports_values, &mut |_| Ok(()))
                    .unwrap()
            };
            assert!(equivalent(&peer));
            peer.navigation = different.navigation.clone();
            assert!(!equivalent(&peer));
            peer.navigation = None;
            peer.registers_mut()[0] = 1;
            assert!(!equivalent(&peer));
            peer.registers_mut()[0] = 0;
        }
    }

    fn test_primitive_history_state(entries: u64) -> TestState {
        let values = (0..entries).map(AggregateValue::UInt64).collect::<Vec<_>>();
        test_state(3, &values)
    }

    fn test_reservation() -> MemoryReservation {
        crate::execution::common::memory::new_unbounded_state_memory().new_empty()
    }

    fn test_index() -> OverflowIndex {
        let memory = crate::execution::common::memory::new_unbounded_state_memory();
        OverflowIndex::new(&memory)
    }

    fn index_for(next_active: &[TestState], deferred_history: bool) -> OverflowIndex {
        let mut index = test_index();
        for (slot, state) in next_active.iter().enumerate() {
            let keys = overflow_keys(state, true, deferred_history);
            index.try_reserve_append(keys).unwrap();
            index.append_reserved(keys, slot);
        }
        index
    }

    fn equivalent_peer(
        candidate: &TestState,
        peers: &[TestState],
        supports_values: bool,
        deferred_history: bool,
    ) -> Option<usize> {
        find_equivalent_in_overflow(
            candidate,
            overflow_keys(candidate, supports_values, deferred_history),
            peers,
            &index_for(peers, deferred_history),
            &mut WorkGovernor::default(),
            deferred_history,
            || false,
        )
        .unwrap()
    }

    #[test]
    fn deferred_fingerprint_collision_requires_exact_history() -> Result<()> {
        let projection = DeferredHistoryProjection {
            all_labels: true,
            ..Default::default()
        };
        let arena = [1, 2, 1].map(|symbol| PathNode {
            step: PathStep {
                row: AbsoluteRow::ZERO,
                sym: Sym::from_index(symbol),
                excluded: false,
            },
            prev: None,
            depth: 0,
        });
        let mut candidate = test_state(0, &[]);
        candidate.inner.path = Some(0);
        candidate.inner.deferred_history_fingerprint = 7;
        let mut different = copy_state(&candidate);
        different.inner.path = Some(1);
        let mut equal = copy_state(&candidate);
        equal.inner.path = Some(2);
        let next_active = [different, equal];
        assert_eq!(
            equivalent_peer(&candidate, &next_active, true, true),
            Some(0)
        );
        for (peer, expected_equivalent) in [(1, false), (2, true)] {
            let mut check = PathEquivalenceCheck::new(sid(0), 1, 0, Some(0), Some(peer));
            let outcome = check.advance(&arena, &projection, &mut |_| Ok(()))?;
            assert_eq!(outcome, Some(expected_equivalent));
        }
        Ok(())
    }

    #[test]
    fn history_depth_mismatch_survives_cancellation_and_retry() -> Result<()> {
        let projection = DeferredHistoryProjection::default();
        let mut arena = [0, 1].map(|depth| PathNode {
            step: PathStep {
                row: AbsoluteRow::ZERO,
                sym: Sym::from_index(1),
                excluded: false,
            },
            prev: None,
            depth,
        });
        // Distinct depths must reject even when every projected step compares equal.
        let mut check = PathEquivalenceCheck::new(sid(0), 1, 0, Some(0), Some(1));
        assert!(
            check
                .advance(&arena, &projection, &mut |_| Err(
                    DataFusionError::Execution("cancelled".into())
                ))
                .is_err()
        );
        assert_eq!(
            check.advance(&arena, &projection, &mut |_| Ok(()))?,
            Some(false)
        );
        arena[1].depth = 0;
        let mut equal = PathEquivalenceCheck::new(sid(0), 1, 0, Some(0), Some(1));
        assert_eq!(
            equal.advance(&arena, &projection, &mut |_| Ok(()))?,
            Some(true)
        );
        Ok(())
    }

    #[test]
    fn path_equivalence_check_resumes_across_batches_and_short_circuits_shared_prefix()
    -> Result<()> {
        let projection = DeferredHistoryProjection {
            all_labels: true,
            ..Default::default()
        };
        let mut arena = Vec::new();
        // Build two 130-step identical paths (exceeding HISTORY_EQUIVALENCE_BATCH_SIZE = 64).
        let mut left = None;
        let mut right = None;
        for row in 0..130_u64 {
            let l_idx = arena.len() as u32;
            arena.push(PathNode {
                step: PathStep {
                    row: AbsoluteRow::new(row),
                    sym: Sym::from_index(1),
                    excluded: false,
                },
                prev: left,
                depth: row as u32,
            });
            left = Some(l_idx);

            let r_idx = arena.len() as u32;
            arena.push(PathNode {
                step: PathStep {
                    row: AbsoluteRow::new(row),
                    sym: Sym::from_index(1),
                    excluded: false,
                },
                prev: right,
                depth: row as u32,
            });
            right = Some(r_idx);
        }
        let mut check = PathEquivalenceCheck::new(sid(0), 1, 0, left, right);
        assert_eq!(check.advance(&arena, &projection, &mut |_| Ok(()))?, None);
        assert_eq!(check.advance(&arena, &projection, &mut |_| Ok(()))?, None);
        assert_eq!(
            check.advance(&arena, &projection, &mut |_| Ok(()))?,
            Some(true)
        );

        // Diverging step at the tip resolves in a single unit of work.
        let tip = arena.len() as u32;
        arena.push(PathNode {
            step: PathStep {
                row: AbsoluteRow::new(130),
                sym: Sym::from_index(2),
                excluded: false,
            },
            prev: right,
            depth: 130,
        });
        let tip_same = arena.len() as u32;
        arena.push(PathNode {
            step: PathStep {
                row: AbsoluteRow::new(130),
                sym: Sym::from_index(1),
                excluded: false,
            },
            prev: left,
            depth: 130,
        });
        let mut work = 0;
        let mut diff_check =
            PathEquivalenceCheck::new(sid(0), 1, 0, Some(tip_same), Some(tip));
        assert_eq!(
            diff_check.advance(&arena, &projection, &mut |u| {
                work += u;
                Ok(())
            })?,
            Some(false)
        );
        assert_eq!(work, 1);
        Ok(())
    }

    #[test]
    fn overflow_equivalence_respects_proof_availability_and_candidate_scope() {
        let value = test_state(3, &[AggregateValue::UInt64(7)]);
        let mut different_start = copy_state(&value);
        different_start.inner.match_start_row = AbsoluteRow::new(100);
        let mut history = copy_state(&value);
        history.inner.deferred_history_fingerprint = 7;
        let mut different_history = copy_state(&history);
        different_history.inner.deferred_history_fingerprint = 9;
        for (candidate, peer, supports_values, deferred_history, expected) in [
            (copy_state(&value), copy_state(&value), false, false, None),
            (
                test_position_history_state(false, 2),
                test_position_history_state(false, 2),
                false,
                false,
                Some(0),
            ),
            (
                copy_state(&history),
                copy_state(&different_history),
                true,
                true,
                None,
            ),
            (history, different_history, true, false, Some(0)),
            (copy_state(&value), different_start, true, false, None),
        ] {
            assert_eq!(
                equivalent_peer(&candidate, &[peer], supports_values, deferred_history),
                expected
            );
        }
    }

    #[test]
    fn overflow_candidates_union_proofs_in_first_peer_order() {
        let candidate = test_position_history_state(false, 1);
        let mut value_peer = test_position_history_state(false, 2);
        value_peer.primitive_values = candidate.primitive_values.clone();
        let mut history_peer = copy_state(&candidate);
        history_peer.primitive_values = Some(PrimitiveValueSet::new(
            vec![AggregateValue::UInt64(99)].into_boxed_slice(),
        ));
        let mut peers = [value_peer, history_peer];
        assert_eq!(equivalent_peer(&candidate, &peers, true, false), Some(0));
        peers.reverse();
        assert_eq!(equivalent_peer(&candidate, &peers, true, false), Some(0));
    }

    #[test]
    fn overflow_value_proof_checks_hash_collisions_signed_zero_and_nan_history() {
        let candidate = test_state(3, &[AggregateValue::UInt64(22)]);
        let peer = test_state(3, &[AggregateValue::UInt64(23)]);
        let keys = overflow_keys(&candidate, true, false);
        let mut collision_index = test_index();
        collision_index.try_reserve_append(keys).unwrap();
        collision_index.append_reserved(keys, 0);
        assert_eq!(
            find_equivalent_in_overflow(
                &candidate,
                keys,
                &[peer],
                &collision_index,
                &mut WorkGovernor::default(),
                false,
                || false
            )
            .unwrap(),
            None
        );
        assert_eq!(
            equivalent_peer(
                &test_state(3, &[AggregateValue::Float64(0.0)]),
                &[test_state(3, &[AggregateValue::Float64(-0.0)])],
                true,
                false
            ),
            Some(0)
        );
        let mut nan = test_position_history_state(false, 1);
        nan.primitive_values = Some(PrimitiveValueSet::new(
            vec![AggregateValue::Float64(f64::NAN)].into_boxed_slice(),
        ));
        for expected in [Some(0), None] {
            assert!(overflow_keys(&nan, true, false).values.is_none());
            assert_eq!(
                equivalent_peer(&nan, &[copy_state(&nan)], true, false),
                expected
            );
            nan.position_tracking = None;
        }
    }

    fn limited_reservation(capacity: usize) -> (Arc<dyn MemoryPool>, MemoryReservation) {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(capacity));
        let reservation = MemoryConsumer::new("state-set-test").register(&pool);
        (pool, reservation)
    }

    #[test]
    fn overflow_lookup_distinguishes_destinations_and_full_width_values() {
        let overflow = [
            test_state(3, &[AggregateValue::UInt64(u64::MAX)]),
            test_state(2, &[AggregateValue::UInt64(u64::MAX)]),
            test_state(3, &[AggregateValue::UInt64(u64::MAX - 1)]),
        ];
        for (destination, value, expected) in [
            (3, u64::MAX, Some(0)),
            (2, u64::MAX, Some(1)),
            (3, u64::MAX - 1, Some(2)),
            (3, 0, None),
        ] {
            assert_eq!(
                equivalent_peer(
                    &test_state(destination, &[AggregateValue::UInt64(value)]),
                    &overflow,
                    true,
                    false
                ),
                expected
            );
        }
    }

    #[test]
    fn overflow_lookup_preserves_candidate_ownership_on_match_and_pool_denial() {
        for equivalent in [true, false] {
            let mut next_active = if equivalent {
                vec![test_state(3, &[AggregateValue::UInt64(7)])]
            } else {
                vec![]
            };
            let mut candidate = Some(test_state(3, &[AggregateValue::UInt64(7)]));
            let (pool, mut reservation) = limited_reservation(0);
            let mut index = index_for(&next_active, false);
            let result = find_equivalent_or_preserve(
                &mut candidate,
                &mut next_active,
                &mut reservation,
                &mut index,
                &mut WorkGovernor::default(),
                true,
                false,
                || false,
            );
            if equivalent {
                assert_eq!(result.unwrap(), Some(0));
                assert_eq!(next_active.len(), 1);
            } else {
                assert!(matches!(
                    result.unwrap_err(),
                    DataFusionError::ResourcesExhausted(_)
                ));
                assert!(next_active.is_empty());
            }
            assert_eq!(
                candidate
                    .as_ref()
                    .unwrap()
                    .primitive_values()
                    .unwrap()
                    .as_slice(),
                &[AggregateValue::UInt64(7)]
            );
            assert_eq!(reservation.size(), 0);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn overflow_abort_poll_accumulates_across_short_lookups_without_mutation() {
        let mut next_active = (0..3_u64)
            .map(|value| test_state(3, &[AggregateValue::UInt64(value)]))
            .collect::<Vec<_>>();
        let mut reservation = test_reservation();
        let mut index = index_for(&next_active, false);
        let mut governor = WorkGovernor::default();

        assert_eq!(
            find_equivalent_in_overflow(
                &test_state(3, &[AggregateValue::UInt64(2)]),
                overflow_keys(&test_state(3, &[AggregateValue::UInt64(2)]), true, false),
                &next_active,
                &index,
                &mut governor,
                false,
                || false,
            )
            .unwrap(),
            Some(2)
        );

        let before_len = next_active.len();
        let before_capacity = next_active.capacity();
        let before_reservation = reservation.size();
        let before_index_bytes = index.retained_bytes();
        let mut candidate = Some(test_state(3, &[AggregateValue::UInt64(2)]));
        let mut lookups = 0;
        let error = (0..crate::config::DEFAULT_CANCELLATION_POLL_INTERVAL)
            .find_map(|_| {
                lookups += 1;
                match find_equivalent_or_preserve(
                    &mut candidate,
                    &mut next_active,
                    &mut reservation,
                    &mut index,
                    &mut governor,
                    true,
                    false,
                    || true,
                ) {
                    Ok(found) => {
                        assert_eq!(found, Some(2));
                        None
                    }
                    Err(error) => Some(error),
                }
            })
            .expect("short indexed lookups must cumulatively poll the abort signal");

        assert!(matches!(error, DataFusionError::Internal(_)));
        assert!(error.to_string().contains("cancelled"));
        assert!(lookups > 1);
        assert!(candidate.is_some());
        assert_eq!(next_active.len(), before_len);
        assert_eq!(next_active.capacity(), before_capacity);
        assert_eq!(reservation.size(), before_reservation);
        assert_eq!(index.retained_bytes(), before_index_bytes);
    }

    fn assert_single_peer_comparison_can_cancel(make_state: impl Fn() -> TestState) {
        let mut next_active = vec![make_state()];
        let candidate = make_state();
        let mut reservation = test_reservation();
        let mut index = index_for(&next_active, false);

        assert_eq!(
            find_equivalent_in_overflow(
                &candidate,
                overflow_keys(&candidate, true, false),
                &next_active,
                &index,
                &mut WorkGovernor::default(),
                false,
                || false,
            )
            .unwrap(),
            Some(0)
        );

        let before_len = next_active.len();
        let before_capacity = next_active.capacity();
        let before_reservation = reservation.size();
        let before_index_bytes = index.retained_bytes();
        let mut candidate = Some(candidate);
        let error = find_equivalent_or_preserve(
            &mut candidate,
            &mut next_active,
            &mut reservation,
            &mut index,
            &mut WorkGovernor::default(),
            true,
            false,
            || true,
        )
        .expect_err("one long exact comparison must poll the abort signal");

        assert!(matches!(error, DataFusionError::Internal(_)));
        assert!(error.to_string().contains("cancelled"));
        assert!(candidate.is_some());
        assert_eq!(next_active.len(), before_len);
        assert_eq!(next_active.capacity(), before_capacity);
        assert_eq!(reservation.size(), before_reservation);
        assert_eq!(index.retained_bytes(), before_index_bytes);
    }

    #[test]
    fn long_single_peer_equivalence_is_cancellable_without_publication() {
        assert_single_peer_comparison_can_cancel(|| {
            test_position_history_state(false, 300)
        });
        assert_single_peer_comparison_can_cancel(|| {
            test_position_history_state(true, 300)
        });
        assert_single_peer_comparison_can_cancel(|| test_primitive_history_state(300));
    }

    #[test]
    fn preflight_checks_generation_without_allocating() {
        for (present, generation, valid) in
            [(false, 1, false), (false, 0, true), (true, 1, true)]
        {
            let mut next_active = if present {
                vec![test_state(0, &[AggregateValue::UInt64(1)])]
            } else {
                Vec::new()
            };
            let mut primary_slots = vec![0usize];
            let mut flags = vec![generation];
            let (pool, mut reservation) = limited_reservation(0);
            let mut index = OverflowIndex::new(&reservation);
            let result = preflight_next_state_insert(
                sid(0),
                &mut DedupArena {
                    next_active: &mut next_active,
                    next_primary_slot: &mut primary_slots,
                    next_gen_flags: &mut flags,
                    cur_row_gen: 1,
                    memory: &mut reservation,
                    overflow_index: &mut index,
                },
            );
            if valid {
                result.unwrap();
            } else {
                assert!(matches!(result, Err(DataFusionError::Internal(_))));
            }
            assert_eq!(flags, [generation]);
            assert!(index.is_empty());
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn overflow_preserves_growth_and_cross_destination_order() {
        let encounters = [(3, 10), (9, 20), (3, 11), (5, 30), (9, 21), (3, 12)];
        // Accounted growth starts at one slot and doubles; five entries cross the four-slot boundary.
        let grown = (0..5).map(|value| (3, value as u64)).collect::<Vec<_>>();
        for encounters in [&encounters[..], &grown] {
            let mut next_active = Vec::new();
            let mut reservation = test_reservation();
            let mut index = test_index();
            let mut governor = WorkGovernor::default();
            for &(destination, value) in encounters {
                let mut candidate =
                    Some(test_state(destination, &[AggregateValue::UInt64(value)]));
                assert_eq!(
                    find_equivalent_or_preserve(
                        &mut candidate,
                        &mut next_active,
                        &mut reservation,
                        &mut index,
                        &mut governor,
                        true,
                        false,
                        || false
                    )
                    .unwrap(),
                    None
                );
                assert!(candidate.is_none());
            }
            assert_eq!(
                next_active
                    .iter()
                    .map(|state| (
                        state.state_id().index(),
                        state.primitive_values().unwrap().as_slice()[0]
                    ))
                    .collect::<Vec<_>>(),
                encounters
                    .iter()
                    .map(|&(destination, value)| (
                        destination,
                        AggregateValue::UInt64(value)
                    ))
                    .collect::<Vec<_>>()
            );
        }
    }
}
