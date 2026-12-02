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

//! Computes row-dependent possessive NFA epsilon closures.
//!
//! Ordinary and anchor-aware closures are precomputed in the compiled automaton. Only
//! possessive exit pruning still depends on row-local symbol results.

use crate::core::SymbolId;
use crate::execution::common::memory::try_reserve_accounted;
use crate::nfa::{AutomatonStateId, CompiledAutomaton};
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;

/// Visited-mark counter for the closure bitmap, so rows need not clear it.
///
/// Zero is the "unvisited" sentinel, so the counter starts at 1 and clears the
/// bitmap when it wraps. No `Default` impl: a zero generation would alias it.
#[derive(Debug)]
pub(crate) struct Generation {
    value: u32,
}

impl Generation {
    #[inline]
    fn new() -> Self {
        Self { value: 1 }
    }

    #[inline]
    pub(crate) fn current(&self) -> u32 {
        self.value
    }

    #[inline]
    pub(crate) fn advance(&mut self, visited: &mut [u32]) {
        self.value = self.value.wrapping_add(1);
        if self.value == 0 {
            visited.fill(0);
            self.value = 1;
        }
    }
}

const PRUNED_ACCEPT_BIT: usize = 1usize << (usize::BITS - 1);
const FINISH_BIT: usize = 1usize << (usize::BITS - 2);
const FRAME_BITS: usize = PRUNED_ACCEPT_BIT | FINISH_BIT;

/// Compact DFS stack frame sharing the exact byte width of [`AutomatonStateId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct ClosureStackEntry(usize);

impl ClosureStackEntry {
    #[inline]
    pub(crate) fn state(id: AutomatonStateId) -> Self {
        debug_assert_eq!(id.index() & FRAME_BITS, 0);
        Self(id.index())
    }

    #[inline]
    fn pruned_accept(id: AutomatonStateId) -> Self {
        debug_assert_eq!(id.index() & FRAME_BITS, 0);
        Self(id.index() | PRUNED_ACCEPT_BIT)
    }

    #[inline]
    fn finish(id: AutomatonStateId) -> Self {
        debug_assert_eq!(id.index() & FRAME_BITS, 0);
        Self(id.index() | FINISH_BIT)
    }

    #[inline]
    fn is_finish(self) -> bool {
        self.0 & FINISH_BIT != 0
    }

    #[inline]
    fn is_pruned_accept(self) -> bool {
        self.0 & PRUNED_ACCEPT_BIT != 0
    }

    #[inline]
    fn state_index(self) -> usize {
        self.0 & !FRAME_BITS
    }
}

/// Owns closure output, visited marks and stack together with their shared pool lease.
#[derive(Debug)]
pub(crate) struct EpsilonClosureScratch {
    pub(crate) tmp: Vec<AutomatonStateId>,
    /// Published identity of the closure currently stored in `tmp`.
    pub(crate) tmp_generation: u32,
    /// First accepting outcome in DFS SQL:2016 preference order: `(tmp_offset, accepting_state)`.
    /// Retains the unpruned accepting rank even when a possessive control prunes
    /// consuming exits from the same split.
    pub(crate) first_accepting: Option<(usize, AutomatonStateId)>,
    pub(crate) stack: Vec<ClosureStackEntry>,
    pub(crate) visited: Vec<u32>,
    finished: Vec<u32>,
    /// Active DFS depth, valid only when `visited` has the current generation.
    /// A nullable loop end can be entered again before its first visit finishes.
    on_stack: Vec<usize>,
    pub(crate) generation: Generation,
    // Drop scratch vectors before releasing their shared reservation.
    memory: MemoryReservation,
}

impl EpsilonClosureScratch {
    pub(crate) fn new(memory: &MemoryReservation) -> Self {
        Self {
            tmp: Vec::new(),
            tmp_generation: 0,
            first_accepting: None,
            stack: Vec::new(),
            visited: Vec::new(),
            finished: Vec::new(),
            on_stack: Vec::new(),
            generation: Generation::new(),
            memory: memory.new_empty(),
        }
    }

    pub(crate) fn reserve_visited(&mut self, n_states: usize) -> Result<()> {
        if self.visited.len() < n_states {
            let additional = n_states - self.visited.len();
            try_reserve_accounted(
                &mut self.visited,
                &self.memory,
                additional,
                "traversal visited state",
            )?;
            self.visited.resize(n_states, 0);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn reserved_bytes(&self) -> usize {
        let allocated = self.tmp.capacity() * size_of::<AutomatonStateId>()
            + self.stack.capacity() * size_of::<ClosureStackEntry>()
            + self.visited.capacity() * size_of::<u32>()
            + self.finished.capacity() * size_of::<u32>()
            + self.on_stack.capacity() * size_of::<usize>();
        assert_eq!(self.memory.size(), allocated);
        self.memory.size()
    }

    pub(crate) fn reset(&mut self) {
        self.tmp.clear();
        self.tmp_generation = 0;
        self.first_accepting = None;
        self.stack.clear();
    }

    pub(crate) fn reset_partition_generation(&mut self) {
        self.visited.fill(0);
        self.finished.fill(0);
        self.on_stack.fill(0);
        self.generation = Generation::new();
    }

    /// Compute unconditional epsilon closure with possessive-exit pruning.
    ///
    /// Emits states in DFS SQL:2016 lexical preference order (matching
    /// [`CompiledAutomaton`]'s precomputed dispatch closures) and records the
    /// exact offset of the first reachable accepting state.
    pub(crate) fn compute(
        &mut self,
        compiled: &CompiledAutomaton,
        state_id: AutomatonStateId,
        matched_bitmap: u64,
        matched_symbols: &[SymbolId],
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        self.reserve_visited(compiled.nfa().state_count())?;
        let Self {
            tmp: out,
            first_accepting,
            stack,
            visited,
            finished,
            on_stack,
            generation: epsilon_gen,
            memory,
            ..
        } = self;
        out.clear();
        *first_accepting = None;
        stack.clear();
        let generation = epsilon_gen.current();
        let loop_back_edges = compiled.loop_back_edges();
        let result = (|| {
            // Reserve the first output and stack slots before the DFS marks.
            // All buffers retain their capacity across calls.
            try_reserve_accounted(stack, memory, 1, "possessive closure stack")?;
            try_reserve_accounted(out, memory, 1, "possessive closure output")?;
            let n_states = compiled.nfa().state_count();
            if finished.len() < n_states {
                let additional = n_states - finished.len();
                try_reserve_accounted(
                    finished,
                    memory,
                    additional,
                    "traversal finished state",
                )?;
                finished.resize(n_states, 0);
            }
            if on_stack.len() < n_states {
                let additional = n_states - on_stack.len();
                try_reserve_accounted(
                    on_stack,
                    memory,
                    additional,
                    "traversal stack depth",
                )?;
                on_stack.resize(n_states, 0);
            }
            stack.push(ClosureStackEntry::state(state_id));
            while let Some(entry) = stack.pop() {
                if entry.is_finish() {
                    let slot = entry.state_index();
                    on_stack[slot] -= 1;
                    finished[slot] = generation;
                    completed(1)?;
                    continue;
                }
                if entry.is_pruned_accept() {
                    if first_accepting.is_none() {
                        let acc = compiled
                            .nfa()
                            .state_id(entry.state_index())
                            .expect("pruned accepting state is sealed");
                        *first_accepting = Some((out.len(), acc));
                    }
                    completed(1)?;
                    continue;
                }
                let sid = compiled
                    .nfa()
                    .state_id(entry.state_index())
                    .expect("closure state is sealed");
                let slot = sid.index();
                // Match ClosureTraversal::visit_closure: ordinary nullable loop
                // ends may re-enter while active so their zero-row exits precede
                // pending consuming branches. Possessive ends cannot do so.
                if finished[slot] == generation
                    || (loop_back_edges[slot].is_possessive()
                        && visited[slot] == generation
                        && on_stack[slot] > 0)
                {
                    completed(1)?;
                    continue;
                }
                if visited[slot] != generation {
                    visited[slot] = generation;
                    on_stack[slot] = 0;
                    if first_accepting.is_none()
                        && compiled.nfa().state(sid).is_accepting()
                    {
                        *first_accepting = Some((out.len(), sid));
                    }
                    push_accounted(out, memory, sid, "possessive closure output")?;
                }
                completed(1)?;
                on_stack[slot] += 1;
                push_accounted(
                    stack,
                    memory,
                    ClosureStackEntry::finish(sid),
                    "possessive closure stack",
                )?;

                // Push in reverse so the LIFO stack visits preferred edges first.
                for transition in
                    compiled.nfa().state(sid).epsilon_transitions().iter().rev()
                {
                    let dst = transition.target();
                    if transition.predicate().is_none()
                        && !(loop_back_edges[slot].is_back_edge_to(dst.index())
                            && visited[dst.index()] == generation
                            && on_stack[dst.index()] > 0)
                        && finished[dst.index()] != generation
                    {
                        if should_prune_possessive_exit(
                            compiled,
                            sid,
                            dst,
                            matched_bitmap,
                            matched_symbols,
                            completed,
                        )? {
                            if let Some(acc) = compiled
                                .unconditional_first_accepting_state()[dst.index()]
                            {
                                push_accounted(
                                    stack,
                                    memory,
                                    ClosureStackEntry::pruned_accept(acc),
                                    "possessive closure stack",
                                )?;
                            }
                        } else {
                            push_accounted(
                                stack,
                                memory,
                                ClosureStackEntry::state(dst),
                                "possessive closure stack",
                            )?;
                        }
                    }
                    completed(1)?;
                }
            }
            Ok(())
        })();

        // Advance even when a callback stops the traversal. Stale stack depths
        // are ignored through visited's generation; finished marks must also be
        // cleared when that generation wraps.
        epsilon_gen.advance(visited);
        if epsilon_gen.current() == 1 {
            finished.fill(0);
        }
        self.tmp_generation = self.generation.current();
        result
    }
}

#[inline]
fn push_accounted<T>(
    states: &mut Vec<T>,
    memory: &mut MemoryReservation,
    value: T,
    label: &str,
) -> Result<()> {
    if states.len() == states.capacity() {
        try_reserve_accounted(states, memory, 1, label)?;
    }
    states.push(value);
    Ok(())
}

#[inline]
fn should_prune_possessive_exit(
    compiled: &CompiledAutomaton,
    from_state: AutomatonStateId,
    dst_state: AutomatonStateId,
    matched_bitmap: u64,
    matched_symbols: &[SymbolId],
    completed: &mut impl FnMut(usize) -> Result<()>,
) -> Result<bool> {
    let Some(from_state) = compiled.nfa().get_state(from_state) else {
        return Ok(false);
    };
    let controls = from_state.possessive_transition_controls();
    if controls.is_empty() {
        return Ok(false);
    }

    for control in controls {
        if control.exit_state() != dst_state {
            continue;
        }
        let bitmaps = compiled.unconditional_closure_transition_bitmap();
        let continue_bitmap = bitmaps[control.continue_state().index()];
        let exit_bitmap = bitmaps[control.exit_state().index()];
        let mut continue_matches = (continue_bitmap & matched_bitmap) != 0;
        let mut exit_matches = (exit_bitmap & matched_bitmap) != 0;

        // Shared-symbol competition retains internal possessive behavior like
        // `A++ A`; a distinct-symbol exit must remain viable.
        if (continue_bitmap & exit_bitmap & matched_bitmap) != 0 {
            return Ok(true);
        }
        if compiled.num_symbols() > 64 {
            // Bitmaps cover the low slots exactly. Complete membership from
            // sealed transitions only for symbols the bitmap cannot represent.
            for &symbol in matched_symbols.iter().filter(|symbol| symbol.index() >= 64) {
                let can_continue = closure_has_symbol(
                    compiled,
                    control.continue_state(),
                    symbol,
                    completed,
                )?;
                let can_exit = closure_has_symbol(
                    compiled,
                    control.exit_state(),
                    symbol,
                    completed,
                )?;
                if can_continue && can_exit {
                    return Ok(true);
                }
                continue_matches |= can_continue;
                exit_matches |= can_exit;
            }
        }
        if continue_matches && !exit_matches {
            return Ok(true);
        }
    }
    Ok(false)
}

fn closure_has_symbol(
    compiled: &CompiledAutomaton,
    state: AutomatonStateId,
    symbol: SymbolId,
    completed: &mut impl FnMut(usize) -> Result<()>,
) -> Result<bool> {
    for &source in compiled.nfa().state(state).unconditional_dispatch() {
        completed(1)?;
        if !compiled.nfa().state(source).transitions(symbol).is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod closure_order_tests {
    use super::*;
    use crate::core::{NormalizedPattern, Pattern, RepetitionQuantifier, Symbol};
    use crate::execution::common::memory::new_unbounded_state_memory;
    use datafusion::common::DataFusionError;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::sync::Arc;

    fn named(name: &str) -> Pattern {
        Pattern::Symbol(Symbol::Named(name.into()))
    }

    fn rep(pattern: Pattern, quantifier: RepetitionQuantifier) -> Pattern {
        Pattern::Repetition(Box::new(pattern), quantifier)
    }

    fn possessive_nullable_patterns() -> [CompiledAutomaton; 2] {
        use RepetitionQuantifier::*;

        // The prefixes are the optimizer-promoted forms of
        // X* (A | B??)+ and A+ (B??)+ C | E??, respectively.
        let patterns = [
            Pattern::Concat(vec![
                rep(named("X"), ZeroOrMorePossessive),
                rep(
                    Pattern::Alternation(vec![
                        named("A"),
                        rep(named("B"), AtMostOneReluctant),
                    ]),
                    OneOrMore,
                ),
            ]),
            Pattern::Alternation(vec![
                Pattern::Concat(vec![
                    rep(named("A"), OneOrMorePossessive),
                    rep(rep(named("B"), AtMostOneReluctant), OneOrMore),
                    named("C"),
                ]),
                rep(named("E"), AtMostOneReluctant),
            ]),
        ];
        patterns.map(|pattern| {
            let compiled = CompiledAutomaton::compile(
                &NormalizedPattern::Ast(pattern),
                &["X".into(), "A".into(), "B".into(), "C".into(), "E".into()],
            )
            .unwrap();
            assert!(
                compiled
                    .nfa()
                    .states()
                    .any(|state| !state.possessive_transition_controls().is_empty())
            );
            compiled
        })
    }

    fn target_after_symbol(compiled: &CompiledAutomaton, name: &str) -> AutomatonStateId {
        let symbol = compiled
            .symbols_iter()
            .find_map(|(id, symbol_name)| (symbol_name == name).then_some(id))
            .unwrap();
        compiled
            .nfa()
            .states()
            .find_map(|state| state.transitions(symbol).first().copied())
            .unwrap()
    }

    pub(crate) fn runtime_outcomes(
        compiled: &CompiledAutomaton,
        scratch: &EpsilonClosureScratch,
    ) -> Vec<String> {
        let mut outcomes = Vec::new();
        for (offset, &id) in scratch.tmp.iter().enumerate() {
            if scratch
                .first_accepting
                .is_some_and(|(rank, _)| rank == offset)
            {
                outcomes.push("accept".into());
            }
            for (symbol, targets) in compiled.nfa().state(id).transition_rows() {
                if !targets.is_empty() {
                    outcomes
                        .push(compiled.id_to_symbol()[symbol.index()].clone().unwrap());
                }
            }
        }
        outcomes
    }

    pub(crate) fn assert_unpruned_closures_match(compiled: &CompiledAutomaton) {
        let mut scratch = EpsilonClosureScratch::new(&new_unbounded_state_memory());
        // Reuse the same scratch for every root, including internal loop states.
        // The second pass must not allocate once these closures are warmed up.
        let mut warmed_bytes = None;
        for _ in 0..2 {
            for index in 0..compiled.nfa().state_count() {
                let root = compiled.nfa().state_id(index).unwrap();
                scratch
                    .compute(compiled, root, 0, &[], &mut |_| Ok(()))
                    .unwrap();
                let dispatch: Vec<_> = scratch
                    .tmp
                    .iter()
                    .copied()
                    .filter(|&id| {
                        compiled
                            .nfa()
                            .state(id)
                            .transition_rows()
                            .any(|(_, targets)| !targets.is_empty())
                    })
                    .collect();
                assert_eq!(
                    dispatch,
                    compiled.nfa().state(root).unconditional_dispatch(),
                    "root {index}"
                );
                let accepting_rank =
                    scratch.first_accepting.map(|(offset, accepting)| {
                        assert_eq!(scratch.tmp[offset], accepting);
                        assert_eq!(
                            Some(accepting),
                            compiled.unconditional_first_accepting_state()[index]
                        );
                        scratch.tmp[..offset]
                            .iter()
                            .filter(|&&id| {
                                compiled
                                    .nfa()
                                    .state(id)
                                    .transition_rows()
                                    .any(|(_, targets)| !targets.is_empty())
                            })
                            .count()
                    });
                assert_eq!(
                    accepting_rank,
                    compiled.accepting_preference_rank(root, None),
                    "root {index}"
                );
                assert!(scratch.on_stack.iter().all(|&depth| depth == 0));
            }
            let bytes = scratch.reserved_bytes();
            if let Some(warmed_bytes) = warmed_bytes {
                assert_eq!(bytes, warmed_bytes);
            }
            warmed_bytes = Some(bytes);
        }
    }

    #[test]
    fn possessive_prefix_preserves_nullable_loop_exit_precedence() {
        let [nullable_alternation, nullable_optional] = possessive_nullable_patterns();
        for (compiled, expected) in [
            (&nullable_alternation, vec!["A", "accept", "B"]),
            (&nullable_optional, vec!["C", "B"]),
        ] {
            assert_unpruned_closures_match(compiled);
            let after_b = target_after_symbol(compiled, "B");
            let mut scratch = EpsilonClosureScratch::new(&new_unbounded_state_memory());
            scratch
                .compute(compiled, after_b, 0, &[], &mut |_| Ok(()))
                .unwrap();
            assert_eq!(runtime_outcomes(compiled, &scratch), expected);
        }
    }

    #[test]
    fn nullable_closure_recovers_from_each_callback_error_and_generation_wrap() {
        for compiled in possessive_nullable_patterns() {
            let root = target_after_symbol(&compiled, "B");
            let memory = new_unbounded_state_memory();
            let mut scratch = EpsilonClosureScratch::new(&memory);
            let mut calls = 0;
            scratch
                .compute(&compiled, root, 0, &[], &mut |_| {
                    calls += 1;
                    Ok(())
                })
                .unwrap();
            let expected = scratch.tmp.clone();
            let expected_accepting = scratch.first_accepting;
            for stop in 0..calls {
                let mut current = 0;
                scratch
                    .compute(&compiled, root, 0, &[], &mut |_| {
                        if current == stop {
                            return Err(DataFusionError::Execution("stop".into()));
                        }
                        current += 1;
                        Ok(())
                    })
                    .unwrap_err();
                scratch
                    .compute(&compiled, root, 0, &[], &mut |_| Ok(()))
                    .unwrap();
                assert_eq!(scratch.tmp, expected);
                assert_eq!(scratch.first_accepting, expected_accepting);
            }
            scratch.generation.value = u32::MAX;
            // Stale generation-one finished marks must be cleared on wrap.
            scratch.finished.fill(1);
            for _ in 0..2 {
                scratch
                    .compute(&compiled, root, 0, &[], &mut |_| Ok(()))
                    .unwrap();
                assert_eq!(scratch.tmp, expected);
                assert_eq!(scratch.first_accepting, expected_accepting);
            }
            scratch.reset_partition_generation();
            scratch
                .compute(&compiled, root, 0, &[], &mut |_| Ok(()))
                .unwrap();
            assert_eq!(scratch.tmp, expected);
            scratch.reserved_bytes();
        }
    }

    #[test]
    fn nullable_closure_accounts_for_dfs_marks_on_pool_denial() {
        let [compiled, _] = possessive_nullable_patterns();
        let marks_bytes = compiled.nfa().state_count() * size_of::<u32>();
        let initial_bytes =
            marks_bytes + size_of::<ClosureStackEntry>() + size_of::<AutomatonStateId>();
        for (capacity, denied_storage) in [
            (initial_bytes, "traversal finished state"),
            (initial_bytes + marks_bytes, "traversal stack depth"),
        ] {
            let pool = Arc::new(GreedyMemoryPool::new(capacity));
            let memory = MemoryConsumer::new("nullable-closure-test")
                .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
            let mut scratch = EpsilonClosureScratch::new(&memory);
            let error = scratch
                .compute(&compiled, compiled.nfa().start_state(), 0, &[], &mut |_| {
                    Ok(())
                })
                .unwrap_err();
            assert!(
                matches!(error, DataFusionError::ResourcesExhausted(ref message) if message.contains(denied_storage))
            );
            assert_eq!(scratch.reserved_bytes(), capacity);
            assert_eq!(pool.reserved(), capacity);
            drop(scratch);
            assert_eq!(pool.reserved(), 0);
        }
    }
}
