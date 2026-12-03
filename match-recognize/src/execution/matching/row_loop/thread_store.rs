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

//! Thread-store containers for active/staged thread state.

use crate::core::AbsoluteRow;
use crate::execution::common::memory::try_reserve_accounted;
use crate::execution::matching::dedup::OverflowIndex;
use crate::execution::matching::graph::path_nodes::PathNodeArena;
use crate::execution::matching::row_loop::state::{
    ActiveContainerGeneration, ActiveTier,
};
use crate::execution::matching::row_loop::transition_kernel::PendingTransition;
use crate::execution::matching::row_loop::types::ActiveThread;
#[cfg(test)]
use crate::execution::matching::state_set::overflow_keys;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use std::sync::Arc;

/// State buffers for one selected execution tier.
pub(crate) struct ThreadBuffers {
    pub(crate) tier: ActiveTier,
    pub(crate) pending_transition: Option<PendingTransition>,
    pub(crate) active: Vec<ActiveThread>,
    /// Emission-ordered staged successors for the next row.
    pub(crate) next_active: Vec<ActiveThread>,
    /// Index into `next_active` of the first (highest-priority) staged thread
    /// per state ID for the active row generation.
    pub(crate) next_primary_slot: Vec<usize>,
    pub(crate) overflow_index: OverflowIndex,
    pub(crate) memory: MemoryReservation,
}

impl ThreadBuffers {
    fn new(
        n_states: usize,
        memory: &MemoryReservation,
        tier: ActiveTier,
    ) -> Result<Self> {
        let tier_memory = memory.new_empty();
        let mut active = Vec::new();
        // A fresh candidate publishes one seed before fallible row growth.
        try_reserve_accounted(&mut active, &tier_memory, 1, "active")?;
        let mut next_primary_slot = Vec::new();
        try_reserve_accounted(&mut next_primary_slot, &tier_memory, n_states, "next")?;
        next_primary_slot.resize(n_states, 0);
        Ok(Self {
            tier,
            pending_transition: None,
            active,
            next_active: Vec::new(),
            next_primary_slot,
            overflow_index: OverflowIndex::new(memory),
            memory: tier_memory,
        })
    }

    fn ensure_capacity(&mut self, n_states: usize) -> Result<()> {
        if self.next_primary_slot.len() < n_states {
            let additional = n_states - self.next_primary_slot.len();
            try_reserve_accounted(
                &mut self.next_primary_slot,
                &self.memory,
                additional,
                "next",
            )?;
            self.next_primary_slot.resize(n_states, 0);
        }
        Ok(())
    }

    fn min_match_start_row(&self) -> Option<AbsoluteRow> {
        self.active
            .iter()
            .chain(self.next_active.iter())
            .chain(
                self.pending_transition
                    .iter()
                    .filter_map(|pending| pending.candidate.as_ref()),
            )
            .map(|state| state.inner().match_start_row)
            .min()
    }

    fn discard_scan(&mut self) {
        self.pending_transition = None;
        self.active.clear();
        self.next_active.clear();
        // Keep the accounted seed slot available for the next candidate.
        if self.active.capacity() == 0 && self.next_active.capacity() > 0 {
            std::mem::swap(&mut self.active, &mut self.next_active);
        }
        self.overflow_index.reset();
    }
}

/// Owns the selected tier's active threads, staged successors, path nodes, and
/// navigation state for one scan context.
pub(crate) struct ThreadStore {
    /// The sole active/next thread buffers allocated for this scan.
    pub(crate) buffers: Option<ThreadBuffers>,

    /// Monotonic generation incremented on every wholesale replacement of the active vector.
    pub(crate) active_generation: ActiveContainerGeneration,

    // Generation flags
    pub(crate) next_gen_flags: Vec<u32>,
    pub(crate) cur_gen: u32,

    pub(crate) node_arena: PathNodeArena,
    position_history_bytes: usize,
    memory: MemoryReservation,
}

impl ThreadStore {
    #[cfg(test)]
    pub(crate) fn new(n_states: usize) -> Self {
        Self::try_new_with_state_memory(
            n_states,
            super::state_growth::new_unbounded_state_memory(),
        )
        .unwrap()
    }

    pub(crate) fn try_new_with_state_memory(
        n_states: usize,
        state_memory: Arc<MemoryReservation>,
    ) -> Result<Self> {
        let mut store = Self {
            buffers: None,
            active_generation: ActiveContainerGeneration::default(),

            next_gen_flags: Vec::new(),
            cur_gen: 1,

            node_arena: PathNodeArena::new(&state_memory),
            position_history_bytes: 0,
            memory: state_memory.new_empty(),
        };
        store.ensure_capacity(n_states)?;
        Ok(store)
    }

    /// Select the program's tier. Repeated calls for the same tier preserve
    /// capacity, and a failed replacement leaves the current tier intact.
    pub(crate) fn select_tier(
        &mut self,
        tier: ActiveTier,
        n_states: usize,
    ) -> Result<()> {
        if self.buffers.as_ref().map(|buffers| buffers.tier) != Some(tier) {
            let replacement = ThreadBuffers::new(n_states, &self.memory, tier)?;
            self.buffers = Some(replacement);
        } else {
            self.buffers
                .as_mut()
                .expect("selected buffers")
                .ensure_capacity(n_states)?;
        }
        Ok(())
    }

    pub(crate) fn state_memory(&self) -> &MemoryReservation {
        &self.memory
    }

    pub(crate) fn grow_position_history_memory(&mut self, target: usize) -> Result<()> {
        if target > self.position_history_bytes {
            self.memory.try_grow(target - self.position_history_bytes)?;
            self.position_history_bytes = target;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn position_history_bytes(&self) -> usize {
        self.position_history_bytes
    }

    pub(crate) fn selected_tier(&self) -> Option<ActiveTier> {
        self.buffers.as_ref().map(|buffers| buffers.tier)
    }

    pub(crate) fn ensure_capacity(&mut self, n_states: usize) -> Result<()> {
        if self.next_gen_flags.len() < n_states {
            let additional = n_states - self.next_gen_flags.len();
            try_reserve_accounted(
                &mut self.next_gen_flags,
                &self.memory,
                additional,
                "next state generation flags",
            )?;
            self.next_gen_flags.resize(n_states, 0);
        }
        Ok(())
    }

    /// Returns whether the currently active tier has any active states.
    #[inline]
    pub(crate) fn has_active_states_for_tier(&self) -> bool {
        self.buffers
            .as_ref()
            .is_some_and(|buffers| !buffers.active.is_empty())
    }

    #[cfg(test)]
    pub(crate) fn navigation_frame_count(&self) -> usize {
        self.buffers.as_ref().map_or(0, |buffers| {
            buffers
                .active
                .iter()
                .chain(&buffers.next_active)
                .chain(
                    buffers
                        .pending_transition
                        .iter()
                        .filter_map(|pending| pending.candidate.as_ref()),
                )
                .filter(|state| state.navigation.is_some())
                .count()
        })
    }

    /// Returns in constant time whether any active, staged, or pending state
    /// can still affect selection.
    #[inline]
    pub(crate) fn has_in_flight_states_for_tier(&self) -> bool {
        self.buffers.as_ref().is_some_and(|buffers| {
            !buffers.active.is_empty()
                || !buffers.next_active.is_empty()
                || buffers.pending_transition.is_some()
        })
    }

    /// Returns the smallest match-start row among states in the active tier.
    pub(crate) fn min_match_start_row_for_tier(&self) -> Option<AbsoluteRow> {
        self.buffers
            .as_ref()
            .and_then(ThreadBuffers::min_match_start_row)
    }

    /// Discard candidate state, retaining thread-vector capacity.
    pub(crate) fn discard_scan(&mut self) {
        if let Some(buffers) = &mut self.buffers {
            buffers.discard_scan();
        }
        self.node_arena.truncate(0);
        let history_bytes = std::mem::take(&mut self.position_history_bytes);
        self.memory.shrink(history_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::matching::path::{PathNode, PathNodeIndex, PathStep, Sym};
    use crate::execution::matching::row_loop::types::ActiveNFAState;
    use crate::execution::matching::row_loop::types::ActiveThread;
    use crate::nfa::AutomatonStateId;
    use datafusion::common::DataFusionError;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    fn sid(index: usize) -> AutomatonStateId {
        crate::execution::test_support::test_automaton_state_id(index)
    }

    fn path_node(prev: Option<PathNodeIndex>) -> PathNode {
        PathNode {
            step: PathStep {
                row: AbsoluteRow::ZERO,
                sym: Sym::from_index(1),
                excluded: false,
            },
            prev,
            depth: prev.map_or(0, |_| 1),
        }
    }

    fn push_next(buffers: &mut ThreadBuffers, state: ActiveThread, indexed: bool) {
        try_reserve_accounted(&mut buffers.next_active, &buffers.memory, 1, "next")
            .unwrap();
        let next_slot = buffers.next_active.len();
        if indexed {
            let keys = overflow_keys(&state, true, false);
            buffers.overflow_index.try_reserve_append(keys).unwrap();
            buffers.next_active.push(state);
            buffers.overflow_index.append_reserved(keys, next_slot);
        } else {
            buffers.next_active.push(state);
        }
    }

    fn active_state() -> ActiveNFAState {
        ActiveNFAState {
            state_id: sid(0),
            path: None,
            match_start_row: AbsoluteRow::ZERO,
            registers: [0; 16],
            deferred_history_fingerprint: 0,
        }
    }

    fn lifted_state() -> ActiveThread {
        ActiveThread {
            accumulators: None,
            inner: active_state(),
            navigation: None,
            register_spill: None,
            position_tracking: None,
            labeled_position_tracking: None,
            primitive_values: None,
            is_consumed: false,
        }
    }

    fn state_at_row(mut state: ActiveThread, state_id: usize, row: u64) -> ActiveThread {
        state.inner_mut().state_id = sid(state_id);
        state.inner_mut().match_start_row = AbsoluteRow::new(row);
        state
    }

    #[derive(Clone, Copy)]
    struct RetainedTierStorage {
        active_capacity: usize,
        next_active_capacity: usize,
        next_primary_capacity: usize,
        tier_memory: usize,
        navigation_bytes: usize,
    }

    fn seed_tier(
        buffers: &mut ThreadBuffers,
        has_navigation: bool,
    ) -> RetainedTierStorage {
        use super::super::types::{AccountedCowSlice, SharedNavigationFrame};
        let mut active = lifted_state();
        if has_navigation {
            active.navigation = Some(SharedNavigationFrame(
                AccountedCowSlice::try_from_slice(&[42, 1], &buffers.memory).unwrap(),
            ));
        }
        let staged = active.clone_fork();
        let overflow = active.clone_fork();
        let mut unique = lifted_state();
        if has_navigation {
            unique.navigation = Some(SharedNavigationFrame(
                AccountedCowSlice::try_from_slice(&[7, 1], &buffers.memory).unwrap(),
            ));
        }
        try_reserve_accounted(&mut buffers.active, &buffers.memory, 2, "active").unwrap();
        buffers.active.push(active);
        buffers.active.push(unique);
        push_next(buffers, staged, false);
        push_next(buffers, overflow, true);
        RetainedTierStorage {
            active_capacity: buffers.active.capacity(),
            next_active_capacity: buffers.next_active.capacity(),
            next_primary_capacity: buffers.next_primary_slot.capacity(),
            tier_memory: buffers.memory.size(),
            navigation_bytes: if has_navigation {
                4 * size_of::<u64>()
            } else {
                0
            },
        }
    }

    fn assert_tier_discarded(buffers: &ThreadBuffers, retained: RetainedTierStorage) {
        assert!(buffers.active.is_empty());
        assert!(buffers.next_active.is_empty());
        assert!(buffers.pending_transition.is_none());
        assert!(buffers.overflow_index.is_empty());
        assert_eq!(buffers.active.capacity(), retained.active_capacity);
        assert_eq!(
            buffers.next_active.capacity(),
            retained.next_active_capacity
        );
        assert_eq!(
            buffers.next_primary_slot.capacity(),
            retained.next_primary_capacity
        );
        assert_eq!(buffers.memory.size(), retained.tier_memory);
    }

    fn state_memory(pool: &Arc<dyn MemoryPool>) -> Arc<MemoryReservation> {
        Arc::new(MemoryConsumer::new("thread-store-test").register(pool))
    }

    #[test]
    fn selecting_a_tier_initializes_and_reuses_shared_buffers() {
        let mut store = ThreadStore::new(7);

        store.select_tier(ActiveTier::Standard, 7).unwrap();
        let Some(buffers) = &store.buffers else {
            panic!("expected standard buffers");
        };
        assert_eq!(buffers.tier, ActiveTier::Standard);
        assert_eq!(buffers.next_primary_slot.len(), 7);

        store.select_tier(ActiveTier::Standard, 14).unwrap();
        let Some(buffers) = &store.buffers else {
            panic!("expected standard buffers");
        };
        assert_eq!(buffers.tier, ActiveTier::Standard);
        assert_eq!(buffers.next_primary_slot.len(), 14);

        store.select_tier(ActiveTier::Compact, 3).unwrap();
        let Some(buffers) = &store.buffers else {
            panic!("expected compact buffers");
        };
        assert_eq!(buffers.tier, ActiveTier::Compact);
        assert_eq!(buffers.next_primary_slot.len(), 3);
    }

    #[test]
    fn initial_tier_admits_one_seed_and_dense_primary_slots() {
        const N_STATES: usize = 32;
        let flag_bytes = N_STATES * size_of::<u32>();
        let required =
            flag_bytes + size_of::<ActiveThread>() + N_STATES * size_of::<usize>();
        for capacity in [required, required - 1] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(capacity));
            let mut store =
                ThreadStore::try_new_with_state_memory(N_STATES, state_memory(&pool))
                    .unwrap();
            let result = store.select_tier(ActiveTier::Compact, N_STATES);
            if capacity == required {
                result.unwrap();
                let Some(buffers) = &mut store.buffers else {
                    panic!("expected compact buffers");
                };
                buffers.active.push(lifted_state());
                assert_eq!(pool.reserved(), required);
            } else {
                assert!(matches!(
                    result,
                    Err(DataFusionError::ResourcesExhausted(_))
                ));
                assert!(store.buffers.is_none());
                assert_eq!(pool.reserved(), flag_bytes);
            }
            drop(store);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn selection_frontier_takes_the_minimum_of_active_and_staged_successors() {
        const SPARSE_INDEX: usize = 3;
        for (active, staged, overflow, minimum) in [
            (false, false, false, None),
            (true, false, false, Some(9)),
            (false, true, false, Some(4)),
            (false, false, true, Some(7)),
            (true, true, true, Some(4)),
        ] {
            let mut store = ThreadStore::new(4);
            store.select_tier(ActiveTier::Compact, 4).unwrap();
            let Some(buffers) = &mut store.buffers else {
                panic!("expected compact buffers");
            };
            if active {
                buffers.active.push(state_at_row(lifted_state(), 0, 9));
            }
            if staged {
                let slot = buffers.next_active.len();
                push_next(
                    buffers,
                    state_at_row(lifted_state(), SPARSE_INDEX, 4),
                    false,
                );
                buffers.next_primary_slot[SPARSE_INDEX] = slot;
                store.next_gen_flags[SPARSE_INDEX] = store.cur_gen;
            }
            if overflow {
                push_next(buffers, state_at_row(lifted_state(), 0, 7), true);
            }
            assert_eq!(store.has_in_flight_states_for_tier(), minimum.is_some());
            assert_eq!(
                store.min_match_start_row_for_tier(),
                minimum.map(AbsoluteRow::new)
            );
        }
    }

    #[test]
    fn discard_scan_releases_compact_and_navigation_storage() {
        for tier in [
            ActiveTier::Compact,
            ActiveTier::Standard,
            ActiveTier::Accumulator,
        ] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1_000_000));
            let mut store =
                ThreadStore::try_new_with_state_memory(4, state_memory(&pool)).unwrap();
            store.select_tier(tier, 4).unwrap();
            store.cur_gen = 9;
            store.next_gen_flags.copy_from_slice(&[3, 9, 5, 7]);
            let before_path = pool.reserved();
            let step = path_node(None).step;
            assert_eq!(store.node_arena.allocate(step, None).unwrap(), 0);
            let path_bytes = pool.reserved() - before_path;
            assert!(path_bytes >= size_of::<PathNode>());

            let retained =
                seed_tier(store.buffers.as_mut().unwrap(), tier != ActiveTier::Compact);

            let charged = pool.reserved();
            assert!(charged > 0);
            store.discard_scan();

            assert_eq!(store.cur_gen, 9);
            assert_eq!(store.next_gen_flags, [3, 9, 5, 7]);
            assert!(store.node_arena.is_empty());

            assert_tier_discarded(store.buffers.as_mut().unwrap(), retained);
            assert_eq!(pool.reserved(), charged - retained.navigation_bytes);
            assert_eq!(store.node_arena.allocate(step, None).unwrap(), 0);
            assert_eq!(pool.reserved(), charged - retained.navigation_bytes);
            drop(store);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn failed_tier_replacement_keeps_the_live_accounted_layout() {
        let capacity = size_of::<u32>()
            + size_of::<ActiveThread>()
            + size_of::<usize>()
            + size_of::<ActiveThread>();
        let concrete = Arc::new(GreedyMemoryPool::new(capacity));
        let pool: Arc<dyn MemoryPool> = concrete.clone();
        let mut store =
            ThreadStore::try_new_with_state_memory(1, state_memory(&pool)).unwrap();
        store.select_tier(ActiveTier::Compact, 1).unwrap();

        let before = pool.reserved();
        let error = store
            .select_tier(ActiveTier::Standard, 1)
            .expect_err("the pool cannot hold both old and replacement layouts");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(error.to_string().contains("next state storage"), "{error}");
        assert_eq!(store.selected_tier(), Some(ActiveTier::Compact));
        assert_eq!(pool.reserved(), before);
    }
}
