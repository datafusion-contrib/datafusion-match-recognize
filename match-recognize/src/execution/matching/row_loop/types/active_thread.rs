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

use super::{
    AccumulatorSet, LabeledPositionTrackingSet, PackedNavigationLayout,
    PositionTrackingSet, PrimitiveValueSet, SharedAccumulatorSet,
    shared_sets::{AccountedCowSlice, SharedNavigationFrame, SharedRegisterFrame},
    try_compare_position_tracking,
};
use crate::core::AbsoluteRow;
use crate::core::vm::MAX_INLINE_REGISTERS;
use crate::execution::matching::path::PathNodeIndex;
use crate::nfa::AutomatonStateId;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use std::sync::Arc;

/// Graph position and DEFINE state owned by one General candidate.
#[derive(Debug, Clone, Copy)]
pub struct ActiveNFAState {
    pub state_id: AutomatonStateId,
    pub path: Option<PathNodeIndex>,
    pub match_start_row: AbsoluteRow,
    pub registers: [u64; MAX_INLINE_REGISTERS],
    /// Hash filter only; exact history comparison still proves equivalence.
    pub deferred_history_fingerprint: u64,
}

/// Candidate state shared by register-backed and DataFusion-accumulator threads.
/// Register-backed threads leave accumulator storage absent.
#[derive(Debug)]
pub struct ActiveThread {
    /// Absent until a navigation writer runs; forks share the accounted payload.
    pub navigation: Option<SharedNavigationFrame>,
    /// Present only when the VM register layout exceeds [`MAX_INLINE_REGISTERS`].
    pub register_spill: Option<SharedRegisterFrame>,
    /// Owned or copy-on-write accumulators; absent without heap allocation.
    pub accumulators: Option<SharedAccumulatorSet>,
    pub inner: ActiveNFAState,
    /// Per-aggregate position tracking for thread equivalence (non-classifier aggregates).
    pub position_tracking: Option<PositionTrackingSet>,
    /// Per-aggregate labeled position tracking for thread equivalence (classifier aggregates).
    pub labeled_position_tracking: Option<LabeledPositionTrackingSet>,
    /// Primitive aggregate values for pre-transition equivalence checking.
    /// Equivalence also requires identical registers and navigation values.
    pub primitive_values: Option<PrimitiveValueSet>,
    /// Whether transition ownership has moved out of this row-local slot.
    pub is_consumed: bool,
}

impl ActiveThread {
    /// Create a new ActiveThread with the given accumulators.
    ///
    /// The accumulators begin exclusively owned.
    pub fn new(
        inner: ActiveNFAState,
        accumulators: Option<AccumulatorSet>,
        position_tracking: Option<PositionTrackingSet>,
        labeled_position_tracking: Option<LabeledPositionTrackingSet>,
        primitive_values: Option<PrimitiveValueSet>,
    ) -> Self {
        Self {
            navigation: None,
            register_spill: None,
            inner,
            position_tracking,
            labeled_position_tracking,
            primitive_values,
            is_consumed: false,
            accumulators: accumulators.map(SharedAccumulatorSet::Owned),
        }
    }

    /// Attach a spilled register frame for layouts wider than [`MAX_INLINE_REGISTERS`].
    pub(crate) fn with_register_spill(
        mut self,
        register_spill: Option<SharedRegisterFrame>,
    ) -> Self {
        self.register_spill = register_spill;
        self
    }

    /// Fork navigation, spilled registers, and accumulator ownership only when a transition branches.
    pub fn clone_fork(&mut self) -> Self {
        let accumulators = self.accumulators.take().map(|accumulators| {
            let (source, fork) = accumulators.fork();
            self.accumulators = Some(source);
            fork
        });
        Self {
            inner: self.inner,
            navigation: self.navigation.clone(),
            register_spill: self.register_spill.clone(),
            accumulators,
            position_tracking: self.position_tracking.clone(),
            labeled_position_tracking: self.labeled_position_tracking.clone(),
            primitive_values: self.primitive_values.clone(),
            is_consumed: false,
        }
    }

    /// Fork scalar/register state while transferring exclusive ownership of
    /// accumulators and position histories to the returned successor.
    ///
    /// Callers must prove that every remaining transition on `self` updates no
    /// accumulator or tracked position and cannot survive into `next_active`.
    pub fn fork_moving_owned_history(&mut self) -> Self {
        Self {
            inner: self.inner,
            navigation: self.navigation.clone(),
            register_spill: self.register_spill.clone(),
            accumulators: self.accumulators.take(),
            position_tracking: self.position_tracking.take(),
            labeled_position_tracking: self.labeled_position_tracking.take(),
            primitive_values: self.primitive_values.clone(),
            is_consumed: false,
        }
    }

    #[inline]
    pub fn take_transition_state(&mut self) -> Self {
        let match_start_row = self.inner.match_start_row;
        let state_id = self.inner.state_id;
        std::mem::replace(
            self,
            Self {
                inner: ActiveNFAState {
                    state_id,
                    path: None,
                    match_start_row,

                    registers: [0; MAX_INLINE_REGISTERS],
                    deferred_history_fingerprint: 0,
                },
                position_tracking: None,
                labeled_position_tracking: None,
                primitive_values: None,
                navigation: None,
                register_spill: None,
                is_consumed: true,
                accumulators: None,
            },
        )
    }

    #[cfg(test)]
    pub fn take_accumulators(&mut self) -> Option<AccumulatorSet> {
        // Transfer requires exclusive ownership. Mutation of potentially shared
        // storage goes through take_accumulators_exclusive instead.
        match std::mem::take(&mut self.accumulators) {
            None => None,
            Some(SharedAccumulatorSet::Owned(accumulators)) => Some(accumulators),
            Some(SharedAccumulatorSet::Shared(shared)) => match Arc::try_unwrap(shared) {
                Ok(accumulators) => Some(accumulators.into_inner()),
                Err(shared) => {
                    self.accumulators = Some(SharedAccumulatorSet::Shared(shared));
                    panic!("accumulator transfer is shared")
                }
            },
        }
    }

    pub fn take_accumulators_exclusive<Report>(
        &mut self,
        factories: &[Arc<AggregateFunctionExpr>],
        report_completed_work: &mut Report,
    ) -> Result<Option<AccumulatorSet>>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        SharedAccumulatorSet::take_exclusive(
            &mut self.accumulators,
            factories,
            report_completed_work,
        )
    }

    #[inline(always)]
    pub fn put_accumulators(&mut self, accs: Option<AccumulatorSet>) {
        self.accumulators = accs.map(SharedAccumulatorSet::Owned);
    }

    #[inline(always)]
    pub fn inner(&self) -> &ActiveNFAState {
        &self.inner
    }
    #[inline(always)]
    pub fn inner_mut(&mut self) -> &mut ActiveNFAState {
        &mut self.inner
    }
    #[inline(always)]
    pub fn is_consumed(&self) -> bool {
        self.is_consumed
    }

    #[inline(always)]
    pub fn state_id(&self) -> AutomatonStateId {
        self.inner().state_id
    }
    #[inline(always)]
    pub fn set_state_id(&mut self, id: AutomatonStateId) {
        self.inner_mut().state_id = id;
    }

    #[inline(always)]
    pub fn path(&self) -> Option<PathNodeIndex> {
        self.inner().path
    }
    #[inline(always)]
    pub fn set_path(&mut self, path: Option<PathNodeIndex>) {
        self.inner_mut().path = path;
    }

    #[inline(always)]
    pub fn match_start_row(&self) -> AbsoluteRow {
        self.inner().match_start_row
    }

    /// Get a reference to position tracking, if any.
    #[inline(always)]
    pub fn position_tracking(&self) -> Option<&PositionTrackingSet> {
        self.position_tracking.as_ref()
    }

    /// Get a reference to labeled position tracking, if any.
    #[inline(always)]
    pub fn labeled_position_tracking(&self) -> Option<&LabeledPositionTrackingSet> {
        self.labeled_position_tracking.as_ref()
    }

    /// Get a reference to primitive values, if any.
    #[inline(always)]
    pub fn primitive_values(&self) -> Option<&PrimitiveValueSet> {
        self.primitive_values.as_ref()
    }

    /// Get a mutable reference to the inline VM registers (test helper).
    #[cfg(test)]
    #[inline(always)]
    pub fn registers_mut(&mut self) -> &mut [u64; MAX_INLINE_REGISTERS] {
        debug_assert!(self.register_spill.is_none());
        &mut self.inner_mut().registers
    }

    /// Get a mutable reference to the active VM registers, detaching a shared
    /// spill frame under memory-pool accounting when needed.
    #[inline(always)]
    pub fn try_registers_mut(&mut self) -> Result<&mut [u64]> {
        if let Some(spill) = self.register_spill.as_mut() {
            spill.0.try_make_mut()
        } else {
            Ok(&mut self.inner.registers)
        }
    }

    /// Get a reference to the active VM registers (inline or spilled).
    #[inline(always)]
    pub fn registers(&self) -> &[u64] {
        if let Some(spill) = self.register_spill.as_ref() {
            spill.0.as_slice()
        } else {
            &self.inner.registers
        }
    }

    /// Lazily allocate navigation, or detach a shared frame before mutation.
    /// Pool denial leaves the existing frame unchanged.
    pub fn nav_mut<'a>(
        &'a mut self,
        layout: &'a PackedNavigationLayout,
        memory: &MemoryReservation,
    ) -> Result<super::navigation_view::PackedNavigationFrameMut<'a>> {
        if self.navigation.is_none() {
            self.navigation = Some(SharedNavigationFrame(AccountedCowSlice::try_zeroed(
                layout.frame_words(),
                memory,
            )?));
        }
        layout.view_mut(
            self.navigation
                .as_mut()
                .expect("navigation initialized")
                .0
                .try_make_mut()?,
        )
    }

    pub fn nav<'a>(
        &'a self,
        layout: &'a PackedNavigationLayout,
    ) -> super::NavigationReadView<'a> {
        self.navigation
            .as_ref()
            .map_or(super::NavigationReadView::Empty, |frame| {
                layout.view(frame.0.as_slice()).expect("exact frame width")
            })
    }

    pub fn navigation_words(&self) -> &[u64] {
        self.navigation
            .as_ref()
            .map_or(&[], |frame| frame.0.as_slice())
    }

    /// Compare future state within the same match start and input row.
    ///
    /// Matching position and label histories cover managed aggregates. VM registers
    /// and navigation words must also match. If the histories differ or are absent,
    /// value comparison requires the caller's program-wide proof: registers,
    /// predictable counts, and unqualified native state with identical row inputs.
    /// Other native outputs do not expose their complete update state.
    /// Completed work keeps long history comparisons cancellation-aware.
    pub fn try_thread_equivalent(
        &self,
        other: &Self,
        supports_value_equivalence: bool,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        let both_have_position_tracking =
            self.position_tracking().is_some() && other.position_tracking().is_some();
        let both_have_labeled_tracking = self.labeled_position_tracking().is_some()
            && other.labeled_position_tracking().is_some();

        let histories_match = if both_have_position_tracking || both_have_labeled_tracking
        {
            try_compare_position_tracking(
                self.position_tracking(),
                other.position_tracking(),
                completed,
            )? && try_compare_position_tracking(
                self.labeled_position_tracking(),
                other.labeled_position_tracking(),
                completed,
            )?
        } else {
            false
        };
        if !histories_match {
            if !supports_value_equivalence {
                completed(1)?;
                return Ok(false);
            }
            let primitive_match =
                match (self.primitive_values(), other.primitive_values()) {
                    (Some(left), Some(right)) => left.try_eq(right, completed)?,
                    (None, None) => {
                        completed(1)?;
                        true
                    }
                    _ => {
                        completed(1)?;
                        false
                    }
                };
            if !primitive_match {
                return Ok(false);
            }
        }

        let equivalent = self.registers() == other.registers()
            && self.navigation_words() == other.navigation_words();
        completed(
            self.registers().len().div_ceil(MAX_INLINE_REGISTERS)
                + self.navigation_words().len(),
        )?;
        Ok(equivalent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vm::{
        MAX_PREV_DEPTH, NavSlotInfo, NavigationKind, NavigationLayout, NavigationUpdate,
        NavigationValueDomain, PrevBufferInfo,
    };
    use crate::execution::matching::row_loop::types::{
        NavigationDatum, NavigationLookup,
    };
    use crate::execution::matching::state_set::overflow_keys;
    use datafusion::common::DataFusionError;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    #[test]
    fn nfa_state_remains_compact_without_navigation() {
        let bytes = size_of::<ActiveNFAState>();
        assert!(bytes <= 176, "ActiveNFAState too large: {bytes} bytes");
    }

    fn layout() -> Arc<PackedNavigationLayout> {
        let slot = NavSlotInfo {
            symbol_idx: None,
            nav_slot: 0,
            value_idx: 0,
            domain: NavigationValueDomain::Primitive,
        };
        Arc::new(
            PackedNavigationLayout::try_new(&NavigationLayout {
                num_nav_slots: 1,
                num_prev_buffers: 1,
                first_slots: vec![slot],
                last_slots: vec![slot],
                prev_slots: vec![slot],
                prev_buffer_slots: vec![PrevBufferInfo {
                    symbol_idx: None,
                    depth: MAX_PREV_DEPTH,
                    buffer_idx: 0,
                    value_idx: 0,
                    domain: NavigationValueDomain::Primitive,
                }],
                ..Default::default()
            })
            .unwrap(),
        )
    }

    fn thread() -> ActiveThread {
        ActiveThread::new(
            ActiveNFAState {
                state_id: crate::execution::test_support::test_automaton_state_id(0),
                path: None,
                match_start_row: AbsoluteRow::ZERO,
                registers: [0; 16],
                deferred_history_fingerprint: 0,
            },
            None,
            None,
            None,
            None,
        )
    }

    fn update(
        layout: &PackedNavigationLayout,
        memory: &MemoryReservation,
        thread: &mut ActiveThread,
        kind: NavigationKind,
        value: u64,
        null: bool,
    ) -> Result<()> {
        thread.nav_mut(layout, memory)?.apply_update(
            NavigationUpdate {
                kind,
                storage_idx: 0,
                value_idx: 0,
                first_offset: 0,
                domain: NavigationValueDomain::Primitive,
            },
            [value, 0],
            null,
        )
    }

    #[test]
    fn navigation_admits_before_copy_and_releases_on_last_drop() {
        let layout = layout();
        let bytes = layout.frame_words() * size_of::<u64>();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * bytes));
        let memory = MemoryConsumer::new("navigation test").register(&pool);
        let blocker = MemoryConsumer::new("navigation blocker").register(&pool);
        let mut original = thread();
        assert!(original.navigation_words().is_empty());
        assert!(matches!(
            original.nav(&layout),
            super::super::NavigationReadView::Empty
        ));
        assert_eq!(pool.reserved(), 0);
        blocker.try_grow(2 * bytes).unwrap();
        assert!(matches!(
            original.nav_mut(&layout, &memory),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert!(original.navigation.is_none());
        blocker.free();
        update(
            &layout,
            &memory,
            &mut original,
            NavigationKind::First,
            42,
            false,
        )
        .unwrap();
        let original_ptr = original.navigation_words().as_ptr();
        assert_eq!(pool.reserved(), bytes);
        let mut fork = original.clone_fork();
        assert_eq!(fork.navigation_words().as_ptr(), original_ptr);
        assert_eq!(pool.reserved(), bytes);
        for available in [0, bytes - 1] {
            blocker.try_resize(bytes - available).unwrap();
            assert!(matches!(
                update(&layout, &memory, &mut fork, NavigationKind::Last, 7, false),
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(fork.navigation_words().as_ptr(), original_ptr);
            assert_eq!(fork.navigation_words(), original.navigation_words());
            assert_eq!(pool.reserved(), 2 * bytes - available);
        }
        blocker.free();
        update(&layout, &memory, &mut fork, NavigationKind::Last, 7, false).unwrap();
        assert_ne!(fork.navigation_words().as_ptr(), original_ptr);
        assert_eq!(
            original
                .nav(&layout)
                .primitive(NavigationLookup::Last { nav_slot: 0 }),
            NavigationDatum::Missing
        );
        assert_eq!(
            fork.nav(&layout)
                .primitive(NavigationLookup::Last { nav_slot: 0 }),
            NavigationDatum::Value(7)
        );
        assert_eq!(pool.reserved(), 2 * bytes);
        let exclusive_ptr = fork.navigation_words().as_ptr();
        // The pool is full, but exclusive mutation must not allocate or charge.
        update(&layout, &memory, &mut fork, NavigationKind::Last, 8, false).unwrap();
        assert_eq!(fork.navigation_words().as_ptr(), exclusive_ptr);
        drop(original);
        assert_eq!(pool.reserved(), bytes);
        let moved = fork.take_transition_state();
        assert!(fork.navigation.is_none());
        assert_eq!(pool.reserved(), bytes);
        drop(moved);
        assert_eq!(pool.reserved(), 0);
        let mut fresh = thread();
        fresh.nav_mut(&layout, &memory).unwrap();
        assert!(fresh.navigation_words().iter().all(|&word| word == 0));
        drop(fresh);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn packed_equivalence_and_hashes_use_values_presence_and_complete_history() {
        let layout = layout();
        let memory = super::super::super::state_growth::new_unbounded_state_memory();
        let mut left = thread();
        let mut right = thread();
        left.nav_mut(&layout, &memory).unwrap();
        right.nav_mut(&layout, &memory).unwrap();
        let equivalent = |a: &ActiveThread, b: &ActiveThread| {
            let same = a.try_thread_equivalent(b, true, &mut |_| Ok(())).unwrap();
            if same {
                assert_eq!(
                    overflow_keys(a, true, false).values,
                    overflow_keys(b, true, false).values
                );
            }
            same
        };
        assert!(equivalent(&left, &right));
        update(&layout, &memory, &mut left, NavigationKind::First, 99, true).unwrap();
        assert!(!equivalent(&left, &right));
        update(
            &layout,
            &memory,
            &mut right,
            NavigationKind::First,
            123,
            true,
        )
        .unwrap();
        assert!(equivalent(&left, &right)); // irrelevant NULL words are zeroed
        for value in 1..=(MAX_PREV_DEPTH + 1) as u64 {
            update(
                &layout,
                &memory,
                &mut left,
                NavigationKind::PrevBuffer,
                value,
                false,
            )
            .unwrap();
            update(
                &layout,
                &memory,
                &mut right,
                NavigationKind::PrevBuffer,
                value,
                false,
            )
            .unwrap();
        }
        assert!(equivalent(&left, &right));
        assert_eq!(
            left.nav(&layout).primitive(NavigationLookup::PrevBuffer {
                buffer_idx: 0,
                offset: MAX_PREV_DEPTH + 1
            }),
            NavigationDatum::Value(1)
        );
        update(
            &layout,
            &memory,
            &mut left,
            NavigationKind::PrevBuffer,
            123,
            false,
        )
        .unwrap();
        assert!(!equivalent(&left, &right));
        update(
            &layout,
            &memory,
            &mut right,
            NavigationKind::PrevBuffer,
            123,
            false,
        )
        .unwrap();
        assert!(equivalent(&left, &right));

        // Equal newest entries must not hide older values or NULL presence.
        for older_is_null in [false, true] {
            let mut lhs = thread();
            let mut rhs = thread();
            for (target, value, is_null) in
                [(&mut lhs, 1, older_is_null), (&mut rhs, 999, false)]
            {
                update(
                    &layout,
                    &memory,
                    target,
                    NavigationKind::PrevBuffer,
                    value,
                    is_null,
                )
                .unwrap();
            }
            for value in 2..=MAX_PREV_DEPTH as u64 {
                for target in [&mut lhs, &mut rhs] {
                    update(
                        &layout,
                        &memory,
                        target,
                        NavigationKind::PrevBuffer,
                        value,
                        false,
                    )
                    .unwrap();
                }
            }
            let newest = NavigationLookup::PrevBuffer {
                buffer_idx: 0,
                offset: 1,
            };
            assert_eq!(
                lhs.nav(&layout).primitive(newest),
                NavigationDatum::Value(MAX_PREV_DEPTH as u64)
            );
            assert_eq!(
                lhs.nav(&layout).primitive(newest),
                rhs.nav(&layout).primitive(newest)
            );
            let older = NavigationLookup::PrevBuffer {
                buffer_idx: 0,
                offset: MAX_PREV_DEPTH,
            };
            assert_eq!(
                lhs.nav(&layout).primitive(older),
                if older_is_null {
                    NavigationDatum::Null
                } else {
                    NavigationDatum::Value(1)
                }
            );
            assert_eq!(
                rhs.nav(&layout).primitive(older),
                NavigationDatum::Value(999)
            );
            assert!(!equivalent(&lhs, &rhs));
        }
    }

    #[test]
    fn spilled_register_frame_supports_cow_fork_memory_accounting_and_equivalence() {
        let words = 24usize;
        let frame_bytes = words * size_of::<u64>();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(frame_bytes * 2));
        let memory = MemoryConsumer::new("spill_test").register(&pool);

        let initial: Vec<u64> = (0..words as u64).map(|i| i * 10 + 1).collect();
        let spill = SharedRegisterFrame(
            AccountedCowSlice::try_from_slice(&initial, &memory).unwrap(),
        );
        let mut parent = thread().with_register_spill(Some(spill));
        assert_eq!(pool.reserved(), frame_bytes);
        assert_eq!(parent.registers(), initial.as_slice());

        // Forking shares the spilled buffer without allocating extra memory.
        let mut fork = parent.clone_fork();
        assert_eq!(pool.reserved(), frame_bytes);
        assert!(
            parent
                .try_thread_equivalent(&fork, true, &mut |_| Ok(()))
                .unwrap()
        );

        // Mutating the fork detaches COW and charges one more frame.
        {
            let regs = fork.try_registers_mut().unwrap();
            regs[20] = 9999;
        }
        assert_eq!(pool.reserved(), frame_bytes * 2);
        assert_eq!(parent.registers()[20], 201);
        assert_eq!(fork.registers()[20], 9999);
        assert!(
            !parent
                .try_thread_equivalent(&fork, true, &mut |_| Ok(()))
                .unwrap()
        );

        // A third fork cannot detach once the memory pool is full, leaving state intact.
        let mut denied = fork.clone_fork();
        let err = denied.try_registers_mut().unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(denied.registers()[20], 9999);

        // Restoring the mutated word makes parent and fork equivalent again.
        fork.try_registers_mut().unwrap_err(); // still shared with denied; drop denied first
        drop(denied);
        fork.try_registers_mut().unwrap()[20] = 201;
        assert!(
            parent
                .try_thread_equivalent(&fork, true, &mut |_| Ok(()))
                .unwrap()
        );

        drop(fork);
        drop(parent);
        assert_eq!(pool.reserved(), 0);
    }
}
