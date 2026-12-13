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

use crate::core::{
    AggregateId, AggregateValue, PositionHistory, PositionHistoryEntry,
    PositionHistoryError, PositionOffset,
};
use datafusion::arrow::array::ArrayRef;
use datafusion::common::{DataFusionError, Result, ScalarValue, hash_utils::RandomState};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_plan::Accumulator;
use parking_lot::Mutex;
use std::hash::{BuildHasher, Hash};
use std::mem::{size_of, size_of_val};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// A set of accumulators for a single NFA state.
#[derive(Debug)]
pub struct AccumulatorSet {
    inner: Box<[Option<Box<dyn Accumulator>>]>,
    memory: MemoryReservation,
}

impl AccumulatorSet {
    /// Create a set and charge its conservative retained-size estimate.
    pub(crate) fn try_new(
        accumulators: Vec<Option<Box<dyn Accumulator>>>,
        memory: &MemoryReservation,
    ) -> Result<Self> {
        let inner = accumulators.into_boxed_slice();
        let reservation = memory.new_empty();
        reservation.try_grow(Self::estimated_size(&inner))?;
        Ok(Self {
            inner,
            memory: reservation,
        })
    }

    fn estimated_size(accumulators: &[Option<Box<dyn Accumulator>>]) -> usize {
        size_of_val(accumulators).saturating_add(
            accumulators
                .iter()
                .flatten()
                .fold(0usize, |total, accumulator| {
                    total.saturating_add(accumulator.size())
                }),
        )
    }

    /// Reconcile memory after an opaque accumulator callback may have grown it.
    pub(crate) fn try_reconcile_memory(&self) -> Result<()> {
        self.memory.try_resize(Self::estimated_size(&self.inner))
    }
}

impl Deref for AccumulatorSet {
    type Target = [Option<Box<dyn Accumulator>>];

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for AccumulatorSet {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

#[cfg(test)]
thread_local! {
    static ACCUMULATOR_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static POSITION_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_shared_copy_counts_for_test() {
    ACCUMULATOR_CLONES.set(0);
    POSITION_COPIES.set(0);
}

#[cfg(test)]
pub(crate) fn shared_copy_counts_for_test() -> (usize, usize) {
    (ACCUMULATOR_CLONES.get(), POSITION_COPIES.get())
}

/// Clone one accumulator set for disposable successor mutation.
///
/// `state()` may consume its source, so both the retained source and its copy
/// are rebuilt from that one emitted state. Each factory must create the same
/// accumulator kind as its corresponding slot. Cancellation is reported only
/// after restoration; failed restoration poisons the retained slot instead of
/// exposing a consumed accumulator. Native callbacks and scalar conversions
/// are opaque atomic calls.
pub(crate) fn clone_accumulator_set_governed<Report>(
    accumulators: &mut AccumulatorSet,
    factories: &[Arc<AggregateFunctionExpr>],
    report_completed_work: &mut Report,
) -> Result<AccumulatorSet>
where
    Report: FnMut(usize) -> Result<()>,
{
    #[cfg(test)]
    ACCUMULATOR_CLONES.set(ACCUMULATOR_CLONES.get() + 1);
    let clone_memory = accumulators.memory.new_empty();
    let mut work = crate::execution::common::progress::CoarseWorkCounter::new();
    let clone_result = (|| {
        // Charge the entire slot table, including empty slots, once.
        clone_memory.try_grow(size_of_val(accumulators.inner.as_ref()))?;
        let mut cloned = Vec::with_capacity(accumulators.len());
        for index in 0..accumulators.len() {
            let cloned_accumulator = if let Some(acc) = &mut accumulators[index] {
                let factory = factories.get(index).ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "MATCH_RECOGNIZE accumulator {index} has no validated factory"
                    ))
                })?;
                let mut accounting_error = None;
                let restored: Result<_> = (|| {
                    // Once state extraction begins, a work-report error cannot
                    // interrupt the finite restoration transaction.
                    let mut completed = || {
                        if let Err(error) = work.complete_one(report_completed_work) {
                            accounting_error.get_or_insert(error);
                        }
                    };
                    let state_result = acc.state();
                    completed();
                    let state = state_result?;

                    let create_result = factory.create_accumulator();
                    completed();
                    let mut replacement = create_result?;
                    let create_result = factory.create_accumulator();
                    completed();
                    let mut new_acc = create_result?;

                    let mut arrays = Vec::with_capacity(state.len());
                    for value in state {
                        let conversion_result = value.to_array_of_size(1);
                        completed();
                        arrays.push(conversion_result?);
                    }
                    // Intermediate NULLs have accumulator-defined meaning;
                    // they need not represent an empty accumulator.
                    let merge_result = replacement.merge_batch(&arrays);
                    completed();
                    merge_result?;
                    let merge_result = new_acc.merge_batch(&arrays);
                    completed();
                    merge_result?;
                    Ok((replacement, new_acc))
                })();
                let new_acc = match restored {
                    Ok((replacement, new_acc)) => {
                        *acc = replacement;
                        Ok(new_acc)
                    }
                    Err(error) => {
                        *acc = Box::new(PoisonedAccumulator);
                        Err(error)
                    }
                };
                if let Err(error) = accumulators.try_reconcile_memory() {
                    // Discard uncharged source payloads before shared rollback.
                    for slot in accumulators.iter_mut().flatten() {
                        *slot = Box::new(PoisonedAccumulator);
                    }
                    // Poisoned slots have no payload; the slot table is already charged.
                    accumulators
                        .memory
                        .resize(size_of_val(accumulators.inner.as_ref()));
                    return Err(error);
                }
                let new_acc = new_acc?;
                if let Some(error) = accounting_error {
                    return Err(error);
                }
                clone_memory.try_grow(new_acc.size())?;
                Some(new_acc)
            } else {
                None
            };
            cloned.push(cloned_accumulator);
            work.complete_one(report_completed_work)?;
        }
        Ok(AccumulatorSet {
            inner: cloned.into_boxed_slice(),
            memory: clone_memory,
        })
    })();
    work.finish_result(clone_result, report_completed_work)
}

/// A failed state extraction or restoration must never become an empty result.
#[derive(Debug)]
struct PoisonedAccumulator;

impl PoisonedAccumulator {
    fn error() -> DataFusionError {
        DataFusionError::Internal(
            "MATCH_RECOGNIZE accumulator state could not be restored".to_string(),
        )
    }
}

impl Accumulator for PoisonedAccumulator {
    fn update_batch(&mut self, _values: &[ArrayRef]) -> Result<()> {
        Err(Self::error())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Err(Self::error())
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Err(Self::error())
    }

    fn merge_batch(&mut self, _states: &[ArrayRef]) -> Result<()> {
        Err(Self::error())
    }

    fn retract_batch(&mut self, _values: &[ArrayRef]) -> Result<()> {
        Err(Self::error())
    }

    fn supports_retract_batch(&self) -> bool {
        false
    }
}

/// Shared accumulator set for copy-on-write cloning.
///
/// Cloned states initially share the accumulators through `Arc`. Mutation makes
/// a deep copy only when another state still shares the set. A speculative state
/// that is rejected before mutation never pays that copy cost.
#[derive(Debug)]
pub enum SharedAccumulatorSet {
    Owned(AccumulatorSet),
    Shared(Arc<Mutex<AccumulatorSet>>),
}

impl SharedAccumulatorSet {
    /// Share this set between the source and one genuine fork.
    pub fn fork(self) -> (Self, Self) {
        let shared = match self {
            Self::Owned(accumulators) => Arc::new(Mutex::new(accumulators)),
            Self::Shared(shared) => shared,
        };
        let fork = Arc::clone(&shared);
        (Self::Shared(shared), Self::Shared(fork))
    }

    /// Take exclusive accumulator ownership, restoring shared storage on COW failure.
    pub fn take_exclusive<Report>(
        slot: &mut Option<Self>,
        factories: &[Arc<AggregateFunctionExpr>],
        report_completed_work: &mut Report,
    ) -> Result<Option<AccumulatorSet>>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        let Some(storage) = slot.take() else {
            return Ok(None);
        };
        match storage {
            Self::Owned(accumulators) => Ok(Some(accumulators)),
            Self::Shared(shared) => match Arc::try_unwrap(shared) {
                Ok(accumulators) => Ok(Some(accumulators.into_inner())),
                Err(shared) => {
                    let result = clone_accumulator_set_governed(
                        &mut shared.lock(),
                        factories,
                        report_completed_work,
                    );
                    result
                        .map(Some)
                        .inspect_err(|_| *slot = Some(Self::Shared(shared)))
                }
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn into_owned<Report>(
        self,
        factories: &[Arc<AggregateFunctionExpr>],
        report_completed_work: &mut Report,
    ) -> Result<AccumulatorSet>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        Self::take_exclusive(&mut Some(self), factories, report_completed_work)
            .map(Option::unwrap)
    }
}

const HISTORY_FINGERPRINT_HASHER: RandomState = RandomState::with_seed(0);

/// One aggregate history with its incrementally maintained digest.
///
/// The digest is only a filter for a later exact comparison. It folds each
/// entry with its predecessor digest and logical position.
#[derive(Debug, Clone)]
struct TrackedHistory<E: PositionHistoryEntry> {
    history: PositionHistory<E>,
    digest: u64,
}

#[inline]
fn next_history_digest<T: Hash>(
    previous_digest: u64,
    previous_len: usize,
    entry: T,
) -> u64 {
    HISTORY_FINGERPRINT_HASHER.hash_one((previous_digest, previous_len, entry))
}

#[inline]
fn history_digest<T: Hash + Copy>(entries: &[T]) -> u64 {
    entries
        .iter()
        .copied()
        .enumerate()
        .fold(0, |digest, (previous_len, entry)| {
            next_history_digest(digest, previous_len, entry)
        })
}

#[inline]
fn slot_digest(slot: usize, history_digest: u64) -> u64 {
    HISTORY_FINGERPRINT_HASHER.hash_one((slot, history_digest))
}

#[inline]
fn tracking_set_digest<E: PositionHistoryEntry>(
    histories: &[Arc<TrackedHistory<E>>],
) -> u64 {
    histories.iter().enumerate().fold(
        HISTORY_FINGERPRINT_HASHER.hash_one(histories.len()),
        |digest, (slot, history)| digest ^ slot_digest(slot, history.digest),
    )
}

/// The outer table shares one history per aggregate. Updating one slot only
/// detaches that history's payload and updates its contribution to the digest.
#[derive(Debug, Clone)]
pub struct HistoryTable<E: PositionHistoryEntry>(Arc<[Arc<TrackedHistory<E>>]>, u64);

/// Rows included by each aggregate, used to detect equivalent NFA threads.
pub type PositionTrackingSet = HistoryTable<PositionOffset>;

/// Included rows and their symbol assignments for classifier-dependent aggregates.
pub type LabeledPositionTrackingSet = HistoryTable<(PositionOffset, u16)>;

fn history_slot_error(
    kind: &str,
    aggregate_id: AggregateId,
    len: usize,
) -> DataFusionError {
    DataFusionError::Internal(format!(
        "MATCH_RECOGNIZE {kind} position history for aggregate {aggregate_id} is outside the checked history table of length {len}"
    ))
}

fn history_append_error(
    kind: &str,
    aggregate_id: AggregateId,
    error: PositionHistoryError,
) -> DataFusionError {
    DataFusionError::Internal(format!(
        "MATCH_RECOGNIZE malformed {kind} position history for aggregate {aggregate_id}: {error}"
    ))
}

impl<E: PositionHistoryEntry> HistoryTable<E> {
    /// Create a new position tracking set from a boxed slice.
    pub fn new(data: Box<[PositionHistory<E>]>) -> Self {
        let histories = data
            .into_vec()
            .into_iter()
            .map(|history| {
                Arc::new(TrackedHistory {
                    digest: history_digest(history.as_slice()),
                    history,
                })
            })
            .collect::<Vec<_>>();
        let digest = tracking_set_digest(&histories);
        Self(Arc::from(histories.into_boxed_slice()), digest)
    }

    /// Validate one aggregate append without detaching shared storage.
    #[inline]
    pub(crate) fn validate_append(
        &self,
        aggregate_id: AggregateId,
        position: PositionOffset,
    ) -> Result<()> {
        let history = self
            .0
            .get(aggregate_id.index())
            .ok_or_else(|| history_slot_error(E::KIND, aggregate_id, self.0.len()))?;
        history
            .history
            .validate_append(position)
            .map_err(|error| history_append_error(E::KIND, aggregate_id, error))
    }

    /// Append one aggregate entry using outer copy-on-write storage.
    #[inline]
    fn append_entry(&mut self, aggregate_id: AggregateId, entry: E) -> Result<()> {
        self.validate_append(aggregate_id, entry.position())?;
        let (history_table, set_digest) = (&mut self.0, &mut self.1);
        let histories = Arc::make_mut(history_table);
        let history = &mut histories[aggregate_id.index()];
        #[cfg(test)]
        if Arc::strong_count(history) > 1 {
            POSITION_COPIES.set(POSITION_COPIES.get() + history.history.as_slice().len());
        }
        let history = Arc::make_mut(history);
        let old_slot_digest = slot_digest(aggregate_id.index(), history.digest);
        let previous_len = history.history.as_slice().len();
        history
            .history
            .try_push_entry(entry)
            .map_err(|error| history_append_error(E::KIND, aggregate_id, error))?;
        history.digest = next_history_digest(history.digest, previous_len, entry);
        *set_digest ^=
            old_slot_digest ^ slot_digest(aggregate_id.index(), history.digest);
        Ok(())
    }

    /// Iterate over the positions.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &PositionHistory<E>> {
        self.0.iter().map(|history| &history.history)
    }

    /// Return the position-history fingerprint for index filtering.
    #[inline]
    pub(crate) fn fingerprint(&self) -> u64 {
        self.1
    }

    #[inline]
    pub(crate) fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl<E: PositionHistoryEntry> std::ops::Index<usize> for HistoryTable<E> {
    type Output = PositionHistory<E>;
    fn index(&self, idx: usize) -> &Self::Output {
        &self.0[idx].history
    }
}

impl PositionTrackingSet {
    #[inline]
    pub(crate) fn try_append(
        &mut self,
        aggregate_id: AggregateId,
        position: PositionOffset,
    ) -> Result<()> {
        self.append_entry(aggregate_id, position)
    }
}

impl LabeledPositionTrackingSet {
    #[inline]
    pub(crate) fn try_append(
        &mut self,
        aggregate_id: AggregateId,
        position: PositionOffset,
        symbol_id: u16,
    ) -> Result<()> {
        self.append_entry(aggregate_id, (position, symbol_id))
    }
}

/// A slice whose payload is admitted to the query pool before allocation.
/// Each shared allocation owns its reservation until its last owner drops.
#[derive(Debug)]
struct AccountedSliceStorage<T> {
    values: Box<[T]>,
    memory: MemoryReservation,
}

#[derive(Debug)]
pub(crate) struct AccountedCowSlice<T>(Arc<AccountedSliceStorage<T>>);

impl<T> Clone for AccountedCowSlice<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> AccountedCowSlice<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.0.values
    }

    pub(crate) fn len(&self) -> usize {
        self.0.values.len()
    }
}

impl<T: Clone> AccountedCowSlice<T> {
    pub(crate) fn try_from_slice(
        values: &[T],
        memory: &MemoryReservation,
    ) -> Result<Self> {
        let reservation = memory.new_empty();
        reservation.try_grow(size_of_val(values))?;
        Ok(Self(Arc::new(AccountedSliceStorage {
            values: values.into(),
            memory: reservation,
        })))
    }

    /// Admit a detached copy before replacing the shared allocation. Pool denial
    /// leaves both owners and their values intact; an exclusive owner allocates nothing.
    pub(crate) fn try_make_mut(&mut self) -> Result<&mut [T]> {
        if Arc::strong_count(&self.0) != 1 {
            *self = Self::try_from_slice(self.as_slice(), &self.0.memory)?;
        }
        Ok(&mut Arc::get_mut(&mut self.0).expect("exclusive slice").values)
    }

    pub(crate) fn try_copy_from_slice(&mut self, values: &[T]) -> Result<()> {
        assert_eq!(self.len(), values.len(), "CoW slice length mismatch");
        if let Some(storage) = Arc::get_mut(&mut self.0) {
            storage.values.clone_from_slice(values);
        } else {
            *self = Self::try_from_slice(values, &self.0.memory)?;
        }
        Ok(())
    }
}

impl AccountedCowSlice<u64> {
    pub(crate) fn try_zeroed(len: usize, memory: &MemoryReservation) -> Result<Self> {
        let bytes = len.checked_mul(size_of::<u64>()).ok_or_else(|| {
            DataFusionError::ResourcesExhausted("navigation frame size overflow".into())
        })?;
        let reservation = memory.new_empty();
        reservation.try_grow(bytes)?;
        Ok(Self(Arc::new(AccountedSliceStorage {
            values: vec![0; len].into_boxed_slice(),
            memory: reservation,
        })))
    }
}

/// General navigation words shared until a successor mutates them.
#[derive(Debug, Clone)]
pub(crate) struct SharedNavigationFrame(pub(crate) AccountedCowSlice<u64>);

/// Spilled VM register words (> [`crate::core::vm::MAX_INLINE_REGISTERS`]) shared
/// across forked threads until a successor mutates them.
#[derive(Debug, Clone)]
pub(crate) struct SharedRegisterFrame(pub(crate) AccountedCowSlice<u64>);

/// Primitive aggregate snapshots shared until a successor updates them.
#[derive(Debug, Clone)]
pub struct PrimitiveValueSet(AccountedCowSlice<AggregateValue>);

impl PrimitiveValueSet {
    /// Charge a borrowed payload before copying it into shared storage.
    pub(crate) fn try_from_slice(
        values: &[AggregateValue],
        memory: &MemoryReservation,
    ) -> Result<Self> {
        AccountedCowSlice::try_from_slice(values, memory).map(Self)
    }

    /// Create a shared primitive snapshot and charge its retained payload.
    #[cfg(test)]
    pub(crate) fn try_new(
        values: Box<[AggregateValue]>,
        memory: &MemoryReservation,
    ) -> Result<Self> {
        Self::try_from_slice(&values, memory)
    }

    #[cfg(test)]
    pub fn new(values: Box<[AggregateValue]>) -> Self {
        Self::try_new(
            values,
            &super::super::state_growth::new_unbounded_state_memory(),
        )
        .unwrap()
    }

    /// Update values from a slice, using copy-on-write if shared.
    ///
    /// When the current set is not shared, this updates it in place without
    /// allocating a replacement `PrimitiveValueSet`.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != self.len()`.
    #[inline]
    pub fn try_update_from(&mut self, values: &[AggregateValue]) -> Result<()> {
        self.0.try_copy_from_slice(values)
    }

    /// Iterate over the values.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, AggregateValue> {
        self.0.as_slice().iter()
    }

    /// Get as slice.
    #[inline]
    pub fn as_slice(&self) -> &[AggregateValue] {
        self.0.as_slice()
    }

    /// Get length.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.as_slice().len()
    }

    /// Compare values while reporting completed element work.
    pub(crate) fn try_eq(
        &self,
        other: &Self,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        if self.len() != other.len() {
            completed(1)?;
            return Ok(false);
        }
        if self.len() == 0 {
            completed(1)?;
            return Ok(true);
        }
        for (left, right) in self.iter().zip(other.iter()) {
            let equivalent = left == right;
            completed(1)?;
            if !equivalent {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl std::ops::Index<usize> for PrimitiveValueSet {
    type Output = AggregateValue;
    fn index(&self, idx: usize) -> &Self::Output {
        &self.0.as_slice()[idx]
    }
}

impl PartialEq for PrimitiveValueSet {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_slice() == other.0.as_slice()
    }
}

#[cfg(test)]
pub(crate) use tests::consuming_fail_on_eval_udaf;

#[cfg(test)]
mod tests {
    #[test]
    fn accounted_slice_exclusive_copy_and_last_owner_mutation_reuse_allocation() {
        use super::AccountedCowSlice;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16));
        let memory = MemoryConsumer::new("cow slice").register(&pool);
        let mut values = AccountedCowSlice::try_from_slice(&[1_u64, 2], &memory).unwrap();
        let pointer = values.as_slice().as_ptr();
        values.try_copy_from_slice(&[3, 4]).unwrap();
        assert_eq!(values.as_slice().as_ptr(), pointer);
        let mut fork = values.clone();
        drop(values);
        fork.try_make_mut().unwrap()[0] = 5;
        assert_eq!(fork.as_slice().as_ptr(), pointer);
        assert_eq!(fork.as_slice(), &[5, 4]);
        assert_eq!(pool.reserved(), 16);
        drop(fork);
        assert_eq!(pool.reserved(), 0);
        assert!(matches!(
            AccountedCowSlice::try_zeroed(usize::MAX, &memory),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(pool.reserved(), 0);
    }

    use super::{
        AccumulatorSet, LabeledPositionTrackingSet, PositionTrackingSet,
        SharedAccumulatorSet,
    };
    use crate::config::CancellationPolicy;
    use crate::core::{
        AggregateId, AggregationPositions, LabeledAggregationPositions, PositionOffset,
    };
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::row_loop::state::WorkGovernor;
    use datafusion::arrow::array::{ArrayRef, Int64Array, StringArray};
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::{DataFusionError, Result};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
    };
    use datafusion::logical_expr::Accumulator;
    use datafusion::logical_expr::{Volatility, create_udaf};
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::aggregate::{
        AggregateExprBuilder, AggregateFunctionExpr,
    };
    use datafusion::physical_expr::expressions::Literal;
    use datafusion::scalar::ScalarValue;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::{
        mem::{size_of, size_of_val},
        sync::Arc,
    };

    const WIDE_STATE_FIELDS: usize = 2 * 64 + 1;

    #[derive(Clone, Copy, Debug, Default)]
    enum CloneFailure {
        #[default]
        None,
        State,
        Create(usize),
        Conversion(usize),
        Merge(usize),
        Evaluate(usize),
    }

    #[derive(Debug)]
    struct CloneProbe {
        failure: CloneFailure,
        state_fields: usize,
        restored_bytes: usize,
        state_calls: AtomicUsize,
        create_calls: AtomicUsize,
        merge_calls: AtomicUsize,
        eval_calls: Arc<AtomicUsize>,
    }

    impl CloneProbe {
        fn new(
            failure: CloneFailure,
            state_fields: usize,
            restored_bytes: usize,
        ) -> Arc<Self> {
            Arc::new(Self {
                failure,
                state_fields,
                restored_bytes,
                state_calls: AtomicUsize::new(0),
                create_calls: AtomicUsize::new(0),
                merge_calls: AtomicUsize::new(0),
                eval_calls: Arc::new(AtomicUsize::new(0)),
            })
        }
    }

    #[derive(Debug)]
    struct ConsumingAccumulator {
        probe: Arc<CloneProbe>,
        value: i64,
        state_taken: bool,
        payload: Vec<u8>,
    }

    impl Accumulator for ConsumingAccumulator {
        fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
            self.value += values[0]
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
                .flatten()
                .sum::<i64>();
            Ok(())
        }

        fn evaluate(&mut self) -> Result<ScalarValue> {
            let call = self.probe.eval_calls.fetch_add(1, Ordering::SeqCst) + 1;
            if matches!(self.probe.failure, CloneFailure::Evaluate(fail) if call == fail)
            {
                return datafusion::common::exec_err!("custom evaluate error");
            }
            Ok(ScalarValue::Int64(Some(self.value)))
        }

        fn size(&self) -> usize {
            size_of_val(self) + self.payload.capacity()
        }

        fn state(&mut self) -> Result<Vec<ScalarValue>> {
            assert!(
                !self.state_taken,
                "state must be taken only once per instance"
            );
            self.state_taken = true;
            self.probe.state_calls.fetch_add(1, Ordering::SeqCst);
            let value = std::mem::take(&mut self.value);
            if matches!(self.probe.failure, CloneFailure::State) {
                return datafusion::common::internal_err!("state failed after consuming");
            }
            Ok((0..self.probe.state_fields)
                .map(|index| {
                    if matches!(self.probe.failure, CloneFailure::Conversion(field) if index == field) {
                        ScalarValue::Decimal128(Some(7), 0, 0)
                    } else if index == 0 {
                        ScalarValue::Int64(Some(value))
                    } else {
                        ScalarValue::Int64(None)
                    }
                })
                .collect())
        }

        fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
            let call = self.probe.merge_calls.fetch_add(1, Ordering::SeqCst) + 1;
            if matches!(self.probe.failure, CloneFailure::Merge(failure) if call == failure)
            {
                return datafusion::common::internal_err!("merge {call} failed");
            }
            self.payload.resize(self.probe.restored_bytes, 0);
            self.update_batch(&states[..1])
        }
    }

    fn consuming_source(
        probe: &Arc<CloneProbe>,
        memory: &MemoryReservation,
    ) -> SharedAccumulatorSet {
        SharedAccumulatorSet::Owned(
            AccumulatorSet::try_new(vec![Some(consuming_accumulator(probe, 7))], memory)
                .unwrap(),
        )
    }

    fn consuming_accumulator(
        probe: &Arc<CloneProbe>,
        value: i64,
    ) -> Box<dyn Accumulator> {
        Box::new(ConsumingAccumulator {
            probe: Arc::clone(probe),
            value,
            state_taken: false,
            payload: Vec::new(),
        })
    }

    pub(crate) fn consuming_fail_on_eval_udaf(
        name: &str,
        fail_on_eval: usize,
    ) -> (
        Arc<datafusion::logical_expr::AggregateUDF>,
        Arc<AtomicUsize>,
    ) {
        let probe = CloneProbe::new(CloneFailure::Evaluate(fail_on_eval), 1, 0);
        let calls = Arc::clone(&probe.eval_calls);
        let udaf = Arc::new(create_udaf(
            name,
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Immutable,
            Arc::new(move |_| Ok(consuming_accumulator(&probe, 0))),
            Arc::new(vec![DataType::Int64]),
        ));
        (udaf, calls)
    }

    fn consuming_factory(probe: &Arc<CloneProbe>) -> Arc<AggregateFunctionExpr> {
        let factory_probe = Arc::clone(probe);
        let udaf = Arc::new(create_udaf(
            "consuming_state",
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Immutable,
            Arc::new(move |_| {
                let call = factory_probe.create_calls.fetch_add(1, Ordering::SeqCst) + 1;
                if matches!(factory_probe.failure, CloneFailure::Create(failure) if call == failure)
                {
                    return datafusion::common::internal_err!("create {call} failed");
                }
                Ok(consuming_accumulator(&factory_probe, 0))
            }),
            Arc::new(vec![DataType::Int64; probe.state_fields]),
        ));
        let argument: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Int64(Some(1))));
        Arc::new(
            AggregateExprBuilder::new(udaf, vec![argument])
                .alias("consuming_state")
                .build()
                .unwrap(),
        )
    }

    /// SQL input NULLs are ignored, but an intermediate NULL encodes product zero.
    #[derive(Debug)]
    struct NullableProductAccumulator(i64);

    impl Accumulator for NullableProductAccumulator {
        fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
            for value in values[0]
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
                .flatten()
            {
                self.0 *= value;
            }
            Ok(())
        }

        fn evaluate(&mut self) -> Result<ScalarValue> {
            Ok(ScalarValue::Int64(Some(self.0)))
        }

        fn size(&self) -> usize {
            size_of_val(self)
        }

        fn state(&mut self) -> Result<Vec<ScalarValue>> {
            let value = std::mem::replace(&mut self.0, 1);
            Ok(vec![ScalarValue::Int64((value != 0).then_some(value))])
        }

        fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
            for value in states[0]
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
            {
                self.0 *= value.unwrap_or(0);
            }
            Ok(())
        }
    }

    fn source_value(source: &SharedAccumulatorSet) -> ScalarValue {
        let SharedAccumulatorSet::Shared(accumulators) = source else {
            panic!("source must be shared");
        };
        accumulators.lock()[0].as_mut().unwrap().evaluate().unwrap()
    }

    fn assert_poisoned(source: &SharedAccumulatorSet, check_all_operations: bool) {
        let SharedAccumulatorSet::Shared(accumulators) = source else {
            panic!("source must be shared");
        };
        let mut accumulators = accumulators.lock();
        let accumulator = accumulators[0].as_mut().unwrap();
        assert!(matches!(
            accumulator.evaluate(),
            Err(DataFusionError::Internal(_))
        ));
        if check_all_operations {
            for result in [
                accumulator.update_batch(&[]),
                accumulator.state().map(|_| ()),
                accumulator.merge_batch(&[]),
                accumulator.retract_batch(&[]),
            ] {
                assert!(matches!(result, Err(DataFusionError::Internal(_))));
            }
            assert!(!accumulator.supports_retract_batch());
        }
        assert_eq!(accumulator.size(), size_of::<super::PoisonedAccumulator>());
        assert_eq!(
            accumulators.memory.size(),
            AccumulatorSet::estimated_size(&accumulators)
        );
    }

    // Consuming the clone preserves the ownership-phase boundary under test.
    #[allow(clippy::boxed_local)]
    fn cloned_value(mut accumulators: AccumulatorSet) -> Result<ScalarValue> {
        accumulators[0].as_mut().unwrap().evaluate()
    }

    #[test]
    fn governed_wide_state_conversion_cancels_restores_and_retries() {
        let probe = CloneProbe::new(CloneFailure::None, WIDE_STATE_FIELDS, 4096);
        let (mut source, cancelled_source) =
            consuming_source(&probe, &new_unbounded_state_memory()).fork();
        let factories = [consuming_factory(&probe)];
        let abort = AtomicBool::new(true);
        let mut governor = WorkGovernor::default();
        governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(64, 0).unwrap(),
            )
            .unwrap();

        let mut cancelled_reports = Vec::new();
        let error = cancelled_source
            .into_owned(&factories, &mut |units| {
                cancelled_reports.push(units);
                governor.record_completed(units, || abort.load(Ordering::SeqCst))
            })
            .expect_err("the first clone-work batch must observe cancellation");
        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(cancelled_reports, [64, 64, 6]);
        assert_eq!(source_value(&source), ScalarValue::Int64(Some(7)));
        let SharedAccumulatorSet::Shared(accumulators) = &source else {
            unreachable!()
        };
        let accumulators = accumulators.lock();
        assert_eq!(
            accumulators.memory.size(),
            AccumulatorSet::estimated_size(&accumulators)
        );
        drop(accumulators);

        abort.store(false, Ordering::SeqCst);
        let mut retry_reports = Vec::new();
        let (source_after_retry_fork, retry_source) = source.fork();
        source = source_after_retry_fork;
        let retry = retry_source
            .into_owned(&factories, &mut |units| {
                retry_reports.push(units);
                governor.record_completed(units, || abort.load(Ordering::SeqCst))
            })
            .unwrap();
        assert_eq!(retry_reports, [64, 64, 7]);
        assert_eq!(cloned_value(retry).unwrap(), ScalarValue::Int64(Some(7)));
        assert_eq!(source_value(&source), ScalarValue::Int64(Some(7)));
        assert_eq!(
            governor.progress_epoch_for_observation(),
            (2 * WIDE_STATE_FIELDS + 11) as u64
        );
    }

    #[test]
    fn governed_conversion_failure_poisons_source_and_preserves_primary_error() {
        let probe = CloneProbe::new(CloneFailure::Conversion(60), WIDE_STATE_FIELDS, 0);
        let (source, error_source) =
            consuming_source(&probe, &new_unbounded_state_memory()).fork();
        let factories = [consuming_factory(&probe)];
        let mut error_governor = WorkGovernor::default();
        error_governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(64, 0).unwrap(),
            )
            .unwrap();
        let mut error_reports = Vec::new();
        let error = error_source
            .into_owned(&factories, &mut |units| {
                error_reports.push(units);
                error_governor.record_completed(units, || true)
            })
            .expect_err("conversion failure must win at the reporting boundary");
        assert!(error.to_string().contains("precision"), "{error}");
        assert!(!error.to_string().contains("cancelled"), "{error}");
        assert_eq!(error_reports, [64]);
        assert_poisoned(&source, false);
    }

    #[test]
    fn consuming_state_survives_both_sharers_and_repeated_forks() -> Result<()> {
        let probe = CloneProbe::new(CloneFailure::None, 1, 0);
        let factories = [consuming_factory(&probe)];
        let (source, first) =
            consuming_source(&probe, &new_unbounded_state_memory()).fork();
        let (source, second) = source.fork();
        let mut first = first.into_owned(&factories, &mut |_| Ok(()))?;
        let mut second = second.into_owned(&factories, &mut |_| Ok(()))?;
        let mut source = source.into_owned(&factories, &mut |_| Ok(()))?;
        for (accumulators, delta) in [(&mut first, 1), (&mut second, 2), (&mut source, 3)]
        {
            assert_eq!(
                accumulators[0].as_mut().unwrap().evaluate()?,
                ScalarValue::Int64(Some(7))
            );
            accumulators[0]
                .as_mut()
                .unwrap()
                .update_batch(&[Arc::new(Int64Array::from(vec![delta]))])?;
        }
        assert_eq!(cloned_value(first)?, ScalarValue::Int64(Some(8)));
        assert_eq!(cloned_value(second)?, ScalarValue::Int64(Some(9)));
        assert_eq!(cloned_value(source)?, ScalarValue::Int64(Some(10)));
        assert_eq!(probe.state_calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn utf8_distinct_count_forks_keep_independent_sets() -> Result<()> {
        let argument: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Utf8(Some("x".into()))));
        let factory = Arc::new(
            AggregateExprBuilder::new(
                datafusion::functions_aggregate::count::count_udaf(),
                vec![argument],
            )
            .distinct()
            .alias("distinct_strings")
            .build()?,
        );
        let mut accumulator = factory.create_accumulator()?;
        accumulator.update_batch(&[Arc::new(StringArray::from(vec!["x", "y"]))])?;
        let source = SharedAccumulatorSet::Owned(AccumulatorSet::try_new(
            vec![Some(accumulator)],
            &new_unbounded_state_memory(),
        )?);
        let (left, right) = source.fork();
        let mut left = left.into_owned(&[Arc::clone(&factory)], &mut |_| Ok(()))?;
        let mut right = right.into_owned(&[factory], &mut |_| Ok(()))?;
        left[0]
            .as_mut()
            .unwrap()
            .update_batch(&[Arc::new(StringArray::from(vec!["y", "z"]))])?;
        right[0]
            .as_mut()
            .unwrap()
            .update_batch(&[Arc::new(StringArray::from(vec!["x", "w", "v"]))])?;
        assert_eq!(cloned_value(left)?, ScalarValue::Int64(Some(3)));
        assert_eq!(cloned_value(right)?, ScalarValue::Int64(Some(4)));
        Ok(())
    }

    #[test]
    fn null_intermediate_state_restores_source_and_clone_across_forks() -> Result<()> {
        let udaf = Arc::new(create_udaf(
            "nullable_product",
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Immutable,
            Arc::new(|_| Ok(Box::new(NullableProductAccumulator(1)))),
            Arc::new(vec![DataType::Int64]),
        ));
        let argument: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Int64(Some(0))));
        let factory = Arc::new(
            AggregateExprBuilder::new(udaf, vec![argument])
                .alias("nullable_product")
                .build()?,
        );
        let mut accumulator = factory.create_accumulator()?;
        accumulator.update_batch(&[Arc::new(Int64Array::from(vec![0]))])?;
        let source = SharedAccumulatorSet::Owned(AccumulatorSet::try_new(
            vec![Some(accumulator)],
            &new_unbounded_state_memory(),
        )?);
        let factories = [factory];
        let (source, first) = source.fork();
        let first = first.into_owned(&factories, &mut |_| Ok(()))?;
        assert_eq!(cloned_value(first)?, ScalarValue::Int64(Some(0)));
        assert_eq!(source_value(&source), ScalarValue::Int64(Some(0)));

        let (source, second) = source.fork();
        let second = second.into_owned(&factories, &mut |_| Ok(()))?;
        assert_eq!(cloned_value(second)?, ScalarValue::Int64(Some(0)));
        let source = source.into_owned(&factories, &mut |_| Ok(()))?;
        assert_eq!(cloned_value(source)?, ScalarValue::Int64(Some(0)));
        Ok(())
    }

    #[test]
    fn clone_callback_failures_poison_the_retained_source() {
        for failure in [
            CloneFailure::State,
            CloneFailure::Create(1),
            CloneFailure::Create(2),
            CloneFailure::Merge(1),
            CloneFailure::Merge(2),
        ] {
            let probe = CloneProbe::new(failure, 1, 0);
            let factories = [consuming_factory(&probe)];
            let (source, fork) =
                consuming_source(&probe, &new_unbounded_state_memory()).fork();
            let mut fork = Some(fork);
            let error =
                SharedAccumulatorSet::take_exclusive(&mut fork, &factories, &mut |_| {
                    Ok(())
                })
                .unwrap_err();
            assert!(error.to_string().contains("failed"), "{failure:?}: {error}");
            assert!(fork.is_some(), "failed COW must restore the shared slot");
            assert_poisoned(&source, matches!(failure, CloneFailure::State));
            assert_poisoned(fork.as_ref().unwrap(), false);
            assert_eq!(probe.state_calls.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn source_restoration_memory_failure_discards_uncharged_state() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let memory = MemoryConsumer::new("restore test").register(&pool);
        let probe = CloneProbe::new(CloneFailure::None, 1, 4096);
        let factories = [consuming_factory(&probe)];
        let (source, fork) = consuming_source(&probe, &memory).fork();
        let error = fork.into_owned(&factories, &mut |_| Ok(())).unwrap_err();
        assert!(
            matches!(error, DataFusionError::ResourcesExhausted(_)),
            "{error}"
        );
        assert_poisoned(&source, false);
        assert_eq!(pool.reserved(), size_of::<Option<Box<dyn Accumulator>>>());
        drop(source);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn fork_stops_before_second_slot_when_first_exceeds_pool() -> Result<()> {
        let probes = [
            CloneProbe::new(CloneFailure::None, 1, 4096),
            CloneProbe::new(CloneFailure::None, 1, 4096),
        ];
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let memory = MemoryConsumer::new("two-slot fork").register(&pool);
        let slots = probes
            .iter()
            .map(|probe| Some(consuming_accumulator(probe, 7)))
            .collect();
        let factories = probes.each_ref().map(consuming_factory);
        let (source, fork) =
            SharedAccumulatorSet::Owned(AccumulatorSet::try_new(slots, &memory)?).fork();

        let error = fork.into_owned(&factories, &mut |_| Ok(())).unwrap_err();
        assert!(
            matches!(error, DataFusionError::ResourcesExhausted(_)),
            "{error}"
        );
        assert_eq!(probes[0].state_calls.load(Ordering::SeqCst), 1);
        assert_eq!(probes[1].state_calls.load(Ordering::SeqCst), 0);
        assert_poisoned(&source, false);
        assert_eq!(
            pool.reserved(),
            2 * size_of::<Option<Box<dyn Accumulator>>>()
        );
        drop(source);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn clone_reservation_failure_preserves_the_restored_source() {
        let probe = CloneProbe::new(CloneFailure::None, 1, 0);
        let retained_size =
            size_of::<Option<Box<dyn Accumulator>>>() + size_of::<ConsumingAccumulator>();
        // Admit the staged slot table and deny its restored payload.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(
            retained_size + size_of::<Option<Box<dyn Accumulator>>>(),
        ));
        let memory = MemoryConsumer::new("clone test").register(&pool);
        let factories = [consuming_factory(&probe)];
        let (source, fork) = consuming_source(&probe, &memory).fork();
        let error = fork.into_owned(&factories, &mut |_| Ok(())).unwrap_err();
        assert!(
            matches!(error, DataFusionError::ResourcesExhausted(_)),
            "{error}"
        );
        assert_eq!(probe.state_calls.load(Ordering::SeqCst), 1);
        assert_eq!(source_value(&source), ScalarValue::Int64(Some(7)));
        assert_eq!(pool.reserved(), retained_size);
        drop(source);
        assert_eq!(pool.reserved(), 0);
    }

    fn offset(value: u64) -> PositionOffset {
        PositionOffset::try_new(value).unwrap()
    }

    fn aggregate_zero() -> AggregateId {
        AggregateId::try_new(0, 1).unwrap()
    }

    fn aggregate(index: usize, count: usize) -> AggregateId {
        AggregateId::try_new(index, count).unwrap()
    }

    #[test]
    fn checked_position_set_append_rejects_malformed_rows_without_detaching() {
        let first = offset(1);
        let second = offset(2);
        let third = offset(3);
        let history = AggregationPositions::try_from_entries([first, second]).unwrap();
        let mut tracking = PositionTrackingSet::new(vec![history].into_boxed_slice());
        let shared = tracking.clone();
        let before = tracking[0].clone();
        let before_fingerprint = tracking.fingerprint();

        for invalid in [second, first] {
            assert!(tracking.try_append(aggregate_zero(), invalid).is_err());
            assert_eq!(tracking[0], before);
            assert_eq!(tracking.fingerprint(), before_fingerprint);
            assert!(Arc::ptr_eq(&tracking.0, &shared.0));
        }

        tracking.try_append(aggregate_zero(), third).unwrap();
        assert_eq!(shared[0], before);
        assert_eq!(shared.fingerprint(), before_fingerprint);

        let independently_constructed = PositionTrackingSet::new(
            vec![AggregationPositions::try_from_entries([first, second, third]).unwrap()]
                .into_boxed_slice(),
        );
        assert_eq!(tracking[0], independently_constructed[0]);
        assert_eq!(
            tracking.fingerprint(),
            independently_constructed.fingerprint()
        );
    }

    #[test]
    fn checked_labeled_set_append_rejects_second_label_without_detaching() {
        let first = offset(1);
        let second = offset(2);
        let third = offset(3);
        let history =
            LabeledAggregationPositions::try_from_entries([(first, 1), (second, 2)])
                .unwrap();
        let mut tracking =
            LabeledPositionTrackingSet::new(vec![history].into_boxed_slice());
        let shared = tracking.clone();
        let before = tracking[0].clone();
        let before_fingerprint = tracking.fingerprint();

        assert!(tracking.try_append(aggregate_zero(), second, 3).is_err());
        assert_eq!(tracking[0], before);
        assert_eq!(tracking.fingerprint(), before_fingerprint);
        assert!(Arc::ptr_eq(&tracking.0, &shared.0));

        tracking.try_append(aggregate_zero(), third, 3).unwrap();
        assert_eq!(shared[0], before);
        assert_eq!(shared.fingerprint(), before_fingerprint);

        let independently_constructed = LabeledPositionTrackingSet::new(
            vec![
                LabeledAggregationPositions::try_from_entries([
                    (first, 1),
                    (second, 2),
                    (third, 3),
                ])
                .unwrap(),
            ]
            .into_boxed_slice(),
        );
        assert_eq!(tracking[0], independently_constructed[0]);
        assert_eq!(
            tracking.fingerprint(),
            independently_constructed.fingerprint()
        );
    }

    #[test]
    fn sparse_shared_updates_detach_only_the_middle_aggregate_payload() {
        let histories = (0..3)
            .map(|_| {
                AggregationPositions::try_from_entries([offset(0), offset(1)]).unwrap()
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let original = PositionTrackingSet::new(histories);
        let mut fork = original.clone();
        fork.try_append(aggregate(1, 3), offset(2)).unwrap();
        for index in 0..3 {
            assert_eq!(Arc::ptr_eq(&original.0[index], &fork.0[index]), index != 1);
            assert_eq!(original[index].as_slice(), &[offset(0), offset(1)]);
            let expected = if index == 1 {
                vec![offset(0), offset(1), offset(2)]
            } else {
                vec![offset(0), offset(1)]
            };
            assert_eq!(fork[index].as_slice(), expected);
        }
        let histories = (0..3)
            .map(|_| {
                LabeledAggregationPositions::try_from_entries([
                    (offset(0), 1),
                    (offset(1), 1),
                ])
                .unwrap()
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let original = LabeledPositionTrackingSet::new(histories);
        let mut fork = original.clone();
        fork.try_append(aggregate(1, 3), offset(2), 2).unwrap();
        for index in 0..3 {
            assert_eq!(Arc::ptr_eq(&original.0[index], &fork.0[index]), index != 1);
            assert_eq!(
                original[index].as_slice(),
                &[(offset(0), 1), (offset(1), 1)]
            );
            let expected = if index == 1 {
                vec![(offset(0), 1), (offset(1), 1), (offset(2), 2)]
            } else {
                vec![(offset(0), 1), (offset(1), 1)]
            };
            assert_eq!(fork[index].as_slice(), expected);
        }

        // Shared slots compare equal in O(1) even after another slot detaches.
        let cmp = |l: &PositionTrackingSet, r: &PositionTrackingSet| {
            let mut work = 0;
            let eq =
                super::super::try_compare_position_tracking(Some(l), Some(r), &mut |u| {
                    work += u;
                    Ok(())
                })
                .unwrap();
            (eq, work)
        };
        let base = PositionTrackingSet::new(
            vec![
                AggregationPositions::try_from_entries((0..64).map(offset)).unwrap(),
                AggregationPositions::try_from_entries([offset(0)]).unwrap(),
            ]
            .into_boxed_slice(),
        );
        assert_eq!(cmp(&base, &base.clone()), (true, 1));
        let (mut left, mut right) = (base.clone(), base);
        left.try_append(aggregate(1, 2), offset(1)).unwrap();
        right.try_append(aggregate(1, 2), offset(1)).unwrap();
        assert!(!left.shares_storage(&right) && Arc::ptr_eq(&left.0[0], &right.0[0]));
        assert_eq!(cmp(&left, &right), (true, 3));

        // Shared and detached PrimitiveValueSets keep NaN != NaN.
        let nan = super::AggregateValue::Float64(f64::NAN);
        let pbase = super::PrimitiveValueSet::new(vec![nan].into_boxed_slice());
        for other in [
            pbase.clone(),
            super::PrimitiveValueSet::new(vec![nan].into_boxed_slice()),
        ] {
            let mut work = 0;
            assert!(
                !pbase
                    .try_eq(&other, &mut |u| {
                        work += u;
                        Ok(())
                    })
                    .unwrap()
            );
            assert_ne!(pbase, other);
            assert_eq!(work, 1);
        }
    }
}
