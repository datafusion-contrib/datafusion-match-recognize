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

//! Reusable storage for deduplicating successor NFA states on one row.
//!
//! Staged successors live in a single emission-ordered `next_active` vector so
//! every row preserves SQL:2016 lexical priority order by construction. A
//! generation-tagged primary slot table gives constant-time first-peer lookup
//! per NFA state without clearing per row, and [`OverflowIndex`] indexes
//! additional non-equivalent peers by proof hashes in ascending emission order.
//!
//! The index retains capacity across rows; new peers admit growth before publication.

use crate::execution::common::memory::try_reserve_accounted;
use crate::execution::matching::row_loop::types::ActiveThread;
#[cfg(test)]
use datafusion::common::utils::proxy::VecAllocExt;
use datafusion::common::{DataFusionError, HashMap, Result};
use datafusion::execution::memory_pool::MemoryReservation;
use std::mem::size_of;

/// Complete proof hashes available for one overflow state.
///
/// Hashes only filter exact equivalence comparisons; equal hashes do not prove
/// that two states are equivalent.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OverflowKeys {
    pub history: Option<u64>,
    pub values: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Chain {
    head: Option<usize>,
    tail: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct IndexedState {
    next_slot: usize,
    next: [Option<usize>; 2],
}

const HISTORY_LINK: usize = 0;
const VALUE_LINK: usize = 1;

fn resource_error(label: &str, detail: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!(
        "MATCH_RECOGNIZE {label} storage could not grow: {detail}"
    ))
}

fn append_to_chain(
    map: &mut HashMap<u64, Chain>,
    entries: &mut [IndexedState],
    entry_idx: usize,
    key: u64,
    link: usize,
) {
    let chain = map.entry(key).or_default();
    if let Some(tail) = chain.tail {
        debug_assert!(tail < entry_idx);
        entries[tail].next[link] = Some(entry_idx);
    } else {
        chain.head = Some(entry_idx);
    }
    chain.tail = Some(entry_idx);
}

fn try_reserve_map(
    map: &mut HashMap<u64, Chain>,
    memory: &MemoryReservation,
    key: Option<u64>,
    label: &str,
) -> Result<()> {
    let Some(key) = key else { return Ok(()) };
    if map.len() < map.capacity() || map.contains_key(&key) {
        return Ok(());
    }
    let before = map.allocation_size();
    let estimate = before.max(8 * size_of::<(u64, Chain)>());
    memory
        .try_grow(estimate)
        .map_err(|error| resource_error(label, error))?;
    if let Err(error) = map.try_reserve(1) {
        memory.shrink(estimate);
        return Err(resource_error(label, error));
    }
    let actual = map.allocation_size().saturating_sub(before);
    if actual > estimate {
        memory.grow(actual - estimate);
    } else if estimate > actual {
        memory.shrink(estimate - actual);
    }
    Ok(())
}

/// Complete proof-hash index into emission-ordered non-primary successors in
/// `next_active`.
///
/// This is lookup metadata only. Exact comparison remains the proof of state
/// equivalence, while `next_active` remains the sole owner of threads and
/// emission order. Because higher-priority threads are always emitted first,
/// existing entries are never replaced in place.
pub(crate) struct OverflowIndex {
    history: HashMap<u64, Chain>,
    values: HashMap<u64, Chain>,
    entries: Vec<IndexedState>,
    memory: MemoryReservation,
}

impl OverflowIndex {
    pub(crate) fn new(memory: &MemoryReservation) -> Self {
        Self {
            history: HashMap::new(),
            values: HashMap::new(),
            entries: Vec::new(),
            memory: memory.new_empty(),
        }
    }

    /// Reserve metadata for the proof keys of one overflow entry.
    pub(crate) fn try_reserve_append(&mut self, keys: OverflowKeys) -> Result<()> {
        if keys.history.is_none() && keys.values.is_none() {
            return Ok(());
        }
        try_reserve_accounted(
            &mut self.entries,
            &self.memory,
            1,
            "overflow index entries",
        )?;
        try_reserve_map(
            &mut self.history,
            &self.memory,
            keys.history,
            "overflow history index",
        )?;
        try_reserve_map(
            &mut self.values,
            &self.memory,
            keys.values,
            "overflow value index",
        )
    }

    /// Publish one already-reserved entry referencing `next_slot` in `next_active`.
    pub(crate) fn append_reserved(&mut self, keys: OverflowKeys, next_slot: usize) {
        if keys.history.is_none() && keys.values.is_none() {
            return;
        }
        let entry_idx = self.entries.len();
        debug_assert!(entry_idx < self.entries.capacity());
        self.entries.push(IndexedState {
            next_slot,
            next: [None; 2],
        });
        if let Some(key) = keys.history {
            append_to_chain(
                &mut self.history,
                &mut self.entries,
                entry_idx,
                key,
                HISTORY_LINK,
            );
        }
        if let Some(key) = keys.values {
            append_to_chain(
                &mut self.values,
                &mut self.entries,
                entry_idx,
                key,
                VALUE_LINK,
            );
        }
    }

    /// Iterate candidate `next_active` slots matching either proof key in
    /// ascending emission order.
    pub(crate) fn candidates(
        &self,
        keys: OverflowKeys,
    ) -> impl Iterator<Item = usize> + '_ {
        Candidates {
            entries: &self.entries,
            history: keys
                .history
                .and_then(|key| self.history.get(&key).and_then(|chain| chain.head)),
            values: keys
                .values
                .and_then(|key| self.values.get(&key).and_then(|chain| chain.head)),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Indexed entries and retained table capacity visited by [`Self::reset`].
    pub(crate) fn reset_work_units(&self) -> usize {
        let history = if self.history.is_empty() {
            0
        } else {
            self.history.capacity()
        };
        let values = if self.values.is_empty() {
            0
        } else {
            self.values.capacity()
        };
        self.entries
            .len()
            .saturating_add(history)
            .saturating_add(values)
    }

    /// Clear logical entries while retaining capacity for a new-key rebuild.
    pub(crate) fn reset(&mut self) {
        self.history.clear();
        self.values.clear();
        self.entries.clear();
    }

    #[cfg(test)]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.history
            .allocation_size()
            .saturating_add(self.values.allocation_size())
            .saturating_add(self.entries.allocated_size())
    }
}

struct Candidates<'a> {
    entries: &'a [IndexedState],
    history: Option<usize>,
    values: Option<usize>,
}

impl Iterator for Candidates<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        let entry_idx = match (self.history, self.values) {
            (Some(history), Some(values)) if history < values => {
                self.history = self.entries[history].next[HISTORY_LINK];
                history
            }
            (Some(history), Some(values)) if values < history => {
                self.values = self.entries[values].next[VALUE_LINK];
                values
            }
            (Some(index), Some(_)) => {
                self.history = self.entries[index].next[HISTORY_LINK];
                self.values = self.entries[index].next[VALUE_LINK];
                index
            }
            (Some(index), None) => {
                self.history = self.entries[index].next[HISTORY_LINK];
                index
            }
            (None, Some(index)) => {
                self.values = self.entries[index].next[VALUE_LINK];
                index
            }
            (None, None) => return None,
        };
        Some(self.entries[entry_idx].next_slot)
    }
}

/// Mutable buffers used to deduplicate successor states for the current row.
pub(crate) struct DedupArena<'a> {
    /// Emission-ordered staged successors for the next row.
    pub next_active: &'a mut Vec<ActiveThread>,
    /// Index into `next_active` of the first (highest-priority) staged thread
    /// per state ID for `cur_row_gen`.
    pub next_primary_slot: &'a mut [usize],
    pub next_gen_flags: &'a mut [u32],
    pub cur_row_gen: u32,
    pub memory: &'a mut MemoryReservation,
    pub overflow_index: &'a mut OverflowIndex,
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::sync::Arc;

    fn reservation(pool: &Arc<dyn MemoryPool>) -> MemoryReservation {
        MemoryConsumer::new("overflow-index-test").register(pool)
    }

    fn keys(history: Option<u64>, values: Option<u64>) -> OverflowKeys {
        OverflowKeys { history, values }
    }

    fn append(index: &mut OverflowIndex, keys: OverflowKeys, next_slot: usize) {
        index.try_reserve_append(keys).unwrap();
        index.append_reserved(keys, next_slot);
    }

    #[test]
    fn candidates_merge_ascending_chains_in_emission_slot_order() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let memory = reservation(&pool);
        let mut index = OverflowIndex::new(&memory);

        append(&mut index, keys(Some(10), Some(20)), 2);
        append(&mut index, keys(Some(11), Some(20)), 5);
        append(&mut index, keys(Some(10), Some(21)), 9);
        assert_eq!(
            index
                .candidates(keys(Some(10), Some(20)))
                .collect::<Vec<_>>(),
            [2, 5, 9]
        );
        assert_eq!(
            index.candidates(keys(Some(10), None)).collect::<Vec<_>>(),
            [2, 9]
        );
        assert_eq!(
            index.candidates(keys(None, Some(20))).collect::<Vec<_>>(),
            [2, 5]
        );
    }

    #[test]
    fn reset_rebuilds_new_keys_without_pool_growth_and_keeps_accounting_exact() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let memory = reservation(&pool);
        let mut index = OverflowIndex::new(&memory);
        for slot in 0..4 {
            append(
                &mut index,
                keys(Some(slot as u64), Some(slot as u64)),
                slot + 10,
            );
        }
        let retained = index.retained_bytes();
        assert_eq!(pool.reserved(), retained);

        index.reset();
        assert_eq!(pool.reserved(), retained);
        assert!(index.is_empty());

        for slot in 0..4 {
            append(
                &mut index,
                keys(Some(slot as u64 + 100), Some(slot as u64 + 200)),
                slot + 20,
            );
        }
        assert!(index.candidates(keys(Some(0), None)).next().is_none());
        for slot in 0..4 {
            let key = keys(Some(slot as u64 + 100), Some(slot as u64 + 200));
            assert_eq!(index.candidates(key).collect::<Vec<_>>(), [slot + 20]);
        }
        assert_eq!(index.retained_bytes(), retained);
        assert_eq!(pool.reserved(), retained);

        drop(index);
        drop(memory);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn pool_failure_before_append_publication_leaves_index_empty() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let memory = reservation(&pool);
        let mut index = OverflowIndex::new(&memory);
        index.entries.try_reserve_exact(1).unwrap();
        index.memory.try_resize(index.retained_bytes()).unwrap();
        let retained = index.retained_bytes();
        let blocker = memory.new_empty();
        blocker.try_grow(4096 - retained).unwrap();

        // A successor with no proof keys needs no index entry, even at the limit.
        append(&mut index, keys(None, None), 0);
        let error = index
            .try_reserve_append(keys(Some(1), Some(2)))
            .expect_err("index growth must be admitted before publication");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(index.is_empty());
        assert!(index.candidates(keys(Some(1), Some(2))).next().is_none());
        assert_eq!(index.retained_bytes(), retained);
        drop(blocker);
        assert_eq!(pool.reserved(), retained);
    }
}
