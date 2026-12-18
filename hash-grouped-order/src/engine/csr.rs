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

//! Contiguous Pass 2 CSR storage and pre-keyed partition sorting helpers.

use std::ops::Range;
use std::time::Instant;

use crate::config::CooperativeBudget;
use crate::sort_partition::{PreKeyWidth, RowRef, SortOutcome, bounded};
use crate::stream::maybe_yield;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;

/// Contiguous Pass 2 CSR storage, optionally co-locating sequentially
/// extracted fixed-width `ORDER BY` keys alongside each [`RowRef`].
pub(super) enum CsrStorage {
    Rows(Vec<RowRef>),
    KeyedU64(Vec<(u64, RowRef)>),
    KeyedU128(Vec<([u64; 2], RowRef)>),
    KeyedU192(Vec<([u64; 3], RowRef)>),
    KeyedU256(Vec<([u64; 4], RowRef)>),
    KeyedU320(Vec<([u64; 5], RowRef)>),
    KeyedU384(Vec<([u64; 6], RowRef)>),
}

// Keep each operation shared across key widths while preserving typed entries.
// Pass 2 also binds the matching key extractor when requested.
macro_rules! dispatch_csr {
    ($storage:expr, |$entries:ident $(, $scatter:ident)?| $keyed:expr,
     |$rows:ident| $plain:expr) => {
        match $storage {
            $crate::engine::csr::CsrStorage::Rows($rows) => $plain,
            $crate::engine::csr::CsrStorage::KeyedU64($entries) => {
                $(let $scatter = $crate::sort_partition::PartitionSorter::scatter_batch_u64;)?
                $keyed
            }
            $crate::engine::csr::CsrStorage::KeyedU128($entries) => {
                $(let $scatter = $crate::sort_partition::PartitionSorter::scatter_batch_u128;)?
                $keyed
            }
            $crate::engine::csr::CsrStorage::KeyedU192($entries) => {
                $(let $scatter = $crate::sort_partition::PartitionSorter::scatter_batch_packed;)?
                $keyed
            }
            $crate::engine::csr::CsrStorage::KeyedU256($entries) => {
                $(let $scatter = $crate::sort_partition::PartitionSorter::scatter_batch_packed;)?
                $keyed
            }
            $crate::engine::csr::CsrStorage::KeyedU320($entries) => {
                $(let $scatter = $crate::sort_partition::PartitionSorter::scatter_batch_packed;)?
                $keyed
            }
            $crate::engine::csr::CsrStorage::KeyedU384($entries) => {
                $(let $scatter = $crate::sort_partition::PartitionSorter::scatter_batch_packed;)?
                $keyed
            }
        }
    };
}
pub(super) use dispatch_csr;

impl CsrStorage {
    pub(super) fn entry_bytes(width: PreKeyWidth) -> usize {
        match width {
            PreKeyWidth::U64 => size_of::<(u64, RowRef)>(),
            PreKeyWidth::U128 => size_of::<([u64; 2], RowRef)>(),
            PreKeyWidth::U192 => size_of::<([u64; 3], RowRef)>(),
            PreKeyWidth::U256 => size_of::<([u64; 4], RowRef)>(),
            PreKeyWidth::U320 => size_of::<([u64; 5], RowRef)>(),
            PreKeyWidth::U384 => size_of::<([u64; 6], RowRef)>(),
        }
    }

    pub(super) async fn allocate(
        width: Option<PreKeyWidth>,
        rows: usize,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Self {
        match width {
            Some(PreKeyWidth::U64) => Self::KeyedU64(
                filled_vec(rows, (0_u64, RowRef::new(0, 0)), budget, clock).await,
            ),
            Some(PreKeyWidth::U128) => Self::KeyedU128(
                filled_vec(rows, ([0_u64; 2], RowRef::new(0, 0)), budget, clock).await,
            ),
            Some(PreKeyWidth::U192) => Self::KeyedU192(
                filled_vec(rows, ([0_u64; 3], RowRef::new(0, 0)), budget, clock).await,
            ),
            Some(PreKeyWidth::U256) => Self::KeyedU256(
                filled_vec(rows, ([0_u64; 4], RowRef::new(0, 0)), budget, clock).await,
            ),
            Some(PreKeyWidth::U320) => Self::KeyedU320(
                filled_vec(rows, ([0_u64; 5], RowRef::new(0, 0)), budget, clock).await,
            ),
            Some(PreKeyWidth::U384) => Self::KeyedU384(
                filled_vec(rows, ([0_u64; 6], RowRef::new(0, 0)), budget, clock).await,
            ),
            None => Self::Rows(filled_vec(rows, RowRef::new(0, 0), budget, clock).await),
        }
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        fn bytes<T>(values: &Vec<T>) -> usize {
            values.capacity() * size_of::<T>()
        }
        dispatch_csr!(self, |entries| bytes(entries), |rows| bytes(rows))
    }

    #[inline]
    pub(super) fn is_keyed(&self) -> bool {
        !matches!(self, Self::Rows(_))
    }

    #[inline]
    pub(super) fn push_gather_range(&self, range: Range<usize>, out: &mut Vec<RowRef>) {
        dispatch_csr!(
            self,
            |entries| out.extend(entries[range].iter().map(|&(_, row)| row)),
            |rows| out.extend(rows[range].iter().copied())
        );
    }
}

async fn filled_vec<T: Copy>(
    len: usize,
    value: T,
    budget: CooperativeBudget,
    clock: &mut Instant,
) -> Vec<T> {
    let quantum = budget.rows_per_quantum;
    let mut vec = Vec::with_capacity(len);
    while vec.len() < len {
        vec.resize((vec.len() + quantum).min(len), value);
        maybe_yield(budget, clock).await;
    }
    vec
}

pub(super) async fn sort_large_prekeyed<K: bounded::RadixKey>(
    entries: &mut [(K, RowRef)],
    emit_groups: &[u32],
    csr_offsets: &[usize],
    budget: CooperativeBudget,
    clock: &mut Instant,
    reservation: &MemoryReservation,
) -> Result<usize> {
    let quantum = budget.rows_per_quantum;
    let mut already = 0;
    for block in emit_groups.chunks(quantum) {
        for &gid in block {
            let (start, end) = (csr_offsets[gid as usize], csr_offsets[gid as usize + 1]);
            if end - start <= quantum {
                continue;
            }
            let outcome = bounded::sort_prekeyed(
                &mut entries[start..end],
                budget,
                clock,
                reservation,
            )
            .await?;
            already += usize::from(outcome == SortOutcome::SkippedAlreadyOrdered);
        }
        maybe_yield(budget, clock).await;
    }
    Ok(already)
}

pub(super) fn sort_small_prekeyed<K: Ord>(slice: &mut [(K, RowRef)]) -> SortOutcome {
    if slice.windows(2).all(|w| w[0] <= w[1]) {
        SortOutcome::SkippedAlreadyOrdered
    } else {
        slice.sort_unstable();
        SortOutcome::Sorted
    }
}
