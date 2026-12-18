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

//! Bounded sorted runs for unusually large logical partitions or sets of
//! distinct keys. Small groups continue to use the native L1 sorter.
use super::row_format::SortColumns;
use super::{RowRef, SortOutcome};
use crate::config::CooperativeBudget;
use crate::gather::ScratchReservation;
use crate::stream::maybe_yield;
use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::row::{Row, RowConverter, Rows, SortField};
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::binary_heap::PeekMut;
use std::time::Instant;

type MergeEntry<K> = Reverse<(K, usize, usize)>;

fn sort_run<T: Copy + Ord>(run: &mut [T], ordered: &mut bool, prev_last: &mut Option<T>) {
    let chunk_ordered = run.windows(2).all(|w| w[0] <= w[1]);
    *ordered &= chunk_ordered && prev_last.is_none_or(|prev| prev <= run[0]);
    if !chunk_ordered {
        run.sort_unstable();
    }
    *prev_last = Some(run[run.len() - 1]);
}

fn flat_item<T: Copy>(buf: &[T], quantum: usize, run: usize, idx: usize) -> Option<T> {
    if idx < quantum {
        buf.get(run * quantum + idx).copied()
    } else {
        None
    }
}

async fn merge_runs<K: Ord, Out>(
    output: &mut [Out],
    mut next: impl FnMut(usize, usize) -> Option<K>,
    mut project: impl FnMut(K) -> Out,
    budget: CooperativeBudget,
    clock: &mut Instant,
) {
    let quantum = budget.rows_per_quantum.max(1);
    let run_count = output.len().div_ceil(quantum);
    let mut heap: BinaryHeap<MergeEntry<K>> = BinaryHeap::with_capacity(run_count);
    for run_id in 0..run_count {
        if let Some(key) = next(run_id, 0) {
            heap.push(Reverse((key, run_id, 0)));
        }
        if (run_id + 1) % quantum == 0 {
            maybe_yield(budget, clock).await;
        }
    }
    for chunk in output.chunks_mut(quantum) {
        for out in chunk {
            let mut top = heap.peek_mut().expect("one heap row per output row");
            let (run_id, next_idx) = (top.0.1, top.0.2 + 1);
            let Reverse((key, _, _)) = if let Some(next_key) = next(run_id, next_idx) {
                std::mem::replace(&mut *top, Reverse((next_key, run_id, next_idx)))
            } else {
                PeekMut::pop(top)
            };
            *out = project(key);
        }
        maybe_yield(budget, clock).await;
    }
}

pub(crate) async fn sort<T: Copy + Ord, C: Into<SortColumns>>(
    values: &mut [T],
    fields: Vec<SortField>,
    mut columns: impl FnMut(&[T]) -> Result<C>,
    budget: CooperativeBudget,
    clock: &mut Instant,
    memory: &MemoryReservation,
) -> Result<SortOutcome> {
    let mut scratch = ScratchReservation::new(memory);
    let quantum = budget.rows_per_quantum.max(1);
    let count = values.len().div_ceil(quantum);
    type Run<T> = (Rows, Vec<(usize, T)>);
    let heap_bytes =
        usize::from(count > 1) * count * size_of::<MergeEntry<(Row<'_>, T)>>();
    scratch.try_grow(
        count * size_of::<Run<T>>() + heap_bytes + values.len() * size_of::<(usize, T)>(),
    )?;
    let converter = RowConverter::new(fields)?;
    let mut runs: Vec<Run<T>> = Vec::with_capacity(count);
    let mut ordered = true;
    for chunk in values.chunks(quantum) {
        let arrays = columns(chunk)?.into();
        let gathered_bytes = arrays.size();
        scratch.try_grow(gathered_bytes)?;
        let keys = arrays.convert(&converter)?;
        scratch.try_grow(keys.size())?;
        drop(arrays);
        scratch.shrink(gathered_bytes);
        let chunk_ordered = (1..chunk.len()).all(|i| {
            keys.row(i - 1)
                .cmp(&keys.row(i))
                .then_with(|| chunk[i - 1].cmp(&chunk[i]))
                .is_le()
        });
        ordered &= chunk_ordered
            && runs.last().is_none_or(|(prev_keys, prev_run)| {
                let (prev_row, prev_val) = prev_run[prev_run.len() - 1];
                prev_keys
                    .row(prev_row)
                    .cmp(&keys.row(0))
                    .then_with(|| prev_val.cmp(&chunk[0]))
                    .is_le()
            });
        let mut run = chunk.iter().copied().enumerate().collect::<Vec<_>>();
        if !chunk_ordered {
            run.sort_unstable_by(|(a, left), (b, right)| {
                keys.row(*a)
                    .cmp(&keys.row(*b))
                    .then_with(|| left.cmp(right))
            });
        }
        runs.push((keys, run));
        maybe_yield(budget, clock).await;
    }
    if ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    if count <= 1 {
        for (out, &(_, value)) in values.iter_mut().zip(&runs[0].1) {
            *out = value;
        }
        return Ok(SortOutcome::Sorted);
    }
    merge_runs(
        values,
        |r, i| runs[r].1.get(i).map(|&(row, v)| (runs[r].0.row(row), v)),
        |(_, v)| v,
        budget,
        clock,
    )
    .await;
    Ok(SortOutcome::Sorted)
}

pub(crate) async fn sort_keyed<K: Copy + Ord, T: Copy + Ord>(
    values: &mut [T],
    mut extract: impl FnMut(&[T], &mut Vec<(K, T)>),
    budget: CooperativeBudget,
    clock: &mut Instant,
    memory: &MemoryReservation,
) -> Result<SortOutcome> {
    if values.len() <= 1 {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    let mut scratch = ScratchReservation::new(memory);
    let quantum = budget.rows_per_quantum.max(1);
    let count = values.len().div_ceil(quantum);
    let heap_bytes = usize::from(count > 1) * count * size_of::<MergeEntry<(K, T)>>();
    scratch.try_grow(values.len() * size_of::<(K, T)>() + heap_bytes)?;
    let mut runs = Vec::with_capacity(values.len());
    let mut ordered = true;
    let mut prev_last = None;
    for chunk in values.chunks(quantum) {
        let start = runs.len();
        extract(chunk, &mut runs);
        sort_run(&mut runs[start..], &mut ordered, &mut prev_last);
        maybe_yield(budget, clock).await;
    }
    if ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    if count <= 1 {
        for (out, &(_, value)) in values.iter_mut().zip(&runs) {
            *out = value;
        }
        return Ok(SortOutcome::Sorted);
    }
    merge_runs(
        values,
        |r, i| flat_item(&runs, quantum, r, i),
        |(_, v)| v,
        budget,
        clock,
    )
    .await;
    Ok(SortOutcome::Sorted)
}

/// Fixed-width unsigned big-endian sortable key supporting in-place MSD radix sort.
pub(crate) trait RadixKey: Copy + Ord {
    fn zero() -> Self;
    fn diff_or(self, base: Self, acc: Self) -> Self;
    fn highest_bit(self) -> Option<usize>;
    /// Extract the 8-bit window `[shift .. shift + 8)` (LSB = bit 0).
    fn bits8(self, shift: usize) -> usize;
}

impl RadixKey for u64 {
    #[inline(always)]
    fn zero() -> Self {
        0
    }

    #[inline(always)]
    fn diff_or(self, base: Self, acc: Self) -> Self {
        acc | (self ^ base)
    }

    #[inline(always)]
    fn highest_bit(self) -> Option<usize> {
        (self != 0).then(|| 63 - self.leading_zeros() as usize)
    }

    #[inline(always)]
    fn bits8(self, shift: usize) -> usize {
        ((self >> shift) & 0xFF) as usize
    }
}

impl<const W: usize> RadixKey for [u64; W] {
    #[inline(always)]
    fn zero() -> Self {
        [0; W]
    }

    #[inline(always)]
    fn diff_or(self, base: Self, acc: Self) -> Self {
        std::array::from_fn(|i| acc[i] | (self[i] ^ base[i]))
    }

    #[inline(always)]
    fn highest_bit(self) -> Option<usize> {
        // `[u64; W]` stores most-significant word first (`self[0]` is MSW).
        for (i, &w) in self.iter().enumerate() {
            if w != 0 {
                return Some((W - 1 - i) * 64 + (63 - w.leading_zeros() as usize));
            }
        }
        None
    }

    #[inline(always)]
    fn bits8(self, shift: usize) -> usize {
        let word_from_lsb = shift >> 6;
        let bit_in_word = shift & 63;
        let w = W - 1 - word_from_lsb;
        let lo = self[w] >> bit_in_word;
        let combined = if bit_in_word > 56 && w > 0 {
            lo | (self[w - 1] << (64 - bit_in_word))
        } else {
            lo
        };
        (combined & 0xFF) as usize
    }
}

const RADIX_BUCKETS: usize = 256;
/// Bucket size at or below which in-place MSD switches to L1-hot `sort_unstable`.
const MSD_LEAF_ROWS: usize = 1024;

struct ScanResult {
    ordered: bool,
    top_bit: Option<usize>,
    counts: Option<[usize; RADIX_BUCKETS]>,
}

/// Cooperatively sort a large slice of already-keyed `(K, T)` entries in place.
///
/// Uses an in-place top-8-bit MSD (American Flag) radix partition with a
/// sample-predicted single-pass ordered/histogram scan and L1-hot `sort_unstable`
/// leaves, requiring zero scratch copy for normal key distributions. Only
/// degenerate `> quantum` buckets with all-identical keys fall back to
/// pool-accounted bounded run merge.
pub(crate) async fn sort_prekeyed<K: RadixKey, T: Copy + Ord>(
    entries: &mut [(K, T)],
    budget: CooperativeBudget,
    clock: &mut Instant,
    memory: &MemoryReservation,
) -> Result<SortOutcome> {
    if entries.len() <= 1 {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    let quantum = budget.rows_per_quantum.max(1);
    if entries.len() <= quantum {
        if entries.windows(2).all(|w| w[0] <= w[1]) {
            return Ok(SortOutcome::SkippedAlreadyOrdered);
        }
        entries.sort_unstable();
        return Ok(SortOutcome::Sorted);
    }

    let root = scan_ordered_and_counts(entries, quantum, budget, clock).await;
    if root.ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }

    let leaf = MSD_LEAF_ROWS.min(quantum);
    // `(lo, hi)` sub-ranges; only the initial root reuses its pre-scan
    // (guaranteed `len > leaf` because `entries.len() > quantum >= leaf`),
    // while sub-buckets compute `scan_ordered_and_counts` lazily on pop so
    // each stays L2-hot into permutation.
    let mut root = Some(root);
    let mut stack: Vec<(usize, usize)> = vec![(0, entries.len())];
    let mut work = 0usize;

    while let Some((lo, hi)) = stack.pop() {
        let len = hi - lo;
        if len <= leaf {
            debug_assert!(root.is_none());
            entries[lo..hi].sort_unstable();
            work += len;
            if work >= quantum {
                maybe_yield(budget, clock).await;
                work = 0;
            }
            continue;
        }
        let scan = match root.take() {
            Some(scan) => scan,
            None => {
                let scan =
                    scan_ordered_and_counts(&entries[lo..hi], quantum, budget, clock)
                        .await;
                if scan.ordered {
                    work = 0;
                    continue;
                }
                scan
            }
        };
        let Some(tb) = scan.top_bit else {
            // All keys in `entries[lo..hi]` are identical; sort ties cooperatively.
            if len <= quantum {
                entries[lo..hi].sort_unstable();
                maybe_yield(budget, clock).await;
            } else {
                merge_sort_prekeyed(&mut entries[lo..hi], budget, clock, memory).await?;
            }
            work = 0;
            continue;
        };

        let shift = tb.saturating_sub(7);
        let counts = match scan.counts {
            Some(c) => c,
            None => count_buckets(&entries[lo..hi], shift, quantum, budget, clock).await,
        };
        let mut starts = [0usize; RADIX_BUCKETS];
        let mut ends = [0usize; RADIX_BUCKETS];
        let mut sum = 0usize;
        for b in 0..RADIX_BUCKETS {
            starts[b] = sum;
            sum += counts[b];
            ends[b] = sum;
        }
        let mut cursors = starts;
        let slice = &mut entries[lo..hi];
        work = 0;
        for b in 0..RADIX_BUCKETS {
            while cursors[b] < ends[b] {
                let idx = cursors[b];
                let mut item = slice[idx];
                let mut target = item.0.bits8(shift);
                if target == b {
                    cursors[b] = idx + 1;
                    work += 1;
                    if work >= quantum {
                        maybe_yield(budget, clock).await;
                        work = 0;
                    }
                    continue;
                }
                loop {
                    let dst = cursors[target];
                    cursors[target] = dst + 1;
                    std::mem::swap(&mut item, &mut slice[dst]);
                    work += 1;
                    target = item.0.bits8(shift);
                    if target == b {
                        slice[idx] = item;
                        cursors[b] = idx + 1;
                        work += 1;
                        break;
                    }
                    if work >= quantum {
                        maybe_yield(budget, clock).await;
                        work = 0;
                    }
                }
                if work >= quantum {
                    maybe_yield(budget, clock).await;
                    work = 0;
                }
            }
        }

        for b in (0..RADIX_BUCKETS).rev() {
            if counts[b] > 1 {
                stack.push((lo + starts[b], lo + ends[b]));
            }
        }
    }
    Ok(SortOutcome::Sorted)
}

async fn count_buckets<K: RadixKey, T: Copy>(
    entries: &[(K, T)],
    shift: usize,
    quantum: usize,
    budget: CooperativeBudget,
    clock: &mut Instant,
) -> [usize; RADIX_BUCKETS] {
    let mut counts = [0usize; RADIX_BUCKETS];
    for chunk in entries.chunks(quantum) {
        for &(key, _) in chunk {
            counts[key.bits8(shift)] += 1;
        }
        maybe_yield(budget, clock).await;
    }
    counts
}

/// Scan `entries` once to detect already-ordered input, find the highest
/// differing key bit, and speculatively accumulate 256-way bucket counts from a
/// 64-row sample's top bit (exact whenever the sample captures the highest bit).
async fn scan_ordered_and_counts<K: RadixKey, T: Copy + Ord>(
    entries: &[(K, T)],
    quantum: usize,
    budget: CooperativeBudget,
    clock: &mut Instant,
) -> ScanResult {
    let first_key = entries[0].0;
    let mut sample_diff = K::zero();
    let last = entries.len() - 1;
    for s in 1..=63usize {
        let idx = (last * s) / 63;
        sample_diff = entries[idx].0.diff_or(first_key, sample_diff);
    }

    let mut diff = K::zero();
    let mut ordered = true;
    let mut prev = entries[0];
    if let Some(sample_tb) = sample_diff.highest_bit() {
        let pred_shift = sample_tb.saturating_sub(7);
        let mut counts = [0usize; RADIX_BUCKETS];
        for chunk in entries.chunks(quantum) {
            if ordered {
                for &item in chunk {
                    diff = item.0.diff_or(first_key, diff);
                    ordered &= prev <= item;
                    prev = item;
                    counts[item.0.bits8(pred_shift)] += 1;
                }
            } else {
                for &(key, _) in chunk {
                    diff = key.diff_or(first_key, diff);
                    counts[key.bits8(pred_shift)] += 1;
                }
            }
            maybe_yield(budget, clock).await;
        }
        let top_bit = diff.highest_bit();
        ScanResult {
            ordered,
            top_bit,
            counts: (top_bit == Some(sample_tb)).then_some(counts),
        }
    } else {
        for chunk in entries.chunks(quantum) {
            if ordered {
                for &item in chunk {
                    diff = item.0.diff_or(first_key, diff);
                    ordered &= prev <= item;
                    prev = item;
                }
            } else {
                for &(key, _) in chunk {
                    diff = key.diff_or(first_key, diff);
                }
            }
            maybe_yield(budget, clock).await;
        }
        ScanResult {
            ordered,
            top_bit: diff.highest_bit(),
            counts: None,
        }
    }
}

async fn merge_sort_prekeyed<K: Copy + Ord, T: Copy + Ord>(
    entries: &mut [(K, T)],
    budget: CooperativeBudget,
    clock: &mut Instant,
    memory: &MemoryReservation,
) -> Result<()> {
    let quantum = budget.rows_per_quantum.max(1);
    let count = entries.len().div_ceil(quantum);
    let mut ordered = true;
    let mut prev_last = None;
    for chunk in entries.chunks_mut(quantum) {
        sort_run(chunk, &mut ordered, &mut prev_last);
        maybe_yield(budget, clock).await;
    }
    if ordered || count <= 1 {
        return Ok(());
    }
    let mut scratch = ScratchReservation::new(memory);
    let copy_bytes = entries
        .len()
        .checked_mul(size_of::<(K, T)>())
        .and_then(|n| n.checked_add(count.checked_mul(size_of::<MergeEntry<(K, T)>>())?))
        .ok_or_else(|| {
            datafusion::common::DataFusionError::ResourcesExhausted(
                "HashGroupedOrder prekeyed sort scratch overflow".to_string(),
            )
        })?;
    scratch.try_grow(copy_bytes)?;
    let mut src = Vec::new();
    src.try_reserve_exact(entries.len()).map_err(|e| {
        datafusion::common::DataFusionError::ResourcesExhausted(e.to_string())
    })?;
    for chunk in entries.chunks(quantum) {
        src.extend_from_slice(chunk);
        maybe_yield(budget, clock).await;
    }
    merge_runs(
        entries,
        |r, i| flat_item(&src, quantum, r, i),
        std::convert::identity,
        budget,
        clock,
    )
    .await;
    Ok(())
}

pub(crate) fn gather(rows: &[RowRef], order: &[Vec<ArrayRef>]) -> Result<SortColumns> {
    let mut indices: Vec<_> = rows
        .iter()
        .map(|row| (row.batch_idx as usize, row.row_idx as usize))
        .collect();
    super::row_format::gather_sort_columns(order, &mut indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::UInt32Array;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::sync::Arc;

    const YIELD_BUDGET: CooperativeBudget = CooperativeBudget {
        rows_per_quantum: 7,
        poll_time_slice: None,
        yield_every_quantum: true,
    };

    #[derive(Clone, Copy)]
    enum SortKind {
        RowFormat,
        Keyed,
        Prekeyed,
    }

    async fn check_cooperative_sort(kind: SortKind) -> Result<()> {
        let key = |v: u32| [u64::from(v % 11), u64::from(v % 5)];
        let ids: Vec<u32> = (0..129).collect();
        let mut expected = ids.clone();
        expected.sort_by_key(|&id| match kind {
            SortKind::RowFormat => [u64::from(id % 11), 0],
            SortKind::Keyed | SortKind::Prekeyed => key(id),
        });
        for deny in [true, false] {
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(if deny { 1 } else { 64 * 1024 }));
            let owner = MemoryConsumer::new("cooperative sort").register(&pool);
            let mut clock = Instant::now();
            let mut actual = ids.clone();
            let mut entries: Vec<_> =
                ids.iter().copied().map(|id| (key(id), id)).collect();
            let mut pending = 0;
            let result = {
                let mut sorting = Box::pin(async {
                    match kind {
                        SortKind::RowFormat => {
                            sort(
                                &mut actual,
                                vec![SortField::new(DataType::UInt32)],
                                |run| {
                                    Ok(vec![Arc::new(UInt32Array::from_iter_values(
                                        run.iter().copied().map(|v| v % 11),
                                    ))
                                        as ArrayRef])
                                },
                                YIELD_BUDGET,
                                &mut clock,
                                &owner,
                            )
                            .await
                        }
                        SortKind::Keyed => {
                            sort_keyed(
                                &mut actual,
                                |chunk, out| {
                                    out.extend(
                                        chunk.iter().copied().map(|id| (key(id), id)),
                                    );
                                },
                                YIELD_BUDGET,
                                &mut clock,
                                &owner,
                            )
                            .await
                        }
                        SortKind::Prekeyed => {
                            sort_prekeyed(&mut entries, YIELD_BUDGET, &mut clock, &owner)
                                .await
                        }
                    }
                });
                loop {
                    match futures::poll!(sorting.as_mut()) {
                        std::task::Poll::Pending => pending += 1,
                        std::task::Poll::Ready(result) => break result,
                    }
                }
            };
            if deny && !matches!(kind, SortKind::Prekeyed) {
                assert!(matches!(
                    result,
                    Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
                ));
                assert_eq!(pending, 0);
            } else {
                assert_eq!(result?, SortOutcome::Sorted);
                if matches!(kind, SortKind::Prekeyed) {
                    assert!(entries.iter().all(|&(k, id)| k == key(id)));
                    actual = entries.into_iter().map(|(_, id)| id).collect();
                }
                assert_eq!(actual, expected);
                assert!(pending >= 2 * 129_usize.div_ceil(7));
            }
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
    }

    #[tokio::test]
    async fn sorted_run_preparation_and_merge_yield_preserve_ties_and_refund_denial()
    -> Result<()> {
        check_cooperative_sort(SortKind::RowFormat).await
    }

    #[tokio::test]
    async fn wide_keys_must_fit_alongside_gathered_arrays() {
        use datafusion::arrow::array::StringArray;

        let wide = "x".repeat(8192);
        let order = vec![vec![
            Arc::new(StringArray::from(vec![wide.as_str(), "a"])) as ArrayRef
        ]];
        let mut rows = [RowRef::new(0, 0), RowRef::new(0, 1)];
        // Either the gathered strings or their encoded keys fit alone.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(12 * 1024));
        let owner = MemoryConsumer::new("wide key sort").register(&pool);
        let result = sort(
            &mut rows,
            vec![SortField::new(DataType::Utf8)],
            |chunk| gather(chunk, &order),
            CooperativeBudget::default(),
            &mut Instant::now(),
            &owner,
        )
        .await;
        assert!(matches!(
            result,
            Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn keyed_runs_preserve_ties_yield_and_refund_denial() -> Result<()> {
        check_cooperative_sort(SortKind::Keyed).await?;

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let owner =
            MemoryConsumer::new("cooperative keyed already ordered").register(&pool);
        let mut ordered = (0..40_u32).collect::<Vec<_>>();
        let mut clock = Instant::now();
        let outcome = sort_keyed(
            &mut ordered,
            |chunk, out| out.extend(chunk.iter().copied().map(|id| (u64::from(id), id))),
            YIELD_BUDGET,
            &mut clock,
            &owner,
        )
        .await?;
        assert_eq!(outcome, SortOutcome::SkippedAlreadyOrdered);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn prekeyed_runs_preserve_ties_yield_and_refund_denial() -> Result<()> {
        check_cooperative_sort(SortKind::Prekeyed).await?;

        // Already-ordered multi-run input skips merge with zero memory reservation.
        let zero_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
        let zero_owner =
            MemoryConsumer::new("prekeyed already ordered").register(&zero_pool);
        let mut ordered: Vec<_> = (0..40_u32).map(|id| (u64::from(id), id)).collect();
        let outcome =
            sort_prekeyed(&mut ordered, YIELD_BUDGET, &mut Instant::now(), &zero_owner)
                .await?;
        assert_eq!(outcome, SortOutcome::SkippedAlreadyOrdered);
        assert_eq!(zero_pool.reserved(), 0);
        Ok(())
    }

    async fn check_equal_key_ties(keyed: bool) -> Result<()> {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let owner = MemoryConsumer::new("bounded sort ties").register(&pool);
        let sort_rows = async |rows: &mut [RowRef], keys: [u32; 4], budget| {
            if keyed {
                sort_keyed(
                    rows,
                    |chunk, out| {
                        out.extend(
                            chunk
                                .iter()
                                .copied()
                                .map(|r| (u64::from(keys[r.row_idx as usize]), r)),
                        );
                    },
                    budget,
                    &mut Instant::now(),
                    &owner,
                )
                .await
            } else {
                let order =
                    [vec![Arc::new(UInt32Array::from(keys.to_vec())) as ArrayRef]];
                sort(
                    rows,
                    vec![SortField::new(DataType::UInt32)],
                    |chunk| gather(chunk, &order),
                    budget,
                    &mut Instant::now(),
                    &owner,
                )
                .await
            }
        };
        // Single-run ties, ordered runs with a reversed boundary, and an
        // unsorted first run followed by reversed equal-key rows in the next.
        for (keys, input, quantum, expected) in [
            ([7; 4], &[1, 0][..], 8, &[0, 1][..]),
            ([7; 4], &[2, 3, 0, 1][..], 2, &[0, 1, 2, 3][..]),
            ([20, 10, 30, 30], &[0, 1, 3, 2][..], 2, &[1, 0, 2, 3][..]),
        ] {
            let budget = CooperativeBudget {
                rows_per_quantum: quantum,
                poll_time_slice: None,
                yield_every_quantum: false,
            };
            let mut rows = input.iter().map(|&r| RowRef::new(0, r)).collect::<Vec<_>>();
            let expected = expected
                .iter()
                .map(|&r| RowRef::new(0, r))
                .collect::<Vec<_>>();
            assert_eq!(
                sort_rows(&mut rows, keys, budget).await?,
                SortOutcome::Sorted
            );
            assert_eq!(rows, expected);
            // Both single-run and cross-run equal keys still fast-skip once
            // their RowRefs are ordered.
            if keys == [7; 4] {
                assert_eq!(
                    sort_rows(&mut rows, keys, budget).await?,
                    SortOutcome::SkippedAlreadyOrdered
                );
            }
        }
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn bounded_sort_equal_keys_break_ties_by_row_ref() -> Result<()> {
        check_equal_key_ties(false).await
    }

    #[tokio::test]
    async fn bounded_sort_keyed_equal_keys_break_ties_by_row_ref() -> Result<()> {
        check_equal_key_ties(true).await
    }

    #[tokio::test]
    async fn prekeyed_msd_radix_covers_multi_level_wide_and_equal_key_ties() -> Result<()>
    {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let owner = MemoryConsumer::new("radix prekeyed").register(&pool);
        let mut clock = Instant::now();

        // Low-cardinality keys with multiple levels and duplicate keys.
        let mut odd: Vec<(u64, u32)> =
            (0..120u32).map(|i| (((i * 37) % 19) as u64, i)).collect();
        let mut expected_odd = odd.clone();
        expected_odd.sort();
        assert_eq!(
            sort_prekeyed(&mut odd, YIELD_BUDGET, &mut clock, &owner).await?,
            SortOutcome::Sorted
        );
        assert_eq!(odd, expected_odd);

        // Multi-word `[u64; 2]` crossing the 64-bit word boundary (`shift` in 57..63).
        let mut wide: Vec<([u64; 2], u32)> = (0..120u32)
            .map(|i| {
                let hi = u64::from(i % 5);
                let lo = (u64::from((i * 29) % 64) << 58) | u64::from(i % 7);
                ([hi, lo], i)
            })
            .collect();
        let mut expected_wide = wide.clone();
        expected_wide.sort();
        assert_eq!(
            sort_prekeyed(&mut wide, YIELD_BUDGET, &mut clock, &owner).await?,
            SortOutcome::Sorted
        );
        assert_eq!(wide, expected_wide);

        // Reversed tie payloads across buckets break ties by payload.
        let mut rev_ties: Vec<(u64, u32)> =
            (0..64u32).rev().map(|i| ((i % 7) as u64, i)).collect();
        let mut expected_rev = rev_ties.clone();
        expected_rev.sort();
        assert_eq!(
            sort_prekeyed(&mut rev_ties, YIELD_BUDGET, &mut clock, &owner).await?,
            SortOutcome::Sorted
        );
        assert_eq!(rev_ties, expected_rev);

        // Outlier bit missed by the 64-row sample exercises the recount path,
        // and singleton buckets at level 1 verify write-back from `buf`.
        let mut outlier: Vec<(u64, u32)> = (0..200u32)
            .rev()
            .map(|i| {
                (
                    if i == 1 {
                        1u64 << 40
                    } else {
                        u64::from(i % 13)
                    },
                    i,
                )
            })
            .collect();
        let mut expected_outlier = outlier.clone();
        expected_outlier.sort();
        assert_eq!(
            sort_prekeyed(&mut outlier, YIELD_BUDGET, &mut clock, &owner).await?,
            SortOutcome::Sorted
        );
        assert_eq!(outlier, expected_outlier);

        // Multi-level radix descent across 3 digit levels with an already-ordered
        // level-1 bucket (consumes `root` once, skips ordered sub-buckets, and
        // pushes/pops multiple levels down to leaf sorts).
        let mut multi: Vec<(u64, u32)> = (0..96u32)
            .map(|i| {
                let key = if i < 32 {
                    u64::from(i) << 10
                } else {
                    let j = i - 32;
                    (u64::from(1 + (j % 2)) << 24)
                        | (u64::from((j * 5) % 3) << 10)
                        | u64::from((j * 7) % 13)
                };
                (key, i)
            })
            .collect();
        let mut expected_multi = multi.clone();
        expected_multi.sort();
        assert_eq!(
            sort_prekeyed(&mut multi, YIELD_BUDGET, &mut clock, &owner).await?,
            SortOutcome::Sorted
        );
        assert_eq!(multi, expected_multi);

        // Equal-key large slice exercises the bounded merge fallback and respects pool denial.
        let mut eq_rev: Vec<(u64, u32)> = (0..64u32).rev().map(|i| (42u64, i)).collect();
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
        let tiny_owner = MemoryConsumer::new("eq deny").register(&tiny_pool);
        assert!(matches!(
            sort_prekeyed(&mut eq_rev, YIELD_BUDGET, &mut clock, &tiny_owner).await,
            Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(tiny_pool.reserved(), 0);
        let mut expected_eq = eq_rev.clone();
        expected_eq.sort();
        assert_eq!(
            sort_prekeyed(&mut eq_rev, YIELD_BUDGET, &mut clock, &owner).await?,
            SortOutcome::Sorted
        );
        assert_eq!(eq_rev, expected_eq);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }
}
