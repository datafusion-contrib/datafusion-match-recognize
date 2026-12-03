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

pub(crate) async fn sort<T: Copy + Ord, C: Into<SortColumns>>(
    values: &mut [T],
    fields: Vec<SortField>,
    mut columns: impl FnMut(&[T], &mut ScratchReservation<'_>) -> Result<C>,
    budget: CooperativeBudget,
    clock: &mut Instant,
    memory: &MemoryReservation,
) -> Result<SortOutcome> {
    let mut scratch = ScratchReservation::new(memory);
    let quantum = budget.rows_per_quantum;
    let count = values.len().div_ceil(quantum);
    type Run<'a, T> = (Rows, Vec<(usize, T)>, ScratchReservation<'a>);
    type Entry<'a, T> = Reverse<(Row<'a>, T, usize, usize)>;
    scratch.try_grow(
        count * (size_of::<Run<'_, T>>() + size_of::<Entry<'_, T>>())
            + values.len() * size_of::<(usize, T)>(),
    )?;
    let converter = RowConverter::new(fields)?;
    let mut runs: Vec<Run<'_, T>> = Vec::with_capacity(count);
    let mut ordered = true;
    for chunk in values.chunks(quantum) {
        let mut run_memory = ScratchReservation::new(memory);
        let arrays = columns(chunk, &mut run_memory)?.into();
        let gathered_bytes = arrays.size();
        run_memory.try_resize(gathered_bytes)?;
        let keys = arrays.convert(&converter)?;
        run_memory.try_grow(super::estimated_row_encoded_bytes(&keys))?;
        drop(arrays);
        run_memory.shrink(gathered_bytes);
        let chunk_ordered = (1..chunk.len()).all(|i| {
            keys.row(i - 1)
                .cmp(&keys.row(i))
                .then_with(|| chunk[i - 1].cmp(&chunk[i]))
                .is_le()
        });
        ordered &= chunk_ordered
            && runs.last().is_none_or(|(prev_keys, prev_run, _)| {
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
        runs.push((keys, run, run_memory));
        maybe_yield(budget, clock).await;
    }
    if ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    let entry = |run_id: usize, index: usize| {
        let (keys, run, _) = &runs[run_id];
        let (row, value) = run[index];
        Reverse((keys.row(row), value, run_id, index))
    };
    let mut heap = BinaryHeap::with_capacity(count);
    for i in 0..count {
        heap.push(entry(i, 0));
        if (i + 1) % quantum == 0 {
            maybe_yield(budget, clock).await;
        }
    }
    for chunk in values.chunks_mut(quantum) {
        for out in chunk {
            let Reverse((_, value, run, index)) =
                heap.pop().expect("one heap row per output row");
            *out = value;
            if index + 1 < runs[run].1.len() {
                heap.push(entry(run, index + 1));
            }
        }
        maybe_yield(budget, clock).await;
    }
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
    let quantum = budget.rows_per_quantum;
    let count = values.len().div_ceil(quantum);
    type Run<K, T> = Vec<(K, T)>;
    type Entry<K, T> = Reverse<(K, T, usize, usize)>;
    scratch.try_grow(
        count * (size_of::<Run<K, T>>() + size_of::<Entry<K, T>>())
            + values.len() * size_of::<(K, T)>(),
    )?;
    let mut runs: Vec<Run<K, T>> = Vec::with_capacity(count);
    let mut ordered = true;
    for chunk in values.chunks(quantum) {
        let mut run = Vec::with_capacity(chunk.len());
        extract(chunk, &mut run);
        let chunk_ordered = run.windows(2).all(|w| w[0] <= w[1]);
        ordered &= chunk_ordered
            && runs
                .last()
                .is_none_or(|prev| prev[prev.len() - 1] <= run[0]);
        if !chunk_ordered {
            run.sort_unstable();
        }
        runs.push(run);
        maybe_yield(budget, clock).await;
    }
    if ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    let entry = |run_id: usize, index: usize| {
        let (key, value) = runs[run_id][index];
        Reverse((key, value, run_id, index))
    };
    let mut heap = BinaryHeap::with_capacity(count);
    for i in 0..count {
        heap.push(entry(i, 0));
        if (i + 1) % quantum == 0 {
            maybe_yield(budget, clock).await;
        }
    }
    for chunk in values.chunks_mut(quantum) {
        for out in chunk {
            let mut top = heap.peek_mut().expect("one heap row per output row");
            let Reverse((_, value, run, index)) = *top;
            *out = value;
            if index + 1 < runs[run].len() {
                let (key, next_val) = runs[run][index + 1];
                *top = Reverse((key, next_val, run, index + 1));
            } else {
                PeekMut::pop(top);
            }
        }
        maybe_yield(budget, clock).await;
    }
    Ok(SortOutcome::Sorted)
}

/// Cooperatively sort a large slice of already-keyed `(K, T)` entries in place.
///
/// Sorts `quantum`-sized runs in place (zero allocation when already ordered or
/// fitting in a single run), and merges multiple runs with a pool-accounted copy.
pub(crate) async fn sort_prekeyed<K: Copy + Ord, T: Copy + Ord>(
    entries: &mut [(K, T)],
    budget: CooperativeBudget,
    clock: &mut Instant,
    memory: &MemoryReservation,
) -> Result<SortOutcome> {
    if entries.len() <= 1 {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    let quantum = budget.rows_per_quantum.max(1);
    let count = entries.len().div_ceil(quantum);
    let mut ordered = true;
    let mut prev_last: Option<(K, T)> = None;
    for chunk in entries.chunks_mut(quantum) {
        let chunk_ordered = chunk.windows(2).all(|w| w[0] <= w[1]);
        ordered &= chunk_ordered && prev_last.is_none_or(|prev| prev <= chunk[0]);
        if !chunk_ordered {
            chunk.sort_unstable();
        }
        prev_last = Some(chunk[chunk.len() - 1]);
        maybe_yield(budget, clock).await;
    }
    if ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    if count <= 1 {
        return Ok(SortOutcome::Sorted);
    }

    type Entry<K, T> = Reverse<(K, T, usize, usize)>;
    let mut scratch = ScratchReservation::new(memory);
    let copy_bytes = entries
        .len()
        .checked_mul(size_of::<(K, T)>())
        .and_then(|n| n.checked_add(count.checked_mul(size_of::<Entry<K, T>>())?))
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
    let mut heap = BinaryHeap::with_capacity(count);
    for run_id in 0..count {
        let start = run_id * quantum;
        let (key, value) = src[start];
        heap.push(Reverse((key, value, run_id, start)));
        if (run_id + 1) % quantum == 0 {
            maybe_yield(budget, clock).await;
        }
    }
    for chunk in entries.chunks_mut(quantum) {
        for out in chunk {
            let mut top = heap.peek_mut().expect("one heap row per output row");
            let Reverse((key, value, run_id, idx)) = *top;
            *out = (key, value);
            let run_end = ((run_id + 1) * quantum).min(src.len());
            if idx + 1 < run_end {
                let (next_key, next_val) = src[idx + 1];
                *top = Reverse((next_key, next_val, run_id, idx + 1));
            } else {
                PeekMut::pop(top);
            }
        }
        maybe_yield(budget, clock).await;
    }
    Ok(SortOutcome::Sorted)
}

pub(crate) fn gather(
    rows: &[RowRef],
    order: &[Vec<ArrayRef>],
    scratch: &mut ScratchReservation<'_>,
) -> Result<SortColumns> {
    let mut indices = Vec::with_capacity(rows.len());
    for row in rows {
        indices.push((row.batch_idx as usize, row.row_idx as usize));
    }
    let arrays = super::row_format::gather_sort_columns(order, &mut indices)?;
    scratch.try_grow(arrays.size())?;
    Ok(arrays)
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

    async fn poll_with_yields(
        sorting: impl Future<Output = Result<SortOutcome>>,
        deny: bool,
    ) -> Result<usize> {
        let mut sorting = Box::pin(sorting);
        let mut pending = 0;
        loop {
            match futures::poll!(sorting.as_mut()) {
                std::task::Poll::Pending => pending += 1,
                std::task::Poll::Ready(result) => {
                    if deny {
                        assert!(matches!(
                            result,
                            Err(datafusion::common::DataFusionError::ResourcesExhausted(
                                _
                            ))
                        ));
                    } else {
                        assert_eq!(result?, SortOutcome::Sorted);
                    }
                    return Ok(pending);
                }
            }
        }
    }

    #[tokio::test]
    async fn sorted_run_preparation_and_merge_yield_preserve_ties_and_refund_denial()
    -> Result<()> {
        let key = |v: u32| v % 11;
        for deny in [true, false] {
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(if deny { 1 } else { 64 * 1024 }));
            let owner = MemoryConsumer::new("cooperative sort").register(&pool);
            let mut ids = (0..129).collect::<Vec<u32>>();
            let mut expected = ids.clone();
            expected.sort_by_key(|&id| key(id));
            let mut clock = Instant::now();
            let pending = poll_with_yields(
                sort(
                    &mut ids,
                    vec![SortField::new(DataType::UInt32)],
                    |run, _| {
                        Ok(vec![Arc::new(UInt32Array::from_iter_values(
                            run.iter().copied().map(key),
                        )) as ArrayRef])
                    },
                    YIELD_BUDGET,
                    &mut clock,
                    &owner,
                ),
                deny,
            )
            .await?;
            if deny {
                assert_eq!(pending, 0);
            } else {
                assert_eq!(ids, expected);
                assert!(pending >= 2 * 129_usize.div_ceil(7));
            }
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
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
            |chunk, scratch| gather(chunk, &order, scratch),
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
        let key = |v: u32| [u64::from(v % 11), u64::from(v % 5)];
        for deny in [true, false] {
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(if deny { 1 } else { 64 * 1024 }));
            let owner = MemoryConsumer::new("cooperative keyed sort").register(&pool);
            let mut ids = (0..129).collect::<Vec<u32>>();
            let mut expected = ids.clone();
            expected.sort_by_key(|&id| key(id));
            let mut clock = Instant::now();
            let pending = poll_with_yields(
                sort_keyed(
                    &mut ids,
                    |chunk, out| {
                        out.extend(chunk.iter().copied().map(|id| (key(id), id)));
                    },
                    YIELD_BUDGET,
                    &mut clock,
                    &owner,
                ),
                deny,
            )
            .await?;
            if deny {
                assert_eq!(pending, 0);
            } else {
                assert_eq!(ids, expected);
                assert!(pending >= 2 * 129_usize.div_ceil(7));
            }
            assert_eq!(pool.reserved(), 0);
        }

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
        let key = |v: u32| [u64::from(v % 11), u64::from(v % 5)];
        for deny in [true, false] {
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(if deny { 1 } else { 64 * 1024 }));
            let owner = MemoryConsumer::new("cooperative prekeyed sort").register(&pool);
            let mut entries: Vec<_> = (0..129_u32).map(|id| (key(id), id)).collect();
            let mut expected = entries.clone();
            expected.sort();
            let mut clock = Instant::now();
            let pending = poll_with_yields(
                sort_prekeyed(&mut entries, YIELD_BUDGET, &mut clock, &owner),
                deny,
            )
            .await?;
            if !deny {
                assert_eq!(entries, expected);
                assert!(pending >= 2 * 129_usize.div_ceil(7));
            }
            assert_eq!(pool.reserved(), 0);
        }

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
                    |chunk, scratch| gather(chunk, &order, scratch),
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
}
