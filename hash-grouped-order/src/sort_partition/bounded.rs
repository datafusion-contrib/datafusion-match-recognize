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
    let mut prev_last = None;
    for chunk in entries.chunks_mut(quantum) {
        sort_run(chunk, &mut ordered, &mut prev_last);
        maybe_yield(budget, clock).await;
    }
    if ordered {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    if count <= 1 {
        return Ok(SortOutcome::Sorted);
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
    Ok(SortOutcome::Sorted)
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
            if deny {
                assert!(matches!(
                    result,
                    Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
                ));
                if !matches!(kind, SortKind::Prekeyed) {
                    assert_eq!(pending, 0);
                }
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
}
