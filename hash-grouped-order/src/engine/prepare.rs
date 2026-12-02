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

//! Pass 2 preparation: pruning, CSR scatter, large-partition sorting, and gather plans.

use std::time::Instant;

use super::csr::{CsrStorage, dispatch_csr, sort_large_prekeyed};
use super::group_key::normalize_group_key_type;
use super::{InMemoryGroupedEngine, is_resources_exhausted};
use crate::config::{CooperativeBudget, GroupEmitOrder, InputOrderHint};
use crate::gather::ScratchReservation;
use crate::sort_partition::{RowRef, SortOutcome, bounded};
use crate::stream::maybe_yield;
use datafusion::arrow::array::UInt32Array;
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::compute::take;
use datafusion::arrow::row::SortField;
use datafusion::common::{Result, internal_err};
use datafusion::logical_expr::EmitTo;

struct PruneStats {
    groups: usize,
    dead: usize,
    dropped: usize,
    rows: usize,
    max_small: usize,
    has_large: bool,
}

impl InMemoryGroupedEngine {
    /// Prune dead partitions (when a [`crate::filter::PartitionMaskExtractor`] is installed),
    /// compute CSR prefix-sum offsets over surviving partitions only, and
    /// prepare Pass 2 chunked scatter.
    ///
    /// Returns `Ok(true)` if scatter is needed (`N_surviving > 0`), or
    /// `Ok(false)` when zero rows survive (nothing to emit).
    pub(crate) async fn prepare_emission(
        &mut self,
        target: usize,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<bool> {
        if self.group_counts.is_empty() {
            self.clear_metadata_and_release();
            return Ok(false);
        }
        let stats = self.prune_and_build_offsets(budget, clock).await?;
        if stats.rows != 0 {
            self.scatter_into_csr(&stats, budget, clock).await?;
            self.build_emit_order(budget, clock).await?;
            self.group_values = None;
            self.reservation
                .try_resize(self.current_accounted_bytes())?;
            let mut already = 0;
            if stats.has_large
                && !self.order_by.is_empty()
                && self.input_order_hint != InputOrderHint::Linear
            {
                already += self.sort_large_partitions(budget, clock).await?;
            }
            if !self.csr.is_keyed()
                && (stats.max_small <= 1
                    || self.input_order_hint == InputOrderHint::Linear
                    || self.order_by.is_empty())
            {
                self.sorter = None;
                self.order_columns = Vec::new();
                self.retained_order_bytes = 0;
                self.reservation
                    .try_resize(self.current_accounted_bytes())?;
            }
            already += self
                .prepare_small_sorters(stats.max_small, budget, clock)
                .await?;
            self.reservation
                .try_resize(self.current_accounted_bytes())?;
            let output = stats.rows.min(target).min(budget.rows_per_quantum);
            self.init_gather_and_zero_buf(output)?;
            self.init_optional_gather_plans(output, budget, clock)
                .await?;
            self.metrics
                .groups_sort_skipped_already_ordered
                .add(already);
        }
        self.metrics.groups_total.add(stats.groups);
        self.metrics.groups_pruned_pre_sort.add(stats.dead);
        self.metrics.rows_pruned_pre_sort.add(stats.dropped);
        if stats.rows == 0 {
            self.clear_metadata_and_release();
        }
        Ok(stats.rows != 0)
    }

    async fn prune_and_build_offsets(
        &mut self,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<PruneStats> {
        let quantum = budget.rows_per_quantum;
        let groups = self.group_counts.len();
        self.reservation.try_resize(
            self.current_accounted_bytes()
                + (groups + 1) * size_of::<usize>()
                + groups * size_of::<u32>(),
        )?;
        self.csr_offsets = Vec::with_capacity(groups + 1);
        self.csr_offsets.push(0);
        self.emit_groups = Vec::with_capacity(groups);
        let required = self
            .filter
            .as_ref()
            .map(|f| f.required_mask())
            .filter(|&req| req != 0);
        let min_rows = self.filter.as_ref().map_or(1, |f| f.min_partition_rows());
        let max_rows = self.filter.as_ref().and_then(|f| f.max_partition_rows());
        let mut dropped = 0;
        let mut rows = 0;
        let mut max_small = 0;
        let mut has_large = false;
        for (block, counts) in self.group_counts.chunks_mut(quantum).enumerate() {
            for (i, count) in counts.iter_mut().enumerate() {
                let gid = block * quantum + i;
                let len = *count as usize;
                let mask_pruned =
                    required.is_some_and(|req| self.group_masks[gid] & req != req);
                let len_pruned = len < min_rows || max_rows.is_some_and(|max| len > max);
                if mask_pruned || len_pruned {
                    dropped += len;
                    *count = 0;
                } else {
                    rows += len;
                    if len <= quantum {
                        max_small = max_small.max(len);
                    } else {
                        has_large = true;
                    }
                    self.emit_groups.push(gid as u32);
                }
                self.csr_offsets.push(rows);
            }
            maybe_yield(budget, clock).await;
        }
        let dead = groups - self.emit_groups.len();
        Ok(PruneStats {
            groups,
            dead,
            dropped,
            rows,
            max_small,
            has_large,
        })
    }

    async fn scatter_into_csr(
        &mut self,
        stats: &PruneStats,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<()> {
        let quantum = budget.rows_per_quantum;
        let groups = stats.groups;
        let rows = stats.rows;
        self.group_masks = Vec::new();
        self.intern_scratch = Vec::new();
        let mut pre_key_width = if self.input_order_hint != InputOrderHint::Linear
            && !self.order_by.is_empty()
            && (stats.max_small > 1 || stats.has_large)
        {
            self.sorter
                .as_ref()
                .and_then(|s| s.pre_key_width(self.order_col_null_mask))
        } else {
            None
        };
        let cursor_bytes = groups * size_of::<usize>();
        if let Some(width) = pre_key_width {
            let needed = self
                .current_accounted_bytes()
                .saturating_add(rows.saturating_mul(CsrStorage::entry_bytes(width)))
                .saturating_add(cursor_bytes);
            match self.reservation.try_resize(needed) {
                Ok(()) => {}
                Err(err) if is_resources_exhausted(&err) => {
                    // Tight memory pool: fall back to 8 B/row CSR without spilling.
                    pre_key_width = None;
                }
                Err(err) => return Err(err),
            }
        }
        if pre_key_width.is_none() {
            self.reservation.try_resize(
                self.current_accounted_bytes()
                    + rows * size_of::<RowRef>()
                    + cursor_bytes,
            )?;
        }
        self.csr = CsrStorage::allocate(pre_key_width, rows, budget, clock).await;
        let mut write_cursors = Vec::with_capacity(groups);
        for chunk in self.csr_offsets[..groups].chunks(quantum) {
            write_cursors.extend_from_slice(chunk);
            maybe_yield(budget, clock).await;
        }
        let mut global_row = 0;
        let mut until_yield = quantum;
        for (batch_idx, batch) in self.batches.iter().enumerate() {
            let mut row = 0;
            while row < batch.num_rows() {
                let take = until_yield.min(batch.num_rows() - row);
                let gids = &self.row_group_ids[global_row..global_row + take];
                dispatch_csr!(
                    &mut self.csr,
                    |entries, scatter| {
                        let sorter = self.sorter.as_ref().expect("pre-key sorter");
                        scatter(
                            sorter,
                            &self.order_columns[batch_idx],
                            batch_idx as u32,
                            row,
                            gids,
                            &self.group_counts,
                            &mut write_cursors,
                            entries,
                            self.order_col_null_mask,
                        )?;
                        row += take;
                    },
                    |csr_rows| {
                        for &gid in gids {
                            let gid = gid as usize;
                            if self.group_counts[gid] != 0 {
                                let dst = &mut write_cursors[gid];
                                csr_rows[*dst] =
                                    RowRef::new(batch_idx as u32, row as u32);
                                *dst += 1;
                            }
                            row += 1;
                        }
                    }
                );
                global_row += take;
                until_yield -= take;
                if until_yield == 0 && global_row < self.total_rows {
                    maybe_yield(budget, clock).await;
                    until_yield = quantum;
                }
            }
        }
        drop(write_cursors);
        self.row_group_ids = Vec::new();
        if self.csr.is_keyed() {
            // Every surviving row now carries its exact sortable key in CSR.
            self.order_columns = Vec::new();
            self.retained_order_bytes = 0;
            self.sorter = None;
        }
        self.reservation
            .try_resize(self.current_accounted_bytes())?;
        Ok(())
    }

    async fn sort_large_partitions(
        &mut self,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<usize> {
        let quantum = budget.rows_per_quantum;
        let mut already = 0;
        dispatch_csr!(
            &mut self.csr,
            |entries| {
                already += sort_large_prekeyed(
                    entries,
                    &self.emit_groups,
                    &self.csr_offsets,
                    budget,
                    clock,
                    &self.reservation,
                )
                .await?;
            },
            |csr_rows| {
                // Finish fallible large sorts before a single row is published;
                // denied scratch can still spill and replay the original input.
                // Preparing packed keys retains handles for every input batch
                // in one pass. For fragmented inputs, gather just the sources
                // of each bounded sort run instead.
                let mut pack_keys = self.order_columns.len() <= quantum;
                let sorter = self.sorter.as_mut().unwrap();
                let before_handles = self.reservation.size();
                for block in self.emit_groups.chunks(quantum) {
                    for &gid in block {
                        let (start, end) = (
                            self.csr_offsets[gid as usize],
                            self.csr_offsets[gid as usize + 1],
                        );
                        if end - start <= quantum {
                            continue;
                        }
                        let packed = if pack_keys {
                            match sorter
                                .try_sort_large_fixed(
                                    &mut csr_rows[start..end],
                                    &self.order_columns,
                                    self.any_order_nulls,
                                    budget,
                                    clock,
                                    &self.reservation,
                                )
                                .await
                            {
                                Err(err) if is_resources_exhausted(&err) => None,
                                result => result?,
                            }
                        } else {
                            None
                        };
                        let outcome = if let Some(outcome) = packed {
                            outcome
                        } else {
                            if pack_keys {
                                // Optional packed scratch must not crowd out
                                // the row-key sort that can fit the same input.
                                sorter.clear_prepared_columns();
                                self.reservation.resize(before_handles);
                                pack_keys = false;
                            }
                            let fields = self
                                .order_by
                                .iter()
                                .map(|key| {
                                    Ok(SortField::new_with_options(
                                        key.expr.data_type(&self.input_schema)?,
                                        key.options,
                                    ))
                                })
                                .collect::<Result<_>>()?;
                            bounded::sort(
                                &mut csr_rows[start..end],
                                fields,
                                |rows, scratch| {
                                    bounded::gather(rows, &self.order_columns, scratch)
                                },
                                budget,
                                clock,
                                &self.reservation,
                            )
                            .await?
                        };
                        already +=
                            usize::from(outcome == SortOutcome::SkippedAlreadyOrdered);
                    }
                    maybe_yield(budget, clock).await;
                }
            }
        );
        Ok(already)
    }

    fn init_gather_and_zero_buf(&mut self, output: usize) -> Result<()> {
        self.reservation.try_grow(output * size_of::<RowRef>())?;
        self.gather_rows = Vec::with_capacity(output);
        if let Some(skip) = &mut self.skip_gather {
            let needed_bytes = skip
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s)
                .filter_map(|(i, _)| {
                    let f = self.input_schema.field(i);
                    (!f.is_nullable()).then(|| {
                        crate::gather::non_null_placeholder_bytes(f.data_type(), output)
                    })?
                })
                .max()
                .unwrap_or(0);
            if needed_bytes > 0 {
                let words = needed_bytes.div_ceil(size_of::<u128>());
                let bytes = words * size_of::<u128>();
                match self.reservation.try_grow(bytes) {
                    Ok(()) => {
                        self.zero_buf = Some(Buffer::from_vec(vec![0_u128; words]));
                        self.zero_buf_rows = output;
                    }
                    Err(err) if is_resources_exhausted(&err) => {
                        // Tight pool: gather non-nullable skipped columns normally.
                        for (i, s) in skip.iter_mut().enumerate() {
                            if *s && !self.input_schema.field(i).is_nullable() {
                                *s = false;
                            }
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(())
    }

    async fn prepare_small_sorters(
        &mut self,
        max_small: usize,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<usize> {
        let quantum = budget.rows_per_quantum;
        let mut already = 0;
        if !self.csr.is_keyed()
            && max_small > 1
            && self.input_order_hint != InputOrderHint::Linear
            && !self.order_by.is_empty()
        {
            let sorter = self.sorter.as_mut().unwrap();
            sorter
                .prepare_columns(
                    &self.order_columns,
                    Some(&self.reservation),
                    Some((budget, clock)),
                )
                .await?;
            sorter.reserve_small(max_small, self.any_order_nulls, &self.reservation)?;
            // Encoded key sizes depend on the partition's values. Finish
            // these fallible sorts while a denial can still trigger spill.
            if sorter.uses_row_format() {
                let CsrStorage::Rows(csr_rows) = &mut self.csr else {
                    unreachable!()
                };
                let mut work = 0usize;
                for &gid in &self.emit_groups {
                    let gid = gid as usize;
                    let slice =
                        &mut csr_rows[self.csr_offsets[gid]..self.csr_offsets[gid + 1]];
                    if (2..=quantum).contains(&slice.len()) {
                        let outcome = sorter.sort_partition_prepared(
                            slice,
                            &self.order_columns,
                            self.any_order_nulls,
                            Some(&self.reservation),
                        )?;
                        already +=
                            usize::from(outcome == SortOutcome::SkippedAlreadyOrdered);
                        work += slice.len();
                    } else {
                        work += 1;
                    }
                    if work >= quantum {
                        maybe_yield(budget, clock).await;
                        work = 0;
                    }
                }
                self.sorter = None;
                self.order_columns = Vec::new();
                self.retained_order_bytes = 0;
            }
        }
        Ok(already)
    }

    async fn init_optional_gather_plans(
        &mut self,
        output: usize,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<()> {
        match crate::gather::build_byte_view_plans(
            &self.input_schema,
            &self.batches,
            self.skip_gather.as_deref(),
            &self.partition_col_indices,
            self.share_byte_views,
            &self.reservation,
            budget,
            clock,
        )
        .await
        {
            Ok(plans) => self.byte_view_plans = plans,
            Err(err) if is_resources_exhausted(&err) => {
                // Tight pool: scratch was released; use the normal gather path.
            }
            Err(err) => return Err(err),
        }
        // Optional locality scratch must never force a spill, and dense
        // batch bucketing stays O(output) only when batches <= output.
        if self.batches.len() >= 4
            && output >= 64
            && self.batches.len() <= output
            && output <= u32::MAX as usize
        {
            let bytes = crate::gather::BatchBucketPlan::required_bytes(
                self.batches.len(),
                output,
            );
            match self.reservation.try_grow(bytes) {
                Ok(()) => {
                    self.bucket_plan = Some(crate::gather::BatchBucketPlan::new(
                        self.batches.len(),
                        output,
                    ))
                }
                Err(err) if is_resources_exhausted(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    pub(super) async fn build_emit_order(
        &mut self,
        budget: CooperativeBudget,
        clock: &mut Instant,
    ) -> Result<()> {
        if self.emit_groups.len() <= 1 || self.emit_order == GroupEmitOrder::Unordered {
            return Ok(());
        }
        let mut surviving = std::mem::take(&mut self.emit_groups);

        // GroupEmitOrder::PartitionKeyOrder: sort ONLY the G_surviving distinct
        // partition keys (`O(G log G)` instead of `O(N log N)`).
        let Some(mut gv) = self.group_values.take() else {
            return internal_err!(
                "HashGroupedOrder missing GroupValues when sorting partition keys"
            );
        };
        let fields = self
            .partition_by
            .iter()
            .zip(&self.partition_sort_options)
            .map(|(expr, &options)| {
                Ok(SortField::new_with_options(
                    normalize_group_key_type(&expr.data_type(&self.input_schema)?)?,
                    options,
                ))
            })
            .collect::<Result<_>>()?;
        let all_keys = gv.emit(EmitTo::All)?;
        drop(gv);
        // Release `GroupValues` hash-table memory and charge the emitted keys
        // while `bounded::sort` orders surviving group IDs.
        self.reservation
            .try_resize(self.current_accounted_bytes())?;
        let mut key_scratch = ScratchReservation::new(&self.reservation);
        let all_keys_bytes: usize =
            all_keys.iter().map(|a| a.get_array_memory_size()).sum();
        key_scratch.try_grow(all_keys_bytes)?;
        bounded::sort(
            &mut surviving,
            fields,
            |chunk, scratch| {
                let ids = UInt32Array::from(chunk.to_vec());
                let arrays: Vec<_> = all_keys
                    .iter()
                    .map(|col| Ok(take(col.as_ref(), &ids, None)?))
                    .collect::<Result<_>>()?;
                scratch
                    .try_grow(arrays.iter().map(|a| a.get_array_memory_size()).sum())?;
                Ok(arrays)
            },
            budget,
            clock,
            &self.reservation,
        )
        .await?;
        drop(all_keys);
        drop(key_scratch);
        self.emit_groups = surviving;
        Ok(())
    }
}
