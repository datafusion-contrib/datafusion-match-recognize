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

//! Pass 3 emission: lazy small-partition sorting and coalesced grouped batch gather.

use std::sync::Arc;

use super::csr::{dispatch_csr, sort_small_prekeyed};
use super::{
    GroupedBatch, InMemoryGroupedEngine, PartitionRange, is_resources_exhausted,
};
use crate::config::InputOrderHint;
use crate::gather::{BatchBucketPlan, ScratchReservation};
use crate::sort_partition::SortOutcome;
use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::{DataFusionError, Result};

impl InMemoryGroupedEngine {
    /// Pass 3: lazily L1-sort surviving partitions and pack up to
    /// `target_batch_size` rows into one coalesced [`GroupedBatch`].
    ///
    /// Releases retained batches and memory reservations on the final chunk.
    /// Returns `Ok(None)` when no rows remain.
    pub(crate) fn next_grouped_batch(
        &mut self,
        target_batch_size: usize,
        sorted_above: usize,
    ) -> Result<Option<GroupedBatch>> {
        let sort_gather_time = self.metrics.sort_gather_time.clone();
        let _timer = sort_gather_time.timer();

        let mut chunk_target = target_batch_size.max(1);
        let mut partition_ranges = Vec::new();
        loop {
            // Commit the cursors only after building the batch.
            let mut next_emit_pos = self.next_emit_pos;
            let mut active_large_group = self.active_large_group;

            self.gather_rows.clear();
            partition_ranges.clear();

            // Continue streaming an oversized partition that was already sorted.
            if let Some((cursor, end)) = active_large_group {
                let chunk_len = (end - cursor).min(chunk_target);
                let next_cursor = cursor + chunk_len;
                self.gather_rows.reserve(chunk_len);
                self.csr
                    .push_gather_range(cursor..next_cursor, &mut self.gather_rows);
                let is_complete = next_cursor == end;
                active_large_group = (!is_complete).then_some((next_cursor, end));
                partition_ranges.push(PartitionRange {
                    start: 0,
                    end: chunk_len,
                    is_complete,
                });
            } else {
                while next_emit_pos < self.emit_groups.len() {
                    let gid = self.emit_groups[next_emit_pos] as usize;
                    let start = self.csr_offsets[gid];
                    let end = self.csr_offsets[gid + 1];
                    let len = end - start;
                    if len == 0 {
                        next_emit_pos += 1;
                        continue;
                    }

                    if !self.gather_rows.is_empty()
                        && self.gather_rows.len() + len > chunk_target
                    {
                        break;
                    }

                    if next_emit_pos >= self.prepared_emit_until {
                        if self.input_order_hint == InputOrderHint::Linear
                            || self.order_by.is_empty()
                            || len <= 1
                        {
                            self.metrics.groups_sort_skipped_already_ordered.add(1);
                        } else if len <= sorted_above {
                            let outcome = dispatch_csr!(
                                &mut self.csr,
                                |entries| Some(sort_small_prekeyed(
                                    &mut entries[start..end]
                                )),
                                |csr_rows| self
                                    .sorter
                                    .as_mut()
                                    .map(|sorter| {
                                        sorter.sort_partition_prepared(
                                            &mut csr_rows[start..end],
                                            &self.order_columns,
                                            self.any_order_nulls,
                                            Some(&self.reservation),
                                        )
                                    })
                                    .transpose()?
                            );
                            if outcome == Some(SortOutcome::SkippedAlreadyOrdered) {
                                self.metrics.groups_sort_skipped_already_ordered.add(1);
                            }
                        }
                        self.prepared_emit_until = next_emit_pos + 1;
                    }

                    next_emit_pos += 1;

                    let chunk_len = len.min(chunk_target);
                    let chunk_end = start + chunk_len;
                    let is_complete = chunk_len == len;
                    let out_start = self.gather_rows.len();
                    self.gather_rows.reserve(chunk_len);
                    self.csr
                        .push_gather_range(start..chunk_end, &mut self.gather_rows);
                    partition_ranges.push(PartitionRange {
                        start: out_start,
                        end: self.gather_rows.len(),
                        is_complete,
                    });
                    if !is_complete {
                        active_large_group = Some((chunk_end, end));
                        break;
                    }
                }
            }

            let num_rows = self.gather_rows.len();
            if num_rows == 0 {
                self.clear_metadata_and_release();
                return Ok(None);
            }

            let has_open_group = active_large_group.is_some();
            let single_range = partition_ranges.len() == 1;
            let bucket = if num_rows >= 64 && self.batches.len() <= num_rows {
                if let Some(plan) = self.bucket_plan.as_mut() {
                    plan.build(self.batches.len(), &self.gather_rows);
                }
                self.bucket_plan.as_ref()
            } else {
                None
            };
            let columns = match self.gather_output_columns(
                num_rows,
                has_open_group,
                single_range,
                bucket,
            ) {
                Ok(columns) => columns,
                Err(err)
                    if num_rows > 1
                        && matches!(
                            err.find_root(),
                            DataFusionError::ArrowError(arrow, _)
                                if matches!(arrow.as_ref(), ArrowError::DictionaryKeyOverflowError)
                        ) =>
                {
                    // The merged dictionary exceeded its key type's capacity.
                    chunk_target = num_rows / 2;
                    continue;
                }
                Err(err) => return Err(err),
            };
            let batch = RecordBatch::try_new_with_options(
                Arc::clone(&self.input_schema),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(num_rows)),
            )?;

            self.next_emit_pos = next_emit_pos;
            self.active_large_group = active_large_group;

            // If that was the final chunk of the final partition, release retained
            // batches immediately rather than holding them until the next EOF poll.
            if next_emit_pos >= self.emit_groups.len() && active_large_group.is_none() {
                self.clear_metadata_and_release();
            }

            return Ok(Some(GroupedBatch {
                batch,
                partition_ranges,
            }));
        }
    }

    pub(super) fn max_placeholder_bytes(
        &self,
        num_rows: usize,
        has_open_group: bool,
    ) -> usize {
        self.skip_gather.as_ref().map_or(0, |flags| {
            flags
                .iter()
                .enumerate()
                .filter(|&(col, &skip)| {
                    skip && !(has_open_group && self.partition_col_indices[col])
                })
                .filter_map(|(col, _)| {
                    let field = self.input_schema.field(col);
                    (!field.is_nullable()).then(|| {
                        crate::gather::non_null_placeholder_bytes(
                            field.data_type(),
                            num_rows,
                        )
                    })?
                })
                .max()
                .unwrap_or(0)
        })
    }

    fn gather_batch_columns(
        &self,
        num_rows: usize,
        has_open_group: bool,
        single_range: bool,
        zero_buf: Option<&Buffer>,
        bucket: Option<&BatchBucketPlan>,
    ) -> Result<Vec<ArrayRef>> {
        crate::gather::columns_from_rows(
            &self.batches,
            &self.gather_rows,
            |column| {
                let skip = self.skip_gather.as_ref().is_some_and(|flags| flags[column])
                    && !(has_open_group && self.partition_col_indices[column]);
                if skip {
                    return crate::gather::placeholder_array(
                        zero_buf,
                        self.input_schema.field(column),
                        num_rows,
                    );
                }
                if single_range && self.exact_partition_cols[column] {
                    return crate::gather::constant_fill_column(
                        &self.batches,
                        column,
                        self.gather_rows[0],
                        num_rows,
                    )
                    .map(|array| crate::gather::PlaceholderArray {
                        array,
                        reused_shared_buffer: false,
                    });
                }
                None
            },
            self.share_byte_views,
            self.byte_view_plans.as_deref(),
            bucket,
            Some(&self.reservation),
        )
    }

    fn gather_output_columns(
        &self,
        num_rows: usize,
        has_open_group: bool,
        single_range: bool,
        bucket: Option<&BatchBucketPlan>,
    ) -> Result<Vec<ArrayRef>> {
        // Avoid pinning a full-batch shared zero buffer onto tiny tail batches
        // that downstream buffers may retain across chunks. Share one
        // tail-sized zero buffer across all omitted non-nullable columns, and
        // fall back to the already-reserved `self.zero_buf` if tail scratch or
        // gathering hits the memory pool limit.
        if let Some(shared_zero_buf) = self.zero_buf.as_ref()
            && num_rows.saturating_mul(2) < self.zero_buf_rows
        {
            let tail_bytes = self.max_placeholder_bytes(num_rows, has_open_group);
            let words = tail_bytes.div_ceil(size_of::<u128>());
            let alloc_bytes = words * size_of::<u128>();
            if tail_bytes > 0 && alloc_bytes < shared_zero_buf.capacity() {
                let attempt = {
                    let mut tail_scratch = ScratchReservation::new(&self.reservation);
                    tail_scratch.try_grow(alloc_bytes).and_then(|()| {
                        let tail_buf = Buffer::from_vec(vec![0_u128; words]);
                        self.gather_batch_columns(
                            num_rows,
                            has_open_group,
                            single_range,
                            Some(&tail_buf),
                            bucket,
                        )
                    })
                };
                match attempt {
                    Err(err) if is_resources_exhausted(&err) => {}
                    result => return result,
                }
            }
        }
        self.gather_batch_columns(
            num_rows,
            has_open_group,
            single_range,
            self.zero_buf.as_ref(),
            bucket,
        )
    }
}
