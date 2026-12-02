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

//! Producer-supplied boundaries in absolute stream coordinates. One owner is
//! shared by buffered views and retained replay until both have released it.

use super::keys::{CoopWork, overflow, vector_bytes};
use crate::execution::common::memory::reserved_vec;
use crate::execution::matching::PartitionKeyRows;
use datafusion::common::{Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion_hash_grouped_order::PartitionRange;
use std::ops::Range;

#[derive(Debug)]
pub(crate) struct GroupedRanges {
    origin: usize,
    first_start: usize,
    ranges: Vec<PartitionRange>,
    _memory: MemoryReservation,
}

impl GroupedRanges {
    pub(crate) fn admit(
        ranges: Vec<PartitionRange>,
        origin: usize,
        previous: Option<usize>,
        memory: &MemoryReservation,
        range_memory: Option<MemoryReservation>,
    ) -> Result<Box<Self>> {
        let memory = range_memory.unwrap_or_else(|| memory.new_empty());
        let admitted = (|| -> Result<()> {
            let bytes = size_of::<Self>()
                .checked_add(vector_bytes(&ranges)?)
                .ok_or_else(overflow)?;
            memory.try_resize(bytes)
        })();
        if let Err(err) = admitted {
            // Release the ranges before their existing lease drops.
            drop(ranges);
            return Err(err);
        }
        Ok(Box::new(Self {
            origin,
            first_start: previous.unwrap_or(origin),
            ranges,
            _memory: memory,
        }))
    }

    pub(super) async fn validate<F: Fn() -> bool>(
        &mut self,
        rows: usize,
        work: &mut CoopWork<'_, F>,
    ) -> Result<()> {
        let mut end = 0;
        let mut groups = 0;
        for i in 0..self.ranges.len() {
            let part = self.ranges[i];
            if part.start != end || part.end <= part.start || part.end > rows {
                return internal_err!(
                    "MATCH_RECOGNIZE invalid grouped partition coverage"
                );
            }
            // Consecutive fragments of an unfinished group form one segment.
            if groups != 0 && !self.ranges[groups - 1].is_complete {
                self.ranges[groups - 1].end = part.end;
                self.ranges[groups - 1].is_complete = part.is_complete;
            } else {
                self.ranges[groups] = part;
                groups += 1;
            }
            end = part.end;
            work.complete_one().await?;
        }
        if end != rows || rows == 0 {
            return internal_err!(
                "MATCH_RECOGNIZE grouped ranges do not cover their input batch"
            );
        }
        self.ranges.truncate(groups);
        Ok(())
    }

    pub(crate) fn has_representative(&self, row: usize) -> bool {
        self.open_row().is_some_and(|start| row >= start)
    }

    pub(super) fn origin(&self) -> usize {
        self.origin
    }

    pub(crate) fn rows(&self) -> usize {
        self.ranges.last().unwrap().end
    }

    fn index(&self, row: usize) -> usize {
        self.ranges.partition_point(|r| r.end <= row)
    }

    pub(crate) fn start_at(&self, row: usize) -> usize {
        let i = self.index(row);
        if i == 0 {
            self.first_start
        } else {
            self.origin + self.ranges[i].start
        }
    }

    pub(crate) fn bounds_at(&self, row: usize) -> (usize, Option<usize>) {
        let i = self.index(row);
        let part = self.ranges[i];
        let start = if i == 0 {
            self.first_start
        } else {
            self.origin + part.start
        };
        (start, part.is_complete.then_some(self.origin + part.end))
    }

    pub(super) fn open_row(&self) -> Option<usize> {
        let last = self.ranges.last()?;
        (!last.is_complete).then_some(last.start)
    }

    pub(super) fn open_start(&self) -> Option<usize> {
        self.open_row().map(|row| self.start_at(row))
    }

    pub(super) fn tail(&self, view: &PartitionKeyRows) -> (usize, bool) {
        let end = view.offset + view.rows;
        let range = self.ranges[self.index(end - 1)];
        (
            self.origin + end - self.start_at(end - 1),
            range.end == end && range.is_complete,
        )
    }
}

/// Intersect supplied ranges with retained batch views; a group spanning a
/// batch boundary keeps its first absolute start, including on replay.
pub(super) async fn ranges<F: Fn() -> bool>(
    views: &[PartitionKeyRows],
    rows: usize,
    memory: &MemoryReservation,
    work: &mut CoopWork<'_, F>,
) -> Result<Vec<Range<usize>>> {
    let mut remaining = rows;
    let mut count = 0usize;
    let mut previous = None;
    for view in views {
        if remaining == 0 {
            break;
        }
        let groups = view.batch.grouped.as_ref().expect("grouped stream");
        let len = remaining.min(view.rows);
        let last = view.offset + len - 1;
        let new = groups.index(last) - groups.index(view.offset)
            + usize::from(previous != Some(groups.start_at(view.offset)));
        count = count.checked_add(new).ok_or_else(overflow)?;
        previous = Some(groups.start_at(last));
        remaining -= len;
        work.complete_one().await?;
    }
    if remaining != 0 {
        return internal_err!("MATCH_RECOGNIZE grouped views do not cover the head");
    }
    let mut ranges: Vec<Range<usize>> = reserved_vec(count, memory, "replay-key")?;
    let mut pos = 0;
    let mut prev = None;
    for view in views {
        if pos == rows {
            break;
        }
        let groups = view.batch.grouped.as_ref().expect("grouped stream");
        let stop = view.offset + (rows - pos).min(view.rows);
        let mut row = view.offset;
        for (i, part) in groups.ranges.iter().enumerate().skip(groups.index(row)) {
            let start = if i == 0 {
                groups.first_start
            } else {
                groups.origin + part.start
            };
            let end = part.end.min(stop);
            let next = pos + (end - row);
            if prev == Some(start) {
                ranges.last_mut().unwrap().end = next;
            } else {
                ranges.push(pos..next);
                prev = Some(start);
            }
            row = end;
            pos = next;
            work.complete_one().await?;
            if row == stop {
                break;
            }
        }
    }
    Ok(ranges)
}
