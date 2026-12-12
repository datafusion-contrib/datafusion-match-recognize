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

//! Candidate-start bounds proved by already packed, necessary symbol predicates.

use super::symbols::packed_union;
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::nfa::{MAX_REQUIRED_ANCHORS, RequiredAnchor};
use datafusion::common::Result;
use std::ops::Range;

/// Stream-local sampling cadence. A profitable sample resets the dense backoff.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct AnchorBackoff {
    remaining: u8,
    interval: u8,
}

impl AnchorBackoff {
    fn due(&mut self) -> bool {
        if self.remaining == 0 {
            return true;
        }
        self.remaining -= 1;
        false
    }

    pub(crate) fn cutoff(
        &mut self,
        mut scan: AnchorCutoff,
        retry: bool,
    ) -> Option<AnchorCutoff> {
        let rows = scan.original.len();
        if rows < 128 {
            return None;
        }
        scan.sampled = rows < 4096 && !retry;
        (!scan.sampled || self.due()).then_some(scan)
    }

    pub(crate) fn finish_cutoff(&mut self, scan: &AnchorCutoff, retained: usize) {
        if scan.sampled {
            let rows = scan.original.len();
            // A missing event on open input rules out every start that
            // has reached its deadline, even if most starts still need input.
            let missing = !scan.closed && scan.unresolved != 0;
            self.finish_probe(missing || rows - retained >= rows.div_ceil(4));
        }
    }

    pub(crate) fn probe(&mut self, len: usize, first_of_large_partition: bool) -> bool {
        len >= 256 && (first_of_large_partition || self.due())
    }

    pub(crate) fn finish_probe(&mut self, useful: bool) {
        self.interval = if useful {
            0
        } else {
            (2 * self.interval).clamp(1, 32)
        };
        self.remaining = self.interval;
    }
}

#[derive(Debug, Default)]
pub(crate) struct AnchorProbe {
    rows: usize,
    starts: usize,
    hits: [usize; MAX_REQUIRED_ANCHORS],
}

impl AnchorProbe {
    /// Caller charges one bounded slice at each of the two sampling positions.
    pub(crate) fn sample(
        &mut self,
        words: &[u64],
        clauses: &[RequiredAnchor],
        start_mask: u64,
    ) {
        debug_assert!(words.len() <= COARSE_WORK_BATCH_SIZE);
        self.rows += words.len();
        self.starts += words.iter().filter(|&&word| word & start_mask != 0).count();
        for (hits, clause) in self.hits.iter_mut().zip(clauses) {
            if clause.max_before.is_some() && clause.mask != start_mask {
                *hits += words
                    .iter()
                    .filter(|&&word| word & clause.mask != 0)
                    .count();
            }
        }
    }

    pub(crate) fn select(
        &self,
        clauses: &[RequiredAnchor],
        start_mask: u64,
    ) -> Option<RequiredAnchor> {
        if self.starts == 0 {
            return None;
        }
        clauses
            .iter()
            .zip(self.hits)
            .filter_map(|(clause, hits)| {
                let span = clause
                    .max_before?
                    .saturating_sub(clause.min_before)
                    .saturating_add(1);
                let cost = hits.saturating_mul(span);
                (clause.mask != start_mask
                    && hits * 4 <= self.starts
                    && cost <= self.rows / 4)
                    .then_some((cost, span, *clause))
            })
            .min_by_key(|&(cost, span, _)| (cost, span))
            .map(|(_, _, clause)| clause)
    }
}

fn find_anchor(words: &[u64], mask: u64) -> Option<usize> {
    debug_assert!(words.len() <= COARSE_WORK_BATCH_SIZE);
    if packed_union(words) & mask == 0 {
        return None;
    }
    words.iter().position(|&word| word & mask != 0)
}

/// Emits candidate-start intervals for one batch. A hit at row H admits
/// `[H - max_before, H - min_before]`, inclusive. The ordinary matcher
/// consumes that interval with its original read extent and skip policy.
#[derive(Debug, Default)]
pub(crate) struct AnchorJumps {
    anchor: Option<RequiredAnchor>,
    searched: usize,
    dense_starts: usize,
}

impl AnchorJumps {
    pub(crate) fn new(anchor: Option<RequiredAnchor>) -> Self {
        Self {
            anchor,
            ..Self::default()
        }
    }

    /// Each call examines at most one block. The caller charges the returned
    /// work before another step, including when a complete interval is ready.
    pub(crate) fn step(
        &mut self,
        words: &[u64],
        base: usize,
        cursor: usize,
        start_end: usize,
        closed_tail: bool,
    ) -> (Option<Range<usize>>, usize) {
        let batch_end = base + words.len();
        let limit = start_end.min(batch_end);
        debug_assert!(base <= cursor && cursor <= limit);
        let Some(anchor) = self.anchor else {
            return (Some(cursor..limit), 0);
        };
        let max = anchor.max_before.expect("bounded jump anchor");
        let search_end = limit.saturating_add(max).min(batch_end);
        let from = self
            .searched
            .max(cursor.saturating_add(anchor.min_before))
            .min(search_end);
        let end = from.saturating_add(COARSE_WORK_BATCH_SIZE).min(search_end);
        let scanned = end - from;
        if let Some(i) = find_anchor(&words[from - base..end - base], anchor.mask) {
            let hit = from + i;
            self.searched = hit + 1;
            let start = cursor.max(hit.saturating_sub(max)).min(limit);
            let stop = (hit - anchor.min_before + 1).min(limit);
            self.dense_starts = if start > cursor {
                0
            } else {
                self.dense_starts.saturating_add(1)
            };
            if self.dense_starts >= 8 {
                self.anchor = None;
            }
            return (Some(start..stop), scanned);
        }
        self.searched = end;
        if end < search_end {
            return (None, scanned);
        }
        let next = if closed_tail {
            limit
        } else {
            limit.min(batch_end.saturating_sub(max))
        };
        (Some(cursor.max(next)..limit), scanned)
    }
}

/// Tightens candidate starts, never the readable input extent of a winner.
/// The caller owns the packed storage and can yield after every step.
#[derive(Debug)]
pub(crate) struct AnchorCutoff {
    original: Range<usize>,
    starts: Range<usize>,
    read_end: usize,
    row: usize,
    closed: bool,
    backwards: bool,
    sampled: bool,
    unresolved: u8,
    interest: u64,
    start_mask: u64,
}

impl AnchorCutoff {
    pub(crate) fn try_new(
        starts: Range<usize>,
        read_end: usize,
        closed: bool,
        clauses: &[RequiredAnchor],
        start_mask: u64,
    ) -> Option<Self> {
        let mut scan = Self {
            original: starts.clone(),
            starts,
            read_end,
            row: read_end,
            closed,
            backwards: closed,
            sampled: false,
            unresolved: 0,
            interest: 0,
            start_mask,
        };
        scan.reset_direction(clauses);
        (scan.unresolved != 0).then_some(scan)
    }

    fn reset_direction(&mut self, clauses: &[RequiredAnchor]) {
        self.unresolved = 0;
        self.interest = 0;
        self.row = if self.backwards {
            self.read_end
        } else {
            self.original.start
        };
        // On open input a missing anchor cannot rule out even the earliest
        // start until its maximum offset lies strictly before read_end.
        let available = self.read_end.saturating_sub(self.original.start);
        for (i, c) in clauses.iter().enumerate() {
            if self.backwards
                || (c.mask != self.start_mask
                    && c.max_before
                        .is_some_and(|max| self.closed || max < available))
            {
                self.unresolved |= 1 << i;
                self.interest |= c.mask;
            }
        }
    }

    pub(crate) fn step<'a>(
        &mut self,
        clauses: &[RequiredAnchor],
        mut packed: impl FnMut(
            usize,
            &mut dyn FnMut(usize) -> Result<()>,
        ) -> Result<(usize, &'a [u64])>,
        work: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Option<Range<usize>>> {
        if self.starts.is_empty() {
            return Ok(Some(self.starts.end..self.starts.end));
        }
        if self.backwards && self.unresolved == 0 {
            self.backwards = false;
            self.reset_direction(clauses);
        }
        if self.unresolved == 0 {
            return Ok(Some(self.starts.clone()));
        }
        if (self.backwards && self.row == self.original.start)
            || (!self.backwards && self.row == self.read_end)
        {
            if self.closed {
                return Ok(Some(self.starts.end..self.starts.end));
            }
            // An unseen anchor could still arrive at exactly read_end.
            for (i, c) in clauses.iter().enumerate() {
                if self.unresolved & (1 << i) != 0 {
                    self.starts.start = self.starts.start.max(
                        self.read_end
                            .saturating_sub(c.max_before.unwrap())
                            .min(self.starts.end),
                    );
                }
            }
            return Ok(Some(self.starts.clone()));
        }
        let at = if self.backwards {
            self.row - 1
        } else {
            self.row
        };
        let (base, batch) = packed(at, work)?;
        let (begin, end) = if self.backwards {
            (
                self.row
                    .saturating_sub(COARSE_WORK_BATCH_SIZE)
                    .max(self.original.start)
                    .max(base),
                self.row,
            )
        } else {
            (
                self.row,
                self.row
                    .saturating_add(COARSE_WORK_BATCH_SIZE)
                    .min(self.read_end)
                    .min(base + batch.len()),
            )
        };
        let slice_range = begin - base..end - base;
        debug_assert!(!slice_range.is_empty());
        let present = packed_union(&batch[slice_range.clone()]);
        if present & self.interest != 0 {
            self.interest = 0;
            for (i, c) in clauses.iter().enumerate() {
                if self.unresolved & (1 << i) == 0 {
                    continue;
                }
                let mut resolved = false;
                if present & c.mask != 0 {
                    if self.backwards {
                        let last = begin
                            + batch[slice_range.clone()]
                                .iter()
                                .rposition(|&word| word & c.mask != 0)
                                .expect("present anchor match");
                        self.starts.end = self.starts.end.min(
                            (last + 1)
                                .saturating_sub(c.min_before)
                                .max(self.starts.start),
                        );
                        resolved = true;
                    } else {
                        let offset = self
                            .original
                            .start
                            .saturating_add(c.min_before)
                            .saturating_sub(begin)
                            .min(slice_range.len());
                        if let Some(pos) = find_anchor(
                            &batch[slice_range.start + offset..slice_range.end],
                            c.mask,
                        ) {
                            let first = begin + offset + pos;
                            self.starts.start = self.starts.start.max(
                                first
                                    .saturating_sub(c.max_before.unwrap())
                                    .min(self.starts.end),
                            );
                            resolved = true;
                        }
                    }
                }
                if resolved {
                    self.unresolved &= !(1 << i);
                } else {
                    self.interest |= c.mask;
                }
            }
        }
        self.row = if self.backwards { begin } else { end };
        work(slice_range.len())?;
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::YieldPolicy;
    use crate::execution::common::work::WorkGovernor;

    #[test]
    fn quiet_ranges_resume_across_arrow_buffers_and_yield_budgets() -> Result<()> {
        let clause = [RequiredAnchor {
            mask: 2 | 4,
            min_before: 1,
            max_before: Some(4),
        }];
        let origin = 79;
        let end = origin + 100_000;
        let mut words = vec![1; end - origin];
        words[50_000] |= 4;
        for budget in [1, 2, 3, 7] {
            let mut governor = WorkGovernor::default();
            let policy = YieldPolicy::from_test_budget(budget);
            let mut scan =
                AnchorCutoff::try_new(origin..end, end, true, &clause, 1).unwrap();
            let mut yields = 0;
            loop {
                if let Some(range) = scan.step(
                    &clause,
                    |row, _| {
                        let lo = (row - origin) / 73 * 73;
                        Ok((origin + lo, &words[lo..(lo + 73).min(words.len())]))
                    },
                    &mut |units| governor.record_completed(units, || false),
                )? {
                    assert_eq!(range, origin + 50_000 - 4..origin + 50_000);
                    break;
                }
                if governor.take_yield_if_due(policy) {
                    yields += 1;
                }
            }
            assert!(yields >= 100_000 / COARSE_WORK_BATCH_SIZE);
        }
        Ok(())
    }

    #[test]
    fn open_cutoff_keeps_a_start_for_the_next_unseen_row() -> Result<()> {
        let clauses = [RequiredAnchor {
            mask: 4,
            min_before: 2,
            max_before: Some(5),
        }];
        // With exactly five rows the next input can still satisfy start 11.
        assert!(AnchorCutoff::try_new(11..16, 16, false, &clauses, 1).is_none());
        assert!(AnchorCutoff::try_new(11..17, 17, false, &clauses, 1).is_some());
        let mut words = [0u64; 16];
        // Too early for starts in this head. The next eligible bit may land at row 27.
        words[0] = 4;
        for closed in [false, true] {
            let mut scan =
                AnchorCutoff::try_new(11..27, 27, closed, &clauses, 1).unwrap();
            loop {
                if let Some(range) =
                    scan.step(&clauses, |_, _| Ok((11, &words[..])), &mut |_| Ok(()))?
                {
                    if closed {
                        assert!(range.is_empty());
                    } else {
                        assert_eq!(range, 22..27);
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_windows_keep_open_lookahead_and_revert_on_a_dense_run() {
        let clause = RequiredAnchor {
            mask: 2 | 4,
            min_before: 1,
            max_before: Some(4),
        };
        let mut words = [1u64; 160];
        words[99] = 4;
        for closed in [false, true] {
            let mut jumps = AnchorJumps::new(Some(clause));
            let base = 1000;
            let end = base + words.len();
            assert_eq!(jumps.step(&words[..], base, base, end, closed).0, None);
            assert_eq!(
                jumps.step(&words[..], base, base, end, closed).0,
                Some(1095..1099)
            );
            let keep = if closed { end } else { end - 4 };
            assert_eq!(
                jumps.step(&words[..], base, 1099, end, closed).0,
                Some(keep..end)
            );
        }
        let mut jumps = AnchorJumps::new(Some(clause));
        let mut cursor = 0;
        let dense = [3u64; 64];
        while cursor < 8 {
            let (range, _) = jumps.step(&dense[..], 0, cursor, dense.len(), true);
            let range = range.unwrap();
            assert_eq!(range.start, cursor);
            cursor = range.end;
        }
        assert_eq!(
            jumps.step(&dense[..], 0, cursor, 64, true),
            (Some(cursor..64), 0)
        );
    }

    #[test]
    fn only_eligible_samples_advance_dense_cutoff_backoff() {
        let clauses = [RequiredAnchor {
            mask: 2,
            min_before: 1,
            max_before: Some(200),
        }];
        let mut backoff = AnchorBackoff::default();
        let mut check = |words: &[u64], closed, retry| {
            let rows = words.len();
            let mut scan = AnchorCutoff::try_new(0..rows, rows, closed, &clauses, 1)
                .and_then(|scan| backoff.cutoff(scan, retry))?;
            loop {
                if let Some(range) = scan
                    .step(&clauses, |_, _| Ok((0, words)), &mut |_| Ok(()))
                    .unwrap()
                {
                    backoff.finish_cutoff(&scan, range.len());
                    return Some(range);
                }
            }
        };
        let dense = [2; 250];
        let quiet = [0; 250];
        assert!(check(&quiet[..127], true, true).is_none());
        // All 50 eligible starts were pruned, even though 200 are still live.
        assert_eq!(check(&quiet, false, false), Some(50..250));
        assert_eq!(check(&dense, false, false), Some(0..250));
        // An open window too short to trim and a profitable closing check
        // both leave the first one-window skip intact.
        assert!(check(&dense[..200], false, false).is_none());
        assert_eq!(check(&quiet, true, true), Some(250..250));
        assert!(check(&dense, false, false).is_none());
        assert!(check(&dense, false, false).is_some());
        assert!(check(&[2; 4096], false, false).is_some());
        assert!(check(&quiet, false, true).is_some());
        assert!(check(&dense, false, false).is_none());
        assert!(check(&dense, false, false).is_none());
        assert!(check(&dense, false, false).is_some());
    }

    #[test]
    fn two_slice_probe_chooses_only_a_useful_bounded_clause() {
        let mut backoff = AnchorBackoff::default();
        assert!(!backoff.probe(255, true));
        assert!(backoff.probe(256, true));
        let clauses = [
            RequiredAnchor {
                mask: 1,
                min_before: 0,
                max_before: Some(0),
            },
            RequiredAnchor {
                mask: 2,
                min_before: 1,
                max_before: None,
            },
            RequiredAnchor {
                mask: 4,
                min_before: 1,
                max_before: Some(4),
            },
        ];
        // The start mask and an unbounded requirement cannot trim open input.
        assert!(AnchorCutoff::try_new(0..250, 250, false, &clauses[..2], 1).is_none());
        assert!(AnchorCutoff::try_new(0..250, 250, true, &clauses[..2], 1).is_some());
        let mut probe = AnchorProbe::default();
        let mut half = [1; 64];
        half[13] |= 4;
        probe.sample(&half, &clauses, 1);
        probe.sample(&half, &clauses, 1);
        assert_eq!(probe.select(&clauses, 1), Some(clauses[2]));
        let mut dense = AnchorProbe::default();
        dense.sample(&[5; 64], &clauses, 1);
        assert_eq!(dense.select(&clauses, 1), None);
    }

    #[test]
    fn wide_bounded_window_does_not_disable_jumps_on_single_early_hit() {
        // Window width is 12 - 4 + 1 = 9 >= 8; one early hit must not revert to linear scan.
        let clause = RequiredAnchor {
            mask: 4,
            min_before: 4,
            max_before: Some(12),
        };
        let mut words = [1u64; 160];
        words[12] |= 4;
        words[150] |= 4;
        let mut jumps = AnchorJumps::new(Some(clause));
        let (first, _) = jumps.step(&words[..], 0, 0, words.len(), true);
        assert_eq!(first, Some(0..9));
        // Next step from cursor=9 should still jump to 138..147, not fall back to 9..160.
        assert_eq!(jumps.step(&words[..], 0, 9, words.len(), true).0, None);
        assert_eq!(jumps.step(&words[..], 0, 9, words.len(), true).0, None);
        assert_eq!(
            jumps.step(&words[..], 0, 9, words.len(), true).0,
            Some(138..147)
        );
    }

    #[test]
    fn trimmed_start_end_stops_jump_scan_at_limit_plus_max() {
        let clause = RequiredAnchor {
            mask: 4,
            min_before: 1,
            max_before: Some(4),
        };
        let mut words = [1u64; 256];
        let base = 100;
        let start_end = base + 20;
        // Row `limit + max` cannot admit a start below `limit` and is not scanned.
        words[24] |= 4;
        for closed in [false, true] {
            let mut jumps = AnchorJumps::new(Some(clause));
            assert_eq!(
                jumps.step(&words, base, base, start_end, closed),
                (Some(start_end..start_end), 23)
            );
        }
        // Row `limit + max - 1` still admits `limit - 1`.
        words[23] |= 4;
        let mut jumps = AnchorJumps::new(Some(clause));
        assert_eq!(
            jumps.step(&words, base, base, start_end, false),
            (Some(start_end - 1..start_end), 23)
        );
    }
}
