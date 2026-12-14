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

//! Tracks aggregate inputs so equivalent NFA candidates can be merged.
//!
//! Here, a "thread" means one active path through the NFA, not an operating
//! system thread. When deciding whether to merge candidate paths, the matcher
//! uses these histories to check that their aggregates received the same inputs.
//! Producers record rows in strictly increasing order, so the histories can be
//! compared directly. Classifier-dependent aggregates also record symbol labels.

use std::fmt;
use std::hash::Hash;

use crate::core::PositionOffset;

type PositionStorage<T> = smallvec::SmallVec<[T; 16]>;

/// Error returned when a position-history producer violates chronological
/// append order.
///
/// Histories accept each physical row at most once and require every appended
/// offset to be strictly greater than the preceding offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionHistoryError {
    previous: PositionOffset,
    attempted: PositionOffset,
}

impl PositionHistoryError {
    #[inline]
    const fn new(previous: PositionOffset, attempted: PositionOffset) -> Self {
        Self {
            previous,
            attempted,
        }
    }
}

impl fmt::Display for PositionHistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "position-history append {} must be strictly greater than the previous position {}",
            self.attempted, self.previous
        )
    }
}

impl std::error::Error for PositionHistoryError {}

/// Entry recorded in a chronological [`PositionHistory`].
pub trait PositionHistoryEntry: Copy + Eq + Hash {
    /// Diagnostic label for invariant errors on this history kind.
    const KIND: &'static str;

    /// Physical match-relative row position of this entry.
    fn position(self) -> PositionOffset;
}

impl PositionHistoryEntry for PositionOffset {
    const KIND: &'static str = "unlabeled";

    #[inline]
    fn position(self) -> PositionOffset {
        self
    }
}

impl PositionHistoryEntry for (PositionOffset, u16) {
    const KIND: &'static str = "labeled";

    #[inline]
    fn position(self) -> PositionOffset {
        self.0
    }
}

/// Tracks chronological aggregate inputs for NFA-thread equivalence checks.
///
/// Entries are stored in strictly increasing physical-row order.
/// [`AggregationPositions`] records bare row offsets for non-classifier
/// aggregates, while [`LabeledAggregationPositions`] pairs each offset with
/// its assigned symbol label (`0` for empty, `1..` for user symbols).
///
/// The first 16 entries are stored inline; longer histories spill to the heap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PositionHistory<E: PositionHistoryEntry> {
    entries: PositionStorage<E>,
}

impl<E: PositionHistoryEntry> Default for PositionHistory<E> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Tracks which row positions contributed to an aggregation.
///
/// Producers record only rows in the aggregate's input scope. For example,
/// `COUNT(B.*)` records B rows, so its positions already determine their labels.
/// [`LabeledAggregationPositions`] also records the label when a comparison
/// must distinguish different assignments of the same rows.
pub type AggregationPositions = PositionHistory<PositionOffset>;

/// Tracks row positions and symbol labels for aggregate-history comparison.
///
/// Equal positions can carry different labels on competing NFA paths. Retaining
/// those labels distinguishes inputs for expressions that inspect `CLASSIFIER()`.
pub type LabeledAggregationPositions = PositionHistory<(PositionOffset, u16)>;

impl<E: PositionHistoryEntry> PositionHistory<E> {
    /// Create a new empty position tracker.
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: smallvec::SmallVec::new(),
        }
    }

    /// Construct a position history from checked chronological entries.
    #[cfg(test)]
    pub fn try_from_entries(
        entries: impl IntoIterator<Item = E>,
    ) -> Result<Self, PositionHistoryError> {
        let mut history = Self::new();
        for entry in entries {
            history.try_push_entry(entry)?;
        }
        Ok(history)
    }

    /// Check whether `position` can be appended without mutating the history.
    ///
    /// Only the physical position participates in this check. For labeled
    /// histories, a second label for the same row is malformed even when the
    /// `(position, label)` tuple would be lexicographically greater than the
    /// last tuple.
    #[inline]
    pub fn validate_append(
        &self,
        position: PositionOffset,
    ) -> Result<(), PositionHistoryError> {
        if let Some(previous) = self.entries.last().copied().map(E::position)
            && position <= previous
        {
            return Err(PositionHistoryError::new(previous, position));
        }
        Ok(())
    }

    /// Record an entry in strictly increasing physical-row order.
    ///
    /// Duplicate positions, including the same row under a different label,
    /// and decreasing positions are rejected without modifying the history.
    #[inline]
    pub fn try_push_entry(&mut self, entry: E) -> Result<(), PositionHistoryError> {
        self.validate_append(entry.position())?;
        self.entries.push(entry);
        Ok(())
    }

    /// Canonical entries in strictly increasing physical-row order.
    #[inline]
    pub fn as_slice(&self) -> &[E] {
        &self.entries
    }

    /// Compare canonical histories and report comparison work to `completed`.
    ///
    /// `completed` is called only after comparison work has completed. An
    /// error stops the comparison without modifying either position tracker.
    #[inline]
    pub fn try_eq<Error, F>(&self, other: &Self, completed: &mut F) -> Result<bool, Error>
    where
        F: FnMut(usize) -> Result<(), Error>,
    {
        if std::ptr::eq(self, other) {
            completed(1)?;
            return Ok(true);
        }
        if self.entries.len() != other.entries.len() {
            completed(1)?;
            return Ok(false);
        }

        if self.entries.is_empty() {
            completed(1)?;
            return Ok(true);
        }

        for (left, right) in self.entries.iter().zip(other.entries.iter()) {
            let equivalent = left == right;
            completed(1)?;
            if !equivalent {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
impl AggregationPositions {
    #[inline]
    pub fn try_push(
        &mut self,
        position: PositionOffset,
    ) -> Result<(), PositionHistoryError> {
        self.try_push_entry(position)
    }
}

#[cfg(test)]
impl LabeledAggregationPositions {
    #[inline]
    pub fn try_push(
        &mut self,
        position: PositionOffset,
        symbol_id: u16,
    ) -> Result<(), PositionHistoryError> {
        self.try_push_entry((position, symbol_id))
    }
}

#[cfg(test)]
mod tests {
    use std::fmt;

    use super::{
        LabeledAggregationPositions, PositionHistory, PositionHistoryEntry,
        PositionHistoryError,
    };
    use crate::core::PositionOffset;

    fn offset(value: u64) -> PositionOffset {
        PositionOffset::try_new(value).unwrap()
    }

    fn sorted_slice_eq<T: Copy + Ord>(left: &[T], right: &[T]) -> bool {
        // Checked histories are duplicate-free, so sorting provides a simple
        // order-independent test oracle.
        if left.len() != right.len() {
            return false;
        }
        let mut left = left.to_vec();
        let mut right = right.to_vec();
        left.sort_unstable();
        right.sort_unstable();
        left == right
    }

    fn generated_positions(seed: u64, len: usize) -> Vec<PositionOffset> {
        let mut current = seed % 3;
        (0..len)
            .map(|index| {
                current += 1 + ((seed + index as u64 * 17) % 7);
                offset(current)
            })
            .collect()
    }

    fn assert_rejects_malformed_appends<E: PositionHistoryEntry + fmt::Debug>(
        first: E,
        second: E,
        same_row: E,
        decreasing: E,
    ) {
        let mut history = PositionHistory::new();
        history.try_push_entry(first).unwrap();
        history.try_push_entry(second).unwrap();
        assert_eq!(history.as_slice(), &[first, second]);
        assert_eq!(
            PositionHistory::try_from_entries([first, second]).unwrap(),
            history
        );
        let before = history.clone();

        assert_eq!(
            history.try_push_entry(same_row).unwrap_err(),
            PositionHistoryError::new(second.position(), same_row.position())
        );
        assert_eq!(history, before);

        assert_eq!(
            history.try_push_entry(decreasing).unwrap_err(),
            PositionHistoryError::new(second.position(), decreasing.position())
        );
        assert_eq!(history, before);

        assert!(PositionHistory::try_from_entries([second, same_row]).is_err());
        assert!(PositionHistory::try_from_entries([second, decreasing]).is_err());
    }

    fn assert_canonical_equality<E: PositionHistoryEntry + Ord + fmt::Debug>(
        values: &[E],
        different: Vec<E>,
    ) {
        let left = PositionHistory::try_from_entries(values.iter().copied()).unwrap();
        let mut self_completed = 0;
        let same = left
            .try_eq(&left, &mut |units| {
                self_completed += units;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!((same, self_completed), (true, 1));
        for other in [values.to_vec(), different] {
            let expected = sorted_slice_eq(values, &other);
            let right = PositionHistory::try_from_entries(other).unwrap();
            assert_eq!(left == right, expected);
            let mut completed = 0;
            let actual = left
                .try_eq(&right, &mut |units| {
                    completed += units;
                    Ok::<(), ()>(())
                })
                .unwrap();
            assert_eq!((actual, completed), (expected, values.len().max(1)));
        }
    }

    fn assert_long_comparison_propagates_error<E: PositionHistoryEntry + fmt::Debug>(
        entries: Vec<E>,
    ) {
        let left = PositionHistory::try_from_entries(entries.iter().copied()).unwrap();
        let right = PositionHistory::try_from_entries(entries).unwrap();
        let left_before = left.clone();
        let right_before = right.clone();

        let mut completed = 0;
        let result = left.try_eq(&right, &mut |units| {
            completed += units;
            if completed == 20 {
                Err("cancelled")
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err("cancelled"));
        assert_eq!(completed, 20);
        assert_eq!(left, left_before);
        assert_eq!(right, right_before);
    }

    #[test]
    fn duplicate_and_out_of_order_positions_are_rejected_without_mutation() {
        let first = offset(1);
        let second = offset(2);
        assert_rejects_malformed_appends(first, second, second, first);
    }

    #[test]
    fn second_label_for_one_row_is_rejected_without_mutation() {
        let first = offset(1);
        let second = offset(2);
        assert_rejects_malformed_appends(
            (first, 1_u16),
            (second, 2),
            (second, 3),
            (first, 4),
        );

        // Explicitly reject a lexicographically greater label on the same row.
        let mut labeled = LabeledAggregationPositions::new();
        labeled.try_push(first, 1).unwrap();
        let before = labeled.clone();
        assert_eq!(
            labeled.try_push(first, 2).unwrap_err(),
            PositionHistoryError::new(first, first)
        );
        assert_eq!(labeled, before);
        assert!(
            LabeledAggregationPositions::try_from_entries([(first, 1), (first, 2)])
                .is_err()
        );
    }

    #[test]
    fn canonical_equality_matches_an_independent_sorted_oracle() {
        // Empty, singleton, last inline slot and first heap slot.
        for len in [0, 1, 16, 17] {
            for seed in [0, 5] {
                let values = generated_positions(seed, len);
                let mut different_positions = values.clone();
                if let Some(last) = different_positions.last_mut() {
                    *last = offset(u64::from(last.as_u32()) + 1);
                } else {
                    different_positions.push(offset(seed + 1));
                }
                assert_canonical_equality(&values, different_positions);

                let labels = values
                    .iter()
                    .enumerate()
                    .map(|(index, &position)| {
                        (position, ((seed as usize + index) % 5) as u16)
                    })
                    .collect::<Vec<_>>();
                let mut different_labels = labels.clone();
                if let Some((_, label)) = different_labels.last_mut() {
                    *label += 1;
                } else {
                    different_labels.push((offset(seed + 1), 1));
                }
                assert_canonical_equality(&labels, different_labels);
            }
        }
    }

    #[test]
    fn long_position_comparisons_propagate_errors_without_mutating_inputs() {
        let positions = (0..32).map(offset).collect::<Vec<_>>();
        let labeled = positions
            .iter()
            .enumerate()
            .map(|(value, &position)| (position, (value % 3) as u16))
            .collect::<Vec<_>>();
        assert_long_comparison_propagates_error(positions);
        assert_long_comparison_propagates_error(labeled);
    }
}
