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

    /// The last accepted position in the history.
    #[cfg(test)]
    #[inline]
    pub const fn previous(self) -> PositionOffset {
        self.previous
    }

    /// The position rejected by the checked append.
    #[cfg(test)]
    #[inline]
    pub const fn attempted(self) -> PositionOffset {
        self.attempted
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

#[inline]
fn validate_next_position<T>(
    entries: &PositionStorage<T>,
    position_of: impl FnOnce(&T) -> PositionOffset,
    attempted: PositionOffset,
) -> Result<(), PositionHistoryError> {
    if let Some(previous) = entries.last().map(position_of)
        && attempted <= previous
    {
        return Err(PositionHistoryError::new(previous, attempted));
    }
    Ok(())
}

#[inline]
fn try_entries_eq_canonical<T, E, F>(
    left: &PositionStorage<T>,
    right: &PositionStorage<T>,
    completed: &mut F,
) -> Result<bool, E>
where
    T: Eq,
    F: FnMut(usize) -> Result<(), E>,
{
    if left.len() != right.len() {
        completed(1)?;
        return Ok(false);
    }

    if left.is_empty() {
        completed(1)?;
        return Ok(true);
    }

    for (left, right) in left.iter().zip(right.iter()) {
        let equivalent = left == right;
        completed(1)?;
        if !equivalent {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Tracks which row positions contributed to an aggregation.
///
/// Producers record only rows in the aggregate's input scope. For example,
/// `COUNT(B.*)` records B rows, so its positions already determine their labels.
/// [`LabeledAggregationPositions`] also records the label when a comparison
/// must distinguish different assignments of the same rows.
///
/// The first 16 positions are stored inline; longer histories spill to the
/// heap.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AggregationPositions {
    /// Match-relative row positions that have been aggregated, stored in
    /// strictly increasing physical-row order.
    /// For position-only comparison (non-classifier aggregates).
    positions: PositionStorage<PositionOffset>,
}

impl AggregationPositions {
    /// Create a new empty position tracker.
    #[inline]
    pub fn new() -> Self {
        Self {
            positions: smallvec::SmallVec::new(),
        }
    }

    /// Construct a position history from checked chronological entries.
    #[cfg(test)]
    pub fn try_from_positions(
        positions: impl IntoIterator<Item = PositionOffset>,
    ) -> Result<Self, PositionHistoryError> {
        let mut history = Self::new();
        for position in positions {
            history.try_push(position)?;
        }
        Ok(history)
    }

    /// Check whether `position` can be appended without mutating the history.
    #[inline]
    pub fn validate_append(
        &self,
        position: PositionOffset,
    ) -> Result<(), PositionHistoryError> {
        validate_next_position(&self.positions, |position| *position, position)
    }

    /// Record a row in strictly increasing physical-row order.
    ///
    /// Duplicate or decreasing positions are rejected without modifying the
    /// history.
    #[inline]
    pub fn try_push(
        &mut self,
        position: PositionOffset,
    ) -> Result<(), PositionHistoryError> {
        self.validate_append(position)?;
        self.positions.push(position);
        Ok(())
    }

    /// Check if no positions have been tracked.
    #[cfg(test)]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Canonical positions in strictly increasing physical-row order.
    #[inline]
    pub fn as_slice(&self) -> &[PositionOffset] {
        &self.positions
    }

    /// Compare canonical histories and report comparison work to `completed`.
    ///
    /// `completed` is called only after comparison work has completed. An
    /// error stops the comparison without modifying either position tracker.
    #[inline]
    pub fn try_positions_eq<E, F>(
        &self,
        other: &Self,
        completed: &mut F,
    ) -> Result<bool, E>
    where
        F: FnMut(usize) -> Result<(), E>,
    {
        try_entries_eq_canonical(&self.positions, &other.positions, completed)
    }
}

/// Tracks row positions and symbol labels for aggregate-history comparison.
///
/// Equal positions can carry different labels on competing NFA paths. Retaining
/// those labels distinguishes inputs for expressions that inspect `CLASSIFIER()`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LabeledAggregationPositions {
    /// (match-relative position, symbol_id) pairs for classifier-dependent
    /// comparison, stored in strictly increasing physical-row order.
    /// `symbol_id` uses `0` for empty and consecutive slots starting at `1` for
    /// user symbols.
    labeled_positions: PositionStorage<(PositionOffset, u16)>,
}

impl LabeledAggregationPositions {
    /// Create a new empty labeled position tracker.
    #[inline]
    pub fn new() -> Self {
        Self {
            labeled_positions: smallvec::SmallVec::new(),
        }
    }

    /// Construct a labeled history from checked chronological entries.
    #[cfg(test)]
    pub fn try_from_labeled_positions(
        positions: impl IntoIterator<Item = (PositionOffset, u16)>,
    ) -> Result<Self, PositionHistoryError> {
        let mut history = Self::new();
        for (position, symbol_id) in positions {
            history.try_push(position, symbol_id)?;
        }
        Ok(history)
    }

    /// Check whether `position` can be appended without mutating the history.
    ///
    /// Only the physical position participates in this check. A second label
    /// for the same row is malformed even when the `(position, label)` tuple
    /// would be lexicographically greater than the last tuple.
    #[inline]
    pub fn validate_append(
        &self,
        position: PositionOffset,
    ) -> Result<(), PositionHistoryError> {
        validate_next_position(
            &self.labeled_positions,
            |(position, _)| *position,
            position,
        )
    }

    /// Record a labeled row in strictly increasing physical-row order.
    ///
    /// Duplicate positions, including the same row under a different label,
    /// and decreasing positions are rejected without modifying the history.
    #[inline]
    pub fn try_push(
        &mut self,
        position: PositionOffset,
        symbol_id: u16,
    ) -> Result<(), PositionHistoryError> {
        self.validate_append(position)?;
        self.labeled_positions.push((position, symbol_id));
        Ok(())
    }

    /// Canonical position/label pairs in strictly increasing physical-row order.
    #[inline]
    pub fn as_slice(&self) -> &[(PositionOffset, u16)] {
        &self.labeled_positions
    }

    /// Compare canonical labeled histories and report comparison work to `completed`.
    ///
    /// `completed` is called only after comparison work has completed. An
    /// error stops the comparison without modifying either position tracker.
    #[inline]
    pub fn try_labeled_positions_eq<E, F>(
        &self,
        other: &Self,
        completed: &mut F,
    ) -> Result<bool, E>
    where
        F: FnMut(usize) -> Result<(), E>,
    {
        try_entries_eq_canonical(
            &self.labeled_positions,
            &other.labeled_positions,
            completed,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{AggregationPositions, LabeledAggregationPositions};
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

    fn long_histories() -> (
        AggregationPositions,
        AggregationPositions,
        LabeledAggregationPositions,
        LabeledAggregationPositions,
    ) {
        let positions = (0..32).map(offset).collect::<Vec<_>>();
        let labeled = positions
            .iter()
            .enumerate()
            .map(|(value, &position)| (position, (value % 3) as u16))
            .collect::<Vec<_>>();
        (
            AggregationPositions::try_from_positions(positions.iter().copied()).unwrap(),
            AggregationPositions::try_from_positions(positions.iter().copied()).unwrap(),
            LabeledAggregationPositions::try_from_labeled_positions(
                labeled.iter().copied(),
            )
            .unwrap(),
            LabeledAggregationPositions::try_from_labeled_positions(labeled).unwrap(),
        )
    }

    #[test]
    fn duplicate_and_out_of_order_positions_are_rejected_without_mutation() {
        let first = offset(1);
        let second = offset(2);
        let mut positions = AggregationPositions::new();
        positions.try_push(first).unwrap();
        positions.try_push(second).unwrap();
        assert_eq!(positions.as_slice(), &[first, second]);
        assert_eq!(
            AggregationPositions::try_from_positions([first, second]).unwrap(),
            positions
        );
        let before = positions.clone();

        let duplicate = positions.try_push(second).unwrap_err();
        assert_eq!(duplicate.previous(), second);
        assert_eq!(duplicate.attempted(), second);
        assert_eq!(positions, before);

        let decreasing = positions.try_push(first).unwrap_err();
        assert_eq!(decreasing.previous(), second);
        assert_eq!(decreasing.attempted(), first);
        assert_eq!(positions, before);
    }

    #[test]
    fn second_label_for_one_row_is_rejected_without_mutation() {
        let first = offset(1);
        let second = offset(2);
        let mut positions = LabeledAggregationPositions::new();
        positions.try_push(first, 1).unwrap();
        positions.try_push(second, 2).unwrap();
        assert_eq!(positions.as_slice(), &[(first, 1), (second, 2)]);
        assert_eq!(
            LabeledAggregationPositions::try_from_labeled_positions([
                (first, 1),
                (second, 2)
            ])
            .unwrap(),
            positions
        );
        let before = positions.clone();

        let second_label = positions.try_push(second, 3).unwrap_err();
        assert_eq!(second_label.previous(), second);
        assert_eq!(second_label.attempted(), second);
        assert_eq!(positions, before);

        let decreasing = positions.try_push(first, 4).unwrap_err();
        assert_eq!(decreasing.previous(), second);
        assert_eq!(decreasing.attempted(), first);
        assert_eq!(positions, before);
    }

    #[test]
    fn checked_constructors_reject_malformed_histories() {
        let first = offset(1);
        let second = offset(2);

        assert!(AggregationPositions::try_from_positions([first, first]).is_err());
        assert!(AggregationPositions::try_from_positions([second, first]).is_err());
        assert!(
            LabeledAggregationPositions::try_from_labeled_positions([
                (first, 1),
                (first, 2),
            ])
            .is_err()
        );
        assert!(
            LabeledAggregationPositions::try_from_labeled_positions([
                (second, 1),
                (first, 1),
            ])
            .is_err()
        );
    }

    #[test]
    fn canonical_equality_matches_an_independent_sorted_oracle() {
        // Empty, singleton, last inline slot and first heap slot.
        for len in [0, 1, 16, 17] {
            for seed in [0, 5] {
                let values = generated_positions(seed, len);
                let positions =
                    AggregationPositions::try_from_positions(values.iter().copied())
                        .unwrap();
                let mut different = values.clone();
                if let Some(last) = different.last_mut() {
                    *last = offset(u64::from(last.as_u32()) + 1);
                } else {
                    different.push(offset(seed + 1));
                }
                for other in [values.clone(), different] {
                    let expected = sorted_slice_eq(&values, &other);
                    let right = AggregationPositions::try_from_positions(other).unwrap();
                    assert_eq!(positions == right, expected);
                    let mut completed = 0;
                    let actual = positions
                        .try_positions_eq(&right, &mut |units| {
                            completed += units;
                            Ok::<(), ()>(())
                        })
                        .unwrap();
                    assert_eq!((actual, completed), (expected, len.max(1)));
                }
                let labels = values
                    .iter()
                    .enumerate()
                    .map(|(index, &position)| {
                        (position, ((seed as usize + index) % 5) as u16)
                    })
                    .collect::<Vec<_>>();
                let labeled = LabeledAggregationPositions::try_from_labeled_positions(
                    labels.iter().copied(),
                )
                .unwrap();
                let mut different = labels.clone();
                if let Some((_, label)) = different.last_mut() {
                    *label += 1;
                } else {
                    different.push((offset(seed + 1), 1));
                }
                for other in [labels.clone(), different] {
                    let expected = sorted_slice_eq(&labels, &other);
                    let right =
                        LabeledAggregationPositions::try_from_labeled_positions(other)
                            .unwrap();
                    assert_eq!(labeled == right, expected);
                    let mut completed = 0;
                    let actual = labeled
                        .try_labeled_positions_eq(&right, &mut |units| {
                            completed += units;
                            Ok::<(), ()>(())
                        })
                        .unwrap();
                    assert_eq!((actual, completed), (expected, len.max(1)));
                }
            }
        }
    }

    #[test]
    fn long_position_comparisons_propagate_errors_without_mutating_inputs() {
        let (left, right, labeled_left, labeled_right) = long_histories();

        let left_before = left.clone();
        let right_before = right.clone();
        let labeled_left_before = labeled_left.clone();
        let labeled_right_before = labeled_right.clone();

        let mut completed = 0;
        let result = left.try_positions_eq(&right, &mut |units| {
            completed += units;
            if completed == 20 {
                Err("cancelled")
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err("cancelled"));
        assert_eq!(completed, 20);

        completed = 0;
        let result =
            labeled_left.try_labeled_positions_eq(&labeled_right, &mut |units| {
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
        assert_eq!(labeled_left, labeled_left_before);
        assert_eq!(labeled_right, labeled_right_before);
    }
}
