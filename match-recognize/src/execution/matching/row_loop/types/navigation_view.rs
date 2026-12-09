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

//! Canonical packed navigation storage shared by Lane and General.

use crate::core::vm::{
    NavigationKind, NavigationLayout, NavigationUpdate, NavigationValueDomain,
};
use datafusion::common::{DataFusionError, Result};

use std::mem::size_of_val;

const STATUS_BITS: usize = 2;
// Every supported PREV depth, including the current row, fits one status word.
const _: () = assert!(crate::core::vm::MAX_PREV_DEPTH <= 31);
const STATUS_MASK: u64 = 0b11;
const STATUS_MISSING: u64 = 0;
const STATUS_NULL: u64 = 1;
const STATUS_VALUE: u64 = 2;

/// One logical navigation lookup after executable indices have been checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum NavigationLookup {
    First { nav_slot: usize },
    Last { nav_slot: usize },
    Prev { nav_slot: usize },
    PrevBuffer { buffer_idx: usize, offset: usize },
}

/// The three SQL-relevant states of a navigation entry.
///
/// `Missing` remains distinct from `Null` because PREV applies its default only
/// when the requested history entry does not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NavigationDatum<T> {
    Missing,
    Null,
    Value(T),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedFirstSlot {
    value_offset: usize,
    status_offset: usize,
    target_offset: usize,
    domain: NavigationValueDomain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedLastSlot {
    last_offset: usize,
    prev_offset: Option<usize>,
    status_offset: usize,
    domain: NavigationValueDomain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedPrevBuffer {
    values_offset: usize,
    status_offset: usize,
    entries: usize,
    domain: NavigationValueDomain,
}

/// Exact word layout used by a candidate navigation frame.
///
/// Logical navigation slot and buffer indices remain the validated lookup keys;
/// this layout maps only their base indices to tightly packed frame offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackedNavigationLayout {
    first_slots: Box<[Option<PackedFirstSlot>]>,
    last_slots: Box<[Option<PackedLastSlot>]>,
    prev_buffers: Box<[Option<PackedPrevBuffer>]>,
    frame_words: usize,
}

impl PackedNavigationLayout {
    #[inline]
    pub(crate) fn try_new(layout: &NavigationLayout) -> Result<Self> {
        let mut first_slots = vec![None; layout.num_nav_slots];
        let mut last_slots = vec![None; layout.num_nav_slots];
        let mut prev_buffers = vec![None; layout.num_prev_buffers];
        let mut next_word = 0usize;

        if layout.first_offsets.len() > layout.first_slots.len() {
            return Err(invalid_layout(
                "packed FIRST offsets exceed FIRST slot count",
            ));
        }

        for (idx, info) in layout.first_slots.iter().enumerate() {
            validate_source_range(
                info.nav_slot,
                info.domain,
                layout.num_nav_slots,
                "FIRST",
            )?;
            let target_offset = layout.first_slot_offset(idx);
            let target = &mut first_slots[info.nav_slot];
            if target.is_some() {
                return Err(invalid_layout("duplicate packed FIRST base slot"));
            }
            let value_offset = next_word;
            next_word = checked_add(next_word, info.domain.storage_width())?;
            let status_offset = next_word;
            next_word = checked_add(next_word, 1)?;
            *target = Some(PackedFirstSlot {
                value_offset,
                status_offset,
                target_offset,
                domain: info.domain,
            });
        }

        for info in &layout.last_slots {
            validate_source_range(
                info.nav_slot,
                info.domain,
                layout.num_nav_slots,
                "LAST",
            )?;
            let target = &mut last_slots[info.nav_slot];
            if target.is_some() {
                return Err(invalid_layout("duplicate packed LAST base slot"));
            }
            let tracks_previous = layout
                .prev_slots
                .iter()
                .any(|prev| prev.nav_slot == info.nav_slot && prev.domain == info.domain);
            let last_offset = next_word;
            next_word = checked_add(next_word, info.domain.storage_width())?;
            let prev_offset = if tracks_previous {
                let offset = next_word;
                next_word = checked_add(next_word, info.domain.storage_width())?;
                Some(offset)
            } else {
                None
            };
            let status_offset = next_word;
            next_word = checked_add(next_word, 1)?;
            *target = Some(PackedLastSlot {
                last_offset,
                prev_offset,
                status_offset,
                domain: info.domain,
            });
        }

        for info in &layout.prev_slots {
            validate_source_range(
                info.nav_slot,
                info.domain,
                layout.num_nav_slots,
                "PREV",
            )?;
            let Some(slot) = last_slots.get(info.nav_slot).copied().flatten() else {
                return Err(invalid_layout(
                    "packed PREV slot has no matching LAST state",
                ));
            };
            if slot.domain != info.domain || slot.prev_offset.is_none() {
                return Err(invalid_layout(
                    "packed PREV slot disagrees with its LAST state",
                ));
            }
        }

        for info in &layout.prev_buffer_slots {
            validate_source_range(
                info.buffer_idx,
                info.domain,
                layout.num_prev_buffers,
                "PREV buffer",
            )?;
            let target = &mut prev_buffers[info.buffer_idx];
            if target.is_some() {
                return Err(invalid_layout("duplicate packed PREV buffer base"));
            }
            let entries = info.depth.checked_add(1).ok_or_else(|| {
                invalid_layout("packed PREV history depth exceeds usize")
            })?;
            if entries
                .checked_mul(STATUS_BITS)
                .is_none_or(|bits| bits > 64)
            {
                return Err(invalid_layout(
                    "packed PREV history status does not fit one word",
                ));
            }
            let history_words = entries
                .checked_mul(info.domain.storage_width())
                .ok_or_else(|| invalid_layout("packed PREV history exceeds usize"))?;
            let values_offset = next_word;
            next_word = checked_add(next_word, history_words)?;
            let status_offset = next_word;
            next_word = checked_add(next_word, 1)?;
            *target = Some(PackedPrevBuffer {
                values_offset,
                status_offset,
                entries,
                domain: info.domain,
            });
        }

        Ok(Self {
            first_slots: first_slots.into_boxed_slice(),
            last_slots: last_slots.into_boxed_slice(),
            prev_buffers: prev_buffers.into_boxed_slice(),
            frame_words: next_word,
        })
    }

    #[inline]
    pub(crate) const fn frame_words(&self) -> usize {
        self.frame_words
    }

    #[inline]
    pub(crate) fn resolve(
        &self,
        lookup: NavigationLookup,
    ) -> Option<PackedNavigationRead> {
        match lookup {
            NavigationLookup::First { nav_slot } => {
                let slot = self.first_slots.get(nav_slot).copied().flatten()?;
                Some(PackedNavigationRead::new(
                    slot.value_offset,
                    slot.status_offset,
                    0,
                    slot.domain,
                ))
            }
            NavigationLookup::Last { nav_slot } => {
                let slot = self.last_slots.get(nav_slot).copied().flatten()?;
                Some(PackedNavigationRead::new(
                    slot.last_offset,
                    slot.status_offset,
                    0,
                    slot.domain,
                ))
            }
            NavigationLookup::Prev { nav_slot } => {
                let slot = self.last_slots.get(nav_slot).copied().flatten()?;
                Some(PackedNavigationRead::new(
                    slot.prev_offset?,
                    slot.status_offset,
                    1,
                    slot.domain,
                ))
            }
            NavigationLookup::PrevBuffer { buffer_idx, offset } => {
                let slot = self.prev_buffers.get(buffer_idx).copied().flatten()?;
                let entry = offset
                    .checked_sub(1)
                    .filter(|entry| *entry < slot.entries)?;
                let value_offset = slot
                    .values_offset
                    .checked_add(entry.checked_mul(slot.domain.storage_width())?)?;
                Some(PackedNavigationRead::new(
                    value_offset,
                    slot.status_offset,
                    entry,
                    slot.domain,
                ))
            }
        }
    }

    pub(crate) fn resolve_update(
        &self,
        writer: NavigationUpdate,
    ) -> Result<PackedNavigationUpdate> {
        let index = usize::from(writer.storage_idx);
        let domain = writer.domain;
        let (value_offset, status_offset, aux) = match writer.kind {
            NavigationKind::First => {
                let slot = self
                    .first_slots
                    .get(index)
                    .copied()
                    .flatten()
                    .filter(|s| s.domain == domain)
                    .ok_or_else(|| invalid_update("FIRST", index))?;
                (slot.value_offset, slot.status_offset, slot.target_offset)
            }
            NavigationKind::Last | NavigationKind::Prev => {
                let slot = self
                    .last_slots
                    .get(index)
                    .copied()
                    .flatten()
                    .filter(|s| s.domain == domain)
                    .ok_or_else(|| invalid_update("LAST", index))?;
                let prev = if writer.kind == NavigationKind::Prev {
                    slot.prev_offset
                        .ok_or_else(|| invalid_update("PREV", index))?
                } else {
                    0
                };
                (slot.last_offset, slot.status_offset, prev)
            }
            NavigationKind::PrevBuffer => {
                let slot = self
                    .prev_buffers
                    .get(index)
                    .copied()
                    .flatten()
                    .filter(|s| s.domain == domain)
                    .ok_or_else(|| invalid_update("PREV buffer", index))?;
                (slot.values_offset, slot.status_offset, slot.entries)
            }
        };
        Ok(PackedNavigationUpdate {
            kind: writer.kind,
            value_offset,
            status_offset,
            aux,
            width: domain.storage_width(),
        })
    }

    /// Exact bytes retained by the three heap-owned logical-index maps.
    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        size_of_val(self.first_slots.as_ref())
            .checked_add(size_of_val(self.last_slots.as_ref()))?
            .checked_add(size_of_val(self.prev_buffers.as_ref()))
    }

    pub(crate) fn view<'a>(
        &'a self,
        words: &'a [u64],
    ) -> Result<PackedNavigationFrameView<'a>> {
        PackedNavigationFrameView::try_new(self, words)
    }

    pub(crate) fn view_mut<'a>(
        &'a self,
        words: &'a mut [u64],
    ) -> Result<PackedNavigationFrameMut<'a>> {
        PackedNavigationFrameMut::try_new(self, words)
    }
}

/// A read resolved against the immutable packed frame layout at bind time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedNavigationRead {
    value_offset: usize,
    status_offset: usize,
    status_index: usize,
    domain: NavigationValueDomain,
}

impl PackedNavigationRead {
    fn new(
        value_offset: usize,
        status_offset: usize,
        status_index: usize,
        domain: NavigationValueDomain,
    ) -> Self {
        Self {
            value_offset,
            status_offset,
            status_index,
            domain,
        }
    }

    #[inline]
    fn read_words<const W: usize>(self, words: &[u64]) -> NavigationDatum<[u64; W]> {
        if self.domain.storage_width() != W {
            return NavigationDatum::Missing;
        }
        match read_status(words[self.status_offset], self.status_index) {
            STATUS_NULL => NavigationDatum::Null,
            STATUS_VALUE => {
                let mut value = [0; W];
                value.copy_from_slice(&words[self.value_offset..self.value_offset + W]);
                NavigationDatum::Value(value)
            }
            _ => NavigationDatum::Missing,
        }
    }
}

/// Pre-resolved store. `aux` is the FIRST ordinal, PREV offset, or buffer length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedNavigationUpdate {
    kind: NavigationKind,
    value_offset: usize,
    status_offset: usize,
    aux: usize,
    width: usize,
}

impl PackedNavigationUpdate {
    #[inline]
    pub(crate) fn apply(self, frame: &mut [u64], words: [u64; 2], is_null: bool) {
        let Self {
            kind,
            value_offset,
            status_offset,
            aux,
            width,
        } = self;
        match kind {
            NavigationKind::First => {
                let status = frame[status_offset];
                if read_status(status, 0) != STATUS_MISSING {
                    return;
                }
                let seen = status >> STATUS_BITS;
                if seen < aux as u64 {
                    frame[status_offset] = (seen + 1) << STATUS_BITS;
                    return;
                }
                // Drop the ordinal counter when the FIRST entry latches.
                frame[status_offset] = 0;
            }
            NavigationKind::Last => {}
            NavigationKind::Prev => {
                frame.copy_within(value_offset..value_offset + width, aux);
                let last = read_status(frame[status_offset], 0);
                write_status(&mut frame[status_offset], 1, last);
            }
            NavigationKind::PrevBuffer => {
                if aux > 1 {
                    frame.copy_within(
                        value_offset..value_offset + (aux - 1) * width,
                        value_offset + width,
                    );
                    let shifted = frame[status_offset] << STATUS_BITS;
                    let total_bits = aux * STATUS_BITS;
                    frame[status_offset] = if total_bits >= 64 {
                        shifted
                    } else {
                        shifted & ((1u64 << total_bits) - 1)
                    };
                }
            }
        }
        // LAST must overwrite validity even when its new value is NULL.
        write_value(frame, value_offset, width, &words[..width], is_null);
        write_status(&mut frame[status_offset], 0, datum_status(is_null));
    }
}

/// Immutable checked view of one packed candidate frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedNavigationFrameView<'a> {
    layout: &'a PackedNavigationLayout,
    words: &'a [u64],
}

impl<'a> PackedNavigationFrameView<'a> {
    #[inline]
    pub(crate) fn try_new(
        layout: &'a PackedNavigationLayout,
        words: &'a [u64],
    ) -> Result<Self> {
        if words.len() != layout.frame_words {
            return Err(DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE packed navigation frame has {} words, expected {}",
                words.len(),
                layout.frame_words
            )));
        }
        Ok(Self { layout, words })
    }

    #[inline]
    fn primitive(self, lookup: NavigationLookup) -> NavigationDatum<u64> {
        self.read_words::<1>(lookup).map(|words| words[0])
    }

    #[inline]
    fn words128(self, lookup: NavigationLookup) -> NavigationDatum<(u64, u64)> {
        self.read_words::<2>(lookup)
            .map(|words| (words[0], words[1]))
    }

    #[inline]
    fn read_words<const W: usize>(
        self,
        lookup: NavigationLookup,
    ) -> NavigationDatum<[u64; W]> {
        self.resolve(lookup)
            .map_or(NavigationDatum::Missing, |read| read.read_words(self.words))
    }

    #[inline]
    fn resolve(self, lookup: NavigationLookup) -> Option<PackedNavigationRead> {
        self.layout.resolve(lookup)
    }
}

/// Mutable checked view used to apply navigation stores to one scratch frame.
pub(crate) struct PackedNavigationFrameMut<'a> {
    layout: &'a PackedNavigationLayout,
    words: &'a mut [u64],
}

impl<'a> PackedNavigationFrameMut<'a> {
    #[inline]
    pub(crate) fn try_new(
        layout: &'a PackedNavigationLayout,
        words: &'a mut [u64],
    ) -> Result<Self> {
        layout.view(words)?;
        Ok(Self { layout, words })
    }

    #[inline]
    pub(crate) fn apply_update(
        &mut self,
        writer: NavigationUpdate,
        words: [u64; 2],
        is_null: bool,
    ) -> Result<()> {
        self.layout
            .resolve_update(writer)?
            .apply(self.words, words, is_null);
        Ok(())
    }
}

/// Read-only navigation state accepted by both the generic row loop and lanes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum NavigationReadView<'a> {
    Empty,
    Packed(PackedNavigationFrameView<'a>),
}

impl NavigationReadView<'_> {
    #[inline]
    pub(crate) fn resolved<const W: usize>(
        self,
        read: PackedNavigationRead,
    ) -> NavigationDatum<[u64; W]> {
        match self {
            Self::Empty => NavigationDatum::Missing,
            Self::Packed(frame) => read.read_words(frame.words),
        }
    }

    /// FIRST only mutates until its requested ordinal is present, including NULL.
    pub(crate) fn is_first_set(self, nav_slot: usize) -> bool {
        match self {
            Self::Empty => false,
            Self::Packed(frame) => frame
                .layout
                .first_slots
                .get(nav_slot)
                .copied()
                .flatten()
                .is_some_and(|slot| {
                    read_status(frame.words[slot.status_offset], 0) != STATUS_MISSING
                }),
        }
    }

    #[inline]
    pub(crate) fn primitive(self, lookup: NavigationLookup) -> NavigationDatum<u64> {
        match self {
            Self::Empty => NavigationDatum::Missing,
            Self::Packed(frame) => frame.primitive(lookup),
        }
    }

    #[inline]
    pub(crate) fn decimal128(
        self,
        lookup: NavigationLookup,
    ) -> NavigationDatum<(u64, u64)> {
        match self {
            Self::Empty => NavigationDatum::Missing,
            Self::Packed(frame) => frame.words128(lookup),
        }
    }
}

impl<T> NavigationDatum<T> {
    fn map<U>(self, map: impl FnOnce(T) -> U) -> NavigationDatum<U> {
        match self {
            Self::Missing => NavigationDatum::Missing,
            Self::Null => NavigationDatum::Null,
            Self::Value(value) => NavigationDatum::Value(map(value)),
        }
    }
}

#[inline]
fn read_status(word: u64, index: usize) -> u64 {
    (word >> (index * STATUS_BITS)) & STATUS_MASK
}

#[inline]
fn write_status(word: &mut u64, index: usize, status: u64) {
    let shift = index * STATUS_BITS;
    *word = (*word & !(STATUS_MASK << shift)) | (status << shift);
}

#[inline]
fn datum_status(is_null: bool) -> u64 {
    if is_null { STATUS_NULL } else { STATUS_VALUE }
}

fn write_value(
    words: &mut [u64],
    offset: usize,
    width: usize,
    value: &[u64],
    is_null: bool,
) {
    debug_assert_eq!(value.len(), width);
    if is_null {
        words[offset..offset + width].fill(0);
    } else {
        words[offset..offset + width].copy_from_slice(value);
    }
}

fn validate_source_range(
    start: usize,
    domain: NavigationValueDomain,
    capacity: usize,
    label: &str,
) -> Result<()> {
    if start
        .checked_add(domain.storage_width())
        .is_none_or(|end| end > capacity)
    {
        return Err(invalid_layout(&format!(
            "{label} range at {start} exceeds capacity {capacity}"
        )));
    }
    Ok(())
}

fn checked_add(left: usize, right: usize) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| invalid_layout("packed navigation frame exceeds usize"))
}

fn invalid_layout(message: &str) -> DataFusionError {
    DataFusionError::Internal(format!(
        "MATCH_RECOGNIZE invalid packed navigation layout: {message}"
    ))
}

fn invalid_update(label: &str, index: usize) -> DataFusionError {
    DataFusionError::Internal(format!(
        "MATCH_RECOGNIZE packed {label} update has no compatible state at index {index}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vm::{MAX_PREV_DEPTH, NavSlotInfo, PrevBufferInfo};
    use std::collections::VecDeque;

    fn slot(nav_slot: usize, domain: NavigationValueDomain) -> NavSlotInfo {
        NavSlotInfo {
            symbol_idx: Some(0),
            nav_slot,
            value_idx: 0,
            domain,
        }
    }

    fn update(
        kind: NavigationKind,
        storage_idx: usize,
        domain: NavigationValueDomain,
    ) -> NavigationUpdate {
        NavigationUpdate {
            kind,
            storage_idx: storage_idx as u8,
            value_idx: 0,
            domain,
            first_offset: 0,
        }
    }

    fn expected_words<const W: usize>(
        width: usize,
        entry: NavigationDatum<[u64; 2]>,
    ) -> NavigationDatum<[u64; W]> {
        if width != W {
            return NavigationDatum::Missing;
        }
        entry.map(|value| {
            let mut words = [0; W];
            words.copy_from_slice(&value[..W]);
            words
        })
    }

    #[test]
    fn packed_first_distinguishes_missing_null_and_value() -> Result<()> {
        let layout = NavigationLayout {
            num_nav_slots: 1,
            first_slots: vec![slot(0, NavigationValueDomain::Primitive)],
            ..Default::default()
        };
        let packed = PackedNavigationLayout::try_new(&layout)?;
        assert_eq!(packed.frame_words(), 2);
        let mut words = vec![0; packed.frame_words()];
        let lookup = NavigationLookup::First { nav_slot: 0 };
        let writer = update(NavigationKind::First, 0, NavigationValueDomain::Primitive);

        assert_eq!(
            packed.view(&words)?.primitive(lookup),
            NavigationDatum::Missing
        );
        packed
            .view_mut(&mut words)?
            .apply_update(writer, [99, 0], true)?;
        assert_eq!(
            packed.view(&words)?.primitive(lookup),
            NavigationDatum::Null
        );
        packed
            .view_mut(&mut words)?
            .apply_update(writer, [7, 0], false)?;
        assert_eq!(
            packed.view(&words)?.primitive(lookup),
            NavigationDatum::Null
        );
        Ok(())
    }

    #[test]
    fn packed_first_offsets_isolate_adjacent_slots() -> Result<()> {
        use NavigationDatum::{Missing, Null, Value};
        use NavigationValueDomain::{Decimal128, Primitive};

        struct Case {
            offsets: [u8; 2],
            updates: [([u64; 2], bool); 4],
            expected: [[NavigationDatum<[u64; 2]>; 2]; 4],
        }

        let cases = [
            // Offsetted FIRST with a NULL latch on slot 1.
            Case {
                offsets: [1, 2],
                updates: [
                    ([10, 11], false),
                    ([20, 21], false),
                    ([0, 0], true),
                    ([40, 41], false),
                ],
                expected: [
                    [Missing, Missing],
                    [Value([20, 21]), Missing],
                    [Value([20, 21]), Null],
                    [Value([20, 21]), Null],
                ],
            },
            // Reversed offsets verify adjacent-slot isolation across 1- and 2-word stores.
            Case {
                offsets: [2, 1],
                updates: [
                    ([10, 11], false),
                    ([20, 21], false),
                    ([30, 31], false),
                    ([40, 41], false),
                ],
                expected: [
                    [Missing, Missing],
                    [Missing, Value([20, 21])],
                    [Value([30, 31]), Value([20, 21])],
                    [Value([30, 31]), Value([20, 21])],
                ],
            },
        ];

        for domain in [Primitive, Decimal128] {
            let width = domain.storage_width();
            let lookups = [
                NavigationLookup::First { nav_slot: 0 },
                NavigationLookup::First { nav_slot: width },
            ];

            for case in &cases {
                let layout = NavigationLayout {
                    num_nav_slots: width * 2,
                    first_slots: vec![slot(0, domain), slot(width, domain)],
                    first_offsets: case.offsets.map(usize::from).to_vec(),
                    ..Default::default()
                };
                let packed = PackedNavigationLayout::try_new(&layout)?;
                let mut words = vec![0; packed.frame_words()];

                for ((val, is_null), expected_row) in
                    case.updates.into_iter().zip(case.expected)
                {
                    let mut frame = packed.view_mut(&mut words)?;
                    for (storage_idx, first_offset) in
                        [(0, case.offsets[0]), (width, case.offsets[1])]
                    {
                        let writer = NavigationUpdate {
                            first_offset,
                            ..update(NavigationKind::First, storage_idx, domain)
                        };
                        frame.apply_update(writer, val, is_null)?;
                    }
                    let view = NavigationReadView::Packed(packed.view(&words)?);
                    for (lookup, expected) in lookups.into_iter().zip(expected_row) {
                        assert_eq!(
                            view.primitive(lookup),
                            expected_words::<1>(width, expected).map(|[v]| v),
                        );
                        assert_eq!(
                            view.decimal128(lookup),
                            expected_words::<2>(width, expected).map(|[lo, hi]| (lo, hi)),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn resolved_reads_and_writes_match_logical_lookup_for_every_domain() -> Result<()> {
        for domain in [
            NavigationValueDomain::Primitive,
            NavigationValueDomain::Decimal128,
            NavigationValueDomain::Classifier,
        ] {
            let width = domain.storage_width();
            for first_offset in [0, 2, 300] {
                let layout = NavigationLayout {
                    num_nav_slots: 3 * width,
                    num_prev_buffers: width,
                    first_slots: vec![slot(0, domain)],
                    first_offsets: vec![first_offset],
                    last_slots: vec![slot(width, domain), slot(2 * width, domain)],
                    prev_slots: vec![slot(2 * width, domain)],
                    prev_buffer_slots: vec![PrevBufferInfo {
                        symbol_idx: None,
                        buffer_idx: 0,
                        value_idx: 0,
                        depth: 3,
                        domain,
                    }],
                };
                let packed = PackedNavigationLayout::try_new(&layout)?;
                let updates = [
                    (NavigationKind::First, 0),
                    (NavigationKind::Last, width),
                    (NavigationKind::Prev, 2 * width),
                    (NavigationKind::PrevBuffer, 0),
                ]
                .map(|(kind, index)| update(kind, index, domain));
                let resolved = updates.map(|u| packed.resolve_update(u).unwrap());
                let mut logical = vec![0; packed.frame_words()];
                let mut direct = logical.clone();
                let lookups = [
                    NavigationLookup::First { nav_slot: 0 },
                    NavigationLookup::Last { nav_slot: width },
                    NavigationLookup::Last {
                        nav_slot: 2 * width,
                    },
                    NavigationLookup::Prev {
                        nav_slot: 2 * width,
                    },
                    NavigationLookup::PrevBuffer {
                        buffer_idx: 0,
                        offset: 1,
                    },
                    NavigationLookup::PrevBuffer {
                        buffer_idx: 0,
                        offset: 3,
                    },
                    NavigationLookup::PrevBuffer {
                        buffer_idx: 0,
                        offset: 5,
                    },
                ];
                // Independent model: FIRST latches its ordinal, while the ring
                // retains four newest rows.
                let mut first = NavigationDatum::Missing;
                let mut history = VecDeque::new();
                for row in 0..=306 {
                    let at = |idx| {
                        history
                            .get(idx)
                            .copied()
                            .unwrap_or(NavigationDatum::Missing)
                    };
                    let expected = [
                        first,
                        at(0),
                        at(0),
                        at(1),
                        at(0),
                        at(2),
                        NavigationDatum::Missing, // Offset 5 is outside the four-row ring.
                    ];
                    for (lookup, expected) in lookups.into_iter().zip(expected) {
                        let expected_one = expected_words::<1>(width, expected);
                        let expected_two = expected_words::<2>(width, expected);
                        for words in [&logical, &direct] {
                            let frame = packed.view(words)?;
                            let view = NavigationReadView::Packed(frame);
                            let read = packed.resolve(lookup);
                            assert_eq!(
                                frame.read_words::<1>(lookup),
                                expected_one,
                                "{domain:?} FIRST({first_offset}) row {row} {lookup:?}"
                            );
                            assert_eq!(
                                frame.read_words::<2>(lookup),
                                expected_two,
                                "{domain:?} FIRST({first_offset}) row {row} {lookup:?}"
                            );
                            assert_eq!(
                                read.map_or(NavigationDatum::Missing, |read| view
                                    .resolved::<1>(read)),
                                expected_one,
                                "{domain:?} FIRST({first_offset}) row {row} {lookup:?}"
                            );
                            assert_eq!(
                                read.map_or(NavigationDatum::Missing, |read| view
                                    .resolved::<2>(read)),
                                expected_two,
                                "{domain:?} FIRST({first_offset}) row {row} {lookup:?}"
                            );
                            assert_eq!(
                                view.primitive(lookup),
                                expected_one.map(|[v]| v),
                                "{domain:?} FIRST({first_offset}) row {row} {lookup:?}"
                            );
                            assert_eq!(
                                view.decimal128(lookup),
                                expected_two.map(|[lo, hi]| (lo, hi)),
                                "{domain:?} FIRST({first_offset}) row {row} {lookup:?}"
                            );
                        }
                    }
                    if row == 306 {
                        break;
                    }
                    let value = [row as u64, u64::MAX - row as u64];
                    let is_null = row % 3 == 1 || row == 2 || row == 305;
                    for (writer, resolved) in updates.into_iter().zip(resolved) {
                        packed
                            .view_mut(&mut logical)?
                            .apply_update(writer, value, is_null)?;
                        resolved.apply(&mut direct, value, is_null);
                    }
                    let entry = if is_null {
                        NavigationDatum::Null
                    } else {
                        NavigationDatum::Value(value)
                    };
                    if row == first_offset {
                        first = entry;
                    }
                    history.push_front(entry);
                    history.truncate(4);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn prev_buffer_supports_deep_history_up_to_max_prev_depth() -> Result<()> {
        for domain in [
            NavigationValueDomain::Primitive,
            NavigationValueDomain::Decimal128,
        ] {
            for depth in [10, MAX_PREV_DEPTH] {
                let width = domain.storage_width();
                let layout = NavigationLayout {
                    prev_buffer_slots: vec![PrevBufferInfo {
                        symbol_idx: None,
                        value_idx: 0,
                        buffer_idx: 0,
                        depth,
                        domain,
                    }],
                    num_prev_buffers: width,
                    ..Default::default()
                };
                let packed = PackedNavigationLayout::try_new(&layout)?;
                let resolved = packed.resolve_update(update(
                    NavigationKind::PrevBuffer,
                    0,
                    domain,
                ))?;
                let mut words = vec![0; packed.frame_words()];
                let mut history = VecDeque::new();
                let total_rows = depth + 15;
                for row in 0..total_rows {
                    let val = [row as u64 + 1, u64::MAX - row as u64];
                    let is_null = row % 5 == 2;
                    resolved.apply(&mut words, val, is_null);
                    history.push_front(if is_null {
                        NavigationDatum::Null
                    } else {
                        NavigationDatum::Value(val)
                    });
                    history.truncate(depth + 1);

                    let frame = packed.view(&words)?;
                    for check_depth in [0, 1, depth / 2, depth] {
                        let lookup = NavigationLookup::PrevBuffer {
                            buffer_idx: 0,
                            offset: check_depth + 1,
                        };
                        let expected = history
                            .get(check_depth)
                            .copied()
                            .unwrap_or(NavigationDatum::Missing);
                        assert_eq!(
                            frame.read_words::<1>(lookup),
                            expected_words::<1>(width, expected),
                        );
                        assert_eq!(
                            frame.read_words::<2>(lookup),
                            expected_words::<2>(width, expected),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
