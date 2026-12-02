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

use crate::core::SymbolId;
use crate::execution::matching::ResolvedBoolColumn;
use crate::execution::matching::graph::start_guard::{StartCondition, StaticStartWindow};
use crate::execution::matching::symbols::{BoolColumnProvider, RowLocation, is_true};
use datafusion::arrow::array::{Array, BooleanArray};
use datafusion::common::Result;

// Flat Boolean membership and precheck inputs for candidate evaluation.

#[cfg(test)]
use datafusion::arrow::array::AsArray;
use datafusion::common::DataFusionError;
use datafusion::execution::memory_pool::MemoryReservation;
use std::{ops::Range, sync::Arc};

#[derive(Debug)]
pub(crate) struct MultiBatchBoolColumnsBacking {
    pub(super) columns: Vec<Option<BooleanArray>>,
    pub(super) pre_check_columns: Vec<BooleanArray>,
    pub(super) pre_check_slots: Arc<[Option<usize>]>,
    pub(super) total_rows: usize,
    // Outlive every retained array and slot allocation.
    pub(super) _memory: MemoryReservation,
}

impl MultiBatchBoolColumnsBacking {
    pub(crate) const fn num_rows(&self) -> usize {
        self.total_rows
    }

    /// Return `true` when any required static symbol or mandatory AND-guard has
    /// zero `true` rows across `range` (a complete single-batch partition).
    pub(crate) fn range_missing_any_required(
        &self,
        range: &Range<usize>,
        static_symbol_indices: &[usize],
        and_precheck_columns: &[ResolvedBoolColumn],
    ) -> bool {
        let len = range.len();
        if len == 0 || range.end > self.total_rows {
            return false;
        }
        for &sym_idx in static_symbol_indices {
            if let Some(Some(col)) = self.columns.get(sym_idx)
                && range.end <= col.len()
                && !col.slice(range.start, len).has_true()
            {
                return true;
            }
        }
        for &col_ref in and_precheck_columns {
            if let Some(Some(slot)) = self.pre_check_slots.get(col_ref.index())
                && let Some(col) = self.pre_check_columns.get(*slot)
                && range.end <= col.len()
                && !col.slice(range.start, len).has_true()
            {
                return true;
            }
        }
        false
    }

    #[cfg(test)]
    pub(crate) fn empty_for_test(total_rows: usize) -> Self {
        Self {
            columns: Vec::new(),
            pre_check_columns: Vec::new(),
            pre_check_slots: Arc::from([]),
            total_rows,
            _memory: crate::execution::common::memory::new_unbounded_state_memory()
                .new_empty(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct MultiBatchBoolColumns {
    backing: Arc<MultiBatchBoolColumnsBacking>,
    start: usize,
    end: usize,
}

impl MultiBatchBoolColumns {
    /// Create a logical range view over a shared physical-head Boolean columns backing.
    pub(crate) fn for_range(
        backing: Arc<MultiBatchBoolColumnsBacking>,
        start: usize,
        end: usize,
    ) -> Result<Self> {
        if start > end {
            return Err(DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE Boolean range start {start} exceeds end {end}"
            )));
        }
        if end > backing.total_rows {
            return Err(DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE Boolean range end {end} exceeds backing row count {}",
                backing.total_rows
            )));
        }
        Ok(Self {
            backing,
            start,
            end,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_backing(backing: Arc<MultiBatchBoolColumnsBacking>) -> Self {
        let total_rows = backing.total_rows;
        Self {
            backing,
            start: 0,
            end: total_rows,
        }
    }

    pub(crate) fn backing(&self) -> Arc<MultiBatchBoolColumnsBacking> {
        Arc::clone(&self.backing)
    }

    /// Locate a relative row in this range view, returning physical row location if within bounds.
    #[inline]
    pub(crate) fn locate(&self, relative_row: usize) -> Option<RowLocation> {
        if relative_row >= self.num_rows() {
            None
        } else {
            Some(RowLocation {
                local_row: self.start + relative_row,
            })
        }
    }

    #[inline]
    fn precheck_column(&self, column: ResolvedBoolColumn) -> &BooleanArray {
        let index = self
            .backing
            .pre_check_slots
            .get(column.index())
            .copied()
            .flatten()
            .expect("MATCH_RECOGNIZE static precheck column has no provider slot");
        &self.backing.pre_check_columns[index]
    }

    #[cfg(test)]
    pub(crate) fn with_offsets(
        columns: Vec<Vec<BooleanArray>>,
        pre_check_columns: Vec<Vec<BooleanArray>>,
        pre_check_slots: impl Into<Arc<[Option<usize>]>>,
        cumulative_rows: Vec<usize>,
        batch_offsets: Vec<usize>,
    ) -> Self {
        assert!(
            batch_offsets.iter().all(|offset| *offset == 0),
            "test test_case requires flat source arrays"
        );
        let flat_columns = columns
            .into_iter()
            .map(|inner| {
                if inner.is_empty() {
                    None
                } else {
                    let dyn_arrays: Vec<&dyn Array> =
                        inner.iter().map(|a| a as &dyn Array).collect();
                    let concatenated = datafusion::arrow::compute::concat(&dyn_arrays)
                        .expect("test concat failed");
                    Some(concatenated.as_boolean().clone())
                }
            })
            .collect();

        let flat_prechecks = pre_check_columns
            .into_iter()
            .map(|inner| {
                if inner.is_empty() {
                    BooleanArray::from(Vec::<bool>::new())
                } else {
                    let dyn_arrays: Vec<&dyn Array> =
                        inner.iter().map(|a| a as &dyn Array).collect();
                    let concatenated = datafusion::arrow::compute::concat(&dyn_arrays)
                        .expect("test concat failed");
                    concatenated.as_boolean().clone()
                }
            })
            .collect();

        let total_rows = cumulative_rows.last().copied().unwrap_or(0);
        let backing = Arc::new(MultiBatchBoolColumnsBacking {
            columns: flat_columns,
            pre_check_columns: flat_prechecks,
            pre_check_slots: pre_check_slots.into(),
            total_rows,
            _memory: crate::execution::common::memory::new_unbounded_state_memory()
                .new_empty(),
        });

        Self::from_backing(backing)
    }
}

#[derive(Clone, Copy)]
pub(super) enum BooleanInput {
    Symbol(SymbolId),
    GuardTrue(ResolvedBoolColumn),
    GuardFalse(ResolvedBoolColumn),
}

fn low_bits(len: usize) -> u64 {
    if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    }
}

/// Necessary start and successor conditions over up to 64 readable rows. A
/// collection owns one provider view and one immutable executable variant.
#[derive(Default)]
pub(super) struct CandidateStarts {
    window: Range<usize>,
    bits: u64,
}

impl CandidateStarts {
    /// Return the next possible start or the exclusive end of this word.
    /// A row whose mandatory successor is unread stays eligible for replay.
    pub(super) fn next(
        &mut self,
        row: usize,
        provider: &MultiBatchBoolColumns,
        plan: &StaticStartWindow,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        if plan.enabled_conditions().is_none() || row >= provider.num_rows() {
            return Ok(row);
        }
        if !self.window.contains(&row) {
            let available = provider.num_rows() - row;
            let count = available.min(u64::BITS as usize);
            let mut bits = low_bits(count);
            for (offset, conditions) in [
                plan.enabled_conditions(),
                plan.enabled_successor_conditions(),
            ]
            .into_iter()
            .flatten()
            .take(available)
            .enumerate()
            {
                let readable = count.min(available - offset);
                let present = provider.condition_bits(
                    conditions,
                    row + offset,
                    readable,
                    completed,
                )?;
                // Unread suffix rows may arrive in the next head.
                bits &= present | !low_bits(readable);
                if bits == 0 {
                    break;
                }
            }
            self.bits = bits;
            self.window = row..row + count;
        }
        let candidates = self.bits >> (row - self.window.start);
        Ok(if candidates == 0 {
            self.window.end
        } else {
            row + candidates.trailing_zeros() as usize
        })
    }
}

impl MultiBatchBoolColumns {
    fn condition_bits(
        &self,
        conditions: &[StartCondition],
        start: usize,
        len: usize,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<u64> {
        let mask = low_bits(len);
        let mut any = 0;
        for condition in conditions {
            if any == mask {
                break;
            }
            any |= match condition {
                StartCondition::StaticSymbol(id) => {
                    self.boolean_bits(BooleanInput::Symbol(*id), start, len, completed)?
                }
                StartCondition::NecessaryAnd(columns) => {
                    let mut allowed = mask;
                    for &column in columns.iter() {
                        allowed &= !self.boolean_bits(
                            BooleanInput::GuardFalse(column),
                            start,
                            len,
                            completed,
                        )?;
                        if allowed == 0 {
                            break;
                        }
                    }
                    allowed
                }
            };
        }
        Ok(any)
    }

    pub(super) fn boolean_bits(
        &self,
        input: BooleanInput,
        start: usize,
        len: usize,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<u64> {
        debug_assert!(len <= u64::BITS as usize && start + len <= self.num_rows());
        let column = match input {
            BooleanInput::Symbol(id) => self.backing.columns[id.index()]
                .as_ref()
                .expect("sealed physical membership"),
            BooleanInput::GuardTrue(col) | BooleanInput::GuardFalse(col) => {
                self.precheck_column(col)
            }
        };
        let read = |buffer: &datafusion::arrow::buffer::BooleanBuffer| {
            let offset = buffer.offset() + self.start + start;
            let chunks = buffer.inner().bit_chunks(offset, len);
            if chunks.chunk_len() == 0 {
                chunks.remainder_bits()
            } else {
                chunks.iter().next().unwrap()
            }
        };
        let values = read(column.values());
        let bits = if matches!(input, BooleanInput::GuardFalse(_)) {
            !values
        } else {
            values
        };
        let valid = column
            .nulls()
            .map_or_else(|| low_bits(len), |nulls| read(nulls.inner()));
        completed(1)?;
        Ok(bits & valid)
    }
}

impl BoolColumnProvider for MultiBatchBoolColumns {
    #[inline]
    fn locate_with_work(
        &self,
        row: usize,
        _completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Option<RowLocation>> {
        Ok(self.locate(row))
    }

    #[inline]
    fn get_bool_with_loc(&self, symbol_id: SymbolId, loc: RowLocation) -> bool {
        let col = self.backing.columns[symbol_id.index()]
            .as_ref()
            .expect("MATCH_RECOGNIZE static symbol has no provider column");
        is_true(col, loc.local_row)
    }

    #[inline]
    fn get_bool_from_col_with_loc(
        &self,
        column: ResolvedBoolColumn,
        loc: RowLocation,
    ) -> bool {
        is_true(self.precheck_column(column), loc.local_row)
    }

    #[inline]
    fn precheck_is_false(&self, column: ResolvedBoolColumn, loc: RowLocation) -> bool {
        let column = self.precheck_column(column);
        column.is_valid(loc.local_row) && !column.value(loc.local_row)
    }

    fn symbol_is_present_in_range(
        &self,
        symbol_id: SymbolId,
        range: Range<usize>,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        if range.start > range.end || range.end > self.num_rows() {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE presence range {range:?} is outside its Boolean provider"
            );
        }
        let range_len = range.len();
        let present = self
            .backing
            .columns
            .get(symbol_id.index())
            .and_then(Option::as_ref)
            .is_some_and(|col| col.slice(self.start + range.start, range_len).has_true());
        completed(range_len)?;
        Ok(present)
    }

    #[inline]
    fn num_rows(&self) -> usize {
        self.end - self.start
    }
}

#[cfg(test)]
mod tests;
