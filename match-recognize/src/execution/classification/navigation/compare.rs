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

//! Column-to-neighbor comparison and null-test kernels for static navigation.

use super::{Neighbor, fill_offset_default};
use crate::execution::classification::packed::dispatch_primitive;
use crate::execution::common::nulls::is_logically_null;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use datafusion::arrow::array::{Array, ArrayRef, AsArray, make_comparator};
use datafusion::arrow::datatypes::{DataType, Decimal128Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use std::ops::Range;

#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) fn apply_navigation_group(
    history: &SharedHistoryBuffer,
    batch: &RecordBatch,
    local: usize,
    absolute: usize,
    partition: Range<usize>,
    column: Option<usize>,
    neighbor: &Neighbor,
    bits: &[u64; 4],
    out: &mut [u64],
    memory: &MemoryReservation,
) -> Result<()> {
    let len = out.len();
    let valid = neighbor.valid_span(absolute, &partition, len);
    for missing in [0..valid.start, valid.end..len] {
        if missing.is_empty() {
            continue;
        }
        if let (Some(c), Some(value)) = (column, &neighbor.default) {
            let mut at = missing.start;
            while at < missing.end {
                let n = neighbor.missing_len(missing.end - at);
                let scratch = memory.new_empty();
                let right = fill_offset_default(value, n, &scratch)?;
                apply(
                    Some(batch.column(c)),
                    local + at,
                    &right,
                    0,
                    bits,
                    &mut out[at..at + n],
                )?;
                at += n;
            }
        } else {
            let mask = if neighbor.default.is_some() {
                bits[1]
            } else {
                bits[3]
            };
            if mask != 0 {
                for word in &mut out[missing] {
                    *word |= mask;
                }
            }
        }
    }
    let left_col = column.map(|c| batch.column(c));
    neighbor.visit_shifted_column(
        history,
        batch,
        local + valid.start,
        absolute + valid.start,
        &mut out[valid],
        |left, right_col, right_offset, out| {
            apply(left_col, left, right_col, right_offset, bits, out)
        },
    )
}

#[inline]
pub(super) fn apply(
    left: Option<&ArrayRef>,
    at: usize,
    right: &ArrayRef,
    offset: usize,
    masks: &[u64; 4],
    out: &mut [u64],
) -> Result<()> {
    let Some(left) = left else {
        if matches!(right.data_type(), DataType::Null) {
            // Arrow NullArray carries no physical null buffer, yet every element
            // is logically NULL.
            if masks[3] != 0 {
                for mask in out.iter_mut() {
                    *mask |= masks[3];
                }
            }
            return Ok(());
        }
        if !matches!(
            right.data_type(),
            DataType::Dictionary(..) | DataType::Union(..) | DataType::RunEndEncoded(..)
        ) {
            if let Some(nulls) = right.nulls() {
                for (i, mask) in out.iter_mut().enumerate() {
                    *mask |= if nulls.is_null(offset + i) {
                        masks[3]
                    } else {
                        masks[1]
                    };
                }
            } else if masks[1] != 0 {
                for mask in out.iter_mut() {
                    *mask |= masks[1];
                }
            }
            return Ok(());
        }
        // Encoded slices retain unselected children. Expanding logical_nulls
        // can allocate for billions of unused rows or rescan all preceding runs.
        // Resolve only selected rows (run ends use binary search).
        for (i, mask) in out.iter_mut().enumerate() {
            *mask |= if is_logically_null(right.as_ref(), offset + i) {
                masks[3]
            } else {
                masks[1]
            };
        }
        return Ok(());
    };
    macro_rules! primitive {
        ($ty:ty, $key:expr) => {{
            let l = left.as_primitive::<$ty>();
            let r = right.as_primitive::<$ty>();
            let key = $key;
            if l.nulls().is_none() && r.nulls().is_none() {
                let ls = &l.values()[at..at + out.len()];
                let rs = &r.values()[offset..offset + out.len()];
                for ((&a, &b), mask) in ls.iter().zip(rs.iter()).zip(out.iter_mut()) {
                    let ord = key(a).cmp(&key(b));
                    *mask |= masks[(ord as i8 + 1) as usize];
                }
            } else {
                for (i, mask) in out.iter_mut().enumerate() {
                    if l.is_valid(at + i) && r.is_valid(offset + i) {
                        let ord = key(l.value(at + i)).cmp(&key(r.value(offset + i)));
                        *mask |= masks[(ord as i8 + 1) as usize];
                    }
                }
            }
        }};
    }
    dispatch_primitive!(
        left.data_type(),
        primitive,
        DataType::Decimal128(_, _) => primitive!(Decimal128Type, |v| v),
        _ => {
            let l = left.slice(at, out.len());
            let r = right.slice(offset, out.len());
            let ln = l.logical_nulls();
            let rn = r.logical_nulls();
            let cmp = make_comparator(l.as_ref(), r.as_ref(), Default::default())?;
            for (i, mask) in out.iter_mut().enumerate() {
                if !ln.as_ref().is_some_and(|v| v.is_null(i))
                    && !rn.as_ref().is_some_and(|v| v.is_null(i))
                {
                    *mask |= masks[(cmp(i, i) as i8 + 1) as usize];
                }
            }
        },
    );
    Ok(())
}
