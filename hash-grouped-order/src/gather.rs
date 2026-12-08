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

//! Column gathering shared by output and Arrow row ordering.

mod bucket;
mod byte_view;
mod complex;
mod placeholder;
#[cfg(test)]
mod tests;

use crate::sort_partition::RowRef;
use datafusion::arrow::array::{
    Array, ArrayRef, BinaryViewArray, StringViewArray, new_empty_array,
};
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::datatypes::{BinaryViewType, DataType, StringViewType};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::MemoryReservation;

pub use byte_view::compact_byte_view_array;
pub use complex::{
    canonical_interleave_type, contains_dictionary, contains_run_end_encoded,
    interleave_compact, interleave_compact_with_memory, retype_gather_data,
};

pub(crate) use bucket::{
    BatchBucketPlan, constant_fill_column, supports_exact_constant_fill,
};
pub(crate) use byte_view::{
    ByteViewColumnPlan, build_byte_view_plans, byte_view_plans_allocated_bytes,
};
pub(crate) use complex::map_gather_child_types;
pub(crate) use placeholder::{
    PlaceholderArray, can_omit_column, non_null_placeholder_bytes, placeholder_array,
};

use bucket::{
    gather_boolean_bucketed, gather_boolean_single, gather_primitive_bucketed,
    gather_primitive_single, gather_views_bucketed,
};
#[cfg(test)]
use byte_view::build_byte_view_plan_typed;
use byte_view::{gather_byte_views_tracked, gather_byte_views_with_plan};

/// Temporary scratch charged to the caller's reservation. FairSpillPool checks
/// each spillable reservation separately, so a sibling reservation would omit
/// the caller's retained bytes from admission. Only this guard's delta is freed.
pub(crate) struct ScratchReservation<'a> {
    memory: &'a MemoryReservation,
    bytes: usize,
}

impl<'a> ScratchReservation<'a> {
    pub(crate) fn new(memory: &'a MemoryReservation) -> Self {
        Self { memory, bytes: 0 }
    }

    pub(crate) fn try_grow(&mut self, additional: usize) -> Result<()> {
        let bytes = self.bytes.checked_add(additional).ok_or_else(|| {
            DataFusionError::ResourcesExhausted("scratch reservation overflow".into())
        })?;
        self.memory.try_grow(additional)?;
        self.bytes = bytes;
        Ok(())
    }

    pub(crate) fn size(&self) -> usize {
        self.bytes
    }

    pub(crate) fn shrink(&mut self, bytes: usize) {
        let released = bytes.min(self.bytes);
        self.memory.shrink(released);
        self.bytes -= released;
    }

    pub(crate) fn try_resize(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            self.try_grow(bytes - self.bytes)?;
        } else {
            self.memory.shrink(self.bytes - bytes);
            self.bytes = bytes;
        }
        Ok(())
    }

    /// Transfer ownership of the currently accounted bytes to the parent
    /// reservation so dropping this guard will not shrink them.
    pub(crate) fn disarm(&mut self) {
        self.bytes = 0;
    }
}

impl Drop for ScratchReservation<'_> {
    fn drop(&mut self) {
        self.memory.shrink(self.bytes);
    }
}

/// Coordinates accepted by both public tuple-based helpers and engine gathers.
pub(super) trait GatherIndex {
    fn coords(&self) -> (usize, usize);
}

impl GatherIndex for (usize, usize) {
    #[inline]
    fn coords(&self) -> (usize, usize) {
        *self
    }
}

impl GatherIndex for RowRef {
    #[inline]
    fn coords(&self) -> (usize, usize) {
        (self.batch_idx as usize, self.row_idx as usize)
    }
}

/// Gather sorting keys from sources already selected and remapped by the caller.
pub(crate) fn columns<'a>(
    batches: usize,
    num_columns: usize,
    indices: &mut [(usize, usize)],
    mut array: impl FnMut(usize, usize) -> &'a dyn Array,
) -> Result<Vec<ArrayRef>> {
    if indices.is_empty() && batches != 0 {
        return Ok((0..num_columns)
            .map(|column| new_empty_array(array(0, column).data_type()))
            .collect());
    }
    let mut arrays = Vec::with_capacity(batches);
    let mut columns = Vec::with_capacity(num_columns);
    for column in 0..num_columns {
        arrays.clear();
        arrays.extend((0..batches).map(|batch| array(batch, column)));
        columns.push(interleave_compact(&arrays, indices)?);
    }
    Ok(columns)
}

/// Memory owned by a gathered byte-view column excluding source `data_buffers`
/// already retained and charged by the caller's input batches.
fn unshared_byte_view_bytes(array: &dyn Array) -> usize {
    let shared: usize =
        if let Some(view) = array.as_any().downcast_ref::<StringViewArray>() {
            view.data_buffers().iter().map(Buffer::capacity).sum()
        } else if let Some(view) = array.as_any().downcast_ref::<BinaryViewArray>() {
            view.data_buffers().iter().map(Buffer::capacity).sum()
        } else {
            0
        };
    array.get_array_memory_size().saturating_sub(shared)
}

/// Engine gather: retain compact coordinates until a column needs Arrow interleave.
pub(crate) fn columns_from_rows(
    batches: &[RecordBatch],
    rows: &[RowRef],
    mut placeholder: impl FnMut(usize) -> Option<PlaceholderArray>,
    share_views: bool,
    view_plans: Option<&[Option<ByteViewColumnPlan>]>,
    bucket: Option<&BatchBucketPlan>,
    memory: Option<&MemoryReservation>,
) -> Result<Vec<ArrayRef>> {
    let schema = batches[0].schema();
    // Keep earlier output columns charged while gathering subsequent columns.
    let mut retained = memory.map(ScratchReservation::new);
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    enum ColumnCharge {
        Skip,
        Full,
        UnsharedByteView,
    }
    let mut push_column = |array: ArrayRef, charge: ColumnCharge| -> Result<()> {
        if let Some(scratch) = &mut retained {
            let bytes = match charge {
                ColumnCharge::Skip => 0,
                ColumnCharge::Full => array.get_array_memory_size(),
                ColumnCharge::UnsharedByteView => {
                    unshared_byte_view_bytes(array.as_ref())
                }
            };
            if bytes > 0 {
                scratch.try_grow(bytes)?;
            }
        }
        columns.push(array);
        Ok(())
    };
    let mut fallback_rows = None;
    let mut selected = Vec::new();
    let mut indices = None;
    for (column, field) in schema.fields().iter().enumerate() {
        if rows.is_empty() {
            push_column(new_empty_array(field.data_type()), ColumnCharge::Full)?;
            continue;
        }
        if let Some(placeholder) = placeholder(column) {
            let charge = if placeholder.reused_shared_buffer {
                ColumnCharge::Skip
            } else {
                ColumnCharge::Full
            };
            push_column(placeholder.array, charge)?;
            continue;
        }
        if bucket.is_some() || batches.len() == 1 {
            macro_rules! primitive {
                ($t:ty) => {
                    Some(if let Some(plan) = bucket {
                        gather_primitive_bucketed::<$t>(
                            batches,
                            column,
                            field.data_type(),
                            plan,
                        )
                    } else {
                        gather_primitive_single::<$t>(
                            batches[0].column(column).as_ref(),
                            rows,
                        )
                    })
                };
            }
            let primitive = datafusion::arrow::array::downcast_primitive! {
                field.data_type() => (primitive),
                _ => None
            };
            if let Some(array) = primitive {
                push_column(array, ColumnCharge::Full)?;
                continue;
            }
            if matches!(field.data_type(), DataType::Boolean) {
                let array = if let Some(plan) = bucket {
                    gather_boolean_bucketed(batches, column, plan)
                } else {
                    gather_boolean_single(batches[0].column(column).as_ref(), rows)
                };
                push_column(array, ColumnCharge::Full)?;
                continue;
            }
        }
        let view_plan = view_plans.and_then(|p| p[column].as_ref());
        if let (
            Some(bucket),
            Some(
                plan @ (ByteViewColumnPlan::InlineOnly { .. }
                | ByteViewColumnPlan::Shared { .. }),
            ),
        ) = (bucket, view_plan)
        {
            push_column(
                match field.data_type() {
                    DataType::Utf8View => gather_views_bucketed::<StringViewType>(
                        batches, column, bucket, plan,
                    ),
                    DataType::BinaryView => gather_views_bucketed::<BinaryViewType>(
                        batches, column, bucket, plan,
                    ),
                    _ => unreachable!("byte-view plan"),
                },
                ColumnCharge::UnsharedByteView,
            )?;
            continue;
        }
        // Sparse tails visit only referenced batches. Remap compact coordinates
        // lazily, and only for columns that did not take a direct gather path.
        let sparse = rows.len() < batches.len();
        let source_rows = if sparse {
            fallback_rows
                .get_or_insert_with(|| {
                    selected.extend(rows.iter().map(|r| r.batch_idx));
                    selected.sort_unstable();
                    selected.dedup();
                    rows.iter()
                        .map(|r| {
                            RowRef::new(
                                selected
                                    .binary_search(&r.batch_idx)
                                    .expect("selected batch")
                                    as u32,
                                r.row_idx,
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .as_slice()
        } else {
            rows
        };
        let arrays: Vec<&dyn Array> = if sparse {
            selected
                .iter()
                .map(|&b| batches[b as usize].column(column).as_ref())
                .collect()
        } else {
            batches.iter().map(|b| b.column(column).as_ref()).collect()
        };
        macro_rules! views {
            ($t:ty) => {
                if !sparse && let Some(plan) = view_plan {
                    gather_byte_views_with_plan::<$t>(&arrays, source_rows, plan)?
                } else {
                    gather_byte_views_tracked::<$t>(&arrays, source_rows, share_views)?
                }
            };
        }
        let (array, reused_source_buffers) = match field.data_type() {
            DataType::Utf8View => views!(StringViewType),
            DataType::BinaryView => views!(BinaryViewType),
            _ => {
                let indices = indices.get_or_insert_with(|| {
                    source_rows
                        .iter()
                        .map(GatherIndex::coords)
                        .collect::<Vec<_>>()
                });
                (interleave_compact(&arrays, indices)?, false)
            }
        };
        let charge = if reused_source_buffers {
            ColumnCharge::UnsharedByteView
        } else {
            ColumnCharge::Full
        };
        push_column(array, charge)?;
    }
    Ok(columns)
}
