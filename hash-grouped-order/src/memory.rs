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

//! Deduplicated Arrow [`RecordBatch`] buffer and array-object memory accounting
//! (compatibility layer for DataFusion 55.3, where `RecordBatchMemoryCounter`
//! lacks `count_array`, `count_batch_with_array_overhead`, and
//! `RecordBatchMemoryTracker`).

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::num::NonZero;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayData, ArrayRef, AsArray, GenericByteArray, GenericByteViewArray,
    GenericListArray, GenericListViewArray, OffsetSizeTrait, RunArray,
    downcast_primitive_array,
};
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::datatypes::{
    ByteArrayType, ByteViewType, DataType, Int8Type, Int16Type, Int32Type, Int64Type,
    RunEndIndexType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use datafusion::arrow::record_batch::RecordBatch;

/// Tracks memory used by a sequence of [`RecordBatch`]es that may share
/// underlying Arrow buffers and array objects, counting each once.
#[derive(Debug, Default)]
pub(crate) struct RecordBatchMemoryCounter {
    counted_buffers: HashMap<NonZero<usize>, usize>,
    counted_arrays: HashSet<usize>,
    memory_usage: usize,
}

impl RecordBatchMemoryCounter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn count_batch(&mut self, batch: &RecordBatch) -> usize {
        let prev = self.memory_usage;
        for array in batch.columns() {
            visit_array_buffers(array.as_ref(), self);
        }
        self.memory_usage - prev
    }

    pub(crate) fn count_array(&mut self, array: &dyn Array) -> usize {
        let prev = self.memory_usage;
        visit_array_buffers(array, self);
        self.memory_usage - prev
    }

    pub(crate) fn count_batch_with_array_overhead(
        &mut self,
        batch: &RecordBatch,
    ) -> usize {
        let mut total_size = self.count_batch(batch);
        let mut array_overhead = 0;
        for array in batch.columns() {
            array_overhead += count_unique_array_object_memory_size(array, &mut |id| {
                self.counted_arrays.insert(id)
            });
        }
        total_size += array_overhead;
        self.memory_usage += array_overhead;
        total_size
    }

    #[cfg(test)]
    pub(crate) fn memory_usage(&self) -> usize {
        self.memory_usage
    }
}

impl BufferVisitor for RecordBatchMemoryCounter {
    fn visit(&mut self, buffer: &Buffer) {
        let counted = self
            .counted_buffers
            .entry(buffer.data_ptr().addr())
            .or_insert(0);
        let growth = buffer.capacity().saturating_sub(*counted);
        *counted += growth;
        self.memory_usage += growth;
    }
}

/// Reference-counted variant of [`RecordBatchMemoryCounter`] supporting
/// incremental release as buffered batches are drained.
#[derive(Debug, Default)]
pub(crate) struct RecordBatchMemoryTracker {
    counted_buffers: HashMap<NonZero<usize>, (u32, usize)>,
    counted_arrays: HashMap<usize, u32>,
    memory_usage: usize,
}

impl RecordBatchMemoryTracker {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn count_batch(&mut self, batch: &RecordBatch) -> usize {
        let prev = self.memory_usage;
        for array in batch.columns() {
            visit_array_buffers(array.as_ref(), self);
        }
        self.memory_usage - prev
    }

    pub(crate) fn count_batch_with_array_overhead(
        &mut self,
        batch: &RecordBatch,
    ) -> usize {
        let mut total_size = self.count_batch(batch);
        let mut array_overhead = 0;
        for array in batch.columns() {
            array_overhead += count_unique_array_object_memory_size(array, &mut |id| {
                let count = self.counted_arrays.entry(id).or_insert(0);
                *count += 1;
                *count == 1
            });
        }
        total_size += array_overhead;
        self.memory_usage += array_overhead;
        total_size
    }

    pub(crate) fn uncount_batch(&mut self, batch: &RecordBatch) -> usize {
        let prev = self.memory_usage;
        for array in batch.columns() {
            visit_array_buffers(array.as_ref(), &mut Uncount(self));
        }
        prev - self.memory_usage
    }

    pub(crate) fn uncount_batch_with_array_overhead(
        &mut self,
        batch: &RecordBatch,
    ) -> usize {
        let mut total_released = self.uncount_batch(batch);
        let mut array_overhead = 0;
        for array in batch.columns() {
            array_overhead +=
                count_unique_array_object_memory_size(array, &mut |id| match self
                    .counted_arrays
                    .get_mut(&id)
                {
                    Some(count) if *count > 1 => {
                        *count -= 1;
                        false
                    }
                    Some(_) => {
                        self.counted_arrays.remove(&id);
                        true
                    }
                    None => false,
                });
        }
        total_released += array_overhead;
        self.memory_usage -= array_overhead;
        total_released
    }
}

impl BufferVisitor for RecordBatchMemoryTracker {
    fn visit(&mut self, buffer: &Buffer) {
        let (count, counted) = self
            .counted_buffers
            .entry(buffer.data_ptr().addr())
            .or_insert((0, 0));
        *count += 1;
        let growth = buffer.capacity().saturating_sub(*counted);
        *counted += growth;
        self.memory_usage += growth;
    }
}

struct Uncount<'a>(&'a mut RecordBatchMemoryTracker);

impl BufferVisitor for Uncount<'_> {
    fn visit(&mut self, buffer: &Buffer) {
        if let Entry::Occupied(mut entry) =
            self.0.counted_buffers.entry(buffer.data_ptr().addr())
        {
            let (count, _) = entry.get_mut();
            *count -= 1;
            if *count == 0 {
                let (_, capacity) = entry.remove();
                self.0.memory_usage -= capacity;
            }
        }
    }
}

trait BufferVisitor {
    fn visit(&mut self, buffer: &Buffer);
}

fn visit_array_buffers(array: &dyn Array, visitor: &mut impl BufferVisitor) {
    if let Some(nulls) = array.nulls() {
        visitor.visit(nulls.buffer());
    }

    downcast_primitive_array! {
        array => visitor.visit(array.values().inner()),
        DataType::Null => {}
        DataType::Boolean => visitor.visit(array.as_boolean().values().inner()),
        DataType::Binary => visit_byte_array_buffers(array.as_binary::<i32>(), visitor),
        DataType::LargeBinary => visit_byte_array_buffers(array.as_binary::<i64>(), visitor),
        DataType::Utf8 => visit_byte_array_buffers(array.as_string::<i32>(), visitor),
        DataType::LargeUtf8 => visit_byte_array_buffers(array.as_string::<i64>(), visitor),
        DataType::BinaryView => {
            visit_byte_view_array_buffers(array.as_binary_view(), visitor)
        }
        DataType::Utf8View => visit_byte_view_array_buffers(array.as_string_view(), visitor),
        DataType::FixedSizeBinary(_) => visitor.visit(array.as_fixed_size_binary().values()),
        DataType::List(_) => visit_list_array_buffers(array.as_list::<i32>(), visitor),
        DataType::LargeList(_) => visit_list_array_buffers(array.as_list::<i64>(), visitor),
        DataType::ListView(_) => {
            visit_list_view_array_buffers(array.as_list_view::<i32>(), visitor)
        }
        DataType::LargeListView(_) => {
            visit_list_view_array_buffers(array.as_list_view::<i64>(), visitor)
        }
        DataType::FixedSizeList(_, _) => {
            visit_array_buffers(array.as_fixed_size_list().values().as_ref(), visitor)
        }
        DataType::Struct(_) => {
            for child in array.as_struct().columns() {
                visit_array_buffers(child.as_ref(), visitor);
            }
        }
        DataType::Union(_, _) => {
            let array = array.as_union();
            visitor.visit(array.type_ids().inner());
            if let Some(offsets) = array.offsets() {
                visitor.visit(offsets.inner());
            }
            for (type_id, _) in array.fields().iter() {
                visit_array_buffers(array.child(type_id).as_ref(), visitor);
            }
        }
        DataType::Dictionary(_, _) => {
            let array = array.as_any_dictionary();
            visit_array_buffers(array.keys(), visitor);
            visit_array_buffers(array.values().as_ref(), visitor);
        }
        DataType::Map(_, _) => {
            let array = array.as_map();
            visitor.visit(array.offsets().inner().inner());
            visit_array_buffers(array.entries(), visitor);
        }
        DataType::RunEndEncoded(run_ends, _) => match run_ends.data_type() {
            DataType::Int16 => visit_run_array_buffers::<Int16Type>(array, visitor),
            DataType::Int32 => visit_run_array_buffers::<Int32Type>(array, visitor),
            DataType::Int64 => visit_run_array_buffers::<Int64Type>(array, visitor),
            _ => visit_array_data_buffers(&array.to_data(), visitor),
        },
        _ => visit_array_data_buffers(&array.to_data(), visitor),
    }
}

fn visit_byte_array_buffers<T: ByteArrayType>(
    array: &GenericByteArray<T>,
    visitor: &mut impl BufferVisitor,
) {
    visitor.visit(array.offsets().inner().inner());
    visitor.visit(array.values());
}

fn visit_byte_view_array_buffers<T: ByteViewType>(
    array: &GenericByteViewArray<T>,
    visitor: &mut impl BufferVisitor,
) {
    visitor.visit(array.views().inner());
    for buffer in array.data_buffers().iter() {
        visitor.visit(buffer);
    }
}

fn visit_list_array_buffers<O: OffsetSizeTrait>(
    array: &GenericListArray<O>,
    visitor: &mut impl BufferVisitor,
) {
    visitor.visit(array.offsets().inner().inner());
    visit_array_buffers(array.values().as_ref(), visitor);
}

fn visit_list_view_array_buffers<O: OffsetSizeTrait>(
    array: &GenericListViewArray<O>,
    visitor: &mut impl BufferVisitor,
) {
    visitor.visit(array.offsets().inner());
    visitor.visit(array.sizes().inner());
    visit_array_buffers(array.values().as_ref(), visitor);
}

fn visit_run_array_buffers<R: RunEndIndexType>(
    array: &dyn Array,
    visitor: &mut impl BufferVisitor,
) {
    if let Some(array) = array.as_any().downcast_ref::<RunArray<R>>() {
        visitor.visit(array.run_ends().inner().inner());
        visit_array_buffers(array.values().as_ref(), visitor);
    } else {
        visit_array_data_buffers(&array.to_data(), visitor);
    }
}

fn visit_array_data_buffers(array_data: &ArrayData, visitor: &mut impl BufferVisitor) {
    for buffer in array_data.buffers() {
        visitor.visit(buffer);
    }
    if let Some(nulls) = array_data.nulls() {
        visitor.visit(nulls.buffer());
    }
    for child in array_data.child_data() {
        visit_array_data_buffers(child, visitor);
    }
}

fn count_unique_array_object_memory_size(
    array: &ArrayRef,
    first_seen: &mut impl FnMut(usize) -> bool,
) -> usize {
    let array_ptr = Arc::as_ptr(array).cast::<()>() as usize;
    if !first_seen(array_ptr) {
        return 0;
    }

    let children = array_children(array);
    let children_overhead: usize = children
        .iter()
        .map(|child| child.get_array_memory_size() - child.get_buffer_memory_size())
        .sum();
    let own_overhead = array.get_array_memory_size()
        - array.get_buffer_memory_size()
        - children_overhead;

    own_overhead
        + children
            .into_iter()
            .map(|child| count_unique_array_object_memory_size(child, first_seen))
            .sum::<usize>()
}

fn array_children(array: &ArrayRef) -> Vec<&ArrayRef> {
    match array.data_type() {
        DataType::Struct(_) => array.as_struct().columns().iter().collect(),
        DataType::List(_) => vec![array.as_list::<i32>().values()],
        DataType::LargeList(_) => vec![array.as_list::<i64>().values()],
        DataType::ListView(_) => vec![array.as_list_view::<i32>().values()],
        DataType::LargeListView(_) => vec![array.as_list_view::<i64>().values()],
        DataType::FixedSizeList(_, _) => vec![array.as_fixed_size_list().values()],
        DataType::Map(_, _) => {
            let map = array.as_map();
            vec![map.keys(), map.values()]
        }
        DataType::Union(_, _) => {
            let union = array.as_union();
            union
                .fields()
                .iter()
                .map(|(type_id, _)| union.child(type_id))
                .collect()
        }
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => vec![array.as_dictionary::<Int8Type>().values()],
            DataType::Int16 => vec![array.as_dictionary::<Int16Type>().values()],
            DataType::Int32 => vec![array.as_dictionary::<Int32Type>().values()],
            DataType::Int64 => vec![array.as_dictionary::<Int64Type>().values()],
            DataType::UInt8 => vec![array.as_dictionary::<UInt8Type>().values()],
            DataType::UInt16 => vec![array.as_dictionary::<UInt16Type>().values()],
            DataType::UInt32 => vec![array.as_dictionary::<UInt32Type>().values()],
            DataType::UInt64 => vec![array.as_dictionary::<UInt64Type>().values()],
            _ => unreachable!("invalid dictionary key type: {key_type}"),
        },
        DataType::RunEndEncoded(run_ends, _) => match run_ends.data_type() {
            DataType::Int16 => array
                .as_any()
                .downcast_ref::<RunArray<Int16Type>>()
                .map(|array| vec![array.values()])
                .unwrap_or_default(),
            DataType::Int32 => array
                .as_any()
                .downcast_ref::<RunArray<Int32Type>>()
                .map(|array| vec![array.values()])
                .unwrap_or_default(),
            DataType::Int64 => array
                .as_any()
                .downcast_ref::<RunArray<Int64Type>>()
                .map(|array| vec![array.values()])
                .unwrap_or_default(),
            _ => vec![],
        },
        _ => vec![],
    }
}
