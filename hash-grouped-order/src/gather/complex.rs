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

//! Recursive dictionary-compacting and run-end-preserving Arrow interleaving.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayData, ArrayRef, AsArray, DictionaryArray, FixedSizeListArray,
    GenericListArray, GenericListViewArray, ListArray, ListLikeArray, MapArray,
    NullBufferBuilder, OffsetSizeTrait, PrimitiveArray, RunArray, StructArray,
    UnionArray, make_array, new_empty_array,
};
use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use datafusion::arrow::compute::interleave;
use datafusion::arrow::datatypes::{
    ArrowDictionaryKeyType, ArrowNativeType, BinaryViewType, DataType, Field, FieldRef,
    Int16Type, Int32Type, Int64Type, RunEndIndexType, StringViewType, UnionFields,
    UnionMode,
};
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;

use super::ScratchReservation;
use super::byte_view::gather_byte_views;

fn any_nested_data_type(
    data_type: &DataType,
    pred: &mut impl FnMut(&DataType) -> bool,
) -> bool {
    if pred(data_type) {
        return true;
    }
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| any_nested_data_type(field.data_type(), pred)),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _)
        | DataType::RunEndEncoded(_, field) => {
            any_nested_data_type(field.data_type(), pred)
        }
        DataType::Dictionary(_, values) => any_nested_data_type(values, pred),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| any_nested_data_type(field.data_type(), pred)),
        _ => false,
    }
}

/// Whether a schema subtree contains dictionary values. Even tiny batches can
/// retain full dictionaries, so row counts alone cannot bound merged key space.
pub fn contains_dictionary(data_type: &DataType) -> bool {
    any_nested_data_type(data_type, &mut |dt| {
        matches!(dt, DataType::Dictionary(_, _))
    })
}

/// Whether a type contains run-end encoding, including nested children.
pub fn contains_run_end_encoded(data_type: &DataType) -> bool {
    any_nested_data_type(data_type, &mut |dt| {
        matches!(dt, DataType::RunEndEncoded(_, _))
    })
}

/// Gather source-local dictionary coordinates first. Arrow's generic fallback
/// concatenates *all* dictionaries, including unused values. Deduplicate equal
/// selected values only when the compact coordinates would exhaust the key type.
fn interleave_dictionary<K: ArrowDictionaryKeyType>(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    let dictionaries: Vec<_> = arrays.iter().map(|a| a.as_dictionary::<K>()).collect();
    let total = dictionaries
        .iter()
        .fold(0usize, |n, a| n.saturating_add(a.values().len()));
    // Nested dictionaries must compact their selected values too.
    if K::Native::from_usize(total).is_some()
        && !contains_dictionary(dictionaries[0].values().data_type())
    {
        return interleave_preserving_ree(arrays, indices);
    }
    let mut coordinates = Vec::with_capacity(indices.len());
    let mut mapping = HashMap::with_capacity(indices.len());
    let mut keys = Vec::with_capacity(indices.len());
    for &(source, row) in indices {
        let dictionary = dictionaries[source];
        keys.push(match dictionary.key(row) {
            None => None,
            Some(key) => {
                let next = coordinates.len();
                let index = *mapping.entry((source, key)).or_insert_with(|| {
                    coordinates.push((source, key));
                    next
                });
                Some(index)
            }
        });
    }
    let values: Vec<_> = dictionaries.iter().map(|a| a.values().as_ref()).collect();
    let mut values = interleave_compact_with_memory(&values, &coordinates, None)?;
    if !coordinates.is_empty() && K::Native::from_usize(coordinates.len() - 1).is_none() {
        let converter =
            RowConverter::new(vec![SortField::new(values.data_type().clone())])?;
        let rows = converter.convert_columns(&[Arc::clone(&values)])?;
        let mut distinct = HashMap::with_capacity(coordinates.len());
        let mut selected = Vec::with_capacity(coordinates.len());
        let mut remap = Vec::with_capacity(coordinates.len());
        for (index, row) in rows.iter().enumerate() {
            let next = selected.len();
            let key = *distinct.entry(row).or_insert_with(|| {
                selected.push((0, index));
                next
            });
            // Capacity is max_key + 1, so test the index, not the count.
            K::Native::from_usize(key).ok_or(ArrowError::DictionaryKeyOverflowError)?;
            remap.push(key);
        }
        for key in keys.iter_mut().flatten() {
            *key = remap[*key];
        }
        values = interleave_compact_with_memory(&[values.as_ref()], &selected, None)?;
    }
    let keys = PrimitiveArray::<K>::from_iter(keys.into_iter().map(|key| {
        key.map(|key| K::Native::from_usize(key).expect("validated dictionary capacity"))
    }));
    Ok(Arc::new(DictionaryArray::<K>::try_new(keys, values)?))
}

/// Rewrite child types without losing field names, metadata, or nullability.
pub(crate) fn map_gather_child_types(
    data_type: &DataType,
    mut child: impl FnMut(usize, &DataType) -> Result<DataType>,
) -> Result<DataType> {
    let mut field = |index, field: &FieldRef| -> Result<FieldRef> {
        Ok(Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(child(index, field.data_type())?),
        ))
    };
    Ok(match data_type {
        DataType::RunEndEncoded(ends, values) => {
            DataType::RunEndEncoded(field(0, ends)?, field(1, values)?)
        }
        DataType::Struct(fields) => {
            let mut output = Vec::with_capacity(fields.len());
            for (index, input) in fields.iter().enumerate() {
                output.push(field(index, input)?);
            }
            DataType::Struct(output.into())
        }
        DataType::List(f) => DataType::List(field(0, f)?),
        DataType::LargeList(f) => DataType::LargeList(field(0, f)?),
        DataType::ListView(f) => DataType::ListView(field(0, f)?),
        DataType::LargeListView(f) => DataType::LargeListView(field(0, f)?),
        DataType::FixedSizeList(f, size) => DataType::FixedSizeList(field(0, f)?, *size),
        DataType::Map(f, sorted) => DataType::Map(field(0, f)?, *sorted),
        DataType::Dictionary(keys, values) => {
            DataType::Dictionary(keys.clone(), Box::new(child(0, values)?))
        }
        DataType::Union(fields, mode) => {
            let mut ids = Vec::with_capacity(fields.len());
            let mut output = Vec::with_capacity(fields.len());
            for (index, (id, input)) in fields.iter().enumerate() {
                ids.push(id);
                output.push(field(index, input)?);
            }
            DataType::Union(UnionFields::try_new(ids, output)?, *mode)
        }
        _ => data_type.clone(),
    })
}

/// Normalize nested run-end fields to Arrow's interleave output types.
pub fn canonical_interleave_type(data_type: &DataType) -> Result<DataType> {
    if !contains_run_end_encoded(data_type) {
        return Ok(data_type.clone());
    }
    let mapped =
        map_gather_child_types(data_type, |_, child| canonical_interleave_type(child))?;
    Ok(match mapped {
        DataType::RunEndEncoded(ends, values) => DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", ends.data_type().clone(), false)),
            Arc::new(Field::new("values", values.data_type().clone(), true)),
        ),
        other => other,
    })
}

/// Restore nested gather types, optionally allowing encoded NULL values.
pub fn retype_gather_data(
    data: ArrayData,
    target: &DataType,
    widen_null_values: bool,
) -> Result<ArrayData> {
    if !contains_run_end_encoded(target) {
        return Ok(data);
    }
    let mut children = Vec::with_capacity(data.child_data().len());
    let mut data_type = map_gather_child_types(target, |index, child_type| {
        let child = retype_gather_data(
            data.child_data()[index].clone(),
            child_type,
            widen_null_values,
        )?;
        let child_type = child.data_type().clone();
        children.push(child);
        Ok(child_type)
    })?;
    if widen_null_values && let DataType::RunEndEncoded(ends, values) = &data_type {
        // REE has no outer validity bitmap: absent rows need nullable encoded
        // values, even when the input field's encoded values were non-nullable.
        if !values.is_nullable()
            && make_array(children[1].clone()).logical_null_count() != 0
        {
            data_type = DataType::RunEndEncoded(
                Arc::clone(ends),
                Arc::new(values.as_ref().clone().with_nullable(true)),
            );
        }
    }
    Ok(data
        .into_builder()
        .data_type(data_type)
        .child_data(children)
        .build()?)
}

/// Interleave `arrays` at `indices`, using single-pass compact gathering for
/// `Utf8View`/`BinaryView` columns.
pub fn interleave_compact(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    interleave_compact_with_memory(arrays, indices, None)
}

/// Interleave `arrays` at `indices` and charge the actual output array to `memory`.
/// The temporary charge is released on return; callers account retained output.
/// Preserves declared nested REE fields. Dictionary columns (including container
/// children) compact selected values before exhausting their key space, deduplicating
/// equal values when necessary.
pub fn interleave_compact_with_memory(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
    memory: Option<&MemoryReservation>,
) -> Result<ArrayRef> {
    let mut scratch = memory.map(ScratchReservation::new);
    let output = interleave_compact_impl(arrays, indices)?;
    if let Some(scratch) = &mut scratch {
        scratch.try_grow(output.get_array_memory_size())?;
    }
    Ok(output)
}

fn interleave_compact_impl(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    let Some(first) = arrays.first() else {
        return Ok(interleave(arrays, indices)?);
    };
    let declared = first.data_type();
    if arrays.iter().any(|array| array.data_type() != declared) {
        // Preserve Arrow's type-mismatch error before walking child layouts.
        return Ok(interleave(arrays, indices)?);
    }
    if indices.is_empty() {
        return Ok(new_empty_array(declared));
    }
    match declared {
        DataType::Utf8View => {
            return gather_byte_views::<StringViewType>(arrays, indices, false);
        }
        DataType::BinaryView => {
            return gather_byte_views::<BinaryViewType>(arrays, indices, false);
        }
        _ => {}
    }
    if !contains_dictionary(declared) {
        return interleave_preserving_ree(arrays, indices);
    }
    if let DataType::Dictionary(keys, _) = declared {
        macro_rules! gather_dictionary {
            ($key:ty, $arrays:expr, $indices:expr) => {
                interleave_dictionary::<$key>($arrays, $indices)
            };
        }
        return datafusion::arrow::array::downcast_integer! {
            keys.as_ref() => (gather_dictionary, arrays, indices),
            _ => unreachable!("validated dictionary key type"),
        };
    }
    if let DataType::Struct(fields) = declared {
        let mut columns = Vec::with_capacity(fields.len());
        for column in 0..fields.len() {
            let children: Vec<_> = arrays
                .iter()
                .map(|a| a.as_struct().column(column).as_ref())
                .collect();
            columns.push(interleave_compact_impl(&children, indices)?);
        }
        let nulls = arrays.iter().any(|a| a.null_count() != 0).then(|| {
            NullBuffer::from(BooleanBuffer::collect_bool(indices.len(), |i| {
                let (source, row) = indices[i];
                arrays[source].is_valid(row)
            }))
        });
        return Ok(Arc::new(StructArray::try_new(
            fields.clone(),
            columns,
            nulls,
        )?));
    }
    match declared {
        DataType::List(field) | DataType::ListView(field) => {
            interleave_lists::<i32>(arrays, indices, field)
        }
        DataType::LargeList(field) | DataType::LargeListView(field) => {
            interleave_lists::<i64>(arrays, indices, field)
        }
        DataType::FixedSizeList(field, size) => {
            let children: Vec<_> = arrays
                .iter()
                .map(|a| a.as_fixed_size_list().values().as_ref())
                .collect();
            let mut nulls = NullBufferBuilder::new(indices.len());
            let mut child_indices = Vec::new();
            for &(source, row) in indices {
                nulls.append(arrays[source].is_valid(row));
                // Null rows still own size child slots; slicing rebases values().
                let start = row * *size as usize;
                child_indices
                    .extend((start..start + *size as usize).map(|i| (source, i)));
            }
            let values = interleave_compact_impl(&children, &child_indices)?;
            Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                Arc::clone(field),
                *size,
                values,
                nulls.finish(),
                indices.len(),
            )?))
        }
        DataType::Map(field, sorted) => {
            let lists: Vec<_> = arrays
                .iter()
                .map(|a| ListArray::from(a.as_map().clone()))
                .collect();
            let sources: Vec<_> = lists.iter().map(|a| a as &dyn Array).collect();
            let output = interleave_lists::<i32>(&sources, indices, field)?;
            let (_, offsets, entries, nulls) =
                output.as_list::<i32>().clone().into_parts();
            Ok(Arc::new(MapArray::try_new(
                Arc::clone(field),
                offsets,
                entries.as_struct().clone(),
                nulls,
                *sorted,
            )?))
        }
        DataType::RunEndEncoded(ends, _) => match ends.data_type() {
            DataType::Int16 => interleave_runs::<Int16Type>(arrays, indices),
            DataType::Int32 => interleave_runs::<Int32Type>(arrays, indices),
            DataType::Int64 => interleave_runs::<Int64Type>(arrays, indices),
            _ => unreachable!("validated run-end type"),
        },
        DataType::Union(fields, mode) => interleave_union(arrays, indices, fields, *mode),
        _ => interleave_preserving_ree(arrays, indices),
    }
}

fn interleave_union(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
    fields: &UnionFields,
    mode: UnionMode,
) -> Result<ArrayRef> {
    let unions: Vec<_> = arrays.iter().map(|a| a.as_union()).collect();
    let mut type_ids = Vec::with_capacity(indices.len());
    let (offsets, output_children) = match mode {
        UnionMode::Sparse => {
            for &(source, row) in indices {
                type_ids.push(unions[source].type_id(row));
            }
            let mut output_children = Vec::with_capacity(fields.len());
            for (type_id, _) in fields.iter() {
                let children: Vec<_> =
                    unions.iter().map(|u| u.child(type_id).as_ref()).collect();
                output_children.push(interleave_compact_impl(&children, indices)?);
            }
            (None, output_children)
        }
        UnionMode::Dense => {
            let mut field_slot = [usize::MAX; 128];
            for (slot, (type_id, _)) in fields.iter().enumerate() {
                field_slot[type_id as usize] = slot;
            }
            let mut offsets = Vec::with_capacity(indices.len());
            let mut child_indices: Vec<Vec<(usize, usize)>> =
                vec![Vec::new(); fields.len()];
            for &(source, row) in indices {
                let union = unions[source];
                let type_id = union.type_id(row);
                let slot = field_slot[type_id as usize];
                let child_offset =
                    i32::try_from(child_indices[slot].len()).map_err(|_| {
                        ArrowError::OffsetOverflowError(child_indices[slot].len())
                    })?;
                type_ids.push(type_id);
                offsets.push(child_offset);
                child_indices[slot].push((source, union.value_offset(row)));
            }
            let mut output_children = Vec::with_capacity(fields.len());
            for ((type_id, field), child_rows) in fields.iter().zip(child_indices) {
                let child = if child_rows.is_empty() {
                    new_empty_array(field.data_type())
                } else {
                    let children: Vec<_> =
                        unions.iter().map(|u| u.child(type_id).as_ref()).collect();
                    interleave_compact_impl(&children, &child_rows)?
                };
                output_children.push(child);
            }
            (Some(offsets.into()), output_children)
        }
    };
    Ok(Arc::new(UnionArray::try_new(
        fields.clone(),
        type_ids.into(),
        offsets,
        output_children,
    )?))
}

/// Gather selected children before Arrow can merge unused dictionary values.
fn interleave_lists<O: OffsetSizeTrait>(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
    field: &FieldRef,
) -> Result<ArrayRef> {
    let is_view = matches!(
        arrays[0].data_type(),
        DataType::ListView(_) | DataType::LargeListView(_)
    );
    let lists: Vec<&dyn ListLikeArray> = arrays
        .iter()
        .map(|a| {
            if is_view {
                a.as_list_view::<O>() as &dyn ListLikeArray
            } else {
                a.as_list::<O>() as &dyn ListLikeArray
            }
        })
        .collect();
    let mut offsets = Vec::with_capacity(indices.len() + 1);
    offsets.push(O::usize_as(0));
    let mut nulls = NullBufferBuilder::new(indices.len());
    let mut child_indices = Vec::new();
    for &(source, row) in indices {
        let list = lists[source];
        nulls.append(list.is_valid(row));
        if list.is_valid(row) {
            child_indices.extend(list.element_range(row).map(|i| (source, i)));
        }
        offsets.push(
            O::from_usize(child_indices.len())
                .ok_or(ArrowError::OffsetOverflowError(child_indices.len()))?,
        );
    }
    let children: Vec<_> = lists.iter().map(|a| a.values().as_ref()).collect();
    let values = interleave_compact_impl(&children, &child_indices)?;
    let output = GenericListArray::<O>::try_new(
        Arc::clone(field),
        OffsetBuffer::new(offsets.into()),
        values,
        nulls.finish(),
    )?;
    Ok(if is_view {
        Arc::new(GenericListViewArray::<O>::from(output))
    } else {
        Arc::new(output)
    })
}

fn interleave_runs<R: RunEndIndexType>(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    let n = indices.len();
    let last_end = R::Native::from_usize(n).ok_or_else(|| {
        ArrowError::ComputeError(format!(
            "interleave_run_end: output length {n} does not fit run-end type"
        ))
    })?;
    let runs: Vec<_> = arrays.iter().map(|a| a.as_run::<R>()).collect();
    let mut child_indices = Vec::new();
    let mut ends = Vec::new();
    for (i, &(source, row)) in indices.iter().enumerate() {
        let pair = (source, runs[source].run_ends().get_physical_index(row));
        if child_indices.last() != Some(&pair) {
            if i != 0 {
                ends.push(R::Native::from_usize(i).expect("validated run-end capacity"));
            }
            child_indices.push(pair);
        }
    }
    ends.push(last_end);
    let children: Vec<_> = runs.iter().map(|a| a.values().as_ref()).collect();
    let values = interleave_compact_impl(&children, &child_indices)?;
    let ends = PrimitiveArray::<R>::from_iter_values(ends);
    let output = RunArray::<R>::try_new(&ends, values.as_ref())?;
    // RunArray::try_new uses canonical fields; restore the declared names/metadata.
    Ok(make_array(retype_gather_data(
        output.to_data(),
        arrays[0].data_type(),
        false,
    )?))
}

fn interleave_preserving_ree(
    arrays: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    let declared = arrays[0].data_type();
    if !contains_run_end_encoded(declared) {
        return Ok(interleave(arrays, indices)?);
    }
    // Arrow rebuilds REE children with canonical fields, including inside
    // containers. Normalize before their constructors run, then restore exactly.
    let canonical = canonical_interleave_type(declared)?;
    if canonical == *declared {
        return Ok(interleave(arrays, indices)?);
    }
    let mut normalized = Vec::with_capacity(arrays.len());
    for array in arrays {
        normalized.push(make_array(retype_gather_data(
            array.to_data(),
            &canonical,
            false,
        )?));
    }
    let mut inputs = Vec::with_capacity(normalized.len());
    for array in &normalized {
        inputs.push(array.as_ref());
    }
    let result = interleave(&inputs, indices)?;
    Ok(make_array(retype_gather_data(
        result.to_data(),
        declared,
        false,
    )?))
}
