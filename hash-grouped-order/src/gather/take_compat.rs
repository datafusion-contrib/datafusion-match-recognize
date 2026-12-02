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

//! Backport of Arrow 60's null-index handling in `take` for `RunEndEncoded`
//! and `Union` arrays (including when nested inside `Struct` or
//! `FixedSizeList`) on Arrow 59.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, DynComparator, FixedSizeListArray,
    PrimitiveArray, RunArray, StructArray, UInt32Builder, UnionArray,
    downcast_integer_array, downcast_run_array, make_array, make_comparator,
    new_empty_array, new_null_array,
};
use datafusion::arrow::buffer::{
    BooleanBuffer, Buffer, NullBuffer, RunEndBuffer, ScalarBuffer,
};
use datafusion::arrow::compute::{
    SortOptions, filter as arrow_filter, take as arrow_take,
};
use datafusion::arrow::datatypes::{
    ArrowNativeType, ArrowPrimitiveType, DataType, FieldRef, Int8Type, Int32Type,
    RunEndIndexType, UInt32Type, UnionFields, UnionMode,
};
use datafusion::arrow::error::ArrowError;

/// Wrapper around `arrow::compute::take` that applies Arrow 60's null-index
/// semantics for `RunEndEncoded` and `Union` arrays (and `Struct` /
/// `FixedSizeList` containers holding them).
///
/// Falls back directly to `arrow::compute::take` whenever `indices` has no
/// nulls or `values` contains neither `RunEndEncoded` nor `Union`.
pub fn take_compat(
    values: &dyn Array,
    indices: &dyn Array,
) -> Result<ArrayRef, ArrowError> {
    if indices.null_count() == 0 || !contains_run_or_union(values.data_type()) {
        return arrow_take(values, indices, None);
    }

    downcast_integer_array!(
        indices => take_compat_primitive(values, indices),
        d => Err(ArrowError::InvalidArgumentError(format!(
            "Take only supported for integers, got {d:?}"
        )))
    )
}

fn contains_run_or_union(data_type: &DataType) -> bool {
    match data_type {
        DataType::RunEndEncoded(_, _) | DataType::Union(_, _) => true,
        DataType::Struct(fields) => {
            fields.iter().any(|f| contains_run_or_union(f.data_type()))
        }
        DataType::FixedSizeList(field, _) => contains_run_or_union(field.data_type()),
        _ => false,
    }
}

fn take_compat_primitive<I: ArrowPrimitiveType>(
    values: &dyn Array,
    indices: &PrimitiveArray<I>,
) -> Result<ArrayRef, ArrowError> {
    if indices.is_empty() {
        if let DataType::Union(fields, _) = values.data_type()
            && fields.is_empty()
        {
            return Ok(values.slice(0, 0));
        }
        return Ok(new_empty_array(values.data_type()));
    }
    if indices.null_count() == 0 || !contains_run_or_union(values.data_type()) {
        return arrow_take(values, indices, None);
    }

    match values.data_type() {
        DataType::RunEndEncoded(_, _) => downcast_run_array! {
            values => Ok(Arc::new(take_run(values, indices)?)),
            t => Err(ArrowError::NotYetImplemented(format!(
                "Take not supported for run type {t:?}"
            )))
        },
        DataType::Union(fields, UnionMode::Sparse) => {
            let values = values.as_any().downcast_ref::<UnionArray>().unwrap();
            let (type_ids, null_type_id) =
                take_union_type_ids(fields, values.type_ids(), indices)?;
            let children = fields
                .iter()
                .map(|(type_id, _)| {
                    take_sparse_union_child(
                        values.child(type_id).as_ref(),
                        null_type_id == Some(type_id),
                        indices,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let array = UnionArray::try_new(fields.clone(), type_ids, None, children)?;
            Ok(Arc::new(array))
        }
        DataType::Union(fields, UnionMode::Dense) => {
            let values = values.as_any().downcast_ref::<UnionArray>().unwrap();
            let (type_ids, _) = take_union_type_ids(fields, values.type_ids(), indices)?;
            let type_ids = PrimitiveArray::<Int8Type>::try_new(type_ids, None)?;
            // Preserve index nulls so child `take` writes nulls instead of
            // reading child offset 0.
            let offsets = PrimitiveArray::<Int32Type>::try_new(
                take_native(values.offsets().unwrap(), indices),
                indices.nulls().cloned(),
            )?;

            let children = fields
                .iter()
                .map(|(field_type_id, _)| {
                    let mask = BooleanArray::from_unary(&type_ids, |value_type_id| {
                        value_type_id == field_type_id
                    });
                    let child_indices = arrow_filter(&offsets, &mask)?;
                    let child_values = values.child(field_type_id);
                    take_compat_primitive(
                        child_values.as_ref(),
                        child_indices.as_primitive::<Int32Type>(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;

            let mut child_offsets = [0_i32; 128];
            let offsets = type_ids
                .values()
                .iter()
                .map(|&i| {
                    let offset = child_offsets[i as usize];
                    child_offsets[i as usize] += 1;
                    offset
                })
                .collect();

            let (_, type_ids, _) = type_ids.into_parts();
            let array =
                UnionArray::try_new(fields.clone(), type_ids, Some(offsets), children)?;
            Ok(Arc::new(array))
        }
        DataType::Struct(fields) => {
            let array = values.as_struct();
            let arrays = array
                .columns()
                .iter()
                .map(|a| take_compat_primitive(a.as_ref(), indices))
                .collect::<Result<Vec<ArrayRef>, _>>()?;
            let field_arrays: Vec<(FieldRef, ArrayRef)> =
                fields.iter().cloned().zip(arrays).collect();

            let is_valid: Buffer = indices
                .iter()
                .map(|index| {
                    if let Some(index) = index {
                        array.is_valid(index.as_usize())
                    } else {
                        false
                    }
                })
                .collect();

            if field_arrays.is_empty() {
                let nulls =
                    NullBuffer::new(BooleanBuffer::new(is_valid, 0, indices.len()));
                Ok(Arc::new(StructArray::new_empty_fields(
                    indices.len(),
                    Some(nulls),
                )))
            } else {
                Ok(Arc::new(StructArray::from((field_arrays, is_valid))))
            }
        }
        DataType::FixedSizeList(field, length) => {
            let list = values.as_fixed_size_list();
            let child = list.values();
            let nulls = take_nulls(list.nulls(), indices);
            let list_indices =
                take_value_indices_from_fixed_size_list(indices, *length as u32)?;
            let taken_child = take_compat_primitive(child.as_ref(), &list_indices)?;
            Ok(Arc::new(FixedSizeListArray::try_new_with_length(
                field.clone(),
                *length,
                taken_child,
                nulls,
                indices.len(),
            )?))
        }
        _ => arrow_take(values, indices, None),
    }
}

fn take_run<T: RunEndIndexType, I: ArrowPrimitiveType>(
    run_array: &RunArray<T>,
    logical_indices: &PrimitiveArray<I>,
) -> Result<RunArray<T>, ArrowError> {
    let DataType::RunEndEncoded(_, values_field) = run_array.data_type() else {
        unreachable!("RunArray always has DataType::RunEndEncoded");
    };
    if logical_indices.null_count() > 0 && !values_field.is_nullable() {
        return Err(ArrowError::ComputeError(
            "Cannot take null indices from a RunEndEncoded array with a non-nullable values field"
                .into(),
        ));
    }

    let physical_indices = physical_indices_for_take(run_array, logical_indices)?;

    let mut new_run_ends = Vec::with_capacity(1);
    let mut take_value_indices = Vec::with_capacity(1);
    let mut take_value_is_valid = Vec::with_capacity(1);

    let values_cmp = make_comparator(
        run_array.values().as_ref(),
        run_array.values().as_ref(),
        SortOptions::default(),
    )?;

    for ix in 1..physical_indices.len() {
        let prev_idx = physical_indices[ix - 1];
        let cur_idx = physical_indices[ix];
        if is_new_run_take(run_array.values().as_ref(), prev_idx, cur_idx, &values_cmp) {
            let index = I::Native::from_usize(prev_idx.unwrap_or_default()).unwrap();
            take_value_indices.push(index);
            take_value_is_valid
                .push(prev_idx.is_some_and(|idx| run_array.values().is_valid(idx)));
            new_run_ends.push(T::Native::from_usize(ix).ok_or_else(|| {
                ArrowError::ComputeError(format!("Run end {ix} overflows index type"))
            })?);
        }
    }
    let last = physical_indices[physical_indices.len() - 1];
    let index = I::Native::from_usize(last.unwrap_or_default()).unwrap();
    take_value_indices.push(index);
    take_value_is_valid.push(last.is_some_and(|idx| run_array.values().is_valid(idx)));
    let logical_len = physical_indices.len();
    new_run_ends.push(T::Native::from_usize(logical_len).ok_or_else(|| {
        ArrowError::ComputeError(format!("Run end {logical_len} overflows index type"))
    })?);

    // SAFETY: run-ends are strictly increasing with last value == logical length.
    let run_ends = unsafe {
        RunEndBuffer::new_unchecked(ScalarBuffer::from(new_run_ends), 0, logical_len)
    };

    let nulls = take_value_is_valid
        .iter()
        .any(|&valid| !valid)
        .then(|| NullBuffer::from(take_value_is_valid));
    let take_value_indices =
        PrimitiveArray::<I>::new(ScalarBuffer::from(take_value_indices), nulls);

    let new_values =
        take_compat_primitive(run_array.values().as_ref(), &take_value_indices)?;

    // SAFETY: `new_values` has one entry per run.
    Ok(unsafe {
        RunArray::<T>::new_unchecked(run_array.data_type().clone(), run_ends, new_values)
    })
}

fn physical_indices_for_take<T: RunEndIndexType, I: ArrowPrimitiveType>(
    run_array: &RunArray<T>,
    logical_indices: &PrimitiveArray<I>,
) -> Result<Vec<Option<usize>>, ArrowError> {
    if logical_indices.null_count() == 0 {
        return Ok(run_array
            .get_physical_indices(logical_indices.values())?
            .into_iter()
            .map(Some)
            .collect());
    }

    let valid_logical: Vec<_> = logical_indices.iter().flatten().collect();
    let valid_physical = if valid_logical.is_empty() {
        Vec::new()
    } else {
        run_array.get_physical_indices(&valid_logical)?
    };

    let mut valid_physical = valid_physical.into_iter();
    Ok(logical_indices
        .iter()
        .map(|index| index.map(|_| valid_physical.next().unwrap()))
        .collect())
}

fn is_new_run_take(
    values: &dyn Array,
    prev_idx: Option<usize>,
    cur_idx: Option<usize>,
    values_cmp: &DynComparator,
) -> bool {
    let prev_valid = prev_idx.is_some_and(|idx| values.is_valid(idx));
    let cur_valid = cur_idx.is_some_and(|idx| values.is_valid(idx));
    match (prev_valid, cur_valid) {
        (false, false) => false,
        (true, true) => {
            let prev = prev_idx.unwrap();
            let cur = cur_idx.unwrap();
            prev != cur && values_cmp(cur, prev).is_ne()
        }
        _ => true,
    }
}

fn take_union_type_ids<IndexType: ArrowPrimitiveType>(
    fields: &UnionFields,
    type_ids: &ScalarBuffer<i8>,
    indices: &PrimitiveArray<IndexType>,
) -> Result<(ScalarBuffer<i8>, Option<i8>), ArrowError> {
    if indices.null_count() == 0 {
        return Ok((take_native(type_ids, indices), None));
    }

    let null_type_id = union_null_type_id(fields)?;
    let taken_type_ids = take_native(type_ids, indices);
    let type_ids = indices
        .iter()
        .zip(&taken_type_ids)
        .map(|(index, &type_id)| {
            if index.is_some() {
                type_id
            } else {
                null_type_id
            }
        })
        .collect::<ScalarBuffer<_>>();
    Ok((type_ids, Some(null_type_id)))
}

fn union_null_type_id(fields: &UnionFields) -> Result<i8, ArrowError> {
    fields
        .iter()
        .find_map(|(type_id, field)| {
            field_can_represent_take_null(field).then_some(type_id)
        })
        .ok_or_else(|| {
            ArrowError::ComputeError(
                "Cannot take null indices from a union with no field that can represent nulls"
                    .into(),
            )
        })
}

fn field_can_represent_take_null(field: &FieldRef) -> bool {
    if !field.is_nullable() {
        return false;
    }
    match field.data_type() {
        DataType::RunEndEncoded(_, values) => field_can_represent_take_null(values),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, child)| field_can_represent_take_null(child)),
        _ => true,
    }
}

fn take_sparse_union_child<IndexType: ArrowPrimitiveType>(
    values: &dyn Array,
    represent_nulls: bool,
    indices: &PrimitiveArray<IndexType>,
) -> Result<ArrayRef, ArrowError> {
    if represent_nulls || indices.null_count() == 0 {
        return take_compat_primitive(values, indices);
    }

    if values.is_empty() {
        return Ok(make_array(
            new_null_array(values.data_type(), indices.len())
                .to_data()
                .into_builder()
                .nulls(None)
                .build()?,
        ));
    }

    take_compat_primitive(values, &indices_without_nulls(indices))
}

fn indices_without_nulls<IndexType: ArrowPrimitiveType>(
    indices: &PrimitiveArray<IndexType>,
) -> PrimitiveArray<IndexType> {
    let dummy = IndexType::Native::default();
    let normalized = indices.iter().map(|idx| idx.unwrap_or(dummy));
    PrimitiveArray::from_iter_values(normalized)
}

fn take_native<T: ArrowNativeType, I: ArrowPrimitiveType>(
    values: &[T],
    indices: &PrimitiveArray<I>,
) -> ScalarBuffer<T> {
    match indices.nulls().filter(|n| n.null_count() > 0) {
        Some(n) => indices
            .values()
            .iter()
            .enumerate()
            .map(|(idx, index)| match values.get(index.as_usize()) {
                Some(v) => *v,
                None => {
                    if n.is_valid(idx) {
                        panic!("Out-of-bounds index {index:?}");
                    } else {
                        T::default()
                    }
                }
            })
            .collect(),
        None => indices
            .values()
            .iter()
            .map(|index| values[index.as_usize()])
            .collect(),
    }
}

fn take_nulls<I: ArrowPrimitiveType>(
    values: Option<&NullBuffer>,
    indices: &PrimitiveArray<I>,
) -> Option<NullBuffer> {
    match values.filter(|n| n.null_count() > 0) {
        Some(n) => {
            let is_valid: Buffer = indices
                .iter()
                .map(|idx| idx.is_some_and(|i| n.is_valid(i.as_usize())))
                .collect();
            NullBuffer::from_unsliced_buffer(is_valid, indices.len())
        }
        None => indices.nulls().cloned(),
    }
}

fn take_value_indices_from_fixed_size_list<IndexType: ArrowPrimitiveType>(
    indices: &PrimitiveArray<IndexType>,
    length: u32,
) -> Result<PrimitiveArray<UInt32Type>, ArrowError> {
    let mut values = UInt32Builder::with_capacity(length as usize * indices.len());
    for i in 0..indices.len() {
        if indices.is_valid(i) {
            let index = indices.value(i).to_usize().ok_or_else(|| {
                ArrowError::ComputeError("Cast to usize failed".to_string())
            })?;
            let start = index
                .checked_mul(length as usize)
                .and_then(|offset| u32::try_from(offset).ok())
                .ok_or_else(|| {
                    ArrowError::ComputeError(
                        "FixedSizeList offset overflows u32".to_string(),
                    )
                })?;
            // SAFETY: Range has an exact known length.
            unsafe {
                values.append_trusted_len_iter(start..start + length);
            }
        } else {
            values.append_nulls(length as usize);
        }
    }
    Ok(values.finish())
}
