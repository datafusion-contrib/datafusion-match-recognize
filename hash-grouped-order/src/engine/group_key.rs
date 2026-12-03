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

//! Normalization of `PARTITION BY` group-key types and arrays before interning
//! into DataFusion's `GroupValues`.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, make_array};
use datafusion::arrow::compute::take;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, UnionFields};
use datafusion::arrow::downcast_dictionary_array;
use datafusion::common::{Result, internal_err};

// Group keys use decoded dictionary values, nullable union variants, and the
// REE fields that Arrow's row decoder reconstructs with RunArray::try_new.
// Output uses the original schema.
pub(super) fn normalize_group_key_type(dt: &DataType) -> Result<DataType> {
    let field = |f: &FieldRef| -> Result<FieldRef> {
        Ok(Arc::new(
            f.as_ref()
                .clone()
                .with_data_type(normalize_group_key_type(f.data_type())?)
                .with_nullable(
                    f.is_nullable()
                        || matches!(f.data_type(), DataType::Dictionary(_, _)),
                ),
        ))
    };
    Ok(match dt {
        DataType::Dictionary(_, values) => normalize_group_key_type(values)?,
        DataType::RunEndEncoded(ends, values) => DataType::RunEndEncoded(
            Arc::new(Field::new(
                Field::REE_RUN_ENDS_FIELD_DEFAULT_NAME,
                ends.data_type().clone(),
                false,
            )),
            Arc::new(Field::new(
                Field::REE_VALUES_FIELD_DEFAULT_NAME,
                normalize_group_key_type(values.data_type())?,
                true,
            )),
        ),
        DataType::Struct(fields) => {
            DataType::Struct(fields.iter().map(field).collect::<Result<_>>()?)
        }
        DataType::List(f) => DataType::List(field(f)?),
        DataType::LargeList(f) => DataType::LargeList(field(f)?),
        DataType::FixedSizeList(f, size) => DataType::FixedSizeList(field(f)?, *size),
        DataType::ListView(f) => DataType::ListView(field(f)?),
        DataType::LargeListView(f) => DataType::LargeListView(field(f)?),
        DataType::Map(entries, sorted) => {
            let DataType::Struct(fields) = entries.data_type() else {
                return internal_err!("HashGroupedOrder map entries must be a struct");
            };
            let [key, value] = fields.as_ref() else {
                return internal_err!(
                    "HashGroupedOrder map entries must contain a key and value"
                );
            };
            // Arrow requires map keys to be non-nullable.
            let key = key
                .as_ref()
                .clone()
                .with_data_type(normalize_group_key_type(key.data_type())?);
            let entries = entries.as_ref().clone().with_data_type(DataType::Struct(
                vec![Arc::new(key), field(value)?].into(),
            ));
            DataType::Map(Arc::new(entries), *sorted)
        }
        // Unions have no outer validity bitmap; widen every variant to nullable
        // so Arrow `take` encodes NULL dictionary keys in the first variant,
        // matching `arrow-row`'s `new_null_array`.
        DataType::Union(fields, mode) => DataType::Union(
            UnionFields::try_new(
                fields.iter().map(|(id, _)| id),
                fields
                    .iter()
                    .map(|(_, f)| {
                        Ok(Arc::new(
                            f.as_ref()
                                .clone()
                                .with_data_type(normalize_group_key_type(f.data_type())?)
                                .with_nullable(true),
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?,
            )?,
            *mode,
        ),
        _ => dt.clone(),
    })
}

pub(super) fn normalize_group_key_array(array: &ArrayRef) -> Result<ArrayRef> {
    let normalized = normalize_group_key_type(array.data_type())?;
    normalize_group_key_array_as(array, &normalized)
}

fn normalize_group_key_array_as(
    array: &ArrayRef,
    normalized: &DataType,
) -> Result<ArrayRef> {
    if normalized == array.data_type() {
        return Ok(Arc::clone(array));
    }
    // Normalize dictionary values before decoding so nullable keys can target
    // widened REE/Union/nested value fields without Arrow take rejecting nulls.
    let dict = array.as_ref();
    downcast_dictionary_array!(
        dict => {
            let values = normalize_group_key_array_as(dict.values(), normalized)?;
            return Ok(take(values.as_ref(), dict.keys(), None)?);
        }
        _ => {}
    );
    // Reuse the container buffers, including run ends and slice offsets.
    // Only dictionary children need decoding.
    let data = array.to_data();
    let mut children = Vec::with_capacity(data.child_data().len());
    let normalized =
        crate::gather::map_gather_child_types(normalized, |index, child| {
            let array = make_array(data.child_data()[index].clone());
            children.push(normalize_group_key_array_as(&array, child)?.to_data());
            Ok(child.clone())
        })?;
    Ok(make_array(
        data.into_builder()
            .data_type(normalized)
            .child_data(children)
            .build()?,
    ))
}
