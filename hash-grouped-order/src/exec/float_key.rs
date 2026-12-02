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

//! Explicit grouping keys used by the standalone constructor and its spill sort.

use std::fmt::{self, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, ArrowNativeTypeOp, AsArray, make_array};
use datafusion::arrow::datatypes::{
    ArrowPrimitiveType, DataType, FieldRef, Float16Type, Float32Type, Float64Type, Schema,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::PhysicalExpr;

/// Whether `data_type` is a float or contains a float at any depth of its
/// nested children (matches DataFusion 56's `float_semantics::has_float_leaf`).
pub(crate) fn has_float_leaf(data_type: &DataType) -> bool {
    match data_type {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _)
        | DataType::RunEndEncoded(_, f) => has_float_leaf(f.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| has_float_leaf(f.data_type())),
        DataType::Union(fields, _) => {
            fields.iter().any(|(_, f)| has_float_leaf(f.data_type()))
        }
        DataType::Dictionary(_, values) => has_float_leaf(values),
        _ => false,
    }
}

#[derive(Debug, Eq)]
struct CanonicalFloatKey(Arc<dyn PhysicalExpr>);

impl PartialEq for CanonicalFloatKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq(&other.0)
    }
}
impl Hash for CanonicalFloatKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state)
    }
}
impl Display for CanonicalFloatKey {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "canonical_float_group({})", self.0)
    }
}

pub(super) fn for_standalone(
    key: Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Arc<dyn PhysicalExpr>> {
    Ok(
        if has_float_leaf(&key.data_type(schema)?) && !key.is::<CanonicalFloatKey>() {
            Arc::new(CanonicalFloatKey(key))
        } else {
            key
        },
    )
}

impl PhysicalExpr for CanonicalFloatKey {
    fn return_field(&self, schema: &Schema) -> Result<FieldRef> {
        self.0.return_field(schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        Ok(match self.0.evaluate(batch)? {
            ColumnarValue::Array(values) => ColumnarValue::Array(canonicalize(&values)),
            ColumnarValue::Scalar(value) => ColumnarValue::Scalar(
                ScalarValue::try_from_array(&canonicalize(&value.to_array()?), 0)?,
            ),
        })
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.0]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [arg]: [_; 1] = children.try_into().map_err(|_| {
            datafusion::common::internal_datafusion_err!(
                "canonical_float_group requires one child"
            )
        })?;
        Ok(Arc::new(Self(arg)))
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "canonical_float_group(")?;
        self.0.fmt_sql(f)?;
        write!(f, ")")
    }
}

fn canonicalize(array: &ArrayRef) -> ArrayRef {
    type Half = <Float16Type as ArrowPrimitiveType>::Native;
    match array.data_type() {
        DataType::Float16 => primitive::<Float16Type>(array, |v| {
            if v.is_nan() {
                Half::NAN
            } else if v.to_bits() == 1 << 15 {
                Half::ZERO
            } else {
                v
            }
        }),
        DataType::Float32 => primitive::<Float32Type>(array, |v| {
            if v.is_nan() {
                f32::NAN
            } else if v.to_bits() == 1 << 31 {
                0.0
            } else {
                v
            }
        }),
        DataType::Float64 => primitive::<Float64Type>(array, |v| {
            if v.is_nan() {
                f64::NAN
            } else if v.to_bits() == 1 << 63 {
                0.0
            } else {
                v
            }
        }),
        dt if has_float_leaf(dt) => {
            let data = array.to_data();
            let children: Vec<_> = data
                .child_data()
                .iter()
                .map(|c| canonicalize(&make_array(c.clone())).to_data())
                .collect();
            if children
                .iter()
                .zip(data.child_data())
                .all(|(a, b)| a.ptr_eq(b))
            {
                return Arc::clone(array);
            }
            make_array(
                data.into_builder()
                    .child_data(children)
                    .build()
                    .expect("canonical float values preserve the Arrow layout"),
            )
        }
        _ => Arc::clone(array),
    }
}

fn primitive<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    normalize: impl Fn(T::Native) -> T::Native + Copy,
) -> ArrayRef
where
    T::Native: ArrowNativeTypeOp,
{
    let values = array.as_primitive::<T>();
    if values.values().iter().any(|&v| v.is_ne(normalize(v))) {
        Arc::new(values.unary::<_, T>(normalize))
    } else {
        Arc::clone(array)
    }
}
