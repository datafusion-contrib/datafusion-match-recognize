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

//! O(1) schema-valid placeholder synthesis for unread columns omitted from
//! grouped output gathers.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, GenericByteViewArray, PrimitiveArray, new_null_array,
};
use datafusion::arrow::buffer::{BooleanBuffer, Buffer, MutableBuffer, ScalarBuffer};
use datafusion::arrow::datatypes::{
    ArrowPrimitiveType, BinaryViewType, ByteViewType, DataType, Field, StringViewType,
    TimeUnit,
};

/// Return the per-row byte width needed in a shared zero `Buffer` for a
/// non-nullable placeholder array, or `None` if this non-nullable type should
/// be gathered normally instead of synthesized.
pub(crate) fn non_null_placeholder_elem_bytes(dt: &DataType) -> Option<usize> {
    match dt {
        DataType::Boolean => Some(1),
        DataType::Int8 | DataType::UInt8 => Some(1),
        DataType::Int16 | DataType::UInt16 => Some(2),
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond) => Some(4),
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
        | DataType::Timestamp(
            TimeUnit::Second
            | TimeUnit::Millisecond
            | TimeUnit::Microsecond
            | TimeUnit::Nanosecond,
            _,
        )
        | DataType::Duration(
            TimeUnit::Second
            | TimeUnit::Millisecond
            | TimeUnit::Microsecond
            | TimeUnit::Nanosecond,
        ) => Some(8),
        DataType::Decimal128(_, _) | DataType::Utf8View | DataType::BinaryView => {
            Some(16)
        }
        _ => None,
    }
}

/// Byte size required in a shared zero `Buffer` for a non-nullable placeholder
/// array of `len` rows, or `None` if unsupported or overflowing.
pub(crate) fn non_null_placeholder_bytes(dt: &DataType, len: usize) -> Option<usize> {
    if matches!(dt, DataType::Boolean) {
        return Some(len.div_ceil(8));
    }
    let elem_bytes = non_null_placeholder_elem_bytes(dt)?;
    len.checked_mul(elem_bytes)
}

/// Whether a nullable field's type safely supports O(1) flat `new_null_array`
/// synthesis. Complex/nested types (`RunEndEncoded`, `Union`, `FixedSizeList`,
/// `FixedSizeBinary`, `Struct`, `List`, `Map`, `Dictionary`) are excluded to
/// avoid Arrow `new_null_array` panics, invalid non-nullable children, or
/// unaccounted `O(k * len)` allocations.
fn flat_nullable_placeholder_supported(dt: &DataType) -> bool {
    non_null_placeholder_elem_bytes(dt).is_some()
        || matches!(
            dt,
            DataType::Null
                | DataType::Float16
                | DataType::Interval(_)
                | DataType::Decimal256(_, _)
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
        )
}

/// Whether `field` can be cheaply filled with a schema-valid placeholder array
/// without random batch gathering when a grouped consumer marks it unread.
pub(crate) fn can_omit_column(field: &Field) -> bool {
    if field.is_nullable() {
        flat_nullable_placeholder_supported(field.data_type())
    } else {
        non_null_placeholder_elem_bytes(field.data_type()).is_some()
    }
}

fn zero_byte_view<T: ByteViewType>(buf: &Buffer, len: usize) -> ArrayRef {
    // SAFETY: All-zero 16-byte views represent valid inline empty strings/slices.
    let out = unsafe {
        GenericByteViewArray::<T>::new_unchecked(
            ScalarBuffer::new(buf.clone(), 0, len),
            Arc::from([]),
            None,
        )
    };
    debug_assert!(out.to_data().validate_full().is_ok());
    Arc::new(out)
}

/// Schema-valid placeholder array returned for an omitted unread column.
pub(crate) struct PlaceholderArray {
    /// Synthesized array matching the column's schema field.
    pub(crate) array: ArrayRef,
    /// Whether `array` reuses the caller's already-reserved shared `zero_buf`.
    pub(crate) reused_shared_buffer: bool,
}

/// Build a schema-valid placeholder array of length `len`, sharing a pre-zeroed
/// `Buffer` for non-nullable types when available. Tiny tails allocate their own
/// zero buffer so they neither pin the full shared buffer nor gather unread data.
/// Returns `None` if a supplied buffer is too small or the type is unsupported.
pub(crate) fn placeholder_array(
    zero_buf: Option<&Buffer>,
    field: &Field,
    len: usize,
) -> Option<PlaceholderArray> {
    if field.is_nullable() {
        return flat_nullable_placeholder_supported(field.data_type()).then(|| {
            PlaceholderArray {
                array: new_null_array(field.data_type(), len),
                reused_shared_buffer: false,
            }
        });
    }
    let dt = field.data_type();
    let bytes = non_null_placeholder_bytes(dt, len)?;
    let local_buf: Buffer;
    let (buf, reused_shared_buffer) = match zero_buf {
        Some(buf) => (buf, true),
        None => {
            // Arrow's allocation keeps primitive/view buffers correctly aligned.
            local_buf = MutableBuffer::from_len_zeroed(bytes).into();
            (&local_buf, false)
        }
    };
    if buf.len() < bytes {
        return None;
    }
    if let DataType::Boolean = dt {
        let arr: ArrayRef = Arc::new(BooleanArray::new(
            BooleanBuffer::new(buf.clone(), 0, len),
            None,
        ));
        debug_assert!(arr.to_data().validate_full().is_ok());
        return Some(PlaceholderArray {
            array: arr,
            reused_shared_buffer,
        });
    }
    fn prim<T: ArrowPrimitiveType>(buf: &Buffer, len: usize, dt: &DataType) -> ArrayRef {
        let arr = PrimitiveArray::<T>::new(ScalarBuffer::new(buf.clone(), 0, len), None)
            .with_data_type(dt.clone());
        debug_assert!(arr.to_data().validate_full().is_ok());
        Arc::new(arr)
    }
    macro_rules! primitive {
        ($t:ty) => {
            prim::<$t>(buf, len, dt)
        };
    }
    let arr: ArrayRef = datafusion::arrow::array::downcast_primitive! {
        dt => (primitive),
        DataType::Utf8View => zero_byte_view::<StringViewType>(buf, len),
        DataType::BinaryView => zero_byte_view::<BinaryViewType>(buf, len),
        _ => return None,
    };
    debug_assert_eq!(arr.data_type(), dt);
    Some(PlaceholderArray {
        array: arr,
        reused_shared_buffer,
    })
}
