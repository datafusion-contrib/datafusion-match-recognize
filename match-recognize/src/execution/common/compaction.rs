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

//! Flat Arrow compaction for detaching retained streaming keys and pinned rows
//! from upstream batches via Arrow `take` / `interleave` and byte-view `gc()`.

use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, GenericByteBuilder, GenericByteViewArray,
    GenericByteViewBuilder, UInt64Array, new_empty_array, new_null_array,
};
use datafusion::arrow::compute::{interleave, take};
use datafusion::arrow::datatypes::{
    ArrowNativeType, BinaryType, ByteArrayType, ByteViewType, DataType, LargeBinaryType,
    LargeUtf8Type, Utf8Type,
};
use datafusion::common::{DataFusionError, Result, internal_err};

/// Conservative per-column allowance added to pre-compaction admission to cover
/// Arrow array objects, buffer handles, and builder overhead during fill.
const PER_COLUMN_OVERHEAD_BYTES: usize = 640;

fn overflow() -> DataFusionError {
    DataFusionError::ResourcesExhausted("MATCH_RECOGNIZE compacted size overflow".into())
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(overflow)
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}

/// Returns `true` when `dt` is a flat (non-nested) Arrow layout supported by
/// flat compaction.
pub(crate) fn supports_flat_compaction(dt: &DataType) -> bool {
    dt.is_primitive()
        || matches!(
            dt,
            DataType::Null
                | DataType::Boolean
                | DataType::FixedSizeBinary(_)
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::Utf8View
                | DataType::BinaryView
        )
}

fn validate_flat_type(dt: &DataType) -> Result<()> {
    if !supports_flat_compaction(dt)
        || matches!(dt, DataType::FixedSizeBinary(w) if *w < 0)
    {
        return internal_err!("unsupported flat compaction type: {dt}");
    }
    Ok(())
}

fn byte_value_len(arr: &dyn Array, dt: &DataType, row: usize) -> usize {
    match dt {
        DataType::Utf8 => arr.as_string::<i32>().value(row).len(),
        DataType::LargeUtf8 => arr.as_string::<i64>().value(row).len(),
        DataType::Binary => arr.as_binary::<i32>().value(row).len(),
        DataType::LargeBinary => arr.as_binary::<i64>().value(row).len(),
        _ => unreachable!(),
    }
}

fn view_raw(arr: &dyn Array, dt: &DataType, row: usize) -> u128 {
    if matches!(dt, DataType::Utf8View) {
        arr.as_string_view().views()[row]
    } else {
        arr.as_binary_view().views()[row]
    }
}

/// Estimate memory required to compact `indices` (`(source_idx, row_idx)`) from
/// `sources` into one detached flat column, including per-column array/buffer
/// overhead so callers can pre-admit on a `MemoryReservation` before allocating.
pub(crate) fn estimate_column_bytes(
    sources: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<usize> {
    let Some(first) = sources.first() else {
        return internal_err!("compaction requires at least one source array");
    };
    let dt = first.data_type();
    validate_flat_type(dt)?;
    let mut has_nulls = false;
    let mut payload = 0usize;
    let is_bytes = matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
    );
    let is_views = matches!(dt, DataType::Utf8View | DataType::BinaryView);
    for &(src, row) in indices {
        let arr = sources.get(src).ok_or_else(|| {
            DataFusionError::Internal("compaction source out of bounds".into())
        })?;
        if row >= arr.len() {
            return internal_err!("compaction row out of bounds");
        }
        if *dt == DataType::Null {
            continue;
        }
        if arr.is_null(row) {
            has_nulls = true;
            continue;
        }
        if is_bytes {
            payload = add(payload, byte_value_len(*arr, dt, row))?;
        } else if is_views {
            let len = (view_raw(*arr, dt, row) as u32) as usize;
            if len > 12 {
                payload = add(payload, len)?;
            }
        }
    }
    let rows = indices.len();
    let null_bytes = usize::from(has_nulls) * rows.div_ceil(8);
    let data_bytes = if let Some(w) = match dt {
        DataType::FixedSizeBinary(w) => usize::try_from(*w).ok(),
        _ => dt.primitive_width(),
    } {
        mul(rows, w)?
    } else if is_bytes {
        let ow = if matches!(dt, DataType::Utf8 | DataType::Binary) {
            if i32::try_from(payload).is_err() {
                return Err(overflow());
            }
            4
        } else {
            8
        };
        add(mul(add(rows, 1)?, ow)?, payload)?
    } else if is_views {
        add(mul(rows, 16)?, payload)?
    } else if *dt == DataType::Boolean {
        rows.div_ceil(8)
    } else {
        0
    };
    add(add(null_bytes, data_bytes)?, PER_COLUMN_OVERHEAD_BYTES)
}

/// Estimate memory required to compact one row across all flat `columns`.
pub(crate) fn estimate_single_row_bytes(
    columns: &[ArrayRef],
    row: usize,
) -> Result<usize> {
    let idx = [(0, row)];
    columns.iter().try_fold(0usize, |acc, col| {
        add(acc, estimate_column_bytes(&[col.as_ref()], &idx)?)
    })
}

fn compact_byte_view<T: ByteViewType + ?Sized>(
    arr: &GenericByteViewArray<T>,
) -> Result<ArrayRef> {
    if arr.null_count() == arr.len() {
        return Ok(new_null_array(&T::DATA_TYPE, arr.len()));
    }
    // Arrow's `ByteViewArray::gc()` copies every view whose length > 12 without
    // consulting the null bitmap. Rebuild valid rows only when a null slot
    // carries a non-zero raw view so garbage backing buffers are not copied.
    if let Some(nulls) = arr.nulls()
        && arr
            .views()
            .iter()
            .enumerate()
            .any(|(i, &v)| nulls.is_null(i) && v != 0)
    {
        let mut builder = GenericByteViewBuilder::<T>::with_capacity(arr.len());
        for i in 0..arr.len() {
            if nulls.is_valid(i) {
                builder.try_append_value(arr.value(i))?;
            } else {
                builder.append_null();
            }
        }
        return Ok(Arc::new(builder.finish().gc()));
    }
    Ok(Arc::new(arr.gc()))
}

fn compact_bytes_skip_nulls<T: ByteArrayType>(
    sources: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    let arrays: Vec<_> = sources.iter().map(|a| a.as_bytes::<T>()).collect();
    let total = indices.iter().try_fold(0usize, |acc, &(src, row)| {
        if arrays[src].is_valid(row) {
            let bytes: &[u8] = arrays[src].value(row).as_ref();
            add(acc, bytes.len())
        } else {
            Ok(acc)
        }
    })?;
    if T::Offset::from_usize(total).is_none() {
        return Err(overflow());
    }
    let mut builder = GenericByteBuilder::<T>::with_capacity(indices.len(), total);
    for &(src, row) in indices {
        if arrays[src].is_valid(row) {
            builder.append_value(arrays[src].value(row));
        } else {
            builder.append_null();
        }
    }
    Ok(Arc::new(builder.finish()))
}

/// Compact `indices` (`(source_idx, row_idx)`) from flat `sources` into one
/// freshly owned Arrow array detached from source buffers.
pub(crate) fn compact_column(
    sources: &[&dyn Array],
    indices: &[(usize, usize)],
) -> Result<ArrayRef> {
    let Some(first) = sources.first() else {
        return internal_err!("compaction requires at least one source array");
    };
    let dt = first.data_type();
    validate_flat_type(dt)?;
    if indices.is_empty() {
        return Ok(new_empty_array(dt));
    }
    let mut all_null = true;
    for &(src, row) in indices {
        let arr = sources.get(src).ok_or_else(|| {
            DataFusionError::Internal("compaction source out of bounds".into())
        })?;
        if row >= arr.len() {
            return internal_err!("compaction row out of bounds");
        }
        all_null &= arr.is_null(row);
    }
    if all_null {
        return Ok(new_null_array(dt, indices.len()));
    }

    let gathered = if sources.len() == 1 {
        let row_idx =
            UInt64Array::from_iter_values(indices.iter().map(|&(_, row)| row as u64));
        take(sources[0], &row_idx, None)?
    } else if matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
    ) && indices
        .iter()
        .any(|&(s, r)| sources[s].is_null(r) && byte_value_len(sources[s], dt, r) > 0)
    {
        return match dt {
            DataType::Utf8 => compact_bytes_skip_nulls::<Utf8Type>(sources, indices),
            DataType::LargeUtf8 => {
                compact_bytes_skip_nulls::<LargeUtf8Type>(sources, indices)
            }
            DataType::Binary => compact_bytes_skip_nulls::<BinaryType>(sources, indices),
            DataType::LargeBinary => {
                compact_bytes_skip_nulls::<LargeBinaryType>(sources, indices)
            }
            _ => unreachable!(),
        };
    } else {
        interleave(sources, indices)?
    };

    match dt {
        DataType::Utf8View => compact_byte_view(gathered.as_string_view()),
        DataType::BinaryView => compact_byte_view(gathered.as_binary_view()),
        _ => Ok(gathered),
    }
}

/// Compact one row across all flat `columns` into freshly owned 1-row arrays.
pub(crate) fn compact_single_row_columns(
    columns: &[ArrayRef],
    row: usize,
) -> Result<Vec<ArrayRef>> {
    let idx = [(0, row)];
    columns
        .iter()
        .map(|col| compact_column(&[col.as_ref()], &idx))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        BinaryArray, BinaryViewArray, BooleanArray, Decimal128Array, DictionaryArray,
        FixedSizeBinaryArray, FixedSizeListArray, Int32Array, Int64Array,
        LargeBinaryArray, LargeStringArray, ListArray, ListViewArray, MapArray,
        NullArray, RunArray, StringArray, StringViewArray, StructArray, make_view,
    };
    use datafusion::arrow::buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
    use datafusion::arrow::datatypes::{Field, Fields, Int32Type};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    fn one(arr: &ArrayRef, row: usize) -> Result<(usize, ArrayRef)> {
        let srcs = [arr.as_ref()];
        let idx = [(0, row)];
        let est = estimate_column_bytes(&srcs, &idx)?;
        let out = compact_column(&srcs, &idx)?;
        out.to_data().validate_full()?;
        Ok((est, out))
    }

    #[test]
    fn flat_types_nulls_slices_and_excluded_layouts() -> Result<()> {
        let (huge, sm, tiny) = (
            "X".repeat(1 << 20),
            "compact-payload-29-bytes!!!!!",
            "short",
        );
        let (sb, hb, tb) = (sm.as_bytes(), huge.as_bytes(), tiny.as_bytes());
        let sv_a: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some(tiny),
            Some(sm),
            Some(huge.as_str()),
            None,
        ]));
        let u8_a: ArrayRef =
            Arc::new(StringArray::from(vec![Some(sm), Some(&huge), None]));
        let dec_a: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(123_456), None, Some(-789)])
                .with_precision_and_scale(18, 2)?,
        );
        let fsb_a: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(
            [&b"abcd"[..], &b"efgh"[..], &b"ijkl"[..]].into_iter(),
        )?);
        let sup: [(&str, ArrayRef); 12] = [
            ("null", Arc::new(NullArray::new(3))),
            ("bool", Arc::new(BooleanArray::from(vec![Some(true), None]))),
            (
                "i64",
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])),
            ),
            ("dec128", dec_a),
            ("fsb", fsb_a.clone()),
            ("utf8", u8_a.clone()),
            (
                "lutf8",
                Arc::new(LargeStringArray::from(vec![Some(sm), Some(&huge)])),
            ),
            ("bin", Arc::new(BinaryArray::from_vec(vec![sb, hb]))),
            ("lbin", Arc::new(LargeBinaryArray::from_vec(vec![sb, hb]))),
            ("sv", sv_a.clone()),
            (
                "bv",
                Arc::new(BinaryViewArray::from_iter_values([tb, sb, hb])),
            ),
            ("fsb_sliced", fsb_a.slice(1, 2)),
        ];
        let mut flat_ok = Vec::new();
        for (name, arr) in &sup {
            assert!(supports_flat_compaction(arr.data_type()), "{name}");
            let (est, out) = one(arr, 0)?;
            assert!(
                est >= out.get_array_memory_size()
                    && est < 4096
                    && out.as_ref() == arr.slice(0, 1).as_ref(),
                "{name}"
            );
            flat_ok.push(*name);
        }

        let src_ptr = sv_a.as_string_view().data_buffers()[0].as_ptr();
        let sv_idx = [(0, 0), (0, 1), (0, 3)];
        let est_sv = estimate_column_bytes(&[sv_a.as_ref()], &sv_idx)?;
        let sv_out = compact_column(&[sv_a.as_ref()], &sv_idx)?;
        sv_out.to_data().validate_full()?;
        let t = sv_out.as_string_view();

        let p4 = "V".repeat(4 << 20);
        let vsv = StringViewArray::from(vec![p4.as_str()]);
        let n1 = Some(NullBuffer::new_null(1));
        let nsv: ArrayRef = Arc::new(StringViewArray::try_new(
            vsv.views().clone(),
            vsv.data_buffers().to_vec(),
            n1.clone(),
        )?);
        let (est_nsv, o_nsv) = one(&nsv, 0)?;
        let nu: ArrayRef = Arc::new(StringArray::try_new(
            OffsetBuffer::new(vec![0i32, p4.len() as i32].into()),
            Buffer::from(p4.as_bytes()),
            n1,
        )?);
        let (est_nu, o_nu) = one(&nu, 0)?;

        let f = Arc::new(Field::new("item", DataType::Int32, true));
        let i32a: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        let off = OffsetBuffer::new(vec![0i32, 2].into());
        let ent = StructArray::try_new(
            Fields::from(vec![
                Field::new("k", DataType::Int32, false),
                Field::new("v", DataType::Int32, true),
            ]),
            vec![i32a.clone(), i32a.clone()],
            None,
        )?;
        let ef = Arc::new(Field::new("e", ent.data_type().clone(), false));
        let dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![Some(0), None]),
            u8_a.clone(),
        )?;
        let ree = RunArray::<Int32Type>::try_new(
            &Int32Array::from(vec![2]),
            u8_a.slice(0, 1).as_ref(),
        )?;
        let ex: [(&str, ArrayRef); 7] = [
            (
                "List",
                Arc::new(ListArray::try_new(
                    f.clone(),
                    off.clone(),
                    i32a.clone(),
                    None,
                )?),
            ),
            (
                "FixedSizeList",
                Arc::new(FixedSizeListArray::try_new(
                    f.clone(),
                    2,
                    i32a.clone(),
                    None,
                )?),
            ),
            (
                "Struct",
                Arc::new(StructArray::try_new(
                    vec![f.clone()].into(),
                    vec![i32a.clone()],
                    None,
                )?),
            ),
            (
                "Map",
                Arc::new(MapArray::try_new(ef, off, ent, None, false)?),
            ),
            (
                "ListView",
                Arc::new(ListViewArray::try_new(
                    f,
                    vec![0].into(),
                    vec![2].into(),
                    i32a,
                    None,
                )?),
            ),
            ("Dictionary", Arc::new(dict)),
            ("RunEndEncoded", Arc::new(ree)),
        ];
        let mut ex_ok = Vec::new();
        for (name, arr) in &ex {
            assert!(
                !supports_flat_compaction(arr.data_type())
                    && estimate_column_bytes(&[arr.as_ref()], &[(0, 0)]).is_err()
                    && compact_column(&[arr.as_ref()], &[(0, 0)]).is_err(),
                "{name}"
            );
            ex_ok.push(*name);
        }

        let shared_blk = Buffer::from(b"non-inline-source-buffer-000".as_slice());
        let many_buf_sv: ArrayRef = Arc::new(StringViewArray::try_new(
            ScalarBuffer::from(vec![
                make_view(b"inline_ok", 0, 0),
                make_view(b"non-inline-source-buffer-000", 16_383, 0),
            ]),
            vec![shared_blk; 16_384],
            None,
        )?);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        let res = MemoryConsumer::new("t").register(&pool);
        let (mb_est, mb_out) = one(&many_buf_sv, 0)?;
        res.try_grow(mb_est)?;
        res.try_resize(mb_out.get_array_memory_size())?;
        let mb_sv = mb_out.as_string_view();
        let mb_inline_ok = mb_sv.value(0) == "inline_ok"
            && mb_sv.data_buffers().is_empty()
            && mb_est < 1024;
        drop((mb_out, res));
        assert_eq!(pool.reserved(), 0);
        let (mb_non_est, mb_non_out) = one(&many_buf_sv, 1)?;
        let mb_non_sv = mb_non_out.as_string_view();
        let mb_non_ok = mb_non_sv.value(0) == "non-inline-source-buffer-000"
            && mb_non_sv.data_buffers().len() == 1
            && mb_non_est < 1024;

        let (nv, nv0) = (o_nsv.as_string_view(), o_nu.as_string::<i32>());
        let tr = [
            format!("flat_supported({}) => {}", flat_ok.len(), flat_ok.join(",")),
            format!(
                "utf8_1mib => estimated>=1mib={}",
                one(&u8_a, 1)?.0 >= (1 << 20)
            ),
            format!(
                "sv_detach => detached={} compact={} rows=({},{},null={},view0={})",
                t.data_buffers()[0].as_ptr() != src_ptr,
                est_sv >= sv_out.get_array_memory_size() && est_sv < 4096,
                t.value(0),
                t.value(1),
                t.is_null(2),
                t.views()[2] == 0
            ),
            format!(
                "null_utf8view_4mib => null={} bufs={} view0={} estimated<1024={}",
                o_nsv.is_null(0),
                nv.data_buffers().len(),
                nv.views()[0] == 0,
                est_nsv < 1024
            ),
            format!(
                "null_utf8_4mib => null={} bytes={} estimated<1024={}",
                o_nu.is_null(0),
                nv0.value_data().len(),
                est_nu < 1024
            ),
            format!(
                "sv_16k_src_bufs => inline_zero_scratch={mb_inline_ok} non_inline_1buf={mb_non_ok}"
            ),
            format!("excluded_rejected({}) => {}", ex_ok.len(), ex_ok.join(",")),
        ];
        assert_eq!(
            tr.join("\n"),
            "\
flat_supported(12) => null,bool,i64,dec128,fsb,utf8,lutf8,bin,lbin,sv,bv,fsb_sliced
utf8_1mib => estimated>=1mib=true
sv_detach => detached=true compact=true rows=(short,compact-payload-29-bytes!!!!!,null=true,view0=true)
null_utf8view_4mib => null=true bufs=0 view0=true estimated<1024=true
null_utf8_4mib => null=true bytes=0 estimated<1024=true
sv_16k_src_bufs => inline_zero_scratch=true non_inline_1buf=true
excluded_rejected(7) => List,FixedSizeList,Struct,Map,ListView,Dictionary,RunEndEncoded"
        );
        Ok(())
    }

    #[test]
    fn multi_source_interleave_detaches_and_skips_dirty_nulls() -> Result<()> {
        let p4 = "D".repeat(4 << 20);
        let vsv = StringViewArray::from(vec![p4.as_str()]);
        let n1 = Some(NullBuffer::new_null(1));
        let dirty_sv: ArrayRef = Arc::new(StringViewArray::try_new(
            vsv.views().clone(),
            vsv.data_buffers().to_vec(),
            n1.clone(),
        )?);
        let valid_sv: ArrayRef = Arc::new(StringViewArray::from(vec![
            "non-inline-value-from-src0!",
            p4.as_str(),
        ]));
        let src_ptr = valid_sv.as_string_view().data_buffers()[0].as_ptr();
        let sv_srcs = [valid_sv.as_ref(), dirty_sv.as_ref()];
        let idx = [(0, 0), (1, 0)];
        let sv_est = estimate_column_bytes(&sv_srcs, &idx)?;
        let sv_out = compact_column(&sv_srcs, &idx)?;
        sv_out.to_data().validate_full()?;
        let sv = sv_out.as_string_view();
        assert!(sv_est < 2048 && sv_out.get_array_memory_size() < 4096);
        assert_ne!(sv.data_buffers()[0].as_ptr(), src_ptr);
        assert_eq!(sv.value(0), "non-inline-value-from-src0!");
        assert!(sv.is_null(1) && sv.views()[1] == 0);

        let dirty_u8: ArrayRef = Arc::new(StringArray::try_new(
            OffsetBuffer::new(vec![0i32, p4.len() as i32].into()),
            Buffer::from(p4.as_bytes()),
            n1,
        )?);
        let valid_u8: ArrayRef = Arc::new(StringArray::from(vec!["ok", p4.as_str()]));
        let u8_srcs = [valid_u8.as_ref(), dirty_u8.as_ref()];
        let u8_est = estimate_column_bytes(&u8_srcs, &idx)?;
        let u8_out = compact_column(&u8_srcs, &idx)?;
        u8_out.to_data().validate_full()?;
        let u8 = u8_out.as_string::<i32>();
        assert!(u8_est < 2048 && u8_out.get_array_memory_size() < 4096);
        assert_eq!(u8.value(0), "ok");
        assert!(u8.is_null(1) && u8.value_data().len() == 2);

        // Empty selection & out-of-bounds guards.
        assert_eq!(compact_column(&u8_srcs, &[])?.len(), 0);
        assert!(estimate_column_bytes(&u8_srcs, &[(0, 99)]).is_err());
        assert!(compact_column(&u8_srcs, &[(0, 99)]).is_err());
        assert!(compact_column(&u8_srcs, &[(9, 0)]).is_err());
        Ok(())
    }
}
