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

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::config::CooperativeBudget;
use datafusion::arrow::array::{
    AsArray, ByteView, DictionaryArray, FixedSizeListArray, GenericListArray, ListArray,
    MapArray, PrimitiveArray, RunArray, StringArray, StringViewArray, StructArray,
    UInt32Array, make_array, new_null_array,
};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer};
use datafusion::arrow::compute::interleave;
use datafusion::arrow::datatypes::{
    ArrowPrimitiveType, Field, Int8Type, Int16Type, Schema, TimeUnit,
};
use datafusion::arrow::error::ArrowError;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

fn view_dictionary(start: usize, count: usize, keys: Vec<Option<i8>>) -> ArrayRef {
    use datafusion::arrow::array::{DictionaryArray, Int8Array};
    use datafusion::arrow::datatypes::Int8Type;
    let values = StringViewArray::from_iter_values(
        (start..start + count).map(|i| format!("value-{i}")),
    );
    Arc::new(
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(keys), Arc::new(values))
            .unwrap(),
    )
}

#[test]
fn narrow_view_dictionary_gathers_only_selected_values() -> Result<()> {
    use datafusion::arrow::datatypes::Int8Type;
    for nested in [false, true] {
        let wrap = |array: ArrayRef| -> ArrayRef {
            if nested {
                Arc::new(StructArray::new(
                    vec![Field::new("d", array.data_type().clone(), true)].into(),
                    vec![array],
                    None,
                ))
            } else {
                array
            }
        };
        let a = wrap(view_dictionary(0, 120, vec![Some(119), None]));
        let b = wrap(view_dictionary(120, 120, vec![Some(119), None]));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let memory = MemoryConsumer::new("selected dictionaries").register(&pool);
        let output = interleave_compact_with_memory(
            &[a.as_ref(), b.as_ref()],
            &[(1, 0), (0, 0), (1, 1), (1, 0)],
            Some(&memory),
        )?;
        assert_eq!(output.data_type(), a.data_type());
        let dict = if nested {
            output.as_struct().column(0).as_ref()
        } else {
            output.as_ref()
        }
        .as_dictionary::<Int8Type>();
        assert_eq!(dict.values().len(), 2);
        let values = dict.values().as_string_view();
        let decoded: Vec<_> = (0..dict.len())
            .map(|i| dict.key(i).map(|key| values.value(key)))
            .collect();
        assert_eq!(
            decoded,
            [
                Some("value-239"),
                Some("value-119"),
                None,
                Some("value-239")
            ]
        );
        assert_eq!(pool.reserved(), 0, "temporary admission is refunded");
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
        let tiny = MemoryConsumer::new("denied dictionary gather").register(&tiny_pool);
        assert!(matches!(
            interleave_compact_with_memory(
                &[a.as_ref(), b.as_ref()],
                &[(0, 0), (1, 0)],
                Some(&tiny)
            ),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(tiny_pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn containers_compact_selected_view_dictionary_values() -> Result<()> {
    use datafusion::arrow::array::{Int32Array, UnionArray};
    use datafusion::arrow::datatypes::UnionFields;

    let wrap = |start| -> Result<Vec<ArrayRef>> {
        let d = view_dictionary(start, 120, vec![Some(119)]);
        let f = Arc::new(Field::new("payload", d.data_type().clone(), false));
        let fixed = FixedSizeListArray::new(f.clone(), 1, d.clone(), None);
        let key = Arc::new(Field::new("key", DataType::Utf8, false));
        let keys: ArrayRef = Arc::new(StringArray::from(vec!["k"]));
        let entries = StructArray::from(vec![(key, keys), (f.clone(), d.clone())]);
        let e = Arc::new(Field::new("entries", entries.data_type().clone(), false));
        let offsets = OffsetBuffer::from_lengths([1]);
        let ends = PrimitiveArray::<Int16Type>::from(vec![1]);
        let run = RunArray::<Int16Type>::try_new(&ends, d.as_ref())?;
        let end = Field::new("stops", DataType::Int16, false)
            .with_metadata(HashMap::from([("custom".into(), "yes".into())]));
        let union_fields = UnionFields::try_new(
            [2, 5],
            [
                Arc::new(Field::new("unused", DataType::Int32, false)),
                f.clone(),
            ],
        )?;
        let unused: ArrayRef = Arc::new(Int32Array::from(vec![7]));
        let dense_union = UnionArray::try_new(
            union_fields.clone(),
            vec![5_i8].into(),
            Some(vec![0_i32].into()),
            vec![unused.clone(), d.clone()],
        )?;
        let sparse_union =
            UnionArray::try_new(union_fields, vec![5_i8].into(), None, vec![unused, d])?;
        let dt = DataType::RunEndEncoded(Arc::new(end), f);
        Ok(vec![
            Arc::new(DictionaryArray::<Int8Type>::try_new(
                PrimitiveArray::<Int8Type>::from(vec![0]),
                Arc::new(ListArray::from(fixed.clone())),
            )?),
            Arc::new(ListArray::from(fixed.clone())),
            Arc::new(GenericListArray::<i64>::from(fixed.clone())),
            Arc::new(fixed),
            Arc::new(MapArray::new(e, offsets, entries, None, false)),
            make_array(retype_gather_data(run.to_data(), &dt, false)?),
            Arc::new(dense_union),
            Arc::new(sparse_union),
        ])
    };
    for (a, b) in wrap(0)?.iter().zip(wrap(120)?) {
        let inputs = [a.as_ref(), b.as_ref()];
        let output = interleave_compact(&inputs, &[(0, 0), (1, 0)])?;
        assert_eq!(output.len(), 2);
        assert_eq!(output.data_type(), a.data_type());
        output.to_data().validate_full()?;
        let mut data = output.to_data();
        while !matches!(data.data_type(), DataType::Dictionary(_, values) if **values == DataType::Utf8View)
        {
            data = data.child_data().last().unwrap().clone();
        }
        let dict = DictionaryArray::<Int8Type>::from(data);
        assert_eq!(dict.keys().values().as_ref(), &[0, 1]);
        let expected = StringViewArray::from(vec!["value-119", "value-239"]);
        assert_eq!(dict.values().as_string_view(), &expected);
    }
    Ok(())
}

#[test]
fn union_interleave_compacts_dense_and_sparse_slices_and_checks_type_mismatch()
-> Result<()> {
    use datafusion::arrow::array::{Int32Array, UnionArray};
    use datafusion::arrow::datatypes::{Int32Type, UnionFields};

    // Type mismatch on Utf8View must not be bypassed even when indices are empty.
    let view = StringViewArray::from(vec!["hello"]);
    let ints = Int32Array::from(vec![1]);
    assert!(matches!(
        interleave_compact(&[&view as &dyn Array, &ints as &dyn Array], &[]),
        Err(DataFusionError::ArrowError(err, _))
            if matches!(*err, ArrowError::InvalidArgumentError(_))
    ));

    let dict_dt =
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8View));

    // Dense union: sliced, custom type IDs, unreferenced variant 9, >127 total dict entries.
    let dense_fields = UnionFields::try_new(
        [2, 5, 9],
        [
            Field::new("num", DataType::Int32, false),
            Field::new("dict", dict_dt.clone(), true),
            Field::new("unused_dict", dict_dt.clone(), true),
        ],
    )?;
    let make_dense = |start, num| -> Result<ArrayRef> {
        let union = UnionArray::try_new(
            dense_fields.clone(),
            vec![2_i8, 5, 2].into(),
            Some(vec![0_i32, 0, 1].into()),
            vec![
                Arc::new(Int32Array::from(vec![-1, num])),
                view_dictionary(start, 120, vec![Some(119)]),
                view_dictionary(start, 120, vec![Some(0)]),
            ],
        )?;
        Ok(Arc::new(union.slice(1, 2)))
    };
    let d0 = make_dense(0, 10)?;
    let d1 = make_dense(120, 20)?;
    let dense_out = interleave_compact(
        &[d0.as_ref(), d1.as_ref()],
        &[(0, 0), (1, 1), (1, 0), (0, 1)],
    )?;
    dense_out.to_data().validate_full()?;
    let dense_u = dense_out.as_union();
    assert_eq!(dense_u.type_ids().as_ref(), &[5, 2, 5, 2]);
    assert_eq!(dense_u.offsets().unwrap().as_ref(), &[0, 0, 1, 1]);
    assert_eq!(
        dense_u
            .child(2)
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[20, 10]
    );
    let dense_dict = dense_u.child(5).as_dictionary::<Int8Type>();
    assert_eq!(dense_dict.keys().values().as_ref(), &[0, 1]);
    assert_eq!(
        dense_dict.values().as_string_view(),
        &StringViewArray::from(vec!["value-119", "value-239"])
    );
    assert!(dense_u.child(9).is_empty());

    // Sparse union: sliced, custom type IDs, >127 total dict entries across batches.
    let sparse_fields = UnionFields::try_new(
        [2, 5],
        [
            Field::new("num", DataType::Int32, false),
            Field::new("dict", dict_dt, true),
        ],
    )?;
    let make_sparse = |start, num| -> Result<ArrayRef> {
        let union = UnionArray::try_new(
            sparse_fields.clone(),
            vec![2_i8, 5, 2].into(),
            None,
            vec![
                Arc::new(Int32Array::from(vec![-1, 0, num])),
                view_dictionary(start, 120, vec![Some(0), Some(119), None]),
            ],
        )?;
        Ok(Arc::new(union.slice(1, 2)))
    };
    let s0 = make_sparse(0, 10)?;
    let s1 = make_sparse(120, 20)?;
    let sparse_out = interleave_compact(
        &[s0.as_ref(), s1.as_ref()],
        &[(0, 0), (1, 1), (1, 0), (0, 1)],
    )?;
    sparse_out.to_data().validate_full()?;
    let sparse_u = sparse_out.as_union();
    assert_eq!(sparse_u.type_ids().as_ref(), &[5, 2, 5, 2]);
    assert!(sparse_u.offsets().is_none());
    let sparse_nums = sparse_u.child(2).as_primitive::<Int32Type>();
    assert_eq!(sparse_nums.value(1), 20);
    assert_eq!(sparse_nums.value(3), 10);
    let sparse_dict = sparse_u.child(5).as_dictionary::<Int8Type>();
    assert_eq!(sparse_dict.values().len(), 2);
    assert_eq!(
        sparse_dict
            .values()
            .as_string_view()
            .value(sparse_dict.key(0).unwrap()),
        "value-119"
    );
    assert_eq!(
        sparse_dict
            .values()
            .as_string_view()
            .value(sparse_dict.key(2).unwrap()),
        "value-239"
    );
    Ok(())
}

#[test]
fn narrow_dictionary_capacity_counts_selected_distinct_values() -> Result<()> {
    use datafusion::arrow::datatypes::Int8Type;
    for distinct in [100, 128, 129] {
        let a = view_dictionary(0, 100, (0..100).map(Some).collect());
        let b = view_dictionary(distinct - 100, 100, (0..100).map(Some).collect());
        let indices: Vec<_> = (0..2)
            .flat_map(|source| (0..100).map(move |row| (source, row)))
            .collect();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let memory = MemoryConsumer::new("dictionary capacity").register(&pool);
        let output = interleave_compact_with_memory(
            &[a.as_ref(), b.as_ref()],
            &indices,
            Some(&memory),
        );
        if distinct == 129 {
            assert!(
                matches!(output, Err(DataFusionError::ArrowError(error, _)) if matches!(*error, ArrowError::DictionaryKeyOverflowError))
            );
        } else {
            let output = output?;
            let dict = output.as_dictionary::<Int8Type>();
            assert_eq!(dict.values().len(), distinct);
            for (row, &(source, index)) in indices.iter().enumerate() {
                let expected = if source == 0 {
                    index
                } else {
                    distinct - 100 + index
                };
                assert_eq!(
                    dict.values().as_string_view().value(dict.key(row).unwrap()),
                    format!("value-{expected}")
                );
            }
        }
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn compact_string_view_releases_sliced_backing_buffer() {
    use datafusion::arrow::buffer::Buffer;

    let value = "a non-inline string";
    let mut backing = vec![0_u8; 256 * 1024];
    backing[1..1 + value.len()].copy_from_slice(value.as_bytes());
    let buffer = Buffer::from_vec(backing).slice_with_length(1, value.len());
    let views = StringViewArray::from(vec![value]).views().clone();
    let input = StringViewArray::new(views, [buffer], None);
    assert!(input.get_array_memory_size() >= 256 * 1024);
    let compact = compact_byte_view_array(Arc::new(input));
    assert_eq!(
        compact
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .value(0),
        value
    );
    assert!(compact.get_array_memory_size() < 16 * 1024);
}

#[test]
fn sparse_string_view_gather_compacts_phantom_buffers() -> Result<()> {
    let large: StringViewArray = (0..10_000)
        .map(|i| Some(format!("long-payload-row-{i:06}-extra-padding-bytes")))
        .collect();
    let original_bytes = large.get_array_memory_size();
    assert!(original_bytes > 400_000);
    let gathered = columns(1, 1, &mut [(0, 42), (0, 9999), (0, 7)], |_, _| &large)?;
    let out = gathered[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(out.value(0), "long-payload-row-000042-extra-padding-bytes");
    assert_eq!(out.value(1), "long-payload-row-009999-extra-padding-bytes");
    assert_eq!(out.value(2), "long-payload-row-000007-extra-padding-bytes");
    assert!(
        out.get_array_memory_size() < original_bytes / 10,
        "expected compacted view bytes ({}) << original ({original_bytes})",
        out.get_array_memory_size()
    );
    Ok(())
}

#[test]
fn gather_byte_views_inline_and_multi_batch_compact_with_nulls() -> Result<()> {
    use datafusion::arrow::array::BinaryViewArray;

    // 1. Inline-only multi-batch Utf8View with nulls -> zero data buffers.
    let b0 = StringViewArray::from(vec![Some("AIR"), None, Some("RAIL")]);
    let b1 = StringViewArray::from(vec![Some("TRUCK"), Some("MAIL"), None]);
    let gathered = columns(
        2,
        1,
        &mut [(1, 0), (0, 1), (0, 2), (1, 2), (0, 0), (1, 1)],
        |b, _| if b == 0 { &b0 } else { &b1 },
    )?;
    let out = gathered[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    out.to_data().validate_full()?;
    assert!(out.data_buffers().is_empty());
    assert_eq!(
        out.iter().collect::<Vec<_>>(),
        vec![
            Some("TRUCK"),
            None,
            Some("RAIL"),
            None,
            Some("AIR"),
            Some("MAIL")
        ]
    );

    // 2. Multi-batch non-inline Utf8View + BinaryView with mixed inline/nulls:
    // single-pass compaction avoids retaining all 20 source batch buffers.
    let batches: Vec<StringViewArray> = (0..20)
        .map(|b| {
            (0..500)
                .map(|r| {
                    if r % 11 == 0 {
                        None
                    } else if r % 5 == 0 {
                        Some(format!("s{b}_{r}"))
                    } else {
                        Some(format!("batch-{b:02}-row-{r:04}-comment-payload-text"))
                    }
                })
                .collect()
        })
        .collect();
    let total_input_bytes: usize =
        batches.iter().map(|a| a.get_array_memory_size()).sum();
    let mut indices: Vec<(usize, usize)> = (0..20)
        .flat_map(|b| [(b, 0), (b, 5), (b, 17), (b, 499)])
        .collect();
    let expected: Vec<Option<String>> = indices
        .iter()
        .map(|&(b, r)| (!batches[b].is_null(r)).then(|| batches[b].value(r).to_string()))
        .collect();
    let gathered = columns(batches.len(), 1, &mut indices, |b, _| &batches[b])?;
    let out = gathered[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    out.to_data().validate_full()?;
    assert_eq!(out.data_buffers().len(), 1);
    assert_eq!(
        out.iter()
            .map(|v| v.map(str::to_string))
            .collect::<Vec<_>>(),
        expected
    );
    assert!(
        out.get_array_memory_size() < total_input_bytes / 10,
        "multi-batch gather ({}) should compact << input ({total_input_bytes})",
        out.get_array_memory_size()
    );

    // 3. BinaryView multi-batch gather + single-batch inline subset drops buffers.
    let bin0 = BinaryViewArray::from(vec![
        Some(b"short".as_slice()),
        Some(b"non-inline-binary-payload-alpha".as_slice()),
        None,
    ]);
    let bin1 = BinaryViewArray::from(vec![
        Some(b"non-inline-binary-payload-beta".as_slice()),
        Some(b"tiny".as_slice()),
    ]);
    let gathered_bin = columns(
        2,
        1,
        &mut [(1, 0), (0, 2), (0, 0), (0, 1), (1, 1)],
        |b, _| if b == 0 { &bin0 } else { &bin1 },
    )?;
    let out_bin = gathered_bin[0]
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    out_bin.to_data().validate_full()?;
    assert_eq!(
        out_bin.iter().collect::<Vec<_>>(),
        vec![
            Some(b"non-inline-binary-payload-beta".as_slice()),
            None,
            Some(b"short".as_slice()),
            Some(b"non-inline-binary-payload-alpha".as_slice()),
            Some(b"tiny".as_slice()),
        ]
    );
    let inline_only = columns(1, 1, &mut [(0, 0), (0, 2)], |_, _| &bin0)?;
    let out_inline = inline_only[0]
        .as_any()
        .downcast_ref::<BinaryViewArray>()
        .unwrap();
    out_inline.to_data().validate_full()?;
    assert!(out_inline.data_buffers().is_empty());
    assert_eq!(
        out_inline.iter().collect::<Vec<_>>(),
        vec![Some(b"short".as_slice()), None]
    );
    Ok(())
}

#[test]
fn single_buffer_owner_with_bufferless_null_array_shares_buffers_zero_copy() -> Result<()>
{
    use datafusion::arrow::array::new_null_array;

    let owner: StringViewArray = (0..256)
        .map(|i| Some(format!("single-owner-payload-row-{i:04}-padding")))
        .collect();
    let virtual_nulls = new_null_array(&DataType::Utf8View, 1);
    let arrays: [&dyn Array; 2] = [&owner, virtual_nulls.as_ref()];
    let mut indices = Vec::with_capacity(512);
    for i in 0..256 {
        indices.push((0, i));
        if i % 8 == 0 {
            indices.push((1, 0));
        }
    }
    let gathered = interleave_compact(&arrays, &indices)?;
    let out = gathered.as_any().downcast_ref::<StringViewArray>().unwrap();
    out.to_data().validate_full()?;
    assert!(
        Arc::ptr_eq(out.data_buffers(), owner.data_buffers()),
        "single buffer owner + bufferless null array must share Arc<[Buffer]> zero-copy"
    );
    for (out_idx, &(batch_idx, row_idx)) in indices.iter().enumerate() {
        if batch_idx == 1 {
            assert!(out.is_null(out_idx));
        } else {
            assert_eq!(out.value(out_idx), owner.value(row_idx));
        }
    }
    Ok(())
}

#[test]
fn multi_owner_repeated_rows_hit_copy_limit_and_share_buffers_without_amplification()
-> Result<()> {
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let make_owner = |tag: &str| -> StringViewArray {
        (0..2_000)
            .map(|i| Some(format!("{tag}-row-{i:05}-0123456789abcdef0123456789")))
            .collect()
    };
    let b0 = make_owner("alpha");
    let b1 = make_owner("beta!");
    let src_buf_bytes: usize = b0
        .data_buffers()
        .iter()
        .chain(b1.data_buffers().iter())
        .map(Buffer::capacity)
        .sum();
    assert!(src_buf_bytes > 64 * 1024);

    // Repeatedly gather rows across both owners so total logical bytes >> src_buf_bytes.
    let mut indices = Vec::with_capacity(20_000);
    for rep in 0..5 {
        for r in 0..2_000 {
            indices.push((rep % 2, r));
            indices.push(((rep + 1) % 2, r));
        }
    }
    let arrays: [&dyn Array; 2] = [&b0, &b1];

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let memory = MemoryConsumer::new("byte-view-share-test").register(&pool);
    let gathered = interleave_compact_with_memory(&arrays, &indices, Some(&memory))?;
    assert_eq!(pool.reserved(), 0);
    let out = gathered.as_any().downcast_ref::<StringViewArray>().unwrap();
    out.to_data().validate_full()?;
    let out_buf_bytes: usize = out.data_buffers().iter().map(Buffer::capacity).sum();
    assert_eq!(
        out_buf_bytes, src_buf_bytes,
        "copy_limit fallback must share source buffers instead of amplifying memory"
    );
    let src_ptrs: HashSet<*const u8> = b0
        .data_buffers()
        .iter()
        .chain(b1.data_buffers().iter())
        .map(Buffer::as_ptr)
        .collect();
    for buf in out.data_buffers().iter() {
        assert!(src_ptrs.contains(&buf.as_ptr()));
    }
    for &(pos, expected) in &[
        (0usize, b0.value(0)),
        (1usize, b1.value(0)),
        (indices.len() - 2, b0.value(1999)),
        (indices.len() - 1, b1.value(1999)),
    ] {
        assert_eq!(out.value(pos), expected);
    }

    // Tight pool smaller than views buffer must fail with ResourcesExhausted and leak 0 bytes.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64));
    let tiny_mem = MemoryConsumer::new("byte-view-tiny-test").register(&tiny_pool);
    let err =
        interleave_compact_with_memory(&arrays, &indices, Some(&tiny_mem)).unwrap_err();
    assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
    assert_eq!(tiny_pool.reserved(), 0);
    Ok(())
}

#[test]
fn byte_view_gather_respects_spillable_fair_pool_headroom() -> Result<()> {
    use datafusion::execution::memory_pool::FairSpillPool;

    let input = StringViewArray::from(vec!["b", "a"]);
    let arrays = [&input as &dyn Array];
    let indices = [(0, 1), (0, 0)];
    let peak = interleave_compact(&arrays, &indices)?.get_array_memory_size();
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(peak + 7));
    let memory = MemoryConsumer::new("spillable byte-view gather")
        .with_can_spill(true)
        .register(&pool);
    memory.try_grow(8)?;
    assert!(matches!(
        interleave_compact_with_memory(&arrays, &indices, Some(&memory)),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(memory.size(), 8);
    memory.shrink(1);
    let actual = interleave_compact_with_memory(&arrays, &indices, Some(&memory))?;
    let expected = StringViewArray::from(vec!["a", "b"]);
    assert_eq!(actual.to_data(), expected.to_data());
    assert_eq!(memory.size(), 7);
    assert_eq!(pool.reserved(), 7);
    drop(memory);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn byte_view_gather_charges_actual_compacted_or_remapped_output() -> Result<()> {
    let large = "x".repeat(256 * 1024);
    let owner = StringViewArray::from(vec!["inline", "small out-of-line value", &large]);
    let fragmented: Vec<_> = (0..512)
        .map(|_| StringViewArray::from(vec!["inline", "unused out-of-line value"]))
        .collect();
    let mut single_indices = vec![(0, 0); 1024];
    single_indices[0] = (0, 1);
    let cases = [
        (vec![&owner as &dyn Array], single_indices),
        (
            fragmented.iter().map(|a| a as &dyn Array).collect(),
            (0..fragmented.len()).map(|b| (b, 0)).collect(),
        ),
    ];
    for (arrays, indices) in cases {
        let expected = interleave_compact(&arrays, &indices)?;
        let headroom = expected.get_array_memory_size() - 1;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(7 + headroom));
        let memory = MemoryConsumer::new("gather output denial").register(&pool);
        memory.try_grow(7)?;
        assert!(matches!(
            interleave_compact_with_memory(&arrays, &indices, Some(&memory)),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(memory.size(), 7);
        assert_eq!(pool.reserved(), 7);

        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(expected.get_array_memory_size()));
        let memory = MemoryConsumer::new("gather output success").register(&pool);
        let actual = interleave_compact_with_memory(&arrays, &indices, Some(&memory))?;
        actual.to_data().validate_full()?;
        assert_eq!(actual.to_data(), expected.to_data());
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn complex_nullable_types_are_never_omitted_or_synthesized() -> Result<()> {
    use datafusion::arrow::datatypes::{Fields, UnionFields, UnionMode};

    let rejected = [
        Field::new(
            "ree",
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int16, false)),
                Arc::new(Field::new("values", DataType::Int32, false)),
            ),
            true,
        ),
        Field::new(
            "empty_union",
            DataType::Union(UnionFields::empty(), UnionMode::Sparse),
            true,
        ),
        Field::new(
            "nonnull_child_union",
            DataType::Union(
                UnionFields::try_new(
                    vec![0],
                    vec![Field::new("a", DataType::Int32, false)],
                )?,
                UnionMode::Sparse,
            ),
            true,
        ),
        Field::new(
            "fsl",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Int32, true)),
                16,
            ),
            true,
        ),
        Field::new("fsb", DataType::FixedSizeBinary(16), true),
        Field::new(
            "struct_col",
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, false)])),
            true,
        ),
        Field::new(
            "list_col",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ];

    let zero_buf = Buffer::from_vec(vec![0_u128; 64]);
    for field in &rejected {
        assert!(
            !can_omit_column(field),
            "complex field {} must fall back to normal gather",
            field.name()
        );
        assert!(
            placeholder_array(Some(&zero_buf), field, 40_000).is_none(),
            "placeholder_array must decline complex field {}",
            field.name()
        );
    }

    // Flat nullable & non-nullable fields remain supported and Arrow-valid.
    for field in [
        Field::new("null_col", DataType::Null, true),
        Field::new("bool_nn", DataType::Boolean, false),
        Field::new("i64_null", DataType::Int64, true),
        Field::new("utf8_null", DataType::Utf8, true),
        Field::new("view_nn", DataType::Utf8View, false),
    ] {
        assert!(can_omit_column(&field));
        let placeholder = placeholder_array(Some(&zero_buf), &field, 32).unwrap();
        assert_eq!(placeholder.reused_shared_buffer, !field.is_nullable());
        let arr = placeholder.array;
        assert_eq!(arr.len(), 32);
        arr.to_data().validate_full()?;
    }
    assert_eq!(
        non_null_placeholder_bytes(&DataType::Boolean, 8192),
        Some(1024)
    );
    Ok(())
}

#[test]
fn tail_placeholders_do_not_gather_unread_non_nullable_columns() -> Result<()> {
    let mut types = vec![
        DataType::Boolean,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float32,
        DataType::Float64,
        DataType::Date32,
        DataType::Date64,
        DataType::Time32(TimeUnit::Second),
        DataType::Time32(TimeUnit::Millisecond),
        DataType::Time64(TimeUnit::Microsecond),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Decimal128(20, 4),
        DataType::Utf8View,
        DataType::BinaryView,
    ];
    for unit in [
        TimeUnit::Second,
        TimeUnit::Millisecond,
        TimeUnit::Microsecond,
        TimeUnit::Nanosecond,
    ] {
        types.push(DataType::Timestamp(unit, Some("UTC".into())));
        types.push(DataType::Duration(unit));
    }
    let fields: Vec<_> = types
        .into_iter()
        .map(|dt| Field::new("unread", dt, false))
        .collect();
    for len in [1, 17, 4095] {
        let batch = RecordBatch::new_empty(Arc::new(Schema::new(fields.clone())));
        let rows: Vec<_> = (0..len).map(|row| RowRef::new(0, row as u32)).collect();
        let arrays = columns_from_rows(
            &[batch],
            &rows,
            |column| placeholder_array(None, &fields[column], len),
            false,
            None,
            None,
            None,
        )?;
        for (array, field) in arrays.iter().zip(&fields) {
            assert_eq!(array.data_type(), field.data_type());
            assert_eq!(array.len(), len);
            assert_eq!(array.null_count(), 0);
            let data = array.to_data();
            data.validate_full()?;
            assert_eq!(
                data.buffers()[0].len(),
                non_null_placeholder_bytes(field.data_type(), len).unwrap()
            );
            assert!(data.buffers()[0].iter().all(|&byte| byte == 0));
        }
    }
    Ok(())
}

#[test]
fn share_byte_views_retains_only_referenced_backing_buffers() -> Result<()> {
    let unused_block = "unreferenced-block-zero-payload";
    let used_block = "referenced-block-one-payload-value";
    let a0 = StringViewArray::from(vec![unused_block]);
    let a1 = StringViewArray::from(vec![used_block]);
    let inline = StringViewArray::from(vec!["tiny"]);
    let multi_buf = StringViewArray::new(
        vec![
            a0.views()[0],
            ByteView::from(a1.views()[0]).with_buffer_index(1).as_u128(),
            inline.views()[0],
        ]
        .into(),
        [a0.data_buffers()[0].clone(), a1.data_buffers()[0].clone()],
        None,
    );
    let unreferenced_batch =
        StringViewArray::from(vec!["unreferenced-dense-batch-payload"]);

    // With `share_views = true`, `gather_byte_views` -> `share_byte_views`
    // pins only the referenced backing buffer without copying.
    let shared = byte_view::gather_byte_views::<StringViewType>(
        &[&multi_buf, &unreferenced_batch],
        &[(0, 1), (0, 2), (0, 1)],
        true,
    )?;
    let out_shared = shared.as_any().downcast_ref::<StringViewArray>().unwrap();
    out_shared.to_data().validate_full()?;
    assert_eq!(
        out_shared.iter().collect::<Vec<_>>(),
        vec![Some(used_block), Some("tiny"), Some(used_block)]
    );
    assert_eq!(
        out_shared.data_buffers().len(),
        1,
        "unreferenced multi-buffer block and dense batch buffer must not be pinned"
    );
    assert_eq!(
        out_shared.data_buffers()[0].as_ptr(),
        multi_buf.data_buffers()[1].as_ptr()
    );

    // With `share_views = false` (`columns`), sparse backing buffers (> 2x live
    // bytes) compact so downstream Arrow BatchCoalescer does not trigger GC.
    let gathered = columns(2, 1, &mut [(0, 1), (0, 2), (0, 1)], |b, _| {
        if b == 0 {
            &multi_buf
        } else {
            &unreferenced_batch
        }
    })?;
    let out = gathered[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    out.to_data().validate_full()?;
    assert_eq!(
        out.iter().collect::<Vec<_>>(),
        vec![Some(used_block), Some("tiny"), Some(used_block)]
    );
    assert_eq!(out.data_buffers().len(), 1);
    assert!(
        out.data_buffers()[0].capacity() <= out.total_buffer_bytes_used() * 2,
        "sparse bounded gather must stay within Arrow's 2x coalescer threshold"
    );

    // Selecting only inline views across multi-owner batches pins zero buffers.
    let inline_only = columns(2, 1, &mut [(0, 2), (0, 2)], |b, _| {
        if b == 0 {
            &multi_buf
        } else {
            &unreferenced_batch
        }
    })?;
    let out_inline = inline_only[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    out_inline.to_data().validate_full()?;
    assert!(out_inline.data_buffers().is_empty());
    assert_eq!(
        out_inline.iter().collect::<Vec<_>>(),
        vec![Some("tiny"), Some("tiny")]
    );
    Ok(())
}

#[test]
fn share_byte_views_flag_shares_multi_owner_buffers_zero_copy() -> Result<()> {
    let batches: Vec<StringViewArray> = (0..12)
        .map(|b| {
            (0..512)
                .map(|r| {
                    if r % 9 == 0 {
                        None
                    } else if r % 4 == 0 {
                        Some(format!("s{b}_{r}"))
                    } else {
                        Some(format!("batch-{b:02}-row-{r:04}-wide-shared-payload-bytes"))
                    }
                })
                .collect()
        })
        .collect();
    let indices: Vec<(usize, usize)> = (0..12)
        .flat_map(|b| [(b, 0), (b, 4), (b, 17), (b, 511)])
        .collect();
    let expected: Vec<Option<String>> = indices
        .iter()
        .map(|&(b, r)| (!batches[b].is_null(r)).then(|| batches[b].value(r).to_string()))
        .collect();
    let src_ptrs: HashSet<*const u8> = batches
        .iter()
        .flat_map(|a| a.data_buffers().iter().map(Buffer::as_ptr))
        .collect();

    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8View, true)]));
    let batches = batches
        .into_iter()
        .map(|array| RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)]))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let rows: Vec<_> = indices
        .iter()
        .map(|&(b, r)| RowRef::new(b as u32, r as u32))
        .collect();
    let shared = columns_from_rows(&batches, &rows, |_| None, true, None, None, None)?;
    let out_shared = shared[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    out_shared.to_data().validate_full()?;
    assert_eq!(
        out_shared
            .iter()
            .map(|v| v.map(str::to_string))
            .collect::<Vec<_>>(),
        expected
    );
    assert!(!out_shared.data_buffers().is_empty());
    for buf in out_shared.data_buffers().iter() {
        assert!(
            src_ptrs.contains(&buf.as_ptr()),
            "share_byte_views=true must reuse source backing buffers zero-copy"
        );
    }

    // Default compact mode copies into a fresh compact buffer instead.
    let compact = columns_from_rows(&batches, &rows, |_| None, false, None, None, None)?;
    let out_compact = compact[0]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    out_compact.to_data().validate_full()?;
    assert_eq!(out_compact.data_buffers().len(), 1);
    assert!(
        !src_ptrs.contains(&out_compact.data_buffers()[0].as_ptr()),
        "share_byte_views=false must still compact-copy sparse multi-batch views"
    );
    Ok(())
}

#[tokio::test]
async fn byte_view_plan_denial_refunds_partial_plans() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Utf8View, false),
        Field::new("b", DataType::Utf8View, false),
    ]));
    let values: ArrayRef = Arc::new(StringViewArray::from(vec!["long shared payload"]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values.clone(), values])?;
    let batches = vec![batch.clone(), batch];
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
    let memory = MemoryConsumer::new("view-plan-probe").register(&pool);
    let mut scratch = ScratchReservation::new(&memory);
    let plan = build_byte_view_plan_typed::<StringViewType>(
        &batches,
        0,
        true,
        &mut scratch,
        CooperativeBudget::default(),
        &mut Instant::now(),
    )
    .await?;
    let column_peak = memory.size();
    drop(plan);
    drop(scratch);
    let table_bytes = 2 * size_of::<Option<ByteViewColumnPlan>>();

    // Deny the outer table, first column, and second column respectively.
    // The last case has a completed first-column plan to roll back as well.
    for available in [0, table_bytes, table_bytes + column_peak] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(7 + available));
        let memory = MemoryConsumer::new("view-plan-denial").register(&pool);
        memory.try_grow(7)?;
        assert!(matches!(
            build_byte_view_plans(
                &schema,
                &batches,
                None,
                &[false; 2],
                true,
                &memory,
                CooperativeBudget::default(),
                &mut Instant::now()
            )
            .await,
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(memory.size(), 7);
        assert_eq!(pool.reserved(), 7);
    }

    let plans = build_byte_view_plans(
        &schema,
        &batches,
        None,
        &[false; 2],
        true,
        &memory,
        CooperativeBudget::default(),
        &mut Instant::now(),
    )
    .await?
    .expect("admitted plans");
    assert_eq!(memory.size(), byte_view_plans_allocated_bytes(&plans));
    drop(plans);
    memory.free();
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn precomputed_byte_view_plans_share_compact_and_inline() -> Result<()> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
    let memory = MemoryConsumer::new("view-plans").register(&pool);
    let schema = Arc::new(Schema::new(vec![
        Field::new("inline_col", DataType::Utf8View, true),
        Field::new("shared_col", DataType::Utf8View, true),
        Field::new("fragmented_col", DataType::Utf8View, true),
    ]));

    // Build-side column sharing a single backing buffer across 140 batches,
    // alongside an inline-only column and a fragmented column with 140 unique
    // buffers.
    let build_values: StringViewArray = (0..64)
        .map(|i| {
            if i == 0 {
                None
            } else if i == 1 {
                Some("short".to_string())
            } else {
                Some(format!("shared-dimension-part-name-{i:04}-payload"))
            }
        })
        .collect();
    let num_batches = 140usize;
    let batches: Vec<RecordBatch> = (0..num_batches)
        .map(|b| {
            let inline_col: StringViewArray = (0..64)
                .map(|r| (r % 7 != 0).then(|| format!("m{}_{}", b % 5, r % 10)))
                .collect();
            let frag_col: StringViewArray = (0..64)
                .map(|r| {
                    if r % 13 == 0 {
                        None
                    } else {
                        Some(format!(
                            "probe-batch-{b:04}-row-{r:02}-long-comment-payload-text"
                        ))
                    }
                })
                .collect();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(inline_col) as ArrayRef,
                    Arc::new(build_values.clone()) as ArrayRef,
                    Arc::new(frag_col) as ArrayRef,
                ],
            )
        })
        .collect::<std::result::Result<_, _>>()?;

    // Under share_views = true (unbounded pool), all multi-buffer columns stay
    // zero-copy Shared regardless of distinct buffer count.
    let shared_plans = build_byte_view_plans(
        schema.as_ref(),
        &batches,
        None,
        &[false, false, false],
        true,
        &memory,
        CooperativeBudget::default(),
        &mut Instant::now(),
    )
    .await?
    .expect("shared byte-view plans expected");
    assert!(matches!(
        shared_plans[0],
        Some(ByteViewColumnPlan::InlineOnly { any_nulls: true })
    ));
    assert!(matches!(
        shared_plans[1],
        Some(ByteViewColumnPlan::Shared {
            any_nulls: true,
            ref remap,
        }) if remap.buffers.len() == build_values.data_buffers().len()
    ));
    assert!(matches!(
        shared_plans[2],
        Some(ByteViewColumnPlan::Shared {
            any_nulls: true,
            ref remap,
        }) if remap.buffers.len() == num_batches
    ));
    assert!(byte_view_plans_allocated_bytes(&shared_plans) > 0);

    // Under share_views = false (bounded pool), every out-of-line column plans
    // Compact with the 2x copy_limit (`total_unique_bytes / 2`).
    let bounded_plans = build_byte_view_plans(
        schema.as_ref(),
        &batches,
        None,
        &[false, false, false],
        false,
        &memory,
        CooperativeBudget::default(),
        &mut Instant::now(),
    )
    .await?
    .expect("bounded byte-view plans expected");
    assert!(matches!(
        bounded_plans[0],
        Some(ByteViewColumnPlan::InlineOnly { any_nulls: true })
    ));
    assert!(matches!(
        bounded_plans[1],
        Some(ByteViewColumnPlan::Compact {
            any_nulls: true,
            ..
        })
    ));
    assert!(matches!(
        bounded_plans[2],
        Some(ByteViewColumnPlan::Compact {
            any_nulls: true,
            ..
        })
    ));

    // Dense gather across all batches uses the precomputed plans.
    let rows: Vec<_> = (0..num_batches)
        .flat_map(|b| [0, 1, (b % 62) + 2].map(|r| RowRef::new(b as u32, r as u32)))
        .collect();
    let out_a = columns_from_rows(
        &batches,
        &rows,
        |_| None,
        true,
        Some(&shared_plans),
        None,
        None,
    )?;
    let out_b = columns_from_rows(
        &batches,
        &rows,
        |_| None,
        true,
        Some(&shared_plans),
        None,
        None,
    )?;
    let out_bounded = columns_from_rows(
        &batches,
        &rows,
        |_| None,
        false,
        Some(&bounded_plans),
        None,
        None,
    )?;
    let mut bucket = BatchBucketPlan::new(num_batches, rows.len());
    bucket.build(num_batches, &rows);
    let out_bounded_bucketed = columns_from_rows(
        &batches,
        &rows,
        |_| None,
        false,
        Some(&bounded_plans),
        Some(&bucket),
        None,
    )?;
    let unplanned =
        columns_from_rows(&batches, &rows, |_| None, false, None, None, None)?;
    for ((actual, bucketed), expected) in out_bounded
        .iter()
        .zip(&out_bounded_bucketed)
        .zip(&unplanned)
    {
        assert_eq!(actual.to_data(), expected.to_data());
        assert_eq!(bucketed.to_data(), expected.to_data());
    }
    // Dense gather where `shared_col` exceeds `copy_limit` reuses `remap.buffers`
    // zero-copy across sequential and bucketed paths, while `frag_col` compacts.
    let dense_rows: Vec<_> = (0..num_batches)
        .flat_map(|b| (2..10).map(move |r| RowRef::new(b as u32, r as u32)))
        .collect();
    let mut dense_bucket = BatchBucketPlan::new(num_batches, dense_rows.len());
    dense_bucket.build(num_batches, &dense_rows);
    let dense_seq = columns_from_rows(
        &batches,
        &dense_rows,
        |_| None,
        false,
        Some(&bounded_plans),
        None,
        None,
    )?;
    let dense_bkt = columns_from_rows(
        &batches,
        &dense_rows,
        |_| None,
        false,
        Some(&bounded_plans),
        Some(&dense_bucket),
        None,
    )?;
    let bounded_shared_a = dense_seq[1]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let bounded_shared_b = dense_bkt[1]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert!(Arc::ptr_eq(
        bounded_shared_a.data_buffers(),
        bounded_shared_b.data_buffers()
    ));
    assert_eq!(bounded_shared_a.to_data(), bounded_shared_b.to_data());
    assert_eq!(
        out_bounded_bucketed[2]
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .data_buffers()
            .len(),
        1
    );

    let inline_a = out_a[0].as_any().downcast_ref::<StringViewArray>().unwrap();
    let shared_a = out_a[1].as_any().downcast_ref::<StringViewArray>().unwrap();
    let shared_b = out_b[1].as_any().downcast_ref::<StringViewArray>().unwrap();
    let frag_shared_a = out_a[2].as_any().downcast_ref::<StringViewArray>().unwrap();
    let frag_shared_b = out_b[2].as_any().downcast_ref::<StringViewArray>().unwrap();
    let frag_compact = out_bounded[2]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    inline_a.to_data().validate_full()?;
    shared_a.to_data().validate_full()?;
    shared_b.to_data().validate_full()?;
    frag_shared_a.to_data().validate_full()?;
    frag_shared_b.to_data().validate_full()?;
    frag_compact.to_data().validate_full()?;

    assert!(inline_a.data_buffers().is_empty());
    assert!(
        Arc::ptr_eq(shared_a.data_buffers(), shared_b.data_buffers()),
        "Shared ByteViewColumnPlan must reuse a single Arc<[Buffer]> across batches"
    );
    assert!(
        Arc::ptr_eq(frag_shared_a.data_buffers(), frag_shared_b.data_buffers()),
        "share_views=true must keep fragmented columns zero-copy Shared"
    );
    assert_eq!(
        frag_compact.data_buffers().len(),
        1,
        "Bounded Compact ByteViewColumnPlan must compact fragmented columns into 1 buffer"
    );
    for (pos, row) in rows.iter().enumerate() {
        let (b, r) = row.coords();
        let src_shared = batches[b]
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let src_frag = batches[b]
            .column(2)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(shared_a.is_null(pos), src_shared.is_null(r));
        if !src_shared.is_null(r) {
            assert_eq!(shared_a.value(pos), src_shared.value(r));
        }
        assert_eq!(frag_shared_a.is_null(pos), src_frag.is_null(r));
        assert_eq!(frag_compact.is_null(pos), src_frag.is_null(r));
        if !src_frag.is_null(r) {
            assert_eq!(frag_shared_a.value(pos), src_frag.value(r));
            assert_eq!(frag_compact.value(pos), src_frag.value(r));
        }
    }

    // Dense batch containing only inline/null rows from a Shared plan drops buffers.
    let inline_rows: Vec<_> = (0..num_batches)
        .flat_map(|b| [RowRef::new(b as u32, 0), RowRef::new(b as u32, 1)])
        .collect();
    let inline_only_out = columns_from_rows(
        &batches,
        &inline_rows,
        |_| None,
        true,
        Some(&shared_plans),
        None,
        None,
    )?;
    let shared_inline = inline_only_out[1]
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    shared_inline.to_data().validate_full()?;
    assert!(shared_inline.data_buffers().is_empty());
    Ok(())
}
fn check_primitive_gather<T: ArrowPrimitiveType>(dt: DataType) -> Result<()> {
    use datafusion::arrow::datatypes::ArrowNativeType;
    for nullable in [false, true] {
        for batch_count in [1, 8] {
            let schema = Arc::new(Schema::new(vec![Field::new("v", dt.clone(), true)]));
            let batches = (0..batch_count)
                .map(|b| {
                    let values = (0..1030).map(|r| {
                        if nullable && b % 2 == 0 && r % 7 == 0 {
                            None
                        } else {
                            Some(T::Native::usize_as(b * 1030 + r + 1))
                        }
                    });
                    let array = PrimitiveArray::<T>::from_iter(values)
                        .with_data_type(dt.clone())
                        .slice(3, 1025);
                    RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)])
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let arrays = batches
                .iter()
                .map(|b| b.column(0).as_ref())
                .collect::<Vec<_>>();
            let mut plan = BatchBucketPlan::new(batch_count, 8193);
            let bytes = plan.allocated_bytes();
            for count in [0, 1, 7, 63, 64, 8193] {
                let rows = (0..count)
                    .map(|i| {
                        RowRef::new(
                            ((i * 7) % batch_count) as u32,
                            ((i * 997) % 1025) as u32,
                        )
                    })
                    .collect::<Vec<_>>();
                plan.build(batch_count, &rows);
                let indices = rows.iter().map(GatherIndex::coords).collect::<Vec<_>>();
                let expected = interleave(&arrays, &indices)?;
                let bucketed = gather_primitive_bucketed::<T>(&batches, 0, &dt, &plan);
                assert_eq!(bucketed.data_type(), &dt);
                assert_eq!(bucketed.to_data(), expected.to_data(), "{dt}, {count} rows");
                bucketed.to_data().validate_full()?;
                if batch_count == 1 {
                    let single = gather_primitive_single::<T>(arrays[0], &rows);
                    assert_eq!(single.to_data(), expected.to_data());
                }
                for bucket in [None, Some(&plan)] {
                    let result = columns_from_rows(
                        &batches,
                        &rows,
                        |_| None,
                        false,
                        None,
                        bucket,
                        None,
                    )?;
                    assert_eq!(result[0].to_data(), expected.to_data());
                }
                assert_eq!(
                    plan.allocated_bytes(),
                    bytes,
                    "plan must reuse its reservation"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn primitive_bucketed_and_single_gather_match_interleave() -> Result<()> {
    use datafusion::arrow::datatypes::IntervalUnit;
    let mut types = vec![
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float16,
        DataType::Float32,
        DataType::Float64,
        DataType::Date32,
        DataType::Date64,
        DataType::Time32(TimeUnit::Second),
        DataType::Time32(TimeUnit::Millisecond),
        DataType::Time64(TimeUnit::Microsecond),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Decimal32(8, 2),
        DataType::Decimal64(16, 3),
        DataType::Decimal128(30, 6),
        DataType::Decimal256(60, 12),
        DataType::Interval(IntervalUnit::YearMonth),
        DataType::Interval(IntervalUnit::DayTime),
        DataType::Interval(IntervalUnit::MonthDayNano),
    ];
    for unit in [
        TimeUnit::Second,
        TimeUnit::Millisecond,
        TimeUnit::Microsecond,
        TimeUnit::Nanosecond,
    ] {
        types.push(DataType::Timestamp(unit, Some("Europe/Berlin".into())));
        types.push(DataType::Duration(unit));
    }
    for dt in types {
        macro_rules! check {
            ($t:ty) => {
                check_primitive_gather::<$t>(dt.clone())?
            };
        }
        datafusion::arrow::array::downcast_primitive! {
            &dt => (check),
            _ => unreachable!("primitive test type")
        }
    }
    Ok(())
}

#[tokio::test]
async fn bucketed_byte_views_match_interleave_with_slices_and_nulls() -> Result<()> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
    let memory = MemoryConsumer::new("bucketed-view-plans").register(&pool);
    use datafusion::arrow::array::BinaryViewArray;
    for binary in [false, true] {
        for inline in [false, true] {
            for nullable in [false, true] {
                let dt = if binary {
                    DataType::BinaryView
                } else {
                    DataType::Utf8View
                };
                let schema = Arc::new(Schema::new(vec![Field::new("v", dt, true)]));
                let batches = (0..8)
                    .map(|b| {
                        let strings = (0..1030)
                            .map(|r| {
                                if nullable && b % 2 == 0 && r % 7 == 0 {
                                    None
                                } else if inline || r % 5 == 0 {
                                    Some(format!("b{b}r{r}"))
                                } else {
                                    Some(format!("batch-{b}-row-{r}-long-view-payload"))
                                }
                            })
                            .collect::<Vec<_>>();
                        let array: ArrayRef = if binary {
                            Arc::new(BinaryViewArray::from_iter(
                                strings.iter().map(|s| s.as_deref().map(str::as_bytes)),
                            ))
                        } else {
                            Arc::new(StringViewArray::from_iter(
                                strings.iter().map(|s| s.as_deref()),
                            ))
                        };
                        RecordBatch::try_new(
                            Arc::clone(&schema),
                            vec![array.slice(3, 1025)],
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let plans = build_byte_view_plans(
                    &schema,
                    &batches,
                    None,
                    &[false],
                    true,
                    &memory,
                    CooperativeBudget::default(),
                    &mut Instant::now(),
                )
                .await?
                .unwrap();
                assert!(
                    matches!(&plans[0], Some(ByteViewColumnPlan::InlineOnly { .. }))
                        == inline
                );
                let arrays = batches
                    .iter()
                    .map(|b| b.column(0).as_ref())
                    .collect::<Vec<_>>();
                let mut bucket = BatchBucketPlan::new(8, 8193);
                for count in [0, 1, 63, 64, 8193] {
                    let rows = (0..count)
                        .map(|i| RowRef::new((i * 7 % 8) as u32, (i * 997 % 1025) as u32))
                        .collect::<Vec<_>>();
                    bucket.build(8, &rows);
                    let expected = interleave(
                        &arrays,
                        &rows.iter().map(GatherIndex::coords).collect::<Vec<_>>(),
                    )?;
                    let actual = columns_from_rows(
                        &batches,
                        &rows,
                        |_| None,
                        true,
                        Some(&plans),
                        Some(&bucket),
                        None,
                    )?;
                    actual[0].to_data().validate_full()?;
                    assert_eq!(actual[0].to_data(), expected.to_data());
                }
            }
        }
    }
    Ok(())
}
#[test]
fn row_gather_lazily_remaps_sparse_fallback_columns() -> Result<()> {
    use datafusion::arrow::array::StringArray;
    let schema = Arc::new(Schema::new(vec![
        Field::new("omitted", DataType::Int32, true),
        Field::new("text", DataType::Utf8, false),
        Field::new("number", DataType::UInt32, false),
    ]));
    let batches = (0..100)
        .map(|b| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    new_null_array(&DataType::Int32, 2),
                    Arc::new(StringArray::from(vec![format!("{b}a"), format!("{b}b")])),
                    Arc::new(UInt32Array::from(vec![b * 2, b * 2 + 1])),
                ],
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let rows = [RowRef::new(97, 1), RowRef::new(2, 0), RowRef::new(97, 0)];
    let result = columns_from_rows(
        &batches,
        &rows,
        |c| {
            (c == 0).then(|| PlaceholderArray {
                array: new_null_array(&DataType::Int32, rows.len()),
                reused_shared_buffer: false,
            })
        },
        false,
        None,
        None,
        None,
    )?;
    let indices = rows.iter().map(GatherIndex::coords).collect::<Vec<_>>();
    for (c, array) in result.iter().enumerate() {
        let source = batches
            .iter()
            .map(|b| b.column(c).as_ref())
            .collect::<Vec<_>>();
        assert_eq!(array.to_data(), interleave(&source, &indices)?.to_data());
    }
    Ok(())
}

#[test]
fn placeholder_memory_accounting_skips_reused_shared_buffer_only() -> Result<()> {
    let len = 32usize;
    let rows: Vec<_> = (0..len).map(|row| RowRef::new(0, row as u32)).collect();
    let zero_buf = Buffer::from_vec(vec![0_u128; len]);

    // Reusing caller-reserved `zero_buf` charges 0 additional bytes to `retained`.
    let non_null_fields = vec![
        Field::new("i8", DataType::Int8, false),
        Field::new("view", DataType::Utf8View, false),
    ];
    let non_null_batch =
        RecordBatch::new_empty(Arc::new(Schema::new(non_null_fields.clone())));
    let zero_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let zero_mem = MemoryConsumer::new("shared-placeholder").register(&zero_pool);
    let shared = columns_from_rows(
        std::slice::from_ref(&non_null_batch),
        &rows,
        |col| placeholder_array(Some(&zero_buf), &non_null_fields[col], len),
        false,
        None,
        None,
        Some(&zero_mem),
    )?;
    assert_eq!(shared.len(), 2);
    assert_eq!(zero_pool.reserved(), 0);

    // Local tail buffers (`zero_buf = None`) must still be charged to `retained`.
    assert!(matches!(
        columns_from_rows(
            std::slice::from_ref(&non_null_batch),
            &rows,
            |col| placeholder_array(None, &non_null_fields[col], len),
            false,
            None,
            None,
            Some(&zero_mem),
        ),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(zero_pool.reserved(), 0);

    // Nullable `new_null_array` placeholders must still be charged to `retained`.
    let nullable_fields = vec![Field::new("opt", DataType::Int8, true)];
    let nullable_batch =
        RecordBatch::new_empty(Arc::new(Schema::new(nullable_fields.clone())));
    assert!(matches!(
        columns_from_rows(
            std::slice::from_ref(&nullable_batch),
            &rows,
            |col| placeholder_array(Some(&zero_buf), &nullable_fields[col], len),
            false,
            None,
            None,
            Some(&zero_mem),
        ),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(zero_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn columns_from_rows_does_not_double_charge_shared_byte_view_buffers() -> Result<()>
{
    let schema = Arc::new(Schema::new(vec![Field::new(
        "v",
        DataType::Utf8View,
        false,
    )]));
    let make_batch = |ch: &str| -> Result<RecordBatch> {
        let payload = ch.repeat(64 * 1024);
        let arr: StringViewArray = (0..16).map(|_| Some(payload.as_str())).collect();
        Ok(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(arr)],
        )?)
    };
    let batches = vec![make_batch("a")?, make_batch("b")?];
    // 128 rows × 64 KiB = 8 MiB >> copy_limit, so share_views=true and
    // share_views=false (copy_limit fallback) both share the multi-MB source buffers.
    let rows: Vec<_> = (0..4)
        .flat_map(|_| (0..2).flat_map(|b| (0..16).map(move |r| RowRef::new(b, r))))
        .collect();
    let plan_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
    let plan_mem = MemoryConsumer::new("view-plan").register(&plan_pool);
    let plans = build_byte_view_plans(
        &schema,
        &batches,
        None,
        &[false],
        true,
        &plan_mem,
        CooperativeBudget::default(),
        &mut Instant::now(),
    )
    .await?
    .expect("shared plan");
    let mut bucket = BatchBucketPlan::new(2, rows.len());
    bucket.build(2, &rows);

    // 8 KiB fits the 128-row views buffer (~2 KiB) but is << multi-MB source buffers.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024));
    let mem = MemoryConsumer::new("shared-views-charge").register(&pool);
    for (share, vp, bp) in [
        (true, None, None),
        (true, Some(plans.as_slice()), Some(&bucket)),
        (false, None, None),
    ] {
        let out =
            columns_from_rows(&batches, &rows, |_| None, share, vp, bp, Some(&mem))?;
        assert_eq!((out[0].len(), pool.reserved()), (rows.len(), 0));
    }

    // Views buffer (~2 KiB) and freshly compacted buffers (~128 KiB) remain charged.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512));
    let tiny_mem = MemoryConsumer::new("tiny-views").register(&tiny_pool);
    let compact_pair = [RowRef::new(0, 0), RowRef::new(1, 0)];
    for (slice, share, limit_mem) in [
        (rows.as_slice(), true, &tiny_mem),
        (&compact_pair[..], false, &mem),
    ] {
        assert!(matches!(
            columns_from_rows(
                &batches,
                slice,
                |_| None,
                share,
                None,
                None,
                Some(limit_mem)
            ),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
    }
    drop((plans, plan_mem));
    assert_eq!(
        (plan_pool.reserved(), tiny_pool.reserved(), pool.reserved()),
        (0, 0, 0)
    );
    Ok(())
}

#[tokio::test]
async fn planned_bounded_byte_view_gather_compacts_at_and_above_64kib() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8View, true)]));
    let plan_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let plan_mem = MemoryConsumer::new("bounded-plan-64kib").register(&plan_pool);

    // Cover both <= 64 KiB (formerly ByteViewColumnPlan::Shared) and just above
    // 64 KiB (where subtracting a 64 KiB threshold left too small a copy_limit).
    for (label, rows_per_batch, gather_rows) in [
        ("under_64kib", 150usize, 64usize),
        ("above_64kib", 450usize, 450usize),
    ] {
        let batches: Vec<RecordBatch> = (0..2)
            .map(|b| {
                let col: StringViewArray = (0..rows_per_batch)
                    .map(|r| {
                        Some(format!("{label}-b{b}-r{r:04}-0123456789abcdef0123456789"))
                    })
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(col) as ArrayRef])
            })
            .collect::<std::result::Result<_, _>>()?;
        let src_buf_bytes: usize = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap()
                    .data_buffers()
                    .iter()
            })
            .map(Buffer::capacity)
            .sum();
        if label == "under_64kib" {
            assert!(src_buf_bytes < 64 * 1024, "got {src_buf_bytes}");
        } else {
            assert!(
                src_buf_bytes > 64 * 1024 && src_buf_bytes <= 128 * 1024,
                "got {src_buf_bytes}"
            );
        }

        let plans = build_byte_view_plans(
            schema.as_ref(),
            &batches,
            None,
            &[false],
            false,
            &plan_mem,
            CooperativeBudget::default(),
            &mut Instant::now(),
        )
        .await?
        .expect("bounded plans expected");
        assert!(
            matches!(
                plans[0],
                Some(ByteViewColumnPlan::Compact { copy_limit, .. })
                    if copy_limit == src_buf_bytes / 2
            ),
            "{label}: expected Compact with copy_limit = src_buf_bytes / 2"
        );

        let sparse_rows: Vec<RowRef> = (0..gather_rows)
            .map(|i| RowRef::new((i % 2) as u32, (i / 2) as u32))
            .collect();
        let mut bucket = BatchBucketPlan::new(2, sparse_rows.len());
        bucket.build(2, &sparse_rows);
        for bp in [None, Some(&bucket)] {
            let out = columns_from_rows(
                &batches,
                &sparse_rows,
                |_| None,
                false,
                Some(plans.as_slice()),
                bp,
                None,
            )?;
            let sv = out[0].as_any().downcast_ref::<StringViewArray>().unwrap();
            sv.to_data().validate_full()?;
            let live_bytes: usize = (0..sv.len()).map(|i| sv.value(i).len()).sum();
            if label == "above_64kib" {
                // Live bytes exceed the old `(src - 64 KiB) / 2` limit while
                // staying below the true `src / 2` limit.
                assert!(live_bytes > (src_buf_bytes - 64 * 1024) / 2);
                assert!(live_bytes < src_buf_bytes / 2);
            }
            let out_buf_bytes: usize =
                sv.data_buffers().iter().map(Buffer::capacity).sum();
            assert!(
                out_buf_bytes <= live_bytes * 2,
                "{label}: out_buf_bytes={out_buf_bytes} exceeded 2x live_bytes={live_bytes} (src={src_buf_bytes})"
            );
        }
    }
    drop(plan_mem);
    assert_eq!(plan_pool.reserved(), 0);
    Ok(())
}

#[test]
fn gather_boolean_bucketed_and_single_match_arrow_with_independent_slice_offsets()
-> Result<()> {
    use datafusion::arrow::array::BooleanArray;
    use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};
    use datafusion::arrow::compute::interleave;

    // Independent non-byte-aligned value/null slice offsets with set value bits under NULLs.
    let arr0 = BooleanArray::new(
        BooleanBuffer::from(vec![
            true, false, true, true, true, false, true, false, true, true, false, true,
            false, true, true, false, true, false, true, true,
        ])
        .slice(3, 12),
        Some(NullBuffer::new(
            BooleanBuffer::from(vec![
                true, true, false, true, false, true, true, false, true, true, true,
                false, true, false, true, true, true, true, false, true,
            ])
            .slice(5, 12),
        )),
    );
    let arr1 = BooleanArray::new(
        BooleanBuffer::from(vec![
            false, true, false, true, true, false, false, true, true, false, true, true,
            false, true, false,
        ])
        .slice(2, 12),
        None,
    );
    let schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Boolean, true)]));
    let b0 = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(arr0)])?;
    let b1 = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(arr1)])?;
    let batches = [b0.clone(), b1];

    let check = |src: &[RecordBatch],
                 rows: &[RowRef],
                 bucket: Option<&BatchBucketPlan>,
                 expect_no_nulls: bool|
     -> Result<()> {
        let out = columns_from_rows(src, rows, |_| None, false, None, bucket, None)?;
        let got = out[0].as_any().downcast_ref::<BooleanArray>().unwrap();
        got.to_data().validate_full()?;
        if expect_no_nulls {
            assert!(got.nulls().is_none());
        }
        let cols: Vec<&dyn Array> = src.iter().map(|b| b.column(0).as_ref()).collect();
        let coords: Vec<_> = rows
            .iter()
            .map(|r| (r.batch_idx as usize, r.row_idx as usize))
            .collect();
        let exp = interleave(&cols, &coords)?;
        assert_eq!(got, exp.as_any().downcast_ref::<BooleanArray>().unwrap());
        Ok(())
    };

    let valid_b0: Vec<u32> = (0..12u32)
        .filter(|&i| !b0.column(0).is_null(i as usize))
        .collect();
    for len in [0usize, 7, 8, 9, 65] {
        for all_valid in [false, true] {
            let rows: Vec<_> = (0..len)
                .map(|i| {
                    if all_valid {
                        // Mix valid rows from nullable `b0` with non-nullable `b1`.
                        if i % 2 == 0 {
                            RowRef::new(0, valid_b0[i % valid_b0.len()])
                        } else {
                            RowRef::new(1, ((i * 5 + 1) % 12) as u32)
                        }
                    } else {
                        RowRef::new((i % 2) as u32, ((i * 3 + 2) % 12) as u32)
                    }
                })
                .collect();
            let mut bucket = BatchBucketPlan::new(2, rows.len());
            bucket.build(2, &rows);
            check(&batches, &rows, Some(&bucket), all_valid || len == 0)?;
        }
        let single_rows: Vec<_> = (0..len)
            .map(|i| RowRef::new(0, ((i * 7 + 1) % 12) as u32))
            .collect();
        check(std::slice::from_ref(&b0), &single_rows, None, len == 0)?;
    }
    Ok(())
}
