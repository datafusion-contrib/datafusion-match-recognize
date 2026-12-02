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

use super::*;
use crate::gather::ScratchReservation;
use datafusion::arrow::array::{DictionaryArray, PrimitiveArray};
use datafusion::arrow::datatypes::{DataType, Field, Int8Type, Int32Type};
use datafusion::common::DataFusionError;
use datafusion::execution::memory_pool::{
    FairSpillPool, GreedyMemoryPool, MemoryConsumer, MemoryPool,
};
use datafusion::physical_expr::expressions::Column;
use std::sync::Arc;

#[test]
fn equal_keys_sort_by_row_ref_in_both_scratch_paths() {
    let earlier = RowRef::new(0, 1);
    let later = RowRef::new(1, 0);
    let mut scratch = Vec::new();
    let mut rows = [later, earlier];
    let outcome = sort_single_scratch(&mut rows, &mut scratch, |_| 0);
    assert_eq!(outcome, SortOutcome::Sorted);
    assert_eq!(rows, [earlier, later]);

    rows = [later, earlier];
    let outcome = sort_scratch(&mut rows, &mut scratch, extract_single(|_| 0));
    assert_eq!(outcome, SortOutcome::Sorted);
    assert_eq!(rows, [earlier, later]);
}

#[test]
fn nullable_decimal128_breaks_ties_by_row_ref_in_u192_scratch() -> Result<()> {
    let schema = Schema::new(vec![Field::new("d", DataType::Decimal128(38, 10), true)]);
    let order = PhysicalSortExpr::new(
        Arc::new(Column::new("d", 0)),
        SortOptions {
            descending: false,
            nulls_first: true,
        },
    );
    let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
    let col =
        Arc::new(Decimal128Array::from(vec![Some(10), None, Some(10), None])) as ArrayRef;
    let columns = vec![vec![col]];
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = MemoryConsumer::new("d128").register(&pool);
    sorter.reserve_small(4, true, &memory)?;
    assert_eq!(
        sorter.scratch_allocated_bytes(),
        4 * size_of::<([u64; 3], RowRef)>()
    );
    assert_eq!(memory.size(), sorter.scratch_allocated_bytes());
    let mut rows = [
        RowRef::new(0, 3),
        RowRef::new(0, 1),
        RowRef::new(0, 2),
        RowRef::new(0, 0),
    ];
    assert_eq!(
        sorter.sort_partition_prepared(&mut rows, &columns, true, Some(&memory))?,
        SortOutcome::Sorted
    );
    assert_eq!(
        rows,
        [
            RowRef::new(0, 1),
            RowRef::new(0, 3),
            RowRef::new(0, 0),
            RowRef::new(0, 2),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn small_group_handle_preparation_yields_across_input_batches() -> Result<()> {
    let schema = Schema::new(vec![Field::new("key", DataType::Int32, false)]);
    let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
    let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
    let columns: Vec<_> = (0..17)
        .rev()
        .map(|key| {
            vec![Arc::new(PrimitiveArray::<Int32Type>::from(vec![key])) as ArrayRef]
        })
        .collect();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = MemoryConsumer::new("small group handles").register(&pool);
    let budget = CooperativeBudget {
        rows_per_quantum: 4,
        poll_time_slice: None,
        yield_every_quantum: true,
    };
    let mut clock = Instant::now();
    {
        let mut preparing = Box::pin(sorter.prepare_columns(
            &columns,
            Some(&memory),
            Some((budget, &mut clock)),
        ));
        for _ in 0..columns.len() / budget.rows_per_quantum {
            assert!(futures::poll!(preparing.as_mut()).is_pending());
        }
        preparing.await?;
    }
    assert_eq!(memory.size(), sorter.scratch_allocated_bytes());
    let mut rows = [RowRef::new(0, 0), RowRef::new(16, 0)];
    sorter.reserve_small(rows.len(), false, &memory)?;
    sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory))?;
    assert_eq!(rows, [RowRef::new(16, 0), RowRef::new(0, 0)]);
    Ok(())
}

#[test]
fn missing_planned_order_column_returns_error() -> Result<()> {
    for (data_type, any_nulls) in [
        (DataType::Int32, false),
        (DataType::Decimal128(10, 2), false),
        (DataType::Decimal128(10, 2), true),
        (DataType::Utf8, false),
    ] {
        let schema = Schema::new(vec![Field::new("key", data_type, true)]);
        let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
        let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
        let mut rows = [RowRef::new(0, 0), RowRef::new(0, 1)];
        let err = sorter
            .sort_partition(&mut rows, &[vec![]], any_nulls)
            .unwrap_err();
        assert!(
            err.to_string().contains("missing ORDER BY column 0"),
            "{err}"
        );
    }
    Ok(())
}

#[test]
fn ordered_byte_keys_need_a_live_scratch_reservation() -> Result<()> {
    let schema = Schema::new(vec![Field::new("key", DataType::Utf8, false)]);
    let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
    let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
    let columns = vec![vec![Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef]];
    let mut rows = [RowRef::new(0, 0), RowRef::new(0, 1)];
    let peak = rows.len() * size_of::<(Option<&[u8]>, RowRef)>();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(peak));
    let memory = MemoryConsumer::new("byte sort").register(&pool);
    memory.try_grow(1)?;
    assert!(matches!(
        sorter.reserve_small(rows.len(), false, &memory),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    memory.free();
    sorter.reserve_small(rows.len(), false, &memory)?;
    assert_eq!(pool.reserved(), peak);
    assert_eq!(
        sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory))?,
        SortOutcome::SkippedAlreadyOrdered
    );
    assert_eq!(memory.size(), sorter.scratch_allocated_bytes());
    drop(sorter);
    // The caller owns all admitted sorter scratch, as for fixed-width keys.
    memory.free();
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn byte_sort_scratch_respects_spillable_fair_pool_headroom() -> Result<()> {
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["b", "a"])),
        Arc::new(LargeStringArray::from(vec!["b", "a"])),
        Arc::new(StringViewArray::from(vec!["b", "a"])),
        Arc::new(BinaryArray::from_vec(vec![b"b", b"a"])),
        Arc::new(LargeBinaryArray::from_vec(vec![b"b", b"a"])),
        Arc::new(BinaryViewArray::from_iter_values([b"b", b"a"])),
    ];
    let peak = 2 * size_of::<(Option<&[u8]>, RowRef)>();
    for column in arrays {
        let schema =
            Schema::new(vec![Field::new("key", column.data_type().clone(), false)]);
        let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
        let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(peak + 7));
        let memory = MemoryConsumer::new("spillable byte sort")
            .with_can_spill(true)
            .register(&pool);
        memory.try_grow(8)?;
        assert!(matches!(
            sorter.reserve_small(2, false, &memory),
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(memory.size(), 8);
        assert_eq!(sorter.scratch_allocated_bytes(), 0);

        memory.shrink(1);
        sorter.reserve_small(2, false, &memory)?;
        sorter.reserve_small(2, false, &memory)?;
        assert_eq!(sorter.scratch_allocated_bytes(), peak);
        assert_eq!(memory.size(), peak + 7);
        let mut rows = [RowRef::new(0, 0), RowRef::new(0, 1)];
        let columns = vec![vec![column]];
        assert_eq!(
            sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory))?,
            SortOutcome::Sorted
        );
        assert_eq!(rows, [RowRef::new(0, 1), RowRef::new(0, 0)]);
        assert_eq!(memory.size(), peak + 7);
        drop(sorter);
        memory.shrink(peak);
        assert_eq!(memory.size(), 7);
        drop(memory);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn row_format_scratch_respects_spillable_fair_pool_headroom() -> Result<()> {
    let schema = Schema::new(vec![Field::new("key", DataType::Utf8, false)]);
    let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
    let mut sorter = PartitionSorter::try_new(&[order.clone(), order], &schema)?;
    assert!(sorter.uses_row_format());
    let column =
        Arc::new(StringArray::from(vec!["z".repeat(4096), "a".into()])) as ArrayRef;
    let columns = vec![vec![Arc::clone(&column), column]];
    let template = [RowRef::new(0, 0), RowRef::new(0, 1)];
    let gathered = crate::gather::columns(1, 2, &mut [(0, 0), (0, 1)], |b, c| {
        columns[b][c].as_ref()
    })?;
    let gathered_bytes: usize = gathered.iter().map(|a| a.get_array_memory_size()).sum();
    let converter = RowConverter::new(vec![SortField::new(DataType::Utf8); 2])?;
    let peak = gathered_bytes + converter.convert_columns(&gathered)?.size();
    drop(gathered);
    let limit = peak * 4;
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
    let memory = MemoryConsumer::new("spillable row format")
        .with_can_spill(true)
        .register(&pool);
    memory.try_grow(7)?;
    sorter.reserve_small(template.len(), false, &memory)?;
    let retained = memory.size();
    let pressure = limit - retained - (peak - 1);
    memory.try_grow(pressure)?;
    let mut rows = template;
    assert!(matches!(
        sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory)),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(rows, template);
    assert_eq!(memory.size(), retained + pressure);
    assert_eq!(pool.reserved(), retained + pressure);
    memory.shrink(pressure);
    assert_eq!(
        sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory))?,
        SortOutcome::Sorted
    );
    assert_eq!(rows, [RowRef::new(0, 1), RowRef::new(0, 0)]);
    assert_eq!(memory.size(), retained);
    assert_eq!(
        sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory))?,
        SortOutcome::SkippedAlreadyOrdered
    );
    assert_eq!(memory.size(), retained);
    let scratch_bytes = sorter.scratch_allocated_bytes();
    drop(sorter);
    memory.shrink(scratch_bytes);
    assert_eq!(memory.size(), 7);
    drop(memory);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn skewed_string_keys_exhaust_pool_after_gather() -> Result<()> {
    let large = "z".repeat(8192);
    let mut values = vec!["a"; 1024];
    values.extend([large.as_str(), large.as_str()]);
    let column = Arc::new(StringArray::from(values)) as ArrayRef;
    let columns = vec![vec![column]; 3];
    let mut rows = [RowRef::new(2, 1024), RowRef::new(2, 1025)];
    let converter = RowConverter::new(vec![SortField::new(DataType::Utf8)])?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
    let memory = MemoryConsumer::new("skewed string gather").register(&pool);
    let mut indices = Vec::new();
    let result = sort_with_row_converter(
        &mut rows,
        &columns,
        &converter,
        &mut indices,
        &mut Vec::new(),
        Some(&memory),
    );
    assert!(matches!(
        result,
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    // Gathering remaps the selected source before charging the actual arrays.
    assert_eq!(indices, [(0, 1024), (0, 1025)]);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn gather_compacts_untouched_dictionaries_even_for_dense_selections() -> Result<()> {
    use datafusion::arrow::array::{AsArray, Int32Array};

    let dictionary = |value: &str| -> Result<ArrayRef> {
        Ok(Arc::new(DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0; 4]),
            Arc::new(StringArray::from(vec![value])),
        )?))
    };
    let columns = vec![
        vec![dictionary(&"x".repeat(1024 * 1024))?],
        vec![dictionary("a")?],
    ];
    let rows = [RowRef::new(1, 0), RowRef::new(1, 1)];
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = MemoryConsumer::new("only touched dictionaries").register(&pool);
    let mut scratch = ScratchReservation::new(&memory);
    let gathered = bounded::gather(&rows, &columns, &mut scratch)?;
    assert_eq!(
        gathered.0[0][0].as_dictionary::<Int32Type>().values().len(),
        1
    );
    assert_eq!(memory.size(), gathered.size());
    drop(gathered);
    drop(scratch);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn row_format_admits_gathered_and_encoded_keys_together() -> Result<()> {
    let schema = Schema::new(vec![Field::new("key", DataType::Utf8, false)]);
    let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
    let mut sorter = PartitionSorter::try_new(&[order.clone(), order], &schema)?;
    let long_key = "z".repeat(4096);
    let column = Arc::new(StringArray::from(vec![long_key.as_str(), "a"])) as ArrayRef;
    let columns = vec![vec![Arc::clone(&column), column]];
    let mut rows = [RowRef::new(0, 0), RowRef::new(0, 1)];
    let gathered = crate::gather::columns(1, 2, &mut [(0, 0), (0, 1)], |batch, col| {
        columns[batch][col].as_ref()
    })?;
    let gathered_bytes: usize =
        gathered.iter().map(|col| col.get_array_memory_size()).sum();
    let converter = RowConverter::new(vec![SortField::new(DataType::Utf8); 2])?;
    let peak = gathered_bytes + converter.convert_columns(&gathered)?.size();
    drop(gathered);
    let pool_size = peak * 4;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
    let memory = MemoryConsumer::new("row format sort").register(&pool);
    sorter.reserve_small(rows.len(), false, &memory)?;
    let retained = memory.size();
    let pressure = MemoryConsumer::new("pool pressure").register(&pool);
    // Leave enough room for either representation alone.
    pressure.try_grow(pool_size - retained - (peak - 1))?;
    assert!(matches!(
        sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory)),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(rows, [RowRef::new(0, 0), RowRef::new(0, 1)]);
    assert_eq!(pool.reserved(), retained + pressure.size());
    pressure.free();
    assert_eq!(
        sorter.sort_partition_prepared(&mut rows, &columns, false, Some(&memory))?,
        SortOutcome::Sorted
    );
    assert_eq!(rows, [RowRef::new(0, 1), RowRef::new(0, 0)]);
    assert_eq!(pool.reserved(), retained);
    Ok(())
}

#[tokio::test]
async fn dictionary_row_format_charges_expanded_values_after_conversion() -> Result<()> {
    use datafusion::arrow::array::Int32Array;

    let long_value = "z".repeat(4096);
    let values = Arc::new(StringArray::from(vec![long_value.as_str(), "a"])) as ArrayRef;
    let mut key_vec = vec![0_i32; 63];
    key_vec.push(1);
    let keys = Int32Array::from(key_vec);
    let dict = Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values)?) as ArrayRef;
    let gathered_bytes = dict.get_array_memory_size();

    let dict_type =
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let columns = vec![vec![Arc::clone(&dict)]];
    let rows_template: Vec<RowRef> = (0..64_u32).map(|r| RowRef::new(0, r)).collect();

    let tight_limit = gathered_bytes * 4;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(tight_limit));
    let memory = MemoryConsumer::new("dict row format").register(&pool);

    let converter = RowConverter::new(vec![SortField::new(dict_type.clone())])?;
    let encoded = converter.convert_columns(std::slice::from_ref(&dict))?;
    assert!(encoded.size() > gathered_bytes * 16);
    let mut rows = rows_template.clone();
    let mut indices = Vec::new();
    let mut perm = Vec::new();
    assert!(matches!(
        sort_with_row_converter(
            &mut rows,
            &columns,
            &converter,
            &mut indices,
            &mut perm,
            Some(&memory),
        ),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(pool.reserved(), 0);

    let mut rows = rows_template.clone();
    assert!(matches!(
        bounded::sort(
            &mut rows,
            vec![SortField::new(dict_type.clone())],
            |chunk, scratch| bounded::gather(chunk, &columns, scratch),
            CooperativeBudget::default(),
            &mut Instant::now(),
            &memory,
        )
        .await,
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(pool.reserved(), 0);

    let generous_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
    let generous_mem = MemoryConsumer::new("dict row format ok").register(&generous_pool);
    let mut rows = rows_template.clone();
    assert_eq!(
        sort_with_row_converter(
            &mut rows,
            &columns,
            &converter,
            &mut indices,
            &mut perm,
            Some(&generous_mem),
        )?,
        SortOutcome::Sorted
    );
    assert_eq!(rows[0], RowRef::new(0, 63));
    assert_eq!(generous_pool.reserved(), 0);

    let mut rows = rows_template;
    assert_eq!(
        bounded::sort(
            &mut rows,
            vec![SortField::new(dict_type)],
            |chunk, scratch| bounded::gather(chunk, &columns, scratch),
            CooperativeBudget::default(),
            &mut Instant::now(),
            &generous_mem,
        )
        .await?,
        SortOutcome::Sorted
    );
    assert_eq!(rows[0], RowRef::new(0, 63));
    assert_eq!(generous_pool.reserved(), 0);
    Ok(())
}

#[test]
fn equal_byte_keys_break_ties_by_row_ref() -> Result<()> {
    let utf8_batch0 = Arc::new(StringArray::from(vec![
        Some("same"),
        Some("same"),
        None,
        None,
    ])) as ArrayRef;
    let utf8_batch1 = Arc::new(StringArray::from(vec![Some("same")])) as ArrayRef;
    let bin_batch0 = Arc::new(BinaryArray::from(vec![
        Some(b"same".as_slice()),
        Some(b"same".as_slice()),
        None,
        None,
    ])) as ArrayRef;
    let bin_batch1 =
        Arc::new(BinaryArray::from(vec![Some(b"same".as_slice())])) as ArrayRef;

    let cases = [
        (
            DataType::Utf8,
            SingleColumnKind::Utf8,
            [vec![utf8_batch0], vec![utf8_batch1]],
        ),
        (
            DataType::Binary,
            SingleColumnKind::Binary,
            [vec![bin_batch0], vec![bin_batch1]],
        ),
    ];

    for (data_type, expected_kind, columns) in cases {
        let schema = Schema::new(vec![Field::new("k", data_type, true)]);
        for descending in [false, true] {
            let order = PhysicalSortExpr::new(
                Arc::new(Column::new("k", 0)),
                SortOptions {
                    descending,
                    nulls_first: true,
                },
            );
            let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
            assert!(matches!(
                sorter.strategy,
                SortStrategy::SingleColumn { kind, .. } if kind == expected_kind
            ));

            // Same-batch equal keys with out-of-order RowRefs must sort.
            let mut pair = [RowRef::new(0, 1), RowRef::new(0, 0)];
            assert_eq!(
                sorter.sort_partition(&mut pair, &columns, true)?,
                SortOutcome::Sorted
            );
            assert_eq!(pair, [RowRef::new(0, 0), RowRef::new(0, 1)]);

            // Already ordered equal keys still fast-skip.
            assert_eq!(
                sorter.sort_partition(&mut pair, &columns, true)?,
                SortOutcome::SkippedAlreadyOrdered
            );
            assert_eq!(pair, [RowRef::new(0, 0), RowRef::new(0, 1)]);

            // Cross-batch equal values and equal nulls break ties by ascending RowRef.
            let mut rows = [
                RowRef::new(0, 3),
                RowRef::new(0, 2),
                RowRef::new(1, 0),
                RowRef::new(0, 1),
                RowRef::new(0, 0),
            ];
            assert_eq!(
                sorter.sort_partition(&mut rows, &columns, true)?,
                SortOutcome::Sorted
            );
            assert_eq!(
                rows,
                [
                    RowRef::new(0, 2),
                    RowRef::new(0, 3),
                    RowRef::new(0, 0),
                    RowRef::new(0, 1),
                    RowRef::new(1, 0),
                ]
            );
            assert_eq!(
                sorter.sort_partition(&mut rows, &columns, true)?,
                SortOutcome::SkippedAlreadyOrdered
            );
        }
    }
    Ok(())
}

#[test]
fn equal_row_format_keys_break_ties_by_row_ref() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("k0", DataType::Utf8, true),
        Field::new("k1", DataType::Utf8, true),
    ]);
    let col0_b0 = Arc::new(StringArray::from(vec![
        Some("same"),
        Some("same"),
        None,
        None,
    ])) as ArrayRef;
    let col1_b0 = Arc::new(StringArray::from(vec![
        Some("tie"),
        Some("tie"),
        None,
        None,
    ])) as ArrayRef;
    let col0_b1 = Arc::new(StringArray::from(vec![Some("same")])) as ArrayRef;
    let col1_b1 = Arc::new(StringArray::from(vec![Some("tie")])) as ArrayRef;
    let columns = [vec![col0_b0, col1_b0], vec![col0_b1, col1_b1]];

    for descending in [false, true] {
        let options = SortOptions {
            descending,
            nulls_first: true,
        };
        let order = [
            PhysicalSortExpr::new(Arc::new(Column::new("k0", 0)), options),
            PhysicalSortExpr::new(Arc::new(Column::new("k1", 1)), options),
        ];
        let mut sorter = PartitionSorter::try_new(&order, &schema)?;
        assert!(matches!(sorter.strategy, SortStrategy::RowFormat { .. }));

        // Same-batch equal keys with out-of-order RowRefs must sort.
        let mut pair = [RowRef::new(0, 1), RowRef::new(0, 0)];
        assert_eq!(
            sorter.sort_partition(&mut pair, &columns, true)?,
            SortOutcome::Sorted
        );
        assert_eq!(pair, [RowRef::new(0, 0), RowRef::new(0, 1)]);

        // Already ordered equal keys still fast-skip.
        assert_eq!(
            sorter.sort_partition(&mut pair, &columns, true)?,
            SortOutcome::SkippedAlreadyOrdered
        );
        assert_eq!(pair, [RowRef::new(0, 0), RowRef::new(0, 1)]);

        // Cross-batch equal non-nulls and equal nulls break ties by ascending RowRef.
        let mut rows = [
            RowRef::new(0, 3),
            RowRef::new(0, 2),
            RowRef::new(1, 0),
            RowRef::new(0, 1),
            RowRef::new(0, 0),
        ];
        assert_eq!(
            sorter.sort_partition(&mut rows, &columns, true)?,
            SortOutcome::Sorted
        );
        assert_eq!(
            rows,
            [
                RowRef::new(0, 2),
                RowRef::new(0, 3),
                RowRef::new(0, 0),
                RowRef::new(0, 1),
                RowRef::new(1, 0),
            ]
        );
        assert_eq!(
            sorter.sort_partition(&mut rows, &columns, true)?,
            SortOutcome::SkippedAlreadyOrdered
        );
    }
    Ok(())
}

#[test]
fn eight_distinct_nullable_i64_columns_use_full_nullable_sort() -> Result<()> {
    use datafusion::arrow::array::Int64Array;

    for nullable_columns in [1, 8] {
        let mut fields = Vec::with_capacity(8);
        let mut order = Vec::with_capacity(8);
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(8);
        let mut sort_fields = Vec::with_capacity(8);
        for col in 0..8 {
            let name = format!("k{col}");
            let nullable = col < nullable_columns;
            let options = SortOptions {
                descending: col % 2 == 1,
                nulls_first: col % 3 == 0,
            };
            order.push(PhysicalSortExpr::new(
                Arc::new(Column::new(&name, col)),
                options,
            ));
            fields.push(Field::new(name, DataType::Int64, nullable));
            sort_fields.push(SortField::new_with_options(DataType::Int64, options));
            arrays.push(Arc::new(Int64Array::from_iter((0..64).map(|row| {
                (!(nullable && row % (col + 3) == 0))
                    .then_some(((row / (col + 1)) % 5) as i64 - 2)
            }))));
        }
        let columns = vec![arrays];
        let schema = Schema::new(fields);
        let mut sorter = PartitionSorter::try_new(&order, &schema)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let memory = MemoryConsumer::new("full nullable sort").register(&pool);
        sorter
            .prepare_columns(&columns, Some(&memory), None)
            .now_or_never()
            .unwrap()?;
        let SortStrategy::FixedMultiColumn { cols } = &sorter.strategy else {
            panic!("eight fixed columns must use FixedMultiColumn");
        };
        let null_mask = prepared_null_mask(&sorter.prepared_cols, true);
        assert_eq!(null_mask.count_ones() as usize, nullable_columns);
        assert_eq!(
            select_multi_pack_mode(cols, null_mask),
            MultiPackMode::FullNullable
        );
        sorter.reserve_small(64, true, &memory)?;
        assert!(matches!(sorter.scratch, SortScratch::FullNullable(_)));
        let mut rows: Vec<_> = (0..64).rev().map(|row| RowRef::new(0, row)).collect();
        let mut expected = rows.clone();
        sort_with_row_converter(
            &mut expected,
            &columns,
            &RowConverter::new(sort_fields)?,
            &mut Vec::new(),
            &mut Vec::new(),
            None,
        )?;
        sorter.sort_partition_prepared(&mut rows, &columns, true, Some(&memory))?;
        assert_eq!(rows, expected);
        assert_eq!(memory.size(), sorter.scratch_allocated_bytes());
        drop(sorter);
        drop(memory);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn fixed_multi_column_five_to_eight_cols_match_row_format() -> Result<()> {
    use datafusion::arrow::array::{Int32Array, Int64Array};
    use datafusion::arrow::datatypes::Field;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("c0", DataType::Int32, false),
        Field::new("c1", DataType::Int32, true),
        Field::new("c2", DataType::Int64, true),
        Field::new("c3", DataType::Int64, false),
        Field::new("c4", DataType::Int32, false),
        Field::new("c5", DataType::Int64, false),
        Field::new("c6", DataType::Int64, false),
        Field::new("c7", DataType::Int64, false),
    ]));
    let n = 64_usize;
    let b0_cols: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_iter_values((0..n).map(|i| (i % 4) as i32))),
        Arc::new(Int32Array::from_iter(
            (0..n).map(|i| (i % 5 != 0).then_some((i % 7) as i32 - 3)),
        )),
        Arc::new(Int64Array::from_iter(
            (0..n).map(|i| (i % 6 != 0).then_some((i as i64 % 5) - 2)),
        )),
        Arc::new(Int64Array::from_iter_values(
            (0..n).map(|i| ((i * 13) % 11) as i64 - 5),
        )),
        Arc::new(Int32Array::from_iter_values(
            (0..n).map(|i| ((i * 7) % 9) as i32),
        )),
        Arc::new(Int64Array::from_iter_values((0..n).map(|i| (i % 3) as i64))),
        Arc::new(Int64Array::from_iter_values(
            (0..n).map(|i| ((i * 5) % 8) as i64),
        )),
        Arc::new(Int64Array::from_iter_values((0..n).map(|i| i as i64))),
    ];
    let b1_cols: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_iter_values((0..n).map(|i| (i % 4) as i32))),
        Arc::new(Int32Array::from_iter(
            (0..n).map(|i| (i % 4 != 0).then_some(((i * 3) % 7) as i32 - 3)),
        )),
        Arc::new(Int64Array::from_iter(
            (0..n).map(|i| (i % 7 != 0).then_some(((i * 2) as i64 % 5) - 2)),
        )),
        Arc::new(Int64Array::from_iter_values(
            (0..n).map(|i| ((i * 17) % 11) as i64 - 5),
        )),
        Arc::new(Int32Array::from_iter_values(
            (0..n).map(|i| ((i * 11) % 9) as i32),
        )),
        Arc::new(Int64Array::from_iter_values((0..n).map(|i| (i % 3) as i64))),
        Arc::new(Int64Array::from_iter_values(
            (0..n).map(|i| ((i * 9) % 8) as i64),
        )),
        Arc::new(Int64Array::from_iter_values((0..n).map(|i| (n - i) as i64))),
    ];
    let base_rows: Vec<RowRef> = (0..n as u32)
        .flat_map(|r| [RowRef::new(1, r), RowRef::new(0, (n as u32) - 1 - r)])
        .collect();

    let cases: &[(&str, &[usize], MultiPackMode, bool)] = &[
        // 5-col PackedU256 (32 + 33 + 64 + 64 + 32 = 225 <= 256, Q01 shape)
        (
            "5-col PackedU256",
            &[0, 1, 3, 5, 4],
            MultiPackMode::PackedU256,
            true,
        ),
        // 288 encoded bits fit in five words.
        (
            "5-col PackedU320",
            &[3, 5, 6, 7, 0],
            MultiPackMode::PackedU320,
            true,
        ),
        // 417 encoded bits fit in seven words.
        (
            "8-col PackedU448",
            &[0, 1, 3, 4, 5, 6, 7, 3],
            MultiPackMode::PackedU448,
            true,
        ),
        // 321 encoded bits include a nullable 64-bit column.
        (
            "5-col PackedU384",
            &[2, 3, 5, 6, 7],
            MultiPackMode::PackedU384,
            true,
        ),
    ];

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    for &(label, col_ids, expected_mode, large_supported) in cases {
        let order: Vec<PhysicalSortExpr> = col_ids
            .iter()
            .enumerate()
            .map(|(idx, &c)| {
                PhysicalSortExpr::new(
                    Arc::new(Column::new(schema.field(c).name(), c)),
                    SortOptions {
                        descending: idx % 2 == 1,
                        nulls_first: idx % 3 == 0,
                    },
                )
            })
            .collect();
        let ord_columns = vec![
            col_ids
                .iter()
                .map(|&c| Arc::clone(&b0_cols[c]))
                .collect::<Vec<_>>(),
            col_ids
                .iter()
                .map(|&c| Arc::clone(&b1_cols[c]))
                .collect::<Vec<_>>(),
        ];

        // Reference order via Arrow RowConverter
        let converter = RowConverter::new(
            order
                .iter()
                .map(|se| {
                    Ok(SortField::new_with_options(
                        se.expr.data_type(&schema)?,
                        se.options,
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
        )?;
        let mut expected = base_rows.clone();
        sort_with_row_converter(
            &mut expected,
            &ord_columns,
            &converter,
            &mut Vec::new(),
            &mut Vec::new(),
            None,
        )?;

        let mut sorter = PartitionSorter::try_new(&order, &schema)?;
        assert!(
            !sorter.uses_row_format(),
            "{label} must use FixedMultiColumn, not RowFormat"
        );
        let mem = MemoryConsumer::new(label).register(&pool);
        sorter.reserve_small(base_rows.len(), true, &mem)?;

        let mut small = base_rows.clone();
        sorter.sort_partition(&mut small, &ord_columns, true)?;
        assert_eq!(small, expected, "{label}: small sort mismatch");
        let SortStrategy::FixedMultiColumn { cols } = &sorter.strategy else {
            unreachable!()
        };
        let mask = prepared_null_mask(&sorter.prepared_cols, true);
        assert_eq!(
            select_multi_pack_mode(cols, mask),
            expected_mode,
            "{label}: unexpected MultiPackMode"
        );

        let mut large = base_rows.clone();
        let mut clock = Instant::now();
        let outcome = sorter
            .try_sort_large_fixed(
                &mut large,
                &ord_columns,
                true,
                CooperativeBudget::default(),
                &mut clock,
                &mem,
            )
            .await?;
        assert_eq!(outcome.is_some(), large_supported, "{label}: large support");
        if large_supported {
            assert_eq!(large, expected, "{label}: large sort mismatch");
        }
        drop(sorter);
        drop(mem);
        assert_eq!(pool.reserved(), 0, "{label}: leaked memory");
    }
    Ok(())
}

#[tokio::test]
async fn wide_packed_keys_and_sequential_scatter_match_arrow() -> Result<()> {
    use datafusion::arrow::array::{Date32Array, Float64Array, Int32Array, Int64Array};
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let budget = CooperativeBudget {
        rows_per_quantum: 64,
        poll_time_slice: None,
        yield_every_quantum: true,
    };
    let mut cases = (2..=8)
        .map(|n| vec![DataType::Int64; n])
        .collect::<Vec<_>>();
    cases.push(vec![
        DataType::Int32,
        DataType::Date32,
        DataType::Float64,
        DataType::Int64,
    ]);
    cases.push(vec![DataType::Float64; 5]);
    let mut mixed_eight = vec![DataType::Int64; 7];
    mixed_eight.push(DataType::Int32);
    cases.push(mixed_eight);
    for types in cases {
        let schema = Schema::new(
            types
                .iter()
                .enumerate()
                .map(|(c, dt)| Field::new(format!("c{c}"), dt.clone(), true))
                .collect::<Vec<_>>(),
        );
        for nullable in [false, true] {
            for descending in [false, true] {
                for nulls_first in [false, true] {
                    let order = types
                        .iter()
                        .enumerate()
                        .map(|(c, _)| {
                            PhysicalSortExpr::new(
                                Arc::new(Column::new(&format!("c{c}"), c)),
                                SortOptions {
                                    descending: descending ^ (c % 2 == 1),
                                    nulls_first,
                                },
                            )
                        })
                        .collect::<Vec<_>>();
                    let rows_per_batch = 257 + 2 * (types.len() - 1);
                    let columns = (0..2)
                        .map(|b| {
                            types
                                .iter()
                                .enumerate()
                                .map(|(c, dt)| {
                                    let values = (0..260)
                                        .map(|r| {
                                            let v = ((r / 3 + b * 9 + c * 7) % 23) as i64
                                                - 11;
                                            (!(nullable && b == 0 && (r + c) % 7 == 0))
                                                .then_some(v)
                                        })
                                        // Each pair shares its prefix and differs only at
                                        // one suffix column. Its key order must reverse
                                        // RowRef order, including for descending columns.
                                        .chain((1..types.len()).flat_map(|suffix| {
                                            let common = 100 + suffix as i64 * 10;
                                            let (first, second) =
                                                if order[c].options.descending {
                                                    (20, 21)
                                                } else {
                                                    (21, 20)
                                                };
                                            if c == suffix {
                                                [Some(first), Some(second)]
                                            } else {
                                                [Some(common), Some(common)]
                                            }
                                        }))
                                        .collect::<Vec<_>>();
                                    let array: ArrayRef = match dt {
                                        DataType::Int64 => {
                                            Arc::new(Int64Array::from(values))
                                        }
                                        DataType::Int32 => {
                                            Arc::new(Int32Array::from_iter(
                                                values
                                                    .iter()
                                                    .map(|v| v.map(|v| v as i32)),
                                            ))
                                        }
                                        DataType::Date32 => {
                                            Arc::new(Date32Array::from_iter(
                                                values
                                                    .iter()
                                                    .map(|v| v.map(|v| v as i32)),
                                            ))
                                        }
                                        DataType::Float64 => {
                                            Arc::new(Float64Array::from_iter(
                                                values.iter().map(|v| {
                                                    v.map(|v| match v {
                                                        -3 => -0.0,
                                                        -2 => 0.0,
                                                        -1 => f64::NAN,
                                                        0 => f64::from_bits(
                                                            0x7ff8_0000_0000_0042,
                                                        ),
                                                        1 => f64::NEG_INFINITY,
                                                        2 => f64::INFINITY,
                                                        _ => v as f64,
                                                    })
                                                }),
                                            ))
                                        }
                                        _ => unreachable!(),
                                    };
                                    array.slice(3, rows_per_batch)
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    let converter = RowConverter::new(
                        types
                            .iter()
                            .zip(&order)
                            .map(|(dt, se)| {
                                SortField::new_with_options(dt.clone(), se.options)
                            })
                            .collect(),
                    )?;
                    let encoded = columns
                        .iter()
                        .map(|c| converter.convert_columns(c))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let base = (0..2)
                        .flat_map(|b| {
                            (0..rows_per_batch as u32).map(move |r| RowRef::new(b, r))
                        })
                        .collect::<Vec<_>>();
                    let mut expected = base.clone();
                    expected.sort_unstable_by(|a, b| {
                        encoded[a.batch_idx as usize]
                            .row(a.row_idx as usize)
                            .cmp(&encoded[b.batch_idx as usize].row(b.row_idx as usize))
                            .then_with(|| a.cmp(b))
                    });
                    for b in 0..2 {
                        for suffix in 1..types.len() {
                            let first = RowRef::new(b, (257 + 2 * (suffix - 1)) as u32);
                            let second = RowRef::new(b, first.row_idx + 1);
                            assert_eq!(
                                expected
                                    .iter()
                                    .copied()
                                    .filter(|r| *r == first || *r == second)
                                    .collect::<Vec<_>>(),
                                [second, first],
                                "column {suffix} must decide equal-prefix order"
                            );
                        }
                    }
                    let mask = if nullable {
                        (u16::MAX >> (16 - types.len())) as u8
                    } else {
                        0
                    };
                    let bits: usize = types.iter().map(|dt| match dt {
                        DataType::Int32 | DataType::Date32 => 32, _ => 64,
                    } + usize::from(nullable)).sum();
                    let mut sorter = PartitionSorter::try_new(&order, &schema)?;
                    let width = sorter.pre_key_width(mask);
                    assert_eq!(
                        width,
                        match bits {
                            0..=64 => Some(PreKeyWidth::U64),
                            65..=128 => Some(PreKeyWidth::U128),
                            129..=192 => Some(PreKeyWidth::U192),
                            193..=256 => Some(PreKeyWidth::U256),
                            257..=320 => Some(PreKeyWidth::U320),
                            321..=384 => Some(PreKeyWidth::U384),
                            _ => None,
                        }
                    );
                    let memory = MemoryConsumer::new("wide packed").register(&pool);
                    // Prepare actual null masks before sizing scratch.
                    sorter
                        .prepare_columns(&columns, Some(&memory), None)
                        .await?;
                    sorter.reserve_small(base.len(), nullable, &memory)?;
                    let mut small = base.iter().rev().copied().collect::<Vec<_>>();
                    sorter.sort_partition_prepared(
                        &mut small,
                        &columns,
                        nullable,
                        Some(&memory),
                    )?;
                    assert_eq!(small, expected, "{bits} bits small sort");
                    let mut large = base.iter().rev().copied().collect::<Vec<_>>();
                    let outcome = sorter
                        .try_sort_large_fixed(
                            &mut large,
                            &columns,
                            nullable,
                            budget,
                            &mut Instant::now(),
                            &memory,
                        )
                        .await?;
                    assert_eq!(outcome.is_some(), bits <= 512);
                    if outcome.is_some() {
                        assert_eq!(large, expected, "{bits} bits large sort");
                    }
                    macro_rules! scatter {
                        ($w:literal) => {{
                            let mut entries = vec![([0u64; $w], RowRef::new(0, 0)); base.len()];
                            let mut cursors = [0];
                            for (b, cols) in columns.iter().enumerate() {
                                // Nonzero starts exercise sliced input and quantum boundaries.
                                for start in (0..rows_per_batch).step_by(31) {
                                    let gids = vec![0; (rows_per_batch - start).min(31)];
                                    sorter.scatter_batch_packed(cols, b as u32, start, &gids,
                                        &[base.len() as u32], &mut cursors, &mut entries, mask)?;
                                }
                            }
                            assert_eq!(cursors[0], base.len());
                            entries.sort_unstable();
                            assert_eq!(entries.iter().map(|e| e.1).collect::<Vec<_>>(), expected,
                                "{bits} bits sequential scatter");
                        }};
                    }
                    match width {
                        Some(PreKeyWidth::U192) => scatter!(3),
                        Some(PreKeyWidth::U256) => scatter!(4),
                        Some(PreKeyWidth::U320) => scatter!(5),
                        Some(PreKeyWidth::U384) => scatter!(6),
                        _ => {}
                    }
                    drop(sorter);
                    drop(memory);
                    assert_eq!(pool.reserved(), 0);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn decimal128_sequential_prekeys_preserve_null_order_and_ties() -> Result<()> {
    let dt = DataType::Decimal128(38, 10);
    let schema = Schema::new(vec![Field::new("d", dt.clone(), true)]);
    for nullable in [false, true] {
        let values = [i128::MIN + 1, -1, 0, 1, i128::MAX, 0, -1];
        let array: ArrayRef = Arc::new(
            Decimal128Array::from_iter(
                values
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| (!(nullable && i % 3 == 0)).then_some(v)),
            )
            .with_data_type(dt.clone()),
        );
        for descending in [false, true] {
            for nulls_first in [false, true] {
                let options = SortOptions {
                    descending,
                    nulls_first,
                };
                let sorter = PartitionSorter::try_new(
                    &[PhysicalSortExpr::new(
                        Arc::new(Column::new("d", 0)),
                        options,
                    )],
                    &schema,
                )?;
                let mask = u8::from(nullable);
                assert_eq!(
                    sorter.pre_key_width(mask),
                    Some(if nullable {
                        PreKeyWidth::U192
                    } else {
                        PreKeyWidth::U128
                    })
                );
                let converter = RowConverter::new(vec![SortField::new_with_options(
                    dt.clone(),
                    options,
                )])?;
                let encoded = converter.convert_columns(&[Arc::clone(&array)])?;
                let mut expected = (0..values.len())
                    .map(|r| RowRef::new(0, r as u32))
                    .collect::<Vec<_>>();
                expected.sort_unstable_by(|a, b| {
                    encoded
                        .row(a.row_idx as usize)
                        .cmp(&encoded.row(b.row_idx as usize))
                        .then_with(|| a.cmp(b))
                });
                macro_rules! check {
                    ($w:literal, $scatter:ident) => {{
                        let mut entries =
                            vec![([0u64; $w], RowRef::new(0, 0)); values.len()];
                        sorter.$scatter(
                            &[Arc::clone(&array)],
                            0,
                            0,
                            &vec![0; values.len()],
                            &[values.len() as u32],
                            &mut [0],
                            &mut entries,
                            mask,
                        )?;
                        entries.sort_unstable();
                        assert_eq!(
                            entries.iter().map(|e| e.1).collect::<Vec<_>>(),
                            expected
                        );
                    }};
                }
                if nullable {
                    check!(3, scatter_batch_packed);
                } else {
                    check!(2, scatter_batch_u128);
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn narrow_dictionary_sort_keys_span_batches() -> Result<()> {
    let values: Vec<_> = (0..300).rev().map(|i| format!("{i:03}")).collect();
    let cols: Vec<_> = values
        .chunks(100)
        .map(|values| {
            let a: DictionaryArray<Int8Type> =
                values.iter().map(String::as_str).collect();
            vec![Arc::new(a) as ArrayRef]
        })
        .collect();
    let dtype = cols[0][0].data_type().clone();
    let schema = Schema::new(vec![Field::new("key", dtype.clone(), false)]);
    let order = PhysicalSortExpr::new_default(Arc::new(Column::new("key", 0)));
    let mut sorter = PartitionSorter::try_new(&[order], &schema)?;
    let original: Vec<_> = (0..300).map(|i| RowRef::new(i / 100, i % 100)).collect();
    let expected: Vec<_> = original.iter().copied().rev().collect();
    let mut rows = original.clone();
    sorter.sort_partition(&mut rows, &cols, false)?;
    assert_eq!(rows, expected);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let memory = MemoryConsumer::new("narrow dictionary sort").register(&pool);
    let budget = CooperativeBudget {
        rows_per_quantum: 256,
        ..Default::default()
    };
    let mut rows = original;
    let fields = vec![SortField::new(dtype)];
    let gather = |r: &[_], s: &mut ScratchReservation<'_>| bounded::gather(r, &cols, s);
    let mut clock = Instant::now();
    bounded::sort(&mut rows, fields, gather, budget, &mut clock, &memory).await?;
    assert_eq!(rows, expected);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
