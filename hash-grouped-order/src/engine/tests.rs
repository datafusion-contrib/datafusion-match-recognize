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
use crate::sort_partition::PreKeyWidth;
use datafusion::arrow::array::{Int32Array, StringArray};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::row::SortField;
use datafusion::common::ScalarValue;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::expressions::Literal;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

fn test_engine(
    schema: &SchemaRef,
    order_by: Vec<PhysicalSortExpr>,
    needed_columns: Option<Vec<bool>>,
    pool: &Arc<dyn MemoryPool>,
) -> Result<InMemoryGroupedEngine> {
    InMemoryGroupedEngine::try_new(
        Arc::clone(schema),
        vec![Arc::new(Column::new("p", 0))],
        vec![SortOptions::default()],
        order_by,
        GroupEmitOrder::PartitionKeyOrder,
        InputOrderHint::Unsorted,
        None,
        needed_columns,
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        MemoryConsumer::new("grouped order test").register(pool),
    )
}

#[test]
fn ingest_reuses_reserved_row_group_ids() -> Result<()> {
    for (hint, order_by) in [
        (InputOrderHint::Unsorted, vec![]),
        (
            InputOrderHint::Linear,
            vec![PhysicalSortExpr::new_default(Arc::new(Literal::new(
                ScalarValue::Int32(Some(7)),
            )))],
        ),
    ] {
        let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )?;
        let pool_size = 256 * 1024;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
        let mut engine = test_engine(&schema, order_by, None, &pool)?;
        engine.input_order_hint = hint;
        engine.emit_order = GroupEmitOrder::Unordered;
        engine.row_group_ids.reserve(2);
        assert!(matches!(
            engine.ingest_batch(batch.clone())?,
            IngestOutcome::Accepted
        ));

        // The repeated batch shares its array and adds no groups. Its row ID
        // fits in the capacity accounted for by the first ingest.
        let pressure = MemoryConsumer::new("pool pressure").register(&pool);
        // The Linear case evaluates a computed key before discarding it.
        let key_bytes = if hint == InputOrderHint::Linear {
            512
        } else {
            0
        };
        pressure.try_grow(pool_size - pool.reserved() - key_bytes)?;
        assert!(matches!(
            engine.ingest_batch(batch)?,
            IngestOutcome::Accepted
        ));
        assert_eq!(engine.order_columns.capacity(), 0);
        assert_eq!(engine.retained_order_bytes, 0);
    }
    Ok(())
}

#[tokio::test]
async fn two_group_emit_order_reserves_string_keys() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Utf8, false)]));
    let keys = StringArray::from_iter_values(["z".repeat(8192), "a".repeat(4096)]);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(keys)])?;
    let pool_size = 1024 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
    let mut engine = test_engine(&schema, vec![], None, &pool)?;
    assert!(matches!(
        engine.ingest_batch(batch)?,
        IngestOutcome::Accepted
    ));
    engine.emit_groups = vec![0, 1];

    // Leave room for the two sort positions, but not the encoded strings.
    let pressure = MemoryConsumer::new("pool pressure").register(&pool);
    pressure.try_grow(pool_size - pool.reserved() - 1024)?;
    let result = engine
        .build_emit_order(CooperativeBudget::default(), &mut Instant::now())
        .await;
    assert!(matches!(
        result,
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    Ok(())
}

#[test]
fn wide_column_order_charges_batch_vectors_until_spill() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
    let input = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1]))],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
    let mut engine = test_engine(
        &schema,
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new("p", 0))); 32],
        None,
        &pool,
    )?;
    engine.emit_order = GroupEmitOrder::Unordered;
    for _ in 0..33 {
        assert!(matches!(
            engine.ingest_batch(input.clone())?,
            IngestOutcome::Accepted
        ));
    }
    let columns = std::mem::take(&mut engine.order_columns);
    let inner: usize = columns
        .iter()
        .map(|v| v.capacity() * size_of::<ArrayRef>())
        .sum();
    assert_eq!(engine.retained_order_bytes, inner);
    assert_eq!(
        engine.reservation.size() - engine.current_accounted_bytes(),
        columns.capacity() * size_of::<Vec<ArrayRef>>()
    );
    engine.order_columns = columns;
    let pressure = MemoryConsumer::new("pool pressure").register(&pool);
    pressure.try_grow(256 * 1024 - pool.reserved() - (32 * size_of::<ArrayRef>() - 1))?;
    assert!(matches!(
        engine.ingest_batch(input)?,
        IngestOutcome::NeedsSpill { .. }
    ));
    drop(pressure);
    let buffered = engine.take_spill_input()?;
    assert_eq!(engine.current_accounted_bytes(), 0);
    assert_eq!(pool.reserved(), buffered.memory.size());
    drop(buffered);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn computed_order_spill_lease_covers_only_raw_batches() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
    let input = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from_iter_values(0..100))],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
    let mut engine = test_engine(
        &schema,
        vec![PhysicalSortExpr::new_default(Arc::new(Literal::new(
            ScalarValue::Int32(Some(7)),
        )))],
        None,
        &pool,
    )?;
    engine.emit_order = GroupEmitOrder::Unordered;
    let mut raw = RecordBatchMemoryCounter::new();
    for batch in [input.slice(0, 50), input.slice(50, 50)] {
        raw.count_batch_with_array_overhead(&batch);
        assert!(matches!(
            engine.ingest_batch(batch)?,
            IngestOutcome::Accepted
        ));
    }
    assert_eq!(engine.retained_batch_bytes, raw.memory_usage());
    assert!(engine.retained_order_bytes > 0);
    let buffered = engine.take_spill_input()?;
    assert_eq!(engine.retained_batch_bytes, 0);
    assert_eq!(engine.retained_order_bytes, 0);
    assert_eq!(buffered.memory.size(), raw.memory_usage());
    assert_eq!(pool.reserved(), buffered.memory.size());
    drop(buffered);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn prekeyed_csr_matches_sort_across_types_nulls_large_groups_and_tight_pool()
-> Result<()> {
    use datafusion::arrow::array::{Date32Array, Float64Array, Int64Array};
    use datafusion::arrow::datatypes::DataType;

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("d", DataType::Date32, true),
        Field::new("k", DataType::Int64, true),
        Field::new("f", DataType::Float64, true),
        Field::new("seq", DataType::Int32, false),
        Field::new("d_nn", DataType::Date32, false),
        Field::new("k_nn", DataType::Int64, false),
        Field::new("f_nn", DataType::Float64, false),
    ]));
    let make_batches = || -> Result<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        for b in 0..4_i32 {
            let mut p = Vec::new();
            let mut d = Vec::new();
            let mut k = Vec::new();
            let mut f = Vec::new();
            let mut seq = Vec::new();
            let mut d_nn = Vec::new();
            let mut k_nn = Vec::new();
            let mut f_nn = Vec::new();
            for r in 0..250_i32 {
                let row = b * 250 + r;
                // Group 0 (200 rows) spans batches and 16-row sort quanta;
                // groups 1..=80 (10 rows each) fit in one quantum, and 1,000
                // rows give KeyedU64 enough delta over Rows for tight-pool
                // fallback without starving small-group sort scratch.
                p.push(if row % 5 == 0 { 0 } else { (row / 5) % 80 + 1 });
                d.push((row % 7 != 0).then_some(100 - (row % 11)));
                k.push((row % 9 != 0).then_some(i64::from((row * 17) % 13) - 6));
                f.push(match row % 10 {
                    0 => None,
                    1 => Some(f64::NAN),
                    2 => Some(-0.0),
                    3 => Some(0.0),
                    4 => Some(-1.5),
                    _ => Some(f64::from(row % 6)),
                });
                seq.push(row);
                d_nn.push(100 - (row % 11));
                k_nn.push(i64::from((row * 17) % 13) - 6);
                f_nn.push(match row % 6 {
                    0 => f64::NAN,
                    1 => -0.0,
                    2 => 0.0,
                    3 => -1.5,
                    _ => f64::from(row % 5),
                });
            }
            batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(p)),
                    Arc::new(Date32Array::from(d)),
                    Arc::new(Int64Array::from(k)),
                    Arc::new(Float64Array::from(f)),
                    Arc::new(Int32Array::from(seq)),
                    Arc::new(Date32Array::from(d_nn)),
                    Arc::new(Int64Array::from(k_nn)),
                    Arc::new(Float64Array::from(f_nn)),
                ],
            )?);
        }
        Ok(batches)
    };

    let order_cases: Vec<(PreKeyWidth, Vec<PhysicalSortExpr>)> = vec![
        // Single nullable <64-bit -> KeyedU64
        (
            PreKeyWidth::U64,
            vec![PhysicalSortExpr::new(
                Arc::new(Column::new("d", 1)),
                SortOptions {
                    descending: true,
                    nulls_first: true,
                },
            )],
        ),
        // Single nullable 64-bit float with NaN/-0.0 -> KeyedU128
        (
            PreKeyWidth::U128,
            vec![PhysicalSortExpr::new(
                Arc::new(Column::new("f", 3)),
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            )],
        ),
        // 2-col non-null 64-bit -> KeyedU64
        (
            PreKeyWidth::U64,
            vec![
                PhysicalSortExpr::new(
                    Arc::new(Column::new("d_nn", 5)),
                    SortOptions::default(),
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("seq", 4)),
                    SortOptions {
                        descending: true,
                        nulls_first: false,
                    },
                ),
            ],
        ),
        // 3-col non-null 128-bit (D03/C45 shape) -> KeyedU128
        (
            PreKeyWidth::U128,
            vec![
                PhysicalSortExpr::new(
                    Arc::new(Column::new("d_nn", 5)),
                    SortOptions::default(),
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("k_nn", 6)),
                    SortOptions {
                        descending: true,
                        nulls_first: false,
                    },
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("seq", 4)),
                    SortOptions::default(),
                ),
            ],
        ),
        // 2-col nullable <=128-bit (33 + 64 = 97 bits) -> KeyedU128 nullable
        (
            PreKeyWidth::U128,
            vec![
                PhysicalSortExpr::new(
                    Arc::new(Column::new("d", 1)),
                    SortOptions {
                        descending: false,
                        nulls_first: true,
                    },
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("k_nn", 6)),
                    SortOptions {
                        descending: true,
                        nulls_first: false,
                    },
                ),
            ],
        ),
        // 2-col non-null 128-bit with float -> KeyedU128
        (
            PreKeyWidth::U128,
            vec![
                PhysicalSortExpr::new(
                    Arc::new(Column::new("k_nn", 6)),
                    SortOptions::default(),
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("f_nn", 7)),
                    SortOptions {
                        descending: true,
                        nulls_first: true,
                    },
                ),
            ],
        ),
        // 3-col nullable 130-bit -> KeyedU192
        (
            PreKeyWidth::U192,
            vec![
                PhysicalSortExpr::new(
                    Arc::new(Column::new("d", 1)),
                    SortOptions::default(),
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("k", 2)),
                    SortOptions::default(),
                ),
                PhysicalSortExpr::new(
                    Arc::new(Column::new("seq", 4)),
                    SortOptions::default(),
                ),
            ],
        ),
    ];

    for (expected_width, order_by) in order_cases {
        let mut tight_limit = 0;
        let mut expected_output = None;
        for tight in [false, true] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(if tight {
                tight_limit
            } else {
                4 * 1024 * 1024
            }));
            let mut engine = test_engine(&schema, order_by.clone(), None, &pool)?;
            for batch in make_batches()? {
                assert!(matches!(
                    engine.ingest_batch(batch)?,
                    IngestOutcome::Accepted
                ));
            }
            if !tight {
                // Scatter releases ingest scratch, then needs offsets, group IDs
                // and write cursors in addition to the chosen CSR representation.
                let groups = engine.num_groups();
                tight_limit = engine.current_accounted_bytes()
                    - engine.intern_scratch.capacity() * size_of::<usize>()
                    - engine.group_masks.capacity() * size_of::<u64>()
                    + (2 * groups + 1) * size_of::<usize>()
                    + groups * size_of::<u32>();
            }
            let budget = CooperativeBudget {
                rows_per_quantum: 16,
                poll_time_slice: None,
                yield_every_quantum: true,
            };
            assert!(
                engine
                    .prepare_emission(16, budget, &mut Instant::now())
                    .await?
            );
            if tight {
                assert!(!engine.csr.is_keyed());
                assert!(matches!(engine.csr, CsrStorage::Rows(_)));
            } else {
                assert!(match expected_width {
                    PreKeyWidth::U64 => matches!(engine.csr, CsrStorage::KeyedU64(_)),
                    PreKeyWidth::U128 => matches!(engine.csr, CsrStorage::KeyedU128(_)),
                    PreKeyWidth::U192 => matches!(engine.csr, CsrStorage::KeyedU192(_)),
                    _ => unreachable!("test only covers keys up to 192 bits"),
                });
                assert!(engine.order_columns.is_empty());
                // Deny the keyed allocation by one byte on the second pass;
                // row-only CSR must still fit without spilling.
                tight_limit += engine.csr.allocated_bytes() - 1;
            }

            let mut actual_batches = Vec::new();
            while let Some(gb) = engine.next_grouped_batch(16, 16)? {
                actual_batches.push(gb.batch);
            }
            assert_eq!(pool.reserved(), 0);

            // Verify per-partition ordering against Arrow's RowConverter reference.
            let combined = datafusion::arrow::compute::concat_batches(
                &schema,
                actual_batches.iter(),
            )?;
            let mut fields = vec![SortField::new(DataType::Int32)];
            for se in &order_by {
                fields.push(SortField::new_with_options(
                    se.expr.data_type(&schema)?,
                    se.options,
                ));
            }
            let converter = datafusion::arrow::row::RowConverter::new(fields)?;
            let mut cols = vec![Arc::clone(combined.column(0))];
            for se in &order_by {
                cols.push(
                    se.expr
                        .evaluate(&combined)?
                        .into_array(combined.num_rows())?,
                );
            }
            let encoded = converter.convert_columns(&cols)?;
            let seq_col = combined
                .column(4)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let mut row_ids = seq_col.values().to_vec();
            row_ids.sort_unstable();
            assert_eq!(row_ids, (0..1000).collect::<Vec<i32>>());
            for i in 1..combined.num_rows() {
                let ord = encoded.row(i - 1).cmp(&encoded.row(i));
                assert!(
                    ord.is_lt()
                        || (ord.is_eq() && seq_col.value(i - 1) < seq_col.value(i)),
                    "order/tie violation at row {i}"
                );
            }
            if let Some(expected) = &expected_output {
                assert_eq!(&combined, expected);
            } else {
                expected_output = Some(combined);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn skipped_columns_use_valid_placeholders_and_keep_open_partition_keys()
-> Result<()> {
    use datafusion::arrow::array::{Date32Array, Int64Array, StringViewArray};
    use datafusion::arrow::datatypes::DataType;

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("ord", DataType::Date32, false),
        Field::new("val", DataType::Int32, false),
        Field::new("opt_str", DataType::Utf8View, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..30).map(|i| if i < 20 { 42 } else { 99 }),
            )),
            Arc::new(Date32Array::from_iter_values((0..30).rev())),
            Arc::new(Int32Array::from_iter_values(0..30)),
            Arc::new(StringViewArray::from(vec![Some("hello"); 30])),
        ],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    // Only `val` (col 2) is read downstream.
    let mut engine = test_engine(
        &schema,
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 1,
        )))],
        Some(vec![false, false, true, false]),
        &pool,
    )?;
    assert!(matches!(
        engine.ingest_batch(batch)?,
        IngestOutcome::Accepted
    ));
    let budget = CooperativeBudget {
        rows_per_quantum: 12,
        poll_time_slice: None,
        yield_every_quantum: false,
    };
    assert!(
        engine
            .prepare_emission(12, budget, &mut Instant::now())
            .await?
    );
    let mut vals = Vec::new();
    let mut saw_open = false;
    let mut saw_closed = false;
    while let Some(gb) = engine.next_grouped_batch(12, 12)? {
        for col in gb.batch.columns() {
            col.to_data().validate_full()?;
        }
        let p_col = gb
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let ord_col = gb
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap();
        let val_col = gb
            .batch
            .column(2)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let opt_col = gb.batch.column(3);
        assert_eq!(opt_col.null_count(), gb.batch.num_rows());
        assert!(ord_col.values().iter().all(|&v| v == 0));
        if gb.partition_ranges.last().is_some_and(|r| !r.is_complete) {
            saw_open = true;
            // Open cross-batch group preserves real partition key for continuation!
            assert!(p_col.values().iter().all(|&v| v == 42));
        } else {
            saw_closed = true;
            assert!(p_col.values().iter().all(|&v| v == 0));
        }
        vals.extend_from_slice(val_col.values());
    }
    assert!(saw_open && saw_closed);
    // Group 42 (orig rows 0..20, ord reversed) -> sorted val = 19..=0;
    // Group 99 (orig rows 20..30, ord reversed) -> sorted val = 29..=20.
    let mut expected: Vec<i32> = (0..20).rev().collect();
    expected.extend((20..30).rev());
    assert_eq!(vals, expected);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn bounded_partition_filter_prunes_short_and_long_groups() -> Result<()> {
    use crate::filter::{BooleanColumnsMaskFilter, BoundedPartitionFilter};
    use datafusion::arrow::array::{BooleanArray, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("ord", DataType::Int64, false),
        Field::new("flag", DataType::Boolean, false),
    ]));
    // Group 1: 1 row (too short for min=2)
    // Group 2: 3 rows, flag all false (missing mask)
    // Group 3: 3 rows, flag true on 1 row (SURVIVES)
    // Group 4: 5 rows, flag true (too long for max=4)
    let mut p_vals = Vec::new();
    let mut o_vals = Vec::new();
    let mut f_vals = Vec::new();
    p_vals.push(1);
    o_vals.push(1);
    f_vals.push(true);
    for o in 0..3 {
        p_vals.push(2);
        o_vals.push(o);
        f_vals.push(false);
    }
    for o in (0..3).rev() {
        p_vals.push(3);
        o_vals.push(o);
        f_vals.push(o == 1);
    }
    for o in 0..5 {
        p_vals.push(4);
        o_vals.push(o);
        f_vals.push(true);
    }
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(p_vals)),
            Arc::new(Int64Array::from(o_vals)),
            Arc::new(BooleanArray::from(f_vals)),
        ],
    )?;

    // Case A: combined mask + [2, 4] bounds -> only group 3 survives.
    let mask_filter: Arc<dyn PartitionMaskExtractor> =
        Arc::new(BooleanColumnsMaskFilter::try_new([2])?);
    let combined = BoundedPartitionFilter::wrap(Some(mask_filter), 2, Some(4)).unwrap();
    assert_eq!(
        combined.display_summary(),
        "required_bool_cols=[#2], rows=2..=4"
    );
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut engine = test_engine(
        &schema,
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 1,
        )))],
        None,
        &pool,
    )?;
    engine.filter = Some(combined);
    assert!(matches!(
        engine.ingest_batch(batch.clone())?,
        IngestOutcome::Accepted
    ));
    let budget = CooperativeBudget {
        rows_per_quantum: 16,
        poll_time_slice: None,
        yield_every_quantum: false,
    };
    assert!(
        engine
            .prepare_emission(16, budget, &mut Instant::now())
            .await?
    );
    let mut surviving = Vec::new();
    while let Some(gb) = engine.next_grouped_batch(16, 16)? {
        let ps = gb
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let os = gb
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for i in 0..gb.batch.num_rows() {
            surviving.push((ps.value(i), os.value(i)));
        }
    }
    assert_eq!(surviving, vec![(3, 0), (3, 1), (3, 2)]);
    assert_eq!(pool.reserved(), 0);

    // Case B: length-only filter [2, 4] (required_mask == 0) -> groups 2 and 3 survive.
    let len_only = BoundedPartitionFilter::wrap(None, 2, Some(4)).unwrap();
    assert_eq!(len_only.required_mask(), 0);
    assert_eq!(len_only.display_summary(), "rows=2..=4");
    let mut engine2 = test_engine(
        &schema,
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 1,
        )))],
        None,
        &pool,
    )?;
    engine2.filter = Some(len_only);
    assert!(matches!(
        engine2.ingest_batch(batch)?,
        IngestOutcome::Accepted
    ));
    assert!(
        engine2
            .prepare_emission(16, budget, &mut Instant::now())
            .await?
    );
    let mut surviving_groups = Vec::new();
    while let Some(gb) = engine2.next_grouped_batch(16, 16)? {
        let ps = gb
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for i in 0..gb.batch.num_rows() {
            surviving_groups.push(ps.value(i));
        }
    }
    assert_eq!(surviving_groups, vec![2, 2, 2, 3, 3, 3]);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn byte_view_plans_account_memory_and_handle_sparse_tail() -> Result<()> {
    use datafusion::arrow::array::{Array, Int64Array, StringViewArray};

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("ord", DataType::Int64, false),
        Field::new("shared_txt", DataType::Utf8View, true),
    ]));
    let shared_vals: StringViewArray = (0..21)
        .map(|r| (r % 5 != 0).then(|| format!("shared-engine-payload-value-{r:02}-text")))
        .collect();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let mut engine = test_engine(
        &schema,
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 1,
        )))],
        None,
        &pool,
    )?
    .with_share_byte_views(true);

    // The original partitions emit 40, 60, and 60 rows. Five extra rows in
    // the last source batch form partition 5, which cannot join the preceding
    // 60-row output. Its out-of-line views take the sparse path (5 < 10).
    for b in 0..10_i64 {
        let rows = if b == 9 { 21 } else { 16 };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|r| if r >= 16 { 5 } else { r % 5 }),
                )) as ArrayRef,
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|r| (9 - b) * 16 + r),
                )) as ArrayRef,
                Arc::new(shared_vals.slice(0, rows as usize)) as ArrayRef,
            ],
        )?;
        assert!(matches!(
            engine.ingest_batch(batch)?,
            IngestOutcome::Accepted
        ));
    }

    let budget = CooperativeBudget::default();
    assert!(
        engine
            .prepare_emission(64, budget, &mut Instant::now())
            .await?
    );
    assert!(engine.byte_view_plans.is_some());
    assert_eq!(engine.reservation.size(), engine.current_accounted_bytes());

    let mut total_rows = 0usize;
    let mut dense_buffers = Vec::new();
    let mut saw_sparse_tail = false;
    loop {
        // Final emission releases plans and batches, so capture their state
        // before gathering to verify the sparse path ran with plans present.
        let retained_batches = engine.batches.len();
        let had_plans = engine.byte_view_plans.is_some();
        let Some(gb) = engine.next_grouped_batch(64, 64)? else {
            break;
        };
        let txt = gb
            .batch
            .column(2)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        txt.to_data().validate_full()?;
        if gb.batch.num_rows() >= 10 {
            dense_buffers.push(Arc::clone(txt.data_buffers()));
        } else {
            assert!(had_plans);
            assert_eq!(retained_batches, 10);
            assert!(gb.batch.num_rows() < retained_batches);
            assert_eq!(gb.batch.num_rows(), 5);
            assert_eq!(gb.partition_ranges.len(), 1);
            assert!(gb.partition_ranges[0].is_complete);
            assert!(!txt.data_buffers().is_empty());
            assert_eq!(
                txt.iter().collect::<Vec<_>>(),
                vec![
                    Some("shared-engine-payload-value-16-text"),
                    Some("shared-engine-payload-value-17-text"),
                    Some("shared-engine-payload-value-18-text"),
                    Some("shared-engine-payload-value-19-text"),
                    None,
                ]
            );
            saw_sparse_tail = true;
        }
        total_rows += gb.batch.num_rows();
    }
    assert!(saw_sparse_tail);
    assert_eq!(total_rows, 165);
    // Partition 0 (40 rows) has only NULLs so its batch drops buffers;
    // partitions 1+2 (60 rows) and 3+4 (60 rows) share the precomputed Arc<[Buffer]>.
    assert_eq!(dense_buffers.len(), 3);
    assert!(dense_buffers[0].is_empty());
    assert!(!dense_buffers[1].is_empty());
    assert!(Arc::ptr_eq(&dense_buffers[1], &dense_buffers[2]));
    assert!(engine.byte_view_plans.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
#[tokio::test]
async fn denied_bucket_reservation_preserves_output_and_releases_memory() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("v", DataType::Int32, true),
    ]));
    let batches = (0..8)
        .map(|b| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(vec![0; 1024])),
                    Arc::new(Int32Array::from_iter(
                        (0..1024)
                            .map(|r| (b % 2 == 1 || r % 7 != 0).then_some(b * 1024 + r)),
                    )),
                ],
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let budget = CooperativeBudget {
        rows_per_quantum: 8192,
        poll_time_slice: None,
        yield_every_quantum: false,
    };
    let mut limit = usize::MAX;
    let mut expected = None;
    for denied in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let mut engine = test_engine(&schema, vec![], None, &pool)?;
        engine.emit_order = GroupEmitOrder::Unordered;
        engine.input_order_hint = InputOrderHint::Linear;
        for batch in &batches {
            assert!(matches!(
                engine.ingest_batch(batch.clone())?,
                IngestOutcome::Accepted
            ));
        }
        assert!(
            engine
                .prepare_emission(8192, budget, &mut Instant::now())
                .await?
        );
        assert_eq!(engine.bucket_plan.is_none(), denied);
        assert_eq!(engine.reservation.size(), engine.current_accounted_bytes());
        if !denied {
            limit = engine.current_accounted_bytes() - 1;
        }
        // Emit in 4096-row chunks so the actual gathered arrays fit inside
        // the headroom left after denying the full 8192-row bucket plan.
        let mut chunks = Vec::new();
        while let Some(gb) = engine.next_grouped_batch(4096, 8192)? {
            chunks.push(gb.batch);
        }
        let result = datafusion::arrow::compute::concat_batches(&schema, &chunks)?;
        assert_eq!(result.num_rows(), 8192);
        if let Some(expected) = &expected {
            assert_eq!(&result, expected);
        } else {
            expected = Some(result);
        }
        assert!(engine.bucket_plan.is_none());
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn wide_prekey_csr_and_tight_pool_row_fallback_match_arrow() -> Result<()> {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::compute::{concat_batches, interleave};
    use datafusion::arrow::row::RowConverter;
    for (ncols, partitions) in (2..=5).flat_map(|n| [(n, 8), (n, 128)]) {
        let mut fields = vec![Field::new("p", DataType::Int32, false)];
        fields.extend(
            (0..ncols).map(|c| Field::new(format!("k{c}"), DataType::Int64, true)),
        );
        let schema = Arc::new(Schema::new(fields));
        let batches = (0..8)
            .map(|b| {
                let mut arrays: Vec<ArrayRef> = vec![Arc::new(
                    Int32Array::from_iter_values((0..512).map(|r| r % partitions)),
                )];
                arrays.extend((0..ncols).map(|c| {
                    Arc::new(Int64Array::from_iter((0..512).map(|r| {
                        (b % 2 == 1 || (r + c) % 11 != 0)
                            .then_some(((b * 512 + r) / 3 * (c + 3) % 37) as i64 - 18)
                    }))) as ArrayRef
                }));
                RecordBatch::try_new(Arc::clone(&schema), arrays)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let order = (0..ncols)
            .map(|c| {
                PhysicalSortExpr::new(
                    Arc::new(Column::new(&format!("k{c}"), c as usize + 1)),
                    SortOptions {
                        descending: c % 2 == 0,
                        nulls_first: c % 2 == 1,
                    },
                )
            })
            .collect::<Vec<_>>();
        let mut sort_fields = vec![SortField::new(DataType::Int32)];
        sort_fields.extend(
            order
                .iter()
                .map(|o| SortField::new_with_options(DataType::Int64, o.options)),
        );
        let converter = RowConverter::new(sort_fields)?;
        let encoded = batches
            .iter()
            .map(|b| converter.convert_columns(b.columns()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut indices = (0..8)
            .flat_map(|b| (0..512).map(move |r| (b, r)))
            .collect::<Vec<_>>();
        indices.sort_unstable_by(|&(a, r), &(b, s)| {
            encoded[a]
                .row(r)
                .cmp(&encoded[b].row(s))
                .then_with(|| (a, r).cmp(&(b, s)))
        });
        let expected = RecordBatch::try_new(
            Arc::clone(&schema),
            (0..schema.fields().len())
                .map(|c| {
                    interleave(
                        &batches
                            .iter()
                            .map(|b| b.column(c).as_ref())
                            .collect::<Vec<_>>(),
                        &indices,
                    )
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
        )?;
        let mut tight_limit = 0;
        for tight in [false, true] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(if tight {
                tight_limit
            } else {
                usize::MAX
            }));
            let mut engine = test_engine(&schema, order.clone(), None, &pool)?;
            for batch in &batches {
                assert!(matches!(
                    engine.ingest_batch(batch.clone())?,
                    IngestOutcome::Accepted
                ));
            }
            if !tight {
                tight_limit =
                    engine.current_accounted_bytes() + 4096 * 16 + 128 * 32 + 8192;
            }
            let budget = CooperativeBudget {
                rows_per_quantum: 128,
                poll_time_slice: None,
                yield_every_quantum: false,
            };
            assert!(
                engine
                    .prepare_emission(128, budget, &mut Instant::now())
                    .await?
            );
            assert_eq!(engine.csr.is_keyed(), !tight, "{ncols} columns");
            if !tight {
                assert!(match ncols {
                    2 => matches!(engine.csr, CsrStorage::KeyedU192(_)),
                    3 => matches!(engine.csr, CsrStorage::KeyedU256(_)),
                    4 => matches!(engine.csr, CsrStorage::KeyedU320(_)),
                    5 => matches!(engine.csr, CsrStorage::KeyedU384(_)),
                    _ => unreachable!(),
                });
            }
            assert_eq!(engine.reservation.size(), engine.current_accounted_bytes());
            let mut output = Vec::new();
            while let Some(gb) = engine.next_grouped_batch(128, 128)? {
                output.push(gb.batch);
            }
            let result = concat_batches(&schema, &output)?;
            assert_eq!(result, expected, "{ncols} columns, tight={tight}");
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn dictionary_non_nullable_ree_partition_key_with_nulls_normalizes() -> Result<()> {
    use crate::gather::retype_gather_data;
    use datafusion::arrow::array::{
        Array, DictionaryArray, Int64Array, PrimitiveArray, RunArray, StructArray,
        make_array,
    };
    use datafusion::arrow::datatypes::Int32Type;

    let ends = PrimitiveArray::<Int32Type>::from(vec![1, 2]);
    let values = Int64Array::from(vec![10, 20]);
    let run = RunArray::<Int32Type>::try_new(&ends, &values)?;
    let ree_dt = DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new("val", DataType::Int64, false)),
    );
    let ree = make_array(retype_gather_data(run.to_data(), &ree_dt, false)?);
    let keys = Int32Array::from(vec![Some(1), None, Some(0), None, Some(1)]);
    let dict_ree: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
        keys.clone(),
        Arc::clone(&ree),
    )?);
    let struct_values: ArrayRef = Arc::new(StructArray::try_new(
        vec![Field::new("r", ree_dt, false)].into(),
        vec![ree],
        None,
    )?);
    let dict_struct: ArrayRef =
        Arc::new(DictionaryArray::<Int32Type>::try_new(keys, struct_values)?);

    for key_col in [dict_ree, dict_struct] {
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", key_col.data_type().clone(), true),
            Field::new("ord", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![key_col, Arc::new(Int32Array::from(vec![5, 4, 3, 2, 1]))],
        )?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let mut engine = test_engine(
            &schema,
            vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
                "ord", 1,
            )))],
            None,
            &pool,
        )?;
        assert!(matches!(
            engine.ingest_batch(batch)?,
            IngestOutcome::Accepted
        ));
        assert!(
            engine
                .prepare_emission(16, CooperativeBudget::default(), &mut Instant::now())
                .await?
        );
        let gb = engine.next_grouped_batch(16, 16)?.unwrap();
        assert!(engine.next_grouped_batch(16, 16)?.is_none());
        assert_eq!(gb.batch.schema(), schema);
        for col in gb.batch.columns() {
            col.to_data().validate_full()?;
        }
        let ord = gb
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ord.values().as_ref(), &[2, 4, 3, 1, 5]);
        assert_eq!(
            gb.partition_ranges,
            vec![
                PartitionRange {
                    start: 0,
                    end: 2,
                    is_complete: true,
                },
                PartitionRange {
                    start: 2,
                    end: 3,
                    is_complete: true,
                },
                PartitionRange {
                    start: 3,
                    end: 5,
                    is_complete: true,
                },
            ]
        );
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn omitted_non_nullable_columns_do_not_double_charge_shared_zero_buf() -> Result<()>
{
    use datafusion::arrow::array::{
        BooleanArray, Decimal128Array, Int8Array, StringViewArray,
    };

    let small_rows = 64usize;
    let full_rows = 4096usize;
    let total = small_rows + full_rows;
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
        Field::new("skip_view", DataType::Utf8View, false),
        Field::new("skip_dec", DataType::Decimal128(18, 2), false),
        Field::new("skip_i8_0", DataType::Int8, false),
        Field::new("skip_i8_1", DataType::Int8, false),
        Field::new("skip_i8_2", DataType::Int8, false),
        Field::new("skip_bool_0", DataType::Boolean, false),
        Field::new("skip_bool_1", DataType::Boolean, false),
        Field::new("skip_bool_2", DataType::Boolean, false),
        Field::new("skip_null_i8", DataType::Int8, true),
    ]));
    let skip_i8: ArrayRef = Arc::new(Int8Array::from(vec![1_i8; total]));
    let skip_bool: ArrayRef = Arc::new(BooleanArray::from(vec![true; total]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..total).map(|i| i32::from(i >= small_rows)),
            )),
            Arc::new(Int32Array::from_iter_values(0..total as i32)),
            Arc::new(StringViewArray::from(vec!["x"; total])),
            Arc::new(
                Decimal128Array::from(vec![1_i128; total])
                    .with_precision_and_scale(18, 2)?,
            ),
            Arc::clone(&skip_i8),
            Arc::clone(&skip_i8),
            skip_i8,
            Arc::clone(&skip_bool),
            Arc::clone(&skip_bool),
            skip_bool,
            Arc::new(Int8Array::from(vec![Some(1_i8); total])),
        ],
    )?;

    let pool_size = 8 * 1024 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
    // Only `val` (col 1) is needed; all other 9 non-nullable + 1 nullable columns are omitted.
    let mut needed = vec![false; schema.fields().len()];
    needed[1] = true;
    let mut engine = test_engine(&schema, vec![], Some(needed), &pool)?;
    engine.input_order_hint = InputOrderHint::Linear;
    assert!(matches!(
        engine.ingest_batch(batch)?,
        IngestOutcome::Accepted
    ));
    let budget = CooperativeBudget {
        rows_per_quantum: full_rows,
        poll_time_slice: None,
        yield_every_quantum: false,
    };
    assert!(
        engine
            .prepare_emission(full_rows, budget, &mut Instant::now())
            .await?
    );
    let zero_buf = engine.zero_buf.as_ref().expect("shared zero_buf");
    let zero_buf_ptr = zero_buf.as_ptr();
    let zero_buf_cap = zero_buf.capacity();
    assert!(zero_buf_cap >= full_rows * 16);

    // Leave strictly less headroom than a single `zero_buf.capacity()` copy,
    // while still fitting `val`, the nullable placeholder, and the small-batch tail.
    let pressure = MemoryConsumer::new("pool pressure").register(&pool);
    pressure.try_grow(pool_size - pool.reserved() - zero_buf_cap / 2)?;

    // Batch 1 (small partition: 64 rows): uses local tail buffers instead of `zero_buf`.
    let gb1 = engine.next_grouped_batch(full_rows, full_rows)?.unwrap();
    assert_eq!(gb1.batch.num_rows(), small_rows);
    for col in gb1.batch.columns() {
        col.to_data().validate_full()?;
    }
    assert_ne!(
        gb1.batch.column(2).to_data().buffers()[0].as_ptr(),
        zero_buf_ptr
    );
    let val1 = gb1
        .batch
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(
        val1.values().as_ref(),
        (0..small_rows as i32).collect::<Vec<_>>().as_slice()
    );

    // Batch 2 (full partition: 4096 rows): all 9 omitted non-nullable columns share
    // `zero_buf` without charging `K * zero_buf.capacity()` to `retained`.
    let gb2 = engine.next_grouped_batch(full_rows, full_rows)?.unwrap();
    assert_eq!(gb2.batch.num_rows(), full_rows);
    for col in gb2.batch.columns() {
        col.to_data().validate_full()?;
    }
    for col_idx in [0, 2, 3, 4, 5, 6, 7, 8, 9] {
        assert_eq!(
            gb2.batch.column(col_idx).to_data().buffers()[0].as_ptr(),
            zero_buf_ptr,
            "omitted non-nullable column {col_idx} must reuse shared zero_buf"
        );
    }
    assert_eq!(gb2.batch.column(10).null_count(), full_rows);
    let val2 = gb2
        .batch
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(
        val2.values().as_ref(),
        (small_rows as i32..total as i32)
            .collect::<Vec<_>>()
            .as_slice()
    );
    assert!(engine.next_grouped_batch(full_rows, full_rows)?.is_none());

    drop(pressure);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn tail_batch_shares_one_tail_zero_buf_and_falls_back_under_pressure() -> Result<()>
{
    use datafusion::arrow::array::{
        Array, BooleanArray, Decimal128Array, StringViewArray,
    };

    let (full_rows, tail_rows) = (4096usize, 1500usize);
    let total = full_rows + tail_rows;
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
        Field::new("skip_view_0", DataType::Utf8View, false),
        Field::new("skip_view_1", DataType::Utf8View, false),
        Field::new("skip_dec", DataType::Decimal128(18, 2), false),
        Field::new("skip_bool", DataType::Boolean, false),
    ]));
    let skip_view: ArrayRef = Arc::new(StringViewArray::from(vec!["x"; total]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..total).map(|i| i32::from(i >= full_rows)),
            )),
            Arc::new(Int32Array::from_iter_values(0..total as i32)),
            Arc::clone(&skip_view),
            skip_view,
            Arc::new(
                Decimal128Array::from(vec![1_i128; total])
                    .with_precision_and_scale(18, 2)?,
            ),
            Arc::new(BooleanArray::from(vec![true; total])),
        ],
    )?;
    let full_val_bytes = Int32Array::from(vec![0; full_rows]).get_array_memory_size();
    let tail_val_bytes = Int32Array::from(vec![0; tail_rows]).get_array_memory_size();
    let (tail_buf_bytes, pool_size) = (tail_rows * 16, 8 * 1024 * 1024);

    // (a) Fits one shared tail buffer + `val` (< 2 * tail_buf_bytes);
    // (b) too tight to reserve `tail_buf`; (c) fits `tail_buf` but `val` gather OOMs.
    for (headroom, expect_tail_buf) in [
        (tail_buf_bytes + tail_val_bytes + 4096, true),
        (full_val_bytes + 1024, false),
        (tail_buf_bytes + tail_val_bytes / 2, false),
    ] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
        let mut engine = test_engine(
            &schema,
            vec![],
            Some(vec![false, true, false, false, false, false]),
            &pool,
        )?;
        engine.input_order_hint = InputOrderHint::Linear;
        assert!(matches!(
            engine.ingest_batch(batch.clone())?,
            IngestOutcome::Accepted
        ));
        let ready = engine
            .prepare_emission(
                full_rows,
                CooperativeBudget::default(),
                &mut Instant::now(),
            )
            .await?;
        assert!(ready);
        let zero_buf = engine.zero_buf.as_ref().expect("shared zero_buf");
        let (zero_buf_ptr, zero_buf_cap) = (zero_buf.as_ptr(), zero_buf.capacity());
        let pressure = MemoryConsumer::new("pool pressure").register(&pool);
        pressure.try_grow(pool_size - pool.reserved() - headroom)?;

        let gb1 = engine.next_grouped_batch(full_rows, full_rows)?.unwrap();
        let gb2 = engine.next_grouped_batch(full_rows, full_rows)?.unwrap();
        assert_eq!(
            (gb1.batch.num_rows(), gb2.batch.num_rows()),
            (full_rows, tail_rows)
        );
        assert_eq!(
            gb1.batch.column(2).to_data().buffers()[0].as_ptr(),
            zero_buf_ptr
        );
        for col in gb2.batch.columns() {
            col.to_data().validate_full()?;
        }
        let first = gb2.batch.column(0).to_data();
        let (tail_ptr, tail_cap) =
            (first.buffers()[0].as_ptr(), first.buffers()[0].capacity());
        if expect_tail_buf {
            assert_ne!(tail_ptr, zero_buf_ptr);
            assert_eq!(tail_cap, tail_buf_bytes);
            assert!(tail_cap < zero_buf_cap);
        } else {
            assert_eq!(tail_ptr, zero_buf_ptr);
        }
        for col in [0, 2, 3, 4, 5] {
            assert_eq!(
                gb2.batch.column(col).to_data().buffers()[0].as_ptr(),
                tail_ptr
            );
        }
        let val2 = gb2
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert!(
            val2.values()
                .iter()
                .copied()
                .eq(full_rows as i32..total as i32)
        );
        assert!(engine.next_grouped_batch(full_rows, full_rows)?.is_none());
        drop(pressure);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

fn i32_col(batch: &RecordBatch, col: usize) -> &[i32] {
    batch
        .column(col)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .as_ref()
}

#[test]
fn computed_order_ingest_avoids_double_and_zombie_charge() -> Result<()> {
    let (rows, cap) = (4096usize, 4 << 20);
    let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int32, false)]));
    let mk = || {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1; rows]))],
        )
    };
    let expr: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Int64(Some(7))));
    let sample = mk()?;
    let ord = expr
        .evaluate(&sample)?
        .into_array(rows)?
        .get_array_memory_size();
    let bat = RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&sample);
    for hint in [InputOrderHint::Linear, InputOrderHint::Unsorted] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(cap));
        let sort = vec![PhysicalSortExpr::new_default(Arc::clone(&expr))];
        let mut eng = test_engine(&schema, sort, None, &pool)?;
        (eng.input_order_hint, eng.emit_order) = (hint, GroupEmitOrder::Unordered);
        eng.row_group_ids.reserve(3 * rows);
        assert!(matches!(eng.ingest_batch(mk()?)?, IngestOutcome::Accepted));
        let (before, before_ord) = (pool.reserved(), eng.retained_order_bytes);
        let (ord_delta, headroom) = match hint {
            InputOrderHint::Linear => (0, ord + 1024),
            InputOrderHint::Unsorted => (ord + size_of::<ArrayRef>(), ord + bat + 1024),
        };
        let p = MemoryConsumer::new("p").register(&pool);
        p.try_grow(cap - pool.reserved() - headroom)?;
        assert!(matches!(eng.ingest_batch(mk()?)?, IngestOutcome::Accepted));
        drop(p);
        assert_eq!(eng.retained_order_bytes - before_ord, ord_delta);
        assert_eq!(pool.reserved(), before + bat + ord_delta);
        assert_eq!(pool.reserved(), eng.current_accounted_bytes());
        if hint == InputOrderHint::Unsorted {
            let before_spill = pool.reserved();
            let p = MemoryConsumer::new("p").register(&pool);
            p.try_grow(cap - pool.reserved() - (ord + 1024))?;
            let out = eng.ingest_batch(mk()?)?;
            assert!(matches!(out, IngestOutcome::NeedsSpill { .. }));
            drop(p);
            assert_eq!(pool.reserved(), before_spill);
        }
    }
    Ok(())
}

#[tokio::test]
async fn dictionary_union_partition_key_with_nulls_normalizes() -> Result<()> {
    use datafusion::arrow::array::{DictionaryArray, UnionArray};
    use datafusion::arrow::datatypes::{Int32Type, UnionFields, UnionMode};

    let keys = Int32Array::from(vec![Some(1), None, Some(0), None, Some(1)]);
    let ord_col: ArrayRef = Arc::new(Int32Array::from(vec![5, 4, 3, 2, 1]));
    let ord_expr = PhysicalSortExpr::new_default(Arc::new(Column::new("ord", 1)));
    let sparse_c: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![10, 0])),
        Arc::new(StringArray::from(vec!["", "x"])),
    ];
    let dense_c: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![10])),
        Arc::new(StringArray::from(vec!["x"])),
    ];
    for (mode, null1) in [
        (UnionMode::Sparse, false),
        (UnionMode::Sparse, true),
        (UnionMode::Dense, false),
        (UnionMode::Dense, true),
    ] {
        let a = Field::new("a", DataType::Int32, false);
        let b = Field::new("b", DataType::Utf8, null1);
        let (off, children) = if mode == UnionMode::Sparse {
            (None, sparse_c.clone())
        } else {
            (Some(vec![0_i32, 0].into()), dense_c.clone())
        };
        let union = UnionArray::try_new(
            UnionFields::try_new([0, 1], [a, b])?,
            vec![0_i8, 1].into(),
            off,
            children,
        )?;
        let dict: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
            keys.clone(),
            Arc::new(union),
        )?);
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", dict.data_type().clone(), true),
            Field::new("ord", DataType::Int32, false),
        ]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![dict, Arc::clone(&ord_col)])?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let mut eng = test_engine(&schema, vec![ord_expr.clone()], None, &pool)?;
        assert!(matches!(eng.ingest_batch(batch)?, IngestOutcome::Accepted));
        let budget = CooperativeBudget::default();
        assert!(
            eng.prepare_emission(16, budget, &mut Instant::now())
                .await?
        );
        let gb = eng.next_grouped_batch(16, 16)?.unwrap();
        assert!(eng.next_grouped_batch(16, 16)?.is_none());
        assert_eq!(gb.batch.schema(), schema);
        for col in gb.batch.columns() {
            col.to_data().validate_full()?;
        }
        let p = gb.batch.column(0);
        assert!(p.is_null(0) && p.is_null(1) && !p.is_null(2));
        assert_eq!(i32_col(&gb.batch, 1), &[2, 4, 3, 1, 5]);
        let ranges: Vec<_> = gb
            .partition_ranges
            .iter()
            .map(|r| (r.start, r.end, r.is_complete))
            .collect();
        assert_eq!(ranges, vec![(0, 2, true), (2, 3, true), (3, 5, true)]);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn prepare_emission_sorts_small_row_format_before_optional_zero_buf() -> Result<()>
{
    use datafusion::arrow::array::Decimal128Array;

    let (rows, grp) = (4096usize, 512usize);
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("k", DataType::Utf8, false),
        Field::new("val", DataType::Int32, false),
        Field::new("skip_dec", DataType::Decimal128(18, 2), false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|i| (i / grp) as i32),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| format!("{:04}", grp - 1 - (i % grp))),
            )),
            Arc::new(Int32Array::from_iter_values(0..rows as i32)),
            Arc::new(
                Decimal128Array::from(vec![1_i128; rows])
                    .with_precision_and_scale(18, 2)?,
            ),
        ],
    )?;
    let order = vec![
        PhysicalSortExpr::new_default(Arc::new(Column::new("k", 1))),
        PhysicalSortExpr::new_default(Arc::new(Column::new("val", 2))),
    ];
    let expected: Vec<i32> = (0..rows / grp)
        .flat_map(|g| ((g * grp) as i32..((g + 1) * grp) as i32).rev())
        .collect();
    let mut with_zero = 0usize;
    for (case, want_zero) in [(0usize, true), (1, true), (2, false)] {
        let limit = match case {
            0 => usize::MAX,
            1 => with_zero + 12_288, // < reserve_small(512) above zero_buf
            _ => with_zero - 1,      // RowFormat fits; optional zero_buf falls back
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let need = Some(vec![false, false, true, false]);
        let mut eng = test_engine(&schema, order.clone(), need, &pool)?;
        eng.emit_order = GroupEmitOrder::Unordered;
        assert!(eng.sorter.as_ref().unwrap().uses_row_format());
        assert!(matches!(
            eng.ingest_batch(batch.clone())?,
            IngestOutcome::Accepted
        ));
        let budget = CooperativeBudget::default();
        assert!(
            eng.prepare_emission(rows, budget, &mut Instant::now())
                .await?
        );
        assert!(eng.sorter.is_none() && eng.zero_buf.is_some() == want_zero);
        assert_eq!(eng.reservation.size(), eng.current_accounted_bytes());
        if case == 0 {
            with_zero = eng.current_accounted_bytes();
        }
        let mut vals = Vec::with_capacity(rows);
        while let Some(gb) = eng.next_grouped_batch(256, rows)? {
            for col in gb.batch.columns() {
                col.to_data().validate_full()?;
            }
            vals.extend_from_slice(i32_col(&gb.batch, 2));
        }
        assert_eq!(vals, expected);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn exact_partition_key_constant_fill_handles_types_nulls_and_exclusions()
-> Result<()> {
    use datafusion::arrow::array::{
        ArrayRef, Decimal32Array, Decimal128Array, StringViewArray,
        TimestampMicrosecondArray, UInt32Array,
    };
    use datafusion::arrow::compute::{concat_batches, take_record_batch};

    // Bare floats are excluded so raw -0.0 / NaN payload bits are never collapsed.
    for dt in [DataType::Float16, DataType::Float32, DataType::Float64] {
        assert!(!crate::gather::supports_exact_constant_fill(&dt));
    }

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
    // 1. Multi-chunk exact keys: inline Utf8View, NULLs, out-of-line Utf8View (>12B),
    //    Decimal32 (negative scale), Decimal128(15, 2), and Timestamp(Microsecond, UTC).
    let long_key = "out_of_line_partition_key_value_exceeding_12_bytes";
    let batch = RecordBatch::try_from_iter(vec![
        (
            "k_inline",
            Arc::new(StringViewArray::from_iter(
                (0..200).map(|i| (i % 2 == 0).then_some("F")),
            )) as ArrayRef,
        ),
        (
            "k_long",
            Arc::new(StringViewArray::from(vec![long_key; 200])),
        ),
        (
            "k_d32",
            Arc::new(
                Decimal32Array::from_iter((0..200).map(|i| (i % 2 == 0).then_some(42)))
                    .with_precision_and_scale(9, -2)?,
            ),
        ),
        (
            "k_d128",
            Arc::new(
                Decimal128Array::from_iter(
                    (0..200).map(|i| (i % 2 == 0).then_some(12345_i128)),
                )
                .with_precision_and_scale(15, 2)?,
            ),
        ),
        (
            "k_ts",
            Arc::new(
                TimestampMicrosecondArray::from_iter(
                    (0..200).map(|i| (i % 2 == 0).then_some(1_700_000_000_000_000_i64)),
                )
                .with_timezone("UTC"),
            ),
        ),
        (
            "ord",
            Arc::new(Int32Array::from_iter_values((1..=200).rev())),
        ),
    ])?;
    let schema = batch.schema();
    let asc_nulls_last = SortOptions {
        descending: false,
        nulls_first: false,
    };
    let mut eng = InMemoryGroupedEngine::try_new(
        Arc::clone(&schema),
        (0..5)
            .map(|i| {
                Arc::new(Column::new(schema.field(i).name(), i)) as Arc<dyn PhysicalExpr>
            })
            .collect(),
        vec![asc_nulls_last; 5],
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 5,
        )))],
        GroupEmitOrder::PartitionKeyOrder,
        InputOrderHint::Unsorted,
        None,
        None,
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        MemoryConsumer::new("test_const_fill").register(&pool),
    )?;
    assert_eq!(
        eng.exact_partition_cols,
        vec![true, true, true, true, true, false]
    );
    assert!(matches!(
        eng.ingest_batch(batch.slice(0, 100))?,
        IngestOutcome::Accepted
    ));
    assert!(matches!(
        eng.ingest_batch(batch.slice(100, 100))?,
        IngestOutcome::Accepted
    ));
    assert!(
        eng.prepare_emission(32, CooperativeBudget::default(), &mut Instant::now())
            .await?
    );
    let mut out_batches = Vec::new();
    while let Some(gb) = eng.next_grouped_batch(32, 8192)? {
        for c in gb.batch.columns() {
            c.to_data().validate_full()?;
        }
        out_batches.push(gb.batch);
    }
    let got = concat_batches(&schema, &out_batches)?;
    let expected_idx = UInt32Array::from_iter_values(
        (0..200u32)
            .rev()
            .filter(|i| i % 2 == 0)
            .chain((0..200u32).rev().filter(|i| i % 2 == 1)),
    );
    assert_eq!(got, take_record_batch(&batch, &expected_idx)?);
    assert_eq!(pool.reserved(), 0);

    // 2. Computed key (`lower(k)`) is excluded so distinct raw spellings survive.
    let ebatch = RecordBatch::try_from_iter(vec![
        (
            "k",
            Arc::new(StringViewArray::from(vec!["Abc", "ABC", "abc", "aBc"])) as ArrayRef,
        ),
        ("ord", Arc::new(Int32Array::from(vec![4, 3, 2, 1]))),
    ])?;
    let lower = datafusion::physical_expr::ScalarFunctionExpr::try_new(
        datafusion::functions::string::lower(),
        vec![Arc::new(Column::new("k", 0))],
        ebatch.schema().as_ref(),
        Arc::new(datafusion::config::ConfigOptions::default()),
    )?;
    let mut eeng = InMemoryGroupedEngine::try_new(
        ebatch.schema(),
        vec![Arc::new(lower)],
        vec![SortOptions::default()],
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 1,
        )))],
        GroupEmitOrder::Unordered,
        InputOrderHint::Unsorted,
        None,
        None,
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        MemoryConsumer::new("test_expr_key").register(&pool),
    )?;
    assert_eq!(eeng.exact_partition_cols, vec![false, false]);
    assert!(matches!(
        eeng.ingest_batch(ebatch)?,
        IngestOutcome::Accepted
    ));
    assert!(
        eeng.prepare_emission(4, CooperativeBudget::default(), &mut Instant::now())
            .await?
    );
    let egb = eeng.next_grouped_batch(4, 8192)?.unwrap();
    let ek = egb
        .batch
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(
        (0..4).map(|i| ek.value(i)).collect::<Vec<_>>(),
        ["aBc", "abc", "ABC", "Abc"]
    );
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn non_column_partition_key_protects_all_columns_on_open_batches() -> Result<()> {
    use datafusion::arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use datafusion::physical_expr::PhysicalExpr;

    #[derive(Debug, Hash, Eq, PartialEq)]
    struct OpaqueColumn(Column);
    impl std::fmt::Display for OpaqueColumn {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.0.fmt(f)
        }
    }
    impl PhysicalExpr for OpaqueColumn {
        fn data_type(&self, s: &Schema) -> Result<DataType> {
            self.0.data_type(s)
        }
        fn nullable(&self, s: &Schema) -> Result<bool> {
            self.0.nullable(s)
        }
        fn evaluate(
            &self,
            b: &RecordBatch,
        ) -> Result<datafusion::logical_expr::ColumnarValue> {
            self.0.evaluate(b)
        }
        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![]
        }
        fn with_new_children(
            self: Arc<Self>,
            c: Vec<Arc<dyn PhysicalExpr>>,
        ) -> Result<Arc<dyn PhysicalExpr>> {
            assert!(c.is_empty());
            Ok(self)
        }
        fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.0.fmt_sql(f)
        }
    }

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let batch = RecordBatch::try_from_iter(vec![
        (
            "raw",
            Arc::new(StringViewArray::from(vec!["7", "7", "7"])) as ArrayRef,
        ),
        ("ord", Arc::new(Int64Array::from(vec![3, 1, 2]))),
        ("val", Arc::new(Int64Array::from(vec![30, 10, 20]))),
    ])?;
    let mut eng = InMemoryGroupedEngine::try_new(
        batch.schema(),
        vec![Arc::new(OpaqueColumn(Column::new("raw", 0)))],
        vec![SortOptions::default()],
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "ord", 1,
        )))],
        GroupEmitOrder::Unordered,
        InputOrderHint::Unsorted,
        None,
        Some(vec![false, true, false]),
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        MemoryConsumer::new("test_opaque_key").register(&pool),
    )?;
    assert_eq!(
        (&eng.partition_col_indices, &eng.exact_partition_cols),
        (&vec![true; 3], &vec![false; 3])
    );
    assert!(matches!(
        eng.ingest_batch(batch.slice(0, 2))?,
        IngestOutcome::Accepted
    ));
    assert!(matches!(
        eng.ingest_batch(batch.slice(2, 1))?,
        IngestOutcome::Accepted
    ));
    assert!(
        eng.prepare_emission(2, CooperativeBudget::default(), &mut Instant::now())
            .await?
    );

    // Open batch gathers all columns; closing batch still allows placeholders for omitted cols.
    let first = eng.next_grouped_batch(2, 8192)?.unwrap();
    assert!(!first.partition_ranges[0].is_complete);
    assert_eq!(
        first.batch,
        RecordBatch::try_new(
            batch.schema(),
            vec![
                Arc::new(StringViewArray::from(vec!["7", "7"])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )?
    );

    let second = eng.next_grouped_batch(2, 8192)?.unwrap();
    assert!(second.partition_ranges[0].is_complete);
    assert_eq!(
        second.batch,
        RecordBatch::try_new(
            batch.schema(),
            vec![
                Arc::new(StringViewArray::from(vec![""])) as ArrayRef,
                Arc::new(Int64Array::from(vec![3])),
                Arc::new(Int64Array::from(vec![0])),
            ],
        )?
    );
    assert!(eng.next_grouped_batch(2, 8192)?.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
