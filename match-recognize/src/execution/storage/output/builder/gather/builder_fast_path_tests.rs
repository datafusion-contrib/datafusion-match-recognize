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
use crate::core::{
    EmptyMatchesMode, MatchRecognizeOutputSpec, NormalizedPattern, Pattern, RowsPerMatch,
    Symbol,
};
use crate::execution::common::memory::new_unbounded_state_memory;
use crate::execution::matching::{ExecutableOutputPlan, OutputPartitionBindings};
use crate::nfa::CompiledAutomaton;
use datafusion::arrow::array::{Array, BooleanArray, Int32Array};
use datafusion::arrow::datatypes::{DataType, Field, Metadata};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;

fn test_case(
    projection: Vec<usize>,
    partitioned: bool,
) -> (OutputBatchBuilder, BatchCollection) {
    case_with_values(projection, partitioned, Int32Array::from(vec![10, 20, 30]))
}

fn case_with_values(
    projection: Vec<usize>,
    partitioned: bool,
    values: Int32Array,
) -> (OutputBatchBuilder, BatchCollection) {
    let rows = values.len();
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("p0", DataType::Int32, values.null_count() != 0),
            Field::new("p1", DataType::Int32, false),
            Field::new("p2", DataType::Int32, false),
            Field::new(crate::core::symbol_col_name("A"), DataType::Boolean, false),
        ],
        Metadata::new().with("test_case", "metadata"),
    ));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(values),
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|row| 40 + 10 * row as i32),
            )),
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|row| 70 + 10 * row as i32),
            )),
            Arc::new(BooleanArray::from(vec![true; rows])),
        ],
    )
    .unwrap();
    let batches = BatchCollection::try_new(vec![batch], Arc::clone(&schema)).unwrap();
    let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
    let compiled = CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap();
    let spec = MatchRecognizeOutputSpec::new(projection, Vec::new(), Vec::new());
    let resolved = ExecutableOutputPlan::try_rows(
        schema.as_ref(),
        spec,
        Arc::from([]),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &compiled,
    )
    .unwrap();
    let output_bindings = OutputPartitionBindings::try_new(
        schema.as_ref(),
        resolved.as_ref(),
        partitioned.then(|| Arc::new(Column::new("p0", 0)) as Arc<dyn PhysicalExpr>),
    )
    .unwrap();
    (
        OutputBatchBuilder::try_new(
            Arc::clone(resolved.stream()),
            16,
            output_bindings.visible(),
            3,
            new_unbounded_state_memory().new_empty(),
        )
        .unwrap(),
        batches,
    )
}

fn materialize(
    builder: &mut OutputBatchBuilder,
    batches: &BatchCollection,
    rows: impl IntoIterator<Item = OutputRowRef>,
) -> RecordBatch {
    let source = FlushSource::try_new(batches, 0, None, Some(0)).unwrap();
    gather_from_source(builder, &source, rows).batch
}

fn stage_gather_rows(builder: &mut OutputBatchBuilder, rows: &[OutputRowRef]) {
    let old_bytes = builder.row_refs.capacity() * size_of::<OutputRowRef>();
    builder.row_refs = Vec::new();
    builder.memory.shrink(old_bytes.min(builder.memory.size()));
    try_reserve_accounted(
        &mut builder.row_refs,
        &builder.memory,
        rows.len(),
        "test gather rows",
    )
    .unwrap();
    builder.row_refs.extend_from_slice(rows);
}

fn gather_from_source(
    builder: &mut OutputBatchBuilder,
    source: &FlushSource<'_>,
    rows: impl IntoIterator<Item = OutputRowRef>,
) -> GatherBatch {
    let rows = rows.into_iter().collect::<Vec<_>>();
    stage_gather_rows(builder, &rows);
    let plan = gather_plan(builder, source, &mut |_| Ok(())).unwrap();
    let mut source_slice = contiguous_source(source, &plan, &mut |_| Ok(())).unwrap();
    gather_input(builder, source, &plan, &mut source_slice, &mut |_| Ok(())).unwrap()
}

fn assert_values(output: &RecordBatch, names: Vec<&str>, expected: Vec<Option<i32>>) {
    assert_eq!(
        output
            .schema()
            .fields()
            .iter()
            .map(|field| field.name())
            .collect::<Vec<_>>(),
        names
    );
    assert_eq!(
        output
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn gather_projection_and_source_table_preserves_full_values_and_identity_reuse() {
    for (projection, rows, split, expected, reuse) in [
        (
            vec![1, 0, 2],
            vec![Some(0), Some(1), Some(2)],
            false,
            vec![
                vec![Some(40), Some(50), Some(60)],
                vec![Some(10), Some(20), Some(30)],
                vec![Some(70), Some(80), Some(90)],
            ],
            true,
        ),
        (
            vec![0],
            vec![Some(0), Some(0), Some(1)],
            false,
            vec![vec![Some(10), Some(10), Some(20)]],
            false,
        ),
        (
            vec![0],
            vec![Some(2), Some(0)],
            false,
            vec![vec![Some(30), Some(10)]],
            false,
        ),
        (
            vec![0],
            vec![Some(0), Some(1), Some(2), None],
            false,
            vec![vec![Some(10), Some(20), Some(30), None]],
            false,
        ),
        (
            vec![0],
            vec![Some(0), Some(1), Some(2)],
            true,
            vec![vec![Some(10), Some(20), Some(30)]],
            false,
        ),
        (
            vec![],
            vec![Some(0), Some(1), Some(2)],
            false,
            vec![],
            false,
        ),
    ] {
        let (mut builder, batches) = test_case(projection.clone(), false);
        let source = if split {
            BatchCollection::try_new(
                vec![batches.batch(0).slice(0, 2), batches.batch(0).slice(2, 1)],
                Arc::clone(batches.schema()),
            )
            .unwrap()
        } else {
            batches
        };
        let row_count = rows.len();
        let output = materialize(
            &mut builder,
            &source,
            rows.into_iter().map(|row| {
                row.map_or(OutputRowRef::Virtual, |row| {
                    OutputRowRef::Input(AbsoluteRow::new(row))
                })
            }),
        );
        assert_eq!(
            (output.num_rows(), output.num_columns()),
            (row_count, projection.len())
        );
        assert_eq!(
            output.schema().metadata().get("test_case"),
            Some(&"metadata".to_string())
        );
        for (column, values) in expected.into_iter().enumerate() {
            assert_eq!(
                output.schema().field(column).name(),
                &format!("p{}", projection[column])
            );
            assert_eq!(output.column(column).as_ref(), &Int32Array::from(values));
            if reuse {
                assert!(Arc::ptr_eq(
                    output.column(column),
                    source.batch(0).column(projection[column])
                ));
            }
        }
    }
}

#[test]
fn compact_string_view_admits_small_slice_of_large_allocation() -> Result<()> {
    use datafusion::arrow::array::{StringViewArray, StringViewBuilder};
    use datafusion::arrow::buffer::Buffer;

    let value = "a non-inline string";
    let mut backing = vec![0_u8; 256 * 1024];
    backing[1..=value.len()].copy_from_slice(value.as_bytes());
    let slice = Buffer::from_vec(backing).slice_with_length(1, value.len());
    let mut builder = StringViewBuilder::new();
    let block = builder.append_block(slice);
    builder.try_append_view(block, 0, value.len() as u32)?;
    let array = Arc::new(builder.finish());
    let retained_bytes = array.get_array_memory_size();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
    let memory = MemoryConsumer::new("string-view-slice-test").register(&pool);
    assert!(memory.try_grow(retained_bytes).is_err());

    let compact = compact_byte_view_array(array);
    let compact_bytes = compact.get_array_memory_size();
    assert!(compact_bytes < retained_bytes);
    memory.try_grow(compact_bytes)?;
    assert_eq!(
        compact
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .value(0),
        value
    );
    Ok(())
}

#[test]
fn contiguous_gather_slices_preserve_nulls_and_own_retained_buffers() {
    for retained in [false, true] {
        for range in [0..2, 1..2, 1..3] {
            let (mut builder, mut batches) = case_with_values(
                vec![0],
                false,
                Int32Array::from(vec![Some(10), None, Some(30)]),
            );
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
            builder.memory =
                MemoryConsumer::new("contiguous-gather-test").register(&pool);
            let mut history = SharedHistoryBuffer::new(
                Arc::clone(batches.schema()),
                new_unbounded_state_memory().new_empty(),
            );
            let input = batches.batch(0).column(0);
            let retained_bytes = input.get_array_memory_size();
            let values = input.as_any().downcast_ref::<Int32Array>().unwrap();
            let expected_values = values.values().as_ptr().wrapping_add(range.start);
            let expected = values.iter().skip(range.start).take(range.len()).collect();
            if retained {
                history.append(batches.batch(0).clone()).unwrap();
                batches = BatchCollection::empty(Arc::clone(batches.schema()));
            }
            let result = {
                let source = FlushSource::try_new(
                    &batches,
                    if retained { 3 } else { 0 },
                    retained.then_some(&history),
                    Some(0),
                )
                .unwrap();
                gather_from_source(
                    &mut builder,
                    &source,
                    range.map(|row| OutputRowRef::Input(AbsoluteRow::new(row as u64))),
                )
            };
            let output = result
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            assert_eq!(output.values().as_ptr(), expected_values);
            assert!(result.memory.size() >= retained_bytes);
            history.prune(3);
            drop(history);
            drop(batches);
            drop(builder);
            assert_values(&result.batch, vec!["p0"], expected);
            assert_eq!(pool.reserved(), result.memory.size());
            drop(result);
            assert_eq!(pool.reserved(), 0);
        }
    }
}

#[test]
fn contiguous_gather_copies_when_retained_slice_buffers_exceed_the_pool() {
    let (mut builder, batches) = case_with_values(
        vec![0, 1],
        false,
        Int32Array::from_iter((0..1024).map(|row| (row != 1).then_some(row))),
    );
    let limit = 6 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    builder.memory = MemoryConsumer::new("slice-copy-fallback").register(&pool);
    let source_bytes = batches.batch(0).column(0).get_array_memory_size();
    assert!(source_bytes < limit);
    assert!(source_bytes + batches.batch(0).column(1).get_array_memory_size() > limit);
    let result = {
        let source = FlushSource::try_new(&batches, 0, None, Some(0)).unwrap();
        gather_from_source(
            &mut builder,
            &source,
            (1..3).map(|row| OutputRowRef::Input(AbsoluteRow::new(row))),
        )
    };
    for (column, expected) in [(0, vec![None, Some(2)]), (1, vec![Some(50), Some(60)])] {
        let input = batches
            .batch(0)
            .column(column)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let output = result
            .batch
            .column(column)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(output.iter().collect::<Vec<_>>(), expected);
        assert_ne!(
            output.values().as_ptr(),
            input.values().as_ptr().wrapping_add(1)
        );
    }
    assert!(result.memory.size() < source_bytes);
    drop(batches);
    drop(builder);
    assert_values(&result.batch, vec!["p0", "p1"], vec![None, Some(2)]);
    assert_eq!(pool.reserved(), result.memory.size());
    drop(result);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn atomic_gather_preserves_one_batch_and_virtual_partition_keys() {
    let (mut builder, batches) = test_case(vec![1, 0, 0], true);
    let source = FlushSource::try_new(&batches, 0, None, Some(0)).unwrap();
    let rows: Vec<_> = (0..65)
        .map(|index| match index % 3 {
            0 => OutputRowRef::Input(AbsoluteRow::ZERO),
            1 => OutputRowRef::VirtualFrom(AbsoluteRow::new(1)),
            _ => OutputRowRef::Input(AbsoluteRow::new(2)),
        })
        .collect();
    let output = gather_from_source(&mut builder, &source, rows.iter().copied()).batch;
    assert_eq!(output.num_rows(), rows.len());
    for (column, expected) in [
        [Some(40), None, Some(60)],
        [Some(10), Some(20), Some(30)],
        [Some(10), Some(20), Some(30)],
    ]
    .into_iter()
    .enumerate()
    {
        let values = output
            .column(column)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert!(
            values
                .iter()
                .zip(expected.into_iter().cycle())
                .all(|(value, expected)| value == expected)
        );
    }
}

#[test]
fn selected_edges_resolve_retained_coordinates_and_release_denied_work() -> Result<()> {
    use crate::core::MatchSummaryField;
    use crate::execution::matching::ExecutableOutputFinalizer;

    const ROWS: usize = 2 * COARSE_WORK_BATCH_SIZE + 1;
    const LIMIT: usize = 1 << 20;
    let values = Int32Array::from(vec![None, Some(20), Some(30)]);
    let batch = RecordBatch::try_from_iter([("value", Arc::new(values) as ArrayRef)])?;
    let batches = BatchCollection::try_new(
        vec![batch.slice(0, 1), batch.slice(1, 2)],
        batch.schema(),
    )?;
    let compiled = Arc::new(CompiledAutomaton::compile(
        &NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into()))),
        &["A".into()],
    )?);
    let summaries = [("first", false), ("last", true)]
        .into_iter()
        .enumerate()
        .map(|(id, (name, last))| {
            let field = MatchSummaryField::new(
                id,
                Arc::new(Field::new(name, DataType::Int32, true)),
            );
            ExecutableDirectCountSummary::new_edge(field, None, 0, last)
        })
        .collect();
    let plan = ExecutableOutputPlan::try_direct_counts(
        &batch.schema(),
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        Arc::from([]),
        summaries,
        &compiled,
    )?;
    let ExecutableOutputFinalizer::DirectCounts { summaries } = plan.finalizer() else {
        unreachable!()
    };
    // Position zero denotes an absent symbol; selected positions 1..=3 span two batches.
    let coordinates = [[3, 1, 0, 2], [1, 2, 3, 0]];
    let expected = [
        [Some(30), None, None, Some(20)],
        [None, Some(20), Some(30), None],
    ];

    for deny in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
        let memory = MemoryConsumer::new("edge-flush-test").register(&pool);
        let blocker = memory.new_empty();
        let mut builder = OutputBatchBuilder::try_new_direct_counts(
            Arc::clone(plan.stream()),
            Arc::clone(summaries),
            Arc::clone(&compiled),
            ROWS + 1,
            PartitionPassthrough::default(),
            ROWS + 1,
            memory,
        )?;
        let mut completed = |_| Ok(());
        builder.append_compact_rows(ROWS, 0, None, 1, 1, false, &mut completed)?;
        let mut work = CoarseWorkBatch::new(&mut completed);
        for row in 0..ROWS {
            let mut edges = coordinates.map(|column| column[row % 4]);
            builder.reserve_summary(edges.len())?;
            builder.append_summary(&mut edges, work.reporter())?;
            work.complete_one()?;
        }
        work.finish()?;

        if deny {
            blocker.try_grow(LIMIT - pool.reserved())?;
        }
        let result = builder.flush_collection(&batches, 0, None, &mut |_| Ok(()));
        if deny {
            assert!(matches!(
                result,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
        } else {
            let batch = result?.expect("the flush publishes one complete batch");
            assert_eq!((batch.num_rows(), batch.num_columns()), (ROWS, 2));
            for (column, values) in batch.columns().iter().zip(expected) {
                let expected =
                    Int32Array::from_iter(values.into_iter().cycle().take(ROWS));
                assert_eq!(column.as_ref(), &expected);
            }
            assert_eq!(builder.len(), 0);
        }
        drop(builder);
        drop(blocker);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn atomic_gather_merges_nested_dictionary_values_across_sources() {
    use datafusion::arrow::array::{
        DictionaryArray, FixedSizeListArray, Int8Array, StringArray,
    };
    use datafusion::arrow::datatypes::Int8Type;

    let source = |prefix| {
        let values = Arc::new(StringArray::from_iter_values(
            (0..100).map(|i| format!("{prefix}{i}")),
        ));
        let dictionary =
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0, 1]), values)
                .unwrap();
        let field = Arc::new(Field::new("item", dictionary.data_type().clone(), false));
        let array = Arc::new(FixedSizeListArray::new(
            field,
            1,
            Arc::new(dictionary),
            None,
        ));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            array.data_type().clone(),
            false,
        )]));
        RecordBatch::try_new(schema, vec![array]).unwrap()
    };
    let first = source("a");
    let schema = first.schema();
    // The 200 backing values exceed Int8 keys, but only four values are used.
    let batches =
        BatchCollection::try_new(vec![first, source("b")], Arc::clone(&schema)).unwrap();
    let pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
    let compiled = CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap();
    let output = ExecutableOutputPlan::try_rows(
        &schema,
        MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]),
        Arc::from([]),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &compiled,
    )
    .unwrap();
    let mut builder = OutputBatchBuilder::try_new(
        Arc::clone(output.stream()),
        16,
        PartitionPassthrough::default(),
        0,
        new_unbounded_state_memory().new_empty(),
    )
    .unwrap();
    let rows = [0, 2, 1, 3].into_iter().cycle().take(65);
    let output = materialize(
        &mut builder,
        &batches,
        rows.map(|row| OutputRowRef::Input(AbsoluteRow::new(row))),
    );
    assert_eq!(output.num_rows(), 65);
    let lists = output
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    let dictionary = lists
        .values()
        .as_any()
        .downcast_ref::<DictionaryArray<Int8Type>>()
        .unwrap();
    let values = dictionary
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (key, expected) in dictionary
        .keys()
        .iter()
        .zip(["a0", "b0", "a1", "b1"].into_iter().cycle())
    {
        assert_eq!(values.value(key.unwrap() as usize), expected);
    }
}

#[test]
fn atomic_gather_admission_cancellation_and_drop_release_retained_memory() {
    for mode in [
        "early denial",
        "drop",
        "cancel coordinates",
        "cancel column",
        "result denial",
    ] {
        let limit = if mode == "early denial" { 96 } else { 1 << 20 };
        let (mut builder, batches) = test_case(vec![0, 1], false);
        let batches = BatchCollection::try_new(
            (0..65).map(|_| batches.batch(0).slice(0, 1)).collect(),
            Arc::clone(batches.schema()),
        )
        .unwrap();
        let last_input = batches.batch(64).column(0);
        let original_handles = Arc::strong_count(last_input);
        for row in 0..325 {
            builder.inject_pending_input(AbsoluteRow::new(row / 5), 0, 1);
        }
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        builder.memory = MemoryConsumer::new("atomic-gather-test").register(&pool);
        let occupied = builder.memory.new_empty();
        let baseline = pool.reserved();
        let mut denied = false;
        let mut cancelled = false;
        let mut coordinate_reservation = None;
        let result = builder.flush_collection(&batches, 0, None, &mut |units| {
            // Validation and planning also report 325, but own no gather storage.
            if units == 325 && pool.reserved() > baseline {
                coordinate_reservation = Some(pool.reserved());
                if mode == "cancel coordinates" {
                    cancelled = true;
                    return Err(DataFusionError::Execution("gather cancelled".into()));
                }
            }
            // The copied column is retained before the 65 sources + 1 callback.
            if mode == "cancel column" && units == 66 {
                assert!(pool.reserved() > coordinate_reservation.unwrap());
                cancelled = true;
                return Err(DataFusionError::Execution("gather cancelled".into()));
            }
            // Coordinates are resolved and reserved before the native column.
            // Deny that column while leaving room for its source-reference scratch.
            if mode == "result denial" && units == 325 && pool.reserved() > 0 && !denied {
                occupied
                    .try_grow(limit - pool.reserved() - 65 * size_of::<&dyn Array>())?;
                denied = true;
            }
            Ok(())
        });
        match mode {
            "early denial" | "result denial" => {
                assert!(matches!(
                    result,
                    Err(DataFusionError::ResourcesExhausted(_))
                ));
                assert_eq!(
                    pool.reserved(),
                    occupied.size(),
                    "temporary gather reservations released"
                );
            }
            "cancel coordinates" | "cancel column" => {
                assert!(cancelled, "cancellation must reach live gather storage");
                assert!(result.unwrap_err().to_string().contains("gather cancelled"));
                assert_eq!(
                    pool.reserved(),
                    baseline,
                    "temporary reservations released before builder drop"
                );
                assert_eq!(builder.len(), 325);
                assert_eq!(Arc::strong_count(last_input), original_handles);
            }
            _ => assert_eq!(result.unwrap().unwrap().num_rows(), 325),
        }
        drop(builder);
        assert_eq!(pool.reserved(), occupied.size());
        occupied.free();
        assert_eq!(pool.reserved(), 0);
        assert_eq!(Arc::strong_count(last_input), original_handles);
    }
}

#[test]
fn source_resolution_locates_current_and_retained_rows_without_cloning() {
    let (mut builder, batches) = test_case(vec![0], false);
    let mut completed = |_| Ok(());
    let source = FlushSource::try_new(&batches, 0, None, Some(0)).unwrap();
    let (batch, row) = source.locate(1, &mut completed).unwrap();
    assert_eq!(row, 1);
    assert!(std::ptr::eq(source.batch(batch).unwrap(), batches.batch(0)));

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let reservation = MemoryConsumer::new("output-builder-history-test").register(&pool);
    let mut history = SharedHistoryBuffer::new(Arc::clone(batches.schema()), reservation);
    history.append(batches.batch(0).clone()).unwrap();
    let mut columns = batches.batch(0).columns().to_vec();
    columns[0] = Arc::new(Int32Array::from(vec![110, 120, 130]));
    let current = BatchCollection::try_new(
        vec![RecordBatch::try_new(Arc::clone(batches.schema()), columns).unwrap()],
        Arc::clone(batches.schema()),
    )
    .unwrap();
    let source = FlushSource::try_new(&current, 3, Some(&history), Some(0)).unwrap();
    assert_eq!(source.rows, 6);
    let rows = (0..6).map(|row| OutputRowRef::Input(AbsoluteRow::new(row)));
    let output = gather_from_source(&mut builder, &source, rows).batch;
    assert_values(
        &output,
        vec!["p0"],
        vec![
            Some(10),
            Some(20),
            Some(30),
            Some(110),
            Some(120),
            Some(130),
        ],
    );
}

#[test]
fn single_batch_primitive_edge_gather_handles_nulls_decimals_errors_and_pool_denial()
-> Result<()> {
    use datafusion::arrow::array::{Decimal128Array, TimestampMillisecondArray};

    let dec_type = DataType::Decimal128(15, 2);
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, true),
        Field::new("d", dec_type.clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(10), None, Some(30), Some(40)])),
            Arc::new(
                Decimal128Array::from(vec![Some(1050), Some(2075), None, Some(4099)])
                    .with_precision_and_scale(15, 2)?,
            ),
        ],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = MemoryConsumer::new("single-batch-edge-test").register(&pool);

    // 1. Int32 with origin offset, source NULL (row 1 -> pos 12), and absent symbol (pos 0).
    let positions = [14_u64, 0, 12, 11, 13];
    let (arr, arr_mem) = try_gather_single_batch_primitive_edge(
        &batch,
        0,
        &DataType::Int32,
        &positions,
        10,
        4,
        &memory,
    )?
    .expect("Int32 uses primitive direct gather");
    assert_eq!(
        arr.as_ref(),
        &Int32Array::from(vec![Some(40), None, None, Some(10), Some(30)])
    );
    assert_eq!(arr_mem.size(), arr.get_array_memory_size());
    drop((arr, arr_mem));
    assert_eq!(pool.reserved(), 0);

    // 2. Decimal128(15, 2) preserves exact precision/scale and NULLs.
    let (dec_arr, dec_mem) = try_gather_single_batch_primitive_edge(
        &batch,
        1,
        &dec_type,
        &[11, 13, 0, 12],
        10,
        4,
        &memory,
    )?
    .expect("Decimal128 uses primitive direct gather");
    assert_eq!(dec_arr.data_type(), &dec_type);
    assert_eq!(
        dec_arr.as_ref(),
        &Decimal128Array::from(vec![Some(1050), None, None, Some(2075)])
            .with_precision_and_scale(15, 2)?
    );
    drop((dec_arr, dec_mem));
    assert_eq!(pool.reserved(), 0);

    // 3. Out-of-bounds and preceding-origin coordinates return Internal error cleanly.
    assert!(
        try_gather_single_batch_primitive_edge(
            &batch,
            0,
            &DataType::Int32,
            &[15],
            10,
            4,
            &memory,
        )
        .is_err()
    );
    assert!(
        try_gather_single_batch_primitive_edge(
            &batch,
            0,
            &DataType::Int32,
            &[10],
            10,
            4,
            &memory,
        )
        .is_err()
    );
    assert!(
        try_gather_single_batch_primitive_edge(
            &batch,
            0,
            &DataType::Int32,
            &[VIRTUAL_DEFAULT_COORD],
            10,
            4,
            &memory,
        )
        .is_err()
    );
    assert_eq!(pool.reserved(), 0);

    // 4. Tight MemoryPool denial leaves zero leaked reservation and retries cleanly.
    let blocker = memory.new_empty();
    blocker.try_grow(4096)?;
    let denied = try_gather_single_batch_primitive_edge(
        &batch,
        1,
        &dec_type,
        &[11, 12, 13, 14],
        10,
        4,
        &memory,
    );
    assert!(matches!(
        denied,
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    drop(blocker);
    assert_eq!(pool.reserved(), 0);

    let (retry_arr, retry_mem) = try_gather_single_batch_primitive_edge(
        &batch,
        1,
        &dec_type,
        &[11, 12, 13, 14],
        10,
        4,
        &memory,
    )?
    .expect("retry succeeds once pool frees");
    assert_eq!(retry_arr.len(), 4);
    drop((retry_arr, retry_mem));

    // 5. Sliced input batch (non-byte-aligned validity offset), Timestamp timezone metadata,
    // and empty positions preserve values, nulls, and exact DataType.
    let ts_type = DataType::Timestamp(TimeUnit::Millisecond, Some(Arc::from("UTC")));
    let sliced_schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, true),
        Field::new("ts", ts_type.clone(), true),
    ]));
    let full_batch = RecordBatch::try_new(
        Arc::clone(&sliced_schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(1),
                None,
                Some(3),
                Some(4),
                None,
                Some(6),
            ])),
            Arc::new(
                TimestampMillisecondArray::from(vec![
                    Some(100),
                    Some(200),
                    None,
                    Some(400),
                    Some(500),
                    Some(600),
                ])
                .with_timezone("UTC"),
            ),
        ],
    )?;
    let sliced = full_batch.slice(1, 4);
    let (sliced_i, sliced_i_mem) = try_gather_single_batch_primitive_edge(
        &sliced,
        0,
        &DataType::Int32,
        &[23, 21, 0, 24, 22],
        20,
        4,
        &memory,
    )?
    .expect("sliced Int32 uses primitive direct gather");
    assert_eq!(
        sliced_i.as_ref(),
        &Int32Array::from(vec![Some(4), None, None, None, Some(3)])
    );
    drop((sliced_i, sliced_i_mem));

    let (sliced_ts, sliced_ts_mem) = try_gather_single_batch_primitive_edge(
        &sliced,
        1,
        &ts_type,
        &[24, 22, 21],
        20,
        4,
        &memory,
    )?
    .expect("sliced Timestamp uses primitive direct gather");
    assert_eq!(sliced_ts.data_type(), &ts_type);
    assert_eq!(
        sliced_ts.as_ref(),
        &TimestampMillisecondArray::from(vec![Some(500), None, Some(200)])
            .with_timezone("UTC")
    );
    drop((sliced_ts, sliced_ts_mem));

    let (empty_ts, empty_ts_mem) = try_gather_single_batch_primitive_edge(
        &sliced,
        1,
        &ts_type,
        &[],
        20,
        4,
        &memory,
    )?
    .expect("empty gather uses primitive direct gather");
    assert_eq!(empty_ts.len(), 0);
    assert_eq!(empty_ts.data_type(), &ts_type);
    drop((empty_ts, empty_ts_mem, memory));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

fn projection_builder(
    schema: &Schema,
    rows: usize,
    memory: MemoryReservation,
) -> Result<OutputBatchBuilder> {
    let compiled = CompiledAutomaton::compile(
        &NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into()))),
        &["A".into()],
    )?;
    let plan = ExecutableOutputPlan::try_rows(
        schema,
        MatchRecognizeOutputSpec::new(
            (0..schema.fields().len()).collect(),
            vec![],
            vec![],
        ),
        Arc::from([]),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        &compiled,
    )?;
    OutputBatchBuilder::try_new(
        Arc::clone(plan.stream()),
        rows,
        PartitionPassthrough::default(),
        0,
        memory,
    )
}

fn edge_builder(
    schema: &Schema,
    rows: usize,
    memory: MemoryReservation,
) -> Result<OutputBatchBuilder> {
    use crate::core::MatchSummaryField;
    use crate::execution::matching::ExecutableOutputFinalizer;

    let compiled = Arc::new(CompiledAutomaton::compile(
        &NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into()))),
        &["A".into()],
    )?);
    let summaries = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            ExecutableDirectCountSummary::new_edge(
                MatchSummaryField::new(
                    index,
                    Arc::new(field.as_ref().clone().with_nullable(true)),
                ),
                None,
                index,
                false,
            )
        })
        .collect();
    let plan = ExecutableOutputPlan::try_direct_counts(
        schema,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        Arc::from([]),
        summaries,
        &compiled,
    )?;
    let ExecutableOutputFinalizer::DirectCounts { summaries } = plan.finalizer() else {
        unreachable!()
    };
    OutputBatchBuilder::try_new_direct_counts(
        Arc::clone(plan.stream()),
        Arc::clone(summaries),
        compiled,
        rows,
        PartitionPassthrough::default(),
        0,
        memory,
    )
}

#[test]
fn overlapping_history_uses_single_batch_primitive_edge_gather() -> Result<()> {
    let batch = RecordBatch::try_from_iter([(
        "value",
        Arc::new(Int32Array::from(vec![Some(10), None, Some(30), Some(40)])) as ArrayRef,
    )])?;
    let schema = batch.schema();
    let mut history = SharedHistoryBuffer::new(
        Arc::clone(&schema),
        new_unbounded_state_memory().new_empty(),
    );
    for _ in 0..10 {
        history.append(batch.slice(0, 1))?;
    }
    history.append(batch.clone())?;
    let current = BatchCollection::try_new(vec![batch], Arc::clone(&schema))?;
    let positions = [14, 0, 12, 11, 13];
    let mut builder = edge_builder(
        &schema,
        positions.len(),
        new_unbounded_state_memory().new_empty(),
    )?;
    builder
        .append_compact_rows(positions.len(), 10, None, 1, 1, false, &mut |_| Ok(()))?;
    for position in positions {
        builder.reserve_summary(1)?;
        builder.append_summary(&mut [position], &mut |_| Ok(()))?;
    }
    let mut reported = 0;
    let output = builder
        .flush_collection(&current, 10, Some(&history), &mut |units| {
            reported += units;
            Ok(())
        })?
        .unwrap();
    // Validation (5), direct primitive gather (5), and final assembly (2).
    // Generic gathering would additionally report each physical row lookup.
    assert_eq!(reported, positions.len() + 7);
    assert_values(
        &output,
        vec!["__mr_count_summary_0"],
        vec![Some(40), None, None, Some(10), Some(30)],
    );
    assert!(builder.is_empty());
    Ok(())
}

#[test]
fn cyclic_four_batch_gather_deduplicates_dictionary_and_view_sources() -> Result<()> {
    use datafusion::arrow::array::{DictionaryArray, Int8Array, StringViewArray};

    const ROWS: usize = 4096;
    for dictionary in [false, true] {
        let mut batches = Vec::with_capacity(4);
        for batch in 0..4 {
            let value = format!("source {batch}: a non-inline string value");
            let values = Arc::new(StringViewArray::from(vec![value.as_str()]));
            let values: ArrayRef = if dictionary {
                Arc::new(DictionaryArray::<Int8Type>::try_new(
                    Int8Array::from(vec![0]),
                    values,
                )?)
            } else {
                values
            };
            batches.push(RecordBatch::try_from_iter([("value", values)])?);
        }
        let schema = batches[0].schema();
        let mut history = SharedHistoryBuffer::new(
            Arc::clone(&schema),
            new_unbounded_state_memory().new_empty(),
        );
        for batch in batches {
            history.append(batch)?;
        }
        let current = BatchCollection::empty(Arc::clone(&schema));
        // Unique sources fit; per-row source tables and view metadata do not.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(320 * 1024));
        let mut builder = projection_builder(
            &schema,
            ROWS,
            MemoryConsumer::new("cyclic-gather").register(&pool),
        )?;
        for row in 0..ROWS {
            builder.inject_pending_input(AbsoluteRow::new((row % 4) as u64), 0, 1);
        }
        let mut reports = Vec::new();
        let output = builder
            .flush_collection(&current, 4, Some(&history), &mut |units| {
                reports.push(units);
                Ok(())
            })?
            .unwrap();
        assert_eq!(output.num_rows(), ROWS);
        // The column reports exactly four distinct sources plus materialization.
        assert_eq!(reports[reports.len() - 3], 5);
        for row in 0..ROWS {
            let values = if dictionary {
                let array = output.column(0).as_dictionary::<Int8Type>();
                assert_eq!(array.values().len(), 4);
                array
                    .values()
                    .as_string_view()
                    .value(array.keys().value(row) as usize)
            } else {
                output.column(0).as_string_view().value(row)
            };
            assert_eq!(
                values,
                format!("source {}: a non-inline string value", row % 4)
            );
        }
        drop(builder);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn large_source_index_is_accounted_reused_and_released() -> Result<()> {
    const BATCHES: usize = 8192;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
    let memory = MemoryConsumer::new("large-gather-source-index").register(&pool);
    let mut sources = GatherSources::default();
    for index in 0..33 {
        assert_eq!(sources.index(SourceBatch::History(index), &memory)?, index);
    }
    let blocker = memory.new_empty();
    blocker.try_grow(2 * 1024 * 1024 - pool.reserved())?;
    assert!(matches!(
        sources.index(SourceBatch::History(33), &memory),
        Err(DataFusionError::ResourcesExhausted(_)),
    ));
    assert_eq!(sources.batches.len(), 33);
    assert!(sources.indices.is_empty());
    blocker.free();
    for index in 33..BATCHES {
        assert_eq!(sources.index(SourceBatch::History(index), &memory)?, index);
    }
    let retained = memory.size();
    for index in (0..BATCHES).rev() {
        assert_eq!(sources.index(SourceBatch::History(index), &memory)?, index);
    }
    assert_eq!(sources.batches.len(), BATCHES);
    assert_eq!(sources.indices.len(), BATCHES);
    assert_eq!(memory.size(), retained);
    assert!(
        retained
            >= sources.batches.capacity() * size_of::<SourceBatch>()
                + sources.index_bytes
    );
    drop(sources);
    drop(memory);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn run_end_gather_preserves_custom_fields_and_nullable_absent_rows() -> Result<()> {
    use datafusion::arrow::array::{RunArray, StructArray};

    let ends = Arc::new(
        Field::new("ends", DataType::Int32, false)
            .with_metadata(Metadata::new().with("role", "run boundaries")),
    );
    let values = Arc::new(
        Field::new("payload", DataType::Int32, false)
            .with_metadata(Metadata::new().with("role", "encoded values")),
    );
    let run_type = DataType::RunEndEncoded(ends, values);
    let nested_fields = vec![Arc::new(Field::new("nested", run_type.clone(), false))];
    let schema = Arc::new(Schema::new(vec![
        Field::new("runs", run_type.clone(), true),
        Field::new(
            "struct",
            DataType::Struct(nested_fields.clone().into()),
            true,
        ),
    ]));
    let mut batches = Vec::with_capacity(4);
    for value in 0..4 {
        let runs = RunArray::<Int32Type>::try_new(
            &Int32Array::from(vec![2]),
            &Int32Array::from(vec![value]),
        )?;
        let runs = make_array(
            runs.to_data()
                .into_builder()
                .data_type(run_type.clone())
                .build()?,
        );
        let nested = Arc::new(StructArray::try_new(
            nested_fields.clone().into(),
            vec![Arc::clone(&runs)],
            None,
        )?);
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![runs, nested],
        )?);
    }
    let current = BatchCollection::try_new(batches, Arc::clone(&schema))?;
    for edges in [false, true] {
        for absent in [false, true] {
            const ROWS: usize = 129;
            let mut builder = if edges {
                edge_builder(&schema, ROWS, new_unbounded_state_memory().new_empty())?
            } else {
                projection_builder(
                    &schema,
                    ROWS,
                    new_unbounded_state_memory().new_empty(),
                )?
            };
            if edges {
                builder
                    .append_compact_rows(ROWS, 0, None, 1, 1, false, &mut |_| Ok(()))?;
                for row in 0..ROWS {
                    let position = if absent && row == ROWS - 1 {
                        0
                    } else {
                        (2 * (row % 4) + 1) as u64
                    };
                    builder.reserve_summary(2)?;
                    builder.append_summary(&mut [position; 2], &mut |_| Ok(()))?;
                }
            } else {
                let rows: Vec<_> = (0..ROWS)
                    .map(|row| {
                        if absent && row == ROWS - 1 {
                            OutputRowRef::Virtual
                        } else {
                            OutputRowRef::Input(AbsoluteRow::new((2 * (row % 4)) as u64))
                        }
                    })
                    .collect();
                stage_gather_rows(&mut builder, &rows);
                builder.set_min_buffered_row(Some(0));
            }
            let output = builder
                .flush_collection(&current, 0, None, &mut |_| Ok(()))?
                .unwrap();
            for (column, field) in output.columns().iter().zip(output.schema().fields()) {
                assert_eq!(column.data_type(), field.data_type());
                column.to_data().validate_full()?;
            }
            let runs = output
                .column(0)
                .as_any()
                .downcast_ref::<RunArray<Int32Type>>()
                .unwrap();
            let DataType::RunEndEncoded(actual_ends, actual_values) = runs.data_type()
            else {
                unreachable!()
            };
            let DataType::RunEndEncoded(expected_ends, expected_values) = &run_type
            else {
                unreachable!()
            };
            assert_eq!(actual_ends, expected_ends);
            assert_eq!(actual_values.name(), expected_values.name());
            assert_eq!(actual_values.metadata(), expected_values.metadata());
            assert_eq!(actual_values.is_nullable(), absent);
            let values = runs.values().as_primitive::<Int32Type>();
            for row in 0..ROWS {
                let physical = runs.get_physical_index(row);
                if absent && row == ROWS - 1 {
                    assert!(values.is_null(physical));
                } else {
                    assert_eq!(values.value(physical), (row % 4) as i32);
                }
            }
            let nested = output.column(1).as_struct();
            assert_eq!(nested.null_count(), usize::from(absent));
            if !absent {
                if edges {
                    assert_eq!(
                        output
                            .schema()
                            .fields()
                            .iter()
                            .map(|f| (f.data_type(), f.is_nullable(), f.metadata()))
                            .collect::<Vec<_>>(),
                        schema
                            .fields()
                            .iter()
                            .map(|f| (f.data_type(), f.is_nullable(), f.metadata()))
                            .collect::<Vec<_>>(),
                    );
                } else {
                    assert_eq!(output.schema().fields(), schema.fields());
                }
            }
        }
    }
    Ok(())
}
