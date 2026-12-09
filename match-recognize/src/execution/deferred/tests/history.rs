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

use std::sync::Arc;

use crate::core::MatchMetadataColumn;
use crate::execution::deferred::{
    DeferredMetadataColumnOwner, DeferredSchemaColumnPlan, HistorySource,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};

#[test]
fn history_schema_rejects_missing_mistyped_and_duplicate_metadata() {
    let path = MatchMetadataColumn::PathId;
    let number = MatchMetadataColumn::MatchNumber;
    let metadata =
        |column| HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(column));
    for (schema, sources, expected) in [
        (
            Arc::new(Schema::new(vec![Field::new(
                "price",
                DataType::Int32,
                false,
            )])),
            vec![HistorySource::Input(0)],
            "missing required internal column",
        ),
        (
            Arc::new(Schema::new(vec![Field::new(
                path.as_ref(),
                DataType::Int32,
                false,
            )])),
            vec![metadata(path)],
            "Int64",
        ),
        (
            Arc::new(Schema::new(vec![
                path.arrow_field(),
                number.arrow_field(),
                path.arrow_field(),
            ])),
            vec![metadata(path), metadata(number), HistorySource::Input(0)],
            "duplicate internal column",
        ),
        (
            Arc::new(Schema::new(vec![
                path.arrow_field(),
                number.arrow_field(),
                number.arrow_field(),
            ])),
            vec![metadata(path), metadata(number), HistorySource::Input(0)],
            "duplicate internal column",
        ),
    ] {
        let error =
            DeferredSchemaColumnPlan::try_new_history(schema, sources).unwrap_err();
        let message = error.to_string();
        assert!(message.contains(expected), "{message}");
    }
}

#[test]
fn mixed_history_columns_move_in_order_through_cancel_and_resume()
-> datafusion::common::Result<()> {
    use super::{HistoryPreparation, MetadataEncoder};
    use crate::core::AbsoluteRow;
    use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
    use crate::execution::matching::path::{PathNode, PathStep, Sym};
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::DataFusionError;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let values: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(77)]));
    let source_schema =
        Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, true)]));
    let source = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&source_schema),
            vec![Arc::clone(&values)],
        )?],
        source_schema,
    )?;
    let width = COARSE_WORK_BATCH_SIZE + 4;
    let input_field = Arc::new(Field::new("v", DataType::Int32, true));
    let mut fields = vec![input_field; width];
    let mut sources = vec![HistorySource::Input(0); width];
    let mut expected = vec![Arc::clone(&values); width];
    let classifier: ArrayRef = Arc::new(StringArray::from(vec![Some("A"), None]));
    let path_id: ArrayRef = Arc::new(Int64Array::from(vec![1, 1]));
    for (i, column, array) in [
        (1, MatchMetadataColumn::Classifier, classifier),
        (COARSE_WORK_BATCH_SIZE, MatchMetadataColumn::PathId, path_id),
    ] {
        fields[i] = column.arrow_field();
        sources[i] =
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(column));
        expected[i] = array;
    }
    let schema = Arc::new(Schema::new(fields));
    let plan = DeferredSchemaColumnPlan::try_new_history(Arc::clone(&schema), sources)?;
    let encoder = MetadataEncoder::try_new(&plan, &[None, Some("A".into())])?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("mixed-history-assembly").register(&pool);
    let arena = [PathNode {
        step: PathStep {
            row: AbsoluteRow::new(0),
            sym: Sym::from_index(1),
            excluded: false,
        },
        prev: None,
        depth: 0,
    }];
    let mut preparing = HistoryPreparation::candidate_chunk(
        &plan,
        &source,
        &encoder,
        &arena,
        0..0,
        &[0],
        1..2,
        0,
        3,
        0,
        0,
        2,
        &memory,
        &mut |_| Ok(()),
    )?;
    while preparing.interleave_indices.len() < preparing.rows {
        assert!(
            preparing
                .advance(&plan, &source, &mut |_| Ok(()))?
                .is_none()
        );
    }
    let mut work = 0;
    let failed = preparing.advance(&plan, &source, &mut |units| {
        work += units;
        if work == 4 {
            return Err(DataFusionError::Execution("cancel assembly".into()));
        }
        Ok(())
    });
    assert!(
        matches!(failed, Err(DataFusionError::Execution(message)) if message == "cancel assembly")
    );
    assert_eq!(preparing.columns.len(), 2);
    assert_eq!(Arc::strong_count(&preparing.columns[1]), 1);
    assert!(
        preparing
            .advance(&plan, &source, &mut |_| Ok(()))?
            .is_none()
    );
    let result = preparing
        .advance(&plan, &source, &mut |_| Ok(()))?
        .expect("mixed history complete");
    assert_eq!(result.predicate_row, Some(0));
    assert_eq!(result.batch, RecordBatch::try_new(schema, expected)?);
    drop(preparing);
    assert_eq!(pool.reserved(), result.memory.size());
    drop(result);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn candidate_history_rejects_path_nodes_outside_retained_partition()
-> datafusion::common::Result<()> {
    use super::{HistoryPreparation, MetadataEncoder};
    use crate::core::AbsoluteRow;
    use crate::execution::matching::path::{PathNode, PathStep, Sym};
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let collection = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 2]))],
        )?],
        schema,
    )?;
    let plan = DeferredSchemaColumnPlan::try_new_history(
        Arc::new(Schema::new(vec![MatchMetadataColumn::PathId.arrow_field()])),
        vec![HistorySource::Encoded(
            DeferredMetadataColumnOwner::Metadata(MatchMetadataColumn::PathId),
        )],
    )?;
    let encoder = MetadataEncoder::try_new(&plan, &[None, Some("A".into())])?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("rejected-candidate-history").register(&pool);
    for row in [9, 11, 12] {
        let arena = [PathNode {
            step: PathStep {
                row: AbsoluteRow::new(row),
                sym: Sym::from_index(1),
                excluded: false,
            },
            prev: None,
            depth: 0,
        }];
        let error = HistoryPreparation::candidate_chunk(
            &plan,
            &collection,
            &encoder,
            &arena,
            0..0,
            &[0],
            0..0,
            0,
            1,
            10,
            10,
            11,
            &memory,
            &mut |_| Ok(()),
        )
        .expect_err("paths cannot silently lose rows outside their partition");
        assert!(
            error.to_string().contains("outside logical partition"),
            "{error}"
        );
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn same_batch_dictionary_history_fits_one_dictionary_copy()
-> datafusion::common::Result<()> {
    use super::HistoryPreparation;
    use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{
        ArrayRef, AsArray, DictionaryArray, Int32Array, StringArray, StructArray,
    };
    use datafusion::arrow::compute::take;
    use datafusion::arrow::datatypes::Int32Type;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let rows = COARSE_WORK_BATCH_SIZE;
    let values = Arc::new(StringArray::from(vec![
        "a".repeat(32 * 1024),
        "b".repeat(32 * 1024),
    ]));
    let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
        Int32Array::from_iter_values((0..rows).map(|row| (row % 2) as i32)),
        values,
    )?);
    let nested: ArrayRef = Arc::new(StructArray::new(
        vec![Arc::new(Field::new(
            "value",
            dictionary.data_type().clone(),
            false,
        ))]
        .into(),
        vec![Arc::clone(&dictionary)],
        None,
    ));
    for source in [dictionary, nested] {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "v",
            source.data_type().clone(),
            false,
        )]));
        let collection = BatchCollection::try_new(
            vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::clone(&source)],
            )?],
            Arc::clone(&schema),
        )?;
        let plan = DeferredSchemaColumnPlan::bind(
            schema,
            [HistorySource::Input(0)].into_iter(),
        )?;
        // Allow one dictionary plus coordinate and Arrow overhead, but not a
        // second dictionary copy, let alone one copy per selected row.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(
            source.get_array_memory_size() + 16 * 1024,
        ));
        let memory = MemoryConsumer::new("dictionary-history").register(&pool);
        let indices: Vec<_> = (0..rows).rev().collect();
        memory.try_grow(indices.capacity() * size_of::<usize>())?;
        let mut preparing =
            HistoryPreparation::try_new(&plan, indices, Vec::new(), 0, memory)?;
        let mut work = 0;
        assert!(
            preparing
                .advance(&plan, &collection, &mut |units| {
                    work += units;
                    Ok(())
                })?
                .is_none()
        );
        assert_eq!(work, rows);
        assert_eq!(preparing.source_batches, [0]);
        assert_eq!(preparing.interleave_indices.len(), rows);
        let prepared = preparing
            .advance(&plan, &collection, &mut |_| Ok(()))?
            .expect("one-column history is complete");
        let expected = take(
            source.as_ref(),
            &Int32Array::from_iter_values((0..rows as i32).rev()),
            None,
        )?;
        assert_eq!(prepared.batch.column(0).as_ref(), expected.as_ref());
        let gathered = if matches!(source.data_type(), DataType::Struct(_)) {
            prepared.batch.column(0).as_struct().column(0)
        } else {
            prepared.batch.column(0)
        };
        assert_eq!(gathered.as_dictionary::<Int32Type>().values().len(), 2);
        drop(preparing);
        assert_eq!(pool.reserved(), prepared.memory.size());
        drop(prepared);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn history_does_not_admit_unselected_string_payload() -> datafusion::common::Result<()> {
    use super::HistoryPreparation;
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{AsArray, StringArray};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let jumbo = "x".repeat(1 << 20);
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(vec![
            jumbo.as_str(),
            "selected",
        ]))],
    )?;
    let collection = BatchCollection::try_new(vec![batch], Arc::clone(&schema))?;
    let plan =
        DeferredSchemaColumnPlan::bind(schema, [HistorySource::Input(0)].into_iter())?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = MemoryConsumer::new("small-selected-history").register(&pool);
    let indices = vec![1];
    memory.try_grow(indices.capacity() * size_of::<usize>())?;
    let mut preparing =
        HistoryPreparation::try_new(&plan, indices, Vec::new(), 0, memory)?;
    assert!(
        preparing
            .advance(&plan, &collection, &mut |_| Ok(()))?
            .is_none()
    );
    let prepared = preparing
        .advance(&plan, &collection, &mut |_| Ok(()))?
        .unwrap();
    assert_eq!(
        prepared.batch.column(0).as_string::<i32>().value(0),
        "selected"
    );
    drop(preparing);
    drop(prepared);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn history_gather_preserves_custom_and_nested_run_end_encoded_fields()
-> datafusion::common::Result<()> {
    use super::HistoryPreparation;
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{
        Array, ArrayRef, Int32Array, RunArray, StructArray, make_array,
    };
    use datafusion::arrow::datatypes::Fields;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::collections::HashMap;

    let mut ends_meta = HashMap::new();
    ends_meta.insert("ends_tag".to_string(), "custom_ends".to_string());
    let mut vals_meta = HashMap::new();
    vals_meta.insert("vals_tag".to_string(), "custom_vals".to_string());
    let ree_type = DataType::RunEndEncoded(
        Arc::new(
            Field::new("custom_ends", DataType::Int32, false).with_metadata(ends_meta),
        ),
        Arc::new(
            Field::new("custom_vals", DataType::Int32, false).with_metadata(vals_meta),
        ),
    );
    let make_custom_ree = |ends: Vec<i32>,
                           vals: Vec<i32>|
     -> datafusion::common::Result<ArrayRef> {
        let run = RunArray::try_new(&Int32Array::from(ends), &Int32Array::from(vals))?;
        let data = run
            .to_data()
            .into_builder()
            .data_type(ree_type.clone())
            .build()?;
        Ok(make_array(data))
    };

    let nested_fields =
        Fields::from(vec![Field::new("inner_ree", ree_type.clone(), false)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("top_ree", ree_type.clone(), false),
        Field::new("nested", DataType::Struct(nested_fields.clone()), false),
    ]));
    let b0_top = make_custom_ree(vec![2, 3], vec![10, 20])?;
    let b0_nested: ArrayRef = Arc::new(StructArray::try_new(
        nested_fields.clone(),
        vec![make_custom_ree(vec![1, 3], vec![100, 200])?],
        None,
    )?);
    let b1_top = make_custom_ree(vec![2], vec![30])?;
    let b1_nested: ArrayRef = Arc::new(StructArray::try_new(
        nested_fields,
        vec![make_custom_ree(vec![2], vec![300])?],
        None,
    )?);
    let batch0 = RecordBatch::try_new(Arc::clone(&schema), vec![b0_top, b0_nested])?;
    let batch1 = RecordBatch::try_new(Arc::clone(&schema), vec![b1_top, b1_nested])?;
    let collection = BatchCollection::try_new(vec![batch0, batch1], Arc::clone(&schema))?;
    let plan = DeferredSchemaColumnPlan::bind(
        Arc::clone(&schema),
        [HistorySource::Input(0), HistorySource::Input(1)].into_iter(),
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("ree-history").register(&pool);
    let indices = vec![0, 2, 4];
    memory.try_grow(indices.capacity() * size_of::<usize>())?;
    let mut preparing =
        HistoryPreparation::try_new(&plan, indices, Vec::new(), 0, memory)?;
    assert!(
        preparing
            .advance(&plan, &collection, &mut |_| Ok(()))?
            .is_none()
    );
    let prepared = preparing
        .advance(&plan, &collection, &mut |_| Ok(()))?
        .unwrap();
    assert_eq!(prepared.batch.schema(), schema);
    assert_eq!(prepared.batch.column(0).data_type(), &ree_type);
    assert_eq!(
        prepared.batch.column(1).data_type(),
        schema.field(1).data_type()
    );
    let top_vals =
        datafusion::arrow::compute::cast(prepared.batch.column(0), &DataType::Int32)?;
    assert_eq!(
        top_vals.as_ref(),
        &Int32Array::from(vec![10, 20, 30]) as &dyn Array
    );
    let nested_struct = prepared
        .batch
        .column(1)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    let inner_vals =
        datafusion::arrow::compute::cast(nested_struct.column(0), &DataType::Int32)?;
    assert_eq!(
        inner_vals.as_ref(),
        &Int32Array::from(vec![100, 200, 300]) as &dyn Array
    );
    drop(preparing);
    drop(prepared);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn history_gathers_selected_narrow_view_dictionaries() -> datafusion::common::Result<()> {
    use super::HistoryPreparation;
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{
        ArrayRef, AsArray, DictionaryArray, Int8Array, StringViewArray, StructArray,
    };
    use datafusion::arrow::datatypes::Int8Type;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    for nested in [false, true] {
        let sources: Vec<ArrayRef> = (0..2)
            .map(|source| {
                let values = StringViewArray::from_iter_values(
                    (0..120).map(|i| format!("value-{}", source * 120 + i)),
                );
                let dict: ArrayRef = Arc::new(
                    DictionaryArray::<Int8Type>::try_new(
                        Int8Array::from(vec![119]),
                        Arc::new(values),
                    )
                    .unwrap(),
                );
                if nested {
                    Arc::new(StructArray::new(
                        vec![Field::new("d", dict.data_type().clone(), false)].into(),
                        vec![dict],
                        None,
                    )) as ArrayRef
                } else {
                    dict
                }
            })
            .collect();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "v",
            sources[0].data_type().clone(),
            false,
        )]));
        let batches = sources
            .iter()
            .map(|a| RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(a)]))
            .collect::<Result<Vec<_>, _>>()?;
        let collection = BatchCollection::try_new(batches, Arc::clone(&schema))?;
        let plan = DeferredSchemaColumnPlan::bind(
            Arc::clone(&schema),
            [HistorySource::Input(0)].into_iter(),
        )?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let memory = MemoryConsumer::new("narrow dictionary history").register(&pool);
        let indices = vec![1, 0];
        memory.try_grow(indices.capacity() * size_of::<usize>())?;
        let mut preparing =
            HistoryPreparation::try_new(&plan, indices, Vec::new(), 0, memory)?;
        assert!(
            preparing
                .advance(&plan, &collection, &mut |_| Ok(()))?
                .is_none()
        );
        let prepared = preparing
            .advance(&plan, &collection, &mut |_| Ok(()))?
            .unwrap();
        assert_eq!(prepared.batch.schema(), schema);
        let array = prepared.batch.column(0);
        let dict = if nested {
            array.as_struct().column(0)
        } else {
            array
        }
        .as_dictionary::<Int8Type>();
        assert_eq!(dict.values().len(), 2);
        assert_eq!(
            dict.values().as_string_view().value(dict.key(0).unwrap()),
            "value-239"
        );
        assert_eq!(
            dict.values().as_string_view().value(dict.key(1).unwrap()),
            "value-119"
        );
        drop(preparing);
        drop(prepared);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn candidate_chunk_prepends_leading_halo_with_non_match_metadata_and_bounds()
-> datafusion::common::Result<()> {
    use super::{HistoryPreparation, MetadataEncoder};
    use crate::core::{AbsoluteRow, SymbolId, classifier_bits_col_name};
    use crate::execution::matching::path::{PathNode, PathStep, Sym};
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::array::{
        ArrayRef, BooleanArray, Int32Array, Int64Array, StringArray,
    };
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let source_schema =
        Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
    let source = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&source_schema),
            vec![Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50, 60]))],
        )?],
        source_schema,
    )?;
    let sym_a = SymbolId::try_new(1, 2).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Arc::new(Field::new("v", DataType::Int32, false)),
        MatchMetadataColumn::PathId.arrow_field(),
        MatchMetadataColumn::MatchNumber.arrow_field(),
        MatchMetadataColumn::MatchSequenceNumber.arrow_field(),
        MatchMetadataColumn::Classifier.arrow_field(),
        MatchMetadataColumn::Excluded.arrow_field(),
        Arc::new(Field::new(
            classifier_bits_col_name("A"),
            DataType::Boolean,
            true,
        )),
    ]));
    let plan = DeferredSchemaColumnPlan::try_new_history(
        Arc::clone(&schema),
        vec![
            HistorySource::Input(0),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::PathId,
            )),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::MatchNumber,
            )),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::MatchSequenceNumber,
            )),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::Classifier,
            )),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::Excluded,
            )),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Classifier(sym_a)),
        ],
    )?;
    let encoder = MetadataEncoder::try_new(&plan, &[None, Some("A".into())])?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("leading-halo-chunk").register(&pool);
    // Collection head = 10, partition starts at 11 (row 10 belongs to an earlier
    // partition), match occupies rows 13..15, trailing halo is row 15.
    let arena = [
        PathNode {
            step: PathStep {
                row: AbsoluteRow::new(13),
                sym: Sym::from_index(1),
                excluded: true,
            },
            prev: None,
            depth: 0,
        },
        PathNode {
            step: PathStep {
                row: AbsoluteRow::new(14),
                sym: Sym::from_index(1),
                excluded: false,
            },
            prev: Some(0),
            depth: 1,
        },
    ];
    let mut preparing = HistoryPreparation::candidate_chunk(
        &plan,
        &source,
        &encoder,
        &arena,
        11..13,
        &[1, 0],
        15..16,
        1,
        7,
        10,
        11,
        16,
        &memory,
        &mut |_| Ok(()),
    )?;
    let prepared = loop {
        if let Some(batch) = preparing.advance(&plan, &source, &mut |_| Ok(()))? {
            break batch;
        }
    };
    assert_eq!(prepared.predicate_row, Some(3));
    let expected = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![20, 30, 40, 50, 60])) as ArrayRef,
            Arc::new(Int64Array::from(vec![2, 2, 2, 2, 2])),
            Arc::new(Int64Array::from(vec![7, 7, 7, 7, 7])),
            Arc::new(Int64Array::from(vec![-1, -1, 1, 2, -1])),
            Arc::new(StringArray::from(vec![
                None,
                None,
                Some("A"),
                Some("A"),
                None,
            ])),
            Arc::new(BooleanArray::from(vec![false, false, true, false, false])),
            Arc::new(BooleanArray::from(vec![false, false, true, true, false])),
        ],
    )?;
    assert_eq!(prepared.batch, expected);
    drop(preparing);
    drop(prepared);
    assert_eq!(pool.reserved(), 0);

    for bad_preceding in [10..12, 12..14] {
        let error = HistoryPreparation::candidate_chunk(
            &plan,
            &source,
            &encoder,
            &arena,
            bad_preceding,
            &[1, 0],
            0..0,
            1,
            7,
            10,
            11,
            16,
            &memory,
            &mut |_| Ok(()),
        )
        .expect_err("preceding halo outside partition or overlapping path must fail");
        assert!(
            error.to_string().contains("outside logical partition"),
            "{error}"
        );
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}
