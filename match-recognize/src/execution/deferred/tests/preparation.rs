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

use std::sync::Mutex;

use crate::core::MatchMetadataColumn;
use datafusion::arrow::array::{Int64Array, StringArray};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::config::ConfigOptions;
use datafusion::common::utils::memory::get_record_batch_memory_size;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::logical_expr::{ColumnarValue, Operator, Volatility, create_udf};
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, LoweredAggregate};
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;

use crate::execution::deferred::compiler::{
    DeferredAggregateOperation, DeferredPredicateProgram,
};
use crate::execution::deferred::runtime::DeferredOperationDelta;
use crate::execution::deferred::{
    DeferredMetadataColumnOwner, DeferredSchemaColumnPlan, HistorySource,
};

use super::*;

fn run_prepare(
    program: &Arc<BoundHistoryProgram>,
    memory: &MemoryReservation,
    batch: RecordBatch,
) -> Result<PreparedInputs> {
    let input_memory = memory.new_empty();
    input_memory.try_grow(get_record_batch_memory_size(&batch))?;
    let history = PreparedHistoryBatch {
        batch,
        predicate_row: None,
        memory: input_memory,
    };
    program.prepare_inputs(
        program.predicates[1].as_ref().unwrap(),
        memory,
        history,
        &mut |_| Ok(()),
    )
}

#[test]
fn prepare_inputs_skips_fallible_and_volatile_inputs_on_filtered_out_rows() -> Result<()>
{
    let history_schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, false),
        Field::new("flag", DataType::Boolean, true),
        MatchMetadataColumn::PathId.arrow_field().as_ref().clone(),
    ]));
    let trace = Arc::new(Mutex::new(Vec::<i64>::new()));
    let observed = Arc::clone(&trace);
    let udf = create_udf(
        "record_i",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args: &[ColumnarValue]| {
            let ColumnarValue::Array(array) = &args[0] else {
                unreachable!("expected i array");
            };
            let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
            observed.lock().unwrap().extend_from_slice(values.values());
            Ok(args[0].clone())
        }),
    );
    let i_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("i", 0));
    let flag_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("flag", 1));
    let denom: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&i_col),
        Operator::Minus,
        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
    ));
    let fallible_div: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int64(Some(12)))),
        Operator::Divide,
        denom,
    ));
    let volatile_order: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "record_i",
        Arc::new(udf),
        vec![i_col],
        Arc::new(history_schema.field(0).clone()),
        Arc::new(ConfigOptions::new()),
    ));
    let aggregate = Arc::new(
        AggregateExprBuilder::new(
            datafusion::functions_aggregate::array_agg::array_agg_udaf(),
            vec![fallible_div],
        )
        .order_by(vec![PhysicalSortExpr {
            expr: volatile_order,
            options: Default::default(),
        }])
        .schema(Arc::clone(&history_schema))
        .alias("ordered")
        .build()?,
    );
    let op = DeferredAggregateOperation::new(LoweredAggregate {
        aggregate: Arc::clone(&aggregate),
        filter: Some(flag_col),
        order_bys: Vec::new(),
    });
    assert_eq!(op.input_exprs.len(), 2);
    let plan = DeferredSchemaColumnPlan::try_new_history(
        Arc::clone(&history_schema),
        vec![
            HistorySource::Input(0),
            HistorySource::Input(1),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::PathId,
            )),
        ],
    )?;
    let program = BoundHistoryProgram::try_new(
        vec![op],
        DeferredPredicateProgram {
            expressions: vec![None, None],
            schema: Arc::new(Schema::new(vec![aggregate.field()])),
            extra_columns: vec![],
        },
        plan,
        &[None, Some("A".into())],
    )?;

    let make_batch = |rows: &[i64], flags: &[Option<bool>]| -> Result<RecordBatch> {
        RecordBatch::try_new(
            Arc::clone(&history_schema),
            vec![
                Arc::new(Int64Array::from(rows.to_vec())),
                Arc::new(BooleanArray::from(flags.to_vec())),
                Arc::new(Int64Array::from(vec![1; rows.len()])),
            ],
        )
        .map_err(Into::into)
    };
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("prepare-filter-test").register(&pool);

    // 1) All false / NULL: skip both fallible argument and volatile ordering.
    let skipped = run_prepare(
        &program,
        &memory,
        make_batch(&[1, 1], &[Some(false), None])?,
    )?;
    assert!(matches!(
        skipped.delta.operations[0],
        DeferredOperationDelta::Skipped
    ));
    assert!(trace.lock().unwrap().is_empty());
    drop(skipped);
    assert_eq!(pool.reserved(), 0);

    // 2) Partial mask: evaluate only selected rows (skip i = 1 rows).
    let partial = run_prepare(
        &program,
        &memory,
        make_batch(&[1, 2, 1, 4], &[Some(false), Some(true), None, Some(true)])?,
    )?;
    let DeferredOperationDelta::Values(values) = &partial.delta.operations[0] else {
        panic!("expected materialized values for partial selection");
    };
    assert_eq!(
        values[0]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[12, 4]
    );
    assert_eq!(
        values[1]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[2, 4]
    );
    assert_eq!(*trace.lock().unwrap(), [2, 4]);
    drop(partial);
    assert_eq!(pool.reserved(), 0);

    // 3) All true: evaluate directly on the batch without dropping rows.
    trace.lock().unwrap().clear();
    let full = run_prepare(
        &program,
        &memory,
        make_batch(&[2, 4], &[Some(true), Some(true)])?,
    )?;
    let DeferredOperationDelta::Values(values) = &full.delta.operations[0] else {
        panic!("expected materialized values for full selection");
    };
    assert_eq!(
        values[0]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[12, 4]
    );
    assert_eq!(*trace.lock().unwrap(), [2, 4]);
    drop(full);
    assert_eq!(pool.reserved(), 0);

    // 4) Selected failing row still raises division by zero and releases memory.
    let err = run_prepare(
        &program,
        &memory,
        make_batch(&[1, 1], &[Some(false), Some(true)])?,
    )
    .err()
    .expect("selected i = 1 row must trigger divide by zero");
    assert!(
        err.to_string().to_ascii_lowercase().contains("divide"),
        "{err}"
    );
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn prepare_inputs_partial_filter_skips_unreferenced_columns_and_refunds_denial()
-> Result<()> {
    let history_schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, false),
        Field::new("flag", DataType::Boolean, false),
        Field::new("jumbo", DataType::Utf8, false),
        MatchMetadataColumn::PathId.arrow_field().as_ref().clone(),
    ]));
    let i_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("i", 0));
    let flag_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("flag", 1));
    let aggregate = Arc::new(
        AggregateExprBuilder::new(
            datafusion::functions_aggregate::sum::sum_udaf(),
            vec![Arc::clone(&i_col)],
        )
        .schema(Arc::clone(&history_schema))
        .alias("s")
        .build()?,
    );
    let op = DeferredAggregateOperation::new(LoweredAggregate {
        aggregate: Arc::clone(&aggregate),
        filter: Some(flag_col),
        order_bys: Vec::new(),
    });
    let plan = DeferredSchemaColumnPlan::try_new_history(
        Arc::clone(&history_schema),
        vec![
            HistorySource::Input(0),
            HistorySource::Input(1),
            HistorySource::Input(2),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::PathId,
            )),
        ],
    )?;
    let program = BoundHistoryProgram::try_new(
        vec![op],
        DeferredPredicateProgram {
            expressions: vec![None, None],
            schema: Arc::new(Schema::new(vec![aggregate.field()])),
            extra_columns: vec![],
        },
        plan,
        &[None, Some("A".into())],
    )?;

    let jumbo = "x".repeat(1 << 20);
    let batch = RecordBatch::try_new(
        Arc::clone(&history_schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
            Arc::new(BooleanArray::from(vec![false, true, false, true])),
            Arc::new(StringArray::from(vec![
                jumbo.as_str(),
                jumbo.as_str(),
                "a",
                "b",
            ])),
            Arc::new(Int64Array::from(vec![1, 1, 1, 1])),
        ],
    )?;
    let input_bytes = get_record_batch_memory_size(&batch);

    // Pool leaves only 4 KiB above the input batch: filtering the 2 MiB
    // unreferenced jumbo column would fail, whereas filtering only `i` fits.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(input_bytes + 4096));
    let memory = MemoryConsumer::new("prepare-tight-filter").register(&pool);
    let prepared = run_prepare(&program, &memory, batch.clone())?;
    let DeferredOperationDelta::Values(values) = &prepared.delta.operations[0] else {
        panic!("expected filtered i array");
    };
    assert_eq!(
        values[0]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[20, 40]
    );
    drop(prepared);
    assert_eq!(pool.reserved(), 0);

    // Deny specifically when filter_referenced_batch tries to admit the
    // filtered `i` column after allocating its output column vector.
    let denied_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(
        batch.num_columns() * size_of::<ArrayRef>(),
    ));
    let denied_memory =
        MemoryConsumer::new("prepare-denied-filter").register(&denied_pool);
    let mask = batch
        .column(1)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let err = filter_referenced_batch(&batch, mask, &[i_col], &denied_memory)
        .err()
        .expect("tight pool must deny filtered column allocation");
    assert!(
        matches!(err, DataFusionError::ResourcesExhausted(_)),
        "{err}"
    );
    assert_eq!(denied_pool.reserved(), 0);
    Ok(())
}

#[test]
fn referenced_filter_accounts_for_selected_strings() -> Result<()> {
    let jumbo = "x".repeat(1 << 20);
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, false)])),
        vec![Arc::new(StringArray::from(vec![
            jumbo.as_str(),
            "selected",
        ]))],
    )?;
    let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("v", 0));
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = MemoryConsumer::new("selected-filter-payload").register(&pool);
    let denied = filter_referenced_batch(
        &batch,
        &BooleanArray::from(vec![true, false]),
        &[Arc::clone(&column)],
        &memory,
    );
    assert!(matches!(
        denied,
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(pool.reserved(), 0);
    let filtered = filter_referenced_batch(
        &batch,
        &BooleanArray::from(vec![false, true]),
        &[column],
        &memory,
    )?;
    assert_eq!(
        filtered.batch.column(0).as_ref(),
        &StringArray::from(vec!["selected"]) as &dyn Array,
    );
    drop(filtered);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn partial_filter_preserves_custom_ree_fields_inside_and_outside_structs() -> Result<()> {
    use datafusion::arrow::array::{
        AsArray, Int32Array, RunArray, StructArray, make_array,
    };
    use datafusion::arrow::datatypes::Fields;

    let ree_type = DataType::RunEndEncoded(
        Arc::new(
            Field::new("custom_ends", DataType::Int32, false).with_metadata(
                std::collections::HashMap::from([(
                    "ends_tag".to_string(),
                    "ends_metadata".to_string(),
                )]),
            ),
        ),
        Arc::new(
            Field::new("custom_values", DataType::Int32, false).with_metadata(
                std::collections::HashMap::from([(
                    "values_tag".to_string(),
                    "values_metadata".to_string(),
                )]),
            ),
        ),
    );
    let make_ree = |values: Vec<i32>| -> Result<ArrayRef> {
        let run =
            RunArray::try_new(&Int32Array::from(vec![2, 4]), &Int32Array::from(values))?;
        Ok(make_array(
            run.to_data()
                .into_builder()
                .data_type(ree_type.clone())
                .build()?,
        ))
    };
    let nested_fields = Fields::from(vec![Field::new("inner", ree_type.clone(), false)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("top", ree_type.clone(), false),
        Field::new("nested", DataType::Struct(nested_fields.clone()), false),
        Field::new("flag", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            make_ree(vec![10, 20])?,
            Arc::new(StructArray::try_new(
                nested_fields,
                vec![make_ree(vec![100, 200])?],
                None,
            )?),
            Arc::new(BooleanArray::from(vec![false, true, false, true])),
        ],
    )?;
    let operations = (0..2)
        .map(|index| {
            let input: Arc<dyn PhysicalExpr> =
                Arc::new(Column::new(schema.field(index).name(), index));
            let aggregate = AggregateExprBuilder::new(
                datafusion::functions_aggregate::count::count_udaf(),
                vec![input],
            )
            .schema(Arc::clone(&schema))
            .alias(format!("count_{index}"))
            .build()?;
            Ok(DeferredAggregateOperation::new(LoweredAggregate {
                aggregate: Arc::new(aggregate),
                filter: Some(Arc::new(Column::new("flag", 2))),
                order_bys: vec![],
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    let predicate_schema = Arc::new(Schema::new(
        operations
            .iter()
            .map(|operation| operation.lowered.aggregate.field())
            .collect::<Vec<_>>(),
    ));
    let program = BoundHistoryProgram::try_new(
        operations,
        DeferredPredicateProgram {
            expressions: vec![None, None],
            schema: predicate_schema,
            extra_columns: vec![],
        },
        DeferredSchemaColumnPlan::try_new(Arc::clone(&schema))?,
        &[None, Some("A".into())],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("custom-ree-filter").register(&pool);
    let prepared = run_prepare(&program, &memory, batch)?;
    for (index, expected) in [vec![10, 20], vec![100, 200]].into_iter().enumerate() {
        let DeferredOperationDelta::Values(arguments) = &prepared.delta.operations[index]
        else {
            panic!("expected partially filtered arguments");
        };
        let array = &arguments[0];
        assert_eq!(array.len(), 2);
        assert_eq!(array.data_type(), schema.field(index).data_type());
        array.to_data().validate_full()?;
        let encoded = if index == 0 {
            array
        } else {
            array.as_struct().column(0)
        };
        assert_eq!(encoded.data_type(), &ree_type);
        let decoded = datafusion::arrow::compute::cast(encoded, &DataType::Int32)?;
        assert_eq!(decoded.as_ref(), &Int32Array::from(expected) as &dyn Array);
    }
    drop(prepared);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
