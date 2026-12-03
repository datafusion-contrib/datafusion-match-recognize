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

use datafusion::arrow::array::{BooleanArray, Int64Array};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::utils::memory::get_record_batch_memory_size;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, LoweredAggregate};
use datafusion::physical_expr::expressions::Column;

use crate::execution::deferred::DeferredSchemaColumnPlan;
use crate::execution::deferred::compiler::DeferredPredicateProgram;

use super::*;

fn materialize(
    columns: Vec<ArrayRef>,
    operations: &[(usize, Option<usize>)],
) -> Result<(PathDelta, Arc<dyn MemoryPool>)> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2048));
    let memory = MemoryConsumer::new("operation delta test").register(&pool);
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .enumerate()
            .map(|(index, column)| {
                Field::new(format!("c{index}"), column.data_type().clone(), true)
            })
            .collect::<Vec<_>>(),
    ));
    let column_expr = |index: usize| -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(schema.field(index).name(), index))
    };
    let operations = operations
        .iter()
        .enumerate()
        .map(|(index, &(argument, filter))| {
            let aggregate = AggregateExprBuilder::new(
                datafusion::functions_aggregate::sum::sum_udaf(),
                vec![column_expr(argument)],
            )
            .schema(Arc::clone(&schema))
            .alias(format!("s{index}"))
            .build()?;
            Ok(DeferredAggregateOperation::new(LoweredAggregate {
                aggregate: Arc::new(aggregate),
                filter: filter.map(column_expr),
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
    let batch = RecordBatch::try_new(schema, columns)?;
    let rows = batch.num_rows();
    let input_memory = memory.new_empty();
    input_memory.try_grow(get_record_batch_memory_size(&batch))?;
    let prepared = program.prepare_inputs(
        program.predicates[1].as_ref().unwrap(),
        &memory,
        PreparedHistoryBatch {
            batch,
            predicate_row: None,
            memory: input_memory,
        },
        &mut |_| Ok(()),
    )?;
    assert!(prepared.extras.is_none());
    let delta = prepared.delta;
    assert_eq!(delta.row_count, rows);
    // Production must retire input and scratch charges, leaving only the delta.
    #[expect(clippy::used_underscore_binding)]
    let delta_reserved = delta._local_memory.size();
    assert_eq!(pool.reserved(), delta_reserved);
    Ok((delta, pool))
}

fn int64_values(delta: &DeferredOperationDelta, argument: usize) -> Vec<i64> {
    let DeferredOperationDelta::Values(arguments) = delta else {
        panic!("expected materialized values");
    };
    arguments[argument]
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("test argument should remain Int64")
        .values()
        .to_vec()
}

#[test]
fn retained_charge_counts_shared_arguments_once_and_omits_rejected_buffers() -> Result<()>
{
    let shared = Arc::new(Int64Array::from(vec![2; 64])) as ArrayRef;
    let left = shared.slice(0, 4);
    let right = shared.slice(4, 4);
    // A short mask retains a large allocation that must not enter the delta.
    let rejected: ArrayRef = Arc::new(BooleanArray::from(vec![false; 4096]).slice(0, 4));
    let rejected_owner = Arc::downgrade(&rejected);
    // The 2 KiB pool fits the input plus one retained buffer, but not two.
    let (selected, pool) = materialize(
        vec![
            left,
            right,
            Arc::new(BooleanArray::from(vec![true; 4])),
            rejected,
        ],
        &[(0, Some(2)), (1, None), (0, Some(3))],
    )?;
    assert!(pool.reserved() >= shared.get_buffer_memory_size());
    assert!(pool.reserved() < 2 * shared.get_buffer_memory_size());
    assert!(rejected_owner.upgrade().is_none());
    assert_eq!(int64_values(&selected.operations[0], 0), [2; 4]);
    assert_eq!(int64_values(&selected.operations[1], 0), [2; 4]);
    assert!(matches!(
        selected.operations[2],
        DeferredOperationDelta::Skipped
    ));
    drop(selected);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn unfiltered_and_all_selected_operations_preserve_array_ownership() -> Result<()> {
    let selected_values: ArrayRef = Arc::new(Int64Array::from(vec![10, 40]));
    let (delta, pool) = materialize(
        vec![
            Arc::clone(&selected_values),
            Arc::new(BooleanArray::from(vec![true, true])),
            Arc::new(BooleanArray::from(vec![Some(false), None])),
        ],
        &[(0, Some(1)), (0, Some(2)), (0, None)],
    )?;
    for index in [0, 2] {
        let DeferredOperationDelta::Values(values) = &delta.operations[index] else {
            panic!("selected arguments must retain their arrays");
        };
        assert!(Arc::ptr_eq(&selected_values, &values[0]));
        assert_eq!(int64_values(&delta.operations[index], 0), vec![10, 40]);
    }
    assert_eq!(Arc::strong_count(&selected_values), 3);
    assert!(matches!(
        delta.operations[1],
        DeferredOperationDelta::Skipped
    ));
    drop(delta);
    assert_eq!(Arc::strong_count(&selected_values), 1);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
