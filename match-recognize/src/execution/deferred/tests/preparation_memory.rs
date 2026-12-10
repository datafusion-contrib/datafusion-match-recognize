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

use datafusion::arrow::array::{Int64Array, StringArray};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::utils::memory::get_record_batch_memory_size;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, LoweredAggregate};
use datafusion::physical_expr::expressions::Column;

use crate::execution::deferred::DeferredSchemaColumnPlan;
use crate::execution::deferred::compiler::DeferredPredicateProgram;

use super::*;

#[test]
fn retained_inputs_respect_pool_limits_and_release_on_drop() -> Result<()> {
    let payload = "x".repeat(8192);
    let batch = RecordBatch::try_from_iter([
        ("i", Arc::new(Int64Array::from(vec![7; 512])) as ArrayRef),
        (
            "text",
            Arc::new(StringArray::from(vec![payload.as_str(); 512])) as ArrayRef,
        ),
    ])?;
    let input_bytes = get_record_batch_memory_size(&batch);
    let aggregate_min_bytes = batch.column(0).get_buffer_memory_size();
    assert!(aggregate_min_bytes >= 512 * size_of::<i64>());
    // Exercise denial of retained scalar payload and, separately, retained aggregate arrays.
    for with_aggregate in [false, true] {
        let (operations, fields, extra_columns, predicate_row, min_reserved) =
            if with_aggregate {
                let operation = DeferredAggregateOperation::new(LoweredAggregate {
                    aggregate: Arc::new(
                        AggregateExprBuilder::new(
                            datafusion::functions_aggregate::sum::sum_udaf(),
                            vec![Arc::new(Column::new("i", 0))],
                        )
                        .schema(batch.schema())
                        .alias("sum_i")
                        .build()?,
                    ),
                    filter: None,
                    order_bys: vec![],
                });
                let field = operation.lowered.aggregate.field();
                (
                    vec![operation],
                    vec![field],
                    vec![],
                    None,
                    aggregate_min_bytes,
                )
            } else {
                (
                    vec![],
                    vec![Arc::new(Field::new("text", DataType::Utf8, false))],
                    vec![1],
                    Some(0),
                    payload.len(),
                )
            };
        let program = BoundHistoryProgram::try_new(
            operations,
            DeferredPredicateProgram {
                expressions: vec![None, None],
                schema: Arc::new(Schema::new(fields)),
                extra_columns,
            },
            DeferredSchemaColumnPlan::try_new(batch.schema())?,
            &[None, Some("A".into())],
        )?;
        for available in [min_reserved - 1, 1 << 20] {
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(input_bytes + available));
            let memory = MemoryConsumer::new("retained preparation").register(&pool);
            let input_memory = memory.new_empty();
            input_memory.try_grow(input_bytes)?;
            let prepared = program.prepare_inputs(
                program.predicates[1].as_ref().unwrap(),
                &memory,
                PreparedHistoryBatch {
                    batch: batch.clone(),
                    predicate_row,
                    memory: input_memory,
                },
                &mut |_| Ok(()),
            );
            if available < min_reserved {
                assert!(matches!(
                    prepared,
                    Err(DataFusionError::ResourcesExhausted(_))
                ));
            } else {
                let prepared = prepared?;
                assert!(pool.reserved() >= min_reserved);
                if with_aggregate {
                    assert!(prepared.extras.is_none());
                    #[expect(clippy::used_underscore_binding)]
                    let delta_reserved = prepared.delta._local_memory.size();
                    assert_eq!(pool.reserved(), delta_reserved);
                    let DeferredOperationDelta::Values(arguments) =
                        &prepared.delta.operations[0]
                    else {
                        panic!("expected retained aggregate arguments");
                    };
                    assert_eq!(arguments[0].len(), 512);
                } else {
                    assert!(prepared.delta.operations.is_empty());
                    let extras = prepared.extras.as_ref().unwrap();
                    assert_eq!(extras.values, [ScalarValue::Utf8(Some(payload.clone()))]);
                    #[expect(clippy::used_underscore_binding)]
                    let extras_reserved = extras._memory.size();
                    assert_eq!(pool.reserved(), extras_reserved);
                }
                drop(prepared);
            }
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}
