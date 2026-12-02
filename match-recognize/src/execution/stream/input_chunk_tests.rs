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
use crate::execution::storage::buffer::PartitionedBuffer;
use datafusion::arrow::array::Int64Array;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;

fn memory(limit: usize) -> (Arc<dyn MemoryPool>, MemoryReservation) {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let memory = MemoryConsumer::new("chunk-test").register(&pool);
    (pool, memory)
}
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;

fn batch(rows: usize) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
        vec![Arc::new(Int64Array::from_iter_values(0..rows as i64))],
    )
    .unwrap()
}

#[tokio::test]
async fn ordered_entry_slices_monolithic_input_without_copying() -> Result<()> {
    for limit in [2048, 8192] {
        let (pool, memory) = memory(8 * 1024 * 1024);
        let batch = batch(32_769);
        let values = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let mut upstream = UpstreamInput::new(
            MatchInput::Ordered(Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                futures::stream::iter([Ok(batch.clone())]),
            ))),
            limit,
        );
        let mut offset = 0;
        while let Some(input) =
            futures::future::poll_fn(|cx| upstream.poll_batch(cx, Some(&memory))).await?
        {
            let InputBatch::Ordered(chunk, backing) = input else {
                panic!("ordered input")
            };
            assert!(backing.is_some());
            assert_eq!(chunk.num_rows(), limit.min(batch.num_rows() - offset));
            let chunk_values = chunk
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(
                chunk_values.values().as_ptr(),
                values.values().as_ptr().wrapping_add(offset)
            );
            offset += chunk.num_rows();
        }
        assert_eq!(offset, batch.num_rows());
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn grouped_entry_preserves_fragments_and_original_completion_flags() -> Result<()> {
    let batch = batch(11);
    let range = |start, end, is_complete| PartitionRange {
        start,
        end,
        is_complete,
    };
    // The first partition has two producer fragments. The final partition stays
    // open into the next upstream batch; splitting must not close it prematurely.
    let (pool, memory) = memory(8 * 1024 * 1024);
    let mut input = UpstreamInput {
        stream: None,
        poll_time: Time::new(),
        batch_size: 3,
        pending: None,
    };
    input.stage_chunks(
        InputBatch::Grouped(
            GroupedBatch {
                batch,
                partition_ranges: vec![
                    range(0, 2, false),
                    range(2, 5, true),
                    range(5, 7, true),
                    range(7, 11, false),
                ],
            },
            None,
            None,
        ),
        &memory,
    )?;
    for expected in [
        vec![range(0, 2, false), range(2, 3, false)],
        vec![range(0, 2, true), range(2, 3, false)],
        vec![range(0, 1, true), range(1, 3, false)],
        vec![range(0, 2, false)],
    ] {
        let InputBatch::Grouped(chunk, _backing, _range_memory) = input.next_chunk()?
        else {
            panic!("grouped input")
        };
        assert_eq!(chunk.partition_ranges, expected);
        assert!(chunk.batch.num_rows() <= 3);
    }
    assert!(input.pending.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn oversized_grouped_input_rejects_invalid_coverage() {
    for ranges in [
        vec![],
        vec![PartitionRange {
            start: 1,
            end: 4,
            is_complete: true,
        }],
        vec![PartitionRange {
            start: 0,
            end: 5,
            is_complete: true,
        }],
        vec![PartitionRange {
            start: 0,
            end: 2,
            is_complete: true,
        }],
    ] {
        let (pool, memory) = memory(8 * 1024 * 1024);
        let mut input = UpstreamInput {
            stream: None,
            poll_time: Time::new(),
            batch_size: 3,
            pending: None,
        };
        input
            .stage_chunks(
                InputBatch::Grouped(
                    GroupedBatch {
                        batch: batch(4),
                        partition_ranges: ranges,
                    },
                    None,
                    None,
                ),
                &memory,
            )
            .unwrap();
        assert!(input.next_chunk().is_err());
        assert!(input.pending.is_none());
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn pending_group_metadata_is_reserved_until_completion_error_or_drop() -> Result<()> {
    for finish in ["complete", "error", "drop"] {
        let (pool, memory) = memory(8 * 1024 * 1024);
        let batch = batch(8);
        let backing_bytes =
            RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&batch);
        // Spare capacity, not just length, must be charged.
        let mut ranges = Vec::with_capacity(128);
        ranges.push(PartitionRange {
            start: 0,
            end: 4,
            is_complete: true,
        });
        ranges.push(PartitionRange {
            start: if finish == "error" { 5 } else { 4 },
            end: 8,
            is_complete: true,
        });
        let range_bytes = ranges.capacity() * size_of::<PartitionRange>()
            + batch.num_columns() * size_of::<datafusion::arrow::array::ArrayRef>();
        let mut input = UpstreamInput {
            stream: None,
            poll_time: Time::new(),
            batch_size: 4,
            pending: None,
        };
        input.stage_chunks(
            InputBatch::Grouped(
                GroupedBatch {
                    batch,
                    partition_ranges: ranges,
                },
                None,
                None,
            ),
            &memory,
        )?;
        assert_eq!(pool.reserved(), backing_bytes + range_bytes);
        drop(input.next_chunk()?);
        assert_eq!(pool.reserved(), backing_bytes + range_bytes);
        match finish {
            "complete" => {
                let last = input.next_chunk()?;
                assert!(input.pending.is_none());
                // Original metadata retires; the last chunk keeps its own charge.
                let InputBatch::Grouped(ref grouped, _, Some(ref ranges)) = last else {
                    panic!("reserved grouped chunk")
                };
                assert_eq!(
                    ranges.size(),
                    grouped.partition_ranges.capacity() * size_of::<PartitionRange>()
                );
                assert_eq!(pool.reserved(), backing_bytes + ranges.size());
                drop(last);
            }
            "error" => {
                assert!(input.next_chunk().is_err());
                assert!(input.pending.is_none());
            }
            "drop" => drop(input),
            _ => unreachable!(),
        }
        assert_eq!(pool.reserved(), 0, "{finish}");
    }
    Ok(())
}

#[test]
fn pending_group_metadata_pool_denial_rolls_back_backing() {
    let batch = batch(8);
    let backing_bytes =
        RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&batch);
    let mut ranges = Vec::with_capacity(128);
    ranges.push(PartitionRange {
        start: 0,
        end: 8,
        is_complete: true,
    });
    let (pool, memory) =
        memory(backing_bytes + ranges.capacity() * size_of::<PartitionRange>() - 1);
    let mut input = UpstreamInput {
        stream: None,
        poll_time: Time::new(),
        batch_size: 4,
        pending: None,
    };
    let error = input
        .stage_chunks(
            InputBatch::Grouped(
                GroupedBatch {
                    batch,
                    partition_ranges: ranges,
                },
                None,
                None,
            ),
            &memory,
        )
        .unwrap_err();
    assert!(
        matches!(
            error,
            datafusion::common::DataFusionError::ResourcesExhausted(_)
        ),
        "{error}"
    );
    assert!(input.pending.is_none());
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn unsliced_input_does_not_create_a_reservation() -> Result<()> {
    let (pool, memory) = memory(0);
    let batch = batch(4);
    let mut input = UpstreamInput::new(
        MatchInput::Ordered(Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ))),
        4,
    );
    let chunk =
        futures::future::poll_fn(|cx| input.poll_batch(cx, Some(&memory))).await?;
    assert!(matches!(chunk, Some(InputBatch::Ordered(_, None))));
    assert!(input.pending.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn shared_keys_charge_new_arrays_and_retain_backing_after_history() -> Result<()> {
    use crate::execution::common::work::WorkGovernor;
    use crate::execution::stream::ordered_input::OrderedInput;
    use datafusion::common::ScalarValue;
    use datafusion::physical_expr::expressions::{Column, Literal};
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

    for deny_keys in [false, true] {
        let batch = batch(131_072);
        let backing_bytes =
            RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&batch);
        let (pool, memory) =
            memory(backing_bytes + if deny_keys { 8192 } else { 64 * 1024 });
        let schema = batch.schema();
        let mut upstream = UpstreamInput::new(
            MatchInput::Ordered(Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::iter([Ok(batch)]),
            ))),
            2048,
        );
        let buffer = PartitionedBuffer::new(
            schema.clone(),
            vec![
                PhysicalSortExpr::new_default(Arc::new(Column::new("id", 0))),
                PhysicalSortExpr::new_default(Arc::new(Literal::new(
                    ScalarValue::Int64(Some(7)),
                ))),
            ],
            2048,
        );
        let history = SharedHistoryBuffer::new(schema, memory.new_empty());
        let mut input = PhysicalInput::new(
            OrderedInput { buffer, history },
            WorkGovernor::default(),
            SliceControl::default(),
            memory.new_empty(),
            None,
        );
        let metrics = PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let chunk =
            futures::future::poll_fn(|cx| upstream.poll_batch(cx, Some(&memory))).await?;
        let result = input.admit(chunk, &metrics).await;
        if deny_keys {
            let error = result.unwrap_err();
            assert!(
                matches!(
                    error,
                    datafusion::common::DataFusionError::ResourcesExhausted(_)
                ),
                "{error}"
            );
            assert_eq!(input.ordered.history.end_index(), 0);
            drop((input, upstream));
            assert_eq!(pool.reserved(), 0);
        } else {
            result?;
            let keys = input.ordered.history.key_rows(0);
            let key = keys.key(0)?;
            drop(keys);
            drop((input, upstream));
            // The aliased key still owns the original backing; the literal's
            // newly evaluated array must have its own additional charge.
            assert!(pool.reserved() >= backing_bytes + 2048 * size_of::<i64>());
            assert_eq!(
                key.scalar_values()?,
                vec![ScalarValue::Int64(Some(0)), ScalarValue::Int64(Some(7))]
            );
            drop(key);
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn history_retirement_releases_the_last_shared_backing_owner() -> Result<()> {
    use crate::execution::common::work::WorkGovernor;
    use crate::execution::stream::ordered_input::OrderedInput;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

    let batch = batch(131_072);
    let (pool, memory) = memory(8 * 1024 * 1024);
    let schema = batch.schema();
    let mut upstream = UpstreamInput::new(
        MatchInput::Ordered(Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            futures::stream::iter([Ok(batch)]),
        ))),
        2048,
    );
    let buffer = PartitionedBuffer::new(schema.clone(), vec![], 2048);
    let history = SharedHistoryBuffer::new(schema, memory.new_empty());
    let mut input = PhysicalInput::new(
        OrderedInput { buffer, history },
        WorkGovernor::default(),
        SliceControl::default(),
        memory.new_empty(),
        None,
    );
    let metrics = PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let mut backing = None;
    while let Some(chunk) =
        futures::future::poll_fn(|cx| upstream.poll_batch(cx, Some(&memory))).await?
    {
        let InputBatch::Ordered(_, Some(lease)) = &chunk else {
            panic!("shared ordered chunk")
        };
        backing = Some(Arc::downgrade(lease));
        input.admit(Some(chunk), &metrics).await?;
    }
    let backing = backing.unwrap();
    assert!(backing.upgrade().is_some());
    input.admit(None, &metrics).await?;
    let Poll::Ready(Some(head)) = input.select(None).await? else {
        panic!("selected head")
    };
    assert_eq!(head.end, 131_072);
    drop(head);
    input.prune(131_072).await?;
    assert!(
        backing.upgrade().is_none(),
        "retired history releases shared reservation"
    );
    drop((input, upstream));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn chunk_group_metadata_reservation_transfers_or_rolls_back() -> Result<()> {
    use crate::execution::storage::buffer::GroupedRanges;

    for deny_chunk in [false, true] {
        let batch = batch(8);
        let backing_bytes =
            RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&batch);
        let ranges = vec![PartitionRange {
            start: 0,
            end: 8,
            is_complete: true,
        }];
        let pending_bytes = ranges.capacity() * size_of::<PartitionRange>()
            + batch.num_columns() * size_of::<datafusion::arrow::array::ArrayRef>();
        let (pool, memory) = memory(if deny_chunk {
            backing_bytes + pending_bytes
        } else {
            1024 * 1024
        });
        let mut input = UpstreamInput {
            stream: None,
            poll_time: Time::new(),
            batch_size: 4,
            pending: None,
        };
        input.stage_chunks(
            InputBatch::Grouped(
                GroupedBatch {
                    batch,
                    partition_ranges: ranges,
                },
                None,
                None,
            ),
            &memory,
        )?;
        let chunk = input.next_chunk();
        if deny_chunk {
            assert!(matches!(
                chunk,
                Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
            ));
            assert!(input.pending.is_none());
            assert_eq!(pool.reserved(), 0);
        } else {
            let InputBatch::Grouped(chunk, backing, Some(range_memory)) = chunk? else {
                panic!("reserved grouped chunk")
            };
            let chunk_bytes =
                chunk.partition_ranges.capacity() * size_of::<PartitionRange>();
            assert_eq!(range_memory.size(), chunk_bytes);
            assert_eq!(pool.reserved(), backing_bytes + pending_bytes + chunk_bytes);
            let grouped = GroupedRanges::admit(
                chunk.partition_ranges,
                0,
                None,
                &memory,
                Some(range_memory),
            )?;
            // Admission transfers the vector charge, adding only its owner object.
            assert_eq!(
                pool.reserved(),
                backing_bytes + pending_bytes + chunk_bytes + size_of::<GroupedRanges>()
            );
            drop((chunk.batch, backing, input));
            assert_eq!(pool.reserved(), chunk_bytes + size_of::<GroupedRanges>());
            drop(grouped);
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn only_aliased_replay_keys_keep_shared_backing_after_history_retirement()
-> Result<()> {
    use crate::execution::common::work::WorkGovernor;
    use crate::execution::stream::ordered_input::OrderedInput;
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

    for computed in [false, true] {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int64Array::from(vec![7; 8192]))
                as datafusion::arrow::array::ArrayRef,
        )])?;
        let backing_bytes =
            RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&batch);
        let (pool, memory) = memory(8 * 1024 * 1024);
        let schema = batch.schema();
        let mut upstream = UpstreamInput::new(
            MatchInput::Ordered(Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::iter([Ok(batch)]),
            ))),
            2048,
        );
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", 0));
        let expr = if computed {
            Arc::new(BinaryExpr::new(
                column,
                Operator::Plus,
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            )) as Arc<dyn PhysicalExpr>
        } else {
            column
        };
        let buffer = PartitionedBuffer::new(
            schema.clone(),
            vec![PhysicalSortExpr::new_default(expr)],
            2048,
        );
        let history = SharedHistoryBuffer::new(schema, memory.new_empty());
        let mut input = PhysicalInput::new(
            OrderedInput { buffer, history },
            WorkGovernor::default(),
            SliceControl::default(),
            memory.new_empty(),
            None,
        );
        let metrics = PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let mut backing = None;
        while let Some(chunk) =
            futures::future::poll_fn(|cx| upstream.poll_batch(cx, Some(&memory))).await?
        {
            let InputBatch::Ordered(_, Some(lease)) = &chunk else {
                panic!("shared chunk")
            };
            backing = Some(Arc::downgrade(lease));
            input.admit(Some(chunk), &metrics).await?;
        }
        let backing = backing.unwrap();
        let Poll::Ready(Some(head)) = input.select(None).await? else {
            panic!("selected head")
        };
        assert_eq!(head.end, 8192);
        assert_eq!(
            head.raw.end(),
            crate::execution::storage::buffer::PhysicalHeadEnd::OpenTail
        );
        let (collection, partitions) = head.raw.into_parts();
        let key = partitions.open_key()?;
        drop((collection, partitions, head.memory));
        input.prune(8192).await?;
        assert_eq!(backing.upgrade().is_some(), !computed);
        drop((input, upstream));
        assert_eq!(backing.upgrade().is_some(), !computed);
        if computed {
            assert!(pool.reserved() < backing_bytes);
        } else {
            assert!(pool.reserved() >= backing_bytes);
        }
        assert_eq!(
            key.scalar_values()?,
            vec![ScalarValue::Int64(Some(7 + i64::from(computed)))]
        );
        drop(key);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn pending_ordered_handles_retire_with_original_batch() -> Result<()> {
    for finish in [false, true] {
        let (pool, memory) = memory(1024 * 1024);
        let batch = batch(8);
        let backing_bytes =
            RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&batch);
        let handles =
            batch.num_columns() * size_of::<datafusion::arrow::array::ArrayRef>();
        let mut input = UpstreamInput {
            stream: None,
            poll_time: Time::new(),
            batch_size: 4,
            pending: None,
        };
        input.stage_chunks(InputBatch::Ordered(batch, None), &memory)?;
        assert_eq!(
            input.pending.as_ref().unwrap().pending_memory.size(),
            handles
        );
        let first = input.next_chunk()?;
        assert_eq!(pool.reserved(), backing_bytes + handles);
        if finish {
            let last = input.next_chunk()?;
            assert!(input.pending.is_none());
            assert_eq!(pool.reserved(), backing_bytes);
            drop(last);
        }
        drop(input);
        assert_eq!(pool.reserved(), backing_bytes);
        drop(first);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}
