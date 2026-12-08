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
use crate::execution::storage::buffer::PhysicalHeadEnd;
use datafusion::arrow::array::Float64Array;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_hash_grouped_order::PartitionRange;

fn setup(
    threshold: usize,
) -> Result<(
    SchemaRef,
    Arc<dyn MemoryPool>,
    PhysicalInput,
    PatternMetrics,
)> {
    let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Float64, true)]));
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("grouped input").register(&pool);
    let buffer = PartitionedBuffer::new(
        Arc::clone(&schema),
        vec![PhysicalSortExpr::new_default(Arc::new(Column::new("p", 0)))],
        threshold,
    );
    let history = SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
    let input = PhysicalInput::new(
        OrderedInput { buffer, history },
        WorkGovernor::default(),
        SliceControl::default(),
        memory,
        None,
    );
    Ok((
        schema,
        pool,
        input,
        PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
    ))
}

fn grouped(
    schema: &SchemaRef,
    keys: &[Option<f64>],
    parts: &[(usize, usize, bool)],
) -> Result<InputBatch> {
    let batch = RecordBatch::try_new(
        Arc::clone(schema),
        vec![Arc::new(Float64Array::from(keys.to_vec()))],
    )?;
    let partition_ranges = parts
        .iter()
        .map(|&(start, end, is_complete)| PartitionRange {
            start,
            end,
            is_complete,
        })
        .collect();
    Ok(InputBatch::Grouped(
        GroupedBatch {
            batch,
            partition_ranges,
        },
        None,
        None,
    ))
}

async fn selected(
    input: &mut PhysicalInput,
    key: Option<&PartitionKey>,
) -> Result<SelectedHead> {
    match input.select(key).await? {
        Poll::Ready(Some(head)) => Ok(head),
        _ => panic!("expected an immediately processable grouped head"),
    }
}

#[tokio::test]
async fn grouped_completeness_survives_empty_batches_and_preserves_raw_float_keys()
-> Result<()> {
    let (schema, pool, mut input, metrics) = setup(2)?;
    let first = grouped(&schema, &[Some(-0.0), Some(0.0)], &[(0, 2, false)])?;
    input.admit(Some(first), &metrics).await?;
    let head = selected(&mut input, None).await?;
    let (_, partitions) = head.raw.into_parts();
    assert_eq!(partitions.ranges, vec![0..2]);
    assert_eq!(partitions.end, PhysicalHeadEnd::OpenTail);
    let key = partitions.open_key()?;
    assert_eq!(key.group_start(), Some(0));
    let column = key.column(0);
    assert_eq!(
        column
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0)
            .to_bits(),
        (-0.0_f64).to_bits()
    );
    drop((partitions, column, head.memory));

    input
        .admit(Some(grouped(&schema, &[], &[])?), &metrics)
        .await?;
    assert!(input.select(Some(&key)).await?.is_pending());
    let nan = f64::from_bits(0xfff80000000000ab);
    let last = grouped(
        &schema,
        &[Some(0.0), Some(nan), Some(f64::NAN), None],
        &[(0, 1, true), (1, 2, false), (2, 3, true), (3, 4, true)],
    )?;
    input.admit(Some(last), &metrics).await?;
    // The anchor's fragment was open. The next fragment closes it even
    // when the lookahead stops just before the first row of the next group.
    for available in [3, 6] {
        assert_eq!(
            input.ordered.history.partition_end(1, 2..available, true)?,
            Some(3)
        );
    }
    let head = selected(&mut input, Some(&key)).await?;
    assert_eq!((head.origin, head.end), (2, 6));
    let (data, partitions) = head.raw.into_parts();
    assert_eq!(partitions.ranges, vec![0..1, 1..3, 3..4]);
    assert!(partitions.continues_tail && partitions.open_key.is_none());
    assert_eq!(partitions.end, PhysicalHeadEnd::PartitionBoundary);
    let raw = data
        .batch(0)
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(raw.value(1).to_bits(), nan.to_bits());
    assert_eq!(input.ordered.history.group_bounds(1, 1), Some((3, Some(5))));
    assert_eq!(input.ordered.history.group_bounds(1, 3), Some((5, Some(6))));

    {
        use crate::execution::storage::collection::PreparingReplayCollection;
        let mut replay = PreparingReplayCollection::try_new(
            &input.ordered.history,
            1,
            6,
            Arc::clone(&schema),
            input.memory.new_empty(),
        )?;
        while !replay.advance_chunk(&input.ordered.history, &mut |_| Ok(()))? {}
        let (rows, keys, memory) = replay.into_parts();
        let (raw, _memory) = PartitionedBuffer::prepare_replay_keys(
            rows,
            keys,
            Some(Arc::clone(&key)),
            partitions.end,
            memory,
            &mut input.governor,
            &input.slice,
            || false,
        )
        .await?;
        let (_, replayed) = raw.into_parts();
        assert!(replayed.continues_tail);
        assert_eq!(replayed.ranges, vec![0..2, 2..4, 4..5]);
    }
    input.admit(None, &metrics).await?;
    assert!(matches!(input.select(None).await?, Poll::Ready(None)));
    drop((data, partitions, key, head.memory, input));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn grouped_denial_invalid_coverage_and_unfinished_eof_preserve_admission()
-> Result<()> {
    let (schema, pool, mut input, metrics) = setup(100)?;
    let before = pool.reserved();
    for ranges in [&[(0, 1, true)][..], &[(0, 1, false), (0, 2, true)][..]] {
        let invalid = grouped(&schema, &[None, None], ranges)?;
        assert!(input.admit(Some(invalid), &metrics).await.is_err());
        assert_eq!(input.ordered.history.end_index(), 0);
        assert_eq!(pool.reserved(), before);
    }
    let blocker = input.memory.new_empty();
    blocker.try_grow((1 << 20) - pool.reserved())?;
    assert!(matches!(
        input
            .admit(Some(grouped(&schema, &[None], &[(0, 1, true)])?), &metrics)
            .await,
        Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
    ));
    drop(blocker);
    input
        .admit(Some(grouped(&schema, &[None], &[(0, 1, false)])?), &metrics)
        .await?;
    assert!(input.select(None).await?.is_pending());
    assert!(input.admit(None, &metrics).await.is_err());
    assert!(!input.eof);
    input
        .admit(Some(grouped(&schema, &[None], &[(0, 1, true)])?), &metrics)
        .await?;
    let head = selected(&mut input, None).await?;
    let (_, partitions) = head.raw.into_parts();
    assert_eq!(partitions.ranges, vec![0..2]);
    assert_eq!(partitions.end, PhysicalHeadEnd::PartitionBoundary);
    drop((partitions, head.memory, input));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn ordered_and_grouped_inputs_assign_the_same_nullable_partitions() -> Result<()> {
    use crate::execution::storage::buffer::SegmentCursor;

    for explicit in [false, true] {
        let (schema, pool, mut input, metrics) = setup(2)?;
        let items = [
            Some(grouped(&schema, &[None, None], &[(0, 2, false)])?),
            Some(grouped(&schema, &[], &[])?),
            Some(grouped(
                &schema,
                &[None, Some(2.), Some(2.)],
                &[(0, 1, true), (1, 3, true)],
            )?),
            None,
        ];
        let mut tail = None;
        let mut extents = Vec::new();
        let mut start = 0;
        for item in items {
            let item = item.map(|input| match (explicit, input) {
                (false, InputBatch::Grouped(batch, backing, _)) => {
                    InputBatch::Ordered(batch.batch, backing)
                }
                (_, item) => item,
            });
            input.admit(item, &metrics).await?;
            while let Poll::Ready(Some(selected)) = input.select(tail.as_ref()).await? {
                let (_, parts) = selected.raw.into_parts();
                let mut cursor = SegmentCursor::new(tail.is_some(), false);
                while let Some(segment) = cursor.next_segment(&parts) {
                    if segment.fresh_index.is_some() {
                        start = selected.origin + segment.range.start;
                    }
                    let key = segment.key(&parts, true, tail.as_ref())?;
                    if segment.ends_partition {
                        extents.push((start, selected.origin + segment.range.end));
                        tail = None;
                    } else {
                        tail = key;
                    }
                }
            }
        }
        // Ordinary full heads can leave their last key open until the driver
        // receives terminal EOF. The grouped producer explicitly closed its last range.
        assert!(matches!(
            input.select(tail.as_ref()).await?,
            Poll::Ready(None)
        ));
        assert_eq!(tail.is_some(), !explicit);
        if tail.take().is_some() {
            extents.push((start, input.selected_end));
        }
        assert_eq!(extents, vec![(0, 3), (3, 5)]);
        assert!(tail.is_none());
        drop(input);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn dense_group_metadata_can_yield_and_drop_before_publication() -> Result<()> {
    let (schema, pool, mut input, metrics) = setup(1)?;
    input.slice = SliceControl::for_test_budget(std::num::NonZeroUsize::new(1).unwrap());
    let values = vec![None; 1024];
    let groups = (0..values.len())
        .map(|i| (i, i + 1, true))
        .collect::<Vec<_>>();
    let batch = grouped(&schema, &values, &groups)?;
    let initial = pool.reserved();
    {
        let mut admitting = Box::pin(input.admit(Some(batch), &metrics));
        assert!(futures::poll!(admitting.as_mut()).is_pending());
        assert!(pool.reserved() > initial);
    }
    assert_eq!(pool.reserved(), initial);
    assert_eq!(input.ordered.history.end_index(), 0);
    assert_eq!(input.ordered.buffer.buffered_rows(), 0);
    Ok(())
}

#[tokio::test]
async fn empty_batches_enforce_abort_and_execution_deadline() -> Result<()> {
    use crate::config::CancellationPolicy;
    use datafusion::common::DataFusionError;
    use std::time::{Duration, Instant};

    // Abort cancellation on an empty batch.
    let (schema, _pool, mut input, metrics) = setup(4)?;
    input.abort = Some(Arc::new(AtomicBool::new(true)));
    input
        .governor
        .bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 0)?)?;
    let empty = InputBatch::Ordered(RecordBatch::new_empty(Arc::clone(&schema)), None);
    let err = input.admit(Some(empty), &metrics).await.unwrap_err();
    assert!(
        matches!(err, DataFusionError::Internal(ref msg) if msg.contains("cancelled")),
        "expected cancellation error, got {err}"
    );

    // Execution deadline enforcement on an empty batch.
    let (schema, _pool, mut input, metrics) = setup(4)?;
    input
        .governor
        .bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 60_000)?)?;
    let expired = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
    input.governor.set_execution_deadline_for_test(expired);
    let empty = InputBatch::Ordered(RecordBatch::new_empty(schema), None);
    let err = input.admit(Some(empty), &metrics).await.unwrap_err();
    assert!(
        matches!(err, DataFusionError::Execution(ref msg) if msg.contains("deadline")),
        "expected deadline error, got {err}"
    );
    Ok(())
}

#[tokio::test]
async fn full_open_tail_heads_select_across_unpartitioned_split_and_grouped_inputs()
-> Result<()> {
    // 1. Unpartitioned stream selects as soon as buffered rows reach flush_threshold.
    {
        let schema =
            Arc::new(Schema::new(vec![Field::new("p", DataType::Float64, true)]));
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let memory = MemoryConsumer::new("unpartitioned input").register(&pool);
        let buffer = PartitionedBuffer::new(Arc::clone(&schema), vec![], 4);
        let history = SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
        let mut input = PhysicalInput::new(
            OrderedInput { buffer, history },
            WorkGovernor::default(),
            SliceControl::default(),
            memory,
            None,
        );
        let metrics = PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let ordered = |len| -> Result<InputBatch> {
            Ok(InputBatch::Ordered(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Float64Array::from(vec![Some(1.0); len]))],
                )?,
                None,
            ))
        };

        input.admit(Some(ordered(10)?), &metrics).await?;
        let head = selected(&mut input, None).await?;
        assert_eq!((head.origin, head.end), (0, 10));
        drop(head);

        input.admit(Some(ordered(2)?), &metrics).await?;
        assert!(input.select(None).await?.is_pending());
        input.admit(Some(ordered(2)?), &metrics).await?;
        let head = selected(&mut input, None).await?;
        assert_eq!((head.origin, head.end), (10, 14));
        let (_, partitions) = head.raw.into_parts();
        assert_eq!(partitions.ranges, vec![0..4]);
        assert_eq!(partitions.end, PhysicalHeadEnd::OpenTail);
        drop((partitions, head.memory, input));
        assert_eq!(pool.reserved(), 0);
    }

    // 2. Partitioned stream selects a 4-row continuation identically whether
    //    admitted as one 4-row batch or split into two 2-row batches.
    for split in [&[4][..], &[2, 2][..]] {
        let (schema, pool, mut input, metrics) = setup(4)?;
        let ordered = |len| -> Result<InputBatch> {
            Ok(InputBatch::Ordered(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Float64Array::from(vec![Some(1.0); len]))],
                )?,
                None,
            ))
        };

        input.admit(Some(ordered(10)?), &metrics).await?;
        let head = selected(&mut input, None).await?;
        assert_eq!((head.origin, head.end), (0, 10));
        let (_, partitions) = head.raw.into_parts();
        let key = partitions.open_key()?;
        drop((partitions, head.memory));

        for (idx, &len) in split.iter().enumerate() {
            input.admit(Some(ordered(len)?), &metrics).await?;
            if idx + 1 < split.len() {
                assert!(input.select(Some(&key)).await?.is_pending());
            } else {
                let head = selected(&mut input, Some(&key)).await?;
                assert_eq!((head.origin, head.end), (10, 14));
                let (_, partitions) = head.raw.into_parts();
                assert!(partitions.continues_tail);
                assert_eq!(partitions.ranges, vec![0..4]);
                assert_eq!(partitions.end, PhysicalHeadEnd::OpenTail);
                drop((partitions, head.memory));
            }
        }
        drop((key, input));
        assert_eq!(pool.reserved(), 0);
    }

    // 3. Grouped stream selects a full open continuation (`open_start < origin`).
    {
        let (schema, pool, mut input, metrics) = setup(4)?;
        input
            .admit(
                Some(grouped(&schema, &[Some(1.0); 10], &[(0, 10, false)])?),
                &metrics,
            )
            .await?;
        let head = selected(&mut input, None).await?;
        assert_eq!((head.origin, head.end), (0, 10));
        let (_, partitions) = head.raw.into_parts();
        let key = partitions.open_key()?;
        drop((partitions, head.memory));

        input
            .admit(
                Some(grouped(&schema, &[Some(1.0); 4], &[(0, 4, false)])?),
                &metrics,
            )
            .await?;
        let head = selected(&mut input, Some(&key)).await?;
        assert_eq!((head.origin, head.end), (10, 14));
        let (_, partitions) = head.raw.into_parts();
        assert!(partitions.continues_tail);
        assert_eq!(partitions.ranges, vec![0..4]);
        assert_eq!(partitions.end, PhysicalHeadEnd::OpenTail);
        drop((partitions, head.memory, key, input));
        assert_eq!(pool.reserved(), 0);
    }

    Ok(())
}

#[tokio::test]
async fn oversized_grouped_chunks_keep_open_group_origins_through_admission() -> Result<()>
{
    use super::super::UpstreamInput;
    use datafusion::physical_plan::metrics::Time;

    let (schema, pool, mut input, metrics) = setup(3)?;
    input
        .admit(
            Some(grouped(&schema, &[Some(0.0); 2], &[(0, 2, false)])?),
            &metrics,
        )
        .await?;
    let oversized = grouped(
        &schema,
        &[Some(0.0); 11],
        &[(0, 3, true), (3, 5, true), (5, 11, false)],
    )?;
    let mut upstream = UpstreamInput {
        stream: None,
        poll_time: Time::new(),
        batch_size: 3,
        pending: None,
    };
    upstream.stage_chunks(oversized, input.ordered.history.memory())?;
    while upstream.pending.is_some() {
        input.admit(Some(upstream.next_chunk()?), &metrics).await?;
    }
    assert_eq!(input.open_group_start, Some(7));
    input
        .admit(
            Some(grouped(&schema, &[Some(0.0)], &[(0, 1, true)])?),
            &metrics,
        )
        .await?;
    input.admit(None, &metrics).await?;
    let head = selected(&mut input, None).await?;
    let (data, partitions) = head.raw.into_parts();
    assert_eq!(partitions.ranges, vec![0..5, 5..7, 7..14]);
    assert_eq!(partitions.end, PhysicalHeadEnd::InputEnd);
    assert_eq!(data.num_rows(), 14);
    assert!((0..data.num_batches()).all(|index| data.batch(index).num_rows() <= 3));
    drop((data, partitions, head.memory, input));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn shared_slice_objects_are_charged_before_group_validation_yields() -> Result<()> {
    let (schema, pool, mut input, metrics) = setup(1)?;
    input.slice = SliceControl::for_test_budget(std::num::NonZeroUsize::new(1).unwrap());
    let original = RecordBatch::try_new(
        schema,
        vec![Arc::new(Float64Array::from(vec![1.0; 2048]))],
    )?;
    let backing = input.memory.new_empty();
    backing.try_grow(original.get_array_memory_size())?;
    let backing = Arc::new(backing);
    let chunk = original.slice(1, 1024);
    let objects: usize = chunk
        .columns()
        .iter()
        .map(|col| {
            col.get_array_memory_size()
                .saturating_sub(col.get_buffer_memory_size())
        })
        .sum();
    assert!(objects > 0);
    // Admission also retains a raw-source clone for final key accounting.
    let handles =
        2 * chunk.num_columns() * size_of::<datafusion::arrow::array::ArrayRef>();
    let ranges = (0..1024)
        .map(|i| PartitionRange {
            start: i,
            end: i + 1,
            is_complete: true,
        })
        .collect::<Vec<_>>();
    let groups =
        size_of::<GroupedRanges>() + ranges.capacity() * size_of::<PartitionRange>();
    let initial = pool.reserved();
    {
        let mut admitting = Box::pin(input.admit(
            Some(InputBatch::Grouped(
                GroupedBatch {
                    batch: chunk,
                    partition_ranges: ranges,
                },
                Some(backing.clone()),
                None,
            )),
            &metrics,
        ));
        // The first suspension is inside validation, before any key preparation.
        assert!(futures::poll!(admitting.as_mut()).is_pending());
        assert_eq!(pool.reserved(), initial + objects + handles + groups);
    }
    assert_eq!(pool.reserved(), initial);
    assert_eq!(input.ordered.history.end_index(), 0);
    drop((original, backing, input));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn two_schema_widening_validation_fail_closed_and_accounting() -> Result<()> {
    use crate::execution::classification::{
        ClassifiedPredicate, ClassifiedRowsProbe, MatchAwareClassification,
        PredicateValidity, StaticClassification, StaticRule,
    };
    use datafusion::arrow::array::{ArrayRef, BooleanArray, Int32Array, Int64Array};
    use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};
    use datafusion::common::utils::memory::RecordBatchMemoryCounter;
    use datafusion::common::{DataFusionError, ScalarValue};
    use datafusion::logical_expr::Operator;

    let f = Field::new;
    let i32s = |v: Vec<Option<i32>>| Arc::new(Int32Array::from(v)) as ArrayRef;
    let bs = |v: Vec<Option<bool>>| Arc::new(BooleanArray::from(v)) as ArrayRef;
    let rb = |s: &SchemaRef, c| RecordBatch::try_new(Arc::clone(s), c);
    let raw_sc = Arc::new(Schema::new(vec![
        f("v", DataType::Int32, true),
        f("a", DataType::Boolean, true),
    ]));
    let wide = Arc::new(Schema::new(vec![
        f("v", DataType::Int32, true),
        f("a", DataType::Boolean, true),
        f("p", DataType::Boolean, true),
        f("l", DataType::UInt64, false),
    ]));
    let grp = |batch: RecordBatch, is_complete, bk, rm| {
        let r = PartitionRange {
            start: 0,
            end: batch.num_rows(),
            is_complete,
        };
        InputBatch::Grouped(
            GroupedBatch {
                batch,
                partition_ranges: vec![r],
            },
            bk,
            rm,
        )
    };
    let mk = |drop_p: bool, keyed: bool| {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let mem = MemoryConsumer::new("w").register(&pool);
        let keys = keyed
            .then(|| PhysicalSortExpr::new_default(Arc::new(Column::new("v", 0))))
            .into_iter()
            .collect();
        let mut inp = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(Arc::clone(&wide), keys, 128),
                history: SharedHistoryBuffer::new(Arc::clone(&wide), mem.new_empty()),
            },
            WorkGovernor::default(),
            SliceControl::default(),
            mem,
            None,
        );
        inp.input_schema = Arc::clone(&raw_sc);
        // Rule 0 overwrites in-prefix `a` (col 1 < raw_len=2); rule 1 appends `p` (col 2), lane 3.
        let mut preds = vec![ClassifiedPredicate {
            bit: 1,
            output: 1,
            symbols: 2,
            ..Default::default()
        }];
        if !drop_p {
            preds.push(ClassifiedPredicate {
                bit: 2,
                output: 2,
                validity: PredicateValidity::Column(0),
                symbols: 4,
                ..Default::default()
            });
        }
        let rules = vec![
            StaticRule::Literal(1, Operator::Eq, ScalarValue::Boolean(Some(true))),
            StaticRule::Literal(0, Operator::Gt, ScalarValue::Int32(Some(0))),
        ];
        inp.classification = Some(Arc::new(MatchAwareClassification {
            demanded: vec![],
            offsets_only_demanded: false,
            classifier: Arc::new(StaticClassification::for_predicates(rules).unwrap()),
            predicates: preds,
            eager: 0,
            lane_column: Some(3),
            required: 0,
        }));
        (
            pool,
            inp,
            PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        )
    };

    let (mut tr, (pool, mut inp, m)) = (Vec::new(), mk(false, false));

    // 1. Malformed raw transport fails with Internal before classification starts.
    let bad = RecordBatch::try_from_iter([
        ("v", Arc::new(Int64Array::from(vec![Some(1)])) as ArrayRef),
        ("a", bs(vec![None])),
    ])?;
    let p = ClassifiedRowsProbe::start();
    let ok = matches!(
        inp.admit(Some(InputBatch::Ordered(bad, None)), &m).await,
        Err(DataFusionError::Internal(_))
    );
    tr.push(format!(
        "bad_transport => internal={ok} cls={} rows={} pool={}",
        p.count(),
        inp.ordered.history.end_index(),
        pool.reserved()
    ));
    drop(p);

    // 2. Narrowed non-null `v` + in-prefix Boolean overwrite with true bit under NULL.
    let raw_tn: ArrayRef = Arc::new(BooleanArray::new(
        BooleanBuffer::from(vec![true, true]),
        Some(NullBuffer::from(vec![false, true])),
    ));
    let batch = RecordBatch::try_from_iter([
        ("v", Arc::new(Int32Array::from(vec![1, 0])) as ArrayRef),
        ("a", raw_tn),
    ])?;
    let p = ClassifiedRowsProbe::start();
    inp.admit(Some(InputBatch::Ordered(batch, None)), &m)
        .await?;
    let h = inp.ordered.history.batch(0);
    let alias = h.column(1).as_ref() == bs(vec![Some(false), Some(true)]).as_ref()
        && h.column(2).as_ref() == bs(vec![Some(true), Some(false)]).as_ref();
    let (w, r, c) = (
        h.schema() == wide,
        inp.ordered.history.end_index(),
        p.count(),
    );
    drop((p, inp));
    let pl = pool.reserved();
    tr.push(format!(
        "narrowed_and_alias => wide={w} alias={alias} cls={c} rows={r} post={pl}"
    ));

    // 3. Incomplete widening replacements fail closed without publishing or leaking leases.
    let (pool, mut inp, m) = mk(true, false);
    let b = rb(&raw_sc, vec![i32s(vec![Some(1), None]), bs(vec![None; 2])])?;
    let err = inp
        .admit(Some(InputBatch::Ordered(b, None)), &m)
        .await
        .is_err();
    let (r, bf, pl) = (
        inp.ordered.history.end_index(),
        inp.ordered.buffer.buffered_rows(),
        pool.reserved(),
    );
    tr.push(format!(
        "fail_closed => err={err} rows={r} buf={bf} pool={pl}"
    ));

    // 4. Unshared closed-group: small vs 8 KiB overwritten raw col 1 resize identically.
    let vs = i32s((0..256).map(|i| (i % 5 != 0).then_some(i % 3)).collect());
    let big_a: ArrayRef =
        Arc::new(BooleanArray::from(vec![Some(false); 65_536]).slice(0, 256));
    let mut un = Vec::new();
    for a in [bs(vec![None; 256]), big_a] {
        let (pool, mut inp, m) = mk(false, false);
        inp.admit(
            Some(grp(rb(&raw_sc, vec![vs.clone(), a])?, true, None, None)),
            &m,
        )
        .await?;
        let ex = RecordBatchMemoryCounter::new()
            .count_batch_with_array_overhead(inp.ordered.history.batch(0))
            + 4 * size_of::<ArrayRef>();
        let (hr, pr) = (inp.ordered.history.batch_reserved_bytes(0), pool.reserved());
        drop(inp);
        assert_eq!(pool.reserved(), 0);
        un.push((hr == ex, hr, pr));
    }
    let same = un[0].1 == un[1].1 && un[0].2 == un[1].2;
    tr.push(format!(
        "unshared_closed => exact={}/{} same_pool={same}",
        un[0].0, un[1].0
    ));

    // 5. Shared-backing keyed open-grouped slice through PhysicalInput::admit.
    let orig = rb(&raw_sc, vec![vs, bs(vec![None; 256])])?;
    let raw = orig.slice(0, 128);
    let bk_bytes = RecordBatchMemoryCounter::new().count_batch_with_array_overhead(&orig);
    let (pool, mut inp, m) = mk(false, true);
    let (bk, rm) = (inp.memory.new_empty(), inp.memory.new_empty());
    bk.try_grow(bk_bytes)?;
    rm.try_grow(size_of::<PartitionRange>())?;
    inp.admit(
        Some(grp(raw.clone(), false, Some(Arc::new(bk)), Some(rm))),
        &m,
    )
    .await?;
    let mut cnt = RecordBatchMemoryCounter::new();
    cnt.count_batch(&raw);
    let wide_own = cnt.count_batch_with_array_overhead(inp.ordered.history.batch(0));
    let exact = inp.ordered.history.batch_reserved_bytes(0)
        == wide_own + 4 * size_of::<ArrayRef>();
    let total = pool.reserved() - bk_bytes >= wide_own + 5 * size_of::<ArrayRef>();
    drop(inp);
    let pl = pool.reserved();
    tr.push(format!(
        "shared_open_grouped => exact={exact} total={total} post={pl}"
    ));

    assert_eq!(
        tr.join("\n"),
        "bad_transport => internal=true cls=0 rows=0 pool=0\n\
         narrowed_and_alias => wide=true alias=true cls=2 rows=2 post=0\n\
         fail_closed => err=true rows=0 buf=0 pool=0\n\
         unshared_closed => exact=true/true same_pool=true\n\
         shared_open_grouped => exact=true total=true post=0"
    );
    Ok(())
}
