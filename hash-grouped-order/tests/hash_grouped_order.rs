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

mod common;

use common::TestMemoryExec;
use std::collections::BTreeMap;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Decimal128Array,
    DictionaryArray, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    StringArray, StringViewArray, TimestampMicrosecondArray, UInt64Array,
};
use datafusion::arrow::compute::{
    SortOptions, cast, concat_batches, filter_record_batch,
};
use datafusion::arrow::datatypes::{
    DataType, Field, Int8Type, Int32Type, Int64Type, Schema, SchemaRef, TimeUnit,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::config::ConfigOptions;
use datafusion::common::config::OptimizerOptions;
use datafusion::common::tree_node::TreeNode;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result, ScalarValue};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::disk_manager::DiskManagerBuilder;
use datafusion::execution::memory_pool::{FairSpillPool, GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_expr::{
    EquivalenceProperties, Partitioning, PhysicalExpr, RangePartitioning,
};
use datafusion::physical_expr_common::sort_expr::{
    LexOrdering, LexRequirement, OrderingRequirements, PhysicalSortExpr,
    PhysicalSortRequirement,
};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_optimizer::ensure_requirements::EnsureRequirements;
use datafusion::physical_optimizer::sanity_checker::check_plan_sanity;
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::execution_plan::{
    Boundedness, EmissionType, replace_children_if_necessary,
};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, ExecutionPlanProperties,
    InputDistributionRequirements, PlanProperties, SplitPoint, displayable,
};

fn check_plan_tree_sanity(
    plan: &Arc<dyn ExecutionPlan>,
    optimizer_options: &OptimizerOptions,
) -> Result<()> {
    fn check_recursive(
        plan: &Arc<dyn ExecutionPlan>,
        optimizer_options: &OptimizerOptions,
    ) -> Result<TreeNodeRecursion> {
        plan.apply_children(|child| check_recursive(child, optimizer_options))?;
        check_plan_sanity(plan, optimizer_options)?;
        Ok(TreeNodeRecursion::Continue)
    }
    check_recursive(plan, optimizer_options)?;
    Ok(())
}
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_hash_grouped_order::{
    BooleanColumnsMaskFilter, CooperativeBudget, GroupEmitOrder, GroupedBatch,
    GroupedOrderConsumer, GroupedOrderTarget, HashGroupedOrderConfig,
    HashGroupedOrderExec, HashGroupedOrderRule, InputOrderHint, PackedMaskColumnFilter,
    PartitionMaskExtractor, PartitionRange, SpillConfig,
};
use futures::StreamExt;

impl TestMemoryExec {
    fn new(partitions: Vec<Vec<RecordBatch>>, schema: SchemaRef) -> Self {
        let num_partitions = partitions.len().max(1);
        Self::with_partitioning(
            partitions,
            schema,
            Partitioning::UnknownPartitioning(num_partitions),
            None,
        )
    }
}

fn col_expr(name: &str, idx: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, idx))
}

fn task_context_with_pool(pool: Arc<dyn MemoryPool>) -> Result<Arc<TaskContext>> {
    task_context_with_pool_and_config(pool, SessionConfig::new())
}

fn task_context_with_pool_and_config(
    pool: Arc<dyn MemoryPool>,
    config: SessionConfig,
) -> Result<Arc<TaskContext>> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .build_arc()?;
    Ok(Arc::new(
        TaskContext::default()
            .with_session_config(config)
            .with_runtime(runtime),
    ))
}

async fn collect_sorted(
    schema: &SchemaRef,
    batches: Vec<RecordBatch>,
    ordering: LexOrdering,
) -> Result<RecordBatch> {
    let source = Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(schema)));
    let sort = SortExec::new(ordering, source);
    let batches = collect(sort.execute(0, Arc::new(TaskContext::default()))?).await?;
    Ok(concat_batches(schema, &batches)?)
}

async fn collect_grouped(
    exec: &HashGroupedOrderExec,
    partition: usize,
    ctx: Arc<TaskContext>,
) -> Result<Vec<GroupedBatch>> {
    let mut stream = exec.execute_grouped(partition, ctx)?;
    let mut out = Vec::new();
    while let Some(item) = stream.next().await {
        out.push(item?);
    }
    Ok(out)
}

fn metric_value(exec: &HashGroupedOrderExec, name: &str) -> usize {
    exec.metrics()
        .expect("metrics present")
        .aggregate_by_name()
        .sum_by_name(name)
        .unwrap_or_else(|| panic!("expected metric '{name}' to be registered"))
        .as_usize()
}

#[tokio::test]
async fn narrow_dictionary_keys_across_batches() -> Result<()> {
    let dt = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let schema = Arc::new(Schema::new(vec![Field::new("p", dt.clone(), false)]));
    let expected: Vec<_> = (0..200).map(|i| format!("p{i:03}")).collect();
    let mut batches = Vec::new();
    for chunk in expected.rchunks(100) {
        let values = StringArray::from_iter_values(chunk.iter().rev());
        let columns = vec![cast(&values, &dt)?];
        batches.push(RecordBatch::try_new(schema.clone(), columns)?);
    }
    for emit_order in [GroupEmitOrder::Unordered, GroupEmitOrder::PartitionKeyOrder] {
        for target_batch_size in [Some(64), None, Some(256)] {
            let source =
                Arc::new(TestMemoryExec::new(vec![batches.clone()], schema.clone()));
            let cfg = HashGroupedOrderConfig {
                emit_order,
                target_batch_size,
                ..Default::default()
            };
            let exec = HashGroupedOrderExec::try_new(
                source,
                vec![col_expr("p", 0)],
                vec![],
                cfg,
            )?;
            let output =
                collect(exec.execute(0, Arc::new(TaskContext::default()))?).await?;
            assert!(output.len() > 1);
            let mut actual = Vec::new();
            for batch in output {
                assert!(batch.num_rows() <= target_batch_size.unwrap_or(8192));
                assert_eq!(batch.schema(), schema);
                batch.column(0).to_data().validate_full()?;
                let values = cast(batch.column(0), &DataType::Utf8)?;
                actual.extend(
                    values
                        .as_string::<i32>()
                        .iter()
                        .map(|v| v.unwrap().to_owned()),
                );
            }
            if emit_order == GroupEmitOrder::Unordered {
                actual.sort_unstable();
            }
            assert_eq!(actual, expected);
            assert_eq!(
                metric_value(&exec, "hash_groups_sort_skipped_already_ordered"),
                expected.len(),
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn dictionary_value_null_respects_partition_sort_options() -> Result<()> {
    let p = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0, 1]),
        Arc::new(Int32Array::from(vec![None, Some(-1)])),
    )?;
    let batch = RecordBatch::try_from_iter([
        ("p", Arc::new(p) as ArrayRef),
        ("q", Arc::new(Int32Array::from(vec![7, 7])) as ArrayRef),
    ])?;
    let schema = batch.schema();
    assert!(!schema.field(0).is_nullable());

    for (nulls_first, expected) in [(true, [None, Some(-1)]), (false, [Some(-1), None])] {
        let source = Arc::new(TestMemoryExec::new(
            vec![vec![batch.clone()]],
            schema.clone(),
        ));
        let exec = HashGroupedOrderExec::try_new_with_sort_options(
            source,
            vec![col_expr("p", 0), col_expr("q", 1)],
            vec![
                SortOptions {
                    descending: false,
                    nulls_first,
                },
                SortOptions::default(),
            ],
            vec![],
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::PartitionKeyOrder,
                ..Default::default()
            },
            None,
        )?;
        let mut actual = Vec::new();
        for batch in collect(exec.execute(0, Arc::new(TaskContext::default()))?).await? {
            assert_eq!(batch.schema(), schema);
            let values = cast(batch.column(0), &DataType::Int32)?;
            actual.extend(values.as_primitive::<Int32Type>().iter());
        }
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[tokio::test]
async fn narrow_dictionary_payload_splits_ordered_partition() -> Result<()> {
    let dt = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("payload", dt.clone(), false),
    ]));
    // At 300 rows, the first continuation also exceeds the dictionary capacity.
    for num_batches in [2, 3] {
        let mut batches = Vec::new();
        for batch in 0..num_batches {
            let rows = (0..100).rev().map(|row| row * num_batches + batch);
            let seq = Int64Array::from_iter_values(rows.clone());
            let payload = StringArray::from_iter_values(rows.map(|i| format!("v{i:03}")));
            batches.push(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from_value(7, 100)),
                    Arc::new(seq),
                    cast(&payload, &dt)?,
                ],
            )?);
        }
        let source = Arc::new(TestMemoryExec::new(vec![batches], schema.clone()));
        let exec = HashGroupedOrderExec::try_new(
            source,
            vec![col_expr("p", 0)],
            vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
            HashGroupedOrderConfig {
                target_batch_size: Some(256),
                ..Default::default()
            },
        )?;
        let grouped = collect_grouped(&exec, 0, Arc::new(TaskContext::default())).await?;
        assert!(grouped.len() > 1);
        let mut next_seq = 0;
        for (i, gb) in grouped.iter().enumerate() {
            let batch = &gb.batch;
            assert_eq!(batch.schema(), schema);
            assert_eq!(
                gb.partition_ranges,
                [PartitionRange {
                    start: 0,
                    end: batch.num_rows(),
                    is_complete: i + 1 == grouped.len(),
                }]
            );
            let rows = next_seq..next_seq + batch.num_rows() as i64;
            assert_eq!(
                batch.column(1).as_primitive::<Int64Type>(),
                &Int64Array::from_iter_values(rows.clone()),
            );
            batch.column(2).to_data().validate_full()?;
            let payload = cast(batch.column(2), &DataType::Utf8)?;
            let expected =
                StringArray::from_iter_values(rows.clone().map(|i| format!("v{i:03}")));
            assert_eq!(payload.as_ref(), &expected);
            next_seq = rows.end;
        }
        assert_eq!(next_seq, 100 * num_batches);
        assert_eq!(
            metric_value(&exec, "hash_groups_sort_skipped_already_ordered"),
            0,
        );
    }
    Ok(())
}

#[tokio::test]
async fn parity_with_sort_exec_across_types_and_sort_options() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, true),
        Field::new("seq_i64", DataType::Int64, true),
        Field::new("seq_f64", DataType::Float64, true),
        Field::new("seq_str", DataType::Utf8View, true),
        Field::new("seq_dec", DataType::Decimal128(10, 2), true),
        Field::new(
            "seq_ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
    ]));

    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(2),
                None,
                Some(1),
                Some(2),
                Some(1),
                None,
            ])),
            Arc::new(Int64Array::from(vec![
                Some(30),
                Some(5),
                None,
                Some(10),
                Some(20),
                None,
            ])),
            Arc::new(Float64Array::from(vec![
                Some(f64::INFINITY),
                Some(-0.0),
                Some(f64::NAN),
                Some(-f64::NAN),
                Some(0.0),
                None,
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("charlie"),
                Some("alpha"),
                None,
                Some("bravo"),
                Some("alpha"),
                Some("zeta"),
            ])),
            Arc::new(
                Decimal128Array::from(vec![
                    Some(300),
                    Some(-100),
                    None,
                    Some(100),
                    Some(200),
                    Some(0),
                ])
                .with_precision_and_scale(10, 2)?,
            ),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(500),
                Some(200),
                Some(100),
                None,
                Some(300),
                Some(400),
            ])),
        ],
    )?;

    let batch2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![Some(1), Some(2), None, Some(3)])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(20),
                Some(1),
                Some(42),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(-f64::INFINITY),
                Some(-1.5),
                Some(2.5),
                Some(0.0),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("delta"),
                Some("alpha"),
                Some("beta"),
                None,
            ])),
            Arc::new(
                Decimal128Array::from(vec![Some(-500), Some(250), Some(50), Some(999)])
                    .with_precision_and_scale(10, 2)?,
            ),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(50),
                Some(600),
                None,
                Some(700),
            ])),
        ],
    )?;

    let ctx = Arc::new(TaskContext::default());
    for col_idx in 1..6 {
        let col_name = schema.field(col_idx).name();
        for descending in [false, true] {
            for nulls_first in [false, true] {
                let ord_opts = SortOptions {
                    descending,
                    nulls_first,
                };
                let part_opts = SortOptions::default();
                let batches = vec![batch1.clone(), batch2.clone()];
                let sort_exprs = LexOrdering::new(vec![
                    PhysicalSortExpr::new(col_expr("p", 0), part_opts),
                    PhysicalSortExpr::new(col_expr(col_name, col_idx), ord_opts),
                ])
                .unwrap();
                let expected =
                    collect_sorted(&schema, batches.clone(), sort_exprs).await?;
                let source =
                    Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));

                // HashGroupedOrderExec in PartitionKeyOrder mode
                let cfg = HashGroupedOrderConfig {
                    emit_order: GroupEmitOrder::PartitionKeyOrder,
                    ..Default::default()
                };
                let actual_exec = HashGroupedOrderExec::try_new(
                    source,
                    vec![col_expr("p", 0)],
                    vec![PhysicalSortExpr::new(col_expr(col_name, col_idx), ord_opts)],
                    cfg,
                )?;
                let actual_batches =
                    collect(actual_exec.execute(0, Arc::clone(&ctx))?).await?;
                let actual = concat_batches(&schema, &actual_batches)?;

                assert_eq!(
                    actual.num_rows(),
                    expected.num_rows(),
                    "row count mismatch on {col_name} desc={descending} nulls_first={nulls_first}"
                );
                // Compare partition key and ordered column values (bit-exact for floats).
                assert_eq!(
                    actual.column(0).as_ref(),
                    expected.column(0).as_ref(),
                    "partition key mismatch on {col_name}"
                );
                if col_idx == 2 {
                    let a = actual
                        .column(2)
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .unwrap();
                    let e = expected
                        .column(2)
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .unwrap();
                    for row in 0..a.len() {
                        assert_eq!(a.is_null(row), e.is_null(row));
                        if !a.is_null(row) {
                            assert_eq!(
                                a.value(row).to_bits(),
                                e.value(row).to_bits(),
                                "float bit mismatch at row {row} desc={descending} nulls_first={nulls_first}"
                            );
                        }
                    }
                } else {
                    assert_eq!(
                        actual.column(col_idx).as_ref(),
                        expected.column(col_idx).as_ref(),
                        "order column mismatch on {col_name} desc={descending} nulls_first={nulls_first}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn multi_column_partition_and_order_parity_with_sort_exec() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p1", DataType::Utf8, true),
        Field::new("p2", DataType::Int64, true),
        Field::new("o1", DataType::Int64, true),
        Field::new("o2", DataType::Utf8, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("b"),
                Some("a"),
                None,
                Some("a"),
                None,
                Some("b"),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(2),
                Some(1),
                Some(2),
                Some(1),
                Some(2),
                Some(1),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(2),
                Some(1),
                Some(2),
                Some(9),
                Some(1),
                Some(3),
                Some(1),
            ])),
            Arc::new(StringArray::from(vec![
                Some("z"),
                Some("b"),
                Some("a"),
                Some("k"),
                Some("m"),
                Some("c"),
                Some("a"),
            ])),
        ],
    )?;

    let o1_opts = SortOptions {
        descending: false,
        nulls_first: true,
    };
    let o2_opts = SortOptions {
        descending: true,
        nulls_first: false,
    };
    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new(col_expr("p1", 0), SortOptions::default()),
        PhysicalSortExpr::new(col_expr("p2", 1), SortOptions::default()),
        PhysicalSortExpr::new(col_expr("o1", 2), o1_opts),
        PhysicalSortExpr::new(col_expr("o2", 3), o2_opts),
    ])
    .unwrap();
    let expected = collect_sorted(&schema, vec![batch.clone()], ordering).await?;
    let ctx = Arc::new(TaskContext::default());
    let source = Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema)));

    let actual_exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p1", 0), col_expr("p2", 1)],
        vec![
            PhysicalSortExpr::new(col_expr("o1", 2), o1_opts),
            PhysicalSortExpr::new(col_expr("o2", 3), o2_opts),
        ],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            // Three groups and a three-row group force bounded merges for both
            // the distinct composite keys and the rows of a logical partition.
            cooperative: CooperativeBudget {
                rows_per_quantum: 2,
                poll_time_slice: None,
                yield_every_quantum: true,
            },
            ..Default::default()
        },
    )?;
    let actual = concat_batches(
        &schema,
        &collect(actual_exec.execute(0, Arc::clone(&ctx))?).await?,
    )?;

    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn signed_zero_and_nan_group_together_while_preserving_raw_payload_bits()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("pk", DataType::Float64, true),
        Field::new("seq", DataType::Int64, false),
    ]));

    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0xfff8_0000_0000_0002);

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(nan1),
                Some(0.0),
                Some(nan2),
                None,
                None,
            ])),
            Arc::new(Int64Array::from(vec![20, 40, 10, 30, 60, 50])),
        ],
    )?;

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema)));
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("pk", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig::default(),
    )?;

    let grouped = collect_grouped(&exec, 0, Arc::new(TaskContext::default())).await?;
    let total_ranges: usize = grouped.iter().map(|g| g.partition_ranges.len()).sum();
    // Exactly 3 distinct SQL groups: {±0.0}, {NaN}, {NULL}.
    assert_eq!(total_ranges, 3);

    let mut pairs = Vec::new();
    for gb in &grouped {
        let pks = gb
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let seqs = gb
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for r in &gb.partition_ranges {
            assert!(r.is_complete);
            assert_eq!(r.end - r.start, 2);
            let s0 = seqs.value(r.start);
            let s1 = seqs.value(r.start + 1);
            pairs.push((s0, s1));
            if pks.is_null(r.start) {
                assert!(pks.is_null(r.start + 1));
                assert_eq!((s0, s1), (50, 60));
            } else if pks.value(r.start).is_nan() {
                // Distinct NaN payload bits must be preserved intact!
                assert_eq!(pks.value(r.start).to_bits(), nan2.to_bits());
                assert_eq!(pks.value(r.start + 1).to_bits(), nan1.to_bits());
                assert_eq!((s0, s1), (30, 40));
            } else {
                // +0.0 (seq=10) then -0.0 (seq=20): raw sign bit preserved!
                assert_eq!(pks.value(r.start).to_bits(), 0.0_f64.to_bits());
                assert_eq!(pks.value(r.start + 1).to_bits(), (-0.0_f64).to_bits());
                assert_eq!((s0, s1), (10, 20));
            }
        }
    }
    pairs.sort_unstable();
    assert_eq!(pairs, [(10, 20), (30, 40), (50, 60)]);
    Ok(())
}

#[tokio::test]
async fn canonical_float_groups_keep_raw_bits_and_boundaries_through_external_sort()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Float64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    // The external sort must keep the two NaNs together even though their
    // raw total-order positions surround both finite groups.
    let keys = [
        (2, 0xfff8_0000_0000_0042),
        (0, (-0.0_f64).to_bits()),
        (2, 0x7ff8_0000_0000_0007),
        (1, 1.0_f64.to_bits()),
        (0, 0.0_f64.to_bits()),
    ];
    let mut expected = [Vec::new(), Vec::new(), Vec::new()];
    let mut batches = Vec::new();
    for batch in 0..64 {
        let mut values = Vec::new();
        let mut seqs = Vec::new();
        for offset in 0..256 {
            let row = batch * 256 + offset;
            let (group, bits) = keys[row % keys.len()];
            // Odd multiplier permutes these distinct sequence numbers.
            let seq = ((row * 37) % 16_384) as i64;
            expected[group].push((seq, bits));
            values.push(f64::from_bits(bits));
            seqs.push(seq);
        }
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(values)),
                Arc::new(Int64Array::from(seqs)),
            ],
        )?);
    }
    for group in &mut expected {
        group.sort_unstable_by_key(|row| std::cmp::Reverse(row.0));
    }
    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![batches], schema));
    for (budget, spill) in [(8 * 1024 * 1024, false), (256 * 1024, true)] {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(budget));
        let session = SessionConfig::new()
            .with_batch_size(256)
            .with_sort_spill_reservation_bytes(16 * 1024);
        let ctx = task_context_with_pool_and_config(Arc::clone(&pool), session)?;
        let exec = HashGroupedOrderExec::try_new(
            Arc::clone(&source),
            vec![col_expr("p", 0)],
            vec![PhysicalSortExpr::new(
                col_expr("seq", 1),
                SortOptions {
                    descending: true,
                    nulls_first: false,
                },
            )],
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::PartitionKeyOrder,
                target_batch_size: Some(256),
                ..Default::default()
            },
        )?;
        let batches = collect_grouped(&exec, 0, ctx).await?;
        assert_eq!(
            metric_value(&exec, "hash_group_external_sort_fallbacks") > 0,
            spill
        );
        assert_eq!(pool.reserved(), 0);
        let mut groups = Vec::new();
        let mut current = Vec::new();
        for group in batches {
            let keys = group
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            let seqs = group
                .batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let mut next = 0;
            for range in group.partition_ranges {
                assert_eq!(range.start, next);
                current.extend(
                    (range.start..range.end)
                        .map(|i| (seqs.value(i), keys.value(i).to_bits())),
                );
                if range.is_complete {
                    groups.push(std::mem::take(&mut current));
                }
                next = range.end;
            }
            assert_eq!(next, group.batch.num_rows());
        }
        assert!(current.is_empty(), "last group must be complete");
        assert_eq!(groups, expected, "external fallback={spill}");
    }
    Ok(())
}

#[tokio::test]
async fn sparse_whole_partition_mask_pruning_preserves_all_rows_of_survivors()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("sym_a", DataType::Boolean, true),
        Field::new("sym_b", DataType::Boolean, true),
    ]));

    // 100 partitions × 20 rows = 2,000 rows; ONLY partition 42 has BOTH sym_a AND sym_b!
    // Inside partition 42, 18 of 20 rows have sym_a=false, sym_b=false: ALL 20 MUST survive!
    let mut ps = Vec::with_capacity(2000);
    let mut seqs = Vec::with_capacity(2000);
    let mut a_vals = Vec::with_capacity(2000);
    let mut b_vals = Vec::with_capacity(2000);
    for row in 0..20 {
        for p in 0..100_i64 {
            ps.push(p);
            seqs.push(20 - row); // reversed so sorting is exercised
            a_vals.push(Some(row == 3)); // every partition has sym_a
            b_vals.push(if p == 42 && row == 17 {
                Some(true)
            } else if row % 5 == 0 {
                None
            } else {
                Some(false)
            });
        }
    }

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ps)),
            Arc::new(Int64Array::from(seqs)),
            Arc::new(BooleanArray::from(a_vals)),
            Arc::new(BooleanArray::from(b_vals)),
        ],
    )?;

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema)));
    let filter = Arc::new(BooleanColumnsMaskFilter::try_new([2, 3])?);
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig::default(),
    )?
    .with_partition_filter(filter)?;

    let grouped = collect_grouped(&exec, 0, Arc::new(TaskContext::default())).await?;
    assert_eq!(grouped.len(), 1);
    let gb = &grouped[0];
    // Whole-partition pruning keeps ALL 20 rows of partition 42 (never drops mask==0 rows!).
    assert_eq!(gb.batch.num_rows(), 20);
    assert_eq!(gb.partition_ranges.len(), 1);
    assert!(gb.partition_ranges[0].is_complete);
    let out_p = gb
        .batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let out_seq = gb
        .batch
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    for i in 0..20 {
        assert_eq!(out_p.value(i), 42);
        assert_eq!(out_seq.value(i), (i + 1) as i64);
    }

    assert_eq!(metric_value(&exec, "hash_groups_total"), 100);
    assert_eq!(metric_value(&exec, "hash_groups_pruned_pre_sort"), 99);
    assert_eq!(metric_value(&exec, "hash_rows_pruned_pre_sort"), 99 * 20);
    Ok(())
}

#[tokio::test]
async fn packed_mask_filter_and_fallible_order_by_error_preservation() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("denom", DataType::Int64, false),
        Field::new("mask", DataType::UInt64, true),
    ]));

    // The first batch survives pruning. Ingesting the second must report
    // its ORDER BY error before the first batch can produce any output.
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![2, 1])),
            Arc::new(Int64Array::from(vec![5, 0])),
            Arc::new(UInt64Array::from(vec![Some(0b11), Some(0b01)])),
        ],
    )?;
    let batches = vec![batch.slice(0, 1), batch.slice(1, 1)];

    let div_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int64(Some(10)))),
        Operator::Divide,
        col_expr("denom", 1),
    ));

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));
    let filter = Arc::new(PackedMaskColumnFilter::try_new(2, 0b11)?);
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(div_expr)],
        HashGroupedOrderConfig {
            target_batch_size: Some(1),
            ..Default::default()
        },
    )?
    .with_partition_filter(filter)?;

    let mut stream = exec.execute(0, Arc::new(TaskContext::default()))?;
    let err = stream
        .next()
        .await
        .expect("expected ingestion error")
        .expect_err("divide by zero must precede output from the surviving partition");
    assert!(
        err.to_string().to_lowercase().contains("divide by zero"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[tokio::test]
async fn remaining_spill_input_order_error_precedes_first_output_and_limit() -> Result<()>
{
    use datafusion::common::hash_utils::{RandomState, create_hashes};

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("denom", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // Match depth-zero radix hashing, placing the bad row strictly after all
    // valid groups in replay order. Without the ingest check bucket zero emits
    // successfully, and take(1) hides the later divide-by-zero entirely.
    let candidates: ArrayRef = Arc::new(Int64Array::from_iter_values(0..128));
    let mut hashes = vec![0; 128];
    create_hashes(
        &[candidates],
        &RandomState::with_seed(0x9e37_79b9_7f4a_7c15),
        &mut hashes,
    )?;
    let early: Vec<_> = hashes
        .iter()
        .enumerate()
        .filter(|(_, hash)| (*hash >> 32) & 1 == 0)
        .take(4)
        .map(|(key, _)| key as i64)
        .collect();
    assert_eq!(early.len(), 4);
    let late = hashes
        .iter()
        .position(|hash| (hash >> 32) & 1 == 1)
        .unwrap() as i64;
    let wide_batch = || -> Result<RecordBatch> {
        let payload = "x".repeat(1536);
        Ok(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    (0..16).map(|i| early[i % early.len()]),
                )),
                Arc::new(Int64Array::from(vec![5; 16])),
                Arc::new(StringArray::from(vec![payload.as_str(); 16])),
            ],
        )?)
    };
    for emit_order in [GroupEmitOrder::Unordered, GroupEmitOrder::PartitionKeyOrder] {
        for limit in [1, usize::MAX] {
            let bad = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![late])),
                    Arc::new(Int64Array::from(vec![0])),
                    Arc::new(StringArray::from(vec![""])),
                ],
            )?;
            let batches = vec![wide_batch()?, wide_batch()?, bad];
            let source: Arc<dyn ExecutionPlan> =
                Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));
            let divide: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(ScalarValue::Int64(Some(10)))),
                Operator::Divide,
                col_expr("denom", 1),
            ));
            let exec = HashGroupedOrderExec::try_new(
                source,
                vec![col_expr("p", 0)],
                vec![PhysicalSortExpr::new_default(divide)],
                HashGroupedOrderConfig {
                    emit_order,
                    target_batch_size: Some(16),
                    cooperative: CooperativeBudget {
                        rows_per_quantum: 16,
                        poll_time_slice: None,
                        yield_every_quantum: true,
                    },
                    spill: SpillConfig {
                        radix_buckets: 2,
                        spill_buffer_rows: 16,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )?;
            let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(48 * 1024));
            let context = task_context_with_pool_and_config(
                Arc::clone(&pool),
                SessionConfig::new().with_sort_spill_reservation_bytes(8 * 1024),
            )?;
            let mut stream = exec.execute(0, context)?.take(limit);
            let error = stream
                .next()
                .await
                .expect("first stream item")
                .expect_err("remaining input must fail before any bucket emits");
            assert!(
                error.to_string().to_lowercase().contains("divide by zero"),
                "unexpected error: {error}"
            );
            assert!(exec.metrics().unwrap().spill_count().unwrap_or(0) > 0);
            assert_eq!(
                metric_value(&exec, "hash_group_external_sort_fallbacks"),
                usize::from(emit_order == GroupEmitOrder::PartitionKeyOrder),
            );
            drop(stream);
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn linear_mode_and_already_sorted_fast_skip() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    // Already monotonically ordered by seq across interleaved partitions!
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 1, 2, 3, 1, 3])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
        ],
    )?;

    // 1. Unsorted hint still detects O(n_g) already-sorted partitions and skips sorting.
    let source1: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::new(
        vec![vec![batch.clone()]],
        Arc::clone(&schema),
    ));
    let exec1 = HashGroupedOrderExec::try_new(
        source1,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig::default(),
    )?;
    let _ = collect(exec1.execute(0, Arc::new(TaskContext::default()))?).await?;
    assert_eq!(
        metric_value(&exec1, "hash_groups_sort_skipped_already_ordered"),
        3
    );

    // 2. Linear hint skips sorting unconditionally and declares order_by as required_input_ordering.
    let source2: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema)));
    let exec2 = HashGroupedOrderExec::try_new(
        source2,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            input_order_hint: InputOrderHint::Linear,
            ..Default::default()
        },
    )?;
    let expected =
        PhysicalSortRequirement::new(col_expr("seq", 1), Some(SortOptions::default()));
    assert_eq!(
        exec2.required_input_ordering(),
        vec![LexRequirement::new([expected]).map(OrderingRequirements::new)]
    );
    let _ = collect(exec2.execute(0, Arc::new(TaskContext::default()))?).await?;
    assert_eq!(
        metric_value(&exec2, "hash_groups_sort_skipped_already_ordered"),
        3
    );
    Ok(())
}

#[tokio::test]
async fn range_partitioned_input_requires_zero_repartition_and_preserves_range_output()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));

    // Partition 0: p < 100 (keys 10, 50)
    let p0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![50, 10, 50, 10])),
            Arc::new(Int64Array::from(vec![2, 9, 1, 3])),
        ],
    )?;
    // Partition 1: p >= 100 (keys 200, 150)
    let p1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![200, 150, 200])),
            Arc::new(Int64Array::from(vec![8, 4, 2])),
        ],
    )?;

    let range_ordering =
        LexOrdering::new(vec![PhysicalSortExpr::new_default(col_expr("p", 0))]).unwrap();
    let split_points = vec![SplitPoint::new(vec![ScalarValue::Int64(Some(100))])];
    let range_part =
        Partitioning::Range(RangePartitioning::try_new(range_ordering, split_points)?);

    let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::with_partitioning(
        vec![vec![p0], vec![p1]],
        Arc::clone(&schema),
        range_part.clone(),
        None,
    ));

    let exec: Arc<dyn ExecutionPlan> = Arc::new(HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            ..Default::default()
        },
    )?);

    // Output partitioning MUST preserve Partitioning::Range intact!
    assert_eq!(exec.output_partitioning(), &range_part);

    // Run DataFusion's EnsureRequirements with target_partitions=2 matching the
    // 2-partition Range source: MUST insert ZERO RepartitionExec AND ZERO SortExec!
    let mut cfg = ConfigOptions::default();
    cfg.execution.target_partitions = 2;
    let optimized = EnsureRequirements::new().optimize(exec, &cfg)?;
    let plan_str = displayable(optimized.as_ref()).indent(true).to_string();
    assert!(
        !plan_str.contains("RepartitionExec"),
        "Range-partitioned input should not require RepartitionExec:\n{plan_str}"
    );
    assert!(
        !plan_str.contains("SortExec"),
        "HashGroupedOrderExec should not require SortExec:\n{plan_str}"
    );
    assert_eq!(optimized.output_partitioning(), &range_part);

    // Verify partition 0 and partition 1 execute independently and emit globally ordered ranges.
    let ctx = Arc::new(TaskContext::default());
    let out0 = concat_batches(
        &schema,
        &collect(optimized.execute(0, Arc::clone(&ctx))?).await?,
    )?;
    let out1 = concat_batches(
        &schema,
        &collect(optimized.execute(1, Arc::clone(&ctx))?).await?,
    )?;
    let p0_vals = out0
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let s0_vals = out0
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(p0_vals.values(), &[10, 10, 50, 50]);
    assert_eq!(s0_vals.values(), &[3, 9, 1, 2]);

    let p1_vals = out1
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let s1_vals = out1
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(p1_vals.values(), &[150, 200, 200]);
    assert_eq!(s1_vals.values(), &[4, 2, 8]);
    Ok(())
}

#[tokio::test]
async fn radix_spill_matches_in_memory_under_tight_memory_pool() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // 20 batches × 500 rows = 10,000 rows across 500 distinct partitions.
    let mut batches = Vec::new();
    for b in 0..20_i64 {
        let mut ps = Vec::with_capacity(500);
        let mut seqs = Vec::with_capacity(500);
        let mut payloads = Vec::with_capacity(500);
        for r in 0..500_i64 {
            let idx = b * 500 + r;
            let p = idx % 500;
            ps.push(p);
            seqs.push((idx * 37) % 10_000);
            payloads.push(format!("row-{idx:05}-payload-padding-for-memory-pressure"));
        }
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ps)),
                Arc::new(Int64Array::from(seqs)),
                Arc::new(StringArray::from(payloads)),
            ],
        )?);
    }

    // Reference: SortExec([p ASC, seq ASC]) with unlimited memory.
    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new_default(col_expr("p", 0)),
        PhysicalSortExpr::new_default(col_expr("seq", 1)),
    ])
    .unwrap();
    let expected = collect_sorted(&schema, batches.clone(), ordering.clone()).await?;

    // Tight 256 KiB FairSpillPool forcing radix hash-partitioned spilling!
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(256 * 1024));
    let tight_ctx = task_context_with_pool(Arc::clone(&pool))?;

    let spill_source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));
    let exec = HashGroupedOrderExec::try_new(
        spill_source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::Unordered,
            spill: SpillConfig {
                radix_buckets: 16,
                spill_buffer_rows: 256,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;

    let grouped = collect_grouped(&exec, 0, Arc::clone(&tight_ctx)).await?;
    assert_eq!(
        pool.reserved(),
        0,
        "memory pool must return to 0 after completion"
    );
    let spills = exec
        .metrics()
        .expect("metrics present")
        .spill_count()
        .unwrap_or(0);
    assert!(
        spills > 0,
        "tight memory pool must exercise radix spilling (spill_count={spills})"
    );

    // Every emitted partition must be complete and internally ordered by seq;
    // re-sorting the combined output by (p, seq) must match reference bit-for-bit.
    let mut total_rows = 0;
    let mut out_batches = Vec::new();
    for gb in grouped {
        let p_arr = gb
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let s_arr = gb
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for r in &gb.partition_ranges {
            assert!(r.is_complete);
            let pk = p_arr.value(r.start);
            for i in r.start..r.end {
                assert_eq!(p_arr.value(i), pk);
                if i > r.start {
                    assert!(s_arr.value(i - 1) <= s_arr.value(i));
                }
            }
        }
        total_rows += gb.batch.num_rows();
        out_batches.push(gb.batch);
    }
    assert_eq!(total_rows, 10_000);

    // Canonicalize order across unordered partitions and compare exact rows.
    let actual = collect_sorted(&schema, out_batches, ordering).await?;
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn heavy_hitter_single_partition_skew_falls_back_to_external_sort() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("pad", DataType::Utf8, false),
    ]));

    // 100% single-partition skew: all 4,000 rows share p = 7!
    let mut batches = Vec::new();
    for b in 0..10_i64 {
        let ps = vec![7_i64; 400];
        let seqs: Vec<i64> = (0..400_i64).map(|r| 4000 - (b * 400 + r)).collect();
        let pads: Vec<String> = (0..400)
            .map(|r| format!("skew-heavy-hitter-padding-bytes-{b}-{r:04}"))
            .collect();
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ps)),
                Arc::new(Int64Array::from(seqs)),
                Arc::new(StringArray::from(pads)),
            ],
        )?);
    }

    // Tight 256 KiB pool + reduced sort_spill_reservation_bytes forces spill +
    // heavy-hitter external SortExec fallback without exceeding the pool budget.
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(256 * 1024));
    let session_cfg = SessionConfig::new().with_sort_spill_reservation_bytes(16 * 1024);
    let ctx = task_context_with_pool_and_config(Arc::clone(&pool), session_cfg)?;

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            target_batch_size: Some(512),
            spill: SpillConfig {
                radix_buckets: 4,
                spill_buffer_rows: 256,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;

    let grouped = collect_grouped(&exec, 0, ctx).await?;
    assert_eq!(pool.reserved(), 0);
    assert!(
        metric_value(&exec, "hash_group_external_sort_fallbacks") >= 1,
        "100% single-partition skew must trigger external sort fallback"
    );

    let mut all_seqs = Vec::new();
    assert!(grouped.len() > 1);
    for (i, gb) in grouped.iter().enumerate() {
        assert_eq!(
            gb.partition_ranges,
            [PartitionRange {
                start: 0,
                end: gb.batch.num_rows(),
                is_complete: i + 1 == grouped.len(),
            }]
        );
        let s = gb
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        all_seqs.extend_from_slice(s.values());
    }
    let expected_seqs: Vec<i64> = (1..=4000).collect();
    assert_eq!(all_seqs, expected_seqs);
    Ok(())
}

#[tokio::test]
async fn radix_spill_resources_exhausted_falls_back_to_external_sort() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));

    // 4 batches × 8,192 rows = 32,768 rows across 1,000 evenly distributed partitions.
    // Each batch is 128 KiB (`i64` + `i64`), so batch 0 fits in the 296 KiB pool and
    // batch 1 triggers overflow; after `take_spill_input` drops ingest metadata,
    // `buffered` retains 128 KiB, leaving ~168 KiB free.
    let mut batches = Vec::new();
    for b in 0..4_i64 {
        let mut ps = Vec::with_capacity(8_192);
        let mut seqs = Vec::with_capacity(8_192);
        for r in 0..8_192_i64 {
            let idx = b * 8_192 + r;
            ps.push(idx % 1_000);
            seqs.push((idx * 37) % 32_768);
        }
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ps)),
                Arc::new(Int64Array::from(seqs)),
            ],
        )?);
    }

    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new_default(col_expr("p", 0)),
        PhysicalSortExpr::new_default(col_expr("seq", 1)),
    ])
    .unwrap();
    let expected = collect_sorted(&schema, batches.clone(), ordering.clone()).await?;

    // Exercise both radix-spill tight-headroom paths under GroupEmitOrder::Unordered:
    // - 8192 buckets under 296 KiB exhausts pool headroom in `RadixSpillPartitioner::try_new`
    //   and falls back cleanly to external sort without opening bucket spill files;
    // - 64 buckets with `spill_buffer_rows = 8192` under 216 KiB succeeds `try_new`
    //   (~15 KiB) with ~73 KiB free while `buffered` (128 KiB) is still live: adaptive
    //   chunking shrinks the 8192-row chunk (96 KiB) to fit inside radix spill without
    //   external sort fallback (and stays well under default `ulimit -n = 1024`).
    for (radix_buckets, spill_buffer_rows, pool_kib, expect_fallback) in
        [(8192, 256, 296, true), (64, 8192, 216, false)]
    {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(pool_kib * 1024));
        let session_cfg =
            SessionConfig::new().with_sort_spill_reservation_bytes(16 * 1024);
        let ctx = task_context_with_pool_and_config(Arc::clone(&pool), session_cfg)?;

        let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::new(
            vec![batches.clone()],
            Arc::clone(&schema),
        ));
        let exec = HashGroupedOrderExec::try_new(
            source,
            vec![col_expr("p", 0)],
            vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::Unordered,
                target_batch_size: Some(512),
                spill: SpillConfig {
                    radix_buckets,
                    spill_buffer_rows,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;

        let grouped = collect_grouped(&exec, 0, ctx).await?;
        assert_eq!(
            pool.reserved(),
            0,
            "memory pool must return to 0 (radix_buckets={radix_buckets})"
        );
        let fallbacks = metric_value(&exec, "hash_group_external_sort_fallbacks");
        if expect_fallback {
            assert!(
                fallbacks >= 1,
                "radix exhaustion must fall back to external sort (radix_buckets={radix_buckets})"
            );
        } else {
            assert_eq!(
                fallbacks, 0,
                "adaptive radix chunking should avoid external sort fallback (radix_buckets={radix_buckets})"
            );
            assert!(
                exec.metrics()
                    .expect("metrics present")
                    .spill_count()
                    .unwrap_or(0)
                    > 0,
                "tight pool must still exercise radix spilling (radix_buckets={radix_buckets})"
            );
        }

        let mut total_rows = 0;
        let mut out_batches = Vec::new();
        let mut open_group: Option<(i64, i64)> = None;
        for gb in grouped {
            let p_arr = gb
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let s_arr = gb
                .batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for r in &gb.partition_ranges {
                let pk = p_arr.value(r.start);
                if let Some((open_pk, prev_seq)) = open_group.take() {
                    assert_eq!(pk, open_pk);
                    assert!(prev_seq <= s_arr.value(r.start));
                }
                for i in r.start..r.end {
                    assert_eq!(p_arr.value(i), pk);
                    if i > r.start {
                        assert!(s_arr.value(i - 1) <= s_arr.value(i));
                    }
                }
                if !r.is_complete {
                    open_group = Some((pk, s_arr.value(r.end - 1)));
                }
            }
            total_rows += gb.batch.num_rows();
            out_batches.push(gb.batch);
        }
        assert!(open_group.is_none());
        let expected_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, expected_rows);

        let actual = collect_sorted(&schema, out_batches, ordering.clone()).await?;
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[tokio::test]
async fn rejected_batch_with_empty_buffer_handles_tight_pool_without_error() -> Result<()>
{
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    // Single 8,192-row (128 KiB) batch overflows the 64 KiB pool on batch 0 so
    // `buffered.batches` is empty and only `rejected_batch` is handed to overflow.
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..8_192_i64).map(|i| i % 256),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..8_192_i64).map(|i| (i * 37) % 8_192),
            )),
        ],
    )?;
    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new_default(col_expr("p", 0)),
        PhysicalSortExpr::new_default(col_expr("seq", 1)),
    ])
    .unwrap();
    let expected = collect_sorted(&schema, vec![batch.clone()], ordering.clone()).await?;

    // - `(16, 4096)` (default): radix chunking splits `rejected_batch` into bounded
    //   4096-row chunks within 64 KiB.
    // - `(16, 8192)`: adaptive chunking shrinks 8192-row chunks (~98 KiB > 64 KiB) to
    //   4096 rows inside radix spill without falling back to external sort.
    // - `(512, 8192)`: `try_new` (~86 KiB > 64 KiB) exhausts headroom with empty
    //   `buffered.batches` and must fall back cleanly to external sort.
    for (radix_buckets, spill_buffer_rows, expect_fallback) in
        [(16, 4096, false), (16, 8192, false), (512, 8192, true)]
    {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * 1024));
        let session_cfg =
            SessionConfig::new().with_sort_spill_reservation_bytes(8 * 1024);
        let ctx = task_context_with_pool_and_config(Arc::clone(&pool), session_cfg)?;
        let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::new(
            vec![vec![batch.clone()]],
            Arc::clone(&schema),
        ));
        let exec = HashGroupedOrderExec::try_new(
            source,
            vec![col_expr("p", 0)],
            vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::Unordered,
                target_batch_size: Some(128),
                spill: SpillConfig {
                    radix_buckets,
                    spill_buffer_rows,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let out_batches = collect_grouped(&exec, 0, ctx)
            .await?
            .into_iter()
            .map(|gb| gb.batch)
            .collect();
        assert_eq!(pool.reserved(), 0);
        let fallbacks = metric_value(&exec, "hash_group_external_sort_fallbacks");
        if expect_fallback {
            assert!(
                fallbacks >= 1,
                "rejected_batch radix exhaustion must fall back to external sort"
            );
        } else {
            assert_eq!(
                fallbacks, 0,
                "adaptive radix chunking should fit rejected_batch without external sort fallback (spill_buffer_rows={spill_buffer_rows})"
            );
            assert!(
                exec.metrics()
                    .expect("metrics present")
                    .spill_count()
                    .unwrap_or(0)
                    > 0,
                "tight pool must still exercise radix spilling (spill_buffer_rows={spill_buffer_rows})"
            );
        }
        let actual = collect_sorted(&schema, out_batches, ordering.clone()).await?;
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[tokio::test]
async fn radix_spill_adapts_remaining_stream_large_multi_bucket_batch_under_tight_pool()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // Under default `SpillConfig` (`radix_buckets = 16`, `spill_buffer_rows = 4096`)
    // and a tight 48 KiB `FairSpillPool`:
    // - `batch0` (16 wide rows, ~25 KiB) is accepted into `buffered`;
    // - `batch1` (16 wide rows, ~25 KiB) overflows into `rejected_batch`; both pass
    //   the fallback gate (~3 KiB radix scratch) and `buffered` is dropped;
    // - `batch2` (4,096 narrow multi-bucket rows) arrives from `remaining_stream`,
    //   where fixed 4096-row scratch (~51 KiB > 48 KiB) previously aborted with
    //   `ResourcesExhausted` instead of shrinking chunk size.
    let wide_batch = |seq_base: i64, fill: char| -> Result<RecordBatch> {
        let pad = fill.to_string().repeat(1536);
        Ok(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..16_i64)),
                Arc::new(Int64Array::from_iter_values(
                    (0..16_i64).map(|i| seq_base - i),
                )),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    pad.as_str(),
                    16,
                ))),
            ],
        )?)
    };
    let batch0 = wide_batch(10_000, 'w')?;
    let batch1 = wide_batch(9_000, 'x')?;
    let batch2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                (0..4_096_i64).map(|i| i % 256),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..4_096_i64).map(|i| (i * 37) % 4_096),
            )),
            Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                "", 4_096,
            ))),
        ],
    )?;
    let batches = vec![batch0, batch1, batch2];

    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new_default(col_expr("p", 0)),
        PhysicalSortExpr::new_default(col_expr("seq", 1)),
    ])
    .unwrap();
    let expected = collect_sorted(&schema, batches.clone(), ordering.clone()).await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(48 * 1024));
    let session_cfg = SessionConfig::new()
        .with_batch_size(128)
        .with_sort_spill_reservation_bytes(8 * 1024);
    let ctx = task_context_with_pool_and_config(Arc::clone(&pool), session_cfg)?;
    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::Unordered,
            target_batch_size: Some(128),
            spill: SpillConfig::default(),
            ..Default::default()
        },
    )?;

    let out_batches: Vec<RecordBatch> = collect_grouped(&exec, 0, ctx)
        .await?
        .into_iter()
        .map(|gb| gb.batch)
        .collect();
    assert_eq!(pool.reserved(), 0);
    assert_eq!(metric_value(&exec, "hash_group_external_sort_fallbacks"), 0);
    assert!(
        exec.metrics()
            .expect("metrics present")
            .spill_count()
            .unwrap_or(0)
            > 0,
        "48 KiB pool must exercise radix spilling"
    );
    let actual = collect_sorted(&schema, out_batches, ordering).await?;
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn memory_pool_denial_without_disk_manager_returns_error_and_frees_all_bytes()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from((0..2000_i64).collect::<Vec<_>>())),
            Arc::new(Int64Array::from((0..2000_i64).rev().collect::<Vec<_>>())),
        ],
    )?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let runtime = Arc::new(
        RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .with_disk_manager_builder(DiskManagerBuilder::default().with_mode(
                datafusion::execution::disk_manager::DiskManagerMode::Disabled,
            ))
            .build()?,
    );
    let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema)));
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig::default(),
    )?;

    let err = collect(exec.execute(0, ctx)?)
        .await
        .expect_err("must fail with ResourcesExhausted when disk spilling is disabled");
    assert!(
        matches!(err, DataFusionError::ResourcesExhausted(_)),
        "expected ResourcesExhausted, got {err:?}"
    );
    assert_eq!(
        pool.reserved(),
        0,
        "0 bytes must remain reserved after denial"
    );
    Ok(())
}

#[tokio::test]
async fn early_limit_drop_and_cooperative_yielding_release_all_memory() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(
                (0..1000_i64).map(|i| i % 200).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((0..1000_i64).rev().collect::<Vec<_>>())),
        ],
    )?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let ctx = task_context_with_pool(Arc::clone(&pool))?;

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema)));
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            target_batch_size: Some(32),
            cooperative: CooperativeBudget {
                rows_per_quantum: 64,
                poll_time_slice: None,
                yield_every_quantum: true,
            },
            ..Default::default()
        },
    )?;

    // Pull only ONE small batch (simulating LIMIT) and drop stream early.
    {
        let mut stream = exec.execute_grouped(0, ctx)?;
        let first = stream
            .next()
            .await
            .transpose()?
            .expect("at least one batch");
        assert!(first.batch.num_rows() > 0);
        assert!(first.batch.num_rows() <= 32);
    }
    assert_eq!(
        pool.reserved(),
        0,
        "early stream drop must release all reserved memory"
    );
    Ok(())
}

#[tokio::test]
async fn sql_window_optimizer_rule_replaces_sort_exec_with_bit_exact_results()
-> Result<()> {
    // Baseline SessionContext (standard DataFusion with SortExec).
    let base_ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(4));

    // Optimized SessionContext with HashGroupedOrderRule appended.
    let state = SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_target_partitions(4))
        .with_default_features()
        .with_physical_optimizer_rule(Arc::new(HashGroupedOrderRule::default()))
        .build();
    let opt_ctx = SessionContext::new_with_state(state);

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(
                (0..400_i64)
                    .map(|i| if i % 17 == 0 { None } else { Some(i % 25) })
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..400_i64).map(|i| (i * 53) % 400).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((1..=400_i64).collect::<Vec<_>>())),
        ],
    )?;

    base_ctx.register_batch("t", batch.clone())?;
    opt_ctx.register_batch("t", batch)?;

    let sql = "SELECT p, seq, val, \
               ROW_NUMBER() OVER (PARTITION BY p ORDER BY seq ASC) AS rn, \
               SUM(val) OVER (PARTITION BY p ORDER BY seq ASC) AS running_sum, \
               LAG(val, 1, -1) OVER (PARTITION BY p ORDER BY seq ASC) AS prev_val \
               FROM t \
               ORDER BY p ASC NULLS LAST, seq ASC, val ASC";

    let opt_df = opt_ctx.sql(sql).await?;
    let opt_plan = opt_df.clone().create_physical_plan().await?;
    let plan_text = displayable(opt_plan.as_ref()).indent(true).to_string();
    assert!(
        plan_text.contains("HashGroupedOrderExec"),
        "HashGroupedOrderRule must replace SortExec beneath window:\n{plan_text}"
    );

    let expected = base_ctx.sql(sql).await?.collect().await?;
    let actual = opt_df.collect().await?;
    let expected_cat = concat_batches(&expected[0].schema(), &expected)?;
    let actual_cat = concat_batches(&actual[0].schema(), &actual)?;
    assert_eq!(actual_cat, expected_cat);
    Ok(())
}

#[tokio::test]
async fn range_partitioned_subset_and_desc_alignment_require_zero_repartition()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p1", DataType::Int64, false),
        Field::new("p2", DataType::Utf8, false),
        Field::new("seq", DataType::Int64, false),
    ]));

    // DESC range partitioning on p1 alone:
    // Partition 0: p1 > 100 (values 200, 150)
    // Partition 1: p1 <= 100 (values 50, 10)
    let p0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![150, 200, 150, 200])),
            Arc::new(StringArray::from(vec!["a", "a", "a", "b"])),
            Arc::new(Int64Array::from(vec![9, 4, 2, 1])),
        ],
    )?;
    let p1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 50, 50])),
            Arc::new(StringArray::from(vec!["x", "y", "y"])),
            Arc::new(Int64Array::from(vec![3, 7, 1])),
        ],
    )?;

    let desc_opts = SortOptions {
        descending: true,
        nulls_first: false,
    };
    let range_ordering =
        LexOrdering::new(vec![PhysicalSortExpr::new(col_expr("p1", 0), desc_opts)])
            .unwrap();
    let split_points = vec![SplitPoint::new(vec![ScalarValue::Int64(Some(100))])];
    let range_part =
        Partitioning::Range(RangePartitioning::try_new(range_ordering, split_points)?);

    let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::with_partitioning(
        vec![vec![p0], vec![p1]],
        Arc::clone(&schema),
        range_part.clone(),
        None,
    ));

    // PARTITION BY p1, p2 (superset of Range([p1 DESC])!)
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p1", 0), col_expr("p2", 1)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 2))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            ..Default::default()
        },
    )?;

    // Default partition sort options automatically inherited DESC for p1!
    assert_eq!(exec.partition_sort_options()[0], desc_opts);

    let plan: Arc<dyn ExecutionPlan> = Arc::new(exec);
    assert_eq!(plan.output_partitioning(), &range_part);
    let mut cfg = ConfigOptions::default();
    cfg.execution.target_partitions = 2;
    cfg.optimizer.subset_repartition_threshold = 2;
    let optimized = EnsureRequirements::new().optimize(plan, &cfg)?;
    let plan_str = displayable(optimized.as_ref()).indent(true).to_string();
    assert!(
        !plan_str.contains("RepartitionExec"),
        "Range([p1]) must satisfy KeyPartitioned([p1, p2]) with zero RepartitionExec:\n{plan_str}"
    );

    let ctx = Arc::new(TaskContext::default());
    let out0 = concat_batches(
        &schema,
        &collect(optimized.execute(0, Arc::clone(&ctx))?).await?,
    )?;
    let p1_vals = out0
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let s_vals = out0
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    // Partition 0 emitted in p1 DESC order: 200 before 150, with seq ASC inside (150, "a")!
    assert_eq!(p1_vals.values(), &[200, 200, 150, 150]);
    assert_eq!(s_vals.values(), &[4, 1, 2, 9]);
    Ok(())
}

#[tokio::test]
async fn partition_key_order_spill_preserves_global_order_and_pruning() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("keep_flag", DataType::Boolean, false),
        Field::new("pad", DataType::Utf8, false),
    ]));

    // 36 batches × 200 rows = 7,200 rows across 40 partitions (~650 KiB > 512 KiB pool);
    // ONLY even partitions have keep_flag=true!
    let mut batches = Vec::new();
    let mut surviving = Vec::new();
    for b in 0..36_i64 {
        let mut ps = Vec::with_capacity(200);
        let mut seqs = Vec::with_capacity(200);
        let mut flags = Vec::with_capacity(200);
        let mut pads = Vec::with_capacity(200);
        for r in 0..200_i64 {
            let idx = b * 200 + r;
            let p = 39 - (idx % 40);
            ps.push(p);
            seqs.push(7200 - idx);
            flags.push(p % 2 == 0 && b == 0 && r < 40);
            pads.push(format!(
                "partition-key-order-spill-padding-payload-{idx:05}"
            ));
        }
        let even = BooleanArray::from_iter(ps.iter().map(|p| Some(p % 2 == 0)));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ps)),
                Arc::new(Int64Array::from(seqs)),
                Arc::new(BooleanArray::from(flags)),
                Arc::new(StringArray::from(pads)),
            ],
        )?;
        surviving.push(filter_record_batch(&batch, &even)?);
        batches.push(batch);
    }

    let ordering = LexOrdering::new(vec![
        PhysicalSortExpr::new_default(col_expr("p", 0)),
        PhysicalSortExpr::new_default(col_expr("seq", 1)),
    ])
    .unwrap();
    let expected = collect_sorted(&schema, surviving, ordering).await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(512 * 1024));
    let session_cfg = SessionConfig::new()
        .with_batch_size(512)
        .with_sort_spill_reservation_bytes(32 * 1024);
    let ctx = task_context_with_pool_and_config(Arc::clone(&pool), session_cfg)?;

    let source: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema)));
    let filter = Arc::new(BooleanColumnsMaskFilter::try_new([2])?);
    let exec = HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            target_batch_size: Some(256),
            spill: SpillConfig {
                spill_buffer_rows: 256,
                ..Default::default()
            },
            ..Default::default()
        },
    )?
    .with_partition_filter(filter)?;

    let out_batches = collect(exec.execute(0, ctx)?).await?;
    assert_eq!(pool.reserved(), 0);
    assert!(metric_value(&exec, "hash_group_external_sort_fallbacks") >= 1);

    let out = concat_batches(&schema, &out_batches)?;
    assert_eq!(out, expected);
    Ok(())
}

#[tokio::test]
async fn empty_input_zero_row_batches_and_large_partition_chunking() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let empty_batch = RecordBatch::new_empty(Arc::clone(&schema));

    // 1. Empty / zero-row batches
    let empty_src: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::new(
        vec![vec![empty_batch.clone(), empty_batch]],
        Arc::clone(&schema),
    ));
    let empty_exec = HashGroupedOrderExec::try_new(
        empty_src,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig::default(),
    )?;
    let out = collect_grouped(&empty_exec, 0, Arc::new(TaskContext::default())).await?;
    assert!(out.is_empty());

    // 2. Single in-memory partition larger than target_batch_size -> multiple chunks
    let large = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![9_i64; 100])),
            Arc::new(Int64Array::from((0..100_i64).rev().collect::<Vec<_>>())),
        ],
    )?;
    let large_src: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::new(vec![vec![large]], Arc::clone(&schema)));
    let large_exec = HashGroupedOrderExec::try_new(
        large_src,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            target_batch_size: Some(30),
            ..Default::default()
        },
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_context_with_pool(Arc::clone(&pool))?;
    let mut stream = large_exec.execute_grouped(0, ctx)?;
    let mut chunks = Vec::new();
    for (i, rows) in [30, 30, 30, 10].into_iter().enumerate() {
        let chunk = stream
            .next()
            .await
            .expect("expected oversized group chunk")?;
        assert_eq!(chunk.batch.num_rows(), rows);
        assert_eq!(
            chunk.partition_ranges,
            [PartitionRange {
                start: 0,
                end: rows,
                is_complete: i == 3,
            }]
        );
        chunks.push(chunk);
    }
    assert_eq!(pool.reserved(), 0);
    assert!(stream.next().await.is_none());
    let metrics = large_exec.metrics().unwrap();
    assert_eq!(metrics.output_rows(), Some(100));
    assert!(metrics.elapsed_compute().is_some_and(|nanos| nanos > 0));
    let plain = collect(large_exec.execute(0, Arc::new(TaskContext::default()))?).await?;
    assert_eq!(plain.iter().map(RecordBatch::num_rows).sum::<usize>(), 100);
    assert_eq!(large_exec.metrics().unwrap().output_rows(), Some(200));
    let combined = concat_batches(
        &schema,
        &chunks.into_iter().map(|c| c.batch).collect::<Vec<_>>(),
    )?;
    let seqs = combined
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let expected: Vec<i64> = (0..100).collect();
    assert_eq!(seqs.values(), expected.as_slice());
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): RangePartitioning::try_new_with_samples
// and dynamic range partition scale-up from retained samples were added in DataFusion 56.0.
/*
#[tokio::test]
async fn range_partitioned_scale_up_preserves_range_partitioning() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
    ]));
    let p0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 40, 10, 40])),
            Arc::new(Int64Array::from(vec![2, 5, 1, 3])),
        ],
    )?;
    let p1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![60, 90, 60, 90])),
            Arc::new(Int64Array::from(vec![8, 7, 4, 2])),
        ],
    )?;

    let ordering =
        LexOrdering::new(vec![PhysicalSortExpr::new_default(col_expr("p", 0))]).unwrap();
    let samples = vec![
        SplitPoint::new(vec![ScalarValue::Int64(Some(25))]),
        SplitPoint::new(vec![ScalarValue::Int64(Some(50))]),
        SplitPoint::new(vec![ScalarValue::Int64(Some(75))]),
    ];
    // Start at 2 partitions with 3 retained samples (can scale cleanly to 4 Range partitions!).
    let range_part = Partitioning::Range(RangePartitioning::try_new_with_samples(
        ordering, samples, 2,
    )?);
    let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::with_partitioning(
        vec![vec![p0], vec![p1]],
        Arc::clone(&schema),
        range_part,
        None,
    ));

    let exec: Arc<dyn ExecutionPlan> = Arc::new(HashGroupedOrderExec::try_new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            ..Default::default()
        },
    )?);

    let mut cfg = ConfigOptions::default();
    cfg.execution.target_partitions = 4;
    let optimized = EnsureRequirements::new().optimize(exec, &cfg)?;
    let plan_str = displayable(optimized.as_ref()).indent(true).to_string();
    assert!(
        matches!(optimized.output_partitioning(), Partitioning::Range(r) if r.partition_count() == 4),
        "scaling 2->4 with samples must preserve 4-way Partitioning::Range:\n{plan_str}"
    );
    assert!(
        !plan_str.contains("SortExec"),
        "HashGroupedOrderExec must not require SortExec after Range scale-up:\n{plan_str}"
    );
    Ok(())
}
*/

/// Mock consumer mirroring `MatchRecognizeExec`'s optimizer contract:
/// - Initially requires `Distribution::KeyPartitioned(partition_by)` and
///   `OrderingRequirements([partition_by, order_by])` so `EnsureRequirements`
///   inserts `SortExec([p, seq])` (and skips `RepartitionExec` on Range inputs).
/// - Once rewritten by [`HashGroupedOrderRule`] via [`GroupedOrderConsumer`],
///   the consumer detects its `HashGroupedOrderExec` child (configured with
///   `GroupEmitOrder::Unordered` and `BooleanColumnsMaskFilter`), drops the
///   input ordering requirement, and passes DataFusion's `SanityCheckPlan`.
#[derive(Debug, Clone)]
struct MockMatchRecognizeConsumer {
    input: Arc<dyn ExecutionPlan>,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: Vec<PhysicalSortExpr>,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
    properties: Arc<PlanProperties>,
}

impl MockMatchRecognizeConsumer {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        partition_by: Vec<Arc<dyn PhysicalExpr>>,
        order_by: Vec<PhysicalSortExpr>,
        filter: Option<Arc<dyn PartitionMaskExtractor>>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            input.output_partitioning().clone(),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            input,
            partition_by,
            order_by,
            filter,
            properties,
        }
    }

    fn grouped_input(&self) -> Option<&HashGroupedOrderExec> {
        self.input.downcast_ref::<HashGroupedOrderExec>()
    }
}

impl DisplayAs for MockMatchRecognizeConsumer {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        write!(
            f,
            "MockMatchRecognizeConsumer(grouped={})",
            self.grouped_input().is_some()
        )
    }
}

impl ExecutionPlan for MockMatchRecognizeConsumer {
    fn name(&self) -> &'static str {
        "MockMatchRecognizeConsumer"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let child = children.remove(0);
        Ok(Arc::new(Self::new(
            child,
            self.partition_by.clone(),
            self.order_by.clone(),
            self.filter.clone(),
        )))
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![Distribution::KeyPartitioned(
            self.partition_by.clone(),
        )])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        if self.grouped_input().is_some() {
            // Grouped mode consumes HashGroupedOrderExec::execute_grouped()
            // directly, so cross-partition key ordering is not required!
            return vec![None];
        }
        let mut reqs: Vec<PhysicalSortRequirement> = self
            .partition_by
            .iter()
            .map(|e| PhysicalSortRequirement::new(Arc::clone(e), None))
            .collect();
        reqs.extend(
            self.order_by
                .iter()
                .cloned()
                .map(PhysicalSortRequirement::from),
        );
        vec![LexRequirement::new(reqs).map(OrderingRequirements::from)]
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.input.execute(partition, context)
    }
}

#[derive(Debug)]
struct MockMatchRecognizeAdapter;

impl GroupedOrderConsumer for MockMatchRecognizeAdapter {
    fn match_consumer(&self, node: &dyn ExecutionPlan) -> Option<GroupedOrderTarget> {
        let consumer = node.downcast_ref::<MockMatchRecognizeConsumer>()?;
        if consumer.grouped_input().is_some() {
            return None;
        }
        Some(GroupedOrderTarget {
            partition_by: consumer.partition_by.clone(),
            emit_order: GroupEmitOrder::Unordered,
            partition_filter: consumer.filter.clone(),
        })
    }

    fn rewrite_consumer(
        &self,
        node: Arc<dyn ExecutionPlan>,
        replacement: Arc<HashGroupedOrderExec>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        replace_children_if_necessary(node, vec![replacement])
    }
}

#[tokio::test]
async fn custom_unordered_consumer_passes_sanity_check_with_range_and_pruning()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("sym_a", DataType::Boolean, false),
        Field::new("sym_b", DataType::Boolean, false),
    ]));

    // 2 Range partitions: p <= 50 in part 0, p > 50 in part 1.
    // Only p=20 (part 0) and p=80 (part 1) satisfy BOTH sym_a and sym_b!
    let p0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 10, 20, 30, 20])),
            Arc::new(Int64Array::from(vec![2, 9, 1, 3, 5, 6])),
            Arc::new(BooleanArray::from(vec![
                true, true, false, false, false, false,
            ])),
            Arc::new(BooleanArray::from(vec![
                false, false, false, true, true, false,
            ])),
        ],
    )?;
    let p1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![80, 90, 80, 70])),
            Arc::new(Int64Array::from(vec![4, 2, 1, 8])),
            Arc::new(BooleanArray::from(vec![true, false, false, true])),
            Arc::new(BooleanArray::from(vec![false, true, true, false])),
        ],
    )?;

    let range_ordering =
        LexOrdering::new(vec![PhysicalSortExpr::new_default(col_expr("p", 0))]).unwrap();
    let range_part = Partitioning::Range(RangePartitioning::try_new(
        range_ordering,
        vec![SplitPoint::new(vec![ScalarValue::Int64(Some(50))])],
    )?);

    let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::with_partitioning(
        vec![vec![p0], vec![p1]],
        Arc::clone(&schema),
        range_part.clone(),
        None,
    ));

    let filter: Arc<dyn PartitionMaskExtractor> =
        Arc::new(BooleanColumnsMaskFilter::try_new([2, 3])?);
    let initial: Arc<dyn ExecutionPlan> = Arc::new(MockMatchRecognizeConsumer::new(
        source,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        Some(filter),
    ));

    let mut cfg = ConfigOptions::default();
    cfg.execution.target_partitions = 2;
    cfg.optimizer.preserve_file_partitions = 2;

    // 1. Standard DataFusion EnsureRequirements inserts SortExec([p, seq]) and
    //    ZERO RepartitionExec because Partitioning::Range satisfies KeyPartitioned!
    let enforced = EnsureRequirements::new().optimize(initial, &cfg)?;
    let enforced_str = displayable(enforced.as_ref()).indent(true).to_string();
    assert!(
        enforced_str.contains("SortExec"),
        "EnsureRequirements should insert SortExec before HashGroupedOrderRule:\n{enforced_str}"
    );
    assert!(
        !enforced_str.contains("RepartitionExec"),
        "Range partitioning must satisfy KeyPartitioned without RepartitionExec:\n{enforced_str}"
    );

    // 2. HashGroupedOrderRule with MockMatchRecognizeAdapter replaces SortExec
    //    with HashGroupedOrderExec(Unordered, filter) and switches consumer to
    //    grouped mode.
    let rule = HashGroupedOrderRule::default()
        .with_consumer(Arc::new(MockMatchRecognizeAdapter));
    let rewritten = rule.optimize(enforced, &cfg)?;

    // 3. DataFusion's own check_plan_tree_sanity must accept the rewritten plan!
    check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;
    let checked = rewritten;
    let checked_str = displayable(checked.as_ref()).indent(true).to_string();
    assert!(
        checked_str.contains("MockMatchRecognizeConsumer(grouped=true)")
            && checked_str.contains("HashGroupedOrderExec")
            && !checked_str.contains("SortExec")
            && !checked_str.contains("RepartitionExec"),
        "Expected grouped consumer + HashGroupedOrderExec with zero SortExec/RepartitionExec:\n{checked_str}"
    );
    assert_eq!(checked.output_partitioning(), &range_part);

    // 4. Execute grouped stream directly on both physical partitions:
    let consumer = checked
        .downcast_ref::<MockMatchRecognizeConsumer>()
        .expect("root is MockMatchRecognizeConsumer");
    let grouped = consumer
        .grouped_input()
        .expect("grouped HashGroupedOrderExec attached");
    assert_eq!(grouped.config().emit_order, GroupEmitOrder::Unordered);

    let ctx = Arc::new(TaskContext::default());
    let g0 = collect_grouped(grouped, 0, Arc::clone(&ctx)).await?;
    assert_eq!(g0.len(), 1);
    assert_eq!(g0[0].partition_ranges.len(), 1);
    assert_eq!(g0[0].batch.num_rows(), 3);
    assert_eq!(
        g0[0]
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[20, 20, 20]
    );
    assert_eq!(
        g0[0]
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[3, 6, 9]
    );

    let g1 = collect_grouped(grouped, 1, ctx).await?;
    assert_eq!(g1.len(), 1);
    assert_eq!(g1[0].partition_ranges.len(), 1);
    assert_eq!(g1[0].batch.num_rows(), 2);
    assert_eq!(
        g1[0]
            .batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[80, 80]
    );
    assert_eq!(
        g1[0]
            .batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[1, 4]
    );

    // 5. Verify multi-partition coalescing SortExec(preserve_partitioning=false)
    //    is NOT rewritten (preserves partition count semantics).
    let two_part_src: Arc<dyn ExecutionPlan> =
        Arc::new(TestMemoryExec::with_partitioning(
            vec![
                vec![RecordBatch::new_empty(Arc::clone(&schema))],
                vec![RecordBatch::new_empty(Arc::clone(&schema))],
            ],
            Arc::clone(&schema),
            range_part,
            None,
        ));
    let coalescing_sort: Arc<dyn ExecutionPlan> = Arc::new(
        SortExec::new(
            LexOrdering::new(vec![
                PhysicalSortExpr::new_default(col_expr("p", 0)),
                PhysicalSortExpr::new_default(col_expr("seq", 1)),
            ])
            .unwrap(),
            two_part_src,
        )
        .with_preserve_partitioning(false),
    );
    let wrapped: Arc<dyn ExecutionPlan> = Arc::new(MockMatchRecognizeConsumer::new(
        coalescing_sort,
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        None,
    ));
    let untouched = rule.optimize(wrapped, &cfg)?;
    assert!(
        displayable(untouched.as_ref())
            .indent(true)
            .to_string()
            .contains("SortExec"),
        "coalescing multi-partition SortExec must not be replaced by partition-preserving HashGroupedOrderExec"
    );

    Ok(())
}

#[tokio::test]
async fn oversized_input_stops_filter_work_at_the_first_quantum() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Debug, Default)]
    struct Visited(AtomicUsize);
    impl PartitionMaskExtractor for Visited {
        fn required_mask(&self) -> u64 {
            1
        }
        fn display_summary(&self) -> String {
            "visited".into()
        }
        fn referenced_columns(&self) -> Vec<usize> {
            vec![]
        }
        fn accumulate_batch(
            &self,
            batch: &RecordBatch,
            ids: &[usize],
            masks: &mut [u64],
        ) -> Result<()> {
            self.0.fetch_add(batch.num_rows(), Ordering::Relaxed);
            for &id in ids {
                masks[id] |= 1;
            }
            Ok(())
        }
    }
    let schema = Arc::new(Schema::new(vec![Field::new("p", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![1; 2048]))],
    )?;
    let visited = Arc::new(Visited::default());
    let exec = HashGroupedOrderExec::try_new(
        Arc::new(TestMemoryExec::new(vec![vec![batch]], schema)),
        vec![col_expr("p", 0)],
        Vec::new(),
        HashGroupedOrderConfig {
            cooperative: CooperativeBudget {
                rows_per_quantum: 31,
                poll_time_slice: None,
                yield_every_quantum: true,
            },
            ..Default::default()
        },
    )?
    .with_partition_filter(visited.clone())?;
    let task = Arc::new(TaskContext::default());
    let pool = Arc::clone(task.memory_pool());
    let mut stream = exec.execute_grouped(0, task)?;
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(visited.0.load(Ordering::Relaxed), 31);
    drop(stream);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

fn packing_mode_fixture(
    nullable_partition_keys: bool,
) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    let mut fields = vec![
        Field::new("p", DataType::Int32, nullable_partition_keys),
        Field::new("d32_opt", DataType::Date32, true),
        Field::new("i64_nn", DataType::Int64, false),
        Field::new("i32_nn", DataType::Int32, false),
        Field::new("i64_opt", DataType::Int64, true),
        Field::new("i32_opt", DataType::Int32, true),
        Field::new("i16_opt", DataType::Int16, true),
        Field::new("i64_opt2", DataType::Int64, true),
        Field::new("i64_opt3", DataType::Int64, true),
        Field::new("i64_opt4", DataType::Int64, true),
        Field::new("i64_opt5", DataType::Int64, true),
        Field::new("i64_opt6", DataType::Int64, true),
        Field::new("i64_opt7", DataType::Int64, true),
        Field::new("i64_opt8", DataType::Int64, true),
    ];
    if !nullable_partition_keys {
        fields.insert(1, Field::new("d32_nn", DataType::Date32, false));
    }
    let schema = Arc::new(Schema::new(fields));

    let (num_batches, batch_size, partitions, date_period, i64_period) =
        if nullable_partition_keys {
            (3, 200, 5, 5, 6)
        } else {
            (6, 40, 3, 6, 5)
        };
    let mut batches = Vec::new();
    for batch in 0..num_batches {
        let rows = batch * batch_size..(batch + 1) * batch_size;
        let p = Int32Array::from_iter(rows.clone().map(|i| {
            (!(nullable_partition_keys && i % 7 == 0)).then_some(i % partitions)
        }));
        let d32_opt = Date32Array::from_iter(rows.clone().map(|i| {
            (i % date_period != 0).then_some(if nullable_partition_keys {
                (i * 13) % 17 - 8
            } else {
                10_000 + (i * 7) % 13
            })
        }));
        let i64_nn = Int64Array::from_iter_values(rows.clone().map(|i| {
            i64::from(if nullable_partition_keys {
                (i * 29) % 23 - 11
            } else {
                (i * 13) % 17 - 8
            })
        }));
        let i32_nn = Int32Array::from_iter_values(rows.clone().map(|i| {
            let multiplier = if nullable_partition_keys { 7 } else { 5 };
            (i * multiplier) % 11 - 5
        }));
        let i64_opt = Int64Array::from_iter(rows.clone().map(|i| {
            (i % i64_period != 0).then_some(if nullable_partition_keys {
                match i % 9 {
                    0 => i64::MIN,
                    1 => i64::MAX,
                    _ => i64::from((i * 19) % 15 - 7),
                }
            } else {
                i64::from((i * 17) % 19 - 9)
            })
        }));
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(p),
            Arc::new(d32_opt),
            Arc::new(i64_nn),
            Arc::new(i32_nn),
            Arc::new(i64_opt),
            Arc::new(Int32Array::from_iter(
                rows.clone()
                    .map(|i| (i % 4 != 0).then_some((i * 11) % 9 - 4)),
            )),
            Arc::new(Int16Array::from_iter(
                rows.clone()
                    .map(|i| (i % 3 != 0).then_some(((i * 5) % 13 - 6) as i16)),
            )),
            Arc::new(Int64Array::from_iter(
                rows.clone()
                    .map(|i| (i % 11 != 0).then_some(i64::from(i % 7 - 3))),
            )),
            Arc::new(Int64Array::from_iter(rows.clone().map(|i| {
                (i % 8 != 0).then_some(i64::from(num_batches * batch_size - i))
            }))),
            Arc::new(Int64Array::from_iter(
                rows.clone()
                    .map(|i| (i % 9 != 0).then_some(i64::from(i % 3))),
            )),
        ];
        for c in 5..=8 {
            columns.push(Arc::new(Int64Array::from_iter(rows.clone().map(|i| {
                (i % (c + 5) != 0).then_some(i64::from((i * (2 * c + 1)) % (c + 7) - c))
            }))));
        }
        if !nullable_partition_keys {
            columns.insert(
                1,
                Arc::new(Date32Array::from_iter_values(
                    rows.map(|i| 10_000 + (i * 19) % 23),
                )),
            );
        }
        batches.push(RecordBatch::try_new(Arc::clone(&schema), columns)?);
    }
    Ok((schema, batches))
}

type SortKey = (&'static str, bool, bool);

async fn assert_packing_modes_match_sort(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    cases: &[&[SortKey]],
    cooperative: CooperativeBudget,
) -> Result<()> {
    let partition_key = col_expr("p", 0);
    for case in cases {
        let order_columns = case
            .iter()
            .map(|&(name, _, _)| schema.index_of(name))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let order_exprs: Vec<_> = case
            .iter()
            .zip(&order_columns)
            .map(|(&(name, descending, nulls_first), &col)| {
                PhysicalSortExpr::new(
                    col_expr(name, col),
                    SortOptions {
                        descending,
                        nulls_first,
                    },
                )
            })
            .collect();
        let reference_order = LexOrdering::new(
            std::iter::once(PhysicalSortExpr::new(
                Arc::clone(&partition_key),
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            ))
            .chain(order_exprs.iter().cloned()),
        )
        .unwrap();
        let expected = collect_sorted(schema, batches.to_vec(), reference_order).await?;

        let exec = HashGroupedOrderExec::try_new(
            Arc::new(TestMemoryExec::new(
                vec![batches.to_vec()],
                Arc::clone(schema),
            )),
            vec![Arc::clone(&partition_key)],
            order_exprs,
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::Unordered,
                cooperative,
                ..Default::default()
            },
        )?;
        let grouped = collect_grouped(&exec, 0, Arc::new(TaskContext::default())).await?;
        let actual = concat_batches(schema, grouped.iter().map(|gb| &gb.batch))?;

        let partition_rows = |batch: &RecordBatch| {
            let keys = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let mut rows = BTreeMap::<Option<i32>, Vec<usize>>::new();
            for (row, key) in keys.iter().enumerate() {
                rows.entry(key).or_default().push(row);
            }
            rows
        };
        let actual_partitions = partition_rows(&actual);
        let expected_partitions = partition_rows(&expected);
        assert_eq!(
            actual_partitions.len(),
            expected_partitions.len(),
            "{case:?}"
        );
        for (key, actual_rows) in actual_partitions {
            let expected_rows = &expected_partitions[&key];
            assert_eq!(
                actual_rows.len(),
                expected_rows.len(),
                "partition {key:?} in {case:?}"
            );
            // SortExec and grouped sort may break ties differently.
            for (actual_row, &expected_row) in actual_rows.into_iter().zip(expected_rows)
            {
                for &col in &order_columns {
                    assert_eq!(
                        ScalarValue::try_from_array(actual.column(col), actual_row)?,
                        ScalarValue::try_from_array(expected.column(col), expected_row)?,
                        "mismatch for partition {key:?} column {} in case {case:?}",
                        schema.field(col).name(),
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn compact_nullable_multi_column_sort_matches_reference_across_packing_modes()
-> Result<()> {
    let cases: &[&[SortKey]] = &[
        // PackedU64: nullable Int16 DESC NULLS FIRST, non-null Int32 ASC
        &[("i16_opt", true, true), ("i32_nn", false, false)],
        // PackedU128: nullable Int64 ASC NULLS LAST, non-null Int32 DESC
        &[("i64_opt", false, false), ("i32_nn", true, true)],
        // PerWordU192 (C26 layout): nullable Date32 ASC NULLS LAST, Int64 ASC, Int32 ASC
        &[
            ("d32_opt", false, false),
            ("i64_nn", false, false),
            ("i32_nn", false, false),
        ],
        // PerWordU192 (DESC + NULLS FIRST mix)
        &[
            ("d32_opt", true, true),
            ("i64_nn", true, false),
            ("i32_nn", false, true),
        ],
        // PackedU192: all 3 columns nullable including 64-bit middle column
        &[
            ("d32_opt", false, false),
            ("i64_opt", true, true),
            ("i32_opt", false, true),
        ],
        // PackedU320: 4 nullable 64-bit columns (260 encoded bits)
        &[
            ("i64_opt", false, false),
            ("i64_opt2", true, true),
            ("i64_opt3", false, true),
            ("i64_opt4", true, false),
        ],
        // FullNullable: 8 distinct nullable 64-bit columns (520 encoded bits).
        &[
            ("i64_opt", false, false),
            ("i64_opt2", true, true),
            ("i64_opt3", false, true),
            ("i64_opt4", true, false),
            ("i64_opt5", false, true),
            ("i64_opt6", true, false),
            ("i64_opt7", false, false),
            ("i64_opt8", true, true),
        ],
    ];

    let (schema, batches) = packing_mode_fixture(true)?;
    assert_packing_modes_match_sort(
        &schema,
        &batches,
        cases,
        CooperativeBudget::default(),
    )
    .await
}

#[test]
fn public_sorter_refreshes_replaced_fixed_width_columns() -> Result<()> {
    use datafusion_hash_grouped_order::{PartitionSorter, RowRef};

    let schema = Schema::new(vec![
        Field::new("tied", DataType::Int64, false),
        Field::new("key", DataType::Int64, false),
    ]);
    for multi_column in [false, true] {
        let mut ordering = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        if multi_column {
            ordering.push(PhysicalSortExpr::new_default(col_expr("tied", 0)));
            columns.push(Arc::new(Int64Array::from(vec![0, 0])));
        }
        ordering.push(PhysicalSortExpr::new_default(col_expr("key", 1)));
        columns.push(Arc::new(Int64Array::from(vec![1, 2])));

        let mut sorter = PartitionSorter::try_new(&ordering, &schema)?;
        let mut order_columns = Vec::from([columns]);
        let first = RowRef::new(0, 0);
        let second = RowRef::new(0, 1);
        let mut rows = [second, first];
        sorter.sort_partition(&mut rows, &order_columns, false)?;
        assert_eq!(rows, [first, second]);

        *order_columns[0].last_mut().unwrap() = Arc::new(Int64Array::from(vec![2, 1]));
        sorter.sort_partition(&mut rows, &order_columns, false)?;
        assert_eq!(rows, [second, first]);
    }
    Ok(())
}

#[test]
fn prepared_column_handles_are_accounted_in_sorter_scratch() -> Result<()> {
    use datafusion::arrow::buffer::{NullBuffer, ScalarBuffer};

    let schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Date32, true),
        Field::new("k", DataType::Int64, false),
    ]));
    let order_exprs = vec![
        PhysicalSortExpr {
            expr: col_expr("d", 0),
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        },
        PhysicalSortExpr {
            expr: col_expr("k", 1),
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        },
    ];
    let mut sorter = datafusion_hash_grouped_order::PartitionSorter::try_new(
        &order_exprs,
        schema.as_ref(),
    )?;
    assert_eq!(sorter.scratch_allocated_bytes(), 0);

    let num_batches = 512;
    let mut order_columns = Vec::with_capacity(num_batches);
    let mut rows = Vec::with_capacity(num_batches * 2);
    for b in 0..num_batches {
        let d: ArrayRef = Arc::new(Date32Array::from(vec![Some(b as i32), None]));
        let k: ArrayRef =
            Arc::new(Int64Array::from(vec![b as i64 * 2, b as i64 * 2 + 1]));
        order_columns.push(vec![d, k]);
        rows.push(datafusion_hash_grouped_order::RowRef {
            batch_idx: b as u32,
            row_idx: 0,
        });
        rows.push(datafusion_hash_grouped_order::RowRef {
            batch_idx: b as u32,
            row_idx: 1,
        });
    }

    sorter.sort_partition(&mut rows, &order_columns, true)?;
    let expected_handle_floor = num_batches
        * (size_of::<ScalarBuffer<i32>>()
            + size_of::<ScalarBuffer<i64>>()
            + 2 * size_of::<Option<NullBuffer>>());
    assert!(
        sorter.scratch_allocated_bytes() >= expected_handle_floor,
        "scratch_allocated_bytes ({}) must include per-batch value and null handle storage (>= {expected_handle_floor})",
        sorter.scratch_allocated_bytes()
    );
    Ok(())
}

#[tokio::test]
async fn large_partition_fixed_pack_modes_match_sort_exec() -> Result<()> {
    let cases: &[&[SortKey]] = &[
        // SingleColumn non-null
        &[("i64_nn", true, false)],
        // SingleColumn nullable <64b
        &[("d32_opt", false, true)],
        // SingleColumn nullable 64b
        &[("i64_opt", true, false)],
        // PackedU64
        &[("i16_opt", true, true), ("i32_nn", false, false)],
        // PackedU128 non-null (C19 layout: Date32, Int64, Int32)
        &[
            ("d32_nn", false, false),
            ("i64_nn", false, false),
            ("i32_nn", false, false),
        ],
        // PackedU128 nullable
        &[("i64_opt", false, false), ("i32_nn", true, true)],
        // PerWordU192 (3-col nullable Date32, Int64, Int32)
        &[
            ("d32_opt", false, false),
            ("i64_nn", true, false),
            ("i32_nn", false, false),
        ],
        // PackedU192
        &[
            ("d32_opt", false, false),
            ("i64_opt", true, true),
            ("i32_opt", false, true),
        ],
        // PackedU320: 4 nullable 64-bit columns
        &[
            ("i64_opt", false, false),
            ("i64_opt2", true, true),
            ("i64_opt3", false, true),
            ("i64_opt4", true, false),
        ],
        // FullNullable: 8 distinct nullable 64-bit columns (520 encoded bits).
        &[
            ("i64_opt", false, false),
            ("i64_opt2", true, true),
            ("i64_opt3", false, true),
            ("i64_opt4", true, false),
            ("i64_opt5", false, true),
            ("i64_opt6", true, false),
            ("i64_opt7", false, false),
            ("i64_opt8", true, true),
        ],
    ];

    // Each 80-row partition enters the large-partition sort path.
    let cooperative = CooperativeBudget {
        rows_per_quantum: 17,
        poll_time_slice: None,
        yield_every_quantum: true,
    };
    let (schema, batches) = packing_mode_fixture(false)?;
    assert_packing_modes_match_sort(&schema, &batches, cases, cooperative).await
}

#[tokio::test]
async fn large_partition_from_many_tiny_batches_fits_a_tight_pool() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let n: usize = 1024;
    let input = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0; n])),
            Arc::new(Int64Array::from_iter_values((0..n as i64).rev())),
        ],
    )?;
    let batches = std::iter::once(input.slice(0, 2))
        .chain((2..n).map(|i| input.slice(i, 1)))
        .collect::<Vec<_>>();
    // Enough for retained input, batch/column handles, per-batch order column
    // vectors, and bounded row-key runs. Keeping a value and validity handle
    // for every source batch would still exhaust this pool.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(400 * 1024));
    let runtime =
        RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .with_disk_manager_builder(DiskManagerBuilder::default().with_mode(
                datafusion::execution::disk_manager::DiskManagerMode::Disabled,
            ))
            .build_arc()?;
    let exec = HashGroupedOrderExec::try_new(
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema))),
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("k", 1))],
        HashGroupedOrderConfig {
            cooperative: CooperativeBudget {
                rows_per_quantum: 1023,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let ctx = Arc::new(TaskContext::default().with_runtime(runtime));
    let batches = collect(exec.execute(0, ctx)?).await?;
    let out = concat_batches(&schema, &batches)?;
    let keys = out.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    assert!(keys.values().iter().copied().eq(0..n as i64));
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn wide_nullable_keys_match_sort_exec_with_and_without_radix_spill() -> Result<()> {
    use datafusion::arrow::row::{RowConverter, SortField};
    let mut fields = vec![Field::new("p", DataType::Int64, false)];
    fields.extend((0..5).map(|c| Field::new(format!("k{c}"), DataType::Int64, true)));
    fields.push(Field::new("arrival", DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let batches = (0..16)
        .map(|b| {
            let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
                (0..512).map(|r| r % 256),
            ))];
            arrays.extend((0..5).map(|c| {
                Arc::new(Int64Array::from_iter((0..512).map(|r| {
                    (b % 2 == 1 || (r + c) % 11 != 0)
                        .then_some(((b * 512 + r) / 3 * (c + 3) % 37) - 18)
                }))) as ArrayRef
            }));
            arrays.push(Arc::new(Int64Array::from_iter_values(
                (0..512).map(|r| b * 512 + r),
            )));
            RecordBatch::try_new(Arc::clone(&schema), arrays)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let keys = (0..5)
        .map(|c| {
            PhysicalSortExpr::new(
                col_expr(&format!("k{c}"), c + 1),
                SortOptions {
                    descending: c % 2 == 0,
                    nulls_first: c % 2 == 1,
                },
            )
        })
        .collect::<Vec<_>>();
    let mut all_order = vec![PhysicalSortExpr::new_default(col_expr("p", 0))];
    all_order.extend(keys.clone());
    // Explicit arrival order in the reference verifies stable ties too.
    all_order.push(PhysicalSortExpr::new_default(col_expr("arrival", 6)));
    let ordering = LexOrdering::new(all_order.clone()).unwrap();
    let expected = collect_sorted(&schema, batches.clone(), ordering.clone()).await?;
    let converter = RowConverter::new(
        all_order
            .iter()
            .map(|o| SortField::new_with_options(DataType::Int64, o.options))
            .collect(),
    )?;
    for (limit, spill) in [(16 * 1024 * 1024, false), (256 * 1024, true)] {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
        let context = task_context_with_pool_and_config(
            Arc::clone(&pool),
            SessionConfig::new().with_sort_spill_reservation_bytes(16 * 1024),
        )?;
        let source = Arc::new(TestMemoryExec::new(
            vec![batches.clone()],
            Arc::clone(&schema),
        ));
        let exec = HashGroupedOrderExec::try_new(
            source,
            vec![col_expr("p", 0)],
            keys.clone(),
            HashGroupedOrderConfig {
                emit_order: GroupEmitOrder::Unordered,
                spill: SpillConfig {
                    radix_buckets: 16,
                    spill_buffer_rows: 128,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let grouped = collect_grouped(&exec, 0, context).await?;
        assert_eq!(
            exec.metrics().unwrap().spill_count().unwrap_or(0) > 0,
            spill
        );
        assert_eq!(pool.reserved(), 0);
        let mut output = Vec::new();
        for gb in grouped {
            let encoded = converter.convert_columns(gb.batch.columns())?;
            for range in &gb.partition_ranges {
                assert!(range.is_complete);
                for i in range.start + 1..range.end {
                    assert!(encoded.row(i - 1) <= encoded.row(i));
                }
            }
            output.push(gb.batch);
        }
        assert_eq!(
            collect_sorted(&schema, output, ordering.clone()).await?,
            expected
        );
    }
    Ok(())
}

fn custom_run_end_type() -> DataType {
    let metadata = std::collections::HashMap::from([("source".into(), "custom".into())]);
    DataType::RunEndEncoded(
        Arc::new(
            Field::new("custom_ends", DataType::Int32, false)
                .with_metadata(metadata.clone()),
        ),
        Arc::new(
            Field::new("custom_values", DataType::Utf8, false).with_metadata(metadata),
        ),
    )
}

#[tokio::test]
async fn partition_key_order_preserves_custom_run_end_key() -> Result<()> {
    assert_custom_run_end_partition_key_order(false).await
}

#[tokio::test]
async fn partition_key_order_preserves_struct_with_custom_run_end_key() -> Result<()> {
    assert_custom_run_end_partition_key_order(true).await
}

async fn assert_custom_run_end_partition_key_order(nested: bool) -> Result<()> {
    use datafusion::arrow::array::{RunArray, StructArray, make_array};
    use datafusion::arrow::datatypes::Int32Type;

    let ree_type = custom_run_end_type();
    let make_batch = |ends: Vec<i32>, values: Vec<&str>, seq: Vec<i32>| -> Result<_> {
        let runs = RunArray::<Int32Type>::try_new(
            &Int32Array::from(ends),
            &StringArray::from(values),
        )?;
        let ree = make_array(
            runs.to_data()
                .into_builder()
                .data_type(ree_type.clone())
                .build()?,
        );
        let key: ArrayRef = if nested {
            Arc::new(StructArray::try_new(
                vec![Arc::new(Field::new("encoded", ree_type.clone(), false))].into(),
                vec![ree],
                None,
            )?)
        } else {
            ree
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", key.data_type().clone(), false),
            Field::new("seq", DataType::Int32, false),
        ]));
        Ok(RecordBatch::try_new(
            schema,
            vec![key, Arc::new(Int32Array::from(seq))],
        )?)
    };

    let batch = make_batch(vec![2, 3, 4], vec!["b", "a", "b"], vec![4, 2, 3, 1])?;
    let schema = batch.schema();
    let exec = HashGroupedOrderExec::try_new(
        Arc::new(TestMemoryExec::new(vec![vec![batch]], Arc::clone(&schema))),
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            ..Default::default()
        },
    )?;
    let output = collect(exec.execute(0, Arc::new(TaskContext::default()))?).await?;
    let expected = make_batch(vec![1, 4], vec!["a", "b"], vec![3, 1, 2, 4])?;
    assert_eq!(output, vec![expected]);
    assert_eq!(output[0].schema(), schema);
    Ok(())
}

#[tokio::test]
async fn gather_preserves_declared_run_end_fields_in_nested_columns() -> Result<()> {
    use datafusion::arrow::array::{ListArray, RunArray, StructArray, make_array};
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::Int32Type;

    let ree_type = custom_run_end_type();
    let child = Arc::new(Field::new("encoded", ree_type.clone(), false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("seq", DataType::Int32, false),
        Field::new("ree", ree_type.clone(), false),
        Field::new(
            "record",
            DataType::Struct(vec![Arc::clone(&child)].into()),
            false,
        ),
        Field::new("list", DataType::List(Arc::clone(&child)), false),
    ]));
    let mut batches = Vec::with_capacity(2);
    for parity in 0..2 {
        let seq: Vec<i32> = (0..4).map(|row| row * 2 + parity).collect();
        let values =
            StringArray::from_iter_values(seq.iter().map(|row| format!("v{row}")));
        let runs =
            RunArray::<Int32Type>::try_new(&Int32Array::from(vec![1, 2, 3, 4]), &values)?;
        let ree = make_array(
            runs.to_data()
                .into_builder()
                .data_type(ree_type.clone())
                .build()?,
        );
        let record = StructArray::try_new(
            vec![Arc::clone(&child)].into(),
            vec![Arc::clone(&ree)],
            None,
        )?;
        let list = ListArray::try_new(
            Arc::clone(&child),
            OffsetBuffer::new(vec![0, 1, 2, 3, 4].into()),
            Arc::clone(&ree),
            None,
        )?;
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![0; 4])),
                Arc::new(Int32Array::from(seq)),
                ree,
                Arc::new(record),
                Arc::new(list),
            ],
        )?);
    }
    let exec = HashGroupedOrderExec::try_new(
        Arc::new(TestMemoryExec::new(vec![batches], Arc::clone(&schema))),
        vec![col_expr("p", 0)],
        vec![PhysicalSortExpr::new_default(col_expr("seq", 1))],
        HashGroupedOrderConfig {
            target_batch_size: Some(3),
            ..Default::default()
        },
    )?;
    let output = collect_grouped(&exec, 0, Arc::new(TaskContext::default())).await?;
    let mut position = 0;
    for grouped in output {
        let batch = grouped.batch;
        assert_eq!(batch.schema(), schema);
        for (column, field) in batch.columns().iter().zip(schema.fields()) {
            assert_eq!(column.data_type(), field.data_type());
            column.to_data().validate_full()?;
        }
        let record = batch
            .column(3)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let list = batch
            .column(4)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let item = list.value(row);
            for (array, index) in [
                (batch.column(2).as_ref(), row),
                (record.column(0).as_ref(), row),
                (item.as_ref(), 0),
            ] {
                let runs = array
                    .as_any()
                    .downcast_ref::<RunArray<Int32Type>>()
                    .unwrap();
                let values = runs
                    .values()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                assert_eq!(
                    values.value(runs.get_physical_index(index)),
                    format!("v{position}")
                );
            }
            position += 1;
        }
    }
    assert_eq!(position, 8);
    Ok(())
}
