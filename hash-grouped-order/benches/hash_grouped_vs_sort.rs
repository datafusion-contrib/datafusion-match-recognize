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

//! Standalone release benchmark harness comparing [`HashGroupedOrderExec`]
//! against DataFusion's [`SortExec`] across dense, 1%-sparse pruned,
//! already-ordered/`Linear`, mixed `Utf8View`/`Decimal128`, and
//! `Partitioning::Range` workloads.
//!
//! Run on a quiet host in release mode:
//!
//! ```bash
//! cargo bench -p datafusion-hash-grouped-order --bench hash_grouped_vs_sort -- \
//!   --partitions 200000 --rows-per-partition 50 --workers 8 --warmups 2 --iters 5
//! ```
//!
//! Isolate one scenario and arm for Linux `perf stat -e instructions:u,cycles:u`:
//!
//! ```bash
//! perf stat -e instructions:u,cycles:u -- \
//!   target/release/deps/hash_grouped_vs_sort-* \
//!   --scenario sparse_1pct_pruned --arm hash_unordered --warmups 1 --iters 3
//! ```

#[path = "../tests/common/mod.rs"]
mod common;

use common::TestMemoryExec;
use std::sync::Arc;
use std::time::Instant;

use datafusion::arrow::array::{
    AsArray, BooleanArray, Decimal128Array, Int64Array, StringViewArray,
    TimestampMicrosecondArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema, TimeUnit};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, ScalarValue, exec_err};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Partitioning, PhysicalExpr, RangePartitioning};
use datafusion::physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{ExecutionPlan, SplitPoint};
use datafusion::prelude::SessionConfig;
use datafusion_hash_grouped_order::{
    BooleanColumnsMaskFilter, GroupEmitOrder, HashGroupedOrderConfig,
    HashGroupedOrderExec, InputOrderHint, PartitionMaskExtractor,
};
use futures::StreamExt;

#[derive(Debug, Clone)]
struct CliArgs {
    num_groups: usize,
    rows_per_group: usize,
    workers: usize,
    batch_size: usize,
    warmups: usize,
    iters: usize,
    scenario: Option<String>,
    arm: Option<String>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            num_groups: 200_000,
            rows_per_group: 50,
            workers: 8,
            batch_size: 8192,
            warmups: 2,
            iters: 5,
            scenario: None,
            arm: None,
        }
    }
}

impl CliArgs {
    fn use_smoke_scale(&mut self) {
        self.num_groups = 200;
        self.rows_per_group = 50;
        self.workers = 2;
        self.warmups = 1;
        self.iters = 1;
    }
}

fn next_value(raw: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    match raw.next() {
        Some(value) if !value.starts_with("--") && value != "-h" => Ok(value),
        _ => exec_err!("missing value for {flag}"),
    }
}

fn parse_usize(raw: &mut impl Iterator<Item = String>, flag: &str) -> Result<usize> {
    let value = next_value(raw, flag)?;
    match value.parse() {
        Ok(number) => Ok(number),
        Err(_) => exec_err!("invalid value for {flag}: {value:?} (expected usize)"),
    }
}

fn parse_args() -> Result<CliArgs> {
    let mut args = CliArgs::default();
    let mut raw = std::env::args().skip(1);
    let mut benchmark_requested = false;
    while let Some(flag) = raw.next() {
        match flag.as_str() {
            "--smoke" => args.use_smoke_scale(),
            "--partitions" | "--groups" => {
                args.num_groups = parse_usize(&mut raw, &flag)?
            }
            "--rows-per-partition" | "--rows-per-group" => {
                args.rows_per_group = parse_usize(&mut raw, &flag)?;
            }
            "--workers" => args.workers = parse_usize(&mut raw, &flag)?,
            "--batch-size" => {
                args.batch_size = parse_usize(&mut raw, &flag)?;
                if args.batch_size == 0 {
                    return exec_err!("--batch-size must be greater than zero");
                }
            }
            "--warmups" => args.warmups = parse_usize(&mut raw, &flag)?,
            "--iters" => {
                args.iters = parse_usize(&mut raw, &flag)?;
                if args.iters == 0 {
                    return exec_err!("--iters must be greater than zero");
                }
            }
            "--scenario" => args.scenario = Some(next_value(&mut raw, &flag)?),
            "--arm" => args.arm = Some(next_value(&mut raw, &flag)?),
            // Passed automatically by `cargo bench`.
            "--bench" => {}
            "--help" | "-h" => {
                eprintln!(
                    "Usage: hash_grouped_vs_sort [--smoke] [--partitions N] [--rows-per-partition K] \
                     [--workers W] [--batch-size B] [--warmups N] [--iters N] \
                     [--scenario dense_unsorted_i64|sparse_1pct_pruned|already_ordered_seq|utf8_decimal_wide|range_partitioned_no_repartition] \
                     [--arm sort_exec|hash_unordered|hash_key_order|hash_linear]"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Ignoring unrecognized argument: {other}");
                continue;
            }
        }
        benchmark_requested = true;
    }
    // Cargo test runs this target with no benchmark options (possibly only
    // libtest flags). Cargo bench supplies --bench even with a debug profile.
    if !benchmark_requested {
        args.use_smoke_scale();
    }
    if args.num_groups.checked_mul(args.rows_per_group).is_none() {
        return exec_err!("--partitions times --rows-per-partition exceeds usize::MAX");
    }
    Ok(args)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArmKind {
    SortExec,
    HashUnordered,
    HashKeyOrder,
    HashLinear,
}

impl ArmKind {
    fn name(self) -> &'static str {
        match self {
            Self::SortExec => "sort_exec",
            Self::HashUnordered => "hash_unordered",
            Self::HashKeyOrder => "hash_key_order",
            Self::HashLinear => "hash_linear",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scenario {
    Dense,
    Sparse,
    Ordered,
    Wide,
    Range,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense_unsorted_i64",
            Self::Sparse => "sparse_1pct_pruned",
            Self::Ordered => "already_ordered_seq",
            Self::Wide => "utf8_decimal_wide",
            Self::Range => "range_partitioned_no_repartition",
        }
    }
}

struct ScenarioDataset {
    source: Arc<dyn ExecutionPlan>,
    needs_hash_repartition: bool,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: Vec<PhysicalSortExpr>,
    filter: Option<Arc<dyn PartitionMaskExtractor>>,
}

fn col_expr(name: &str, idx: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, idx))
}

/// Check the actual (key, sequence) stream across batches before advertising
/// sequence ordering and allowing the linear hint on this physical partition.
fn check_ordered_case(partitions: &[Vec<RecordBatch>], args: &CliArgs) -> Result<()> {
    let groups_per_worker = args.num_groups.div_ceil(partitions.len());
    for (worker, batches) in partitions.iter().enumerate() {
        let keys = worker * groups_per_worker
            ..((worker + 1) * groups_per_worker).min(args.num_groups);
        let expected = (0..args.rows_per_group)
            .flat_map(|step| keys.clone().map(move |key| (key as i64, step as i64)));
        let actual = batches.iter().flat_map(|batch| {
            let keys = batch.column(0).as_primitive::<Int64Type>();
            let steps = batch.column(1).as_primitive::<Int64Type>();
            keys.values()
                .iter()
                .copied()
                .zip(steps.values().iter().copied())
        });
        if !actual.eq(expected) {
            return exec_err!(
                "ordered test_case has unexpected (p, seq) rows on worker {worker}"
            );
        }
    }
    Ok(())
}

fn build_i64_dataset(scenario: Scenario, args: &CliArgs) -> Result<ScenarioDataset> {
    let ordered_seq = scenario == Scenario::Ordered;
    // Each ordered worker owns all rows for its keys. An unordered exchange
    // between this source and an arm would invalidate its sequence ordering.
    let range_partitioned = matches!(scenario, Scenario::Range | Scenario::Ordered);
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("seq", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
        Field::new("sym_a", DataType::Boolean, false),
        Field::new("sym_c", DataType::Boolean, false),
    ]));

    let workers = args.workers.max(1);
    let total_rows = args.num_groups * args.rows_per_group;
    let groups_per_worker = args.num_groups.div_ceil(workers);
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); workers];

    let rows_per_worker = total_rows.div_ceil(workers);
    for (w, part_batches) in partitions.iter_mut().enumerate() {
        let (mut offset, end, first_group, group_count) = if range_partitioned {
            // Each worker generates all rows for its disjoint key range.
            let first = w * groups_per_worker;
            let count = args.num_groups.saturating_sub(first).min(groups_per_worker);
            (0, count * args.rows_per_group, first, count)
        } else {
            // Split the global round-robin sequence at worker boundaries.
            (
                w * rows_per_worker,
                ((w + 1) * rows_per_worker).min(total_rows),
                0,
                args.num_groups,
            )
        };
        while offset < end {
            let len = (end - offset).min(args.batch_size);
            let mut ps = Vec::with_capacity(len);
            let mut seqs = Vec::with_capacity(len);
            let mut vals = Vec::with_capacity(len);
            let mut sym_a = Vec::with_capacity(len);
            let mut sym_c = Vec::with_capacity(len);
            for k in offset..offset + len {
                let step = k / group_count;
                let g = first_group + (k % group_count);
                let seq = if ordered_seq {
                    step as i64
                } else {
                    ((step.wrapping_mul(37) ^ (g & 15)) % args.rows_per_group) as i64
                };
                ps.push(g as i64);
                seqs.push(seq);
                vals.push((g as i64).wrapping_mul(3) + seq);
                sym_a.push(step.is_multiple_of(5));
                sym_c.push(g.is_multiple_of(100) && step == args.rows_per_group - 1);
            }
            part_batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ps)),
                    Arc::new(Int64Array::from(seqs)),
                    Arc::new(Int64Array::from(vals)),
                    Arc::new(BooleanArray::from(sym_a)),
                    Arc::new(BooleanArray::from(sym_c)),
                ],
            )?);
            offset += len;
        }
    }

    let partitioning = if range_partitioned && workers > 1 {
        let splits: Vec<SplitPoint> = (1..workers)
            .map(|w| {
                SplitPoint::new(vec![ScalarValue::Int64(Some(
                    (w * groups_per_worker) as i64,
                ))])
            })
            .collect();
        let ordering =
            LexOrdering::new(vec![PhysicalSortExpr::new_default(col_expr("p", 0))])
                .unwrap();
        Partitioning::Range(RangePartitioning::try_new(ordering, splits)?)
    } else {
        Partitioning::UnknownPartitioning(workers)
    };

    let order_by = vec![PhysicalSortExpr::new_default(col_expr("seq", 1))];
    let ordering = if ordered_seq {
        check_ordered_case(&partitions, args)?;
        LexOrdering::new(order_by.clone())
    } else {
        None
    };
    let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::with_partitioning(
        partitions,
        schema,
        partitioning,
        ordering,
    ));
    let filter: Option<Arc<dyn PartitionMaskExtractor>> = if scenario == Scenario::Sparse
    {
        Some(Arc::new(BooleanColumnsMaskFilter::try_new([3, 4])?))
    } else {
        None
    };

    Ok(ScenarioDataset {
        source,
        needs_hash_repartition: !range_partitioned && workers > 1,
        partition_by: vec![col_expr("p", 0)],
        order_by,
        filter,
    })
}

fn build_utf8_decimal_dataset(args: &CliArgs) -> Result<ScenarioDataset> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("acct", DataType::Utf8View, false),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("amount", DataType::Decimal128(18, 2), false),
        Field::new("memo", DataType::Utf8View, false),
    ]));

    let workers = args.workers.max(1);
    let num_groups = args.num_groups;
    let total_rows = num_groups * args.rows_per_group;
    let rows_per_worker = total_rows.div_ceil(workers);
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); workers];

    for (w, part_batches) in partitions.iter_mut().enumerate() {
        let start = w * rows_per_worker;
        let end = ((w + 1) * rows_per_worker).min(total_rows);
        let mut offset = start;
        while offset < end {
            let len = (end - offset).min(args.batch_size);
            let mut accts = Vec::with_capacity(len);
            let mut ts = Vec::with_capacity(len);
            let mut amts = Vec::with_capacity(len);
            let mut memos = Vec::with_capacity(len);
            for k in offset..offset + len {
                let step = k / num_groups;
                let g = k % num_groups;
                accts.push(format!("ACCT-{g:06}"));
                let seq =
                    ((step.wrapping_mul(29) ^ (g & 7)) % args.rows_per_group) as i64;
                ts.push(1_700_000_000_000_000_i64 + seq * 1_000_000);
                amts.push(
                    ((g as i128) * 100 + seq as i128)
                        * (if step.is_multiple_of(3) { -1 } else { 1 }),
                );
                memos.push(format!("settlement-leg-{step:03}"));
            }
            part_batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(accts)),
                    Arc::new(TimestampMicrosecondArray::from(ts)),
                    Arc::new(
                        Decimal128Array::from(amts).with_precision_and_scale(18, 2)?,
                    ),
                    Arc::new(StringViewArray::from(memos)),
                ],
            )?);
            offset += len;
        }
    }

    let source: Arc<dyn ExecutionPlan> = Arc::new(TestMemoryExec::with_partitioning(
        partitions,
        schema,
        Partitioning::UnknownPartitioning(workers),
        None,
    ));
    Ok(ScenarioDataset {
        source,
        needs_hash_repartition: workers > 1,
        partition_by: vec![col_expr("acct", 0)],
        order_by: vec![PhysicalSortExpr::new_default(col_expr("ts", 1))],
        filter: None,
    })
}

fn build_plan_for_arm(
    dataset: &ScenarioDataset,
    arm: ArmKind,
    workers: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let input: Arc<dyn ExecutionPlan> = if dataset.needs_hash_repartition {
        Arc::new(RepartitionExec::try_new(
            Arc::clone(&dataset.source),
            Partitioning::Hash(dataset.partition_by.clone(), workers),
        )?)
    } else {
        Arc::clone(&dataset.source)
    };

    match arm {
        ArmKind::SortExec => {
            let mut sort_exprs =
                Vec::with_capacity(dataset.partition_by.len() + dataset.order_by.len());
            for expr in &dataset.partition_by {
                sort_exprs.push(PhysicalSortExpr::new_default(Arc::clone(expr)));
            }
            sort_exprs.extend(dataset.order_by.iter().cloned());
            let ordering = LexOrdering::new(sort_exprs).unwrap();
            let sort = SortExec::new(ordering, input).with_preserve_partitioning(true);
            Ok(Arc::new(sort))
        }
        ArmKind::HashUnordered | ArmKind::HashKeyOrder | ArmKind::HashLinear => {
            let emit_order = match arm {
                ArmKind::HashKeyOrder => GroupEmitOrder::PartitionKeyOrder,
                ArmKind::HashUnordered | ArmKind::HashLinear => GroupEmitOrder::Unordered,
                ArmKind::SortExec => unreachable!(),
            };
            let input_order_hint = if arm == ArmKind::HashLinear {
                if !input
                    .properties()
                    .equivalence_properties()
                    .ordering_satisfy(dataset.order_by.clone())?
                {
                    return exec_err!(
                        "linear benchmark arm requires input ordered by its sequence"
                    );
                }
                InputOrderHint::Linear
            } else {
                InputOrderHint::Unsorted
            };
            let mut exec = HashGroupedOrderExec::try_new(
                input,
                dataset.partition_by.clone(),
                dataset.order_by.clone(),
                HashGroupedOrderConfig {
                    emit_order,
                    input_order_hint,
                    ..Default::default()
                },
            )?;
            if let Some(filter) = &dataset.filter {
                exec = exec.with_partition_filter(Arc::clone(filter))?;
            }
            Ok(Arc::new(exec))
        }
    }
}

async fn execute_all_partitions(
    plan: Arc<dyn ExecutionPlan>,
    ctx: Arc<TaskContext>,
) -> Result<usize> {
    let num_parts = plan.properties().output_partitioning().partition_count();
    let mut handles = Vec::with_capacity(num_parts);
    for p in 0..num_parts {
        let plan = Arc::clone(&plan);
        let ctx = Arc::clone(&ctx);
        handles.push(tokio::spawn(async move {
            let mut stream = plan.execute(p, ctx)?;
            let mut rows = 0_usize;
            while let Some(batch) = stream.next().await {
                rows += batch?.num_rows();
            }
            Result::<usize>::Ok(rows)
        }));
    }
    let mut total = 0_usize;
    for h in handles {
        total += h.await.expect("worker task panicked")?;
    }
    Ok(total)
}

fn sum_metric(plan: &dyn ExecutionPlan, name: &str) -> usize {
    plan.metrics()
        .and_then(|metrics| metrics.sum_by_name(name))
        .map_or(0, |value| value.as_usize())
}

fn selected_arms(args: &CliArgs) -> Result<Vec<(Scenario, Vec<ArmKind>)>> {
    let scenarios = [
        Scenario::Dense,
        Scenario::Sparse,
        Scenario::Ordered,
        Scenario::Wide,
        Scenario::Range,
    ];
    if let Some(wanted) = &args.scenario
        && !scenarios.iter().any(|scenario| scenario.name() == wanted)
    {
        return exec_err!("unknown benchmark scenario {wanted}");
    }
    let mut selected = Vec::new();
    for scenario in scenarios {
        if args
            .scenario
            .as_deref()
            .is_some_and(|wanted| wanted != scenario.name())
        {
            continue;
        }
        let arms: Vec<_> = [
            ArmKind::SortExec,
            ArmKind::HashUnordered,
            ArmKind::HashLinear,
            ArmKind::HashKeyOrder,
        ]
        .into_iter()
        .filter(|&arm| arm != ArmKind::HashLinear || scenario == Scenario::Ordered)
        .filter(|arm| {
            args.arm
                .as_deref()
                .is_none_or(|wanted| wanted == arm.name())
        })
        .collect();
        if !arms.is_empty() {
            selected.push((scenario, arms));
        }
    }
    if selected.is_empty() {
        return exec_err!(
            "no benchmark arms match --arm {} for scenario {}",
            args.arm.as_deref().unwrap_or("(all)"),
            args.scenario.as_deref().unwrap_or("(all)")
        );
    }
    Ok(selected)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.workers.max(1))
        .enable_all()
        .build()
        .expect("build tokio runtime");

    runtime.block_on(async_main(args))
}

async fn async_main(args: CliArgs) -> Result<()> {
    let selected = selected_arms(&args)?;
    let session_cfg = SessionConfig::new()
        .with_batch_size(args.batch_size)
        .with_target_partitions(args.workers.max(1));
    let ctx = Arc::new(TaskContext::default().with_session_config(session_cfg));

    println!(
        "# HashGroupedOrderExec vs SortExec ({} groups x {} rows, {} workers, {} warmups + {} iters)\n",
        args.num_groups,
        args.rows_per_group,
        args.workers.max(1),
        args.warmups,
        args.iters
    );
    println!(
        "| Scenario | Arm | Median ms | vs SortExec | Output rows | Groups | Pruned groups | Sort-skipped |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |");

    for (scenario, arms) in selected {
        let dataset = if scenario == Scenario::Wide {
            build_utf8_decimal_dataset(&args)?
        } else {
            build_i64_dataset(scenario, &args)?
        };
        let mut baseline_ms: Option<f64> = None;

        for arm in arms {
            // Warmups
            for _ in 0..args.warmups {
                let plan = build_plan_for_arm(&dataset, arm, args.workers.max(1))?;
                let _ = execute_all_partitions(plan, Arc::clone(&ctx)).await?;
            }

            // Measured iterations
            let mut times_ms = Vec::with_capacity(args.iters);
            let mut last_rows = 0_usize;
            let mut last_groups = 0_usize;
            let mut last_pruned = 0_usize;
            let mut last_skipped = 0_usize;

            for _ in 0..args.iters {
                let plan = build_plan_for_arm(&dataset, arm, args.workers.max(1))?;
                let start = Instant::now();
                last_rows =
                    execute_all_partitions(Arc::clone(&plan), Arc::clone(&ctx)).await?;
                times_ms.push(start.elapsed().as_secs_f64() * 1000.0);
                last_groups = sum_metric(plan.as_ref(), "hash_groups_total");
                last_pruned = sum_metric(plan.as_ref(), "hash_groups_pruned_pre_sort");
                last_skipped =
                    sum_metric(plan.as_ref(), "hash_groups_sort_skipped_already_ordered");
            }

            if scenario == Scenario::Ordered && arm != ArmKind::SortExec {
                let expected_groups = if args.rows_per_group == 0 {
                    0
                } else {
                    args.num_groups
                };
                if last_rows != args.num_groups * args.rows_per_group
                    || last_groups != expected_groups
                    || last_skipped != expected_groups
                {
                    return exec_err!(
                        "ordered test_case emitted {last_rows} rows, {last_groups} groups, and {last_skipped} sorted groups"
                    );
                }
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let mid = times_ms.len() / 2;
            let median_ms = if times_ms.len().is_multiple_of(2) {
                (times_ms[mid - 1] + times_ms[mid]) / 2.0
            } else {
                times_ms[mid]
            };
            if arm == ArmKind::SortExec {
                baseline_ms = Some(median_ms);
            }
            let speedup = match baseline_ms {
                Some(base) if median_ms > 0.0 => format!("{:.2}x", base / median_ms),
                _ => "-".to_string(),
            };

            println!(
                "| {} | {} | {:.2} | {} | {} | {} | {} | {} |",
                scenario.name(),
                arm.name(),
                median_ms,
                speedup,
                last_rows,
                last_groups,
                last_pruned,
                last_skipped
            );
        }
    }

    Ok(())
}
