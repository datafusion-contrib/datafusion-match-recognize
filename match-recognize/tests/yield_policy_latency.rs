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

//! Wall-clock poll tails and cancellation at the public SQL execution boundary.
#![cfg(feature = "sql")]

use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use datafusion::arrow::array::{Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion::prelude::{SessionConfig, col};
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};
use futures::future::poll_fn;

// DataSourceExec splits even a MemTable batch before returning it. Preserve
// its properties while delivering one batch to exercise matcher-side chunking.
#[derive(Debug)]
struct MonolithicInput {
    batch: RecordBatch,
    properties: Arc<PlanProperties>,
}

impl DisplayAs for MonolithicInput {
    fn fmt_as(
        &self,
        _: DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        write!(f, "MonolithicInput")
    }
}

impl ExecutionPlan for MonolithicInput {
    fn name(&self) -> &str {
        "MonolithicInput"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        assert!(children.is_empty());
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _: Arc<datafusion::execution::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        assert_eq!(partition, 0);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.batch.schema(),
            futures::stream::iter([Ok(self.batch.clone())]),
        )))
    }
}

struct Shape {
    name: &'static str,
    rows: usize,
    pattern: &'static str,
    definitions: &'static str,
    all_rows: bool,
    next_row: bool,
    general: bool,
    monolithic: bool,
}

async fn stream(
    shape: &Shape,
    batch_size: usize,
) -> Result<(SendableRecordBatchStream, Arc<dyn MemoryPool>)> {
    stream_with_limit(shape, batch_size, shape.monolithic, None).await
}

async fn stream_with_limit(
    shape: &Shape,
    batch_size: usize,
    monolithic: bool,
    limit: Option<usize>,
) -> Result<(SendableRecordBatchStream, Arc<dyn MemoryPool>)> {
    let mut matching = MatchRecognizeConfig::default();
    // A short slice plus substantial fast-path inputs ensures even release
    // builds suspend before completion, without relying on debug-only costs.
    matching.limits.yield_slice_micros = 10;
    matching.diagnostics.disable_parallel_no_partition = true;
    matching.diagnostics.disable_compact_paths = shape.general;
    matching.diagnostics.disable_pattern_optimizer = shape.general;
    let mut config = SessionConfig::new()
        .with_batch_size(batch_size)
        .with_target_partitions(1);
    config.options_mut().extensions.insert(matching);
    let mut builder = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config);
    if let Some(limit) = limit {
        builder = builder.with_runtime_env(
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::new(GreedyMemoryPool::new(limit)))
                .build_arc()?,
        );
    }
    let ctx = new_match_recognize_context(builder)?;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    // MemTable advertises ordering, so no SortExec can hide the oversized source.
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..shape.rows as i64))],
    )?;
    let table = MemTable::try_new(schema, vec![vec![batch.clone()]])?
        .with_sort_order(vec![vec![col("id").sort(true, false)]]);
    ctx.register_table("events", Arc::new(table))?;
    let projection = if shape.all_rows { "id, mn" } else { "n" };
    let measures = if shape.all_rows {
        "MATCH_NUMBER() AS mn"
    } else {
        "COUNT(*) AS n"
    };
    let mode = if shape.all_rows {
        "ALL ROWS PER MATCH"
    } else {
        "ONE ROW PER MATCH"
    };
    let skip = if shape.next_row {
        "AFTER MATCH SKIP TO NEXT ROW"
    } else {
        ""
    };
    let sql = format!(
        "SELECT {projection} FROM events MATCH_RECOGNIZE (
        ORDER BY id MEASURES {measures} {mode} {skip}
        PATTERN ({}) DEFINE {})",
        shape.pattern, shape.definitions
    );
    let mut plan = ctx.sql(&sql).await?.create_physical_plan().await?;
    if monolithic {
        let mut replaced = 0;
        plan = plan
            .transform_up(|node| {
                if node.name() != "DataSourceExec" {
                    return Ok(Transformed::no(node));
                }
                assert_eq!(node.schema(), batch.schema());
                let source = MonolithicInput {
                    batch: batch.clone(),
                    properties: Arc::clone(node.properties()),
                };
                replaced += 1;
                Ok(Transformed::yes(Arc::new(source)))
            })?
            .data;
        assert_eq!(replaced, 1, "exactly one monolithic source");
    }
    let display = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(!display.contains("SortExec"), "{display}");
    assert_eq!(display.contains("MonolithicInput"), monolithic, "{display}");
    let pool = Arc::clone(&ctx.runtime_env().memory_pool);
    Ok((
        datafusion::physical_plan::execute_stream(plan, ctx.task_ctx())?,
        pool,
    ))
}

fn expected(shape: &Shape) -> Vec<Vec<i64>> {
    if shape.next_row {
        (0..shape.rows)
            .flat_map(|start| {
                (start..shape.rows).map(move |id| vec![id as i64, start as i64 + 1])
            })
            .collect()
    } else if shape.all_rows {
        (0..shape.rows).map(|id| vec![id as i64, 1]).collect()
    } else if shape.general {
        vec![vec![7]; shape.rows / 7]
    } else {
        vec![vec![shape.rows as i64]]
    }
}

async fn verify(shape: &Shape, batch_size: usize) -> Result<()> {
    let (mut input, pool) = stream(shape, batch_size).await?;
    let mut polls = Vec::new();
    let mut suspensions = 0;
    let mut actual = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let item = poll_fn(|cx| {
                let start = Instant::now();
                let result = input.as_mut().poll_next(cx);
                polls.push(start.elapsed().as_micros());
                suspensions += usize::from(result.is_pending());
                result
            })
            .await;
            let Some(batch) = item else { break };
            let batch = batch?;
            for row in 0..batch.num_rows() {
                actual.push(
                    batch
                        .columns()
                        .iter()
                        .map(|column| {
                            assert!(!column.is_null(row));
                            column
                                .as_any()
                                .downcast_ref::<Int64Array>()
                                .unwrap()
                                .value(row)
                        })
                        .collect::<Vec<_>>(),
                );
            }
        }
        Ok::<_, datafusion::common::DataFusionError>(())
    })
    .await
    .expect("adversarial query must finish")?;
    drop(input);
    assert_eq!(pool.reserved(), 0, "completed query releases reservations");
    assert_eq!(actual, expected(shape), "{}", shape.name);
    assert!(suspensions > 0, "{} must cooperatively suspend", shape.name);
    polls.sort_unstable();
    let percentile =
        |p: usize| polls[((polls.len() * p).div_ceil(100) - 1).min(polls.len() - 1)];
    println!(
        "{} batch_size={batch_size}: polls={} p50={} p95={} p99={} max={} us",
        shape.name,
        polls.len(),
        percentile(50),
        percentile(95),
        percentile(99),
        polls.last().unwrap()
    );
    assert!(
        percentile(99) < 50_000,
        "{}: p99 poll exceeded 50 ms",
        shape.name
    );

    // Cancel only after execution has started and cooperatively suspended. This
    // also catches a regression that runs the entire query in its first poll.
    let (mut input, pool) = stream(shape, batch_size).await?;
    let start = Instant::now();
    poll_fn(|cx| match input.as_mut().poll_next(cx) {
        Poll::Pending => Poll::Ready(()),
        Poll::Ready(Some(Ok(_))) => {
            cx.waker().wake_by_ref();
            Poll::Pending
        }
        other => panic!(
            "{} finished before a cancellation safe point: {other:?}",
            shape.name
        ),
    })
    .await;
    let first_suspend = start.elapsed();
    let drop_start = Instant::now();
    drop(input);
    let drop_time = drop_start.elapsed();
    assert_eq!(pool.reserved(), 0, "cancelled query releases reservations");
    println!(
        "{} batch_size={batch_size}: cancellation first_suspend={} drop={} us",
        shape.name,
        first_suspend.as_micros(),
        drop_time.as_micros()
    );
    assert!(first_suspend < Duration::from_millis(50));
    assert!(drop_time < Duration::from_millis(50));
    Ok(())
}

#[tokio::test]
async fn adversarial_poll_latency_and_cancellation() -> Result<()> {
    for shape in [
        Shape {
            name: "large_run",
            rows: 262_144,
            pattern: "A+",
            definitions: "A AS TRUE",
            all_rows: false,
            next_row: false,
            general: false,
            monolithic: false,
        },
        Shape {
            name: "ambiguous_pikevm",
            rows: 4096,
            pattern: "(A|B){1,6} C",
            definitions: "A AS id % 7 < 6, B AS id % 7 < 6, C AS id % 7 = 6",
            all_rows: false,
            next_row: false,
            general: true,
            monolithic: false,
        },
        Shape {
            name: "huge_all_rows",
            rows: 32_768,
            pattern: "A+",
            definitions: "A AS TRUE",
            all_rows: true,
            next_row: false,
            general: false,
            monolithic: false,
        },
        Shape {
            name: "next_row_burst",
            rows: 1024,
            pattern: "A+",
            definitions: "A AS TRUE",
            all_rows: true,
            next_row: true,
            general: false,
            monolithic: false,
        },
        Shape {
            name: "monolithic_input",
            rows: 262_144,
            pattern: "A+",
            definitions: "A AS id >= 0",
            all_rows: true,
            next_row: false,
            general: false,
            monolithic: true,
        },
    ] {
        if shape.monolithic {
            verify(&shape, 2048).await?;
        }
        verify(&shape, 8192).await?;
    }
    Ok(())
}

#[tokio::test]
async fn monolithic_backing_fits_bounded_pool_and_releases_on_all_exits() -> Result<()> {
    use futures::StreamExt;
    let shape = Shape {
        name: "bounded_monolithic",
        rows: 131_072,
        pattern: "^ A+ $",
        definitions: "A AS id >= 0",
        all_rows: false,
        next_row: false,
        general: false,
        monolithic: true,
    };
    let (mut input, pool) =
        stream_with_limit(&shape, 2048, shape.monolithic, Some(8 * 1024 * 1024)).await?;
    let mut actual = Vec::new();
    while let Some(batch) = input.next().await {
        let batch = batch?;
        let counts = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        actual.extend(counts.values().iter().copied());
    }
    assert_eq!(actual, vec![shape.rows as i64]);
    assert_eq!(
        pool.reserved(),
        0,
        "completion releases memory before stream drop"
    );
    drop(input);
    assert_eq!(pool.reserved(), 0);

    let (mut input, pool) =
        stream_with_limit(&shape, 2048, shape.monolithic, Some(8 * 1024 * 1024)).await?;
    poll_fn(|cx| {
        let result = input.as_mut().poll_next(cx);
        assert!(
            result.is_pending(),
            "end-anchored input must suspend before output"
        );
        if pool.reserved() >= shape.rows * size_of::<i64>() {
            Poll::Ready(())
        } else {
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await;
    drop(input);
    assert_eq!(pool.reserved(), 0, "cancellation releases shared backing");

    let (mut input, pool) =
        stream_with_limit(&shape, 2048, shape.monolithic, Some(512 * 1024)).await?;
    let error = input.next().await.expect("memory denial").unwrap_err();
    assert!(error.to_string().contains("Resources exhausted"), "{error}");
    assert_eq!(
        pool.reserved(),
        0,
        "error releases reservations before stream drop"
    );
    drop(input);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
