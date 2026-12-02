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

#![allow(dead_code)]
pub(crate) use std::future::poll_fn;
pub(crate) use std::sync::Arc;
pub(crate) use std::task::Poll;

pub(crate) use datafusion::arrow::array::{
    ArrayRef, Decimal128Array, Int32Array, Int64Array, StringArray, UInt32Array,
};
pub(crate) use datafusion::arrow::compute::take;
pub(crate) use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
pub(crate) use datafusion::arrow::record_batch::RecordBatch;
pub(crate) use datafusion::catalog::streaming::StreamingTable;
pub(crate) use datafusion::common::{DataFusionError, Result};
pub(crate) use datafusion::datasource::MemTable;
pub(crate) use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
pub(crate) use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
pub(crate) use datafusion::execution::{SessionStateBuilder, TaskContext};
pub(crate) use datafusion::physical_plan::stream::RecordBatchReceiverStream;
pub(crate) use datafusion::physical_plan::streaming::PartitionStream;
pub(crate) use datafusion::physical_plan::{
    ExecutionPlan, SendableRecordBatchStream, displayable, execute_stream,
};
pub(crate) use datafusion::prelude::{SessionConfig, SessionContext, col};
pub(crate) use datafusion_match_recognize::{
    MatchRecognizeConfig, new_match_recognize_context,
};
pub(crate) use datafusion_sqllogictest::convert_batches;
pub(crate) use tokio::sync::Notify;
pub(crate) use tokio::time::timeout;

#[path = "confidence.rs"]
pub(crate) mod confidence;

pub(crate) use confidence::{QUERY_TIMEOUT, TestResult, run_query_lines_sorted};

// Price descent/recovery and bounded multi-phase activity use the same shapes as
// the real-world pattern and execution-strategy test_cases, with full output here.

pub(crate) const RETAINED_RUN: &str = "
SELECT account, first_ord, last_ord, n, volume, categories
FROM events MATCH_RECOGNIZE (
    PARTITION BY account ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord, LAST(A.ord) AS last_ord,
        COUNT(*) AS n, SUM(A.qty) AS volume,
        COUNT(DISTINCT A.bucket) AS categories
    ONE ROW PER MATCH PATTERN (A+) DEFINE A AS price >= 0
)";

#[derive(Clone)]
pub(crate) struct Event {
    pub(crate) account: i32,
    pub(crate) ord: i64,
    pub(crate) phase: &'static str,
    pub(crate) price: Option<i128>,
    pub(crate) qty: Option<i64>,
    pub(crate) bucket: Option<i32>,
}

pub(crate) fn batch(events: &[Event]) -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("account", DataType::Int32, false),
        Field::new("ord", DataType::Int64, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("price", DataType::Decimal128(12, 2), true),
        Field::new("qty", DataType::Int64, true),
        Field::new("bucket", DataType::Int32, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_iter_values(
            events.iter().map(|e| e.account),
        )),
        Arc::new(Int64Array::from_iter_values(events.iter().map(|e| e.ord))),
        Arc::new(StringArray::from_iter_values(
            events.iter().map(|e| e.phase),
        )),
        Arc::new(
            Decimal128Array::from_iter(events.iter().map(|e| e.price))
                .with_precision_and_scale(12, 2)?,
        ),
        Arc::new(Int64Array::from_iter(events.iter().map(|e| e.qty))),
        Arc::new(Int32Array::from_iter(events.iter().map(|e| e.bucket))),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

pub(crate) fn context(
    runtime: Arc<RuntimeEnv>,
    batch_size: usize,
    partitions: usize,
) -> TestResult<SessionContext> {
    let mut config = SessionConfig::new()
        .with_batch_size(batch_size)
        .with_target_partitions(partitions)
        .with_coalesce_batches(false);
    // Keep the tiny test_cases' sort workspace below the deliberate pool limits;
    // pressure is injected only after the matcher has admitted real input.
    config.options_mut().execution.sort_spill_reservation_bytes = 64 * 1024;
    config
        .options_mut()
        .extensions
        .insert(MatchRecognizeConfig::default());
    Ok(new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(config)
            .with_runtime_env(runtime),
    )?)
}

pub(crate) fn runtime(
    limit: usize,
) -> TestResult<(Arc<RuntimeEnv>, Arc<dyn MemoryPool>)> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let runtime = Arc::new(
        RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build()?,
    );
    Ok((runtime, pool))
}

pub(crate) fn register_batches(
    context: &SessionContext,
    input: &RecordBatch,
    batch_rows: usize,
    partitions: usize,
) -> TestResult<()> {
    let mut batches = vec![Vec::new(); partitions];
    for (index, offset) in (0..input.num_rows()).step_by(batch_rows).enumerate() {
        batches[index % partitions]
            .push(input.slice(offset, batch_rows.min(input.num_rows() - offset)));
    }
    context.register_table(
        "events",
        Arc::new(MemTable::try_new(input.schema(), batches)?),
    )?;
    Ok(())
}

#[derive(Debug)]
pub(crate) struct GatedPartition {
    pub(crate) schema: SchemaRef,
    pub(crate) first: RecordBatch,
    pub(crate) tail: RecordBatch,
    pub(crate) release: Arc<Notify>,
}

impl PartitionStream for GatedPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut builder = RecordBatchReceiverStream::builder(Arc::clone(&self.schema), 1);
        let sender = builder.tx();
        let first = self.first.clone();
        let tail = self.tail.clone();
        let release = Arc::clone(&self.release);
        builder.spawn(async move {
            if sender.send(Ok(first)).await.is_err() {
                return Ok(());
            }
            release.notified().await;
            let _ = sender.send(Ok(tail)).await;
            Ok(())
        });
        builder.build()
    }
}

pub(crate) fn retained_events(rows: usize) -> TestResult<RecordBatch> {
    batch(
        &(1..=rows)
            .map(|ord| Event {
                account: 1,
                ord: ord as i64,
                phase: "down",
                price: Some(10000),
                qty: Some(1),
                bucket: Some((ord % 7) as i32),
            })
            .collect::<Vec<_>>(),
    )
}

pub(crate) fn register_gated(
    context: &SessionContext,
    input: &RecordBatch,
    first_rows: usize,
) -> TestResult<Arc<Notify>> {
    // Separate allocations ensure the small head does not retain the tail's
    // backing buffers before the pool-pressure test admits the larger batch.
    let copy_rows = |start, end| -> Result<RecordBatch> {
        let indices = UInt32Array::from_iter_values(start..end);
        let columns = input
            .columns()
            .iter()
            .map(|column| take(column.as_ref(), &indices, None))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(RecordBatch::try_new(input.schema(), columns)?)
    };
    let release = Arc::new(Notify::new());
    let source = GatedPartition {
        schema: input.schema(),
        first: copy_rows(0, first_rows as u32)?,
        tail: copy_rows(first_rows as u32, input.num_rows() as u32)?,
        release: Arc::clone(&release),
    };
    let table = StreamingTable::try_new(input.schema(), vec![Arc::new(source)])?
        .with_sort_order(vec![
            col("account").sort(true, false),
            col("ord").sort(true, false),
        ]);
    context.register_table("events", Arc::new(table))?;
    Ok(release)
}

pub(crate) fn find_matcher(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.name() == "MatchRecognizePatternExec" {
        return Some(Arc::clone(plan));
    }
    plan.children().into_iter().find_map(find_matcher)
}

pub(crate) fn contains_blocking_sort(plan: &Arc<dyn ExecutionPlan>) -> bool {
    matches!(plan.name(), "SortExec" | "HashGroupedOrderExec")
        || plan.children().into_iter().any(contains_blocking_sort)
}

pub(crate) struct RunningQuery {
    pub(crate) stream: SendableRecordBatchStream,
    pub(crate) matcher: Arc<dyn ExecutionPlan>,
    pub(crate) output: Vec<RecordBatch>,
}

impl RunningQuery {
    pub(crate) async fn new(context: &SessionContext) -> TestResult<Self> {
        let dataframe = timeout(QUERY_TIMEOUT, context.sql(RETAINED_RUN)).await??;
        let plan = timeout(QUERY_TIMEOUT, dataframe.create_physical_plan()).await??;
        let matcher = find_matcher(&plan).expect("matcher physical operator");
        assert!(
            !contains_blocking_sort(matcher.children()[0]),
            "gated matcher input must stream without sorting:\n{}",
            displayable(plan.as_ref()).indent(true)
        );
        Ok(Self {
            stream: execute_stream(plan, context.task_ctx())?,
            matcher,
            output: Vec::new(),
        })
    }

    pub(crate) async fn pause_after_input(&mut self, rows: usize) -> TestResult<()> {
        timeout(
            QUERY_TIMEOUT,
            poll_fn(|cx| {
                match self.stream.as_mut().poll_next(cx) {
                    Poll::Ready(Some(Ok(batch))) => {
                        self.output.push(batch);
                        cx.waker().wake_by_ref();
                    }
                    Poll::Ready(Some(Err(error))) => return Poll::Ready(Err(error)),
                    Poll::Ready(None) => {
                        return Poll::Ready(Err(DataFusionError::Execution(
                            "query ended before gated tail was released".into(),
                        )));
                    }
                    Poll::Pending => {
                        let admitted = self
                            .matcher
                            .metrics()
                            .unwrap()
                            .sum_by_name("input_rows")
                            .unwrap()
                            .as_usize();
                        if admitted == rows {
                            return Poll::Ready(Ok(()));
                        }
                        assert!(admitted < rows, "gated source admitted its tail early");
                    }
                }
                Poll::Pending
            }),
        )
        .await?
        .map_err(|error| error.context("admitting the gated query's first batch"))?;
        Ok(())
    }

    pub(crate) async fn finish(mut self) -> Result<Vec<String>> {
        let schema = self.stream.schema();
        while let Some(batch) = poll_fn(|cx| self.stream.as_mut().poll_next(cx)).await {
            self.output.push(batch?);
        }
        let mut rows = convert_batches(schema.as_ref(), self.output, false)
            .map_err(|error| DataFusionError::External(Box::new(error)))?
            .into_iter()
            .map(|row| row.join(" "))
            .collect::<Vec<_>>();
        rows.sort();
        Ok(rows)
    }
}

pub(crate) fn retained_expected(rows: usize) -> Vec<String> {
    vec![format!("1 1 {rows} {rows} {rows} 7")]
}

pub(crate) async fn recover(
    context: &SessionContext,
    input: &RecordBatch,
    pool: &Arc<dyn MemoryPool>,
) -> TestResult<()> {
    context.deregister_table("events")?;
    register_batches(context, input, 64, 1)?;
    assert_eq!(
        run_query_lines_sorted(context, RETAINED_RUN, "pool recovery")
            .await
            .map_err(|error| format!("pool recovery query failed: {error}"))?,
        retained_expected(input.num_rows())
    );
    assert_eq!(pool.reserved(), 0, "recovery query retains a reservation");
    Ok(())
}
