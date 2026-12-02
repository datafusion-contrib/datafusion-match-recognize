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

//! Common profile resolution and query execution for DataFusion, Substrait
//! round trips, Trino, and native DuckDB.

mod engine_spec;

pub use engine_spec::{CoreEngine, EngineFlags, EngineSpec, engine_profile_help};

mod datafusion_engine;
mod duckdb_engine;
mod substrait_engine;
mod trino_engine;

pub use datafusion_engine::DataFusionEngine;
pub use duckdb_engine::DuckDbEngine;
pub use substrait_engine::SubstraitEngine;
pub use trino_engine::TrinoEngine;

use crate::cli::results::{CellKind, QueryResult};
use crate::cli::shared::EngineSetupContext;
use match_recognize_test_utils::engines::{
    format_arrow_day_time_value, format_trino_json_value, normalize_number,
};
use match_recognize_test_utils::tpc_data::{TpcDataset, register_tpc_tables};
use match_recognize_test_utils::trino_support::{
    TrinoEndpoint, TrinoResponse, create_trino_headers, execute_trino_statement,
    http_client, quote_trino_identifier, setup_trino_dataset_tables,
    walk_trino_statement_pages,
};

use anyhow::{Context, Result};
use datafusion::arrow::array::{Array, StringArray};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::format::{ExplainAnalyzeCategories, MetricType};
use datafusion::execution::TaskContext;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::*;
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};
use futures::StreamExt;
use serde_json::Value as JsonValue;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::Instant as TokioInstant;

type MaterializedRows = (Vec<Vec<String>>, Vec<Vec<CellKind>>);

fn setup_datafusion_context_for_cli(
    setup: &EngineSetupContext,
    mr_config: MatchRecognizeConfig,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new().with_target_partitions(setup.partitions);
    if let Some(batch_size) = setup.batch_size {
        config = config.with_batch_size(batch_size);
    }
    config.options_mut().extensions.insert(mr_config);
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&setup.memory_pool))
        .build_arc()?;
    let builder = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config)
        .with_runtime_env(runtime);
    Ok(new_match_recognize_context(builder)?)
}

async fn rebind_datafusion_parquet_table(
    ctx: Option<&SessionContext>,
    engine_name: &str,
    table: &str,
    path: &std::path::Path,
    file_sort_order: Option<&[datafusion::logical_expr::SortExpr]>,
) -> Result<()> {
    let ctx = ctx.expect("Engine not initialized");
    let _ = ctx.deregister_table(table)?;
    let mut options = ParquetReadOptions::default();
    if let Some(order) = file_sort_order {
        options = options.file_sort_order(vec![order.to_vec()]);
    }
    let path_str = path
        .to_str()
        .with_context(|| format!("non-UTF-8 Parquet path for {engine_name}"))?;
    ctx.register_parquet(table, path_str, options).await?;
    Ok(())
}

// -------------------------------------------------------------------------
// Output modes
// -------------------------------------------------------------------------

/// Selects the data returned by query execution.
#[derive(Debug, Clone)]
pub enum OutputFormat {
    /// Count rows only, which avoids collecting result data during benchmarks.
    Benchmark,
    /// Collect every result row for differential fuzzing.
    FullData,
    /// Return the `EXPLAIN` plan.
    Explain {
        analyze: bool,
        options: ExplainRenderOptions,
    },
}

/// Native DataFusion physical-plan rendering selected by `matchtool explain`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ExplainPlanFormat {
    /// Existing text report with logical and physical plans.
    #[default]
    Text,
    /// DataFusion's physical PostgreSQL-style JSON plan.
    Pgjson,
}

/// Physical plan formatting and native metric filters.
#[derive(Debug, Clone, Default)]
pub struct ExplainRenderOptions {
    pub format: ExplainPlanFormat,
    pub analyze_level: Option<MetricType>,
    pub analyze_categories: Option<ExplainAnalyzeCategories>,
}

impl ExplainRenderOptions {
    pub(super) fn uses_native_options(&self) -> bool {
        self.format != ExplainPlanFormat::Text
            || self.analyze_level.is_some()
            || self.analyze_categories.is_some()
    }
}

async fn drain_benchmark_stream(
    mut stream: SendableRecordBatchStream,
    start: Instant,
    query_name: Option<&str>,
) -> Result<QueryResult> {
    let mut row_count = 0usize;
    while let Some(batch) = stream.next().await {
        row_count = row_count
            .checked_add(batch?.num_rows())
            .context("benchmark output row count overflow")?;
    }
    Ok(QueryResult::new(start.elapsed())
        .with_query_name(query_name)
        .with_row_count(row_count))
}

async fn execute_full_data(
    df: DataFrame,
    start: Instant,
    query_name: Option<&str>,
) -> Result<QueryResult> {
    let columns = df
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().to_string())
        .collect::<Vec<_>>();
    let column_kinds = df
        .schema()
        .fields()
        .iter()
        .map(|field| datafusion_cell_kind(field.data_type()))
        .collect::<Vec<_>>();
    let column_types = df
        .schema()
        .fields()
        .iter()
        .map(|field| format!("{};nullable={}", field.data_type(), field.is_nullable()))
        .collect::<Vec<_>>();
    let batches = df.collect().await?;
    let elapsed = start.elapsed();

    let (rows, cell_kinds) = collect_record_batches_to_rows(&batches).await?;
    Ok(QueryResult::new(elapsed)
        .with_query_name(query_name)
        .with_row_count(rows.len())
        .with_columns(columns)
        .with_column_types(column_types)
        .with_column_kinds(column_kinds)
        .with_cell_kinds(cell_kinds)
        .with_rows(rows))
}

async fn execute_physical_explain(
    plan: impl Future<Output = Result<DataFrame>>,
    start: Instant,
    query_name: Option<&str>,
    analyze: bool,
    options: &ExplainRenderOptions,
    timeout: Option<Duration>,
    logical_heading: &str,
) -> Result<QueryResult> {
    let deadline = if analyze {
        timeout.and_then(|duration| TokioInstant::from_std(start).checked_add(duration))
    } else {
        None
    };
    let prepare = async {
        let df = plan.await?;
        let physical_plan = df.create_physical_plan().await?;
        Ok::<_, anyhow::Error>((df, physical_plan))
    };
    let (df, physical_plan) = if let Some(deadline) = deadline {
        match tokio::time::timeout_at(deadline, prepare).await {
            Ok(result) => {
                let prepared = result?;
                if deadline <= TokioInstant::now() {
                    return Ok(
                        QueryResult::new(Duration::MAX).with_query_name(query_name)
                    );
                }
                prepared
            }
            Err(_) => {
                return Ok(QueryResult::new(Duration::MAX).with_query_name(query_name));
            }
        }
    } else {
        prepare.await?
    };
    let elapsed = if analyze {
        drain_analyze_plan(
            Arc::clone(&physical_plan),
            Arc::new(df.task_ctx()),
            start,
            deadline,
        )
        .await?
    } else {
        start.elapsed()
    };

    if elapsed == Duration::MAX && options.format == ExplainPlanFormat::Pgjson {
        return Ok(QueryResult::new(elapsed).with_query_name(query_name));
    }

    let mut display = if analyze {
        DisplayableExecutionPlan::with_metrics(physical_plan.as_ref())
    } else {
        DisplayableExecutionPlan::new(physical_plan.as_ref())
    };
    if let Some(level) = options.analyze_level {
        display = display.set_metric_types(level.included_types());
    }
    if let Some(categories) = &options.analyze_categories {
        display = display.set_metric_categories(match categories {
            ExplainAnalyzeCategories::All => None,
            ExplainAnalyzeCategories::Only(categories) => Some(categories.clone()),
        });
    }
    let output = match options.format {
        ExplainPlanFormat::Pgjson => display.pgjson(false).to_string(),
        ExplainPlanFormat::Text => {
            let mut output = format!(
                "{logical_heading}:\n{}\n\nPhysical Plan",
                df.logical_plan().display_indent()
            );
            if analyze {
                output.push_str(" with Metrics");
                if elapsed == Duration::MAX {
                    output.push_str(" (Timed Out)");
                }
            }
            output.push_str(":\n");
            output.push_str(&display.indent(true).to_string());
            output
        }
    };

    Ok(QueryResult::new(elapsed)
        .with_query_name(query_name)
        .with_explain_output(output))
}

async fn drain_analyze_plan(
    physical_plan: Arc<dyn ExecutionPlan>,
    task_ctx: Arc<TaskContext>,
    start: Instant,
    deadline: Option<TokioInstant>,
) -> Result<Duration> {
    let drain = async {
        let mut stream =
            datafusion::physical_plan::execute_stream(physical_plan, task_ctx)?;
        while let Some(batch) = stream.next().await {
            drop(batch?);
        }
        Ok::<(), datafusion::error::DataFusionError>(())
    };
    let result = match deadline {
        Some(deadline) if deadline <= TokioInstant::now() => return Ok(Duration::MAX),
        Some(deadline) => tokio::time::timeout_at(deadline, drain).await,
        None => Ok(drain.await),
    };
    match result {
        Ok(Ok(())) => {
            // A synchronous stream poll can finish after the timeout deadline.
            if deadline.is_some_and(|deadline| TokioInstant::now() >= deadline) {
                return Ok(Duration::MAX);
            }
            Ok(start.elapsed())
        }
        Ok(Err(error)) => Err(error.into()),
        Err(_) => Ok(Duration::MAX),
    }
}

async fn with_execution_timeout(
    format: &OutputFormat,
    timeout: Option<Duration>,
    execute: impl Future<Output = Result<QueryResult>>,
) -> Result<QueryResult> {
    // Analyze applies one deadline to planning and draining so a drain timeout
    // still leaves the physical plan available for rendering partial metrics.
    if let Some(duration) = timeout
        && !matches!(format, OutputFormat::Explain { analyze: true, .. })
        && let Some(deadline) = TokioInstant::now().checked_add(duration)
    {
        match tokio::time::timeout_at(deadline, execute).await {
            // A ready result can win before the timer driver reports expiry.
            Ok(Ok(_))
                if matches!(format, OutputFormat::FullData)
                    && TokioInstant::now() >= deadline =>
            {
                Ok(QueryResult::new(Duration::MAX))
            }
            Ok(result) => result,
            Err(_) => Ok(QueryResult::new(Duration::MAX)),
        }
    } else {
        execute.await
    }
}

fn datafusion_cell_kind(data_type: &DataType) -> CellKind {
    match data_type {
        DataType::Dictionary(_, value_type) => datafusion_cell_kind(value_type),
        DataType::Null => CellKind::Null,
        DataType::Boolean => CellKind::Bool,
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => CellKind::Number,
        DataType::Decimal32(_, scale)
        | DataType::Decimal64(_, scale)
        | DataType::Decimal128(_, scale)
        | DataType::Decimal256(_, scale) => CellKind::Decimal { scale: *scale },
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            CellKind::ApproxNumber
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => CellKind::Text,
        _ => CellKind::Other,
    }
}

fn trino_type_to_cell_kind(trino_type: &str) -> CellKind {
    let ty = trino_type.to_ascii_lowercase();
    if ty == "unknown" {
        CellKind::Null
    } else if ty == "boolean" {
        CellKind::Bool
    } else if matches!(ty.as_str(), "tinyint" | "smallint" | "integer" | "bigint") {
        CellKind::Number
    } else if let Some(scale) = trino_decimal_scale(&ty) {
        CellKind::Decimal { scale }
    } else if ty == "decimal" {
        CellKind::Number
    } else if matches!(ty.as_str(), "real" | "double") {
        CellKind::ApproxNumber
    } else if ty.starts_with("varchar") || ty.starts_with("char") {
        CellKind::Text
    } else {
        CellKind::Other
    }
}

fn trino_decimal_scale(trino_type: &str) -> Option<i8> {
    let parameters = trino_type.strip_prefix("decimal(")?.strip_suffix(')')?;
    let (_, scale) = parameters.split_once(',')?;
    scale.trim().parse().ok()
}

fn json_value_kind(value: &JsonValue, column_kind: Option<CellKind>) -> CellKind {
    match value {
        JsonValue::Null => CellKind::Null,
        JsonValue::Bool(_) => CellKind::Bool,
        JsonValue::Number(_) => column_kind.unwrap_or(CellKind::Number),
        JsonValue::String(_) => column_kind.unwrap_or(CellKind::Text),
        _ => column_kind.unwrap_or(CellKind::Other),
    }
}

/// Append rendered Trino rows and their comparison kinds.
fn append_json_rows(
    (rows, cell_kinds): &mut MaterializedRows,
    json_rows: impl IntoIterator<Item = Vec<JsonValue>>,
    column_kinds: &[CellKind],
    column_types: &[String],
) {
    for row in json_rows {
        let (values, kinds) = row
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let kind = json_value_kind(&value, column_kinds.get(index).copied());
                let trino_type = column_types.get(index).map(String::as_str);
                // Keep JSON numeric lexemes exact; converting through f64 would
                // round wide integers and decimal values before comparison.
                (
                    normalize_cell(format_trino_json_value(&value, trino_type), kind),
                    kind,
                )
            })
            .unzip();
        rows.push(values);
        cell_kinds.push(kinds);
    }
}

fn normalize_cell(value: String, kind: CellKind) -> String {
    match kind {
        CellKind::Number | CellKind::Decimal { .. } | CellKind::ApproxNumber => {
            normalize_number(&value)
        }
        _ => value,
    }
}

async fn collect_record_batches_to_rows(
    batches: &[RecordBatch],
) -> Result<MaterializedRows> {
    let mut materialized = (Vec::new(), Vec::new());
    for batch in batches {
        append_record_batch_rows(batch, &mut materialized)?;
        // Let the timeout poll its timer after every batch, including the last.
        tokio::task::yield_now().await;
    }
    Ok(materialized)
}

fn append_record_batch_rows(
    batch: &RecordBatch,
    (rows, row_kinds): &mut MaterializedRows,
) -> Result<()> {
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};

    let options = FormatOptions::default();
    // Some Arrow types encode NULL values outside the physical null buffer.
    let mut columns: Vec<_> = batch
        .columns()
        .iter()
        .map(|column| (column.as_ref(), column.logical_nulls(), None))
        .collect();

    for row_idx in 0..batch.num_rows() {
        let mut row = Vec::new();
        let mut kinds = Vec::new();
        for (column, nulls, formatter) in &mut columns {
            let is_null = nulls.as_ref().is_some_and(|nulls| nulls.is_null(row_idx));
            let (value, kind) = if is_null {
                ("NULL".to_string(), CellKind::Null)
            } else if let Some(interval) = format_arrow_day_time_value(*column, row_idx) {
                (interval, CellKind::Other)
            } else {
                // NULL-only columns never need formatter initialization.
                let formatter = match formatter {
                    Some(formatter) => formatter,
                    slot @ None => {
                        slot.insert(ArrayFormatter::try_new(*column, &options)?)
                    }
                };
                let value = formatter.value(row_idx);
                let kind = datafusion_cell_kind(column.data_type());
                (normalize_cell(value.to_string(), kind), kind)
            };
            row.push(value);
            kinds.push(kind);
        }
        rows.push(row);
        row_kinds.push(kinds);
    }
    Ok(())
}

// -------------------------------------------------------------------------
// Enum that calls the selected engine
// -------------------------------------------------------------------------

pub enum Engine {
    DataFusion(DataFusionEngine),
    DuckDb(DuckDbEngine),
    Substrait(SubstraitEngine),
    Trino(TrinoEngine),
}

impl Engine {
    pub async fn setup(&mut self, setup: &EngineSetupContext) -> Result<()> {
        match self {
            Engine::DataFusion(e) => e.setup(setup).await,
            Engine::Substrait(e) => e.setup(setup).await,
            Engine::DuckDb(e) => {
                e.setup(setup.dataset, setup.scale_factor, setup.partitions)
                    .await
            }
            Engine::Trino(e) => e.setup(setup.dataset, setup.scale_factor).await,
        }
    }

    /// Execute a query in the selected output mode. A timeout sets the result's
    /// elapsed duration to `Duration::MAX`; analyze can retain partial metrics.
    pub async fn execute_query(
        &self,
        sql: &str,
        format: OutputFormat,
        query_name: Option<&str>,
        timeout: Option<Duration>,
    ) -> Result<QueryResult> {
        match self {
            Engine::DataFusion(e) => {
                e.execute_query(sql, format, query_name, timeout).await
            }
            Engine::DuckDb(e) => e.execute_query(sql, format, query_name, timeout).await,
            Engine::Substrait(e) => {
                e.execute_query(sql, format, query_name, timeout).await
            }
            Engine::Trino(e) => e.execute_query(sql, format, query_name, timeout).await,
        }
    }

    pub async fn rebind_parquet_table(
        &mut self,
        table: &str,
        path: &std::path::Path,
        file_sort_order: Option<&[datafusion::logical_expr::SortExpr]>,
    ) -> Result<()> {
        let (ctx, engine_name) = match self {
            Engine::DataFusion(e) => (e.ctx.as_ref(), e.engine_name()),
            Engine::Substrait(e) => (e.ctx.as_ref(), e.engine_name()),
            Engine::DuckDb(e) => return e.rebind_parquet_table(table, path).await,
            Engine::Trino(_) => anyhow::bail!(
                "Trino does not support Parquet-backed table rebinding (--presorted)"
            ),
        };
        rebind_datafusion_parquet_table(ctx, engine_name, table, path, file_sort_order)
            .await
    }

    pub fn engine_name(&self) -> &str {
        match self {
            Engine::DataFusion(e) => e.engine_name(),
            Engine::DuckDb(e) => e.engine_name(),
            Engine::Substrait(e) => e.engine_name(),
            Engine::Trino(e) => e.engine_name(),
        }
    }

    /// Runtime version of an external engine, when supplied by its adapter.
    pub fn version(&self) -> Option<&str> {
        match self {
            Self::DuckDb(engine) => engine.version(),
            _ => None,
        }
    }

    pub(super) fn requires_trino_retirement(&self) -> bool {
        matches!(self, Self::Trino(engine) if engine.requires_retirement())
    }

    /// Release external processes and schemas on a best-effort basis.
    pub async fn cleanup(&mut self) {
        match self {
            Self::Trino(engine) => engine.cleanup().await,
            Self::DuckDb(engine) => engine.cleanup().await,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        Decimal128Array, DictionaryArray, Float64Array, Int32Array, NullArray,
    };
    use datafusion::arrow::datatypes::{Field, Int32Type, Schema, SchemaRef};
    use datafusion::error::DataFusionError;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion::physical_plan::test::exec::BlockingExec;
    use futures::stream;

    #[test]
    fn trino_unknown_type_represents_untyped_null() {
        assert_eq!(trino_type_to_cell_kind("unknown"), CellKind::Null);
        assert_eq!(trino_type_to_cell_kind("UNKNOWN"), CellKind::Null);
        assert_eq!(trino_type_to_cell_kind("bigint"), CellKind::Number);
        assert_eq!(trino_type_to_cell_kind("varchar(8)"), CellKind::Text);
    }

    #[tokio::test]
    async fn arrow_rendering_preserves_text_scale_float_categories_and_nulls()
    -> Result<()> {
        let text: Arc<dyn Array> =
            Arc::new(StringArray::from(vec![Some("001"), Some("1.2300"), None]));
        // The last key is present but points to a NULL value.
        let dictionary = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, 1, 2]),
            Arc::clone(&text),
        )?;
        let columns: Vec<(&str, Arc<dyn Array>)> = vec![
            ("text", text),
            ("dictionary", Arc::new(dictionary)),
            (
                "decimal4",
                Arc::new(
                    Decimal128Array::from(vec![Some(12300), Some(10000), None])
                        .with_precision_and_scale(10, 4)?,
                ),
            ),
            (
                "decimal2",
                Arc::new(
                    Decimal128Array::from(vec![Some(123), Some(100), None])
                        .with_precision_and_scale(15, 2)?,
                ),
            ),
            (
                "float",
                Arc::new(Float64Array::from(vec![Some(1.25), Some(1.0), None])),
            ),
        ];
        let batch = RecordBatch::try_from_iter(columns)?;
        let (rows, kinds) = collect_record_batches_to_rows(&[batch]).await?;
        assert_eq!(
            rows,
            [
                vec!["001", "001", "1.23", "1.23", "1.25"],
                vec!["1.2300", "1.2300", "1", "1", "1"],
                vec!["NULL"; 5]
            ]
        );
        let non_null_kinds = vec![
            CellKind::Text,
            CellKind::Text,
            CellKind::Decimal { scale: 4 },
            CellKind::Decimal { scale: 2 },
            CellKind::ApproxNumber,
        ];
        assert_eq!(
            kinds,
            [
                non_null_kinds.clone(),
                non_null_kinds,
                vec![CellKind::Null; 5]
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn arrow_rendering_distinguishes_untyped_null_from_empty_text() -> Result<()> {
        let columns: Vec<(&str, Arc<dyn Array>)> = vec![
            ("untyped_null", Arc::new(NullArray::new(1))),
            ("empty_text", Arc::new(StringArray::from(vec![""]))),
        ];
        let batch = RecordBatch::try_from_iter(columns)?;
        let (rows, kinds) = collect_record_batches_to_rows(&[batch]).await?;
        assert_eq!(rows, [vec!["NULL", ""]]);
        assert_eq!(kinds, [vec![CellKind::Null, CellKind::Text]]);
        Ok(())
    }

    #[tokio::test]
    async fn arrow_rendering_yields_after_each_batch() -> Result<()> {
        let values: Arc<dyn Array> = Arc::new(Int32Array::from(vec![1]));
        let batch = RecordBatch::try_from_iter([("value", values)])?;
        let batches = [batch.clone(), batch];
        let mut render = std::pin::pin!(collect_record_batches_to_rows(&batches));

        assert!(futures::poll!(render.as_mut()).is_pending());
        assert!(futures::poll!(render.as_mut()).is_pending());
        assert_eq!(render.await?.0, [vec!["1"], vec!["1"]]);
        Ok(())
    }

    #[tokio::test]
    async fn execution_deadline_covers_pending_modes_and_allows_ready_results() {
        for format in [
            OutputFormat::Benchmark,
            OutputFormat::FullData,
            OutputFormat::Explain {
                analyze: false,
                options: ExplainRenderOptions::default(),
            },
        ] {
            let result = with_execution_timeout(
                &format,
                Some(Duration::ZERO),
                std::future::pending(),
            )
            .await
            .unwrap();
            assert_eq!(result.elapsed, Duration::MAX);
            assert!(result.explain_output.is_none());
        }
        for timeout in [None, Some(Duration::from_secs(37))] {
            let result = with_execution_timeout(
                &OutputFormat::Benchmark,
                timeout,
                std::future::ready(Ok(
                    QueryResult::new(Duration::from_nanos(11)).with_row_count(3)
                )),
            )
            .await
            .unwrap();
            assert_eq!(result.elapsed, Duration::from_nanos(11));
            assert_eq!(result.row_count, Some(3));
        }
    }

    #[tokio::test]
    async fn parsed_cli_options_reach_the_real_session_and_deadline_context() {
        use clap::Parser;
        use datafusion::execution::memory_pool::MemoryConsumer;
        let cli = crate::cli::Cli::try_parse_from([
            "mt",
            "-p",
            "2",
            "--batch-size",
            "3",
            "--memory-limit",
            "1KiB",
            "-t",
            "37",
            "bench",
            "--list",
        ])
        .unwrap();
        let options = crate::cli::shared::EngineSetupContext::from_common(&cli.common);
        assert_eq!(options.query_timeout, Duration::from_secs(37));
        let ctx =
            setup_datafusion_context_for_cli(&options, MatchRecognizeConfig::default())
                .unwrap();
        let other =
            setup_datafusion_context_for_cli(&options, MatchRecognizeConfig::default())
                .unwrap();
        let first =
            MemoryConsumer::new("first profile").register(&ctx.runtime_env().memory_pool);
        let second = MemoryConsumer::new("second profile")
            .register(&other.runtime_env().memory_pool);
        first.try_grow(700).unwrap();
        assert!(matches!(
            second.try_grow(400),
            Err(datafusion::error::DataFusionError::ResourcesExhausted(_))
        ));
        drop(first);
        second.try_grow(1024).unwrap();
        let config = ctx.copied_config();
        assert_eq!(config.target_partitions(), 2);
        assert_eq!(config.batch_size(), 3);
    }

    #[tokio::test]
    async fn analyze_releases_a_batch_before_polling_for_the_next() -> Result<()> {
        #[derive(Debug)]
        struct TrackedPartition(SchemaRef);

        impl PartitionStream for TrackedPartition {
            fn schema(&self) -> &SchemaRef {
                &self.0
            }

            fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
                let values = Arc::new(StringArray::from(vec!["value"]));
                let batch_values = Arc::downgrade(&values);
                let batch = RecordBatch::try_new(Arc::clone(self.schema()), vec![values])
                    .unwrap();
                let first = stream::once(std::future::ready(Ok(batch)));
                let next = stream::once(async move {
                    assert!(batch_values.upgrade().is_none());
                    Err(DataFusionError::Execution("expected stream error".into()))
                });
                Box::pin(RecordBatchStreamAdapter::new(
                    Arc::clone(self.schema()),
                    first.chain(next),
                ))
            }
        }

        let schema =
            Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let partition = Arc::new(TrackedPartition(Arc::clone(&schema)));
        let plan =
            StreamingTableExec::try_new(schema, vec![partition], None, [], false, None)?;
        let error = drain_analyze_plan(
            Arc::new(plan),
            SessionContext::new().task_ctx(),
            Instant::now(),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<DataFusionError>(),
            Some(DataFusionError::Execution(message)) if message == "expected stream error"
        ));
        Ok(())
    }

    #[tokio::test]
    async fn analyze_planning_timeout_has_no_rendered_plan() {
        for format in [ExplainPlanFormat::Text, ExplainPlanFormat::Pgjson] {
            let options = ExplainRenderOptions {
                format,
                ..Default::default()
            };
            let result = execute_physical_explain(
                std::future::pending(),
                Instant::now(),
                Some("planning timeout"),
                true,
                &options,
                Some(Duration::ZERO),
                "Logical Plan",
            )
            .await
            .unwrap();
            assert!(result.is_timeout());
            assert_eq!(result.query_name.as_deref(), Some("planning timeout"));
            assert!(result.explain_output.is_none());
        }
    }

    #[tokio::test]
    async fn analyze_ready_plan_after_deadline_has_no_rendered_plan() -> Result<()> {
        let df = SessionContext::new().sql("SELECT 1").await?;
        for format in [ExplainPlanFormat::Text, ExplainPlanFormat::Pgjson] {
            let options = ExplainRenderOptions {
                format,
                ..Default::default()
            };
            let result = execute_physical_explain(
                std::future::ready(Ok(df.clone())),
                Instant::now(),
                Some("late plan"),
                true,
                &options,
                Some(Duration::ZERO),
                "Logical Plan",
            )
            .await?;
            assert!(result.is_timeout());
            assert_eq!(result.query_name.as_deref(), Some("late plan"));
            assert!(result.explain_output.is_none());
        }
        Ok(())
    }

    #[tokio::test]
    async fn analyze_drain_reports_timeout() {
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(BlockingExec::new(Arc::new(Schema::empty()), 1));
        let elapsed = drain_analyze_plan(
            plan,
            SessionContext::new().task_ctx(),
            Instant::now(),
            Some(TokioInstant::now() + Duration::from_millis(1)),
        )
        .await
        .unwrap();
        assert_eq!(elapsed, Duration::MAX);
    }

    #[tokio::test]
    async fn analyze_drain_rejects_completion_after_deadline() -> Result<()> {
        #[derive(Debug)]
        struct LateBatchPartition(SchemaRef);

        impl PartitionStream for LateBatchPartition {
            fn schema(&self) -> &SchemaRef {
                &self.0
            }

            fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
                let schema = Arc::clone(self.schema());
                let batch = RecordBatch::new_empty(Arc::clone(&schema));
                let stream = stream::once(async move {
                    // Block synchronously past the deadline so the batch and
                    // end-of-stream complete Ready inside the same drain poll.
                    std::thread::sleep(Duration::from_millis(20));
                    Ok(batch)
                });
                Box::pin(RecordBatchStreamAdapter::new(schema, stream))
            }
        }

        let schema = Arc::new(Schema::empty());
        let partition = Arc::new(LateBatchPartition(Arc::clone(&schema)));
        let plan =
            StreamingTableExec::try_new(schema, vec![partition], None, [], false, None)?;
        let start = TokioInstant::now();
        let deadline = start + Duration::from_millis(5);
        let elapsed = drain_analyze_plan(
            Arc::new(plan),
            SessionContext::new().task_ctx(),
            start.into_std(),
            Some(deadline),
        )
        .await?;
        assert!(TokioInstant::now() >= deadline);
        assert_eq!(elapsed, Duration::MAX);
        Ok(())
    }

    #[tokio::test]
    async fn analyze_drain_counts_time_before_execution() {
        use futures::FutureExt;

        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(BlockingExec::new(Arc::new(Schema::empty()), 1));
        let budget = Duration::from_secs(5);
        let start = TokioInstant::now() - budget;
        let elapsed = drain_analyze_plan(
            plan,
            SessionContext::new().task_ctx(),
            start.into_std(),
            Some(start + budget),
        )
        .now_or_never()
        .expect("draining must time out immediately after planning uses the budget")
        .unwrap();
        assert_eq!(elapsed, Duration::MAX);
    }
}
