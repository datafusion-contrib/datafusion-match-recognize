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

//! `sqllogictest::AsyncDB` bridge and reusable worker pool for native DuckDB.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, IntervalUnit, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion_sqllogictest::{DFColumnType, convert_batches, convert_schema_to_types};
use sqllogictest::{AsyncDB, DBOutput};

use crate::compare::normalize::format_arrow_day_time_value;
use crate::engines::duckdb::{
    DuckDbConfig, DuckDbQueryMode, DuckDbQueryOutcome, ManagedDuckDb,
    decode_arrow_ipc_stream,
};

use super::numeric::{BinaryFloatPrecision, normalize_rows_with_precision};
use super::{finish_suite_result, record_harness_timeout};

const ENGINE_NAME: &str = "duckdb";

/// Pool of idle [`ManagedDuckDb`] worker subprocesses reused across `.slt` files
/// via `reset`.
pub struct DuckDbPool {
    idle: Mutex<Vec<ManagedDuckDb>>,
    threads_per_worker: usize,
    setup_hint: Option<String>,
}

impl DuckDbPool {
    /// Create a worker pool sized for `concurrency` parallel `.slt` files.
    pub fn new(concurrency: usize) -> Self {
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        let threads_per_worker = (cpus / concurrency.max(1)).max(1);
        Self {
            idle: Mutex::new(Vec::new()),
            threads_per_worker,
            setup_hint: None,
        }
    }

    /// Attach an actionable setup hint appended when spawning a worker fails.
    pub fn with_setup_hint(mut self, hint: impl Into<String>) -> Self {
        self.setup_hint = Some(hint.into());
        self
    }

    /// Recommended DuckDB thread count per worker subprocess.
    pub fn threads_per_worker(&self) -> usize {
        self.threads_per_worker
    }

    /// Acquire a reset or freshly spawned worker configured with `cfg`.
    pub async fn acquire(&self, cfg: &DuckDbConfig) -> Result<ManagedDuckDb> {
        let existing = self.idle.lock().expect("DuckDB pool lock poisoned").pop();
        let mut worker = match existing {
            Some(mut worker) => {
                worker.reset(cfg).await?;
                worker
            }
            None => {
                let mut worker =
                    ManagedDuckDb::spawn(&cfg.python_bin).map_err(|err| {
                        match &self.setup_hint {
                            Some(hint) => {
                                DataFusionError::Execution(format!("{err}. {hint}"))
                            }
                            None => err,
                        }
                    })?;
                worker.setup(cfg).await?;
                worker
            }
        };
        if !worker.is_alive() {
            worker.kill().await;
            return Err(DataFusionError::Execution(
                "DuckDB worker terminated during initialization".to_string(),
            ));
        }
        Ok(worker)
    }

    /// Return a live worker to the idle pool.
    pub fn release(&self, worker: ManagedDuckDb) {
        if worker.is_alive() {
            self.idle
                .lock()
                .expect("DuckDB pool lock poisoned")
                .push(worker);
        }
    }

    /// Close every idle worker cleanly and report any shutdown failures.
    pub async fn close_all(&self) -> Result<()> {
        let workers: Vec<ManagedDuckDb> = {
            let mut guard = self.idle.lock().expect("DuckDB pool lock poisoned");
            std::mem::take(&mut *guard)
        };
        let mut cleanup = Ok(());
        for worker in workers {
            let result = worker
                .close()
                .await
                .map(|_| ())
                .map_err(|error| DataFusionError::External(Box::new(error)));
            cleanup = finish_suite_result(cleanup, result);
        }
        cleanup
    }
}

/// [`sqllogictest::AsyncDB`] connection backed by a pooled [`ManagedDuckDb`].
pub struct DuckDbSltDb {
    worker: Option<ManagedDuckDb>,
    pool: Arc<DuckDbPool>,
    query_timeout: Duration,
    workspace_root: Option<PathBuf>,
    on_query: Option<Box<dyn FnMut() + Send>>,
}

impl DuckDbSltDb {
    /// Wrap a pooled `worker` with `query_timeout`.
    pub fn new(
        worker: ManagedDuckDb,
        pool: Arc<DuckDbPool>,
        query_timeout: Duration,
    ) -> Self {
        Self {
            worker: Some(worker),
            pool,
            query_timeout,
            workspace_root: None,
            on_query: None,
        }
    }

    /// Normalize occurrences of `workspace_root` in returned cells to `"WORKSPACE_ROOT"`.
    pub fn with_workspace_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.workspace_root = Some(root.into());
        self
    }

    /// Register a callback invoked after each successful query/statement.
    pub fn with_on_query(mut self, callback: impl FnMut() + Send + 'static) -> Self {
        self.on_query = Some(Box::new(callback));
        self
    }
}

impl Drop for DuckDbSltDb {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.pool.release(worker);
        }
    }
}

fn map_duckdb_column_types(
    schema: &SchemaRef,
    duckdb_types: Option<&[String]>,
) -> (Vec<DFColumnType>, Vec<Option<BinaryFloatPrecision>>) {
    let mut types = convert_schema_to_types(schema.fields());
    if let Some(duckdb_types) = duckdb_types {
        for (column_type, raw_type) in types.iter_mut().zip(duckdb_types.iter()) {
            // DuckDB exports HUGEINT/UHUGEINT (e.g. SUM(BIGINT)) as Arrow
            // Decimal128(38, 0), which convert_schema_to_types classifies as Float.
            // Preserve their integer identity to match SQL query I expectations.
            if raw_type.eq_ignore_ascii_case("HUGEINT")
                || raw_type.eq_ignore_ascii_case("UHUGEINT")
            {
                *column_type = DFColumnType::Integer;
            }
        }
    }
    let precision = schema
        .fields()
        .iter()
        .map(|field| match field.data_type() {
            DataType::Float32 => Some(BinaryFloatPrecision::Float32),
            DataType::Float64 => Some(BinaryFloatPrecision::Float64),
            _ => None,
        })
        .collect();
    (types, precision)
}

fn convert_duckdb_rows(
    schema: &SchemaRef,
    batches: Vec<RecordBatch>,
) -> Result<Vec<Vec<String>>> {
    let interval_cols: Vec<usize> = schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(idx, field)| {
            matches!(
                field.data_type(),
                DataType::Interval(IntervalUnit::MonthDayNano | IntervalUnit::DayTime)
                    | DataType::Duration(_)
            )
            .then_some(idx)
        })
        .collect();
    let convert = |batches| {
        convert_batches(schema, batches, false)
            .map_err(|error| DataFusionError::External(Box::new(error)))
    };
    if interval_cols.is_empty() {
        return convert(batches);
    }

    let mut rows = Vec::new();
    for batch in batches {
        let apply_overrides = |row_idx, row: &mut [String]| {
            for &col_idx in &interval_cols {
                if let Some(formatted) =
                    format_arrow_day_time_value(batch.column(col_idx).as_ref(), row_idx)
                {
                    row[col_idx] = formatted;
                }
            }
        };

        let mut batch_rows = convert(vec![batch.clone()])?;
        if batch_rows.len() == batch.num_rows() {
            for (row_idx, row) in batch_rows.iter_mut().enumerate() {
                apply_overrides(row_idx, row);
            }
            rows.extend(batch_rows);
        } else {
            // DataFusion puts the lines of a multiline final cell in separate rows.
            // Convert each input row on its own to keep those lines with their row.
            drop(batch_rows);
            for row_idx in 0..batch.num_rows() {
                let mut expanded = convert(vec![batch.slice(row_idx, 1)])?;
                apply_overrides(row_idx, &mut expanded[0]);
                rows.extend(expanded);
            }
        }
    }
    Ok(rows)
}

fn convert_duckdb_batches(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    duckdb_types: Option<&[String]>,
    workspace_root: Option<&Path>,
) -> Result<DBOutput<DFColumnType>> {
    let (types, precision) = map_duckdb_column_types(&schema, duckdb_types);
    let rows = convert_duckdb_rows(&schema, batches)?;
    if rows.is_empty() && types.is_empty() {
        Ok(DBOutput::StatementComplete(0))
    } else {
        let rows = normalize_rows_with_precision(&types, rows, precision, workspace_root);
        Ok(DBOutput::Rows { types, rows })
    }
}

#[async_trait]
impl AsyncDB for DuckDbSltDb {
    type Error = DataFusionError;
    type ColumnType = DFColumnType;

    async fn run(
        &mut self,
        sql: &str,
    ) -> Result<DBOutput<Self::ColumnType>, Self::Error> {
        let worker = self.worker.as_mut().ok_or_else(|| {
            DataFusionError::Execution("DuckDB worker is unavailable".to_string())
        })?;
        let outcome = worker
            .query(sql.trim(), DuckDbQueryMode::Full, Some(self.query_timeout))
            .await;
        let response = match outcome {
            Ok(DuckDbQueryOutcome::Response(response)) => response,
            Ok(DuckDbQueryOutcome::TimedOut) => {
                if !worker.is_alive() {
                    self.worker = None;
                }
                let error = DataFusionError::Execution(format!(
                    "Query timed out after {}s",
                    self.query_timeout.as_secs_f64()
                ));
                record_harness_timeout(&error);
                return Err(error);
            }
            Ok(DuckDbQueryOutcome::Oom) => {
                if !worker.is_alive() {
                    self.worker = None;
                }
                return Err(DataFusionError::Execution(
                    "DuckDB ran out of memory".to_string(),
                ));
            }
            Err(error) => {
                self.worker = None;
                return Err(error);
            }
        };

        if !response.ok {
            return Err(DataFusionError::Execution(
                response
                    .error
                    .unwrap_or_else(|| "DuckDB query failed".to_string()),
            ));
        }

        if let Some(callback) = &mut self.on_query {
            callback();
        }

        if !response.has_result {
            return Ok(DBOutput::StatementComplete(0));
        }

        let Some(ipc_base64) = response.ipc_base64.as_deref() else {
            return Ok(DBOutput::StatementComplete(0));
        };
        let (schema, batches) = decode_arrow_ipc_stream(ipc_base64)?;
        convert_duckdb_batches(
            schema,
            batches,
            response.column_types.as_deref(),
            self.workspace_root.as_deref(),
        )
    }

    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }

    async fn shutdown(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.pool.release(worker);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        Decimal128Array, Float32Array, Float64Array, IntervalMonthDayNanoArray,
        StringArray,
    };
    use datafusion::arrow::datatypes::{Field, IntervalMonthDayNano, Schema};

    #[test]
    fn hugeint_maps_to_integer_while_decimals_and_floats_keep_precision() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sum_int", DataType::Decimal128(38, 0), true),
            Field::new("sum_uint", DataType::Decimal128(38, 0), true),
            Field::new("sum_dec", DataType::Decimal128(38, 2), true),
            Field::new("f32", DataType::Float32, true),
            Field::new("f64", DataType::Float64, true),
        ]));
        let duckdb_types = [
            "HUGEINT".to_string(),
            "UHUGEINT".to_string(),
            "DECIMAL(38,2)".to_string(),
            "FLOAT".to_string(),
            "DOUBLE".to_string(),
        ];
        let (types, precision) = map_duckdb_column_types(&schema, Some(&duckdb_types));
        assert_eq!(
            types,
            [
                DFColumnType::Integer,
                DFColumnType::Integer,
                DFColumnType::Float,
                DFColumnType::Float,
                DFColumnType::Float,
            ]
        );
        assert_eq!(
            precision,
            [
                None,
                None,
                None,
                Some(BinaryFloatPrecision::Float32),
                Some(BinaryFloatPrecision::Float64),
            ]
        );
    }

    #[test]
    fn convert_duckdb_batches_normalizes_day_time_intervals_and_hugeint() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("big_sum", DataType::Decimal128(38, 0), false),
            Field::new(
                "day_span",
                DataType::Interval(IntervalUnit::MonthDayNano),
                true,
            ),
            Field::new("f32", DataType::Float32, false),
            Field::new("f64", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(
                    Decimal128Array::from(vec![42_i128, 100_i128])
                        .with_precision_and_scale(38, 0)?,
                ),
                Arc::new(IntervalMonthDayNanoArray::from(vec![
                    Some(IntervalMonthDayNano::new(0, 34, 0)),
                    None,
                ])),
                Arc::new(Float32Array::from(vec![1.5_f32, 2.0_f32])),
                Arc::new(Float64Array::from(vec![2.25_f64, 3.0_f64])),
            ],
        )?;
        let duckdb_types = [
            "HUGEINT".to_string(),
            "INTERVAL".to_string(),
            "FLOAT".to_string(),
            "DOUBLE".to_string(),
        ];
        let output =
            convert_duckdb_batches(schema, vec![batch], Some(&duckdb_types), None)?;
        match output {
            DBOutput::Rows { types, rows } => {
                assert_eq!(
                    types,
                    [
                        DFColumnType::Integer,
                        DFColumnType::Another,
                        DFColumnType::Float,
                        DFColumnType::Float,
                    ]
                );
                assert_eq!(
                    rows,
                    [
                        vec!["42", "34 days 0 hours 0 mins 0 secs", "1.5", "2.25"],
                        vec!["100", "NULL", "2", "3"],
                    ]
                );
            }
            _ => panic!("expected DBOutput::Rows"),
        }
        Ok(())
    }

    #[test]
    fn convert_duckdb_batches_preserves_multiline_rows_with_intervals() -> Result<()> {
        let interval_type = DataType::Interval(IntervalUnit::MonthDayNano);
        let schema = Arc::new(Schema::new(vec![
            Field::new("first_span", interval_type.clone(), false),
            Field::new("second_span", interval_type, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let intervals = |first, second| {
            Arc::new(IntervalMonthDayNanoArray::from(vec![
                IntervalMonthDayNano::new(0, first, 0),
                IntervalMonthDayNano::new(0, second, 0),
            ]))
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                intervals(1, 2),
                intervals(3, 4),
                Arc::new(StringArray::from(vec!["a\n b", "c\n\nd\n"])),
            ],
        )?;
        let DBOutput::Rows { rows, .. } =
            convert_duckdb_batches(schema, vec![batch], None, None)?
        else {
            panic!("expected DBOutput::Rows");
        };
        assert_eq!(
            rows,
            [
                vec![
                    "1 days 0 hours 0 mins 0 secs",
                    "3 days 0 hours 0 mins 0 secs"
                ],
                vec!["01)a"],
                vec!["02)-b"],
                vec![
                    "2 days 0 hours 0 mins 0 secs",
                    "4 days 0 hours 0 mins 0 secs"
                ],
                vec!["01)c"],
                vec!["02)"],
                vec!["03)d"],
            ]
        );
        Ok(())
    }
}
