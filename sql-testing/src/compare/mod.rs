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

//! Unified query result types, value normalization, row comparison, and
//! streaming multiset digests across DataFusion and external SQL engines.

pub mod digest;
pub mod normalize;
pub mod rows;

use std::time::Duration;

use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;

pub use digest::{ResultDigest, digest_batches};
pub use normalize::{
    format_arrow_day_time_interval, format_arrow_day_time_value,
    format_day_time_interval, format_trino_interval, format_trino_json_cell,
    format_trino_json_value, format_trino_timestamp, is_trino_day_time_interval,
    is_trino_naive_timestamp, normalize_number, normalize_workspace_paths,
    within_decimal_quantum,
};
pub use rows::{
    CellKind, CompareMode, MaterializedRows, RowCompareOptions, append_record_batch_rows,
    append_trino_json_rows, batches_to_text_rows, compare_rows, normalize_typed_cell,
    trino_type_to_cell_kind, values_equal,
};

/// Uniform tabular query output returned by an external SQL engine.
#[derive(Debug, Clone)]
pub struct EngineQueryResult {
    /// Column names reported by the engine (may be empty if unavailable).
    pub columns: Vec<String>,
    /// Row values formatted as text (`None` represents SQL `NULL`).
    pub rows: Vec<Vec<Option<String>>>,
    /// In-engine or wire elapsed execution latency.
    pub elapsed: Duration,
}

/// Outcome of executing a query with optional timeout and memory containment.
#[derive(Debug, Clone)]
pub enum EngineExecOutcome {
    /// Query completed within the configured limits.
    Completed {
        /// Returned result (rows may be empty when `return_rows == false`).
        result: EngineQueryResult,
        /// Total row count observed even when row materialization was disabled.
        row_count: usize,
    },
    /// Query exceeded its configured timeout and was cancelled.
    TimedOut,
    /// Engine process exceeded its memory cap (native OOM or cgroup kill).
    Oom,
}

/// Concatenate a slice of Arrow [`RecordBatch`]es into a single batch, or
/// return an empty batch with `schema` when `batches` is empty.
pub fn concat_batches_or_empty(
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> Result<RecordBatch> {
    if batches.is_empty() {
        Ok(RecordBatch::new_empty(schema.clone()))
    } else if batches.len() == 1 {
        Ok(batches[0].clone())
    } else {
        Ok(concat_batches(schema, batches)?)
    }
}
