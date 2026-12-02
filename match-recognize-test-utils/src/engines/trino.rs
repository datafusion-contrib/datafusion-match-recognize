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

//! Runs `MATCH_RECOGNIZE` SQL logic tests against Trino.
//!
//! Pass `--trino` to select the Trino test engine. Set `TRINO_URI` to point
//! that run to an externally managed server. If the variable is unset,
//! [`ManagedTrino`] handles local server acquisition and cleanup.

use async_trait::async_trait;
use datafusion::common::{DataFusionError, Result};
use datafusion_sqllogictest::DFColumnType;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use log::{info, warn};
use serde_json::Value as JsonValue;
use sqllogictest::{AsyncDB, DBOutput, Validator};
use std::env;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use uuid::Uuid;

use crate::engines::TestCaseRoots;
use crate::engines::common::{
    SqllogictestFileMode, SqllogictestFileRunInput, finish_suite_result,
    format_trino_json_value, record_harness_timeout, run_sqllogictest_file,
};
use crate::engines::discovery::{TestFile, discover_test_files};
use crate::engines::reporting::{FileExecutionResult, TestStats};
use crate::engines::sqllogic::{
    BinaryFloatPrecision, normalize_rows_with_precision, result_validator,
    with_numeric_columns,
};
use crate::engines::suite::{SQL_LOGIC_TEST_SUITE, run_test_suite};
use crate::tpc_data::{TpcDataset, test_file_tpc_dataset};
use crate::trino_support::{ManagedTrino, TrinoEndpoint, TrinoEndpointInput};
use crate::trino_support::{
    client::{
        TrinoResponse, create_trino_headers, execute_trino_statement, is_trino_timeout,
        walk_trino_statement_pages,
    },
    http_client, quote_trino_identifier, setup_trino_dataset_tables,
};

const ENGINE_NAME: &str = "trino";

/// All file connections share the suite's TPC schemas and timeout decision.
struct TrinoRun {
    endpoint: TrinoEndpoint,
    owner: tokio::sync::Mutex<Option<ManagedTrino>>,
    timed_out: AtomicBool,
    schemas: TrinoSuiteSchemas,
}

impl std::fmt::Debug for TrinoRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrinoRun")
            .field("endpoint", &self.endpoint)
            .field("timed_out", &self.timed_out.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl TrinoRun {
    fn ensure_usable(&self) -> Result<()> {
        if self.timed_out.load(Ordering::Acquire) {
            let error = DataFusionError::Execution(
                "Trino suite stopped after a timeout; acquire a fresh server before reuse".into(),
            );
            record_harness_timeout(&error);
            return Err(error);
        }
        Ok(())
    }

    async fn retire(&self, error: DataFusionError) -> DataFusionError {
        self.timed_out.store(true, Ordering::Release);
        // Hold the async lock until process exit, so concurrent failures cannot
        // race suite cleanup or retire the same managed process twice.
        let mut owner = self.owner.lock().await;
        let error = match owner.take() {
            Some(owner) => match owner.retire_after_timeout().await {
                Ok(()) => error,
                Err(cleanup) => DataFusionError::Context(
                    format!("Trino timeout retirement failed: {cleanup}"),
                    Box::new(error),
                ),
            },
            None => error,
        };
        record_harness_timeout(&error);
        error
    }

    async fn retire_on_timeout<T>(&self, result: Result<T>) -> Result<T> {
        match result {
            Err(error) if is_trino_timeout(&error) => Err(self.retire(error).await),
            result => result,
        }
    }

    async fn finish(&self) -> Result<()> {
        if let Some(owner) = self.owner.lock().await.take() {
            let cleanup = if self.timed_out.load(Ordering::Acquire) {
                owner.retire_after_timeout().await
            } else {
                owner.shutdown().await
            };
            cleanup.map_err(|error| {
                DataFusionError::External(error.into_boxed_dyn_error())
            })?;
        }
        self.ensure_usable()
    }
}

// -------------------------------------------------------------------------
// Test execution
// -------------------------------------------------------------------------

pub async fn run_tests(
    options: &crate::engines::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    // Enable logging
    env_logger::try_init().ok();

    let filters = options.filters.clone();
    let complete = options.complete;
    let query_timeout = options.timeout;
    let selected_test_files =
        discover_test_files(roots.test_root(), options, SQL_LOGIC_TEST_SUITE.extensions)?;
    let setup_requirements = setup_requirements_for_test_files(&selected_test_files)?;
    let owner = initialize_trino(options, setup_requirements.requires_tpcds).await?;
    let lifecycle = Arc::new(TrinoRun {
        endpoint: owner.endpoint().clone(),
        owner: tokio::sync::Mutex::new(Some(owner)),
        timed_out: AtomicBool::new(false),
        schemas: TrinoSuiteSchemas::new(setup_requirements),
    });

    let suite_result = async {
        for dataset in [TpcDataset::Tpch, TpcDataset::Tpcds] {
            if let Some(schema) = lifecycle.schemas.for_dataset(dataset) {
                let scale_factor = dataset.default_scale_factor();
                eprintln!(
                    "Running one-time setup for {} tables (SF {scale_factor})...",
                    dataset.label()
                );
                setup_trino_dataset_tables(
                    dataset,
                    lifecycle.endpoint.as_str(),
                    schema,
                    scale_factor,
                )
                .await?;
            }
        }
        eprintln!("Setup complete!");

        let lifecycle_for_files = Arc::clone(&lifecycle);
        let validator = result_validator(options.exact_numerics);
        let run_single =
            move |test_file: TestFile, m: MultiProgress, m_style: ProgressStyle| {
                let filters = filters.clone();
                let lifecycle = Arc::clone(&lifecycle_for_files);

                async move {
                    let mode = if complete {
                        SqllogictestFileMode::Complete
                    } else {
                        SqllogictestFileMode::Check { filters: &filters }
                    };
                    let result = with_numeric_columns(run_file(
                        test_file,
                        validator,
                        m,
                        m_style,
                        mode,
                        query_timeout,
                        Arc::clone(&lifecycle),
                    ))
                    .await;
                    lifecycle.retire_on_timeout(result).await
                }
            };

        run_test_suite(
            SQL_LOGIC_TEST_SUITE,
            options,
            roots,
            selected_test_files,
            run_single,
        )
        .await
    }
    .await;
    let suite_result = lifecycle.retire_on_timeout(suite_result).await;
    let suite_result =
        finish_suite_result(suite_result, lifecycle.schemas.cleanup(&lifecycle).await);
    finish_suite_result(suite_result, lifecycle.finish().await)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct TrinoSetupRequirements {
    requires_tpch: bool,
    requires_tpcds: bool,
}

fn setup_requirements_for_test_files(
    files: &[TestFile],
) -> Result<TrinoSetupRequirements> {
    let mut requirements = TrinoSetupRequirements::default();
    for file in files {
        match test_file_tpc_dataset(&file.path, &file.relative_path)? {
            Some(TpcDataset::Tpch) => requirements.requires_tpch = true,
            Some(TpcDataset::Tpcds) => requirements.requires_tpcds = true,
            None => {}
        }
    }
    Ok(requirements)
}

#[derive(Default)]
struct TrinoSuiteSchemas {
    tpch: Option<String>,
    tpcds: Option<String>,
}

impl TrinoSuiteSchemas {
    fn new(requirements: TrinoSetupRequirements) -> Self {
        let id = Uuid::new_v4().simple();
        Self {
            tpch: requirements
                .requires_tpch
                .then(|| format!("mr_suite_{id}_tpch")),
            tpcds: requirements
                .requires_tpcds
                .then(|| format!("mr_suite_{id}_tpcds")),
        }
    }

    fn for_dataset(&self, dataset: TpcDataset) -> Option<&str> {
        match dataset {
            TpcDataset::Tpch => self.tpch.as_deref(),
            TpcDataset::Tpcds => self.tpcds.as_deref(),
        }
    }

    async fn cleanup(&self, lifecycle: &TrinoRun) -> Result<()> {
        if (self.tpch.is_none() && self.tpcds.is_none())
            || lifecycle.timed_out.load(Ordering::Acquire)
        {
            return Ok(());
        }
        let client = http_client(30)?;
        let mut cleanup = Ok(());
        // Setup may fail before creating a schema or after importing only some tables.
        for schema in [&self.tpch, &self.tpcds].into_iter().flatten() {
            let result = drop_test_case_schema(lifecycle, &client, schema).await;
            cleanup = finish_suite_result(cleanup, result);
        }
        cleanup
    }
}

async fn drop_test_case_schema(
    lifecycle: &TrinoRun,
    client: &reqwest::Client,
    schema: &str,
) -> Result<()> {
    if lifecycle.timed_out.load(Ordering::Acquire) {
        return Ok(());
    }
    let result = execute_trino_statement(
        client,
        lifecycle.endpoint.as_str(),
        &format!(
            "DROP SCHEMA IF EXISTS memory.{} CASCADE",
            quote_trino_identifier(schema)
        ),
        schema,
    )
    .await
    .map(|_| ());
    lifecycle.retire_on_timeout(result).await
}

/// A self-contained file owns its schema, shared by all of its connections.
/// Files may create identically named local tables while running concurrently.
/// TPC test_cases retain the suite's shared, pre-populated schema.
async fn run_file(
    test_file: TestFile,
    validator: Validator,
    mp: MultiProgress,
    mp_style: ProgressStyle,
    mode: SqllogictestFileMode<'_>,
    query_timeout: Duration,
    lifecycle: Arc<TrinoRun>,
) -> Result<FileExecutionResult> {
    lifecycle.ensure_usable()?;
    let endpoint = &lifecycle.endpoint;
    let dataset = test_file_tpc_dataset(&test_file.path, &test_file.relative_path)?;
    let schema_name = match dataset {
        Some(dataset) => lifecycle
            .schemas
            .for_dataset(dataset)
            .ok_or_else(|| {
                DataFusionError::Internal(format!("missing {dataset:?} suite schema"))
            })?
            .to_owned(),
        None => memory_schema_for_file(),
    };
    info!(
        "Running Trino test_case {} in memory.{schema_name}",
        test_file.relative_path.display()
    );

    let cleanup_client = if dataset.is_none() {
        let client = http_client(30)?;
        execute_trino_statement(
            &client,
            endpoint.as_str(),
            &format!(
                "CREATE SCHEMA memory.{}",
                quote_trino_identifier(&schema_name)
            ),
            &schema_name,
        )
        .await?;
        Some(client)
    } else {
        None
    };

    let connection_schema = schema_name.clone();
    let connection_lifecycle = Arc::clone(&lifecycle);
    let make_connection = move |_relative_path, pb| {
        let schema = connection_schema.clone();
        let lifecycle = Arc::clone(&connection_lifecycle);
        async move { Trino::connect(schema, pb, query_timeout, lifecycle).await }
    };
    let file_result = run_sqllogictest_file(
        SqllogictestFileRunInput {
            test_file,
            mp,
            mp_style,
            engine_name: ENGINE_NAME,
            mode,
            validator,
        },
        make_connection,
    )
    .await;

    if let Some(client) = cleanup_client {
        let cleanup_result =
            drop_test_case_schema(&lifecycle, &client, &schema_name).await;
        finish_trino_file(file_result, cleanup_result)
    } else {
        file_result
    }
}

fn finish_trino_file(
    result: Result<FileExecutionResult>,
    cleanup: Result<()>,
) -> Result<FileExecutionResult> {
    match (result, cleanup) {
        // Validation failures are represented inside Ok(FileExecutionResult).
        // Preserve them and their counts when schema cleanup also fails.
        (Ok(mut file), Err(error)) => {
            file.errors += 1;
            file.failures
                .push(format!("test_case schema cleanup failed: {error}"));
            Ok(file)
        }
        (result, cleanup) => finish_suite_result(result, cleanup),
    }
}

// -------------------------------------------------------------------------
// Trino AsyncDB implementation
// -------------------------------------------------------------------------

/// Keep Trino's declared SQL type beside sqllogictest's coarser result type.
#[derive(Debug)]
struct TrinoValueType {
    column_type: DFColumnType,
    raw_type: String,
    binary_float_precision: Option<BinaryFloatPrecision>,
}

impl TrinoValueType {
    fn new(trino_type: &str) -> Self {
        Self {
            column_type: Trino::map_type(trino_type),
            raw_type: trino_type.to_owned(),
            binary_float_precision: match trino_type.to_ascii_uppercase().as_str() {
                "DOUBLE" => Some(BinaryFloatPrecision::Float64),
                "REAL" => Some(BinaryFloatPrecision::Float32),
                _ => None,
            },
        }
    }
}

#[derive(Debug)]
pub struct Trino {
    client: reqwest::Client,
    endpoint: TrinoEndpoint,
    schema_name: String,
    pb: ProgressBar,
    query_timeout: Duration,
    lifecycle: Arc<TrinoRun>,
}

impl Trino {
    async fn connect(
        schema_name: String,
        pb: ProgressBar,
        query_timeout: Duration,
        lifecycle: Arc<TrinoRun>,
    ) -> Result<Self> {
        lifecycle.ensure_usable()?;
        let client = http_client(30)?;

        let trino = Self {
            client,
            endpoint: lifecycle.endpoint.clone(),
            schema_name: schema_name.clone(),
            pb,
            query_timeout,
            lifecycle,
        };

        // Every connection of one file selects the same pre-created schema.
        let use_schema_sql =
            format!("USE memory.{}", quote_trino_identifier(&schema_name));
        let _ = trino.run_statement(&use_schema_sql).await?;

        Ok(trino)
    }

    async fn run_statement(&self, sql: &str) -> Result<TrinoResponse> {
        self.lifecycle.ensure_usable()?;
        let result = execute_trino_statement(
            &self.client,
            self.endpoint.as_str(),
            sql,
            &self.schema_name,
        )
        .await;
        match result {
            Err(error) if is_trino_timeout(&error) => {
                Err(self.lifecycle.retire(error).await)
            }
            result => {
                self.lifecycle.ensure_usable()?;
                result
            }
        }
    }

    fn convert_value(v: &JsonValue, value_type: &TrinoValueType) -> String {
        format_trino_json_value(v, Some(&value_type.raw_type))
    }

    fn map_type(trino_type: &str) -> DFColumnType {
        use DFColumnType::*;
        let upper = trino_type.to_uppercase();

        // Handle types with parameters like varchar(n), decimal(p,s), timestamp(p).
        if upper.starts_with("VARCHAR") || upper.starts_with("CHAR") {
            return Text;
        }
        if upper.starts_with("DECIMAL") {
            return Float;
        }
        if upper.starts_with("TIMESTAMP") {
            return Timestamp;
        }

        match upper.as_str() {
            "BOOLEAN" => Boolean,
            "DOUBLE" | "REAL" | "FLOAT" => Float,
            "BIGINT" | "INTEGER" | "SMALLINT" | "TINYINT" => Integer,
            "VARBINARY" | "JSON" => Text,
            "DATE" => DateTime,
            _ => Another,
        }
    }
}

#[async_trait]
impl AsyncDB for Trino {
    type Error = DataFusionError;
    type ColumnType = DFColumnType;

    async fn run(
        &mut self,
        sql: &str,
    ) -> Result<DBOutput<Self::ColumnType>, Self::Error> {
        self.lifecycle.ensure_usable()?;
        let sql_clean = sql.trim_end().trim_end_matches(';');

        let trimmed = sql_clean.trim().to_uppercase();
        if trimmed.starts_with("COPY") {
            return Ok(DBOutput::StatementComplete(0));
        }

        let mut current_uri: Option<String> = None;

        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        let schema_name = self.schema_name.clone();
        let query_timeout = self.query_timeout;

        let run_future = async {
            let headers = create_trino_headers(&schema_name, Some(query_timeout));
            let mut rows: Vec<Vec<String>> = Vec::new();
            let mut col_types: Vec<TrinoValueType> = Vec::new();
            let mut saw_columns = false;

            let _final_response = walk_trino_statement_pages(
                &client,
                endpoint.as_str(),
                sql_clean,
                headers,
                |resp| {
                    if let Some(ref next) = resp.next_uri {
                        current_uri = Some(next.clone());
                    }

                    if let Some(columns) = &resp.columns
                        && !saw_columns
                    {
                        col_types = columns
                            .iter()
                            .map(|c| TrinoValueType::new(&c.r#type))
                            .collect();
                        saw_columns = true;
                    }

                    if let Some(data_pages) = resp.data.take() {
                        for row in data_pages {
                            rows.push(
                                row.iter()
                                    .zip(col_types.iter())
                                    .map(|(v, t)| Self::convert_value(v, t))
                                    .collect(),
                            );
                        }
                    }

                    Ok(())
                },
            )
            .await?;

            Ok::<_, DataFusionError>((col_types, rows, saw_columns))
        };

        let result = tokio::time::timeout(self.query_timeout, run_future)
            .await
            .unwrap_or_else(|elapsed| {
                Err(DataFusionError::Context(
                    format!(
                        "Query timed out after {}s",
                        self.query_timeout.as_secs_f64()
                    ),
                    Box::new(DataFusionError::External(Box::new(elapsed))),
                ))
            });

        let result = match result {
            Err(error) if is_trino_timeout(&error) => {
                self.lifecycle.timed_out.store(true, Ordering::Release);
                if let Some(uri) = current_uri.take()
                    && let Err(error) = self
                        .client
                        .delete(uri)
                        .headers(create_trino_headers(&self.schema_name, None))
                        .timeout(Duration::from_secs(2))
                        .send()
                        .await
                        .and_then(reqwest::Response::error_for_status)
                {
                    warn!("Failed to request Trino cancellation: {error}");
                }
                Err(self.lifecycle.retire(error).await)
            }
            result => {
                // Another task may have timed out and retired Trino while this
                // request was in flight; record harness timeout so --complete
                // discards updates and expected-error checks cannot falsely pass.
                self.lifecycle.ensure_usable()?;
                result
            }
        };
        let (col_types, rows, saw_columns) = result?;

        self.pb.inc(1);

        if saw_columns {
            let (types, precision): (Vec<_>, Vec<_>) = col_types
                .into_iter()
                .map(|ty| (ty.column_type, ty.binary_float_precision))
                .unzip();
            let rows = normalize_rows_with_precision(&types, rows, precision);
            Ok(DBOutput::Rows { types, rows })
        } else {
            Ok(DBOutput::StatementComplete(0))
        }
    }

    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }

    async fn shutdown(&mut self) {
        // HTTP client is stateless
    }
}

// -------------------------------------------------------------------------
// Engine-specific helpers
// -------------------------------------------------------------------------

fn memory_schema_for_file() -> String {
    format!("mr_test_case_{}", Uuid::new_v4().simple())
}

// -------------------------------------------------------------------------
// Start or reuse Trino for this test run
// -------------------------------------------------------------------------

/// Start or connect to the Trino instance used by this SQLTests run.
async fn initialize_trino(
    options: &crate::engines::Options,
    setup_requires_tpcds: bool,
) -> Result<ManagedTrino> {
    if !options.trino {
        return Err(DataFusionError::Execution(
            "Trino test_case engine requires --trino".to_string(),
        ));
    }

    let memory_limit = managed_trino_memory_limit(setup_requires_tpcds);

    let input = match env::var("TRINO_URI") {
        Ok(uri) => {
            let endpoint = TrinoEndpoint::try_new(uri).map_err(|error| {
                DataFusionError::External(error.into_boxed_dyn_error())
            })?;
            info!("Using explicit external Trino endpoint {endpoint}");
            TrinoEndpointInput::External(endpoint)
        }
        Err(env::VarError::NotPresent) => {
            info!(
                "Starting managed Trino instance for sqllogictests (memory: {memory_limit})..."
            );
            TrinoEndpointInput::LocalManaged {
                label: "trino-test".to_string(),
                memory_limit: memory_limit.to_string(),
            }
        }
        Err(error) => {
            return Err(DataFusionError::Execution(format!(
                "TRINO_URI is not valid Unicode: {error}"
            )));
        }
    };
    let managed = ManagedTrino::acquire(input)
        .await
        .map_err(|error| DataFusionError::External(error.into_boxed_dyn_error()))?;
    info!("Trino endpoint ready at {}", managed.endpoint());
    Ok(managed)
}

fn managed_trino_memory_limit(setup_requires_tpcds: bool) -> &'static str {
    if setup_requires_tpcds { "8GB" } else { "6GB" }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, atomic::AtomicBool};

    use crate::engines::common::{finish_suite_result, format_trino_interval};
    use crate::engines::discovery::TestFile;
    use crate::engines::reporting::{FileExecutionResult, TestStats};
    use crate::tpc_data::TpcDataset;
    use datafusion::common::{DataFusionError, Result};
    use indicatif::ProgressBar;

    use super::{
        Trino, TrinoEndpoint, TrinoRun, TrinoSetupRequirements, TrinoSuiteSchemas,
        finish_trino_file, managed_trino_memory_limit, memory_schema_for_file,
        setup_requirements_for_test_files,
    };

    #[tokio::test]
    async fn timed_out_suite_rejects_new_connections_and_cannot_finish_as_success() {
        let lifecycle = Arc::new(TrinoRun {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
            owner: tokio::sync::Mutex::new(None),
            timed_out: AtomicBool::new(false),
            schemas: TrinoSuiteSchemas::default(),
        });
        let error = lifecycle
            .retire(DataFusionError::Execution("query timed out".into()))
            .await;
        assert!(error.to_string().contains("query timed out"));
        let connection = Trino::connect(
            "test".into(),
            ProgressBar::hidden(),
            std::time::Duration::from_secs(1),
            Arc::clone(&lifecycle),
        )
        .await
        .unwrap_err();
        assert!(
            connection
                .to_string()
                .contains("suite stopped after a timeout")
        );
        assert!(lifecycle.finish().await.is_err());
    }

    #[tokio::test]
    async fn complete_preserves_golden_when_trino_connection_is_retired() {
        let original = "query I\nSELECT 1;\n----\n1\n";
        let tree = crate::test_support::test_tree(&[("query.slt", original)]);
        let path = tree.path().join("query.slt");
        let lifecycle = Arc::new(TrinoRun {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
            owner: tokio::sync::Mutex::new(None),
            timed_out: AtomicBool::new(true),
            schemas: TrinoSuiteSchemas::default(),
        });
        let error = super::run_sqllogictest_file(
            super::SqllogictestFileRunInput {
                test_file: TestFile::new(path.clone(), tree.path()).unwrap(),
                mp: indicatif::MultiProgress::new(),
                mp_style: indicatif::ProgressStyle::default_bar(),
                engine_name: super::ENGINE_NAME,
                mode: super::SqllogictestFileMode::Complete,
                validator: sqllogictest::default_validator,
            },
            move |_, pb| {
                Trino::connect(
                    "test".into(),
                    pb,
                    std::time::Duration::from_secs(1),
                    Arc::clone(&lifecycle),
                )
            },
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("suite stopped after a timeout"),
            "{error}"
        );
        assert_eq!(std::fs::read(path).unwrap(), original.as_bytes());
    }

    #[tokio::test]
    async fn in_flight_sibling_aborts_after_trino_timeout_retirement() {
        use std::time::Duration;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let cases = [
            (
                "complete_eof.slt",
                "query I\nSELECT 1;\n----\n1\n",
                true,
                false,
            ),
            (
                "check_expected_error.slt",
                "query error .*\nSELECT 1;\n",
                false,
                false,
            ),
            (
                "complete_late_ok.slt",
                "query I\nSELECT 1;\n----\n1\n",
                true,
                true,
            ),
        ];

        for (file_name, original, complete, send_ok_response) in cases {
            let tree = crate::test_support::test_tree(&[(file_name, original)]);
            let path = tree.path().join(file_name);
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = TrinoEndpoint::try_new(format!(
                "http://{}",
                listener.local_addr().unwrap()
            ))
            .unwrap();
            let lifecycle = Arc::new(TrinoRun {
                endpoint: endpoint.clone(),
                owner: tokio::sync::Mutex::new(None),
                timed_out: AtomicBool::new(false),
                schemas: TrinoSuiteSchemas::default(),
            });

            let server_lifecycle = Arc::clone(&lifecycle);
            let server = tokio::spawn(async move {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut length = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.trim_end().split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        length = Some(value.trim().parse::<usize>().unwrap());
                    }
                }
                if let Some(length) = length {
                    let mut body = vec![0; length];
                    socket.read_exact(&mut body).await.unwrap();
                }
                // Retire the shared suite while the sibling query is in flight.
                let _ = server_lifecycle
                    .retire(DataFusionError::Execution("sibling timed out".into()))
                    .await;
                if send_ok_response {
                    let body =
                        r#"{"columns":[{"name":"v","type":"integer"}],"data":[[2]]}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    socket
                        .get_mut()
                        .write_all(response.as_bytes())
                        .await
                        .unwrap();
                }
            });

            let mode = if complete {
                super::SqllogictestFileMode::Complete
            } else {
                super::SqllogictestFileMode::Check { filters: &[] }
            };
            let sibling = super::run_sqllogictest_file(
                super::SqllogictestFileRunInput {
                    test_file: TestFile::new(path.clone(), tree.path()).unwrap(),
                    mp: indicatif::MultiProgress::new(),
                    mp_style: indicatif::ProgressStyle::default_bar(),
                    engine_name: super::ENGINE_NAME,
                    mode,
                    validator: sqllogictest::default_validator,
                },
                move |_, pb| {
                    let endpoint = endpoint.clone();
                    let lifecycle = Arc::clone(&lifecycle);
                    async move {
                        Ok::<_, DataFusionError>(Trino {
                            client: crate::trino_support::http_client(5).unwrap(),
                            endpoint,
                            schema_name: "test_schema".to_string(),
                            pb,
                            query_timeout: Duration::from_secs(5),
                            lifecycle,
                        })
                    }
                },
            );

            let result = tokio::time::timeout(Duration::from_secs(5), sibling)
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), server)
                .await
                .unwrap()
                .unwrap();

            let error = result.unwrap_err();
            assert!(
                error.to_string().contains("suite stopped after a timeout"),
                "{file_name}: {error}"
            );
            assert_eq!(
                std::fs::read_to_string(&path).unwrap(),
                original,
                "{file_name}"
            );
        }
    }

    #[tokio::test]
    async fn cleanup_timeout_stops_suite_even_when_file_aggregates_the_error() {
        let lifecycle = TrinoRun {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
            owner: tokio::sync::Mutex::new(None),
            timed_out: AtomicBool::new(false),
            schemas: TrinoSuiteSchemas::default(),
        };
        let elapsed =
            tokio::time::timeout(std::time::Duration::ZERO, std::future::pending::<()>())
                .await
                .unwrap_err();
        let cleanup = lifecycle
            .retire_on_timeout(Err(DataFusionError::External(Box::new(elapsed))))
            .await;
        let file = finish_trino_file(
            Ok(FileExecutionResult {
                path: PathBuf::from("test_case.slt"),
                success: 1,
                errors: 0,
                failures: vec![],
            }),
            cleanup,
        )
        .unwrap();
        assert_eq!(file.errors, 1);
        assert!(lifecycle.ensure_usable().is_err());
        assert!(lifecycle.finish().await.is_err());
    }

    #[test]
    fn trino_integer_result_conversion_is_exact() {
        for (value, expected) in [
            (
                serde_json::json!(9_007_199_254_740_993_u64),
                "9007199254740993",
            ),
            (
                serde_json::json!(-9_007_199_254_740_993_i64),
                "-9007199254740993",
            ),
            (serde_json::json!(i64::MAX), "9223372036854775807"),
            (serde_json::json!(i64::MIN), "-9223372036854775808"),
        ] {
            assert_eq!(
                super::Trino::convert_value(
                    &value,
                    &super::TrinoValueType::new("bigint")
                ),
                expected,
            );
        }
    }

    #[test]
    fn trino_timestamp_type_mapping_accepts_precision_and_time_zones() {
        for name in [
            "timestamp",
            "TIMESTAMP(3)",
            "timestamp(6)",
            "timestamp with time zone",
            "timestamp(3) with time zone",
            "TIMESTAMP(6) WITH TIME ZONE",
        ] {
            assert_eq!(
                super::TrinoValueType::new(name).column_type,
                datafusion_sqllogictest::DFColumnType::Timestamp,
                "{name}",
            );
        }
    }

    #[test]
    fn trino_text_result_conversion_is_literal() {
        let value = serde_json::json!("34 00:00:00.123");
        assert_eq!(
            super::Trino::convert_value(&value, &super::TrinoValueType::new("varchar")),
            "34 00:00:00.123",
        );
    }

    #[test]
    fn trino_result_conversion_uses_declared_interval_identity() {
        use crate::engines::normalize_number;

        let interval = serde_json::json!("34 00:00:00.123");
        for name in [
            "varchar(64)",
            "char(64)",
            "json",
            "timestamp(3)",
            "interval year to month",
        ] {
            assert_eq!(
                super::Trino::convert_value(&interval, &super::TrinoValueType::new(name)),
                "34 00:00:00.123",
                "{name}",
            );
        }
        assert_eq!(
            super::Trino::convert_value(
                &interval,
                &super::TrinoValueType::new("interval day to second")
            ),
            "34 days 0 hours 0 mins 0.123 secs",
        );
        for (name, value, expected) in [
            ("double", serde_json::json!(2000.654321), "2000.654321"),
            ("double", serde_json::json!(1e20), "100000000000000000000"),
            ("double", serde_json::json!(1e-8), "0.00000001"),
            ("real", serde_json::json!(2000.654321), "2000.654321"),
            (
                "decimal(38,18)",
                serde_json::json!("123456789012345678.123456789012345678"),
                "123456789012345678.123456789012345678",
            ),
            (
                "timestamp(3)",
                serde_json::json!("2026-10-28 12:34:56.789"),
                "2026-10-28T12:34:56.789",
            ),
            (
                "timestamp(3)",
                serde_json::json!("2026-10-28 12:34:56.000"),
                "2026-10-28T12:34:56",
            ),
            (
                "timestamp(6)",
                serde_json::json!("2024-01-01 00:00:00.000100"),
                "2024-01-01T00:00:00.000100",
            ),
            (
                "timestamp(3) with time zone",
                serde_json::json!("2026-10-28 12:34:56.789 UTC"),
                "2026-10-28 12:34:56.789 UTC",
            ),
            (
                "interval day to second",
                serde_json::json!("malformed interval"),
                "malformed interval",
            ),
            ("bigint", serde_json::json!(null), "NULL"),
            ("boolean", serde_json::json!(true), "true"),
        ] {
            let value_type = super::TrinoValueType::new(name);
            let actual = super::Trino::convert_value(&value, &value_type);
            if value_type.binary_float_precision.is_some() {
                assert_eq!(
                    normalize_number(&actual),
                    normalize_number(expected),
                    "{name}: {value}"
                );
            } else {
                assert_eq!(actual, expected, "{name}: {value}");
            }
        }
        assert_eq!(
            super::TrinoValueType::new("decimal(38,18)").binary_float_precision,
            None
        );
        assert_eq!(
            super::TrinoValueType::new("DOUBLE").binary_float_precision,
            Some(super::BinaryFloatPrecision::Float64)
        );
        assert_eq!(
            super::TrinoValueType::new("real").binary_float_precision,
            Some(super::BinaryFloatPrecision::Float32)
        );
    }

    #[test]
    fn trino_day_time_result_conversion_retains_fraction_and_sign() {
        for (value, expected) in [
            ("34 00:00:00.000", "34 days 0 hours 0 mins 0 secs"),
            ("1 02:03:04.125", "1 days 2 hours 3 mins 4.125 secs"),
            ("-0 00:00:00.125", "0 days 0 hours 0 mins -0.125 secs"),
            ("-1 02:03:04.125", "-1 days -2 hours -3 mins -4.125 secs"),
            ("-0 02:03:04.125", "0 days -2 hours -3 mins -4.125 secs"),
            ("-0 00:00:00.000", "0 days 0 hours 0 mins 0 secs"),
            ("0 00:00:00.000001", "0 days 0 hours 0 mins 0.000001 secs"),
            (
                "-106751991167 07:12:55.808",
                "-106751991167 days -7 hours -12 mins -55.808 secs",
            ),
        ] {
            assert_eq!(
                format_trino_interval(value).as_deref(),
                Some(expected),
                "{value}"
            );
        }
    }

    #[test]
    fn malformed_day_time_intervals_are_not_partially_rewritten() {
        for value in [
            "1 02:03:04",
            "1 24:00:00.000",
            "1 00:60:00.000",
            "1 00:00:60.000",
            "1 02:03:04.12x",
            "1 02:03:04.125 suffix",
            "1 -2:03:04.125",
        ] {
            assert_eq!(format_trino_interval(value), None, "{value}");
        }
    }

    #[test]
    fn suite_result_preserves_execution_and_cleanup_errors() {
        let stats = TestStats {
            num_tests: 3,
            num_files: 2,
        };
        let actual = finish_suite_result(Ok(stats.clone()), Ok(())).unwrap();
        assert_eq!((actual.num_tests, actual.num_files), (3, 2));
        let setup_error = || DataFusionError::Execution("setup failed".to_string());
        let cleanup_error = || DataFusionError::Execution("shutdown failed".to_string());
        assert_eq!(
            finish_suite_result::<TestStats>(Err(setup_error()), Ok(()))
                .unwrap_err()
                .to_string(),
            setup_error().to_string()
        );
        assert_eq!(
            finish_suite_result(Ok(stats), Err(cleanup_error()))
                .unwrap_err()
                .to_string(),
            cleanup_error().to_string()
        );
        let both =
            finish_suite_result::<TestStats>(Err(setup_error()), Err(cleanup_error()))
                .unwrap_err()
                .to_string();
        assert!(both.contains("setup failed"));
        assert!(both.contains("test_case cleanup also failed"));
        assert!(both.contains("shutdown failed"));
    }

    #[test]
    fn file_cleanup_preserves_validation_failures_and_reports_its_own_error() {
        for existing_errors in [0, 1] {
            let file = FileExecutionResult {
                path: PathBuf::from("test_case.slt"),
                success: 3,
                errors: existing_errors,
                failures: if existing_errors == 0 {
                    vec![]
                } else {
                    vec!["wrong rows".to_owned()]
                },
            };
            let file = finish_trino_file(
                Ok(file),
                Err(DataFusionError::Execution("drop failed".to_owned())),
            )
            .unwrap();
            assert_eq!(file.success, 3);
            assert_eq!(file.errors, existing_errors + 1);
            assert_eq!(file.failures.len(), file.errors);
            if existing_errors != 0 {
                assert_eq!(file.failures[0], "wrong rows");
            }
            assert!(file.failures.last().unwrap().contains("drop failed"));
        }
    }

    #[test]
    fn self_contained_files_get_distinct_safe_schemas() {
        let first = memory_schema_for_file();
        let second = memory_schema_for_file();
        assert_ne!(first, second);
        for name in [first, second] {
            assert!(name.starts_with("mr_test_case_"));
            assert!(name.bytes().all(|byte| byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || byte == b'_'));
        }
    }

    #[tokio::test]
    async fn suite_schemas_cleanup_uses_only_its_own_dataset_names() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let requirements = TrinoSetupRequirements {
            requires_tpch: true,
            requires_tpcds: true,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let lifecycle = TrinoRun {
            endpoint: TrinoEndpoint::try_new(format!(
                "http://{}",
                listener.local_addr().unwrap()
            ))
            .unwrap(),
            owner: tokio::sync::Mutex::new(None),
            timed_out: AtomicBool::new(false),
            schemas: TrinoSuiteSchemas::new(requirements),
        };
        let neighbor = TrinoSuiteSchemas::new(requirements);
        let names = [TpcDataset::Tpch, TpcDataset::Tpcds].map(|dataset| {
            let name = lifecycle.schemas.for_dataset(dataset).unwrap();
            assert_ne!(Some(name), neighbor.for_dataset(dataset));
            assert!(name.ends_with(dataset.dir_name()));
            name.to_owned()
        });
        assert_ne!(names[0], names[1]);

        let server = async {
            for name in names {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut length = None;
                let mut schema = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    let header = line.trim_end().to_ascii_lowercase();
                    if let Some(value) = header.strip_prefix("content-length: ") {
                        length = Some(value.parse::<usize>().unwrap());
                    }
                    if let Some(value) = header.strip_prefix("x-trino-schema: ") {
                        schema = Some(value.to_owned());
                    }
                }
                let mut body = vec![0; length.unwrap()];
                socket.read_exact(&mut body).await.unwrap();
                assert_eq!(schema.as_deref(), Some(name.as_str()));
                assert_eq!(
                    String::from_utf8(body).unwrap(),
                    format!("DROP SCHEMA IF EXISTS memory.\"{name}\" CASCADE")
                );
                socket
                    .get_mut()
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                    .await
                    .unwrap();
            }
        };
        let ((), cleanup) =
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                tokio::join!(server, lifecycle.schemas.cleanup(&lifecycle))
            })
            .await
            .unwrap();
        cleanup.unwrap();
    }

    #[tokio::test]
    async fn trino_run_sends_query_max_run_time_session_header() {
        use sqllogictest::{AsyncDB, DBOutput};
        use std::time::Duration;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let cases = [
            (Duration::from_secs(7), "query_max_run_time=7s"),
            (Duration::from_millis(1500), "query_max_run_time=1500ms"),
        ];
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint =
            TrinoEndpoint::try_new(format!("http://{}", listener.local_addr().unwrap()))
                .unwrap();
        let lifecycle = Arc::new(TrinoRun {
            endpoint: endpoint.clone(),
            owner: tokio::sync::Mutex::new(None),
            timed_out: AtomicBool::new(false),
            schemas: TrinoSuiteSchemas::default(),
        });

        let server = async {
            let body = r#"{"columns":[{"name":"v","type":"integer"}],"data":[[1]]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            for (_, expected_session) in cases {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut request_line = String::new();
                assert_ne!(socket.read_line(&mut request_line).await.unwrap(), 0);
                assert!(
                    request_line.starts_with("POST /v1/statement "),
                    "{request_line:?}"
                );

                let mut length = None;
                let mut schema = None;
                let mut session = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.trim_end().split_once(':') {
                        let value = value.trim();
                        match name.to_ascii_lowercase().as_str() {
                            "content-length" => {
                                length = Some(value.parse::<usize>().unwrap());
                            }
                            "x-trino-schema" => schema = Some(value.to_owned()),
                            "x-trino-session" => session = Some(value.to_owned()),
                            _ => {}
                        }
                    }
                }
                let mut req_body = vec![0; length.unwrap()];
                socket.read_exact(&mut req_body).await.unwrap();
                assert_eq!(schema.as_deref(), Some("test_schema"));
                assert_eq!(session.as_deref(), Some(expected_session));
                assert_eq!(String::from_utf8(req_body).unwrap(), "SELECT 1");

                socket
                    .get_mut()
                    .write_all(response.as_bytes())
                    .await
                    .unwrap();
            }
        };

        let client_run = async {
            for (query_timeout, _) in cases {
                let mut trino = Trino {
                    client: crate::trino_support::http_client(5).unwrap(),
                    endpoint: endpoint.clone(),
                    schema_name: "test_schema".to_string(),
                    pb: ProgressBar::hidden(),
                    query_timeout,
                    lifecycle: Arc::clone(&lifecycle),
                };
                let DBOutput::Rows { types, rows } =
                    trino.run("SELECT 1;").await.unwrap()
                else {
                    panic!("expected query rows");
                };
                assert_eq!(types, vec![datafusion_sqllogictest::DFColumnType::Integer]);
                assert_eq!(rows, vec![vec!["1".to_string()]]);
            }
        };

        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, client_run);
        })
        .await
        .unwrap();
    }

    #[test]
    fn managed_trino_memory_accounts_for_tpcds_setup() {
        assert_eq!(managed_trino_memory_limit(false), "6GB");
        assert_eq!(managed_trino_memory_limit(true), "8GB");
    }

    #[test]
    fn setup_requirements_preserve_mixed_datasets_without_synthetic_imports() -> Result<()>
    {
        let root = tempfile::tempdir()?;
        let tpch_file = tf(root.path(), "compatibility/execution/clause/a.slt", "");
        let tpcds_file = tf(root.path(), "compatibility/execution/tpcds/a.slt", "");
        let synthetic_file = tf(
            root.path(),
            "compatibility/execution/support/a.slt",
            "# TPC_DATASET: none\n",
        );

        let tpcds_only =
            setup_requirements_for_test_files(std::slice::from_ref(&tpcds_file))?;
        assert!(!tpcds_only.requires_tpch);
        assert!(tpcds_only.requires_tpcds);

        let synthetic_only =
            setup_requirements_for_test_files(std::slice::from_ref(&synthetic_file))?;
        assert!(!synthetic_only.requires_tpch);
        assert!(!synthetic_only.requires_tpcds);

        let mixed =
            setup_requirements_for_test_files(&[tpch_file, tpcds_file, synthetic_file])?;
        assert!(mixed.requires_tpch);
        assert!(mixed.requires_tpcds);
        Ok(())
    }

    fn tf(root: &std::path::Path, relative_path: &str, source: &str) -> TestFile {
        let relative_path = PathBuf::from(relative_path);
        let path = root.join(&relative_path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, source).unwrap();
        TestFile {
            path,
            relative_path,
        }
    }
}
