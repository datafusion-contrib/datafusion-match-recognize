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

//! `sqllogictest::AsyncDB` bridge and timeout-retirement guard for Trino.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use datafusion::common::{DataFusionError, Result};
use datafusion_sqllogictest::DFColumnType;
use serde_json::Value as JsonValue;
use sqllogictest::{AsyncDB, DBOutput};

use crate::compare::normalize::format_trino_json_value;
use crate::engines::trino::{
    ManagedTrino, TrinoEndpoint,
    client::{
        create_trino_headers, execute_trino_statement, is_trino_timeout,
        walk_trino_statement_pages,
    },
    http_client, quote_trino_identifier,
};

use super::numeric::{BinaryFloatPrecision, normalize_rows_with_precision};
use super::record_harness_timeout;

const ENGINE_NAME: &str = "trino";

/// Shared Trino suite lifecycle and timeout-retirement guard.
///
/// Once any query times out, the guard retires the managed JVM (if local) and
/// rejects all subsequent connections and in-flight sibling completions.
pub struct TrinoRun {
    endpoint: TrinoEndpoint,
    owner: tokio::sync::Mutex<Option<ManagedTrino>>,
    timed_out: AtomicBool,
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
    /// Wrap a started [`ManagedTrino`] handle.
    pub fn new(owner: ManagedTrino) -> Self {
        let endpoint = owner.endpoint().clone();
        Self {
            endpoint,
            owner: tokio::sync::Mutex::new(Some(owner)),
            timed_out: AtomicBool::new(false),
        }
    }

    /// Construct a lifecycle guard pointing at an externally managed endpoint
    /// without an owned [`ManagedTrino`] process.
    pub fn from_endpoint(endpoint: TrinoEndpoint) -> Self {
        Self {
            endpoint,
            owner: tokio::sync::Mutex::new(None),
            timed_out: AtomicBool::new(false),
        }
    }

    /// Return the Trino HTTP endpoint for this run.
    pub fn endpoint(&self) -> &TrinoEndpoint {
        &self.endpoint
    }

    /// Return `true` after any query or cleanup step retired the suite on timeout.
    pub fn is_timed_out(&self) -> bool {
        self.timed_out.load(Ordering::Acquire)
    }

    /// Mark the suite as timed out.
    pub fn mark_timed_out(&self) {
        self.timed_out.store(true, Ordering::Release);
    }

    /// Fail immediately (recording harness timeout) if the suite has been retired.
    pub fn ensure_usable(&self) -> Result<()> {
        if self.is_timed_out() {
            let error = DataFusionError::Execution(
                "Trino suite stopped after a timeout; acquire a fresh server before reuse".into(),
            );
            record_harness_timeout(&error);
            return Err(error);
        }
        Ok(())
    }

    /// Mark the suite timed out, terminate any owned local JVM, and record the
    /// harness timeout so `--complete` and expected-error checks abort safely.
    pub async fn retire(&self, error: DataFusionError) -> DataFusionError {
        self.mark_timed_out();
        let mut owner = self.owner.lock().await;
        let error = match owner.take() {
            Some(mut owner) => {
                let is_external = !owner.started_process();
                owner.retire_after_timeout();
                if is_external {
                    DataFusionError::Context(
                        format!(
                            "External Trino endpoint '{}' timed out; worker termination cannot be verified. Restart the external server before reusing it",
                            self.endpoint
                        ),
                        Box::new(error),
                    )
                } else {
                    error
                }
            }
            None => error,
        };
        record_harness_timeout(&error);
        error
    }

    /// Retire the suite if `result` failed with a Trino timeout.
    pub async fn retire_on_timeout<T>(&self, result: Result<T>) -> Result<T> {
        match result {
            Err(error) if is_trino_timeout(&error) => Err(self.retire(error).await),
            result => result,
        }
    }

    /// Drop `memory.<schema>` if the suite has not been retired on timeout.
    pub async fn drop_schema(
        &self,
        client: &reqwest::Client,
        schema: &str,
    ) -> Result<()> {
        if self.is_timed_out() {
            return Ok(());
        }
        let result = execute_trino_statement(
            client,
            self.endpoint.as_str(),
            &format!(
                "DROP SCHEMA IF EXISTS memory.{} CASCADE",
                quote_trino_identifier(schema)
            ),
            schema,
        )
        .await
        .map(|_| ());
        self.retire_on_timeout(result).await
    }

    /// Shut down or retire the owned local Trino JVM and report whether the run
    /// remained timeout-free.
    pub async fn finish(&self) -> Result<()> {
        if let Some(mut owner) = self.owner.lock().await.take() {
            if self.is_timed_out() {
                owner.retire_after_timeout();
            } else {
                owner.shutdown();
            }
        }
        self.ensure_usable()
    }
}

#[derive(Debug)]
struct TrinoValueType {
    column_type: DFColumnType,
    raw_type: String,
    binary_float_precision: Option<BinaryFloatPrecision>,
}

impl TrinoValueType {
    fn new(trino_type: &str) -> Self {
        Self {
            column_type: map_trino_type(trino_type),
            raw_type: trino_type.to_owned(),
            binary_float_precision: match trino_type.to_ascii_uppercase().as_str() {
                "DOUBLE" => Some(BinaryFloatPrecision::Float64),
                "REAL" => Some(BinaryFloatPrecision::Float32),
                _ => None,
            },
        }
    }
}

fn map_trino_type(trino_type: &str) -> DFColumnType {
    use DFColumnType::*;
    let upper = trino_type.to_uppercase();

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

/// [`sqllogictest::AsyncDB`] connection executing statements against Trino's
/// `/v1/statement` API inside a caller-chosen `memory.<schema>` namespace.
pub struct TrinoSltDb {
    client: reqwest::Client,
    endpoint: TrinoEndpoint,
    schema_name: String,
    query_timeout: Duration,
    lifecycle: Arc<TrinoRun>,
    workspace_root: Option<PathBuf>,
    on_query: Option<Box<dyn FnMut() + Send>>,
}

impl TrinoSltDb {
    /// Connect to `lifecycle` and select `memory.<schema_name>` for this session.
    pub async fn connect(
        schema_name: String,
        query_timeout: Duration,
        lifecycle: Arc<TrinoRun>,
    ) -> Result<Self> {
        lifecycle.ensure_usable()?;
        let client = http_client(30)?;
        let use_schema_sql =
            format!("USE memory.{}", quote_trino_identifier(&schema_name));
        let result = execute_trino_statement(
            &client,
            lifecycle.endpoint().as_str(),
            &use_schema_sql,
            &schema_name,
        )
        .await;
        lifecycle.retire_on_timeout(result).await?;
        lifecycle.ensure_usable()?;
        Ok(Self::from_parts(
            client,
            schema_name,
            query_timeout,
            lifecycle,
        ))
    }

    fn from_parts(
        client: reqwest::Client,
        schema_name: String,
        query_timeout: Duration,
        lifecycle: Arc<TrinoRun>,
    ) -> Self {
        let endpoint = lifecycle.endpoint().clone();
        Self {
            client,
            endpoint,
            schema_name,
            query_timeout,
            lifecycle,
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

    fn convert_value(v: &JsonValue, value_type: &TrinoValueType) -> String {
        format_trino_json_value(v, Some(&value_type.raw_type))
    }
}

#[async_trait]
impl AsyncDB for TrinoSltDb {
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
                self.lifecycle.mark_timed_out();
                if let Some(uri) = current_uri.take()
                    && let Err(cancel_err) = self
                        .client
                        .delete(uri)
                        .headers(create_trino_headers(&self.schema_name, None))
                        .timeout(Duration::from_secs(2))
                        .send()
                        .await
                        .and_then(reqwest::Response::error_for_status)
                {
                    eprintln!("Failed to request Trino cancellation: {cancel_err}");
                }
                Err(self.lifecycle.retire(error).await)
            }
            result => {
                self.lifecycle.ensure_usable()?;
                result
            }
        };
        let (col_types, rows, saw_columns) = result?;

        if let Some(callback) = &mut self.on_query {
            callback();
        }

        if saw_columns {
            let (types, precision): (Vec<_>, Vec<_>) = col_types
                .into_iter()
                .map(|ty| (ty.column_type, ty.binary_float_precision))
                .unzip();
            let rows = normalize_rows_with_precision(
                &types,
                rows,
                precision,
                self.workspace_root.as_deref(),
            );
            Ok(DBOutput::Rows { types, rows })
        } else {
            Ok(DBOutput::StatementComplete(0))
        }
    }

    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }

    async fn shutdown(&mut self) {}
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::time::Duration;

    use crate::compare::normalize::{format_trino_interval, normalize_number};
    use crate::slt::{SltFileMode, run_slt_file, wildcard_column_validator};
    use datafusion::common::DataFusionError;
    use sqllogictest::{AsyncDB, DBOutput};

    use super::{
        BinaryFloatPrecision, TrinoEndpoint, TrinoRun, TrinoSltDb, TrinoValueType,
    };

    #[tokio::test]
    async fn timed_out_suite_rejects_new_connections_and_cannot_finish_as_success() {
        let lifecycle = Arc::new(TrinoRun::from_endpoint(
            TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
        ));
        let error = lifecycle
            .retire(DataFusionError::Execution("query timed out".into()))
            .await;
        assert!(error.to_string().contains("query timed out"));
        let connection = TrinoSltDb::connect(
            "test".into(),
            Duration::from_secs(1),
            Arc::clone(&lifecycle),
        )
        .await
        .err()
        .expect("timed-out suite must reject new connections");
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
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("query.slt");
        std::fs::write(&path, original).unwrap();
        let lifecycle = Arc::new(TrinoRun::from_endpoint(
            TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
        ));
        lifecycle.mark_timed_out();
        let error = run_slt_file(
            path.clone(),
            SltFileMode::Complete,
            sqllogictest::default_validator,
            wildcard_column_validator,
            move || {
                let lifecycle = Arc::clone(&lifecycle);
                async move {
                    TrinoSltDb::connect("test".into(), Duration::from_secs(1), lifecycle)
                        .await
                }
            },
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("suite stopped after a timeout"),
            "{error}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), original.as_bytes());
    }

    #[tokio::test]
    async fn in_flight_sibling_aborts_after_trino_timeout_retirement() {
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
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(file_name);
            std::fs::write(&path, original).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = TrinoEndpoint::try_new(format!(
                "http://{}",
                listener.local_addr().unwrap()
            ))
            .unwrap();
            let lifecycle = Arc::new(TrinoRun::from_endpoint(endpoint));

            let server_lifecycle = Arc::clone(&lifecycle);
            let server = std::thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket);
                let mut length = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(reader.read_line(&mut line).unwrap(), 0);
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
                    reader.read_exact(&mut body).unwrap();
                }
                server_lifecycle.mark_timed_out();
                if send_ok_response {
                    let body =
                        r#"{"columns":[{"name":"v","type":"integer"}],"data":[[2]]}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    reader.get_mut().write_all(response.as_bytes()).unwrap();
                }
            });

            let mode = if complete {
                SltFileMode::Complete
            } else {
                SltFileMode::Check
            };
            let sibling = run_slt_file(
                path.clone(),
                mode,
                sqllogictest::default_validator,
                wildcard_column_validator,
                move || {
                    let lifecycle = Arc::clone(&lifecycle);
                    async move {
                        Ok::<_, DataFusionError>(TrinoSltDb::from_parts(
                            super::http_client(5)?,
                            "test_schema".to_string(),
                            Duration::from_secs(5),
                            lifecycle,
                        ))
                    }
                },
            );

            let result = tokio::time::timeout(Duration::from_secs(5), sibling)
                .await
                .unwrap();
            server.join().unwrap();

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
    async fn trino_run_sends_query_max_run_time_session_header() {
        let cases = [
            (Duration::from_secs(7), "query_max_run_time=7s"),
            (Duration::from_millis(1500), "query_max_run_time=1500ms"),
        ];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint =
            TrinoEndpoint::try_new(format!("http://{}", listener.local_addr().unwrap()))
                .unwrap();
        let lifecycle = Arc::new(TrinoRun::from_endpoint(endpoint));

        let server = std::thread::spawn(move || {
            let body = r#"{"columns":[{"name":"v","type":"integer"}],"data":[[1]]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            for (_, expected_session) in cases {
                let (socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket);
                let mut request_line = String::new();
                assert_ne!(reader.read_line(&mut request_line).unwrap(), 0);
                assert!(
                    request_line.starts_with("POST /v1/statement "),
                    "{request_line:?}"
                );

                let mut length = None;
                let mut schema = None;
                let mut session = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(reader.read_line(&mut line).unwrap(), 0);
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
                reader.read_exact(&mut req_body).unwrap();
                assert_eq!(schema.as_deref(), Some("test_schema"));
                assert_eq!(session.as_deref(), Some(expected_session));
                assert_eq!(String::from_utf8(req_body).unwrap(), "SELECT 1");

                reader.get_mut().write_all(response.as_bytes()).unwrap();
            }
        });

        for (query_timeout, _) in cases {
            let mut trino = TrinoSltDb::from_parts(
                super::http_client(5).unwrap(),
                "test_schema".to_string(),
                query_timeout,
                Arc::clone(&lifecycle),
            );
            let DBOutput::Rows { types, rows } = trino.run("SELECT 1;").await.unwrap()
            else {
                panic!("expected query rows");
            };
            assert_eq!(types, vec![datafusion_sqllogictest::DFColumnType::Integer]);
            assert_eq!(rows, vec![vec!["1".to_string()]]);
        }
        server.join().unwrap();
    }

    #[test]
    fn trino_type_and_value_conversions_are_exact() {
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
                TrinoSltDb::convert_value(&value, &TrinoValueType::new("bigint")),
                expected
            );
        }

        for name in [
            "timestamp",
            "timestamp(3)",
            "timestamp(6)",
            "timestamp with time zone",
            "timestamp(3) with time zone",
            "TIMESTAMP(6) WITH TIME ZONE",
        ] {
            assert_eq!(
                TrinoValueType::new(name).column_type,
                datafusion_sqllogictest::DFColumnType::Timestamp,
                "{name}"
            );
        }

        let interval = serde_json::json!("34 00:00:00.123");
        for name in [
            "varchar(64)",
            "char(64)",
            "json",
            "timestamp(3)",
            "interval year to month",
        ] {
            assert_eq!(
                TrinoSltDb::convert_value(&interval, &TrinoValueType::new(name)),
                "34 00:00:00.123",
                "{name}"
            );
        }
        assert_eq!(
            TrinoSltDb::convert_value(
                &interval,
                &TrinoValueType::new("interval day to second")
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
            let value_type = TrinoValueType::new(name);
            let actual = TrinoSltDb::convert_value(&value, &value_type);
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
            TrinoValueType::new("decimal(38,18)").binary_float_precision,
            None
        );
        assert_eq!(
            TrinoValueType::new("DOUBLE").binary_float_precision,
            Some(BinaryFloatPrecision::Float64)
        );
        assert_eq!(
            TrinoValueType::new("real").binary_float_precision,
            Some(BinaryFloatPrecision::Float32)
        );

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
            assert_eq!(format_trino_interval(value).as_deref(), Some(expected));
        }
        for bad in [
            "1 02:03:04",
            "1 24:00:00.000",
            "1 00:60:00.000",
            "1 00:00:60.000",
            "1 02:03:04.12x",
            "1 02:03:04.125 suffix",
            "1 -2:03:04.125",
        ] {
            assert_eq!(format_trino_interval(bad), None, "{bad}");
        }
    }
}
