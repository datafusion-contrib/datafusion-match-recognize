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

//! Trino engine construction, setup, and result collection.

use super::*;

async fn with_client_timeout<T, Fut>(timeout: Option<Duration>, future: Fut) -> Result<T>
where
    Fut: Future<Output = Result<T>>,
{
    if let Some(duration) = timeout {
        tokio::time::timeout(duration, future)
            .await
            .with_context(|| {
                format!("query timed out after {:.3}s", duration.as_secs_f64())
            })?
    } else {
        future.await
    }
}

pub struct TrinoEngine {
    client: Option<reqwest::Client>,
    endpoint: TrinoEndpoint,
    schema_name: String,
    timed_out: std::sync::atomic::AtomicBool,
    next_uri: std::sync::Mutex<Option<String>>,
}

#[derive(Debug, Default)]
struct TrinoCollectedRows {
    materialized: MaterializedRows,
    columns: Vec<String>,
    column_kinds: Vec<CellKind>,
    column_types: Vec<String>,
    pending_rows: Vec<Vec<JsonValue>>,
}

fn add_trino_page_row_count(total_rows: &mut usize, page: &TrinoResponse) {
    *total_rows += page.data.as_ref().map_or(0, Vec::len);
}

fn collect_trino_page_rows(collected: &mut TrinoCollectedRows, page: &mut TrinoResponse) {
    if collected.columns.is_empty()
        && let Some(columns) = page.columns.take()
    {
        for column in columns {
            collected.columns.push(column.name);
            collected
                .column_kinds
                .push(trino_type_to_cell_kind(&column.r#type));
            collected.column_types.push(column.r#type);
        }
    }

    let data = page.data.take().into_iter().flatten();
    // Trino sends columns with data. If a mock sends rows early, wait for its
    // metadata or the final page to preserve column-based rendering.
    if collected.columns.is_empty() && page.next_uri.is_some() {
        collected.pending_rows.extend(data);
        return;
    }

    let pending = std::mem::take(&mut collected.pending_rows);
    append_json_rows(
        &mut collected.materialized,
        pending.into_iter().chain(data),
        &collected.column_kinds,
        &collected.column_types,
    );
}

impl TrinoEngine {
    /// Create a TrinoEngine with an explicit endpoint and schema name.
    pub fn with_config(schema_name: String, endpoint: TrinoEndpoint) -> Self {
        Self {
            client: None,
            endpoint,
            schema_name,
            timed_out: std::sync::atomic::AtomicBool::new(false),
            next_uri: std::sync::Mutex::new(None),
        }
    }

    pub(super) fn requires_retirement(&self) -> bool {
        self.timed_out.load(std::sync::atomic::Ordering::Acquire)
    }

    fn ensure_usable(&self) -> Result<()> {
        anyhow::ensure!(
            !self.requires_retirement(),
            "Trino timed out and cannot be reused: cancellation does not prove its workers exited. Restart the server and rerun in a fresh command"
        );
        Ok(())
    }

    fn remember_next_uri(&self, page: &TrinoResponse) {
        if let Some(uri) = &page.next_uri {
            *self.next_uri.lock().expect("Trino URI lock poisoned") = Some(uri.clone());
        }
    }

    async fn timeout_result(&self, query_name: Option<&str>) -> QueryResult {
        self.timed_out
            .store(true, std::sync::atomic::Ordering::Release);
        let next = self
            .next_uri
            .lock()
            .expect("Trino URI lock poisoned")
            .take();
        if let Some(uri) = next
            && let Some(client) = &self.client
        {
            // DELETE requests cancellation. Only retiring the managed process
            // establishes that noncooperative matcher workers actually stopped.
            let _ = client
                .delete(uri)
                .headers(create_trino_headers(&self.schema_name, None))
                .timeout(Duration::from_secs(2))
                .send()
                .await;
        }
        eprintln!(
            "Trino timed out; stopping further use and retiring the managed server even with --keep-trino"
        );
        QueryResult::new(Duration::MAX).with_query_name(query_name)
    }

    /// Check if an error is a Trino timeout error (query exceeded time limit)
    fn is_timeout_error(e: &anyhow::Error) -> bool {
        match_recognize_test_utils::trino_support::client::is_trino_timeout(e.as_ref())
    }

    async fn execute_statement(&self, sql: &str) -> Result<TrinoResponse> {
        self.ensure_usable()?;
        let client = self.client.as_ref().expect("Client not initialized");
        let result = execute_trino_statement(
            client,
            self.endpoint.as_str(),
            sql,
            &self.schema_name,
        )
        .await
        .map_err(anyhow::Error::from);
        if result.as_ref().is_err_and(Self::is_timeout_error) {
            self.timed_out
                .store(true, std::sync::atomic::Ordering::Release);
        }
        result
    }

    /// Execute a statement with a server-side timeout and visit each response page.
    async fn execute_with_pages(
        &self,
        sql: &str,
        timeout: Option<Duration>,
        mut on_page: impl FnMut(&mut TrinoResponse),
    ) -> Result<()> {
        let client = self.client.as_ref().expect("Client not initialized");
        let headers = create_trino_headers(&self.schema_name, timeout);

        // Strip trailing semicolons - Trino REST API doesn't accept them
        let sql_clean = sql.trim().trim_end_matches(';');

        with_client_timeout(timeout, async {
            walk_trino_statement_pages(
                client,
                self.endpoint.as_str(),
                sql_clean,
                headers,
                |page| {
                    self.remember_next_uri(page);
                    on_page(page);
                    Ok(())
                },
            )
            .await?;
            Ok(())
        })
        .await
    }

    async fn execute_and_count_rows(
        &self,
        sql: &str,
        timeout: Option<Duration>,
    ) -> Result<usize> {
        let mut total_rows = 0usize;
        self.execute_with_pages(sql, timeout, |page| {
            add_trino_page_row_count(&mut total_rows, page);
        })
        .await?;
        Ok(total_rows)
    }
}

impl TrinoEngine {
    pub(super) async fn setup(
        &mut self,
        dataset: TpcDataset,
        scale_factor: f64,
    ) -> Result<()> {
        self.client = Some(http_client(300)?);

        // Load the selected dataset tables into Trino memory for fair
        // comparison with DataFusion. This reuses the same shared setup path as
        // the Trino SQL test harness instead of calling per-table helpers here.
        print!("  Loading {} data into memory...", dataset.label());
        io::stdout().flush().ok();
        let load_start = Instant::now();

        if let Err(error) = setup_trino_dataset_tables(
            dataset,
            self.endpoint.as_str(),
            &self.schema_name,
            scale_factor,
        )
        .await
        {
            let error = anyhow::Error::from(error);
            if Self::is_timeout_error(&error) {
                self.timed_out
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            return Err(error);
        }
        println!(" done ({:.2}s)", load_start.elapsed().as_secs_f64());

        Ok(())
    }

    pub(super) async fn execute_query(
        &self,
        sql: &str,
        format: OutputFormat,
        query_name: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> Result<QueryResult> {
        self.ensure_usable()?;
        self.next_uri
            .lock()
            .expect("Trino URI lock poisoned")
            .take();
        let result: Result<QueryResult> = async {
            match format {
                OutputFormat::Benchmark => {
                    // Benchmark mode: count rows only (optimized)
                    let start = Instant::now();
                    let row_count = self.execute_and_count_rows(sql, timeout).await?;
                    let elapsed = start.elapsed();
                    Ok(QueryResult::new(elapsed)
                        .with_query_name(query_name)
                        .with_row_count(row_count))
                }
                OutputFormat::FullData => {
                    let start = Instant::now();
                    let mut collected = TrinoCollectedRows::default();
                    self.execute_with_pages(sql, timeout, |page| {
                        collect_trino_page_rows(&mut collected, page);
                    })
                    .await?;
                    let TrinoCollectedRows {
                        materialized: (rows, cell_kinds),
                        columns,
                        column_kinds,
                        ..
                    } = collected;
                    let elapsed = start.elapsed();

                    let row_count = rows.len();
                    Ok(QueryResult::new(elapsed)
                        .with_query_name(query_name)
                        .with_row_count(row_count)
                        .with_columns(columns)
                        .with_column_kinds(column_kinds)
                        .with_cell_kinds(cell_kinds)
                        .with_rows(rows))
                }
                OutputFormat::Explain { analyze, options } => {
                    anyhow::ensure!(
                        !options.uses_native_options(),
                        "PGJSON and native metric selection require DataFusion or Substrait; Trino supports text EXPLAIN only"
                    );
                    let explain_prefix = if analyze {
                        "EXPLAIN ANALYZE"
                    } else {
                        "EXPLAIN"
                    };
                    let explain_sql =
                        format!("{} {}", explain_prefix, sql.trim().trim_end_matches(';'));
                    let start = Instant::now();
                    let mut output = String::new();
                    self.execute_with_pages(&explain_sql, timeout, |page| {
                        for row in page.data.take().into_iter().flatten() {
                            if let Some(first_col) = row.first() {
                                match first_col {
                                    JsonValue::String(s) => output.push_str(s),
                                    other => output.push_str(&other.to_string()),
                                }
                                output.push('\n');
                            }
                        }
                    })
                    .await?;

                    Ok(QueryResult::new(start.elapsed())
                        .with_query_name(query_name)
                        .with_explain_output(output))
                }
            }
        }
        .await;

        // Server cancellation is cooperative; a timed-out endpoint cannot be
        // reused until its managed process has been retired.
        match result {
            Err(e) if Self::is_timeout_error(&e) => {
                Ok(self.timeout_result(query_name).await)
            }
            result => result,
        }
    }

    pub(super) fn engine_name(&self) -> &str {
        "Trino"
    }

    pub(super) async fn cleanup(&mut self) {
        // Drop schema
        if self.client.is_some() && !self.requires_retirement() {
            let drop_schema_sql = format!(
                "DROP SCHEMA IF EXISTS memory.{} CASCADE",
                quote_trino_identifier(&self.schema_name)
            );
            let _ = self.execute_statement(&drop_schema_sql).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use match_recognize_test_utils::trino_support::TrinoColumn;
    use serde_json::json;

    fn response_page(
        columns: Option<Vec<TrinoColumn>>,
        data: Option<Vec<Vec<JsonValue>>>,
    ) -> TrinoResponse {
        TrinoResponse {
            next_uri: None,
            data,
            columns,
            error: None,
        }
    }

    #[test]
    fn materialized_rows_preserve_numeric_text() {
        let kinds = [
            CellKind::Text,
            CellKind::Text,
            CellKind::Decimal { scale: 4 },
            CellKind::ApproxNumber,
            CellKind::Bool,
            CellKind::Other,
        ];
        let mut materialized = MaterializedRows::default();
        append_json_rows(
            &mut materialized,
            vec![
                vec![
                    json!("001"),
                    json!("1.2300"),
                    json!("1.2300"),
                    json!(1.0),
                    json!(true),
                    json!("34 00:00:00.000"),
                ],
                vec![JsonValue::Null; kinds.len()],
            ],
            &kinds,
            &[],
        );
        let (rows, cell_kinds) = materialized;
        assert_eq!(
            rows,
            [
                vec!["001", "1.2300", "1.23", "1", "true", "34 00:00:00.000"],
                vec!["NULL"; kinds.len()]
            ]
        );
        assert_eq!(
            cell_kinds,
            [kinds.to_vec(), vec![CellKind::Null; kinds.len()]]
        );

        let typed_kinds = [CellKind::Other, CellKind::Other, CellKind::Other];
        let typed_types = vec![
            "interval day to second".to_string(),
            "timestamp(3)".to_string(),
            "timestamp(3) with time zone".to_string(),
        ];
        let mut materialized = MaterializedRows::default();
        append_json_rows(
            &mut materialized,
            vec![vec![
                json!("34 00:00:00.000"),
                json!("2024-01-01 00:00:00.000"),
                json!("2024-01-01 00:00:00.000 UTC"),
            ]],
            &typed_kinds,
            &typed_types,
        );
        assert_eq!(
            materialized.0,
            [vec![
                "34 days 0 hours 0 mins 0 secs",
                "2024-01-01T00:00:00",
                "2024-01-01 00:00:00.000 UTC",
            ]]
        );
    }

    #[test]
    fn trino_renders_each_data_page_with_columns_from_an_earlier_page() {
        let columns = vec![
            TrinoColumn {
                name: "amount".into(),
                r#type: "decimal(10,4)".into(),
            },
            TrinoColumn {
                name: "label".into(),
                r#type: "varchar".into(),
            },
        ];
        let mut collected = TrinoCollectedRows::default();
        for (mut page, rendered_count) in [
            (response_page(None, Some(vec![])), 0),
            (response_page(Some(columns), None), 0),
            (
                response_page(None, Some(vec![vec![json!("1.2300"), json!("001")]])),
                1,
            ),
            (
                response_page(None, Some(vec![vec![json!(null), json!("1.2300")]])),
                2,
            ),
        ] {
            if rendered_count < 2 {
                page.next_uri = Some("next-page".into());
            }
            collect_trino_page_rows(&mut collected, &mut page);
            assert_eq!(collected.materialized.0.len(), rendered_count);
        }
        let (rows, cell_kinds) = collected.materialized;
        let column_kinds = [CellKind::Decimal { scale: 4 }, CellKind::Text];
        assert_eq!(collected.columns, ["amount", "label"]);
        assert_eq!(collected.column_kinds, column_kinds);
        assert_eq!(rows, [vec!["1.23", "001"], vec!["NULL", "1.2300"]]);
        assert_eq!(
            cell_kinds,
            [column_kinds.to_vec(), vec![CellKind::Null, CellKind::Text]]
        );
    }

    #[test]
    fn trino_pages_preserve_delayed_schema_data_ownership_and_total_rows() {
        let columns = vec![
            TrinoColumn {
                name: "amount".into(),
                r#type: "decimal(10,2)".into(),
            },
            TrinoColumn {
                name: "label".into(),
                r#type: "varchar".into(),
            },
            TrinoColumn {
                name: "ratio".into(),
                r#type: "double".into(),
            },
        ];
        let mut collected = TrinoCollectedRows::default();
        let mut total_rows = 0;
        for (mut page, count) in [
            (response_page(None, None), 0),
            (response_page(None, Some(vec![])), 0),
            (
                response_page(
                    None,
                    Some(vec![
                        vec![json!(1), json!("early"), json!(1.25)],
                        vec![json!(2), json!("middle"), json!(2.5)],
                    ]),
                ),
                2,
            ),
            (
                response_page(
                    Some(columns),
                    Some(vec![vec![json!(3), json!("late"), json!(3.5)]]),
                ),
                3,
            ),
        ] {
            if count < 3 {
                page.next_uri = Some("next-page".into());
            }
            add_trino_page_row_count(&mut total_rows, &page);
            collect_trino_page_rows(&mut collected, &mut page);
            assert_eq!(total_rows, count);
            assert!(
                page.data.is_none(),
                "collector takes ownership of each page"
            );
        }
        assert_eq!(collected.columns, ["amount", "label", "ratio"]);
        assert_eq!(
            collected.column_kinds,
            [
                CellKind::Decimal { scale: 2 },
                CellKind::Text,
                CellKind::ApproxNumber
            ]
        );
        let (rows, cell_kinds) = collected.materialized;
        assert_eq!(
            rows,
            [
                vec!["1", "early", "1.25"],
                vec!["2", "middle", "2.5"],
                vec!["3", "late", "3.5"]
            ]
        );
        assert_eq!(cell_kinds, vec![collected.column_kinds; 3]);
    }

    #[test]
    fn trino_sessions_on_one_endpoint_own_distinct_sql_safe_schemas() {
        let mut context = crate::cli::shared::EngineSetupContext::from_common(
            &crate::cli::CommonArgs::default(),
        );
        context.trino_endpoint =
            Some(TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap());
        let mut schemas = std::collections::HashSet::new();
        for selector in ["trino@select", "trino@select", "trino@É"] {
            let spec = EngineSpec::parse(selector).unwrap();
            let Engine::Trino(engine) = context.create_engine_from_spec(&spec).unwrap()
            else {
                panic!("expected Trino profile");
            };
            let schema = engine.schema_name;
            assert!(schema.starts_with("matchtool_"), "{selector}: {schema}");
            assert!(
                schema.bytes().all(|byte| byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || byte == b'_'),
                "{selector}: {schema}"
            );
            assert!(schemas.insert(schema), "{selector} reused a schema");
        }
    }

    #[tokio::test]
    async fn local_query_timer_preserves_elapsed_error() {
        let error = with_client_timeout(
            Some(Duration::ZERO),
            std::future::pending::<Result<()>>(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.to_string(), "query timed out after 0.000s");
        assert!(
            error
                .downcast_ref::<tokio::time::error::Elapsed>()
                .is_some()
        );
        assert!(TrinoEngine::is_timeout_error(&error));
    }

    #[tokio::test]
    async fn only_deadline_pages_cancel_and_poison_all_output_modes() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        async fn run_scenario(format: OutputFormat) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let next = format!("{url}/v1/statement/query/1");
            let (cleanup_done_tx, cleanup_done_rx) = tokio::sync::oneshot::channel();
            let server = tokio::spawn(async move {
                let replies = [
                    json!({"error": {
                        "message": "Cannot cast 'timed out' to BIGINT",
                        "errorName": "INVALID_CAST_ARGUMENT",
                        "errorCode": 9,
                    }}).to_string(),
                    json!({"nextUri":next}).to_string(),
                    json!({"error": {
                        "message": "Query exceeded the maximum execution time limit of 60.00s",
                        "errorName": "EXCEEDED_TIME_LIMIT",
                        "errorCode": 131_075,
                    }}).to_string(),
                    String::new(),
                ];
                let mut requests = Vec::new();
                for body in replies {
                    let (stream, _) = listener.accept().await.unwrap();
                    let mut stream = BufReader::new(stream);
                    let mut line = String::new();
                    stream.read_line(&mut line).await.unwrap();
                    let mut request_line = line.split_whitespace();
                    let method = request_line.next().unwrap().to_owned();
                    let target = request_line.next().unwrap().to_owned();
                    requests.push((method, target));
                    let mut length = 0;
                    loop {
                        line.clear();
                        let read = stream.read_line(&mut line).await.unwrap();
                        assert_ne!(
                            read, 0,
                            "truncated HTTP request headers: expected a blank CRLF line"
                        );
                        if line == "\r\n" {
                            break;
                        }
                        if let Some(value) =
                            line.to_lowercase().strip_prefix("content-length:")
                        {
                            length = value.trim().parse().unwrap();
                        }
                    }
                    stream.read_exact(&mut vec![0; length]).await.unwrap();
                    let status = if body.is_empty() {
                        "204 No Content"
                    } else {
                        "200 OK"
                    };
                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream
                        .get_mut()
                        .write_all(response.as_bytes())
                        .await
                        .unwrap();
                }
                // Check for a pending connection even if cleanup has already returned.
                tokio::select! {
                    biased;
                    connection = listener.accept() => {
                        panic!("unexpected Trino connection after cancellation: {connection:?}");
                    }
                    done = cleanup_done_rx => done.unwrap(),
                }
                requests
            });
            let mut engine = TrinoEngine::with_config(
                "test".into(),
                TrinoEndpoint::try_new(url).unwrap(),
            );
            engine.client = Some(reqwest::Client::builder().no_proxy().build().unwrap());
            let error = engine
                .execute_query(
                    "SELECT CAST('timed out' AS BIGINT)",
                    format.clone(),
                    Some("invalid-cast"),
                    None,
                )
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("Cannot cast 'timed out' to BIGINT")
            );
            assert!(!engine.requires_retirement());

            let result = engine
                .execute_query("SELECT 1", format, Some("timeout-case"), None)
                .await
                .unwrap();
            assert!(result.is_timeout());
            assert_eq!(result.query_name.as_deref(), Some("timeout-case"));
            assert!(engine.requires_retirement());
            let error = engine
                .execute_query("SELECT 2", OutputFormat::Benchmark, None, None)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("cannot be reused"));
            engine.cleanup().await;
            let _ = cleanup_done_tx.send(());
            assert_eq!(
                server
                    .await
                    .unwrap()
                    .iter()
                    .map(|(method, target)| (method.as_str(), target.as_str()))
                    .collect::<Vec<_>>(),
                [
                    ("POST", "/v1/statement"),
                    ("POST", "/v1/statement"),
                    ("GET", "/v1/statement/query/1"),
                    ("DELETE", "/v1/statement/query/1"),
                ]
            );
        }

        for format in [
            OutputFormat::Benchmark,
            OutputFormat::FullData,
            OutputFormat::Explain {
                analyze: true,
                options: Default::default(),
            },
        ] {
            tokio::time::timeout(Duration::from_secs(5), run_scenario(format))
                .await
                .expect("mock Trino scenario timed out");
        }
    }
}
