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

//! Sends statements through Trino's paginated `/v1/statement` HTTP API.

use std::fmt;
use std::time::{Duration, Instant};

use datafusion::common::{DataFusionError, Result};
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::Value as JsonValue;

use crate::compare::{
    CellKind, EngineQueryResult, MaterializedRows, append_trino_json_rows,
    trino_type_to_cell_kind,
};

// Trino's StandardErrorCode values.
const EXCEEDED_TIME_LIMIT_CODE: i32 = 131_075;
const OPTIMIZER_TIMEOUT_CODE: i32 = 65_556;

/// Quote one Trino SQL identifier, including reserved words and embedded quotes.
pub fn quote_trino_identifier(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}

/// Whether a server, local query timer, or HTTP client reported a deadline.
/// Memory/other resource limits retain their original error classification.
pub fn is_trino_timeout(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(error) = current {
        if error.is::<tokio::time::error::Elapsed>()
            || error
                .downcast_ref::<reqwest::Error>()
                .is_some_and(reqwest::Error::is_timeout)
            || error.downcast_ref::<TrinoError>().is_some_and(|error| {
                matches!(
                    error.error_code,
                    Some(EXCEEDED_TIME_LIMIT_CODE | OPTIMIZER_TIMEOUT_CODE)
                ) || matches!(
                    error.error_name.as_deref(),
                    Some("EXCEEDED_TIME_LIMIT" | "OPTIMIZER_TIMEOUT")
                )
            })
        {
            return true;
        }
        current = error.source();
    }
    false
}

// -------------------------------------------------------------------------
// Response Types
// -------------------------------------------------------------------------

/// One page returned by Trino's `/v1/statement` HTTP API.
#[derive(Deserialize, Debug, Clone)]
pub struct TrinoResponse {
    #[serde(rename = "nextUri")]
    pub next_uri: Option<String>,
    #[serde(default)]
    pub data: Option<Vec<Vec<JsonValue>>>,
    #[serde(default)]
    pub columns: Option<Vec<TrinoColumn>>,
    #[serde(default)]
    pub error: Option<TrinoError>,
}

/// Column metadata returned by Trino.
#[derive(Deserialize, Debug, Clone)]
pub struct TrinoColumn {
    pub name: String,
    #[serde(rename = "type")]
    pub r#type: String,
}

/// Error payload returned by Trino.
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct TrinoError {
    pub message: String,
    pub error_code: Option<i32>,
    pub error_name: Option<String>,
}

impl fmt::Display for TrinoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Trino error: {}", self.message)
    }
}

impl std::error::Error for TrinoError {}

// -------------------------------------------------------------------------
// Client Utilities
// -------------------------------------------------------------------------

/// Default timeout for HTTP requests to Trino (in seconds).
const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 60;

/// Create an HTTP client with proxy discovery disabled and the given request
/// timeout in seconds.
///
/// Proxy discovery is deliberately bypassed so local and explicitly supplied
/// endpoints use the same request path.
pub fn http_client(timeout_secs: u64) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .map_err(|e| DataFusionError::External(Box::new(e)))
}

/// Create an HTTP client with the default 60-second timeout.
pub fn http_client_default() -> Result<reqwest::Client> {
    http_client(DEFAULT_HTTP_TIMEOUT_SECS)
}

/// Create headers for the `memory` catalog, the requested schema, and the
/// `datafusion` user.
///
/// A schema that cannot be encoded as an HTTP header falls back to `default`.
/// When `timeout` is present, the `query_max_run_time` session value uses whole
/// seconds when exact, otherwise nonzero milliseconds; zero is clamped to
/// `1ms`.
pub fn create_trino_headers(schema: &str, timeout: Option<Duration>) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/plain"));
    headers.insert("X-Trino-User", HeaderValue::from_static("datafusion"));
    headers.insert("X-Trino-Catalog", HeaderValue::from_static("memory"));
    headers.insert(
        "X-Trino-Schema",
        HeaderValue::from_str(schema)
            .unwrap_or_else(|_| HeaderValue::from_static("default")),
    );
    headers.insert(
        "X-Trino-Client-Capabilities",
        HeaderValue::from_static("PARAMETRIC_DATETIME"),
    );

    if let Some(t) = timeout {
        let session_value = format!("query_max_run_time={}", trino_duration_literal(t));
        if let Ok(val) = HeaderValue::from_str(&session_value) {
            headers.insert("X-Trino-Session", val);
        }
    }

    headers
}

fn trino_duration_literal(timeout: Duration) -> String {
    let millis = timeout.as_millis();
    if millis == 0 {
        "1ms".to_string()
    } else if millis.is_multiple_of(1000) {
        format!("{}s", millis / 1000)
    } else {
        format!("{millis}ms")
    }
}

/// Return the number of rows carried by one Trino response page.
pub fn trino_page_row_count(page: &TrinoResponse) -> usize {
    page.data.as_ref().map_or(0, Vec::len)
}

/// Accumulates columns, cell kinds, and rendered rows across paginated Trino
/// `/v1/statement` responses, deferring rendering if early pages arrive before
/// column metadata.
#[derive(Debug, Default)]
pub struct TrinoCollectedRows {
    /// Materialized cell text and per-cell [`CellKind`]s.
    pub materialized: MaterializedRows,
    /// Column names in query projection order.
    pub columns: Vec<String>,
    /// Per-column [`CellKind`] derived from Trino's declared SQL types.
    pub column_kinds: Vec<CellKind>,
    /// Raw Trino SQL type strings for each column.
    pub column_types: Vec<String>,
    pending_rows: Vec<Vec<JsonValue>>,
}

impl TrinoCollectedRows {
    /// Drain columns and rows from one Trino response page into `self`.
    pub fn collect_page(&mut self, page: &mut TrinoResponse) {
        if self.columns.is_empty()
            && let Some(columns) = page.columns.take()
        {
            for column in columns {
                self.columns.push(column.name);
                self.column_kinds
                    .push(trino_type_to_cell_kind(&column.r#type));
                self.column_types.push(column.r#type);
            }
        }

        let data = page.data.take().into_iter().flatten();
        if self.columns.is_empty() && page.next_uri.is_some() {
            self.pending_rows.extend(data);
            return;
        }

        let pending = std::mem::take(&mut self.pending_rows);
        append_trino_json_rows(
            &mut self.materialized,
            pending.into_iter().chain(data),
            &self.column_kinds,
            &self.column_types,
        );
    }
}

/// Convert a single JSON cell from Trino's `/v1/statement` payload into the
/// canonical `Option<String>` representation used by [`EngineQueryResult`].
pub fn json_cell_to_string(v: JsonValue) -> Option<String> {
    crate::compare::normalize::format_trino_json_cell(&v, None)
}

/// Execute one SQL query against Trino and drain all pages into an
/// [`EngineQueryResult`] with end-to-end wall time.
pub async fn execute_trino_query(
    client: &reqwest::Client,
    base_url: &str,
    sql: &str,
    schema: &str,
    timeout: Option<Duration>,
) -> Result<EngineQueryResult> {
    let started = Instant::now();
    let mut columns: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<Option<String>>> = Vec::new();
    let headers = create_trino_headers(schema, timeout);
    walk_trino_statement_pages(client, base_url, sql, headers, |page| {
        if columns.is_empty()
            && let Some(cols) = page.columns.as_ref()
        {
            columns = cols.iter().map(|c| c.name.clone()).collect();
        }
        if let Some(data) = page.data.take() {
            for row in data {
                rows.push(row.into_iter().map(json_cell_to_string).collect());
            }
        }
        Ok(())
    })
    .await?;
    Ok(EngineQueryResult {
        columns,
        rows,
        elapsed: started.elapsed(),
    })
}

/// Post a statement to `/v1/statement`, follow every `nextUri`, and return the
/// final response.
///
/// Non-success HTTP statuses and Trino response errors become
/// [`DataFusionError`] values. SQL normalization, including removal of a
/// trailing semicolon when required, belongs to the caller.
pub async fn execute_trino_statement(
    client: &reqwest::Client,
    base_url: &str,
    sql: &str,
    schema: &str,
) -> Result<TrinoResponse> {
    walk_trino_statement_pages(
        client,
        base_url,
        sql,
        create_trino_headers(schema, None),
        |_| Ok(()),
    )
    .await
}

/// Submit a Trino statement and invoke `on_page` for each response page.
///
/// The callback runs before Trino errors are surfaced and before the next page
/// is fetched, which lets callers inspect or drain page-local data and observe
/// the current `nextUri`.
pub async fn walk_trino_statement_pages<F>(
    client: &reqwest::Client,
    base_url: &str,
    sql: &str,
    headers: HeaderMap,
    on_page: F,
) -> Result<TrinoResponse>
where
    F: FnMut(&mut TrinoResponse) -> Result<()>,
{
    let resp = client
        .post(format!("{base_url}/v1/statement"))
        .headers(headers)
        .body(sql.to_owned())
        .send()
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
    let resp = decode_trino_response(resp).await?;
    walk_trino_response_pages(client, resp, on_page).await
}

async fn decode_trino_response(resp: reqwest::Response) -> Result<TrinoResponse> {
    if !resp.status().is_success() {
        return Err(DataFusionError::Execution(format!(
            "Trino returned status {}",
            resp.status()
        )));
    }

    resp.json::<TrinoResponse>()
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))
}

async fn fetch_trino_response_page(
    client: &reqwest::Client,
    next_uri: &str,
) -> Result<TrinoResponse> {
    let resp = client
        .get(next_uri)
        .send()
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

    decode_trino_response(resp).await
}

async fn walk_trino_response_pages<F>(
    client: &reqwest::Client,
    mut resp: TrinoResponse,
    mut on_page: F,
) -> Result<TrinoResponse>
where
    F: FnMut(&mut TrinoResponse) -> Result<()>,
{
    loop {
        on_page(&mut resp)?;

        if let Some(error) = resp.error.take() {
            return Err(DataFusionError::External(Box::new(error)));
        }

        let Some(next) = resp.next_uri.take() else {
            break;
        };

        resp = fetch_trino_response_page(client, &next).await?;
    }

    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trino_timeout_headers_preserve_duration_classes() {
        for (duration, expected) in [
            (Duration::ZERO, "query_max_run_time=1ms"),
            (Duration::from_secs(2), "query_max_run_time=2s"),
            (Duration::from_millis(500), "query_max_run_time=500ms"),
        ] {
            let headers = create_trino_headers("test", Some(duration));
            assert_eq!(
                headers.get("X-Trino-Session").unwrap().to_str().unwrap(),
                expected
            );
            assert_eq!(
                headers
                    .get("X-Trino-Client-Capabilities")
                    .unwrap()
                    .to_str()
                    .unwrap(),
                "PARAMETRIC_DATETIME"
            );
        }
    }

    #[test]
    fn quote_identifier_doubles_embedded_quotes() {
        assert_eq!(quote_trino_identifier("plain"), "\"plain\"");
        assert_eq!(quote_trino_identifier("a\"b"), "\"a\"\"b\"");
    }

    #[tokio::test]
    async fn response_page_walker_allows_callback_to_take_data() {
        let client = reqwest::Client::new();
        let response = TrinoResponse {
            next_uri: None,
            data: Some(vec![vec![json!("a")]]),
            columns: None,
            error: None,
        };
        let mut rows = Vec::new();

        let final_response = walk_trino_response_pages(&client, response, |page| {
            rows.extend(page.data.take().unwrap_or_default());
            Ok(())
        })
        .await
        .unwrap();

        assert_eq!(rows, vec![vec![json!("a")]]);
        assert!(final_response.data.is_none());
    }

    #[tokio::test]
    async fn error_pages_preserve_identity_and_distinguish_server_deadlines() {
        let client = reqwest::Client::new();
        for (message, error_code, error_name, timeout) in [
            (
                "Cannot cast 'timed out' to BIGINT",
                Some(9),
                Some("INVALID_CAST_ARGUMENT"),
                false,
            ),
            (
                "Query exceeded distributed memory limit of 6GB",
                Some(131_073),
                Some("EXCEEDED_GLOBAL_MEMORY_LIMIT"),
                false,
            ),
            (
                "Query exceeded the maximum execution time limit of 60.00s",
                Some(131_075),
                Some("EXCEEDED_TIME_LIMIT"),
                true,
            ),
            ("Query exceeded its deadline", Some(131_075), None, true),
            ("Query expired", None, Some("EXCEEDED_TIME_LIMIT"), true),
            (
                "The optimizer exhausted the time limit of 60s",
                Some(OPTIMIZER_TIMEOUT_CODE),
                Some("OPTIMIZER_TIMEOUT"),
                true,
            ),
            ("Query exceeded the maximum time limit", None, None, false),
        ] {
            let response = serde_json::from_value(json!({
                "error": {
                    "message": message,
                    "errorCode": error_code,
                    "errorName": error_name,
                }
            }))
            .unwrap();
            let error = walk_trino_response_pages(&client, response, |_| Ok(()))
                .await
                .unwrap_err();
            let server_error = std::error::Error::source(&error)
                .unwrap()
                .downcast_ref::<TrinoError>()
                .unwrap();
            assert_eq!(server_error.message, message);
            assert_eq!(server_error.error_code, error_code);
            assert_eq!(server_error.error_name.as_deref(), error_name);
            assert!(error.to_string().contains(message));
            let wrapped =
                DataFusionError::Context("statement failed".into(), Box::new(error));
            assert_eq!(is_trino_timeout(&wrapped), timeout, "{message}");
        }
    }

    #[tokio::test]
    async fn http_request_deadline_preserves_reqwest_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(20))
            .build()
            .unwrap();
        let error = execute_trino_statement(&client, &url, "SELECT 1", "default")
            .await
            .unwrap_err();
        assert!(is_trino_timeout(&error));
    }

    #[test]
    fn trino_collected_rows_handles_earlier_and_delayed_column_metadata() {
        let page = |columns, data, has_next: bool| TrinoResponse {
            next_uri: has_next.then(|| "next-page".into()),
            data,
            columns,
            error: None,
        };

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
        for (mut p, expected_len) in [
            (page(None, Some(vec![]), true), 0),
            (page(Some(columns), None, true), 0),
            (
                page(None, Some(vec![vec![json!("1.2300"), json!("001")]]), true),
                1,
            ),
            (
                page(None, Some(vec![vec![json!(null), json!("1.2300")]]), false),
                2,
            ),
        ] {
            collected.collect_page(&mut p);
            assert_eq!(collected.materialized.0.len(), expected_len);
        }
        let col_kinds = [CellKind::Decimal { scale: 4 }, CellKind::Text];
        assert_eq!(collected.columns, ["amount", "label"]);
        assert_eq!(collected.column_kinds, col_kinds);
        assert_eq!(
            collected.materialized.0,
            [vec!["1.23", "001"], vec!["NULL", "1.2300"]]
        );
        assert_eq!(
            collected.materialized.1,
            [col_kinds.to_vec(), vec![CellKind::Null, CellKind::Text]]
        );

        let delayed_cols = vec![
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
        let mut delayed = TrinoCollectedRows::default();
        let mut total_rows = 0;
        for (mut p, count) in [
            (page(None, None, true), 0),
            (page(None, Some(vec![]), true), 0),
            (
                page(
                    None,
                    Some(vec![
                        vec![json!(1), json!("early"), json!(1.25)],
                        vec![json!(2), json!("middle"), json!(2.5)],
                    ]),
                    true,
                ),
                2,
            ),
            (
                page(
                    Some(delayed_cols),
                    Some(vec![vec![json!(3), json!("late"), json!(3.5)]]),
                    false,
                ),
                3,
            ),
        ] {
            total_rows += trino_page_row_count(&p);
            delayed.collect_page(&mut p);
            assert_eq!(total_rows, count);
            assert!(p.data.is_none());
        }
        assert_eq!(delayed.columns, ["amount", "label", "ratio"]);
        assert_eq!(
            delayed.materialized.0,
            [
                vec!["1", "early", "1.25"],
                vec!["2", "middle", "2.5"],
                vec!["3", "late", "3.5"]
            ]
        );
    }
}
