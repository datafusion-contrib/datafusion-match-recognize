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

//! Parses SQL source snapshot leaf files into typed records.

use std::path::Path;

use super::{
    QueryOwnershipMetadata, SqlTestParseError, parse_case_id,
    parse_query_ownership_metadata,
};

/// The expected result of adapting one source-snapshot SQL statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceSnapshotExpectation {
    Output(String),
    ErrorContains(String),
}

impl SourceSnapshotExpectation {
    /// Render the expected text from the test_case without surrounding whitespace.
    pub fn render(&self) -> String {
        match self {
            Self::Output(output) => output.clone(),
            Self::ErrorContains(message) => format!("ERROR: {message}"),
        }
    }

    /// Return the expected error substring for an error snapshot.
    pub fn error_contains(&self) -> Option<&str> {
        match self {
            Self::Output(_) => None,
            Self::ErrorContains(message) => Some(message),
        }
    }
}

/// One typed source snapshot delimited by an optional `CASE_ID` marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSnapshotCase {
    pub case_id: Option<String>,
    pub metadata: QueryOwnershipMetadata,
    /// Header comments between `CASE_ID` and the SQL body, retained on update.
    pub header_lines: Vec<String>,
    pub sql: String,
    pub expectation: SourceSnapshotExpectation,
}

/// A source-snapshot leaf parsed into case-level records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSnapshotFile {
    pub cases: Vec<SourceSnapshotCase>,
}

/// Parse source-snapshot content into typed case records.
pub fn parse_source_snapshot_content(
    path: &Path,
    content: &str,
) -> Result<SourceSnapshotFile, SqlTestParseError> {
    let lines: Vec<String> = content.lines().map(str::to_string).collect();
    let case_positions: Vec<(usize, String)> = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| parse_case_id(line).map(|case_id| (index, case_id)))
        .collect();

    let mut cases = Vec::new();
    if case_positions.is_empty() {
        cases.push(parse_source_snapshot_case(path, None, &lines)?);
    } else {
        if lines[..case_positions[0].0]
            .iter()
            .any(|line| !line.trim().is_empty())
        {
            return Err(SqlTestParseError::new(format!(
                "Invalid source snapshot '{}': content before the first CASE_ID",
                path.display()
            )));
        }

        for (position, (case_start, case_id)) in case_positions.iter().enumerate() {
            let case_end = case_positions
                .get(position + 1)
                .map(|(index, _)| *index)
                .unwrap_or(lines.len());
            cases.push(parse_source_snapshot_case(
                path,
                Some(case_id.clone()),
                &lines[(case_start + 1)..case_end],
            )?);
        }
    }

    Ok(SourceSnapshotFile { cases })
}

fn parse_source_snapshot_case(
    path: &Path,
    case_id: Option<String>,
    lines: &[String],
) -> Result<SourceSnapshotCase, SqlTestParseError> {
    let separator = source_snapshot_separator(lines).ok_or_else(|| {
        snapshot_error(path, case_id.as_deref(), "missing '----' separator")
    })?;

    let sql_lines = &lines[..separator];
    let sql_start = source_snapshot_sql_start(sql_lines)
        .ok_or_else(|| snapshot_error(path, case_id.as_deref(), "missing SQL input"))?;
    let header_lines = sql_lines[..sql_start].to_vec();
    let metadata = parse_query_ownership_metadata(&header_lines)
        .map_err(|error| snapshot_error(path, case_id.as_deref(), error.to_string()))?;
    let sql = sql_lines[sql_start..].join("\n").trim().to_string();

    let expected = lines[(separator + 1)..].join("\n").trim().to_string();
    let expectation = if let Some(message) = expected
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("ERROR:"))
    {
        let message = message.trim();
        if message.is_empty() {
            return Err(snapshot_error(
                path,
                case_id.as_deref(),
                "ERROR: expectation requires a nonempty diagnostic on the same line",
            ));
        }
        SourceSnapshotExpectation::ErrorContains(message.to_string())
    } else {
        SourceSnapshotExpectation::Output(expected)
    };

    Ok(SourceSnapshotCase {
        case_id,
        metadata,
        header_lines,
        sql,
        expectation,
    })
}

pub(super) fn source_snapshot_separator(lines: &[String]) -> Option<usize> {
    lines.iter().position(|line| line.trim() == "----")
}

pub(super) fn source_snapshot_sql_start(lines: &[String]) -> Option<usize> {
    lines.iter().position(|line| {
        let trimmed = line.trim();
        !trimmed.is_empty() && !trimmed.starts_with('#')
    })
}

fn snapshot_error(
    path: &Path,
    case_id: Option<&str>,
    message: impl std::fmt::Display,
) -> SqlTestParseError {
    match case_id {
        Some(case_id) => SqlTestParseError::new(format!(
            "Invalid source snapshot '{}' [{case_id}]: {message}",
            path.display()
        )),
        None => SqlTestParseError::new(format!(
            "Invalid source snapshot '{}': {message}",
            path.display()
        )),
    }
}
