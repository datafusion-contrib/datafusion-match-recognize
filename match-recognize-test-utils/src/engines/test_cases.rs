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

//! Shared test_case parsers for `.slt`, `.slt.part`, and `.srt` tooling.
//!
//! This module parses case markers, metadata for reused SQL, command headers,
//! include directives, and query blocks. Separate modules handle engine
//! execution and SQL source snapshots.

use std::fmt;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

mod derivation;
mod dimensions;
mod source_snapshot;

pub use derivation::validate_derived_query_corpus;
pub(super) use derivation::{
    derived_query_sql_by_line, validate_completed_derived_queries,
};
pub use dimensions::{
    TestCaseBackend, TestCaseDataset, TestCaseDimensions, TestCaseEvaluator,
    validate_case_ids_and_dimensions,
};
pub use source_snapshot::{
    SourceSnapshotCase, SourceSnapshotExpectation, SourceSnapshotFile,
    parse_source_snapshot_content,
};

/// Body of an explain command whose SQL comes from another case.
pub const DERIVED_QUERY_SQL: &str = "EXPLAIN /* DERIVED_QUERY */ SELECT 1;";

/// Body of a non-explain command whose SQL comes from another case.
pub const DERIVED_EXECUTION_QUERY_SQL: &str = "/* DERIVED_QUERY */ SELECT 1;";

pub(super) fn is_derived_query_placeholder(sql: &str) -> bool {
    matches!(sql.trim(), DERIVED_QUERY_SQL | DERIVED_EXECUTION_QUERY_SQL)
}

/// Result of validating query reuse across all files under `test_files`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DerivedQueryCorpusValidation {
    pub test_files: usize,
    pub derived_cases: usize,
}

/// Shared case metadata used by SQL test_cases and source snapshots.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryOwnershipMetadata {
    pub query_from_case: Option<String>,
    pub query_from_file: Option<PathBuf>,
    pub query_local_reason: Option<String>,
    pub dimensions: Option<TestCaseDimensions>,
}

/// Shared command-header parser for SQLLogicTest-style test_cases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SqlTestCommandHeader {
    Query { result_types: String },
    Statement { ok: bool, header: String },
}

/// A command block parsed from a test_case case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlTestCaseCommand {
    pub header: SqlTestCommandHeader,
    pub header_line: usize,
    pub sql_range: Range<usize>,
    pub sql: String,
}

/// A `CASE_ID` block parsed from a test_case file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlTestCase {
    pub case_id: String,
    pub metadata: QueryOwnershipMetadata,
    pub commands: Vec<SqlTestCaseCommand>,
}

/// A test_case file parsed into case-level blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlTestCaseFile {
    pub lines: Vec<String>,
    /// Commands before the first `CASE_ID`, or every command when the file has
    /// no case marker. Semantic commands in this collection have no stable
    /// test_case identity.
    pub unowned_commands: Vec<SqlTestCaseCommand>,
    pub cases: Vec<SqlTestCase>,
}

impl SqlTestCaseFile {
    /// Return the first query in the named case, skipping setup statements.
    pub fn case_query(&self, case_id: &str) -> Result<&str, SqlTestParseError> {
        self.cases
            .iter()
            .find(|case| case.case_id == case_id)
            .and_then(|case| {
                case.commands.iter().find(|command| {
                    matches!(command.header, SqlTestCommandHeader::Query { .. })
                })
            })
            .map(|command| command.sql.trim())
            .ok_or_else(|| {
                SqlTestParseError::new(format!("No query for CASE_ID '{case_id}'"))
            })
    }
}

/// A resolved test_case leaf file and its content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTestFile {
    pub path: PathBuf,
    pub content: String,
}

/// Include expansion result for an include-only test_case wrapper.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedTestIncludes {
    pub leaf_files: Vec<ResolvedTestFile>,
}

/// Error returned by shared test_case parsing helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlTestParseError {
    message: String,
}

impl SqlTestParseError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for SqlTestParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SqlTestParseError {}

/// Parse `# CASE_ID: ...` and return the case identifier.
pub fn parse_case_id(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("# CASE_ID:")?;
    let value = rest.trim();
    if value.is_empty() {
        None
    } else {
        Some(value.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueryOwnershipDirective<'a> {
    FromCase(&'a str),
    FromFile(&'a str),
    Local(&'a str),
}

fn parse_query_ownership_directive(
    line: &str,
) -> Result<Option<QueryOwnershipDirective<'_>>, SqlTestParseError> {
    let trimmed = line.trim();

    if let Some(value) = trimmed.strip_prefix("# QUERY_FROM_CASE:") {
        let value = value.trim();
        if value.is_empty() {
            return Err(SqlTestParseError::new(
                "QUERY_FROM_CASE value must not be empty",
            ));
        }
        return Ok(Some(QueryOwnershipDirective::FromCase(value)));
    }

    if let Some(value) = trimmed.strip_prefix("# QUERY_FROM_FILE:") {
        let value = value.trim();
        if value.is_empty() {
            return Err(SqlTestParseError::new(
                "QUERY_FROM_FILE value must not be empty",
            ));
        }
        return Ok(Some(QueryOwnershipDirective::FromFile(value)));
    }

    if let Some(value) = trimmed.strip_prefix("# QUERY_LOCAL:") {
        let value = value.trim();
        if value.is_empty() {
            return Err(SqlTestParseError::new(
                "QUERY_LOCAL reason must not be empty",
            ));
        }
        return Ok(Some(QueryOwnershipDirective::Local(value)));
    }

    Ok(None)
}

fn apply_query_ownership_directive(
    metadata: &mut QueryOwnershipMetadata,
    directive: QueryOwnershipDirective<'_>,
) -> Result<(), SqlTestParseError> {
    match directive {
        QueryOwnershipDirective::FromCase(value) => {
            if metadata.query_from_case.is_some() {
                return Err(SqlTestParseError::new("duplicate QUERY_FROM_CASE metadata"));
            }
            metadata.query_from_case = Some(value.to_string());
        }
        QueryOwnershipDirective::FromFile(value) => {
            if metadata.query_from_file.is_some() {
                return Err(SqlTestParseError::new("duplicate QUERY_FROM_FILE metadata"));
            }
            metadata.query_from_file = Some(PathBuf::from(value));
        }
        QueryOwnershipDirective::Local(value) => {
            if metadata.query_local_reason.is_some() {
                return Err(SqlTestParseError::new("duplicate QUERY_LOCAL metadata"));
            }
            metadata.query_local_reason = Some(value.to_string());
        }
    }

    Ok(())
}

/// Parse metadata that says which case supplies SQL for another case.
pub fn parse_query_ownership_metadata(
    header_lines: &[String],
) -> Result<QueryOwnershipMetadata, SqlTestParseError> {
    let mut metadata = QueryOwnershipMetadata::default();
    for line in header_lines {
        if let Some(directive) = parse_query_ownership_directive(line)? {
            apply_query_ownership_directive(&mut metadata, directive)?;
        } else if let Some(dimensions) = dimensions::parse_dimensions_directive(line)?
            && metadata.dimensions.replace(dimensions).is_some()
        {
            return Err(SqlTestParseError::new("duplicate DIMENSIONS metadata"));
        }
    }

    Ok(metadata)
}

/// Parse an SQLLogicTest command header.
pub fn parse_command_header(line: &str) -> Option<SqlTestCommandHeader> {
    let trimmed = line.trim();
    let (command, arguments) = trimmed.split_once(char::is_whitespace)?;
    match command {
        "query" => Some(SqlTestCommandHeader::Query {
            result_types: arguments.trim().to_string(),
        }),
        "statement" => Some(SqlTestCommandHeader::Statement {
            ok: trimmed == "statement ok",
            header: trimmed.to_string(),
        }),
        _ => None,
    }
}

/// Parse an `include ...` directive from a source-snapshot wrapper.
pub fn parse_include_target(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("include ")?;
    let path = rest.trim();
    if path.is_empty() {
        return None;
    }
    Some(path.trim_matches('"').trim_matches('\''))
}

/// Follow test_case includes until reaching files that contain test commands.
///
/// A file with any `include ...` directive may contain only blank lines,
/// comments, and other include directives. Each included path is relative to
/// the file containing it. The resolver tracks the fully resolved path of every
/// file being visited so it can report include cycles.
pub fn resolve_test_includes(
    path: &Path,
) -> Result<ResolvedTestIncludes, SqlTestParseError> {
    let mut resolved = ResolvedTestIncludes::default();
    let mut stack = Vec::new();
    resolve_test_includes_inner(path, &mut stack, &mut resolved)?;
    Ok(resolved)
}

fn resolve_test_includes_inner(
    path: &Path,
    stack: &mut Vec<PathBuf>,
    resolved: &mut ResolvedTestIncludes,
) -> Result<(), SqlTestParseError> {
    let canonical = fs::canonicalize(path).map_err(|e| {
        SqlTestParseError::new(format!(
            "Failed to canonicalize test_case '{}': {}",
            path.display(),
            e
        ))
    })?;

    if stack.contains(&canonical) {
        return Err(SqlTestParseError::new(format!(
            "Include cycle detected while loading '{}'",
            path.display()
        )));
    }

    stack.push(canonical);

    let content = fs::read_to_string(path).map_err(|e| {
        SqlTestParseError::new(format!(
            "Failed to read test_case '{}': {}",
            path.display(),
            e
        ))
    })?;

    let include_targets: Vec<String> = content
        .lines()
        .filter_map(parse_include_target)
        .map(|target| target.to_string())
        .collect();

    if include_targets.is_empty() {
        resolved.leaf_files.push(ResolvedTestFile {
            path: path.to_path_buf(),
            content,
        });
        stack.pop();
        return Ok(());
    }

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if parse_include_target(trimmed).is_none() {
            stack.pop();
            return Err(SqlTestParseError::new(format!(
                "Invalid include-only test_case '{}': non-include content '{}'",
                path.display(),
                trimmed
            )));
        }
    }

    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    for include_target in include_targets {
        let include_path = parent.join(include_target);
        resolve_test_includes_inner(&include_path, stack, resolved)?;
    }

    stack.pop();
    Ok(())
}

/// Parse a test_case file into `CASE_ID` blocks with SQL-sharing metadata and
/// optional command bodies.
pub fn parse_test_case_file(path: &Path) -> Result<SqlTestCaseFile, SqlTestParseError> {
    let content = fs::read_to_string(path).map_err(|e| {
        SqlTestParseError::new(format!(
            "Failed to read test_case '{}': {}",
            path.display(),
            e
        ))
    })?;
    parse_test_case_content(path, &content)
}

fn parse_test_case_content(
    path: &Path,
    content: &str,
) -> Result<SqlTestCaseFile, SqlTestParseError> {
    let lines: Vec<String> = content.lines().map(|line| line.to_string()).collect();

    let case_positions = test_case_positions(&lines);

    let mut cases = Vec::new();
    let first_case_start = case_positions
        .first()
        .map(|(idx, _)| *idx)
        .unwrap_or(lines.len());
    let unowned_commands = parse_test_case_commands(
        path,
        "no CASE_ID",
        &lines,
        first_case_start,
        test_command_headers(&lines, 0..first_case_start).peekable(),
    )?;
    for (i, (start, case_id)) in case_positions.iter().enumerate() {
        let end = case_positions
            .get(i + 1)
            .map(|(idx, _)| *idx)
            .unwrap_or(lines.len());
        cases.push(parse_test_case_block(path, &lines, *start, end, case_id)?);
    }

    Ok(SqlTestCaseFile {
        lines,
        unowned_commands,
        cases,
    })
}

fn parse_test_case_block(
    path: &Path,
    lines: &[String],
    start: usize,
    end: usize,
    case_id: &str,
) -> Result<SqlTestCase, SqlTestParseError> {
    let mut headers = test_command_headers(lines, start + 1..end).peekable();
    let header_end = headers.peek().map_or(end, |(line, _)| *line);
    let metadata = parse_query_ownership_metadata(&lines[(start + 1)..header_end])
        .map_err(|e| {
            SqlTestParseError::new(format!("{} [{}]: {}", path.display(), case_id, e))
        })?;
    let commands = parse_test_case_commands(path, case_id, lines, end, headers)?;

    Ok(SqlTestCase {
        case_id: case_id.to_string(),
        metadata,
        commands,
    })
}

fn test_case_positions(lines: &[String]) -> Vec<(usize, String)> {
    test_lines_outside_sql_and_results(lines.iter().map(String::as_str))
        .filter_map(|(index, line, _)| {
            parse_case_id(line).map(|case_id| (index, case_id))
        })
        .collect()
}

fn test_command_headers(
    lines: &[String],
    range: Range<usize>,
) -> impl Iterator<Item = (usize, SqlTestCommandHeader)> {
    let start = range.start;
    test_lines_outside_sql_and_results(lines[range].iter().map(String::as_str))
        .filter_map(move |(offset, _, header)| {
            header.map(|header| (start + offset, header))
        })
}

/// Track SQL constructs that can span SLT lines. SQL validity is checked by the
/// engine, so even statements expected to fail can have their boundaries scanned.
#[derive(Default)]
struct SqlBody {
    quote: Option<char>,
    block_comment_depth: usize,
}

impl SqlBody {
    fn at_boundary(&self) -> bool {
        self.quote.is_none() && self.block_comment_depth == 0
    }

    fn scan_line(&mut self, line: &str) -> bool {
        let mut ends_with_sql_semicolon = false;
        let mut chars = line.chars().peekable();
        while let Some(ch) = chars.next() {
            if let Some(quote) = self.quote {
                if ch == quote && chars.next_if_eq(&quote).is_none() {
                    self.quote = None;
                }
            } else if self.block_comment_depth > 0 {
                if ch == '*' && chars.next_if_eq(&'/').is_some() {
                    self.block_comment_depth -= 1;
                } else if ch == '/' && chars.next_if_eq(&'*').is_some() {
                    self.block_comment_depth += 1;
                }
            } else if ch == '-' && chars.next_if_eq(&'-').is_some() {
                break;
            } else if ch == '/' && chars.next_if_eq(&'*').is_some() {
                self.block_comment_depth = 1;
            } else if matches!(ch, '\'' | '"') {
                self.quote = Some(ch);
                ends_with_sql_semicolon = false;
            } else if !ch.is_whitespace() {
                ends_with_sql_semicolon = ch == ';';
            }
        }
        ends_with_sql_semicolon
    }
}

// An inline regex or SQLSTATE already supplies the expectation. Retry syntax
// leaves the expectation available for a payload.
fn header_allows_error_payload(line: &str) -> bool {
    let args = line.split_whitespace().skip(1).collect::<Vec<_>>();
    matches!(
        args.as_slice(),
        ["error"] | ["error", "retry", _, "backoff", _]
    )
}

fn test_lines_outside_sql_and_results<'a>(
    lines: impl Iterator<Item = &'a str>,
) -> impl Iterator<Item = (usize, &'a str, Option<SqlTestCommandHeader>)> {
    #[derive(Clone, Copy)]
    enum SqlKind {
        Query,
        Statement,
        InlineError,
        WithErrorPayload,
    }

    enum Section {
        Sql(SqlKind, SqlBody),
        ErrorSeparator,
        Results,
        Error { previous_empty: bool },
    }

    let mut section = None;
    lines.enumerate().filter_map(move |(offset, line)| {
        match section {
            Some(Section::Results) => {
                // SQLLogicTest ends successful query results at the first empty line.
                if line.is_empty() {
                    section = None;
                }
                return None;
            }
            Some(Section::Error { previous_empty }) => {
                // Multiline errors can contain single blank lines and end with two.
                let empty = line.is_empty();
                section = if previous_empty && empty {
                    None
                } else {
                    Some(Section::Error {
                        previous_empty: empty,
                    })
                };
                return None;
            }
            Some(Section::ErrorSeparator) if line == "----" => {
                section = Some(Section::Error {
                    previous_empty: false,
                });
                return None;
            }
            Some(Section::ErrorSeparator) => section = None,
            Some(Section::Sql(kind, ref mut body)) => {
                // Native SLT ends expected-error SQL at a blank line even when
                // the SQL ends with an unclosed quote or comment.
                if line.is_empty()
                    && (body.at_boundary()
                        || matches!(
                            kind,
                            SqlKind::InlineError | SqlKind::WithErrorPayload
                        ))
                {
                    section = None;
                    return None;
                }
                match kind {
                    SqlKind::Query if body.at_boundary() && line == "----" => {
                        section = Some(Section::Results);
                        return None;
                    }
                    SqlKind::WithErrorPayload if line == "----" => {
                        section = Some(Section::Error {
                            previous_empty: false,
                        });
                        return None;
                    }
                    _ => {}
                }

                let ends_with_sql_semicolon = body.scan_line(line);
                if body.at_boundary() && ends_with_sql_semicolon {
                    match kind {
                        SqlKind::Query => {}
                        SqlKind::Statement | SqlKind::InlineError => section = None,
                        SqlKind::WithErrorPayload => {
                            section = Some(Section::ErrorSeparator)
                        }
                    }
                }
                return None;
            }
            None => {}
        }

        let header = parse_command_header(line);
        if let Some(header) = &header {
            let kind = match header {
                SqlTestCommandHeader::Query { result_types }
                    if !query_header_expects_error(result_types) =>
                {
                    SqlKind::Query
                }
                _ => {
                    if header_allows_error_payload(line) {
                        SqlKind::WithErrorPayload
                    } else if line.split_whitespace().nth(1) == Some("error") {
                        SqlKind::InlineError
                    } else {
                        SqlKind::Statement
                    }
                }
            };
            section = Some(Section::Sql(kind, SqlBody::default()));
        }
        Some((offset, line, header))
    })
}

fn parse_test_case_commands(
    path: &Path,
    case_id: &str,
    lines: &[String],
    end: usize,
    mut headers: std::iter::Peekable<impl Iterator<Item = (usize, SqlTestCommandHeader)>>,
) -> Result<Vec<SqlTestCaseCommand>, SqlTestParseError> {
    let mut commands = Vec::new();
    while let Some((line, header)) = headers.next() {
        let command_end = headers.peek().map_or(end, |(line, _)| *line);
        commands.push(parse_test_case_command(
            path,
            case_id,
            lines,
            line,
            command_end,
            header,
        )?);
    }
    Ok(commands)
}

fn parse_test_case_command(
    path: &Path,
    case_id: &str,
    lines: &[String],
    command_idx: usize,
    command_end: usize,
    header: SqlTestCommandHeader,
) -> Result<SqlTestCaseCommand, SqlTestParseError> {
    let sql_range = match &header {
        SqlTestCommandHeader::Query { result_types }
            if !query_header_expects_error(result_types) =>
        {
            let mut body = SqlBody::default();
            let separator_idx = ((command_idx + 1)..command_end)
                .find(|&idx| {
                    let line = &lines[idx];
                    if body.at_boundary() && line == "----" {
                        return true;
                    }
                    body.scan_line(line);
                    false
                })
                .ok_or_else(|| {
                    SqlTestParseError::new(format!(
                        "{} [{}]: query block is missing '----' separator",
                        path.display(),
                        case_id
                    ))
                })?;

            (command_idx + 1)..separator_idx
        }
        SqlTestCommandHeader::Query { .. } => terminated_sql_range(
            path,
            case_id,
            lines,
            command_idx,
            command_end,
            "query error",
            true,
        )?,
        SqlTestCommandHeader::Statement { header, .. } => terminated_sql_range(
            path,
            case_id,
            lines,
            command_idx,
            command_end,
            "statement",
            header.split_whitespace().nth(1) == Some("error"),
        )?,
    };
    Ok(SqlTestCaseCommand {
        header,
        header_line: command_idx,
        sql: lines[sql_range.clone()].join("\n"),
        sql_range,
    })
}

fn query_header_expects_error(result_types: &str) -> bool {
    result_types.split_whitespace().next() == Some("error")
}

fn terminated_sql_range(
    path: &Path,
    case_id: &str,
    lines: &[String],
    command_idx: usize,
    case_end: usize,
    command_kind: &str,
    expects_error: bool,
) -> Result<Range<usize>, SqlTestParseError> {
    let mut body = SqlBody::default();
    let allows_payload =
        expects_error && header_allows_error_payload(&lines[command_idx]);
    let mut unclosed_end = None;
    for (idx, line) in lines
        .iter()
        .enumerate()
        .take(case_end)
        .skip(command_idx + 1)
    {
        if (expects_error && line.is_empty()) || (allows_payload && line == "----") {
            break;
        }
        let ends_with_sql_semicolon = body.scan_line(line);
        if body.at_boundary() && ends_with_sql_semicolon {
            return Ok((command_idx + 1)..(idx + 1));
        }
        if body.at_boundary() {
            unclosed_end = None;
        } else {
            // Malformed expected-error SQL still needs a semicolon on its final line.
            unclosed_end =
                (expects_error && line.trim_end().ends_with(';')).then_some(idx + 1);
        }
    }
    if let Some(sql_end) = unclosed_end {
        return Ok((command_idx + 1)..sql_end);
    }
    Err(SqlTestParseError::new(format!(
        "{} [{}]: {command_kind} block is missing terminating ';'",
        path.display(),
        case_id
    )))
}

/// Recognize count-only verification queries omitted from benchmark workloads.
pub fn is_verification_query(sql: &str) -> bool {
    let normalized = sql.to_uppercase();
    normalized.starts_with("SELECT COUNT(*) FROM")
        && !normalized.contains("MATCH_RECOGNIZE")
        && !normalized.contains("WHERE")
        && !normalized.contains("JOIN")
}

/// Collect test_case files, skipping symlink entries and nested scratch directories.
fn collect_test_files(
    directory: &Path,
    suffixes: &[&str],
    files: &mut Vec<PathBuf>,
) -> Result<(), SqlTestParseError> {
    let entries = fs::read_dir(directory).map_err(|error| {
        SqlTestParseError::new(format!(
            "Failed to read test_case directory '{}': {error}",
            directory.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            SqlTestParseError::new(format!(
                "Failed to read an entry under '{}': {error}",
                directory.display()
            ))
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| {
            SqlTestParseError::new(format!(
                "Failed to inspect test_case path '{}': {error}",
                path.display()
            ))
        })?;
        if file_type.is_dir() {
            if path.file_name().is_some_and(|name| name == "scratch") {
                continue;
            }
            collect_test_files(&path, suffixes, files)?;
        } else if file_type.is_file()
            && path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| suffixes.iter().any(|suffix| name.ends_with(*suffix)))
        {
            files.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
