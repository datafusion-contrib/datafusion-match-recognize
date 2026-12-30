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

//! Minimal `# CASE_ID:` and command-block parser for `.slt` files used by
//! Rust E2E integration tests and corpus `CASE_ID` uniqueness checks.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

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
    pub commands: Vec<SqlTestCaseCommand>,
}

/// A test_case file parsed into case-level blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlTestCaseFile {
    pub lines: Vec<String>,
    /// Commands before the first `CASE_ID`, or every command when the file has
    /// no case marker.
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

/// Parse a test_case file into `CASE_ID` blocks and command bodies.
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
    let lines: Vec<String> = content.lines().map(str::to_string).collect();
    let case_positions = test_case_positions(&lines);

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

    let mut cases = Vec::with_capacity(case_positions.len());
    for (i, (start, case_id)) in case_positions.iter().enumerate() {
        let end = case_positions
            .get(i + 1)
            .map(|(idx, _)| *idx)
            .unwrap_or(lines.len());
        let commands = parse_test_case_commands(
            path,
            case_id,
            &lines,
            end,
            test_command_headers(&lines, (start + 1)..end).peekable(),
        )?;
        cases.push(SqlTestCase {
            case_id: case_id.clone(),
            commands,
        });
    }

    Ok(SqlTestCaseFile {
        lines,
        unowned_commands,
        cases,
    })
}

/// Validate that every `# CASE_ID:` across `.slt`, `.slt.part`, and `.srt` files
/// under `test_root` is globally unique.
pub fn validate_unique_case_ids(test_root: &Path) -> Result<(), SqlTestParseError> {
    let mut files = Vec::new();
    collect_test_files(test_root, &[".slt", ".slt.part", ".srt"], &mut files)?;
    files.sort();

    let mut case_owners = BTreeMap::<String, PathBuf>::new();
    for path in files {
        let content = fs::read_to_string(&path).map_err(|error| {
            SqlTestParseError::new(format!(
                "Failed to read test_case '{}': {error}",
                path.display()
            ))
        })?;
        let lines: Vec<String> = content.lines().map(str::to_string).collect();
        let is_srt = path.extension().is_some_and(|ext| ext == "srt");
        let case_ids: Vec<String> = if is_srt {
            lines
                .iter()
                .filter_map(|line| parse_case_id(line))
                .collect()
        } else {
            test_case_positions(&lines)
                .into_iter()
                .map(|(_, case_id)| case_id)
                .collect()
        };

        let relative = path.strip_prefix(test_root).unwrap_or(&path).to_path_buf();
        for case_id in case_ids {
            if let Some(first_path) = case_owners.get(&case_id) {
                return Err(SqlTestParseError::new(format!(
                    "Duplicate CASE_ID '{case_id}' in test_case corpus: {} and {}",
                    first_path.display(),
                    relative.display()
                )));
            }
            case_owners.insert(case_id, relative.clone());
        }
    }
    Ok(())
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
                .is_some_and(|name| suffixes.iter().any(|suffix| name.ends_with(suffix)))
        {
            files.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
