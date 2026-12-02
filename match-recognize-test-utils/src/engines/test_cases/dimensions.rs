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

//! Optional test_case dimensions and corpus-wide `CASE_ID` / `DIMENSIONS` validation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::{
    SqlTestParseError, collect_test_files, parse_case_id, parse_query_ownership_metadata,
    source_snapshot::{source_snapshot_separator, source_snapshot_sql_start},
    test_case_positions, test_command_headers, test_lines_outside_sql_and_results,
};

const DIMENSIONS_PREFIX: &str = "# DIMENSIONS:";

/// Runtime symbol evaluator exercised by a test_case case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TestCaseEvaluator {
    Static,
    Incremental,
    Hybrid,
    Deferred,
}

impl TestCaseEvaluator {
    fn parse(value: &str) -> Result<Self, SqlTestParseError> {
        match value {
            "static" => Ok(Self::Static),
            "incremental" => Ok(Self::Incremental),
            "hybrid" => Ok(Self::Hybrid),
            "deferred" => Ok(Self::Deferred),
            _ => Err(SqlTestParseError::new(format!(
                "unknown DIMENSIONS evaluator '{value}'; expected static, incremental, hybrid, or deferred"
            ))),
        }
    }
}

/// Managed-aggregate state backend exercised by a test_case case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TestCaseBackend {
    Registers,
    Accumulator,
}

impl TestCaseBackend {
    fn parse(value: &str) -> Result<Self, SqlTestParseError> {
        match value {
            "registers" => Ok(Self::Registers),
            "accumulator" => Ok(Self::Accumulator),
            _ => Err(SqlTestParseError::new(format!(
                "unknown DIMENSIONS backend '{value}'; expected registers or accumulator"
            ))),
        }
    }
}

/// Dataset used by a test_case case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TestCaseDataset {
    Synthetic,
    Tpch,
    Tpcds,
}

impl TestCaseDataset {
    fn parse(value: &str) -> Result<Self, SqlTestParseError> {
        match value {
            "synthetic" => Ok(Self::Synthetic),
            "tpch" => Ok(Self::Tpch),
            "tpcds" => Ok(Self::Tpcds),
            _ => Err(SqlTestParseError::new(format!(
                "unknown DIMENSIONS dataset '{value}'; expected synthetic, tpch, or tpcds"
            ))),
        }
    }
}

/// Optional machine-readable coverage tags attached to one `CASE_ID`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCaseDimensions {
    pub features: Vec<String>,
    pub evaluators: Vec<TestCaseEvaluator>,
    pub backends: Vec<TestCaseBackend>,
    pub dataset: TestCaseDataset,
    pub risks: Vec<String>,
}

/// Validate `CASE_ID` uniqueness and `DIMENSIONS` records in `.slt`, `.slt.part`,
/// and `.srt` files.
///
/// `CASE_ID` values are globally unique across all test_cases. Untagged test_cases
/// remain valid. A `DIMENSIONS` record must occur in a case header.
pub fn validate_case_ids_and_dimensions(
    test_root: &Path,
) -> Result<(), SqlTestParseError> {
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
        let case_ids = parse_case_dimensions(&path, &content)?;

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

/// Return the file's `CASE_ID`s after validating each case's `DIMENSIONS` record
/// and rejecting misplaced ones.
fn parse_case_dimensions(
    path: &Path,
    content: &str,
) -> Result<Vec<String>, SqlTestParseError> {
    let lines: Vec<String> = content.lines().map(str::to_string).collect();
    let source_snapshot = path.extension().is_some_and(|extension| extension == "srt");
    let positions = if source_snapshot {
        lines
            .iter()
            .enumerate()
            .filter_map(|(index, line)| {
                parse_case_id(line).map(|case_id| (index, case_id))
            })
            .collect()
    } else {
        test_case_positions(&lines)
    };
    let first_case_start = positions.first().map_or(lines.len(), |(start, _)| *start);
    validate_dimensions_placement(path, &lines[..first_case_start], source_snapshot)?;
    let mut cases = Vec::with_capacity(positions.len());
    for (position_index, (start, case_id)) in positions.iter().enumerate() {
        let end = positions
            .get(position_index + 1)
            .map(|(index, _)| *index)
            .unwrap_or(lines.len());
        let case_lines = &lines[(start + 1)..end];
        let header_end = if source_snapshot {
            source_snapshot_sql_start(case_lines)
        } else {
            test_command_headers(case_lines, 0..case_lines.len())
                .next()
                .map(|(line, _)| line)
        }
        .unwrap_or(case_lines.len());
        parse_query_ownership_metadata(&case_lines[..header_end]).map_err(|error| {
            SqlTestParseError::new(format!("{} [{case_id}]: {error}", path.display()))
        })?;
        validate_dimensions_placement(path, &case_lines[header_end..], source_snapshot)?;
        cases.push(case_id.clone());
    }
    Ok(cases)
}

fn validate_dimensions_placement(
    path: &Path,
    lines: &[String],
    source_snapshot: bool,
) -> Result<(), SqlTestParseError> {
    let is_directive = |line: &str| line.trim().starts_with(DIMENSIONS_PREFIX);
    let misplaced = if source_snapshot {
        let end = source_snapshot_separator(lines).unwrap_or(lines.len());
        lines[..end].iter().any(|line| is_directive(line))
    } else {
        test_lines_outside_sql_and_results(lines.iter().map(String::as_str))
            .any(|(_, line, _)| is_directive(line))
    };

    if misplaced {
        return Err(SqlTestParseError::new(format!(
            "{}: DIMENSIONS metadata must appear in a CASE_ID header",
            path.display()
        )));
    }
    Ok(())
}

pub(super) fn parse_dimensions_directive(
    line: &str,
) -> Result<Option<TestCaseDimensions>, SqlTestParseError> {
    let trimmed = line.trim();
    let Some(body) = trimmed.strip_prefix(DIMENSIONS_PREFIX) else {
        return Ok(None);
    };
    let body = body.trim();
    if body.is_empty() {
        return Err(SqlTestParseError::new(
            "DIMENSIONS record must not be empty",
        ));
    }

    let mut fields = BTreeMap::new();
    for assignment in body.split(';') {
        let assignment = assignment.trim();
        let Some((key, value)) = assignment.split_once('=') else {
            return Err(SqlTestParseError::new(format!(
                "invalid DIMENSIONS assignment '{assignment}'; expected key=value"
            )));
        };
        let key = key.trim();
        let value = value.trim();
        if !matches!(
            key,
            "feature" | "evaluator" | "backend" | "dataset" | "risk"
        ) {
            return Err(SqlTestParseError::new(format!(
                "unknown DIMENSIONS key '{key}'; expected feature, evaluator, backend, dataset, or risk"
            )));
        }
        if value.is_empty() {
            return Err(SqlTestParseError::new(format!(
                "DIMENSIONS {key} value must not be empty"
            )));
        }
        if fields.insert(key, value).is_some() {
            return Err(SqlTestParseError::new(format!(
                "duplicate DIMENSIONS {key} assignment"
            )));
        }
    }

    let features = parse_slug_list(
        "feature",
        fields
            .remove("feature")
            .ok_or_else(|| SqlTestParseError::new("DIMENSIONS requires feature"))?,
    )?;
    let dataset = TestCaseDataset::parse(
        fields
            .remove("dataset")
            .ok_or_else(|| SqlTestParseError::new("DIMENSIONS requires dataset"))?,
    )?;
    let evaluators = fields
        .remove("evaluator")
        .map(|values| parse_list("evaluator", values, TestCaseEvaluator::parse))
        .transpose()?
        .unwrap_or_default();
    let backends = fields
        .remove("backend")
        .map(|values| parse_list("backend", values, TestCaseBackend::parse))
        .transpose()?
        .unwrap_or_default();
    let risks = fields
        .remove("risk")
        .map(|values| parse_slug_list("risk", values))
        .transpose()?
        .unwrap_or_default();

    Ok(Some(TestCaseDimensions {
        features,
        evaluators,
        backends,
        dataset,
        risks,
    }))
}

fn parse_slug_list(axis: &str, value: &str) -> Result<Vec<String>, SqlTestParseError> {
    parse_list(axis, value, |item| {
        if is_lower_kebab(item) {
            Ok(item.to_string())
        } else {
            Err(SqlTestParseError::new(format!(
                "invalid DIMENSIONS {axis} '{item}'; use lower-kebab-case"
            )))
        }
    })
}

fn parse_list<T: Ord>(
    axis: &str,
    value: &str,
    parse: impl Fn(&str) -> Result<T, SqlTestParseError>,
) -> Result<Vec<T>, SqlTestParseError> {
    let mut values = BTreeSet::new();
    for item in value.split(',').map(str::trim) {
        if !values.insert(parse(item)?) {
            return Err(SqlTestParseError::new(format!(
                "duplicate DIMENSIONS {axis} '{item}'"
            )));
        }
    }
    Ok(values.into_iter().collect())
}

fn is_lower_kebab(value: &str) -> bool {
    !value.is_empty()
        && value.split('-').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .next()
                    .is_some_and(|first| first.is_ascii_lowercase())
                && part.chars().all(|character| {
                    character.is_ascii_lowercase() || character.is_ascii_digit()
                })
        })
}
