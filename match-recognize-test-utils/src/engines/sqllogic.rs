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

//! Executes `MATCH_RECOGNIZE` SQL logic tests with DataFusion.
//!
//! The engine registers `MatchRecognizePlanner` and the required functions and
//! optimizer rules before passing test_cases to DataFusion's `sqllogictest`
//! support.
//! In non-interactive environments, it also emits periodic text heartbeat
//! progress so long-running suites still stream output. Interactive runs rely
//! on progress bars and do not emit heartbeat text lines.
//!
//! This module is used by the unified SQL test runner.

use bigdecimal::BigDecimal;
use datafusion::common::format::ExplainFormat;
use datafusion::common::{DataFusionError, Result};
use datafusion::prelude::SessionContext;
use datafusion::sql::parser::Statement as DFStatement;
use datafusion_sqllogictest::{DFColumnType, DFOutput, DataFusion};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use regex::Regex;
use sqllogictest::{AsyncDB, DBOutput, Validator};
use std::cell::RefCell;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::LazyLock;
use std::time::Duration;

use super::TestCaseRoots;
use super::common::{
    SqllogictestFileMode, SqllogictestFileRunInput, normalize_number,
    normalize_workspace_paths, run_sqllogictest_file, with_harness_timeout,
};
use super::discovery::{TestFile, discover_test_files};
use super::reporting::TestStats;
use super::suite::{SQL_LOGIC_TEST_SUITE, run_test_suite};
use super::test_location::TestSuiteKind;
use crate::context::setup_datafusion_context_with_mr_config;
use crate::tpc_data::{TpcDataset, register_tpc_tables, test_file_tpc_dataset};
use datafusion_match_recognize::MatchRecognizeConfig;
use sqllogictest::Normalizer;

const ENGINE_NAME: &str = "DataFusion";

tokio::task_local! {
    // sqllogictest's fn-pointer value validator receives no column types. Set
    // these in the DB wrapper, before both check and complete callbacks. A file
    // scope keeps concurrent files isolated even when tasks change threads.
    static COLUMN_TYPES: RefCell<(Vec<DFColumnType>, Vec<Option<BinaryFloatPrecision>>)>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BinaryFloatPrecision {
    Float32,
    Float64,
}

impl BinaryFloatPrecision {
    fn ulp(self, value: &str) -> Option<BigDecimal> {
        // MAX has no finite upward neighbor; retain its finite downward spacing.
        let step = match self {
            Self::Float32 => {
                let value = value.parse::<f32>().ok()?.abs();
                f64::from(if value == f32::MAX {
                    value - value.next_down()
                } else {
                    value.next_up() - value
                })
            }
            Self::Float64 => {
                let value = value.parse::<f64>().ok()?.abs();
                if value == f64::MAX {
                    value - value.next_down()
                } else {
                    value.next_up() - value
                }
            }
        };
        if !step.is_finite() {
            return None;
        }
        BigDecimal::from_str(&step.to_string()).ok()
    }
}

pub(super) async fn with_numeric_columns<T>(future: impl Future<Output = T>) -> T {
    COLUMN_TYPES.scope(RefCell::default(), future).await
}

fn normalize_rows(types: &[DFColumnType], rows: Vec<Vec<String>>) -> Vec<Vec<String>> {
    normalize_rows_with_precision(types, rows, Vec::new())
}

pub(super) fn normalize_rows_with_precision(
    types: &[DFColumnType],
    rows: Vec<Vec<String>>,
    precision: Vec<Option<BinaryFloatPrecision>>,
) -> Vec<Vec<String>> {
    let _ = COLUMN_TYPES.try_with(|columns| columns.replace((types.to_vec(), precision)));
    rows.into_iter()
        .map(|row| {
            row.into_iter()
                .enumerate()
                .map(|(index, cell)| {
                    let value = if types.get(index) == Some(&DFColumnType::Float) {
                        normalize_number(&cell)
                    } else {
                        cell
                    };
                    normalize_workspace_paths(&value)
                })
                .collect()
        })
        .collect()
}

fn whole_day_interval_days(cell: &str) -> Option<&str> {
    let (days, remaining) = whole_day_interval_prefix(cell)?;
    remaining.is_empty().then_some(days)
}

fn whole_day_interval_prefix(value: &str) -> Option<(&str, &str)> {
    static INTERVAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^(?P<interval>(?P<days>-?[0-9]+)\s+days\s+0\s+hours\s+0\s+mins\s+(?P<secs>\S+)\s+secs)(?:$|\s)",
        )
        .unwrap()
    });
    let captures = INTERVAL.captures(value)?;
    let days = captures.name("days")?.as_str();
    let seconds = BigDecimal::from_str(captures.name("secs")?.as_str()).ok()?;
    let remaining = &value[captures.name("interval")?.end()..];
    (seconds == 0).then_some((days, remaining))
}

fn numeric_values_equal(
    actual: &str,
    expected: &str,
    exact: bool,
    precision: Option<BinaryFloatPrecision>,
) -> bool {
    if actual == expected {
        return true;
    }
    match (BigDecimal::from_str(actual), BigDecimal::from_str(expected)) {
        (Ok(actual_value), Ok(expected_value)) => {
            if exact {
                actual_value == expected_value
            } else {
                // Keep the authored scale before normalization. At least two
                // decimal places are required, with half a unit of tolerance.
                let scale = expected_value.as_bigint_and_exponent().1.max(2);
                // Only declared binary floats can cross a decimal rounding
                // boundary through one ULP of arithmetic roundoff.
                let roundoff = precision.and_then(|p| p.ulp(actual)).unwrap_or_default();
                (actual_value - expected_value).abs()
                    <= BigDecimal::new(5.into(), scale.saturating_add(1)) + roundoff
            }
        }
        (Err(_), Err(_)) => match (actual.parse::<f64>(), expected.parse::<f64>()) {
            (Ok(actual), Ok(expected)) => {
                (actual.is_nan() && expected.is_nan())
                    || (actual.is_infinite() && actual == expected)
            }
            _ => false,
        },
        _ => false,
    }
}

fn numeric_validator<const EXACT: bool>(
    normalizer: Normalizer,
    actual: &[Vec<String>],
    expected: &[String],
) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    let types = COLUMN_TYPES
        .try_with(|columns| columns.borrow().clone())
        .ok();
    actual.iter().zip(expected).all(|(row, expected)| {
        let actual = normalizer(&row.join(" "));
        let expected = normalizer(expected);
        if actual == expected {
            return true;
        }
        // Hash/valuewise/valuesort transformations can lose column identity.
        // Without the original row shape, require exact normalized output.
        let Some((types, precision)) =
            types.as_ref().filter(|(types, _)| types.len() == row.len())
        else {
            return false;
        };
        // Row normalization also removes separators before trailing blank cells.
        let last = row
            .iter()
            .rposition(|cell| !normalizer(cell).is_empty())
            .unwrap_or(0);
        let mut remaining = expected.as_str();
        for (index, (cell, ty)) in row.iter().zip(types).take(last + 1).enumerate() {
            let mut cell = cell.clone();
            if index == last {
                cell = normalizer(&cell);
            }
            if *ty == DFColumnType::Float {
                let end = remaining
                    .find(char::is_whitespace)
                    .unwrap_or(remaining.len());
                if !numeric_values_equal(
                    &cell,
                    &remaining[..end],
                    EXACT,
                    precision.get(index).copied().flatten(),
                ) {
                    return false;
                }
                remaining = &remaining[end..];
            } else {
                // Duration formatters spell zero seconds with different scales.
                // Require unit-bearing syntax on both sides of this Another
                // cell, leaving Text and following columns literal.
                let tail = remaining.strip_prefix(&cell).or_else(|| {
                    if *ty == DFColumnType::Another {
                        let days = whole_day_interval_days(&cell)?;
                        let (expected_days, tail) = whole_day_interval_prefix(remaining)?;
                        (days == expected_days).then_some(tail)
                    } else {
                        None
                    }
                });
                let Some(tail) = tail else {
                    return false;
                };
                remaining = tail;
            }
            if index < last {
                // TestCases may pad column separators for alignment. Reserve
                // the next cells' Text spaces and blank-column separators.
                let reserved_spaces = row[index + 1..=last]
                    .iter()
                    .flat_map(|cell| cell.bytes().chain(std::iter::once(b' ')))
                    .take_while(|&byte| byte == b' ')
                    .count();
                let separator_spaces =
                    remaining.bytes().take_while(|&byte| byte == b' ').count();
                if separator_spaces <= reserved_spaces {
                    return false;
                }
                remaining = &remaining[separator_spaces - reserved_spaces..];
            }
        }
        remaining.is_empty()
    })
}

pub(super) fn result_validator(exact: bool) -> Validator {
    if exact {
        numeric_validator::<true>
    } else {
        numeric_validator::<false>
    }
}

pub(super) fn validator_for_test_file(
    exact_numerics: bool,
    relative_path: &Path,
) -> Validator {
    result_validator(
        exact_numerics
            || TestSuiteKind::classify(relative_path).requires_exact_numerics(),
    )
}

// -------------------------------------------------------------------------
// Test execution
// -------------------------------------------------------------------------

pub async fn run_tests(
    options: &super::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    // Enable logging
    env_logger::try_init().ok();

    let test_files =
        discover_test_files(roots.test_root(), options, SQL_LOGIC_TEST_SUITE.extensions)?;
    let filters = options.filters.clone();
    let mr_config = options.to_mr_config();
    let complete = options.complete;
    let query_timeout = options.timeout;
    let exact_numerics = options.exact_numerics;
    let run_single =
        move |test_file: TestFile, mp: MultiProgress, mp_style: ProgressStyle| {
            let filters = filters.clone();
            let mr_config = mr_config.clone();
            with_numeric_columns(async move {
                let dataset =
                    test_file_tpc_dataset(&test_file.path, &test_file.relative_path)?;
                let validator =
                    validator_for_test_file(exact_numerics, &test_file.relative_path);
                let mode = if complete {
                    log::info!(
                        "Using complete mode to complete: {}",
                        test_file.path.display()
                    );
                    SqllogictestFileMode::Complete
                } else {
                    SqllogictestFileMode::Check { filters: &filters }
                };
                run_sqllogictest_file(
                    SqllogictestFileRunInput {
                        test_file,
                        mp,
                        mp_style,
                        engine_name: ENGINE_NAME,
                        mode,
                        validator,
                    },
                    move |relative_path, pb| {
                        let mr_config = mr_config.clone();
                        async move {
                            let ctx = setup_test_session(dataset, mr_config).await?;
                            Ok(DataFusionFloatWrapper::new(
                                ctx,
                                relative_path,
                                pb,
                                query_timeout,
                            ))
                        }
                    },
                )
                .await
            })
        };
    run_test_suite(SQL_LOGIC_TEST_SUITE, options, roots, test_files, run_single).await
}

pub(super) async fn setup_test_session(
    dataset: Option<TpcDataset>,
    mr_config: MatchRecognizeConfig,
) -> Result<SessionContext> {
    let ctx = setup_datafusion_context_with_mr_config(None, mr_config).await?;
    if let Some(dataset) = dataset {
        register_tpc_tables(&ctx, dataset, dataset.default_scale_factor()).await?;
    }
    Ok(ctx)
}

pub(super) fn normalize_output(output: DFOutput) -> DFOutput {
    match output {
        DBOutput::Rows { types, rows } => DBOutput::Rows {
            rows: normalize_rows(&types, rows),
            types,
        },
        other => other,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExplainExpectation {
    require_logical_plan: bool,
    require_physical_plan: bool,
}

fn starts_with_explain_keyword(sql: &str) -> bool {
    let bytes = sql.as_bytes();
    let mut idx = 0;
    loop {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if bytes[idx..].starts_with(b"--") {
            idx += 2;
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        if bytes[idx..].starts_with(b"/*") {
            idx += 2;
            let mut depth = 1usize;
            while idx < bytes.len() && depth > 0 {
                if bytes[idx..].starts_with(b"/*") {
                    depth += 1;
                    idx += 2;
                } else if bytes[idx..].starts_with(b"*/") {
                    depth -= 1;
                    idx += 2;
                } else {
                    idx += 1;
                }
            }
            if depth > 0 {
                return false;
            }
            continue;
        }
        break;
    }
    let start = idx;
    while idx < bytes.len() && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_')
    {
        idx += 1;
    }
    sql[start..idx].eq_ignore_ascii_case("EXPLAIN")
}

fn is_expanded_plan_line(row: &[String]) -> bool {
    if row.len() != 1 {
        return false;
    }
    let cell = row[0].as_bytes();
    let digits = cell.iter().take_while(|byte| byte.is_ascii_digit()).count();
    digits >= 2 && cell.get(digits) == Some(&b')')
}

fn is_error_plan_type(plan_type: &str) -> bool {
    plan_type == "physical_plan_error"
        || (!plan_type.contains(' ') && plan_type.ends_with("_error"))
}

fn format_missing_plan_detail(last_section: Option<(&str, String)>) -> String {
    match last_section {
        Some((plan_type, body)) if !body.is_empty() => {
            format!(" (last plan section `{plan_type}`: {body})")
        }
        Some((plan_type, _)) => format!(" (last plan section `{plan_type}`)"),
        None => " (no plan rows returned)".to_string(),
    }
}

fn validate_explain_rows(
    rows: &[Vec<String>],
    expectation: ExplainExpectation,
) -> Result<()> {
    let mut has_logical_plan = false;
    let mut has_physical_plan = false;
    let mut last_section: Option<(&str, String)> = None;

    let mut idx = 0;
    while idx < rows.len() {
        let row = &rows[idx];
        let Some(plan_type) = row.first().map(String::as_str) else {
            idx += 1;
            continue;
        };
        if is_expanded_plan_line(row) {
            idx += 1;
            continue;
        }
        let body = if row.len() >= 2 {
            idx += 1;
            row[1..].join(" ")
        } else {
            idx += 1;
            let mut lines = Vec::new();
            while idx < rows.len() && is_expanded_plan_line(&rows[idx]) {
                lines.push(rows[idx][0].as_str());
                idx += 1;
            }
            lines.join("\n")
        };

        if is_error_plan_type(plan_type) {
            return Err(DataFusionError::Plan(format!(
                "EXPLAIN reported {plan_type}: {body}"
            )));
        }
        match plan_type {
            "logical_plan" => has_logical_plan = true,
            "physical_plan" => has_physical_plan = true,
            _ => {}
        }
        last_section = Some((plan_type, body));
    }

    if expectation.require_physical_plan && !has_physical_plan {
        let detail = format_missing_plan_detail(last_section);
        return Err(DataFusionError::Plan(format!(
            "EXPLAIN output omitted physical_plan{detail}"
        )));
    }
    if expectation.require_logical_plan && !has_logical_plan {
        let detail = format_missing_plan_detail(last_section);
        return Err(DataFusionError::Plan(format!(
            "EXPLAIN output omitted logical_plan{detail}"
        )));
    }
    Ok(())
}

/// Wrapper around DataFusion that normalizes float output and fails on
/// swallowed `EXPLAIN` planning errors for sqllogictest.
struct DataFusionFloatWrapper {
    ctx: SessionContext,
    inner: DataFusion,
    query_timeout: Duration,
}

impl DataFusionFloatWrapper {
    fn new(
        ctx: SessionContext,
        relative_path: PathBuf,
        pb: ProgressBar,
        query_timeout: Duration,
    ) -> Self {
        let inner = DataFusion::new(ctx.clone(), relative_path, pb);
        Self {
            ctx,
            inner,
            query_timeout,
        }
    }

    fn explain_expectation(&self, sql: &str) -> Option<ExplainExpectation> {
        if !starts_with_explain_keyword(sql) {
            return None;
        }
        let state = self.ctx.state();
        let dialect = state.config_options().sql_parser.dialect;
        let Ok(DFStatement::Explain(explain)) = state.sql_to_statement(sql, &dialect)
        else {
            return None;
        };
        if explain.options.analyze {
            return None;
        }
        let explain_config = &state.config_options().explain;
        let format = if explain.options.verbose {
            &ExplainFormat::Indent
        } else {
            explain
                .options
                .format
                .as_ref()
                .unwrap_or(&explain_config.format)
        };
        Some(match format {
            ExplainFormat::Indent => ExplainExpectation {
                require_logical_plan: !explain_config.physical_plan_only,
                require_physical_plan: !explain_config.logical_plan_only,
            },
            ExplainFormat::Tree => ExplainExpectation {
                require_logical_plan: false,
                require_physical_plan: true,
            },
            ExplainFormat::PostgresJSON | ExplainFormat::Graphviz => ExplainExpectation {
                require_logical_plan: true,
                require_physical_plan: false,
            },
        })
    }

    fn validate_explain_output(&self, sql: &str, output: &DFOutput) -> Result<()> {
        let Some(expectation) = self.explain_expectation(sql) else {
            return Ok(());
        };
        let rows = match output {
            DBOutput::Rows { rows, .. } => rows.as_slice(),
            _ => &[],
        };
        validate_explain_rows(rows, expectation)
    }
}

#[async_trait::async_trait]
impl AsyncDB for DataFusionFloatWrapper {
    type Error = <DataFusion as AsyncDB>::Error;
    type ColumnType = <DataFusion as AsyncDB>::ColumnType;

    async fn run(
        &mut self,
        sql: &str,
    ) -> std::result::Result<DBOutput<Self::ColumnType>, Self::Error> {
        let output =
            with_harness_timeout(self.query_timeout, self.inner.run(sql)).await??;
        self.validate_explain_output(sql, &output)?;
        Ok(normalize_output(output))
    }

    async fn sleep(duration: Duration) {
        tokio::time::sleep(duration).await;
    }

    async fn shutdown(&mut self) {
        self.inner.shutdown().await;
    }

    fn engine_name(&self) -> &str {
        ENGINE_NAME
    }
}

#[cfg(test)]
mod tests {
    use super::super::common::wildcard_column_validator;
    use super::*;
    use datafusion_sqllogictest::value_normalizer;

    #[test]
    fn numeric_comparison_respects_expected_precision() {
        use BinaryFloatPrecision::{Float32, Float64};

        for (actual, expected, rounded, exact) in [
            ("2000.654321", "2000.654321", true, true),
            ("2000.654321", "2000.65", true, false),
            ("1200.2", "1200.200000", true, true),
            ("-0.000058333333", "0", true, false),
            ("10", "10.00", true, true),
            ("2000.654321", "2000.66", false, false),
            ("2000.65", "2000.654321", false, false),
            ("3000.000001", "3000.01", false, false),
            ("20.25", "20.27", false, false),
            ("20.25", "20.26", false, false),
            ("0.006", "0", false, false),
            ("0.005", "0", true, false),
            ("3", "4", false, false),
            ("NaN", "nan", true, true),
            ("inf", "Infinity", true, true),
            ("-inf", "-Infinity", true, true),
            ("NaN", "1", false, false),
            ("NaN", "inf", false, false),
            ("NaN", "-inf", false, false),
            ("inf", "-inf", false, false),
            ("inf", "1", false, false),
            ("-inf", "1", false, false),
            ("1e400", "inf", false, false),
            ("NULL", "NULL", true, true),
            ("NULL", "0", false, false),
        ] {
            for (exact_mode, equal) in [(false, rounded), (true, exact)] {
                assert_eq!(
                    numeric_values_equal(actual, expected, exact_mode, None),
                    equal,
                    "{actual} compared with {expected}, exact={exact_mode}"
                );
            }
        }

        for (actual, expected, precision, rounded) in [
            ("32189.065000000002", "32189.06", Some(Float64), true),
            ("42198.145000000004", "42198.14", Some(Float64), true),
            ("40051.354999999996", "40051.36", Some(Float64), true),
            ("-32189.065000000002", "-32189.06", Some(Float64), true),
            ("1.005000114440918", "1.00", Some(Float32), true),
            ("32189.06500000001", "32189.06", Some(Float64), false),
            ("32189.07", "32189.06", Some(Float64), false),
            ("1.01", "1.00", Some(Float32), false),
            ("32189.065000000002", "32189.06", None, false),
            (
                "123456789012345678.123456789012345679",
                "123456789012345678.123456789012345678",
                None,
                false,
            ),
        ] {
            assert_eq!(
                numeric_values_equal(actual, expected, false, precision),
                rounded
            );
            assert!(!numeric_values_equal(actual, expected, true, precision));
        }

        for (precision, actual, exact_value, outside) in [
            (
                Float32,
                f32::MAX.to_string(),
                format!("{:.0}", f32::MAX),
                f32::MAX.next_down().next_down().to_string(),
            ),
            (
                Float64,
                f64::MAX.to_string(),
                format!("{:.0}", f64::MAX),
                f64::MAX.next_down().next_down().to_string(),
            ),
        ] {
            for sign in ["", "-"] {
                let actual = format!("{sign}{actual}");
                for (expected, rounded) in [(&exact_value, true), (&outside, false)] {
                    let expected = format!("{sign}{expected}");
                    assert_eq!(
                        numeric_values_equal(&actual, &expected, false, Some(precision)),
                        rounded,
                        "{actual} compared with {expected}, {precision:?}"
                    );
                    assert!(!numeric_values_equal(
                        &actual,
                        &expected,
                        true,
                        Some(precision)
                    ));
                    assert!(!numeric_values_equal(&actual, &expected, false, None));
                }
            }
        }
    }

    #[test]
    fn numeric_validation_preserves_text_and_column_identity() {
        use DFColumnType::{Float, Integer, Text};

        let number = "2000.654321";

        COLUMN_TYPES.sync_scope(RefCell::default(), || {
            for (types, cells, expected, equal) in [
                (vec![Text], vec!["10"], "10.00", false),
                (vec![Text], vec!["1.2300"], "1.2300", true),
                (vec![Integer], vec!["10"], "10.00", false),
                (vec![Text], vec!["price 10"], "price 10.00", false),
                (vec![Text], vec!["a  b"], "a b", false),
                (
                    vec![Text, Float],
                    vec!["a  b", number],
                    "a  b 2000.65",
                    true,
                ),
                (
                    vec![Text, Float],
                    vec!["a  b", number],
                    "a b 2000.65",
                    false,
                ),
                (
                    vec![Text, Float],
                    vec!["10", number],
                    "10.00 2000.65",
                    false,
                ),
                (vec![Text, Float], vec!["x ", number], "x  2000.65", true),
                (vec![Float, Text], vec![number, "  x"], "2000.65   x", true),
                (vec![Text, Float], vec!["  x", number], "  x 2000.65", true),
                (vec![Float, Text], vec![number, "   "], "2000.65", true),
                (
                    vec![Text, Text, Float],
                    vec!["ad", "Unknown", number],
                    "ad        Unknown   2000.65",
                    true,
                ),
                (
                    vec![Text, Text, Float],
                    vec!["a  b", "Unknown", number],
                    "a b        Unknown 2000.65",
                    false,
                ),
                (
                    vec![Float, Text],
                    vec![number, "  x"],
                    "2000.65       x",
                    true,
                ),
                (vec![Float, Text], vec![number, "  x"], "2000.65  x", false),
                (vec![Text, Float], vec!["x ", number], "x     2000.65", true),
                (vec![Text, Float], vec!["x ", number], "x 2000.65", false),
                (
                    vec![Text, Text, Float],
                    vec!["x", "", number],
                    "x     2000.65",
                    true,
                ),
                (
                    vec![Text, Text, Float],
                    vec!["x", "", number],
                    "x 2000.65",
                    false,
                ),
            ] {
                let actual = normalize_rows(
                    &types,
                    vec![cells.into_iter().map(str::to_string).collect()],
                );
                assert_eq!(
                    numeric_validator::<false>(
                        value_normalizer,
                        &actual,
                        &[expected.to_string()]
                    ),
                    equal,
                    "{actual:?} compared with {expected}"
                );
            }
            normalize_rows(&[Text, Float], vec![]);
            assert!(!numeric_validator::<false>(
                value_normalizer,
                &[vec!["10".to_string()]],
                &["10.00".to_string()]
            ));

            let expected = ["32189.06".to_string()];
            let rows = vec![vec!["32189.065000000002".to_string()]];
            let actual = normalize_rows_with_precision(
                &[Float],
                rows.clone(),
                vec![Some(BinaryFloatPrecision::Float64)],
            );
            assert!(numeric_validator::<false>(
                value_normalizer,
                &actual,
                &expected
            ));
            assert!(!numeric_validator::<true>(
                value_normalizer,
                &actual,
                &expected
            ));
            let decimal = normalize_rows(&[Float], rows);
            assert!(!numeric_validator::<false>(
                value_normalizer,
                &decimal,
                &expected
            ));
        });
        assert!(!numeric_validator::<false>(
            value_normalizer,
            &[vec!["10".to_string()]],
            &["10.00".to_string()]
        ));
    }

    #[tokio::test]
    async fn numeric_column_scopes_are_isolated() {
        let check = |ty, equal| {
            with_numeric_columns(async move {
                let actual = normalize_rows(&[ty], vec![vec!["10".to_string()]]);
                tokio::task::yield_now().await;
                assert_eq!(
                    numeric_validator::<true>(
                        value_normalizer,
                        &actual,
                        &["10.00".to_string()]
                    ),
                    equal
                );
            })
        };
        tokio::join!(
            check(DFColumnType::Float, true),
            check(DFColumnType::Text, false)
        );
    }

    #[tokio::test]
    async fn numeric_types_reach_check_and_complete_callbacks() {
        for exact in [false, true] {
            with_numeric_columns(async move {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("numeric.slt");
                let source = "query T\nSELECT '10';\n----\n10.00\n\nquery T\nSELECT '34 days 0 hours 0 mins 0 secs';\n----\n34\n\nquery R\nSELECT CAST('2000.654321' AS DECIMAL(15, 6));\n----\n2000.65\n";
                std::fs::write(&path, source).unwrap();
                let mut runner = sqllogictest::Runner::new(|| async {
                    Ok(DataFusionFloatWrapper::new(
                        SessionContext::new(),
                        PathBuf::from("numeric.slt"),
                        ProgressBar::hidden(),
                        Duration::from_secs(5),
                    ))
                });
                runner.with_validator(result_validator(exact));
                runner.with_normalizer(value_normalizer);
                let records = sqllogictest::parse::<DFColumnType>(source).unwrap();
                for record in records {
                    if let sqllogictest::Record::Query { ref sql, .. } = record {
                        let error = sql.starts_with("SELECT '") || exact;
                        assert_eq!(runner.run_async(record).await.is_err(), error);
                    }
                }
                runner.update_test_file(&path, " ", result_validator(exact), value_normalizer, wildcard_column_validator).await.unwrap();
                let updated = std::fs::read_to_string(path).unwrap();
                assert!(updated.contains("----\n10\n"));
                assert!(updated.contains("----\n34 days 0 hours 0 mins 0 secs\n"));
                let expected = if exact { "2000.654321" } else { "2000.65" };
                assert!(updated.contains(&format!("----\n{expected}\n")), "{updated}");
            }).await;
        }
    }

    #[tokio::test]
    async fn execution_suite_requires_exact_numerics_by_default() {
        use crate::test_support::{test_options, test_tree};

        let rounded_query =
            "query R\nSELECT CAST('2000.654321' AS DECIMAL(15, 6));\n----\n2000.65\n";
        let compatibility_query = format!("# TPC_DATASET: none\n{rounded_query}");
        let tree = test_tree(&[
            ("execution/synthetic/rounded.slt", rounded_query),
            ("compatibility/execution/rounded.slt", &compatibility_query),
        ]);
        let scratch = tempfile::tempdir().unwrap();
        let roots =
            TestCaseRoots::new(tree.path().to_path_buf(), scratch.path().to_path_buf())
                .unwrap();

        // Cross-engine compatibility suites keep authored-scale tolerance by default
        // and tighten only when --exact-numerics is explicitly requested.
        let mut compat_default =
            test_options(&["compatibility/execution/rounded.slt"], 1);
        compat_default.exact_scope = true;
        let stats = run_tests(&compat_default, &roots).await.unwrap();
        assert_eq!((stats.num_files, stats.num_tests), (1, 1));

        let mut compat_exact = compat_default.clone();
        compat_exact.exact_numerics = true;
        assert!(run_tests(&compat_exact, &roots).await.is_err());

        // DataFusion-owned execution/ suites require exact numerics by default,
        // including in --complete mode.
        let mut exec_default = test_options(&["execution/synthetic/rounded.slt"], 1);
        exec_default.exact_scope = true;
        assert!(run_tests(&exec_default, &roots).await.is_err());

        let mut exec_complete = exec_default.clone();
        exec_complete.complete = true;
        run_tests(&exec_complete, &roots).await.unwrap();
        let updated =
            std::fs::read_to_string(tree.path().join("execution/synthetic/rounded.slt"))
                .unwrap();
        assert!(updated.contains("----\n2000.654321\n"), "{updated}");
        let stats = run_tests(&exec_default, &roots).await.unwrap();
        assert_eq!((stats.num_files, stats.num_tests), (1, 1));
    }

    #[test]
    fn whole_day_interval_requires_one_complete_cell_and_zero_seconds() {
        for (input, expected) in [
            ("34 days 0 hours 0 mins 0 secs", Some("34")),
            ("-34 days 0 hours 0 mins 0.000 secs", Some("-34")),
            ("34 days 0 hours 0 mins -0e-200 secs", Some("34")),
            ("34 days 0 hours 0 mins 0.00000000000000001 secs", None),
            ("34 days 0 hours 0 mins 1e-400 secs", None),
            ("1 0 days 0 hours 30 mins 0 secs", None),
            ("34 days 0 hours 0 mins 0 secsSuffix", None),
            ("37 1992-06-03 2 34 days 0 hours 0 mins 0 secs", None),
        ] {
            assert_eq!(whole_day_interval_days(input), expected, "{input}");
        }
    }

    #[test]
    fn interval_comparison_preserves_text_and_mixed_column_values() {
        use DFColumnType::{Another, Float, Text};

        let interval = "34 days 0 hours 0 mins 0 secs";
        let fractional_interval = "34 days 0 hours 0 mins 0.000000000 secs";
        COLUMN_TYPES.sync_scope(RefCell::default(), || {
            for (types, cells, expected, rounded, exact) in [
                (vec![Text], vec![interval], "34", false, false),
                (vec![Text], vec!["34"], interval, false, false),
                (
                    vec![Text, Text],
                    vec!["34 days", "0 hours 0 mins 0 secs"],
                    "34",
                    false,
                    false,
                ),
                (vec![Another], vec![interval], "34", false, false),
                (vec![Another], vec!["34"], interval, false, false),
                (vec![Another], vec![interval], interval, true, true),
                (vec![Another], vec![fractional_interval], interval, true, true),
                (vec![Another], vec![interval], fractional_interval, true, true),
                (
                    vec![Another],
                    vec![fractional_interval],
                    "34 days 0 hours 0 mins -0e-200 secs",
                    true,
                    true,
                ),
                (
                    vec![Another],
                    vec!["-34 days 0 hours 0 mins 0.000 secs"],
                    "-34 days 0 hours 0 mins 0 secs",
                    true,
                    true,
                ),
                (
                    vec![Another],
                    vec!["-34 days 0 hours 0 mins 0.000 secs"],
                    interval,
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec!["34 days 0 hours 0 mins 0.00000000000000001 secs"],
                    "34",
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec![interval],
                    "34 days 0 hours 0 mins 1e-400 secs",
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec![fractional_interval],
                    "34 days 0 hours 0 mins 0 secsSuffix",
                    false,
                    false,
                ),
                (
                    vec![Another],
                    vec![fractional_interval],
                    "340 days 0 hours 0 mins 0 secs",
                    false,
                    false,
                ),
                (vec![Text], vec![fractional_interval], interval, false, false),
                (
                    vec![Another, Text, Float],
                    vec![fractional_interval, interval, "2000.654321"],
                    "34 days 0 hours 0 mins 0 secs 34 days 0 hours 0 mins 0 secs 2000.65",
                    true,
                    false,
                ),
                (
                    vec![Text, Another, Float],
                    vec![interval, interval, "2000.654321"],
                    "34 days 0 hours 0 mins 0 secs 34 days 0 hours 0 mins 0.000 secs 2000.654321",
                    true,
                    true,
                ),
                (
                    vec![Text, Another, Float],
                    vec![interval, interval, "2000.654321"],
                    "34 34 2000.654321",
                    false,
                    false,
                ),
                (
                    vec![Another, Text],
                    vec![fractional_interval, interval],
                    "34 days 0 hours 0 mins 0 secs 34 days 0 hours 0 mins 0.000 secs",
                    false,
                    false,
                ),
                (
                    vec![Another, Text],
                    vec![fractional_interval, "tail"],
                    "34 days 0 hours 0 mins 0 secsSuffix tail",
                    false,
                    false,
                ),
                (
                    vec![Another, Text],
                    vec![fractional_interval, "days 0 hours 0 mins 0 secs"],
                    "34 days 0 hours 0 mins 0 secs",
                    false,
                    false,
                ),
            ] {
                let actual = normalize_rows(
                    &types,
                    vec![cells.into_iter().map(str::to_string).collect()],
                );
                for (exact_mode, equal) in [(false, rounded), (true, exact)] {
                    assert_eq!(
                        result_validator(exact_mode)(
                            value_normalizer,
                            &actual,
                            &[expected.to_string()],
                        ),
                        equal,
                        "{actual:?} compared with {expected}, exact={exact_mode}"
                    );
                }
            }
        });
    }

    #[test]
    fn explain_validation_rejects_errors_and_missing_plans() {
        fn row(cells: &[&str]) -> Vec<String> {
            cells.iter().map(|&cell| cell.to_string()).collect()
        }

        for sql in [
            "EXPLAIN SELECT 1",
            "  explain select 1",
            "-- comment\n/* outer /* inner */ */ EXPLAIN FORMAT TREE SELECT 1",
            "EXPLAIN/* comment */ SELECT 1",
            "EXPLAIN(FORMAT TREE) SELECT 1",
        ] {
            assert!(starts_with_explain_keyword(sql), "{sql}");
        }
        for sql in [
            "SELECT 1",
            "-- EXPLAIN\nSELECT 1",
            "\"EXPLAIN\" SELECT 1",
            "EXPLAINED SELECT 1",
            "/* unclosed EXPLAIN SELECT 1",
        ] {
            assert!(!starts_with_explain_keyword(sql), "{sql}");
        }

        let both = ExplainExpectation {
            require_logical_plan: true,
            require_physical_plan: true,
        };
        let logical_only = ExplainExpectation {
            require_logical_plan: true,
            require_physical_plan: false,
        };
        let physical_only = ExplainExpectation {
            require_logical_plan: false,
            require_physical_plan: true,
        };

        validate_explain_rows(
            &[
                row(&["logical_plan"]),
                row(&["01)Projection: Int64(1)"]),
                row(&["02)--EmptyRelation"]),
                row(&["physical_plan", "PlaceholderRowExec"]),
            ],
            both,
        )
        .unwrap();

        validate_explain_rows(
            &[
                row(&["logical_plan after check_error", "SAME TEXT AS ABOVE"]),
                row(&["logical_plan", "Projection: Utf8(\"physical_plan_error\")"]),
                row(&["physical_plan"]),
                row(&["01)ProjectionExec: expr=[physical_plan_error]"]),
                row(&["02)--PlaceholderRowExec"]),
            ],
            both,
        )
        .unwrap();

        let err = validate_explain_rows(
            &[
                row(&["logical_plan", "CreateMemoryTable"]),
                row(&["physical_plan_error", "boom"]),
            ],
            both,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("EXPLAIN reported physical_plan_error: boom"),
            "{err}"
        );

        let err = validate_explain_rows(
            &[
                row(&["logical_plan", "CreateMemoryTable"]),
                row(&["physical_plan_error"]),
                row(&["01)first line"]),
                row(&["02)second line"]),
            ],
            both,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("EXPLAIN reported physical_plan_error")
                && err.contains("01)first line")
                && err.contains("02)second line"),
            "{err}"
        );

        let err = validate_explain_rows(
            &[row(&["logical_plan_error", "bad logical plan"])],
            logical_only,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("EXPLAIN reported logical_plan_error: bad logical plan"),
            "{err}"
        );

        let err = validate_explain_rows(&[row(&["logical_plan", "EmptyRelation"])], both)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("EXPLAIN output omitted physical_plan"),
            "{err}"
        );

        let err = validate_explain_rows(
            &[
                row(&["initial_logical_plan", "EmptyRelation"]),
                row(&["logical_plan after my_rule", "rule failed"]),
            ],
            logical_only,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("EXPLAIN output omitted logical_plan")
                && err.contains("logical_plan after my_rule")
                && err.contains("rule failed"),
            "{err}"
        );

        validate_explain_rows(&[row(&["logical_plan", "EmptyRelation"])], logical_only)
            .unwrap();
        validate_explain_rows(
            &[row(&["physical_plan", "PlaceholderRowExec"])],
            physical_only,
        )
        .unwrap();
        let err = validate_explain_rows(
            &[row(&["logical_plan", "EmptyRelation"])],
            physical_only,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("EXPLAIN output omitted physical_plan"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn wrapper_rejects_explain_physical_plan_error_and_allows_valid_forms() {
        let failing_sql = "EXPLAIN CREATE TABLE explain_error_t (a INT)";

        // Confirm raw DataFusion embeds physical_plan_error into an Ok result.
        let mut raw = DataFusion::new(
            SessionContext::new(),
            PathBuf::from("explain.slt"),
            ProgressBar::hidden(),
        );
        let DBOutput::Rows { rows, .. } = raw.run(failing_sql).await.unwrap() else {
            panic!("expected EXPLAIN rows");
        };
        assert!(
            rows.iter()
                .any(|row| row.first().map(String::as_str) == Some("physical_plan_error")),
            "expected DataFusion EXPLAIN to embed physical_plan_error, got {rows:?}"
        );

        let mut wrapper = DataFusionFloatWrapper::new(
            SessionContext::new(),
            PathBuf::from("explain.slt"),
            ProgressBar::hidden(),
            Duration::from_secs(5),
        );
        for sql in [
            failing_sql,
            "/* leading comment */ explain create table explain_error_t (a INT)",
        ] {
            let error = wrapper
                .run(sql)
                .await
                .err()
                .expect("wrapper must reject EXPLAIN errors")
                .to_string();
            assert!(
                error.contains("EXPLAIN reported physical_plan_error"),
                "{sql}: {error}"
            );
        }

        // statement ok in sqllogictest must fail when EXPLAIN embeds an error.
        let mut runner = sqllogictest::Runner::new(|| async {
            Ok(DataFusionFloatWrapper::new(
                SessionContext::new(),
                PathBuf::from("explain.slt"),
                ProgressBar::hidden(),
                Duration::from_secs(5),
            ))
        });
        let records = sqllogictest::parse::<DFColumnType>(&format!(
            "statement ok\n{failing_sql};\n"
        ))
        .unwrap();
        let statement = records
            .into_iter()
            .find(|record| matches!(record, sqllogictest::Record::Statement { .. }))
            .expect("parsed statement ok record");
        let error = runner.run_async(statement).await.unwrap_err().to_string();
        assert!(error.contains("physical_plan_error"), "{error}");

        // Valid EXPLAIN variants and session config toggles must continue to pass.
        for sql in [
            "EXPLAIN SELECT 1",
            "EXPLAIN VERBOSE SELECT 1",
            "EXPLAIN FORMAT TREE SELECT 1",
            "EXPLAIN ANALYZE SELECT 1",
            "SET datafusion.explain.physical_plan_only = true",
            "EXPLAIN SELECT 1",
            "SET datafusion.explain.physical_plan_only = false",
            "SET datafusion.explain.logical_plan_only = true",
            "EXPLAIN SELECT 1",
            failing_sql,
            "SET datafusion.explain.logical_plan_only = false",
        ] {
            wrapper
                .run(sql)
                .await
                .unwrap_or_else(|error| panic!("{sql} failed unexpectedly: {error}"));
        }
    }
}
