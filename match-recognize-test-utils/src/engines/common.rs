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

//! File execution, normalization, and parsing shared by the test engines.

pub use super::discovery::{
    TestFile, discover_test_files, discover_test_files_with_exact_filters,
};
pub use super::reporting::{FileExecutionResult, TestStats};
use bigdecimal::BigDecimal;
use datafusion::arrow::array::{
    Array, DurationMicrosecondArray, DurationMillisecondArray, DurationNanosecondArray,
    DurationSecondArray, IntervalDayTimeArray, IntervalMonthDayNanoArray,
};
use datafusion::arrow::datatypes::{
    DataType, IntervalMonthDayNano, IntervalUnit, TimeUnit,
};
use datafusion::common::{DataFusionError, Result};
use datafusion_sqllogictest::{Filter, should_skip_record, value_normalizer};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use serde_json::Value as JsonValue;
use sqllogictest::{
    AsyncDB, ColumnType, Condition, Injected, MakeConnection, Record, RecordOutput,
    Validator, parse_file, update_record_with_output,
};
use std::cell::OnceCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, HashMap, hash_map::Entry};
use std::future::Future;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;
use std::time::Duration;

use super::discovery::{
    active_content_filters, eligible_content_filters, is_root_scoped_filter,
    matches_content_filter, normalize_lexical_path, split_filter,
};
use super::test_cases::{
    SqlTestParseError, derived_query_sql_by_line, is_derived_query_placeholder,
    parse_test_case_file, validate_completed_derived_queries,
};

tokio::task_local! {
    // The SLT runner can accept or record DB errors as expectations. Preserve
    // harness expiry independently across all connections for this file.
    static HARNESS_TIMEOUT: OnceCell<String>;
}

pub(super) async fn with_harness_timeout<T>(
    duration: Duration,
    query: impl Future<Output = T>,
) -> Result<T> {
    tokio::time::timeout(duration, query).await.map_err(|_| {
        let error = DataFusionError::Execution(format!(
            "Query timed out after {}s",
            duration.as_secs_f64()
        ));
        record_harness_timeout(&error);
        error
    })
}

pub(super) fn record_harness_timeout(error: &DataFusionError) {
    let _ = HARNESS_TIMEOUT.try_with(|expired| {
        expired.get_or_init(|| error.to_string());
    });
}

fn harness_timeout() -> Option<String> {
    HARNESS_TIMEOUT
        .try_with(|expired| expired.get().cloned())
        .ok()
        .flatten()
}

fn file_timeout_error(path: &Path, message: String) -> DataFusionError {
    DataFusionError::Execution(format!("Test file {}: {message}", path.display()))
}

/// Placeholder string used to replace workspace root paths in EXPLAIN output.
/// This ensures test files are machine-independent and can be run anywhere.
const WORKSPACE_ROOT_PLACEHOLDER: &str = "WORKSPACE_ROOT";

/// Lazily computed list of path prefixes that may appear in sqllogictest files
/// for the workspace root directory. The prefixes are ordered from longest to
/// shortest to avoid partial replacements.
static WORKSPACE_ROOT_PATH_PREFIXES: OnceLock<Vec<String>> = OnceLock::new();

/// Compute all possible variants of the workspace root path that might appear
/// in EXPLAIN output. These will all be normalized to `WORKSPACE_ROOT`.
fn compute_workspace_root_prefixes() -> Vec<String> {
    let workspace_root = crate::tpc_data::workspace_root();

    let canonical = workspace_root
        .canonicalize()
        .unwrap_or_else(|_| workspace_root.to_path_buf());

    let mut prefixes = BTreeSet::new();

    fn insert_variants(prefixes: &mut BTreeSet<String>, value: String) {
        if value.is_empty() {
            return;
        }

        prefixes.insert(value.clone());

        let forward_slash = value.replace('\\', "/");
        prefixes.insert(forward_slash.clone());

        if let Some(stripped) = value.strip_prefix('/') {
            prefixes.insert(stripped.to_string());
        }

        if let Some(stripped) = forward_slash.strip_prefix('/') {
            prefixes.insert(stripped.to_string());
        }
    }

    insert_variants(&mut prefixes, workspace_root.to_string_lossy().into_owned());
    insert_variants(&mut prefixes, canonical.to_string_lossy().into_owned());

    let mut prefixes = prefixes.into_iter().collect::<Vec<_>>();
    // Sort from longest to shortest to avoid partial replacements
    prefixes.sort_by_key(|value| Reverse(value.len()));
    prefixes
}

fn workspace_root_path_prefixes() -> &'static [String] {
    WORKSPACE_ROOT_PATH_PREFIXES
        .get_or_init(compute_workspace_root_prefixes)
        .as_slice()
}

/// Normalize workspace paths in a string value.
///
/// Replaces any machine-specific workspace root paths with `WORKSPACE_ROOT`
/// so that EXPLAIN plans are portable across different development environments.
pub fn normalize_workspace_paths(s: &str) -> String {
    workspace_root_path_prefixes()
        .iter()
        .fold(s.to_string(), |acc, prefix| {
            acc.replace(prefix, WORKSPACE_ROOT_PLACEHOLDER)
        })
}

/// Column validator that treats expected `?` as a wildcard type.
///
/// The `sqllogictest` runner expects this exact function-pointer signature.
#[allow(clippy::ptr_arg)]
pub fn wildcard_column_validator<T: ColumnType>(
    actual: &Vec<T>,
    expected: &Vec<T>,
) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(actual_column, expected_column)| {
                expected_column.to_char() == '?' || actual_column == expected_column
            })
}

/// How to run a sqllogictest file.
pub enum SqllogictestFileMode<'a> {
    Check { filters: &'a [String] },
    Complete,
}

/// Inputs needed to run one `sqllogictest` file.
pub struct SqllogictestFileRunInput<'a> {
    pub test_file: TestFile,
    pub mp: MultiProgress,
    pub mp_style: ProgressStyle,
    pub engine_name: &'a str,
    pub mode: SqllogictestFileMode<'a>,
    pub validator: Validator,
}

/// Run one sqllogictest file through a configured engine connection factory.
///
/// DataFusion and Trino both use this function for scratch setup, record counts,
/// progress reporting, runner construction, validation, and normalization.
pub async fn run_sqllogictest_file<D, MakeConn, MakeConnFut>(
    input: SqllogictestFileRunInput<'_>,
    make_connection: MakeConn,
) -> Result<FileExecutionResult>
where
    D: AsyncDB + 'static,
    MakeConn: Fn(PathBuf, ProgressBar) -> MakeConnFut + Send + Sync + 'static,
    MakeConnFut:
        Future<Output = std::result::Result<D, <D as AsyncDB>::Error>> + Send + 'static,
{
    let SqllogictestFileRunInput {
        test_file,
        mp,
        mp_style,
        engine_name,
        mode,
        validator,
    } = input;
    let TestFile {
        path,
        relative_path,
    } = test_file;
    let path = path.canonicalize()?;
    let LoadedTestRecords {
        records,
        placeholders,
    } = load_test_records::<D::ColumnType>(
        &path,
        matches!(mode, SqllogictestFileMode::Complete),
    )?;
    let count = record_count(&records, engine_name);
    let pb = mp.add(ProgressBar::new(count));
    pb.set_style(mp_style);
    pb.set_message(format!("{relative_path:?}"));

    let mut runner = sqllogictest::Runner::new({
        let relative_path = relative_path.clone();
        let pb = pb.clone();
        move || make_connection(relative_path.clone(), pb.clone())
    });

    let result = HARNESS_TIMEOUT
        .scope(OnceCell::new(), async {
            match mode {
                SqllogictestFileMode::Check { filters } => {
                    runner.with_column_validator(wildcard_column_validator);
                    runner.with_normalizer(value_normalizer);
                    runner.with_validator(validator);
                    let result = run_records_in_runner(
                        path,
                        relative_path,
                        records,
                        runner,
                        filters,
                    )
                    .await;
                    match harness_timeout() {
                        Some(message) => Err(file_timeout_error(&result.path, message)),
                        None => Ok(result),
                    }
                }
                SqllogictestFileMode::Complete => {
                    update_test_file(path, records, placeholders, runner, validator).await
                }
            }
        })
        .await;
    pb.finish_and_clear();
    result
}

async fn update_test_file<D: AsyncDB, M: MakeConnection<Conn = D>>(
    path: PathBuf,
    records: Vec<Record<D::ColumnType>>,
    placeholders: HashMap<u32, String>,
    mut runner: sqllogictest::Runner<D, M>,
    validator: Validator,
) -> Result<FileExecutionResult> {
    // Follow the native updater's per-file halt and include ordering. Stage all
    // output until the selected file and every include have finished running.
    #[derive(Default)]
    struct FileOutput {
        content: String,
        halted: bool,
    }

    let mut stack = vec![FileOutput::default()];
    let mut pending = Vec::new();
    for record in records {
        match record {
            Record::Injected(Injected::BeginInclude(_)) => {
                stack.push(FileOutput::default());
            }
            Record::Injected(Injected::EndInclude(filename)) => {
                pending.push((PathBuf::from(filename), stack.pop().unwrap().content));
            }
            record => {
                let file = stack.last_mut().unwrap();
                let mut record = if file.halted {
                    record
                } else if matches!(record, Record::Halt { .. }) {
                    file.halted = true;
                    record
                } else {
                    let output = runner.apply_record(record.clone()).await;
                    if let Some(message) = harness_timeout() {
                        return Err(file_timeout_error(&path, message));
                    }
                    update_record_with_output(
                        &record,
                        &output,
                        " ",
                        validator,
                        value_normalizer,
                        wildcard_column_validator,
                    )
                    .unwrap_or(record)
                };
                // Completion can change a result query into a query error or a
                // statement, both of which require a terminated SQL body.
                if let Record::Query { loc, sql, .. } | Record::Statement { loc, sql, .. } =
                    &mut record
                    && Path::new(loc.file()) == path
                    && let Some(placeholder) = placeholders.get(&loc.line())
                {
                    sql.clone_from(placeholder);
                }
                use std::fmt::Write as _;
                writeln!(file.content, "{record}")
                    .expect("writing to String cannot fail");
            }
        }
    }
    let content = stack.pop().unwrap().content;
    if !placeholders.is_empty() {
        validate_completed_derived_queries(&path, &content)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
    }
    pending.push((path.clone(), content));
    let staged = pending
        .into_iter()
        .map(|(path, content)| {
            let file = stage_test_file(&path, content.trim_end_matches('\n'))?;
            Ok((path, file))
        })
        .collect::<Result<Vec<_>>>()?;
    for (dest, file) in staged {
        file.persist(dest).map_err(|error| error.error)?;
    }
    Ok(FileExecutionResult {
        path,
        success: 1,
        errors: 0,
        failures: vec![],
    })
}

/// Combine a suite execution result with a cleanup result without losing either error.
pub(super) fn finish_suite_result<T>(
    suite_result: Result<T>,
    cleanup_result: Result<()>,
) -> Result<T> {
    match (suite_result, cleanup_result) {
        (Ok(stats), Ok(())) => Ok(stats),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup_error)) => Err(DataFusionError::Execution(format!(
            "{error}; test_case cleanup also failed: {cleanup_error}"
        ))),
    }
}

/// Format day-time interval components in DataFusion's canonical duration spelling.
pub fn format_day_time_interval(
    days: u64,
    hours: u8,
    mins: u8,
    secs: u8,
    fraction: Option<&str>,
    negative: bool,
) -> String {
    let fraction = fraction.filter(|value| value.bytes().any(|byte| byte != b'0'));
    let seconds = match fraction {
        Some(fraction) => format!("{secs}.{fraction}"),
        None => secs.to_string(),
    };
    let sign = |nonzero| if negative && nonzero { "-" } else { "" };
    format!(
        "{}{days} days {}{hours} hours {}{mins} mins {}{seconds} secs",
        sign(days != 0),
        sign(hours != 0),
        sign(mins != 0),
        sign(secs != 0 || fraction.is_some()),
    )
}

/// Whether a declared Trino column type is a day-time interval.
pub fn is_trino_day_time_interval(trino_type: &str) -> bool {
    trino_type.eq_ignore_ascii_case("interval day to second")
}

/// Whether a declared Trino column type is a naive (time-zone-less) timestamp.
pub fn is_trino_naive_timestamp(trino_type: &str) -> bool {
    let upper = trino_type.to_ascii_uppercase();
    upper.starts_with("TIMESTAMP") && !upper.contains("WITH TIME ZONE")
}

/// Convert a declared Trino day-time interval to DataFusion duration spelling.
/// Trino prefixes one sign for the whole value, including negative sub-day values.
/// See Trino 484's SqlIntervalDayTime.formatLegacy for this client's wire format.
pub fn format_trino_interval(value: &str) -> Option<String> {
    let (negative, value) = value
        .strip_prefix('-')
        .map_or((false, value), |value| (true, value));
    let (days, clock) = value.split_once(' ')?;
    let mut clock = clock.split(':');
    let hours = clock.next()?;
    let mins = clock.next()?;
    let (secs, fraction) = clock.next()?.split_once('.')?;
    if clock.next().is_some()
        || [days, hours, mins, secs, fraction].iter().any(|part| {
            part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return None;
    }
    let days = days.parse::<u64>().ok()?;
    let hours = hours.parse::<u8>().ok()?;
    let mins = mins.parse::<u8>().ok()?;
    let secs = secs.parse::<u8>().ok()?;
    if hours >= 24 || mins >= 60 || secs >= 60 {
        return None;
    }
    Some(format_day_time_interval(
        days,
        hours,
        mins,
        secs,
        Some(fraction),
        negative,
    ))
}

/// Convert a declared Trino naive timestamp (`YYYY-MM-DD HH:MM:SS[.frac]`) to
/// Arrow/DataFusion ISO-8601 spelling (`YYYY-MM-DDTHH:MM:SS[.frac]`).
///
/// Fractional seconds use 0, 3, 6, or 9 digits to match Arrow's default timestamp
/// display; fractions with more than 9 significant digits are kept verbatim.
pub fn format_trino_timestamp(value: &str) -> Option<String> {
    let (date, time) = value.split_once(' ')?;
    let mut date_parts = date.split('-');
    let (year, month, day) = (date_parts.next()?, date_parts.next()?, date_parts.next()?);
    if date_parts.next().is_some()
        || year.len() != 4
        || month.len() != 2
        || day.len() != 2
        || [year, month, day]
            .iter()
            .any(|part| !part.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    let (clock, fraction) = match time.split_once('.') {
        Some((clock, fraction)) => (clock, Some(fraction)),
        None => (time, None),
    };
    let mut clock_parts = clock.split(':');
    let (hour, min, sec) = (
        clock_parts.next()?,
        clock_parts.next()?,
        clock_parts.next()?,
    );
    if clock_parts.next().is_some()
        || hour.len() != 2
        || min.len() != 2
        || sec.len() != 2
        || [hour, min, sec]
            .iter()
            .any(|part| !part.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    if let Some(fraction) = fraction
        && (fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    match fraction.filter(|frac| frac.bytes().any(|byte| byte != b'0')) {
        Some(fraction) => {
            let sig_len = fraction.trim_end_matches('0').len();
            let width = match sig_len {
                1..=3 => 3,
                4..=6 => 6,
                7..=9 => 9,
                _ => fraction.len(),
            };
            let fraction = &fraction[..fraction.len().min(width)];
            Some(format!("{date}T{clock}.{fraction:0<width$}"))
        }
        None => Some(format!("{date}T{clock}")),
    }
}

/// Render a Trino JSON value with type-aware interval and naive-timestamp normalization.
pub fn format_trino_json_value(value: &JsonValue, trino_type: Option<&str>) -> String {
    match value {
        JsonValue::Null => "NULL".to_string(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => n.to_string(),
        JsonValue::String(s) => match trino_type {
            Some(ty) if is_trino_day_time_interval(ty) => {
                format_trino_interval(s).unwrap_or_else(|| s.clone())
            }
            Some(ty) if is_trino_naive_timestamp(ty) => {
                format_trino_timestamp(s).unwrap_or_else(|| s.clone())
            }
            _ => s.clone(),
        },
        other => other.to_string(),
    }
}

const NANOS_PER_SEC: i128 = 1_000_000_000;
const NANOS_PER_MIN: i128 = 60 * NANOS_PER_SEC;
const NANOS_PER_HOUR: i128 = 60 * NANOS_PER_MIN;
const NANOS_PER_DAY: i128 = 24 * NANOS_PER_HOUR;

fn format_day_time_nanos(days: i32, nanos: i128) -> String {
    let total_nanos = i128::from(days) * NANOS_PER_DAY + nanos;
    let negative = total_nanos < 0;
    let abs_nanos = total_nanos.unsigned_abs();
    let days = (abs_nanos / NANOS_PER_DAY as u128) as u64;
    let rem = abs_nanos % NANOS_PER_DAY as u128;
    let hours = (rem / NANOS_PER_HOUR as u128) as u8;
    let rem = rem % NANOS_PER_HOUR as u128;
    let mins = (rem / NANOS_PER_MIN as u128) as u8;
    let rem = rem % NANOS_PER_MIN as u128;
    let secs = (rem / NANOS_PER_SEC as u128) as u8;
    let subsec_nanos = (rem % NANOS_PER_SEC as u128) as u32;
    let fraction = if subsec_nanos == 0 {
        None
    } else {
        let padded = format!("{subsec_nanos:09}");
        Some(padded.trim_end_matches('0').to_string())
    };
    format_day_time_interval(days, hours, mins, secs, fraction.as_deref(), negative)
}

/// Convert a zero-month Arrow `IntervalMonthDayNano` into DataFusion's canonical
/// day-time duration spelling. Month-bearing intervals return `None`.
pub fn format_arrow_day_time_interval(value: IntervalMonthDayNano) -> Option<String> {
    if value.months != 0 {
        return None;
    }
    Some(format_day_time_nanos(
        value.days,
        i128::from(value.nanoseconds),
    ))
}

/// Format an Arrow day-time interval or duration cell in DataFusion's canonical
/// duration spelling. Returns `None` for NULL, non-interval, or month-bearing values.
pub fn format_arrow_day_time_value(column: &dyn Array, row_idx: usize) -> Option<String> {
    if column.is_null(row_idx) {
        return None;
    }
    match column.data_type() {
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            let array = column
                .as_any()
                .downcast_ref::<IntervalMonthDayNanoArray>()?;
            format_arrow_day_time_interval(array.value(row_idx))
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            let array = column.as_any().downcast_ref::<IntervalDayTimeArray>()?;
            let value = array.value(row_idx);
            Some(format_day_time_nanos(
                value.days,
                i128::from(value.milliseconds) * 1_000_000,
            ))
        }
        DataType::Duration(TimeUnit::Second) => {
            let array = column.as_any().downcast_ref::<DurationSecondArray>()?;
            Some(format_day_time_nanos(
                0,
                i128::from(array.value(row_idx)) * NANOS_PER_SEC,
            ))
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            let array = column.as_any().downcast_ref::<DurationMillisecondArray>()?;
            Some(format_day_time_nanos(
                0,
                i128::from(array.value(row_idx)) * 1_000_000,
            ))
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            let array = column.as_any().downcast_ref::<DurationMicrosecondArray>()?;
            Some(format_day_time_nanos(
                0,
                i128::from(array.value(row_idx)) * 1_000,
            ))
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            let array = column.as_any().downcast_ref::<DurationNanosecondArray>()?;
            Some(format_day_time_nanos(0, i128::from(array.value(row_idx))))
        }
        _ => None,
    }
}

/// Normalize numeric text without rounding finite decimal values.
///
/// Canonicalizes NaN and infinity spellings and preserves unrecognized text.
pub fn normalize_number(s: &str) -> String {
    // Parse decimals before floats: a finite decimal can exceed f64's range.
    if let Ok(value) = BigDecimal::from_str(s) {
        return value.normalized().to_plain_string();
    }
    if let Ok(val) = s.parse::<f64>() {
        if val.is_nan() {
            return "NaN".to_string();
        } else if val == f64::INFINITY {
            return "Infinity".to_string();
        } else if val == f64::NEG_INFINITY {
            return "-Infinity".to_string();
        }
    }

    s.to_string()
}

/// Whether two finite decimal strings differ by strictly less than one unit at `scale`.
pub fn within_decimal_quantum(left: &str, right: &str, scale: i8) -> bool {
    let (Ok(left), Ok(right)) = (BigDecimal::from_str(left), BigDecimal::from_str(right))
    else {
        return false;
    };
    let same_sign = left.sign() == right.sign();
    let (left, right) = (left.abs(), right.abs());
    let quantum = BigDecimal::new(1.into(), i64::from(scale));
    if same_sign {
        let (small, large) = if left <= right {
            (left, right)
        } else {
            (right, left)
        };
        compare_decimal_sum(small, quantum, large).is_gt()
    } else {
        compare_decimal_sum(left, right, quantum).is_lt()
    }
}

/// Compare a sum of nonnegative magnitudes to a third without expanding exponent gaps.
fn compare_decimal_sum(a: BigDecimal, b: BigDecimal, target: BigDecimal) -> Ordering {
    let (small, large) = if a <= b { (a, b) } else { (b, a) };
    if large > target {
        return Ordering::Greater;
    }
    if large.double() < target {
        return Ordering::Less;
    }
    // The two operands of this subtraction are within a factor of two.
    small.cmp(&(target - large))
}

async fn run_records_in_runner<D: AsyncDB, M: MakeConnection<Conn = D>>(
    path: PathBuf,
    relative_path: PathBuf,
    records: Vec<Record<D::ColumnType>>,
    mut runner: sqllogictest::Runner<D, M>,
    filters: &[String],
) -> FileExecutionResult {
    let mut errs = vec![];
    let mut success = 0;
    // Discovery has already selected this file. A filename-only selection also
    // selects its includes; line selectors still use each record's own location.
    let active_filters = active_content_filters(filters);
    let unfiltered = active_filters.is_empty();
    let eligible =
        eligible_content_filters(&relative_path, &active_filters).collect::<Vec<_>>();
    let (root_scoped, substring): (Vec<_>, Vec<_>) = eligible
        .iter()
        .partition(|filter| is_root_scoped_filter(split_filter(filter).0));
    let root_scoped = root_scoped
        .into_iter()
        .map(|filter| split_filter(filter))
        .collect::<Vec<_>>();
    let substring_filters = substring
        .into_iter()
        .filter_map(|filter| {
            let (file, line) = split_filter(filter);
            (!file.is_empty())
                .then(|| (file.replace("::", std::path::MAIN_SEPARATOR_STR), line))
        })
        .collect::<Vec<_>>();
    let selects_entire_file = unfiltered
        || eligible.iter().any(|filter| {
            split_filter(filter).1.is_none()
                && matches_content_filter(&path, &relative_path, filter)
        });
    // An unmatched selector still permits DataFusion's setup exemptions.
    // SQLLogicTest record locations are one-based.
    let no_match = [Filter::from_str(":0").expect("valid line selector")];
    let test_root = path
        .ancestors()
        .nth(relative_path.components().count())
        .filter(|_| !root_scoped.is_empty());
    let mut resolved_sources = HashMap::new();
    for record in records {
        match &record {
            Record::Halt { .. } => break,
            Record::Query { loc, .. } | Record::Statement { loc, .. }
                if !selects_entire_file =>
            {
                // Includes can retain parent components. Match the normalized path
                // while leaving the record's location and include chain intact.
                let source = Path::new(loc.file());
                let source =
                    if source.components().any(|part| part == Component::ParentDir) {
                        resolved_sources
                            .entry(source.to_path_buf())
                            .or_insert_with(|| normalize_lexical_path(source))
                            .as_path()
                    } else {
                        source
                    };
                let root_match = test_root.is_some_and(|root| {
                    source.strip_prefix(root).is_ok_and(|relative_source| {
                        root_scoped.iter().any(|(file, line)| {
                            line.is_none_or(|line| line == loc.line())
                                && matches_content_filter(source, relative_source, file)
                        })
                    })
                });
                let selector_matches = root_match || {
                    let source = source.to_string_lossy();
                    substring_filters.iter().any(|(file, line)| {
                        line.is_none_or(|line| line == loc.line())
                            && source.contains(file.as_str())
                    })
                };
                if !selector_matches && should_skip_record::<D>(&record, &no_match) {
                    continue;
                }
            }
            _ => {}
        }
        let output = runner.run_async(record).await;
        if harness_timeout().is_some() {
            break;
        }
        match output {
            Ok(RecordOutput::Query { .. } | RecordOutput::Statement { .. }) => {
                success += 1;
            }
            Ok(_) => {}
            Err(err) => errs.push(format!("{err}")),
        }
    }

    FileExecutionResult {
        path,
        success,
        errors: errs.len(),
        failures: errs,
    }
}

/// Estimate file progress from the selected engine's conditions before filtering.
fn record_count<CT: ColumnType>(records: &[Record<CT>], engine_name: &str) -> u64 {
    let mut count = 0;
    for record in records {
        let conditions = match record {
            Record::Query { conditions, .. } | Record::Statement { conditions, .. } => {
                conditions
            }
            Record::Halt { .. } => break,
            _ => continue,
        };
        if conditions.iter().all(|condition| match condition {
            Condition::SkipIf { label } => label != engine_name,
            Condition::OnlyIf { label } => label == engine_name,
        }) {
            count += 1;
        }
    }

    count
}

/// Parse authored records and resolve derived query bodies without shifting
/// the file and line of a record or its includes.
///
/// In completion mode, require derived records to be selected directly.
pub fn parse_test_records<CT: ColumnType>(
    path: &Path,
    complete: bool,
) -> Result<Vec<Record<CT>>> {
    load_test_records(path, complete).map(|loaded| loaded.records)
}

/// Parse records and report the SQL owner files read for derived queries.
pub fn parse_test_records_with_dependencies<CT: ColumnType>(
    path: &Path,
) -> Result<(Vec<Record<CT>>, BTreeSet<PathBuf>)> {
    let mut dependency_paths = BTreeSet::new();
    let loaded = load_test_records_with(path, false, |source| {
        let parsed = parse_test_case_file(source)?;
        let (sql, owner_paths) = parsed.derived_query_sql_with_owners(source)?;
        dependency_paths.extend(owner_paths);
        Ok(sql)
    })?;
    Ok((loaded.records, dependency_paths))
}

struct LoadedTestRecords<CT: ColumnType> {
    records: Vec<Record<CT>>,
    // Completion only accepts placeholders from the selected file, keyed by header line.
    placeholders: HashMap<u32, String>,
}

fn load_test_records<CT: ColumnType>(
    path: &Path,
    complete: bool,
) -> Result<LoadedTestRecords<CT>> {
    load_test_records_with(path, complete, derived_query_sql_by_line)
}

fn load_test_records_with<CT: ColumnType>(
    path: &Path,
    complete: bool,
    mut load_derived_sql: impl FnMut(
        &Path,
    ) -> std::result::Result<
        HashMap<usize, String>,
        SqlTestParseError,
    >,
) -> Result<LoadedTestRecords<CT>> {
    let mut load_derived_sql = |source: &Path| {
        load_derived_sql(source)
            .map_err(|error| DataFusionError::External(Box::new(error)))
    };
    let mut derived_sql = HashMap::from([(path.to_path_buf(), load_derived_sql(path)?)]);
    let mut records =
        parse_file(path).map_err(|error| DataFusionError::External(Box::new(error)))?;
    let mut placeholders = HashMap::new();

    for record in &mut records {
        let (Record::Query { sql, loc, .. } | Record::Statement { sql, loc, .. }) =
            record
        else {
            continue;
        };
        if !is_derived_query_placeholder(sql) {
            continue;
        }
        let source = Path::new(loc.file());
        let source_sql = match derived_sql.entry(source.to_path_buf()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(load_derived_sql(source)?),
        };
        let Some(replacement) = source_sql.get(&(loc.line() as usize)) else {
            return Err(DataFusionError::Execution(format!(
                "{loc}: derived query placeholder requires QUERY_FROM_CASE"
            )));
        };
        if complete && source != path {
            return Err(DataFusionError::Execution(format!(
                "{loc}: cannot complete a derived query through an include; select '{}' directly for completion",
                source.display()
            )));
        }
        let authored = std::mem::replace(sql, replacement.clone());
        if complete {
            placeholders.insert(loc.line(), authored);
        }
    }
    Ok(LoadedTestRecords {
        records,
        placeholders,
    })
}

fn stage_test_file(path: &Path, content: &str) -> Result<tempfile::NamedTempFile> {
    let parent = path.parent().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "TestHarness has no parent directory: {}",
            path.display()
        ))
    })?;
    let name = path.file_name().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "TestHarness has no filename: {}",
            path.display()
        ))
    })?;
    let mut file = tempfile::Builder::new()
        .prefix(&format!("{}.complete-", name.to_string_lossy()))
        .tempfile_in(parent)?;
    if !content.is_empty() {
        writeln!(file, "{content}")?;
    }
    file.as_file()
        .set_permissions(std::fs::metadata(path)?.permissions())?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::discovery::logical_test_name;
    use crate::test_support::test_tree;
    use sqllogictest::{DB, DBOutput, DefaultColumnType};
    use std::sync::{Arc, Mutex};

    struct RecordingDb(Arc<Mutex<Vec<String>>>);

    impl DB for RecordingDb {
        type Error = std::io::Error;
        type ColumnType = DefaultColumnType;

        fn run(
            &mut self,
            sql: &str,
        ) -> std::result::Result<DBOutput<Self::ColumnType>, Self::Error> {
            self.0.lock().unwrap().push(sql.to_string());
            if sql == "SELECT missing_column" {
                return Err(std::io::Error::other("unknown column"));
            }
            let Some(("SELECT", value)) = sql.split_once(char::is_whitespace) else {
                return Ok(DBOutput::StatementComplete(0));
            };
            Ok(DBOutput::Rows {
                types: vec![DefaultColumnType::Integer],
                rows: vec![vec![value.trim().trim_end_matches(';').to_string()]],
            })
        }

        fn engine_name(&self) -> &str {
            "recording"
        }
    }

    fn recording_runner(
        observed: &Arc<Mutex<Vec<String>>>,
    ) -> sqllogictest::Runner<RecordingDb, impl MakeConnection<Conn = RecordingDb>> {
        let observed = Arc::clone(observed);
        sqllogictest::Runner::new(move || {
            let db = RecordingDb(Arc::clone(&observed));
            async move { Ok(db) }
        })
    }

    struct TimeoutDb;

    #[async_trait::async_trait]
    impl AsyncDB for TimeoutDb {
        type Error = DataFusionError;
        type ColumnType = DefaultColumnType;

        async fn run(&mut self, sql: &str) -> Result<DBOutput<Self::ColumnType>> {
            if sql == "SELECT timeout;" {
                return with_harness_timeout(Duration::ZERO, std::future::pending())
                    .await;
            }
            Ok(DBOutput::Rows {
                types: vec![DefaultColumnType::Integer],
                rows: vec![vec!["7".to_string()]],
            })
        }

        async fn shutdown(&mut self) {}
    }

    #[tokio::test]
    async fn complete_timeout_discards_updates_to_selected_file_and_includes() {
        let selected = concat!(
            "query I\nSELECT 7;\n----\n0\n\n",
            "include included.slt.part\n\n",
            "query I\nSELECT timeout;\n----\n0\n",
        );
        let included = "query I\nSELECT 7;\n----\n0\n";
        let tree =
            test_tree(&[("selected.slt", selected), ("included.slt.part", included)]);
        let root = tree.path();
        let path = root.join("selected.slt");
        let error = run_sqllogictest_file(
            SqllogictestFileRunInput {
                test_file: TestFile::new(path.clone(), root).unwrap(),
                mp: MultiProgress::new(),
                mp_style: ProgressStyle::default_bar(),
                engine_name: "timeout",
                mode: SqllogictestFileMode::Complete,
                validator: sqllogictest::default_validator,
            },
            |_, _| async { Ok(TimeoutDb) },
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("Query timed out"), "{error}");
        assert_eq!(std::fs::read_to_string(path).unwrap(), selected);
        assert_eq!(
            std::fs::read_to_string(root.join("included.slt.part")).unwrap(),
            included
        );
    }

    #[tokio::test]
    async fn complete_restores_placeholder_when_unterminated_query_becomes_error() {
        let authored = concat!(
            "# CASE_ID: EXS-DERIVED\n",
            "# QUERY_FROM_CASE: EXS-OWNER\n",
            "# QUERY_FROM_FILE: execution/synthetic/owner.slt\n",
            "query I\n/* DERIVED_QUERY */ SELECT 1;\n----\n0\n",
        );
        let tree = test_tree(&[
            (
                "test_files/execution/synthetic/owner.slt",
                "# CASE_ID: EXS-OWNER\nquery I\nSELECT missing_column\n----\n0\n",
            ),
            ("test_files/execution/synthetic/derived.slt", authored),
        ]);
        let root = tree.path().join("test_files");
        let path = root.join("execution/synthetic/derived.slt");
        let observed = Arc::new(Mutex::new(Vec::new()));
        let calls = Arc::clone(&observed);
        run_sqllogictest_file(
            SqllogictestFileRunInput {
                test_file: TestFile::new(path.clone(), &root).unwrap(),
                mp: MultiProgress::new(),
                mp_style: ProgressStyle::default_bar(),
                engine_name: "recording",
                mode: SqllogictestFileMode::Complete,
                validator: sqllogictest::default_validator,
            },
            move |_, _| {
                let db = RecordingDb(Arc::clone(&calls));
                async move { Ok(db) }
            },
        )
        .await
        .unwrap();

        assert_eq!(*observed.lock().unwrap(), ["SELECT missing_column"]);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            authored
                .replace("query I", "query error unknown column")
                .replace("----\n0\n", "")
        );
        let records = parse_test_records::<DefaultColumnType>(&path, false).unwrap();
        assert!(records.iter().any(|record| {
            matches!(record, Record::Query { sql, .. } if sql == "SELECT missing_column;")
        }));
    }

    #[tokio::test]
    async fn broad_selector_preserves_tpcds_line_selection() {
        let relative = PathBuf::from("compatibility/execution/tpcds/sample.slt");
        let tree = test_tree(&[(
            relative.to_str().unwrap(),
            "query I\nSELECT 1;\n----\n1\n\nquery I\nSELECT 2;\n----\n2\n",
        )]);
        let path = tree.path().join(&relative);
        for broad in ["compatibility/execution", "sample.slt"] {
            let observed = Arc::new(Mutex::new(Vec::new()));
            let result = run_records_in_runner(
                path.clone(),
                relative.clone(),
                parse_test_records(&path, false).unwrap(),
                recording_runner(&observed),
                &[broad.into(), "tpcds/sample.slt:6".into()],
            )
            .await;
            assert_eq!(result.errors, 0, "{:?}", result.failures);
            assert_eq!(*observed.lock().unwrap(), ["SELECT 2;"], "{broad}");
        }
    }

    #[tokio::test]
    async fn multiline_derived_test_case_preserves_authored_line_selectors() {
        let tree = test_tree(&[
            (
                "test_files/execution/synthetic/smoke/owner.slt",
                "# CASE_ID: EXS-SMK-001\nquery I\nSELECT\n    1;\n----\n1\n",
            ),
            (
                "test_files/execution/synthetic/smoke/setup.slt.part",
                "statement ok\nCREATE TABLE included_setup (value INT);\n\n\
                 query I\nSELECT 4;\n----\n4\n",
            ),
            (
                "test_files/execution/synthetic/smoke/derived.slt",
                concat!(
                    "# CASE_ID: EXS-SMK-002\n",
                    "# QUERY_FROM_CASE: EXS-SMK-001\n",
                    "# QUERY_FROM_FILE: execution/synthetic/smoke/owner.slt\n",
                    "query I\n/* DERIVED_QUERY */ SELECT 1;\n----\n1\n\n",
                    "include setup.slt.part\n\n",
                    "statement ok\nSELECT 3;\n\n",
                    "query I\nSELECT 2;\n----\n2\n",
                ),
            ),
        ]);
        let derived = tree
            .path()
            .join("test_files/execution/synthetic/smoke/derived.slt");

        let path = derived.canonicalize().unwrap();
        let relative_path = PathBuf::from("execution/synthetic/smoke/derived.slt");
        let records = parse_test_records::<DefaultColumnType>(&path, false).unwrap();
        let include_loc = records
            .iter()
            .find_map(|record| match record {
                Record::Include { loc, .. } => Some(loc),
                _ => None,
            })
            .unwrap();
        assert_eq!(Path::new(include_loc.file()), path);
        assert_eq!(include_loc.line(), 9);

        let setup = "CREATE TABLE included_setup (value INT);";
        let expanded = "SELECT\n    1;";
        for (selector, expected) in [
            (
                "derived.slt",
                &[expanded, setup, "SELECT 4;", "SELECT 3;", "SELECT 2;"][..],
            ),
            ("derived.slt:4", &[expanded, setup][..]),
            ("derived.slt:11", &[setup, "SELECT 3;"][..]),
            ("derived.slt:14", &[setup, "SELECT 2;"][..]),
            ("setup.slt.part:4", &[setup, "SELECT 4;"][..]),
        ] {
            let observed = Arc::new(Mutex::new(Vec::new()));
            let result = run_records_in_runner(
                path.clone(),
                relative_path.clone(),
                records.clone(),
                recording_runner(&observed),
                &[selector.to_string()],
            )
            .await;
            assert_eq!(result.errors, 0, "{selector}: {:?}", result.failures);
            assert_eq!(*observed.lock().unwrap(), expected, "{selector}");
            assert_eq!(result.success, expected.len(), "{selector}");
        }
    }

    #[tokio::test]
    async fn nested_derived_includes_keep_locations_and_complete_directly() {
        let tree = test_tree(&[
            (
                "test_files/execution/synthetic/owner.slt",
                "# CASE_ID: EXS-SMK-OWNER\nquery I\nSELECT\n    17;\n----\n17\n",
            ),
            (
                "test_files/execution/synthetic/derived.slt",
                concat!(
                    "# CASE_ID: EXS-SMK-DERIVED\n",
                    "# QUERY_FROM_CASE: EXS-SMK-OWNER\n",
                    "# QUERY_FROM_FILE: execution/synthetic/owner.slt\n",
                    "query I\nCREATE TABLE t (v INT);\n----\n0\n\n",
                    "query I\n/* DERIVED_QUERY */ SELECT 1;\n----\n0\n",
                ),
            ),
            (
                "test_files/execution/synthetic/setup.slt.part",
                "query I\nSELECT 4;\n----\n4\n",
            ),
            (
                "test_files/execution/synthetic/nested.slt.part",
                "include derived.slt\ninclude setup.slt.part\n",
            ),
            (
                "test_files/execution/synthetic/wrapper.slt",
                "include nested.slt.part\ninclude derived.slt\n",
            ),
        ]);
        let root = tree.path().join("test_files").canonicalize().unwrap();
        let dir = root.join("execution/synthetic");
        let wrapper = dir.join("../synthetic/wrapper.slt");
        let derived = dir.join("derived.slt");
        let records = parse_test_records::<DefaultColumnType>(&wrapper, false).unwrap();
        let queries = records
            .iter()
            .filter_map(|record| match record {
                Record::Query { sql, loc, .. } => Some((
                    sql.as_str(),
                    Path::new(loc.file()).canonicalize().unwrap(),
                    loc.line(),
                )),
                _ => None,
            })
            .collect::<Vec<_>>();
        let setup = "CREATE TABLE t (v INT);";
        let expanded = "SELECT\n    17;";
        assert_eq!(
            queries,
            [
                (setup, derived.clone(), 4),
                (expanded, derived.clone(), 9),
                ("SELECT 4;", dir.join("setup.slt.part"), 1),
                (setup, derived.clone(), 4),
                (expanded, derived.clone(), 9),
            ]
        );

        let observed = Arc::new(Mutex::new(Vec::new()));
        let complete = |path: &Path| {
            let observed = Arc::clone(&observed);
            run_sqllogictest_file::<RecordingDb, _, _>(
                SqllogictestFileRunInput {
                    test_file: TestFile::new(path.to_path_buf(), &root).unwrap(),
                    mp: MultiProgress::new(),
                    mp_style: ProgressStyle::default_bar(),
                    engine_name: "recording",
                    mode: SqllogictestFileMode::Complete,
                    validator: sqllogictest::default_validator,
                },
                move |_, _| {
                    let db = RecordingDb(Arc::clone(&observed));
                    async move { Ok(db) }
                },
            )
        };
        let paths = [
            wrapper.clone(),
            derived.clone(),
            dir.join("owner.slt"),
            dir.join("nested.slt.part"),
            dir.join("setup.slt.part"),
        ];
        let originals = paths.each_ref().map(|path| std::fs::read(path).unwrap());
        let error = complete(&wrapper).await.unwrap_err();
        assert!(
            error.to_string().contains("directly for completion"),
            "{error}"
        );
        assert!(observed.lock().unwrap().is_empty());
        assert_eq!(
            paths.each_ref().map(|path| std::fs::read(path).unwrap()),
            originals
        );

        let result = complete(&dir.join("../synthetic/derived.slt"))
            .await
            .unwrap();
        assert_eq!(result.path, derived);
        let updated = std::fs::read_to_string(&derived).unwrap();
        assert!(updated.contains("/* DERIVED_QUERY */ SELECT 1;\n----\n17\n"));
        let updated_records =
            parse_test_records::<DefaultColumnType>(&derived, false).unwrap();
        assert!(updated_records.iter().any(|record| {
            matches!(record, Record::Statement { sql, .. } if sql.as_str() == setup)
        }));
        assert_eq!(*observed.lock().unwrap(), [setup, expanded]);
        observed.lock().unwrap().clear();

        let result = run_records_in_runner(
            wrapper.clone(),
            PathBuf::from("execution/synthetic/wrapper.slt"),
            parse_test_records(&wrapper, false).unwrap(),
            recording_runner(&observed),
            &[],
        )
        .await;
        assert_eq!(result.errors, 0, "{:?}", result.failures);
        assert_eq!(
            *observed.lock().unwrap(),
            [setup, expanded, "SELECT 4;", setup, expanded]
        );
    }

    #[test]
    fn included_orphaned_placeholders_keep_the_authored_error() {
        let tree = test_tree(&[
            ("wrapper.slt", "include orphan.slt\n"),
            (
                "orphan.slt",
                "query I\n/* DERIVED_QUERY */ SELECT 1;\n----\n1\n",
            ),
        ]);
        let wrapper = tree.path().join("wrapper.slt");
        for complete in [false, true] {
            let error = parse_test_records::<DefaultColumnType>(&wrapper, complete)
                .unwrap_err()
                .to_string();
            assert!(error.contains("orphan.slt:1"), "{error}");
            assert!(
                error.contains("derived query placeholder requires QUERY_FROM_CASE"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn prepared_records_preserve_setup_filters_and_halt_without_rereading() {
        let tree = test_tree(&[(
            "test_case.slt",
            "statement ok\nCREATE TABLE t (v INT);\n\n\
query I\nSELECT 1;\n----\n1\n\n\
query I\nSELECT 2;\n----\n2\n\n\
halt\n\n\
statement ok\nINSERT INTO t VALUES (3);\n",
        )]);
        let path = tree.path().join("test_case.slt").canonicalize().unwrap();
        let records = parse_test_records::<DefaultColumnType>(&path, false).unwrap();
        assert_eq!(record_count(&records, "test"), 3);
        std::fs::remove_file(&path).unwrap();

        let observed = Arc::new(Mutex::new(Vec::new()));
        let result = run_records_in_runner(
            path.clone(),
            PathBuf::from("test_case.slt"),
            records,
            recording_runner(&observed),
            &["test_case.slt:9".parse().unwrap()],
        )
        .await;

        assert_eq!(result.path, path);
        assert_eq!(result.errors, 0, "{:?}", result.failures);
        assert_eq!(
            *observed.lock().unwrap(),
            ["CREATE TABLE t (v INT);", "SELECT 2;"]
        );
    }

    #[tokio::test]
    async fn progress_count_follows_runner_conditions_and_halt() {
        let records = sqllogictest::parse(concat!(
            "statement ok\nCREATE TABLE t (v INT);\n\n",
            "onlyif recording\nquery I\nSELECT 1;\n----\n1\n\n",
            "onlyif other\nquery I\nSELECT 2;\n----\n2\n\n",
            "skipif recording\nonlyif recording\nquery I\nSELECT 3;\n----\n3\n\n",
            "halt\n\nquery I\nSELECT 4;\n----\n4\n",
        ))
        .unwrap();
        let expected_count = record_count(&records, "recording");
        let observed = Arc::new(Mutex::new(Vec::new()));
        let path = PathBuf::from("progress.slt");
        let result = run_records_in_runner(
            path.clone(),
            path,
            records,
            recording_runner(&observed),
            &[],
        )
        .await;

        assert_eq!(result.errors, 0, "{:?}", result.failures);
        assert_eq!(result.success as u64, expected_count);
        assert_eq!(
            *observed.lock().unwrap(),
            ["CREATE TABLE t (v INT);", "SELECT 1;"]
        );
    }

    #[tokio::test]
    async fn wrapper_filter_executes_nested_included_queries() {
        let content = "onlyif recording\nquery I nosort included\nSELECT 2;\n----\n2\n\n\
skipif recording\nquery I\nSELECT 99;\n----\n99\n\n\
query I\nSELECT 3;\n----\n3\n";
        let dir = test_tree(&[
            (
                "execution/smoke/setup.slt.part",
                "statement ok\nCREATE TABLE t (v INT);\n\nquery I\nSELECT 1;\n----\n1\n",
            ),
            ("execution/smoke/leaf.slt.part", content),
            ("execution/smoke/nested.slt.part", "include leaf.slt.part\n"),
            (
                "execution/smoke/wrapper.slt_extra.slt",
                "include ../smoke/setup.slt.part\ninclude nested.slt.part\n\nquery I\nSELECT 4;\n----\n4\n",
            ),
        ]);
        let relative_wrapper = PathBuf::from("execution/smoke/wrapper.slt_extra.slt");
        let test_root = dir.path().canonicalize().unwrap();
        let wrapper = test_root.join(&relative_wrapper);
        let leaf = test_root.join("execution/smoke/leaf.slt.part");
        let logical_wrapper = logical_test_name(&relative_wrapper);
        let logical_line = format!(
            "{}:13",
            logical_test_name(leaf.strip_prefix(&test_root).unwrap())
        );
        let setup = test_root.join("execution/smoke/setup.slt.part");
        let setup_line = format!("{}:4", setup.display());
        let setup_line_with_parent = format!(
            "{}:4",
            test_root
                .join("execution/smoke/../smoke/setup.slt.part")
                .display()
        );
        let wrong_setup_line = format!("{}:5", setup.display());
        let records = parse_test_records(&wrapper, false).unwrap();
        for (selected, expected) in [
            (vec!["wrapper.slt"], vec![1, 2, 3, 4]),
            (vec![wrapper.to_str().unwrap()], vec![1, 2, 3, 4]),
            (vec![test_root.to_str().unwrap()], vec![1, 2, 3, 4]),
            (vec![logical_wrapper.as_str()], vec![1, 2, 3, 4]),
            (vec!["wrapper.slt:1"], vec![]),
            (vec!["wrapper.slt_extra.slt:4"], vec![4]),
            (vec!["leaf.slt.part"], vec![2, 3]),
            (vec!["leaf.slt.part:2"], vec![2]),
            (vec!["", "leaf.slt.part:2"], vec![2]),
            (vec![".slt", "leaf.slt.part:13"], vec![3]),
            (vec![logical_line.as_str()], vec![3]),
            (vec!["wrapper.slt", "leaf.slt.part:2"], vec![1, 2, 3, 4]),
            (
                vec![
                    "execution/smoke/wrapper.slt",
                    "execution/smoke/wrapper.slt_extra.slt:4",
                ],
                vec![4],
            ),
            (
                vec![
                    "execution/smoke/wrapper.slt",
                    "execution/smoke/wrapper.slt_extra.slt:1",
                ],
                vec![],
            ),
            (vec!["execution/smoke/leaf.slt.part:13"], vec![3]),
            (vec!["execution/smoke/setup.slt.part:4"], vec![1]),
            (vec![setup.to_str().unwrap()], vec![1]),
            (vec![setup_line.as_str()], vec![1]),
            (vec![setup_line_with_parent.as_str()], vec![1]),
            (vec![wrong_setup_line.as_str()], vec![]),
            (vec![" execution\\smoke\\wrapper.slt_extra.slt:4 "], vec![4]),
        ] {
            let selectors = selected.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let observed = Arc::new(Mutex::new(Vec::new()));
            let result = run_records_in_runner(
                wrapper.clone(),
                relative_wrapper.clone(),
                records.clone(),
                recording_runner(&observed),
                &selectors,
            )
            .await;
            assert_eq!(result.errors, 0, "{selected:?}: {:?}", result.failures);
            let mut expected_sql = vec!["CREATE TABLE t (v INT);".to_string()];
            expected_sql.extend(expected.iter().map(|value| format!("SELECT {value};")));
            assert_eq!(result.success, expected_sql.len(), "{selected:?}");
            assert_eq!(*observed.lock().unwrap(), expected_sql, "{selected:?}");
        }

        std::fs::write(&leaf, content.replace("SELECT 3;", "SELECT 4;")).unwrap();
        let observed = Arc::new(Mutex::new(Vec::new()));
        let result = run_records_in_runner(
            wrapper.clone(),
            relative_wrapper,
            parse_test_records(&wrapper, false).unwrap(),
            recording_runner(&observed),
            &["wrapper.slt".parse().unwrap()],
        )
        .await;
        assert_eq!(result.success, 4);
        assert_eq!(result.errors, 1);
        assert!(result.failures[0].contains(&format!("{}:13", leaf.display())));
        assert!(result.failures[0].contains(&format!("at {}:2", wrapper.display())));
    }

    #[test]
    fn workspace_path_normalization_has_exact_outputs() {
        let expected = "DataSourceExec: [[WORKSPACE_ROOT/match-recognize-testing-e2e/test_files/shared/data/tpch/sf_0.01/lineitem.parquet]]";
        for prefix in workspace_root_path_prefixes() {
            let input = format!(
                "DataSourceExec: [[{prefix}/match-recognize-testing-e2e/test_files/shared/data/tpch/sf_0.01/lineitem.parquet]]"
            );
            assert_eq!(normalize_workspace_paths(&input), expected, "{prefix}");
        }
        assert_eq!(
            normalize_workspace_paths("/unrelated/input.parquet"),
            "/unrelated/input.parquet"
        );
    }

    #[test]
    fn numeric_normalization_preserves_exact_decimal_differences() {
        assert_eq!(normalize_number("1.2300"), "1.23");
        assert_eq!(normalize_number("1.004"), "1.004");
        assert_eq!(normalize_number("1e-8"), "0.00000001");
        assert_eq!(
            normalize_number("123456789012345678901234567890.123456"),
            "123456789012345678901234567890.123456"
        );
        assert_eq!(normalize_number("1e400"), format!("1{}", "0".repeat(400)));
        assert_ne!(normalize_number("1.004"), normalize_number("1.000"));
    }

    #[test]
    fn wildcard_column_validation_is_asymmetric_and_checks_length() {
        use DefaultColumnType::{Any, Integer};
        for (actual, expected, accepted) in [
            (vec![Integer], vec![Any], true),
            (vec![Any], vec![Integer], false),
            (vec![Integer], vec![Integer], true),
            (vec![Integer], vec![], false),
            (vec![], vec![Any], false),
        ] {
            assert_eq!(
                super::wildcard_column_validator(&actual, &expected),
                accepted
            );
        }
    }

    #[test]
    fn trino_naive_timestamp_formatting_matches_arrow_display() {
        for (input, expected) in [
            ("2024-01-01 00:00:00", Some("2024-01-01T00:00:00")),
            ("2024-01-01 00:00:00.000", Some("2024-01-01T00:00:00")),
            ("2024-01-01 00:00:00.000000", Some("2024-01-01T00:00:00")),
            (
                "2024-01-01 00:00:00.123000",
                Some("2024-01-01T00:00:00.123"),
            ),
            ("2024-01-01 00:00:00.12", Some("2024-01-01T00:00:00.120")),
            (
                "2024-01-01 00:00:00.123400000",
                Some("2024-01-01T00:00:00.123400"),
            ),
            (
                "2024-01-01 00:00:00.123456789",
                Some("2024-01-01T00:00:00.123456789"),
            ),
            (
                "2024-01-01 00:00:00.123456789100",
                Some("2024-01-01T00:00:00.123456789100"),
            ),
            (
                "2024-01-01 00:00:00.000100",
                Some("2024-01-01T00:00:00.000100"),
            ),
            ("2026-10-28 12:34:56.789", Some("2026-10-28T12:34:56.789")),
            ("2024-01-01 00:00:00.000 UTC", None),
            ("34 00:00:00.123", None),
            ("2024-01-01 00:00:00.", None),
            ("2024-1-01 00:00:00", None),
        ] {
            assert_eq!(
                format_trino_timestamp(input).as_deref(),
                expected,
                "{input}"
            );
        }
        assert!(is_trino_naive_timestamp("timestamp"));
        assert!(is_trino_naive_timestamp("TIMESTAMP(3)"));
        assert!(is_trino_naive_timestamp("timestamp(6) without time zone"));
        assert!(!is_trino_naive_timestamp("timestamp with time zone"));
        assert!(!is_trino_naive_timestamp("TIMESTAMP(3) WITH TIME ZONE"));
    }

    #[test]
    fn arrow_day_time_interval_formatting_matches_trino_and_preserves_months() {
        use datafusion::arrow::datatypes::IntervalDayTime;

        for (value, expected) in [
            (
                IntervalMonthDayNano::new(0, 34, 0),
                Some("34 days 0 hours 0 mins 0 secs"),
            ),
            (
                IntervalMonthDayNano::new(0, 0, 34 * 86_400 * 1_000_000_000),
                Some("34 days 0 hours 0 mins 0 secs"),
            ),
            (
                IntervalMonthDayNano::new(
                    0,
                    1,
                    (2 * 3600 + 3 * 60 + 4) * 1_000_000_000 + 125_000_000,
                ),
                Some("1 days 2 hours 3 mins 4.125 secs"),
            ),
            (
                IntervalMonthDayNano::new(0, 0, -125_000_000),
                Some("0 days 0 hours 0 mins -0.125 secs"),
            ),
            (
                IntervalMonthDayNano::new(
                    0,
                    -1,
                    -(2 * 3600 + 3 * 60 + 4) * 1_000_000_000 - 125_000_000,
                ),
                Some("-1 days -2 hours -3 mins -4.125 secs"),
            ),
            (
                IntervalMonthDayNano::new(0, 0, 0),
                Some("0 days 0 hours 0 mins 0 secs"),
            ),
            (IntervalMonthDayNano::new(2, 3, 0), None),
        ] {
            assert_eq!(
                format_arrow_day_time_interval(value).as_deref(),
                expected,
                "{value:?}"
            );
        }

        let day_time =
            IntervalDayTimeArray::from(vec![Some(IntervalDayTime::new(2, 1_500)), None]);
        assert_eq!(
            format_arrow_day_time_value(&day_time, 0).as_deref(),
            Some("2 days 0 hours 0 mins 1.5 secs")
        );
        assert_eq!(format_arrow_day_time_value(&day_time, 1), None);

        let duration = DurationMicrosecondArray::from(vec![Some(3_661_000_100)]);
        assert_eq!(
            format_arrow_day_time_value(&duration, 0).as_deref(),
            Some("0 days 1 hours 1 mins 1.0001 secs")
        );
    }
}
