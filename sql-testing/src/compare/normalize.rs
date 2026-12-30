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

//! Value, interval, timestamp, decimal, and workspace-path normalization
//! primitives shared across SQLLogicTests and cross-engine comparators.

use std::cmp::{Ordering, Reverse};
use std::collections::BTreeSet;
use std::path::Path;
use std::str::FromStr;

use bigdecimal::BigDecimal;
use datafusion::arrow::array::{
    Array, DurationMicrosecondArray, DurationMillisecondArray, DurationNanosecondArray,
    DurationSecondArray, IntervalDayTimeArray, IntervalMonthDayNanoArray,
};
use datafusion::arrow::datatypes::{
    DataType, IntervalMonthDayNano, IntervalUnit, TimeUnit,
};
use serde_json::Value as JsonValue;

/// Placeholder string used to replace workspace root paths in EXPLAIN output.
pub(crate) const WORKSPACE_ROOT_PLACEHOLDER: &str = "WORKSPACE_ROOT";

/// Maximum absolute decimal exponent expanded into a plain string by
/// [`normalize_number`]; larger exponents stay in normalized scientific notation
/// to prevent multi-gigabyte allocations.
const MAX_PLAIN_EXPONENT: u64 = 10_000;

/// Compute normalized prefix variants for `workspace_root` sorted longest-first.
pub fn workspace_root_prefixes(workspace_root: &Path) -> Vec<String> {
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

    let mut sorted: Vec<String> = prefixes.into_iter().collect();
    sorted.sort_by_key(|v| Reverse(v.len()));
    sorted
}

/// Replace any variant of `workspace_root` in `s` with `"WORKSPACE_ROOT"`.
pub fn normalize_workspace_paths(s: &str, workspace_root: &Path) -> String {
    normalize_workspace_paths_with_prefixes(s, &workspace_root_prefixes(workspace_root))
}

/// Replace precomputed `prefixes` (longest-first) in `s` with `"WORKSPACE_ROOT"`.
pub fn normalize_workspace_paths_with_prefixes(s: &str, prefixes: &[String]) -> String {
    prefixes.iter().fold(s.to_string(), |acc, prefix| {
        acc.replace(prefix, WORKSPACE_ROOT_PLACEHOLDER)
    })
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

/// Convert a declared Trino day-time interval (`[-]D HH:MM:SS.frac`) to
/// DataFusion duration spelling.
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

/// Convert a Trino JSON cell into `Option<String>` (`None` for SQL `NULL`),
/// applying type-aware day-time interval and naive-timestamp normalization when
/// `trino_type` is supplied.
pub fn format_trino_json_cell(
    value: &JsonValue,
    trino_type: Option<&str>,
) -> Option<String> {
    match value {
        JsonValue::Null => None,
        JsonValue::Bool(b) => Some(b.to_string()),
        JsonValue::Number(n) => Some(n.to_string()),
        JsonValue::String(s) => Some(match trino_type {
            Some(ty) if is_trino_day_time_interval(ty) => {
                format_trino_interval(s).unwrap_or_else(|| s.clone())
            }
            Some(ty) if is_trino_naive_timestamp(ty) => {
                format_trino_timestamp(s).unwrap_or_else(|| s.clone())
            }
            _ => s.clone(),
        }),
        other => Some(other.to_string()),
    }
}

/// Render a Trino JSON value with type-aware interval and naive-timestamp
/// normalization, formatting SQL `NULL` as `"NULL"`.
pub fn format_trino_json_value(value: &JsonValue, trino_type: Option<&str>) -> String {
    format_trino_json_cell(value, trino_type).unwrap_or_else(|| "NULL".to_string())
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

/// Compare two numeric strings as exact decimals without expanding exponents.
///
/// Returns `Some(true)` if both parse as equal decimals, `Some(false)` if they
/// parse as unequal decimals or only one parses as a decimal (preventing
/// overflowing decimals like `"1e400"` from matching `"inf"`), and `None` when
/// neither parses as a decimal (e.g. `NaN` / `Infinity` spellings).
pub(crate) fn decimals_equal(left: &str, right: &str) -> Option<bool> {
    match (BigDecimal::from_str(left), BigDecimal::from_str(right)) {
        (Ok(a), Ok(b)) => {
            let a = a.normalized();
            let b = b.normalized();
            if a.digits() == 0 && b.digits() == 0 {
                return Some(true);
            }
            Some(a.as_bigint_and_exponent() == b.as_bigint_and_exponent())
        }
        (Err(_), Err(_)) => None,
        _ => Some(false),
    }
}

/// Normalize numeric text without rounding finite decimal values.
///
/// Canonicalizes `NaN` and infinity spellings and preserves unrecognized text.
/// Extreme scientific exponents (`|exp| > 10_000`) stay in normalized
/// scientific notation instead of expanding into huge plain strings.
pub fn normalize_number(s: &str) -> String {
    if let Ok(value) = BigDecimal::from_str(s) {
        let normalized = value.normalized();
        if normalized.digits() == 0 {
            return "0".to_string();
        }
        let (_, scale) = normalized.as_bigint_and_exponent();
        if scale.unsigned_abs() > MAX_PLAIN_EXPONENT {
            return normalized.to_scientific_notation();
        }
        let plain = normalized.to_plain_string();
        return if plain == "-0" {
            "0".to_string()
        } else {
            plain
        };
    }
    if let Ok(val) = s.parse::<f64>() {
        if val.is_nan() {
            return "NaN".to_string();
        }
        if val == f64::INFINITY {
            return "Infinity".to_string();
        }
        if val == f64::NEG_INFINITY {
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
    small.cmp(&(target - large))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_numbers_and_decimal_quanta() {
        assert_eq!(normalize_number("1.000"), "1");
        assert_eq!(normalize_number("1.2300"), "1.23");
        assert_eq!(normalize_number("1.004"), "1.004");
        assert_eq!(normalize_number("1e2"), "100");
        assert_eq!(normalize_number("1e-8"), "0.00000001");
        assert_eq!(
            normalize_number("123456789012345678901234567890.123456"),
            "123456789012345678901234567890.123456"
        );
        assert_eq!(normalize_number("1e400"), format!("1{}", "0".repeat(400)));
        assert_eq!(normalize_number("1e-1000000000"), "1e-1000000000");
        assert_eq!(normalize_number("10e1000000000"), "1e1000000001");
        assert_ne!(normalize_number("1.004"), normalize_number("1.000"));
        assert_eq!(normalize_number("-0.0"), "0");
        assert_eq!(normalize_number("inf"), "Infinity");
        assert_eq!(normalize_number("-inf"), "-Infinity");
        assert_eq!(normalize_number("nan"), "NaN");
        assert_eq!(normalize_number("abc"), "abc");

        assert!(within_decimal_quantum("1.000", "1.009", 2));
        assert!(!within_decimal_quantum("1.000", "1.010", 2));
        // Huge exponent gap must not allocate or panic.
        assert!(!within_decimal_quantum("1", "1e-1000000000", 2));
    }

    #[test]
    fn formats_trino_intervals_and_timestamps() {
        assert_eq!(
            format_trino_interval("-0 01:02:03.400").as_deref(),
            Some("0 days -1 hours -2 mins -3.400 secs")
        );
        assert_eq!(
            format_trino_interval("34 00:00:00.000").as_deref(),
            Some("34 days 0 hours 0 mins 0 secs")
        );
        for (input, expected) in [
            ("2024-01-01 00:00:00", Some("2024-01-01T00:00:00")),
            ("2024-01-01 00:00:00.000000", Some("2024-01-01T00:00:00")),
            (
                "2026-01-02 03:04:05.120000",
                Some("2026-01-02T03:04:05.120"),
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
            ("2024-01-01 00:00:00.000 UTC", None),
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
    fn formats_arrow_day_time_intervals_and_durations() {
        use datafusion::arrow::datatypes::IntervalDayTime;

        for (value, expected) in [
            (
                IntervalMonthDayNano::new(0, 34, 0),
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
                IntervalMonthDayNano::new(
                    0,
                    -1,
                    -(2 * 3600 + 3 * 60 + 4) * 1_000_000_000 - 125_000_000,
                ),
                Some("-1 days -2 hours -3 mins -4.125 secs"),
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
