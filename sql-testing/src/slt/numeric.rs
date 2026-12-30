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

//! Numeric and whole-day interval validators for SQLLogicTest suites.

use std::cell::RefCell;
use std::future::Future;
use std::path::Path;
use std::str::FromStr;
use std::sync::LazyLock;

use bigdecimal::BigDecimal;
use datafusion_sqllogictest::DFColumnType;
use regex::Regex;
use sqllogictest::{Normalizer, Validator};

use crate::compare::normalize::{
    decimals_equal, normalize_number, normalize_workspace_paths_with_prefixes,
    workspace_root_prefixes,
};

const MAX_APPROX_EXPONENT_SPAN: u64 = 10_000;

tokio::task_local! {
    static COLUMN_TYPES: RefCell<(Vec<DFColumnType>, Vec<Option<BinaryFloatPrecision>>)>;
}

/// Binary floating-point column precision used to allow at most one ULP of
/// arithmetic roundoff across decimal rounding boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryFloatPrecision {
    /// 32-bit IEEE 754 float.
    Float32,
    /// 64-bit IEEE 754 float.
    Float64,
}

impl BinaryFloatPrecision {
    /// Spacing of one ULP around `value`, represented as an exact [`BigDecimal`].
    pub fn ulp(self, value: &str) -> Option<BigDecimal> {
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

/// Run `future` inside a task-local column-type scope used by [`numeric_validator`].
pub async fn with_numeric_columns<T>(future: impl Future<Output = T>) -> T {
    COLUMN_TYPES.scope(RefCell::default(), future).await
}

/// Record column metadata into the active [`with_numeric_columns`] scope and
/// normalize float cells (plus optional workspace-root paths).
pub fn normalize_rows_with_precision(
    types: &[DFColumnType],
    rows: Vec<Vec<String>>,
    precision: Vec<Option<BinaryFloatPrecision>>,
    workspace_root: Option<&Path>,
) -> Vec<Vec<String>> {
    let _ = COLUMN_TYPES.try_with(|columns| columns.replace((types.to_vec(), precision)));
    let prefixes = workspace_root.map(workspace_root_prefixes);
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
                    match &prefixes {
                        Some(prefixes) => {
                            normalize_workspace_paths_with_prefixes(&value, prefixes)
                        }
                        None => value,
                    }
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

/// Compare two numeric cell strings under exact (`exact == true`) or
/// authored-scale + 1-ULP (`exact == false`) rules.
pub fn numeric_values_equal(
    actual: &str,
    expected: &str,
    exact: bool,
    precision: Option<BinaryFloatPrecision>,
) -> bool {
    if actual == expected {
        return true;
    }
    if exact {
        if let Some(equal) = decimals_equal(actual, expected) {
            return equal;
        }
        return match (actual.parse::<f64>(), expected.parse::<f64>()) {
            (Ok(actual), Ok(expected)) => {
                (actual.is_nan() && expected.is_nan())
                    || (actual.is_infinite() && actual == expected)
            }
            _ => false,
        };
    }
    match (BigDecimal::from_str(actual), BigDecimal::from_str(expected)) {
        (Ok(actual_value), Ok(expected_value)) => {
            let actual_norm = actual_value.normalized();
            let expected_norm = expected_value.normalized();
            if actual_norm.as_bigint_and_exponent()
                == expected_norm.as_bigint_and_exponent()
            {
                return true;
            }
            let (_, actual_exp) = actual_norm.as_bigint_and_exponent();
            let (_, expected_exp) = expected_norm.as_bigint_and_exponent();
            let scale = expected_value.as_bigint_and_exponent().1.max(2);
            if actual_exp.abs_diff(expected_exp) > MAX_APPROX_EXPONENT_SPAN
                || scale.unsigned_abs() > MAX_APPROX_EXPONENT_SPAN
            {
                let Ok(actual_f64) = actual.parse::<f64>() else {
                    return false;
                };
                let Ok(expected_f64) = expected.parse::<f64>() else {
                    return false;
                };
                if !actual_f64.is_finite() || !expected_f64.is_finite() {
                    return false;
                }
                let tol = if scale <= 300 {
                    5.0 * 10f64.powi(-(scale as i32 + 1))
                } else {
                    0.0
                };
                let roundoff = precision
                    .and_then(|p| p.ulp(actual))
                    .and_then(|d| d.to_string().parse::<f64>().ok())
                    .unwrap_or(0.0);
                if tol == 0.0 && roundoff == 0.0 {
                    return false;
                }
                return (actual_f64 - expected_f64).abs() <= tol + roundoff;
            }
            let roundoff = precision.and_then(|p| p.ulp(actual)).unwrap_or_default();
            (actual_value - expected_value).abs()
                <= BigDecimal::new(5.into(), scale.saturating_add(1)) + roundoff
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

/// Column-aware SQLLogicTest [`Validator`] parameterized on exact vs.
/// authored-scale approximate numeric matching.
pub fn numeric_validator<const EXACT: bool>(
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
        let Some((types, precision)) =
            types.as_ref().filter(|(types, _)| types.len() == row.len())
        else {
            return false;
        };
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

/// Return [`numeric_validator::<true>`] when `exact` is true, or
/// [`numeric_validator::<false>`] otherwise.
pub fn result_validator(exact: bool) -> Validator {
    if exact {
        numeric_validator::<true>
    } else {
        numeric_validator::<false>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_sqllogictest::value_normalizer;

    #[test]
    fn numeric_values_equal_handles_exact_approx_and_ulp_bounds() {
        use BinaryFloatPrecision::{Float32, Float64};

        for (actual, expected, rounded, exact) in [
            ("2000.654321", "2000.65", true, false),
            ("10", "10.00", true, true),
            ("-0.000058333333", "0", true, false),
            ("0.006", "0", false, false),
            ("0.005", "0", true, false),
            ("NaN", "nan", true, true),
            ("inf", "Infinity", true, true),
            ("-inf", "-Infinity", true, true),
            ("inf", "-inf", false, false),
            ("1e400", "inf", false, false),
            ("1e400", "10e399", true, true),
            ("1", "1e-1000000000", false, false),
            ("0", "1e-1000000000", false, false),
            ("1e-1000000000", "0", true, false),
            ("NULL", "NULL", true, true),
            ("NULL", "0", false, false),
        ] {
            for (exact_mode, equal) in [(false, rounded), (true, exact)] {
                assert_eq!(
                    numeric_values_equal(actual, expected, exact_mode, None),
                    equal,
                    "{actual} vs {expected}, exact={exact_mode}"
                );
            }
        }

        for (actual, expected, precision, rounded) in [
            ("32189.065000000002", "32189.06", Some(Float64), true),
            ("40051.354999999996", "40051.36", Some(Float64), true),
            ("1.005000114440918", "1.00", Some(Float32), true),
            ("32189.06500000001", "32189.06", Some(Float64), false),
            ("32189.065000000002", "32189.06", None, false),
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
            assert!(numeric_values_equal(
                &actual,
                &exact_value,
                false,
                Some(precision)
            ));
            assert!(!numeric_values_equal(
                &actual,
                &outside,
                false,
                Some(precision)
            ));
        }
    }

    #[tokio::test]
    async fn numeric_validator_preserves_text_whitespace_and_scope_isolation() {
        use DFColumnType::{Float, Integer, Text};

        with_numeric_columns(async {
            for (types, cells, expected, equal) in [
                (vec![Text], vec!["10"], "10.00", false),
                (vec![Integer], vec!["10"], "10.00", false),
                (
                    vec![Text, Float],
                    vec!["a  b", "2000.654321"],
                    "a  b 2000.65",
                    true,
                ),
                (
                    vec![Text, Float],
                    vec!["a  b", "2000.654321"],
                    "a b 2000.65",
                    false,
                ),
                (
                    vec![Float, Text],
                    vec!["2000.654321", "  x"],
                    "2000.65       x",
                    true,
                ),
                (
                    vec![Float, Text],
                    vec!["2000.654321", "  x"],
                    "2000.65  x",
                    false,
                ),
                (
                    vec![Text, Text, Float],
                    vec!["x", "", "2000.654321"],
                    "x     2000.65",
                    true,
                ),
                (
                    vec![Text, Text, Float],
                    vec!["x", "", "2000.654321"],
                    "x 2000.65",
                    false,
                ),
            ] {
                let actual = normalize_rows_with_precision(
                    &types,
                    vec![cells.into_iter().map(str::to_string).collect()],
                    Vec::new(),
                    None,
                );
                assert_eq!(
                    numeric_validator::<false>(
                        value_normalizer,
                        &actual,
                        &[expected.to_string()]
                    ),
                    equal,
                    "{actual:?} vs {expected}"
                );
            }
        })
        .await;
        assert!(!numeric_validator::<false>(
            value_normalizer,
            &[vec!["10".to_string()]],
            &["10.00".to_string()]
        ));

        // End-to-end BinaryFloatPrecision propagation through numeric_validator.
        with_numeric_columns(async {
            let actual = normalize_rows_with_precision(
                &[Float],
                vec![vec!["32189.065000000002".to_string()]],
                vec![Some(BinaryFloatPrecision::Float64)],
                None,
            );
            assert!(numeric_validator::<false>(
                value_normalizer,
                &actual,
                &["32189.06".to_string()]
            ));
            assert!(!numeric_validator::<true>(
                value_normalizer,
                &actual,
                &["32189.06".to_string()]
            ));

            let without_precision = normalize_rows_with_precision(
                &[Float],
                vec![vec!["32189.065000000002".to_string()]],
                Vec::new(),
                None,
            );
            assert!(!numeric_validator::<false>(
                value_normalizer,
                &without_precision,
                &["32189.06".to_string()]
            ));
        })
        .await;

        // Concurrent tasks keep their task-local COLUMN_TYPES scopes isolated.
        let (text_result, float_result) = tokio::join!(
            with_numeric_columns(async {
                let actual = normalize_rows_with_precision(
                    &[Text],
                    vec![vec!["10".to_string()]],
                    Vec::new(),
                    None,
                );
                tokio::task::yield_now().await;
                numeric_validator::<false>(
                    value_normalizer,
                    &actual,
                    &["10.00".to_string()],
                )
            }),
            with_numeric_columns(async {
                let actual = normalize_rows_with_precision(
                    &[Float],
                    vec![vec!["10".to_string()]],
                    Vec::new(),
                    None,
                );
                tokio::task::yield_now().await;
                numeric_validator::<false>(
                    value_normalizer,
                    &actual,
                    &["10.00".to_string()],
                )
            }),
        );
        assert!(!text_result);
        assert!(float_result);
    }
}
