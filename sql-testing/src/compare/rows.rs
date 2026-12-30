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

//! Unified typed cell and multiset/ordered row comparison across DataFusion
//! and external SQL engines.

use std::cmp::Ordering;
use std::collections::HashMap;

use datafusion::arrow::array::Array;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::display::{
    ArrayFormatter, FormatOptions, array_value_to_string,
};
use datafusion::common::{Result, exec_datafusion_err, exec_err};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use super::normalize::{
    decimals_equal, format_arrow_day_time_value, format_trino_json_value,
    normalize_number, within_decimal_quantum,
};

/// Materialized string cells paired with their per-cell [`CellKind`]s.
pub type MaterializedRows = (Vec<Vec<String>>, Vec<Vec<CellKind>>);

/// Maximum number of unmatched rows allowed to enter the quadratic pairwise
/// approximate-matching fallback in [`compare_rows`].
const MAX_APPROX_FALLBACK_ROWS: usize = 2_048;

/// Numeric comparison policy for floating-point cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompareMode {
    /// Exact normalized decimal comparison (via `BigDecimal`).
    Exact,
    /// Approximate floating-point tolerance: matches when
    /// `|a - b| <= abs_eps` or `|a - b| <= rel_eps * max(|a|, |b|)`.
    Approx {
        /// Absolute tolerance for near-zero values.
        abs_eps: f64,
        /// Relative tolerance scaled by `max(|a|, |b|)`.
        rel_eps: f64,
    },
}

impl Default for CompareMode {
    fn default() -> Self {
        Self::Approx {
            abs_eps: 1e-9,
            rel_eps: 1e-9,
        }
    }
}

/// Options controlling row comparison between DataFusion and external engines.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RowCompareOptions {
    /// Exact or approximate numeric comparison mode.
    pub mode: CompareMode,
    /// Whether row order is significant (`false` compares unordered multisets).
    pub ordered: bool,
}

impl RowCompareOptions {
    /// Exact unordered multiset comparison preset.
    pub const EXACT: Self = Self {
        mode: CompareMode::Exact,
        ordered: false,
    };
}

/// Semantic category of a cell used by multi-engine typed comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellKind {
    /// SQL `NULL`.
    Null,
    /// Boolean value (`true` / `false`).
    Bool,
    /// Exact integer or arbitrary-precision number.
    Number,
    /// Fixed-scale decimal value.
    Decimal {
        /// Fractional decimal digits.
        scale: i8,
    },
    /// Approximate binary floating-point value (`f16` / `f32` / `f64`).
    ApproxNumber,
    /// Character string.
    Text,
    /// Any other SQL type compared literally.
    Other,
}

impl CellKind {
    /// Map an Arrow [`DataType`] to a [`CellKind`].
    pub fn from_arrow_type(data_type: &DataType) -> Self {
        match data_type {
            DataType::Null => Self::Null,
            DataType::Boolean => Self::Bool,
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64 => Self::Number,
            DataType::Decimal32(_, scale)
            | DataType::Decimal64(_, scale)
            | DataType::Decimal128(_, scale)
            | DataType::Decimal256(_, scale) => Self::Decimal { scale: *scale },
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                Self::ApproxNumber
            }
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Self::Text,
            DataType::Dictionary(_, value_type) => Self::from_arrow_type(value_type),
            _ => Self::Other,
        }
    }

    /// Whether this kind represents an integer, fixed-scale decimal, or float.
    pub fn is_numeric(self) -> bool {
        matches!(
            self,
            Self::Number | Self::Decimal { .. } | Self::ApproxNumber
        )
    }

    /// Whether two cell kinds are directly comparable (identical, or both numeric).
    pub fn is_compatible(self, other: Self) -> bool {
        self == other || (self.is_numeric() && other.is_numeric())
    }
}

/// Convert Arrow [`RecordBatch`]es to text rows (`None` for SQL `NULL`).
pub fn batches_to_text_rows(batches: &[RecordBatch]) -> Result<Vec<Vec<Option<String>>>> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut rows = Vec::with_capacity(total_rows);
    for batch in batches {
        for row_idx in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for col in batch.columns() {
                row.push(if col.is_null(row_idx) {
                    None
                } else {
                    Some(array_value_to_string(col, row_idx)?)
                });
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

/// Normalize a rendered string cell according to its [`CellKind`].
pub fn normalize_typed_cell(value: String, kind: CellKind) -> String {
    if kind.is_numeric() {
        normalize_number(&value)
    } else {
        value
    }
}

/// Map a Trino SQL type string (e.g. `"decimal(10,4)"`, `"varchar"`, `"double"`)
/// to its [`CellKind`].
pub fn trino_type_to_cell_kind(trino_type: &str) -> CellKind {
    let ty = trino_type.to_ascii_lowercase();
    if ty == "unknown" {
        CellKind::Null
    } else if ty == "boolean" {
        CellKind::Bool
    } else if matches!(ty.as_str(), "tinyint" | "smallint" | "integer" | "bigint") {
        CellKind::Number
    } else if let Some(scale) = trino_decimal_scale(&ty) {
        CellKind::Decimal { scale }
    } else if ty == "decimal" {
        CellKind::Number
    } else if matches!(ty.as_str(), "real" | "double") {
        CellKind::ApproxNumber
    } else if ty.starts_with("varchar") || ty.starts_with("char") {
        CellKind::Text
    } else {
        CellKind::Other
    }
}

fn trino_decimal_scale(trino_type: &str) -> Option<i8> {
    let parameters = trino_type.strip_prefix("decimal(")?.strip_suffix(')')?;
    let (_, scale) = parameters.split_once(',')?;
    scale.trim().parse().ok()
}

fn json_value_kind(value: &JsonValue, column_kind: Option<CellKind>) -> CellKind {
    match value {
        JsonValue::Null => CellKind::Null,
        JsonValue::Bool(_) => CellKind::Bool,
        JsonValue::Number(_) => column_kind.unwrap_or(CellKind::Number),
        JsonValue::String(_) => column_kind.unwrap_or(CellKind::Text),
        _ => column_kind.unwrap_or(CellKind::Other),
    }
}

/// Append rendered Trino JSON rows and their per-cell [`CellKind`]s to `materialized`.
pub fn append_trino_json_rows(
    (rows, cell_kinds): &mut MaterializedRows,
    json_rows: impl IntoIterator<Item = Vec<JsonValue>>,
    column_kinds: &[CellKind],
    column_types: &[String],
) {
    for row in json_rows {
        let (values, kinds) = row
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let kind = json_value_kind(&value, column_kinds.get(index).copied());
                let trino_type = column_types.get(index).map(String::as_str);
                (
                    normalize_typed_cell(
                        format_trino_json_value(&value, trino_type),
                        kind,
                    ),
                    kind,
                )
            })
            .unzip();
        rows.push(values);
        cell_kinds.push(kinds);
    }
}

/// Append rendered Arrow [`RecordBatch`] rows and their per-cell [`CellKind`]s
/// to `materialized`, preserving logical nulls and day-time interval formatting.
pub fn append_record_batch_rows(
    batch: &RecordBatch,
    (rows, row_kinds): &mut MaterializedRows,
) -> Result<()> {
    let options = FormatOptions::default();
    let mut columns: Vec<_> = batch
        .columns()
        .iter()
        .map(|column| (column.as_ref(), column.logical_nulls(), None))
        .collect();

    for row_idx in 0..batch.num_rows() {
        let mut row = Vec::with_capacity(columns.len());
        let mut kinds = Vec::with_capacity(columns.len());
        for (column, nulls, formatter) in &mut columns {
            let is_null = nulls.as_ref().is_some_and(|nulls| nulls.is_null(row_idx));
            let (value, kind) = if is_null {
                ("NULL".to_string(), CellKind::Null)
            } else if let Some(interval) = format_arrow_day_time_value(*column, row_idx) {
                (interval, CellKind::Other)
            } else {
                let formatter = match formatter {
                    Some(formatter) => formatter,
                    slot @ None => {
                        slot.insert(ArrayFormatter::try_new(*column, &options)?)
                    }
                };
                let value = formatter.value(row_idx);
                let kind = CellKind::from_arrow_type(column.data_type());
                (normalize_typed_cell(value.to_string(), kind), kind)
            };
            row.push(value);
            kinds.push(kind);
        }
        rows.push(row);
        row_kinds.push(kinds);
    }
    Ok(())
}

/// Compare two typed string cells under `mode`.
pub fn values_equal(
    left: &str,
    left_kind: CellKind,
    right: &str,
    right_kind: CellKind,
    mode: CompareMode,
) -> bool {
    if left_kind == CellKind::Null || right_kind == CellKind::Null {
        return left_kind == right_kind;
    }
    if left_kind == CellKind::Bool && right_kind == CellKind::Bool {
        return canonicalize_bool(left) == canonicalize_bool(right);
    }
    if left_kind.is_numeric() && right_kind.is_numeric() {
        if left == right {
            return true;
        }
        match decimals_equal(left, right) {
            Some(true) => return true,
            Some(false) => {}
            None => {
                // Non-decimal float spellings (`NaN`, `inf`/`Infinity`, `-inf`/`-Infinity`).
                return match (left.parse::<f64>(), right.parse::<f64>()) {
                    (Ok(a), Ok(b)) if a.is_nan() && b.is_nan() => true,
                    (Ok(a), Ok(b)) if a.is_infinite() && b.is_infinite() => a == b,
                    _ => false,
                };
            }
        }
        let approx_involved =
            left_kind == CellKind::ApproxNumber || right_kind == CellKind::ApproxNumber;
        if !approx_involved {
            return false;
        }
        // Handle decimal vs approximate float quantum tolerance without
        // expanding huge scientific exponents into plain decimal strings.
        if let (CellKind::Decimal { scale }, CellKind::ApproxNumber)
        | (CellKind::ApproxNumber, CellKind::Decimal { scale }) =
            (left_kind, right_kind)
            && within_decimal_quantum(left, right, scale)
        {
            return true;
        }
        return match mode {
            CompareMode::Exact => false,
            CompareMode::Approx { abs_eps, rel_eps } => {
                floats_equal(left, right, abs_eps, rel_eps)
            }
        };
    }
    if left_kind != right_kind {
        return false;
    }
    left == right
}

fn canonicalize_bool(s: &str) -> &str {
    match s {
        "t" | "T" | "true" | "True" | "TRUE" => "true",
        "f" | "F" | "false" | "False" | "FALSE" => "false",
        other => other,
    }
}

fn floats_equal(left: &str, right: &str, abs_eps: f64, rel_eps: f64) -> bool {
    let (Ok(a), Ok(b)) = (left.parse::<f64>(), right.parse::<f64>()) else {
        return false;
    };
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let diff = (a - b).abs();
    diff <= abs_eps || diff <= rel_eps * a.abs().max(b.abs())
}

fn canonicalize_cell(
    data_type: &DataType,
    cell: &mut Option<String>,
    engine: &str,
) -> Result<()> {
    let Some(raw) = cell.as_deref() else {
        return Ok(());
    };
    match data_type {
        DataType::Boolean => {
            *cell = Some(canonicalize_bool(raw).to_string());
        }
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            let n = raw.parse::<f64>().map_err(|e| {
                exec_datafusion_err!("invalid float {raw:?} comparing {engine}: {e}")
            })?;
            *cell = Some(if n.is_nan() {
                "NaN".to_string()
            } else if n == f64::INFINITY {
                "Infinity".to_string()
            } else if n == f64::NEG_INFINITY {
                "-Infinity".to_string()
            } else if n == 0.0 {
                "0".to_string()
            } else {
                normalize_number(&n.to_string())
            });
        }
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => {
            if let Ok(n) = raw.parse::<i128>() {
                *cell = Some(n.to_string());
            }
        }
        DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..) => {
            *cell = Some(normalize_number(raw));
        }
        _ => {}
    }
    Ok(())
}

fn rows_match(
    types: &[DataType],
    left: &[Option<String>],
    right: &[Option<String>],
    mode: CompareMode,
) -> bool {
    types
        .iter()
        .zip(left.iter().zip(right))
        .all(|(dt, (l, r))| match (l.as_deref(), r.as_deref()) {
            (None, None) => true,
            (Some(ls), Some(rs)) => {
                let kind = CellKind::from_arrow_type(dt);
                values_equal(ls, kind, rs, kind, mode)
            }
            _ => false,
        })
}

fn cmp_canonical_row(
    types: &[DataType],
    left: &[Option<String>],
    right: &[Option<String>],
) -> Ordering {
    for (dt, (l, r)) in types.iter().zip(left.iter().zip(right)) {
        let ord = match (l.as_deref(), r.as_deref()) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (Some(ls), Some(rs)) => match dt {
                DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                    match (ls.parse::<f64>(), rs.parse::<f64>()) {
                        (Ok(a), Ok(b)) => a.total_cmp(&b),
                        _ => ls.cmp(rs),
                    }
                }
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64 => match (ls.parse::<i128>(), rs.parse::<i128>()) {
                    (Ok(a), Ok(b)) => a.cmp(&b),
                    _ => ls.cmp(rs),
                },
                _ => ls.cmp(rs),
            },
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

type RowSlice<'a> = &'a [Option<String>];

fn eliminate_exact_matches<'a>(
    left: &'a [Vec<Option<String>>],
    right: &'a [Vec<Option<String>>],
) -> (Vec<RowSlice<'a>>, Vec<RowSlice<'a>>) {
    let mut right_counts: HashMap<RowSlice<'a>, usize> =
        HashMap::with_capacity(right.len());
    for row in right {
        *right_counts.entry(row.as_slice()).or_insert(0) += 1;
    }

    let mut matched_counts: HashMap<RowSlice<'a>, usize> = HashMap::new();
    let mut unmatched_left = Vec::new();
    for row in left {
        let key = row.as_slice();
        if let Some(count) = right_counts.get_mut(key)
            && *count > 0
        {
            *count -= 1;
            *matched_counts.entry(key).or_insert(0) += 1;
        } else {
            unmatched_left.push(key);
        }
    }

    let mut unmatched_right = Vec::with_capacity(unmatched_left.len());
    for row in right {
        let key = row.as_slice();
        if let Some(count) = matched_counts.get_mut(key)
            && *count > 0
        {
            *count -= 1;
        } else {
            unmatched_right.push(key);
        }
    }

    (unmatched_left, unmatched_right)
}

/// Compare results between a DataFusion [`RecordBatch`] and text rows returned
/// by an external SQL engine, preserving duplicates and SQL `NULL`s.
pub fn compare_rows(
    expected: &RecordBatch,
    engine: &str,
    mut actual: Vec<Vec<Option<String>>>,
    opts: RowCompareOptions,
) -> Result<()> {
    if expected.num_rows() != actual.len() {
        return exec_err!(
            "DataFusion returned {} rows, {engine} returned {}",
            expected.num_rows(),
            actual.len()
        );
    }

    let types: Vec<DataType> = expected
        .schema()
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect();

    let mut baseline = batches_to_text_rows(std::slice::from_ref(expected))?;

    for row in baseline.iter_mut().chain(&mut actual) {
        if row.len() != types.len() {
            return exec_err!(
                "column count mismatch comparing DataFusion ({}) vs {engine} ({})",
                types.len(),
                row.len()
            );
        }
        for (dt, cell) in types.iter().zip(row) {
            canonicalize_cell(dt, cell, engine)?;
        }
    }

    if !opts.ordered {
        baseline.sort_unstable_by(|a, b| cmp_canonical_row(&types, a, b));
        actual.sort_unstable_by(|a, b| cmp_canonical_row(&types, a, b));
    }

    // Fast path: index-aligned comparison.
    let mut mismatch = None;
    for (idx, (a, b)) in baseline.iter().zip(&actual).enumerate() {
        if !rows_match(&types, a, b, opts.mode) {
            mismatch = Some(idx);
            break;
        }
    }

    let Some(first_diff) = mismatch else {
        return Ok(());
    };

    // For unordered approximate floats, two nearly-equal rows can sort across
    // adjacent positions when secondary columns differ slightly. Eliminate exact
    // multiset matches and sorted positional approx matches in O(N) first, then
    // cap the remaining quadratic pairwise fallback at `MAX_APPROX_FALLBACK_ROWS`.
    if !opts.ordered && matches!(opts.mode, CompareMode::Approx { .. }) {
        let (rem_left, rem_right) =
            eliminate_exact_matches(&baseline[first_diff..], &actual[first_diff..]);
        let mut unmatched_left = Vec::new();
        let mut unmatched_right = Vec::new();
        for (a, b) in rem_left.into_iter().zip(rem_right) {
            if !rows_match(&types, a, b, opts.mode) {
                unmatched_left.push(a);
                unmatched_right.push(b);
            }
        }
        if unmatched_left.is_empty() {
            return Ok(());
        }
        if unmatched_left.len() > MAX_APPROX_FALLBACK_ROWS {
            return exec_err!(
                "unordered approximate comparison exceeded fallback cap ({} unmatched rows > {MAX_APPROX_FALLBACK_ROWS}); sample differing row: DataFusion {:?}, {engine} {:?}",
                unmatched_left.len(),
                unmatched_left[0],
                unmatched_right[0]
            );
        }
        let mut used = vec![false; unmatched_right.len()];
        let mut all_matched = true;
        for a in &unmatched_left {
            if let Some(pos) = (0..unmatched_right.len()).find(|&j| {
                !used[j] && rows_match(&types, a, unmatched_right[j], opts.mode)
            }) {
                used[pos] = true;
            } else {
                all_matched = false;
                break;
            }
        }
        if all_matched {
            return Ok(());
        }
    }

    exec_err!(
        "first differing row at index {first_diff}: DataFusion {:?}, {engine} {:?}",
        baseline[first_diff],
        actual[first_diff]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_types_without_mangling_text_columns() -> Result<()> {
        let expected = datafusion::arrow::array::record_batch!(
            ("a", Boolean, [true, false]),
            ("b", Float64, [1.0, 2.5]),
            ("c", Utf8, [None, Some("t")])
        )?;
        let mut rows = vec![
            vec![Some("False".into()), Some("2.50".into()), Some("t".into())],
            vec![Some("t".into()), Some("1e0".into()), None],
        ];
        compare_rows(&expected, "pg", rows.clone(), RowCompareOptions::default())?;
        rows[0][2] = Some("true".into());
        assert!(
            compare_rows(&expected, "pg", rows, RowCompareOptions::default()).is_err()
        );
        Ok(())
    }

    #[test]
    fn catches_column_count_mismatch() -> Result<()> {
        let expected = datafusion::arrow::array::record_batch!(
            ("a", Int64, [1]),
            ("b", Int64, [2])
        )?;
        let err = compare_rows(
            &expected,
            "trino",
            vec![vec![Some("1".into())]],
            RowCompareOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("column count mismatch"), "{err}");
        Ok(())
    }

    #[test]
    fn handles_exact_vs_approx_floats_and_negative_zero() -> Result<()> {
        let zero = datafusion::arrow::array::record_batch!(("v", Float64, [0.0]))?;
        compare_rows(
            &zero,
            "eng",
            vec![vec![Some("-0.0".into())]],
            RowCompareOptions::EXACT,
        )?;
        compare_rows(
            &zero,
            "eng",
            vec![vec![Some("-1e-12".into())]],
            RowCompareOptions::default(),
        )?;
        assert!(
            compare_rows(
                &zero,
                "eng",
                vec![vec![Some("-1e-12".into())]],
                RowCompareOptions::EXACT,
            )
            .is_err()
        );

        let huge = datafusion::arrow::array::record_batch!(("v", Float64, [1e300]))?;
        compare_rows(
            &huge,
            "eng",
            vec![vec![Some("1e300".into())]],
            RowCompareOptions::default(),
        )?;
        assert!(
            compare_rows(
                &huge,
                "eng",
                vec![vec![Some("2e300".into())]],
                RowCompareOptions::default(),
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn values_equal_handles_extreme_exponents_without_expansion() {
        let mode = CompareMode::Approx {
            abs_eps: 1e-12,
            rel_eps: 1e-12,
        };
        assert!(values_equal(
            "1",
            CellKind::Decimal { scale: 0 },
            "1e-1000000000",
            CellKind::ApproxNumber,
            mode,
        ));
        assert!(!values_equal(
            "1",
            CellKind::Decimal { scale: 0 },
            "-1e-1000000000",
            CellKind::ApproxNumber,
            mode,
        ));
        assert!(values_equal(
            "1e400",
            CellKind::Decimal { scale: 0 },
            "10e399",
            CellKind::ApproxNumber,
            mode,
        ));
        assert!(!values_equal(
            "1e400",
            CellKind::ApproxNumber,
            "1e401",
            CellKind::ApproxNumber,
            mode,
        ));
        assert!(!values_equal(
            "1e400",
            CellKind::Decimal { scale: 0 },
            "inf",
            CellKind::ApproxNumber,
            CompareMode::Exact,
        ));
    }

    #[test]
    fn compare_rows_handles_extreme_float_exponents_safely() -> Result<()> {
        let zero = datafusion::arrow::array::record_batch!(("v", Float64, [0.0]))?;
        compare_rows(
            &zero,
            "eng",
            vec![vec![Some("1e-1000000000".into())]],
            RowCompareOptions::EXACT,
        )?;
        let inf =
            datafusion::arrow::array::record_batch!(("v", Float64, [f64::INFINITY]))?;
        compare_rows(
            &inf,
            "eng",
            vec![vec![Some("1e400".into())]],
            RowCompareOptions::EXACT,
        )?;
        Ok(())
    }

    #[test]
    fn approx_unordered_matches_order_swapping_float_jitter() -> Result<()> {
        // Two rows whose primary float differs by < abs_eps sort in opposite
        // order relative to their secondary label column.
        let expected = datafusion::arrow::array::record_batch!(
            ("v", Float64, [1.0, 1.0 + 5e-10, 2.0]),
            ("tag", Utf8, ["a", "b", "c"])
        )?;
        let actual = vec![
            vec![Some("1.0".into()), Some("b".into())],
            vec![Some(format!("{}", 1.0 + 5e-10)), Some("a".into())],
            vec![Some(format!("{}", 2.0 + 1e-12)), Some("c".into())],
        ];
        compare_rows(&expected, "eng", actual, RowCompareOptions::default())?;
        Ok(())
    }

    #[test]
    fn approx_unordered_matches_large_jittered_table_fast() -> Result<()> {
        use std::sync::Arc;

        use datafusion::arrow::array::{Float64Array, StringArray};
        use datafusion::arrow::datatypes::{Field, Schema};

        let n = MAX_APPROX_FALLBACK_ROWS * 3;
        let schema = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Float64, false),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let mut floats = Vec::with_capacity(n);
        let mut tags = Vec::with_capacity(n);
        let mut actual = Vec::with_capacity(n);
        // Include one order-swapped pair at the start plus > 6k jittered rows.
        floats.push(1.0);
        tags.push("a".to_string());
        floats.push(1.0 + 5e-10);
        tags.push("b".to_string());
        actual.push(vec![Some(format!("{}", 1.0 + 5e-10)), Some("a".into())]);
        actual.push(vec![Some("1.0".into()), Some("b".into())]);
        for i in 2..n {
            let v = (i as f64) * 10.0;
            let tag = format!("r{i}");
            floats.push(v);
            tags.push(tag.clone());
            actual.push(vec![Some(format!("{}", v + 1e-12)), Some(tag)]);
        }
        actual.reverse();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(floats)),
                Arc::new(StringArray::from(tags)),
            ],
        )?;
        compare_rows(&batch, "eng", actual, RowCompareOptions::default())?;
        Ok(())
    }

    #[test]
    fn approx_unordered_rejects_mismatches_exceeding_fallback_cap() -> Result<()> {
        use std::sync::Arc;

        use datafusion::arrow::array::Float64Array;
        use datafusion::arrow::datatypes::{Field, Schema};

        let n = MAX_APPROX_FALLBACK_ROWS + 64;
        let schema =
            Arc::new(Schema::new(vec![Field::new("v", DataType::Float64, false)]));
        let floats: Vec<f64> = (0..n).map(|i| (i as f64) * 10.0).collect();
        let actual: Vec<Vec<Option<String>>> = (0..n)
            .map(|i| vec![Some(format!("{}", (i as f64) * 10.0 + 1.0))])
            .collect();
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(floats))])?;
        let err = compare_rows(&batch, "eng", actual, RowCompareOptions::default())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("exceeded fallback cap")
                && err.contains(&format!("{n} unmatched rows"))
                && err.contains(&MAX_APPROX_FALLBACK_ROWS.to_string())
                && err.contains("sample differing row"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn trino_json_and_record_batch_materializers_preserve_types_and_nulls() -> Result<()>
    {
        use serde_json::json;

        let kinds = [
            CellKind::Text,
            CellKind::Text,
            CellKind::Decimal { scale: 4 },
            CellKind::ApproxNumber,
            CellKind::Bool,
            CellKind::Other,
        ];
        let mut materialized = MaterializedRows::default();
        append_trino_json_rows(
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
        assert_eq!(
            materialized.0,
            [
                vec!["001", "1.2300", "1.23", "1", "true", "34 00:00:00.000"],
                vec!["NULL"; kinds.len()]
            ]
        );
        assert_eq!(
            materialized.1,
            [kinds.to_vec(), vec![CellKind::Null; kinds.len()]]
        );

        let typed_kinds = [CellKind::Other, CellKind::Other, CellKind::Other];
        let typed_types = vec![
            "interval day to second".to_string(),
            "timestamp(3)".to_string(),
            "timestamp(3) with time zone".to_string(),
        ];
        let mut typed = MaterializedRows::default();
        append_trino_json_rows(
            &mut typed,
            vec![vec![
                json!("34 00:00:00.000"),
                json!("2024-01-01 00:00:00.000"),
                json!("2024-01-01 00:00:00.000 UTC"),
            ]],
            &typed_kinds,
            &typed_types,
        );
        assert_eq!(
            typed.0,
            [vec![
                "34 days 0 hours 0 mins 0 secs",
                "2024-01-01T00:00:00",
                "2024-01-01 00:00:00.000 UTC",
            ]]
        );

        assert_eq!(
            trino_type_to_cell_kind("decimal(10, 4)"),
            CellKind::Decimal { scale: 4 }
        );
        assert_eq!(trino_type_to_cell_kind("BIGINT"), CellKind::Number);
        assert_eq!(trino_type_to_cell_kind("double"), CellKind::ApproxNumber);
        assert_eq!(trino_type_to_cell_kind("varchar(32)"), CellKind::Text);

        let batch = datafusion::arrow::array::record_batch!(
            ("i", Int64, [Some(7), None]),
            ("f", Float64, [Some(1.50), Some(2.0)]),
            ("s", Utf8, [Some("001"), None])
        )?;
        let mut arrow_rows = MaterializedRows::default();
        append_record_batch_rows(&batch, &mut arrow_rows)?;
        assert_eq!(
            arrow_rows.0,
            [vec!["7", "1.5", "001"], vec!["NULL", "2", "NULL"]]
        );
        assert_eq!(
            arrow_rows.1,
            [
                vec![CellKind::Number, CellKind::ApproxNumber, CellKind::Text],
                vec![CellKind::Null, CellKind::ApproxNumber, CellKind::Null],
            ]
        );
        Ok(())
    }
}
