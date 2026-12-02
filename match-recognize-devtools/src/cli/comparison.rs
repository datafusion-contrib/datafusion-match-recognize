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

//! Compares one query's results across several engines.
//!
//! The `fuzz` and `run --compare` commands share this implementation.

use crate::cli::engines::Engine;
use crate::cli::results::{CellKind, QueryResult};
use anyhow::Context;
use match_recognize_test_utils::engines::within_decimal_quantum;
use std::collections::HashMap;
use std::time::Duration;

/// Results from executing a query on multiple engines
#[derive(Debug, Clone)]
pub struct MultiEngineResults {
    /// Results keyed by engine display name
    pub results: HashMap<String, QueryResult>,
    /// Name of baseline engine (first engine specified)
    pub baseline_name: String,
    /// Exact schema disagreements between successful DataFusion/Substrait pairs.
    pub(super) schema_mismatches: Vec<SchemaMismatch>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SchemaMismatchKind {
    MissingTypes,
    ColumnTypes,
    ColumnNames,
}

#[derive(Debug, Clone)]
pub(super) struct SchemaMismatch {
    pub(super) native_engine: String,
    pub(super) roundtrip_engine: String,
    pub(super) kind: SchemaMismatchKind,
    pub(super) difference: String,
}

impl SchemaMismatch {
    fn disagreement(&self) -> (String, String) {
        (
            format!("{} vs {}", self.native_engine, self.roundtrip_engine),
            format!("DataFusion/Substrait schema mismatch: {}", self.difference),
        )
    }
}

fn ordered_engine_names<'a>(
    results: &'a MultiEngineResults,
    engine_order: Option<&'a [String]>,
) -> Vec<&'a str> {
    if let Some(order) = engine_order {
        return order.iter().map(|name| name.as_str()).collect();
    }

    let mut names = Vec::with_capacity(results.results.len());
    names.push(results.baseline_name.as_str());
    names.extend(
        results
            .results
            .keys()
            .filter(|name| *name != &results.baseline_name)
            .map(String::as_str),
    );
    names[1..].sort_unstable();
    names
}

/// Format per-engine timing entries in a stable order.
pub fn format_engine_timings(
    results: &MultiEngineResults,
    engine_order: Option<&[String]>,
) -> String {
    ordered_engine_names(results, engine_order)
        .into_iter()
        .filter_map(|name| {
            results.results.get(name).map(|result| {
                if result.is_error() {
                    format!("{name}: ERROR")
                } else if result.is_timeout() {
                    format!("{name}: TIMEOUT")
                } else {
                    format!("{name}: {:.3}s", result.elapsed.as_secs_f64())
                }
            })
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Details about disagreements between engines
#[derive(Debug, Clone, Default)]
pub struct DisagreementDetails {
    /// Description of the baseline result (e.g., "42 rows")
    pub baseline_outcome: String,
    /// List of (engine or engine pair, difference description)
    pub disagreements: Vec<(String, String)>,
}

/// Execute query on all engines in parallel
///
/// Returns results keyed by engine display name, with the first engine
/// designated as the baseline for comparison. A Trino timeout aborts the
/// comparison so the caller can retire its server before further work.
pub async fn execute_multi_engine(
    engines: &[(String, Engine)],
    query: &str,
    timeout: Duration,
) -> anyhow::Result<MultiEngineResults> {
    let engine_refs: Vec<_> = engines
        .iter()
        .map(|(name, engine)| (name.as_str(), engine))
        .collect();
    execute_multi_engine_refs(&engine_refs, query, timeout).await
}

/// Execute query on all referenced engines in parallel.
///
/// Callers use this variant to omit engines guarded by a query's `skipif`
/// metadata without cloning engine instances.
pub async fn execute_multi_engine_refs(
    engines: &[(&str, &Engine)],
    query: &str,
    timeout: Duration,
) -> anyhow::Result<MultiEngineResults> {
    use futures::stream::FuturesUnordered;

    assert!(
        !engines.is_empty(),
        "execute_multi_engine_refs requires at least one engine"
    );
    anyhow::ensure!(
        !engines
            .iter()
            .any(|(_, engine)| engine.requires_trino_retirement()),
        "Trino timed out; stop this comparison and restart its server before reuse"
    );
    let baseline_name = engines[0].0.to_string();

    let futures: FuturesUnordered<_> = engines
        .iter()
        .map(|(name, engine)| {
            let name = (*name).to_string();
            let query = query.to_string();
            async move {
                let result = engine
                    .execute_query(
                        &query,
                        crate::cli::engines::OutputFormat::FullData,
                        None,
                        Some(timeout),
                    )
                    .await;

                let query_result = match result {
                    Ok(result) => result,
                    Err(e) => {
                        QueryResult::new(Duration::ZERO).with_error(format!("{e:#}"))
                    }
                };
                (name, query_result, engine.requires_trino_retirement())
            }
        })
        .collect();

    let mut results = collect_engine_results(baseline_name, futures)
        .await
        .with_context(|| format!("Engine comparison stopped for query:\n{query}"))?;
    record_roundtrip_schema_mismatches(engines, &mut results);
    Ok(results)
}

/// Round trips share DataFusion's exact Arrow contract, including empty results.
/// Other SQL engines retain the ordinary positional value comparison policy.
fn record_roundtrip_schema_mismatches(
    engines: &[(&str, &Engine)],
    results: &mut MultiEngineResults,
) {
    let mut mismatches = Vec::new();
    for &(native_name, native) in engines {
        if !matches!(native, Engine::DataFusion(_)) {
            continue;
        }
        let native_result = &results.results[native_name];
        if !native_result.is_success() {
            continue;
        }
        for &(roundtrip_name, roundtrip) in engines {
            if !matches!(roundtrip, Engine::Substrait(_)) {
                continue;
            }
            let roundtrip_result = &results.results[roundtrip_name];
            if !roundtrip_result.is_success() {
                continue;
            }
            let (kind, difference) =
                match (&native_result.column_types, &roundtrip_result.column_types) {
                    (Some(native), Some(roundtrip)) if native == roundtrip => {
                        if native_result.columns == roundtrip_result.columns {
                            continue;
                        }
                        (
                            SchemaMismatchKind::ColumnNames,
                            format!(
                                "column name mismatch: {:?} vs {:?}",
                                native_result.columns, roundtrip_result.columns
                            ),
                        )
                    }
                    (Some(native), Some(roundtrip)) => (
                        SchemaMismatchKind::ColumnTypes,
                        format!("column type mismatch: {native:?} vs {roundtrip:?}"),
                    ),
                    _ => (
                        SchemaMismatchKind::MissingTypes,
                        "exact column type metadata is missing".into(),
                    ),
                };
            mismatches.push(SchemaMismatch {
                native_engine: native_name.into(),
                roundtrip_engine: roundtrip_name.into(),
                kind,
                difference,
            });
        }
    }
    results.schema_mismatches = mismatches;
}

async fn collect_engine_results<F>(
    baseline_name: String,
    mut futures: futures::stream::FuturesUnordered<F>,
) -> anyhow::Result<MultiEngineResults>
where
    F: std::future::Future<Output = (String, QueryResult, bool)>,
{
    use futures::StreamExt;
    let mut results = HashMap::new();
    while let Some((name, result, retire_trino)) = futures.next().await {
        // Drop unfinished peer futures and return directly to owner cleanup.
        // A timeout must not enter another comparison or fuzz minimization.
        anyhow::ensure!(
            !retire_trino,
            "Trino engine '{name}' timed out; comparison stopped so its server can be retired before further work"
        );
        results.insert(name, result);
    }
    Ok(MultiEngineResults {
        results,
        baseline_name,
        schema_mismatches: Vec::new(),
    })
}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    use futures::{future::BoxFuture, stream::FuturesUnordered};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    #[tokio::test]
    async fn trino_retirement_drops_pending_peer_work() {
        struct PendingPeer(Arc<AtomicBool>);
        impl Drop for PendingPeer {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let peer = Arc::clone(&cancelled);
        let futures: FuturesUnordered<BoxFuture<'static, (String, QueryResult, bool)>> =
            FuturesUnordered::new();
        futures.push(Box::pin(async move {
            let _pending = PendingPeer(peer);
            futures::future::pending().await
        }));
        futures.push(Box::pin(async {
            tokio::task::yield_now().await;
            ("Trino".into(), QueryResult::new(Duration::MAX), true)
        }));
        let error = collect_engine_results("DF".into(), futures)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("server can be retired"));
        assert!(cancelled.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn ordinary_engine_timeouts_remain_comparison_results() {
        let futures = FuturesUnordered::new();
        for (name, elapsed) in [("DF", Duration::MAX), ("DuckDB", Duration::from_secs(1))]
        {
            futures.push(std::future::ready((
                name.into(),
                QueryResult::new(elapsed),
                false,
            )));
        }
        let result = collect_engine_results("DF".into(), futures).await.unwrap();
        assert_eq!(result.results.len(), 2);
        assert!(result.results["DF"].is_timeout());
        assert!(!result.results["DuckDB"].is_timeout());
    }
}

struct ComparableRows<'a> {
    rows: &'a [Vec<String>],
    columns: &'a [String],
    column_kinds: &'a [CellKind],
    cell_kinds: &'a [Vec<CellKind>],
}

const APPROX_ABSOLUTE_TOLERANCE: f64 = 1e-12;
const APPROX_RELATIVE_TOLERANCE: f64 = 1e-12;

fn is_numeric_kind(kind: CellKind) -> bool {
    matches!(
        kind,
        CellKind::Number | CellKind::Decimal { .. } | CellKind::ApproxNumber
    )
}

fn value_kinds_compatible(left: CellKind, right: CellKind) -> bool {
    left == right || (is_numeric_kind(left) && is_numeric_kind(right))
}

fn mixed_decimal_approx_scale(left: CellKind, right: CellKind) -> Option<i8> {
    match (left, right) {
        (CellKind::Decimal { scale }, CellKind::ApproxNumber)
        | (CellKind::ApproxNumber, CellKind::Decimal { scale }) => Some(scale),
        _ => None,
    }
}

fn values_equal(
    left_str: &str,
    left_kind: CellKind,
    right_str: &str,
    right_kind: CellKind,
) -> bool {
    if left_str == right_str {
        return true;
    }

    if !matches!(left_kind, CellKind::ApproxNumber)
        && !matches!(right_kind, CellKind::ApproxNumber)
    {
        return false;
    }

    let (Ok(left), Ok(right)) = (left_str.parse::<f64>(), right_str.parse::<f64>())
    else {
        return false;
    };
    if left.is_finite() && right.is_finite() {
        let difference = (left - right).abs();
        let magnitude = left.abs().max(right.abs());
        let within_float_tolerance = difference <= APPROX_ABSOLUTE_TOLERANCE
            || difference <= APPROX_RELATIVE_TOLERANCE * magnitude;
        if within_float_tolerance {
            return true;
        }
    }
    mixed_decimal_approx_scale(left_kind, right_kind)
        .is_some_and(|scale| within_decimal_quantum(left_str, right_str, scale))
}

fn require_comparable_result<'a>(
    engine_name: &str,
    result: &'a QueryResult,
) -> Result<ComparableRows<'a>, String> {
    let rows = result
        .rows
        .as_deref()
        .ok_or_else(|| format!("{engine_name} returned no row data"))?;
    let row_count = result
        .row_count
        .ok_or_else(|| format!("{engine_name} returned no row count"))?;
    if row_count != rows.len() {
        return Err(format!(
            "{engine_name} row count metadata mismatch: {row_count} vs {} materialized rows",
            rows.len()
        ));
    }

    let columns = result
        .columns
        .as_deref()
        .ok_or_else(|| format!("{engine_name} returned no column metadata"))?;
    let column_kinds = result
        .column_kinds
        .as_deref()
        .ok_or_else(|| format!("{engine_name} returned no column kind metadata"))?;
    if columns.len() != column_kinds.len() {
        return Err(format!(
            "{engine_name} column metadata mismatch: {} names vs {} kinds",
            columns.len(),
            column_kinds.len()
        ));
    }

    let cell_kinds = result
        .cell_kinds
        .as_deref()
        .ok_or_else(|| format!("{engine_name} returned no cell kind metadata"))?;
    if cell_kinds.len() != rows.len() {
        return Err(format!(
            "{engine_name} cell kind row count mismatch: {} kind rows vs {} value rows",
            cell_kinds.len(),
            rows.len()
        ));
    }

    for (row_idx, row) in rows.iter().enumerate() {
        if row.len() != columns.len() {
            return Err(format!(
                "{engine_name} row {row_idx} has {} values for {} columns",
                row.len(),
                columns.len()
            ));
        }
        if cell_kinds[row_idx].len() != row.len() {
            return Err(format!(
                "{engine_name} row {row_idx} has {} cell kinds for {} values",
                cell_kinds[row_idx].len(),
                row.len()
            ));
        }
    }

    Ok(ComparableRows {
        rows,
        columns,
        column_kinds,
        cell_kinds,
    })
}

fn compare_comparable_results(
    baseline: &ComparableRows<'_>,
    other: &ComparableRows<'_>,
    compare_column_names: bool,
) -> Option<String> {
    if baseline.columns.len() != other.columns.len() {
        return Some(format!(
            "Column count: {} vs {}",
            baseline.columns.len(),
            other.columns.len()
        ));
    }
    if compare_column_names && baseline.columns != other.columns {
        return Some(format!(
            "Columns: {:?} vs {:?}",
            baseline.columns, other.columns
        ));
    }
    if !baseline.column_kinds.iter().zip(other.column_kinds).all(
        |(&baseline_kind, &other_kind)| value_kinds_compatible(baseline_kind, other_kind),
    ) {
        return Some(format!(
            "Column kinds: {:?} vs {:?}",
            baseline.column_kinds, other.column_kinds
        ));
    }
    if baseline.rows.len() != other.rows.len() {
        return Some(format!(
            "Row count: {} vs {}",
            baseline.rows.len(),
            other.rows.len()
        ));
    }

    for (i, (b_row, o_row)) in baseline.rows.iter().zip(other.rows).enumerate() {
        for (j, (b_val, o_val)) in b_row.iter().zip(o_row).enumerate() {
            let b_kind = baseline.cell_kinds[i][j];
            let o_kind = other.cell_kinds[i][j];
            if !value_kinds_compatible(b_kind, o_kind) {
                return Some(format!(
                    "Value kind at [{},{}] {}: {:?} vs {:?} ({:?} vs {:?})",
                    i, j, baseline.columns[j], b_kind, o_kind, b_val, o_val
                ));
            }
            if !values_equal(b_val, b_kind, o_val, o_kind) {
                return Some(format!(
                    "Value at [{},{}] {}: {:?} vs {:?}",
                    i, j, baseline.columns[j], b_val, o_val
                ));
            }
        }
    }
    None
}

/// Result of comparing multiple engines against a baseline
#[derive(Debug)]
pub enum MultiEngineComparisonResult {
    /// All engines agree with baseline
    Pass,
    /// At least one engine timed out while available results agree.
    Timeout { timed_out: Vec<String> },
    /// The available engine results could not be compared conclusively.
    Inconclusive {
        reason: String,
        timed_out: Vec<String>,
        successful: Vec<String>,
    },
    /// An engine failed or comparable results disagree.
    Fail {
        error: String,
        details: DisagreementDetails,
    },
}

/// Analyze results from multiple engines, comparing all against the baseline (first engine).
///
/// If the baseline fails or times out, compare every pair of available results.
///
/// This is the shared comparison logic used by both `fuzz` and `run --compare`.
/// Fuzzing compares column names as part of its generated schema contract. SQLLogicTest
/// compatibility test_cases set `compare_column_names` to `false` because their result types
/// and values are positional, while engines may synthesize different output labels.
pub fn analyze_multi_engine_results(
    results: &MultiEngineResults,
    compare_column_names: bool,
) -> MultiEngineComparisonResult {
    let baseline = results.results.get(&results.baseline_name).unwrap();

    if results.results.len() == 1 && !baseline.is_success() {
        return if let Some(e) = &baseline.error {
            MultiEngineComparisonResult::Fail {
                error: e.clone(),
                details: DisagreementDetails {
                    baseline_outcome: e.clone(),
                    ..Default::default()
                },
            }
        } else if baseline.is_timeout() {
            MultiEngineComparisonResult::Timeout {
                timed_out: vec![results.baseline_name.clone()],
            }
        } else {
            MultiEngineComparisonResult::Fail {
                error: "Unknown error".to_string(),
                details: DisagreementDetails::default(),
            }
        };
    }

    let schema_disagreements: Vec<_> = results
        .schema_mismatches
        .iter()
        .map(SchemaMismatch::disagreement)
        .collect();

    if !baseline.is_success() {
        let mut disagreements = Vec::new();
        let mut malformed = Vec::new();
        let mut timed_out = Vec::new();
        let mut comparable = Vec::new();

        for name in ordered_engine_names(results, None) {
            let result = &results.results[name];
            if result.is_timeout() {
                timed_out.push(name.to_owned());
            }
            if name == results.baseline_name.as_str() {
                continue;
            }

            if let Some(error) = &result.error {
                disagreements.push((name.to_owned(), format!("Error: {error}")));
            } else if result.is_success() {
                match require_comparable_result(name, result) {
                    Ok(rows) => comparable.push((name, rows)),
                    Err(error) => malformed.push((name.to_owned(), error)),
                }
            }
        }
        timed_out.sort_unstable();
        disagreements.extend(malformed);

        let failures = disagreements.len();
        // Approximate equality can hold against one result even when two peers disagree.
        for (index, (left_name, left)) in comparable.iter().enumerate() {
            for (right_name, right) in &comparable[index + 1..] {
                if let Some(diff) =
                    compare_comparable_results(left, right, compare_column_names)
                {
                    disagreements.push((format!("{left_name} vs {right_name}"), diff));
                }
            }
        }

        let pair_mismatches = disagreements.len() - failures;
        let schema_mismatches = schema_disagreements.len();
        disagreements.extend(schema_disagreements);
        if !disagreements.is_empty() || baseline.error.is_some() {
            let baseline_outcome = match &baseline.error {
                Some(error) => format!("baseline failed: {error}"),
                None => "baseline timed out".to_string(),
            };
            let error = if pair_mismatches > 0 {
                format!(
                    "{pair_mismatches} engine pair(s) disagree while {baseline_outcome}"
                )
            } else if failures > 0 {
                format!("{failures} engine(s) failed while {baseline_outcome}")
            } else if schema_mismatches > 0 {
                format!(
                    "{schema_mismatches} round-trip schema mismatch(es) while {baseline_outcome}"
                )
            } else {
                baseline_outcome.clone()
            };
            return MultiEngineComparisonResult::Fail {
                error,
                details: DisagreementDetails {
                    baseline_outcome,
                    disagreements,
                },
            };
        }

        if comparable.len() >= 2 {
            return MultiEngineComparisonResult::Timeout { timed_out };
        }

        let reason = if comparable.is_empty() && timed_out.len() == results.results.len()
        {
            "all engines timed out"
        } else {
            "baseline timed out before comparison"
        };
        MultiEngineComparisonResult::Inconclusive {
            reason: reason.to_string(),
            timed_out,
            successful: comparable
                .into_iter()
                .map(|(name, _)| name.to_owned())
                .collect(),
        }
    } else {
        let baseline_rows =
            match require_comparable_result(&results.baseline_name, baseline) {
                Ok(rows) => rows,
                Err(e) => {
                    return MultiEngineComparisonResult::Fail {
                        error: e,
                        details: DisagreementDetails {
                            disagreements: schema_disagreements,
                            ..Default::default()
                        },
                    };
                }
            };
        let mut timed_out = Vec::new();
        let mut disagreements = schema_disagreements;

        for (name, result) in &results.results {
            if name == &results.baseline_name {
                continue;
            }

            if let Some(e) = &result.error {
                disagreements.push((name.clone(), format!("Error: {e}")));
            } else if result.is_timeout() {
                timed_out.push(name.clone());
            } else {
                match require_comparable_result(name, result) {
                    Ok(rows) => {
                        if let Some(diff) = compare_comparable_results(
                            &baseline_rows,
                            &rows,
                            compare_column_names,
                        ) {
                            disagreements.push((name.clone(), diff));
                        }
                    }
                    Err(e) => disagreements.push((name.clone(), e)),
                }
            }
        }
        timed_out.sort_unstable();

        if !disagreements.is_empty() {
            disagreements.sort_unstable_by(|left, right| left.0.cmp(&right.0));
            let error = disagreements
                .iter()
                .map(|(name, detail)| format!("{name}: {detail}"))
                .collect::<Vec<_>>()
                .join(". ");
            MultiEngineComparisonResult::Fail {
                error,
                details: DisagreementDetails {
                    baseline_outcome: format!("{} rows", baseline_rows.rows.len()),
                    disagreements,
                },
            }
        } else if !timed_out.is_empty() {
            MultiEngineComparisonResult::Timeout { timed_out }
        } else {
            MultiEngineComparisonResult::Pass
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::engines::{
        DataFusionEngine, DuckDbEngine, SubstraitEngine, TrinoEngine,
    };
    use match_recognize_test_utils::trino_support::TrinoEndpoint;

    fn native_engine() -> Engine {
        Engine::DataFusion(DataFusionEngine::with_config(Default::default()))
    }

    fn roundtrip_engine() -> Engine {
        Engine::Substrait(SubstraitEngine::default())
    }

    fn full_result(rows: Vec<Vec<&str>>) -> QueryResult {
        let column_count = rows.first().map(|row| row.len()).unwrap_or(1);
        let columns = (0..column_count)
            .map(|idx| format!("c{idx}"))
            .collect::<Vec<_>>();
        let column_kinds = vec![CellKind::Number; column_count];
        let cell_kinds = rows
            .iter()
            .map(|row| vec![CellKind::Number; row.len()])
            .collect::<Vec<_>>();
        typed_result(rows, columns, column_kinds, cell_kinds)
    }

    fn typed_result(
        rows: Vec<Vec<&str>>,
        columns: Vec<impl Into<String>>,
        column_kinds: Vec<CellKind>,
        cell_kinds: Vec<Vec<CellKind>>,
    ) -> QueryResult {
        let rows = rows
            .into_iter()
            .map(|row| row.into_iter().map(str::to_string).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        QueryResult::new(Duration::from_millis(10))
            .with_row_count(rows.len())
            .with_columns(columns.into_iter().map(Into::into).collect())
            .with_column_kinds(column_kinds)
            .with_cell_kinds(cell_kinds)
            .with_rows(rows)
    }

    fn scalar_result(value: &str, kind: CellKind) -> QueryResult {
        typed_result(vec![vec![value]], vec!["c"], vec![kind], vec![vec![kind]])
    }

    fn two_engine_results(
        datafusion: QueryResult,
        trino: QueryResult,
    ) -> MultiEngineResults {
        MultiEngineResults {
            results: HashMap::from([
                ("DataFusion".to_string(), datafusion),
                ("Trino".to_string(), trino),
            ]),
            baseline_name: "DataFusion".to_string(),
            schema_mismatches: Vec::new(),
        }
    }

    fn assert_trino_disagreement_contains(results: MultiEngineResults, expected: &str) {
        match analyze_multi_engine_results(&results, true) {
            MultiEngineComparisonResult::Fail { details, .. } => {
                assert_eq!(details.disagreements[0].0, "Trino");
                assert!(
                    details.disagreements[0].1.contains(expected),
                    "disagreement should mention {expected}: {}",
                    details.disagreements[0].1
                );
            }
            other => panic!("expected fail, got {other:?}"),
        }
    }

    fn assert_comparison_passes(results: MultiEngineResults) {
        assert!(matches!(
            analyze_multi_engine_results(&results, true),
            MultiEngineComparisonResult::Pass
        ));
    }

    #[test]
    fn successful_baseline_reports_disagreements_in_engine_name_order() {
        let results = MultiEngineResults {
            results: HashMap::from([
                ("DataFusion".into(), full_result(vec![vec!["1"]])),
                ("Trino".into(), full_result(vec![vec!["2"]])),
                (
                    "DuckDB".into(),
                    QueryResult::new(Duration::ZERO).with_error("execution failed"),
                ),
            ]),
            baseline_name: "DataFusion".into(),
            schema_mismatches: Vec::new(),
        };
        let MultiEngineComparisonResult::Fail { error, details } =
            analyze_multi_engine_results(&results, false)
        else {
            panic!("a row difference and an engine error must fail comparison");
        };
        assert!(error.contains("DuckDB: Error: execution failed"), "{error}");
        assert!(error.contains("Trino: Value at"), "{error}");
        assert_eq!(
            details
                .disagreements
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["DuckDB", "Trino"]
        );
    }

    #[test]
    fn exhausted_engines_report_the_cause_and_preserve_peer_mismatches() {
        let cause = "Resources exhausted: failed to reserve memory";
        let exhausted = || QueryResult::new(Duration::ZERO).with_error(cause);
        let mut results = two_engine_results(exhausted(), full_result(vec![vec!["1"]]));
        results
            .results
            .insert("Substrait".into(), full_result(vec![vec!["2"]]));
        let MultiEngineComparisonResult::Fail { error, details } =
            analyze_multi_engine_results(&results, true)
        else {
            panic!("a failed baseline must fail the run");
        };
        assert!(error.contains(cause), "{error}");
        assert!(error.contains("1 engine pair(s) disagree"), "{error}");
        assert_eq!(details.disagreements[0].0, "Substrait vs Trino");
        assert!(details.disagreements[0].1.contains("Value at"));

        for baseline in [full_result(vec![vec!["1"]]), exhausted()] {
            let results = two_engine_results(baseline, exhausted());
            let MultiEngineComparisonResult::Fail { error, details } =
                analyze_multi_engine_results(&results, true)
            else {
                panic!("an exhausted peer must fail the run");
            };
            assert!(error.contains(cause), "{error}");
            assert!(!error.contains("disagree"), "{error}");
            assert!(details.disagreements[0].1.contains(cause));
        }
    }

    #[test]
    fn roundtrip_schema_differences_fail_with_a_timed_out_foreign_baseline() {
        let native = native_engine();
        let roundtrip = roundtrip_engine();
        let trino = Engine::Trino(TrinoEngine::with_config(
            "unused".into(),
            TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
        ));
        let engines = [
            ("foreign baseline", &trino),
            ("custom reference", &native),
            ("custom roundtrip", &roundtrip),
        ];
        for (native_type, roundtrip_type, native_kind, roundtrip_kind, value) in [
            (
                "Int32;nullable=false",
                "Int64;nullable=false",
                CellKind::Number,
                CellKind::Number,
                "1",
            ),
            (
                "Int64;nullable=false",
                "Int64;nullable=true",
                CellKind::Number,
                CellKind::Number,
                "1",
            ),
            (
                "Decimal128(10, 2);nullable=true",
                "Decimal128(10, 4);nullable=true",
                CellKind::Decimal { scale: 2 },
                CellKind::Decimal { scale: 4 },
                "1",
            ),
            (
                "Timestamp(Millisecond, None);nullable=true",
                "Timestamp(Microsecond, None);nullable=true",
                CellKind::Other,
                CellKind::Other,
                "1970-01-01T00:00:00",
            ),
        ] {
            for empty in [false, true] {
                let captured = |column_type: &str, kind| {
                    typed_result(
                        if empty { vec![] } else { vec![vec![value]] },
                        vec!["c"],
                        vec![kind],
                        if empty { vec![] } else { vec![vec![kind]] },
                    )
                    .with_column_types(vec![column_type.into()])
                };
                let mut results = MultiEngineResults {
                    results: HashMap::from([
                        ("foreign baseline".into(), QueryResult::new(Duration::MAX)),
                        (
                            "custom reference".into(),
                            captured(native_type, native_kind),
                        ),
                        (
                            "custom roundtrip".into(),
                            captured(roundtrip_type, roundtrip_kind),
                        ),
                    ]),
                    baseline_name: "foreign baseline".into(),
                    schema_mismatches: Vec::new(),
                };
                // Equal rendered values and compatible coarse kinds cannot expose this.
                assert!(matches!(
                    analyze_multi_engine_results(&results, true),
                    MultiEngineComparisonResult::Timeout { .. }
                ));
                record_roundtrip_schema_mismatches(&engines, &mut results);
                let MultiEngineComparisonResult::Fail { error, details } =
                    analyze_multi_engine_results(&results, true)
                else {
                    panic!("a schema mismatch must fail comparison");
                };
                assert!(error.contains("schema mismatch"), "{error}");
                assert!(results.results["custom roundtrip"].is_success());
                assert_eq!(details.disagreements.len(), 1);
                let (pair, difference) = &details.disagreements[0];
                assert_eq!(pair, "custom reference vs custom roundtrip");
                assert!(
                    difference.contains(native_type)
                        && difference.contains(roundtrip_type),
                    "{difference}"
                );
            }
        }
    }

    #[test]
    fn roundtrip_schema_checks_compare_all_successful_pairs() {
        let native = native_engine();
        let roundtrip = roundtrip_engine();
        let engines = [
            ("reference one", &native),
            ("reference two", &native),
            ("roundtrip one", &roundtrip),
            ("roundtrip two", &roundtrip),
        ];
        let mut results = MultiEngineResults {
            results: [
                ("reference one", "Int32;nullable=true"),
                ("reference two", "Int64;nullable=true"),
                ("roundtrip one", "Int16;nullable=true"),
                ("roundtrip two", "Int32;nullable=true"),
            ]
            .into_iter()
            .map(|(name, column_type)| {
                (
                    name.into(),
                    full_result(vec![vec!["1"]])
                        .with_column_types(vec![column_type.into()]),
                )
            })
            .collect(),
            baseline_name: "reference one".into(),
            schema_mismatches: Vec::new(),
        };
        record_roundtrip_schema_mismatches(&engines, &mut results);
        assert!(results.results.values().all(QueryResult::is_success));
        let pairs: Vec<_> = results
            .schema_mismatches
            .iter()
            .map(|mismatch| {
                (
                    mismatch.native_engine.as_str(),
                    mismatch.roundtrip_engine.as_str(),
                )
            })
            .collect();
        assert_eq!(
            pairs,
            [
                ("reference one", "roundtrip one"),
                ("reference two", "roundtrip one"),
                ("reference two", "roundtrip two"),
            ]
        );
    }

    #[test]
    fn roundtrip_schema_checks_reject_alias_mismatches_in_positional_comparisons() {
        let native = native_engine();
        let roundtrip = roundtrip_engine();
        let engines = [("DataFusion", &native), ("Substrait", &roundtrip)];
        for rows in [vec![vec!["1"]], vec![]] {
            let captured = |alias: &str| {
                full_result(rows.clone())
                    .with_columns(vec![alias.into()])
                    .with_column_types(vec!["Int32;nullable=false".into()])
            };
            let mut results = MultiEngineResults {
                results: HashMap::from([
                    ("DataFusion".into(), captured("native_alias")),
                    ("Substrait".into(), captured("roundtrip_alias")),
                ]),
                baseline_name: "DataFusion".into(),
                schema_mismatches: Vec::new(),
            };

            assert!(matches!(
                analyze_multi_engine_results(&results, false),
                MultiEngineComparisonResult::Pass
            ));
            record_roundtrip_schema_mismatches(&engines, &mut results);
            let MultiEngineComparisonResult::Fail { error, .. } =
                analyze_multi_engine_results(&results, false)
            else {
                panic!("a column name mismatch must fail comparison");
            };
            assert!(results.results["Substrait"].is_success());
            assert!(error.contains("column name mismatch"), "{error}");
            assert!(
                error.contains("native_alias") && error.contains("roundtrip_alias"),
                "{error}"
            );
        }
    }

    #[test]
    fn roundtrip_schema_checks_admit_equal_local_and_different_foreign_schemas() {
        let native = native_engine();
        let roundtrip = roundtrip_engine();
        let duckdb = Engine::DuckDb(DuckDbEngine::new());
        let trino = Engine::Trino(TrinoEngine::with_config(
            "unused".into(),
            TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
        ));
        let captured = |column_type: &str| {
            full_result(vec![]).with_column_types(vec![column_type.into()])
        };
        for (left, right, right_type) in [
            (&native, &roundtrip, "Int32;nullable=true"),
            (&native, &duckdb, "Int64;nullable=false"),
            (&duckdb, &roundtrip, "Int64;nullable=false"),
            (&native, &trino, "Int64;nullable=false"),
            (&trino, &roundtrip, "Int64;nullable=false"),
        ] {
            // Labels deliberately resemble native engines even for foreign variants.
            let engines = [("DataFusion", left), ("Substrait", right)];
            let mut results = MultiEngineResults {
                results: HashMap::from([
                    ("DataFusion".into(), captured("Int32;nullable=true")),
                    ("Substrait".into(), captured(right_type)),
                ]),
                baseline_name: "DataFusion".into(),
                schema_mismatches: Vec::new(),
            };
            record_roundtrip_schema_mismatches(&engines, &mut results);
            assert_comparison_passes(results);
        }

        let mut results = MultiEngineResults {
            results: HashMap::from([
                ("reference".into(), QueryResult::new(Duration::MAX)),
                ("roundtrip".into(), captured("Int32;nullable=true")),
            ]),
            baseline_name: "reference".into(),
            schema_mismatches: Vec::new(),
        };
        record_roundtrip_schema_mismatches(
            &[("reference", &native), ("roundtrip", &roundtrip)],
            &mut results,
        );
        assert!(results.schema_mismatches.is_empty());
    }

    #[tokio::test]
    async fn live_roundtrips_preserve_empty_and_nullable_result_schemas()
    -> anyhow::Result<()> {
        let context = match_recognize_test_utils::context::setup_datafusion_context_with_session_config(
            datafusion::prelude::SessionConfig::new().with_target_partitions(1),
        ).await?;
        let engines = [
            (
                "custom reference".into(),
                Engine::DataFusion(DataFusionEngine::with_context(context.clone())),
            ),
            (
                "custom roundtrip".into(),
                Engine::Substrait(SubstraitEngine::with_context(context)),
            ),
        ];
        let sql = "WITH input(ord, price) AS (VALUES (1, CAST(NULL AS BIGINT)), (2, 7))
            SELECT n, first_price FROM input MATCH_RECOGNIZE (
                ORDER BY ord MEASURES COUNT(*) AS n, FIRST(A.price) AS first_price
                ONE ROW PER MATCH PATTERN (A+) DEFINE A AS TRUE)";
        for empty in [false, true] {
            let query = if empty {
                format!("{sql} WHERE FALSE")
            } else {
                sql.into()
            };
            let results =
                execute_multi_engine(&engines, &query, Duration::from_secs(30)).await?;
            assert!(
                matches!(
                    analyze_multi_engine_results(&results, true),
                    MultiEngineComparisonResult::Pass
                ),
                "{results:?}"
            );
            let expected = if empty {
                vec![]
            } else {
                vec![vec!["2".to_string(), "NULL".to_string()]]
            };
            for result in results.results.values() {
                assert_eq!(result.rows.as_ref().unwrap(), &expected);
                assert_eq!(
                    result.column_types.as_ref().unwrap()[1],
                    "Int64;nullable=true"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_format_engine_timings_uses_explicit_order() {
        let results = two_engine_results(
            QueryResult::new(Duration::from_millis(10)),
            QueryResult::new(Duration::from_millis(20)),
        );

        let formatted = format_engine_timings(
            &results,
            Some(&["Trino".to_string(), "DataFusion".to_string()]),
        );
        assert_eq!(formatted, "Trino: 0.020s, DataFusion: 0.010s");
    }

    #[test]
    fn test_format_engine_timings_defaults_to_baseline_first() {
        let results = two_engine_results(
            QueryResult::new(Duration::from_millis(10)),
            QueryResult::new(Duration::from_millis(20)),
        );

        let formatted = format_engine_timings(&results, None);
        assert_eq!(formatted, "DataFusion: 0.010s, Trino: 0.020s");
    }

    #[test]
    fn test_format_engine_timings_marks_errors_and_timeouts() {
        let results = MultiEngineResults {
            results: HashMap::from([
                (
                    "DataFusion".into(),
                    QueryResult::new(Duration::from_millis(15)),
                ),
                ("DuckDB".into(), QueryResult::new(Duration::MAX)),
                (
                    "Substrait".into(),
                    QueryResult::new(Duration::ZERO).with_error("plan failed"),
                ),
                (
                    "Trino".into(),
                    QueryResult::new(Duration::MAX).with_error("query aborted"),
                ),
            ]),
            baseline_name: "DataFusion".into(),
            schema_mismatches: Vec::new(),
        };

        assert_eq!(
            format_engine_timings(&results, None),
            "DataFusion: 0.015s, DuckDB: TIMEOUT, Substrait: ERROR, Trino: ERROR"
        );
        assert_eq!(
            format_engine_timings(
                &results,
                Some(&["DuckDB".to_string(), "Substrait".to_string()]),
            ),
            "DuckDB: TIMEOUT, Substrait: ERROR"
        );
    }

    #[test]
    fn error_takes_precedence_over_timeout_sentinel_in_comparison_results() {
        let aborted = || QueryResult::new(Duration::MAX).with_error("query aborted");
        let two_engine = two_engine_results(full_result(vec![vec!["1"]]), aborted());
        match analyze_multi_engine_results(&two_engine, true) {
            MultiEngineComparisonResult::Fail { error, details } => {
                assert!(error.contains("Trino: Error: query aborted"), "{error}");
                assert_eq!(
                    details.disagreements,
                    [("Trino".to_owned(), "Error: query aborted".to_owned())]
                );
            }
            other => panic!("expected peer error to fail comparison, got {other:?}"),
        }

        let single_engine = MultiEngineResults {
            results: HashMap::from([("DataFusion".into(), aborted())]),
            baseline_name: "DataFusion".into(),
            schema_mismatches: Vec::new(),
        };
        match analyze_multi_engine_results(&single_engine, true) {
            MultiEngineComparisonResult::Fail { error, details } => {
                assert_eq!(error, "query aborted");
                assert_eq!(details.baseline_outcome, "query aborted");
            }
            other => {
                panic!("expected single-engine error to fail comparison, got {other:?}")
            }
        }
    }

    #[test]
    fn timeout_outcomes_distinguish_single_other_and_inconclusive_results() {
        let timeout = || QueryResult::new(Duration::MAX);
        let single = MultiEngineResults {
            results: HashMap::from([("DataFusion".into(), timeout())]),
            baseline_name: "DataFusion".into(),
            schema_mismatches: Vec::new(),
        };
        for (results, expected) in [
            (single, "DataFusion"),
            (two_engine_results(full_result(vec![]), timeout()), "Trino"),
        ] {
            match analyze_multi_engine_results(&results, true) {
                MultiEngineComparisonResult::Timeout { timed_out } => {
                    assert_eq!(timed_out, [expected])
                }
                other => panic!("expected timeout for {expected}, got {other:?}"),
            }
        }
        for (other_result, reason, expected_timeouts, expected_successes) in [
            (
                timeout(),
                "all engines timed out",
                vec!["DataFusion", "Trino"],
                vec![],
            ),
            (
                full_result(vec![]),
                "baseline timed out before comparison",
                vec!["DataFusion"],
                vec!["Trino"],
            ),
        ] {
            let results = two_engine_results(timeout(), other_result);
            match analyze_multi_engine_results(&results, true) {
                MultiEngineComparisonResult::Inconclusive {
                    reason: actual,
                    timed_out,
                    successful,
                } => {
                    assert_eq!(actual, reason);
                    assert_eq!(timed_out, expected_timeouts);
                    assert_eq!(successful, expected_successes);
                }
                other => panic!("expected inconclusive: {reason}, got {other:?}"),
            }
        }
    }

    #[test]
    fn comparison_requires_materialized_rows_and_consistent_counts() {
        for (baseline, diagnostic) in [
            (
                QueryResult::new(Duration::from_millis(10)),
                "returned no row data",
            ),
            (
                full_result(vec![vec!["1"]]).with_row_count(2),
                "row count metadata mismatch",
            ),
        ] {
            let results = MultiEngineResults {
                results: HashMap::from([("DataFusion".into(), baseline)]),
                baseline_name: "DataFusion".into(),
                schema_mismatches: Vec::new(),
            };
            match analyze_multi_engine_results(&results, true) {
                MultiEngineComparisonResult::Fail { error, details } => {
                    assert!(error.contains(diagnostic), "{error}");
                    assert!(details.disagreements.is_empty());
                }
                other => panic!("expected baseline failure: {other:?}"),
            }
        }
        assert_trino_disagreement_contains(
            two_engine_results(
                full_result(vec![vec!["1"]]),
                QueryResult::new(Duration::from_millis(10)),
            ),
            "returned no row data",
        );
    }

    #[test]
    fn typed_comparison_distinguishes_null_from_string_null() {
        assert_trino_disagreement_contains(
            two_engine_results(
                typed_result(
                    vec![vec!["NULL"]],
                    vec!["c"],
                    vec![CellKind::Text],
                    vec![vec![CellKind::Null]],
                ),
                typed_result(
                    vec![vec!["NULL"]],
                    vec!["c"],
                    vec![CellKind::Text],
                    vec![vec![CellKind::Text]],
                ),
            ),
            "Value kind",
        );
    }

    #[test]
    fn column_names_matter_only_in_named_comparison() {
        let results = two_engine_results(
            typed_result(
                vec![vec!["1"]],
                vec!["count(*)"],
                vec![CellKind::Number],
                vec![vec![CellKind::Number]],
            ),
            typed_result(
                vec![vec!["1"]],
                vec!["_col0"],
                vec![CellKind::Number],
                vec![vec![CellKind::Number]],
            ),
        );
        assert_trino_disagreement_contains(results.clone(), "Columns");
        assert!(matches!(
            analyze_multi_engine_results(&results, false),
            MultiEngineComparisonResult::Pass
        ));
    }

    #[test]
    fn positional_comparison_rejects_unequal_empty_schemas() {
        let results = two_engine_results(
            typed_result(vec![], vec!["a"], vec![CellKind::Number], vec![]),
            typed_result(
                vec![],
                vec!["a", "b"],
                vec![CellKind::Number, CellKind::Number],
                vec![],
            ),
        );

        match analyze_multi_engine_results(&results, false) {
            MultiEngineComparisonResult::Fail { details, .. } => {
                assert!(details.disagreements[0].1.contains("Column count"));
            }
            other => panic!("expected fail, got {other:?}"),
        }
    }

    #[test]
    fn decimal_and_approximate_comparison_obeys_scale_and_operand_order() {
        use CellKind::{ApproxNumber, Decimal};
        // Each accepted decimal approximation has a rejection using the same scale.
        // A fixed tolerance cannot satisfy both the scale4 and scale12 rows.
        for (decimal, approximate, scale, passes) in [
            ("0.9", "1", 1, false),
            ("0.900001", "1", 1, true),
            ("-9E-1", "-1", 1, false),
            ("-0.05", "+5e-2", 1, false),
            ("-0.05", "+4.999e-2", 1, true),
            ("9e40", "1e41", -40, false),
            ("9e40", "9.999e40", -40, true),
            ("1e400", "10e399", 0, true),
            ("1e400", "1", 0, false),
            ("1", "1e-1000000000", 0, true),
            ("1", "-1e-1000000000", 0, false),
            ("40.333333", "40.333333333333336", 6, true),
            ("-40.333333", "-40.333333333333336", 6, true),
            ("40.333333", "40.3333341", 6, false),
            ("0", "0.0000000000005", 12, true),
            ("0", "0.000000000002", 12, false),
            ("1.23", "1.23009", 4, true),
            ("1.23", "1.23011", 4, false),
        ] {
            for (left, right) in [
                (
                    scalar_result(decimal, Decimal { scale }),
                    scalar_result(approximate, ApproxNumber),
                ),
                (
                    scalar_result(approximate, ApproxNumber),
                    scalar_result(decimal, Decimal { scale }),
                ),
            ] {
                let results = two_engine_results(left, right);
                if passes {
                    assert_comparison_passes(results);
                } else {
                    assert_trino_disagreement_contains(results, "Value at");
                }
            }
        }
        for (left, right, kind) in [
            ("40.333333", "40.333334", Decimal { scale: 6 }),
            ("24890.88", "24890.87", ApproxNumber),
        ] {
            assert_trino_disagreement_contains(
                two_engine_results(scalar_result(left, kind), scalar_result(right, kind)),
                "Value at",
            );
        }
    }

    #[test]
    fn exact_numeric_comparison_does_not_convert_through_f64() {
        assert_trino_disagreement_contains(
            two_engine_results(
                scalar_result("9007199254740992", CellKind::Number),
                scalar_result("9007199254740993", CellKind::Number),
            ),
            "Value at",
        );
    }

    #[test]
    fn approximate_numeric_comparison_rejects_nonfinite_mismatch() {
        for other in ["-Infinity", "1.7976931348623157e308"] {
            assert_trino_disagreement_contains(
                two_engine_results(
                    scalar_result("Infinity", CellKind::ApproxNumber),
                    scalar_result(other, CellKind::ApproxNumber),
                ),
                "Value at",
            );
        }
    }

    #[test]
    fn timed_out_baseline_still_compares_surviving_engines() {
        for (other_value, agrees) in [("1", true), ("2", false)] {
            let results = MultiEngineResults {
                results: HashMap::from([
                    ("DataFusion".into(), QueryResult::new(Duration::MAX)),
                    ("Trino".into(), full_result(vec![vec!["1"]])),
                    (
                        "DataFusion (without-pattern-optimizer)".into(),
                        full_result(vec![vec![other_value]]),
                    ),
                ]),
                baseline_name: "DataFusion".into(),
                schema_mismatches: Vec::new(),
            };
            match (agrees, analyze_multi_engine_results(&results, true)) {
                (true, MultiEngineComparisonResult::Timeout { timed_out }) => {
                    assert_eq!(timed_out, ["DataFusion"])
                }
                (false, MultiEngineComparisonResult::Fail { error, details }) => {
                    assert_eq!(
                        error,
                        "1 engine pair(s) disagree while baseline timed out"
                    );
                    assert_eq!(details.baseline_outcome, "baseline timed out");
                    assert_eq!(details.disagreements.len(), 1);
                    assert_eq!(
                        details.disagreements[0].0,
                        "DataFusion (without-pattern-optimizer) vs Trino"
                    );
                    assert!(
                        details.disagreements[0].1.contains("Value at"),
                        "{:?}",
                        details.disagreements
                    );
                }
                (_, other) => panic!("surviving engines agree={agrees}: {other:?}"),
            }
        }
    }

    #[test]
    fn timed_out_baseline_reports_disagreements_between_all_survivors() {
        let approximate = |value| scalar_result(value, CellKind::ApproxNumber);
        let mut results = MultiEngineResults {
            results: HashMap::from([
                ("baseline".into(), QueryResult::new(Duration::MAX)),
                ("D".into(), approximate("-9e-13")),
                ("C".into(), approximate("8e-13")),
                ("A".into(), approximate("0")),
                ("B".into(), approximate("-8e-13")),
            ]),
            baseline_name: "baseline".into(),
            schema_mismatches: Vec::new(),
        };

        let MultiEngineComparisonResult::Fail { error, details } =
            analyze_multi_engine_results(&results, true)
        else {
            panic!("expected approximate disagreements after the baseline timed out");
        };
        assert_eq!(error, "2 engine pair(s) disagree while baseline timed out");
        assert_eq!(
            details.disagreements,
            [
                (
                    "B vs C".to_owned(),
                    "Value at [0,0] c: \"-8e-13\" vs \"8e-13\"".to_owned(),
                ),
                (
                    "C vs D".to_owned(),
                    "Value at [0,0] c: \"8e-13\" vs \"-9e-13\"".to_owned(),
                ),
            ]
        );

        results.baseline_name = "A".into();
        assert!(matches!(
            analyze_multi_engine_results(&results, true),
            MultiEngineComparisonResult::Timeout { .. }
        ));
    }
}
