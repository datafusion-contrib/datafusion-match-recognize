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

//! Query results, benchmark metadata, and comparison tables.

use crate::cli::shared::{
    format_query_labels, format_ratio_or_timeout, format_time_or_timeout,
};
use anyhow::Context;
use console::{Alignment, measure_text_width, pad_str};
use serde::{Deserialize, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt::Write;
use std::fs;
use std::io::{Read, Write as _};
use std::path::Path;
use std::time::Duration;

/// Hash a file's exact bytes without loading it into memory.
pub(super) fn file_sha256(path: &Path) -> anyhow::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(sha256_hex(digest))
}

pub(super) fn sha256_hex(digest: Sha256) -> String {
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(hex, "{byte:02x}").expect("writing to a String succeeds");
    }
    hex
}

/// Coarse value category captured for differential comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellKind {
    /// SQL NULL value.
    Null,
    /// Boolean value.
    Bool,
    /// Integer or exact numeric value without declared scale.
    Number,
    /// Exact decimal value with its declared scale.
    Decimal { scale: i8 },
    /// Floating-point value compared with numerical tolerance.
    ApproxNumber,
    /// Text value.
    Text,
    /// Other typed value, such as date/time or interval.
    Other,
}

/// Results of one query execution, including timing, data, or an explain plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    /// Optional query name (metadata for tracking)
    pub query_name: Option<String>,

    /// Optional stable built-in query identifier (e.g. `C01`, `D06`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_id: Option<String>,

    /// Optional benchmark suite (`core` or `diagnostic`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite: Option<String>,

    /// Optional benchmark group slug (e.g. `rich-sql2016`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,

    /// Optional cross-engine compatibility tier (`portable`, `trino-portable`, `duckdb-portable`, `datafusion-only`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,

    /// Optional diagnostic target mechanism slug
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_target: Option<String>,

    /// Optional diagnostic control profile selector
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_control: Option<String>,

    /// Query execution time, or `Duration::MAX` when the query timed out.
    pub elapsed: Duration,

    /// Successful benchmark iterations in execution order, including those before a timeout.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iteration_times: Vec<Duration>,

    /// Exact SQL submitted to the engine by a query command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_sql: Option<String>,

    /// Number of rows (for Benchmark and FullData modes)
    pub row_count: Option<usize>,

    /// Full row data (for FullData mode only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<Vec<String>>>,

    /// Column names corresponding to `rows` (for FullData mode only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<Vec<String>>,

    /// Engine data types and nullability, when supplied by a typed engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column_types: Option<Vec<String>>,

    /// Coarse column value categories corresponding to `columns`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column_kinds: Option<Vec<CellKind>>,

    /// Coarse value categories corresponding to `rows`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cell_kinds: Option<Vec<Vec<CellKind>>>,

    /// Explain output (for Explain mode only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain_output: Option<String>,

    /// Error returned by the engine during query execution, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl QueryResult {
    /// Create a new QueryResult with the required elapsed duration
    pub fn new(elapsed: Duration) -> Self {
        Self {
            query_name: None,
            query_id: None,
            suite: None,
            group: None,
            tier: None,
            diagnostic_target: None,
            diagnostic_control: None,
            elapsed,
            iteration_times: Vec::new(),
            query_sql: None,
            row_count: None,
            rows: None,
            columns: None,
            column_types: None,
            column_kinds: None,
            cell_kinds: None,
            explain_output: None,
            error: None,
        }
    }

    /// Set the query name (if provided)
    pub fn with_query_name(mut self, name: Option<impl Into<String>>) -> Self {
        self.query_name = name.map(|n| n.into());
        self
    }

    /// Set the row count
    pub fn with_row_count(mut self, count: usize) -> Self {
        self.row_count = Some(count);
        self
    }

    /// Preserve each successful benchmark iteration without changing the summary time.
    pub fn with_iteration_times(mut self, times: Vec<Duration>) -> Self {
        self.iteration_times = times;
        self
    }

    /// Set the full row data
    pub fn with_rows(mut self, rows: Vec<Vec<String>>) -> Self {
        self.rows = Some(rows);
        self
    }

    /// Set the output column names
    pub fn with_columns(mut self, columns: Vec<String>) -> Self {
        self.columns = Some(columns);
        self
    }

    /// Set typed schema details for comparisons between builds of one engine.
    pub fn with_column_types(mut self, column_types: Vec<String>) -> Self {
        self.column_types = Some(column_types);
        self
    }

    /// Set the output column value categories.
    pub fn with_column_kinds(mut self, column_kinds: Vec<CellKind>) -> Self {
        self.column_kinds = Some(column_kinds);
        self
    }

    /// Set the full row value categories.
    pub fn with_cell_kinds(mut self, cell_kinds: Vec<Vec<CellKind>>) -> Self {
        self.cell_kinds = Some(cell_kinds);
        self
    }

    /// Set the explain output
    pub fn with_explain_output(mut self, output: impl Into<String>) -> Self {
        self.explain_output = Some(output.into());
        self
    }

    /// Set the error message
    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }

    /// Check if this result represents a timeout (elapsed time is Duration::MAX)
    pub fn is_timeout(&self) -> bool {
        self.elapsed == Duration::MAX
    }

    /// Check if this result represents an error
    pub fn is_error(&self) -> bool {
        self.error.is_some()
    }

    /// Check if this result represents a successful execution
    pub fn is_success(&self) -> bool {
        !self.is_timeout() && !self.is_error()
    }
}

/// Represents the complete results of a benchmark run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResults {
    pub benchmark_name: String,
    pub queries: Vec<QueryResult>,
    pub metadata: BenchmarkMetadata,
}

/// Metadata about the benchmark execution environment
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invocation: Option<BenchmarkInvocation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    pub profile_selector: String,
    pub datafusion_version: String,
    pub match_recognize_version: String,
    pub num_cpus: usize,
    pub timestamp: String,
}

/// Resolved benchmark configuration and the identities observed at invocation.
///
/// The checkout is inspected at run time. Its revision is not build provenance:
/// a copied or older executable has its own independent SHA-256 identity.
/// JSON stores non-UTF-8 paths as escaped diagnostic strings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkInvocation {
    #[serde(serialize_with = "serialize_benchmark_path")]
    pub source_checkout_path: std::path::PathBuf,
    pub source_revision: Option<String>,
    pub source_dirty: Option<bool>,
    #[serde(serialize_with = "serialize_benchmark_path")]
    pub executable_path: std::path::PathBuf,
    pub executable_sha256: String,
    pub command: Vec<String>,
    pub dataset: String,
    pub scale_factor: f64,
    pub partitions: usize,
    /// `None` means the engine's default batch size was requested.
    pub requested_batch_size: Option<usize>,
    pub timeout_seconds: f64,
    pub iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterbalanced: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presorted: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_control: Option<bool>,
}

pub(super) fn benchmark_diagnostic_string(value: &OsStr) -> String {
    match value.to_str() {
        Some(value) => value.to_owned(),
        // Keep the native bytes visible in diagnostic provenance.
        None => format!("{value:?}"),
    }
}

fn serialize_benchmark_path<S>(path: &Path, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_str(&benchmark_diagnostic_string(path.as_os_str()))
}

impl BenchmarkResults {
    /// Create a new BenchmarkResults with the given name.
    ///
    /// Automatically captures metadata about the execution environment.
    pub fn new(prefix: &str, profile_selector: String) -> Self {
        Self {
            benchmark_name: result_identity(prefix, &profile_selector),
            queries: Vec::new(),
            metadata: BenchmarkMetadata {
                invocation: None,
                engine_version: None,
                profile_selector,
                datafusion_version: datafusion::DATAFUSION_VERSION.to_string(),
                match_recognize_version: env!("CARGO_PKG_VERSION").to_string(),
                num_cpus: num_cpus::get(),
                timestamp: chrono::Utc::now().to_rfc3339(),
            },
        }
    }

    /// Get a query result by name.
    ///
    /// Returns `None` if no query with the given name exists.
    pub fn get(&self, query_name: &str) -> Option<&QueryResult> {
        self.queries
            .iter()
            .find(|q| q.query_name.as_deref() == Some(query_name))
    }

    /// Save the results to a JSON file.
    pub fn save_json(&self, path: &Path) -> anyhow::Result<()> {
        let directory = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut builder = tempfile::Builder::new();
        builder.prefix(".benchmark-results-");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o666));
        }
        let mut file = builder.tempfile_in(directory)?;
        file.write_all(serde_json::to_string_pretty(self)?.as_bytes())?;
        if let Ok(metadata) = fs::metadata(path) {
            file.as_file().set_permissions(metadata.permissions())?;
        }
        file.persist(path)
            .map_err(|error| error.error)
            .with_context(|| format!("Replacing benchmark results {}", path.display()))?;
        Ok(())
    }
}

/// Stable artifact identity, including mechanisms hidden by custom engine labels.
pub(super) fn result_identity(prefix: &str, profile_selector: &str) -> String {
    let profile = escape_profile_selector(profile_selector, true);
    format!("{prefix}_{profile}")
}

pub(super) fn escape_profile_selector(
    profile_selector: &str,
    preserve_uppercase: bool,
) -> String {
    // Escape each byte instead of replacing punctuation: distinct selectors must
    // retain distinct identities, including labels containing '/', '@', or '~'.
    let mut profile = String::new();
    for byte in profile_selector.bytes() {
        if byte.is_ascii_lowercase()
            || byte.is_ascii_digit()
            || (preserve_uppercase && byte.is_ascii_uppercase())
            || matches!(byte, b'-' | b'_')
        {
            profile.push(char::from(byte));
        } else {
            profile.push_str(&format!("~{byte:02x}"));
        }
    }
    profile
}

/// Convert a duration to milliseconds.
pub fn format_duration(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

// -------------------------------------------------------------------------
// Result Display Utilities
// -------------------------------------------------------------------------

/// Distributional ratio summary comparing two engines (`other / baseline`).
///
/// A ratio `> 1.0` means `baseline` is faster than `other`; `< 1.0` means `baseline` is slower.
#[derive(Debug, Clone, PartialEq)]
pub struct RatioSummary {
    pub valid_count: usize,
    pub invalid_queries: Vec<(String, &'static str)>,
    pub geomean: f64,
    pub median: f64,
    pub p05: f64,
    pub p95: f64,
    pub worst: Option<(String, f64)>,
    pub best: Option<(String, f64)>,
    pub group_geomeans: Vec<(String, usize, f64)>,
}

/// One row of an `--auto-control` diagnostic summary.
#[derive(Debug, Clone)]
pub struct AutoControlSummaryRow {
    pub query_name: String,
    pub target: String,
    pub control_label: String,
    pub default_result: Option<QueryResult>,
    pub control_result: Option<QueryResult>,
}

/// Compute Core-suite distributional statistics for `other / baseline` over `query_names`.
///
/// Timeouts, errors, invalid timings, and row-count mismatches are recorded in
/// `invalid_queries` and excluded from the statistics. When both runs report
/// iteration times, their sample counts must also match.
pub fn compute_ratio_summary(
    baseline: &BenchmarkResults,
    other: &BenchmarkResults,
    query_names: &[String],
) -> RatioSummary {
    let mut valid_entries: Vec<(String, Option<String>, f64)> = Vec::new();
    let mut invalid_queries: Vec<(String, &'static str)> = Vec::new();

    for query_name in query_names {
        let base_res = baseline.get(query_name);
        let other_res = other.get(query_name);
        let (Some(b), Some(o)) = (base_res, other_res) else {
            continue;
        };
        if b.is_error() || o.is_error() {
            invalid_queries.push((query_name.clone(), "error"));
            continue;
        }
        if b.is_timeout() || o.is_timeout() {
            invalid_queries.push((query_name.clone(), "timeout"));
            continue;
        }
        if let (Some(b_rows), Some(o_rows)) = (b.row_count, o.row_count)
            && b_rows != o_rows
        {
            invalid_queries.push((query_name.clone(), "row_mismatch"));
            continue;
        }
        if !b.iteration_times.is_empty()
            && !o.iteration_times.is_empty()
            && b.iteration_times.len() != o.iteration_times.len()
        {
            invalid_queries.push((query_name.clone(), "sample_count_mismatch"));
            continue;
        }
        let b_ms = format_duration(b.elapsed);
        let o_ms = format_duration(o.elapsed);
        if b_ms <= 0.0 || o_ms <= 0.0 || !b_ms.is_finite() || !o_ms.is_finite() {
            invalid_queries.push((query_name.clone(), "invalid_time"));
            continue;
        }
        let group = b.group.clone().or_else(|| o.group.clone());
        valid_entries.push((query_name.clone(), group, o_ms / b_ms));
    }

    if valid_entries.is_empty() {
        return RatioSummary {
            valid_count: 0,
            invalid_queries,
            geomean: f64::NAN,
            median: f64::NAN,
            p05: f64::NAN,
            p95: f64::NAN,
            worst: None,
            best: None,
            group_geomeans: Vec::new(),
        };
    }

    let n = valid_entries.len();
    let geomean =
        (valid_entries.iter().map(|(_, _, r)| r.ln()).sum::<f64>() / n as f64).exp();

    let mut sorted_ratios: Vec<f64> = valid_entries.iter().map(|(_, _, r)| *r).collect();
    sorted_ratios.sort_by(|a, b| a.total_cmp(b));
    let median = if n.is_multiple_of(2) {
        (sorted_ratios[n / 2 - 1] + sorted_ratios[n / 2]) / 2.0
    } else {
        sorted_ratios[n / 2]
    };
    let percentile = |p: f64| -> f64 {
        let idx = ((p * n as f64).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);
        sorted_ratios[idx]
    };
    let p05 = percentile(0.05);
    let p95 = percentile(0.95);

    let worst = valid_entries
        .iter()
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(name, _, r)| (name.clone(), *r));
    let best = valid_entries
        .iter()
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(name, _, r)| (name.clone(), *r));

    let has_any_group = valid_entries.iter().any(|(_, group, _)| group.is_some());
    let mut group_order: Vec<String> = Vec::new();
    let mut group_logs: HashMap<String, (usize, f64)> = HashMap::new();
    if has_any_group {
        for (_, group, ratio) in &valid_entries {
            let label = group.clone().unwrap_or_else(|| "ungrouped".to_string());
            let entry = group_logs.entry(label.clone()).or_insert_with(|| {
                group_order.push(label);
                (0, 0.0)
            });
            entry.0 += 1;
            entry.1 += ratio.ln();
        }
    }
    let group_geomeans = group_order
        .into_iter()
        .map(|label| {
            let (count, sum_ln) = group_logs[&label];
            (label, count, (sum_ln / count as f64).exp())
        })
        .collect();

    RatioSummary {
        valid_count: n,
        invalid_queries,
        geomean,
        median,
        p05,
        p95,
        worst,
        best,
        group_geomeans,
    }
}

/// Print benchmark results and ratio summaries for each suite independently.
pub fn print_results(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
    title: &str,
) {
    let all_names = collect_query_names(results, engine_order);
    let (core_names, diag_names) =
        partition_query_names_by_suite(results, engine_order, &all_names);
    if !core_names.is_empty() || all_names.is_empty() {
        let core_title = if diag_names.is_empty() {
            title.to_owned()
        } else {
            format!("{title} — Core Suite")
        };
        print_suite_section(
            results,
            engine_order,
            &core_names,
            &core_title,
            Some("Core"),
        );
    }
    if !diag_names.is_empty() {
        let diag_title = if core_names.is_empty() {
            format!("{title} — Diagnostic Suite")
        } else {
            format!("{title} — Diagnostic Suite (isolated; excluded from Core geomean)")
        };
        print_suite_section(results, engine_order, &diag_names, &diag_title, None);
    }
}

/// Print dedicated `--auto-control` diagnostic summary pairing default vs each query's control.
pub fn print_auto_control_summary(rows: &[AutoControlSummaryRow]) {
    println!("\n{}", "=".repeat(120));
    println!("Diagnostic Auto-Control Comparison (Speedup = Control / Default)");
    println!("{}", "=".repeat(120));
    if rows.is_empty() {
        println!("No diagnostic control pairs to display.");
        return;
    }

    let query_width = 40;
    let target_width = 24;
    let control_width = 30;
    let metric_width = 12;
    let header_style = console::Style::new().bold();
    let header = [
        ("Query", query_width, Alignment::Left),
        ("Target", target_width, Alignment::Left),
        ("Control", control_width, Alignment::Left),
        ("Default", metric_width, Alignment::Right),
        ("Control", metric_width, Alignment::Right),
        ("Speedup", metric_width, Alignment::Right),
    ]
    .into_iter()
    .map(|(title, width, align)| {
        pad_str(
            &header_style.apply_to(title).to_string(),
            width,
            align,
            None,
        )
        .into_owned()
    })
    .collect::<Vec<_>>()
    .join(" ");
    println!("{header}");
    println!("{}", "-".repeat(measure_text_width(&header)));

    let labels = format_query_labels(
        rows.iter().map(|row| row.query_name.as_str()),
        query_width - 2,
    );
    for (row, label) in rows.iter().zip(labels) {
        let [default_cell, control_cell, speedup_cell] =
            comparison_cells([row.default_result.as_ref(), row.control_result.as_ref()]);
        println!(
            "{} {} {} {} {} {}",
            pad_str(&label, query_width, Alignment::Left, None),
            pad_str(&row.target, target_width, Alignment::Left, Some("...")),
            pad_str(
                &row.control_label,
                control_width,
                Alignment::Left,
                Some("..."),
            ),
            pad_str(&default_cell, metric_width, Alignment::Right, None),
            pad_str(&control_cell, metric_width, Alignment::Right, None),
            pad_str(&speedup_cell, metric_width, Alignment::Right, None),
        );
    }
}

fn print_suite_section(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
    query_names: &[String],
    title: &str,
    summary_label: Option<&str>,
) {
    println!("\n{}", "=".repeat(95));
    println!("{title}");
    println!("{}", "=".repeat(95));

    match engine_order.len() {
        0 => println!("No results to display."),
        1 => {
            let name = &engine_order[0];
            if let Some(r) = results.get(name) {
                print_single_engine_results(r, name, query_names);
            }
        }
        2 => print_two_engine_comparison(results, engine_order, query_names),
        _ => print_multi_engine_comparison(results, engine_order, query_names),
    }
    if let Some(summary_label) = summary_label {
        print_distribution_summaries(results, engine_order, query_names, summary_label);
    }
}

fn print_distribution_summaries(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
    query_names: &[String],
    summary_label: &str,
) {
    if engine_order.len() < 2 || query_names.is_empty() {
        return;
    }
    let baseline_name = &engine_order[0];
    let Some(baseline) = results.get(baseline_name) else {
        return;
    };
    for other_name in &engine_order[1..] {
        let Some(other) = results.get(other_name) else {
            continue;
        };
        let summary = compute_ratio_summary(baseline, other, query_names);
        if summary.valid_count == 0 && summary.invalid_queries.is_empty() {
            continue;
        }
        println!(
            "\n{summary_label} Summary ({other_name} / {baseline_name}; >1.00x means {baseline_name} faster):"
        );
        if summary.valid_count > 0 {
            println!(
                "  Valid queries: {} | Geomean: {:.2}x | Median: {:.2}x | p05: {:.2}x | p95: {:.2}x",
                summary.valid_count,
                summary.geomean,
                summary.median,
                summary.p05,
                summary.p95
            );
            if let Some((worst_name, worst_ratio)) = &summary.worst {
                println!("  Worst ratio:   {worst_ratio:.2}x ({worst_name})");
            }
            if let Some((best_name, best_ratio)) = &summary.best {
                println!("  Best ratio:    {best_ratio:.2}x ({best_name})");
            }
            if !summary.group_geomeans.is_empty() {
                println!("  Per-group geomeans:");
                for (group, count, geomean) in &summary.group_geomeans {
                    println!("    - {group:<24} {geomean:>6.2}x ({count} queries)");
                }
            }
        }
        if !summary.invalid_queries.is_empty() {
            println!(
                "  WARNING: {} invalid/incomplete query(ies) excluded from ratio:",
                summary.invalid_queries.len()
            );
            for (name, reason) in &summary.invalid_queries {
                println!("    - {name} ({reason})");
            }
        }
    }
}

fn partition_query_names_by_suite(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
    query_names: &[String],
) -> (Vec<String>, Vec<String>) {
    let mut core = Vec::new();
    let mut diag = Vec::new();
    for name in query_names {
        let suite = engine_order.iter().find_map(|engine| {
            results
                .get(engine)
                .and_then(|res| res.get(name))
                .and_then(|q| q.suite.as_deref())
        });
        match suite {
            Some("diagnostic") => diag.push(name.clone()),
            _ => core.push(name.clone()),
        }
    }
    (core, diag)
}

/// Print multi-engine comparison table
fn print_multi_engine_comparison(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
    query_names: &[String],
) {
    if results.is_empty() || query_names.is_empty() {
        println!("No results to display.");
        return;
    }

    // Calculate column widths
    let query_col_width = 40;
    let time_cols: Vec<_> = engine_order
        .iter()
        .map(|name| (name, timing_cell_width(name, 14)))
        .collect();
    let labels =
        format_query_labels(query_names.iter().map(String::as_str), query_col_width - 2);

    // Print header
    let header_style = console::Style::new().bold();
    let headers = time_cols
        .iter()
        .map(|(name, width)| (header_style.apply_to(name).to_string(), *width));
    let header = format_timing_row(
        &header_style.apply_to("Query").to_string(),
        query_col_width,
        headers,
    );
    println!("\n{header}");
    println!("{}", "-".repeat(measure_text_width(&header)));

    // Print each query row
    for (query_name, label) in query_names.iter().zip(labels) {
        let cells = time_cols.iter().map(|(engine_name, width)| {
            let query = results
                .get(*engine_name)
                .and_then(|engine_results| engine_results.get(query_name));
            (format_timing_cell(query), *width)
        });
        println!("{}", format_timing_row(&label, query_col_width, cells));
    }
}

/// Print single-engine results
fn print_single_engine_results(
    results: &BenchmarkResults,
    engine_name: &str,
    query_names: &[String],
) {
    let header_style = console::Style::new().bold();
    println!("{engine_name} Results:");
    let header = format_timing_row(
        &header_style.apply_to("Query").to_string(),
        50,
        [(header_style.apply_to("Time (ms)").to_string(), 12)],
    );
    println!("{header}");
    println!("{}", "-".repeat(65));
    let matched: Vec<_> = query_names
        .iter()
        .filter_map(|name| results.get(name))
        .collect();
    let names = matched
        .iter()
        .map(|query| query.query_name.as_deref().unwrap());
    let labels = format_query_labels(names, 48);
    for (query, label) in matched.iter().zip(labels) {
        let time = format_timing_cell(Some(query));
        println!("{}", format_timing_row(&label, 50, [(time, 12)]));
    }
}

/// Print two-engine comparison with ratio
fn print_two_engine_comparison(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
    query_names: &[String],
) {
    let engine1 = &engine_order[0];
    let engine2 = &engine_order[1];
    let first_width = timing_cell_width(engine1, 12);
    let second_width = timing_cell_width(engine2, 12);

    let labels = format_query_labels(query_names.iter().map(String::as_str), 48);

    let header_style = console::Style::new().bold();
    let header = format_timing_row(
        &header_style.apply_to("Query").to_string(),
        50,
        [
            (header_style.apply_to(engine1).to_string(), first_width),
            (header_style.apply_to(engine2).to_string(), second_width),
            (header_style.apply_to("Ratio").to_string(), 10),
        ],
    );
    println!("{header}");
    println!("{}", "-".repeat(measure_text_width(&header)));

    for (query_name, label) in query_names.iter().zip(labels) {
        let [time1, time2, ratio] = comparison_cells([
            results.get(engine1).and_then(|r| r.get(query_name)),
            results.get(engine2).and_then(|r| r.get(query_name)),
        ]);

        let row = format_timing_row(
            &label,
            50,
            [(time1, first_width), (time2, second_width), (ratio, 10)],
        );
        println!("{row}");
    }
}

fn format_timing_cell(query: Option<&QueryResult>) -> String {
    match query {
        Some(query) if query.is_error() => console::Style::new()
            .red()
            .bold()
            .apply_to("ERROR")
            .to_string(),
        Some(query) => format_time_or_timeout(format_duration(query.elapsed)),
        None => "N/A".to_owned(),
    }
}

fn timing_cell_width(name: &str, minimum: usize) -> usize {
    minimum.max(measure_text_width(name))
}

fn format_timing_row(
    label: &str,
    query_width: usize,
    cells: impl IntoIterator<Item = (impl AsRef<str>, usize)>,
) -> String {
    let mut row = pad_str(label, query_width, Alignment::Left, None).into_owned();
    for (cell, width) in cells {
        row.push(' ');
        row.push_str(&pad_str(cell.as_ref(), width, Alignment::Right, None));
    }
    row
}

fn comparison_cells(queries: [Option<&QueryResult>; 2]) -> [String; 3] {
    let ratio = match queries {
        [Some(first), Some(second)] if first.is_success() && second.is_success() => {
            let row_mismatch = first
                .row_count
                .zip(second.row_count)
                .is_some_and(|(left, right)| left != right);
            if row_mismatch {
                console::Style::new()
                    .red()
                    .bold()
                    .apply_to("INVALID")
                    .to_string()
            } else {
                format_ratio_or_timeout(
                    format_duration(first.elapsed),
                    format_duration(second.elapsed),
                )
            }
        }
        _ => "-".to_owned(),
    };
    let [first, second] = queries.map(format_timing_cell);
    [first, second, ratio]
}

fn collect_query_names(
    results: &HashMap<String, BenchmarkResults>,
    engine_order: &[String],
) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut names = Vec::new();

    for engine in engine_order {
        if let Some(engine_results) = results.get(engine) {
            for query in &engine_results.queries {
                if let Some(name) = &query.query_name
                    && seen.insert(name.clone())
                {
                    names.push(name.clone());
                }
            }
        }
    }

    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_labels_truncate_wide_names_and_number_collisions() {
        let common = "界".repeat(24);
        let first = format!("{common}-first.sql");
        let second = format!("{common}-second.sql");
        let numbered_stem = "界".repeat(20);
        let reserved_label = format!("[1] {numbered_stem}...");
        let emoji = format!("{}.sql", "\u{2764}\u{fe0f}".repeat(24));
        let labels = format_query_labels(
            [
                first.as_str(),
                second.as_str(),
                reserved_label.as_str(),
                emoji.as_str(),
            ],
            48,
        );
        assert_eq!(
            labels[..3],
            [
                format!("[2] {numbered_stem}..."),
                format!("[3] {numbered_stem}..."),
                reserved_label,
            ]
        );
        assert!(labels[3].ends_with("..."));
        assert!(labels.iter().all(|label| measure_text_width(label) <= 48));
    }

    #[test]
    fn timing_rows_align_wide_labels_and_styled_cells() {
        let name = format!("{}.sql", "界".repeat(24));
        let labels = format_query_labels([name.as_str()], 48);
        let first_engine = "DataFusion (Sequential)";
        let first_width = timing_cell_width(first_engine, 12);
        let header_style = console::Style::new().bold().force_styling(true);
        let warning_style = console::Style::new().red().force_styling(true);
        let header = format_timing_row(
            &header_style.apply_to("Query").to_string(),
            50,
            [
                (header_style.apply_to(first_engine).to_string(), first_width),
                (header_style.apply_to("second").to_string(), 12),
                (header_style.apply_to("Ratio").to_string(), 10),
            ],
        );
        let timeout = warning_style.apply_to("TIMEOUT").to_string();
        let ratio = warning_style.apply_to("2.00x").to_string();
        let timeout_row = format_timing_row(
            &labels[0],
            50,
            [(timeout.as_str(), first_width), ("2.00 ms", 12), ("-", 10)],
        );
        let timed_row = format_timing_row(
            &labels[0],
            50,
            [
                ("1.00 ms", first_width),
                ("2.00 ms", 12),
                (ratio.as_str(), 10),
            ],
        );
        assert!(timeout_row.contains(timeout.as_str()));
        assert!(timed_row.contains(ratio.as_str()));

        for (row, cells) in [
            (header, [first_engine, "second", "Ratio"]),
            (timeout_row, ["TIMEOUT", "2.00 ms", "-"]),
            (timed_row, ["1.00 ms", "2.00 ms", "2.00x"]),
        ] {
            let visible = console::strip_ansi_codes(&row);
            let ends = cells.map(|cell| {
                let start = visible.find(cell).unwrap();
                measure_text_width(&visible[..start + cell.len()])
            });
            assert_eq!(ends, [74, 87, 98]);
        }

        assert_eq!(
            format_timing_row("query.sql", 50, [("1.00 ms", 12), ("N/A", 12), ("-", 10)]),
            format!(
                "{:<50} {:>12} {:>12} {:>10}",
                "query.sql", "1.00 ms", "N/A", "-"
            )
        );
    }

    #[test]
    fn comparison_cells_distinguish_skipped_results_from_timeouts() {
        let result = QueryResult::new(Duration::from_millis(1));
        let query = Some(&result);
        for (queries, expected) in [
            ([None, None], ["N/A", "N/A", "-"]),
            ([query, None], ["1.00 ms", "N/A", "-"]),
            ([None, query], ["N/A", "1.00 ms", "-"]),
            ([query, query], ["1.00 ms", "1.00 ms", "1.00x"]),
        ] {
            assert_eq!(comparison_cells(queries), expected);
        }
        let timeout = QueryResult::new(Duration::MAX);
        let [first, second, ratio] = comparison_cells([Some(&timeout), query]);
        assert!(first.contains("TIMEOUT"));
        assert_eq!((second.as_str(), ratio.as_str()), ("1.00 ms", "-"));
    }

    #[test]
    fn comparison_cells_flag_row_count_disagreements_only_for_successful_results() {
        let timeout = QueryResult::new(Duration::MAX).with_row_count(0);
        let time = Duration::from_millis(1);
        let nonempty = QueryResult::new(time).with_row_count(5);
        for queries in [
            [Some(&timeout), Some(&nonempty)],
            [Some(&nonempty), Some(&timeout)],
        ] {
            assert_eq!(comparison_cells(queries)[2], "-");
        }

        let empty = QueryResult::new(time).with_row_count(0);
        let [_, _, ratio] = comparison_cells([Some(&empty), Some(&nonempty)]);
        assert_eq!(console::strip_ansi_codes(&ratio), "INVALID");

        let error = empty.with_error("execution failed");
        let [first, second, ratio] = comparison_cells([Some(&error), Some(&nonempty)]);
        assert_eq!(console::strip_ansi_codes(&first), "ERROR");
        assert_eq!((second.as_str(), ratio.as_str()), ("1.00 ms", "-"));
    }

    #[test]
    fn save_json_atomically_replaces_results() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("results.json");
        let mut results = BenchmarkResults::new("test", "default".into());
        results.save_json(&path).unwrap();
        let original = fs::File::open(&path).unwrap();

        results.metadata.engine_version = Some("updated".into());
        results.save_json(&path).unwrap();

        let previous: BenchmarkResults = serde_json::from_reader(original).unwrap();
        let current: BenchmarkResults =
            serde_json::from_reader(fs::File::open(&path).unwrap()).unwrap();
        assert!(previous.metadata.engine_version.is_none());
        assert_eq!(current.metadata.engine_version.as_deref(), Some("updated"));
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn artifact_hash_identifies_exact_bytes_and_legacy_metadata_still_loads() {
        let file = tempfile::NamedTempFile::new().unwrap();
        fs::write(file.path(), b"abc").unwrap();
        assert_eq!(
            file_sha256(file.path()).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let original = BenchmarkResults::new("test", "default".to_owned());
        let mut wire = serde_json::to_value(original).unwrap();
        assert!(wire["metadata"].get("invocation").is_none());
        assert!(wire["metadata"].get("define_support").is_none());
        assert!(wire["metadata"].get("tool_cargo_features").is_none());
        wire["benchmark_name"] = "test_default_static".into();
        wire["metadata"]["define_support"] = "static".into();
        wire["metadata"]["tool_cargo_features"] = serde_json::json!(["default"]);
        let restored: BenchmarkResults = serde_json::from_value(wire).unwrap();
        assert_eq!(restored.benchmark_name, "test_default_static");
        assert_eq!(restored.metadata.profile_selector, "default");
        assert!(restored.metadata.invocation.is_none());
    }

    #[test]
    fn result_wire_preserves_absent_samples_and_partial_timeout_sample_order() {
        use serde_json::json;
        for (wire, elapsed, samples, timeout) in [
            (
                json!({"query_name":"query", "elapsed":{"secs":1,"nanos":2}, "row_count":7}),
                Duration::new(1, 2),
                vec![],
                false,
            ),
            (
                json!({"query_name":"query", "elapsed":{"secs":18446744073709551615u64,"nanos":999999999},
                "row_count":7, "iteration_times":[{"secs":0,"nanos":31},{"secs":0,"nanos":17}]}),
                Duration::MAX,
                vec![Duration::from_nanos(31), Duration::from_nanos(17)],
                true,
            ),
        ] {
            let restored: QueryResult = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(restored.elapsed, elapsed);
            assert_eq!(restored.iteration_times, samples);
            assert_eq!(restored.is_timeout(), timeout);
            assert_eq!(serde_json::to_value(restored).unwrap(), wire);
        }
    }

    #[test]
    fn ratio_summary_computes_group_geomeans_and_excludes_mismatches_and_timeouts() {
        let mut base = BenchmarkResults::new("core", "default".into());
        let mut other = BenchmarkResults::new("core", "trino".into());

        let make = |name: &str, group: &str, suite: &str, ms: u64, rows: usize| {
            let mut r = QueryResult::new(Duration::from_millis(ms))
                .with_query_name(Some(name))
                .with_row_count(rows);
            r.group = Some(group.to_string());
            r.suite = Some(suite.to_string());
            r
        };

        // Group A: ratios 2.0x and 8.0x -> group geomean = 4.0x
        base.queries.push(make("C01", "g1", "core", 10, 100));
        other.queries.push(make("C01", "g1", "core", 20, 100));
        base.queries.push(make("C02", "g1", "core", 10, 200));
        other.queries.push(make("C02", "g1", "core", 80, 200));

        // Group B: ratio 0.5x -> worst single query
        base.queries.push(make("C03", "g2", "core", 20, 50));
        other.queries.push(make("C03", "g2", "core", 10, 50));

        // Invalid: row-count mismatch (must be flagged, NOT included in geomean)
        base.queries.push(make("C04", "g2", "core", 10, 50));
        other.queries.push(make("C04", "g2", "core", 1000, 51));

        // Invalid: timeout
        let mut timeout_q = make("C05", "g2", "core", 10, 10);
        timeout_q.elapsed = Duration::MAX;
        base.queries.push(make("C05", "g2", "core", 10, 10));
        other.queries.push(timeout_q);

        let sample = Duration::from_millis(10);
        base.queries.push(
            make("C06", "g2", "core", 10, 10).with_iteration_times(vec![sample; 3]),
        );
        other.queries.push(
            make("C06", "g2", "core", 10, 10).with_iteration_times(vec![sample; 2]),
        );

        // Diagnostic query (must partition strictly apart from Core)
        base.queries
            .push(make("D06", "anchor", "diagnostic", 10, 10));
        other
            .queries
            .push(make("D06", "anchor", "diagnostic", 500, 10));

        let map = HashMap::from([
            ("DataFusion".to_string(), base.clone()),
            ("Trino".to_string(), other.clone()),
        ]);
        let order = vec!["DataFusion".to_string(), "Trino".to_string()];
        let all_names = collect_query_names(&map, &order);
        let (core_names, diag_names) =
            partition_query_names_by_suite(&map, &order, &all_names);
        assert_eq!(core_names, vec!["C01", "C02", "C03", "C04", "C05", "C06"]);
        assert_eq!(diag_names, vec!["D06"]);

        let summary = compute_ratio_summary(&base, &other, &core_names);
        assert_eq!(summary.valid_count, 3);
        // (2.0 * 8.0 * 0.5)^(1/3) = 8^(1/3) = 2.0
        assert!((summary.geomean - 2.0).abs() < 1e-9, "{}", summary.geomean);
        assert!((summary.median - 2.0).abs() < 1e-9, "{}", summary.median);
        assert_eq!(summary.worst.as_ref().unwrap().0, "C03");
        assert!((summary.worst.as_ref().unwrap().1 - 0.5).abs() < 1e-9);
        assert_eq!(summary.best.as_ref().unwrap().0, "C02");
        assert!((summary.best.as_ref().unwrap().1 - 8.0).abs() < 1e-9);
        assert_eq!(summary.group_geomeans.len(), 2);
        assert_eq!(summary.group_geomeans[0].0, "g1");
        assert_eq!(summary.group_geomeans[0].1, 2);
        assert!((summary.group_geomeans[0].2 - 4.0).abs() < 1e-9);
        assert_eq!(summary.group_geomeans[1].0, "g2");
        assert_eq!(summary.group_geomeans[1].1, 1);
        assert!((summary.group_geomeans[1].2 - 0.5).abs() < 1e-9);
        assert_eq!(
            summary.invalid_queries,
            vec![
                ("C04".to_string(), "row_mismatch"),
                ("C05".to_string(), "timeout"),
                ("C06".to_string(), "sample_count_mismatch"),
            ]
        );
    }

    #[test]
    fn print_two_engine_comparison_handles_missing_engine_entry() {
        let mut base = BenchmarkResults::new("core", "default".into());
        base.queries.push(
            QueryResult::new(Duration::from_millis(10)).with_query_name(Some("q1")),
        );
        let results = HashMap::from([("DataFusion".to_string(), base)]);
        let order = vec!["DataFusion".to_string(), "Missing".to_string()];
        print_two_engine_comparison(&results, &order, &["q1".to_string()]);
    }
}
