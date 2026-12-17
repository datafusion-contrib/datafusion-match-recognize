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

//! Query types and resolution helpers for CLI subcommands.

use crate::cli::CliMemoryLimit;
use crate::cli::engines::{CoreEngine, EngineSpec};
use anyhow::{Context, Result};
use clap::ValueEnum;
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::tokenizer::{Location, Token, Tokenizer};
use match_recognize_test_utils::engines::common::parse_test_records_with_dependencies;
use match_recognize_test_utils::engines::test_cases::is_verification_query;
use match_recognize_test_utils::tpc_data::{TpcDataset, path_uses_tpcds, workspace_root};
use sqllogictest::{
    Condition, Connection, DefaultColumnType, Injected, QueryExpect, Record,
    StatementExpect,
};
use std::collections::{BTreeSet, HashMap, hash_map::Entry};
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;

/// Benchmark query definitions used by all matchtool subcommands.
#[derive(Clone, Debug)]
pub struct BenchmarkQuery {
    /// Stable identifier derived from the test_case filename or header (e.g. `C01`, `D06`, `Q01`).
    pub id: Option<String>,
    pub name: String,
    pub sql: String,
    pub source: QuerySource,
    pub conditions: Vec<Condition>,
    pub suite: BenchmarkSuite,
    pub group: Option<String>,
    pub tier: BenchmarkTier,
    pub diagnostic_target: Option<String>,
    pub diagnostic_control: Option<Box<DiagnosticControl>>,
    pub presort: Option<Box<BenchmarkPresort>>,
    pub is_sql_test: bool,
}

impl BenchmarkQuery {
    pub fn display_id(&self, fallback_index: usize) -> String {
        self.id
            .clone()
            .unwrap_or_else(|| fallback_index.to_string())
    }
}

/// Which benchmark suite a built-in query belongs to.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, ValueEnum)]
pub enum BenchmarkSuite {
    /// Honest cross-engine core suite (`C01`..`C50`).
    #[default]
    Core,
    /// Optimization diagnostic suite (`D01`..`D23`).
    Diagnostic,
}

impl BenchmarkSuite {
    pub fn name(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Diagnostic => "diagnostic",
        }
    }
}

/// Suite selector for `bench`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum BenchmarkSuiteSelection {
    /// Run or list only Core workloads.
    #[default]
    Core,
    /// Run or list only Diagnostic workloads.
    Diagnostic,
    /// Run or list all suites (reported separately).
    All,
}

impl BenchmarkSuiteSelection {
    pub fn name(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Diagnostic => "diagnostic",
            Self::All => "all",
        }
    }

    pub fn matches(self, suite: BenchmarkSuite) -> bool {
        match self {
            Self::Core => suite == BenchmarkSuite::Core,
            Self::Diagnostic => suite == BenchmarkSuite::Diagnostic,
            Self::All => true,
        }
    }
}

/// Cross-engine compatibility tier declared by a benchmark test_case.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, ValueEnum)]
pub enum BenchmarkTier {
    /// Tier 1: DataFusion, Trino, DuckDB, and Substrait.
    #[default]
    Portable,
    /// Tier 2: DataFusion, Trino, and Substrait.
    #[value(name = "trino-portable")]
    TrinoPortable,
    /// Tier 2: DataFusion, DuckDB, and Substrait.
    #[value(name = "duckdb-portable")]
    DuckDbPortable,
    /// Tier 3: DataFusion and Substrait only.
    #[value(name = "datafusion-only")]
    DataFusionOnly,
}

impl BenchmarkTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::TrinoPortable => "trino-portable",
            Self::DuckDbPortable => "duckdb-portable",
            Self::DataFusionOnly => "datafusion-only",
        }
    }
}

/// Cross-engine tier filter for `bench`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum BenchmarkTierFilter {
    /// Include all tiers.
    #[default]
    All,
    /// Include only Tier 1 (`portable`) queries.
    Portable,
    /// Include Tier 1 (`portable`) and Tier 2 (`trino-portable`) queries.
    #[value(name = "trino-portable")]
    TrinoPortable,
    /// Include Tier 1 (`portable`) and Tier 2 (`duckdb-portable`) queries.
    #[value(name = "duckdb-portable")]
    DuckDbPortable,
}

impl BenchmarkTierFilter {
    pub fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Portable => "portable",
            Self::TrinoPortable => "trino-portable",
            Self::DuckDbPortable => "duckdb-portable",
        }
    }

    pub fn matches(self, tier: BenchmarkTier) -> bool {
        match self {
            Self::All => true,
            Self::Portable => tier == BenchmarkTier::Portable,
            Self::TrinoPortable => {
                matches!(tier, BenchmarkTier::Portable | BenchmarkTier::TrinoPortable)
            }
            Self::DuckDbPortable => {
                matches!(
                    tier,
                    BenchmarkTier::Portable | BenchmarkTier::DuckDbPortable
                )
            }
        }
    }
}

/// Declared pre-sort order used by `bench --presorted`.
///
/// Header syntax:
/// - `# BENCHMARK_PRESORT: <partition_cols>; <order_cols>` (defaults table to `lineitem`)
/// - `# BENCHMARK_PRESORT: <table> | <partition_cols>; <order_cols>`
/// - `# BENCHMARK_PRESORT: ; <order_cols>` (unpartitioned global ordering)
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct BenchmarkPresort {
    pub table: String,
    order_by_sql: String,
}

impl BenchmarkPresort {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let (table, spec) = if let Some((table, rest)) = trimmed.split_once('|') {
            let table = table.trim();
            anyhow::ensure!(
                !table.is_empty(),
                "empty table name before '|' in BENCHMARK_PRESORT"
            );
            (table.to_string(), rest.trim())
        } else {
            ("lineitem".to_string(), trimmed)
        };
        let Some((partition_raw, order_raw)) = spec.split_once(';') else {
            anyhow::bail!(
                "BENCHMARK_PRESORT must separate partition and order keys with ';' (got '{trimmed}')"
            );
        };
        let mut order_by = order_raw
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .peekable();
        anyhow::ensure!(
            order_by.peek().is_some(),
            "BENCHMARK_PRESORT must declare at least one ORDER BY expression after ';'"
        );
        let order_by_sql = partition_raw
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(|col| format!("{col} ASC"))
            .chain(order_by.map(str::to_owned))
            .collect::<Vec<_>>()
            .join(", ");
        Ok(Self {
            table,
            order_by_sql,
        })
    }

    /// Full physical sort order expressions (`PARTITION BY` keys followed by `ORDER BY` specs).
    pub fn full_order_by_sql(&self) -> &str {
        &self.order_by_sql
    }
}

/// Paired control configuration declared by a diagnostic benchmark test_case.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DiagnosticControl {
    /// A DataFusion engine profile (e.g. `without-pattern-optimizer`, `accumulator-backend`).
    EngineProfile(EngineSpec),
    /// A bounded DataFusion memory pool control (e.g. `memory-limit:64MiB`).
    MemoryLimit(CliMemoryLimit),
}

impl DiagnosticControl {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        anyhow::ensure!(!trimmed.is_empty(), "empty DIAGNOSTIC_CONTROL");
        if let Some(limit_raw) = trimmed.strip_prefix("memory-limit:") {
            let limit = CliMemoryLimit::from_str(limit_raw.trim()).map_err(|error| {
                anyhow::anyhow!("invalid memory-limit control '{trimmed}': {error}")
            })?;
            return Ok(Self::MemoryLimit(limit));
        }
        let spec = EngineSpec::parse(trimmed)
            .with_context(|| format!("invalid DIAGNOSTIC_CONTROL '{trimmed}'"))?;
        anyhow::ensure!(
            spec.core == CoreEngine::DataFusion,
            "DIAGNOSTIC_CONTROL '{trimmed}' must resolve to a DataFusion profile or memory-limit:<SIZE>"
        );
        Ok(Self::EngineProfile(spec))
    }

    pub fn canonical_selector(&self) -> String {
        match self {
            Self::EngineProfile(spec) => spec.to_profile_selector(),
            Self::MemoryLimit(limit) => format!("memory-limit:{limit}"),
        }
    }

    pub fn display_name(&self) -> String {
        match self {
            Self::EngineProfile(spec) => spec.display_name(),
            Self::MemoryLimit(limit) => format!("DataFusion (memory-limit {limit})"),
        }
    }
}

/// A setup statement selected from an SQLLogicTest test_case.
#[derive(Clone, Debug)]
pub struct SetupStatement {
    pub file_name: String,
    pub sql: String,
    pub conditions: Vec<Condition>,
}

/// One executable command selected by a query-oriented CLI subcommand.
#[derive(Clone, Debug)]
pub enum QueryCommand {
    Statement(SetupStatement),
    Query(BenchmarkQuery),
}

#[derive(Debug, Default)]
pub struct ResolvedQueries {
    pub commands: Vec<QueryCommand>,
    input_paths: BTreeSet<PathBuf>,
}

impl ResolvedQueries {
    fn extend(&mut self, group: &Self) {
        self.commands.extend(group.commands.iter().cloned());
        self.input_paths.extend(group.input_paths.iter().cloned());
    }

    pub fn validate_output_path(&self, output: &Path) -> Result<()> {
        super::output::validate_output_path(output, &self.input_paths)
    }
}

impl QueryCommand {
    pub fn is_query(&self) -> bool {
        matches!(self, Self::Query(_))
    }

    pub fn as_query(&self) -> Option<&BenchmarkQuery> {
        match self {
            Self::Query(query) => Some(query),
            Self::Statement(_) => None,
        }
    }

    #[cfg(test)]
    pub(super) fn sql(&self) -> &str {
        match self {
            Self::Statement(statement) => &statement.sql,
            Self::Query(query) => &query.sql,
        }
    }
}

/// Trim and lowercase a label, replacing non-alphanumeric characters with `_`.
pub fn sanitize_display_label(label: &str) -> String {
    label
        .trim()
        .to_lowercase()
        .replace(|c: char| !c.is_alphanumeric(), "_")
}

/// Strip the final LIMIT clause from a SQL query if it exists.
pub fn strip_trailing_limit(sql: &str) -> String {
    let Ok(tokens) = Tokenizer::new(&GenericDialect, sql).tokenize_with_location() else {
        return sql.to_owned();
    };
    let mut significant = tokens
        .iter()
        .rev()
        .filter(|token| !matches!(token.token, Token::Whitespace(_)));
    let mut last = significant.next();
    if last.is_some_and(|token| token.token == Token::SemiColon) {
        last = significant.next();
    }
    if !matches!(last.map(|token| &token.token), Some(Token::Number(value, false))
        if !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return sql.to_owned();
    }
    let Some(limit) = significant.next().filter(|token| {
        matches!(&token.token, Token::Word(word) if word.keyword == Keyword::LIMIT)
    }) else {
        return sql.to_owned();
    };

    // Tokenizer locations count Unicode characters, whereas string slicing uses bytes.
    let mut location = Location::new(1, 1);
    let offset = sql.char_indices().find_map(|(offset, character)| {
        if location == limit.span.start {
            return Some(offset);
        }
        if character == '\n' {
            location.line += 1;
            location.column = 1;
        } else {
            location.column += 1;
        }
        None
    });
    offset.map_or_else(
        || sql.to_owned(),
        |offset| sql[..offset].trim_end().to_owned(),
    )
}

fn is_slt_query_file(path: &Path) -> bool {
    path.extension().map(|e| e == "slt").unwrap_or(false) || is_slt_part_file(path)
}

fn is_slt_part_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.ends_with(".slt.part"))
        .unwrap_or(false)
}

fn looks_like_missing_query_path(raw: &str) -> bool {
    if raw.starts_with("--") || raw.starts_with("/*") {
        return false;
    }
    let path = Path::new(raw);
    let has_explicit_path_prefix =
        path.is_absolute() || raw.starts_with("./") || raw.starts_with("../");
    let has_query_suffix = !raw.chars().any(char::is_whitespace)
        && (raw.ends_with(".sql") || raw.ends_with(".slt") || raw.ends_with(".slt.part"));
    has_explicit_path_prefix || has_query_suffix
}

#[derive(Clone, Debug)]
pub enum QuerySource {
    BenchmarkFile(PathBuf),
    File(PathBuf),
    Stdin,
    Inline { label: String },
}

/// Options for query resolution.
#[derive(Clone, Copy, Debug)]
pub struct QueryResolutionOptions {
    pub dataset: TpcDataset,
    pub strip_trailing_limit: bool,
    /// Built-in suite filter applied when no explicit `-q` selector is given.
    pub suite: BenchmarkSuiteSelection,
    /// Cross-engine compatibility tier filter applied to built-in selections.
    pub tier: BenchmarkTierFilter,
}

impl Default for QueryResolutionOptions {
    fn default() -> Self {
        Self {
            dataset: TpcDataset::Tpch,
            strip_trailing_limit: true,
            suite: BenchmarkSuiteSelection::All,
            tier: BenchmarkTierFilter::All,
        }
    }
}

/// Format the shared header used by query-driven subcommands.
pub fn format_query_output_header(
    query: &BenchmarkQuery,
    engine_name: &str,
    section_label: &str,
    styled: bool,
) -> String {
    let source = match &query.source {
        QuerySource::BenchmarkFile(path) => {
            format!("built-in query ({})", path.display())
        }
        QuerySource::File(path) => format!("file: {}", path.display()),
        QuerySource::Stdin => "stdin".to_string(),
        QuerySource::Inline { label } => format!("inline: {label}"),
    };
    let sql = query.sql.trim();

    if styled {
        let header_style = console::Style::new().white().bold();
        let engine_style = console::Style::new().magenta().bold();
        let section_style = console::Style::new().cyan().bold();
        let comment_style = console::Style::new().dim();

        format!(
            "\n{}\n=== {} [{}] ({}) ===\n{}\n\n{} Source: {}\n{} SQL:\n{}\n\n{} {} Output:\n",
            comment_style.apply_to("=".repeat(80)),
            header_style.apply_to(&query.name),
            engine_style.apply_to(engine_name),
            section_style.apply_to(section_label),
            comment_style.apply_to("=".repeat(80)),
            comment_style.apply_to("--"),
            source,
            comment_style.apply_to("--"),
            sql,
            comment_style.apply_to("--"),
            section_style.apply_to(section_label)
        )
    } else {
        format!(
            "\n{:=<80}\n=== {} [{}] ({}) ===\n{:=<80}\n\n-- Source: {}\n-- SQL:\n{}\n\n-- {} Output:\n",
            "", query.name, engine_name, section_label, "", source, sql, section_label
        )
    }
}

fn get_benchmark_command_groups_with_options(
    options: QueryResolutionOptions,
) -> Result<Vec<ResolvedQueries>> {
    load_builtin_benchmark_command_groups(&benchmark_root_dir(), options)
}

fn load_builtin_benchmark_command_groups(
    root: &Path,
    options: QueryResolutionOptions,
) -> Result<Vec<ResolvedQueries>> {
    let groups = match options.dataset {
        TpcDataset::Tpch => {
            let core_dir = root.join("core");
            if core_dir.is_dir() {
                let mut loaded = load_benchmark_command_groups_with_suite(
                    &core_dir,
                    options,
                    BenchmarkSuite::Core,
                    Some(BenchmarkSuite::Core),
                )?;
                let diag_dir = root.join("diagnostics");
                if diag_dir.is_dir() {
                    loaded.extend(load_benchmark_command_groups_with_suite(
                        &diag_dir,
                        options,
                        BenchmarkSuite::Diagnostic,
                        Some(BenchmarkSuite::Diagnostic),
                    )?);
                }
                loaded
            } else {
                Vec::new()
            }
        }
        TpcDataset::Tpcds => {
            let benchmarks_dir = root.join("tpcds").join("queries");
            if benchmarks_dir.is_dir() {
                load_benchmark_command_groups(&benchmarks_dir, options)?
            } else {
                Vec::new()
            }
        }
    };

    // Enforce unique stable built-in IDs across the resolved dataset corpus.
    let mut seen_ids = BTreeSet::new();
    for query in groups
        .iter()
        .flat_map(|group| group.commands.iter())
        .filter_map(QueryCommand::as_query)
    {
        if let Some(id) = query.id.as_deref() {
            let identity =
                parse_single_named_id(id).ok_or_else(|| id.to_ascii_uppercase());
            anyhow::ensure!(
                seen_ids.insert(identity),
                "Duplicate built-in benchmark ID '{id}'"
            );
        }
    }

    Ok(groups)
}

/// List every built-in query, including diagnostics.
pub fn builtin_queries(dataset: TpcDataset) -> Result<Vec<BenchmarkQuery>> {
    Ok(
        get_benchmark_command_groups_with_options(QueryResolutionOptions {
            dataset,
            ..QueryResolutionOptions::default()
        })?
        .into_iter()
        .flat_map(|group| group.commands)
        .filter_map(|command| match command {
            QueryCommand::Query(query) => Some(query),
            QueryCommand::Statement(_) => None,
        })
        .collect(),
    )
}

#[derive(Clone, Debug, Default)]
struct BenchmarkHeaderMetadata {
    id: Option<String>,
    suite: BenchmarkSuite,
    group: Option<String>,
    tier: BenchmarkTier,
    diagnostic_target: Option<String>,
    diagnostic_control: Option<DiagnosticControl>,
    presort: Option<BenchmarkPresort>,
}

fn parse_benchmark_header(
    path: &Path,
    default_suite: BenchmarkSuite,
    enforced_suite: Option<BenchmarkSuite>,
) -> Result<BenchmarkHeaderMetadata> {
    let content = fs::read_to_string(path)?;
    let mut suite: Option<BenchmarkSuite> = None;
    let mut id: Option<String> = None;
    let mut group: Option<String> = None;
    let mut tier: Option<BenchmarkTier> = None;
    let mut diagnostic_target: Option<String> = None;
    let mut diagnostic_control: Option<DiagnosticControl> = None;
    let mut presort: Option<BenchmarkPresort> = None;

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        let Some(comment) = trimmed.strip_prefix('#').map(str::trim) else {
            continue;
        };
        if let Some(value) = comment.strip_prefix("BENCHMARK_SUITE:") {
            anyhow::ensure!(
                suite.is_none(),
                "Duplicate BENCHMARK_SUITE in {}",
                path.display()
            );
            let value = value.trim();
            suite = Some(ValueEnum::from_str(value, false).map_err(|_| {
                anyhow::anyhow!("Invalid BENCHMARK_SUITE '{value}' in {}", path.display())
            })?);
        } else if let Some(value) = comment.strip_prefix("BENCHMARK_ID:") {
            anyhow::ensure!(id.is_none(), "Duplicate BENCHMARK_ID in {}", path.display());
            let value = value.trim();
            anyhow::ensure!(
                !value.is_empty(),
                "Empty BENCHMARK_ID in {}",
                path.display()
            );
            id = Some(value.to_ascii_uppercase());
        } else if let Some(value) = comment.strip_prefix("BENCHMARK_GROUP:") {
            anyhow::ensure!(
                group.is_none(),
                "Duplicate BENCHMARK_GROUP in {}",
                path.display()
            );
            let value = value.trim();
            anyhow::ensure!(
                !value.is_empty(),
                "Empty BENCHMARK_GROUP in {}",
                path.display()
            );
            group = Some(value.to_string());
        } else if let Some(value) = comment.strip_prefix("BENCHMARK_TIER:") {
            anyhow::ensure!(
                tier.is_none(),
                "Duplicate BENCHMARK_TIER in {}",
                path.display()
            );
            let value = value.trim();
            tier = Some(ValueEnum::from_str(value, false).map_err(|_| {
                anyhow::anyhow!("Invalid BENCHMARK_TIER '{value}' in {}", path.display())
            })?);
        } else if let Some(value) = comment.strip_prefix("DIAGNOSTIC_TARGET:") {
            anyhow::ensure!(
                diagnostic_target.is_none(),
                "Duplicate DIAGNOSTIC_TARGET in {}",
                path.display()
            );
            let value = value.trim();
            anyhow::ensure!(
                !value.is_empty(),
                "Empty DIAGNOSTIC_TARGET in {}",
                path.display()
            );
            diagnostic_target = Some(value.to_string());
        } else if let Some(value) = comment.strip_prefix("DIAGNOSTIC_CONTROL:") {
            anyhow::ensure!(
                diagnostic_control.is_none(),
                "Duplicate DIAGNOSTIC_CONTROL in {}",
                path.display()
            );
            let control = DiagnosticControl::parse(value).with_context(|| {
                format!("Invalid DIAGNOSTIC_CONTROL in {}", path.display())
            })?;
            diagnostic_control = Some(control);
        } else if let Some(value) = comment.strip_prefix("BENCHMARK_PRESORT:") {
            anyhow::ensure!(
                presort.is_none(),
                "Duplicate BENCHMARK_PRESORT in {}",
                path.display()
            );
            let parsed = BenchmarkPresort::parse(value).with_context(|| {
                format!("Invalid BENCHMARK_PRESORT in {}", path.display())
            })?;
            presort = Some(parsed);
        }
    }

    let resolved_suite = suite.unwrap_or(default_suite);
    if let Some(expected) = enforced_suite {
        anyhow::ensure!(
            resolved_suite == expected,
            "TestHarness {} belongs in suite '{}' but declared '{}'",
            path.display(),
            expected.name(),
            resolved_suite.name()
        );
    }
    if resolved_suite != BenchmarkSuite::Diagnostic {
        anyhow::ensure!(
            diagnostic_target.is_none(),
            "DIAGNOSTIC_TARGET is only valid on diagnostic benchmarks ({})",
            path.display()
        );
        anyhow::ensure!(
            diagnostic_control.is_none(),
            "DIAGNOSTIC_CONTROL is only valid on diagnostic benchmarks ({})",
            path.display()
        );
    }

    Ok(BenchmarkHeaderMetadata {
        id: id.or_else(|| derive_query_id_from_filename(path)),
        suite: resolved_suite,
        group,
        tier: tier.unwrap_or_default(),
        diagnostic_target,
        diagnostic_control,
        presort,
    })
}

fn load_benchmark_command_groups(
    benchmarks_dir: &Path,
    options: QueryResolutionOptions,
) -> Result<Vec<ResolvedQueries>> {
    load_benchmark_command_groups_with_suite(
        benchmarks_dir,
        options,
        BenchmarkSuite::Core,
        None,
    )
}

fn load_benchmark_command_groups_with_suite(
    benchmarks_dir: &Path,
    options: QueryResolutionOptions,
    default_suite: BenchmarkSuite,
    enforced_suite: Option<BenchmarkSuite>,
) -> Result<Vec<ResolvedQueries>> {
    let mut slt_part_files: Vec<_> = fs::read_dir(benchmarks_dir)
        .with_context(|| {
            format!(
                "Failed to read {} benchmark queries directory: {}",
                options.dataset.label(),
                benchmarks_dir.display()
            )
        })?
        .filter_map(|entry| entry.ok())
        .filter(|entry| is_slt_part_file(&entry.path()))
        .collect();

    slt_part_files.sort_by_key(|e| e.file_name());

    let mut groups = Vec::new();
    let workspace_root = workspace_root();
    for entry in slt_part_files {
        let path = entry.path();
        let mut group = load_slt_group(&path, &workspace_root, options)?;
        if !group
            .commands
            .iter()
            .filter_map(QueryCommand::as_query)
            .any(|query| !is_verification_query(&query.sql))
        {
            continue;
        }
        let header = parse_benchmark_header(&path, default_suite, enforced_suite)?;
        let mut selected = false;
        // A numbered test_case contributes its first benchmark workload, while
        // every setup/teardown statement retains its place in that group.
        group.commands.retain_mut(|command| match command {
            QueryCommand::Statement(_) => true,
            QueryCommand::Query(query) => {
                if selected || is_verification_query(&query.sql) {
                    return false;
                }
                query.id = header.id.clone();
                query.name = derive_query_name_from_slt(&path);
                query.source = QuerySource::BenchmarkFile(path.clone());
                query.suite = header.suite;
                query.group = header.group.clone();
                query.tier = header.tier;
                query.diagnostic_target = header.diagnostic_target.clone();
                query.diagnostic_control =
                    header.diagnostic_control.clone().map(Box::new);
                query.presort = header.presort.clone().map(Box::new);
                query.is_sql_test = false;
                selected = true;
                true
            }
        });
        groups.push(group);
    }

    Ok(groups)
}

fn benchmark_root_dir() -> PathBuf {
    workspace_root().join("match-recognize-testing-e2e/test_files/benchmarks")
}

fn is_metadata_comment(comment: &str) -> bool {
    comment.starts_with("CASE_ID:")
        || comment.starts_with("QUERY_FROM_")
        || comment.starts_with("QUERY_LOCAL:")
        || comment.starts_with("DIMENSIONS:")
        || comment.starts_with("BENCHMARK_ROLE:")
        || comment.starts_with("BENCHMARK_SUITE:")
        || comment.starts_with("BENCHMARK_ID:")
        || comment.starts_with("BENCHMARK_GROUP:")
        || comment.starts_with("BENCHMARK_TIER:")
        || comment.starts_with("BENCHMARK_PRESORT:")
        || comment.starts_with("DIAGNOSTIC_TARGET:")
        || comment.starts_with("DIAGNOSTIC_CONTROL:")
}

fn derive_query_name_from_slt(path: &Path) -> String {
    if let Ok(content) = fs::read_to_string(path) {
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(comment) = trimmed.strip_prefix('#') {
                let name = comment.trim();
                if is_metadata_comment(name) {
                    continue;
                }
                if !name.is_empty() {
                    return name.to_string();
                }
            }
            break;
        }
    }

    derive_query_name_from_filename(path)
}

fn parse_filename_prefix(path: &Path) -> Option<(char, usize, String)> {
    let mut stem = path.file_stem()?.to_str()?.to_string();
    if stem.ends_with(".slt") {
        stem.truncate(stem.len() - ".slt".len());
    }
    let mut chars = stem.chars().peekable();
    let prefix = chars.next()?;
    if !matches!(prefix.to_ascii_uppercase(), 'C' | 'D' | 'Q') {
        return None;
    }
    let mut digits = String::new();
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            digits.push(c);
            chars.next();
        } else {
            break;
        }
    }
    if digits.is_empty() {
        return None;
    }
    let num: usize = digits.parse().ok()?;
    if let Some(&next) = chars.peek()
        && next != '_'
    {
        return None;
    }
    if chars.peek() == Some(&'_') {
        chars.next();
    }
    let rest: String = chars.collect();
    Some((prefix.to_ascii_uppercase(), num, rest))
}

fn derive_query_id_from_filename(path: &Path) -> Option<String> {
    let (prefix, num, _) = parse_filename_prefix(path)?;
    Some(format!("{prefix}{num:02}"))
}

fn derive_query_name_from_filename(path: &Path) -> String {
    if let Some((prefix, num, rest)) = parse_filename_prefix(path) {
        let formatted_name = rest.replace('_', " ");
        let capitalized = if let Some(first) = formatted_name.chars().next() {
            format!(
                "{}{}",
                first.to_uppercase(),
                &formatted_name[first.len_utf8()..]
            )
        } else {
            formatted_name
        };
        if prefix == 'Q' {
            format!("Q{num}: {capitalized}")
        } else {
            format!("{prefix}{num:02}: {capitalized}")
        }
    } else {
        let mut stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        if stem.ends_with(".slt") {
            stem.truncate(stem.len() - ".slt".len());
        }
        stem.replace('_', " ")
    }
}

fn parse_query_part(
    part: &str,
) -> Result<impl Iterator<Item = usize>, std::num::ParseIntError> {
    let (start, end) = if let Some((start, end)) = part.split_once('-') {
        (start.trim().parse::<usize>()?, end.trim().parse::<usize>()?)
    } else {
        let number = part.parse::<usize>()?;
        (number, number)
    };
    let descending = start > end;
    let mut range = start.min(end)..=start.max(end);
    Ok(std::iter::from_fn(move || {
        if descending {
            range.next_back()
        } else {
            range.next()
        }
    }))
}

fn parse_single_named_id(token: &str) -> Option<(char, usize)> {
    let mut chars = token.chars();
    let prefix = chars.next()?;
    if !matches!(prefix.to_ascii_uppercase(), 'C' | 'D' | 'Q') {
        return None;
    }
    let rest = chars.as_str();
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num = rest.parse::<usize>().ok()?;
    Some((prefix.to_ascii_uppercase(), num))
}

fn parse_named_id_part(part: &str) -> Option<Vec<(char, usize)>> {
    let trimmed = part.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((start_raw, end_raw)) = trimmed.split_once('-') {
        let (prefix, start) = parse_single_named_id(start_raw.trim())?;
        let end =
            if let Some((end_prefix, end_num)) = parse_single_named_id(end_raw.trim()) {
                if end_prefix != prefix {
                    return None;
                }
                end_num
            } else {
                let digits = end_raw.trim();
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                digits.parse::<usize>().ok()?
            };
        let span = start.abs_diff(end);
        // Guard against pathological ranges like C1-9999999999999999.
        if span > 10_000 {
            return Some(vec![(prefix, start), (prefix, end)]);
        }
        let ids = if start <= end {
            (start..=end).map(|n| (prefix, n)).collect()
        } else {
            (end..=start).rev().map(|n| (prefix, n)).collect()
        };
        Some(ids)
    } else {
        parse_single_named_id(trimmed).map(|id| vec![id])
    }
}

fn parse_named_id_selector(raw: &str) -> Option<Vec<(char, usize)>> {
    let mut ids = Vec::new();
    for part in raw.split(',') {
        ids.extend(parse_named_id_part(part)?);
    }
    (!ids.is_empty()).then_some(ids)
}

pub fn resolve_queries_with_options(
    query_values: &Option<Vec<String>>,
    options: QueryResolutionOptions,
) -> Result<ResolvedQueries> {
    let builtin_groups = get_benchmark_command_groups_with_options(options)?;
    let mut resolved =
        resolve_queries_with_benchmark_groups(query_values, options, &builtin_groups)?;
    make_query_names_unique(&mut resolved.commands);
    Ok(resolved)
}

fn make_query_names_unique(commands: &mut [QueryCommand]) {
    // Reserve all original names before assigning labels to duplicated queries.
    let mut names = HashMap::new();
    for query in commands.iter().filter_map(QueryCommand::as_query) {
        names
            .entry(query.name.clone())
            .and_modify(|duplicate| *duplicate = true)
            .or_insert(false);
    }

    let mut occurrence = 1_usize;
    for command in commands {
        let QueryCommand::Query(query) = command else {
            continue;
        };
        if !names[&query.name] {
            continue;
        }
        let source_label = match &query.source {
            QuerySource::File(path) if !query.is_sql_test => path.display().to_string(),
            QuerySource::File(path) | QuerySource::BenchmarkFile(path) => {
                format!("{} ({})", query.name, path.display())
            }
            QuerySource::Stdin | QuerySource::Inline { .. } => query.name.clone(),
        };
        // Put the occurrence first so it remains visible in narrow tables.
        loop {
            let label = format!("[{occurrence}] {source_label}");
            occurrence += 1;
            if let Entry::Vacant(entry) = names.entry(label) {
                query.name = entry.key().clone();
                entry.insert(false);
                break;
            }
        }
    }
}

fn group_matches_tier(group: &ResolvedQueries, tier: BenchmarkTierFilter) -> bool {
    group
        .commands
        .iter()
        .filter_map(QueryCommand::as_query)
        .all(|query| tier.matches(query.tier))
}

fn resolve_queries_with_benchmark_groups(
    query_values: &Option<Vec<String>>,
    options: QueryResolutionOptions,
    builtin_groups: &[ResolvedQueries],
) -> Result<ResolvedQueries> {
    let mut resolved = ResolvedQueries::default();
    let Some(query_values) = query_values else {
        for group in builtin_groups.iter().filter(|group| {
            group
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .all(|query| {
                    options.suite.matches(query.suite) && options.tier.matches(query.tier)
                })
        }) {
            resolved.extend(group);
        }
        return Ok(resolved);
    };

    let mut id_lookup = HashMap::new();
    for (idx, group) in builtin_groups.iter().enumerate() {
        if let Some(id) = group
            .commands
            .iter()
            .find_map(QueryCommand::as_query)
            .and_then(|query| query.id.as_deref())
            .and_then(parse_single_named_id)
        {
            id_lookup.insert(id, idx);
        }
    }

    let mut stdin_cache: Option<String> = None;
    let mut inline_counter = 1;

    for raw in query_values {
        if raw == "-" {
            let sql = if let Some(cached) = &stdin_cache {
                cached.clone()
            } else {
                let mut buf = String::new();
                io::stdin()
                    .read_to_string(&mut buf)
                    .context("Failed to read query from stdin")?;
                stdin_cache = Some(buf.clone());
                buf
            };

            resolved.commands.push(QueryCommand::Query(BenchmarkQuery {
                id: None,
                name: "STDIN query".to_string(),
                sql: if options.strip_trailing_limit {
                    strip_trailing_limit(&sql)
                } else {
                    sql
                },
                source: QuerySource::Stdin,
                conditions: Vec::new(),
                suite: BenchmarkSuite::Core,
                group: None,
                tier: BenchmarkTier::Portable,
                diagnostic_target: None,
                diagnostic_control: None,
                presort: None,
                is_sql_test: false,
            }));
            continue;
        }

        // Parse every part before choosing numeric mode. The ranges stay lazy
        // so iteration can stop at the first index outside the corpus.
        if let Ok(parts) = raw
            .split(',')
            .map(|part| parse_query_part(part.trim()))
            .collect::<Result<Vec<_>, _>>()
        {
            for q_num in parts.into_iter().flatten() {
                if q_num == 0 || q_num > builtin_groups.len() {
                    anyhow::bail!(
                        "Query number {} is out of range (1-{})",
                        q_num,
                        builtin_groups.len()
                    );
                }
                let group = &builtin_groups[q_num - 1];
                if group_matches_tier(group, options.tier) {
                    resolved.extend(group);
                }
            }
            continue;
        }

        let path = PathBuf::from(raw);
        if path.exists() {
            let workspace_root = workspace_root();
            if is_slt_query_file(&path) {
                let group = load_slt_group(&path, &workspace_root, options)?;
                if !group.commands.iter().any(QueryCommand::is_query) {
                    anyhow::bail!(
                        "No query blocks found in {}; if this is an include-only wrapper, ensure its include targets contain query blocks",
                        path.display()
                    );
                }
                resolved.commands.extend(group.commands);
                resolved.input_paths.extend(group.input_paths);
            } else {
                validate_query_path_dataset(&path, &workspace_root, options.dataset)?;
                let sql = fs::read_to_string(&path).with_context(|| {
                    format!("Failed to read query file: {}", path.display())
                })?;
                let label = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("custom query");
                resolved.input_paths.insert(path.clone());
                resolved.commands.push(QueryCommand::Query(BenchmarkQuery {
                    id: None,
                    name: label.to_string(),
                    sql: if options.strip_trailing_limit {
                        strip_trailing_limit(&sql)
                    } else {
                        sql
                    },
                    source: QuerySource::File(path),
                    conditions: Vec::new(),
                    suite: BenchmarkSuite::Core,
                    group: None,
                    tier: BenchmarkTier::Portable,
                    diagnostic_target: None,
                    diagnostic_control: None,
                    presort: None,
                    is_sql_test: false,
                }));
            }
            continue;
        }

        if let Some(named_ids) = parse_named_id_selector(raw) {
            for (prefix, num) in named_ids {
                let Some(&idx) = id_lookup.get(&(prefix, num)) else {
                    anyhow::bail!(
                        "Unknown built-in query ID '{prefix}{num:02}'; run 'matchtool bench --list' to list available IDs"
                    );
                };
                let group = &builtin_groups[idx];
                if group_matches_tier(group, options.tier) {
                    resolved.extend(group);
                }
            }
            continue;
        }

        if looks_like_missing_query_path(raw) {
            anyhow::bail!("Query file not found: {raw}");
        }

        let trimmed = raw.trim();
        let snippet: String = trimmed.chars().take(40).collect();
        let inline_label = if snippet.is_empty() {
            format!("Inline query {inline_counter}")
        } else if trimmed.len() > snippet.len() {
            format!("Inline query {inline_counter}: {snippet}...")
        } else {
            format!("Inline query {inline_counter}: {snippet}")
        };
        inline_counter += 1;

        resolved.commands.push(QueryCommand::Query(BenchmarkQuery {
            id: None,
            name: inline_label.clone(),
            sql: if options.strip_trailing_limit {
                strip_trailing_limit(raw)
            } else {
                raw.to_string()
            },
            source: QuerySource::Inline {
                label: inline_label,
            },
            conditions: Vec::new(),
            suite: BenchmarkSuite::Core,
            group: None,
            tier: BenchmarkTier::Portable,
            diagnostic_target: None,
            diagnostic_control: None,
            presort: None,
            is_sql_test: false,
        }));
    }

    Ok(resolved)
}

fn validate_query_path_dataset(
    path: &Path,
    workspace_root: &Path,
    dataset: TpcDataset,
) -> Result<()> {
    // Inspect only the checkout-relative components for repository files.
    let canonical_path = path.canonicalize().ok();
    let classification_path = canonical_path.as_deref().unwrap_or(path);
    let absolute_path = std::path::absolute(classification_path)?;
    let absolute_root = std::path::absolute(workspace_root)?;
    let dataset_path = absolute_path
        .strip_prefix(&absolute_root)
        .ok()
        .or_else(|| {
            let canonical_root = workspace_root.canonicalize().ok()?;
            absolute_path.strip_prefix(canonical_root).ok()
        })
        .unwrap_or(classification_path);
    if path_uses_tpcds(dataset_path) && !matches!(dataset, TpcDataset::Tpcds) {
        anyhow::bail!(
            "Query path '{}' is under a TPC-DS path; rerun with --dataset tpcds",
            path.display()
        );
    }
    if path_uses_tpch_benchmark_corpus(dataset_path)
        && !matches!(dataset, TpcDataset::Tpch)
    {
        anyhow::bail!(
            "Query path '{}' is under the TPC-H benchmark query corpus; rerun with --dataset tpch",
            path.display()
        );
    }
    Ok(())
}

fn path_uses_tpch_benchmark_corpus(path: &Path) -> bool {
    let components: Vec<_> = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(value) => value.to_str(),
            _ => None,
        })
        .collect();

    if let Some(index) = components
        .windows(2)
        .position(|window| window == ["compatibility", "benchmarks"])
    {
        return components.get(index + 2) != Some(&"tpcds");
    }

    components
        .iter()
        .position(|component| *component == "benchmarks")
        .is_some_and(|index| components.get(index + 1) != Some(&"tpcds"))
}

fn ensure_supported_connection_and_retry(
    path: &Path,
    loc: &sqllogictest::Location,
    connection: &Connection,
    retry: Option<&sqllogictest::RetryConfig>,
) -> Result<()> {
    if !matches!(connection, Connection::Default) {
        anyhow::bail!(
            "Named connections are unsupported in selected test_case '{}' at {loc}",
            path.display()
        );
    }
    if retry.is_some() {
        anyhow::bail!(
            "Retry directives are unsupported in selected test_case '{}' at {loc}",
            path.display()
        );
    }
    Ok(())
}

fn take_command_description(comments: &mut Vec<String>) -> Option<String> {
    let test_description = comments
        .iter()
        .map(|line| line.trim())
        .find(|line| line.starts_with("Test ") || line.starts_with("test "));
    let description = test_description.or_else(|| {
        comments.iter().map(|line| line.trim()).find(|line| {
            !line.is_empty()
                && !is_metadata_comment(line)
                && !line.starts_with('=')
                && !line.starts_with('-')
        })
    });
    let description = description.map(ToOwned::to_owned);
    comments.clear();
    description
}

/// Load the ordered setup statements and queries from one SQLLogicTest test_case.
#[cfg(test)]
pub(super) fn load_slt_commands(
    path: &Path,
    workspace_root: &Path,
    options: QueryResolutionOptions,
) -> Result<Vec<QueryCommand>> {
    Ok(load_slt_group(path, workspace_root, options)?.commands)
}

fn load_slt_group(
    path: &Path,
    workspace_root: &Path,
    options: QueryResolutionOptions,
) -> Result<ResolvedQueries> {
    validate_query_path_dataset(path, workspace_root, options.dataset)?;
    let (records, mut input_paths) =
        parse_test_records_with_dependencies::<DefaultColumnType>(path)
            .with_context(|| format!("Failed to parse SLT file: {}", path.display()))?;
    let mut commands = Vec::new();
    input_paths.insert(path.to_path_buf());
    let mut comments = Vec::new();
    let mut query_counters = HashMap::<PathBuf, usize>::new();

    for record in records {
        match record {
            Record::Comment(lines) => comments.extend(lines),
            Record::Statement {
                loc,
                conditions,
                connection,
                sql,
                expected,
                retry,
            } => {
                let source_path = Path::new(loc.file());
                validate_query_path_dataset(
                    source_path,
                    workspace_root,
                    options.dataset,
                )?;
                ensure_supported_connection_and_retry(
                    path,
                    &loc,
                    &connection,
                    retry.as_ref(),
                )?;
                if !matches!(expected, StatementExpect::Ok) {
                    anyhow::bail!(
                        "Unsupported statement expectation at {loc}; selected test_cases require `statement ok`"
                    );
                }
                comments.clear();
                let file_name = source_path
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                commands.push(QueryCommand::Statement(SetupStatement {
                    file_name,
                    sql,
                    conditions,
                }));
            }
            Record::Query {
                loc,
                conditions,
                connection,
                sql,
                expected,
                retry,
            } => {
                let source_path = PathBuf::from(loc.file());
                validate_query_path_dataset(
                    &source_path,
                    workspace_root,
                    options.dataset,
                )?;
                ensure_supported_connection_and_retry(
                    path,
                    &loc,
                    &connection,
                    retry.as_ref(),
                )?;
                if !matches!(expected, QueryExpect::Results { .. }) {
                    anyhow::bail!(
                        "Unsupported query expectation at {loc}; expected-error queries cannot be selected as workloads"
                    );
                }
                let file_name = source_path
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                let query_num = query_counters.entry(source_path.clone()).or_default();
                *query_num += 1;
                let query_num = *query_num;
                let description = take_command_description(&mut comments);
                let name = if let Some(description) = description.as_deref() {
                    format!("{file_name}#{query_num}: {description}")
                } else {
                    format!("{file_name}#{query_num}")
                };
                commands.push(QueryCommand::Query(BenchmarkQuery {
                    id: None,
                    name,
                    sql: if options.strip_trailing_limit {
                        strip_trailing_limit(&sql)
                    } else {
                        sql
                    },
                    source: QuerySource::File(source_path),
                    conditions,
                    suite: BenchmarkSuite::Core,
                    group: None,
                    tier: BenchmarkTier::Portable,
                    diagnostic_target: None,
                    diagnostic_control: None,
                    presort: None,
                    is_sql_test: true,
                }));
            }
            Record::Injected(Injected::BeginInclude(included_path)) => {
                validate_query_path_dataset(
                    Path::new(&included_path),
                    workspace_root,
                    options.dataset,
                )?;
                input_paths.insert(PathBuf::from(included_path));
                comments.clear();
            }
            Record::Injected(Injected::EndInclude(_)) => {
                comments.clear();
            }
            Record::Include { .. }
            | Record::Condition(_)
            | Record::Connection(Connection::Default)
            | Record::Newline => {}
            Record::Halt { loc } => {
                anyhow::bail!("Unsupported test_case `halt` record at {loc}")
            }
            other => anyhow::bail!(
                "Unsupported test_case record in '{}': {other:?}",
                path.display()
            ),
        }
    }

    Ok(ResolvedQueries {
        commands,
        input_paths,
    })
}

#[cfg(test)]
pub(super) fn command_transcript(commands: &[QueryCommand], root: &Path) -> String {
    commands
        .iter()
        .map(|command| {
            let (header, conditions) = match command {
                QueryCommand::Statement(statement) => (
                    format!("statement {}", statement.file_name),
                    statement.conditions.as_slice(),
                ),
                QueryCommand::Query(query) => {
                    let source = match &query.source {
                        QuerySource::BenchmarkFile(path) => format!(
                            "benchmark {}",
                            path.strip_prefix(root).unwrap().display()
                        ),
                        QuerySource::File(path) => {
                            format!("file {}", path.strip_prefix(root).unwrap().display())
                        }
                        QuerySource::Stdin => "stdin".to_string(),
                        QuerySource::Inline { label } => format!("inline {label}"),
                    };
                    let test_case = if query.is_sql_test { "slt" } else { "none" };
                    (
                        format!("query {} [{source}; test_case {test_case}]", query.name),
                        query.conditions.as_slice(),
                    )
                }
            };
            let conditions = conditions
                .iter()
                .map(|condition| match condition {
                    Condition::OnlyIf { label } => format!(" [onlyif {label}]"),
                    Condition::SkipIf { label } => format!(" [skipif {label}]"),
                })
                .collect::<String>();
            format!("{header}{conditions}\n  {}", command.sql())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_resolution_distinguishes_matching_basenames_and_repeated_selectors() {
        let dir = tempfile::tempdir().unwrap();
        let baseline = dir.path().join("baseline/query.sql");
        let changed = dir.path().join("changed/query.sql");
        let control = dir.path().join("control.sql");
        for (path, sql) in [
            (&baseline, "SELECT 1"),
            (&changed, "SELECT 2"),
            (&control, "SELECT 3"),
        ] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, sql).unwrap();
        }
        let selectors = [&baseline, &changed, &baseline, &control]
            .map(|path| path.display().to_string());
        let resolved = resolve_queries_with_options(
            &Some(selectors.to_vec()),
            QueryResolutionOptions::default(),
        )
        .unwrap();

        assert_eq!(
            resolved
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|query| (query.name.clone(), query.sql.as_str()))
                .collect::<Vec<_>>(),
            [
                (format!("[1] {}", baseline.display()), "SELECT 1"),
                (format!("[2] {}", changed.display()), "SELECT 2"),
                (format!("[3] {}", baseline.display()), "SELECT 1"),
                ("control.sql".into(), "SELECT 3"),
            ],
        );
    }

    #[test]
    fn builtin_corpora_parse_with_suite_group_tier_and_dataset_scope() {
        let tpch_groups =
            get_benchmark_command_groups_with_options(QueryResolutionOptions {
                dataset: TpcDataset::Tpch,
                ..QueryResolutionOptions::default()
            })
            .unwrap();
        let tpch_queries: Vec<&BenchmarkQuery> = tpch_groups
            .iter()
            .map(|group| {
                let queries: Vec<_> = group
                    .commands
                    .iter()
                    .filter_map(QueryCommand::as_query)
                    .collect();
                assert_eq!(queries.len(), 1);
                queries[0]
            })
            .collect();

        let core_queries: Vec<_> = tpch_queries
            .iter()
            .copied()
            .filter(|q| q.suite == BenchmarkSuite::Core)
            .collect();
        let diag_queries: Vec<_> = tpch_queries
            .iter()
            .copied()
            .filter(|q| q.suite == BenchmarkSuite::Diagnostic)
            .collect();

        assert_eq!(
            core_queries.len(),
            50,
            "Suite A must contain exactly 50 Core queries"
        );
        let mut group_counts: HashMap<&str, usize> = HashMap::new();
        for (index, query) in core_queries.iter().enumerate() {
            let expected_id = format!("C{:02}", index + 1);
            assert_eq!(query.id.as_deref(), Some(expected_id.as_str()));
            let QuerySource::BenchmarkFile(path) = &query.source else {
                panic!("built-in source");
            };
            assert!(
                path.parent().unwrap().ends_with("benchmarks/core"),
                "{}",
                path.display()
            );
            assert_ne!(
                query.tier,
                BenchmarkTier::DataFusionOnly,
                "Core query {expected_id} must be standard SQL:2016 (Tier 1 or Tier 2)"
            );
            assert_tier_matches_skip_conditions(query);
            let group = query
                .group
                .as_deref()
                .expect("Core query must declare BENCHMARK_GROUP");
            *group_counts.entry(group).or_default() += 1;
        }
        assert_eq!(
            group_counts.len(),
            12,
            "Suite A must span 12 orthogonal groups"
        );
        for (group, count) in &group_counts {
            let expected = if *group == "streaming-and-unmatched" {
                6
            } else {
                4
            };
            assert_eq!(
                *count, expected,
                "Suite A group '{group}' must contain {expected} queries"
            );
        }

        assert_eq!(
            diag_queries.len(),
            23,
            "Suite B must contain exactly 23 Diagnostic queries (D01-D23)"
        );
        for (index, query) in diag_queries.iter().enumerate() {
            let expected_id = format!("D{:02}", index + 1);
            assert_eq!(
                query.id.as_deref(),
                Some(expected_id.as_str()),
                "Diagnostic query order must be contiguous D01..D23"
            );
            let QuerySource::BenchmarkFile(path) = &query.source else {
                panic!("built-in source");
            };
            assert!(
                path.parent().unwrap().ends_with("benchmarks/diagnostics"),
                "{}",
                path.display()
            );
            assert!(
                query.diagnostic_target.is_some(),
                "{} missing DIAGNOSTIC_TARGET",
                query.name
            );
            assert!(
                query.diagnostic_control.is_some(),
                "{} missing DIAGNOSTIC_CONTROL",
                query.name
            );
            assert_tier_matches_skip_conditions(query);
        }

        let named = resolve_queries_with_benchmark_groups(
            &Some(vec!["d2-d1".into()]),
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::Core,
                ..Default::default()
            },
            &tpch_groups,
        )
        .unwrap();
        assert_eq!(
            named
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            [Some("D02"), Some("D01")]
        );

        let tpcds_groups =
            get_benchmark_command_groups_with_options(QueryResolutionOptions {
                dataset: TpcDataset::Tpcds,
                ..QueryResolutionOptions::default()
            })
            .unwrap();
        assert_eq!(
            tpcds_groups.len(),
            16,
            "TPC-DS companion corpus has 16 scalable queries"
        );
        for group in &tpcds_groups {
            let query = group
                .commands
                .iter()
                .find_map(QueryCommand::as_query)
                .unwrap();
            let QuerySource::BenchmarkFile(path) = &query.source else {
                panic!("built-in source");
            };
            assert!(
                path.parent().unwrap().ends_with("benchmarks/tpcds/queries"),
                "{}",
                path.display()
            );
            assert_tier_matches_skip_conditions(query);
        }
    }

    fn assert_tier_matches_skip_conditions(query: &BenchmarkQuery) {
        let skips = |engine: &str| {
            query.conditions.iter().any(|condition| match condition {
                Condition::SkipIf { label } => label == engine,
                Condition::OnlyIf { label } => label != engine,
            })
        };
        let expected = match (skips("trino"), skips("duckdb")) {
            (false, false) => BenchmarkTier::Portable,
            (false, true) => BenchmarkTier::TrinoPortable,
            (true, false) => BenchmarkTier::DuckDbPortable,
            (true, true) => BenchmarkTier::DataFusionOnly,
        };
        assert_eq!(
            query.tier,
            expected,
            "{} declares BENCHMARK_TIER '{}' but skipif conditions imply '{}'",
            query.name,
            query.tier.name(),
            expected.name()
        );
    }

    fn write_materialized_benchmark(dir: &Path, number: usize) -> PathBuf {
        let path = dir.join(format!("q{number:02}_materialized.slt.part"));
        std::fs::write(
            &path,
            format!(
                "# Q{number}: Materialized workload\n\n\
skipif trino\nstatement ok\nDROP TABLE IF EXISTS mr_bench_q{number};\n\n\
skipif trino\nstatement ok\nCREATE TABLE mr_bench_q{number} AS SELECT {number} AS value LIMIT 1;\n\n\
skipif trino\nquery I\nSELECT value FROM mr_bench_q{number} LIMIT 20;\n----\n{number}\n\n\
skipif trino\nstatement ok\nDROP TABLE mr_bench_q{number};\n"
            ),
        )
        .unwrap();
        path
    }

    #[test]
    fn builtin_selectors_preserve_whole_command_groups() {
        let dir = tempfile::tempdir().unwrap();
        for number in 1..=3 {
            write_materialized_benchmark(dir.path(), number);
        }
        let options = QueryResolutionOptions::default();
        let groups = load_benchmark_command_groups(dir.path(), options).unwrap();

        for (selectors, expected_numbers) in [
            (None, vec![1, 2, 3]),
            (Some(vec!["3-1"]), vec![3, 2, 1]),
            (Some(vec!["3,1-2,3"]), vec![3, 1, 2, 3]),
            (Some(vec!["2", "1,2"]), vec![2, 1, 2]),
        ] {
            let selectors =
                selectors.map(|values| values.into_iter().map(str::to_string).collect());
            let commands =
                resolve_queries_with_benchmark_groups(&selectors, options, &groups)
                    .unwrap()
                    .commands;
            let expected = expected_numbers
                .into_iter()
                .map(|number| {
                    format!(
                        "\
statement q{number:02}_materialized.slt [skipif trino]
  DROP TABLE IF EXISTS mr_bench_q{number};
statement q{number:02}_materialized.slt [skipif trino]
  CREATE TABLE mr_bench_q{number} AS SELECT {number} AS value LIMIT 1;
query Q{number}: Materialized workload [benchmark q{number:02}_materialized.slt.part; test_case none] [skipif trino]
  SELECT value FROM mr_bench_q{number}
statement q{number:02}_materialized.slt [skipif trino]
  DROP TABLE mr_bench_q{number};"
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(command_transcript(&commands, dir.path()), expected);
        }
        let ascending = format!("2,1-{},0", usize::MAX);
        let descending = format!("{}-1", usize::MAX);
        for (selector, first_invalid) in [
            ("0", 0),
            ("4", 4),
            ("1,4", 4),
            ("3-0", 0),
            (ascending.as_str(), 4),
            (descending.as_str(), usize::MAX),
        ] {
            let error = resolve_queries_with_benchmark_groups(
                &Some(vec![selector.to_string()]),
                options,
                &groups,
            )
            .unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("Query number {first_invalid} is out of range (1-3)")
            );
        }

        let inline = format!("1-{},SELECT 7", usize::MAX);
        let commands = resolve_queries_with_benchmark_groups(
            &Some(vec![inline.clone()]),
            options,
            &groups,
        )
        .unwrap()
        .commands;
        let [QueryCommand::Query(query)] = commands.as_slice() else {
            panic!("expected one inline query");
        };
        assert!(matches!(&query.source, QuerySource::Inline { .. }));
        assert_eq!(query.sql, inline);
    }

    #[test]
    fn default_bench_omits_whole_diagnostic_groups_but_explicit_selection_keeps_them() {
        let dir = tempfile::tempdir().unwrap();
        for number in 1..=3 {
            let path = write_materialized_benchmark(dir.path(), number);
            if number == 2 {
                let content = std::fs::read_to_string(&path).unwrap();
                std::fs::write(path, format!("# BENCHMARK_SUITE: diagnostic\n{content}"))
                    .unwrap();
            }
        }
        let options = QueryResolutionOptions {
            suite: BenchmarkSuiteSelection::Core,
            ..QueryResolutionOptions::default()
        };
        let groups = load_benchmark_command_groups(dir.path(), options).unwrap();
        let default = resolve_queries_with_benchmark_groups(&None, options, &groups)
            .unwrap()
            .commands;
        assert_eq!(default.len(), 8);
        assert_eq!(
            default
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|query| query.name.as_str())
                .collect::<Vec<_>>(),
            ["Q1: Materialized workload", "Q3: Materialized workload"]
        );
        assert!(
            default
                .iter()
                .all(|command| !command.sql().contains("mr_bench_q2"))
        );
        let explicit = resolve_queries_with_benchmark_groups(
            &Some(vec!["2".to_string()]),
            options,
            &groups,
        )
        .unwrap()
        .commands;
        assert_eq!(explicit.len(), 4);
        assert!(matches!(explicit[0], QueryCommand::Statement(_)));
        assert!(matches!(explicit[1], QueryCommand::Statement(_)));
        assert_eq!(
            explicit[2].as_query().unwrap().suite,
            BenchmarkSuite::Diagnostic
        );
        assert_eq!(
            explicit[2].as_query().unwrap().name,
            "Q2: Materialized workload"
        );
        assert_eq!(explicit[3].sql(), "DROP TABLE mr_bench_q2;");
    }

    #[test]
    fn benchmark_loader_rejects_invalid_or_duplicate_suite_on_eligible_queries() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("q01_suite.slt.part");
        for (header, diagnostic) in [
            (
                "# BENCHMARK_SUITE: stress\n",
                "Invalid BENCHMARK_SUITE 'stress'",
            ),
            (
                "# BENCHMARK_SUITE: diagnostic\n# BENCHMARK_SUITE: core\n",
                "Duplicate BENCHMARK_SUITE",
            ),
        ] {
            std::fs::write(&path, format!("{header}query I\nSELECT 7\n----\n7\n"))
                .unwrap();
            let error = load_benchmark_command_groups(
                directory.path(),
                QueryResolutionOptions::default(),
            )
            .unwrap_err();
            assert!(error.to_string().contains(diagnostic), "{error:#}");
        }
        std::fs::write(
            &path,
            "# BENCHMARK_SUITE: stress\nquery I\nSELECT COUNT(*) FROM bench_values\n----\n1\n",
        )
        .unwrap();
        assert!(
            load_benchmark_command_groups(
                directory.path(),
                QueryResolutionOptions::default()
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn builtin_selection_keeps_first_workload_and_test_paths_keep_all_queries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q01_multiple.slt.part");
        let includes = dir.path().join("includes");
        std::fs::create_dir(&includes).unwrap();
        let verification = includes.join("verification.slt.part");
        let workload = includes.join("workload.slt.part");
        std::fs::write(&path, "# Q1: Multiple query test_case\ninclude includes/verification.slt.part\ninclude includes/workload.slt.part\n").unwrap();
        std::fs::write(&verification, "statement ok\nCREATE TABLE bench_values AS SELECT 7 AS value LIMIT 1;\n\nquery I\nSELECT COUNT(*) FROM bench_values\n----\n1\n").unwrap();
        std::fs::write(&workload, "onlyif datafusion\nquery I\nSELECT value FROM bench_values LIMIT 20;\n----\n7\n\nstatement ok\nINSERT INTO bench_values VALUES (8);\n\nquery I\nSELECT 99\n----\n99\n\nstatement ok\nDROP TABLE bench_values;\n").unwrap();
        let options = QueryResolutionOptions {
            strip_trailing_limit: false,
            ..QueryResolutionOptions::default()
        };
        let groups = load_benchmark_command_groups(dir.path(), options).unwrap();
        assert_eq!(groups.len(), 1);
        let selected = resolve_queries_with_benchmark_groups(
            &Some(vec!["1".into()]),
            options,
            &groups,
        )
        .unwrap();
        for input in [&path, &verification, &workload] {
            assert!(selected.validate_output_path(input).is_err());
        }
        assert_eq!(
            command_transcript(&selected.commands, dir.path()),
            "\
statement verification.slt
  CREATE TABLE bench_values AS SELECT 7 AS value LIMIT 1;
query Q1: Multiple query test_case [benchmark q01_multiple.slt.part; test_case none] [onlyif datafusion]
  SELECT value FROM bench_values LIMIT 20;
statement workload.slt
  INSERT INTO bench_values VALUES (8);
statement workload.slt
  DROP TABLE bench_values;"
        );
        let commands = resolve_queries_with_benchmark_groups(
            &Some(vec![path.display().to_string()]),
            options,
            &groups,
        )
        .unwrap()
        .commands;
        assert_eq!(
            command_transcript(&commands, dir.path()),
            "\
statement verification.slt
  CREATE TABLE bench_values AS SELECT 7 AS value LIMIT 1;
query verification.slt#1 [file includes/verification.slt.part; test_case slt]
  SELECT COUNT(*) FROM bench_values
query workload.slt#1 [file includes/workload.slt.part; test_case slt] [onlyif datafusion]
  SELECT value FROM bench_values LIMIT 20;
statement workload.slt
  INSERT INTO bench_values VALUES (8);
query workload.slt#2 [file includes/workload.slt.part; test_case slt]
  SELECT 99
statement workload.slt
  DROP TABLE bench_values;"
        );
    }

    #[test]
    fn benchmark_paths_require_their_dataset_for_relative_and_absolute_paths() {
        let workspace_root = workspace_root();
        let test_root = workspace_root.join("match-recognize-testing-e2e/test_files");
        for (relative, required) in [
            ("benchmarks/tpcds/queries/q01.slt.part", TpcDataset::Tpcds),
            (
                "benchmarks/core/c01_double_bottom_w_shape.slt.part",
                TpcDataset::Tpch,
            ),
            (
                "benchmarks/benchmark_core_shard_01__c01_c04.slt",
                TpcDataset::Tpch,
            ),
            (
                "compatibility/benchmarks/tpcds/queries/q01.slt.part",
                TpcDataset::Tpcds,
            ),
            (
                "compatibility/benchmarks/queries/q01.slt.part",
                TpcDataset::Tpch,
            ),
        ] {
            for path in [PathBuf::from(relative), test_root.join(relative)] {
                for dataset in [TpcDataset::Tpch, TpcDataset::Tpcds] {
                    assert_eq!(
                        validate_query_path_dataset(&path, &workspace_root, dataset)
                            .is_ok(),
                        dataset == required,
                        "{} under {dataset:?}",
                        path.display()
                    );
                }
            }
        }
    }

    #[test]
    fn benchmark_path_dataset_uses_the_resolved_path() {
        let root = workspace_root();
        let path = root.join(
            "match-recognize-testing-e2e/test_files/benchmarks/tpcds/../core/c01_double_bottom_w_shape.slt.part",
        );
        assert!(path.is_file(), "{}", path.display());
        validate_query_path_dataset(&path, &root, TpcDataset::Tpch).unwrap();
        let error =
            validate_query_path_dataset(&path, &root, TpcDataset::Tpcds).unwrap_err();
        assert!(error.to_string().contains("--dataset tpch"), "{error:#}");
    }

    #[test]
    fn nested_include_dataset_validation_uses_the_leaf_path_and_accepts_the_right_dataset()
     {
        let directory = tempfile::tempdir().unwrap();
        let tpcds = directory.path().join("tpcds");
        std::fs::create_dir(&tpcds).unwrap();
        std::fs::write(tpcds.join("leaf.slt.part"), "query I\nSELECT 7\n----\n7\n")
            .unwrap();
        let wrapper = directory.path().join("wrapper.slt");
        std::fs::write(&wrapper, "include tpcds/leaf.slt.part\n").unwrap();
        let error = load_slt_commands(
            &wrapper,
            directory.path(),
            QueryResolutionOptions::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("--dataset tpcds"), "{error:#}");
        let commands = load_slt_commands(
            &wrapper,
            directory.path(),
            QueryResolutionOptions {
                dataset: TpcDataset::Tpcds,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            commands.iter().map(QueryCommand::sql).collect::<Vec<_>>(),
            ["SELECT 7"]
        );
    }

    #[test]
    fn include_boundaries_clear_pending_comments() {
        let dir = tempfile::tempdir().unwrap();
        let included = dir.path().join("c01_first.slt.part");
        let wrapper = dir.path().join("wrapper.slt");
        std::fs::write(
            &included,
            "# C01: Included query\nquery I\nSELECT 1\n----\n1\n\n# Trailing note\n",
        )
        .unwrap();
        std::fs::write(
            &wrapper,
            concat!(
                "# Wrapper shard header\n\n",
                "include c01_first.slt.part\n\n",
                "# Wrapper follow-up\n",
                "query I\nSELECT 2\n----\n2\n",
            ),
        )
        .unwrap();

        let commands =
            load_slt_commands(&wrapper, dir.path(), QueryResolutionOptions::default())
                .unwrap();
        let names: Vec<_> = commands
            .iter()
            .filter_map(QueryCommand::as_query)
            .map(|query| query.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "c01_first.slt#1: C01: Included query",
                "wrapper#1: Wrapper follow-up",
            ]
        );
    }

    #[test]
    fn structured_metadata_parses_suite_group_tier_presort_and_diagnostic_control() {
        let dir = tempfile::tempdir().unwrap();
        let core_path = dir.path().join("c07_reluctant_escalation.slt.part");
        std::fs::write(
            &core_path,
            concat!(
                "# C07: Reluctant delivery-delay escalation\n",
                "# CASE_ID: BM-CORE-C07\n",
                "# BENCHMARK_SUITE: core\n",
                "# BENCHMARK_GROUP: rich-sql2016\n",
                "# BENCHMARK_TIER: trino-portable\n",
                "# BENCHMARK_PRESORT: l_suppkey; l_shipdate ASC, l_orderkey ASC\n\n",
                "query I\nSELECT 7\n----\n7\n"
            ),
        )
        .unwrap();

        let diag_path = dir.path().join("d06_sparse_anchors.slt.part");
        std::fs::write(
            &diag_path,
            concat!(
                "# D06: Sparse extreme-price anchors\n",
                "# CASE_ID: BM-DIAG-D06\n",
                "# BENCHMARK_SUITE: diagnostic\n",
                "# BENCHMARK_GROUP: anchor-pruning\n",
                "# BENCHMARK_TIER: trino-portable\n",
                "# DIAGNOSTIC_TARGET: adaptive-anchor-pruning\n",
                "# DIAGNOSTIC_CONTROL: without-pattern-optimizer\n",
                "# BENCHMARK_PRESORT: lineitem | l_suppkey; l_shipdate ASC\n\n",
                "query I\nSELECT 11\n----\n11\n"
            ),
        )
        .unwrap();

        let mem_diag_path = dir.path().join("d16_memory_pool.slt.part");
        std::fs::write(
            &mem_diag_path,
            concat!(
                "# D16: Bounded memory pool\n",
                "# BENCHMARK_SUITE: diagnostic\n",
                "# BENCHMARK_GROUP: memory-pool\n",
                "# BENCHMARK_TIER: portable\n",
                "# DIAGNOSTIC_TARGET: bounded-memory-pool\n",
                "# DIAGNOSTIC_CONTROL: memory-limit:64MiB\n",
                "# BENCHMARK_PRESORT: ; l_orderkey ASC\n\n",
                "query I\nSELECT 13\n----\n13\n"
            ),
        )
        .unwrap();

        let duckdb_only_path = dir.path().join("c28_distinct_measures.slt.part");
        std::fs::write(
            &duckdb_only_path,
            concat!(
                "# C28: Distinct measures\n",
                "# CASE_ID: BM-CORE-C28\n",
                "# BENCHMARK_SUITE: core\n",
                "# BENCHMARK_GROUP: types-exprs-nulls\n",
                "# BENCHMARK_TIER: duckdb-portable\n\n",
                "skipif trino\nquery I\nSELECT 28\n----\n28\n"
            ),
        )
        .unwrap();

        let groups =
            load_benchmark_command_groups(dir.path(), QueryResolutionOptions::default())
                .unwrap();
        assert_eq!(groups.len(), 4);

        let c07 = groups[0].commands[0].as_query().unwrap();
        assert_eq!(c07.id.as_deref(), Some("C07"));
        assert_eq!(c07.name, "C07: Reluctant delivery-delay escalation");
        assert_eq!(c07.suite, BenchmarkSuite::Core);
        assert_eq!(c07.group.as_deref(), Some("rich-sql2016"));
        assert_eq!(c07.tier, BenchmarkTier::TrinoPortable);
        assert_eq!(
            c07.presort.as_ref().unwrap().full_order_by_sql(),
            "l_suppkey ASC, l_shipdate ASC, l_orderkey ASC"
        );

        let c28 = groups[1].commands[0].as_query().unwrap();
        assert_eq!(c28.id.as_deref(), Some("C28"));
        assert_eq!(c28.tier, BenchmarkTier::DuckDbPortable);

        let d06 = groups[2].commands[0].as_query().unwrap();
        assert_eq!(d06.id.as_deref(), Some("D06"));
        assert_eq!(d06.suite, BenchmarkSuite::Diagnostic);
        assert_eq!(
            d06.diagnostic_target.as_deref(),
            Some("adaptive-anchor-pruning")
        );
        assert_eq!(
            d06.diagnostic_control
                .as_ref()
                .unwrap()
                .canonical_selector(),
            "datafusion:without-pattern-optimizer"
        );

        let d16 = groups[3].commands[0].as_query().unwrap();
        assert_eq!(
            d16.diagnostic_control
                .as_ref()
                .unwrap()
                .canonical_selector(),
            "memory-limit:64MiB"
        );
        assert_eq!(
            d16.presort.as_ref().unwrap().full_order_by_sql(),
            "l_orderkey ASC"
        );

        // Suite filtering
        let core_only = resolve_queries_with_benchmark_groups(
            &None,
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::Core,
                ..Default::default()
            },
            &groups,
        )
        .unwrap();
        assert_eq!(
            core_only
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("C07"), Some("C28")]
        );

        let diag_only = resolve_queries_with_benchmark_groups(
            &None,
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::Diagnostic,
                ..Default::default()
            },
            &groups,
        )
        .unwrap();
        assert_eq!(
            diag_only
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("D06"), Some("D16")]
        );

        // Tier filtering
        let portable_only = resolve_queries_with_benchmark_groups(
            &None,
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::All,
                tier: BenchmarkTierFilter::Portable,
                ..Default::default()
            },
            &groups,
        )
        .unwrap();
        assert_eq!(
            portable_only
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("D16")]
        );

        let duckdb_portable = resolve_queries_with_benchmark_groups(
            &None,
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::All,
                tier: BenchmarkTierFilter::DuckDbPortable,
                ..Default::default()
            },
            &groups,
        )
        .unwrap();
        assert_eq!(
            duckdb_portable
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("C28"), Some("D16")]
        );

        let trino_portable = resolve_queries_with_benchmark_groups(
            &None,
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::All,
                tier: BenchmarkTierFilter::TrinoPortable,
                ..Default::default()
            },
            &groups,
        )
        .unwrap();
        assert_eq!(
            trino_portable
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("C07"), Some("D06"), Some("D16")]
        );

        // Named ID selectors (case-insensitive, unpadded & padded)
        let named = resolve_queries_with_benchmark_groups(
            &Some(vec!["d6,c07".to_string()]),
            QueryResolutionOptions {
                suite: BenchmarkSuiteSelection::Core,
                ..Default::default()
            },
            &groups,
        )
        .unwrap();
        assert_eq!(
            named
                .commands
                .iter()
                .filter_map(QueryCommand::as_query)
                .map(|q| q.id.as_deref())
                .collect::<Vec<_>>(),
            vec![Some("D06"), Some("C07")]
        );

        // Unknown named ID errors clearly rather than falling through to inline SQL
        let missing_err = resolve_queries_with_benchmark_groups(
            &Some(vec!["C99".to_string()]),
            QueryResolutionOptions::default(),
            &groups,
        )
        .unwrap_err();
        assert!(
            missing_err
                .to_string()
                .contains("Unknown built-in query ID 'C99'"),
            "{missing_err:#}"
        );
    }

    #[test]
    fn builtin_benchmark_ids_reject_padded_and_unpadded_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let core_dir = dir.path().join("core");
        std::fs::create_dir(&core_dir).unwrap();
        std::fs::write(
            core_dir.join("c07_filename_id.slt.part"),
            "query I\nSELECT 7\n----\n7\n",
        )
        .unwrap();
        std::fs::write(
            core_dir.join("c08_explicit_id.slt.part"),
            "# BENCHMARK_ID: C7\nquery I\nSELECT 8\n----\n8\n",
        )
        .unwrap();

        let error = load_builtin_benchmark_command_groups(
            dir.path(),
            QueryResolutionOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "Duplicate built-in benchmark ID 'C7'");
    }

    #[test]
    fn structured_metadata_rejects_invalid_headers_and_suite_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c01_bad.slt.part");
        for (header, expected) in [
            (
                "# BENCHMARK_SUITE: unknown\n",
                "Invalid BENCHMARK_SUITE 'unknown'",
            ),
            (
                "# BENCHMARK_SUITE: core\n# BENCHMARK_SUITE: diagnostic\n",
                "Duplicate BENCHMARK_SUITE",
            ),
            (
                "# BENCHMARK_TIER: exotic\n",
                "Invalid BENCHMARK_TIER 'exotic'",
            ),
            (
                "# BENCHMARK_SUITE: core\n# DIAGNOSTIC_CONTROL: without-pattern-optimizer\n",
                "DIAGNOSTIC_CONTROL is only valid on diagnostic benchmarks",
            ),
            (
                "# BENCHMARK_SUITE: diagnostic\n# DIAGNOSTIC_CONTROL: trino\n",
                "Invalid DIAGNOSTIC_CONTROL",
            ),
            (
                "# BENCHMARK_SUITE: diagnostic\n# DIAGNOSTIC_CONTROL: nonexistent-flag\n",
                "Invalid DIAGNOSTIC_CONTROL",
            ),
            (
                "# BENCHMARK_PRESORT: l_suppkey\n",
                "Invalid BENCHMARK_PRESORT",
            ),
            (
                "# BENCHMARK_PRESORT: l_suppkey; \n",
                "Invalid BENCHMARK_PRESORT",
            ),
        ] {
            std::fs::write(&path, format!("{header}query I\nSELECT 7\n----\n7\n"))
                .unwrap();
            let error = load_benchmark_command_groups(
                dir.path(),
                QueryResolutionOptions::default(),
            )
            .unwrap_err();
            assert!(
                format!("{error:#}").contains(expected),
                "header={header:?} got={error:#}"
            );
        }
    }
}
