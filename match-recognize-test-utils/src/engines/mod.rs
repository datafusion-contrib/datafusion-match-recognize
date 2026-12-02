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

//! Engine adapters for the unified SQL test runner.
//!
//! The adapters run full DataFusion queries, SQL source snapshots, Substrait
//! round trips, Trino comparisons, and native DuckDB comparisons through the
//! same test_case discovery and reporting code.

use clap::{Args, Parser};
use datafusion::common::{DataFusionError, Result};
use datafusion_match_recognize::MatchRecognizeConfig;
use std::num::NonZeroUsize;
use std::time::Duration;

pub mod common;
mod discovery;
pub mod duckdb;
mod reporting;
mod scratch;
pub mod source_snapshot;
pub mod sqllogic;
#[cfg(feature = "substrait")]
pub mod substrait;
mod suite;
pub mod test_cases;
pub mod test_location;
pub mod trino;

// Re-export common utilities for use by other modules
pub use common::{
    format_arrow_day_time_interval, format_arrow_day_time_value, format_trino_interval,
    format_trino_json_value, format_trino_timestamp, is_trino_day_time_interval,
    is_trino_naive_timestamp, normalize_number, within_decimal_quantum,
};
pub use suite::{
    SqltestsRunMode, SqltestsRunPlan, SqltestsSuiteStep, TestCaseRoots,
    resolve_sqltests_run_plan, resolve_sqltests_suite_steps,
};

/// One DataFusion-specific execution flag shared by the SQL test harness and
/// the developer CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataFusionEngineFlag {
    NoPopt,
    NoStatsPruning,
    NoHashGroupedOrdering,
    NoPreSortPartitionPruning,
    NoPar,
    NoMagg,
    NoVmAgg,
    NoCpath,
    NoStaticExtraction,
}

impl DataFusionEngineFlag {
    pub const ALL: [Self; 9] = [
        Self::NoCpath,
        Self::NoVmAgg,
        Self::NoMagg,
        Self::NoPar,
        Self::NoPopt,
        Self::NoStatsPruning,
        Self::NoHashGroupedOrdering,
        Self::NoPreSortPartitionPruning,
        Self::NoStaticExtraction,
    ];

    /// Diagnostic switches that disable an execution mechanism.
    pub const DIAGNOSTIC_FLAGS: [Self; 9] = [
        Self::NoPopt,
        Self::NoStatsPruning,
        Self::NoHashGroupedOrdering,
        Self::NoPreSortPartitionPruning,
        Self::NoPar,
        Self::NoMagg,
        Self::NoVmAgg,
        Self::NoCpath,
        Self::NoStaticExtraction,
    ];

    /// Selector shown in CLI help and resolved-profile output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NoPopt => "without-pattern-optimizer",
            Self::NoStatsPruning => "without-statistics-pruning",
            Self::NoHashGroupedOrdering => "without-hash-grouped-ordering",
            Self::NoPreSortPartitionPruning => "without-pre-sort-partition-pruning",
            Self::NoPar => "sequential",
            Self::NoMagg => "deferred-aggregate-evaluation",
            Self::NoVmAgg => "accumulator-backend",
            Self::NoCpath => "without-compact-paths",
            Self::NoStaticExtraction => "without-static-extraction",
        }
    }

    /// Human-readable mechanism label used by reports.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::NoPopt => "Runtime absent-symbol pruning",
            Self::NoStatsPruning => "Exact-statistics absent-symbol pruning",
            Self::NoHashGroupedOrdering => "Hash-grouped ordering",
            Self::NoPreSortPartitionPruning => "Pre-sort partition pruning",
            Self::NoPar => "No-partition parallel execution",
            Self::NoMagg => "Local aggregate evaluation",
            Self::NoVmAgg => "Register aggregate backend",
            Self::NoCpath => "Compact path storage",
            Self::NoStaticExtraction => "Static extraction",
        }
    }

    /// Description shown by the developer CLI. This registry is also the
    /// source used by selector parsing.
    pub const fn description(self) -> &'static str {
        match self {
            Self::NoPopt => {
                "disable runtime pruning based on symbols absent from a complete execution window; keep construction normalization"
            }
            Self::NoStatsPruning => {
                "disable construction pruning based on exact overall input statistics; keep structural and runtime pruning"
            }
            Self::NoHashGroupedOrdering => {
                "disable hash-grouped ordering and fall back to SortExec"
            }
            Self::NoPreSortPartitionPruning => {
                "disable pre-sort partition pruning in HashGroupedOrderExec"
            }
            Self::NoPar => "request the no-partition sequential fallback",
            Self::NoMagg => "route match-aware aggregates through deferred evaluation",
            Self::NoVmAgg => "use the accumulator aggregate backend",
            Self::NoCpath => {
                "force arena-backed storage for patterns otherwise eligible for compact paths"
            }
            Self::NoStaticExtraction => "disable static extraction",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|flag| flag.name() == name)
    }

    fn is_set_on(self, flags: &DataFusionEngineFlags) -> bool {
        match self {
            Self::NoPopt => flags.no_popt,
            Self::NoStatsPruning => flags.no_stats_pruning,
            Self::NoHashGroupedOrdering => flags.no_hash_grouped_ordering,
            Self::NoPreSortPartitionPruning => flags.no_pre_sort_partition_pruning,
            Self::NoPar => flags.no_par,
            Self::NoMagg => flags.no_magg,
            Self::NoVmAgg => flags.no_vmagg,
            Self::NoCpath => flags.no_cpath,
            Self::NoStaticExtraction => flags.no_static_extraction,
        }
    }

    fn enable_on(self, flags: &mut DataFusionEngineFlags) {
        match self {
            Self::NoPopt => flags.no_popt = true,
            Self::NoStatsPruning => flags.no_stats_pruning = true,
            Self::NoHashGroupedOrdering => flags.no_hash_grouped_ordering = true,
            Self::NoPreSortPartitionPruning => flags.no_pre_sort_partition_pruning = true,
            Self::NoPar => flags.no_par = true,
            Self::NoMagg => flags.no_magg = true,
            Self::NoVmAgg => flags.no_vmagg = true,
            Self::NoCpath => flags.no_cpath = true,
            Self::NoStaticExtraction => flags.no_static_extraction = true,
        }
    }

    fn apply_to_config(self, config: &mut MatchRecognizeConfig) {
        match self {
            Self::NoPopt => config.diagnostics.disable_pattern_optimizer = true,
            Self::NoStatsPruning => {
                config.diagnostics.disable_statistics_absence_pruning = true
            }
            Self::NoHashGroupedOrdering => {
                config.diagnostics.disable_hash_grouped_ordering = true
            }
            Self::NoPreSortPartitionPruning => {
                config.diagnostics.disable_pre_sort_partition_pruning = true
            }
            Self::NoPar => config.diagnostics.disable_parallel_no_partition = true,
            Self::NoMagg => config.diagnostics.disable_managed_aggregates = true,
            Self::NoVmAgg => config.diagnostics.disable_register_aggregate_backend = true,
            Self::NoCpath => config.diagnostics.disable_compact_paths = true,
            Self::NoStaticExtraction => {
                config.diagnostics.disable_static_extraction = true
            }
        }
    }
}

/// Shared DataFusion engine flags used by both the SQL test runner and
/// `matchtool` engine specs.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct DataFusionEngineFlags {
    #[clap(
        long = DataFusionEngineFlag::NoPopt.name(),
        help = DataFusionEngineFlag::NoPopt.description()
    )]
    pub no_popt: bool,

    #[clap(
        long = DataFusionEngineFlag::NoStatsPruning.name(),
        help = DataFusionEngineFlag::NoStatsPruning.description()
    )]
    pub no_stats_pruning: bool,

    #[clap(
        long = DataFusionEngineFlag::NoHashGroupedOrdering.name(),
        help = DataFusionEngineFlag::NoHashGroupedOrdering.description()
    )]
    pub no_hash_grouped_ordering: bool,

    #[clap(
        long = DataFusionEngineFlag::NoPreSortPartitionPruning.name(),
        help = DataFusionEngineFlag::NoPreSortPartitionPruning.description()
    )]
    pub no_pre_sort_partition_pruning: bool,

    #[clap(
        long = DataFusionEngineFlag::NoPar.name(),
        help = DataFusionEngineFlag::NoPar.description()
    )]
    pub no_par: bool,

    #[clap(
        long = DataFusionEngineFlag::NoMagg.name(),
        help = DataFusionEngineFlag::NoMagg.description()
    )]
    pub no_magg: bool,

    #[clap(
        long = DataFusionEngineFlag::NoVmAgg.name(),
        help = DataFusionEngineFlag::NoVmAgg.description()
    )]
    pub no_vmagg: bool,

    #[clap(
        long = DataFusionEngineFlag::NoCpath.name(),
        help = DataFusionEngineFlag::NoCpath.description()
    )]
    pub no_cpath: bool,

    #[clap(
        long = DataFusionEngineFlag::NoStaticExtraction.name(),
        help = DataFusionEngineFlag::NoStaticExtraction.description()
    )]
    pub no_static_extraction: bool,
}

impl DataFusionEngineFlags {
    pub fn is_set(&self, flag: DataFusionEngineFlag) -> bool {
        flag.is_set_on(self)
    }

    pub fn iter_set_flags(&self) -> impl Iterator<Item = DataFusionEngineFlag> + '_ {
        DataFusionEngineFlag::ALL
            .into_iter()
            .filter(|flag| self.is_set(*flag))
    }

    pub fn from_flags<I>(flags: I) -> Self
    where
        I: IntoIterator<Item = DataFusionEngineFlag>,
    {
        let mut out = Self::default();
        for flag in flags {
            flag.enable_on(&mut out);
        }
        out
    }

    pub fn any_set(&self) -> bool {
        self.iter_set_flags().next().is_some()
    }

    pub fn to_sorted_vec(&self) -> Vec<&'static str> {
        let mut names = self
            .iter_set_flags()
            .map(DataFusionEngineFlag::name)
            .collect::<Vec<_>>();
        names.sort_unstable();
        names
    }

    pub fn to_mr_config(&self) -> MatchRecognizeConfig {
        let mut config = MatchRecognizeConfig::default();
        for flag in self.iter_set_flags() {
            flag.apply_to_config(&mut config);
        }
        config
    }

    pub fn disabled_feature_labels(&self) -> Vec<&'static str> {
        self.iter_set_flags()
            .map(DataFusionEngineFlag::display_label)
            .collect()
    }

    pub fn mechanism_display_states(&self) -> Vec<(&'static str, bool)> {
        DataFusionEngineFlag::DIAGNOSTIC_FLAGS
            .into_iter()
            .map(|flag| {
                let enabled = match flag {
                    DataFusionEngineFlag::NoPreSortPartitionPruning => {
                        !(self.no_pre_sort_partition_pruning
                            || self.no_popt
                            || self.no_hash_grouped_ordering)
                    }
                    _ => !self.is_set(flag),
                };
                (flag.display_label(), enabled)
            })
            .collect()
    }
}

/// Options that affect test_case discovery or execution.
#[derive(Args, Debug, Clone)]
pub struct Options {
    #[clap(long, help = "Update test_case expectations with actual output")]
    pub complete: bool,

    #[clap(
        long,
        help = "Compare rendered Float/Decimal values without rounding tolerance in cross-engine suites (execution/ already requires exact numerics)"
    )]
    pub exact_numerics: bool,

    #[clap(
        action,
        help = "Test filter (path/logical-name match; root path filters stay root-scoped)"
    )]
    pub filters: Vec<String>,

    /// Use the supplied filters directly without adding default suite prefixes.
    #[clap(long, requires = "filters")]
    pub exact_scope: bool,

    #[clap(
        long,
        help = "Positive number of threads used for running tests in parallel",
        default_value_t = NonZeroUsize::new(num_cpus::get()).unwrap_or(NonZeroUsize::MIN)
    )]
    pub test_threads: NonZeroUsize,

    #[clap(
        short = 't',
        long,
        help = "Query timeout in seconds",
        value_parser = parse_timeout,
        default_value = "300"
    )]
    pub timeout: Duration,

    #[clap(long, help = "Run tests against a Trino instance")]
    pub trino: bool,

    #[clap(long, help = "Run tests against native DuckDB")]
    pub duckdb: bool,

    #[clap(
        long,
        help = "Run SQL logic execution tests through MATCH_RECOGNIZE Substrait export/import"
    )]
    pub substrait: bool,

    #[clap(flatten)]
    pub engine_flags: DataFusionEngineFlags,
}

/// Arguments accepted by the standalone `sqltests` test binary.
///
/// Libtest-compatible arguments terminate here. Engine code receives only
/// [`Options`], which contains settings that can affect a test_case run.
#[derive(Parser, Debug, Clone)]
#[clap(author, version, about = "MATCH_RECOGNIZE SQL Test Runner", long_about = None)]
pub struct SqltestCliOptions {
    #[clap(flatten)]
    runner: Options,

    #[clap(flatten)]
    libtest: LibtestCompatibilityOptions,
}

/// Parsed request passed from the command-line adapter to the E2E harness.
#[derive(Debug, Clone)]
pub struct SqltestCliRequest {
    pub options: Options,
    pub list: bool,
}

#[derive(Args, Debug, Clone, Default)]
struct LibtestCompatibilityOptions {
    #[clap(long, help = "Accepted and ignored for libtest compatibility")]
    format: Option<String>,

    #[clap(
        short = 'Z',
        long,
        help = "Accepted and ignored for libtest compatibility"
    )]
    z_options: Option<String>,

    #[clap(long, help = "Accepted and ignored for libtest compatibility")]
    show_output: bool,

    #[clap(long, help = "List tests in libtest-compatible output")]
    list: bool,

    #[clap(long, help = "Accepted and ignored for libtest compatibility")]
    ignored: bool,

    #[clap(long, help = "Accepted and ignored for libtest compatibility")]
    nocapture: bool,
}

impl SqltestCliOptions {
    /// End compatibility handling and return the real runner request.
    pub fn into_request(self) -> SqltestCliRequest {
        for flag in self.libtest.ignored_flag_names() {
            eprintln!("WARNING: Ignoring `{flag}` libtest compatibility option");
        }
        SqltestCliRequest {
            options: self.runner,
            list: self.libtest.list,
        }
    }
}

impl LibtestCompatibilityOptions {
    fn ignored_flag_names(&self) -> Vec<&'static str> {
        let mut flags = Vec::new();
        if self.format.is_some() {
            flags.push("--format");
        }
        if self.z_options.is_some() {
            flags.push("-Z");
        }
        if self.show_output {
            flags.push("--show-output");
        }
        if self.ignored {
            flags.push("--ignored");
        }
        if self.nocapture {
            flags.push("--nocapture");
        }
        flags
    }
}

fn parse_timeout(value: &str) -> std::result::Result<Duration, &'static str> {
    const INVALID_TIMEOUT: &str = "timeout must be a positive finite number of seconds";

    let seconds: f64 = value.parse().map_err(|_| INVALID_TIMEOUT)?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(INVALID_TIMEOUT);
    }
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| "timeout exceeds the supported duration")
}

impl Options {
    pub fn validate_mode(&self) -> Result<()> {
        let external_modes: Vec<&str> = [
            self.substrait.then_some("--substrait"),
            self.trino.then_some("--trino"),
            self.duckdb.then_some("--duckdb"),
        ]
        .into_iter()
        .flatten()
        .collect();
        if external_modes.len() > 1 {
            return Err(DataFusionError::Execution(format!(
                "{} cannot be combined with {}",
                external_modes[0], external_modes[1]
            )));
        }
        if self.complete && (self.substrait || self.duckdb) {
            let mode = if self.substrait {
                "--substrait"
            } else {
                "--duckdb"
            };
            return Err(DataFusionError::Execution(format!(
                "{mode} cannot be combined with --complete"
            )));
        }
        if self.substrait
            && self
                .filters
                .iter()
                .any(|filter| discovery::substrait_incompatible_filter(filter))
        {
            return Err(DataFusionError::Execution(
                "--substrait runs only DataFusion SQL logic execution tests. Filters for \
                 .srt, source_snapshots, explain, compatibility, and benchmarks are \
                 incompatible."
                    .to_string(),
            ));
        }
        #[cfg(not(feature = "substrait"))]
        if self.substrait {
            return Err(DataFusionError::Execution(
                "--substrait requires match-recognize-test-utils feature `substrait`"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Convert engine flags to MatchRecognizeConfig
    pub fn to_mr_config(&self) -> MatchRecognizeConfig {
        self.engine_flags.to_mr_config()
    }
}

#[cfg(test)]
mod tests {
    use super::{DataFusionEngineFlag, DataFusionEngineFlags, SqltestCliOptions};
    use clap::{CommandFactory, Parser};
    use std::time::Duration;

    #[test]
    fn from_flags_updates_struct_and_sorted_names() {
        let flags = DataFusionEngineFlags::from_flags([
            DataFusionEngineFlag::NoStatsPruning,
            DataFusionEngineFlag::NoPopt,
            DataFusionEngineFlag::NoHashGroupedOrdering,
            DataFusionEngineFlag::NoPreSortPartitionPruning,
        ]);
        assert!(flags.no_popt);
        assert!(flags.no_stats_pruning);
        assert!(flags.no_hash_grouped_ordering);
        assert!(flags.no_pre_sort_partition_pruning);
        assert_eq!(
            flags.to_sorted_vec(),
            vec![
                "without-hash-grouped-ordering",
                "without-pattern-optimizer",
                "without-pre-sort-partition-pruning",
                "without-statistics-pruning",
            ]
        );
        let config = flags.to_mr_config();
        assert!(config.diagnostics.disable_pattern_optimizer);
        assert!(config.diagnostics.disable_statistics_absence_pruning);
        assert!(config.diagnostics.disable_hash_grouped_ordering);
        assert!(config.diagnostics.disable_pre_sort_partition_pruning);
    }

    #[test]
    fn pre_sort_partition_pruning_display_respects_optimizer_dependencies() {
        let label = "Pre-sort partition pruning";
        assert!(
            DataFusionEngineFlags::default()
                .mechanism_display_states()
                .contains(&(label, true))
        );
        for flag in [
            DataFusionEngineFlag::NoPreSortPartitionPruning,
            DataFusionEngineFlag::NoPopt,
            DataFusionEngineFlag::NoHashGroupedOrdering,
        ] {
            let flags = DataFusionEngineFlags::from_flags([flag]);
            assert!(
                flags.mechanism_display_states().contains(&(label, false)),
                "{flag:?}"
            );
        }
    }

    #[test]
    fn sqltest_help_and_parser_use_registry_vocabulary() {
        let help = SqltestCliOptions::command().render_long_help().to_string();
        assert!(help.contains("--without-compact-paths"));
        assert!(help.contains("--without-statistics-pruning"));
        assert!(help.contains("--accumulator-backend"));
        assert!(help.contains("--sequential"));
        assert!(!help.contains("--physical-halo"));
        assert!(!help.contains("--no-cpath"));
        assert!(!help.contains("--no-vmagg"));

        let canonical = SqltestCliOptions::try_parse_from([
            "sqltests",
            "--without-compact-paths",
            "--without-statistics-pruning",
            "--accumulator-backend",
            "--exact-numerics",
        ])
        .unwrap()
        .into_request()
        .options;
        assert!(canonical.engine_flags.no_cpath);
        assert!(canonical.engine_flags.no_stats_pruning);
        assert!(canonical.engine_flags.no_vmagg);
        assert!(canonical.exact_numerics);

        assert!(
            SqltestCliOptions::try_parse_from(["sqltests", "--no-cpath", "--no-vmagg"])
                .is_err()
        );
    }

    #[test]
    fn standalone_sqltests_requires_positive_worker_count() {
        let error = SqltestCliOptions::try_parse_from(["sqltests", "--test-threads=0"])
            .unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        assert!(error.to_string().contains("--test-threads"));

        let request = SqltestCliOptions::try_parse_from(["sqltests", "--test-threads=2"])
            .unwrap()
            .into_request();
        assert_eq!(request.options.test_threads.get(), 2);
    }

    #[test]
    fn standalone_sqltests_parses_timeout_as_duration() {
        for (timeout, message) in [
            ("NaN", "positive finite"),
            ("inf", "positive finite"),
            ("-inf", "positive finite"),
            ("-1", "positive finite"),
            ("0", "positive finite"),
            ("abc", "positive finite"),
            ("1e30", "exceeds the supported duration"),
        ] {
            let argument = format!("--timeout={timeout}");
            let error =
                SqltestCliOptions::try_parse_from(["sqltests", argument.as_str()])
                    .unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
            assert!(error.to_string().contains(message), "{timeout}: {error}");
        }
        for (timeout, expected) in [
            ("1e-12", Duration::ZERO),
            ("0.001", Duration::from_millis(1)),
            ("1", Duration::from_secs(1)),
            ("300", Duration::from_secs(300)),
        ] {
            let argument = format!("--timeout={timeout}");
            let options =
                SqltestCliOptions::try_parse_from(["sqltests", argument.as_str()])
                    .unwrap()
                    .into_request()
                    .options;
            assert_eq!(options.timeout, expected);
        }
        let default = SqltestCliOptions::try_parse_from(["sqltests"])
            .unwrap()
            .into_request()
            .options;
        assert_eq!(default.timeout, Duration::from_secs(300));
    }

    #[test]
    fn substrait_selector_validation_uses_suite_relative_paths() {
        let options = |selector| {
            SqltestCliOptions::try_parse_from(["sqltests", "--substrait", selector])
                .unwrap()
                .into_request()
                .options
        };
        let checkout = std::env::current_dir()
            .unwrap()
            .join("tmp/explain-checkout/match-recognize-testing-e2e/test_files");
        let execution = checkout.join("execution/synthetic/smoke/core_clauses.slt");
        let result = options(execution.to_str().unwrap()).validate_mode();
        #[cfg(feature = "substrait")]
        result.unwrap();
        #[cfg(not(feature = "substrait"))]
        assert!(result.unwrap_err().to_string().contains("requires"));

        let explain = checkout.join("explain/synthetic/core_clauses.slt");
        for selector in [
            ".srt",
            "snapshot.srt:12",
            "explain/",
            "./explain/synthetic",
            "source_snapshots::smoke",
            "compatibility",
            "benchmarks/",
            explain.to_str().unwrap(),
        ] {
            let error = options(selector).validate_mode().unwrap_err();
            assert!(
                error.to_string().contains("incompatible"),
                "{selector}: {error}"
            );
        }
    }

    #[test]
    fn duckdb_mode_rejects_incompatible_engine_and_complete_combinations() {
        for (args, expected) in [
            (
                &["sqltests", "--duckdb", "--trino"][..],
                "--trino cannot be combined with --duckdb",
            ),
            (
                &["sqltests", "--duckdb", "--substrait"][..],
                "--substrait cannot be combined with --duckdb",
            ),
            (
                &["sqltests", "--duckdb", "--complete", "compatibility"][..],
                "--duckdb cannot be combined with --complete",
            ),
        ] {
            let options = SqltestCliOptions::try_parse_from(args)
                .unwrap()
                .into_request()
                .options;
            let error = options.validate_mode().unwrap_err().to_string();
            assert!(error.contains(expected), "{args:?}: {error}");
        }
    }

    #[test]
    fn libtest_compatibility_flags_stop_at_cli_adapter() {
        let cli = SqltestCliOptions::try_parse_from([
            "sqltests",
            "--format",
            "pretty",
            "-Z",
            "unstable-options",
            "--show-output",
            "--ignored",
            "--nocapture",
            "--list",
            "source_snapshots",
        ])
        .unwrap();

        assert_eq!(
            cli.libtest.ignored_flag_names(),
            vec![
                "--format",
                "-Z",
                "--show-output",
                "--ignored",
                "--nocapture"
            ]
        );
        let request = cli.into_request();
        assert!(request.list);
        assert_eq!(request.options.filters, vec!["source_snapshots"]);
    }
}
