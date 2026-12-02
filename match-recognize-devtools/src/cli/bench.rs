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

//! Repeated query measurement across selected engines.

use crate::cli::engines::{CoreEngine, DataFusionEngine, Engine};
use crate::cli::presort::PresortSession;
use crate::cli::results::{
    AutoControlSummaryRow, BenchmarkInvocation, BenchmarkResults, QueryResult,
    benchmark_diagnostic_string, escape_profile_selector, file_sha256, format_duration,
    print_auto_control_summary, print_results, sha256_hex,
};
use crate::cli::setup::{
    SubcommandSetup, condition_skip_reason, execute_setup_statement,
};
use crate::cli::shared::output::prepare_output_parent;
use crate::cli::shared::{
    BenchmarkQuery, BenchmarkSuite, BenchmarkSuiteSelection, BenchmarkTierFilter,
    DiagnosticControl, QueryCommand, QueryResolutionOptions, QuerySource,
    builtin_queries, resolve_queries_with_options, sanitize_display_label,
};
use crate::cli::{CommonArgs, EngineArgs};
use anyhow::{Context, Result};
use clap::Parser;
use match_recognize_test_utils::trino_support::TrinoArgs;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

fn current_executable_identity() -> Result<&'static (PathBuf, String)> {
    static IDENTITY: OnceLock<(PathBuf, String)> = OnceLock::new();
    if let Some(identity) = IDENTITY.get() {
        return Ok(identity);
    }
    // Cache successful identity reads only; filesystem failures remain retryable.
    let path = std::env::current_exe()?;
    let sha256 = file_sha256(&path)?;
    Ok(IDENTITY.get_or_init(|| (path, sha256)))
}

fn benchmark_invocation(
    common: &CommonArgs,
    args: &BenchArgs,
) -> Result<BenchmarkInvocation> {
    let (executable_path, executable_sha256) = current_executable_identity()?;
    let source_checkout_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("devtools is a workspace member")
        .to_path_buf();
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(&source_checkout_path)
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
    };
    Ok(BenchmarkInvocation {
        source_revision: git(&["rev-parse", "HEAD"]).map(|value| value.trim().to_owned()),
        source_dirty: git(&["status", "--porcelain"]).map(|value| !value.is_empty()),
        source_checkout_path,
        executable_path: executable_path.clone(),
        executable_sha256: executable_sha256.clone(),
        command: std::env::args_os()
            .map(|argument| benchmark_diagnostic_string(&argument))
            .collect(),
        dataset: common.dataset.dir_name().to_owned(),
        scale_factor: common.scale_factor,
        partitions: common.partitions_or_default(),
        requested_batch_size: common.batch_size,
        timeout_seconds: common.timeout,
        iterations: args.iterations,
        suite: Some(args.effective_suite().name().to_owned()),
        tier: Some(args.tier.name().to_owned()),
        counterbalanced: Some(args.counterbalanced),
        presorted: Some(args.presorted),
        auto_control: Some(args.auto_control),
    })
}

/// Results returned from a benchmark run
#[derive(Debug, Clone, Default)]
pub struct BenchRunResults {
    /// Results keyed by engine display name
    pub results: HashMap<String, BenchmarkResults>,
}

#[derive(Parser, Debug, PartialEq)]
pub struct BenchArgs {
    /// List built-in benchmark queries (defaults to `--suite all`) and exit
    #[arg(short = 'l', long)]
    pub list: bool,

    /// Number of iterations per query (minimum 1)
    #[arg(
        short = 'n',
        long,
        default_value = "3",
        value_parser = parse_positive_usize
    )]
    pub iterations: usize,

    /// Base path for JSON results. The filename includes the engine and canonical profile.
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Built-in benchmark suite to run or list [default: core, or all with --list]
    #[arg(long, value_enum)]
    pub suite: Option<BenchmarkSuiteSelection>,

    /// Cross-engine compatibility tier filter: all, portable, trino-portable, or duckdb-portable
    #[arg(long, value_enum, default_value = "all")]
    pub tier: BenchmarkTierFilter,

    /// Automatically pair each diagnostic query with its declared DIAGNOSTIC_CONTROL profile
    #[arg(long)]
    pub auto_control: bool,

    /// Alternate engine execution order across iterations (AB/BA) for multi-engine runs
    #[arg(long)]
    pub counterbalanced: bool,

    /// Materialize and register physically pre-sorted input tables to isolate matcher cost
    #[arg(long)]
    pub presorted: bool,

    /// Query selector(s) or SQL input (alias: `--queries`).
    /// Use numbers (e.g. 5, 1,3,5, 15-27) or named IDs (e.g. C01,C07, D05-D07).
    /// Also accepts file paths, '-' for stdin, or inline SQL.
    /// Without a selector, runs the selected `--suite` (default: `core`).
    #[arg(short, long, visible_alias = "queries")]
    pub query: Option<Vec<String>>,

    #[command(flatten)]
    pub engine_args: EngineArgs,
}

impl BenchArgs {
    pub fn effective_suite(&self) -> BenchmarkSuiteSelection {
        self.suite.unwrap_or(if self.list {
            BenchmarkSuiteSelection::All
        } else {
            BenchmarkSuiteSelection::Core
        })
    }
}

fn print_builtin_queries(args: &BenchArgs, common: &CommonArgs) -> Result<()> {
    let suite = args.effective_suite();
    let queries = builtin_queries(common.dataset)?;
    let filtered: Vec<_> = queries
        .iter()
        .enumerate()
        .filter(|(_, query)| suite.matches(query.suite) && args.tier.matches(query.tier))
        .collect();

    println!(
        "Built-in {} Benchmark Queries (suite={}, tier={})",
        common.dataset.label(),
        suite.name(),
        args.tier.name()
    );
    println!("============================================================\n");

    let show_controls = filtered
        .iter()
        .any(|(_, query)| query.suite == BenchmarkSuite::Diagnostic);

    if show_controls {
        println!(
            "{:<5} {:<11} {:<24} {:<15} {:<42} Name",
            "ID", "Suite", "Group", "Tier", "Control"
        );
        println!(
            "{:-<5} {:-<11} {:-<24} {:-<15} {:-<42} {:-<40}",
            "", "", "", "", "", ""
        );
    } else {
        println!(
            "{:<5} {:<11} {:<24} {:<15} Name",
            "ID", "Suite", "Group", "Tier"
        );
        println!("{:-<5} {:-<11} {:-<24} {:-<15} {:-<48}", "", "", "", "", "");
    }

    for (index, query) in filtered {
        let id = query.display_id(index + 1);
        let group = query.group.as_deref().unwrap_or("-");
        if show_controls {
            let control = query
                .diagnostic_control
                .as_ref()
                .map(|c| c.canonical_selector())
                .unwrap_or_else(|| "-".to_string());
            println!(
                "{id:<5} {:<11} {:<24} {:<15} {:<42} {}",
                query.suite.name(),
                group,
                query.tier.name(),
                control,
                query.name
            );
        } else {
            println!(
                "{id:<5} {:<11} {:<24} {:<15} {}",
                query.suite.name(),
                group,
                query.tier.name(),
                query.name
            );
        }
    }

    println!(
        "\nUse '-q <ID>' (e.g. '-q C01,C07', '-q D05-D07', or '-q 1-4') with bench, explain, or run."
    );
    println!(
        "Bench defaults to '--suite core'. Use '--suite diagnostic' for diagnostics, or '--suite all' for every suite."
    );
    Ok(())
}

fn parse_positive_usize(value: &str) -> Result<usize, String> {
    let value = value
        .parse::<usize>()
        .map_err(|_| format!("'{value}' is not a valid positive integer"))?;
    if value == 0 {
        return Err("value must be greater than 0".to_string());
    }
    Ok(value)
}

fn benchmark_output_path(
    output_path: &Path,
    engine_name: &str,
    profile_selector: &str,
) -> Result<PathBuf> {
    const MAX_FILENAME_BYTES: usize = 255;

    let stem = output_path.file_stem().with_context(|| {
        format!(
            "Benchmark output path must include a file name: {}",
            output_path.display()
        )
    })?;
    let mut file_name = stem.to_os_string();
    let engine = sanitize_display_label(engine_name);
    // Escape uppercase selector bytes so case-insensitive filesystems can
    // distinguish valid labels such as `Run` and `run`.
    let profile = escape_profile_selector(profile_selector, false);
    file_name.push(format!("_{engine}_{profile}.json"));
    if file_name.as_encoded_bytes().len() > MAX_FILENAME_BYTES {
        // Include the whole generated filename in the digest. The marker cannot
        // occur in an escaped profile or sanitized engine label.
        let digest = sha256_hex(Sha256::new_with_prefix(file_name.as_encoded_bytes()));
        let suffix = format!("_~sha256-{digest}.json");
        let stem = if stem.as_encoded_bytes().len() > MAX_FILENAME_BYTES - suffix.len() {
            OsStr::new("results")
        } else {
            stem
        };
        file_name = stem.to_os_string();
        file_name.push(suffix);
    }
    Ok(output_path.with_file_name(file_name))
}

/// Result of running benchmark iterations for a single query
#[derive(Default)]
struct BenchIterationSamples {
    times: Vec<Duration>,
    row_count: Option<usize>,
}

impl BenchIterationSamples {
    fn query_result(self, query: &BenchmarkQuery, elapsed: Duration) -> QueryResult {
        let mut result = QueryResult::new(elapsed)
            .with_query_name(Some(&query.name))
            .with_iteration_times(self.times);
        result.row_count = self.row_count;
        if matches!(query.source, QuerySource::BenchmarkFile(_))
            || query.id.is_some()
            || query.group.is_some()
            || query.diagnostic_control.is_some()
        {
            result.query_id = query.id.clone();
            result.suite = Some(query.suite.name().to_string());
            result.group = query.group.clone();
            result.tier = Some(query.tier.name().to_string());
            result.diagnostic_target = query.diagnostic_target.clone();
            result.diagnostic_control = query
                .diagnostic_control
                .as_deref()
                .map(DiagnosticControl::canonical_selector);
        }
        result.query_sql = Some(query.sql.clone());
        result
    }
}

enum SingleIterationOutcome {
    Success { elapsed: Duration, row_count: usize },
    Timeout,
    Error(anyhow::Error),
}

/// Run a single measured benchmark iteration and record its sample.
async fn run_single_benchmark_iteration(
    engine: &Engine,
    query: &BenchmarkQuery,
    iteration: usize,
    query_timeout: Duration,
    samples: &mut BenchIterationSamples,
) -> SingleIterationOutcome {
    let measured_result = engine
        .execute_query(
            &query.sql,
            crate::cli::engines::OutputFormat::Benchmark,
            Some(&query.name),
            Some(query_timeout),
        )
        .await;
    if measured_result.as_ref().is_ok_and(QueryResult::is_timeout) {
        return SingleIterationOutcome::Timeout;
    }
    match measured_result {
        Ok(result) => {
            if let Some(error) = result.error {
                return SingleIterationOutcome::Error(anyhow::anyhow!(error));
            }
            let row_count = result.row_count.unwrap_or(0);
            if let Some(previous_row_count) = samples.row_count
                && row_count != previous_row_count
            {
                let error = anyhow::anyhow!(
                    "benchmark {} changed row count from {previous_row_count} to {row_count} at iteration {}",
                    query.name,
                    iteration + 1
                );
                return SingleIterationOutcome::Error(error);
            }
            samples.times.push(result.elapsed);
            samples.row_count = Some(row_count);
            SingleIterationOutcome::Success {
                elapsed: result.elapsed,
                row_count,
            }
        }
        Err(e) => SingleIterationOutcome::Error(e),
    }
}

enum EngineIterationState {
    Active,
    TimedOut,
    Failed(anyhow::Error),
}

struct BenchmarkGroupOutcome {
    trino_retired: bool,
    failures: Vec<(String, anyhow::Error)>,
}

async fn run_benchmark_group(
    initialized_engines: &[(String, Engine)],
    group: &[usize],
    query: &BenchmarkQuery,
    iterations: usize,
    query_timeout: Duration,
    counterbalanced: bool,
    mut record_result: impl FnMut(usize, &str, QueryResult),
) -> BenchmarkGroupOutcome {
    let mut engines = Vec::with_capacity(group.len());
    for &eng_idx in group {
        let (engine_name, engine) = &initialized_engines[eng_idx];
        if let Some(reason) =
            condition_skip_reason(&query.conditions, engine.engine_name())
        {
            println!("  [{engine_name}]");
            println!("    Skipped via {reason}.\n");
            continue;
        }
        if !counterbalanced {
            print!("  [{engine_name}]");
            use std::io::Write;
            std::io::stdout().flush().ok();
            println!();
        }
        let prefix = if counterbalanced {
            format!("  [{engine_name}] ")
        } else {
            String::from("    ")
        };
        engines.push((
            eng_idx,
            prefix,
            BenchIterationSamples::default(),
            EngineIterationState::Active,
        ));
    }
    if engines.is_empty() {
        return BenchmarkGroupOutcome {
            trino_retired: false,
            failures: Vec::new(),
        };
    }

    let mut trino_retired = false;
    'iterations: for iteration in 0..iterations {
        let mut any_active = false;
        for slot in 0..engines.len() {
            let slot = if iteration.is_multiple_of(2) {
                slot
            } else {
                engines.len() - 1 - slot
            };
            let (eng_idx, prefix, samples, state) = &mut engines[slot];
            if !matches!(state, EngineIterationState::Active) {
                continue;
            }
            let (_, engine) = &initialized_engines[*eng_idx];
            match run_single_benchmark_iteration(
                engine,
                query,
                iteration,
                query_timeout,
                samples,
            )
            .await
            {
                SingleIterationOutcome::Success { elapsed, row_count } => {
                    any_active = true;
                    println!(
                        "{prefix}Iteration {}: {:.2} ms ({} rows)",
                        iteration + 1,
                        format_duration(elapsed),
                        row_count
                    );
                }
                SingleIterationOutcome::Timeout => {
                    println!(
                        "{prefix}Iteration {} timed out after {}s; skipping remaining iterations.",
                        iteration + 1,
                        query_timeout.as_secs()
                    );
                    *state = EngineIterationState::TimedOut;
                    if counterbalanced {
                        trino_retired |= engine.requires_trino_retirement();
                    }
                    if !counterbalanced || trino_retired {
                        break 'iterations;
                    }
                }
                SingleIterationOutcome::Error(e) => {
                    if counterbalanced {
                        println!(
                            "{prefix}Iteration {} failed: {e}; skipping remaining iterations.",
                            iteration + 1
                        );
                    } else {
                        println!("{prefix}Error: {e}\n");
                    }
                    *state = EngineIterationState::Failed(e);
                    if counterbalanced {
                        trino_retired |= engine.requires_trino_retirement();
                    }
                    if !counterbalanced || trino_retired {
                        break 'iterations;
                    }
                }
            }
        }
        if !any_active {
            break;
        }
    }

    let mut failures = Vec::new();
    for (eng_idx, prefix, samples, state) in engines {
        let (engine_name, engine) = &initialized_engines[eng_idx];
        match state {
            EngineIterationState::Failed(error) => {
                if counterbalanced {
                    println!("  [{engine_name}] Error: {error}\n");
                }
                let result = samples
                    .query_result(query, Duration::ZERO)
                    .with_error(error.to_string());
                record_result(eng_idx, engine_name, result);
                if !counterbalanced && engine.requires_trino_retirement() {
                    trino_retired = true;
                }
                failures.push((engine_name.clone(), error));
            }
            EngineIterationState::TimedOut => {
                println!("{prefix}Timed out after {}s.\n", query_timeout.as_secs());
                record_result(
                    eng_idx,
                    engine_name,
                    samples.query_result(query, Duration::MAX),
                );
                if !counterbalanced && engine.requires_trino_retirement() {
                    trino_retired = true;
                }
            }
            EngineIterationState::Active => {
                if samples.times.is_empty() {
                    if !counterbalanced {
                        println!("    No successful iterations.\n");
                    }
                    continue;
                }
                let (min, median, max) = summarize_samples(&samples.times);
                if counterbalanced {
                    println!("  [{engine_name}] Summary:");
                }
                println!("    Samples: {}", samples.times.len());
                println!("    Min: {:.2} ms", format_duration(min));
                println!("    Median: {median:.2} ms");
                println!("    Max: {:.2} ms\n", format_duration(max));
                record_result(eng_idx, engine_name, samples.query_result(query, min));
                if !counterbalanced && engine.requires_trino_retirement() {
                    trino_retired = true;
                }
            }
        }
    }
    BenchmarkGroupOutcome {
        trino_retired,
        failures,
    }
}

fn summarize_query_failures(
    failures: Vec<(String, String, anyhow::Error)>,
) -> anyhow::Error {
    let count = failures.len();
    let (query_name, engine_name, error) = failures
        .into_iter()
        .next()
        .expect("summarize_query_failures requires at least one failure");
    if count == 1 {
        error.context(format!(
            "Benchmark query '{query_name}' failed on engine '{engine_name}'"
        ))
    } else {
        error.context(format!(
            "{count} benchmark query executions failed (first failure: '{query_name}' on engine '{engine_name}')"
        ))
    }
}

fn summarize_samples(times: &[Duration]) -> (Duration, f64, Duration) {
    let mut sorted = times.to_vec();
    sorted.sort_unstable();
    let min = sorted[0];
    let middle = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        (format_duration(sorted[middle - 1]) + format_duration(sorted[middle])) / 2.0
    } else {
        format_duration(sorted[middle])
    };
    (min, median, *sorted.last().unwrap())
}

fn collect_unique_diagnostic_controls(
    commands: &[QueryCommand],
) -> Vec<DiagnosticControl> {
    let mut controls = Vec::new();
    for query in commands.iter().filter_map(QueryCommand::as_query) {
        if let Some(control) = query.diagnostic_control.as_deref()
            && !controls.contains(control)
        {
            controls.push(control.clone());
        }
    }
    controls
}

fn validate_auto_control_request(
    args: &BenchArgs,
    setup: &SubcommandSetup,
    commands: &[QueryCommand],
) -> Result<Vec<DiagnosticControl>> {
    if !args.auto_control {
        return Ok(Vec::new());
    }
    if args.engine_args.has_explicit_selection() {
        let specs = setup.engine_specs();
        let all_default_df = specs.len() == 1
            && specs[0].core == CoreEngine::DataFusion
            && !specs[0].flags.any_set();
        anyhow::ensure!(
            all_default_df,
            "--auto-control pairs default DataFusion against each diagnostic's declared DIAGNOSTIC_CONTROL; omit -e or use -e default"
        );
    }
    let controls = collect_unique_diagnostic_controls(commands);
    anyhow::ensure!(
        !controls.is_empty(),
        "--auto-control requires at least one selected query with DIAGNOSTIC_CONTROL metadata (pass --suite diagnostic or select diagnostic IDs with -q)"
    );
    let baseline = &setup.engine_specs()[0];
    let mut selectors =
        HashMap::from([(baseline.display_name(), baseline.to_profile_selector())]);
    for control in &controls {
        let name = control.display_name();
        let selector = control.canonical_selector();
        if let Some(previous) = selectors.get(&name) {
            anyhow::ensure!(
                previous == &selector,
                "--auto-control selectors '{previous}' and '{selector}' share display name '{name}'"
            );
        } else {
            selectors.insert(name, selector);
        }
    }
    Ok(controls)
}

enum BenchmarkCompletion {
    Complete,
    StoppedAfterTrinoTimeout,
}

fn save_results(
    output: Option<&Path>,
    results: &HashMap<String, BenchmarkResults>,
    completion: &Result<BenchmarkCompletion>,
) -> Result<()> {
    if let Some(output) = output {
        let save_empty = matches!(completion, Ok(BenchmarkCompletion::Complete));
        for (engine_name, results) in results {
            if !save_empty && results.queries.is_empty() {
                continue;
            }
            let path = benchmark_output_path(
                output,
                engine_name,
                &results.metadata.profile_selector,
            )?;
            println!("Saving {} results to: {}", engine_name, path.display());
            results.save_json(&path)?;
        }
    }
    Ok(())
}

pub(super) async fn run_with_invocation(
    args: BenchArgs,
    common: CommonArgs,
    trino_args: TrinoArgs,
    capture_invocation: bool,
) -> Result<BenchRunResults> {
    if args.list {
        print_builtin_queries(&args, &common)?;
        return Ok(BenchRunResults::default());
    }

    let overall_start = Instant::now();

    println!("MATCH_RECOGNIZE Benchmarks");
    println!("==========================\n");

    let queries = resolve_queries_with_options(
        &args.query,
        QueryResolutionOptions {
            dataset: common.dataset,
            suite: args.effective_suite(),
            tier: args.tier,
            ..QueryResolutionOptions::default()
        },
    )?;
    let mut setup = SubcommandSetup::new(&args.engine_args, &common, &trino_args)?;
    if args.presorted {
        PresortSession::validate_engines(setup.engine_specs())?;
    }
    let auto_controls = validate_auto_control_request(&args, &setup, &queries.commands)?;

    if let Some(output) = &args.output {
        let output_paths: Vec<PathBuf> = setup
            .engine_specs()
            .iter()
            .map(|spec| {
                benchmark_output_path(
                    output,
                    &spec.display_name(),
                    &spec.to_profile_selector(),
                )
            })
            .chain(auto_controls.iter().map(|control| {
                benchmark_output_path(
                    output,
                    &control.display_name(),
                    &control.canonical_selector(),
                )
            }))
            .collect::<Result<_>>()?;
        prepare_output_parent(output)?;
        for path in &output_paths {
            queries.validate_output_path(path)?;
        }
    }
    let commands = queries.commands;
    let query_count = commands.iter().filter(|command| command.is_query()).count();
    let invocation = if capture_invocation {
        Some(benchmark_invocation(&common, &args)?)
    } else {
        None
    };

    let result = async {
        setup.initialize().await?;
        let prefix = format!("match_recognize_{}", common.dataset.dir_name());
        let mut all_results = setup.results_by_engine(&prefix);

        // Initialize any additional control engines required by `--auto-control`.
        let mut control_engine_indices: HashMap<String, usize> = HashMap::new();
        for control in &auto_controls {
            let display_name = control.display_name();
            let selector = control.canonical_selector();
            if let Some(existing) = setup
                .initialized_engines
                .iter()
                .position(|(name, _)| name == &display_name)
            {
                control_engine_indices.insert(selector, existing);
                continue;
            }
            println!("Setting up control {display_name}...");
            let (mut engine, ctx) = match control {
                DiagnosticControl::EngineProfile(spec) => (
                    setup.context().create_engine_from_spec(spec)?,
                    setup.context().clone(),
                ),
                DiagnosticControl::MemoryLimit(limit) => {
                    let mut ctx = setup.context().clone();
                    ctx.memory_pool = limit.create_pool();
                    (
                        Engine::DataFusion(DataFusionEngine::with_config(
                            Default::default(),
                        )),
                        ctx,
                    )
                }
            };
            engine.setup(&ctx).await?;
            let version = engine.version().map(str::to_owned);
            let idx = setup.initialized_engines.len();
            setup.initialized_engines.push((display_name.clone(), engine));
            control_engine_indices.insert(selector.clone(), idx);
            let mut benchmark = BenchmarkResults::new(&prefix, selector);
            benchmark.metadata.engine_version = version;
            all_results.insert(display_name, benchmark);
        }

        setup.print_engines();

        let mut mode_notes = Vec::new();
        if args.counterbalanced {
            mode_notes.push("counterbalanced AB/BA");
        }
        if args.presorted {
            mode_notes.push("presorted");
        }
        let mode_note = if mode_notes.is_empty() {
            String::new()
        } else {
            format!(" [{}]", mode_notes.join(", "))
        };
        println!(
            "Running {} query(ies) with {} iteration(s) each{mode_note}\n",
            query_count, args.iterations
        );
        let mut presort_session = args
            .presorted
            .then(|| PresortSession::new(common.dataset, common.scale_factor));
        let query_timeout = setup.context().query_timeout;
        let engine_order = setup.engine_order.clone();
        for results in all_results.values_mut() {
            results.metadata.invocation = invocation.clone();
        }

        let mut auto_control_rows: Vec<AutoControlSummaryRow> = Vec::new();
        let mut query_failures: Vec<(String, String, anyhow::Error)> = Vec::new();
        let mut command_result = Ok(BenchmarkCompletion::Complete);
        'commands: for command in &commands {
            let query = match command {
                QueryCommand::Statement(statement) => {
                    if let Err(error) = execute_setup_statement(
                        statement,
                        &setup.initialized_engines,
                        query_timeout,
                    )
                    .await
                    {
                        command_result = Err(error);
                        break 'commands;
                    }
                    continue;
                }
                QueryCommand::Query(query) => query,
            };
            println!("Running: {}", query.name);
            println!("{}", "=".repeat(60));

            if let Some(session) = presort_session.as_mut()
                && let Err(error) = session
                    .apply(query.presort.as_deref(), &mut setup.initialized_engines)
                    .await
            {
                command_result = Err(error);
                break 'commands;
            }

            let active_indices: Vec<usize> = if args.auto_control {
                let mut indices = vec![0usize];
                if let Some(control) = &query.diagnostic_control
                    && let Some(&ctrl_idx) =
                        control_engine_indices.get(&control.canonical_selector())
                    && ctrl_idx != 0
                {
                    indices.push(ctrl_idx);
                }
                indices
            } else {
                (0..setup.initialized_engines.len()).collect()
            };

            let mut query_recorded: HashMap<usize, QueryResult> = HashMap::new();
            let mut trino_retired = false;

            let mut record_result = |eng_idx, engine_name: &str, qr: QueryResult| {
                if let Some(res) = all_results.get_mut(engine_name) {
                    res.queries.push(qr.clone());
                }
                query_recorded.insert(eng_idx, qr);
            };

            let counterbalanced = args.counterbalanced && active_indices.len() >= 2;
            let group_size = if counterbalanced { active_indices.len() } else { 1 };
            // Run every iteration for each sequential engine, or alternate the
            // order of the whole group on successive counterbalanced iterations.
            for group in active_indices.chunks(group_size) {
                let outcome = run_benchmark_group(
                    &setup.initialized_engines,
                    group,
                    query,
                    args.iterations,
                    query_timeout,
                    counterbalanced,
                    &mut record_result,
                )
                .await;
                for (engine_name, error) in outcome.failures {
                    query_failures.push((query.name.clone(), engine_name, error));
                }
                if outcome.trino_retired {
                    trino_retired = true;
                    break;
                }
            }

            // Warn immediately if multiple engines disagreed on row count.
            let mut baseline_rows: Option<(&str, usize)> = None;
            for &eng_idx in &active_indices {
                if let Some(qr) = query_recorded.get(&eng_idx)
                    && qr.is_success()
                    && let Some(rows) = qr.row_count
                {
                    let eng_name = setup.initialized_engines[eng_idx].0.as_str();
                    if let Some((first_name, first_rows)) = baseline_rows {
                        if rows != first_rows {
                            eprintln!(
                                "  WARNING: row-count mismatch on '{}': {first_name}={first_rows} vs {eng_name}={rows} (marked INVALID in ratios)",
                                query.name
                            );
                        }
                    } else {
                        baseline_rows = Some((eng_name, rows));
                    }
                }
            }

            if args.auto_control
                && let Some(control) = &query.diagnostic_control
            {
                let ctrl_idx = control_engine_indices
                    .get(&control.canonical_selector())
                    .copied();
                auto_control_rows.push(AutoControlSummaryRow {
                    query_name: query.name.clone(),
                    target: query
                        .diagnostic_target
                        .clone()
                        .unwrap_or_else(|| "-".to_string()),
                    control_label: control.canonical_selector(),
                    default_result: query_recorded.get(&0).cloned(),
                    control_result: ctrl_idx.and_then(|idx| query_recorded.get(&idx).cloned()),
                });
            }

            if trino_retired {
                eprintln!(
                    "Remaining queries were not run after the Trino timeout; rerun them with a fresh server"
                );
                command_result = Ok(BenchmarkCompletion::StoppedAfterTrinoTimeout);
                break 'commands;
            }
        }

        if command_result.is_ok() {
            if args.auto_control {
                print_auto_control_summary(&auto_control_rows);
            } else {
                print_results(&all_results, &engine_order, "Benchmark Comparison");
            }
            if !query_failures.is_empty() {
                command_result = Err(summarize_query_failures(query_failures));
            }
        }

        // Keep each engine's existing output if execution stopped before recording its results.
        if let Err(save_error) = save_results(
            args.output.as_deref(),
            &all_results,
            &command_result,
        ) {
            command_result = Err(match command_result {
                Ok(_) => save_error,
                Err(error) => {
                    error.context(format!("Saving benchmark results also failed: {save_error:#}"))
                }
            });
        }
        command_result?;

        println!(
            "\nBenchmark complete! (total: {:.2}s)",
            overall_start.elapsed().as_secs_f64()
        );

        Ok(BenchRunResults {
            results: all_results,
        })
    }
    .await;

    setup.finish(result).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::engines::EngineSpec;
    use crate::cli::results::result_identity;

    #[cfg(unix)]
    #[test]
    fn benchmark_json_escapes_native_paths_and_arguments() {
        use std::ffi::OsString;
        use std::os::unix::ffi::{OsStrExt, OsStringExt};

        let native_argument = OsString::from_vec(b"results-\xff.json".to_vec());
        let args = BenchArgs::try_parse_from([
            OsString::from("bench"),
            OsString::from("--output"),
            native_argument.clone(),
        ])
        .unwrap();
        let path = benchmark_output_path(
            args.output.as_deref().unwrap(),
            "DataFusion",
            "default",
        )
        .unwrap();
        assert_eq!(
            path.as_os_str().as_bytes(),
            b"results-\xff_datafusion_default.json"
        );

        let utf8_argument = "results-測.json";
        let mut results = BenchmarkResults::new("bench", "default".into());
        results.metadata.invocation = Some(BenchmarkInvocation {
            source_checkout_path: PathBuf::from(OsStr::from_bytes(b"source-\xff")),
            source_revision: None,
            source_dirty: None,
            executable_path: PathBuf::from(OsStr::from_bytes(b"bin-\xff/matchtool")),
            executable_sha256: "test-digest".into(),
            command: vec![
                benchmark_diagnostic_string(&native_argument),
                benchmark_diagnostic_string(OsStr::new(utf8_argument)),
            ],
            dataset: "tpch".into(),
            scale_factor: 0.1,
            partitions: 1,
            requested_batch_size: None,
            timeout_seconds: 1.0,
            iterations: 1,
            suite: None,
            tier: None,
            counterbalanced: None,
            presorted: None,
            auto_control: None,
        });
        let directory = tempfile::tempdir().unwrap();
        // macOS APFS rejects invalid UTF-8 filenames with EILSEQ.
        let output = if cfg!(target_os = "macos") {
            directory.path().join(utf8_argument)
        } else {
            directory.path().join(path)
        };
        results.save_json(&output).unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
        let invocation = &saved["metadata"]["invocation"];

        assert_eq!(invocation["source_checkout_path"], r#""source-\xFF""#);
        assert_eq!(invocation["executable_path"], r#""bin-\xFF/matchtool""#);
        assert_eq!(invocation["command"][0], r#""results-\xFF.json""#);
        assert_eq!(invocation["command"][1], utf8_argument);
    }

    #[tokio::test]
    async fn bench_rejects_a_derived_output_that_aliases_query_input() {
        use crate::cli::Cli;

        let directory = tempfile::tempdir().unwrap();
        let output_base = directory.path().join("results.json");
        let spec = EngineSpec::datafusion();
        let query_file = benchmark_output_path(
            &output_base,
            &spec.display_name(),
            &spec.to_profile_selector(),
        )
        .unwrap();
        std::fs::write(&query_file, "SELECT 17").unwrap();
        let error = Cli::try_parse_from([
            "mt",
            "bench",
            "-q",
            query_file.to_str().unwrap(),
            "-o",
            output_base.to_str().unwrap(),
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("would overwrite query input"),
            "{error:#}"
        );
        assert_eq!(std::fs::read_to_string(query_file).unwrap(), "SELECT 17");
    }

    #[tokio::test]
    async fn bench_list_exits_without_initializing_engines() {
        use crate::cli::Cli;

        let results = Cli::try_parse_from(["mt", "bench", "--list", "--suite", "core"])
            .unwrap()
            .run()
            .await
            .unwrap()
            .into_bench()
            .unwrap();
        assert!(results.results.is_empty());
    }

    #[tokio::test]
    async fn counterbalanced_error_continues_remaining_peers_and_iterations() {
        use datafusion::prelude::SessionContext;

        let sql = "SELECT * FROM benchmark_input";
        let commands = resolve_queries_with_options(
            &Some(vec![sql.to_owned()]),
            QueryResolutionOptions::default(),
        )
        .unwrap()
        .commands;
        let query = commands[0].as_query().unwrap();

        let ready = SessionContext::new();
        ready
            .sql("CREATE VIEW benchmark_input AS SELECT 1")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let engines: [(String, Engine); 3] = [
            (
                "A".into(),
                Engine::DataFusion(DataFusionEngine::with_context(ready.clone())),
            ),
            (
                "B".into(),
                Engine::DataFusion(DataFusionEngine::with_context(SessionContext::new())),
            ),
            (
                "C".into(),
                Engine::DataFusion(DataFusionEngine::with_context(ready)),
            ),
        ];
        let mut all_results: HashMap<_, _> = engines
            .iter()
            .map(|(name, _)| {
                (
                    name.clone(),
                    BenchmarkResults::new("suite", "default".into()),
                )
            })
            .collect();
        let outcome = run_benchmark_group(
            &engines,
            &[0, 1, 2],
            query,
            2,
            Duration::from_secs(30),
            true,
            |_, name, result| all_results.get_mut(name).unwrap().queries.push(result),
        )
        .await;

        assert!(!outcome.trino_retired);
        assert_eq!(outcome.failures.len(), 1);
        let (failed_engine, error) = &outcome.failures[0];
        assert_eq!(failed_engine, "B");
        assert!(error.to_string().contains("benchmark_input"), "{error:#}");

        for peer in ["A", "C"] {
            let completed = all_results[peer].get(&query.name).unwrap();
            assert!(completed.is_success(), "{peer}: {completed:?}");
            assert_eq!(completed.row_count, Some(1), "{peer}");
            assert_eq!(completed.iteration_times.len(), 2, "{peer}");
        }
        let failed = all_results["B"].get(&query.name).unwrap();
        assert_eq!(failed.error.as_deref(), Some(error.to_string().as_str()));
        assert!(failed.row_count.is_none());
        assert!(failed.iteration_times.is_empty());
    }

    #[tokio::test]
    async fn bench_continues_to_remaining_queries_after_a_query_error() {
        use crate::cli::Cli;

        let directory = tempfile::tempdir().unwrap();
        let failing_path = directory.path().join("q1_fail.sql");
        let passing_path = directory.path().join("q2_pass.sql");
        let output_path = directory.path().join("results.json");
        std::fs::write(&failing_path, "SELECT * FROM missing_benchmark_table").unwrap();
        std::fs::write(&passing_path, "SELECT v FROM (VALUES (1), (2)) AS t(v)").unwrap();

        let error = Cli::try_parse_from([
            "mt",
            "-s",
            "0.0001",
            "-p",
            "1",
            "bench",
            "-e",
            "default",
            "-n",
            "2",
            "-q",
            failing_path.to_str().unwrap(),
            "-q",
            passing_path.to_str().unwrap(),
            "-o",
            output_path.to_str().unwrap(),
        ])
        .unwrap()
        .run_for_terminal()
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("q1_fail.sql"),
            "error should identify failing query: {error:#}"
        );
        assert!(
            error
                .root_cause()
                .to_string()
                .contains("missing_benchmark_table"),
            "{error:#}"
        );

        let saved_path = directory.path().join("results_datafusion_default.json");
        let saved: BenchmarkResults =
            serde_json::from_slice(&std::fs::read(&saved_path).unwrap()).unwrap();
        assert_eq!(saved.queries.len(), 2);
        assert_eq!(saved.queries[0].query_name.as_deref(), Some("q1_fail.sql"));
        assert!(saved.queries[0].is_error());
        assert!(saved.queries[0].row_count.is_none());
        assert_eq!(saved.queries[1].query_name.as_deref(), Some("q2_pass.sql"));
        assert!(saved.queries[1].is_success(), "{:?}", saved.queries[1]);
        assert_eq!(saved.queries[1].row_count, Some(2));
        assert_eq!(saved.queries[1].iteration_times.len(), 2);

        let multi_error = summarize_query_failures(vec![
            (
                "q1".into(),
                "DuckDB".into(),
                anyhow::anyhow!("first failure"),
            ),
            (
                "q2".into(),
                "DuckDB".into(),
                anyhow::anyhow!("second failure"),
            ),
        ]);
        assert!(
            multi_error
                .to_string()
                .contains("2 benchmark query executions failed"),
            "{multi_error:#}"
        );
        assert_eq!(multi_error.root_cause().to_string(), "first failure");
    }

    #[test]
    fn bench_iteration_samples_emit_null_row_count_before_first_success() {
        let query = BenchmarkQuery {
            id: None,
            name: "sample.sql".into(),
            sql: "SELECT 1".into(),
            source: QuerySource::Stdin,
            conditions: Vec::new(),
            suite: Default::default(),
            group: None,
            tier: Default::default(),
            diagnostic_target: None,
            diagnostic_control: None,
            presort: None,
            is_sql_test: false,
        };

        let failed = BenchIterationSamples::default()
            .query_result(&query, Duration::ZERO)
            .with_error("execution failed");
        assert!(failed.row_count.is_none());
        assert!(serde_json::to_value(failed).unwrap()["row_count"].is_null());

        let timed_out =
            BenchIterationSamples::default().query_result(&query, Duration::MAX);
        assert!(timed_out.is_timeout());
        assert!(timed_out.row_count.is_none());
        assert!(serde_json::to_value(timed_out).unwrap()["row_count"].is_null());

        let empty_success = BenchIterationSamples {
            times: vec![Duration::from_millis(5)],
            row_count: Some(0),
        }
        .query_result(&query, Duration::from_millis(5));
        assert_eq!(empty_success.row_count, Some(0));
        assert_eq!(serde_json::to_value(empty_success).unwrap()["row_count"], 0);

        let partial_timeout = BenchIterationSamples {
            times: vec![Duration::from_millis(5)],
            row_count: Some(3),
        }
        .query_result(&query, Duration::MAX);
        assert!(partial_timeout.is_timeout());
        assert_eq!(partial_timeout.row_count, Some(3));
        assert_eq!(
            serde_json::to_value(partial_timeout).unwrap()["row_count"],
            3
        );
    }

    #[tokio::test]
    async fn bench_prepares_missing_output_parent_after_validation() {
        use crate::cli::Cli;

        let directory = tempfile::tempdir().unwrap();

        let stray_dir = directory.path().join("stray");
        let stray_output = stray_dir.join("results.json");
        let error = Cli::try_parse_from([
            "mt",
            "bench",
            "--auto-control",
            "-q",
            "SELECT 1",
            "-o",
            stray_output.to_str().unwrap(),
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(error.to_string().contains("--auto-control"), "{error:#}");
        assert!(!stray_dir.exists());

        let alias_dir = directory.path().join("missing-alias");
        let spec = EngineSpec::datafusion();
        let query_file = benchmark_output_path(
            &directory.path().join("results.json"),
            &spec.display_name(),
            &spec.to_profile_selector(),
        )
        .unwrap();
        std::fs::write(&query_file, "SELECT 17").unwrap();
        let alias_output = alias_dir.join("..").join("results.json");
        let error = Cli::try_parse_from([
            "mt",
            "bench",
            "-q",
            query_file.to_str().unwrap(),
            "-o",
            alias_output.to_str().unwrap(),
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("would overwrite query input"),
            "{error:#}"
        );
        assert_eq!(std::fs::read_to_string(query_file).unwrap(), "SELECT 17");

        let nested_dir = directory.path().join("nested").join("out");
        let nested_output = nested_dir.join("results.json");
        Cli::try_parse_from([
            "mt",
            "-s",
            "0.0001",
            "-p",
            "1",
            "bench",
            "-e",
            "default",
            "-n",
            "1",
            "-q",
            "SELECT 1",
            "-o",
            nested_output.to_str().unwrap(),
        ])
        .unwrap()
        .run_for_terminal()
        .await
        .unwrap();
        let saved_path = nested_dir.join("results_datafusion_default.json");
        let saved: BenchmarkResults =
            serde_json::from_slice(&std::fs::read(saved_path).unwrap()).unwrap();
        assert_eq!(saved.queries.len(), 1);
        assert_eq!(saved.queries[0].row_count, Some(1));
    }

    #[test]
    fn trino_timeout_preserves_unrun_engine_artifacts_and_saves_partial_results() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("results.json");
        let native_path =
            benchmark_output_path(&output, "DataFusion", "default").unwrap();
        let trino_path = benchmark_output_path(&output, "Trino", "trino").unwrap();

        let mut previous = BenchmarkResults::new("suite", "default".into());
        previous.queries.push(
            QueryResult::new(Duration::from_millis(1)).with_query_name(Some("earlier")),
        );
        previous.save_json(&native_path).unwrap();
        let previous = std::fs::read(&native_path).unwrap();

        let successful_sample = Duration::from_millis(2);
        let mut trino = BenchmarkResults::new("suite", "trino".into());
        trino.queries.push(
            QueryResult::new(Duration::MAX)
                .with_query_name(Some("interrupted"))
                .with_iteration_times(vec![successful_sample]),
        );
        let results = HashMap::from([
            (
                "DataFusion".into(),
                BenchmarkResults::new("suite", "default".into()),
            ),
            ("Trino".into(), trino),
        ]);

        save_results(
            Some(&output),
            &results,
            &Ok(BenchmarkCompletion::StoppedAfterTrinoTimeout),
        )
        .unwrap();

        assert_eq!(std::fs::read(native_path).unwrap(), previous);
        let saved: BenchmarkResults =
            serde_json::from_slice(&std::fs::read(trino_path).unwrap()).unwrap();
        let timeout = saved.get("interrupted").unwrap();
        assert!(timeout.is_timeout());
        assert_eq!(timeout.iteration_times, [successful_sample]);
    }

    #[test]
    fn saved_benchmarks_have_literal_collision_free_paths_and_identities() {
        for (selector, path, identity) in [
            (
                "default@same",
                "results_same_default~40same.json",
                "match_recognize_tpch_default~40same",
            ),
            (
                "datafusion:without-compact-paths@same",
                "results_same_datafusion~3awithout-compact-paths~40same.json",
                "match_recognize_tpch_datafusion~3awithout-compact-paths~40same",
            ),
        ] {
            assert_eq!(
                benchmark_output_path(Path::new("results.json"), "same", selector)
                    .unwrap(),
                Path::new(path)
            );
            assert_eq!(result_identity("match_recognize_tpch", selector), identity);
        }
        assert_eq!(
            benchmark_output_path(
                Path::new("results.json"),
                "DataFusion (without-compact-paths)",
                "default",
            )
            .unwrap(),
            Path::new("results_datafusion__without_compact_paths__default.json")
        );
        for (selector, expected) in [
            ("default@a/b", "run_default~40a~2fb"),
            ("default@a~2fb", "run_default~40a~7e2fb"),
        ] {
            assert_eq!(result_identity("run", selector), expected);
        }
    }

    #[test]
    fn benchmark_artifacts_fit_long_composed_profiles() {
        let spec = EngineSpec::parse(concat!(
            "datafusion:sequential,without-compact-paths,without-pattern-optimizer,",
            "without-static-extraction,without-statistics-pruning"
        ))
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let profile = spec.to_profile_selector();
        let engine = spec.display_name();
        let output_path = |stem: &str| {
            benchmark_output_path(
                &directory.path().join(format!("{stem}.json")),
                &engine,
                &profile,
            )
            .unwrap()
        };
        let path = output_path("results");
        assert_eq!(
            path.file_name().unwrap(),
            concat!(
                "results_~sha256-",
                "325f2a7959e4b9347b40a2a61b2d68f30f6a5d9b1b5e1c0ee53e129034d6d731",
                ".json"
            )
        );
        std::fs::write(&path, "{}").unwrap();
        let long_stem = "測".repeat(80);
        let long_path = output_path(&long_stem);
        assert_ne!(long_path, path);
        std::fs::write(long_path, "{}").unwrap();
    }

    #[test]
    fn benchmark_artifacts_distinguish_case_without_changing_json_identity() {
        let specs =
            EngineSpec::resolve_profiles(&["default@Run".into(), "default@run".into()])
                .unwrap();
        for (spec, expected_path, expected_identity) in [
            (
                &specs[0],
                "results_run_default~40~52un.json",
                "bench_default~40Run",
            ),
            (
                &specs[1],
                "results_run_default~40run.json",
                "bench_default~40run",
            ),
        ] {
            let profile = spec.to_profile_selector();
            assert_eq!(
                benchmark_output_path(
                    Path::new("results.json"),
                    &spec.display_name(),
                    &profile,
                )
                .unwrap(),
                Path::new(expected_path),
            );
            assert_eq!(result_identity("bench", &profile), expected_identity);
        }
    }

    #[test]
    fn auto_control_requires_distinct_selectors_to_have_distinct_display_names() {
        let args = BenchArgs::try_parse_from(["bench", "--auto-control"]).unwrap();
        let setup = SubcommandSetup::new(
            &args.engine_args,
            &CommonArgs::default(),
            &TrinoArgs::default(),
        )
        .unwrap();
        let command = |selector: &str| {
            QueryCommand::Query(BenchmarkQuery {
                id: None,
                name: selector.into(),
                sql: "SELECT 1".into(),
                source: QuerySource::Stdin,
                conditions: Vec::new(),
                suite: Default::default(),
                group: None,
                tier: Default::default(),
                diagnostic_target: None,
                diagnostic_control: Some(Box::new(
                    DiagnosticControl::parse(selector).unwrap(),
                )),
                presort: None,
                is_sql_test: false,
            })
        };
        for (commands, first, second, name) in [
            (
                vec![command("accumulator-backend@DataFusion")],
                "default",
                "accumulator-backend@DataFusion",
                "DataFusion",
            ),
            (
                vec![
                    command("sequential@shared"),
                    command("accumulator-backend@shared"),
                ],
                "sequential@shared",
                "accumulator-backend@shared",
                "shared",
            ),
        ] {
            let error =
                validate_auto_control_request(&args, &setup, &commands).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!(
                    "--auto-control selectors '{first}' and '{second}' share display name '{name}'"
                )
            );
        }
        let commands = [
            command("sequential@first"),
            command("accumulator-backend@second"),
        ];
        assert_eq!(
            validate_auto_control_request(&args, &setup, &commands)
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn bench_args_parse_suite_tier_auto_control_counterbalanced_and_presorted() {
        let defaults = BenchArgs::try_parse_from(["bench"]).unwrap();
        assert!(!defaults.list);
        assert_eq!(defaults.effective_suite(), BenchmarkSuiteSelection::Core);
        assert_eq!(defaults.tier, BenchmarkTierFilter::All);
        assert!(!defaults.auto_control);
        assert!(!defaults.counterbalanced);
        assert!(!defaults.presorted);

        let list_defaults = BenchArgs::try_parse_from(["bench", "--list"]).unwrap();
        assert!(list_defaults.list);
        assert_eq!(
            list_defaults.effective_suite(),
            BenchmarkSuiteSelection::All
        );

        let list_core =
            BenchArgs::try_parse_from(["bench", "-l", "--suite", "core"]).unwrap();
        assert!(list_core.list);
        assert_eq!(list_core.effective_suite(), BenchmarkSuiteSelection::Core);

        let all = BenchArgs::try_parse_from(["bench", "--suite", "all"]).unwrap();
        assert_eq!(all.effective_suite(), BenchmarkSuiteSelection::All);

        let configured = BenchArgs::try_parse_from([
            "bench",
            "--suite",
            "diagnostic",
            "--tier",
            "trino-portable",
            "--auto-control",
            "--counterbalanced",
            "--presorted",
            "-q",
            "D05,D06",
            "-n",
            "5",
        ])
        .unwrap();
        assert_eq!(
            configured.effective_suite(),
            BenchmarkSuiteSelection::Diagnostic
        );
        assert_eq!(configured.tier, BenchmarkTierFilter::TrinoPortable);
        assert!(configured.auto_control);
        assert!(configured.counterbalanced);
        assert!(configured.presorted);
        assert_eq!(configured.iterations, 5);
        assert_eq!(configured.query, Some(vec!["D05,D06".to_string()]));

        let duckdb_tier =
            BenchArgs::try_parse_from(["bench", "--tier", "duckdb-portable"]).unwrap();
        assert_eq!(duckdb_tier.tier, BenchmarkTierFilter::DuckDbPortable);
    }
}
