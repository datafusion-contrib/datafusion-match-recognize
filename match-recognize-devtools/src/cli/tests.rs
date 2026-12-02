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

//! Unit and ignored integration coverage for `matchtool`.
//!
//! `cargo test -p match-recognize-devtools cli::tests -- --ignored --nocapture`
//! starts and stops real Trino servers. Java 25 is auto-detected. Only the
//! first Trino download needs network access.

use clap::{CommandFactory, Parser};
use match_recognize_test_utils::trino_support::{
    ManagedTrino, TrinoEndpoint, TrinoEndpointInput, force_stop_trino,
};
use serial_test::serial;
use std::cell::Cell;
use std::time::Duration;

const TEST_TIMEOUT: Duration = Duration::from_secs(120);

const EXTENDED_TIMEOUT: Duration = Duration::from_secs(180);

// Cold Trino tests include JVM startup, data imports, and ownership transitions.
// Query deadlines remain independent of this whole-test budget.
const TRINO_TEST_TIMEOUT: Duration = Duration::from_secs(600);

// =============================================================================
// CLI Test Runner Helper
// =============================================================================
//
// Uses the shared Cli from mod.rs for test execution.

use match_recognize_test_utils::tpc_data::TpcDataset;

use super::{Cli, CliResult, Command, CommonArgs, trino_memory_for_dataset_scale};

#[test]
fn common_arguments_validate_domain_boundaries() {
    for (scale_factor, valid) in [(0.01, true), (1.0, true), (0.1, false)] {
        let args = CommonArgs {
            dataset: TpcDataset::Tpcds,
            scale_factor,
            ..CommonArgs::default()
        };
        assert_eq!(
            args.validate().is_ok(),
            valid,
            "TPC-DS scale {scale_factor}"
        );
    }
    for scale_factor in [
        f64::NAN,
        f64::NEG_INFINITY,
        0.0,
        -1.0,
        f64::INFINITY,
        super::MAX_SCALE_FACTOR + 1.0,
    ] {
        let args = CommonArgs {
            scale_factor,
            ..CommonArgs::default()
        };
        assert!(args.validate().is_err(), "accepted scale {scale_factor}");
    }
    for (timeout, valid) in [
        (0.001, true),
        (0.0, false),
        (-1.0, false),
        (f64::NAN, false),
        (f64::INFINITY, false),
        (1e30, false),
    ] {
        let args = CommonArgs {
            timeout,
            ..CommonArgs::default()
        };
        assert_eq!(args.validate().is_ok(), valid, "timeout {timeout}");
    }
    for value in [0, 1] {
        for args in [
            CommonArgs {
                batch_size: Some(value),
                ..CommonArgs::default()
            },
            CommonArgs {
                partitions: Some(value),
                ..CommonArgs::default()
            },
        ] {
            assert_eq!(args.validate().is_ok(), value > 0, "{args:?}");
        }
    }
}

#[test]
fn trino_memory_uses_dataset_floors_and_grows_above_them() {
    for (dataset, scale, expected) in [
        (TpcDataset::Tpch, 0.1, "6GB"),
        (TpcDataset::Tpcds, 0.1, "8GB"),
        (TpcDataset::Tpcds, 2.0, "10GB"),
    ] {
        assert_eq!(trino_memory_for_dataset_scale(dataset, scale), expected);
    }
}

async fn mt(args: &str) -> anyhow::Result<CliResult> {
    mt_argv(args.split_whitespace()).await
}

async fn mt_argv<'a>(
    args: impl IntoIterator<Item = &'a str>,
) -> anyhow::Result<CliResult> {
    let args = std::iter::once("mt").chain(args);
    let cli = Cli::try_parse_from(args).expect("Failed to parse CLI");
    cli.run().await
}

fn bench_engine_profiles(args: &[&str]) -> Vec<String> {
    let cli = Cli::try_parse_from(args.iter().copied()).expect("Failed to parse CLI");
    match cli.command {
        Command::Bench(args) => args.engine_args.profiles,
        _ => panic!("expected bench command"),
    }
}

#[test]
fn engine_profile_parser_records_one_repeatable_selector() {
    let profiles = bench_engine_profiles(&[
        "mt",
        "bench",
        "-e",
        "default",
        "-etrino",
        "--engine-profile=sequential",
        "--engine",
        "accumulator-backend",
        "--engine-profile",
        "datafusion:without-compact-paths,without-pattern-optimizer",
    ]);

    assert_eq!(
        profiles,
        vec![
            "default",
            "trino",
            "sequential",
            "accumulator-backend",
            "datafusion:without-compact-paths,without-pattern-optimizer",
        ]
    );
}

#[test]
fn engine_profile_help_uses_descriptive_registry_vocabulary() {
    let mut command = Cli::command();
    let help = command
        .find_subcommand_mut("bench")
        .expect("bench subcommand")
        .render_long_help()
        .to_string()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(help.contains("--engine-profile <PROFILE>"));
    assert!(help.contains("without-compact-paths"));
    assert!(help.contains("without-statistics-pruning"));
    assert!(help.contains("accumulator-backend"));
    assert!(help.contains("sequential"));
    assert!(help.contains("Base path for JSON results"));
    assert!(help.contains("canonical profile"));
}

#[test]
fn result_accessors_accept_their_variant_and_reject_other_commands() {
    assert!(
        CliResult::Bench(super::bench::BenchRunResults::default())
            .into_bench()
            .is_some()
    );
    assert!(
        CliResult::Run(super::run::RunResults::default())
            .into_run()
            .is_some()
    );
    assert!(CliResult::Explain.into_bench().is_none());
    assert!(CliResult::Fuzz.into_run().is_none());
}

// =============================================================================
// Test Helpers
// =============================================================================
//
// Shared helper functions to reduce boilerplate across tests.

tokio::task_local! {
    // Capture the endpoint during setup, before CLI cleanup can remove its port file.
    pub(super) static ACQUIRED_TRINO_ENDPOINT: Cell<Option<TrinoEndpoint>>;
}

async fn is_trino_responding_at(uri: &str) -> bool {
    use match_recognize_test_utils::trino_support::http_client;
    let client = http_client(2).ok();

    if let Some(client) = client {
        let info_url = format!("{uri}/v1/info");
        if let Ok(resp) = client.get(&info_url).send().await
            && let Ok(body) = resp.json::<serde_json::Value>().await
        {
            return body.get("nodeVersion").is_some();
        }
    }
    false
}

async fn ensure_clean_trino_state() {
    force_stop_trino().await.expect("force stop Trino");
}

async fn wait_for_trino_to_stop(uri: &str) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while is_trino_responding_at(uri).await {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("managed Trino at {uri} should stop responding"));
}

async fn start_and_verify_trino(label: &str, memory: &str) -> ManagedTrino {
    let owner = ManagedTrino::acquire(TrinoEndpointInput::LocalManaged {
        label: label.to_string(),
        memory_limit: memory.to_string(),
    })
    .await
    .expect("Should start Trino successfully");

    assert!(
        is_trino_responding_at(owner.endpoint().as_str()).await,
        "Trino should be responding at {}",
        owner.endpoint()
    );
    assert!(
        owner.started_process(),
        "A clean-state acquisition should own the local process"
    );

    owner
}

macro_rules! with_timeout {
    ($body:expr) => {
        tokio::time::timeout(TEST_TIMEOUT, async { $body })
            .await
            .expect("Test timed out")
    };
}

macro_rules! with_trino_timeout {
    ($body:expr) => {
        tokio::time::timeout(TRINO_TEST_TIMEOUT, async { $body })
            .await
            .expect("Test timed out")
    };
}

// =============================================================================
// Trino Start and Stop Tests
// =============================================================================
//
// Tests for starting, reusing, and stopping a Trino server.

#[tokio::test(flavor = "multi_thread")]
#[serial]
#[ignore = "slow integration test - starts real Trino server"]
async fn test_force_stop_trino() {
    with_trino_timeout!({
        ensure_clean_trino_state().await;
        let owner = start_and_verify_trino("test", "2GB").await;
        let uri = owner.endpoint().to_string();
        owner.keep_running();
        force_stop_trino().await.unwrap();
        wait_for_trino_to_stop(&uri).await;
    });
}

#[tokio::test(flavor = "multi_thread")]
#[serial]
#[ignore = "slow integration test - starts real Trino server"]
async fn test_cli_trino_ownership_lifecycle() {
    with_trino_timeout!({
        ensure_clean_trino_state().await;
        // Default cleanup stops an owned server and keeps a borrowed one.
        // The keep and kill flags explicitly override cleanup.
        let mut kept_endpoint = None;
        for (flag, remains_running) in
            [("", false), ("-k", true), ("", true), ("-K", false)]
        {
            let mut args = vec!["mt"];
            if !flag.is_empty() {
                args.push(flag);
            }
            args.extend([
                "bench",
                "-n",
                "1",
                "-e",
                "trino",
                "-q",
                "SELECT v FROM (VALUES (1), (2), (3)) AS t(v)",
            ]);
            let cli = Cli::try_parse_from(args).unwrap();
            let (results, endpoint) = ACQUIRED_TRINO_ENDPOINT
                .scope(Cell::default(), async {
                    let results = cli.run().await;
                    (results, ACQUIRED_TRINO_ENDPOINT.with(Cell::take))
                })
                .await;
            let results = results.unwrap().into_bench().unwrap();
            let endpoint = endpoint.expect("CLI should acquire a Trino endpoint");
            if let Some(kept_endpoint) = &kept_endpoint {
                assert_eq!(&endpoint, kept_endpoint, "CLI should reuse Trino");
            }
            let query = &results.results["Trino"].queries[0];
            assert!(query.is_success(), "{query:?}");
            assert_eq!(query.row_count, Some(3));
            if remains_running {
                assert!(
                    is_trino_responding_at(endpoint.as_str()).await,
                    "managed Trino at {endpoint} should keep responding"
                );
            } else {
                wait_for_trino_to_stop(endpoint.as_str()).await;
            }
            kept_endpoint = remains_running.then_some(endpoint);
        }
    });
}

// =============================================================================
// Bench Subcommand Tests
// =============================================================================
//
// Tests for the `matchtool bench` subcommand with various options.

#[tokio::test(flavor = "multi_thread")]
#[serial]
#[ignore = "slow integration test - starts real Trino server"]
async fn test_bench_both_engines() {
    with_trino_timeout!({
        ensure_clean_trino_state().await;
        let cli = Cli::try_parse_from([
            "mt",
            "bench",
            "-n",
            "1",
            "-q",
            "SELECT v FROM (VALUES (1), (2), (3)) AS t(v)",
            "-e",
            "default",
            "-e",
            "trino",
        ])
        .unwrap();
        let results = cli.run().await.unwrap().into_bench().unwrap();
        assert_eq!(results.results.len(), 2);
        for engine in ["DataFusion", "Trino"] {
            let queries = &results.results[engine].queries;
            assert_eq!(queries.len(), 1);
            assert!(queries[0].is_success(), "{engine}: {:?}", queries[0]);
            assert_eq!(queries[0].row_count, Some(3), "{engine}");
        }
    });
}

#[tokio::test(flavor = "multi_thread")]
#[serial]
#[ignore = "slow integration test - starts real Trino server"]
async fn test_trino_match_recognize_and_tpcds_projections() {
    let cases: &[(&str, &[&[&str]])] = &[
        (
            "WITH input(grp, seq, amount) AS (
                 VALUES ('alpha', 1, 1), ('alpha', 2, 3),
                        ('alpha', 3, CAST(NULL AS INTEGER)), ('alpha', 4, 5),
                        ('beta', 1, 4), ('beta', 2, 6)
             )
             SELECT grp, first_seq, last_seq, total, match_no
             FROM input
             MATCH_RECOGNIZE (
                 PARTITION BY grp ORDER BY seq
                 MEASURES FIRST(RISE.seq) AS first_seq,
                          LAST(RISE.seq) AS last_seq,
                          SUM(RISE.amount) AS total,
                          MATCH_NUMBER() AS match_no
                 ONE ROW PER MATCH
                 AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (RISE+)
                 DEFINE RISE AS amount >= 3
                     AND (PREV(amount) IS NULL OR amount > PREV(amount))
             )
             ORDER BY grp, first_seq",
            &[
                &["alpha", "2", "2", "3", "1"],
                &["alpha", "4", "4", "5", "2"],
                &["beta", "1", "2", "10", "1"],
            ],
        ),
        super::stateful_tests::TRINO_RUNNING_AGGREGATES,
    ];
    ensure_clean_trino_state().await;
    let owner = start_and_verify_trino("mr-oracle", "2GB").await;
    let work = tokio::time::timeout(EXTENDED_TIMEOUT, async {
        match_recognize_test_utils::trino_support::setup::check_trino_tpcds_projections(
            owner.endpoint().as_str(),
        )
        .await?;
        let mut args = vec![
            "mt",
            "run",
            "-e",
            "default",
            "-e",
            "trino",
            "--max-rows",
            "10",
            "-p",
            "1",
        ];
        for (sql, _) in cases {
            args.extend(["-q", *sql]);
        }
        Cli::try_parse_from(args)?
            .run()
            .await?
            .into_run()
            .ok_or_else(|| anyhow::anyhow!("Expected query results"))
    })
    .await;
    // Shut down the owner before reporting failures from queries or assertions.
    let cleanup = owner.shutdown().await;
    cleanup.expect("Stop the Oracle smoke-test server");
    let results = work.expect("Oracle smoke test timed out").unwrap();
    for engine in ["DataFusion", "Trino"] {
        let queries = &results.results[engine].queries;
        assert_eq!(queries.len(), cases.len(), "{engine}");
        for (result, (sql, expected)) in queries.iter().zip(cases) {
            let expected: Vec<Vec<&str>> =
                expected.iter().map(|row| row.to_vec()).collect();
            assert!(result.is_success(), "{engine}: {sql}: {result:?}");
            assert_eq!(result.row_count, Some(expected.len()), "{engine}: {sql}");
            assert_eq!(result.rows.as_ref().unwrap(), &expected, "{engine}: {sql}");
        }
    }
    for (datafusion, trino) in results.results["DataFusion"]
        .queries
        .iter()
        .zip(&results.results["Trino"].queries)
    {
        assert_eq!(
            datafusion.columns.as_ref().unwrap(),
            trino.columns.as_ref().unwrap()
        );
        assert_eq!(
            datafusion.cell_kinds.as_ref().unwrap(),
            trino.cell_kinds.as_ref().unwrap()
        );
    }
}

#[tokio::test]
#[serial]
async fn terminal_bench_without_output_skips_invocation() {
    let cli = Cli::try_parse_from([
        "mt", "bench", "-e", "default", "-n", "1", "-q", "SELECT 7",
    ])
    .unwrap();
    let results = with_timeout!(cli.dispatch(false).await.unwrap().into_bench().unwrap());
    let engine = &results.results["DataFusion"];
    assert!(engine.metadata.invocation.is_none());
    assert_eq!(engine.queries[0].row_count, Some(1));
}

#[tokio::test]
#[serial]
async fn test_bench_json_output() {
    let directory = tempfile::tempdir().unwrap();
    let query_path = directory.path().join("selected.sql");
    std::fs::write(&query_path, "SELECT v FROM (VALUES (1), (2), (3)) AS t(v)").unwrap();
    let output_path = directory.path().join("results.json");
    let args = [
        "mt",
        "bench",
        "-n",
        "3",
        "-e",
        "default",
        "-q",
        query_path.to_str().unwrap(),
        "-o",
        output_path.to_str().unwrap(),
    ];
    let run = || Cli::try_parse_from(args).unwrap().run_for_terminal();
    with_timeout!(run().await.unwrap());
    let expected_path = directory.path().join("results_datafusion_default.json");
    let saved: super::results::BenchmarkResults =
        serde_json::from_slice(&std::fs::read(&expected_path).unwrap()).unwrap();
    assert_eq!(saved.benchmark_name, "match_recognize_tpch_default");
    let invocation = saved.metadata.invocation.as_ref().unwrap();
    assert_eq!(invocation.iterations, 3);
    assert_eq!(invocation.executable_sha256.len(), 64);
    assert_eq!(saved.metadata.profile_selector, "default");
    assert_eq!(saved.queries.len(), 1);
    let query = &saved.queries[0];
    assert_eq!(query.query_name.as_deref(), Some("selected.sql"));
    assert!(query.is_success(), "{query:?}");
    assert_eq!(query.row_count, Some(3));
    assert_eq!(query.iteration_times.len(), 3);
    assert_eq!(query.elapsed, *query.iteration_times.iter().min().unwrap());

    std::fs::write(&query_path, "SELECT * FROM missing_benchmark_table").unwrap();
    assert!(with_timeout!(run().await).is_err());
    let failed: super::results::BenchmarkResults =
        serde_json::from_slice(&std::fs::read(&expected_path).unwrap()).unwrap();
    assert!(failed.queries[0].is_error());
    assert_eq!(
        failed.metadata.invocation.unwrap().executable_sha256,
        invocation.executable_sha256
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial]
async fn bench_saves_completed_samples_after_a_test_case_statement_failure() {
    use super::results::{BenchmarkResults, QueryResult};

    let directory = tempfile::tempdir().unwrap();
    let test_case = directory.path().join("statement_failure.slt");
    std::fs::write(
        &test_case,
        "onlyif datafusion\nquery I\nSELECT 1;\n----\n1\n\n\
         statement ok\nDROP TABLE missing_benchmark_table;\n\n\
         query I\nSELECT 2;\n----\n2\n",
    )
    .unwrap();
    let substrait_path = directory
        .path()
        .join("results_substrait_round_trip_substrait.json");
    let mut previous = BenchmarkResults::new("match_recognize_tpch", "substrait".into());
    previous.queries.push(
        QueryResult::new(Duration::from_millis(1)).with_query_name(Some("earlier")),
    );
    previous.save_json(&substrait_path).unwrap();
    let previous = std::fs::read(&substrait_path).unwrap();

    let output_path = directory.path().join("results.json");
    let cli = Cli::try_parse_from([
        "mt",
        "-s",
        "0.0001",
        "-p",
        "1",
        "bench",
        "-e",
        "default",
        "-e",
        "substrait",
        "-n",
        "2",
        "-q",
        test_case.to_str().unwrap(),
        "-o",
        output_path.to_str().unwrap(),
    ])
    .unwrap();
    let error = with_timeout!(cli.run_for_terminal().await.unwrap_err());
    assert!(error.to_string().contains("Setup statement"), "{error:#}");
    assert!(
        error
            .root_cause()
            .to_string()
            .contains("missing_benchmark_table"),
        "{error:#}"
    );

    let expected_path = directory.path().join("results_datafusion_default.json");
    let saved: BenchmarkResults =
        serde_json::from_slice(&std::fs::read(expected_path).unwrap()).unwrap();
    assert_eq!(saved.queries.len(), 1);
    let query = &saved.queries[0];
    assert_eq!(query.query_sql.as_deref(), Some("SELECT 1;"));
    assert_eq!(query.row_count, Some(1));
    assert_eq!(query.iteration_times.len(), 2);
    assert!(query.is_success(), "{query:?}");
    assert_eq!(std::fs::read(substrait_path).unwrap(), previous);
}

#[tokio::test(flavor = "multi_thread")]
#[serial]
async fn benchmark_output_requires_a_file_name() {
    let result = mt("bench -n 1 -q 1 -o ..").await;
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("benchmark output without a file name must fail"),
    };
    assert!(error.to_string().contains("must include a file name"));
}

// =============================================================================
// Explain Subcommand Tests
// =============================================================================
//
// Tests for the `matchtool explain` subcommand with various options.

#[tokio::test]
#[serial]
async fn explain_and_analyze_write_distinct_plans_and_real_row_metrics() {
    with_timeout!({
        let directory = tempfile::tempdir().unwrap();
        let query = "SELECT v + 1 AS n FROM (VALUES (1),(2),(3)) AS t(v)";
        for analyze in [false, true] {
            let output = directory
                .path()
                .join("plans")
                .join(format!("{analyze}.txt"));
            let mut args = vec![
                "mt",
                "-s",
                "0.0001",
                "explain",
                "-q",
                query,
                "-o",
                output.to_str().unwrap(),
            ];
            if analyze {
                args.push("-a");
            }
            Cli::try_parse_from(args).unwrap().run().await.unwrap();
            let plan = std::fs::read_to_string(output).unwrap();
            assert!(plan.contains("ProjectionExec"), "{plan}");
            assert_eq!(
                plan.contains("Physical Plan with Metrics"),
                analyze,
                "{plan}"
            );
            if analyze {
                assert!(plan.contains("output_rows=3"), "{plan}");
            } else {
                assert!(plan.contains("physical_plan:"), "{plan}");
            }
        }
    });
}

#[tokio::test]
async fn explain_validates_native_options_before_engine_setup() {
    for options in [
        "--analyze-level summary",
        "--analyze-categories rows",
        "--format json",
        "--analyze --analyze-level unknown",
        "--analyze --analyze-categories unknown",
    ] {
        let args = ["mt", "explain"]
            .into_iter()
            .chain(options.split_whitespace());
        assert!(Cli::try_parse_from(args).is_err());
    }
    for (options, expected_error) in [
        ("--format pgjson -e trino", "Trino"),
        ("-a --analyze-level summary -e trino", "Trino"),
        ("-a --analyze-categories rows -e trino", "Trino"),
        ("--format pgjson -e default -e trino", "Trino"),
        ("--format pgjson -e duckdb", "DuckDB"),
        ("-a --analyze-level summary -e duckdb", "DuckDB"),
        ("--format pgjson -e default -e substrait", "exactly one"),
    ] {
        let args = ["mt", "explain", "-q", "SELECT 1"]
            .into_iter()
            .chain(options.split_whitespace());
        let error = Cli::try_parse_from(args)
            .unwrap()
            .run()
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected_error), "{error}");
    }
    let error = Cli::try_parse_from([
        "mt", "explain", "--format", "pgjson", "-q", "SELECT 1", "-q", "SELECT 2",
    ])
    .unwrap()
    .run()
    .await
    .unwrap_err();
    assert!(error.to_string().contains("exactly one"), "{error}");
}

#[tokio::test]
#[serial]
async fn explain_saves_native_pgjson_with_selected_row_metrics() {
    with_timeout!({
        let directory = tempfile::tempdir().unwrap();
        for engine in ["default", "substrait"] {
            for analyze in [false, true] {
                let output = directory.path().join(format!("{engine}-{analyze}.json"));
                let mut args = vec![
                    "mt",
                    "-s",
                    "0.0001",
                    "-p",
                    "1",
                    "explain",
                    "-q",
                    "SELECT v + 1 AS n FROM (VALUES (1),(2),(3)) AS t(v)",
                    "-e",
                    engine,
                    "--format",
                    "pgjson",
                    "-o",
                    output.to_str().unwrap(),
                ];
                if analyze {
                    args.extend([
                        "-a",
                        "--analyze-level",
                        "summary",
                        "--analyze-categories",
                        "rows",
                    ]);
                }
                Cli::try_parse_from(args).unwrap().run().await.unwrap();
                let saved = std::fs::read_to_string(output).unwrap();
                let document: serde_json::Value = serde_json::from_str(&saved).unwrap();
                let plan = &document[0]["Plan"];
                assert!(plan["Node Type"].is_string(), "{saved}");
                assert_eq!(
                    plan["Actual Rows"].as_u64(),
                    analyze.then_some(3),
                    "{saved}"
                );
                assert!(!saved.contains("Actual Total Time"), "{saved}");
            }
        }
    });
}

// =============================================================================
// Run Subcommand Tests
// =============================================================================
//
// Tests for the `matchtool run` subcommand.

#[tokio::test]
#[serial]
async fn test_run_preserves_limit_for_file_query() {
    let directory = tempfile::Builder::new()
        .prefix("matchtool test ")
        .tempdir()
        .unwrap();
    let query = directory.path().join("limited.sql");
    std::fs::write(
        &query,
        "SELECT n FROM (VALUES (4), (1), (3), (2)) AS t(n) ORDER BY n LIMIT 2;",
    )
    .unwrap();
    let results = with_timeout!(
        mt_argv([
            "run",
            "-q",
            query.to_str().unwrap(),
            "-e",
            "default",
            "--max-rows",
            "8"
        ])
        .await
        .unwrap()
        .into_run()
        .unwrap()
    );
    let queries = &results.results["DataFusion"].queries;
    assert_eq!(queries.len(), 1);
    assert_eq!(queries[0].row_count, Some(2));
    assert_eq!(queries[0].rows.as_ref().unwrap(), &[vec!["1"], vec!["2"]]);
}

#[test]
fn cli_argument_validation_preserves_required_inputs_and_positive_iterations() {
    use clap::error::ErrorKind::{MissingRequiredArgument, ValueValidation};
    for (args, expected) in [
        (vec!["mt", "run"], MissingRequiredArgument),
        (vec!["mt", "bench", "--iterations", "0"], ValueValidation),
        (vec!["mt", "fuzz", "--iterations", "0"], ValueValidation),
    ] {
        let error = Cli::try_parse_from(args).unwrap_err();
        assert_eq!(error.kind(), expected);
    }
}

#[tokio::test]
#[serial]
async fn test_run_sql_and_substrait_preserve_typed_rows_and_empty_schema() {
    use super::results::CellKind;

    for (sql, expected_rows, expected_kinds) in [
        (
            "SELECT CAST(NULL AS BIGINT) AS n, 'NULL' AS text UNION ALL SELECT 7, '7' ORDER BY n NULLS FIRST",
            vec![vec!["NULL", "NULL"], vec!["7", "7"]],
            vec![
                vec![CellKind::Null, CellKind::Text],
                vec![CellKind::Number, CellKind::Text],
            ],
        ),
        (
            "SELECT CAST(NULL AS BIGINT) AS n, 'NULL' AS text WHERE false",
            vec![],
            vec![],
        ),
    ] {
        let cli = Cli::try_parse_from([
            "mt",
            "run",
            "-q",
            sql,
            "-e",
            "default",
            "-e",
            "substrait",
            "--max-rows",
            "10",
            "-p",
            "1",
        ])
        .unwrap();
        let results = with_timeout!(cli.run().await.unwrap().into_run().unwrap());
        for engine in ["DataFusion", "Substrait round-trip"] {
            let result = &results.results[engine].queries[0];
            assert_eq!(result.row_count, Some(expected_rows.len()), "{engine}");
            assert_eq!(result.rows.as_ref().unwrap(), &expected_rows, "{engine}");
            assert_eq!(result.columns.as_ref().unwrap(), &["n", "text"], "{engine}");
            assert_eq!(
                result.column_kinds.as_ref().unwrap(),
                &[CellKind::Number, CellKind::Text],
                "{engine}"
            );
            assert_eq!(
                result.cell_kinds.as_ref().unwrap(),
                &expected_kinds,
                "{engine}"
            );
            assert!(result.is_success(), "{engine}: {result:?}");
        }
    }
}

#[tokio::test]
#[serial]
async fn test_run_preview_preserves_order_limits_and_offsets() {
    use super::results::CellKind;

    let cases: &[(&str, &[&str])] = &[
        (
            "SELECT label FROM (VALUES (30, 'c'), (10, 'a'), (20, 'b'), (40, 'd')) AS t(k, label) ORDER BY k DESC",
            &["d", "c"],
        ),
        (
            "SELECT label FROM (VALUES (30, 'c'), (10, 'a'), (20, 'b'), (40, 'd')) AS t(k, label) ORDER BY k DESC LIMIT 1 OFFSET 1",
            &["c"],
        ),
        (
            "SELECT label FROM (VALUES (30, 'c'), (10, 'a'), (20, 'b'), (40, 'd')) AS t(k, label) ORDER BY k DESC LIMIT 3 OFFSET 1",
            &["c", "b"],
        ),
        (
            "SELECT label FROM (VALUES (30, 'c'), (10, 'a'), (20, 'b'), (40, 'd')) AS t(k, label) ORDER BY k DESC OFFSET 2",
            &["b", "a"],
        ),
        ("SELECT 1 AS n LIMIT 0", &[]),
        (
            "SELECT label FROM (VALUES (3, 'b'), (1, CAST(NULL AS VARCHAR)), (2, 'a'), (4, 'd')) AS t(k, label) ORDER BY k LIMIT (1 + 2)",
            &["NULL", "a"],
        ),
        (
            "WITH t(n) AS (VALUES (3), (1)) SELECT n FROM t UNION ALL SELECT 2 ORDER BY n DESC",
            &["3", "2"],
        ),
        (
            "WITH t(p, ord, v) AS (VALUES (2, 1, 20), (1, 1, 10), (2, 2, 21), (1, 2, 11)) SELECT p * 10 + mn AS n FROM t MATCH_RECOGNIZE (PARTITION BY p ORDER BY ord MEASURES MATCH_NUMBER() AS mn ONE ROW PER MATCH PATTERN (A) DEFINE A AS v >= 0) ORDER BY p DESC, mn DESC",
            &["22", "21"],
        ),
    ];
    let mut args = vec![
        "mt",
        "run",
        "-e",
        "default",
        "-e",
        "substrait",
        "--max-rows",
        "2",
        "-p",
        "1",
    ];
    for (sql, _) in cases {
        args.extend(["-q", *sql]);
    }
    let cli = Cli::try_parse_from(args).unwrap();
    let results = with_timeout!(cli.run().await.unwrap().into_run().unwrap());
    for engine in ["DataFusion", "Substrait round-trip"] {
        let queries = &results.results[engine].queries;
        assert_eq!(queries.len(), cases.len(), "{engine}");
        for (result, (sql, expected)) in queries.iter().zip(cases) {
            let rows: Vec<Vec<&str>> =
                expected.iter().map(|value| vec![*value]).collect();
            assert!(result.is_success(), "{engine}: {sql}: {result:?}");
            assert_eq!(result.row_count, Some(rows.len()), "{engine}: {sql}");
            assert_eq!(result.rows.as_ref().unwrap(), &rows, "{engine}: {sql}");
            assert_eq!(result.columns.as_ref().unwrap().len(), 1, "{engine}: {sql}");
            let cell_kinds = result.cell_kinds.as_ref().unwrap();
            assert_eq!(cell_kinds.len(), rows.len(), "{engine}: {sql}");
            if expected.first() == Some(&"NULL") {
                assert_eq!(cell_kinds, &[vec![CellKind::Null], vec![CellKind::Text]]);
            }
        }
    }
}

#[tokio::test]
#[serial]
async fn test_run_continues_after_skips_and_count_only_results() {
    let dir = tempfile::tempdir().unwrap();
    let test_case = dir.path().join("queries.slt");
    std::fs::write(
        &test_case,
        "skipif datafusion\nquery I\nSELECT 1\n----\n1\n\nquery I\nSELECT 2 UNION ALL SELECT 3\n----\n2\n3\n",
    )
    .unwrap();
    let cli = Cli::try_parse_from([
        "mt",
        "run",
        "-q",
        test_case.to_str().unwrap(),
        "-e",
        "default",
        "-e",
        "substrait",
        "--max-rows",
        "0",
        "-p",
        "1",
    ])
    .unwrap();
    let results = with_timeout!(cli.run().await.unwrap().into_run().unwrap());
    for (engine, expected_counts) in [
        ("DataFusion", vec![2]),
        ("Substrait round-trip", vec![1, 2]),
    ] {
        let queries = &results.results[engine].queries;
        assert_eq!(
            queries
                .iter()
                .map(|query| query.row_count.unwrap())
                .collect::<Vec<_>>(),
            expected_counts,
        );
        assert!(
            queries
                .iter()
                .all(|query| query.rows.is_none() && query.columns.is_none())
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial]
#[ignore = "slow integration test - starts real Trino server"]
async fn test_run_trino_preview_preserves_fetch_and_order() {
    let cases: &[(&str, &[&str])] = &[
        (
            "SELECT n FROM (VALUES (3), (3), (2), (1)) AS t(n) ORDER BY n DESC FETCH FIRST 1 ROW WITH TIES",
            &["3", "3"],
        ),
        (
            "SELECT label FROM (VALUES (30, 'c'), (10, 'a'), (20, 'b'), (40, 'd')) AS t(k, label) ORDER BY k DESC OFFSET 1 ROW FETCH FIRST 2 ROWS ONLY",
            &["c", "b"],
        ),
        (
            "SELECT n FROM (VALUES (1), (2), (3), (4), (5)) AS t(n) ORDER BY n OFFSET 1 ROW",
            &["2", "3", "4"],
        ),
        (
            "SELECT n FROM (VALUES (1), (2), (3), (4), (5)) AS t(n) ORDER BY n OFFSET 1 ROW LIMIT 2",
            &["2", "3"],
        ),
        (
            "WITH c AS (SELECT n FROM (VALUES (1), (2), (3), (4), (5)) AS t(n) ORDER BY n OFFSET 1 ROW LIMIT 2) SELECT n FROM c ORDER BY n",
            &["2", "3"],
        ),
        (
            "SELECT label FROM (VALUES (30, 'c'), (10, 'a'), (20, 'b'), (40, 'd')) AS t(k, label) ORDER BY k DESC",
            &["d", "c", "b"],
        ),
    ];
    let mut args = vec!["mt", "run", "-e", "trino", "--max-rows", "3", "-p", "1"];
    for (sql, _) in cases {
        args.extend(["-q", *sql]);
    }
    let cli = Cli::try_parse_from(args).unwrap();
    let results = with_trino_timeout!(cli.run().await.unwrap().into_run().unwrap());
    let queries = &results.results["Trino"].queries;
    assert_eq!(queries.len(), cases.len());
    for (result, (sql, expected)) in queries.iter().zip(cases) {
        let rows: Vec<Vec<&str>> = expected.iter().map(|value| vec![*value]).collect();
        assert!(result.is_success(), "{sql}: {result:?}");
        assert_eq!(result.row_count, Some(rows.len()), "{sql}");
        assert_eq!(result.rows.as_ref().unwrap(), &rows, "{sql}");
        assert_eq!(
            result.cell_kinds.as_ref().unwrap().len(),
            rows.len(),
            "{sql}"
        );
    }
}

// =============================================================================
// Ordered test_case commands
// =============================================================================

#[tokio::test(flavor = "multi_thread")]
#[serial]
async fn selected_slt_commands_preserve_setup_order() {
    with_timeout!({
        let directory = tempfile::Builder::new()
            .prefix("matchtool test ")
            .tempdir()
            .unwrap();
        let test_case = directory.path().join("ordered.slt");
        std::fs::write(
            directory.path().join("setup.slt.part"),
            "statement ok\nCREATE TABLE ordered_values (v BIGINT);\n\n\
             statement ok\nINSERT INTO ordered_values VALUES (1);\n",
        )
        .unwrap();
        let sql = "include setup.slt.part\n\n\
            query I\nSELECT v FROM ordered_values ORDER BY v;\n----\n1\n\n\
            statement ok\nINSERT INTO ordered_values VALUES (2);\n\n\
            query I\nSELECT v FROM ordered_values ORDER BY v;\n----\n1\n2\n\n\
            statement ok\nDROP TABLE ordered_values;\n";
        std::fs::write(&test_case, sql).unwrap();

        for command in ["run", "bench -n 2"] {
            let result = mt_argv(command.split_whitespace().chain([
                "-q",
                test_case.to_str().unwrap(),
                "-e",
                "default",
                "-e",
                "substrait",
            ]))
            .await
            .unwrap_or_else(|error| panic!("{command}: {error:#}"));
            let results = match result {
                CliResult::Run(result) => result.results,
                CliResult::Bench(result) => result.results,
                _ => panic!("unexpected result for {command}"),
            };
            assert_eq!(results.len(), 2);
            for (engine, result) in results {
                assert_eq!(
                    result
                        .queries
                        .iter()
                        .map(|query| query.row_count)
                        .collect::<Vec<_>>(),
                    [Some(1), Some(2)],
                    "{command} on {engine}: setup must run once in test_case order"
                );
                if command == "run" {
                    assert_eq!(result.queries[0].rows.as_ref().unwrap(), &[vec!["1"]]);
                    assert_eq!(
                        result.queries[1].rows.as_ref().unwrap(),
                        &[vec!["1"], vec!["2"]]
                    );
                }
            }
        }

        let output = directory.path().join("ordered-plans.txt");
        let result = mt_argv([
            "-p",
            "1",
            "explain",
            "--analyze",
            "-q",
            test_case.to_str().unwrap(),
            "-e",
            "default",
            "-e",
            "substrait",
            "--output",
            output.to_str().unwrap(),
        ])
        .await
        .unwrap();
        assert!(matches!(result, CliResult::Explain));
        let output = std::fs::read_to_string(output).unwrap();
        let sections = output.split("\n=== ").skip(1).collect::<Vec<_>>();
        assert_eq!(sections.len(), 4, "{output}");
        for (query, metric) in [(1, "output_rows=1"), (2, "output_rows=2")] {
            for engine in ["DataFusion", "Substrait round-trip"] {
                let header =
                    format!("ordered#{query} [{engine}] (EXPLAIN ANALYZE) ===\n");
                let section = sections
                    .iter()
                    .find(|section| section.starts_with(&header))
                    .unwrap_or_else(|| panic!("missing {header}{output}"));
                let (_, physical_plan) = section
                    .split_once("Physical Plan with Metrics:\n")
                    .unwrap_or_else(|| {
                        panic!("missing completed physical plan in {section}")
                    });
                let root = physical_plan.lines().next().unwrap();
                assert!(
                    root.split([' ', '[', ']', ','])
                        .any(|token| token == metric),
                    "expected {metric} in root operator {root}"
                );
            }
        }

        // The table has been dropped: ignoring trailing statements would hide this error.
        std::fs::write(
            &test_case,
            format!("{sql}\nstatement ok\nINSERT INTO ordered_values VALUES (3);\n"),
        )
        .unwrap();
        for command in ["run", "bench -n 2", "explain"] {
            let result = mt_argv(command.split_whitespace().chain([
                "-q",
                test_case.to_str().unwrap(),
                "-e",
                "default",
            ]))
            .await;
            let error = match result {
                Err(error) => error,
                Ok(_) => panic!("{command} ignored a failed trailing setup statement"),
            };
            assert!(format!("{error:#}").contains("Setup statement"));
        }
    });
}

// =============================================================================
// Scale Factor Tests
// =============================================================================

#[tokio::test]
#[serial]
async fn cli_scale_selection_reads_exact_customer_cardinalities() {
    with_timeout!({
        // One real generation/registration witness; plain COUNT isolates scale
        // forwarding from pattern semantics and match-dependent row counts.
        for (scale, expected) in [("0.0001", "15"), ("0.0002", "30")] {
            let results = Cli::try_parse_from([
                "mt",
                "-s",
                scale,
                "run",
                "-q",
                "SELECT COUNT(*) AS n FROM customer",
                "-e",
                "default",
            ])
            .unwrap()
            .run()
            .await
            .unwrap()
            .into_run()
            .unwrap();
            let query = &results.results["DataFusion"].queries[0];
            assert!(query.is_success(), "{query:?}");
            assert_eq!(query.row_count, Some(1));
            assert_eq!(query.rows.as_ref().unwrap(), &[vec![expected.to_string()]]);
        }
    });
}
