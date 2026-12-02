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

//! Selected-query row previews, execution metrics, and cross-engine comparison.

use crate::cli::comparison::{
    MultiEngineComparisonResult, analyze_multi_engine_results, execute_multi_engine_refs,
    format_engine_timings,
};
use crate::cli::engines::{Engine, OutputFormat};
use crate::cli::results::{BenchmarkResults, format_duration, print_results};
use crate::cli::setup::{
    SubcommandSetup, condition_skip_reason, execute_setup_statement,
};
use crate::cli::shared::output::{OutputWriter, prepare_output_parent};
use crate::cli::shared::{
    QueryCommand, QueryResolutionOptions, format_query_output_header,
    resolve_queries_with_options,
};
use crate::cli::{CommonArgs, EngineArgs};
use anyhow::{Context, Result};
use clap::Parser;
use datafusion::sql::sqlparser::ast::{
    Expr, LimitClause, Query, SetExpr, Statement, Value, Visit, Visitor,
};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser as SqlParser;
use match_recognize_test_utils::trino_support::TrinoArgs;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Results returned from a run execution
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RunResults {
    /// Results keyed by engine display name
    pub results: HashMap<String, BenchmarkResults>,
}

#[derive(Parser, Debug, Default)]
#[command(name = "run")]
pub struct RunArgs {
    /// Output file for run results
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Query selector(s) or SQL input (alias: `--queries`).
    /// Use numbers (e.g. 5, 1,3,5, 15-27) or named IDs (e.g. C01,C07, D05-D07).
    /// Also accepts file paths, '-' for stdin, or inline SQL.
    #[arg(short, long, visible_alias = "queries", required = true)]
    pub query: Vec<String>,

    /// Compare full results across selected engines against the first engine as baseline
    #[arg(long)]
    pub compare: bool,

    /// Stop after the first mismatch, error, or timeout (requires --compare)
    #[arg(long, requires = "compare")]
    pub fail_fast: bool,

    /// Maximum rows to return and print in preview mode (ignored with --compare).
    /// Use 0 to count rows without collecting result data.
    #[arg(long, default_value = "20")]
    pub max_rows: usize,

    #[command(flatten)]
    pub engine_args: EngineArgs,
}

fn format_rows(rows: &[Vec<String>], columns: Option<&[String]>) -> String {
    if rows.is_empty() {
        return "-- Result rows: 0\n".to_string();
    }

    let count = rows.len();
    let mut out = format!("-- Result rows (showing {count} of {count}):\n");

    if let Some(cols) = columns
        && !cols.is_empty()
    {
        out.push_str(&format!("  [#] {}\n", cols.join(" | ")));
    }

    for (idx, row) in rows.iter().enumerate() {
        let rendered = row
            .iter()
            .map(|v| v.replace('\n', "\\n"))
            .collect::<Vec<_>>()
            .join(" | ");
        out.push_str(&format!("  [{}] {}\n", idx + 1, rendered));
    }

    out
}

struct FindOffset;

impl Visitor for FindOffset {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if matches!(
            query.limit_clause,
            Some(LimitClause::LimitOffset {
                offset: Some(_),
                ..
            })
        ) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

fn build_preview_sql(sql: &str, max_rows: usize, is_trino: bool) -> String {
    let Ok(mut statements) = SqlParser::parse_sql(&GenericDialect {}, sql) else {
        // Keep engine-specific syntax and original parse-error locations intact.
        return sql.to_string();
    };
    let [Statement::Query(query)] = statements.as_mut_slice() else {
        return sql.to_string();
    };
    if matches!(
        query.body.as_ref(),
        SetExpr::Insert(_) | SetExpr::Update(_) | SetExpr::Delete(_) | SetExpr::Merge(_)
    ) {
        return sql.to_string();
    }
    // DataFusion applies LIMIT before creating the SELECT INTO table.
    if matches!(query.body.as_ref(), SetExpr::Select(select) if select.into.is_some()) {
        return sql.to_string();
    }
    // FETCH WITH TIES/PERCENT and pipe operators need the original query's
    // selection semantics. Their previews are trimmed after execution instead.
    if query.fetch.is_some() || !query.pipe_operators.is_empty() {
        return sql.to_string();
    }
    // The formatter writes LIMIT before OFFSET, including in nested queries.
    // Trino requires OFFSET first, so trim the result after execution.
    if is_trino && query.visit(&mut FindOffset).is_break() {
        return sql.to_string();
    }

    let cap = Expr::value(Value::Number(max_rows.to_string(), false));
    let limit = match query
        .limit_clause
        .get_or_insert_with(|| LimitClause::LimitOffset {
            limit: None,
            offset: None,
            limit_by: vec![],
        }) {
        LimitClause::LimitOffset {
            limit, limit_by, ..
        } if limit_by.is_empty() => limit.get_or_insert_with(|| cap.clone()),
        LimitClause::OffsetCommaLimit { limit, .. } => limit,
        _ => return sql.to_string(),
    };
    let Expr::Value(value) = limit else {
        return sql.to_string();
    };
    let Value::Number(number, false) = &value.value else {
        return sql.to_string();
    };
    let Ok(rows) = number.parse::<usize>() else {
        return sql.to_string();
    };
    // Do not turn an overflowing user LIMIT into a valid capped query.
    if i64::try_from(rows).is_err() {
        return sql.to_string();
    }
    if rows > max_rows {
        *limit = cap;
    }
    // A limit on the original query keeps its ORDER BY at the result root.
    query.to_string()
}

async fn run_compare(
    commands: &[QueryCommand],
    query_count: usize,
    setup: &SubcommandSetup,
    query_timeout: Duration,
    fail_fast: bool,
    writer: &mut OutputWriter,
    results: &mut RunResults,
) -> Result<()> {
    let baseline_name = &setup.engine_order[0];
    println!(
        "Comparing {query_count} query(ies) across {} engines (baseline: {baseline_name})\n",
        setup.initialized_engines.len()
    );

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut timed_out = 0usize;
    let mut inconclusive = 0usize;
    let mut skipped = 0usize;
    let mut first_failure: Option<String> = None;

    for command in commands {
        let query = match command {
            QueryCommand::Statement(statement) => {
                execute_setup_statement(
                    statement,
                    &setup.initialized_engines,
                    query_timeout,
                )
                .await?;
                continue;
            }
            QueryCommand::Query(query) => query,
        };

        let mut eligible: Vec<(&str, &Engine)> = Vec::new();
        let mut skipped_engines: Vec<String> = Vec::new();
        for (engine_name, engine) in &setup.initialized_engines {
            if let Some(reason) =
                condition_skip_reason(&query.conditions, engine.engine_name())
            {
                skipped_engines.push(format!("{engine_name}: {reason}"));
            } else {
                eligible.push((engine_name.as_str(), engine));
            }
        }

        if eligible.len() < 2 {
            skipped += 1;
            let detail = if skipped_engines.is_empty() {
                "fewer than 2 engines eligible".to_string()
            } else {
                skipped_engines.join("; ")
            };
            writer.write(&format!("[SKIP] {} ({detail})\n", query.name))?;
            continue;
        }

        let multi =
            execute_multi_engine_refs(&eligible, &query.sql, query_timeout).await?;
        for (engine_name, _) in &eligible {
            if let Some(qr) = multi.results.get(*engine_name) {
                let mut recorded = qr.clone().with_query_name(Some(&query.name));
                recorded.query_sql = Some(query.sql.clone());
                results
                    .results
                    .get_mut(*engine_name)
                    .expect("initialized engine has a results bucket")
                    .queries
                    .push(recorded);
            }
        }

        let eligible_order: Vec<String> = eligible
            .iter()
            .map(|(name, _)| (*name).to_string())
            .collect();
        let timings = format_engine_timings(&multi, Some(&eligible_order));

        match analyze_multi_engine_results(&multi, false) {
            MultiEngineComparisonResult::Pass => {
                passed += 1;
                let row_count = multi
                    .results
                    .get(&multi.baseline_name)
                    .and_then(|result| result.row_count)
                    .unwrap_or(0);
                writer.write(&format!(
                    "[PASS] {} ({row_count} rows; {timings})\n",
                    query.name
                ))?;
            }
            MultiEngineComparisonResult::Fail { error, details } => {
                failed += 1;
                let mut report = format!("[FAIL] {} ({timings})\n", query.name);
                if !details.baseline_outcome.is_empty() {
                    report.push_str(&format!(
                        "  Baseline ({}): {}\n",
                        multi.baseline_name, details.baseline_outcome
                    ));
                }
                for (engine, diff) in &details.disagreements {
                    report.push_str(&format!("  {engine}: {diff}\n"));
                }
                writer.write(&report)?;
                first_failure.get_or_insert_with(|| format!("{}: {error}", query.name));
                if fail_fast {
                    break;
                }
            }
            MultiEngineComparisonResult::Timeout { timed_out: engines } => {
                timed_out += 1;
                writer.write(&format!(
                    "[TIMEOUT] {} (timed out: {}; {timings})\n",
                    query.name,
                    engines.join(", ")
                ))?;
                first_failure.get_or_insert_with(|| {
                    format!("{}: timed out ({})", query.name, engines.join(", "))
                });
                if fail_fast {
                    break;
                }
            }
            MultiEngineComparisonResult::Inconclusive {
                reason,
                timed_out: engines,
                successful,
            } => {
                inconclusive += 1;
                writer.write(&format!(
                    "[INCONCLUSIVE] {} ({reason}; timed out: {}; succeeded: {}; {timings})\n",
                    query.name,
                    engines.join(", "),
                    if successful.is_empty() {
                        "none".to_string()
                    } else {
                        successful.join(", ")
                    }
                ))?;
                first_failure.get_or_insert_with(|| {
                    format!("{}: inconclusive ({reason})", query.name)
                });
                if fail_fast {
                    break;
                }
            }
        }
    }

    writer.flush()?;

    println!(
        "\nComparison Summary: {passed} passed, {failed} failed, {timed_out} timed out, {inconclusive} inconclusive, {skipped} skipped"
    );
    print_results(&results.results, &setup.engine_order, "Run Comparison");

    if let Some(first) = first_failure {
        anyhow::bail!(
            "Comparison failed ({failed} failed, {timed_out} timed out, {inconclusive} inconclusive; first: {first})"
        );
    }
    Ok(())
}

/// Run SQL queries and print rows plus execution metrics.
pub async fn run(
    args: RunArgs,
    common: CommonArgs,
    trino_args: TrinoArgs,
) -> Result<RunResults> {
    let overall_start = Instant::now();

    println!("MATCH_RECOGNIZE Run");
    println!("===================\n");

    let mut setup = SubcommandSetup::new(&args.engine_args, &common, &trino_args)?;
    if args.compare {
        anyhow::ensure!(
            setup.engine_specs().len() >= 2,
            "--compare requires at least two engines (e.g. -e default -e substrait, -e default -e duckdb, or -e default -e trino)"
        );
    }
    let queries = resolve_queries_with_options(
        &Some(args.query.clone()),
        QueryResolutionOptions {
            dataset: common.dataset,
            strip_trailing_limit: false,
            ..QueryResolutionOptions::default()
        },
    )?;
    if let Some(path) = &args.output {
        prepare_output_parent(path)?;
        queries.validate_output_path(path)?;
    }
    let commands = queries.commands;
    let query_count = commands.iter().filter(|command| command.is_query()).count();

    let run_result: Result<RunResults> = async {
        setup.initialize().await?;

        setup.print_engines();

        let query_timeout = setup.context().query_timeout;
        let engine_order = setup.engine_order.clone();

        let mut results = RunResults {
            results: setup.results_by_engine("run"),
        };
        let mut writer = OutputWriter::open_prepared(args.output.as_deref())?;

        if args.compare {
            run_compare(
                &commands,
                query_count,
                &setup,
                query_timeout,
                args.fail_fast,
                &mut writer,
                &mut results,
            )
            .await?;
            println!(
                "\nRun complete! (total: {:.2}s)",
                overall_start.elapsed().as_secs_f64()
            );
            return Ok(results);
        }

        match args.max_rows {
            0 => println!("Running {query_count} query(ies) in counting-only mode\n"),
            limit => println!(
                "Running {query_count} query(ies) in row preview mode (max rows/query: {limit})\n"
            ),
        }

        'commands: for command in &commands {
            let query = match command {
                QueryCommand::Statement(statement) => {
                    execute_setup_statement(
                        statement,
                        &setup.initialized_engines,
                        query_timeout,
                    )
                    .await?;
                    continue;
                }
                QueryCommand::Query(query) => query,
            };
            println!("Running: {}", query.name);
            println!("{}", "=".repeat(60));
            for (engine_name, engine) in &setup.initialized_engines {
                let header_raw =
                    format_query_output_header(query, engine_name, "RUN", false);
                let header_styled =
                    format_query_output_header(query, engine_name, "RUN", true);
                writer.write_styled(&header_raw, &header_styled)?;

                if let Some(reason) =
                    condition_skip_reason(&query.conditions, engine.engine_name())
                {
                    let skip = format!("-- Skipped via {reason}.\n\n");
                    writer.write(&skip)?;
                    println!("  [{engine_name}] skipped via {reason}");
                    continue;
                }

                let (sql_to_execute, output_format) = if args.max_rows == 0 {
                    (query.sql.clone(), OutputFormat::Benchmark)
                } else {
                    (
                        build_preview_sql(
                            &query.sql,
                            args.max_rows,
                            matches!(engine, Engine::Trino(_)),
                        ),
                        OutputFormat::FullData,
                    )
                };

                let mut result = engine
                    .execute_query(
                        &sql_to_execute,
                        output_format,
                        Some(&query.name),
                        Some(query_timeout),
                    )
                    .await
                    .with_context(|| {
                        format!(
                            "Failed running '{}' on engine '{}'",
                            query.name, engine_name
                        )
                    })?
                    .with_query_name(Some(&query.name));
                result.query_sql = Some(sql_to_execute);

                if args.max_rows > 0
                    && let Some(rows) = result.rows.as_mut()
                {
                    rows.truncate(args.max_rows);
                    result.row_count = Some(rows.len());
                    if let Some(cell_kinds) = result.cell_kinds.as_mut() {
                        cell_kinds.truncate(rows.len());
                    }
                }

                let engine_results = results
                    .results
                    .get_mut(engine_name)
                    .expect("initialized engine has a results bucket");
                let result = engine_results.queries.push_mut(result);

                if result.is_timeout() {
                    println!(
                        "  [{}] TIMEOUT after {:.1}s",
                        engine_name,
                        query_timeout.as_secs_f64()
                    );
                    let timeout = format!(
                        "-- Timed out after {:.1}s while executing.\n\n",
                        query_timeout.as_secs_f64()
                    );
                    writer.write(&timeout)?;
                    if engine.requires_trino_retirement() {
                        println!();
                        eprintln!("Remaining queries were not run after the Trino timeout; rerun them with a fresh server");
                        break 'commands;
                    }
                    continue;
                }

                if let Some(error) = &result.error {
                    println!("  [{engine_name}] ERROR: {error}");
                    let error_text = format!("-- Error: {error}\n\n");
                    writer.write(&error_text)?;
                    continue;
                }

                let elapsed_ms = format_duration(result.elapsed);
                let row_count = result.row_count.unwrap_or_else(|| {
                    result.rows.as_ref().map(|rows| rows.len()).unwrap_or(0)
                });
                println!("  [{engine_name}] {elapsed_ms:.2} ms ({row_count} rows)");

                if args.max_rows == 0 {
                    writer.write(&format!(
                        "-- Metrics: elapsed={elapsed_ms:.2} ms, rows={row_count}\n"
                    ))?;
                    writer.write(
                        "-- Row materialization disabled (--max-rows=0).\n\n",
                    )?;
                    continue;
                }

                writer.write(&format!(
                    "-- Metrics: elapsed={:.2} ms, rows_returned={} (capped by --max-rows={})\n",
                    elapsed_ms, row_count, args.max_rows
                ))?;

                if let Some(rows) = result.rows.as_ref() {
                    writer.write(&format_rows(rows, result.columns.as_deref()))?;
                } else {
                    writer.write("-- Result rows unavailable.\n")?;
                }
                writer.write("\n")?;
            }
            println!();
        }

        writer.flush()?;

        print_results(&results.results, &engine_order, "Run Comparison");

        println!(
            "\nRun complete! (total: {:.2}s)",
            overall_start.elapsed().as_secs_f64()
        );

        Ok(results)
    }
    .await;

    setup.finish(run_result).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;

    #[tokio::test]
    async fn run_requires_query_and_validates_compare_flags() {
        let error = Cli::try_parse_from(["mt", "run"]).unwrap_err();
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
        assert!(error.to_string().contains("--query"));

        let error = Cli::try_parse_from(["mt", "run", "--fail-fast", "-q", "SELECT 1"])
            .unwrap_err();
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );

        let directory = tempfile::tempdir().unwrap();
        let stray_dir = directory.path().join("stray");
        let stray_output = stray_dir.join("report.txt");
        let error = Cli::try_parse_from([
            "mt",
            "run",
            "--compare",
            "-q",
            "SELECT 1",
            "-o",
            stray_output.to_str().unwrap(),
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("at least two engines"),
            "{error:#}"
        );
        assert!(!stray_dir.exists());
    }

    #[tokio::test]
    async fn run_compare_passes_matching_engines_and_handles_skips() {
        let directory = tempfile::tempdir().unwrap();
        let test_case = directory.path().join("compare.slt");
        let output = directory.path().join("report.txt");
        std::fs::write(
            &test_case,
            "skipif datafusion\nquery I\nSELECT 1\n----\n1\n\n\
             query I\nSELECT v FROM (VALUES (1), (2), (3)) AS t(v) ORDER BY v\n----\n1\n2\n3\n",
        )
        .unwrap();

        let results = Cli::try_parse_from([
            "mt",
            "run",
            "--compare",
            "-e",
            "default",
            "-e",
            "substrait",
            "-q",
            test_case.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
            "-p",
            "1",
        ])
        .unwrap()
        .run()
        .await
        .unwrap()
        .into_run()
        .unwrap();

        for engine in ["DataFusion", "Substrait round-trip"] {
            let queries = &results.results[engine].queries;
            assert_eq!(queries.len(), 1, "{engine}");
            assert_eq!(queries[0].row_count, Some(3), "{engine}");
        }
        let report = std::fs::read_to_string(output).unwrap();
        assert!(report.contains("[SKIP]"), "{report}");
        assert!(report.contains("[PASS]"), "{report}");
    }

    #[tokio::test]
    async fn run_compare_reports_failure_and_respects_fail_fast() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("fail_fast.txt");
        let error = Cli::try_parse_from([
            "mt",
            "run",
            "--compare",
            "--fail-fast",
            "-e",
            "default",
            "-e",
            "substrait",
            "-q",
            "SELECT missing FROM (VALUES (1)) AS t(v)",
            "-q",
            "SELECT 2",
            "-o",
            output.to_str().unwrap(),
            "-p",
            "1",
        ])
        .unwrap()
        .run()
        .await
        .unwrap_err();
        assert!(error.to_string().contains("Comparison failed"), "{error:#}");
        let report = std::fs::read_to_string(output).unwrap();
        assert!(report.contains("[FAIL]"), "{report}");
        assert!(!report.contains("[PASS]"), "{report}");
    }

    #[tokio::test]
    async fn preview_preserves_all_rows_written_by_select_into() {
        let sql = "SELECT v INTO preview_rows FROM (VALUES (1), (2)) AS t(v)";
        assert_eq!(build_preview_sql(sql, 1, false), sql);

        let result = Cli::try_parse_from([
            "mt",
            "run",
            "--max-rows",
            "1",
            "-q",
            sql,
            "-q",
            "SELECT COUNT(*) FROM preview_rows",
        ])
        .unwrap()
        .run()
        .await
        .unwrap()
        .into_run()
        .unwrap();
        let count = &result.results["DataFusion"].queries[1];
        assert_eq!(count.rows.as_ref().unwrap(), &[vec!["2"]]);
    }

    #[test]
    fn preview_caps_the_query_root_and_preserves_existing_selection() {
        for (sql, expected) in [
            (
                "SELECT n FROM t ORDER BY n DESC;",
                "SELECT n FROM t ORDER BY n DESC LIMIT 2",
            ),
            (
                "SELECT n FROM t ORDER BY n LIMIT 1 OFFSET 3",
                "SELECT n FROM t ORDER BY n LIMIT 1 OFFSET 3",
            ),
            (
                "SELECT n FROM t ORDER BY n LIMIT 7 OFFSET 3",
                "SELECT n FROM t ORDER BY n LIMIT 2 OFFSET 3",
            ),
            ("SELECT n FROM t LIMIT 0", "SELECT n FROM t LIMIT 0"),
            (
                "SELECT n FROM t LIMIT ALL OFFSET 3 ROWS",
                "SELECT n FROM t LIMIT 2 OFFSET 3 ROWS",
            ),
            (
                "SELECT n FROM t OFFSET 3 ROWS",
                "SELECT n FROM t LIMIT 2 OFFSET 3 ROWS",
            ),
            (
                "SELECT n FROM t ORDER BY n LIMIT 3, 7",
                "SELECT n FROM t ORDER BY n LIMIT 3, 2",
            ),
        ] {
            let preview = build_preview_sql(sql, 2, false);
            assert_eq!(
                SqlParser::parse_sql(&GenericDialect {}, &preview).unwrap(),
                SqlParser::parse_sql(&GenericDialect {}, expected).unwrap(),
                "{sql}"
            );
        }

        // Writes, invalid SQL and multiple statements must remain untouched. Valid FETCH,
        // expression limits and large literals may gain safe preview support;
        // their current parser fallbacks are not an API whitelist.
        for sql in [
            "SELECT 1; SELECT 2;",
            "SELECT * FROM;",
            "WITH src(v) AS (VALUES (1), (2)) INSERT INTO dst SELECT v FROM src",
        ] {
            assert_eq!(build_preview_sql(sql, 2, false), sql, "{sql}");
        }
    }

    #[test]
    fn trino_preview_preserves_offsets_at_any_query_depth() {
        for sql in [
            "SELECT n FROM t ORDER BY n OFFSET 1 ROW",
            "SELECT n FROM t ORDER BY n OFFSET 1 ROW LIMIT 5",
            "WITH c AS (SELECT n FROM t ORDER BY n OFFSET 1 ROW LIMIT 5) SELECT n FROM c ORDER BY n",
        ] {
            assert!(
                SqlParser::parse_sql(&GenericDialect {}, sql).is_ok(),
                "{sql}"
            );
            assert_eq!(build_preview_sql(sql, 2, true), sql);
        }

        assert_eq!(
            build_preview_sql("SELECT 'offset' FROM t /* OFFSET 1 */ LIMIT 5", 2, true),
            "SELECT 'offset' FROM t LIMIT 2"
        );
    }
}
