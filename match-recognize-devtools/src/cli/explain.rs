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

//! `EXPLAIN` and `EXPLAIN ANALYZE` execution for selected queries and engines.

use crate::cli::engines::{
    CoreEngine, EngineSpec, ExplainPlanFormat, ExplainRenderOptions, OutputFormat,
};
use crate::cli::presort::PresortSession;
use crate::cli::results::{format_duration, print_results};
use crate::cli::setup::{
    SubcommandSetup, condition_skip_reason, execute_setup_statement,
};
use crate::cli::shared::output::{OutputWriter, prepare_output_parent};
use crate::cli::shared::{
    QueryCommand, QueryResolutionOptions, format_query_output_header,
    resolve_queries_with_options,
};
use crate::cli::{CommonArgs, EngineArgs};
use anyhow::Result;
use clap::Parser;
use datafusion::common::format::{ExplainAnalyzeCategories, MetricType};
use match_recognize_test_utils::trino_support::TrinoArgs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug, Default)]
#[command(name = "explain", alias = "e")]
pub struct ExplainArgs {
    /// Print query plans with metrics (EXPLAIN ANALYZE)
    #[arg(short = 'a', long)]
    pub analyze: bool,

    /// Physical plan format. PGJSON requires one query and one DataFusion or
    /// Substrait engine; use --output for a parseable JSON document.
    #[arg(long, value_enum, default_value = "text")]
    pub format: ExplainPlanFormat,

    /// Native metric level: summary or dev (requires --analyze).
    #[arg(long, requires = "analyze")]
    pub analyze_level: Option<MetricType>,

    /// Native metric categories: all, none, or comma-separated rows, bytes,
    /// timing, uncategorized (requires --analyze).
    #[arg(long, requires = "analyze")]
    pub analyze_categories: Option<ExplainAnalyzeCategories>,

    /// Output file for EXPLAIN/EXPLAIN ANALYZE results
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Materialize and register physically pre-sorted input tables before explaining
    #[arg(long)]
    pub presorted: bool,

    /// Query selector(s) or SQL input. Use numbers (5), comma-separated (1,3,5), ranges (15-27),
    /// or combined (1,3,15-27). Also accepts file paths, '-' for stdin, or inline SQL.
    #[arg(short, long)]
    pub query: Option<Vec<String>>,

    #[command(flatten)]
    pub engine_args: EngineArgs,
}

impl ExplainArgs {
    fn render_options(&self) -> ExplainRenderOptions {
        ExplainRenderOptions {
            format: self.format,
            analyze_level: self.analyze_level,
            analyze_categories: self.analyze_categories.clone(),
        }
    }

    fn validate_engines(&self, engines: &[EngineSpec]) -> Result<()> {
        anyhow::ensure!(
            self.analyze
                || (self.analyze_level.is_none() && self.analyze_categories.is_none()),
            "native metric selection requires --analyze"
        );
        anyhow::ensure!(
            !self.render_options().uses_native_options()
                || engines.iter().all(|engine| matches!(
                    engine.core,
                    CoreEngine::DataFusion | CoreEngine::Substrait
                )),
            "PGJSON and native metric selection require DataFusion or Substrait; Trino and DuckDB support text EXPLAIN only"
        );
        anyhow::ensure!(
            self.format != ExplainPlanFormat::Pgjson || engines.len() == 1,
            "PGJSON requires exactly one query and one engine"
        );
        Ok(())
    }

    fn validate_query_count(&self, count: usize) -> Result<()> {
        anyhow::ensure!(
            self.format != ExplainPlanFormat::Pgjson || count == 1,
            "PGJSON requires exactly one query and one engine; select one query with --query"
        );
        Ok(())
    }
}

/// Run EXPLAIN/EXPLAIN ANALYZE as a dedicated subcommand
pub async fn run(
    args: ExplainArgs,
    common: CommonArgs,
    trino_args: TrinoArgs,
) -> Result<()> {
    let overall_start = Instant::now();

    println!("MATCH_RECOGNIZE Explain");
    println!("=======================\n");

    let mut setup = SubcommandSetup::new(&args.engine_args, &common, &trino_args)?;
    args.validate_engines(&setup.engine_specs)?;
    if args.presorted {
        PresortSession::validate_engines(setup.engine_specs())?;
    }
    let queries = resolve_queries_with_options(
        &args.query,
        QueryResolutionOptions {
            dataset: common.dataset,
            ..QueryResolutionOptions::default()
        },
    )?;
    let query_count = queries
        .commands
        .iter()
        .filter(|command| command.is_query())
        .count();
    args.validate_query_count(query_count)?;
    if let Some(path) = &args.output {
        prepare_output_parent(path)?;
        queries.validate_output_path(path)?;
    }
    let commands = queries.commands;
    let pgjson = args.format == ExplainPlanFormat::Pgjson;

    let result = async {
        setup.initialize().await?;

        // Print engine configuration with detailed info
        setup.print_engines();

        // Print query information
        println!(
            "Running {} for {} query(ies)\n",
            if args.analyze {
                "EXPLAIN ANALYZE"
            } else {
                "EXPLAIN"
            },
            query_count
        );

        let explain_prefix = if args.analyze {
            "EXPLAIN ANALYZE"
        } else {
            "EXPLAIN"
        };
        let query_timeout = setup.context().query_timeout;
        let engine_order = setup.engine_order.clone();

        let mut all_results = setup.results_by_engine("explain");
        let mut writer = OutputWriter::open_prepared(args.output.as_deref())?;
        let mut presort_session = args
            .presorted
            .then(|| PresortSession::new(common.dataset, common.scale_factor));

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
            if let Some(session) = presort_session.as_mut() {
                session
                    .apply(query.presort.as_deref(), &mut setup.initialized_engines)
                    .await?;
            }
            if args.analyze {
                println!("Analyzing: {}", query.name);
                println!("{}", "-".repeat(60));
            }
            for (engine_name, engine) in &setup.initialized_engines {
                if !pgjson {
                    let header_raw = format_query_output_header(
                        query,
                        engine_name,
                        explain_prefix,
                        false,
                    );
                    let header_styled = format_query_output_header(
                        query,
                        engine_name,
                        explain_prefix,
                        true,
                    );
                    writer.write_styled(&header_raw, &header_styled)?;
                }

                if let Some(reason) =
                    condition_skip_reason(&query.conditions, engine.engine_name())
                {
                    anyhow::ensure!(
                        !pgjson,
                        "PGJSON query is skipped for {engine_name}: {reason}"
                    );
                    let skip = format!("-- Skipped via {reason}.\n\n");
                    writer.write(&skip)?;
                    if args.analyze {
                        println!("  [{engine_name}] skipped via {reason}");
                    }
                    continue;
                }

                let mut result = engine
                    .execute_query(
                        &query.sql,
                        OutputFormat::Explain {
                            analyze: args.analyze,
                            options: args.render_options(),
                        },
                        Some(&query.name),
                        Some(query_timeout),
                    )
                    .await?;

                anyhow::ensure!(
                    !pgjson || !result.is_timeout(),
                    "PGJSON EXPLAIN timed out; a completed plan is unavailable"
                );

                if args.analyze {
                    if result.is_timeout() {
                        println!(
                            "  [{engine_name}] TIMEOUT after {:.1}s",
                            query_timeout.as_secs_f64()
                        );
                    } else {
                        println!(
                            "  [{}] Duration: {:.2} ms",
                            engine_name,
                            format_duration(result.elapsed)
                        );
                    }
                }

                let plan = result.explain_output.take();
                if result.is_timeout() {
                    let message = format!(
                        "\n-- {} [{}] timed out after {:.1}s while explaining.\n",
                        query.name,
                        engine_name,
                        query_timeout.as_secs_f64()
                    );
                    writer.write(&message)?;

                    if let Some(plan) = plan {
                        writer.write("-- Partial metrics collected before timeout:\n")?;
                        writer.write(&plan)?;
                        writer.write("\n")?;
                    }
                } else if let Some(plan) = plan {
                    writer.write(&plan)?;
                    writer.write("\n")?;
                }
                if args.analyze
                    && let Some(res) = all_results.get_mut(engine_name)
                {
                    res.queries.push(result);
                }
                if engine.requires_trino_retirement() {
                    if args.analyze {
                        println!();
                    }
                    eprintln!("Remaining queries were not run after the Trino timeout; rerun them with a fresh server");
                    break 'commands;
                }
            }
            if args.analyze {
                println!();
            }
        }

        writer.flush()?;

        // Print comparison table if analyzing multiple engines
        if args.analyze {
            print_results(&all_results, &engine_order, "Analyze Comparison");
        }

        println!(
            "\nExplain output complete! (total: {:.2}s)",
            overall_start.elapsed().as_secs_f64()
        );

        Ok(())
    }
    .await;

    setup.finish(result).await
}
