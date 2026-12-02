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

//! Clap commands and shared types for `matchtool`.
//!
//! - **`engines`**: Engine profiles (`EngineSpec`) and execution dispatch (`Engine`)
//! - **`setup`**: Unified setup via `SubcommandSetup` (engines, TPC data, Trino)
//! - **`shared`**: Query resolution, output formatting, common utilities
//! - **`results`**: `QueryResult` and `BenchmarkResults` types
//!
//! Query commands resolve inputs before acquiring resources. A
//! [`setup::SubcommandSetup`] handles initialization and cleanup. Commands
//! capture initialization, execution, and output errors and pass the result to
//! `finish`. Cleanup also runs after partial initialization, preserving both
//! failures when command execution and cleanup fail.

pub mod bench;
pub mod comparison;
pub mod engines;
pub mod explain;
pub mod fuzz;
mod memory_limit;
pub use memory_limit::CliMemoryLimit;
pub mod presort;
pub mod results;
pub mod run;
pub mod setup;
pub mod shared;

#[cfg(test)]
mod stateful_tests;
#[cfg(test)]
mod tests;

use clap::{Parser, Subcommand};
use engines::EngineSpec;
use match_recognize_test_utils::tpc_data::TpcDataset;
use match_recognize_test_utils::tpcds_tables::tpcds_schema_name_for_scale;
use match_recognize_test_utils::trino_support::TrinoArgs;

/// Maximum supported TPC-derived scale factor
pub const MAX_SCALE_FACTOR: f64 = 10.0;

/// Arguments shared across all subcommands
#[derive(Parser, Debug, Clone, PartialEq)]
#[command(name = "common")]
pub struct CommonArgs {
    /// TPC-derived dataset to use for generated tables
    #[arg(long, default_value = "tpch", value_enum, global = true)]
    pub dataset: TpcDataset,

    /// TPC-derived scale factor (TPC-DS supports 0.01 or positive integers)
    #[arg(short = 's', long, default_value = "0.01", global = true, value_parser = parse_scale_factor)]
    pub scale_factor: f64,

    /// Query timeout in seconds
    #[arg(short = 't', long, default_value = "60", global = true)]
    pub timeout: f64,

    /// Positive number of partitions for query execution
    #[arg(short = 'p', long, global = true)]
    pub partitions: Option<usize>,

    /// DataFusion execution batch size
    #[arg(long = "batch-size", global = true)]
    pub batch_size: Option<usize>,

    /// Shared DataFusion/Substrait memory pool (bytes, KiB/MiB/GiB, or unbounded)
    #[arg(long, global = true, value_name = "SIZE|unbounded", default_value_t)]
    pub memory_limit: CliMemoryLimit,

    /// Disable colored output
    #[arg(short = 'C', long = "no-color", global = true)]
    pub no_color: bool,
}

/// Parse and validate scale factor
fn parse_scale_factor(s: &str) -> Result<f64, String> {
    let scale: f64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a valid number"))?;
    validate_scale_factor(scale)?;
    Ok(scale)
}

fn validate_scale_factor(scale: f64) -> Result<(), String> {
    if scale <= 0.0 {
        return Err("scale factor must be positive".to_string());
    }
    if scale > MAX_SCALE_FACTOR {
        return Err(format!(
            "scale factor {scale} exceeds maximum of {MAX_SCALE_FACTOR} (would require too much memory)"
        ));
    }
    if !scale.is_finite() {
        return Err("scale factor must be finite".to_string());
    }
    Ok(())
}

/// Calculate recommended Trino memory limit based on scale factor.
///
/// The default is 6GB through SF0.1 and 8GB through SF1. Above SF1, add 2GB per
/// additional scale unit, rounding up to whole gigabytes and capping at 32GB.
///
/// | Scale Factor | Approx Lineitem Rows | Recommended Memory |
/// |--------------|---------------------|-------------------|
/// | 0.01 (tiny)  | ~60K                | 6GB               |
/// | 0.1          | ~600K               | 6GB               |
/// | 1.0 (SF1)    | ~6M                 | 8GB               |
/// | 10.0 (SF10)  | ~60M                | 26GB              |
pub fn trino_memory_for_scale(scale_factor: f64) -> String {
    if scale_factor <= 0.1 {
        "6GB".to_string()
    } else if scale_factor <= 1.0 {
        "8GB".to_string()
    } else {
        // For SF > 1, scale memory linearly: 8GB + (scale-1) * 2GB
        // Keep the recommendation at or below 32GB.
        let gb = 8 + ((scale_factor - 1.0) * 2.0).ceil() as u32;
        format!("{}GB", gb.min(32)) // Cap at 32GB
    }
}

/// Calculate recommended Trino memory limit for a selected TPC-derived dataset.
pub fn trino_memory_for_dataset_scale(dataset: TpcDataset, scale_factor: f64) -> String {
    match dataset {
        TpcDataset::Tpch => trino_memory_for_scale(scale_factor),
        TpcDataset::Tpcds => {
            let scale_memory = trino_memory_for_scale(scale_factor);
            if scale_memory == "6GB" {
                "8GB".to_string()
            } else {
                scale_memory
            }
        }
    }
}

/// Engine selection arguments shared by query-executing subcommands
#[derive(Parser, Debug, Clone, Default, PartialEq)]
pub struct EngineArgs {
    /// Engine profile(s) to run [default: default]
    #[arg(
        short = 'e',
        long = "engine-profile",
        alias = "engine",
        value_name = "PROFILE",
        long_help = engines::engine_profile_help()
    )]
    pub profiles: Vec<String>,
}

impl Default for CommonArgs {
    fn default() -> Self {
        Self {
            dataset: TpcDataset::Tpch,
            scale_factor: 0.01,
            timeout: 60.0,
            partitions: None,
            batch_size: None,
            memory_limit: CliMemoryLimit::default(),
            no_color: false,
        }
    }
}

impl EngineArgs {
    /// True when any engine profile was explicitly provided.
    pub fn has_explicit_selection(&self) -> bool {
        !self.profiles.is_empty()
    }

    /// Resolve the naturally ordered repeatable selectors, or use the default
    /// engine profile when no selector was provided.
    pub fn resolve_profiles(&self) -> anyhow::Result<Vec<EngineSpec>> {
        if self.has_explicit_selection() {
            EngineSpec::resolve_profiles(&self.profiles)
        } else {
            Ok(EngineSpec::default_engines())
        }
    }
}

impl CommonArgs {
    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.timeout.is_finite() || self.timeout <= 0.0 {
            anyhow::bail!("timeout must be a positive finite number of seconds");
        }
        std::time::Duration::try_from_secs_f64(self.timeout)
            .map_err(|_| anyhow::anyhow!("timeout exceeds the supported duration"))?;
        validate_scale_factor(self.scale_factor).map_err(|e| anyhow::anyhow!(e))?;
        if matches!(self.batch_size, Some(0)) {
            anyhow::bail!("batch size must be greater than 0");
        }
        if matches!(self.partitions, Some(0)) {
            anyhow::bail!("partition count must be greater than 0");
        }
        if matches!(self.dataset, TpcDataset::Tpcds) {
            tpcds_schema_name_for_scale(self.scale_factor)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        Ok(())
    }

    pub fn partitions_or_default(&self) -> usize {
        self.partitions.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
    }
}

/// Test, benchmark, and inspect MATCH_RECOGNIZE queries.
#[derive(Parser, Debug)]
#[command(
    name = "matchtool",
    about = "MATCH_RECOGNIZE testing toolkit for DataFusion",
    version,
    propagate_version = true
)]
pub struct Cli {
    #[command(flatten)]
    pub common: CommonArgs,

    #[command(flatten)]
    pub trino: TrinoArgs,

    #[command(subcommand)]
    pub command: Command,
}

/// CLI subcommands
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Benchmark queries across selected engines (or list built-in queries with --list)
    #[command(visible_alias = "b")]
    Bench(bench::BenchArgs),

    /// Print query plans (EXPLAIN/EXPLAIN ANALYZE)
    #[command(visible_alias = "x")]
    Explain(explain::ExplainArgs),

    /// Fuzz random MATCH_RECOGNIZE queries
    #[command(visible_alias = "f")]
    Fuzz(fuzz::FuzzArgs),

    /// Execute query and print result rows with metrics (or compare engines with --compare)
    #[command(visible_alias = "r")]
    Run(run::RunArgs),
}

impl Cli {
    /// Run the command and return its full results to the caller.
    pub async fn run(self) -> anyhow::Result<CliResult> {
        self.dispatch(true).await
    }

    /// Print the command's output and write any requested result files.
    pub async fn run_for_terminal(self) -> anyhow::Result<()> {
        self.dispatch(false).await.map(|_| ())
    }

    async fn dispatch(self, return_results: bool) -> anyhow::Result<CliResult> {
        if self.common.no_color {
            console::set_colors_enabled(false);
            console::set_colors_enabled_stderr(false);
        }
        self.common.validate()?;

        match self.command {
            Command::Bench(args) => {
                let capture_invocation = return_results || args.output.is_some();
                let results = bench::run_with_invocation(
                    args,
                    self.common,
                    self.trino,
                    capture_invocation,
                )
                .await?;
                Ok(CliResult::Bench(results))
            }
            Command::Explain(args) => {
                explain::run(args, self.common, self.trino).await?;
                Ok(CliResult::Explain)
            }
            Command::Fuzz(args) => {
                fuzz::run(args, self.common, self.trino).await?;
                Ok(CliResult::Fuzz)
            }
            Command::Run(args) => {
                let results = run::run(args, self.common, self.trino).await?;
                Ok(CliResult::Run(results))
            }
        }
    }
}

/// Result type for CLI commands
#[derive(Debug)]
pub enum CliResult {
    Bench(bench::BenchRunResults),
    Explain,
    Fuzz,
    Run(run::RunResults),
}

impl CliResult {
    /// Return benchmark results when this came from `bench`.
    pub fn into_bench(self) -> Option<bench::BenchRunResults> {
        match self {
            CliResult::Bench(results) => Some(results),
            _ => None,
        }
    }

    /// Return query results when this came from `run`.
    pub fn into_run(self) -> Option<run::RunResults> {
        match self {
            CliResult::Run(results) => Some(results),
            _ => None,
        }
    }
}
