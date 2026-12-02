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

//! Seeded query generation and single- or multi-engine result checking.

mod corpus;
mod generation;
mod minimizer;
mod outcome;
mod report;
mod runner;
#[cfg(test)]
mod stateful;
#[cfg(test)]
mod tests;

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use match_recognize_test_utils::trino_support::TrinoArgs;

use crate::cli::engines::{CoreEngine, EngineSpec};
use crate::cli::setup::SubcommandSetup;
use crate::cli::{CommonArgs, EngineArgs};
use crate::fuzzer::{DefineGeneration, FuzzProfile, QueryFeatureTag};

#[derive(Parser, Debug)]
pub struct FuzzArgs {
    /// Write seeded SQL and provenance without initializing engines or datasets.
    #[arg(long, value_name = "DIRECTORY")]
    pub generate_only: Option<PathBuf>,

    /// Semantic DEFINE grammar (defaults to match-aware).
    #[arg(long, value_enum)]
    pub define_generation: Option<DefineGeneration>,
    /// Number of test iterations (minimum 1)
    #[arg(
        short = 'n',
        long,
        default_value = "100",
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub iterations: u64,

    /// Random seed for reproducibility
    #[arg(short = 'S', long)]
    pub seed: Option<u64>,

    /// Stop on the first non-pass outcome
    #[arg(short = 'f', long)]
    pub fail_fast: bool,

    /// Save non-Trino timeouts without failing the final command status
    ///
    /// A Trino timeout always aborts the command and retires its managed server.
    #[arg(long)]
    pub allow_timeouts: bool,

    /// Show all queries and results
    #[arg(short, long)]
    pub verbose: bool,

    /// Generate bounded precedence-test queries with per-row Boolean DEFINEs
    #[arg(short = 'P', long)]
    pub precedence: bool,

    /// Risk-focused generation profile
    #[arg(long, default_value = "balanced", value_parser = parse_fuzz_profile)]
    pub profile: FuzzProfile,

    /// Require a generated query feature to appear at least once across the run
    #[arg(long = "require-feature", value_parser = parse_query_feature_tag)]
    pub required_features: Vec<QueryFeatureTag>,

    /// Directory for saved failed, timed-out, and inconclusive SQL cases
    #[arg(long, default_value = "target/match-recognize-fuzz-corpus")]
    pub failure_corpus: PathBuf,

    /// Do not save failed, timed-out, or inconclusive SQL cases
    #[arg(long)]
    pub no_failure_corpus: bool,

    /// Keep the original input LIMIT in saved SQL cases
    #[arg(long)]
    pub no_minimize_failure_corpus: bool,

    #[command(flatten)]
    pub engine_args: EngineArgs,
}

impl FuzzArgs {
    pub(super) fn define_generation(&self) -> DefineGeneration {
        self.define_generation.unwrap_or_default()
    }

    fn validate_generation(&self) -> anyhow::Result<()> {
        let policy = self.define_generation();
        if policy == DefineGeneration::Static
            && matches!(
                self.profile,
                FuzzProfile::DeferredHeavy | FuzzProfile::PathHistoryHeavy
            )
        {
            anyhow::bail!(
                "profile '{}' requires generation of match-aware DEFINEs",
                self.profile.name()
            );
        }
        // These tags come exclusively from the match-aware DEFINE productions.
        // Path-history coverage additionally requires a cross-symbol aggregate
        // DEFINE. Input PREV/NEXT and aggregate/navigation MEASURES are shared
        // grammar, so their tags must remain valid for static generation.
        if policy == DefineGeneration::Static
            && let Some(feature) = self.required_features.iter().find(|feature| {
                matches!(
                    feature,
                    QueryFeatureTag::AggregateDefine
                        | QueryFeatureTag::StatefulAggregateDefine
                        | QueryFeatureTag::CrossSymbolAggregateDefine
                        | QueryFeatureTag::PathHistoryReconstruction
                )
            })
        {
            anyhow::bail!(
                "required feature '{}' cannot be generated with --define-generation static; use --define-generation match-aware",
                feature.name()
            );
        }
        Ok(())
    }
}

impl Default for FuzzArgs {
    fn default() -> Self {
        Self {
            generate_only: None,
            define_generation: None,
            iterations: 100,
            seed: None,
            fail_fast: false,
            allow_timeouts: false,
            verbose: false,
            precedence: false,
            profile: FuzzProfile::Balanced,
            required_features: Vec::new(),
            failure_corpus: PathBuf::from("target/match-recognize-fuzz-corpus"),
            no_failure_corpus: false,
            no_minimize_failure_corpus: false,
            engine_args: EngineArgs::default(),
        }
    }
}

fn parse_query_feature_tag(value: &str) -> std::result::Result<QueryFeatureTag, String> {
    QueryFeatureTag::from_name(value).ok_or_else(|| {
        let valid = QueryFeatureTag::ALL
            .into_iter()
            .map(QueryFeatureTag::name)
            .collect::<Vec<_>>()
            .join(", ");
        format!("unknown query feature '{value}'. Valid features: {valid}")
    })
}

fn parse_fuzz_profile(value: &str) -> std::result::Result<FuzzProfile, String> {
    FuzzProfile::from_name(value).ok_or_else(|| {
        let valid = FuzzProfile::ALL
            .into_iter()
            .map(FuzzProfile::name)
            .collect::<Vec<_>>()
            .join(", ");
        format!("unknown fuzz profile '{value}'. Valid profiles: {valid}")
    })
}

fn trino_compatibility_required(engine_specs: &[EngineSpec]) -> bool {
    engine_specs
        .iter()
        .any(|spec| spec.core == CoreEngine::Trino)
}

/// Run the fuzz testing subcommand.
pub async fn run(
    args: FuzzArgs,
    common: CommonArgs,
    trino_args: TrinoArgs,
) -> Result<()> {
    let start_seed = args.seed.unwrap_or_else(|| {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
    });

    args.validate_generation()?;
    if let Some(directory) = &args.generate_only {
        return generation::write_corpus(&args, &common, start_seed, directory);
    }
    let mut setup = SubcommandSetup::new(&args.engine_args, &common, &trino_args)?;
    let result = async {
        setup.initialize().await?;
        let engine_specs = setup.engine_specs().to_vec();
        report::print_fuzz_config(&args, &common, &engine_specs, start_seed);
        runner::run_fuzz_loop(
            &args,
            &common,
            &setup.initialized_engines,
            &engine_specs,
            start_seed,
        )
        .await
    }
    .await;

    setup.finish(result).await.map(|_| ())
}
