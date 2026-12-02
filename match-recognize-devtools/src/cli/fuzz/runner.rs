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

//! Runs the seeded query-generation and engine-comparison loop.

use std::time::{Duration, Instant};

use anyhow::Result;
use rand::{Rng, SeedableRng};

use super::outcome::{
    FuzzStats, IterationEvidence, OutcomeEnvironment, missing_required_features,
    process_iteration_result,
};
use super::report::print_fuzz_summary;
use super::{FuzzArgs, trino_compatibility_required};
use crate::cli::CommonArgs;
use crate::cli::comparison::{analyze_multi_engine_results, execute_multi_engine};
use crate::cli::engines::{Engine, EngineSpec};
use crate::fuzzer::{FuzzProfile, QueryGenerator};

/// Execute a seeded campaign and return its statistics after all success checks.
pub(super) async fn run_fuzz_loop(
    args: &FuzzArgs,
    common: &CommonArgs,
    engines: &[(String, Engine)],
    engine_specs: &[EngineSpec],
    start_seed: u64,
) -> Result<FuzzStats> {
    let mut stats = FuzzStats::default();
    let start = Instant::now();
    let timeout = Duration::from_secs_f64(common.timeout);
    let trino_compatible = trino_compatibility_required(engine_specs);

    for i in 0..args.iterations {
        let seed = start_seed
            .checked_add(i)
            .ok_or_else(|| anyhow::anyhow!("seed range overflows u64"))?;
        let use_precedence = should_use_precedence(args, seed);

        if use_precedence && !args.precedence {
            stats.precedence_in_normal_mode += 1;
        }

        let mut generator =
            QueryGenerator::new_for_dataset(seed, use_precedence, common.dataset)
                .with_profile(args.profile)
                .with_define_generation(args.define_generation())
                .with_trino_compatibility(trino_compatible);
        let query = generator.generate_query();
        let boundary_stress_input = generator.uses_boundary_stress_input();
        let input_limit = generator.generated_input_limit();
        let feature_tags = generator
            .query_metadata
            .as_ref()
            .map(|metadata| metadata.feature_tags().to_vec())
            .unwrap_or_default();
        stats.record_features(&feature_tags);

        print!("[{:3}/{}] Seed {}: ", i + 1, args.iterations, seed);

        let precedence_marker = if use_precedence && !args.precedence {
            " (P)"
        } else {
            ""
        };
        let input_marker = if boundary_stress_input {
            stats.record_boundary_stress_input();
            format!(" [rows={input_limit}]")
        } else {
            String::new()
        };
        let iteration_marker = format!("{precedence_marker}{input_marker}");

        // Execute the query on every selected engine.
        let multi_results = execute_multi_engine(engines, &query, timeout).await?;
        let iteration_result = analyze_multi_engine_results(&multi_results, true);

        // Process result and update statistics
        let should_break = process_iteration_result(
            iteration_result,
            &multi_results,
            &mut stats,
            IterationEvidence {
                seed,
                query: &query,
                feature_tags: &feature_tags,
                marker: &iteration_marker,
            },
            OutcomeEnvironment {
                args,
                common,
                engine_specs,
                engines,
                timeout,
            },
        );

        if should_break.await? {
            break;
        }
    }

    // Print summary
    print_fuzz_summary(
        &stats,
        args,
        start_seed,
        start.elapsed(),
        common,
        engines,
        engine_specs,
    );

    // Fail the command when results disagree, no conclusive comparison exists,
    // or required features were not exercised.
    check_fuzz_outcome(&stats, args)?;

    Ok(stats)
}

pub(super) fn check_fuzz_outcome(stats: &FuzzStats, args: &FuzzArgs) -> Result<()> {
    // Report correctness/timeout failures before missing feature coverage so an
    // early stop (e.g. --fail-fast) does not mask the primary failure.
    if stats.has_failure(args.allow_timeouts) {
        let bucket_summary = stats
            .timeout_bucket_error_summary()
            .map(|summary| format!("; timeout confidence buckets: {summary}"))
            .unwrap_or_default();
        anyhow::bail!(
            "fuzz found {} failure(s), {} timeout(s), and {} inconclusive outcome(s){}",
            stats.failed,
            stats.timed_out,
            stats.inconclusive,
            bucket_summary
        );
    }

    let missing_features = missing_required_features(stats, &args.required_features);
    if !missing_features.is_empty() {
        anyhow::bail!(
            "fuzz did not exercise required feature(s): {}",
            missing_features
                .iter()
                .map(|feature| feature.name())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    Ok(())
}

/// Decide deterministically whether this iteration uses precedence mode.
///
/// Explicit precedence mode always wins. Balanced and optimizer-heavy runs use
/// the seed to select precedence mode for 20% of their iterations.
pub(super) fn should_use_precedence(args: &FuzzArgs, seed: u64) -> bool {
    if args.precedence {
        true
    } else {
        if !matches!(
            args.profile,
            FuzzProfile::Balanced | FuzzProfile::OptimizerHeavy
        ) {
            return false;
        }
        // A separate seeded RNG keeps this choice reproducible without changing
        // the random sequence used to generate the query itself.
        let mut temp_rng = rand::rngs::StdRng::seed_from_u64(seed.wrapping_add(999999));
        temp_rng.random_bool(0.20) // 20% chance for precedence test in normal mode
    }
}
