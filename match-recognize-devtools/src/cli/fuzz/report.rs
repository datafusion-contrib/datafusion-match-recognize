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

//! Fuzz configuration, summary, and reproduction rendering.

use std::time::Duration;

use super::outcome::{FuzzStats, TimeoutConfidenceBucket, missing_required_features};
use super::{FuzzArgs, trino_compatibility_required};
use crate::cli::CommonArgs;
use crate::cli::engines::{CoreEngine, Engine, EngineSpec};
use crate::fuzzer::{FuzzProfile, QueryFeatureTag};
use datafusion_sql_testing::cli::{
    print_box_header, print_config_bool_line, print_config_line, print_separator,
    print_stat_line,
};
use match_recognize_test_utils::tpc_data::TpcDataset;

/// Print fuzz test configuration
pub(super) fn print_fuzz_config(
    args: &FuzzArgs,
    common: &CommonArgs,
    engine_specs: &[EngineSpec],
    start_seed: u64,
) {
    println!("\n🎲 MATCH_RECOGNIZE Fuzz Testing\n");
    println!("⚙️  Configuration:");
    print_config_line("🔄", "Iterations", &args.iterations.to_string());
    print_config_line("🌱", "Start seed", &start_seed.to_string());
    print_config_line("⏱️", "Timeout", &format!("{:.2}s", common.timeout));
    if args.allow_timeouts {
        print_config_line(
            "⏱️",
            "Timeout status",
            "reported and saved; allowed at exit",
        );
    }

    let engine_names: Vec<String> =
        engine_specs.iter().map(|s| s.display_name()).collect();
    print_config_line("🛠️", "Engines", &engine_names.join(", "));

    // The first selected engine is the comparison baseline.
    if engine_names.len() > 1 {
        print_config_line("📊", "Baseline", &engine_names[0]);
    }
    if let Some(batch_size) = common.batch_size {
        print_config_line("📦", "Batch size", &batch_size.to_string());
    }

    print_config_bool_line(
        args.fail_fast,
        "⚡",
        "🐌",
        "Fail-fast",
        "enabled",
        "disabled",
    );
    print_config_bool_line(args.verbose, "🔊", "🔇", "Verbose", "enabled", "disabled");
    print_config_bool_line(
        args.precedence,
        "🎯",
        "🎲",
        "Force precedence",
        "enabled for all queries (per-row Boolean DEFINEs)",
        "disabled",
    );
    print_config_line("🧭", "Profile", args.profile.name());
    print_config_line("", "DEFINE generation", args.define_generation().name());
    if !args.required_features.is_empty() {
        let required = args
            .required_features
            .iter()
            .map(|feature| feature.name())
            .collect::<Vec<_>>()
            .join(", ");
        print_config_line("📌", "Required features", &required);
    }
    if args.no_failure_corpus {
        print_config_line("🗂️", "Failure corpus", "disabled");
    } else {
        print_config_line(
            "🗂️",
            "Failure corpus",
            &args.failure_corpus.display().to_string(),
        );
        print_config_bool_line(
            !args.no_minimize_failure_corpus,
            "✂️",
            "📄",
            "Corpus minimization",
            "enabled",
            "disabled",
        );
    }
    print_config_bool_line(
        trino_compatibility_required(engine_specs),
        "🤝",
        "🧪",
        "Trino-compatible SQL",
        "enabled",
        "disabled",
    );

    // Print mechanism config from the first non-default DataFusion profile.
    for spec in engine_specs {
        if spec.core == CoreEngine::DataFusion && spec.flags.any_set() {
            println!();
            println!("🔧 {} Mechanisms:", spec.display_name());
            for (label, enabled) in spec.flags.mechanism_display_states() {
                print_config_bool_line(enabled, "✅", "❌", label, "enabled", "disabled");
            }
            break;
        }
    }
    println!();
}

/// Print fuzz test summary
pub(super) fn print_fuzz_summary(
    stats: &FuzzStats,
    args: &FuzzArgs,
    start_seed: u64,
    elapsed: Duration,
    common: &CommonArgs,
    engines: &[(String, Engine)],
    engine_specs: &[EngineSpec],
) {
    println!("\n\n");
    print_box_header("FUZZ TEST RESULTS", 51);

    // Show engines if multiple
    if engines.len() > 1 {
        let engine_names: Vec<_> = engines.iter().map(|(n, _)| n.as_str()).collect();
        println!(
            "Engines: {} (baseline: {})",
            engine_names.join(", "),
            engine_names[0]
        );
        println!();
    }

    if args.fail_fast && stats.completed_iterations() < args.iterations {
        println!(
            "Iterations: {} of {} (stopped early)",
            stats.completed_iterations(),
            args.iterations
        );
    } else {
        println!("Total iterations: {}", args.iterations);
    }

    print_stat_line("✅", "Passed", stats.passed);
    print_stat_line("❌", "Failed", stats.failed);
    print_stat_line("⏱️", "Timeout", stats.timed_out);
    print_stat_line("❔", "Inconclusive", stats.inconclusive);
    if stats.precedence_in_normal_mode > 0 && !args.precedence {
        print_stat_line(
            "🎯",
            "Precedence",
            format!(
                "{} (mixed into normal mode)",
                stats.precedence_in_normal_mode
            ),
        );
    }
    if stats.boundary_stress_inputs > 0 {
        print_stat_line("🧱", "Boundary rows", stats.boundary_stress_inputs);
    }
    if !stats.timeout_confidence_buckets.is_empty() {
        println!("\nTimeout confidence buckets:");
        for bucket in TimeoutConfidenceBucket::ALL {
            let count = stats
                .timeout_confidence_buckets
                .get(&bucket)
                .map(Vec::len)
                .unwrap_or(0);
            if count > 0 {
                println!(
                    "  - {:35} {:5} ({})",
                    bucket.label(),
                    count,
                    bucket.confidence_meaning()
                );
            }
        }
    }
    if !stats.feature_counts.is_empty() {
        println!("\nFeature coverage:");
        for feature in QueryFeatureTag::ALL {
            let count = stats.feature_counts.get(&feature).copied().unwrap_or(0);
            if count > 0 {
                let percent =
                    (count as f64 / stats.completed_iterations().max(1) as f64) * 100.0;
                println!("  - {:34} {:5} ({:5.1}%)", feature.name(), count, percent);
            }
        }
    }
    let missing_features = missing_required_features(stats, &args.required_features);
    if !missing_features.is_empty() {
        println!("\nMissing required features:");
        for feature in missing_features {
            println!("  - {}", feature.name());
        }
    }
    print_separator('━', 16);
    print_stat_line("⏱️", "Duration", format!("{elapsed:?}"));
    println!("{}", "═".repeat(51));

    if !stats.timeout_confidence_buckets.is_empty() {
        println!("\n⏱️  Timeout confidence seeds (reproduce with --seed N):");
        for bucket in TimeoutConfidenceBucket::ALL {
            let Some(cases) = stats.timeout_confidence_buckets.get(&bucket) else {
                continue;
            };
            if cases.is_empty() {
                continue;
            }
            println!("  {} ({})", bucket.label(), bucket.confidence_meaning());
            for (seed, detail) in cases.iter().take(10) {
                println!("    - Seed {seed}: {detail}");
            }
        }
    }

    if !stats.failures.is_empty() {
        println!("\n⚠️  Failed seeds (reproduce with --seed N):");
        for (seed, error) in stats.failures.iter().take(10) {
            println!("  - Seed {seed}: {error}");
        }
    }

    if !stats.corpus_artifacts.is_empty() {
        println!("\n🗂️  Saved fuzz corpus artifacts:");
        for path in stats.corpus_artifacts.iter().take(10) {
            println!("  - {}", path.display());
        }
    }

    println!("\n💡 To reproduce a specific test:");
    let seed = first_reproduction_seed(stats, start_seed);
    println!(
        "   {}\n",
        reproduction_command(seed, args, common, engine_specs)
    );
}

pub(super) fn first_reproduction_seed(stats: &FuzzStats, start_seed: u64) -> u64 {
    stats
        .failures
        .iter()
        .chain(stats.timeouts.iter())
        .chain(stats.inconclusive_cases.iter())
        .map(|(seed, _)| *seed)
        .min()
        .unwrap_or(start_seed)
}

pub(super) fn reproduction_command(
    seed: u64,
    args: &FuzzArgs,
    common: &CommonArgs,
    engine_specs: &[EngineSpec],
) -> String {
    let mut parts = vec!["cargo mt".to_string()];

    if matches!(common.dataset, TpcDataset::Tpcds) {
        parts.push("--dataset".to_string());
        parts.push(common.dataset.dir_name().to_string());
    }
    if common.scale_factor != CommonArgs::default().scale_factor {
        parts.push("--scale-factor".to_string());
        parts.push(format_float_arg(common.scale_factor));
    }
    if common.timeout != CommonArgs::default().timeout {
        parts.push("--timeout".to_string());
        parts.push(format_float_arg(common.timeout));
    }
    if common.memory_limit != CommonArgs::default().memory_limit {
        parts.extend(["--memory-limit".to_owned(), common.memory_limit.to_string()]);
    }
    if let Some(partitions) = common.partitions {
        parts.push("--partitions".to_string());
        parts.push(partitions.to_string());
    }
    if let Some(batch_size) = common.batch_size {
        parts.push("--batch-size".to_string());
        parts.push(batch_size.to_string());
    }

    parts.push("fuzz".to_string());
    parts.extend([
        "--define-generation".into(),
        args.define_generation().name().into(),
    ]);
    if args.allow_timeouts {
        parts.push("--allow-timeouts".to_string());
    }

    if args.precedence {
        parts.push("-P".to_string());
    }
    if args.profile != FuzzProfile::Balanced {
        parts.push("--profile".to_string());
        parts.push(args.profile.name().to_string());
    }
    let specs = match engine_specs {
        [spec] if spec.to_profile_selector() == "default" => &[][..],
        specs => specs,
    };
    for spec in specs {
        parts.push("--engine-profile".to_string());
        parts.push(spec.to_profile_selector());
    }

    parts.push("--seed".to_string());
    parts.push(seed.to_string());
    parts.push("-n".to_string());
    parts.push("1".to_string());
    parts.join(" ")
}

fn format_float_arg(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        value.to_string()
    }
}
