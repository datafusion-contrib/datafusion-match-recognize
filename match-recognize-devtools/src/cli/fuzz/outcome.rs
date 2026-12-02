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

//! Classifies engine outcomes and tracks results across a fuzz run.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;

use super::FuzzArgs;
use super::corpus::{CorpusArtifact, CorpusContext, write_failure_corpus};
use super::minimizer::{CorpusOutcomeKind, minimize_failure_query};
use crate::cli::CommonArgs;
use crate::cli::comparison::{
    MultiEngineComparisonResult, MultiEngineResults, format_engine_timings,
};
use crate::cli::engines::{Engine, EngineSpec};
use crate::fuzzer::QueryFeatureTag;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TimeoutConfidenceBucket {
    SingleEngineTimeout,
    AllEnginesTimedOut,
    BaselineOnlyTimeout,
    ComparisonOnlyTimeout,
    MixedPartialTimeout,
}

impl TimeoutConfidenceBucket {
    pub(super) const ALL: [Self; 5] = [
        Self::SingleEngineTimeout,
        Self::AllEnginesTimedOut,
        Self::BaselineOnlyTimeout,
        Self::ComparisonOnlyTimeout,
        Self::MixedPartialTimeout,
    ];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::SingleEngineTimeout => "single-engine timeout",
            Self::AllEnginesTimedOut => "all engines timed out",
            Self::BaselineOnlyTimeout => "baseline-only timeout",
            Self::ComparisonOnlyTimeout => "comparison-only timeout",
            Self::MixedPartialTimeout => "mixed partial timeout",
        }
    }

    pub(super) const fn confidence_meaning(self) -> &'static str {
        match self {
            Self::SingleEngineTimeout => "single-engine stability gap",
            Self::AllEnginesTimedOut => "expected stress/no cross-engine evidence",
            Self::BaselineOnlyTimeout => "baseline performance gap",
            Self::ComparisonOnlyTimeout => "comparison-engine performance gap",
            Self::MixedPartialTimeout => "partial coverage across engines",
        }
    }
}

/// Statistics collected during fuzz test execution
#[derive(Debug, Default)]
pub(super) struct FuzzStats {
    pub(super) passed: u64,
    pub(super) timed_out: u64,
    pub(super) inconclusive: u64,
    inconclusive_without_timeout: u64,
    pub(super) failed: u64,
    pub(super) precedence_in_normal_mode: u64,
    pub(super) boundary_stress_inputs: u64,
    pub(super) feature_counts: BTreeMap<QueryFeatureTag, u64>,
    pub(super) failures: Vec<(u64, String)>,
    pub(super) timeouts: Vec<(u64, String)>,
    pub(super) inconclusive_cases: Vec<(u64, String)>,
    pub(super) timeout_confidence_buckets:
        BTreeMap<TimeoutConfidenceBucket, Vec<(u64, String)>>,
    pub(super) corpus_artifacts: Vec<PathBuf>,
}

impl FuzzStats {
    pub(super) fn has_failure(&self, allow_timeouts: bool) -> bool {
        self.failed > 0
            || self.inconclusive_without_timeout > 0
            || (!allow_timeouts && (self.timed_out > 0 || self.inconclusive > 0))
    }

    pub(super) fn completed_iterations(&self) -> u64 {
        self.passed + self.timed_out + self.inconclusive + self.failed
    }

    pub(super) fn record_pass(&mut self) {
        self.passed += 1;
    }

    pub(super) fn record_timeout(
        &mut self,
        seed: u64,
        detail: String,
        bucket: TimeoutConfidenceBucket,
    ) {
        self.timed_out += 1;
        self.timeouts.push((seed, detail.clone()));
        self.timeout_confidence_buckets
            .entry(bucket)
            .or_default()
            .push((seed, detail));
    }

    pub(super) fn record_inconclusive(
        &mut self,
        seed: u64,
        detail: String,
        bucket: Option<TimeoutConfidenceBucket>,
    ) {
        self.inconclusive += 1;
        self.inconclusive_cases.push((seed, detail.clone()));
        if let Some(bucket) = bucket {
            self.timeout_confidence_buckets
                .entry(bucket)
                .or_default()
                .push((seed, detail));
        } else {
            self.inconclusive_without_timeout += 1;
        }
    }

    pub(super) fn record_failure(&mut self, seed: u64, error: String) {
        self.failed += 1;
        self.failures.push((seed, error));
    }

    pub(super) fn record_boundary_stress_input(&mut self) {
        self.boundary_stress_inputs += 1;
    }

    pub(super) fn record_features(&mut self, features: &[QueryFeatureTag]) {
        for feature in features {
            *self.feature_counts.entry(*feature).or_default() += 1;
        }
    }

    pub(super) fn record_corpus_artifact(&mut self, path: PathBuf) {
        self.corpus_artifacts.push(path);
    }

    pub(super) fn timeout_bucket_error_summary(&self) -> Option<String> {
        if self.timeout_confidence_buckets.is_empty() {
            return None;
        }

        Some(
            TimeoutConfidenceBucket::ALL
                .into_iter()
                .filter_map(|bucket| {
                    let count = self.timeout_confidence_buckets.get(&bucket)?.len();
                    (count > 0).then(|| format!("{}={count}", bucket.label()))
                })
                .collect::<Vec<_>>()
                .join(", "),
        )
    }
}

pub(super) fn missing_required_features(
    stats: &FuzzStats,
    required_features: &[QueryFeatureTag],
) -> Vec<QueryFeatureTag> {
    required_features
        .iter()
        .copied()
        .filter(|feature| stats.feature_counts.get(feature).copied().unwrap_or(0) == 0)
        .collect()
}

pub(super) fn successful_engine_names(
    engine_results: &MultiEngineResults,
) -> Vec<String> {
    let mut successful = engine_results
        .results
        .iter()
        .filter(|(_, result)| result.is_success())
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    successful.sort_unstable();
    successful
}

pub(super) fn timeout_confidence_bucket(
    timed_out: &[String],
    successful: &[String],
    baseline_name: &str,
    total_engines: usize,
) -> TimeoutConfidenceBucket {
    if total_engines <= 1 {
        return TimeoutConfidenceBucket::SingleEngineTimeout;
    }

    if timed_out.len() == total_engines {
        return TimeoutConfidenceBucket::AllEnginesTimedOut;
    }

    let baseline_timed_out = timed_out.iter().any(|name| name == baseline_name);
    let comparison_timed_out = timed_out.iter().any(|name| name != baseline_name);

    match (
        baseline_timed_out,
        comparison_timed_out,
        successful.is_empty(),
    ) {
        (true, false, false) => TimeoutConfidenceBucket::BaselineOnlyTimeout,
        (false, true, _) => TimeoutConfidenceBucket::ComparisonOnlyTimeout,
        _ => TimeoutConfidenceBucket::MixedPartialTimeout,
    }
}

/// Evidence produced for one seeded query.
pub(super) struct IterationEvidence<'a> {
    pub(super) seed: u64,
    pub(super) query: &'a str,
    pub(super) feature_tags: &'a [QueryFeatureTag],
    pub(super) marker: &'a str,
}

/// Services and settings needed to classify one iteration.
pub(super) struct OutcomeEnvironment<'a> {
    pub(super) args: &'a FuzzArgs,
    pub(super) common: &'a CommonArgs,
    pub(super) engine_specs: &'a [EngineSpec],
    pub(super) engines: &'a [(String, Engine)],
    pub(super) timeout: Duration,
}

async fn minimize_and_save_corpus(
    environment: &OutcomeEnvironment<'_>,
    evidence: &IterationEvidence<'_>,
    outcome: &str,
    detail: &str,
    expected_outcome: &CorpusOutcomeKind,
) -> Result<Option<PathBuf>> {
    let corpus_query = minimize_failure_query(
        environment.args,
        environment.engines,
        environment.timeout,
        evidence.query,
        expected_outcome,
    )
    .await?;
    write_failure_corpus(
        CorpusContext {
            args: environment.args,
            common: environment.common,
            engine_specs: environment.engine_specs,
        },
        CorpusArtifact {
            outcome,
            seed: evidence.seed,
            query: &corpus_query.sql,
            detail,
            feature_tags: evidence.feature_tags,
            minimization: corpus_query.minimization.as_ref(),
        },
    )
}

/// Classify one iteration, update statistics, and apply fail-fast behavior.
pub(super) async fn process_iteration_result(
    result: MultiEngineComparisonResult,
    engine_results: &MultiEngineResults,
    stats: &mut FuzzStats,
    evidence: IterationEvidence<'_>,
    environment: OutcomeEnvironment<'_>,
) -> Result<bool> {
    let IterationEvidence {
        seed,
        query,
        marker: precedence_marker,
        ..
    } = evidence;
    let args = environment.args;
    let corpus_outcome = CorpusOutcomeKind::from_comparison(&result, engine_results);
    match (&result, &corpus_outcome) {
        (MultiEngineComparisonResult::Pass, None) => {
            // Single engine case
            if engine_results.results.len() == 1 {
                let (name, r) = engine_results.results.iter().next().unwrap();
                if let Some(rows) = &r.rows {
                    println!(
                        "✅ PASS{} ({}: {:.3}s, {} rows)",
                        precedence_marker,
                        name,
                        r.elapsed.as_secs_f64(),
                        rows.len()
                    );
                }
            }
            // Multi-engine case
            else {
                println!(
                    "✅ PASS{} ({})",
                    precedence_marker,
                    format_engine_timings(engine_results, None)
                );
            }
            stats.record_pass();

            if args.verbose {
                println!("\n--- Passing Query (seed: {seed}) ---");
                println!("{query}");
                if let Some(baseline_result) =
                    engine_results.results.get(&engine_results.baseline_name)
                    && let Some(rows) = &baseline_result.rows
                {
                    println!(
                        "Result: {} rows (identical across all engines)",
                        rows.len()
                    );
                }
                println!("--- End Query ---\n");
            }
            return Ok(false);
        }

        (
            MultiEngineComparisonResult::Timeout { timed_out },
            Some(outcome @ CorpusOutcomeKind::Timeout { bucket, .. }),
        ) => {
            let successful_count = engine_results.results.len() - timed_out.len();
            let detail = format!(
                "{} timed out: {}; {} succeeded",
                timed_out.len(),
                timed_out.join(", "),
                successful_count
            );
            println!(
                "⏱️  TIMEOUT{} ({}; bucket: {})",
                precedence_marker,
                detail,
                bucket.label()
            );
            stats.record_timeout(seed, detail.clone(), *bucket);
            if let Some(path) = minimize_and_save_corpus(
                &environment,
                &evidence,
                "timeout",
                &detail,
                outcome,
            )
            .await?
            {
                stats.record_corpus_artifact(path);
            }

            if args.verbose {
                println!("\n--- Timeout Query (seed: {seed}) ---");
                println!("{query}");
                println!("--- Result: {detail} ---");
                println!("--- End Query ---\n");
            }
        }

        (
            MultiEngineComparisonResult::Inconclusive {
                reason,
                timed_out,
                successful,
            },
            Some(outcome @ CorpusOutcomeKind::Inconclusive { bucket, .. }),
        ) => {
            let detail = if successful.is_empty() {
                format!("{}; timed out: {}", reason, timed_out.join(", "))
            } else {
                format!(
                    "{}; timed out: {}; succeeded: {}",
                    reason,
                    timed_out.join(", "),
                    successful.join(", ")
                )
            };
            if let Some(bucket) = bucket {
                println!(
                    "❔ INCONCLUSIVE{} ({}; bucket: {})",
                    precedence_marker,
                    detail,
                    bucket.label()
                );
            } else {
                println!("❔ INCONCLUSIVE{precedence_marker} ({detail})");
            }
            stats.record_inconclusive(seed, detail.clone(), *bucket);
            if let Some(path) = minimize_and_save_corpus(
                &environment,
                &evidence,
                "inconclusive",
                &detail,
                outcome,
            )
            .await?
            {
                stats.record_corpus_artifact(path);
            }

            if args.verbose {
                println!("\n--- Inconclusive Query (seed: {seed}) ---");
                println!("{query}");
                println!("--- Result: {detail} ---");
                println!("--- End Query ---\n");
            }
        }

        (
            MultiEngineComparisonResult::Fail { error, details },
            Some(outcome @ CorpusOutcomeKind::Failure { .. }),
        ) => {
            println!("❌ FAIL{precedence_marker}: {error}");
            stats.record_failure(seed, error.clone());
            let mut detail = format!(
                "error: {error}\nbaseline ({}): {}",
                engine_results.baseline_name, details.baseline_outcome
            );
            for (engine_name, diff) in &details.disagreements {
                detail.push_str(&format!("\n{engine_name}: {diff}"));
            }
            if let Some(path) = minimize_and_save_corpus(
                &environment,
                &evidence,
                "failure",
                &detail,
                outcome,
            )
            .await?
            {
                stats.record_corpus_artifact(path);
            }

            // Print detailed comparison (for first 5 failures)
            if stats.failures.len() <= 5 {
                println!("\n--- Failing Query (seed: {seed}) ---");
                println!("{query}");
                println!(
                    "Baseline ({}): {}",
                    engine_results.baseline_name, details.baseline_outcome
                );
                for (engine_name, diff) in &details.disagreements {
                    println!("  {engine_name}: {diff}");
                }
                println!("--- End Query ---\n");
            }
        }
        _ => unreachable!("corpus outcome does not match its comparison"),
    }

    if args.fail_fast {
        println!("⚠️  Stopping due to --fail-fast flag\n");
    }
    Ok(args.fail_fast)
}
