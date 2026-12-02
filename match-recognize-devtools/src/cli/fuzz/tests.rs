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

use super::corpus::{
    CorpusArtifact, CorpusContext, format_failure_corpus_entry, write_failure_corpus,
};
use super::minimizer::{
    CorpusMinimization, input_limit_range, minimization_input_limits, replace_range,
};
use super::outcome::{
    FuzzStats, TimeoutConfidenceBucket, missing_required_features,
    timeout_confidence_bucket,
};
use super::report::{first_reproduction_seed, reproduction_command};
use super::runner::check_fuzz_outcome;
use super::{FuzzArgs, parse_fuzz_profile, parse_query_feature_tag};
use crate::cli::CommonArgs;
use crate::cli::engines::EngineSpec;
use crate::fuzzer::{DefineGeneration, FuzzProfile, QueryFeatureTag};
use match_recognize_test_utils::tpc_data::TpcDataset;

#[tokio::test]
async fn static_grammar_rejects_impossible_coverage_before_resolving_engines() {
    for feature in [
        QueryFeatureTag::AggregateDefine,
        QueryFeatureTag::StatefulAggregateDefine,
        QueryFeatureTag::CrossSymbolAggregateDefine,
        QueryFeatureTag::PathHistoryReconstruction,
    ] {
        let args = FuzzArgs {
            define_generation: Some(DefineGeneration::Static),
            required_features: vec![feature],
            engine_args: crate::cli::EngineArgs {
                // Reaching profile resolution would produce a different error,
                // safely failing this test before any data/process acquisition.
                profiles: vec!["invalid-engine-must-not-be-resolved".into()],
            },
            seed: Some(1),
            ..Default::default()
        };
        let error = super::run(
            args,
            CommonArgs::default(),
            match_recognize_test_utils::trino_support::TrinoArgs::default(),
        )
        .await
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(feature.name()), "{message}");
        assert!(message.contains("--define-generation static"), "{message}");
        assert!(
            message.contains("--define-generation match-aware"),
            "{message}"
        );
    }
}

#[tokio::test]
async fn static_generate_only_records_navigation_and_rejects_unmet_requirements() {
    let directory = tempfile::tempdir().unwrap();
    let args = FuzzArgs {
        define_generation: Some(DefineGeneration::Static),
        generate_only: Some(directory.path().join("corpus")),
        required_features: vec![
            QueryFeatureTag::NavigationDefine,
            QueryFeatureTag::AggregateMeasure,
            QueryFeatureTag::NavigationMeasure,
        ],
        iterations: 1,
        seed: Some(13),
        ..Default::default()
    };
    super::run(
        args,
        CommonArgs::default(),
        match_recognize_test_utils::trino_support::TrinoArgs::default(),
    )
    .await
    .unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.path().join("corpus/manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["define_generation"], "static");
    assert_eq!(manifest["queries"].as_array().unwrap().len(), 1);
    for tag in [
        "navigation-define",
        "aggregate-measure",
        "navigation-measure",
    ] {
        assert!(
            manifest["queries"][0]["feature_tags"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!(tag))
        );
    }
    let query =
        std::fs::read_to_string(directory.path().join("corpus/seed_13.sql")).unwrap();
    for sql in [
        "NEXT(D.l_orderkey, 1, 0) AS m_extra_0",
        "COUNT(D.*) AS m_extra_1",
        "B AS (PREV(l_linenumber) IS NULL OR PREV(l_linenumber) <= l_linenumber)",
    ] {
        assert!(query.contains(sql), "{query}");
    }
    let missing = FuzzArgs {
        define_generation: Some(DefineGeneration::Static),
        generate_only: Some(directory.path().join("missing")),
        required_features: vec![QueryFeatureTag::ExcludedMeasure],
        iterations: 1,
        seed: Some(13),
        ..Default::default()
    };
    let error = super::run(
        missing,
        CommonArgs::default(),
        match_recognize_test_utils::trino_support::TrinoArgs::default(),
    )
    .await
    .unwrap_err();
    assert!(
        error.to_string().contains(
            "generated corpus did not exercise required feature 'excluded-measure'"
        ),
        "{error}"
    );
}

#[test]
fn allow_timeouts_preserves_failure_and_non_timeout_inconclusive_status() {
    let mut stats = FuzzStats::default();
    stats.record_timeout(
        1,
        String::new(),
        TimeoutConfidenceBucket::AllEnginesTimedOut,
    );
    stats.record_inconclusive(
        2,
        String::new(),
        Some(TimeoutConfidenceBucket::MixedPartialTimeout),
    );
    assert!(stats.has_failure(false));
    assert!(!stats.has_failure(true));
    stats.record_inconclusive(3, String::new(), None);
    assert!(stats.has_failure(true));
    let mut mismatch = FuzzStats::default();
    mismatch.record_failure(4, String::new());
    assert!(mismatch.has_failure(true));
}

#[test]
fn reproduction_commands_preserve_query_settings() {
    assert_eq!(
        reproduction_command(
            7,
            &FuzzArgs::default(),
            &CommonArgs::default(),
            &[EngineSpec::datafusion()]
        ),
        "cargo mt fuzz --define-generation match-aware --seed 7 -n 1"
    );
    let precedence = FuzzArgs {
        define_generation: Some(DefineGeneration::Static),
        precedence: true,
        ..Default::default()
    };
    assert_eq!(
        reproduction_command(
            7,
            &precedence,
            &CommonArgs::default(),
            &[EngineSpec::datafusion()]
        ),
        "cargo mt fuzz --define-generation static -P --seed 7 -n 1"
    );
    let args = FuzzArgs {
        profile: FuzzProfile::EmptyHeavy,
        required_features: vec![
            QueryFeatureTag::EmptyMatch,
            QueryFeatureTag::TrinoCompatible,
        ],
        ..Default::default()
    };
    let common = CommonArgs {
        dataset: TpcDataset::Tpcds,
        scale_factor: 1.0,
        timeout: 5.0,
        memory_limit: "unbounded".parse().unwrap(),
        partitions: Some(3),
        batch_size: Some(2),
        ..Default::default()
    };
    assert_eq!(
        reproduction_command(
            19,
            &args,
            &common,
            &[EngineSpec::datafusion(), EngineSpec::trino()]
        ),
        "cargo mt --dataset tpcds --scale-factor 1 --timeout 5 --memory-limit unbounded --partitions 3 --batch-size 2 \
             fuzz --define-generation match-aware --profile empty-heavy \
             --engine-profile default --engine-profile trino --seed 19 -n 1"
    );
}

#[test]
fn fuzz_argument_decoders_accept_canonical_values_and_reject_unknowns() {
    assert_eq!(
        parse_fuzz_profile("empty-heavy").unwrap(),
        FuzzProfile::EmptyHeavy
    );
    assert!(parse_fuzz_profile("unknown").is_err());
    assert_eq!(
        parse_query_feature_tag("empty-match").unwrap(),
        QueryFeatureTag::EmptyMatch
    );
    assert!(parse_query_feature_tag("unknown").is_err());
}

#[test]
fn required_feature_reporting_preserves_only_missing_features_in_request_order() {
    use QueryFeatureTag::{EmptyMatch, Exclusion, SkipToNext};
    let mut stats = FuzzStats::default();
    stats.record_features(&[EmptyMatch]);
    for (required, expected) in [
        (vec![], vec![]),
        (vec![EmptyMatch], vec![]),
        (
            vec![EmptyMatch, SkipToNext, Exclusion],
            vec![SkipToNext, Exclusion],
        ),
    ] {
        assert_eq!(missing_required_features(&stats, &required), expected);
    }
}

#[test]
fn fuzz_outcome_prioritizes_failures_over_missing_required_features() {
    let args = FuzzArgs {
        required_features: vec![QueryFeatureTag::EmptyMatch],
        ..Default::default()
    };

    // When both a real failure and a missing required feature occur, report
    // the failure first rather than masking it with missing feature coverage.
    let mut failed_stats = FuzzStats::default();
    failed_stats.record_failure(7, "row mismatch".to_string());
    let err = check_fuzz_outcome(&failed_stats, &args)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("fuzz found 1 failure(s)"),
        "expected failure error to take precedence, got: {err}"
    );

    // Timeout failures (when allow_timeouts is false) also take precedence.
    let mut timeout_stats = FuzzStats::default();
    timeout_stats.record_timeout(
        8,
        "timed out".to_string(),
        TimeoutConfidenceBucket::SingleEngineTimeout,
    );
    let err = check_fuzz_outcome(&timeout_stats, &args)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("fuzz found 0 failure(s), 1 timeout(s)"),
        "expected timeout error to take precedence, got: {err}"
    );

    // When timeouts are allowed, no failure is reported and missing required
    // features are still surfaced.
    let allow_timeouts_args = FuzzArgs {
        allow_timeouts: true,
        required_features: vec![QueryFeatureTag::EmptyMatch],
        ..Default::default()
    };
    let err = check_fuzz_outcome(&timeout_stats, &allow_timeouts_args)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("fuzz did not exercise required feature(s): empty-match"),
        "expected missing required feature error when timeouts are allowed, got: {err}"
    );

    // When there are no failures at all, missing required features still fail.
    let mut clean_stats = FuzzStats::default();
    clean_stats.record_pass();
    let err = check_fuzz_outcome(&clean_stats, &args)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("fuzz did not exercise required feature(s): empty-match"),
        "expected missing required feature error, got: {err}"
    );

    // Once required features are exercised with no failures, outcome succeeds.
    clean_stats.record_features(&[QueryFeatureTag::EmptyMatch]);
    check_fuzz_outcome(&clean_stats, &args).unwrap();
}

#[test]
fn failure_corpus_entry_contains_reproduction_metadata() {
    let args = FuzzArgs {
        define_generation: Some(DefineGeneration::Static),
        profile: FuzzProfile::SkipHeavy,
        ..FuzzArgs::default()
    };
    let common = CommonArgs {
        memory_limit: "64MiB".parse().unwrap(),
        ..Default::default()
    };
    let engines = vec![EngineSpec::datafusion(), EngineSpec::trino()];
    let features = [
        QueryFeatureTag::SkipToNext,
        QueryFeatureTag::AllRowsPerMatch,
    ];
    for (minimization, extra_header) in [
        (None, ""),
        (
            Some(CorpusMinimization {
                original_input_limit: 2_000,
                minimized_input_limit: 64,
            }),
            "-- minimized-input-limit: 2000 -> 64\n",
        ),
    ] {
        let entry = format_failure_corpus_entry(
            CorpusContext {
                args: &args,
                common: &common,
                engine_specs: &engines,
            },
            CorpusArtifact {
                outcome: "failure",
                seed: 11,
                query: "SELECT 1",
                detail: "engine differed",
                feature_tags: &features,
                minimization: minimization.as_ref(),
            },
        );

        assert_eq!(
            entry,
            format!(
                "-- matchtool fuzz corpus artifact\n\
-- generator-version: 2\n\
-- define-generation: static\n\
-- outcome: failure\n\
-- seed: 11\n\
-- profile: skip-heavy\n\
-- dataset: tpch\n\
-- scale-factor: 0.01\n\
-- timeout: 60\n\
-- engines: default, trino\n\
-- features: skip-to-next, all-rows\n\
{extra_header}-- reproduce: cargo mt --memory-limit 64MiB fuzz --define-generation static --profile skip-heavy --engine-profile default --engine-profile trino --seed 11 -n 1\n\
-- detail:\n\
-- engine differed\n\
\n\
SELECT 1\n"
            )
        );
    }
}

#[test]
fn failure_corpus_preserves_existing_cases_and_concurrent_writes() {
    let directory = tempfile::tempdir().unwrap();
    let args = FuzzArgs {
        failure_corpus: directory.path().to_path_buf(),
        ..FuzzArgs::default()
    };
    let engines = [EngineSpec::datafusion()];
    let outcome = directory.path().join("failure");
    std::fs::create_dir(&outcome).unwrap();
    let existing = outcome.join("seed_11_balanced.sql");
    std::fs::write(&existing, "existing reproducer").unwrap();
    let cases = [("SELECT 1", 0.1), ("SELECT 2", 0.1), ("SELECT 1", 1.0)];
    let barrier = std::sync::Barrier::new(cases.len());
    let saved = std::thread::scope(|scope| {
        let threads = cases
            .into_iter()
            .map(|(query, scale_factor)| {
                let (args, engines, barrier) = (&args, &engines, &barrier);
                scope.spawn(move || {
                    let common = CommonArgs {
                        scale_factor,
                        ..CommonArgs::default()
                    };
                    barrier.wait();
                    let path = write_failure_corpus(
                        CorpusContext {
                            args,
                            common: &common,
                            engine_specs: engines,
                        },
                        CorpusArtifact {
                            outcome: "failure",
                            seed: 11,
                            query,
                            detail: "mismatch",
                            feature_tags: &[],
                            minimization: None,
                        },
                    )
                    .unwrap()
                    .unwrap();
                    (path, query, scale_factor)
                })
            })
            .collect::<Vec<_>>();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(
        std::fs::read_to_string(existing).unwrap(),
        "existing reproducer"
    );
    assert_eq!(
        std::fs::read_dir(&outcome).unwrap().count(),
        cases.len() + 1
    );
    for (path, query, scale) in saved {
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("seed_11_balanced_") && name.ends_with(".sql"));
        let content = std::fs::read_to_string(path).unwrap();
        assert!(content.ends_with(&format!("\n{query}\n")));
        assert!(content.contains(&format!("-- scale-factor: {scale}\n")));
    }
}

#[test]
fn corpus_outcomes_preserve_engine_identities_and_timeout_bucket() {
    use super::minimizer::CorpusOutcomeKind;
    use crate::cli::comparison::{
        DisagreementDetails, MultiEngineComparisonResult, MultiEngineResults,
    };
    use crate::cli::results::QueryResult;
    use std::time::Duration;

    let mut results = MultiEngineResults {
        baseline_name: "A".into(),
        schema_mismatches: Vec::new(),
        results: [
            ("A".into(), QueryResult::new(Duration::from_millis(1))),
            ("B".into(), QueryResult::new(Duration::MAX)),
            ("C".into(), QueryResult::new(Duration::MAX)),
        ]
        .into(),
    };

    let timeout = |timed_out: &[&str], results: &MultiEngineResults| {
        CorpusOutcomeKind::from_comparison(
            &MultiEngineComparisonResult::Timeout {
                timed_out: timed_out.iter().map(|name| (*name).into()).collect(),
            },
            results,
        )
    };
    let original = timeout(&["B", "C"], &results);
    assert_eq!(original, timeout(&["C", "B"], &results));
    assert_ne!(timeout(&["B"], &results), timeout(&["C"], &results));
    results.baseline_name = "B".into();
    assert_ne!(original, timeout(&["B", "C"], &results));
    assert_eq!(
        CorpusOutcomeKind::from_comparison(&MultiEngineComparisonResult::Pass, &results),
        None
    );

    let inconclusive = |successful: &[&str]| {
        CorpusOutcomeKind::from_comparison(
            &MultiEngineComparisonResult::Inconclusive {
                reason: String::new(),
                timed_out: vec!["B".into()],
                successful: successful.iter().map(|name| (*name).into()).collect(),
            },
            &results,
        )
    };
    assert_eq!(inconclusive(&["A", "C"]), inconclusive(&["C", "A"]));
    assert_ne!(inconclusive(&["A"]), inconclusive(&["C"]));

    let failure = |engine: &str, results: &MultiEngineResults| {
        CorpusOutcomeKind::from_comparison(
            &MultiEngineComparisonResult::Fail {
                error: String::new(),
                details: DisagreementDetails {
                    disagreements: vec![(engine.into(), "difference".into())],
                    ..Default::default()
                },
            },
            results,
        )
    };
    let original = failure("B", &results);
    assert_ne!(original, failure("C", &results));
    results
        .results
        .insert("C".into(), QueryResult::new(Duration::from_millis(1)));
    assert_ne!(original, failure("B", &results));
}

#[test]
fn minimization_replaces_only_the_input_limit_and_rejects_missing_limits() {
    let query = "WITH input AS (\nSELECT * FROM lineitem LIMIT 2000\n)\nSELECT * FROM input LIMIT 10";
    let (range, limit) = input_limit_range(query).unwrap();
    assert_eq!(limit, 2000);
    assert_eq!(
        replace_range(query, range, "64"),
        "WITH input AS (\nSELECT * FROM lineitem LIMIT 64\n)\nSELECT * FROM input LIMIT 10"
    );
    for unsupported in [
        "SELECT * FROM lineitem LIMIT 10",
        "WITH input AS (\nSELECT * FROM lineitem\n)\nSELECT * FROM input LIMIT 10",
    ] {
        assert_eq!(input_limit_range(unsupported), None);
    }
}

#[test]
fn minimization_limits_are_positive_distinct_ordered_and_strictly_smaller() {
    for (original, anchors) in [
        (0, &[][..]),
        (1, &[][..]),
        (2, &[1][..]),
        (4, &[1, 2][..]),
        (64, &[1, 16, 32][..]),
        (2000, &[1, 64, 500, 1000][..]),
    ] {
        let candidates = minimization_input_limits(original);
        assert!(
            candidates
                .iter()
                .all(|&value| value > 0 && value < original),
            "{original}: {candidates:?}"
        );
        assert!(candidates.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(
            anchors.iter().all(|value| candidates.contains(value)),
            "{original}: {candidates:?}"
        );
        if original < 2 {
            assert!(candidates.is_empty());
        }
    }
}

#[test]
fn generate_only_forwards_engine_compatibility_into_sql() {
    for (profiles, compatible) in [
        (vec!["default".into()], false),
        (vec!["default".into(), "trino".into()], true),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let args = FuzzArgs {
            define_generation: Some(crate::fuzzer::DefineGeneration::Static),
            iterations: 1,
            engine_args: crate::cli::EngineArgs { profiles },
            ..Default::default()
        };
        super::generation::write_corpus(
            &args,
            &CommonArgs::default(),
            0,
            directory.path(),
        )
        .unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["trino_compatible"], compatible);
        let query = std::fs::read_to_string(directory.path().join("seed_0.sql")).unwrap();
        assert_eq!(
            query.contains("MATCH_SEQUENCE_NUMBER()"),
            !compatible,
            "{query}"
        );
        if compatible {
            assert!(!query.contains("EXCLUDED()"), "{query}");
        }
    }
}

#[test]
fn first_reproduction_seed_uses_the_earliest_recorded_outcome_or_start() {
    let mut mixed = FuzzStats::default();
    mixed.record_timeout(
        20,
        "timeout".into(),
        TimeoutConfidenceBucket::SingleEngineTimeout,
    );
    mixed.record_failure(30, "failure".into());
    mixed.record_inconclusive(
        10,
        "inconclusive".into(),
        Some(TimeoutConfidenceBucket::AllEnginesTimedOut),
    );
    let mut timeout_only = FuzzStats::default();
    timeout_only.record_timeout(
        99,
        "timeout".into(),
        TimeoutConfidenceBucket::SingleEngineTimeout,
    );
    for (stats, start, expected) in [
        (FuzzStats::default(), 42, 42),
        (mixed, 1, 10),
        (timeout_only, 1, 99),
    ] {
        assert_eq!(first_reproduction_seed(&stats, start), expected);
    }
}

#[test]
fn timeout_categories_feed_counted_ordered_summaries() {
    use TimeoutConfidenceBucket::*;
    let mut stats = FuzzStats::default();
    assert_eq!(stats.timeout_bucket_error_summary(), None);
    for (timeouts, successes, total, expected) in [
        (vec!["DataFusion"], vec![], 1, SingleEngineTimeout),
        (vec!["DataFusion", "Trino"], vec![], 2, AllEnginesTimedOut),
        (vec!["DataFusion"], vec!["Trino"], 2, BaselineOnlyTimeout),
        (vec!["Trino"], vec!["DataFusion"], 2, ComparisonOnlyTimeout),
        (
            vec!["DataFusion", "Substrait"],
            vec!["Trino"],
            3,
            MixedPartialTimeout,
        ),
    ] {
        let names =
            |values: Vec<&str>| values.into_iter().map(str::to_owned).collect::<Vec<_>>();
        let bucket = timeout_confidence_bucket(
            &names(timeouts),
            &names(successes),
            "DataFusion",
            total,
        );
        assert_eq!(bucket, expected);
        stats.record_inconclusive(1, String::new(), Some(bucket));
    }
    stats.record_inconclusive(2, String::new(), Some(BaselineOnlyTimeout));
    assert_eq!(
        stats.timeout_bucket_error_summary().as_deref(),
        Some(
            "single-engine timeout=1, all engines timed out=1, baseline-only timeout=2, comparison-only timeout=1, mixed partial timeout=1"
        )
    );
}

#[tokio::test]
async fn fail_fast_stops_only_after_a_nonpass_iteration() {
    use super::outcome::{
        IterationEvidence, OutcomeEnvironment, process_iteration_result,
    };
    use crate::cli::comparison::{MultiEngineResults, analyze_multi_engine_results};
    use crate::cli::results::{CellKind, QueryResult};
    use std::time::Duration;
    let passing = QueryResult::new(Duration::ZERO)
        .with_row_count(1)
        .with_rows(vec![vec!["1".into()]])
        .with_columns(vec!["one".into()])
        .with_column_kinds(vec![CellKind::Number])
        .with_cell_kinds(vec![vec![CellKind::Number]]);
    let common = CommonArgs::default();
    for fail_fast in [false, true] {
        let args = FuzzArgs {
            fail_fast,
            no_failure_corpus: true,
            ..Default::default()
        };
        let mut stats = FuzzStats::default();
        for (result, expected_stop) in [
            (passing.clone(), false),
            (QueryResult::new(Duration::MAX), fail_fast),
        ] {
            let results = MultiEngineResults {
                baseline_name: "DataFusion".into(),
                schema_mismatches: Vec::new(),
                results: [("DataFusion".into(), result)].into(),
            };
            let stop = process_iteration_result(
                analyze_multi_engine_results(&results, true),
                &results,
                &mut stats,
                IterationEvidence {
                    seed: 7,
                    query: "SELECT 1",
                    feature_tags: &[],
                    marker: "",
                },
                OutcomeEnvironment {
                    args: &args,
                    common: &common,
                    engine_specs: &[],
                    engines: &[],
                    timeout: Duration::from_secs(1),
                },
            )
            .await
            .unwrap();
            assert_eq!(stop, expected_stop);
        }
        assert_eq!(
            (
                stats.passed,
                stats.timed_out,
                stats.inconclusive,
                stats.failed
            ),
            (1, 1, 0, 0)
        );
        assert_eq!(
            stats.timeouts,
            [(7, "1 timed out: DataFusion; 0 succeeded".into())]
        );
        assert!(stats.corpus_artifacts.is_empty());
    }
}

// Exercises the generated SQL and real engine loop; generate-only/processor
// test_cases deliberately bypass this integration boundary.
#[tokio::test]
#[serial_test::serial]
async fn static_fuzz_executes_one_seeded_query_on_the_default_engine()
-> anyhow::Result<()> {
    use crate::cli::engines::Engine;
    use crate::cli::setup::SubcommandSetup;
    use match_recognize_test_utils::trino_support::TrinoArgs;
    let corpus = tempfile::tempdir()?;
    let args = FuzzArgs {
        define_generation: Some(crate::fuzzer::DefineGeneration::Static),
        engine_args: crate::cli::EngineArgs {
            profiles: vec!["default".into()],
        },
        iterations: 1,
        seed: Some(7),
        failure_corpus: corpus.path().to_path_buf(),
        ..Default::default()
    };
    let common = CommonArgs {
        scale_factor: 0.0001,
        partitions: Some(1),
        batch_size: Some(64),
        timeout: 30.0,
        ..Default::default()
    };
    let mut setup =
        SubcommandSetup::new(&args.engine_args, &common, &TrinoArgs::default())?;
    assert_eq!(setup.engine_specs(), [EngineSpec::datafusion()]);
    assert_eq!(setup.context().scale_factor, 0.0001);
    assert_eq!(setup.context().partitions, 1);
    assert_eq!(setup.context().batch_size, Some(64));
    let result = async {
        setup.initialize().await?;
        assert_eq!(setup.initialized_engines.len(), 1);
        assert!(matches!(
            &setup.initialized_engines[0].1,
            Engine::DataFusion(_)
        ));
        super::runner::run_fuzz_loop(
            &args,
            &common,
            &setup.initialized_engines,
            setup.engine_specs(),
            args.seed.unwrap(),
        )
        .await
    }
    .await;
    let stats = setup.finish(result).await?;
    assert_eq!(
        (
            stats.passed,
            stats.failed,
            stats.timed_out,
            stats.inconclusive
        ),
        (1, 0, 0, 0)
    );
    // A coarse independent fingerprint of the known seed7 query, not an exact
    // successful-seed log: several seeds can share these feature categories.
    for feature in [
        QueryFeatureTag::OneRowPerMatch,
        QueryFeatureTag::SkipToNext,
        QueryFeatureTag::NavigationMeasure,
    ] {
        assert_eq!(stats.feature_counts.get(&feature), Some(&1), "{feature:?}");
    }
    assert!(stats.corpus_artifacts.is_empty());
    assert!(std::fs::read_dir(corpus.path())?.next().is_none());
    Ok(())
}
