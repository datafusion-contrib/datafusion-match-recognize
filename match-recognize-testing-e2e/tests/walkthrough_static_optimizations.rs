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

use datafusion::physical_plan::displayable;
use datafusion_match_recognize::MatchRecognizeConfig;
use match_recognize_test_utils::engines::test_cases::{
    SqlTestCommandHeader, parse_test_case_file,
};
use std::path::Path;

#[path = "support/confidence.rs"]
mod confidence;

use confidence::{
    ConfidenceContextBuilder, TestResult, matcher_metric, plan_metric_counts,
    run_query_with_plan, run_statement,
};

#[tokio::test(flavor = "multi_thread")]
async fn static_walkthrough_outputs_and_executed_routes() -> TestResult<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/smoke/walkthrough_static_optimizations.slt",
    );
    let test_case = parse_test_case_file(&path)?;
    for (label, disable_absence, sequential, batch_size) in [
        ("default", false, false, 8192),
        ("absence disabled", true, false, 8192),
        ("sequential", false, true, 8192),
        ("one-row batches", false, false, 1),
    ] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = disable_absence;
        config.diagnostics.disable_statistics_absence_pruning = disable_absence;
        config.diagnostics.disable_parallel_no_partition = sequential;
        let context = ConfidenceContextBuilder::new(batch_size, 2, config)
            .build()
            .await?;
        for case in &test_case.cases {
            for command in &case.commands {
                let case_label = format!("{label}: {}", case.case_id);
                match command.header {
                    SqlTestCommandHeader::Statement { ok: true, .. } => {
                        run_statement(&context, &command.sql, &case_label).await?;
                    }
                    SqlTestCommandHeader::Query { .. } => {
                        let expected = test_case.lines[command.sql_range.end + 1..]
                            .iter()
                            .take_while(|line| !line.is_empty())
                            .cloned()
                            .collect::<Vec<_>>();
                        let (rows, plan) =
                            run_query_with_plan(&context, &command.sql, &case_label)
                                .await?;
                        assert_eq!(rows, expected, "{case_label}");
                        let analyzed =
                            displayable(plan.as_ref()).indent(true).to_string();
                        let metric = |name: &str| matcher_metric(plan.as_ref(), name);
                        let suffix =
                            case.case_id.strip_prefix("EXS-SMK-WALK-OPT-").unwrap();
                        match suffix {
                            "NEVER" => {
                                assert!(analyzed.contains("normalized_pattern=[never]"));
                            }
                            "EPSILON" => {
                                assert!(
                                    analyzed.contains("normalized_pattern=[epsilon]")
                                );
                                assert_eq!(metric("matches_emitted"), 3);
                            }
                            "SUPERSET-FIRST" => {
                                assert!(analyzed.contains("pattern=[COLD]"))
                            }
                            "SUBSET-FIRST" => {
                                assert!(analyzed.contains("pattern=[FREEZING|COLD]"))
                            }
                            "LANE" | "TERMINAL-SKIP" | "START" => {
                                assert_eq!(metric("route.scan.generic"), 0);
                                assert!(metric("route.scan.specialized") > 0);
                                if suffix == "START" && batch_size == 1 {
                                    assert_eq!(
                                        metric("input_batches"),
                                        5,
                                        "{case_label}"
                                    );
                                }
                            }
                            "GENERIC" => {
                                assert!(analyzed.contains("lane_scan=[generic:graph]"));
                                assert!(metric("route.scan.generic") > 0);
                                assert_eq!(metric("route.scan.specialized"), 0);
                            }
                            "TERMINAL" => {
                                assert!(metric("route.scan.specialized") > 0);
                                assert_eq!(metric("route.scan.generic"), 0);
                                assert_eq!(metric("matches_emitted"), 4);
                            }
                            "ABSENT" => {
                                assert_eq!(
                                    metric("static_absence_pruned_partitions"),
                                    usize::from(!disable_absence && batch_size > 1),
                                    "{case_label}"
                                );
                            }
                            "HALO" if !sequential => {
                                assert!(analyzed.contains(
                                    "HaloFinalizeExec: renumber_match_number=true"
                                ));
                                let chunk = analyzed
                                    .lines()
                                    .find(|line| line.contains("HaloChunkExec:"))
                                    .expect("missing HaloChunkExec");
                                assert!(
                                    chunk.trim_end().ends_with(
                                        "HaloChunkExec: core_rows=2, halo_rows=1"
                                    ),
                                    "{case_label}\n{analyzed}"
                                );
                                assert_eq!(
                                    plan_metric_counts(
                                        plan.as_ref(),
                                        [
                                            "halo_chunks",
                                            "halo_core_rows",
                                            "halo_duplicated_rows"
                                        ],
                                    ),
                                    [3, 6, 2],
                                    "{case_label}"
                                );
                            }
                            "HALO" => assert!(!analyzed.contains("HaloChunkExec")),
                            "IDENTITY" => assert!(analyzed.contains("pattern=[COLD]")),
                            other => panic!("unqualified walkthrough case {other}"),
                        }
                    }
                    ref other => panic!("unexpected walkthrough command {other:?}"),
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn short_anchored_partitions_preserve_lane_and_general_routes() -> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_hash_grouped_ordering = true;
    let context = ConfidenceContextBuilder::new(8192, 1, config)
        .build()
        .await?;
    // Static boundary-anchored patterns (^ ... $) run on unified Lane over
    // closed partitions, without General admissions.
    let (rows, plan) = run_query_with_plan(
        &context,
        "
        WITH readings(part, seq, kind) AS (
            VALUES (1, 1, 1), (1, 2, 2),
                   (2, 1, 1), (2, 2, 2), (2, 3, 3),
                   (3, 1, 1), (3, 2, 2),
                   (4, 1, 1), (4, 2, 3),
                   (5, 1, 1), (5, 2, 2), (5, 3, 3), (5, 4, 3)
        )
        SELECT part, last_seq, optional_rows
        FROM readings MATCH_RECOGNIZE (
            PARTITION BY part
            ORDER BY seq
            MEASURES LAST(seq) AS last_seq, COUNT(C.kind) AS optional_rows
            ONE ROW PER MATCH
            PATTERN (^ A B C? $)
            DEFINE A AS kind = 1, B AS kind = 2, C AS kind = 3
        )
        ORDER BY part
        ",
        "short anchored partition lane reuse",
    )
    .await?;
    assert_eq!(rows, ["1 2 0", "2 3 1", "3 2 0"]);
    assert_eq!(matcher_metric(plan.as_ref(), "route.scan.generic"), 0);
    let specialized = matcher_metric(plan.as_ref(), "route.scan.specialized");
    assert_eq!(specialized, 4, "one candidate per structurally viable key");
    assert_eq!(
        matcher_metric(plan.as_ref(), "static_absence_pruned_partitions"),
        0
    );

    // Mixed anchored/unanchored branches still require General and reuse its
    // scanner storage across short partitions.
    let (mixed_rows, mixed_plan) = run_query_with_plan(
        &context,
        "
        WITH readings(part, seq, kind) AS (
            VALUES (1, 1, 1), (1, 2, 2),
                   (2, 1, 1), (2, 2, 2), (2, 3, 3),
                   (3, 1, 1), (3, 2, 2),
                   (4, 1, 1), (4, 2, 3),
                   (5, 1, 1), (5, 2, 2), (5, 3, 3), (5, 4, 3)
        )
        SELECT part, last_seq, optional_rows
        FROM readings MATCH_RECOGNIZE (
            PARTITION BY part
            ORDER BY seq
            MEASURES LAST(seq) AS last_seq, COUNT(C.kind) AS optional_rows
            ONE ROW PER MATCH
            PATTERN (^ (A B C? $ | A B B))
            DEFINE A AS kind = 1, B AS kind = 2, C AS kind = 3
        )
        ORDER BY part
        ",
        "short anchored partition general reuse",
    )
    .await?;
    assert_eq!(mixed_rows, ["1 2 0", "2 3 1", "3 2 0"]);
    let admissions = matcher_metric(mixed_plan.as_ref(), "route.scan.generic");
    assert_eq!(admissions, 5, "one General candidate per key");
    assert_eq!(
        matcher_metric(mixed_plan.as_ref(), "route.scan.specialized"),
        0
    );
    assert_eq!(
        matcher_metric(mixed_plan.as_ref(), "static_absence_pruned_partitions"),
        0
    );
    Ok(())
}

#[tokio::test]
async fn shared_static_failure_search_handles_streaming_runs_and_late_acceptance()
-> TestResult<()> {
    use datafusion::arrow::{array::Int64Array, record_batch::RecordBatch};
    use std::sync::Arc;
    for refund in [false, true] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_statistics_absence_pruning = true;
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_parallel_no_partition = true;
        let ctx = ConfidenceContextBuilder::new(8192, 1, config)
            .build()
            .await?;
        let rows = 200_000;
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from_iter_values(0..rows)) as _),
            (
                "kind",
                Arc::new(Int64Array::from_iter_values((0..rows).map(|i| {
                    if refund && i == rows - 1 {
                        3
                    } else if i < 180_000 {
                        0
                    } else if i < 190_000 {
                        1
                    } else {
                        2
                    }
                }))) as _,
            ),
        ])?;
        ctx.register_batch("events", batch)?;
        let (actual, plan) = run_query_with_plan(&ctx, "SELECT n FROM events MATCH_RECOGNIZE (
            ORDER BY id MEASURES COUNT(*) AS n ONE ROW PER MATCH
            PATTERN (BROWSE+ SELECT_IT+ CHECKOUT+ REFUND)
            DEFINE BROWSE AS kind = 0, SELECT_IT AS kind = 1, CHECKOUT AS kind = 2, REFUND AS kind = 3
        )", "shared failure search").await?;
        assert_eq!(
            actual,
            if refund {
                vec!["200000".to_string()]
            } else {
                vec![]
            }
        );
        assert!(
            matcher_metric(plan.as_ref(), "route.scan.specialized") < 100,
            "failed starts must share their scan"
        );
    }
    Ok(())
}

#[tokio::test]
async fn fallible_static_navigation_caches_clean_batches_and_keeps_lazy_errors()
-> TestResult<()> {
    for (batch_size, slice) in [(8192, 0), (8192, 1), (1, 0)] {
        let mut config = MatchRecognizeConfig::default();
        config.limits.yield_slice_micros = slice;
        config.diagnostics.disable_parallel_no_partition = true;
        let ctx = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        run_statement(&ctx, "CREATE TABLE ticks AS SELECT value AS id, value * 2 AS ts FROM generate_series(0, 129)", "ticks").await?;
        let (rows, plan) = run_query_with_plan(
            &ctx,
            "SELECT n FROM ticks MATCH_RECOGNIZE (
        ORDER BY id MEASURES COUNT(*) AS n ONE ROW PER MATCH PATTERN (A B*)
        DEFINE B AS B.ts - PREV(B.ts) <= 100
    )",
            &format!("checked navigation batch={batch_size} slice={slice}"),
        )
        .await?;
        assert_eq!(rows, ["130"]);
        if batch_size == 8192 && slice == 0 {
            assert!(
                matcher_metric(plan.as_ref(), "route.scan.continuous") > 0,
                "{}",
                displayable(plan.as_ref()).indent(true)
            );
        }
        for (pattern, errors) in [("A B?", false), ("A B", true)] {
            // The denominator is zero on row 1. A false leading guard must
            // keep that error lazy even when private classification probes the chunk.
            let guard = if errors { "" } else { "B.ts < 0 AND " };
            let query = format!("WITH t(id, ts) AS (VALUES (0, CAST(1 AS BIGINT)), (1, CAST(1 AS BIGINT))) SELECT n FROM t
            MATCH_RECOGNIZE (ORDER BY id MEASURES COUNT(*) AS n ONE ROW PER MATCH
            PATTERN ({pattern}) DEFINE B AS {guard}10 / (B.ts - PREV(B.ts)) > 0)");
            let result = ctx.sql(&query).await?.collect().await;
            assert_eq!(result.is_err(), errors, "{query}: {result:?}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn sparse_symbol_slice_aggregate_keeps_direct_capture_budget() -> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    // Route assertions must not depend on debug-build wall-clock slices.
    config.limits.yield_slice_micros = 0;
    config.diagnostics.disable_parallel_no_partition = true;
    let ctx = ConfidenceContextBuilder::new(8192, 1, config)
        .build()
        .await?;
    run_statement(
        &ctx,
        "CREATE TABLE packing (bin BIGINT, i BIGINT, w BIGINT)",
        "packing schema",
    )
    .await?;
    run_statement(&ctx, "INSERT INTO packing SELECT value / 1000, value, CASE WHEN value % 200 = 0 THEN 50 ELSE 250 END FROM generate_series(0, 9999)", "packing").await?;
    let (rows, plan) = run_query_with_plan(
        &ctx,
        "SELECT COUNT(*), SUM(total), SUM(n) FROM packing MATCH_RECOGNIZE (
        PARTITION BY bin ORDER BY i MEASURES SUM(X.w) AS total, COUNT(X.i) AS n ONE ROW PER MATCH
        PATTERN ((X | {- REST -})+) DEFINE X AS SUM(X.w) <= 248, REST AS TRUE
    )",
        "sparse capture",
    )
    .await?;
    assert_eq!(rows, ["10 2000 40"]);
    assert!(
        matcher_metric(plan.as_ref(), "route.scan.continuous") > 0,
        "{}",
        displayable(plan.as_ref()).indent(true)
    );
    Ok(())
}

#[tokio::test]
async fn nullable_static_window_filter_omits_only_terminal_empty_matches()
-> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_parallel_no_partition = true;
    let ctx = ConfidenceContextBuilder::new(8192, 1, config)
        .build()
        .await?;
    run_statement(&ctx, "CREATE TABLE nullable_events (p BIGINT NOT NULL, id BIGINT NOT NULL, high BOOLEAN NOT NULL, low BOOLEAN NOT NULL)", "nullable schema").await?;
    run_statement(&ctx, "INSERT INTO nullable_events VALUES (1, 0, false, false), (1, 1, true, false), (1, 2, true, false), (1, 3, false, true), (2, 0, false, false)", "nullable input").await?;
    let (rows, plan) = run_query_with_plan(
        &ctx,
        "SELECT p, id, mn, n FROM nullable_events MATCH_RECOGNIZE (
        PARTITION BY p ORDER BY id MEASURES MATCH_NUMBER() AS mn, COUNT(HIGH_DISC.id) AS n
        ALL ROWS PER MATCH SHOW EMPTY MATCHES PATTERN (HIGH_DISC* LOW_TAX?)
        DEFINE HIGH_DISC AS high, LOW_TAX AS low
    ) WHERE id IS NOT NULL ORDER BY p, id",
        "nullable window filter",
    )
    .await?;
    assert_eq!(
        rows,
        ["1 0 1 0", "1 1 2 1", "1 2 2 2", "1 3 2 2", "2 0 1 0"]
    );
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        text.contains("synthetic_filter=[omit_terminal_empty]"),
        "{text}"
    );
    assert!(!text.contains("FilterExec:"), "{text}");
    assert_eq!(
        matcher_metric(plan.as_ref(), "route.scan.generic"),
        0,
        "{text}"
    );

    Ok(())
}
