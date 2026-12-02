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

//! The shared static implementation, executed by both Cargo feature builds.

use crate::support::confidence;
use confidence::{
    ConfidenceContextBuilder, TestResult, evaluator_read_counts, plan_metric_counts,
    run_query_lines, run_query_with_plan,
};
use datafusion::arrow::error::ArrowError;
use datafusion::common::DataFusionError;
use datafusion_match_recognize::MatchRecognizeConfig;

#[tokio::test]
async fn closed_partitions_and_continuations_preserve_keys_and_output() -> TestResult<()>
{
    let sql = "WITH input(p, seq, v) AS (VALUES
        (1,1,5),(1,2,6),(2,1,7),(3,1,8),(3,2,9),
        (CAST(NULL AS INT),1,10),(NULL,2,11))
        SELECT p, first_v, last_v, n, mn FROM input MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq
            MEASURES FIRST(v) AS first_v, LAST(v) AS last_v,
                COUNT(*) AS n, MATCH_NUMBER() AS mn
            ONE ROW PER MATCH PATTERN (A+) DEFINE A AS TRUE
        ) ORDER BY p NULLS LAST, first_v";
    // Small batches exercise same-key continuation, a mismatching pending
    // segment, and output suspension. The large batch contains closed segments.
    for batch_size in [1, 2, 16] {
        let context =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let rows = run_query_lines(&context, sql, "closed partition keys").await?;
        assert_eq!(
            rows,
            ["1 5 6 2 1", "2 7 7 1 1", "3 8 9 2 1", "NULL 10 11 2 1"]
        );
        assert_eq!(context.runtime_env().memory_pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn static_input_windows_and_selected_match_output() -> TestResult<()> {
    let sql = "WITH input(p, seq, price) AS (VALUES (1, 1, 10), (1, 2, 12), (1, 3, 11), (2, 1, 20), (2, 2, 25))
SELECT p, first_seq, last_seq, total, n FROM input MATCH_RECOGNIZE (
 PARTITION BY p ORDER BY seq
 MEASURES FIRST(A.seq) AS first_seq, LAST(A.seq) AS last_seq, SUM(A.price) AS total, COUNT(A.*) AS n
 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+)
 DEFINE A AS PREV(price) IS NULL OR price >= PREV(price)) ORDER BY p, first_seq";
    for batch_size in [1, 2, 8192] {
        let context =
            ConfidenceContextBuilder::new(batch_size, 2, MatchRecognizeConfig::default())
                .build()
                .await?;
        assert_eq!(
            run_query_lines(&context, sql, "static windows/output").await?,
            ["1 1 2 22 2", "2 1 2 45 2"]
        );
    }
    Ok(())
}

#[tokio::test]
async fn bounded_static_offsets_use_packed_navigation_with_four_workers() -> TestResult<()>
{
    let sql = "WITH t(seq,qty,price) AS (VALUES
        (1,10,8),(2,10,9),(3,42,6),(4,20,1),(5,20,2),(6,45,4),
        (7,20,5),(8,20,6),(9,20,7),(10,42,8),(11,20,9))
        SELECT mn,n FROM t MATCH_RECOGNIZE (
            ORDER BY seq MEASURES MATCH_NUMBER() AS mn, COUNT(A.*) AS n
            ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A{2,3} B)
            DEFINE A AS qty <= 20, B AS qty >= 42 AND price > PREV(price)
        ) ORDER BY mn";
    for (disable_halo, disable_optimizer) in
        [(false, false), (true, false), (false, true)]
    {
        let mut config = MatchRecognizeConfig::default();
        config.scheduler.parallel_no_partition_min_rows_per_task = 2;
        config.diagnostics.disable_parallel_no_partition = disable_halo;
        config.diagnostics.disable_pattern_optimizer = disable_optimizer;
        let ctx = ConfidenceContextBuilder::new(2, 4, config).build().await?;
        let (rows, plan) = run_query_with_plan(&ctx, sql, "bounded static PREV").await?;
        assert_eq!(rows, ["1 2", "2 3", "3 2"]);
        if !disable_optimizer {
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert!(plan.contains("static_input=PackedNavigation"), "{plan}");
            assert!(
                !plan.contains("WindowAggExec") && !plan.contains("HaloChunkExec"),
                "{plan}"
            );
        }
        if !disable_halo && !disable_optimizer {
            let local = sql.replace("PREV(price)", "2");
            let (rows, plan) =
                run_query_with_plan(&ctx, &local, "bounded row-local DEFINE").await?;
            assert_eq!(rows, ["1 2", "2 2", "3 3", "4 2"]);
            let plan = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert!(plan.contains("HaloChunkExec"), "{plan}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn volatile_navigation_and_aggregate_occurrences_evaluate_independently()
-> TestResult<()> {
    use datafusion::arrow::array::Int64Array;
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let context = ConfidenceContextBuilder::new(3, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let next_ticket = Arc::new(AtomicUsize::new(0));
    let tickets = Arc::clone(&next_ticket);
    context.register_udf(create_udf(
        "volatile_ticket",
        vec![datafusion::arrow::datatypes::DataType::Int64],
        datafusion::arrow::datatypes::DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let rows = match &args[0] {
                ColumnarValue::Array(array) => array.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            // Separate calls return disjoint powers of two, so even sums
            // differ if each occurrence got its own evaluation.
            let start = tickets.fetch_add(rows, Ordering::Relaxed);
            let end = start + rows;
            if end >= i64::BITS as usize {
                return datafusion::common::exec_err!("volatile ticket test exhausted");
            }
            Ok(ColumnarValue::Array(Arc::new(
                Int64Array::from_iter_values((start..end).map(|ticket| 1_i64 << ticket)),
            )))
        }),
    ));
    let source = "WITH input(i) AS (VALUES (CAST(1 AS BIGINT)), (2), (3))";
    let definition = format!(
        "{source} SELECT i FROM input MATCH_RECOGNIZE (
            ORDER BY i ALL ROWS PER MATCH PATTERN (A)
            DEFINE A AS PREV(volatile_ticket(i)) <> PREV(volatile_ticket(i))) ORDER BY i"
    );
    let rows = run_query_lines(&context, &definition, "DEFINE").await?;
    assert_eq!(rows, ["2", "3"], "DEFINE");

    let independent = ["independent"];
    let row_navigation = ["no previous row", "independent", "independent"];
    for (label, measure, mode, pattern, order_by, expected_rows) in [
        (
            "row navigation",
            "PREV",
            "ALL ROWS",
            "A{3}",
            "ORDER BY i",
            row_navigation.as_slice(),
        ),
        (
            "native navigation summary",
            "PREV",
            "ONE ROW",
            "A{3}",
            "",
            independent.as_slice(),
        ),
        (
            "fallback navigation summary",
            "PREV",
            "ONE ROW",
            "A+",
            "",
            independent.as_slice(),
        ),
        (
            "aggregate summary",
            "SUM",
            "ONE ROW",
            "A{3}",
            "",
            independent.as_slice(),
        ),
    ] {
        let query = format!(
            "{source} SELECT CASE WHEN p IS NULL AND q IS NULL THEN 'no previous row'
                WHEN p <> q THEN 'independent' ELSE 'shared' END
            FROM input MATCH_RECOGNIZE (
                ORDER BY i
                MEASURES {measure}(volatile_ticket(i)) AS p,
                    {measure}(volatile_ticket(i)) AS q
                {mode} PER MATCH PATTERN ({pattern}) DEFINE A AS TRUE) {order_by}"
        );
        next_ticket.store(0, Ordering::Relaxed);
        let rows = run_query_lines(&context, &query, label).await?;
        assert_eq!(rows, expected_rows, "{label}");
    }
    Ok(())
}

#[tokio::test]
async fn static_statistics_withhold_input_sizes_for_navigation_rows() -> TestResult<()> {
    use datafusion::common::stats::Precision::{Absent, Inexact};
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

    let context = ConfidenceContextBuilder::new(16, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (measure, expected_rows, expected_bytes, expected_null_count) in [
        ("PREV(id + 0, 3, NULL)", Absent, Absent, Absent),
        ("PREV(id, 3, NULL)", Absent, Absent, Absent),
        ("id", Inexact(5), Inexact(40), Inexact(0)),
    ] {
        let sql = format!(
            "WITH src(id) AS (VALUES (1), (2), (3), (4), (5))
            SELECT id, measure FROM src MATCH_RECOGNIZE (
                ORDER BY id MEASURES {measure} AS measure
                ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW
                PATTERN (A) DEFINE A AS TRUE
            ) ORDER BY id"
        );
        let plan = context.sql(&sql).await?.create_physical_plan().await?;
        let mut matcher_stats = None;
        plan.apply(|node| {
            if node.name() == "MatchRecognizePatternExec" {
                matcher_stats = Some(
                    StatisticsContext::new()
                        .compute(node.as_ref(), &StatisticsArgs::new())?,
                );
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let stats = matcher_stats.expect("physical plan contains a matcher");
        assert_eq!(stats.num_rows, expected_rows, "{measure}");
        assert_eq!(stats.total_byte_size, expected_bytes, "{measure}");
        assert_eq!(
            stats.column_statistics[0].null_count, expected_null_count,
            "{measure}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn static_general_matching_keeps_overlaps_exclusions_and_skip() -> TestResult<()> {
    let sql = "WITH input(seq, a, b) AS (VALUES (1, true, true), (2, false, true), (3, true, false))
SELECT seq, classifier, mn FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES CLASSIFIER() AS classifier, MATCH_NUMBER() AS mn
 ALL ROWS PER MATCH OMIT EMPTY MATCHES AFTER MATCH SKIP TO NEXT ROW
 PATTERN ((A | {- B -})+)
 DEFINE A AS a, B AS b) ORDER BY mn, seq";
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_compact_paths = true;
    let context = ConfidenceContextBuilder::new(1, 2, config).build().await?;
    assert_eq!(
        run_query_lines(&context, sql, "overlap/exclusion/skip").await?,
        ["1 A 1", "3 A 1", "3 A 2", "3 A 3"]
    );
    Ok(())
}

#[tokio::test]
async fn static_null_membership_preserves_input_adjacency() -> TestResult<()> {
    let sql = "WITH input(seq, flag) AS (VALUES (1, true), (2, CAST(NULL AS BOOLEAN)), (3, true))
SELECT first_seq, n FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES FIRST(A.seq) AS first_seq, COUNT(A.*) AS n
 ONE ROW PER MATCH PATTERN (A+) DEFINE A AS flag) ORDER BY first_seq";
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_compact_paths = true;
    let context = ConfidenceContextBuilder::new(1, 1, config).build().await?;
    assert_eq!(
        run_query_lines(&context, sql, "NULL input membership").await?,
        ["1 1", "3 1"]
    );
    Ok(())
}

#[tokio::test]
async fn shared_static_starts_restart_at_each_skip_target() -> TestResult<()> {
    // The first match ends at row 7. Overlapping A/B rows let all four
    // skip policies produce different later matches.
    let cases: &[(&str, &[&str])] = &[
        ("PAST LAST ROW", &["1 2 7 6 4", "2 8 9 2 1"]),
        (
            "TO NEXT ROW",
            &[
                "1 2 7 6 4",
                "2 3 7 5 4",
                "3 5 7 3 2",
                "4 7 9 3 1",
                "5 8 9 2 1",
            ],
        ),
        ("TO FIRST B", &["1 2 7 6 4", "2 5 7 3 2", "3 7 9 3 1"]),
        ("TO LAST B", &["1 2 7 6 4", "2 7 9 3 1"]),
    ];
    for batch_size in [1, 8192] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_compact_paths = true;
        let context = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        for &(skip, expected) in cases {
            let sql = format!(
                "WITH input(seq, kind) AS (VALUES
 (1, 'C'), (2, 'A'), (3, 'A'), (4, 'B'), (5, 'AB'),
 (6, 'B'), (7, 'AB'), (8, 'A'), (9, 'B'), (10, 'C'))
SELECT mn, first_seq, last_seq, n, b_rows FROM input MATCH_RECOGNIZE (
 ORDER BY seq
 MEASURES MATCH_NUMBER() AS mn, FIRST(A.seq) AS first_seq,
 LAST(B.seq) AS last_seq, COUNT(*) AS n, COUNT(B.*) AS b_rows
 ONE ROW PER MATCH AFTER MATCH SKIP {skip}
 PATTERN (A+ B+) DEFINE A AS kind IN ('A', 'AB'), B AS kind IN ('B', 'AB'))
ORDER BY mn"
            );
            assert_eq!(
                run_query_lines(&context, &sql, "shared starts skip target").await?,
                expected,
                "batch={batch_size}, skip={skip}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn static_skip_targets_survive_compact_and_expanded_path_chunks() -> TestResult<()>
{
    let values = (1..=133)
        .map(|seq| format!("({seq})"))
        .collect::<Vec<_>>()
        .join(",");
    for force_general in [false, true] {
        for slice_micros in [0, 1] {
            let mut config = MatchRecognizeConfig::default();
            config.diagnostics.disable_parallel_no_partition = true;
            config.diagnostics.disable_compact_paths = force_general;
            config.limits.yield_slice_micros = slice_micros;
            let context = ConfidenceContextBuilder::new(7, 1, config).build().await?;
            for (skip, expected) in [
                (
                    "FIRST",
                    &["1 1 133 133", "2 3 133 131", "3 5 133 129", "4 69 133 65"][..],
                ),
                ("LAST", &["1 1 133 133", "2 69 133 65"][..]),
            ] {
                // The first B run crosses path chunk boundaries in both fill
                // directions. Restarting at its last B lets X consume rows 69
                // and 70 before a second B at 71. Forced General exercises
                // expanded paths, while the default scanner retains compact runs.
                let sql = format!(
                    "WITH input(seq) AS (VALUES {values})
SELECT mn, MIN(seq), MAX(seq), COUNT(*) FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES MATCH_NUMBER() AS mn
 ALL ROWS PER MATCH WITH UNMATCHED ROWS
 AFTER MATCH SKIP TO {skip} B PATTERN (X{{2}} B+ A+)
 DEFINE X AS seq <= 6 OR seq BETWEEN 69 AND 70,
 B AS seq BETWEEN 3 AND 69 OR seq = 71, A AS seq >= 70)
WHERE mn IS NOT NULL GROUP BY mn ORDER BY mn"
                );
                let (rows, plan) =
                    run_query_with_plan(&context, &sql, "expanded skip target").await?;
                assert_eq!(
                    rows, expected,
                    "{skip}, general={force_general}, slice={slice_micros}"
                );
                let [compact, walks, specialized, generic] = plan_metric_counts(
                    plan.as_ref(),
                    [
                        "output.compact_matches",
                        "output.materializations",
                        "route.scan.specialized",
                        "route.scan.generic",
                    ],
                );
                assert_eq!(compact > 0, !force_general);
                assert_eq!(walks > 0, force_general);
                assert!(specialized > 0);
                assert_eq!(generic, 0);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn shared_static_starts_keep_unmatched_prefix_without_terminal_empty_match()
-> TestResult<()> {
    let sql = "WITH input(p, seq, kind) AS (VALUES
 (1, 1, 'C'), (1, 2, 'A'), (1, 3, 'A'), (1, 4, 'B'), (1, 5, 'B'),
 (2, 1, 'C'), (2, 2, 'A'), (2, 3, 'B'))
SELECT p, seq, cls, mn FROM input MATCH_RECOGNIZE (
 PARTITION BY p ORDER BY seq
 MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
 ALL ROWS PER MATCH WITH UNMATCHED ROWS AFTER MATCH SKIP PAST LAST ROW
 PATTERN (A+ B+ | $) DEFINE A AS kind = 'A', B AS kind = 'B')
ORDER BY p, seq NULLS LAST, mn";
    for batch_size in [1, 8192] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_compact_paths = true;
        let context = ConfidenceContextBuilder::new(batch_size, 2, config)
            .build()
            .await?;
        assert_eq!(
            run_query_lines(&context, sql, "shared starts partition end").await?,
            [
                "1 1 NULL NULL",
                "1 2 A 1",
                "1 3 A 1",
                "1 4 B 1",
                "1 5 B 1",
                "2 1 NULL NULL",
                "2 2 A 1",
                "2 3 B 1",
            ],
            "batch={batch_size}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn static_failure_search_keeps_preference_unmatched_rows_and_partitions()
-> TestResult<()> {
    let prefix = (1..=64)
        .map(|seq| format!("(1, {seq}, true, false, false)"))
        .collect::<Vec<_>>()
        .join(",");
    // The first attempt scans the long A prefix before NULL rejects it. In the
    // tail, B accepts sooner than the earlier A+ C start can finish.
    let preferred = format!(
        "WITH input(p, seq, a, b, c) AS (VALUES {prefix},
 (1, 65, CAST(NULL AS BOOLEAN), false, false),
 (1, 66, true, false, false), (1, 67, true, true, false),
 (1, 68, true, false, false), (1, 69, false, false, true))
SELECT p, first_seq, last_seq, n, a_rows FROM input MATCH_RECOGNIZE (
 PARTITION BY p ORDER BY seq
 MEASURES FIRST(A.seq) AS first_seq, LAST(C.seq) AS last_seq,
 COUNT(*) AS n, COUNT(A.*) AS a_rows
 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ C | B)
 DEFINE A AS a, B AS b, C AS c) ORDER BY p, first_seq"
    );
    let missing_skip_target = preferred.replace(
        "AFTER MATCH SKIP PAST LAST ROW",
        "AFTER MATCH SKIP TO FIRST B",
    );
    let rejecting_tail = (2..=129)
        .map(|seq| format!("(1, {seq}, true, false)"))
        .collect::<Vec<_>>()
        .join(",");
    // Both symbols exist in partition 1, but their order makes every start
    // impossible. Its rows remain unmatched; partition 2 must start afresh.
    let unmatched = format!(
        "WITH input(p, seq, a, b) AS (VALUES (1, 1, false, true), {rejecting_tail},
 (2, 1, true, false), (2, 2, true, false), (2, 3, false, true))
SELECT p, seq, cls, mn FROM input MATCH_RECOGNIZE (
 PARTITION BY p ORDER BY seq
 MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
 ALL ROWS PER MATCH WITH UNMATCHED ROWS AFTER MATCH SKIP PAST LAST ROW
 PATTERN (A+ B) DEFINE A AS a, B AS b) ORDER BY p, seq"
    );
    let chained_cycles = unmatched.replace("PATTERN (A+ B)", "PATTERN (A+ B+)");
    let mut expected_unmatched = (1..=129)
        .map(|seq| format!("1 {seq} NULL NULL"))
        .collect::<Vec<_>>();
    expected_unmatched.extend(["2 1 A 1", "2 2 A 1", "2 3 B 1"].map(str::to_owned));
    let triple_tail = (3..=130)
        .map(|seq| format!("(1, {seq}, 1)"))
        .collect::<Vec<_>>()
        .join(",");
    // C, B, A... cannot match A+ B+ C+, although every symbol is present.
    // The next partition exercises two rows of every repetition.
    let triple_cycles = format!(
        "WITH input(p, seq, kind) AS (VALUES (1, 1, 3), (1, 2, 2), {triple_tail},
 (2, 1, 1), (2, 2, 1), (2, 3, 2), (2, 4, 2), (2, 5, 3), (2, 6, 3))
SELECT p, seq, cls, mn FROM input MATCH_RECOGNIZE (
 PARTITION BY p ORDER BY seq
 MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
 ALL ROWS PER MATCH WITH UNMATCHED ROWS AFTER MATCH SKIP PAST LAST ROW
 PATTERN (A+ B+ C+) DEFINE A AS kind = 1, B AS kind = 2, C AS kind = 3)
ORDER BY p, seq"
    );
    let mut expected_triple = (1..=130)
        .map(|seq| format!("1 {seq} NULL NULL"))
        .collect::<Vec<_>>();
    expected_triple.extend(
        [
            "2 1 A 1", "2 2 A 1", "2 3 B 1", "2 4 B 1", "2 5 C 1", "2 6 C 1",
        ]
        .map(str::to_owned),
    );
    for batch_size in [1, 8192] {
        for force_general in [false, true] {
            let mut config = MatchRecognizeConfig::default();
            config.diagnostics.disable_compact_paths = force_general;
            let context = ConfidenceContextBuilder::new(batch_size, 1, config)
                .build()
                .await?;
            for (sql, expected) in [
                (preferred.as_str(), vec!["1 66 69 4 3".to_owned()]),
                (unmatched.as_str(), expected_unmatched.clone()),
                (chained_cycles.as_str(), expected_unmatched.clone()),
                (triple_cycles.as_str(), expected_triple.clone()),
            ] {
                let (rows, plan) =
                    run_query_with_plan(&context, sql, "static failure search").await?;
                assert_eq!(
                    rows, expected,
                    "batch={batch_size}, general={force_general}"
                );
                let (static_reads, candidate_reads, _) = evaluator_read_counts(&plan)?;
                assert!(static_reads > 0);
                assert_eq!(candidate_reads, 0);
            }
            let error = run_query_lines(
                &context,
                &missing_skip_target,
                "static skip target",
            )
            .await
            .expect_err(
                "physical B membership is not a B classifier in the preferred path",
            );
            assert!(
                error
                    .to_string()
                    .contains("AFTER MATCH SKIP TO FIRST B: symbol not found in match"),
                "{error}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn residual_define_reads_the_candidate_count() -> TestResult<()> {
    let sql =
        "WITH input(seq) AS (VALUES (1), (2), (3)) SELECT n FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES COUNT(A.*) AS n ONE ROW PER MATCH PATTERN (A+)
 DEFINE A AS COUNT(A.*) <= 2) ORDER BY n";
    let context = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    assert_eq!(
        run_query_lines(&context, sql, "match-aware DEFINE admission").await?,
        ["1", "2"]
    );
    Ok(())
}

#[tokio::test]
async fn compact_selected_output_matches_general_for_counts_metadata_and_symbol_skip()
-> TestResult<()> {
    let compact = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_compact_paths = true;
    let general = ConfidenceContextBuilder::new(1, 1, config).build().await?;
    // A also accepts the B rows. FIRST B and LAST B therefore resume at
    // different starts, distinguishing chosen classifiers from membership.
    let source = "WITH input(seq, kind) AS (VALUES
 (1, 'A'), (2, 'B'), (3, 'B'), (4, 'A'),
 (5, 'A'), (6, 'B'), (7, 'A'), (8, 'X'))";
    let definitions = "DEFINE A AS kind <> 'X', B AS kind = 'B'";
    for (label, body, expected) in [
        (
            "zero-field count",
            "SELECT count(*) FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES 1 AS unused ONE ROW PER MATCH PATTERN (A B+ A)",
            vec!["2"],
        ),
        (
            "direct counts and FIRST B",
            "SELECT mn, n, ac, bc FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS n,
 COUNT(A.*) AS ac, COUNT(B.*) AS bc
 ONE ROW PER MATCH AFTER MATCH SKIP TO FIRST B PATTERN (A B+ A)",
            vec!["1 4 2 2", "2 3 2 1", "3 3 2 1"],
        ),
        (
            "direct counts and LAST B",
            "SELECT mn, n, ac, bc FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS n,
 COUNT(A.*) AS ac, COUNT(B.*) AS bc
 ONE ROW PER MATCH AFTER MATCH SKIP TO LAST B PATTERN (A B+ A)",
            vec!["1 4 2 2", "2 3 2 1"],
        ),
        (
            "excluded sequence metadata",
            "SELECT mn, sn, cls FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES MATCH_NUMBER() AS mn,
 MATCH_SEQUENCE_NUMBER() AS sn, CLASSIFIER() AS cls
 ALL ROWS PER MATCH PATTERN (A ({- B -}+) A)",
            vec!["1 1 A", "1 4 A", "2 1 A", "2 3 A"],
        ),
        (
            "passthrough and excluded sequence metadata",
            "SELECT seq, kind, mn, sn, cls FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES MATCH_NUMBER() AS mn,
 MATCH_SEQUENCE_NUMBER() AS sn, CLASSIFIER() AS cls
 ALL ROWS PER MATCH PATTERN (A ({- B -}+) A)",
            vec!["1 A 1 1 A", "4 A 1 4 A", "5 A 2 1 A", "7 A 2 3 A"],
        ),
        (
            "passthrough without metadata",
            "SELECT seq, kind FROM input MATCH_RECOGNIZE (
 ORDER BY seq ALL ROWS PER MATCH PATTERN (A B+ A)",
            vec!["1 A", "2 B", "3 B", "4 A", "5 A", "6 B", "7 A"],
        ),
        (
            "input-valued SUM over selected rows",
            "SELECT total FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES SUM(seq) AS total
 ONE ROW PER MATCH PATTERN (A B+ A)",
            vec!["10", "18"],
        ),
        (
            "compact winners with unmatched rows",
            "SELECT seq, cls FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES CLASSIFIER() AS cls
 ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B+ A)",
            vec!["1 A", "2 B", "3 B", "4 A", "5 A", "6 B", "7 A", "8 NULL"],
        ),
    ] {
        let sql = format!("{source} {body} {definitions})");
        let (mut rows, compact_plan) = run_query_with_plan(&compact, &sql, label).await?;
        let (mut reference, general_plan) =
            run_query_with_plan(&general, &sql, label).await?;
        rows.sort();
        reference.sort();
        assert_eq!(rows, expected, "{label}");
        assert_eq!(rows, reference, "{label}: forced General differs");
        for (plan, is_compact) in [(&compact_plan, true), (&general_plan, false)] {
            let [compact_matches, materializations] = plan_metric_counts(
                plan.as_ref(),
                ["output.compact_matches", "output.materializations"],
            );
            if is_compact {
                assert!(compact_matches > 0, "{label}: compact output did not run");
                assert_eq!(
                    materializations, 0,
                    "{label}: compact output reconstructed steps"
                );
            } else {
                assert_eq!(compact_matches, 0, "{label}: fallback used compact output");
                assert!(
                    materializations > 0,
                    "{label}: fallback did not walk a selected path"
                );
            }
        }
    }
    let missing_target = "WITH input(seq, kind) AS (VALUES (1, 'B'))
SELECT n FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES COUNT(*) AS n ONE ROW PER MATCH
 AFTER MATCH SKIP TO FIRST B PATTERN (A | B)
 DEFINE A AS kind <> 'X', B AS kind = 'B')";
    for context in [&compact, &general] {
        let error = run_query_lines(context, missing_target, "unchosen skip target")
            .await
            .expect_err("B membership cannot stand in for the chosen A classifier");
        assert!(
            error
                .to_string()
                .contains("AFTER MATCH SKIP TO FIRST B: symbol not found in match"),
            "{error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn compact_selected_output_bounds_atomic_validation_without_changing_lane()
-> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_parallel_no_partition = true;
    let compact = ConfidenceContextBuilder::new(7, 1, config.clone())
        .build()
        .await?;
    config.diagnostics.disable_compact_paths = true;
    let general = ConfidenceContextBuilder::new(7, 1, config).build().await?;
    let values = (1..=66)
        .map(|seq| format!("({seq})"))
        .collect::<Vec<_>>()
        .join(",");
    for length in [64, 65] {
        // Fixed repetitions are acyclic: every consumed edge occupies one
        // compressed run. This crosses the publication limit, not Lane capacity.
        let sql = format!(
            "WITH input(seq) AS (VALUES {values})
SELECT n FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES COUNT(*) AS n ONE ROW PER MATCH
 PATTERN (A{{{length}}}) DEFINE A AS TRUE)"
        );
        let (rows, plan) =
            run_query_with_plan(&compact, &sql, "compact run boundary").await?;
        let reference = run_query_lines(&general, &sql, "General run boundary").await?;
        assert_eq!(rows, [length.to_string()]);
        assert_eq!(rows, reference);
        let [compact_matches, materializations, specialized, generic] =
            plan_metric_counts(
                plan.as_ref(),
                [
                    "output.compact_matches",
                    "output.materializations",
                    "route.scan.specialized",
                    "route.scan.generic",
                ],
            );
        assert!(specialized > 0, "{length}: the scanner must remain Lane");
        assert_eq!(
            generic, 0,
            "{length}: the boundary must not force General scanning"
        );
        assert_eq!(compact_matches, usize::from(length == 64));
        assert_eq!(materializations, usize::from(length == 65));
    }
    Ok(())
}

#[tokio::test]
async fn row_offset_static_expression_reads_both_directions_with_sql_nulls()
-> TestResult<()> {
    let sql = "WITH r(p, seq, a, b) AS (VALUES
        (1,1,10,100),(1,2,20,1),(1,3,2,3),(1,4,4,9),(1,5,-1,NULL),
        (2,1,-2,-100),(2,2,20,1),(2,3,20,0)),
        t AS (SELECT p,seq,CAST(a AS DOUBLE) AS x,CAST(b AS DOUBLE) AS y FROM r)
        SELECT seq FROM t MATCH_RECOGNIZE (
          PARTITION BY p ORDER BY seq ALL ROWS PER MATCH PATTERN (A)
          DEFINE A AS PREV(x,2) + NEXT(y) > x OR (NEXT(y) IS NULL AND x < 0.0)
        ) ORDER BY seq";
    for batch_size in [1, 32] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_parallel_no_partition = true;
        let ctx = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        let (rows, plan) = run_query_with_plan(&ctx, sql, "static row offsets").await?;
        assert_eq!(rows, ["3", "5"]);
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert!(
            plan.contains("PackedNavigation") && !plan.contains("WindowAggExec"),
            "{plan}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn static_offset_arithmetic_defers_errors_until_the_transition_is_demanded()
-> TestResult<()> {
    use datafusion::physical_plan::displayable;
    let sql = "WITH t(p,seq,x,y) AS (VALUES
         (1,1,0,0),(1,2,10,0),(1,3,9223372036854775807,0),
         (1,4,13,0),(1,5,0,1),
         (2,1,0,1),(2,2,10,0),(2,3,0,0),(2,4,13,0),
         (3,1,0,1))
         SELECT p FROM t MATCH_RECOGNIZE (
             PARTITION BY p ORDER BY seq MEASURES COUNT(*) AS n
             ONE ROW PER MATCH PATTERN (A B)
             DEFINE A AS seq=3, B AS B.x / PREV(B.x,2) + NEXT(B.y) = 2
         ) ORDER BY p";
    for batch_size in [1, 2, 3, 7, 16, 8192] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_parallel_no_partition = true;
        let ctx = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        let (rows, plan) =
            run_query_with_plan(&ctx, sql, "local offset expression").await?;
        assert_eq!(rows, ["1"]);
        let plan = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            plan.contains("static_input=PackedNavigation")
                && !plan.contains("WindowAggExec"),
            "{plan}"
        );
        // A conventional partition boundary can require a nested comparator.
        // Keep the original LAG/LEAD operator for its list key.
        let nested = sql
            .replace(
                "SELECT p FROM t MATCH_RECOGNIZE",
                ", keyed AS (SELECT make_array(p) AS p, seq, x, y FROM t)
             SELECT n FROM keyed MATCH_RECOGNIZE",
            )
            .replace(") ORDER BY p", ") ORDER BY n");
        let (rows, plan) =
            run_query_with_plan(&ctx, &nested, "nested offset partition").await?;
        assert_eq!(rows, ["2"]);
        assert!(
            displayable(plan.as_ref())
                .indent(true)
                .to_string()
                .contains("WindowAggExec")
        );

        // Division by zero on row 3 never runs. MIN / -1 on the proposed B
        // row must overflow under both permissive and checked arithmetic.
        let reached = sql.replace("(1,2,10,0)", "(1,2,-1,0)").replace(
            "(1,4,13,0)",
            "(1,4,CAST('-9223372036854775808' AS BIGINT),0)",
        );
        let error = run_query_lines(&ctx, &reached, "demanded offset expression")
            .await
            .expect_err("MIN / -1 must fail when the offset predicate is reached");
        assert!(
            matches!(
                error.downcast_ref::<DataFusionError>().map(DataFusionError::find_root),
                Some(DataFusionError::ArrowError(source, _))
                    if matches!(source.as_ref(), ArrowError::ArithmeticOverflow(_))
            ),
            "expected arithmetic overflow, got {error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn guarded_and_unguarded_static_errors_follow_the_selected_rows() -> TestResult<()>
{
    let context = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let query = |guard: &str, predicate: &str| {
        format!(
        "WITH t(seq, txt, y) AS (VALUES (1,'oops',0),(2,'19',1),(3,'18',0),(4,'bad',2))
         SELECT n FROM t MATCH_RECOGNIZE (ORDER BY seq MEASURES COUNT(*) AS n
           ONE ROW PER MATCH PATTERN (A B) DEFINE A AS {guard}, B AS {predicate})"
    )
    };
    for predicate in ["CAST(B.txt AS BIGINT) > 0", "10 / y > 1", "10 % y = 0"] {
        assert_eq!(
            run_query_lines(
                &context,
                &query("seq=1", predicate),
                "unreached static fault"
            )
            .await?,
            ["2"]
        );
    }
    let guarded = query("seq=2", "y <> 0 AND 10 / y > 1");
    assert!(
        run_query_lines(&context, &guarded, "short-circuited static fault")
            .await?
            .is_empty()
    );
    for (guard, predicate, message) in [
        ("seq=2", "10 / y > 1", "divide by zero"),
        ("seq=2", "10 % y = 0", "divide by zero"),
        ("seq=3", "CAST(B.txt AS BIGINT) > 0", "cast"),
    ] {
        let error =
            run_query_lines(&context, &query(guard, predicate), "reached static fault")
                .await
                .expect_err("reached row fails the predicate");
        assert!(
            error.to_string().to_lowercase().contains(message),
            "{error}"
        );
    }
    assert_eq!(context.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn static_demand_observes_alternation_priority_and_reluctant_exit() -> TestResult<()>
{
    // Exercise both Lane (fallible typed ABS overflow) and General (fallible
    // Physical division) so both unified scanners preserve alternation priority
    // and reluctant-exit demand semantics.
    for (values, bad_predicate, route, error_fragment, disable_compact) in [
        (
            "(1, CAST(1 AS BIGINT)), (2, CAST(-9223372036854775807 AS BIGINT) - 1)",
            "ABS(y) > 0",
            "route.scan.specialized",
            "overflow",
            false,
        ),
        (
            "(1, 1), (2, 0)",
            "10 / y > 1",
            "route.scan.generic",
            "divide by zero",
            true,
        ),
    ] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_parallel_no_partition = true;
        config.diagnostics.disable_compact_paths = disable_compact;
        let ctx = ConfidenceContextBuilder::new(1, 1, config).build().await?;
        let query = |pattern: &str, defines: &str| {
            format!(
                "WITH t(i,y) AS (VALUES {values})
                 SELECT n FROM t MATCH_RECOGNIZE (ORDER BY i
                   MEASURES COUNT(*) AS n ONE ROW PER MATCH PATTERN ({pattern})
                   DEFINE H AS i=1, BAD AS {bad_predicate} {defines})"
            )
        };
        let good = ", OK AS i=2";
        let (rows, plan) = run_query_with_plan(
            &ctx,
            &query("H (OK | BAD)", good),
            "preferred acceptance",
        )
        .await?;
        assert_eq!(rows, ["2"]);
        let [count] = plan_metric_counts(plan.as_ref(), [route]);
        assert!(count > 0, "{route} must exercise the requested scanner");
        assert_eq!(
            run_query_lines(&ctx, &query("H BAD*?", ""), "reluctant exit").await?,
            ["1"]
        );
        for pattern in ["H (BAD | OK)", "H (OK H | BAD)"] {
            let error =
                run_query_lines(&ctx, &query(pattern, good), "demanded competing fault")
                    .await
                    .expect_err(
                        "the preferred path has not accepted on the faulting row",
                    );
            assert!(
                error.to_string().to_lowercase().contains(error_fragment),
                "{pattern}, route={route}: {error}"
            );
        }
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 / Arrow 59 does not raise the expected Decimal(38,6) arithmetic overflow error (fixed in Arrow 60 / DataFusion 56).
/*
#[tokio::test]
async fn decimal_overflow_reports_the_ordinary_sql_error_only_when_reached()
-> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let input = "WITH ledger(seq, txt) AS (VALUES (1,'0.5'), (2,'2.01'),
                 (3,'99999999999999999999999999999999.999999')),
                 t AS (SELECT seq, CAST(txt AS DECIMAL(38,6)) AS amount FROM ledger)";
    for predicate in [
        "amount + amount > 1",
        "amount * amount > 1",
        "CAST(amount + CAST('0.01' AS DECIMAL(3,2)) AS DECIMAL(10,2)) > 1",
    ] {
        let ordinary = format!("{input} SELECT {predicate} FROM t WHERE seq=3");
        let error = ctx.sql(&ordinary).await?.collect().await.unwrap_err();
        let matcher = |start| {
            format!(
            "{input} SELECT lo FROM t MATCH_RECOGNIZE (ORDER BY seq MEASURES FIRST(seq) AS lo
             ONE ROW PER MATCH PATTERN (A B) DEFINE A AS seq={start}, B AS {predicate})"
        )
        };
        assert_eq!(
            run_query_lines(&ctx, &matcher(1), "undemanded Decimal overflow").await?,
            ["1"]
        );
        let reached = ctx.sql(&matcher(2)).await?.collect().await.unwrap_err();
        assert_eq!(
            reached.find_root().to_string(),
            error.find_root().to_string(),
            "{predicate}"
        );
    }
    Ok(())
}
*/

#[tokio::test]
async fn null_typed_define_predicates_reject_rows_and_preserve_errors() -> TestResult<()>
{
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let source =
        "WITH t(seq, id, null_col) AS (VALUES (1, 1, NULL), (2, 2, NULL), (3, 3, NULL))";
    for (label, pattern, defines) in [
        ("static NULL literal", "A | B", "A AS NULL, B AS id = 2"),
        ("static Null column", "A | B", "A AS null_col, B AS id = 2"),
        (
            "static NULL CASE",
            "A | B",
            "A AS CASE WHEN id > 0 THEN NULL END, B AS id = 2",
        ),
        (
            "static PREV(NULL CASE)",
            "A | B",
            "A AS PREV(CASE WHEN id > 0 THEN NULL END), B AS id = 2",
        ),
        (
            "static PREV(null_col)",
            "A | B",
            "A AS PREV(null_col), B AS id = 2",
        ),
        (
            "match-aware sibling NULL",
            "A | B+",
            "A AS NULL, B AS id = 2 AND COUNT(B.*) <= 1",
        ),
        (
            "match-aware NULL CASE",
            "A+ | B",
            "A AS CASE WHEN SUM(A.id) > 0 THEN NULL END, B AS id = 2",
        ),
    ] {
        let sql = format!(
            "{source} SELECT seq, cls FROM t MATCH_RECOGNIZE (
                ORDER BY seq MEASURES CLASSIFIER() AS cls
                ALL ROWS PER MATCH PATTERN ({pattern}) DEFINE {defines}
            ) ORDER BY seq"
        );
        assert_eq!(
            run_query_lines(&ctx, &sql, label).await?,
            ["2 B"],
            "{label}"
        );
    }

    // Fallible Null-typed DEFINE predicates must preserve runtime errors only when reached.
    let fault_source = "WITH t(seq, id) AS (VALUES (1, 1), (2, 0), (3, 2))";
    for (label, pattern, guard_suffix) in [
        ("static", "H A", ""),
        ("match-aware", "H+ A", " AND SUM(H.id) > 0"),
    ] {
        let query = |start_seq| {
            format!(
                "{fault_source} SELECT seq FROM t MATCH_RECOGNIZE (
                    ORDER BY seq ALL ROWS PER MATCH PATTERN ({pattern})
                    DEFINE H AS seq = {start_seq}{guard_suffix},
                           A AS CASE WHEN 1 / id > 0 THEN NULL END
                ) ORDER BY seq"
            )
        };
        assert!(
            run_query_lines(&ctx, &query(3), "unreached Null CASE fault")
                .await?
                .is_empty(),
            "{label}: unreached row must not evaluate 1 / id"
        );
        let error = run_query_lines(&ctx, &query(1), "reached Null CASE fault")
            .await
            .expect_err("reached row must preserve divide-by-zero error");
        assert!(
            error.to_string().to_lowercase().contains("divide by zero"),
            "{label}: {error}"
        );
    }

    for (predicate, expected) in [
        ("1", "must be Boolean, got Int64"),
        ("'x'", "must be Boolean, got Utf8"),
    ] {
        let sql = format!(
            "{source} SELECT seq FROM t MATCH_RECOGNIZE (
                ORDER BY seq ALL ROWS PER MATCH PATTERN (A) DEFINE A AS {predicate}
            )"
        );
        let error = run_query_lines(&ctx, &sql, "non-Boolean DEFINE")
            .await
            .expect_err("non-Boolean non-Null DEFINE must fail planning");
        assert!(error.to_string().contains(expected), "{predicate}: {error}");
    }
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn deferred_metadata_navigation_and_typed_null_next_defaults_execute_cleanly()
-> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let lookahead_source = "WITH t(part, seq, kind) AS (VALUES
        (1, 1, 'A'), (1, 2, 'B'), (1, 3, 'C'),
        (2, 1, 'A'), (2, 2, 'B'))";
    for (label, predicate, expected) in [
        (
            "NEXT(CLASSIFIER() IS NOT NULL, 1, false)",
            "kind = 'B' AND NEXT(CLASSIFIER() IS NOT NULL, 1, false)",
            [].as_slice(),
        ),
        (
            "NEXT(CLASSIFIER()) IS NULL",
            "kind = 'B' AND NEXT(CLASSIFIER()) IS NULL",
            ["1 2", "2 2"].as_slice(),
        ),
        (
            "NEXT(CLASSIFIER(), 1, 'EOF') IS NULL",
            "kind = 'B' AND NEXT(CLASSIFIER(), 1, 'EOF') IS NULL",
            ["1 2"].as_slice(),
        ),
        (
            "NEXT(CLASSIFIER()) = ''",
            "kind = 'B' AND NEXT(CLASSIFIER()) = ''",
            [].as_slice(),
        ),
        (
            "NEXT(CASE WHEN seq > 0 THEN CAST(MATCH_NUMBER() AS BIGINT) END, 1, 0) > 0",
            "kind = 'B' AND NEXT(CASE WHEN seq > 0 THEN CAST(MATCH_NUMBER() AS BIGINT) END, 1, 0) > 0",
            ["1 2"].as_slice(),
        ),
    ] {
        let sql = format!(
            "{lookahead_source}
             SELECT part, b_seq FROM t MATCH_RECOGNIZE (
                 PARTITION BY part ORDER BY seq
                 MEASURES FIRST(B.seq) AS b_seq
                 ONE ROW PER MATCH
                 PATTERN (A B)
                 DEFINE A AS kind = 'A', B AS {predicate}
             ) ORDER BY part, b_seq"
        );
        assert_eq!(
            run_query_lines(&ctx, &sql, label).await?,
            expected,
            "{label}"
        );
    }

    let prev_cast_metadata = "WITH t(seq, kind, v) AS (VALUES
            (1, 'X', 10), (2, 'A', 20), (3, 'B', 30))
        SELECT seq, cls FROM t MATCH_RECOGNIZE (
            ORDER BY seq MEASURES CLASSIFIER() AS cls
            ALL ROWS PER MATCH PATTERN (X A B)
            DEFINE X AS kind = 'X', A AS kind = 'A',
                   B AS kind = 'B' AND PREV(CAST(A.v + MATCH_NUMBER() AS BIGINT), 1, 0) = 11
        ) ORDER BY seq";
    assert_eq!(
        run_query_lines(&ctx, prev_cast_metadata, "PREV CAST metadata").await?,
        ["1 X", "2 A", "3 B"]
    );

    let typed_null_next_default = "WITH t(part, seq, kind, d, amount) AS (VALUES
            (1, 1, 'A', DATE '2025-01-01', CAST(10.50 AS DECIMAL(15, 2))),
            (1, 2, 'B', DATE '2025-01-02', CAST(20.25 AS DECIMAL(15, 2))),
            (2, 1, 'B', DATE '2025-01-03', CAST(30.00 AS DECIMAL(15, 2))),
            (3, 1, 'A', DATE '2025-01-04', CAST(40.00 AS DECIMAL(15, 2))),
            (3, 2, 'B', DATE '2025-01-05', CAST(50.00 AS DECIMAL(15, 2))))
        SELECT part, b_seq FROM t MATCH_RECOGNIZE (
            PARTITION BY part ORDER BY seq
            MEASURES FIRST(B.seq) AS b_seq
            ONE ROW PER MATCH
            PATTERN (A? B)
            DEFINE
                A AS kind = 'A',
                B AS kind = 'B' AND (
                    (part = 1
                        AND NEXT(A.d, 1, CAST(NULL AS BOOLEAN)) = DATE '2025-01-02'
                        AND NEXT(A.amount, 1, CAST(NULL AS BOOLEAN)) = CAST(20.25 AS DECIMAL(15, 2)))
                    OR (part = 2
                        AND NEXT(A.d, 1, CAST(NULL AS BOOLEAN)) IS NULL
                        AND NEXT(A.amount, 1, CAST(NULL AS BOOLEAN)) IS NULL)
                    OR (part = 3
                        AND NEXT(A.d, 2, CAST(NULL AS BOOLEAN)) IS NULL
                        AND NEXT(A.amount, 2, CAST(NULL AS BOOLEAN)) IS NULL)
                )
        ) ORDER BY part, b_seq";
    assert_eq!(
        run_query_lines(&ctx, typed_null_next_default, "typed NULL NEXT default").await?,
        ["1 2", "2 1", "3 2"]
    );
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn null_typed_leading_boolean_chain_define_predicates_plan_and_evaluate()
-> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let source = "WITH t(seq, flag) AS (VALUES (1, true), (2, false), (3, true))";

    let or_self_count = format!(
        "{source} SELECT seq, mn, cls FROM t MATCH_RECOGNIZE (
            ORDER BY seq MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
            ALL ROWS PER MATCH PATTERN (A+)
            DEFINE A AS (CASE WHEN flag THEN NULL END) OR COUNT(A.*) <= 1
        ) ORDER BY seq"
    );
    assert_eq!(
        run_query_lines(&ctx, &or_self_count, "Null CASE OR COUNT(A.*) <= 1").await?,
        ["1 1 A", "2 2 A", "3 3 A"]
    );

    let or_cross_count = format!(
        "{source} SELECT seq, cls FROM t MATCH_RECOGNIZE (
            ORDER BY seq MEASURES CLASSIFIER() AS cls
            ALL ROWS PER MATCH PATTERN (H+ A+)
            DEFINE H AS seq <= 2,
                   A AS (CASE WHEN flag THEN NULL END) OR COUNT(H.*) >= 2
        ) ORDER BY seq"
    );
    assert_eq!(
        run_query_lines(&ctx, &or_cross_count, "Null CASE OR COUNT(H.*) >= 2").await?,
        ["1 H", "2 H", "3 A"]
    );

    for (label, define_a) in [
        (
            "Null CASE OR COUNT(A.*) >= 2",
            "(CASE WHEN flag THEN NULL END) OR COUNT(A.*) >= 2",
        ),
        (
            "COALESCE(NULL, NULL) AND COUNT(A.*) <= 2",
            "COALESCE(NULL, NULL) AND COUNT(A.*) <= 2",
        ),
        (
            "Boolean prefix before Null CASE AND COUNT(A.*) <= 2",
            "seq > 0 AND (CASE WHEN flag THEN NULL END) AND COUNT(A.*) <= 2",
        ),
    ] {
        let sql = format!(
            "{source} SELECT seq, cls FROM t MATCH_RECOGNIZE (
                ORDER BY seq MEASURES CLASSIFIER() AS cls
                ALL ROWS PER MATCH PATTERN (A+ | B)
                DEFINE A AS {define_a}, B AS seq = 2
            ) ORDER BY seq"
        );
        assert_eq!(
            run_query_lines(&ctx, &sql, label).await?,
            ["2 B"],
            "{label}"
        );
    }

    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 Coalesce/IsTrue simplification leaves __mr_symbol_b nullable across optimize_projections (fixed in DataFusion 56).
/*
#[tokio::test]
async fn static_navigation_typed_null_defaults_and_coerced_fallible_values()
-> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let source = "WITH t(seq, d, amount) AS (VALUES
        (1, DATE '2025-01-01', CAST(10.50 AS DECIMAL(15, 2))),
        (2, DATE '2025-01-02', CAST(20.25 AS DECIMAL(15, 2))))";
    for qualifier in ["", "B."] {
        for (function, date, amount, expected) in [
            ("NEXT", "2025-01-02", "20.25", "1"),
            ("PREV", "2025-01-01", "10.50", "2"),
        ] {
            for (column, target) in [
                ("d", format!("DATE '{date}'")),
                ("amount", format!("CAST({amount} AS DECIMAL(15, 2))")),
            ] {
                let navigation =
                    format!("{function}({qualifier}{column}, 1, CAST(NULL AS BOOLEAN))");
                let sql = format!(
                    "{source} SELECT seq FROM t MATCH_RECOGNIZE (
                    ORDER BY seq ALL ROWS PER MATCH PATTERN (B)
                    DEFINE B AS {navigation} = {target}) ORDER BY seq"
                );
                assert_eq!(run_query_lines(&ctx, &sql, &navigation).await?, [expected]);
                let sql = format!(
                    "{source} SELECT seq FROM t MATCH_RECOGNIZE (
                    ORDER BY seq ALL ROWS PER MATCH PATTERN (B)
                    DEFINE B AS {navigation} IS NULL) ORDER BY seq"
                );
                let boundary = if function == "NEXT" { "2" } else { "1" };
                assert_eq!(
                    run_query_lines(&ctx, &sql, "typed NULL boundary").await?,
                    [boundary]
                );
            }
        }
    }
    for function in ["PREV", "NEXT"] {
        let sql = format!("{source} SELECT seq FROM t MATCH_RECOGNIZE (
            ORDER BY seq ALL ROWS PER MATCH PATTERN (B)
            DEFINE B AS COALESCE({function}(CASE WHEN seq > 0 THEN NULL END, 1, CAST(NULL AS BOOLEAN)), TRUE)) ORDER BY seq");
        assert_eq!(
            run_query_lines(&ctx, &sql, "NULL value Boolean refinement").await?,
            ["1", "2"]
        );
        let invalid_nav = format!("{source} SELECT seq FROM t MATCH_RECOGNIZE (
            ORDER BY seq ALL ROWS PER MATCH PATTERN (B)
            DEFINE B AS COALESCE({function}(NULL, 1, CAST(NULL AS BOOLEAN)), TRUE)) ORDER BY seq");
        assert!(
            run_query_lines(&ctx, &invalid_nav, "constant navigation rejected")
                .await
                .is_err()
        );
        let sql = format!(
            "{source} SELECT seq FROM t MATCH_RECOGNIZE (
            ORDER BY seq ALL ROWS PER MATCH PATTERN (B)
            DEFINE B AS {function}(amount, 1, 'invalid decimal') IS NULL)"
        );
        assert!(
            run_query_lines(&ctx, &sql, "invalid non-null default")
                .await
                .is_err()
        );
    }
    for qualifier in ["", "B."] {
        for (function, expected) in [("PREV", "1"), ("NEXT", "3")] {
            for predicate in [
                format!(
                    "{function}(COALESCE({qualifier}x / {qualifier}y, 1.5), 1, 2.5) > 2.0"
                ),
                format!(
                    "{function}(COALESCE({qualifier}x / {qualifier}y, CAST(0 AS BIGINT)), 1, 3000000000) = 3000000000"
                ),
            ] {
                let sql = format!(
                    "WITH t(seq, x, y) AS (VALUES
                    (1, CAST(1 AS INT), CAST(1 AS INT)), (2, NULL, 1), (3, 1, 1))
                    SELECT seq FROM t MATCH_RECOGNIZE (
                        ORDER BY seq ALL ROWS PER MATCH PATTERN (B)
                        DEFINE B AS {predicate}) ORDER BY seq"
                );
                assert_eq!(run_query_lines(&ctx, &sql, &predicate).await?, [expected]);
            }
        }
    }
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}
*/

#[tokio::test]
async fn measures_navigation_guards_unmatched_empty_and_symbol_rows() -> TestResult<()> {
    for batch_size in [1, 16] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        for (function, other, anchor, expected) in [
            (
                "PREV",
                "NEXT",
                3,
                ["1 NULL NULL", "2 NULL NULL", "3 1 4", "4 NULL NULL"],
            ),
            (
                "NEXT",
                "PREV",
                2,
                ["1 NULL NULL", "2 1 1", "3 NULL NULL", "4 NULL NULL"],
            ),
        ] {
            // The opposite navigation emits an unused halo with denom = 0.
            // The demanded halo has denom = 1; unmatched copies must stay inert.
            for rows in [
                "ALL ROWS PER MATCH WITH UNMATCHED ROWS",
                "ONE ROW PER MATCH",
            ] {
                let projection = if rows.starts_with("ONE") {
                    "v, context"
                } else {
                    "seq, v, context"
                };
                let sql = format!(
                    "WITH t(seq, denom) AS (VALUES (1, 0), (2, 1), (3, 1), (4, 0))
                    SELECT {projection} FROM t MATCH_RECOGNIZE (
                        ORDER BY seq MEASURES {function}(1 / denom, 1) AS v,
                            {other}(seq, 1) AS context
                        {rows} PATTERN (A) DEFINE A AS seq = {anchor})
                    ORDER BY {projection}"
                );
                let expected = if rows.starts_with("ONE") {
                    vec![if function == "PREV" { "1 4" } else { "1 1" }]
                } else {
                    expected.to_vec()
                };
                assert_eq!(
                    run_query_lines(&ctx, &sql, "navigation halo guards").await?,
                    expected
                );
            }
        }

        for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH SHOW EMPTY MATCHES"] {
            for offset in [0, 1] {
                let sql = format!(
                    "WITH t(seq, denom) AS (VALUES (1, 0), (2, 0))
                    SELECT DISTINCT p, n, pd, nd, pf, nl FROM t MATCH_RECOGNIZE (
                        ORDER BY seq MEASURES
                            PREV(1 / denom, {offset}) AS p,
                            NEXT(1 / denom, {offset}) AS n,
                            PREV(1 / denom, {offset}, 99) AS pd,
                            NEXT(1 / denom, {offset}, 99) AS nd,
                            PREV(FIRST(1 / denom), {offset}, 99) AS pf,
                            NEXT(LAST(1 / denom, 1), {offset}, 99) AS nl
                        {rows} PATTERN (A*) DEFINE A AS FALSE)"
                );
                assert_eq!(
                    run_query_lines(&ctx, &sql, "empty navigation guards").await?,
                    ["NULL NULL NULL NULL NULL NULL"]
                );
            }

            for value in ["1 / A.denom", "FIRST(1 / A.denom)", "LAST(1 / A.denom, 1)"] {
                for default in ["", ", 99"] {
                    let sql = format!(
                        "WITH t(seq, denom) AS (VALUES (1, 1), (2, 0))
                        SELECT p, n FROM t MATCH_RECOGNIZE (
                            ORDER BY seq MEASURES
                                PREV({value}, 0{default}) AS p,
                                NEXT({value}, 0{default}) AS n
                            {rows} PATTERN (A B)
                            DEFINE A AS seq = 1, B AS seq = 2)"
                    );
                    let row = if value.starts_with("LAST") {
                        if default.is_empty() {
                            "NULL NULL"
                        } else {
                            "99 99"
                        }
                    } else {
                        "1 1"
                    };
                    let expected = vec![row; if rows.starts_with("ONE") { 1 } else { 2 }];
                    assert_eq!(
                        run_query_lines(&ctx, &sql, "zero-offset symbol guards").await?,
                        expected
                    );
                }
            }

            // Positive offsets read physical targets even when their symbol
            // differs from the anchor's symbol.
            let sql = format!(
                "WITH t(seq, denom) AS (VALUES (1, 2), (2, 5), (3, 2))
                SELECT p, n FROM t MATCH_RECOGNIZE (
                    ORDER BY seq MEASURES
                        PREV(10 / A.denom, 1) AS p, NEXT(10 / A.denom, 1) AS n
                    {rows} PATTERN (A B A) DEFINE A AS seq <> 2, B AS seq = 2)"
            );
            let expected = if rows.starts_with("ONE") {
                vec!["2 NULL"]
            } else {
                vec!["NULL 2", "NULL 2", "2 NULL"]
            };
            assert_eq!(
                run_query_lines(&ctx, &sql, "shifted targets cross symbols").await?,
                expected
            );
        }
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE into AND/OR eagerly evaluating fallible branches (fixed in DataFusion 56).
/*
#[tokio::test]
async fn measures_evaluate_filters_and_fallible_arguments_only_on_selected_rows()
-> TestResult<()> {
    for batch_size in [1, 16] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH SHOW EMPTY MATCHES"] {
            let sql = format!(
                "WITH t(seq, denom) AS (VALUES (1, 0), (2, 0))
                SELECT DISTINCT n, s FROM t MATCH_RECOGNIZE (
                    ORDER BY seq
                    MEASURES COUNT(*) FILTER (WHERE 1 / denom > 0) AS n,
                        SUM(1 / A.denom) AS s
                    {rows} PATTERN (A*) DEFINE A AS FALSE)"
            );
            assert_eq!(
                run_query_lines(&ctx, &sql, "empty match guards").await?,
                ["0 NULL"]
            );

            let sql = format!(
                "WITH t(seq, denom) AS (VALUES (1, 1), (2, 0))
                SELECT n, s FROM t MATCH_RECOGNIZE (
                    ORDER BY seq
                    MEASURES COUNT(A.*) FILTER (WHERE 1 / A.denom > 0) AS n,
                        SUM(1 / A.denom) AS s
                    {rows} PATTERN (A B) DEFINE A AS seq = 1, B AS seq = 2)"
            );
            let expected = if rows.starts_with("ONE") {
                vec!["1 1"]
            } else {
                vec!["1 1", "1 1"]
            };
            assert_eq!(
                run_query_lines(&ctx, &sql, "symbol row guards").await?,
                expected
            );
        }

        let buffer = "WITH t(seq, denom) AS (VALUES (1, 0), (2, 1), (3, 0))
            SELECT n, s, f, l, p, q FROM t MATCH_RECOGNIZE (
                ORDER BY seq
                MEASURES COUNT(*) FILTER (WHERE 1 / denom > 0) AS n,
                    SUM(1 / A.denom) AS s,
                    FIRST(1 / A.denom) AS f, LAST(1 / A.denom) AS l,
                    PREV(seq) AS p, NEXT(seq) AS q
                ONE ROW PER MATCH PATTERN (A) DEFINE A AS seq = 2)";
        assert_eq!(
            run_query_lines(&ctx, buffer, "ONE ROW buffer guards").await?,
            ["1 1 1 1 1 3"]
        );

        let unmatched = "WITH t(seq, denom) AS (VALUES (1, 0), (2, 1), (3, 0))
            SELECT seq, n, s FROM t MATCH_RECOGNIZE (
                ORDER BY seq
                MEASURES COUNT(*) FILTER (WHERE 1 / denom > 0) AS n,
                    SUM(1 / A.denom) AS s
                ALL ROWS PER MATCH WITH UNMATCHED ROWS
                PATTERN (A) DEFINE A AS seq = 2) ORDER BY seq";
        assert_eq!(
            run_query_lines(&ctx, unmatched, "unmatched row guards").await?,
            ["1 NULL NULL", "2 1 1", "3 NULL NULL"]
        );

        // The effective user FILTER must also guard arguments on assigned rows.
        for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH"] {
            let sql = format!(
                "WITH t(seq, denom) AS (VALUES (1, 0), (2, 1))
                SELECT n, s FROM t MATCH_RECOGNIZE (
                    ORDER BY seq
                    MEASURES COUNT(1 / A.denom) FILTER (WHERE A.denom <> 0) AS n,
                        SUM(1 / A.denom) FILTER (WHERE A.denom <> 0) AS s
                    {rows} PATTERN (A+) DEFINE A AS TRUE)"
            );
            let expected = if rows.starts_with("ONE") {
                vec!["1 1"]
            } else {
                vec!["0 NULL", "1 1"]
            };
            assert_eq!(
                run_query_lines(&ctx, &sql, "effective FILTER guards args").await?,
                expected
            );
        }

        for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH"] {
            for predicate in ["1", "DATE '2025-01-01'"] {
                let sql = format!(
                    "WITH t(seq) AS (VALUES (1))
                    SELECT n FROM t MATCH_RECOGNIZE (ORDER BY seq
                        MEASURES COUNT(*) FILTER (WHERE {predicate}) AS n
                        {rows} PATTERN (A) DEFINE A AS TRUE)"
                );
                let error = run_query_lines(&ctx, &sql, "non-Boolean FILTER")
                    .await
                    .expect_err("invalid FILTER");
                assert!(
                    error.to_string().contains("FILTER must be Boolean"),
                    "{error}"
                );
            }
            let sql = format!(
                "WITH t(seq) AS (VALUES (1))
                SELECT n FROM t MATCH_RECOGNIZE (ORDER BY seq
                    MEASURES COUNT(*) FILTER (WHERE NULL) AS n
                    {rows} PATTERN (A) DEFINE A AS TRUE)"
            );
            assert_eq!(run_query_lines(&ctx, &sql, "NULL FILTER").await?, ["0"]);
        }

        // Selected rows still raise their original scalar error.
        let invalid = "WITH t(seq, denom) AS (VALUES (1, 0))
            SELECT s FROM t MATCH_RECOGNIZE (ORDER BY seq
                MEASURES SUM(1 / A.denom) AS s ONE ROW PER MATCH
                PATTERN (A) DEFINE A AS TRUE)";
        assert!(
            run_query_lines(&ctx, invalid, "selected divide by zero")
                .await
                .is_err()
        );
        assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    }
    Ok(())
}
*/
