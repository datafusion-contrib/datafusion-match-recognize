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

use std::path::Path;

use datafusion::physical_plan::{ExecutionPlan, display::DisplayableExecutionPlan};
use match_recognize_test_utils::engines::test_cases::parse_test_case_file;

use super::support::confidence::{matcher_metric, run_query_lines, run_query_with_plan};
use super::support::*;

fn candidate_scans(plan: &dyn ExecutionPlan) -> usize {
    matcher_metric(plan, "route.scan.specialized")
        + matcher_metric(plan, "route.scan.generic")
}

#[tokio::test]
async fn monotone_exits_skip_the_failed_run_after_a_late_match() -> TestResult<()> {
    // Row 256 closes the first run, exactly at a batch boundary when split.
    // The following 255 rows must fail without trying each suffix.
    for (batch, slice) in [(1024, 0), (128, 1)] {
        let mut config = MatchRecognizeConfig::default();
        config.limits.yield_slice_micros = slice;
        let ctx = ConfidenceContextBuilder::new(batch, 1, config)
            .build()
            .await?;
        for (repeat, exit) in [
            ("+", "v >= MIN(A.x)"),
            ("{3,}", "MAX(A.x) > 100"),
            ("+", "COUNT(A.*) >= 256"),
            ("+", "v >= 2 * MIN(A.x)::BIGINT"),
            ("+", "202 <= 2 * MAX(A.x)::BIGINT"),
            ("+", "MAX(A.x)::BIGINT - MIN(A.x)::BIGINT >= 1"),
            ("+", "v >= MIN(A.x)::BIGINT + 40"),
            ("+", "v >= 2 * MIN(A.x)::BIGINT + 3"),
            ("+", "MAX(A.x)::BIGINT - 100 >= 100"),
            ("+", "-2 * MAX(A.x)::BIGINT <= -400"),
            ("+", "-MAX(A.x)::BIGINT <= -200"),
            ("+", "MAX(A.x)::BIGINT >= 2 * MIN(A.x)::BIGINT"),
            ("+", "t > 0 AND (COUNT(A.*) >= 256 OR MAX(A.x) >= 200)"),
        ] {
            let query = format!(
                "WITH events AS (
                     SELECT value AS t, CASE WHEN value = 256 THEN 250 ELSE 0 END AS v,
                            CAST(CASE WHEN value = 255 THEN 200
                                      WHEN value % 2 = 0 THEN 100 END AS INT) AS x
                     FROM range(0, 512)
                 )
                 SELECT * FROM events MATCH_RECOGNIZE (
                     ORDER BY t MEASURES FIRST(A.t) AS lo, LAST(B.t) AS hi
                     ONE ROW PER MATCH PATTERN (A{repeat} B)
                     DEFINE A AS t <> 256, B AS {exit}
                 )"
            );
            let label = format!("batch={batch}, {exit}");
            let (rows, plan) = run_query_with_plan(&ctx, &query, &label).await?;
            assert_eq!(rows, ["0 256"], "{label}");
            let starts = candidate_scans(plan.as_ref());
            assert!((2..=3).contains(&starts), "{label}, starts={starts}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn monotone_alternatives_preserve_exit_order_and_skip() -> TestResult<()> {
    // At row 4 both exits work until start 3, where only C contributed.
    // The alternating tail contains no later winner.
    let count = "COUNT(*) AS n";
    let edges = "FIRST(t) AS lo, LAST(t) AS hi, CLASSIFIER() AS cls";
    for (batch, len, measures, repeat, skip, expected) in [
        (1024, 129, count, "+", "PAST LAST ROW", &["5"][..]),
        (8, 129, count, "{2,}", "TO NEXT ROW", &["5", "4", "3"]),
        (2, 8, edges, "+", "PAST LAST ROW", &["0 4 B"]),
        (
            1024,
            8,
            edges,
            "+",
            "TO NEXT ROW",
            &["0 4 B", "1 4 B", "2 4 B", "3 4 D"],
        ),
    ] {
        let ctx =
            ConfidenceContextBuilder::new(batch, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        // An overlapping prefix at row 1 forces the direct cursor to fork.
        let a = if measures == count {
            "k = 0 OR t = 1"
        } else {
            "k = 0"
        };
        let query = format!(
            "WITH events AS (
                 SELECT value AS t, value % 2 AS k,
                        CASE WHEN value = 4 THEN 2 ELSE 1 END AS x
                 FROM range(0, {len})
             )
             SELECT * FROM events MATCH_RECOGNIZE (
                 ORDER BY t MEASURES {measures}
                 ONE ROW PER MATCH AFTER MATCH SKIP {skip}
                 PATTERN ((A | C){repeat} (B | D))
                 DEFINE A AS {a}, C AS k = 1, B AS x > MIN(A.x), D AS x > MIN(C.x)
             )"
        );
        let (rows, plan) = run_query_with_plan(&ctx, &query, skip).await?;
        assert_eq!(rows, expected, "{query}");
        let starts = candidate_scans(plan.as_ref());
        assert!(starts <= rows.len() + 1, "starts={starts}, {query}");
    }
    Ok(())
}

#[tokio::test]
async fn aggregate_exit_retries_preserve_later_matches_and_errors() -> TestResult<()> {
    let query = |values: &str, exit: &str| {
        format!(
            "WITH events(t,x) AS (VALUES {values})
             SELECT * FROM events MATCH_RECOGNIZE (
                 ORDER BY t MEASURES FIRST(A.t) AS lo, LAST(B.t) AS hi
                 ONE ROW PER MATCH PATTERN (A+ B)
                 DEFINE A AS t >= 0, B AS {exit}
             )"
        )
    };
    for batch in [2, 1024] {
        let ctx =
            ConfidenceContextBuilder::new(batch, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        // A winner still has to respect an overlapping skip.
        let overlap = query("(0,1),(1,1),(2,2),(3,1)", "x > MIN(A.x)").replace(
            "ONE ROW PER MATCH",
            "ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW",
        );
        assert_eq!(
            run_query_lines(&ctx, &overlap, "overlap").await?,
            ["0 2", "1 2"]
        );
        let nan = "(0, CAST('NaN' AS DOUBLE)), (1, 1.0), (2, 1.0)";
        for (values, exit, expected) in [
            ("(0,1),(1,9),(2,2)", "x < MIN(A.x)", "1 2"),
            ("(0,9),(1,1),(2,2)", "x > MAX(A.x)", "1 2"),
            (
                "(0,9),(1,1),(2,2)",
                "COUNT(A.*) > 10 OR x > MAX(A.x)",
                "1 2",
            ),
            ("(0,0),(1,0),(2,1)", "COUNT(A.*) <= x", "1 2"),
            ("(0,1),(1,NULL),(2,NULL)", "MIN(A.x) IS NULL", "1 2"),
            (nan, "x <= MAX(A.x)", "0 2"),
            (nan, "x >= MAX(A.x)", "1 2"),
            // Wrapping arithmetic breaks monotonicity in either direction.
            (
                "(0,1),(1,9223372036854775807),(2,1)",
                "0 >= 2 * MIN(A.x)",
                "1 2",
            ),
            (
                "(0,CAST('-9223372036854775808' AS BIGINT)),(1,1),(2,5),(3,5)",
                "MAX(A.x) - MIN(A.x) >= 3",
                "1 3",
            ),
        ] {
            let rows = run_query_lines(&ctx, &query(values, exit), exit).await?;
            assert_eq!(rows, [expected], "batch={batch}, {exit}");
        }
        // Direct comparisons use the same total order as register extrema.
        // Arithmetic on floats and potentially wrapping integers must retry.
        let ascending = "(0,'-inf'::DOUBLE),(1,'NaN'::DOUBLE),(2,'NaN'::DOUBLE)";
        let descending = "(0,'NaN'::DOUBLE),(1,'inf'::DOUBLE),(2,'-inf'::DOUBLE)";
        let decimal = "(0,1::DECIMAL(12,2)),(1,1),(2,1)";
        for (values, exit, expected_starts) in [
            (ascending, "x < MAX(A.x)", 1),
            ("(0,1::REAL),(1,1::REAL),(2,1::REAL)", "x < MAX(A.x)", 1),
            (descending, "x > MIN(A.x)", 1),
            (decimal, "x < MAX(A.x)", 1),
            (decimal, "x > MIN(A.x)", 1),
            ("(0,1.0),(1,1.0),(2,1.0)", "x >= 2.0 * MIN(A.x)", 2),
            ("(0,1),(1,1),(2,1)", "x >= MIN(A.x) + 1", 2),
        ] {
            let (rows, plan) =
                run_query_with_plan(&ctx, &query(values, exit), exit).await?;
            assert!(rows.is_empty(), "{exit}");
            let starts = candidate_scans(plan.as_ref());
            assert_eq!(starts, expected_starts, "batch={batch}, {exit}");
        }
        // Only the retry divides by -1, which must raise an overflow.
        let exit = "0 >= CAST('-9223372036854775808' AS BIGINT) / MIN(A.x)";
        let error = run_query_lines(&ctx, &query("(0,-2),(1,-1),(2,1)", exit), exit)
            .await
            .expect_err("the second start must evaluate B");
        assert!(error.to_string().contains("Arithmetic overflow"), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn stateful_prefix_skips_retries_across_a_gap() -> TestResult<()> {
    // A row of kind 0 breaks every prefix before the next B, even when
    // that B is already visible. A preceding B must still close its match.
    for (batch, slice, disable_optimizer, tail, define) in [
        (1024, 0, false, "B", "B AS kind = 2"),
        (1024, 0, true, "B", "B AS kind = 2"),
        (128, 1, false, "B", "B AS kind = 2"),
        // Mix Boolean and packed checks, with either exit allowed.
        (128, 1, false, "(B|C)", "B AS kind IN (2, 3), C AS kind = 4"),
    ] {
        let mut config = MatchRecognizeConfig::default();
        config.limits.yield_slice_micros = slice;
        config.diagnostics.disable_pattern_optimizer = disable_optimizer;
        let ctx = ConfidenceContextBuilder::new(batch, 1, config)
            .build()
            .await?;
        let query = format!(
            "WITH events AS (
                 SELECT value AS t, value % 10 AS v,
                        CASE WHEN value = 257 THEN 0
                             WHEN value IN (16, 259) THEN 2
                             ELSE 1 END AS kind
                 FROM range(1, 260)
             )
             SELECT * FROM events MATCH_RECOGNIZE (
                 ORDER BY t
                 MEASURES FIRST(A.t) AS t0, LAST(B.t) AS t1
                 ONE ROW PER MATCH
                 AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (A+ {tail})
                 DEFINE A AS kind = 1 AND MAX(A.v) - MIN(A.v) <= 40,
                        {define}
             )"
        );
        let label =
            format!("batch={batch}, tail={tail}, disable_optimizer={disable_optimizer}");
        let (rows, plan) = run_query_with_plan(&ctx, &query, &label).await?;
        assert_eq!(rows, ["1 16", "258 259"], "{label}");
        let starts = candidate_scans(plan.as_ref());
        assert!((2..=3).contains(&starts), "{label}, starts={starts}");
    }
    Ok(())
}

#[tokio::test]
async fn closed_partition_prunes_retries_after_a_stateful_prefix() -> TestResult<()> {
    // The first 256 rows span exactly the allowed range. At row 256, 200
    // completes the suspended match, while 105 invalidates only its first
    // start. With no spike, neither an empty nor a short final batch should
    // cause a new scan of every suffix.
    for (batch, slice) in [(256, 0), (128, 1)] {
        let mut config = MatchRecognizeConfig::default();
        config.limits.yield_slice_micros = slice;
        let ctx = ConfidenceContextBuilder::new(batch, 1, config)
            .build()
            .await?;
        for (len, next, last, expected) in [
            (256, 80, 80, vec![]),
            (257, 80, 80, vec![]),
            (257, 105, 80, vec![]),
            (257, 200, 80, vec!["0 256"]),
            (258, 105, 200, vec!["1 257"]),
            // The first candidate fails before the end of the final batch.
            // Remaining starts still need the closed-tail absence check.
            (381, 105, 80, vec![]),
        ] {
            let query = format!(
                "WITH events AS (
                     SELECT value AS ts, CASE value WHEN 0 THEN 40 WHEN 256 THEN {next}
                         WHEN 257 THEN {last} ELSE 80 END AS latency
                     FROM range(0, {len})
                 )
                 SELECT * FROM events MATCH_RECOGNIZE (
                     ORDER BY ts
                     MEASURES FIRST(ts) AS start_ts, LAST(ts) AS end_ts
                     ONE ROW PER MATCH
                     PATTERN (steady+ spike)
                     DEFINE steady AS MAX(steady.latency) - MIN(steady.latency) <= 40,
                            spike AS latency > 150
                 )"
            );
            let label = format!("batch={batch}, len={len}, next={next}");
            let (rows, plan) = run_query_with_plan(&ctx, &query, &label).await?;
            assert_eq!(rows, expected, "{label}");
            assert!(
                matcher_metric(plan.as_ref(), "replay_batches") > 0,
                "{label}"
            );
            let starts = candidate_scans(plan.as_ref());
            assert!((1..=2).contains(&starts), "{label}, starts={starts}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn closed_tail_prunes_after_the_last_open_match_commits() -> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    config.limits.yield_slice_micros = 0;
    let ctx = ConfidenceContextBuilder::new(256, 1, config)
        .build()
        .await?;
    // Both runs commit at row 255. The unbounded prefix cannot trim the open
    // batch, while the bounded one sees dense markers and earns backoff.
    for (repeat, period) in [("+", 256), ("{1,179}", 16)] {
        let query = format!(
            "WITH events AS (
                 SELECT value AS seq, CASE WHEN value < 256 AND (value+1) % {period} = 0
                     THEN -1 ELSE 1 END AS weight FROM range(0, 449)
             )
             SELECT * FROM events MATCH_RECOGNIZE (
                 ORDER BY seq
                 MEASURES FIRST(seq) AS lo, LAST(seq) AS hi
                 ONE ROW PER MATCH
                 PATTERN (W{repeat} Y)
                 DEFINE W AS MIN(W.weight) >= 0, Y AS weight < 0
             )"
        );
        let (rows, plan) = run_query_with_plan(&ctx, &query, repeat).await?;
        let expected = (0..256)
            .step_by(period)
            .map(|lo| format!("{lo} {}", lo + period - 1))
            .collect::<Vec<_>>();
        assert_eq!(rows, expected);
        assert_eq!(matcher_metric(plan.as_ref(), "input_batches"), 2);
        assert_eq!(matcher_metric(plan.as_ref(), "replay_batches"), 0);
        let starts = candidate_scans(plan.as_ref());
        assert_eq!(starts, rows.len(), "W{repeat} Y");
    }
    Ok(())
}

#[tokio::test]
async fn bounded_prefix_preserves_the_earliest_start_between_batches() -> TestResult<()> {
    // The first batch can rule out zero or just nine starts. A marker on
    // the first row of a later batch completes the earliest surviving start.
    for (batch, marker) in [(193, 386), (256, 768)] {
        let ctx =
            ConfidenceContextBuilder::new(batch, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let query = format!(
            "SELECT * FROM range(0, {}) MATCH_RECOGNIZE (
                 ORDER BY value
                 MEASURES FIRST(value) AS first_row, LAST(value) AS last_row
                 ONE ROW PER MATCH
                 PATTERN (W{{1,247}} Y)
                 DEFINE W AS MIN(W.value) >= 0, Y AS value = {marker}
             )",
            marker * 2 + 1
        );
        let (rows, plan) = run_query_with_plan(&ctx, &query, "bounded prefix").await?;
        assert_eq!(rows, [format!("{} {marker}", marker - 247)]);
        let starts = candidate_scans(plan.as_ref());
        let batches = matcher_metric(plan.as_ref(), "input_batches");
        assert!(starts <= batches, "starts={starts}, batches={batches}");
    }
    Ok(())
}

#[tokio::test]
async fn ordered_repeat_commits_one_transition_per_selected_row() -> TestResult<()> {
    let context = ConfidenceContextBuilder::new(3, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/support/regression_reproducers/regression_reproducers__ordered_repeat_fallback.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    for (id, expected_rows, expect_specialized) in [
        (
            "EXS-REP-FALLBACK-007",
            [
                "1 1 CAP",
                "1 2 CAP",
                "1 3 PAY",
                "1 4 RETRY",
                "1 5 CAP",
                "1 6 OTHER",
            ],
            true,
        ),
        (
            "EXS-REP-FALLBACK-008",
            [
                "1 1 FIRST_KIND",
                "1 2 FIRST_KIND",
                "2 3 FIRST_KIND",
                "2 4 SECOND_KIND",
                "2 5 SECOND_KIND",
                "2 6 SECOND_KIND",
            ],
            false,
        ),
    ] {
        let query = test_cases.case_query(id)?;
        let (rows, plan) = run_query_with_plan(&context, query, id).await?;
        assert_eq!(rows, expected_rows, "{id}");
        let specialized = matcher_metric(plan.as_ref(), "route.scan.specialized");
        let generic = matcher_metric(plan.as_ref(), "route.scan.generic");
        // Decimal128 managed reads in case 008 keep the scan on Generic.
        assert!(
            if expect_specialized {
                specialized > 0 && generic == 0
            } else {
                specialized == 0 && generic > 0
            },
            "{id}: specialized={specialized}, generic={generic}"
        );
    }
    Ok(())
}

fn signed_sum_context(
    batch_size: usize,
    accumulator: bool,
) -> TestResult<SessionContext> {
    let mut match_recognize = MatchRecognizeConfig::default();
    match_recognize
        .diagnostics
        .disable_register_aggregate_backend = accumulator;
    let mut config = SessionConfig::new()
        .with_batch_size(batch_size)
        .with_target_partitions(1)
        .with_coalesce_batches(false);
    config.options_mut().extensions.insert(match_recognize);
    let context = new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(config),
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ord", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]));
    let values = vec![2_i64, -1, 2, 1, -1, 2, 1];
    let rows = values.len();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0_i64..rows as i64)) as ArrayRef,
            Arc::new(Int64Array::from(values)),
        ],
    )?;
    let batches = (0..rows)
        .step_by(batch_size)
        .map(|start| batch.slice(start, batch_size.min(rows - start)))
        .collect();
    let table = MemTable::try_new(schema, vec![batches])?
        .with_sort_order(vec![vec![col("ord").sort(true, false)]]);
    context.register_table("unpartitioned_halo_events", Arc::new(table))?;
    Ok(context)
}

fn bounded_cross_symbol_next_query(predicate: &str) -> String {
    format!(
        "
SELECT match_no, start_ord, end_ord
FROM strategy_no_partition_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(B.ord) AS end_ord
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A B)
    DEFINE
        A AS tag = 'A',
        B AS tag = 'A' AND {predicate}
)
ORDER BY match_no"
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn wide_symbol_domains_preserve_distinct_aggregate_histories() -> TestResult<()> {
    for (batch_size, slice) in [(8192, 1000), (1, 1), (8192, 0)] {
        let mut config = MatchRecognizeConfig::default();
        config.limits.yield_slice_micros = slice;
        let ctx = ConfidenceContextBuilder::new(batch_size, 1, config)
            .build()
            .await?;
        for (padding, last) in [(0, "C"), (62, "C"), (62, "Z")] {
            let mut pattern = format!("((A | B) X H {last})");
            let mut definitions = format!(
                "A AS ord = 0, B AS SIN(value) > 0, X AS ord = 1, H AS ord = 2,
                 {last} AS ord = 3 AND COUNT(A.value) = 0"
            );
            // D padding puts X/H above bit 63; Y padding leaves them below it
            // and puts only the final predicate Z above the bitmap's range.
            let prefix = if last == "Z" { "Y" } else { "D" };
            for index in 0..padding {
                pattern.push_str(&format!(" | {prefix}{index:02}"));
                definitions.push_str(&format!(", {prefix}{index:02} AS ord < 0"));
            }
            let query = format!(
                "WITH events(ord, value) AS (VALUES (0, 1), (1, 2), (2, 3), (3, 4))
                 SELECT ord, cls FROM events
                 MATCH_RECOGNIZE (
                     ORDER BY ord
                     MEASURES CLASSIFIER() AS cls
                     ALL ROWS PER MATCH
                     PATTERN ({pattern})
                     DEFINE {definitions}
                 )"
            );
            let label =
                format!("padding={padding} last={last} batch={batch_size} slice={slice}");
            let rows = run_query_lines_sorted(&ctx, &query, &label).await?;
            assert_eq!(rows, ["0 B", "1 X", "2 H", &format!("3 {last}")], "{label}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn bounded_permutations_use_specialized_lane_route() -> TestResult<()> {
    let case = strategy_cases()
        .iter()
        .find(|case| case.name == "bounded_ambiguous_permutations")
        .expect("bounded permutation strategy case should exist");
    let ctx = setup_context(1, 1, StrategyConfig::Default).await?;
    let metrics =
        run_query_lines(&ctx, &format!("EXPLAIN ANALYZE {}", case.query), case.name)
            .await?
            .join("\n");
    assert!(
        metrics.contains("route.scan.specialized=")
            && !metrics.contains("route.scan.specialized=0")
            && metrics.contains("route.scan.generic=0"),
        "bounded permutations should use the lane scanner\n{metrics}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn disjoint_possessive_repeat_uses_specialized_lane_route() -> TestResult<()> {
    let case = strategy_cases()
        .iter()
        .find(|case| case.name == "disjoint_possessive_repeat")
        .expect("disjoint possessive strategy case should exist");
    let ctx = setup_context(2, 1, StrategyConfig::Default).await?;
    let metrics = run_query_lines(
        &ctx,
        &format!("EXPLAIN ANALYZE {}", case.query),
        "disjoint possessive lane metrics",
    )
    .await?
    .join("\n");

    assert!(
        metrics.contains("pattern=[A B++ C]"),
        "disjoint B/C predicates should promote the user B+ repeat\n{metrics}"
    );
    assert!(
        metrics.contains("route.scan.specialized=")
            && !metrics.contains("route.scan.specialized=0"),
        "the promoted repeat did not exercise the specialized lane route\n{metrics}"
    );
    assert!(
        metrics.contains("route.scan.generic=0"),
        "the promoted repeat unexpectedly used the generic scan\n{metrics}"
    );

    let overlap = strategy_cases()
        .iter()
        .find(|case| case.name == "overlapping_repeat_backtracks")
        .expect("overlapping repeat strategy case should exist");
    let overlap_explain = explain_text(&ctx, overlap.query, overlap.name).await?;
    assert!(
        overlap_explain.contains("pattern=[A B+ C]")
            && !overlap_explain.contains("pattern=[A B++ C]"),
        "overlapping B/C predicates must keep the repeat greedy\n{overlap_explain}"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn unpartitioned_halo_gates_bounded_managed_alternation() -> TestResult<()> {
    let query = unpartitioned_halo_query("A{2}|A{3}", "SUM(A.value) >= 0");
    for rows in [5, 18] {
        let expected = expected_fixed_len_halo_rows(rows, 2);
        assert_unpartitioned_halo_gate(
            &query,
            rows,
            8,
            Precision::Exact(rows),
            (expected.len() > 8).then_some(8),
            &expected,
            &format!("bounded managed alternation: rows={rows}"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn bounded_managed_sum_resumes_across_input_batches() -> TestResult<()> {
    let long_next = [
        (1, 0, 1),
        (2, 1, 4),
        (3, 2, 3),
        (4, 3, 6),
        (5, 4, 5),
        (6, 5, 6),
    ];
    let past_last = [(1, 0, 1), (2, 2, 3), (3, 4, 5)];
    let short_next = (0_i64..6)
        .map(|start| (start + 1, start, start + 1))
        .collect::<Vec<_>>();
    for batch_size in [1, 2, 8] {
        for accumulator in [false, true] {
            let context = signed_sum_context(batch_size, accumulator)?;
            for (pattern, skip, expected) in [
                ("A{4}|A{2}", "TO NEXT ROW", long_next.as_slice()),
                ("A{4}|A{2}", "PAST LAST ROW", past_last.as_slice()),
                ("A{2}|A{4}", "TO NEXT ROW", short_next.as_slice()),
                ("A{2}|A{4}", "PAST LAST ROW", past_last.as_slice()),
            ] {
                let label = format!(
                    "pattern={pattern}, skip={skip}, batch={batch_size}, accumulator={accumulator}"
                );
                let query = unpartitioned_halo_query(pattern, "SUM(A.value) <= 3")
                    .replace(
                        "AFTER MATCH SKIP TO NEXT ROW",
                        &format!("AFTER MATCH SKIP {skip}"),
                    );
                let explain = explain_text(&context, &query, &label).await?;
                assert_no_halo(&explain, &label);
                assert!(
                    !explain.contains("SortExec:"),
                    "input batch boundaries were hidden by sorting: {label}\n{explain}"
                );
                assert!(explain.contains("A: Incremental"), "{label}\n{explain}");
                if !accumulator {
                    assert!(
                        explain.contains("A: Incremental{vm:direct-expr}"),
                        "{label}\n{explain}"
                    );
                }
                let backend = if accumulator {
                    "@A:Accumulator"
                } else {
                    "@A:Registers"
                };
                assert!(
                    explain.contains(backend),
                    "missing SUM backend {backend}: {label}\n{explain}"
                );
                // Each DEFINE sees its candidate's signed running sum. The
                // preferred four-row branch accepts or rejects after earlier
                // heads, and neither replay nor branch fallback may double it.
                let (rows, plan) = collect_halo_rows_with_plan(&context, &query).await?;
                assert_eq!(rows, expected, "{label}");
                if batch_size == 1
                    && !accumulator
                    && pattern == "A{4}|A{2}"
                    && skip == "TO NEXT ROW"
                {
                    let metrics = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                        .indent(true)
                        .to_string();
                    assert!(
                        metrics.contains("route.scan.specialized=")
                            && !metrics.contains("route.scan.specialized=0")
                            && metrics.contains("route.scan.generic=0")
                            && metrics.contains("route.evaluator.direct_expr=")
                            && !metrics.contains("route.evaluator.direct_expr=0"),
                        "the signed SUM case must execute Lane and Typed VM\n{metrics}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn bounded_no_partition_cross_symbol_next_keeps_halo() -> TestResult<()> {
    let query = bounded_cross_symbol_next_query("NEXT(A.qty, 1, -1) = NULLIF(qty, 3)");
    let expected =
        sorted_rows(&["1 1 2", "2 5 6", "3 8 9", "4 9 10", "5 10 11", "6 14 15"]);

    let local_ctx =
        setup_context(2, 4, StrategyConfig::ParallelThresholdConfigured).await?;
    let local_rows =
        run_query_lines_sorted(&local_ctx, &query, "localized cross-symbol NEXT").await?;
    assert_eq!(local_rows, expected);
    let local_explain =
        explain_text(&local_ctx, &query, "localized cross-symbol NEXT").await?;
    assert_halo_plan_topology(&local_explain, 1);
    assert_eq!(
        local_explain.matches("BoundedWindowAggExec:").count(),
        1,
        "localized NEXT should use one DataFusion window\n{local_explain}"
    );
    assert!(
        local_explain.contains("lead(strategy_no_partition_events.qty"),
        "localized NEXT did not use DataFusion LEAD\n{local_explain}"
    );
    assert!(
        !local_explain.contains("deferred_evaluator=[stateful]"),
        "localized NEXT unexpectedly retained Deferred evaluation\n{local_explain}"
    );

    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_managed_aggregates = true;
    config.scheduler.parallel_no_partition_min_rows_per_task = 4;
    let control_ctx = setup_with_config(2, 4, config).await?;
    let control_rows = run_query_lines_sorted(
        &control_ctx,
        &query,
        "Deferred cross-symbol NEXT control",
    )
    .await?;
    assert_eq!(control_rows, local_rows);
    let control_explain =
        explain_text(&control_ctx, &query, "Deferred cross-symbol NEXT control").await?;
    assert!(
        control_explain.contains("deferred_evaluator=[stateful]"),
        "disabled managed extraction should retain Deferred NEXT\n{control_explain}"
    );
    assert_no_halo(&control_explain, "Deferred cross-symbol NEXT control");

    let count_query = format!("SELECT COUNT(*) AS matches FROM ({query})");
    for (ctx, label) in [
        (&local_ctx, "column-pruned localized NEXT count"),
        (&control_ctx, "column-pruned Deferred NEXT count"),
    ] {
        let rows = run_query_lines_sorted(ctx, &count_query, label).await?;
        assert_eq!(rows, ["6"], "{label}");
    }

    let match_dependent = bounded_cross_symbol_next_query(
        "NEXT(A.qty + MATCH_SEQUENCE_NUMBER(), 1, -1) >= 0",
    );
    let match_dependent_explain = explain_text(
        &local_ctx,
        &match_dependent,
        "match-aware cross-symbol NEXT",
    )
    .await?;
    assert!(
        match_dependent_explain.contains("deferred_evaluator=[stateful]"),
        "match-aware NEXT unexpectedly left Deferred evaluation\n{match_dependent_explain}"
    );
    assert_no_halo(&match_dependent_explain, "match-aware cross-symbol NEXT");

    Ok(())
}

fn strategy_cases() -> &'static [StrategyCase] {
    &[
        StrategyCase {
            name: "disjoint_possessive_repeat",
            query: "
SELECT match_no, start_ord, end_ord, b_rows, a_qty, c_qty
FROM strategy_possessive_lane_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        COUNT(B.*) AS b_rows,
        FIRST(A.qty) AS a_qty,
        FIRST(C.qty) AS c_qty
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A B+ C)
    DEFINE
        A AS band >= 7,
        B AS band BETWEEN 4 AND 6,
        C AS band <= 2
             AND COALESCE(qty >= FIRST(A.qty), FALSE)
)
ORDER BY match_no",
            expected_rows: &["1 1 4 2 5 5", "2 9 11 1 4 4", "3 15 18 2 3 4"],
        },
        StrategyCase {
            name: "overlapping_repeat_backtracks",
            query: "
SELECT match_no, start_ord, end_ord, b_rows, a_qty, c_qty
FROM strategy_possessive_lane_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        COUNT(B.*) AS b_rows,
        FIRST(A.qty) AS a_qty,
        FIRST(C.qty) AS c_qty
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A B+ C)
    DEFINE
        A AS band >= 7,
        B AS band BETWEEN 4 AND 6,
        C AS band <= 5
             AND COALESCE(qty >= FIRST(A.qty), FALSE)
)
ORDER BY match_no",
            expected_rows: &[
                "1 1 4 2 5 5",
                "2 9 11 1 4 4",
                "3 15 18 2 3 4",
                "4 19 21 1 6 6",
            ],
        },
        StrategyCase {
            name: "bounded_ambiguous_permutations",
            query: "
WITH events AS (
    SELECT ord, CAST(qty AS BIGINT) AS qty FROM strategy_no_partition_events
)
SELECT match_no, first_a, first_b, first_c, a_qty, b_qty, c_qty
FROM events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS first_a,
        FIRST(B.ord) AS first_b,
        FIRST(C.ord) AS first_c,
        SUM(A.qty) AS a_qty,
        SUM(B.qty) AS b_qty,
        SUM(C.qty) AS c_qty
    ONE ROW PER MATCH
    PATTERN ((PERMUTE(A, B, C)){2} D)
    DEFINE
        A AS qty > 0,
        B AS qty > 0,
        C AS qty > 0,
        D AS COUNT(A.*) = 2 AND COUNT(B.*) = 2 AND COUNT(C.*) = 2
             AND SUM(A.qty) > SUM(B.qty)
)
ORDER BY match_no",
            expected_rows: &["1 1 2 3 7 6 8", "2 8 9 10 21 20 22"],
        },
    ]
}

#[tokio::test(flavor = "multi_thread")]
async fn candidate_strategy_outputs_match_all_base_layout_controls() -> TestResult<()> {
    for variant in execution_variants() {
        let context = setup_context(
            variant.batch_size,
            variant.target_partitions,
            variant.config,
        )
        .await?;
        for case in strategy_cases() {
            let rows = run_query_lines(&context, case.query, case.name).await?;
            assert_eq!(
                rows, case.expected_rows,
                "{} under {}",
                case.name, variant.name
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn keyed_halo_treats_inexact_statistics_only_as_routing_hints() -> TestResult<()> {
    check_keyed_halo_inexact_statistics(
        &keyed_halo_query(false, "value >= FIRST(value)"),
        &keyed_halo_query(true, "value >= FIRST(value)"),
        |composite| {
            keyed_halo_expected_rows(composite, |device, start| {
                device != "10" && start % 8 + 4 <= 8
            })
        },
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn keyed_halo_gate_keeps_ineligible_inputs_on_the_ordinary_route() -> TestResult<()>
{
    check_keyed_halo_ineligible_inputs(
        &keyed_halo_query(false, "value >= FIRST(value)"),
        &keyed_halo_query(true, "value >= FIRST(value)"),
    )
    .await
}
