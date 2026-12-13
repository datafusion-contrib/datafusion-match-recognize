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

use super::support::*;
use datafusion::physical_plan::collect;
use std::time::Instant;

fn activity_events(cycles_per_account: &[usize]) -> Vec<Event> {
    let pattern = [
        ("start", Some(10000), Some(1), Some(0)),
        ("down", Some(9000), Some(2), Some(1)),
        ("down", Some(8000), Some(3), Some(1)),
        ("recover", Some(11000), Some(4), Some(0)),
        ("start", Some(10000), Some(1), Some(0)),
        ("down", Some(9500), Some(11), Some(2)),
        ("recover", Some(10500), Some(1), Some(0)),
        ("other", None, None, None),
    ];
    let mut events = Vec::new();
    for (index, &cycles) in cycles_per_account.iter().enumerate() {
        for ord in 0..cycles * pattern.len() {
            let (phase, price, qty, bucket) = pattern[ord % pattern.len()];
            events.push(Event {
                account: index as i32 + 1,
                ord: ord as i64 + 1,
                phase,
                price,
                qty,
                bucket,
            });
        }
    }
    events
}

fn activity_expected(cycles_per_account: &[usize], price_recovery: bool) -> Vec<String> {
    let mut expected = Vec::new();
    for (index, &cycles) in cycles_per_account.iter().enumerate() {
        let account = index + 1;
        for cycle in 0..cycles {
            let start = cycle * 8 + 1;
            if price_recovery {
                expected.push(format!("{account} {start} {} 2 80.00 5", start + 3));
                expected.push(format!(
                    "{account} {} {} 1 95.00 11",
                    start + 4,
                    start + 6
                ));
            } else {
                expected.push(format!("{account} {start} {} 2 1 5", start + 3));
            }
        }
    }
    expected.sort();
    expected
}

async fn check_activity(cycles: &[usize], layouts: &[(usize, usize)]) -> TestResult<()> {
    let input = batch(&activity_events(cycles))?;
    for &(batch_rows, partitions) in layouts {
        let (runtime, pool) = runtime(32 * 1024 * 1024)?;
        let context = context(runtime, batch_rows, partitions)?;
        register_batches(&context, &input, batch_rows, partitions)?;
        for (query, price_recovery) in [(PRICE_RECOVERY, true), (BOUNDED_ACTIVITY, false)]
        {
            let rows =
                run_query_lines_sorted(&context, query, "activity workload").await?;
            assert_eq!(
                rows,
                activity_expected(cycles, price_recovery),
                "batch_rows={batch_rows}, partitions={partitions}, price_recovery={price_recovery}"
            );
            assert_eq!(pool.reserved(), 0, "completed query retains a reservation");
        }
    }
    Ok(())
}

const PRICE_RECOVERY: &str = "
SELECT account, first_ord, last_ord, dips, trough, volume
FROM events MATCH_RECOGNIZE (
    PARTITION BY account ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord, LAST(C.ord) AS last_ord,
        COUNT(B.*) AS dips, MIN(B.price) AS trough, SUM(B.qty) AS volume
    ONE ROW PER MATCH PATTERN (A B+ C)
    DEFINE A AS phase = 'start',
        B AS phase = 'down' AND price < PREV(price),
        C AS phase = 'recover' AND price >= FIRST(A.price)
)";
const BOUNDED_ACTIVITY: &str = "
SELECT account, first_ord, last_ord, events_seen, categories, volume
FROM events MATCH_RECOGNIZE (
    PARTITION BY account ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord, LAST(C.ord) AS last_ord,
        COUNT(B.*) AS events_seen, COUNT(DISTINCT B.bucket) AS categories,
        SUM(B.qty) AS volume
    ONE ROW PER MATCH PATTERN (A B+ C)
    DEFINE A AS phase = 'start',
        B AS phase = 'down' AND SUM(B.qty) <= 6
            AND COUNT(DISTINCT B.bucket) <= 1,
        C AS phase = 'recover'
)";
#[tokio::test]
async fn representative_workloads_preserve_full_results_across_layouts() -> TestResult<()>
{
    check_activity(&[2, 2, 2], &[(1, 1), (7, 4), (1024, 1)]).await
}

#[tokio::test]
async fn skewed_accounts_preserve_matches_and_partition_tails() -> TestResult<()> {
    let mut cycles = vec![1; 33];
    cycles[0] = 128;
    check_activity(&cycles, &[(17, 1), (31, 4)]).await
}

#[tokio::test(flavor = "current_thread")]
async fn running_measures_share_one_worker_with_a_short_query() -> TestResult<()> {
    const ROWS: usize = 32_768;
    const MATCHES: usize = ROWS / 8;
    let (runtime, pool) = runtime(32 * 1024 * 1024)?;
    let ctx = context(runtime, ROWS, 1)?;
    // Use a short slice so release builds also yield mid-batch rather than
    // finishing all 32,768 rows within the default 1 ms slice.
    ctx.sql("SET match_recognize.limits.yield_slice_micros = 1")
        .await?
        .collect()
        .await?;
    let input = retained_events(ROWS)?;
    let table =
        MemTable::try_new(input.schema(), vec![vec![input]])?.with_sort_order(vec![
            vec![
                col("account").sort(true, false),
                col("ord").sort(true, false),
            ],
        ]);
    ctx.register_table("events", Arc::new(table))?;
    let plan = ctx
        .sql(
            "SELECT count(*), sum(n) FROM events MATCH_RECOGNIZE (
            PARTITION BY account ORDER BY ord MEASURES SUM(A.qty) AS n
            ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS SUM(A.qty) <= 8)",
        )
        .await?
        .create_physical_plan()
        .await?;
    let display = displayable(plan.as_ref()).indent(true).to_string();
    let matcher = find_matcher(&plan).expect("running measure matcher");
    assert!(
        display.contains("StreamingMatchWindowExec") && display.contains("Incremental"),
        "{display}"
    );
    assert!(!contains_blocking_sort(&plan), "{display}");
    let peer_plan = ctx
        .sql("SELECT sum(qty) FROM events WHERE ord <= 12")
        .await?
        .create_physical_plan()
        .await?;
    let peer_ctx = ctx.task_ctx();
    let peer_matcher = Arc::clone(&matcher);
    let peer = tokio::spawn(async move {
        // Submit real queries while the matcher is in the first and second
        // halves of one ready batch. The single worker must service both.
        for (start, end) in [(1, MATCHES / 2), (MATCHES / 2, MATCHES)] {
            while matcher_metric(&peer_matcher, "output.compact_matches") < start {
                tokio::task::yield_now().await;
            }
            let issued = Instant::now();
            let short = collect(Arc::clone(&peer_plan), Arc::clone(&peer_ctx)).await?;
            let response = issued.elapsed();
            let committed = matcher_metric(&peer_matcher, "output.compact_matches");
            let max_poll = std::time::Duration::from_nanos(matcher_metric(
                &peer_matcher,
                "poll_time_max",
            ) as u64);
            assert!(
                committed < end && !max_poll.is_zero(),
                "peer at winner {start} finished after {committed}, response {response:?}, longest matcher poll {max_poll:?}"
            );
            assert_eq!(
                convert_batches(short[0].schema().as_ref(), short, false)?,
                [["12"]]
            );
        }
        TestResult::Ok(())
    });
    let (output, peer) = timeout(QUERY_TIMEOUT, async {
        tokio::join!(collect(plan, ctx.task_ctx()), peer)
    })
    .await?;
    let output = output?;
    peer??;
    assert_eq!(matcher_metric(&matcher, "matches_emitted"), MATCHES);
    assert_eq!(
        convert_batches(output[0].schema().as_ref(), output, false)?,
        [[ROWS.to_string(), (MATCHES * 36).to_string()]]
    );
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn cse_stacked_running_measures_use_streaming_windows() -> TestResult<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};

    let (runtime, pool) = runtime(32 * 1024 * 1024)?;
    let ctx = context(runtime, 64, 1)?;
    let input = retained_events(16)?;
    let table = MemTable::try_new(input.schema(), vec![vec![input]])?;
    ctx.register_table("events", Arc::new(table))?;
    let sql = "SELECT account, ord, mn, run_cnt, run_sum, first_ord, run_min, run_max
        FROM events
        MATCH_RECOGNIZE (
            PARTITION BY account
            ORDER BY ord
            MEASURES
                MATCH_NUMBER() AS mn,
                COUNT(ord) AS run_cnt,
                SUM(ord) AS run_sum,
                FIRST(ord) AS first_ord,
                MIN(ord) AS run_min,
                MAX(ord) AS run_max
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (A B+ C)
            DEFINE
                A AS ord % 4 = 1,
                B AS ord % 4 IN (2, 3),
                C AS ord % 4 = 0
        )
        ORDER BY account, ord";
    let logical = ctx.sql(sql).await?.into_optimized_plan()?;
    let plan = ctx.state().create_physical_plan(&logical).await?;
    let display = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        display.contains("StreamingMatchWindowExec"),
        "{display}\n{}",
        logical.display_indent()
    );
    assert!(
        !display.contains("WindowAggExec"),
        "expected all running measures to stream without WindowAggExec fallback:\n{display}\n{}",
        logical.display_indent()
    );
    let mut streaming_window_measures = 0usize;
    let mut streaming_reads_cse_input = false;
    plan.apply(|node| {
        if node.name() == "StreamingMatchWindowExec" {
            let child = &node.children()[0];
            streaming_window_measures +=
                node.schema().fields().len() - child.schema().fields().len();
            if child
                .schema()
                .fields()
                .iter()
                .any(|f| f.name().starts_with("__common_expr_"))
            {
                streaming_reads_cse_input = true;
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    assert_eq!(
        streaming_window_measures,
        5,
        "expected all five running measures in StreamingMatchWindowExec:\n{display}\n{}",
        logical.display_indent()
    );
    assert!(
        streaming_reads_cse_input,
        "expected CSE __common_expr_ projection beneath StreamingMatchWindowExec:\n{display}\n{}",
        logical.display_indent()
    );
    let output = collect(plan, ctx.task_ctx()).await?;
    let rows = convert_batches(output[0].schema().as_ref(), output, false)?;
    assert_eq!(rows.len(), 16);
    assert_eq!(rows[0], ["1", "1", "1", "1", "1", "1", "1", "1"]);
    assert_eq!(rows[3], ["1", "4", "1", "4", "10", "1", "1", "4"]);
    assert_eq!(rows[4], ["1", "5", "2", "1", "5", "5", "5", "5"]);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

fn matcher_metric(matcher: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
    matcher
        .metrics()
        .and_then(|m| m.sum_by_name(name))
        .map_or(0, |value| value.as_usize())
}

#[tokio::test]
async fn running_windows_release_memory_on_cancellation_and_pool_denial() -> TestResult<()>
{
    use datafusion::execution::memory_pool::MemoryConsumer;
    use std::future::poll_fn;

    const LIMIT: usize = 8 * 1024 * 1024;
    for deny in [false, true] {
        let (runtime, pool) = runtime(LIMIT)?;
        let ctx = context(runtime, 16, 1)?;
        let input = retained_events(4160)?;
        let release = register_gated(&ctx, &input, 64)?;
        let plan = ctx
            .sql(
                "SELECT ord, n FROM events MATCH_RECOGNIZE (
                    PARTITION BY account ORDER BY ord MEASURES SUM(A.qty) AS n
                    ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS SUM(A.qty) <= 8)",
            )
            .await?
            .create_physical_plan()
            .await?;
        let display = displayable(plan.as_ref()).indent(true).to_string();
        assert!(display.contains("StreamingMatchWindowExec"), "{display}");
        assert!(!contains_blocking_sort(&plan), "{display}");
        let mut stream = execute_stream(plan, ctx.task_ctx())?;
        let first = timeout(QUERY_TIMEOUT, poll_fn(|cx| stream.as_mut().poll_next(cx)))
            .await?
            .expect("running window must emit before the gated tail")?;
        assert!(
            first.num_rows() > 0,
            "running window must emit non-empty rows before gating"
        );
        let expected = (1..=first.num_rows())
            .map(|ord| vec![ord.to_string(), ((ord - 1) % 8 + 1).to_string()])
            .collect::<Vec<_>>();
        assert_eq!(
            convert_batches(first.schema().as_ref(), vec![first], false)?,
            expected
        );
        assert!(
            pool.reserved() > 0,
            "live windows must retain their reservation"
        );
        if deny {
            let blocker =
                MemoryConsumer::new("running-window-pool-pressure").register(&pool);
            blocker.try_grow(LIMIT - pool.reserved())?;
            release.notify_one();
            let error = timeout(
                QUERY_TIMEOUT,
                datafusion::physical_plan::common::collect(stream),
            )
            .await?
            .expect_err("pool pressure must reject the gated tail");
            assert!(
                matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)),
                "{error}"
            );
            assert_eq!(pool.reserved(), blocker.size());
            drop(blocker);
        } else {
            drop(stream);
        }
        assert_eq!(
            pool.reserved(),
            0,
            "terminated running windows retain memory"
        );
    }
    Ok(())
}

#[tokio::test]
async fn extrema_presence_tracker_preserves_null_shared_sum_avg_and_reachable_semantics()
-> TestResult<()> {
    let (runtime, pool) = runtime(32 * 1024 * 1024)?;
    let ctx = context(runtime, 512, 1)?;
    // Check all-NULL, first non-NULL, attainable threshold, explicit COUNT, and shared SUM+AVG.
    let cases = [
        (
            "WITH src(t, x) AS (VALUES (0, CAST(NULL AS BIGINT)), (1, NULL), (2, NULL))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES MAX(A.x) AS n ONE ROW PER MATCH
                 PATTERN (^ (A | B)+ C)
                 DEFINE A AS t < 2, B AS t < 2, C AS MAX(A.x) IS NULL
             )",
            vec![vec!["NULL"]],
        ),
        (
            "WITH src(t, x) AS (VALUES (0, CAST(NULL AS BIGINT)), (1, 7), (2, 7), (3, 9))
             SELECT mx, mn, sm, av, cnt FROM src MATCH_RECOGNIZE (
                 ORDER BY t
                 MEASURES MAX(A.x) AS mx, MIN(A.x) AS mn, SUM(A.x) AS sm,
                          AVG(A.x) AS av, COUNT(A.x) AS cnt
                 ONE ROW PER MATCH
                 PATTERN (^ (A | B)+ C)
                 DEFINE A AS t < 3, B AS t < 3,
                        C AS MAX(A.x) = 7 AND MIN(A.x) = 7 AND SUM(A.x) = 14
                             AND AVG(A.x) = 7.0 AND COUNT(A.x) = 2
             )",
            vec![vec!["7", "7", "14", "7", "2"]],
        ),
        (
            "WITH src(t, x) AS (VALUES (0, 1), (1, 2), (2, 1), (3, 0))
             SELECT mx FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES MAX(A.x) AS mx ONE ROW PER MATCH
                 PATTERN (^ (A | B)+ C)
                 DEFINE A AS t < 3, B AS t < 3, C AS MAX(A.x) = 2
             )",
            vec![vec!["2"]],
        ),
    ];
    for (sql, expected) in cases {
        let batches = ctx.sql(sql).await?.collect().await?;
        assert_eq!(
            convert_batches(batches[0].schema().as_ref(), batches, false)?,
            expected,
            "sql={sql}"
        );
    }
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn contiguous_offset_measures_preserve_nulls_missing_offsets_batches_and_sparse_gaps()
-> TestResult<()> {
    for batch_rows in [64, 5] {
        let (runtime, pool) = runtime(32 * 1024 * 1024)?;
        let ctx = context(runtime, batch_rows, 1)?;
        let sql_named = "WITH src AS (
                SELECT value AS t,
                       CASE WHEN value % 3 = 1 THEN CAST(NULL AS BIGINT) ELSE value * 10 END AS u
                FROM range(0, 16)
            )
            SELECT mn, f1, l1 FROM src MATCH_RECOGNIZE (
                ORDER BY t
                MEASURES MATCH_NUMBER() AS mn, FIRST(A.u, 1) AS f1, LAST(A.u, 1) AS l1
                ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
                PATTERN (A+) DEFINE A AS t >= 0
            ) ORDER BY mn";
        let sql_unqualified = sql_named
            .replace("FIRST(A.u, 1)", "FIRST(u, 1)")
            .replace("LAST(A.u, 1)", "LAST(u, 1)");
        let named = ctx.sql(sql_named).await?.collect().await?;
        let unqual = ctx.sql(&sql_unqualified).await?.collect().await?;
        let named_rows = convert_batches(named[0].schema().as_ref(), named, false)?;
        let unqual_rows = convert_batches(unqual[0].schema().as_ref(), unqual, false)?;
        assert_eq!(named_rows, unqual_rows, "batch_rows={batch_rows}");
        assert_eq!(named_rows.len(), 16);
        assert_eq!(named_rows[0], vec!["1", "NULL", "140"]);
        assert_eq!(named_rows[15], vec!["16", "NULL", "NULL"]);

        // Sparse label counterexample: A occurrences straddle B gaps.
        let sparse = ctx
            .sql(
                "WITH src AS (SELECT value AS t, value * 10 AS u FROM range(0, 6))
                 SELECT mn, f1, l1 FROM src MATCH_RECOGNIZE (
                     ORDER BY t
                     MEASURES MATCH_NUMBER() AS mn, FIRST(A.u, 1) AS f1, LAST(A.u, 1) AS l1
                     ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
                     PATTERN ((A | B)+)
                     DEFINE A AS t % 2 = 0, B AS t % 2 = 1
                 ) ORDER BY mn",
            )
            .await?
            .collect()
            .await?;
        let sparse_rows = convert_batches(sparse[0].schema().as_ref(), sparse, false)?;
        assert_eq!(
            sparse_rows,
            vec![
                vec!["1", "20", "20"],
                vec!["2", "40", "20"],
                vec!["3", "40", "20"],
                vec!["4", "NULL", "NULL"],
                vec!["5", "NULL", "NULL"],
                vec!["6", "NULL", "NULL"],
            ],
            "batch_rows={batch_rows}"
        );
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn anchor_windows_match_unoptimized_results_on_sparse_dense_and_multibatch_failures()
-> TestResult<()> {
    for (batch_rows, sql, expected) in [
        (
            512,
            "WITH src AS (SELECT value AS t, value % 16 AS tag FROM range(0, 512))
             SELECT COUNT(*) FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A B C+ D E)
                 DEFINE A AS t >= 0, B AS tag = 0, C AS t >= 0,
                        D AS t = 510, E AS t = 508 AND COUNT(C.*) >= 1
             )",
            vec![vec!["0"]],
        ),
        (
            512,
            "WITH src AS (SELECT value AS t, value % 16 AS tag FROM range(0, 512))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A B C+ D E)
                 DEFINE A AS t >= 0, B AS tag = 0, C AS t <> 257,
                        D AS t = 510, E AS t = 511 AND COUNT(C.*) >= 1
             )",
            vec![vec!["241"]],
        ),
        (
            64,
            "WITH src AS (SELECT value AS t, value % 16 AS tag FROM range(0, 512))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A B (C+ D E | F))
                 DEFINE A AS t >= 0, B AS tag = 0, C AS t >= 0,
                        D AS t = 510, E AS t = 508 AND COUNT(C.*) >= 1, F AS t = 17
             )",
            vec![vec!["3"]],
        ),
    ] {
        for disable_opt in [false, true] {
            let (runtime, pool) = runtime(32 * 1024 * 1024)?;
            let ctx = context(runtime, batch_rows, 1)?;
            if disable_opt {
                ctx.sql(
                    "SET match_recognize.diagnostics.disable_pattern_optimizer = true",
                )
                .await?
                .collect()
                .await?;
            }
            let out = ctx.sql(sql).await?.collect().await?;
            assert_eq!(
                convert_batches(out[0].schema().as_ref(), out, false)?,
                expected,
                "disable_opt={disable_opt}, sql={sql}"
            );
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn multi_batch_suffix_reuse_handles_open_head_closure_and_alternating_d13()
-> TestResult<()> {
    // 1. Single-symbol A+ crossing one open batch boundary (8,193 rows at batch 8,192).
    let a_plus = "WITH src AS (SELECT value AS t FROM range(0, 8193))
        SELECT COUNT(*) AS matches, MIN(n) AS lo, MAX(n) AS hi, SUM(n) AS total
        FROM src MATCH_RECOGNIZE (
            ORDER BY t MEASURES COUNT(*) AS n
            ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
            PATTERN (A+) DEFINE A AS t >= 0
        )";
    for batch_rows in [8193, 8192] {
        let (runtime, pool) = runtime(64 * 1024 * 1024)?;
        let ctx = context(runtime, batch_rows, 1)?;
        let plan = ctx.sql(a_plus).await?.create_physical_plan().await?;
        let matcher = find_matcher(&plan).expect("matcher plan");
        let out = collect(plan, ctx.task_ctx()).await?;
        assert_eq!(
            convert_batches(out[0].schema().as_ref(), out, false)?,
            vec![vec!["8193", "1", "8193", "33566721"]],
            "batch_rows={batch_rows}"
        );
        let specialized = matcher_metric(&matcher, "route.scan.specialized");
        let generic = matcher_metric(&matcher, "route.scan.generic");
        let batches = matcher_metric(&matcher, "input_batches");
        assert_eq!(
            (specialized, generic),
            (8193, 0),
            "batch_rows={batch_rows}: expected specialized suffix reuse without generic fallback"
        );
        if batch_rows == 8192 {
            assert_eq!(batches, 2);
        }
        assert_eq!(pool.reserved(), 0);
    }

    // 2. D13 alternating (A|B|C|D)+ across 8 open batches (batch 128) must not
    // degrade to quadratic General scans after an open-head capacity miss.
    let d13 = "WITH src AS (SELECT value AS t FROM range(0, 1024))
        SELECT mn, f, ca, cb, n FROM src MATCH_RECOGNIZE (
            ORDER BY t
            MEASURES MATCH_NUMBER() AS mn, FIRST(t) AS f,
                     COUNT(A.t) AS ca, COUNT(B.t) AS cb, COUNT(*) AS n
            ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
            PATTERN ((A | B | C | D)+)
            DEFINE A AS t % 40 < 10, B AS t % 40 >= 10 AND t % 40 < 20,
                   C AS t % 40 >= 20 AND t % 40 < 30, D AS t % 40 >= 30
        ) ORDER BY mn";
    let mut results = Vec::new();
    for batch_rows in [1024, 128] {
        let (runtime, pool) = runtime(64 * 1024 * 1024)?;
        let ctx = context(runtime, batch_rows, 1)?;
        let plan = ctx.sql(d13).await?.create_physical_plan().await?;
        let matcher = find_matcher(&plan).expect("matcher plan");
        let out = collect(plan, ctx.task_ctx()).await?;
        results.push(convert_batches(out[0].schema().as_ref(), out, false)?);
        let generic = matcher_metric(&matcher, "route.scan.generic");
        let specialized = matcher_metric(&matcher, "route.scan.specialized");
        let batches = matcher_metric(&matcher, "input_batches");
        assert!(
            generic <= 1 && specialized >= 1023,
            "batch_rows={batch_rows}: expected bounded generic ({generic}) and specialized suffix reuse ({specialized})"
        );
        if batch_rows == 128 {
            assert_eq!(batches, 8);
        }
        assert_eq!(pool.reserved(), 0);
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(results[0].len(), 1024);
    Ok(())
}

#[tokio::test]
async fn deferred_sibling_and_alternating_queries_preserve_semantics_and_float_grouping()
-> TestResult<()> {
    let cases = [
        // D1: sibling proposals along A+ with B reading filtered SUM(A.t + MATCH_NUMBER())
        (
            "WITH src AS (SELECT value AS t FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (A+ B)
                 DEFINE A AS t >= 0, B AS SUM(A.t + MATCH_NUMBER()) >= 0
             )",
            vec![vec!["128"]],
            127usize,
        ),
        // D5 anchored: rejected sibling proposals along ^ A+ B
        (
            "WITH src AS (SELECT value AS t FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ A+ B)
                 DEFINE A AS t >= 0, B AS SUM(A.t + MATCH_NUMBER()) < 0
             )",
            vec![],
            127usize,
        ),
        // D2: alternating deferred symbols ^ (A B)+
        (
            "WITH src AS (SELECT value AS t FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ (A B)+)
                 DEFINE A AS SUM(A.t + MATCH_NUMBER()) >= 0,
                        B AS SUM(B.t + MATCH_NUMBER()) >= 0
             )",
            vec![vec!["128"]],
            128usize,
        ),
        // Float SUM is grouping-sensitive: unsplit update_batch([2^54, 1.0, -2^54])
        // produces 1.0, whereas splitting at t=1 into [2^54]; [1.0, -2^54] gives 0.0
        // because 1.0 - 2^54 rounds to -2^54.
        (
            "WITH src AS (
                 SELECT 0 AS t, CAST(18014398509481984.0 AS DOUBLE) AS x
                 UNION ALL SELECT 1, CAST(1.0 AS DOUBLE)
                 UNION ALL SELECT 2, CAST(-18014398509481984.0 AS DOUBLE)
                 UNION ALL SELECT 3, CAST(0.0 AS DOUBLE)
             )
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ A+ B)
                 DEFINE A AS t >= 0,
                        B AS (t = 1 OR t = 3) AND SUM(A.x + CAST(MATCH_NUMBER() - 1 AS DOUBLE)) = 1.0
             )",
            vec![vec!["4"]],
            2usize,
        ),
    ];
    for (sql, expected, expected_requests) in cases {
        let (runtime, pool) = runtime(64 * 1024 * 1024)?;
        let ctx = context(runtime, 1024, 1)?;
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let matcher = find_matcher(&plan).expect("matcher plan");
        let out = collect(plan, ctx.task_ctx()).await?;
        let rows = if out.is_empty() {
            vec![]
        } else {
            convert_batches(out[0].schema().as_ref(), out, false)?
        };
        assert_eq!(rows, expected, "sql={sql}");
        assert_eq!(
            matcher_metric(&matcher, "deferred_requests"),
            expected_requests,
            "sql={sql}"
        );
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn distinct_accumulator_exits_preserve_greedy_reluctant_and_diverging_semantics()
-> TestResult<()> {
    let cases = [
        // G2: exact pre-A boundary COUNT(DISTINCT A.t) = 127 (post-A would see 128)
        (
            "WITH src AS (SELECT value AS t FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ A+ B)
                 DEFINE A AS t >= 0, B AS COUNT(DISTINCT A.t) = 127
             )",
            vec![vec!["128"]],
        ),
        // G2: unattainable COUNT(DISTINCT A.t) < 0
        (
            "WITH src AS (SELECT value AS t FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ A+ B)
                 DEFINE A AS t >= 0, B AS COUNT(DISTINCT A.t) < 0
             )",
            vec![],
        ),
        // Reluctant ^ A+? B reads pre-A snapshot without cloning accumulators.
        (
            "WITH src AS (SELECT value AS t FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ A+? B)
                 DEFINE A AS t >= 0, B AS COUNT(DISTINCT A.t) >= 127
             )",
            vec![vec!["128"]],
        ),
        // G3: disjoint ^ (A|C)+ B
        (
            "WITH src AS (SELECT value AS t, CAST(1 AS BIGINT) AS x FROM range(0, 128))
             SELECT n FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ (A | C)+ B)
                 DEFINE A AS t % 8 <> 0, C AS t % 8 = 0, B AS COUNT(DISTINCT A.x) < 0
             )",
            vec![],
        ),
        // Diverging siblings: only taking C on rows 1..=2 yields COUNT(DISTINCT A.t) = 1.
        (
            "WITH src AS (SELECT value AS t FROM range(0, 4))
             SELECT n, ca FROM src MATCH_RECOGNIZE (
                 ORDER BY t MEASURES COUNT(*) AS n, COUNT(A.t) AS ca
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (^ (A | C)+ B)
                 DEFINE A AS t < 3, C AS t > 0 AND t < 3,
                        B AS t = 3 AND COUNT(DISTINCT A.t) = 1
             )",
            vec![vec!["4", "1"]],
        ),
    ];
    for (sql, expected) in cases {
        let (runtime, pool) = runtime(64 * 1024 * 1024)?;
        let ctx = context(runtime, 1024, 1)?;
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let out = collect(plan, ctx.task_ctx()).await?;
        let rows = if out.is_empty() {
            vec![]
        } else {
            convert_batches(out[0].schema().as_ref(), out, false)?
        };
        assert_eq!(rows, expected, "sql={sql}");
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}
