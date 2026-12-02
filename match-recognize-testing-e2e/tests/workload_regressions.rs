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

#[path = "support/workload.rs"]
mod support;

#[path = "workload_regressions/stateful.rs"]
mod stateful;
use datafusion::execution::memory_pool::MemoryConsumer;
use support::*;

#[tokio::test]
async fn shared_pool_denial_releases_query_state_and_allows_recovery() -> TestResult<()> {
    const LIMIT: usize = 8 * 1024 * 1024;
    let (runtime, pool) = runtime(LIMIT)?;
    let context = context(runtime, 4096, 1)?;
    let input = retained_events(4160)?;
    let release = register_gated(&context, &input, 64)?;
    let mut query = RunningQuery::new(&context).await?;
    query.pause_after_input(64).await?;
    assert!(pool.reserved() > 0, "first batch must retain matcher state");
    // TestHarness arrays are test-owned; these assertions cover engine reservations.
    let blocker = MemoryConsumer::new("workload-test-unrelated-query").register(&pool);
    blocker.try_grow(LIMIT - pool.reserved())?;
    assert_eq!(pool.reserved(), LIMIT);
    release.notify_one();
    let error = timeout(QUERY_TIMEOUT, query.finish())
        .await?
        .expect_err("shared pool must deny the larger tail batch");
    assert!(
        matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)),
        "{error}"
    );
    assert_eq!(
        pool.reserved(),
        blocker.size(),
        "failed query retains a reservation"
    );
    drop(blocker);
    assert_eq!(pool.reserved(), 0);
    recover(&context, &input, &pool).await
}

#[tokio::test]
async fn overlapping_queries_release_cancelled_state_without_affecting_peer()
-> TestResult<()> {
    let (runtime, pool) = runtime(8 * 1024 * 1024)?;
    let first_context = context(Arc::clone(&runtime), 1024, 1)?;
    let second_context = context(runtime, 1024, 1)?;
    let input = retained_events(512)?;
    let peer_input = retained_events(768)?;
    let _first_release = register_gated(&first_context, &input, 64)?;
    let second_release = register_gated(&second_context, &peer_input, 64)?;
    let mut first = RunningQuery::new(&first_context).await?;
    first.pause_after_input(64).await?;
    let first_reserved = pool.reserved();
    assert!(first_reserved > 0);
    let mut second = RunningQuery::new(&second_context).await?;
    second.pause_after_input(64).await?;
    let overlapping_reserved = pool.reserved();
    assert!(
        overlapping_reserved > first_reserved,
        "both queries must retain live reservations"
    );
    drop(first);
    assert!(pool.reserved() > 0, "peer state must remain live");
    assert!(
        pool.reserved() < overlapping_reserved,
        "cancellation must release its reservation"
    );
    second_release.notify_one();
    assert_eq!(
        timeout(QUERY_TIMEOUT, second.finish()).await??,
        retained_expected(peer_input.num_rows())
    );
    assert_eq!(pool.reserved(), 0, "completed peer retains a reservation");
    recover(&first_context, &input, &pool).await
}

#[tokio::test]
async fn static_matcher_records_compute_and_poll_time() -> TestResult<()> {
    let (runtime, _) = runtime(8 * 1024 * 1024)?;
    let ctx = context(runtime, 8, 1)?;
    let sql = "WITH t(i) AS (VALUES (1), (2), (3), (4), (5), (6)) SELECT COUNT(*) FROM t
        MATCH_RECOGNIZE (ORDER BY i MEASURES MATCH_NUMBER() AS n ALL ROWS PER MATCH
        PATTERN (A B) DEFINE A AS i % 2 = 1, B AS i % 2 = 0)";
    check_match_timing(&ctx, sql, "6", 3, "route.evaluator.static").await
}

#[tokio::test]
async fn match_aware_lane_and_general_record_compute_and_poll_time() -> TestResult<()> {
    let (runtime, _) = runtime(8 * 1024 * 1024)?;
    // The four unanchored matches are [1, 2, 3], [4], [5], [6]. Start-anchored
    // `^ A+` admits specialized Lane ([1, 2, 3]); end-anchored `A+ $` uses
    // general matching ([6]).
    for (pattern, expected, matches, route) in [
        ("A+", "12", 4, "route.scan.specialized"),
        ("^ A+", "3", 1, "route.scan.specialized"),
        ("A+ $", "1", 1, "route.scan.generic"),
    ] {
        let ctx = context(Arc::clone(&runtime), 8, 1)?;
        let sql = format!(
            "WITH t(i) AS (VALUES (1), (2), (3), (4), (5), (6)) SELECT SUM(n) FROM t
             MATCH_RECOGNIZE (ORDER BY i MEASURES MATCH_NUMBER() AS n ALL ROWS PER MATCH
             PATTERN ({pattern}) DEFINE A AS SUM(A.i) <= 7)"
        );
        check_match_timing(&ctx, &sql, expected, matches, route).await?;
    }
    Ok(())
}

async fn check_match_timing(
    ctx: &SessionContext,
    sql: &str,
    expected: &str,
    matches: usize,
    route: &str,
) -> TestResult<()> {
    let (rows, plan) = confidence::run_query_with_plan(ctx, sql, "match timing").await?;
    assert_eq!(rows, [expected], "{route}");
    let matcher = find_matcher(&plan).expect("executed matcher");
    let metrics = matcher.metrics().unwrap();
    assert_eq!(
        metrics.sum_by_name("matches_emitted").unwrap().as_usize(),
        matches
    );
    assert!(
        metrics.sum_by_name(route).unwrap().as_usize() > 0,
        "{route}"
    );
    // Aggregating an untouched DataFusion Time can add a nanosecond. Check
    // each timer on the partition where the matcher recorded it.
    for name in ["elapsed_compute", "poll_time_max"] {
        assert!(
            metrics.iter().any(|metric| {
                metric.value().name() == name && metric.value().as_usize() > 0
            }),
            "{route} did not record {name}"
        );
    }
    Ok(())
}
