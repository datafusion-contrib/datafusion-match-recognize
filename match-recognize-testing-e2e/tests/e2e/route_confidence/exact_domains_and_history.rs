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

//! Volatile DEFINE/accumulators, exact history, uint64 boundaries, and singleton statistics.

use super::*;

#[tokio::test]
async fn volatile_define_evaluates_each_candidate_with_the_same_match_start()
-> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let candidate_calls = Arc::clone(&calls);
    ctx.register_udf(create_udf(
        "accept_second_candidate",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |_| {
            let call = candidate_calls.fetch_add(1, Ordering::Relaxed);
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(call == 1))))
        }),
    ));

    // Both branches consume row 2. They reach different C destinations at
    // row 3 from the same match start, and either can finish at row 4.
    let query = "
WITH events(ord, x, flag) AS (
    VALUES (1, 1, 0), (2, 1, 1), (3, 1, 2), (4, 1, 3)
)
SELECT COUNT(*) FROM events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES 1 AS unused
    PATTERN (A (B C D | X C E))
    DEFINE A AS ord = 1,
        B AS ord = 2 AND flag <> 8,
        X AS ord = 2 AND flag <> 9,
        C AS CASE WHEN CORR(x, ord) IS NULL
            THEN accept_second_candidate(CAST(ord AS BIGINT)) ELSE FALSE END,
        D AS ord = 4 AND flag <> 2,
        E AS ord = 4 AND flag <> 9
)";
    let case = "volatile candidate-local DEFINE";
    let (rows, plan) = run_query_with_plan(&ctx, query, case).await?;
    let explain = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert_plan_fragments(
        case,
        match_recognize_line(&explain),
        &[
            "C: Incremental{vm:fallback:",
            "accept_second_candidate(",
            ":Accumulator",
        ],
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(rows, ["1"]);
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE into AND/OR eagerly evaluating volatile branches (fixed in DataFusion 56).
/*
#[tokio::test]
async fn volatile_deferred_accumulators_preserve_candidate_state() -> TestResult<()> {
    use datafusion::common::{Result, cast::as_int64_array};
    use datafusion::logical_expr::{Accumulator, create_udaf};
    use std::sync::atomic::AtomicI64;

    #[derive(Debug)]
    struct TicketAccumulator {
        tickets: Arc<AtomicI64>,
        ticket_row: i64,
        result_row: i64,
        max_row: i64,
        max_ticket: i64,
    }

    impl Accumulator for TicketAccumulator {
        fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
            for row in as_int64_array(values[0].as_ref())?.iter().flatten() {
                self.max_row = self.max_row.max(row);
                if row == self.ticket_row {
                    let ticket = self.tickets.fetch_add(1, Ordering::Relaxed);
                    self.max_ticket = self.max_ticket.max(ticket);
                }
            }
            Ok(())
        }

        fn evaluate(&mut self) -> Result<ScalarValue> {
            let value = if self.max_row == self.result_row {
                self.max_ticket
            } else {
                0
            };
            Ok(ScalarValue::Int64(Some(value)))
        }

        fn size(&self) -> usize {
            size_of::<Self>()
        }

        fn state(&mut self) -> Result<Vec<ScalarValue>> {
            Ok(vec![
                ScalarValue::Int64(Some(self.max_row)),
                ScalarValue::Int64(Some(self.max_ticket)),
            ])
        }

        fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
            for row in as_int64_array(states[0].as_ref())?.iter().flatten() {
                self.max_row = self.max_row.max(row);
            }
            for ticket in as_int64_array(states[1].as_ref())?.iter().flatten() {
                self.max_ticket = self.max_ticket.max(ticket);
            }
            Ok(())
        }
    }

    for (case, ticket_row, result_row, pattern, definitions, aggregate_plan) in [
        // Separate destinations share a match start and symbol, the verdict cache key.
        (
            "match-start verdict",
            3,
            3,
            "A (B C D | X C E)",
            "C AS MAX(x) = 1, D AS ord = 4 AND flag <> 2, E AS ord = 4 AND flag <> 9",
            "C: Deferred",
        ),
        // Both paths report zero through C, where their destinations first coincide.
        // The volatile scalar independently disables the verdict cache at D.
        (
            "value equivalence",
            2,
            4,
            "A (B|X) C D",
            "C AS ord = 3, D AS ord = 4 AND CASE WHEN MAX(x) = 1 THEN permit_transition(ord) ELSE FALSE END",
            "D: Deferred",
        ),
        // Both scoped histories contain only row 3 and carry different tickets.
        (
            "qualified history equivalence",
            3,
            3,
            "A (B|X) C D",
            "C AS ord = 3, D AS ord = 4 AND MAX(C.x) = 1",
            "D: Deferred",
        ),
    ] {
        let ctx = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
            .build()
            .await?;
        let tickets = Arc::new(AtomicI64::new(0));
        let shared_tickets = Arc::clone(&tickets);
        // MAX is a managed family name, but this opaque volatile UDAF must
        // update its registered accumulator only when its DEFINE is demanded.
        ctx.register_udaf(create_udaf(
            "max",
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Volatile,
            Arc::new(move |_| {
                Ok(Box::new(TicketAccumulator {
                    tickets: Arc::clone(&shared_tickets),
                    ticket_row,
                    result_row,
                    max_row: i64::MIN,
                    max_ticket: 0,
                }))
            }),
            Arc::new(vec![DataType::Int64; 2]),
        ));
        ctx.register_udf(create_udf(
            "permit_transition",
            vec![DataType::Int64],
            DataType::Boolean,
            Volatility::Volatile,
            Arc::new(|_| Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))),
        ));
        let query = format!(
            "
WITH events(ord, x, flag) AS (
    VALUES (1, 1, 0), (2, 2, 1), (3, 3, 2), (4, 4, 3)
)
SELECT COUNT(*) FROM events MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES 1 AS unused
    PATTERN ({pattern})
    DEFINE A AS ord = 1, B AS ord = 2 AND flag <> 8, X AS ord = 2 AND flag <> 9,
        {definitions}
)"
        );
        let (rows, plan) = run_query_with_plan(&ctx, &query, case).await?;
        let explain = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(case, match_recognize_line(&explain), &[aggregate_plan]);
        assert_eq!(tickets.load(Ordering::Relaxed), 2, "{case}");
        assert_eq!(rows, ["1"], "{case}");
    }
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn equal_averages_preserve_distinct_future_accumulator_states() -> TestResult<()> {
    // At C, A histories [1, 3] and [2] both average 2. Appending 5 makes
    // only the second history satisfy D. COUNT on C covers mixed native
    // aggregate state without exposing AVG's hidden count.
    for (route, backend) in [
        (RouteConfig::Default, "@A:Registers[Compact]"),
        (RouteConfig::NoVmAgg, "@A:Accumulator"),
    ] {
        for slice in [0, 1000] {
            let mut config = route.match_recognize_config();
            config.limits.yield_slice_micros = slice;
            let ctx = ConfidenceContextBuilder::new(2, 1, config).build().await?;
            for count_predicate in ["", " AND COUNT(C.*) <= 2"] {
                let query = format!(
                    r#"
WITH events(ord, value) AS (
    VALUES (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 0)
)
SELECT ord, cls, mn FROM events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
    ALL ROWS PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (^ (A|B){{3}} C A D $)
    DEFINE A AS ord < 3 OR ord = 4, B AS ord < 3,
        C AS ord = 3{count_predicate},
        D AS ord = 5 AND AVG(A.value) = 3.5
)
"#
                );
                let case = format!("AVG future state {route:?}/{slice}{count_predicate}");
                let rows = run_query_lines_sorted(&ctx, &query, &case).await?;
                assert_eq!(
                    rows,
                    sorted_rows(&["0 B 1", "1 A 1", "2 B 1", "3 C 1", "4 A 1", "5 D 1"]),
                    "{case}"
                );
                let explain = explain_text(&ctx, &query, &case).await?;
                assert_plan_fragments(&case, &explain, &[backend]);
                if !count_predicate.is_empty() {
                    assert_plan_fragments(&case, &explain, &["@C:"]);
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn sixth_exact_history_remains_available_to_complete_the_match() -> TestResult<()> {
    const QUERY: &str = r#"
SELECT first_b_ord, end_ord, b_sum
FROM exact_history_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(B.ord) AS first_b_ord,
        FIRST(C.ord) AS end_ord,
        SUM(B.value) AS b_sum
    ONE ROW PER MATCH
    PATTERN (
        (B B B | B B X | B X B | B X X | X B B | X B X)
        D C
    )
    DEFINE
        B AS phase = 'Q',
        X AS flag = TRUE,
        D AS phase = 'D',
        C AS phase = 'C' AND SUM(B.value) = 2
)
"#;
    const CROSS_DESTINATION_QUERY: &str = r#"
SELECT first_b_ord, end_ord, b_sum
FROM exact_history_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(B.ord) AS first_b_ord,
        FIRST(D.ord) AS end_ord,
        SUM(B.value) AS b_sum
    ONE ROW PER MATCH
    PATTERN ((B | X) (B | X) (B | X) D)
    DEFINE
        B AS phase = 'Q',
        X AS flag = TRUE,
        D AS phase = 'D' AND SUM(B.value) = 4
)
"#;
    const STANDARD_QUERY: &str = r#"
SELECT first_b_ord, end_ord, b_sum
FROM exact_history_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(B.ord) AS first_b_ord,
        FIRST(C.ord) AS end_ord,
        SUM(B.value) AS b_sum
    ONE ROW PER MATCH
    PATTERN (
        (B B B | B B X | B X B | B X X | X B B | X B X)
        D C
    )
    DEFINE
        B AS phase = 'Q',
        X AS flag = TRUE,
        D AS phase = 'D',
        C AS phase = 'C'
            AND SUM(B.value) = 2
            AND LAST(B.value) = 2
)
"#;

    for (route, expected_backend) in [
        (RouteConfig::Default, "@B:Registers[Compact]"),
        (RouteConfig::NoVmAgg, "@B:Accumulator"),
    ] {
        let ctx = ConfidenceContextBuilder::new(2, 1, route.match_recognize_config())
            .build()
            .await?;
        ctx.register_batch("exact_history_events", exact_history_batch()?)?;
        let case_name = format!("sixth exact history {route:?}");
        let rows = run_query_lines_sorted(&ctx, QUERY, &case_name).await?;
        assert_eq!(rows, sorted_rows(&["2 5 2"]), "{case_name}");
        let cross_case_name = format!("cross-destination exact history {route:?}");
        let cross_rows =
            run_query_lines_sorted(&ctx, CROSS_DESTINATION_QUERY, &cross_case_name)
                .await?;
        assert_eq!(cross_rows, sorted_rows(&["3 4 4"]), "{cross_case_name}");

        let explain = explain_text(&ctx, QUERY, &case_name).await?;
        assert_plan_fragments(
            &case_name,
            &explain,
            &["MatchRecognizePatternExec", expected_backend],
        );

        if route == RouteConfig::Default {
            let standard_case = "sixth exact history Standard registers";
            let rows =
                run_query_lines_sorted(&ctx, STANDARD_QUERY, standard_case).await?;
            assert_eq!(rows, sorted_rows(&["2 5 2"]), "{standard_case}");
            let explain = explain_text(&ctx, STANDARD_QUERY, standard_case).await?;
            assert_plan_fragments(
                standard_case,
                &explain,
                &[
                    "MatchRecognizePatternExec",
                    "@B:Registers",
                    "StoreLast 0 <- value[0]",
                ],
            );
            assert!(
                !explain.contains("Registers[Compact]"),
                "{standard_case} selected Compact\n{explain}"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn compact_register_equivalence_preserves_repeated_permute_precedence()
-> TestResult<()> {
    const QUERY: &str = r#"
SELECT part, ord, match_no, seq_no, cls
FROM route_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no,
        CLASSIFIER() AS cls
    ALL ROWS PER MATCH
    PATTERN ((PERMUTE(A, B, C)){2} D)
    DEFINE
        A AS qty >= 1,
        B AS price >= 100,
        C AS flag IS NOT NULL,
        D AS COUNT(A.*) = 2
            AND COUNT(B.*) = 2
            AND COUNT(C.*) = 2
)
ORDER BY part, ord
"#;
    let expected = [
        "1 1 1 1 A",
        "1 2 1 2 B",
        "1 3 1 3 C",
        "1 4 1 4 A",
        "1 5 1 5 B",
        "1 6 1 6 C",
        "1 7 1 7 D",
        "2 1 1 1 A",
        "2 2 1 2 B",
        "2 3 1 3 C",
        "2 4 1 4 A",
        "2 5 1 5 B",
        "2 6 1 6 C",
        "2 7 1 7 D",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();

    for route in [
        RouteConfig::Default,
        RouteConfig::NoVmAgg,
        RouteConfig::NoManagedAggregates,
    ] {
        let yield_slices_micros: &[usize] = if route == RouteConfig::Default {
            &[0, 1, 2, 1000]
        } else {
            &[1000]
        };
        for &slice_micros in yield_slices_micros {
            let mut config = route.match_recognize_config();
            config.diagnostics.disable_pattern_optimizer = true;
            config.limits.yield_slice_micros = slice_micros;
            let ctx = ConfidenceContextBuilder::new(2, 1, config)
                .with_table(ConfidenceTableSetup::new(
                    "repeated PERMUTE equivalence",
                    CREATE_ROUTE_TABLE,
                    INSERT_ROUTE_EVENTS,
                ))
                .build()
                .await?;
            let case_name = format!(
                "repeated PERMUTE precedence {route:?} slice_micros={slice_micros}"
            );
            let (rows, plan) = run_query_with_plan(&ctx, QUERY, &case_name).await?;
            assert_eq!(rows, expected, "{case_name}");

            let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                .indent(true)
                .to_string();
            match route {
                RouteConfig::Default => assert_plan_fragments(
                    &case_name,
                    &analyze,
                    &[
                        "D: Incremental{vm:direct-expr}",
                        "@A:Registers[Compact]",
                        "@B:Registers[Compact]",
                        "@C:Registers[Compact]",
                    ],
                ),
                RouteConfig::NoVmAgg => assert_plan_fragments(
                    &case_name,
                    &analyze,
                    &["@A:Accumulator", "@B:Accumulator", "@C:Accumulator"],
                ),
                RouteConfig::NoManagedAggregates => assert_plan_fragments(
                    &case_name,
                    &analyze,
                    &["deferred_evaluator=[stateful]", "D: Deferred"],
                ),
                RouteConfig::NoStaticExtraction => unreachable!(),
            }

            if route == RouteConfig::Default {
                assert!(
                    matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
                    "{case_name}\n{analyze}"
                );
            }
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn exact_uint64_routes_cross_the_signed_boundary_without_narrowing()
-> TestResult<()> {
    let ctx = setup_exact_domain_context(RouteConfig::Default).await?;

    let aggregate_query = r#"
SELECT
    part,
    match_no,
    sum_value,
    min_value,
    max_value,
    and_value,
    or_value,
    xor_value
FROM vm_exact_uint64_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        SUM(B.value) AS sum_value,
        MIN(B.value) AS min_value,
        MAX(B.value) AS max_value,
        BIT_AND(B.value) AS and_value,
        BIT_OR(B.value) AS or_value,
        BIT_XOR(B.value) AS xor_value
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
            AND SUM(B.value) < MIN(B.value)
            AND BIT_AND(B.value) = MIN(B.value)
            AND BIT_OR(B.value) = MAX(B.value)
            AND BIT_XOR(B.value) < BIT_OR(B.value)
)
ORDER BY part, match_no
"#;
    let aggregate_rows =
        run_query_lines_sorted(&ctx, aggregate_query, "exact UInt64 aggregates").await?;
    assert_eq!(
        aggregate_rows,
        sorted_rows(&[
            "1 1 9223372036854775807 9223372036854775808 18446744073709551615 9223372036854775808 18446744073709551615 9223372036854775807",
            "2 1 1 2 18446744073709551615 2 18446744073709551615 18446744073709551613",
        ])
    );
    let aggregate_explain =
        explain_text(&ctx, aggregate_query, "exact UInt64 aggregate plan").await?;
    assert_plan_fragments(
        "exact UInt64 aggregate plan",
        &aggregate_explain,
        &["@B:Registers", "MinU64", "MaxU64"],
    );

    let statistics_query = r#"
SELECT part, match_no
FROM vm_exact_uint64_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
            AND AVG(B.value) > CAST(0 AS DOUBLE)
            AND VAR_POP(B.value) > CAST(0 AS DOUBLE)
            AND COVAR_POP(B.value, B.value) > CAST(0 AS DOUBLE)
            AND CORR(B.value, B.value) = CAST(1 AS DOUBLE)
)
ORDER BY part, match_no
"#;
    let statistics_rows =
        run_query_lines_sorted(&ctx, statistics_query, "exact UInt64 statistics").await?;
    assert_eq!(statistics_rows, sorted_rows(&["1 1", "2 1"]));
    let statistics_explain =
        explain_text(&ctx, statistics_query, "exact UInt64 statistics plan").await?;
    assert_plan_fragments(
        "exact UInt64 statistics plan",
        &statistics_explain,
        &[
            "@B:Registers",
            "@B:Accumulator",
            "UpdateVariance",
            "vm:direct-expr",
        ],
    );

    let navigation_query = r#"
SELECT part, match_no, first_value, last_value
FROM vm_exact_uint64_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(B.value) AS first_value,
        LAST(B.value) AS last_value
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
            AND PREV(B.value) = FIRST(B.value)
            AND FIRST(B.value) = MAX(B.value)
            AND LAST(B.value) = MIN(B.value)
)
ORDER BY part, match_no
"#;
    let navigation_explain =
        explain_text(&ctx, navigation_query, "exact UInt64 navigation plan").await?;
    assert_plan_fragments(
        "exact UInt64 navigation plan",
        &navigation_explain,
        &[
            "@B:Registers",
            "MaxU64",
            "MinU64",
            "StoreLast",
            "physical_offsets=[__mr_expr_0=PREV(value, 1)]",
        ],
    );
    let navigation_rows =
        run_query_lines_sorted(&ctx, navigation_query, "exact UInt64 navigation").await?;
    assert_eq!(
        navigation_rows,
        sorted_rows(&[
            "1 1 18446744073709551615 9223372036854775808",
            "2 1 18446744073709551615 2",
        ])
    );

    let deferred_ctx =
        setup_exact_domain_context(RouteConfig::NoManagedAggregates).await?;
    for (case_name, query, expected_rows) in [
        (
            "exact UInt64 aggregate Deferred reference",
            aggregate_query,
            &aggregate_rows,
        ),
        (
            "exact UInt64 statistics Deferred reference",
            statistics_query,
            &statistics_rows,
        ),
        (
            "exact UInt64 navigation Deferred reference",
            navigation_query,
            &navigation_rows,
        ),
    ] {
        let rows = run_query_lines_sorted(&deferred_ctx, query, case_name).await?;
        assert_eq!(
            rows, *expected_rows,
            "{case_name} diverged from the optimized exact-domain route"
        );
        let explain = explain_text(&deferred_ctx, query, case_name).await?;
        assert_plan_fragments(
            case_name,
            &explain,
            &[
                "MatchRecognizePatternExec",
                "C: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        );
        assert!(
            !match_recognize_line(&explain).contains("__mr_managed_agg_"),
            "disabled managed extraction left a managed placeholder in {case_name}\n{explain}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn singleton_statistical_rejection_is_sealed_and_finite_domain() -> TestResult<()> {
    const CORRELATION: &str = r#"
SELECT matched_part
FROM vm_singleton_statistics
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.part) AS matched_part
    ONE ROW PER MATCH
    PATTERN (A{3,6})
    DEFINE A AS ord > 0 AND CORR(A.x, A.y) > 0.1
)
ORDER BY matched_part"#;
    // Both partitions' multi-row slopes exceed 1.0, so incorrectly admitting
    // the first row would produce a visible match.
    const REGRESSION: &str = r#"
SELECT matched_part
FROM vm_singleton_statistics
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.part) AS matched_part
    ONE ROW PER MATCH
    PATTERN (A{3,6})
    DEFINE A AS ord > 0 AND REGR_SLOPE(A.y, A.x) > 1.0
)
ORDER BY matched_part"#;
    const REGR_COUNT_CONTROL: &str = r#"
SELECT matched_part, matched_ord
FROM vm_singleton_statistics
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.part) AS matched_part, FIRST(A.ord) AS matched_ord
    ONE ROW PER MATCH
    PATTERN (A)
    DEFINE A AS ord > 0 AND REGR_COUNT(A.y, A.x) > 0
)
ORDER BY matched_part, matched_ord"#;

    let test_case = singleton_statistics_batch()?;
    let default_ctx = ConfidenceContextBuilder::new(
        2,
        1,
        RouteConfig::Default.match_recognize_config(),
    )
    .build()
    .await?;
    default_ctx.register_batch("vm_singleton_statistics", test_case.clone())?;
    let deferred_ctx = ConfidenceContextBuilder::new(
        2,
        1,
        RouteConfig::NoManagedAggregates.match_recognize_config(),
    )
    .build()
    .await?;
    deferred_ctx.register_batch("vm_singleton_statistics", test_case.clone())?;
    for (name, query) in [
        ("finite singleton correlation", CORRELATION),
        ("singleton regression slope", REGRESSION),
    ] {
        let rows = run_query_lines_sorted(&default_ctx, query, name).await?;
        let deferred =
            run_query_lines_sorted(&deferred_ctx, query, &format!("{name} Deferred"))
                .await?;
        assert!(rows.is_empty(), "{name} unexpectedly matched: {rows:?}");
        assert_eq!(rows, deferred, "{name} diverged from Deferred evaluation");
        let explain = explain_text(&default_ctx, query, name).await?;
        assert_plan_fragments(
            name,
            match_recognize_line(&explain),
            &["A: Incremental{vm:direct-expr}", "@A:Accumulator"],
        );
        let deferred_name = format!("{name} Deferred");
        let explain = explain_text(&deferred_ctx, query, &deferred_name).await?;
        assert_plan_fragments(
            &deferred_name,
            match_recognize_line(&explain),
            &["A: Deferred", "deferred_evaluator=[stateful]"],
        );
    }

    let count_rows = run_query_lines_sorted(
        &default_ctx,
        REGR_COUNT_CONTROL,
        "singleton REGR_COUNT control",
    )
    .await?;
    assert_eq!(
        count_rows,
        sorted_rows(&["1 1", "1 2", "1 3", "2 1", "2 2", "2 3"]),
        "REGR_COUNT singleton must remain true for every nonnull pair"
    );

    let nan_ctx = ConfidenceContextBuilder::new(
        2,
        1,
        RouteConfig::Default.match_recognize_config(),
    )
    .build()
    .await?;
    let nan_schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ]));
    nan_ctx.register_batch(
        "vm_float_nan_events",
        RecordBatch::try_new(
            nan_schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 1])) as ArrayRef,
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Float64Array::from(vec![f64::NAN; 3])) as ArrayRef,
                Arc::new(Float64Array::from(vec![f64::NAN; 3])) as ArrayRef,
            ],
        )?,
    )?;
    const NAN_CORRELATION: &str = r#"
SELECT rows
FROM vm_float_nan_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES COUNT(*) AS rows
    ONE ROW PER MATCH
    PATTERN (A{3})
    DEFINE A AS ord > 0 AND CORR(A.x, A.y) > 0.1
)"#;
    let nan_rows = run_query_lines_sorted(
        &nan_ctx,
        NAN_CORRELATION,
        "Float64 NaN correlation control",
    )
    .await?;
    assert_eq!(nan_rows, sorted_rows(&["3"]));
    let explain =
        explain_text(&nan_ctx, NAN_CORRELATION, "Float64 NaN correlation control")
            .await?;
    assert_plan_fragments(
        "Float64 NaN correlation control",
        match_recognize_line(&explain),
        &["A: Incremental{vm:direct-expr}", "@A:Accumulator"],
    );
    Ok(())
}

fn singleton_statistics_batch() -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("x", DataType::Decimal128(15, 2), false),
        Field::new("y", DataType::Decimal128(15, 2), false),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2, 2])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 2, 3, 1, 2, 3])) as ArrayRef,
            Arc::new(
                Decimal128Array::from(vec![100, 200, 300, 100, 200, 300])
                    .with_precision_and_scale(15, 2)?,
            ) as ArrayRef,
            Arc::new(
                Decimal128Array::from(vec![200, 400, 600, 300, 600, 900])
                    .with_precision_and_scale(15, 2)?,
            ) as ArrayRef,
        ],
    )?)
}

#[tokio::test]
async fn demanded_static_defines_preserve_short_tails_and_wide_domains() -> TestResult<()>
{
    for batch_size in [1, 8] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        ctx.register_udf(create_udf(
            "observe_static_candidate",
            vec![DataType::Int64],
            DataType::Boolean,
            Volatility::Volatile,
            Arc::new(move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
            }),
        ));
        for extra_symbols in [0, 64] {
            let alternatives = (0..extra_symbols)
                .map(|i| format!(" | P{i}"))
                .collect::<String>();
            let definitions = (0..extra_symbols)
                .map(|i| format!(", P{i} AS v = -{}", i + 1))
                .collect::<String>();
            let query = |values: &str, predicate: &str| {
                format!(
                    "WITH t(ord, v) AS (VALUES {values})
                 SELECT COUNT(*) FROM t MATCH_RECOGNIZE (
                    ORDER BY ord MEASURES 1 AS unused ONE ROW PER MATCH PATTERN (Z Y{alternatives})
                    DEFINE Z AS {predicate}, Y AS v > 100{definitions})"
                )
            };
            for values in ["(1, 0)", "(1, 1), (2, 0)", "(1, 1), (2, 200), (3, 0)"] {
                let error = ctx
                    .sql(&query(values, "10 / v > 0"))
                    .await?
                    .collect()
                    .await
                    .expect_err("reached tail must evaluate demanded DEFINE");
                assert!(
                    error
                        .to_string()
                        .to_ascii_lowercase()
                        .contains("divide by zero"),
                    "{error}"
                );
            }
            calls.store(0, Ordering::Relaxed);
            let sql = query(
                "(1, 1), (2, 200), (3, 1)",
                "observe_static_candidate(CAST(v AS BIGINT))",
            );
            let rows = run_query_lines(&ctx, &sql, "demanded static volatility").await?;
            assert_eq!(rows, ["1"]);
            assert_eq!(
                calls.load(Ordering::Relaxed),
                2,
                "batch={batch_size}, extra symbols={extra_symbols}"
            );
            // Input navigation was lowered before routing the demanded predicate.
            let error = ctx
                .sql(&query("(1, 0)", "10 / COALESCE(PREV(v, 1), v) > 0"))
                .await?
                .collect()
                .await
                .expect_err("demanded navigation must retain its input");
            assert!(
                error
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("divide by zero"),
                "{error}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn projected_static_functions_and_casts_keep_packed_lane_input() -> TestResult<()> {
    for batch_size in [1, 8] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        for (source, predicate) in [
            (
                "SELECT * FROM (VALUES (1,'bill'),(2,'BILLED'),(3,'other'),(4,'Bill')) t(ord,v)",
                "lower(v) LIKE 'bill%'",
            ),
            (
                "SELECT ord, CAST(v AS BIGINT) AS v FROM (VALUES (1,25.0),(2,26.0),(3,1.0),(4,27.0)) t(ord,v)",
                "v >= 25",
            ),
        ] {
            let sql = format!(
                "WITH t AS ({source}) SELECT ord, mn FROM t MATCH_RECOGNIZE (
                 ORDER BY ord MEASURES MATCH_NUMBER() AS mn ALL ROWS PER MATCH
                 PATTERN (A+) DEFINE A AS {predicate}) ORDER BY ord"
            );
            let (rows, plan) = run_query_with_plan(&ctx, &sql, predicate).await?;
            let display = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert!(display.contains("defines=[A: Static]"), "{display}");
            assert!(
                display.contains("static_input=PackedComparisons"),
                "{display}"
            );
            assert_eq!(rows, ["1 1", "2 1", "4 2"]);
            assert!(matcher_metric(plan.as_ref(), "route.scan.specialized") > 0);
            assert_eq!(matcher_metric(plan.as_ref(), "route.scan.generic"), 0);
        }
    }
    Ok(())
}
