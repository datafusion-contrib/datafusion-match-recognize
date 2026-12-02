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

//! Decimal/float32 routes and match-aware aggregate/execution-variant matrices.

#![allow(dead_code)]

use super::*;

#[derive(Clone, Copy)]
struct PatternShape {
    name: &'static str,
    pattern: &'static str,
}

#[derive(Clone, Copy)]
struct AggregateMatrixFamily {
    name: &'static str,
    predicate: AggregatePredicate,
    cases: &'static [(usize, &'static [&'static str])],
    expected_evaluator: &'static str,
    expected_backend: &'static str,
}

#[derive(Clone, Copy)]
enum AggregatePredicate {
    CountWidth,
    SumWidth,
    FilteredSum,
    AverageAnchored,
    MinimumAnchored,
    MaximumAnchored,
    DistinctBucket,
    Boolean,
    Bitwise,
    TerminalSum,
    TerminalRange,
    TerminalDistinctBucket,
}

#[tokio::test(flavor = "multi_thread")]
async fn decimal_statistical_cast_routes_match_deferred_results() -> TestResult<()> {
    const QUERY: &str = r#"
SELECT matched_part, b_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(B.part) AS matched_part,
        COUNT(B.*) AS b_rows
    ONE ROW PER MATCH
    PATTERN (B{3} C)
    DEFINE
        B AS phase = 'B',
        C AS phase = 'C'
            AND VAR_POP(B.x) > 0.0
            AND CORR(B.x, B.y) > 0.99
            AND REGR_SLOPE(B.y, B.x) > 1.99
            AND REGR_COUNT(B.y, B.x) = 3
)
ORDER BY matched_part"#;

    let default_ctx = setup_decimal_route_context(RouteConfig::Default).await?;
    let default_rows =
        run_query_lines_sorted(&default_ctx, QUERY, "decimal statistical registers")
            .await?;
    assert_eq!(default_rows, sorted_rows(&["1 3"]));

    let default_explain =
        explain_text(&default_ctx, QUERY, "decimal statistical register plan").await?;
    assert_plan_fragments(
        "decimal statistical register plan",
        &default_explain,
        &[
            "vm:direct-expr",
            "@B:Registers",
            "UpdateVariance",
            "@B:Accumulator",
        ],
    );
    let matcher = match_recognize_line(&default_explain);
    assert!(
        matcher.contains("@B:Accumulator"),
        "bivariate statistics must retain DataFusion Accumulator state\n{matcher}"
    );

    let deferred_ctx =
        setup_decimal_route_context(RouteConfig::NoManagedAggregates).await?;
    let deferred_rows =
        run_query_lines_sorted(&deferred_ctx, QUERY, "decimal statistical Deferred")
            .await?;
    assert_eq!(
        deferred_rows, default_rows,
        "statistical register results diverged from Deferred evaluation"
    );
    let deferred_explain =
        explain_text(&deferred_ctx, QUERY, "decimal statistical Deferred plan").await?;
    assert_plan_fragments(
        "decimal statistical Deferred plan",
        &deferred_explain,
        &["C: Deferred", "deferred_evaluator=[stateful]"],
    );
    assert!(
        !match_recognize_line(&deferred_explain).contains("__mr_managed_agg_"),
        "disabled managed extraction left a placeholder\n{deferred_explain}"
    );
    Ok(())
}

fn decimal_arithmetic_query(
    operator: &str,
    decimal128: &str,
    decimal256: &str,
) -> String {
    format!(
        r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (A{{2}} B)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B'
            AND SUM(A.x) {operator} FIRST(A.x) = CAST({decimal128} AS DECIMAL(15, 2))
            AND SUM(A.z) {operator} FIRST(A.z) = CAST({decimal256} AS DECIMAL(50, 2))
)
ORDER BY matched_part"#
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn restored_decimal_predicate_families_match_deferred_results_and_routes()
-> TestResult<()> {
    const MANAGED_LITERAL: &str = r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (A{2} B)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B'
            AND SUM(A.x) > 2.00
            AND AVG(A.x) >= 1.00
)
ORDER BY matched_part"#;
    const MANAGED_MANAGED: &str = r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (A B{2} C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
            AND MIN(B.x) <= FIRST(A.x)
            AND MAX(B.x) >= MIN(B.x)
)
ORDER BY matched_part"#;
    const ABS_FIRST: &str = r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(FLAT.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (FLAT{2})
    DEFINE FLAT AS phase = 'F' AND ABS(x - FIRST(x)) <= 2.00
)
ORDER BY matched_part"#;
    const FLOOR_CEIL_LAST: &str = r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(FLAT.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (FLAT{2})
    DEFINE FLAT AS phase = 'F'
        AND FLOOR(LAST(FLAT.x)) = CAST(10 AS DECIMAL(14, 0))
        AND CEIL(LAST(FLAT.x)) = CAST(11 AS DECIMAL(14, 0))
        AND FLOOR(LAST(FLAT.z)) = CAST(20 AS DECIMAL(49, 0))
        AND CEIL(LAST(FLAT.z)) = CAST(21 AS DECIMAL(49, 0))
)
ORDER BY matched_part"#;
    const ROUND_LAST: &str = r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(FLAT.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (FLAT{2})
    DEFINE FLAT AS phase = 'F'
        AND ROUND(LAST(FLAT.x)) > ROUND(LAST(FLAT.x), 1)
        AND ROUND(LAST(FLAT.z)) > ROUND(LAST(FLAT.z), ord)
)
ORDER BY matched_part"#;
    const FIRST_MINUS_LITERAL: &str = r#"
SELECT matched_part, span_rows
FROM vm_decimal_route_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(START.part) AS matched_part, COUNT(*) AS span_rows
    ONE ROW PER MATCH
    PATTERN (START UP{2} DOWN)
    DEFINE
        START AS phase = 'S',
        UP AS phase = 'U' AND x >= FIRST(START.x) - 10,
        DOWN AS phase = 'D' AND x <= LAST(UP.x)
)
ORDER BY matched_part"#;

    let default_ctx = setup_decimal_route_context(RouteConfig::Default).await?;
    let accumulator_ctx = setup_decimal_route_context(RouteConfig::NoVmAgg).await?;
    let deferred_ctx =
        setup_decimal_route_context(RouteConfig::NoManagedAggregates).await?;
    const ARITHMETIC_ROUTE_FRAGMENTS: &[&str] = &[
        "B: Incremental{vm:fallback:",
        "sum(vm_decimal_route_events.x)@A:Registers",
        "first_value(vm_decimal_route_events.x",
        "sum(vm_decimal_route_events.z)@A:Accumulator",
        "first_value(vm_decimal_route_events.z",
    ];
    // The A rows give a different result for each operation within each width.
    let arithmetic_cases = [
        ("decimal addition across both widths", "+", "13", "28"),
        ("decimal subtraction across both widths", "-", "5", "12"),
        (
            "decimal multiplication across both widths",
            "*",
            "36",
            "160",
        ),
        ("decimal division across both widths", "/", "2.25", "2.50"),
        ("decimal modulo across both widths", "%", "1", "4"),
    ]
    .map(|(name, operator, decimal128, decimal256)| {
        (
            name,
            decimal_arithmetic_query(operator, decimal128, decimal256),
        )
    });
    let other_cases = [
        (
            "decimal managed-to-literal",
            MANAGED_LITERAL,
            "2 3",
            &["B: Incremental{vm:direct-expr}", "@A:Registers"][..],
        ),
        (
            "decimal managed-to-managed",
            MANAGED_MANAGED,
            "3 4",
            &["C: Incremental{vm:direct-expr}", "@B:Registers"][..],
        ),
        (
            "decimal ABS row-minus-FIRST",
            ABS_FIRST,
            "4 2",
            &[
                "FLAT: Incremental{vm:direct-expr}",
                "first_value(",
                "first_value(vm_decimal_route_events.x):Registers",
            ][..],
        ),
        (
            "decimal FLOOR/CEIL of LAST across both widths",
            FLOOR_CEIL_LAST,
            "4 2",
            &[
                "FLAT: Incremental{vm:fallback:function}",
                "lane_scan=[generic:evaluator]",
            ][..],
        ),
        (
            "decimal ROUND of LAST across both widths",
            ROUND_LAST,
            "4 2",
            &[
                "FLAT: Incremental{vm:fallback:function}",
                "lane_scan=[generic:evaluator]",
            ][..],
        ),
        (
            "decimal row-versus-FIRST-minus-literal",
            FIRST_MINUS_LITERAL,
            "5 4",
            &[
                "UP: Incremental{vm:direct-expr}",
                "first_value(",
                "@START:Registers",
            ][..],
        ),
    ];
    for (case_name, query, expected, route_fragments) in arithmetic_cases
        .iter()
        .map(|(name, query)| (*name, query.as_str(), "2 3", ARITHMETIC_ROUTE_FRAGMENTS))
        .chain(other_cases)
    {
        let optimized_rows =
            run_query_lines_sorted(&default_ctx, query, case_name).await?;
        assert_eq!(optimized_rows, sorted_rows(&[expected]), "{case_name}");
        let accumulator_rows = run_query_lines_sorted(
            &accumulator_ctx,
            query,
            &format!("{case_name} Accumulator"),
        )
        .await?;
        assert_eq!(
            optimized_rows, accumulator_rows,
            "{case_name} accumulator parity"
        );
        let deferred_rows = run_query_lines_sorted(
            &deferred_ctx,
            query,
            &format!("{case_name} Deferred"),
        )
        .await?;
        assert_eq!(
            optimized_rows, deferred_rows,
            "{case_name} optimized and Deferred results differ"
        );

        let explain = explain_text(&default_ctx, query, case_name).await?;
        assert_plan_fragments(case_name, &explain, route_fragments);
        if matches!(query, ABS_FIRST | FIRST_MINUS_LITERAL) {
            assert!(
                !match_recognize_line(&explain).contains("StoreFirst"),
                "{explain}"
            );
        }

        if matches!(query, FLOOR_CEIL_LAST | ROUND_LAST) {
            assert!(
                !match_recognize_line(&explain).contains("aggregates=["),
                "{case_name}: proposed-row LAST retained managed state\n{explain}"
            );
        }

        // LAST(FLAT.x) refers to the proposed row; demanded decimal functions
        // stay local and lazy. FIRST retains history after the first FLAT row,
        // exercising the same decimal functions through Physical fallback.
        let first;
        let deferred_query = if matches!(query, FLOOR_CEIL_LAST | ROUND_LAST) {
            first = query.replace("LAST(FLAT.", "FIRST(FLAT.");
            let direct_rows =
                run_query_lines_sorted(&default_ctx, &first, case_name).await?;
            let history_rows =
                run_query_lines_sorted(&deferred_ctx, &first, case_name).await?;
            assert_eq!(direct_rows, sorted_rows(&[expected]));
            assert_eq!(direct_rows, history_rows);
            let first_plan = explain_text(&default_ctx, &first, case_name).await?;
            assert_plan_fragments(
                case_name,
                &first_plan,
                &["FLAT: Incremental{vm:fallback:"],
            );
            first.as_str()
        } else {
            query
        };
        let deferred_explain = explain_text(
            &deferred_ctx,
            deferred_query,
            &format!("{case_name} Deferred plan"),
        )
        .await?;
        assert_plan_fragments(
            &format!("{case_name} no-managed plan"),
            &deferred_explain,
            &["Deferred", "deferred_evaluator=[stateful]"],
        );
        assert!(
            !match_recognize_line(&deferred_explain).contains("__mr_managed_agg_"),
            "{case_name} Deferred plan retained a managed placeholder\n{deferred_explain}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn decimal256_accumulators_use_source_domain_and_function_physical_fallbacks()
-> TestResult<()> {
    const QUERY: &str = r#"
WITH input(ord, amount) AS (
    VALUES
        (1, CAST(1 AS DECIMAL(50, 2))),
        (2, CAST(NULL AS DECIMAL(50, 2))),
        (3, CAST(3 AS DECIMAL(50, 2))),
        (4, CAST(9 AS DECIMAL(50, 2)))
)
SELECT span_rows, present_rows
FROM input
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES COUNT(*) AS span_rows, COUNT(A.amount) AS present_rows
    ONE ROW PER MATCH
    PATTERN (A{3} B)
    DEFINE
        A AS TRUE,
        B AS COUNT(A.amount) = 2
            AND SUM(A.amount) = CAST(4 AS DECIMAL(50, 2))
            AND AVG(A.amount) = CAST(2 AS DECIMAL(50, 2))
            AND MIN(A.amount) = CAST(1 AS DECIMAL(50, 2))
            AND MAX(A.amount) = CAST(3 AS DECIMAL(50, 2))
            AND FIRST(A.amount) = CAST(1 AS DECIMAL(50, 2))
            AND LAST(A.amount) = CAST(3 AS DECIMAL(50, 2))
)
"#;
    let native = ConfidenceContextBuilder::new(
        2,
        1,
        RouteConfig::Default.match_recognize_config(),
    )
    .build()
    .await?;
    let deferred = ConfidenceContextBuilder::new(
        2,
        1,
        RouteConfig::NoManagedAggregates.match_recognize_config(),
    )
    .build()
    .await?;
    // Both predicates use Physical evaluation over Decimal256 accumulator state.
    // The base query rejects a Decimal256 source; SQRT rejects the unsupported
    // function before visiting its Decimal256 argument.
    let physical = QUERY.replace(
        "SUM(A.amount) = CAST(4 AS DECIMAL(50, 2))",
        "SQRT(CAST(SUM(A.amount) AS DOUBLE)) = 2.0",
    );
    for (label, sql, evaluator) in [
        (
            "Decimal256 source-domain fallback",
            QUERY,
            "B: Incremental{vm:fallback:source-domain}",
        ),
        (
            "Decimal256 function fallback",
            physical.as_str(),
            "B: Incremental{vm:fallback:function}",
        ),
    ] {
        let (rows, executed_plan) = run_query_with_plan(&native, sql, label).await?;
        assert_eq!(rows, sorted_rows(&["4 2"]), "{label}");
        assert_eq!(rows, run_query_lines_sorted(&deferred, sql, label).await?);
        let plan = explain_text(&native, sql, label).await?;
        assert_plan_fragments(
            label,
            &plan,
            &[
                evaluator,
                "count(input.amount)@A:Registers",
                "sum(input.amount)@A:Accumulator",
                "avg(input.amount)@A:Accumulator",
                "min(input.amount)@A:Accumulator",
                "max(input.amount)@A:Accumulator",
            ],
        );
        assert!(
            matcher_metric(executed_plan.as_ref(), "route.evaluator.fallback") > 0,
            "{label}: Physical fallback must execute\n{plan}"
        );
        let deferred_plan = explain_text(&deferred, sql, label).await?;
        assert_plan_fragments(label, &deferred_plan, &["B: Deferred"]);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn exact_float32_routes_preserve_signed_zero_and_nan_payloads() -> TestResult<()> {
    let ctx = setup_exact_domain_context(RouteConfig::Default).await?;

    let extrema_query = r#"
SELECT part, match_no, max_payload
FROM vm_exact_float32_extrema
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        LAST(B.value) AS max_payload
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
            AND CAST(1.0 AS REAL) / MIN(B.value) < CAST(0.0 AS REAL)
            AND MAX(B.value) > PREV(B.value)
)
"#;
    let extrema_batches = ctx.sql(extrema_query).await?.collect().await?;
    let extrema_bits = single_float32_bits(&extrema_batches, 2);
    assert_eq!(
        extrema_bits, 0x7fc0_0002,
        "register-backed Float32 MAX should preserve the selected NaN payload"
    );
    let extrema_explain =
        explain_text(&ctx, extrema_query, "exact Float32 extrema plan").await?;
    assert_plan_fragments(
        "exact Float32 extrema plan",
        &extrema_explain,
        &[
            "@B:Registers",
            "MinF32",
            "MaxF32",
            "StoreLast",
            "physical_offsets=[__mr_expr_0=PREV(value, 1)]",
        ],
    );

    let navigation_query = r#"
SELECT part, match_no, first_value, last_value
FROM vm_exact_float32_navigation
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
            AND CAST(1.0 AS REAL) / FIRST(B.value) > CAST(0.0 AS REAL)
            AND CAST(1.0 AS REAL) / LAST(B.value) < CAST(0.0 AS REAL)
)
"#;
    let navigation_explain =
        explain_text(&ctx, navigation_query, "exact Float32 navigation plan").await?;
    assert_plan_fragments(
        "exact Float32 navigation plan",
        &navigation_explain,
        &[
            "@B:Registers",
            "StoreFirst",
            "StoreLast",
            "physical_offsets=[__mr_expr_0=PREV(value, 1)]",
        ],
    );
    let navigation_batches = ctx.sql(navigation_query).await?.collect().await?;
    let first_bits = single_float32_bits(&navigation_batches, 2);
    let last_bits = single_float32_bits(&navigation_batches, 3);
    assert_eq!(first_bits, 0x0000_0000);
    assert_eq!(last_bits, 0x8000_0000);

    let deferred_ctx =
        setup_exact_domain_context(RouteConfig::NoManagedAggregates).await?;
    let deferred_extrema_batches =
        deferred_ctx.sql(extrema_query).await?.collect().await?;
    assert_eq!(
        single_float32_bits(&deferred_extrema_batches, 2),
        extrema_bits,
        "Deferred Float32 extrema changed the selected NaN payload"
    );
    let deferred_extrema_explain = explain_text(
        &deferred_ctx,
        extrema_query,
        "exact Float32 extrema Deferred reference",
    )
    .await?;
    assert_plan_fragments(
        "exact Float32 extrema Deferred reference",
        &deferred_extrema_explain,
        &[
            "MatchRecognizePatternExec",
            "C: Deferred",
            "deferred_evaluator=[stateful]",
        ],
    );

    let deferred_navigation_batches =
        deferred_ctx.sql(navigation_query).await?.collect().await?;
    assert_eq!(
        single_float32_bits(&deferred_navigation_batches, 2),
        first_bits,
        "Deferred FIRST changed the Float32 signed-zero payload"
    );
    assert_eq!(
        single_float32_bits(&deferred_navigation_batches, 3),
        last_bits,
        "Deferred LAST changed the Float32 signed-zero payload"
    );
    let deferred_navigation_explain = explain_text(
        &deferred_ctx,
        navigation_query,
        "exact Float32 navigation Deferred reference",
    )
    .await?;
    assert_plan_fragments(
        "exact Float32 navigation Deferred reference",
        &deferred_navigation_explain,
        &[
            "MatchRecognizePatternExec",
            "C: Deferred",
            "deferred_evaluator=[stateful]",
        ],
    );
    // Ord 2 is +0.0 and ord 3 is -0.0. Dropping -0.0 makes MIN's
    // reciprocal positive, so the sole C row rejects the candidate.
    for (excluded_ord, expected_bits) in [(2, Some(extrema_bits)), (3, None)] {
        let filter = format!("FILTER (WHERE B.ord != {excluded_ord})");
        let filtered = extrema_query
            .replace("MIN(B.value)", &format!("MIN(B.value) {filter}"))
            .replace("MAX(B.value)", &format!("MAX(B.value) {filter}"));
        let label = format!("filtered Float32 extrema excluding ord {excluded_ord}");
        for (context, fragments) in [
            (
                &ctx,
                &["min(__mr_expr_", "max(__mr_expr_", "@B:Registers"][..],
            ),
            (&deferred_ctx, &["C: Deferred"][..]),
        ] {
            let batches = context.sql(&filtered).await?.collect().await?;
            if let Some(bits) = expected_bits {
                assert_eq!(single_float32_bits(&batches, 2), bits, "{label}");
            } else {
                assert_eq!(
                    batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                    0,
                    "{label}, expected route {fragments:?}"
                );
            }
            let explain = explain_text(context, &filtered, &label).await?;
            assert_plan_fragments(&label, &explain, fragments);
            assert!(
                !match_recognize_line(&explain).contains("@B:Accumulator"),
                "{explain}"
            );
        }
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE/IN expressions differently from DataFusion 56 (PR #25187), altering route expectations.
/*
/// Every aggregate family has a full match-association witness. COUNT covers
/// each pattern bound; selected intersections cover empty prefixes, terminal
/// predicates and rejected complete matches without a Cartesian replay.
#[tokio::test(flavor = "multi_thread")]
async fn match_aware_aggregate_matrix_has_expected_outputs_and_routes() -> TestResult<()>
{
    let ctx = aggregate_matrix_context().await?;
    let mut failures = Vec::new();

    for family in aggregate_matrix_families() {
        for &(shape_index, expected) in family.cases {
            let shape = pattern_shapes()[shape_index];
            let case_name = format!("{}__{}", family.name, shape.name);
            let query = aggregate_matrix_query(*family, shape_index, shape);
            let (rows, plan) = run_query_with_plan(&ctx, &query, &case_name).await?;
            if rows != expected {
                failures.push(format!(
                    "{case_name}: output {rows:?}, expected {expected:?}"
                ));
            }
            let explain = format!(
                "{}",
                datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
            );
            let (_, candidate_reads, direct_reads) = evaluator_read_counts(&plan)?;
            assert!(
                candidate_reads > 0,
                "{case_name}: candidate-dependent evaluator never ran"
            );
            if family.expected_evaluator.contains("vm:direct-expr") {
                assert!(
                    direct_reads > 0,
                    "{case_name}: planned direct evaluator was never selected"
                );
            }
            let matcher = match_recognize_line(&explain);
            if !matcher.contains(family.expected_evaluator) {
                failures.push(format!(
                    "{case_name}: missing evaluator {:?} in {matcher}",
                    family.expected_evaluator
                ));
            }
            if !matcher.contains(family.expected_backend) {
                failures.push(format!(
                    "{case_name}: missing backend {:?} in {matcher}",
                    family.expected_backend
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "aggregate route matrix failures:\n{}",
        failures.join("\n")
    );
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn route_outputs_are_stable_across_execution_variants() -> TestResult<()> {
    // A missing price fails COUNT; a priced zero-quantity event fails SUM.
    // Each sits inside its own complete A B C run for the phase-only control.
    const INSERT_GUARD_EVENTS: &str = "
INSERT INTO route_confidence_events VALUES
    (3, 1, 'A', 1, 300, true),
    (3, 2, 'B', 2, NULL, true),
    (3, 3, 'C', 1, 310, true),
    (3, 4, 'A', 1, 320, true),
    (3, 5, 'B', 0, 325, true),
    (3, 6, 'C', 1, 330, true)";

    let cases = route_cases();

    for variant in execution_variants() {
        let ctx = setup_context(
            variant.batch_size,
            variant.target_partitions,
            variant.config,
        )
        .await?;
        run_statement(&ctx, INSERT_GUARD_EVENTS, "insert aggregate guard events").await?;
        for case in cases {
            let query = route_query(case.define_b);
            let label = format!("{} {}", case.name, variant.name);
            let rows = run_query_lines(&ctx, &query, &label).await?;
            let mut expected = expected_route_rows().to_vec();
            expected.extend_from_slice(case.expected_guard_rows);
            assert_eq!(rows, expected, "{label}");
        }
    }

    Ok(())
}

fn pattern_shapes() -> &'static [PatternShape; 6] {
    &[
        PatternShape {
            name: "one_or_more",
            pattern: "A B+ C",
        },
        PatternShape {
            name: "bounded_one_two",
            pattern: "A B{1,2} C",
        },
        PatternShape {
            name: "exact_pair",
            pattern: "A B{2} C",
        },
        PatternShape {
            name: "optional",
            pattern: "A B? C",
        },
        PatternShape {
            name: "zero_or_more",
            pattern: "A B* C",
        },
        PatternShape {
            name: "bounded_one_three",
            pattern: "A B{1,3} C",
        },
    ]
}

fn aggregate_matrix_families() -> &'static [AggregateMatrixFamily; 12] {
    const FAMILIES: [AggregateMatrixFamily; 12] = [
        AggregateMatrixFamily {
            name: "count_width",
            predicate: AggregatePredicate::CountWidth,
            cases: &[
                (0, AGGREGATE_SINGLE_B_ROWS),
                (1, AGGREGATE_ONE_TWO_B_ROWS),
                (2, AGGREGATE_PAIR_ROWS),
                (3, AGGREGATE_OPTIONAL_ROWS),
                (4, AGGREGATE_ALL_ROWS),
                (5, AGGREGATE_NONEMPTY_ROWS),
            ],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "sum_width",
            predicate: AggregatePredicate::SumWidth,
            cases: &[(0, &["1 1 5 7 3", "3 1 6 8 3"])],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "filtered_sum",
            predicate: AggregatePredicate::FilteredSum,
            cases: &[(
                0,
                &[
                    "1 1 1 4 4",
                    "1 2 5 7 3",
                    "1 3 8 11 4",
                    "2 1 1 3 3",
                    "3 1 6 8 3",
                ],
            )],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Registers",
        },
        // Each anchored bound rejects a run that the phase-only pattern would match.
        AggregateMatrixFamily {
            name: "average_anchored",
            predicate: AggregatePredicate::AverageAnchored,
            cases: &[(
                0,
                &[
                    "1 1 5 7 3",
                    "1 2 8 11 4",
                    "2 1 1 3 3",
                    "2 2 4 7 4",
                    "3 1 1 5 5",
                    "3 2 6 8 3",
                ],
            )],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "minimum_anchored",
            predicate: AggregatePredicate::MinimumAnchored,
            cases: &[(
                0,
                &[
                    "1 1 1 4 4",
                    "1 2 5 7 3",
                    "1 3 8 11 4",
                    "2 1 1 3 3",
                    "2 2 4 7 4",
                    "3 1 6 8 3",
                ],
            )],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "maximum_anchored",
            predicate: AggregatePredicate::MaximumAnchored,
            cases: &[(
                0,
                &[
                    "1 1 5 7 3",
                    "2 1 1 3 3",
                    "2 2 4 7 4",
                    "3 1 1 5 5",
                    "3 2 6 8 3",
                ],
            )],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "distinct_bucket",
            predicate: AggregatePredicate::DistinctBucket,
            cases: &[(0, AGGREGATE_SINGLE_B_ROWS), (4, AGGREGATE_ALL_ROWS)],
            expected_evaluator: "B: Incremental{vm:direct-expr}",
            expected_backend: "@B:Accumulator",
        },
        AggregateMatrixFamily {
            name: "boolean",
            predicate: AggregatePredicate::Boolean,
            cases: &[(
                0,
                &[
                    "1 1 1 4 4",
                    "1 2 5 7 3",
                    "1 3 8 11 4",
                    "2 1 1 3 3",
                    "3 1 1 5 5",
                    "3 2 6 8 3",
                ],
            )],
            expected_evaluator: "B: Incremental{vm:direct-expr}",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "bitwise",
            predicate: AggregatePredicate::Bitwise,
            cases: &[
                (0, &["1 1 1 4 4", "1 2 5 7 3", "2 1 1 3 3", "3 1 6 8 3"]),
                (2, &[]),
            ],
            expected_evaluator: "B: Incremental",
            expected_backend: "@B:Accumulator",
        },
        AggregateMatrixFamily {
            name: "terminal_sum",
            predicate: AggregatePredicate::TerminalSum,
            cases: &[
                (0, AGGREGATE_NONEMPTY_ROWS),
                (3, &[]),
                (4, &["1 1 1 4 4", "2 1 4 7 4", "3 1 1 5 5"]),
                (5, &["1 1 1 4 4", "3 1 1 5 5"]),
            ],
            expected_evaluator: "C: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "terminal_range",
            predicate: AggregatePredicate::TerminalRange,
            cases: &[(0, AGGREGATE_NONEMPTY_ROWS), (3, AGGREGATE_SINGLE_B_ROWS)],
            expected_evaluator: "C: Incremental",
            expected_backend: "@B:Registers",
        },
        AggregateMatrixFamily {
            name: "terminal_distinct_bucket",
            predicate: AggregatePredicate::TerminalDistinctBucket,
            // Both shapes accept the B run with buckets [1, 2, 2].
            // The optional shape also accepts the A C run.
            cases: &[
                (0, &["1 1 1 4 4", "1 2 8 11 4", "2 1 4 7 4", "3 1 1 5 5"]),
                (
                    4,
                    &[
                        "1 1 1 4 4",
                        "1 2 8 11 4",
                        "2 1 4 7 4",
                        "2 2 8 9 2",
                        "3 1 1 5 5",
                    ],
                ),
            ],
            expected_evaluator: "C: Incremental{vm:fallback:",
            expected_backend: "@B:Accumulator",
        },
    ];
    &FAMILIES
}

impl AggregatePredicate {
    fn definitions(self, shape_index: usize) -> (String, String) {
        let step = i64::try_from(shape_index).expect("six pattern shapes fit i64");
        let mut define_b = "phase = 'B'".to_string();
        let mut define_c = "phase = 'C'".to_string();
        match self {
            Self::CountWidth => {
                define_b.push_str(&format!(" AND COUNT(B.*) <= {}", step + 1));
            }
            Self::SumWidth => {
                define_b.push_str(&format!(" AND SUM(B.qty) <= {}", step + 2));
            }
            Self::FilteredSum => define_b.push_str(&format!(
                " AND SUM(B.qty) FILTER (WHERE B.flag) <= {}",
                step + 3
            )),
            Self::AverageAnchored => {
                define_b.push_str(" AND AVG(B.price) <= FIRST(A.price) + 6");
            }
            Self::MinimumAnchored => {
                define_b.push_str(" AND MIN(B.price) >= FIRST(A.price) + 3");
            }
            Self::MaximumAnchored => {
                define_b.push_str(" AND MAX(B.price) <= FIRST(A.price) + 7");
            }
            Self::DistinctBucket => define_b
                .push_str(&format!(" AND COUNT(DISTINCT B.bucket) <= {}", step + 1)),
            Self::Boolean => define_b.push_str(" AND BOOL_OR(B.flag) = TRUE"),
            Self::Bitwise => {
                define_b.push_str(&format!(" AND BIT_OR(B.mask) >= {}", step + 3));
            }
            Self::TerminalSum => define_c
                .push_str(&format!(" AND COALESCE(SUM(B.qty), 0) >= {}", step + 1)),
            Self::TerminalRange => {
                define_c.push_str(" AND COALESCE(MAX(B.price), 0) >= FIRST(A.price)");
            }
            Self::TerminalDistinctBucket => {
                define_c.push_str(" AND COUNT(DISTINCT B.bucket) IN (0, 2)");
            }
        }
        (define_b, define_c)
    }
}

fn aggregate_matrix_query(
    family: AggregateMatrixFamily,
    shape_index: usize,
    shape: PatternShape,
) -> String {
    let (define_b, define_c) = family.predicate.definitions(shape_index);
    // A's phase is disjoint from B/C, so selected segments cannot overlap.
    // Skip-policy coverage belongs to the overlapping output test_cases.
    render_aggregate_matrix_query(shape.pattern, "", &define_b, &define_c)
}
