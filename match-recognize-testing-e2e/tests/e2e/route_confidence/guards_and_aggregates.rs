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

//! Optimizer tiers, hybrid guards, sum widening, and filtered aggregate route tests.

use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn optimizer_tier_test_cases_use_direct_expressions() -> TestResult<()> {
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    use std::collections::BTreeMap;
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files/explain");
    let synthetic = parse_test_case_file(
        &root.join(
            "synthetic/clause/optimizer_tiers/optimizer_tiers__core_variants__match_aware.slt",
        ),
    )?;
    let tpch = parse_test_case_file(&root.join(
        "tpch/clause/optimizer_tiers/optimizer_tiers__extended_variants__match_aware.slt",
    ))?;
    let context = ConfidenceContextBuilder::new(2, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    for command in synthetic.unowned_commands {
        run_statement(&context, &command.sql, "optimizer tiers setup").await?;
    }
    // EXPLAIN needs the types of the referenced TPC-H columns.
    run_statement(
        &context,
        "CREATE TABLE lineitem (
            l_orderkey BIGINT,
            l_linenumber INT,
            l_shipmode VARCHAR,
            l_quantity DECIMAL(15, 2),
            l_extendedprice DECIMAL(15, 2),
            l_discount DECIMAL(15, 2),
            l_tax DECIMAL(15, 2)
        )",
        "optimizer tiers TPC-H setup",
    )
    .await?;

    let mut expected_routes = BTreeMap::from([
        (
            "XPS-OPT-002",
            ["B: Incremental{vm:direct-expr}", "@B:Registers"],
        ),
        (
            "XPS-OPT-004",
            ["C: Incremental{vm:direct-expr}", "@B:Registers[Compact]"],
        ),
        (
            "XPS-OPT-005",
            [
                "C: Incremental{vm:direct-expr}",
                "sum(synthetic_optimizer_tiers.dec_amount)@B:Registers",
            ],
        ),
        (
            "XPT-OPT-016",
            [
                "B: Incremental{vm:direct-expr}",
                "avg(li.l_tax)@A:Registers",
            ],
        ),
    ]);
    for case in synthetic.cases.iter().chain(&tpch.cases) {
        let case_id = case.case_id.as_str();
        let [command] = case.commands.as_slice() else {
            panic!("{case_id}: expected one EXPLAIN command");
        };
        let explain = run_query_lines(&context, &command.sql, case_id)
            .await?
            .join("\n");
        // DataFusion can return a physical planning error as an EXPLAIN row.
        let (_, plan) = explain.split_once("\nphysical_plan\n").unwrap_or_else(|| {
            panic!("{case_id} did not return a physical plan\n{explain}")
        });
        if let Some(fragments) = expected_routes.remove(case_id) {
            assert_plan_fragments(case_id, match_recognize_line(plan), &fragments);
        }
    }
    assert!(
        expected_routes.is_empty(),
        "missing optimizer tier test_cases: {:?}",
        expected_routes.keys().collect::<Vec<_>>()
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn define_navigation_routes_pin_state_boundaries() -> TestResult<()> {
    // Keep the complete DEFINE predicates so partition navigation remains
    // visible as ordinary projected inputs at the matcher boundary.
    let ctx = setup_context(2, 4, RouteConfig::NoStaticExtraction).await?;
    for (case_name, define_b, expected, forbidden) in [
        (
            "materialized unqualified and self navigation",
            "MATCH_SEQUENCE_NUMBER() >= 1 \
             AND PREV(price, 1, -1) <= NEXT(price, 1, -1) \
             AND PREV(B.price, 1, -1) <= NEXT(B.price, 1, -1)",
            &[
                "physical_offsets=[__mr_expr_0=PREV(price, 1, -1), __mr_expr_1=NEXT(price, 1, -1)]",
                "lag(route_confidence_events.price",
                "lead(route_confidence_events.price",
                "B: Incremental{vm:direct-expr}",
            ][..],
            &[
                "BoundedWindowAggExec",
                "deferred_evaluator=[",
                ":Registers",
                ":Accumulator",
                "register_writers=[",
            ][..],
        ),
        (
            "materialized cross-symbol PREV",
            "PREV(A.price, 1, -1) <= price",
            &[
                "physical_offsets=[__mr_expr_0=PREV(price, 1, -1)]",
                "lag(route_confidence_events.price",
                "B: Incremental{vm:direct-expr}",
                "__mr_prev_agg(__mr_expr_",
                "@A:Registers",
                "StoreLast",
            ][..],
            &["deferred_evaluator=[", "UpdatePrevLast"][..],
        ),
        (
            "materialized Utf8 cross-symbol PREV",
            "PREV(A.phase, 1, 'X') <> phase",
            &[
                "physical_offsets=[__mr_expr_0=PREV(phase, 1,",
                "lag(route_confidence_events.phase",
                "__mr_prev_agg(__mr_expr_",
                "@A:Accumulator",
            ][..],
            &["deferred_evaluator=[", "@A:Registers"][..],
        ),
        (
            "volatile cross-symbol PREV stays Deferred",
            "PREV(A.price + random(), 1, -1.0) <= price",
            &["B: Deferred", "deferred_evaluator=[stateful]"][..],
            &["@A:", "__mr_prev_agg("][..],
        ),
        (
            "materialized cross-symbol NEXT",
            "NEXT(A.price, 2, -1) >= price",
            &[
                "physical_offsets=[__mr_expr_0=NEXT(price, 2, -1)]",
                "lead(route_confidence_events.price",
                "B: Incremental{vm:direct-expr}",
                "__mr_prev_agg(__mr_expr_",
                "@A:Registers",
                "StoreLast",
            ][..],
            &["deferred_evaluator=["][..],
        ),
    ] {
        let explain = explain_text(&ctx, &route_query(define_b), case_name).await?;
        assert_plan_fragments(case_name, &explain, expected);
        for fragment in forbidden {
            assert!(
                !explain.contains(fragment),
                "{case_name} unexpectedly retained {fragment}\n{explain}"
            );
        }
    }

    for (navigation, window) in [("PREV", "lag"), ("NEXT", "lead")] {
        let mixed_case =
            format!("shared self-qualified and cross-symbol {navigation} window");
        let mixed_explain = explain_text(
            &ctx,
            &route_query(&format!(
                "{navigation}(B.price, 2, -1) <= {navigation}(A.price, 2, -1)"
            )),
            &mixed_case,
        )
        .await?;
        assert_plan_fragments(
            &mixed_case,
            &mixed_explain,
            &[
                &format!(
                    "physical_offsets=[__mr_expr_0={navigation}(price, 2, -1), __mr_expr_1={navigation}(price, 2, -1)]"
                ),
                "B: Incremental{vm:direct-expr}",
                &format!("{window}(route_confidence_events.price"),
                "__mr_prev_agg(__mr_expr_",
                "@A:Registers",
            ],
        );
        assert_eq!(
            mixed_explain.matches("BoundedWindowAggExec").count(),
            0,
            "{mixed_case} should absorb the shared {navigation} window into physical_offsets\n{mixed_explain}"
        );

        let volatile_query =
            route_query(&format!("{navigation}(A.price, 2, -1) >= price"));
        for (key, original, replacement) in [
            ("ordering", "    ORDER BY ord", "    ORDER BY random(), ord"),
            (
                "partition",
                "    PARTITION BY part",
                "    PARTITION BY floor(random() * 2)",
            ),
        ] {
            let volatile_case =
                format!("volatile {key} retains cross-symbol {navigation}");
            let volatile_explain = explain_text(
                &ctx,
                &volatile_query
                    .replacen("SELECT part, match_no", "SELECT match_no", 1)
                    .replacen("ORDER BY part, match_no", "ORDER BY match_no", 1)
                    .replacen(original, replacement, 1),
                &volatile_case,
            )
            .await?;
            assert_plan_fragments(
                &volatile_case,
                &volatile_explain,
                &["B: Deferred", "deferred_evaluator=[stateful]"],
            );
            assert!(
                !volatile_explain
                    .contains(&format!("{window}(route_confidence_events.price")),
                "{volatile_case} must not prepare a {window} input\n{volatile_explain}"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn nullable_static_shortcuts_use_sql_is_true_across_routes() -> TestResult<()> {
    const AND_QUERY: &str = r#"
SELECT matched_ord
FROM nullable_static_shortcut_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES FIRST(A.ord) AS matched_ord
    ONE ROW PER MATCH
    PATTERN (A)
    DEFINE A AS flag = TRUE AND COUNT(A.*) <= 10
)
ORDER BY matched_ord"#;
    const OR_QUERY: &str = r#"
SELECT matched_ord
FROM nullable_static_shortcut_events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES FIRST(A.ord) AS matched_ord
    ONE ROW PER MATCH
    PATTERN (A)
    DEFINE A AS flag = TRUE OR COUNT(A.*) > 10
)
ORDER BY matched_ord"#;

    let expected = sorted_rows(&["2"]);
    for route in [
        RouteConfig::Default,
        RouteConfig::NoStaticExtraction,
        RouteConfig::NoVmAgg,
        RouteConfig::NoManagedAggregates,
    ] {
        let ctx = setup_nullable_static_shortcut_context(route).await?;
        for (predicate, query, static_fragment, marker, aggregate) in [
            (
                "and",
                AND_QUERY,
                "static_predicate:and",
                "__mr_static_predicate_and_0",
                "and_bool",
            ),
            (
                "or",
                OR_QUERY,
                "static_predicate:or",
                "__mr_static_predicate_or_0",
                "or_bool",
            ),
        ] {
            let case_name = format!("nullable {predicate} shortcut {route:?}");
            let rows = run_query_lines_sorted(&ctx, query, &case_name).await?;
            assert_eq!(
                rows, expected,
                "{case_name} observed a true data bit beneath a null validity bit; \
                 the OR case must not bypass residual evaluation with AcceptFinal"
            );
            let explain = explain_text(&ctx, query, &case_name).await?;
            match route {
                RouteConfig::Default => assert_plan_fragments(
                    &case_name,
                    &explain,
                    &[
                        static_fragment,
                        "vm:direct-expr",
                        "@A:Registers",
                        marker,
                        aggregate,
                    ],
                ),
                RouteConfig::NoStaticExtraction => {
                    assert_plan_fragments(
                        &case_name,
                        &explain,
                        &["vm:direct-expr", "@A:Registers"],
                    );
                    assert!(
                        !explain.contains("static_predicate:"),
                        "{case_name} unexpectedly retained a static shortcut\n{explain}"
                    );
                }
                RouteConfig::NoVmAgg => assert_plan_fragments(
                    &case_name,
                    &explain,
                    &[static_fragment, "@A:Accumulator"],
                ),
                RouteConfig::NoManagedAggregates => assert_plan_fragments(
                    &case_name,
                    &explain,
                    &[
                        "deferred_evaluator=[stateful]",
                        "A: Deferred",
                        static_fragment,
                    ],
                ),
            }
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn hybrid_guards_preserve_nullable_negation() -> TestResult<()> {
    for route in [
        RouteConfig::Default,
        RouteConfig::NoStaticExtraction,
        RouteConfig::NoManagedAggregates,
    ] {
        for batch_size in [1, 8] {
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                1,
                route.match_recognize_config(),
            )
            .build()
            .await?;
            for predicate in ["NOT flag OR SUM(A.x) > 100", "NOT (flag AND SUM(A.x) = 0)"]
            {
                for flag in ["TRUE", "FALSE", "CAST(NULL AS BOOLEAN)"] {
                    let case = format!("{predicate}: {flag}, {route:?}/{batch_size}");
                    let query = format!(
                        "WITH input(ord, phase, x, flag) AS \
                         (VALUES (1, 'A', 0, TRUE), (2, 'B', 0, {flag})) \
                         SELECT first_ord, last_ord FROM input MATCH_RECOGNIZE (\
                         ORDER BY ord MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord \
                         ONE ROW PER MATCH PATTERN (A B) \
                         DEFINE A AS phase = 'A' AND \
                         COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1, \
                         B AS phase = 'B' AND ({predicate}))"
                    );
                    if route != RouteConfig::NoManagedAggregates && flag.contains("NULL")
                    {
                        let plan = explain_text(&ctx, &query, &case).await?;
                        assert_plan_fragments(&case, &plan, &["B: Hybrid"]);
                    }
                    let expected = if flag == "FALSE" { vec!["1 2"] } else { vec![] };
                    assert_eq!(
                        run_query_lines(&ctx, &query, &case).await?,
                        expected,
                        "{case}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn hybrid_guards_preserve_order_for_fallible_terms() -> TestResult<()> {
    for route in [
        RouteConfig::Default,
        RouteConfig::NoStaticExtraction,
        RouteConfig::NoVmAgg,
        RouteConfig::NoManagedAggregates,
    ] {
        let ctx = ConfidenceContextBuilder::new(8, 1, route.match_recognize_config())
            .build()
            .await?;
        for (values, predicate, divides_by_zero) in [
            ("(1,'A',0), (2,'B',1)", "10 / SUM(A.x) > 0 OR ord = 2", true),
            ("(1,'A',1), (2,'B',0)", "SUM(A.x) > 0 OR 10 / x > 0", false),
        ] {
            let case = format!("{predicate} via {route:?}");
            let query = format!(
                "WITH input(ord, phase, x) AS (VALUES {values}) \
                 SELECT ord FROM input MATCH_RECOGNIZE (\
                 ORDER BY ord ALL ROWS PER MATCH PATTERN (A B) \
                 DEFINE A AS phase = 'A' AND \
                 COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1, \
                 B AS {predicate}) ORDER BY ord"
            );
            let evaluator = if route == RouteConfig::NoManagedAggregates {
                "B: Deferred"
            } else {
                "B: Hybrid"
            };
            let plan = explain_text(&ctx, &query, &case).await?;
            assert_plan_fragments(&case, &plan, &[evaluator]);
            let rows = run_query_lines(&ctx, &query, &case).await;
            if divides_by_zero {
                let error = rows.expect_err(&case).to_string().to_ascii_lowercase();
                assert!(error.contains("divide by zero"), "{case}: {error}");
            } else {
                assert_eq!(rows?, ["1", "2"], "{case}");
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn sum_widening_preserves_types_nulls_and_bounds() -> TestResult<()> {
    let array = |values: [&str; 9], data_type: &DataType| {
        let strings = StringArray::from_iter(
            values.map(|value| (!value.is_empty()).then_some(value)),
        );
        datafusion::arrow::compute::cast(&strings, data_type)
    };
    // Each test_case lists two input pairs, then their independent widened totals.
    // Each pair ends with a NULL row; the third partition is all NULL.
    // NULL/false FILTER masks skip the second partition's non-NULL input pair.
    const INT32: &str =
        "2147483647 2147483647 -2147483648 -2147483648 4294967294 -4294967296";
    for (input_type, numbers) in [
        (DataType::Int8, "127 127 -128 -128 254 -256"),
        (DataType::Int16, "32767 32767 -32768 -32768 65534 -65536"),
        (DataType::Int32, INT32),
        (DataType::Int64, INT32),
        (DataType::UInt8, "255 7 1 0 262 1"),
        (DataType::UInt16, "65535 7 1 0 65542 1"),
        (DataType::UInt32, "4294967295 7 1 0 4294967302 1"),
        (
            DataType::UInt64,
            "9223372036854775808 7 1 0 9223372036854775815 1",
        ),
        (DataType::Float32, "1.5 0.5 -1.5 -0.5 2 -2"),
    ] {
        let numbers = numbers.split_ascii_whitespace().collect::<Vec<_>>();
        let [p, q, n, m, positive, negative]: [&str; 6] = numbers.try_into().unwrap();
        let output_type = match input_type {
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                DataType::UInt64
            }
            DataType::Float32 => DataType::Float64,
            _ => DataType::Int64,
        };
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("part", DataType::Int32, false),
                Field::new("ord", DataType::Int32, false),
                Field::new("value", input_type.clone(), true),
                Field::new("expected_running", output_type.clone(), true),
                Field::new("expected_filtered", output_type.clone(), true),
                Field::new("selected", DataType::Boolean, true),
            ])),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2, 2, 3, 3, 3])),
                Arc::new(Int32Array::from(vec![1, 2, 3, 1, 2, 3, 1, 2, 3])),
                array([p, q, "", n, m, "", "", "", ""], &input_type)?,
                array(
                    [p, positive, positive, n, negative, negative, "", "", ""],
                    &output_type,
                )?,
                array(
                    [p, positive, positive, "", "", "", "", "", ""],
                    &output_type,
                )?,
                array(
                    [
                        "true", "true", "true", "", "false", "true", "false", "", "true",
                    ],
                    &DataType::Boolean,
                )?,
            ],
        )?;
        const QUERY: &str = r#"
SELECT part, first_ord, last_ord, n, total FROM sum_widening_events
MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord, LAST(A.ord) AS last_ord,
        COUNT(*) AS n, SUM(A.value) AS total
    ONE ROW PER MATCH PATTERN (A{3})
    DEFINE A AS SUM(A.value) IS NOT DISTINCT FROM A.expected_running
)
ORDER BY part"#;
        for batch_size in [1, 8] {
            for route in [
                RouteConfig::Default,
                RouteConfig::NoVmAgg,
                RouteConfig::NoManagedAggregates,
            ] {
                let config = route.match_recognize_config();
                let ctx = ConfidenceContextBuilder::new(batch_size, 2, config)
                    .build()
                    .await?;
                ctx.register_batch("sum_widening_events", batch.clone())?;
                for filtered in [false, true] {
                    let case = format!(
                        "SUM {input_type:?}/{route:?}/{batch_size}, filtered={filtered}"
                    );
                    let query = if filtered {
                        QUERY
                            .replace(
                                "SUM(A.value)",
                                "SUM(A.value) FILTER (WHERE A.selected)",
                            )
                            .replace("A.expected_running", "A.expected_filtered")
                    } else {
                        QUERY.to_owned()
                    };
                    let totals = if filtered {
                        [positive, "NULL", "NULL"]
                    } else {
                        [positive, negative, "NULL"]
                    };
                    let expected = totals
                        .iter()
                        .enumerate()
                        .map(|(part, total)| format!("{} 1 3 3 {total}", part + 1))
                        .collect::<Vec<_>>();
                    let plan = explain_text(&ctx, &query, &case).await?;
                    let column = "sum_widening_events.value";
                    let arg = if filtered {
                        "__mr_expr_0".to_owned()
                    } else if input_type == output_type {
                        column.to_owned()
                    } else {
                        format!("CAST({column} AS {output_type})")
                    };
                    let fragment = match route {
                        RouteConfig::Default => format!("sum({arg})@A:Registers"),
                        RouteConfig::NoVmAgg => format!("sum({arg})@A:Accumulator"),
                        RouteConfig::NoManagedAggregates => "A: Deferred".to_owned(),
                        RouteConfig::NoStaticExtraction => unreachable!(),
                    };
                    assert_plan_fragments(&case, &plan, &[&fragment]);
                    assert_eq!(
                        ctx.sql(&query).await?.schema().field(4).data_type(),
                        &output_type,
                        "{case}"
                    );
                    assert_eq!(
                        run_query_lines(&ctx, &query, &case).await?,
                        expected,
                        "{case}"
                    );
                    if input_type == DataType::Int32
                        && route == RouteConfig::Default
                        && batch_size == 8
                    {
                        let query =
                            query.replace("SUM(A.value)", "SUM(CAST(A.value AS BIGINT))");
                        let case = format!("{case}, explicit widening");
                        let plan = explain_text(&ctx, &query, &case).await?;
                        assert_plan_fragments(&case, &plan, &[&fragment]);
                        assert_eq!(
                            run_query_lines(&ctx, &query, &case).await?,
                            expected,
                            "{case}"
                        );
                    }
                }
            }
        }
    }
    let ctx = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (selected, fails) in [(1, false), (65536, true)] {
        let query = format!(
            r#"
WITH input(ord, value) AS (VALUES (1, {selected}), (2, 1))
SELECT first_ord, last_ord FROM input
MATCH_RECOGNIZE (
    ORDER BY ord MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord
    ONE ROW PER MATCH PATTERN (A B)
    DEFINE A AS ord = 1,
        B AS ord = 2 AND SUM(CAST(A.value AS SMALLINT)) >= 1
)"#
        );
        let case = format!("narrow SUM cast, selected={selected}");
        let plan = explain_text(&ctx, &query, &case).await?;
        assert_plan_fragments(&case, &plan, &["B: Deferred"]);
        assert!(!plan.contains("sum(__mr_expr_"), "{case}\n{plan}");
        let result = run_query_lines(&ctx, &query, &case).await;
        if fails {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("cast"),
                "{case}"
            );
        } else {
            assert_eq!(result?, ["1 2"], "{case}");
        }
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): Arrow 59 Decimal display strips trailing scale zeros (fixed in Arrow 60 / DataFusion 56).
/*
#[tokio::test(flavor = "multi_thread")]
async fn nested_decimal_sum_prepares_safe_input_and_runs_lane() -> TestResult<()> {
    const QUERY: &str = r#"
WITH raw(part, ord, kind, price, discount) AS (
    VALUES (1,1,'A',100,0.10), (1,2,'A',50,0.20), (1,3,'B',0,0),
        (2,1,'A',-100,0.10), (2,2,'A',50,0.20), (2,3,'B',0,0),
        (3,1,'A',NULL,0.10), (3,2,'A',200,NULL), (3,3,'A',150,0.20), (3,4,'B',0,0)
), input AS (
    SELECT part, ord, kind, CAST(price AS DECIMAL(15,2)) AS price,
        CAST(discount AS DECIMAL(15,2)) AS discount FROM raw
)
SELECT part, first_ord, last_ord, n, total FROM input
MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord,
        COUNT(A.*) AS n, SUM(A.price * (1 - A.discount)) AS total
    ONE ROW PER MATCH PATTERN (A+ B)
    DEFINE A AS kind = 'A',
        B AS kind = 'B' AND SUM(A.price * (1 - A.discount)) > 100
)
ORDER BY part"#;
    for batch_size in [1, 8] {
        for route in [RouteConfig::Default, RouteConfig::NoManagedAggregates] {
            let case = format!("nested decimal SUM {route:?}/{batch_size}");
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                2,
                route.match_recognize_config(),
            )
            .build()
            .await?;
            let (rows, plan) = run_query_with_plan(&ctx, QUERY, &case).await?;
            assert_eq!(rows, ["1 1 3 2 130.0000", "3 1 4 3 120.0000"], "{case}");
            let explain = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                .indent(true)
                .to_string();
            if route == RouteConfig::Default {
                assert_plan_fragments(
                    &case,
                    &explain,
                    &[
                        "sum(__mr_expr_0)@A:Registers[Compact]",
                        "B: Incremental{vm:direct-expr}",
                    ],
                );
                assert!(
                    matcher_metric(plan.as_ref(), "route.scan.specialized") > 0,
                    "{explain}"
                );
                assert!(evaluator_read_counts(&plan)?.2 > 0, "{explain}");
            } else {
                assert_plan_fragments(&case, &explain, &["B: Deferred"]);
            }
        }
    }
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn aggregate_arithmetic_preserves_candidate_evaluation_scope() -> TestResult<()> {
    for route in [
        RouteConfig::Default,
        RouteConfig::NoVmAgg,
        RouteConfig::NoManagedAggregates,
    ] {
        for batch_size in [1, 8] {
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                1,
                route.match_recognize_config(),
            )
            .build()
            .await?;
            for (argument, rejected, valid, error_fragment) in [
                ("10 / A.den", "0", "2", "divide by zero"),
                ("10 % A.den", "0", "2", "divide by zero"),
                ("CAST(A.den AS BIGINT) + 1", "'bad'", "'2'", "cast"),
            ] {
                for (selected, fails) in [(valid, false), (rejected, true)] {
                    let case = format!("SUM({argument}), {route:?}/{batch_size}/{fails}");
                    let query = format!(
                        "WITH input(ord, kind, den) AS \
                         (VALUES (0, 'X', {rejected}), (1, 'A', {selected}), (2, 'B', {selected})) \
                         SELECT first_ord, last_ord FROM input MATCH_RECOGNIZE (\
                         ORDER BY ord MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord \
                         ONE ROW PER MATCH PATTERN (A B) \
                         DEFINE A AS kind = 'A', B AS kind = 'B' AND SUM({argument}) IS NOT NULL)"
                    );
                    let actual = run_query_lines(&ctx, &query, &case).await;
                    if fails {
                        let error =
                            actual.expect_err(&case).to_string().to_ascii_lowercase();
                        assert!(error.contains(error_fragment), "{case}: {error}");
                    } else {
                        assert_eq!(actual?, ["1 2"], "{case}");
                    }
                }
            }
        }
    }
    let ctx = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    // The additional preparation entry points must retain the same error scope.
    for function in ["AVG", "MIN", "MAX", "COUNT"] {
        for (selected, fails) in [(2, false), (0, true)] {
            let query = format!(
                "WITH input(ord, kind, den) AS \
                 (VALUES (0, 'X', 0), (1, 'A', {selected}), (2, 'B', {selected})) \
                 SELECT first_ord, last_ord FROM input MATCH_RECOGNIZE (\
                 ORDER BY ord MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord \
                 ONE ROW PER MATCH PATTERN (A B) DEFINE A AS kind = 'A', \
                 B AS kind = 'B' AND {function}(10 / A.den) > 0)"
            );
            let case = format!("{function} division, selected={selected}");
            let actual = run_query_lines(&ctx, &query, &case).await;
            if fails {
                let error = actual.expect_err(&case).to_string().to_ascii_lowercase();
                assert!(error.contains("divide by zero"), "{case}: {error}");
            } else {
                assert_eq!(actual?, ["1 2"], "{case}");
            }
        }
    }
    // Legal input coefficients whose product overflows i128 must stay Deferred:
    // an unmatched prefix is harmless, but the same selected values must fail.
    for (selected, fails) in [("1", false), ("99999999999999999999", true)] {
        let query = format!(
            "WITH raw(ord, kind, price) AS \
             (VALUES (0, 'X', '99999999999999999999'), (1, 'A', '{selected}'), (2, 'B', '1')), \
             input AS (SELECT ord, kind, CAST(price AS DECIMAL(20,0)) AS price, \
             CAST('9999999999999999999' AS DECIMAL(19,0)) AS factor FROM raw) \
             SELECT first_ord, last_ord FROM input MATCH_RECOGNIZE (\
             ORDER BY ord MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord \
             ONE ROW PER MATCH PATTERN (A B) DEFINE A AS kind = 'A', \
             B AS kind = 'B' AND SUM(A.price * A.factor) IS NOT NULL)"
        );
        let case = format!("unproved decimal product, selected={selected}");
        let plan = explain_text(&ctx, &query, &case).await?;
        assert_plan_fragments(&case, &plan, &["B: Deferred"]);
        assert!(!plan.contains("sum(__mr_expr_"), "{case}\n{plan}");
        let actual = run_query_lines(&ctx, &query, &case).await;
        if fails {
            let error = actual.expect_err(&case).to_string().to_ascii_lowercase();
            assert!(error.contains("overflow"), "{case}: {error}");
        } else {
            assert_eq!(actual?, ["1 2"], "{case}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn filtered_aggregate_preparation_preserves_masks_and_output_types()
-> TestResult<()> {
    const MASK_QUERY: &str = r#"
WITH raw_input(part, ord, value, selected) AS (
    VALUES (1, 1, 5, true), (1, 2, -9, false), (1, 3, NULL, true),
        (1, 4, 7, NULL), (1, 5, 3, true), (1, 6, -2, true), (1, 7, 4, true),
        (2, 1, NULL, true), (2, 2, -9, false), (2, 3, 4, NULL)
), input AS (
    SELECT part, ord, CAST(value AS INT) AS value, selected FROM raw_input
)
SELECT part, first_ord, last_ord, n, total FROM input
MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord, LAST(A.ord) AS last_ord,
        COUNT(*) AS n, SUM(A.value) FILTER (WHERE A.selected) AS total
    ONE ROW PER MATCH PATTERN (A+)
    DEFINE A AS COALESCE(SUM(A.value) FILTER (WHERE A.selected), 0) <= 8
)
ORDER BY part, first_ord"#;
    for batch_size in [1, 8] {
        for route in [
            RouteConfig::Default,
            RouteConfig::NoVmAgg,
            RouteConfig::NoManagedAggregates,
        ] {
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                1,
                route.match_recognize_config(),
            )
            .build()
            .await?;
            for (function, bound, expected, output_type) in [
                (
                    "sum",
                    "<= 8",
                    &["1 1 6 6 6", "1 7 7 1 4", "2 1 3 3 NULL"] as &[&str],
                    DataType::Int64,
                ),
                (
                    "count",
                    "<= 2",
                    &["1 1 5 5 2", "1 6 7 2 2", "2 1 3 3 0"],
                    DataType::Int64,
                ),
                (
                    "min",
                    ">= 0",
                    &["1 1 5 5 3", "1 7 7 1 4", "2 1 3 3 NULL"],
                    DataType::Int32,
                ),
                (
                    "max",
                    "<= 4",
                    &["1 2 7 6 4", "2 1 3 3 NULL"],
                    DataType::Int32,
                ),
            ] {
                let case = format!("filtered {function} {route:?}/{batch_size}");
                let mask_query = MASK_QUERY
                    .replace("SUM(", &format!("{function}("))
                    .replace("<= 8", bound);
                let plan = explain_text(&ctx, &mask_query, &case).await?;
                let route_fragment = match route {
                    RouteConfig::Default => {
                        format!("{function}(__mr_expr_0)@A:Registers[Compact]")
                    }
                    RouteConfig::NoVmAgg => {
                        format!("{function}(__mr_expr_0)@A:Accumulator")
                    }
                    RouteConfig::NoManagedAggregates => "A: Deferred".to_owned(),
                    RouteConfig::NoStaticExtraction => unreachable!(),
                };
                assert_plan_fragments(&case, &plan, &[&route_fragment]);
                assert_eq!(
                    run_query_lines(&ctx, &mask_query, &case).await?,
                    expected,
                    "{case}"
                );
                assert_eq!(
                    ctx.sql(&mask_query).await?.schema().field(4).data_type(),
                    &output_type,
                    "{case}",
                );
                if function == "count" {
                    for (argument, value_type, expected) in [
                        (
                            "COUNT(*)",
                            "INT",
                            &["1 1 4 4 2", "1 5 6 2 2", "1 7 7 1 1", "2 1 3 3 1"]
                                as &[&str],
                        ),
                        (
                            "COUNT(A.*)",
                            "INT",
                            &["1 1 4 4 2", "1 5 6 2 2", "1 7 7 1 1", "2 1 3 3 1"],
                        ),
                        ("COUNT(A.value)", "VARCHAR", expected),
                    ] {
                        let query = mask_query
                            .replace("count(A.value)", argument)
                            .replace("AS INT", &format!("AS {value_type}"));
                        let case = format!("{case}, {argument}/{value_type}");
                        let plan = explain_text(&ctx, &query, &case).await?;
                        assert_plan_fragments(&case, &plan, &[&route_fragment]);
                        assert_eq!(
                            run_query_lines(&ctx, &query, &case).await?,
                            expected,
                            "{case}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn filtered_aggregate_preparation_preserves_history_path_order() -> TestResult<()> {
    for batch_size in [1, 8] {
        for route in [
            RouteConfig::Default,
            RouteConfig::NoVmAgg,
            RouteConfig::NoManagedAggregates,
        ] {
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                1,
                route.match_recognize_config(),
            )
            .build()
            .await?;
            for function in ["sum", "count", "min", "max"] {
                let case = format!("filtered {function} {route:?}/{batch_size}");
                // Same branching structure as the 32-row history explosion. The
                // preferred path has one A, one B, then C through the partition end.
                let n = if route == RouteConfig::Default { 32 } else { 8 };
                let values = (1..=n)
                    .map(|ord| format!("({ord}, {})", 1 + (ord - 1) / 4))
                    .collect::<Vec<_>>()
                    .join(", ");
                let query = format!(
                    r#"
WITH input(ord, value) AS (VALUES {values})
SELECT mn, start_ord, b_ord, end_ord, a_rows, c_rows FROM input
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS mn, FIRST(A.ord) AS start_ord,
        FIRST(B.ord) AS b_ord, LAST(C.ord) AS end_ord,
        COUNT(A.*) AS a_rows, COUNT(C.*) AS c_rows
    ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
    PATTERN (PERMUTE(A, B) (C | C A)+)
    DEFINE A AS COUNT(A.value) >= 1,
        B AS {function}(A.value) FILTER (WHERE A.value >= 1) >= 1,
        C AS COUNT(A.value) >= 1
)
ORDER BY mn"#
                );
                // Check the route before executing: restoring the opaque aggregate
                // backend must fail this assertion without running exponential work.
                let plan = explain_text(&ctx, &query, &case).await?;
                // Prefix counts make A/C static; B owns the residual aggregate.
                let path_route = match route {
                    RouteConfig::Default => {
                        format!("{function}(__mr_expr_0)@A:Registers[Compact]")
                    }
                    RouteConfig::NoVmAgg => {
                        format!("{function}(__mr_expr_0)@A:Accumulator")
                    }
                    RouteConfig::NoManagedAggregates => "B: Deferred".to_owned(),
                    RouteConfig::NoStaticExtraction => unreachable!(),
                };
                assert_plan_fragments(&case, &plan, &[&path_route]);
                let expected = (1..=n - 2)
                    .map(|start| {
                        format!("{start} {start} {} {n} 1 {}", start + 1, n - start - 1)
                    })
                    .collect::<Vec<_>>();
                let (rows, plan) = run_query_with_plan(&ctx, &query, &case).await?;
                assert_eq!(rows, expected, "{case}");
                if route == RouteConfig::Default && batch_size == 8 {
                    assert!(
                        matcher_metric(plan.as_ref(), "route.tier.compact") > 0,
                        "{case}: compact tier did not run"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn unsafe_filtered_aggregate_expressions_keep_their_evaluation_scope()
-> TestResult<()> {
    for batch_size in [1, 8] {
        for route in [
            RouteConfig::Default,
            RouteConfig::NoVmAgg,
            RouteConfig::NoManagedAggregates,
        ] {
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                1,
                route.match_recognize_config(),
            )
            .build()
            .await?;
            for function in ["sum", "count", "min", "max"] {
                let case = format!("filtered {function} {route:?}/{batch_size}");
                // Unsafe expressions must keep their existing evaluation scope:
                // neither the unmatched X row nor the matched B row is an A input.
                for (case_index, (predicate, unused, target_type)) in [
                    (
                        "SUM(A.ord) FILTER (WHERE CAST(A.text AS BIGINT) > 0) >= 1",
                        "bad_b",
                        "Int64",
                    ),
                    (
                        "SUM(CAST(A.text AS BIGINT)) FILTER (WHERE A.kind = 'A') >= 1",
                        "bad_b",
                        "Int64",
                    ),
                    (
                        "SUM(CAST(A.text AS INT)) FILTER (WHERE A.kind = 'A') >= 1",
                        "bad_b",
                        "Int32",
                    ),
                    ("SUM(CAST(A.text AS INT)) >= 1", "bad_b", "Int32"),
                ]
                .into_iter()
                .enumerate()
                {
                    if matches!(function, "min" | "max")
                        && (batch_size != 8
                            || route != RouteConfig::Default
                            || case_index >= 2)
                    {
                        continue;
                    }
                    let predicate = predicate.replace("SUM(", &format!("{function}("));
                    for (selected, fails) in [("2", false), ("bad_a", true)] {
                        let query = format!(
                            r#"
WITH input(ord, kind, text) AS (
    VALUES (0, 'X', 'bad_x'), (1, 'A', '{selected}'), (2, 'B', '{unused}'))
SELECT first_ord, last_ord FROM input
MATCH_RECOGNIZE (
    ORDER BY ord MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord
    ONE ROW PER MATCH PATTERN (A B)
    DEFINE A AS kind = 'A', B AS kind = 'B' AND {predicate}
)"#
                        );
                        if route == RouteConfig::Default {
                            let plan = explain_text(&ctx, &query, &case).await?;
                            // B owns the demand for fallible A inputs. Keep them
                            // Deferred even though their aggregate family is managed.
                            assert_plan_fragments(&case, &plan, &["B: Deferred"]);
                            assert!(
                                !plan.contains(&format!("{function}(__mr_expr_")),
                                "{plan}"
                            );
                        }
                        let rows = run_query_lines(&ctx, &query, &case).await;
                        if fails {
                            let error = rows.unwrap_err().to_string();
                            assert!(
                                error.to_ascii_lowercase().contains("cast")
                                    && error.contains(selected)
                                    && error.contains(target_type),
                                "{case}: {predicate}, selected={selected}, unused={unused}, target={target_type}, error={error}",
                            );
                        } else {
                            let rows = rows.unwrap_or_else(|error| {
                                panic!("{case}: {predicate}, selected={selected}, unused={unused}: {error}")
                            });
                            assert_eq!(rows, ["1 2"], "{case}: {predicate}");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
