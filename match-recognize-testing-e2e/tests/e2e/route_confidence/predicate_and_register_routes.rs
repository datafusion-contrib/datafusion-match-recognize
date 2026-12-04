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

//! Direct, typed, physical-fallback, and register route confidence tests.

use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn mixed_aggregate_route_rejects_rows_on_the_typed_route() -> TestResult<()> {
    let case_id = "EXS-VME-PRED-001";
    let query = mixed_predicate_test_helper_sql(case_id)?;
    let base_guard = "COUNT(B.*) <= 2 AND COUNT(*) <= 3";
    let distinct_guard = "COUNT(DISTINCT B.x) <= 2";
    assert!(
        query.contains(base_guard) && query.contains(distinct_guard),
        "{case_id}: expected mixed count guards in fixture"
    );
    let context = ConfidenceContextBuilder::new(2, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    // Keep the fixture query and add three variants where only one guard rejects ord = 4
    // so neither Registers nor Accumulator can mask a broken sibling guard.
    for (variant, count_b, count_all, count_distinct) in [
        ("all_guards", 2, 3, 2),
        ("count_b_decisive", 2, 4, 3),
        ("count_all_decisive", 3, 3, 3),
        ("count_distinct_decisive", 3, 4, 2),
    ] {
        let sql = query
            .replace(
                base_guard,
                &format!("COUNT(B.*) <= {count_b} AND COUNT(*) <= {count_all}"),
            )
            .replace(
                distinct_guard,
                &format!("COUNT(DISTINCT B.x) <= {count_distinct}"),
            );
        let label = format!("{case_id} ({variant})");
        let (rows, plan) = run_query_with_plan(&context, &sql, &label).await?;
        assert_eq!(rows, ["1 3 2 3", "5 7 2 3"], "{label}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(
            &label,
            match_recognize_line(&analyze),
            &[
                "B: Incremental{vm:direct-expr}",
                "@B:Registers",
                "@B:Accumulator",
            ],
        );
        assert!(
            matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
            "{label}:\n{analyze}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn deep_predicate_sources_use_direct_expressions_without_reordering()
-> TestResult<()> {
    let context = ConfidenceContextBuilder::new(2, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (domain, a_backend, direct) in [
        ("BIGINT", "@A:Registers", true),
        ("REAL", "@A:Registers", false),
        ("DOUBLE", "@A:Registers", true),
        ("DECIMAL(38, 0)", "@A:Registers", true),
        ("DECIMAL(76, 0)", "@A:Accumulator", false),
    ] {
        let sql = mixed_predicate_test_helper_sql("EXS-VME-BUDGET-002")?
            .replace("DOUBLE", domain);
        let case = format!("deep_typed_add_{domain}");
        let (rows, plan) = run_query_with_plan(&context, &sql, &case).await?;
        assert_eq!(rows, ["1 1 3 2", "5 2 4 2", "6 1 3 2"], "{case}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(
            &case,
            &analyze,
            &[
                if direct {
                    "A: Incremental{vm:direct-expr}"
                } else {
                    "A: Incremental{vm:fallback:"
                },
                "B: Incremental{vm:direct-expr}",
                a_backend,
                "@B:Accumulator",
            ],
        );
        assert!(
            matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
            "{case}\n{analyze}"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
            !direct,
            "{analyze}"
        );
    }

    for (case, direct) in [("EXS-VME-FLOAT-003", false), ("EXS-VME-FLOAT-004", true)] {
        let sql = mixed_predicate_test_helper_sql(case)?;
        let (rows, plan) = run_query_with_plan(&context, &sql, case).await?;
        assert_eq!(rows, ["1 1 3", "2 1 3"], "{case}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(
            case,
            &analyze,
            &[if direct {
                "A: Incremental{vm:direct-expr}"
            } else {
                "A: Incremental{vm:fallback:"
            }],
        );
        assert!(matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0);
        assert_eq!(
            matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
            !direct,
            "{analyze}"
        );
    }

    let short_circuit = mixed_predicate_test_helper_sql("EXS-VME-BUDGET-003")?;
    let (rows, plan) =
        run_query_with_plan(&context, &short_circuit, "deep short circuit").await?;
    assert_eq!(rows, ["0"]);
    let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
        .indent(true)
        .to_string();
    assert_plan_fragments(
        "deep short circuit",
        &analyze,
        &["A: Incremental{vm:fallback:"],
    );
    assert!(
        matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
        "{analyze}"
    );

    let error_sql = mixed_predicate_test_helper_sql("EXS-VME-BUDGET-004")?;
    let plan = explain_text(&context, &error_sql, "deep evaluation error").await?;
    assert_plan_fragments(
        "deep evaluation error",
        &plan,
        &["A: Incremental{vm:fallback:"],
    );
    let error = run_query_lines(&context, &error_sql, "deep evaluation error")
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("MATCH_RECOGNIZE DEFINE \"A\"")
            && error.to_string().contains("Divide by zero"),
        "{error}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn predicate_budget_preserves_typed_and_physical_routes() -> TestResult<()> {
    let context = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (terms, has_accumulator, typed) in [
        (43, true, true),
        (57, true, true),
        (58, true, true),
        (85, true, true),
        (86, true, false),
        (86, false, false),
    ] {
        let case = format!("count_add_{terms}: accumulator={has_accumulator}");
        let distinct = if has_accumulator { "DISTINCT " } else { "" };
        // Retained arithmetic keeps the original node/work budget boundary.
        let predicate = (5..5 + terms)
            .map(|offset| format!("COUNT(A.x) + {offset} <> {offset}"))
            .collect::<Vec<_>>()
            .join(" AND ");
        let sql = format!(
            "WITH input(ord, x) AS (VALUES (0,CAST(NULL AS BIGINT)),(1,1),(2,2),(3,3),(4,4),(5,5))
                 SELECT first_ord, last_ord
                 FROM input MATCH_RECOGNIZE (
                     ORDER BY ord
                     MEASURES FIRST(A.ord) AS first_ord, LAST(B.ord) AS last_ord
                     ONE ROW PER MATCH PATTERN (A{{4}} B)
                     DEFINE A AS {predicate}, B AS COUNT({distinct}B.ord) >= 1
                 ) ORDER BY first_ord"
        );
        let (rows, plan) = run_query_with_plan(&context, &sql, &case).await?;
        assert_eq!(rows, ["1 5"], "{case}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let matcher = match_recognize_line(&analyze);
        assert_plan_fragments(
            &case,
            matcher,
            &[
                "@A:Registers",
                "B: Incremental{vm:direct-expr}",
                if has_accumulator {
                    "@B:Accumulator"
                } else {
                    "@B:Registers"
                },
            ],
        );
        assert_eq!(
            matcher.contains("A: Incremental{vm:direct-expr}"),
            typed,
            "{case}\n{analyze}"
        );
        for (name, expected) in [
            ("route.evaluator.direct_expr", true),
            ("route.evaluator.fallback", !typed),
        ] {
            assert_eq!(
                matcher_metric(plan.as_ref(), name) > 0,
                expected,
                "{case}: {name}\n{analyze}"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn direct_predicate_preserves_nested_boolean_ordering_and_nulls() -> TestResult<()>
{
    let sql = mixed_predicate_test_helper_sql("EXS-VME-BOOL-001")?;
    let mut config = MatchRecognizeConfig::default();
    // Keep Boolean ordering inside DEFINE to exercise its direct evaluation.
    config.diagnostics.disable_static_extraction = true;
    let context = ConfidenceContextBuilder::new(2, 1, config).build().await?;
    let case = "nested_boolean_ordering";
    let (rows, plan) = run_query_with_plan(&context, &sql, case).await?;
    assert_eq!(rows, ["1 1 2"]);
    let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
        .indent(true)
        .to_string();
    let matcher = match_recognize_line(&analyze);
    assert_plan_fragments(
        case,
        matcher,
        &[
            "A: Incremental{vm:direct-expr} [",
            "B: Incremental{vm:direct-expr}",
            "@A:Registers",
            "@B:Accumulator",
        ],
    );
    assert!(
        matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
        "{analyze}"
    );
    assert_eq!(
        matcher_metric(plan.as_ref(), "route.evaluator.fallback"),
        0,
        "{analyze}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn physical_fallback_preserves_nested_expression_errors() -> TestResult<()> {
    let sql = mixed_predicate_test_helper_sql("EXS-VME-BOOL-002")?;
    let context = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let case = "nested_expression_error";
    let explain = explain_text(&context, &sql, case).await?;
    assert_plan_fragments(
        case,
        &explain,
        &[
            "A: Incremental{vm:fallback:numeric-types} [",
            "B: Incremental{vm:direct-expr}",
            "@B:Accumulator",
        ],
    );
    let error = run_query_lines(&context, &sql, case)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.to_ascii_lowercase().contains("divide by zero"),
        "{case}: {error}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn integer_remainders_preserve_physical_nulls_and_short_circuits() -> TestResult<()>
{
    let case_id = "EXS-VME-INT-001";
    let sql = mixed_predicate_test_helper_sql(case_id)?;
    let context = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let (rows, plan) = run_query_with_plan(&context, &sql, case_id).await?;
    assert_eq!(rows, ["1 1 3 2", "2 1 3 1", "5 1 3 2", "6 1 3 0"]);
    let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
        .indent(true)
        .to_string();
    assert_plan_fragments(
        case_id,
        match_recognize_line(&analyze),
        &[
            "A: Incremental{vm:fallback:",
            "B: Incremental{vm:direct-expr}",
            "@A:Registers",
            "@B:Accumulator",
        ],
    );
    assert!(
        matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
        "{analyze}"
    );
    assert!(
        matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
        "{analyze}"
    );
    Ok(())
}

fn mixed_predicate_test_helper_sql(case_id: &str) -> TestResult<String> {
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/support/vm_edge_capabilities/vm_edge_capabilities__extended_mixed_predicates.slt",
    );
    let test_case = parse_test_case_file(&path)?;
    let case = test_case
        .cases
        .iter()
        .find(|case| case.case_id == case_id)
        .expect("owned mixed predicate test_case");
    assert_eq!(case.commands.len(), 1, "{case_id}");
    Ok(case.commands[0].sql.clone())
}

#[tokio::test(flavor = "multi_thread")]
async fn typed_strings_and_physical_ordering_preserve_aggregate_results() -> TestResult<()>
{
    let context = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (comparison, pattern, typed, expected) in [
        ("=", "'x'", true, &["1 1 6"][..]),
        (">=", "'x'", true, &["1 1 6", "2 1 6", "3 1 6"][..]),
        ("LIKE", "'x%'", true, &["1 1 6", "2 1 6"][..]),
        ("SIMILAR TO", "'x%'", false, &["1 1 6", "2 1 6"][..]),
    ] {
        // Admit the first B so the second B makes MIN and the comparison
        // decisive; the NULL-only partition must fail the second predicate.
        let sql = format!(
            "WITH pairs(part, first_txt, second_txt) AS (VALUES
                (1,'z','x'),(2,'z','xy'),(3,'z','y'),(4,'z','w'),(5,NULL,NULL)),
             input AS (
                SELECT part, ord, ord AS x,
                    CASE ord WHEN 1 THEN first_txt WHEN 2 THEN second_txt END AS txt
                FROM pairs CROSS JOIN (VALUES (1),(2),(3),(4),(5),(6)) AS seq(ord)
             )
         SELECT part, first_ord, last_ord
         FROM input MATCH_RECOGNIZE (
             PARTITION BY part ORDER BY ord
             MEASURES FIRST(B.ord) AS first_ord, LAST(A.ord) AS last_ord
             ONE ROW PER MATCH PATTERN (B{{2}} A{{4}})
             DEFINE B AS COUNT(B.*) = 1 OR MIN(B.txt) {comparison} {pattern},
                    A AS COUNT(A.x) % 5 <> 0
         ) ORDER BY part, first_ord"
        );
        let case = "nonprimitive_aggregate_results";
        let (rows, plan) = run_query_with_plan(&context, &sql, case).await?;
        assert_eq!(rows, expected, "{case}: {comparison}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let matcher = match_recognize_line(&analyze);
        assert_plan_fragments(
            case,
            matcher,
            &[
                "A: Incremental{vm:fallback:numeric-types}",
                "@A:Registers",
                "@B:Registers",
            ],
        );
        assert_eq!(
            matcher.contains("B: Incremental{vm:direct-expr}"),
            typed,
            "{comparison}\n{analyze}"
        );
        if !typed {
            assert_plan_fragments(case, matcher, &["B: Incremental{vm:fallback:"]);
        }
        assert_eq!(
            matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
            typed,
            "{analyze}"
        );
        assert!(
            matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
            "{analyze}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn direct_linear_sum_restarts_with_nullable_signed_values() -> TestResult<()> {
    let sql = "WITH samples(part,seq,qty) AS (VALUES
        (1,1,4),(1,2,NULL),(1,3,3),(1,4,2),(1,5,-1),(1,6,7),(1,7,NULL),
        (2,1,NULL),(2,2,9),(2,3,2),(2,4,-2))
        SELECT part, lo, hi, total, n FROM samples MATCH_RECOGNIZE (
          PARTITION BY part ORDER BY seq
          MEASURES FIRST(A.seq) AS lo, LAST(A.seq) AS hi, SUM(A.qty) AS total, COUNT(*) AS n
          ONE ROW PER MATCH PATTERN (A+) DEFINE A AS SUM(A.qty) <= 7
        ) ORDER BY part, lo";
    for batch_size in [1, 32] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 2, MatchRecognizeConfig::default())
                .build()
                .await?;
        let (rows, plan) = run_query_with_plan(&ctx, sql, "nullable SUM restart").await?;
        // Row 4 starts with a fresh sum after the first match rejected it.
        // Partition 2 begins with an unknown predicate and ends with a real zero.
        assert_eq!(
            rows,
            ["1 1 3 7 3", "1 4 5 1 2", "1 6 7 7 2", "2 3 4 0 2"],
            "batch size {batch_size}"
        );
        assert!(
            matcher_metric(plan.as_ref(), "route.scan.direct_linear") > 0,
            "batch size {batch_size}: direct linear scan did not run"
        );
        assert!(
            matcher_metric(plan.as_ref(), "route.scan.bound_input") > 0,
            "batch size {batch_size}: bound input scan did not run"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "output.winning_register_values"),
            4,
            "batch size {batch_size}: winning register values"
        );
    }
    Ok(())
}

#[tokio::test]
async fn compact_overlapping_windows_match_sql_across_batch_boundaries() -> TestResult<()>
{
    use datafusion::datasource::MemTable;
    use datafusion::prelude::col;

    let readings = RecordBatch::try_from_iter([
        (
            "seq",
            Arc::new(Int32Array::from_iter_values(1..=16)) as ArrayRef,
        ),
        (
            "reading",
            Arc::new(Int32Array::from_iter(
                (1..=16).map(|i| (i % 5 >= 2).then_some(i)),
            )),
        ),
    ])?;
    let sql = |with_match_number| {
        let (number, measure) = if with_match_number {
            ("mn", "MATCH_NUMBER() AS mn,")
        } else {
            // Every row starts one match, so its start ordinal is also its number.
            ("lo", "")
        };
        format!(
            "SELECT {number} AS mn, lo, hi, n FROM readings MATCH_RECOGNIZE (
            ORDER BY seq MEASURES {measure} FIRST(X.seq) AS lo,
                LAST(X.seq) AS hi, COUNT(X.reading) AS n
            ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
            PATTERN (X+) DEFINE X AS COUNT(X.reading) <= 2
        ) ORDER BY lo"
        )
    };
    // For each start, the greedy winner ends just before a third non-NULL
    // reading, or at partition end. The last two starts contain only NULLs.
    let oracle = "WITH counts AS (
        SELECT seq, COUNT(reading) OVER (ORDER BY seq ROWS UNBOUNDED PRECEDING) AS upto,
            COUNT(reading) OVER (ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior
        FROM readings
    ) SELECT a.seq, a.seq AS lo, MAX(b.seq), MAX(b.upto - a.prior)
      FROM counts a JOIN counts b ON b.seq >= a.seq AND b.upto - a.prior <= 2
      GROUP BY a.seq ORDER BY a.seq";
    for batch_size in [1, 32] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let batches = (0..readings.num_rows())
            .step_by(batch_size)
            .map(|i| readings.slice(i, batch_size.min(readings.num_rows() - i)))
            .collect();
        let table = MemTable::try_new(readings.schema(), vec![batches])?
            .with_sort_order(vec![vec![col("seq").sort(true, false)]]);
        ctx.register_table("readings", Arc::new(table))?;
        let expected = run_query_lines(&ctx, oracle, "overlapping prefix counts").await?;
        assert_eq!(expected.len(), readings.num_rows());
        for with_match_number in [false, true] {
            let (rows, plan) = run_query_with_plan(
                &ctx,
                &sql(with_match_number),
                "compact overlapping windows",
            )
            .await?;
            assert_eq!(
                rows, expected,
                "batch size {batch_size}, MATCH_NUMBER={with_match_number}"
            );
            assert_eq!(
                matcher_metric(plan.as_ref(), "output.compact_matches"),
                rows.len()
            );
            assert_eq!(matcher_metric(plan.as_ref(), "output.materializations"), 0);
            assert_eq!(
                matcher_metric(plan.as_ref(), "output.winning_register_values"),
                rows.len()
            );
            let batches = matcher_metric(plan.as_ref(), "input_batches");
            if batch_size == 1 {
                assert!(
                    batches > 1,
                    "expected several input batches, got {batches} with MATCH_NUMBER={with_match_number}"
                );
            } else {
                assert_eq!(
                    batches, 1,
                    "input batches with MATCH_NUMBER={with_match_number}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn compact_terminal_sibling_keeps_its_classifier_on_flush_and_at_eof()
-> TestResult<()> {
    use datafusion::datasource::MemTable;
    use datafusion::prelude::col;

    let batch = RecordBatch::try_from_iter([
        (
            "seq",
            Arc::new(Int32Array::from_iter_values(1..=11)) as ArrayRef,
        ),
        (
            "reading",
            Arc::new(Int32Array::from_iter(
                (1..=11).map(|i| (!matches!(i, 4 | 5 | 9)).then_some(i)),
            )),
        ),
    ])?;
    for batch_size in [1, 2, 3, 7, 8192] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let batches = (0..batch.num_rows())
            .step_by(batch_size)
            .map(|i| batch.slice(i, batch_size.min(batch.num_rows() - i)))
            .collect();
        let table = MemTable::try_new(batch.schema(), vec![batches])?
            .with_sort_order(vec![vec![col("seq").sort(true, false)]]);
        ctx.register_table("readings", Arc::new(table))?;
        for lookahead in [false, true] {
            let (condition, separator) = if lookahead {
                (
                    "AND NEXT(reading) IS NOT NULL",
                    "CASE WHEN reading IS NULL THEN 1 ELSE 0 END",
                )
            } else {
                ("", "0")
            };
            let sql = format!(
                "SELECT lo, last_running, closing FROM readings MATCH_RECOGNIZE (
                ORDER BY seq MEASURES FIRST(seq) AS lo, LAST(R.seq) AS last_running,
                    FIRST(Z.seq) AS closing
                ONE ROW PER MATCH PATTERN (R* Z) DEFINE R AS COUNT(R.*) <= 3 {condition}
            ) ORDER BY lo"
            );
            // Each NULL lookahead seals the preceding group. Inside a group,
            // three running rows and one closing row form a full match. A short
            // final group still assigns its last row to Z, even if R could take it.
            let oracle = format!("WITH groups AS (
                SELECT seq, SUM({separator}) OVER (ORDER BY seq) AS grp FROM readings
            ), numbered AS (
                SELECT seq, grp, FLOOR((ROW_NUMBER() OVER (PARTITION BY grp ORDER BY seq) - 1) / 4) AS chunk
                FROM groups
            ) SELECT MIN(seq), CASE WHEN COUNT(*) > 1 THEN MAX(seq) - 1 END, MAX(seq)
              FROM numbered GROUP BY grp, chunk ORDER BY MIN(seq)");
            let expected =
                run_query_lines(&ctx, &oracle, "ordered terminal groups").await?;
            let (rows, plan) =
                run_query_with_plan(&ctx, &sql, "compact terminal sibling").await?;
            assert_eq!(
                rows, expected,
                "batch size {batch_size}, lookahead={lookahead}"
            );
            assert_eq!(
                matcher_metric(plan.as_ref(), "output.compact_matches"),
                rows.len()
            );
            assert_eq!(matcher_metric(plan.as_ref(), "output.materializations"), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn winning_register_values_ignore_rejected_fourth_row_on_general() -> TestResult<()>
{
    let ctx = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for suffix in ["", ",(4,3)"] {
        let sql = format!(
            "WITH t(pos,v) AS (VALUES (1,CAST(2 AS BIGINT)),(2,2),(3,5){suffix})
             SELECT l_a, f_b, s_a, n_b, n FROM t MATCH_RECOGNIZE (
               ORDER BY pos MEASURES LAST(a.pos) AS l_a, FIRST(b.pos) AS f_b,
                   SUM(a.v) AS s_a, COUNT(b.v) AS n_b, COUNT(*) AS n
               ONE ROW PER MATCH PATTERN (^ (a | b)+)
               DEFINE a AS SUM(a.v) <= 4, b AS COUNT(b.v) <= 1
             )"
        );
        let (rows, plan) = run_query_with_plan(&ctx, &sql, "competing winners").await?;
        // The fourth row is rejected after mutating a speculative B count.
        // The elected path remains A, A, B in both inputs.
        assert_eq!(rows, ["2 3 4 1 3"], "{suffix}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        assert!(analyze.contains("COUNT(b.v):DirectRegister"), "{analyze}");
        assert!(
            matcher_metric(plan.as_ref(), "route.scan.generic") > 0,
            "{analyze}"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "output.winning_register_values"),
            0,
            "{analyze}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn winning_register_values_match_only_the_elected_symbol_and_column()
-> TestResult<()> {
    let sql = "WITH t(pos,w,i) AS (VALUES
            (1,CAST(2 AS INT),10),(2,NULL,NULL),(3,9,7),(4,3,4),(5,8,8))
        SELECT total, item_count, rest_weight FROM t MATCH_RECOGNIZE (
            ORDER BY pos MEASURES SUM(X.w) AS total, COUNT(X.i) AS item_count,
                SUM(REST.w) AS rest_weight
            ONE ROW PER MATCH PATTERN ((X | {- REST -})+)
            DEFINE X AS SUM(X.w) <= 5
        )";
    for batch_size in [1, 8192] {
        let ctx =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        let (rows, plan) = run_query_with_plan(&ctx, sql, "excluded rest").await?;
        // Rows 1, 2 and 4 belong to X. Only its SUM(w) can use the DEFINE register.
        assert_eq!(rows, ["5 2 17"], "batch size {batch_size}");
        assert_eq!(
            matcher_metric(plan.as_ref(), "output.winning_register_values"),
            1,
            "batch size {batch_size}: winning register values"
        );
    }
    Ok(())
}

#[tokio::test]
async fn ordered_register_choices_keep_first_accept_and_drop_excluded_rows()
-> TestResult<()> {
    let sql = "WITH input(ord, score) AS (VALUES
        (1,2),(2,3),(3,9),(4,0),(5,5),(6,9),(7,NULL))
        SELECT ord, cls FROM input MATCH_RECOGNIZE (
          ORDER BY ord MEASURES CLASSIFIER() AS cls ALL ROWS PER MATCH
          PATTERN ((P | Q | {- R -})+)
          DEFINE P AS SUM(P.score) <= 5, Q AS COUNT(Q.*) <= 2
        ) ORDER BY ord";
    let ctx = ConfidenceContextBuilder::new(1, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    let (rows, plan) = run_query_with_plan(&ctx, sql, "ordered register choices").await?;
    assert_eq!(rows, ["1 P", "2 P", "3 Q", "4 P", "5 Q", "7 P"]);
    assert!(
        matcher_metric(plan.as_ref(), "route.scan.specialized") > 0,
        "specialized scan did not run"
    );
    assert_eq!(
        matcher_metric(plan.as_ref(), "route.scan.generic"),
        0,
        "generic scan ran"
    );
    Ok(())
}

#[tokio::test]
async fn lone_static_continuations_preserve_rows_and_the_anchor_on_resume()
-> TestResult<()> {
    let sql = "WITH input(ord, phase, score) AS (VALUES
        (1,'open',2),(2,'tick',101),(3,'tick',NULL),(4,'close',4),
        (5,'open',9),(6,'tick',12),(7,'close',1),(8,'open',5),(9,'close',5))
        SELECT ord, cls FROM input MATCH_RECOGNIZE (
          ORDER BY ord MEASURES CLASSIFIER() AS cls ALL ROWS PER MATCH
          PATTERN (S P* E) DEFINE
            S AS phase = 'open', P AS phase <> 'close',
            E AS phase = 'close' AND E.score >= FIRST(S.score)
        ) ORDER BY ord";
    let ctx = ConfidenceContextBuilder::new(1, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    let (rows, plan) =
        run_query_with_plan(&ctx, sql, "lone static continuations").await?;
    assert_eq!(rows, ["1 S", "2 P", "3 P", "4 E", "8 S", "9 E"]);
    let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(!analyze.contains("StoreFirst"), "{analyze}");
    assert!(
        matcher_metric(plan.as_ref(), "route.scan.specialized") > 0,
        "{analyze}"
    );
    assert_eq!(
        matcher_metric(plan.as_ref(), "route.scan.generic"),
        0,
        "{analyze}"
    );
    assert!(analyze.contains("+DirectPredicateExpr"), "{analyze}");
    Ok(())
}

#[tokio::test]
async fn optional_prefix_keeps_first_on_its_observed_symbol() -> TestResult<()> {
    let sql = "WITH input(ord, kind, value) AS (VALUES
        (1,'p',99),(2,'s',2),(3,'e',2),(4,'s',3),(5,'e',3))
        SELECT ord, cls FROM input MATCH_RECOGNIZE (
            ORDER BY ord MEASURES CLASSIFIER() AS cls ALL ROWS PER MATCH
            PATTERN (P? S E) DEFINE P AS kind = 'p', S AS kind = 's',
            E AS kind = 'e' AND E.value = FIRST(S.value)
        ) ORDER BY ord";
    let ctx = ConfidenceContextBuilder::new(1, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    let (rows, plan) = run_query_with_plan(&ctx, sql, "optional prefix FIRST").await?;
    assert_eq!(rows, ["1 P", "2 S", "3 E", "4 S", "5 E"]);
    let display = DisplayableExecutionPlan::new(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(display.contains("StoreFirst"), "{display}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn lane_typed_strings_read_full_rows_across_batches() -> TestResult<()> {
    use datafusion::datasource::MemTable;
    use datafusion::prelude::col;

    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_static_extraction = true;
    let context = ConfidenceContextBuilder::new(2, 1, config).build().await?;
    let input = RecordBatch::try_from_iter([
        (
            "ord",
            Arc::new(Int32Array::from_iter_values(1..=6)) as ArrayRef,
        ),
        (
            "txt",
            Arc::new(StringArray::from(vec!["x", "x", "x", "x", "w", "x"])) as ArrayRef,
        ),
    ])?;
    let batches = (0..input.num_rows())
        .step_by(2)
        .map(|start| input.slice(start, 2))
        .collect();
    let table = MemTable::try_new(input.schema(), vec![batches])?
        .with_sort_order(vec![vec![col("ord").sort(true, false)]]);
    context.register_table("input", Arc::new(table))?;
    let sql = "
        SELECT s, e, n FROM input MATCH_RECOGNIZE (
            ORDER BY ord
            MEASURES FIRST(ord) AS s, LAST(ord) AS e, COUNT(*) AS n
            ONE ROW PER MATCH PATTERN (A+)
            DEFINE A AS COUNT(A.*) <= 3 AND txt = 'x'
        )";
    let case = "lane_typed_strings";
    let (rows, plan) = run_query_with_plan(&context, sql, case).await?;
    assert_eq!(rows, ["1 3 3", "4 4 1", "6 6 1"]);
    let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(!analyze.contains("SortExec:"), "{analyze}");
    assert!(
        matcher_metric(plan.as_ref(), "input_batches") >= 3,
        "{analyze}"
    );
    let matcher = match_recognize_line(&analyze);
    assert_plan_fragments(
        case,
        matcher,
        &["A: Incremental{vm:direct-expr}", "@A:Registers"],
    );
    assert!(!matcher.contains("lane_scan=[generic:"), "{analyze}");
    assert!(
        matcher_metric(plan.as_ref(), "route.scan.specialized") > 0,
        "{analyze}"
    );
    assert!(
        matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
        "{analyze}"
    );
    assert_eq!(
        matcher_metric(plan.as_ref(), "route.evaluator.fallback"),
        0,
        "{analyze}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn route_plans_select_static_register_and_accumulator_strategies() -> TestResult<()>
{
    let cases = route_cases();
    let plan_ctx = setup_context(2, 4, RouteConfig::Default).await?;
    for case in cases {
        let explain =
            explain_text(&plan_ctx, &route_query(case.define_b), case.name).await?;
        assert_plan_fragments(case.name, &explain, case.expected_plan_fragments);
    }

    let accumulator_plan_ctx = setup_context(2, 4, RouteConfig::NoVmAgg).await?;
    for (ctx, case_name, define_b, backend_fragment, forbidden_fragment) in [
        (
            &accumulator_plan_ctx,
            "incremental_count_accumulator_backend",
            INCREMENTAL_VM_DEFINE,
            "__mr_managed_agg_0=count(route_confidence_events.price)@B:Accumulator",
            Some((
                "register_writers=[",
                "accumulator aggregate route should not render register writers",
            )),
        ),
        (
            &accumulator_plan_ctx,
            "boolean_accumulator_backend",
            "phase = 'B' AND BOOL_AND(B.flag)",
            "bool_and(route_confidence_events.flag)@B:Accumulator",
            None,
        ),
        (
            &plan_ctx,
            "heterogeneous_signed_width_register_backend",
            "phase = 'B' AND SUM(B.qty) >= B.qty",
            "sum(CAST(route_confidence_events.qty AS Int64))@B:Registers",
            None,
        ),
    ] {
        let explain = explain_text(ctx, &route_query(define_b), case_name).await?;
        assert_plan_fragments(
            case_name,
            &explain,
            &[
                "MatchRecognizePatternExec",
                "B: Incremental{vm:direct-expr}",
                backend_fragment,
            ],
        );
        if let Some((forbidden, reason)) = forbidden_fragment {
            assert!(
                !match_recognize_line(&explain).contains(forbidden),
                "{reason}\n{explain}"
            );
        }
    }

    let deferred_plan_ctx = setup_context(2, 4, RouteConfig::NoManagedAggregates).await?;
    for (case_name, define_b) in [
        (
            "incremental_count_deferred_evaluator",
            INCREMENTAL_VM_DEFINE,
        ),
        (
            "incremental_sum_deferred_evaluator",
            "phase = 'B' AND SUM(B.qty) >= 1",
        ),
    ] {
        let deferred_explain =
            explain_text(&deferred_plan_ctx, &route_query(define_b), case_name).await?;
        assert_plan_fragments(
            case_name,
            &deferred_explain,
            &[
                "MatchRecognizePatternExec",
                "B: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        );
        assert!(
            !match_recognize_line(&deferred_explain).contains("__mr_managed_agg_"),
            "disabled managed extraction left a managed placeholder in {case_name}\n{deferred_explain}"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn aggregate_free_metadata_predicates_select_direct_expressions() -> TestResult<()>
{
    let default_ctx = setup_context(2, 4, RouteConfig::Default).await?;
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_compact_paths = true;
    let noncompact_ctx = ConfidenceContextBuilder::new(2, 4, config)
        .with_table(ConfidenceTableSetup::new(
            "route confidence",
            CREATE_ROUTE_TABLE,
            INSERT_ROUTE_EVENTS,
        ))
        .build()
        .await?;
    for (route_name, ctx) in [
        ("default compact route", &default_ctx),
        ("noncompact control", &noncompact_ctx),
    ] {
        let case_name = format!("aggregate-free metadata, {route_name}");
        let query = route_query(
            "phase = 'B' AND MATCH_SEQUENCE_NUMBER() >= 2 AND MATCH_NUMBER() >= 1",
        );
        let rows = run_query_lines_sorted(ctx, &query, &case_name).await?;
        assert_eq!(rows, expected_route_rows(), "{case_name}");

        let explain = explain_text(ctx, &query, &case_name).await?;
        assert_plan_fragments(
            &case_name,
            &explain,
            &[
                "MatchRecognizePatternExec",
                "B: Incremental{vm:direct-expr}",
            ],
        );
        let matcher = match_recognize_line(&explain);
        for state_fragment in [":Registers", ":Accumulator", "register_writers=["] {
            assert!(
                !matcher.contains(state_fragment),
                "{case_name} unexpectedly retained state fragment {state_fragment}\n{explain}"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn bounded_sum_with_match_number_uses_direct_expression() -> TestResult<()> {
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files");
    let setup = parse_test_case_file(
        &root.join("shared/setup/synthetic_agg_match_aware_matrix.slt.part"),
    )?;
    let test_case = parse_test_case_file(&root.join(
        "explain/synthetic/clause/aggregates_tiers/aggregates_tiers__match_aware_routes_034_046.slt",
    ))?;
    let case_id = "XPS-AGG-041";
    let case = test_case
        .cases
        .iter()
        .find(|case| case.case_id == case_id)
        .expect("bounded sum with match number test_case");
    assert_eq!(case.commands.len(), 1, "{case_id}");

    let context = ConfidenceContextBuilder::new(2, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    for command in setup.unowned_commands {
        run_statement(&context, &command.sql, case_id).await?;
    }
    let plan = run_query_lines(&context, &case.commands[0].sql, case_id)
        .await?
        .join("\n");
    assert_plan_fragments(
        case_id,
        &plan,
        &["B: Incremental{vm:direct-expr}", "@B:Registers"],
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn batch_boundary_test_cases_execute_deferred_and_hybrid() -> TestResult<()> {
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    use std::path::Path;

    let test_case = parse_test_case_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/clause/define/define__deferred_hybrid_batch_boundaries__exs_def_100_exs_def_108__match_aware.slt",
    ))?;
    let context = ConfidenceContextBuilder::new(8192, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    for command in test_case.unowned_commands {
        run_statement(&context, &command.sql, "batch boundary setup").await?;
    }

    for (case_id, hybrid) in [("EXS-DEF-101", false), ("EXS-DEF-102", true)] {
        let case = test_case
            .cases
            .iter()
            .find(|case| case.case_id == case_id)
            .expect("batch boundary test_case");
        let [command] = case.commands.as_slice() else {
            panic!("{case_id}: expected one query");
        };
        let (_, plan) = run_query_with_plan(&context, &command.sql, case_id).await?;
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let matcher = match_recognize_line(&analyze);
        assert_plan_fragments(case_id, matcher, &["B: Deferred"]);
        assert!(
            matcher_metric(plan.as_ref(), "input_batches") >= 4,
            "{case_id}: expected at least four matcher input batches\n{analyze}"
        );
        assert!(
            matcher_metric(plan.as_ref(), "deferred_requests") > 0,
            "{case_id}\n{analyze}"
        );
        if hybrid {
            assert_plan_fragments(case_id, matcher, &["C: Hybrid"]);
            assert!(
                matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
                "{case_id}\n{analyze}"
            );
        }
    }
    Ok(())
}
