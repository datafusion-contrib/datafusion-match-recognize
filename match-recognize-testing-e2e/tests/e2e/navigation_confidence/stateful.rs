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

#[tokio::test(flavor = "multi_thread")]
async fn utf8_first_on_leading_symbol_uses_registers() -> TestResult<()> {
    let ctx = setup_context(1, 1).await?;
    let query = "
SELECT part, match_no, start_ord, end_ord, first_phase
FROM navigation_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        FIRST(A.phase) AS first_phase
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND FIRST(A.phase) = 'A',
        C AS phase = 'C'
)
ORDER BY part, match_no";

    let rows = run_query_lines(&ctx, query, "utf8 FIRST in DEFINE").await?;
    assert_eq!(
        rows,
        [
            "1 1 1 4 A",
            "1 2 5 8 A",
            "1 3 9 11 A",
            "2 1 1 3 A",
            "2 2 4 7 A",
        ]
    );

    let explain = explain_text(&ctx, query, "utf8 FIRST in DEFINE").await?;
    assert!(
        explain.contains("@A:Registers"),
        "leading-symbol Utf8 FIRST did not use Registers\n{explain}"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn mixed_register_and_accumulator_symbols_keep_results_coherent() -> TestResult<()>
{
    let ctx = setup_context(1, 1).await?;
    // In partition 1, the run starting at 5 fails MIN while its first B
    // is marked keep. The run starting at 9 fails FIRST while passing MIN.
    let query = "
WITH events AS (
    SELECT *, CASE WHEN ord IN (2, 6) THEN 'keep' ELSE 'drop' END AS b_gate
    FROM navigation_confidence_events
)
SELECT part, match_no, start_ord, end_ord, first_phase
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        FIRST(A.phase) AS first_phase
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND MIN(B.price) > 95,
        C AS phase = 'C' AND FIRST(B.b_gate) = 'keep'
)
ORDER BY part, match_no";

    let rows =
        run_query_lines(&ctx, query, "mixed register/accumulator aggregates").await?;
    assert_eq!(rows, ["1 1 1 4 A"]);

    let explain =
        explain_text(&ctx, query, "mixed register/accumulator aggregates").await?;
    for expected in [
        "B: Incremental",
        "C: Incremental",
        "@B:Registers",
        "@B:Accumulator",
    ] {
        assert!(
            explain.contains(expected),
            "mixed route is missing {expected}\n{explain}"
        );
    }

    Ok(())
}

fn match_aware_cases() -> &'static [NavCase] {
    &[
        NavCase {
            name: "cross_symbol_prev_interleaved",
            query: "
WITH t(id, v) AS (VALUES (1, 10), (2, 20), (3, 30), (4, 40), (5, 50))
SELECT id, cls, mn, pa FROM t
MATCH_RECOGNIZE (ORDER BY id
 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls, PREV(A.v) AS pa
 ALL ROWS PER MATCH PATTERN (A C A C B)
 DEFINE A AS v IN (10, 30), C AS v IN (20, 40), B AS PREV(A.v) = 20)
ORDER BY id",
            expected_rows: &[
                "1 A 1 NULL",
                "2 C 1 NULL",
                "3 A 1 20",
                "4 C 1 20",
                "5 B 1 20",
            ],
        },
        NavCase {
            name: "cross_symbol_prev_repeated",
            query: "
WITH t(id, v) AS (VALUES (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6))
SELECT id, cls, mn FROM t
MATCH_RECOGNIZE (ORDER BY id MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
 ALL ROWS PER MATCH PATTERN ((A B)+)
 DEFINE A AS v % 2 = 1, B AS PREV(A.v) IS NULL OR PREV(A.v) = v - 2)
ORDER BY id",
            expected_rows: &["1 A 1", "2 B 1", "3 A 1", "4 B 1", "5 A 1", "6 B 1"],
        },
        NavCase {
            name: "cross_symbol_prev_before_match",
            query: "
WITH t(id, v) AS (VALUES (1, 10), (2, 20), (3, 30), (4, 40))
SELECT id, cls, mn, pa FROM t
MATCH_RECOGNIZE (ORDER BY id
 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls, PREV(A.v) AS pa
 ALL ROWS PER MATCH PATTERN (A B)
 DEFINE A AS v = 30, B AS PREV(A.v) = 20)
ORDER BY id",
            expected_rows: &["3 A 1 20", "4 B 1 20"],
        },
        NavCase {
            name: "cross_symbol_prev_partition_boundary",
            query: "
WITH t(p, id, v) AS (VALUES (1, 1, 10), (1, 2, 20), (2, 3, 30), (2, 4, 40),
 (2, 5, 50))
SELECT p, id, cls, mn FROM t
MATCH_RECOGNIZE (PARTITION BY p ORDER BY id
 MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls
 ALL ROWS PER MATCH PATTERN (A B)
 DEFINE A AS v = 40, B AS PREV(A.v) = 30 AND PREV(A.v, 2) IS NULL)
ORDER BY p, id",
            expected_rows: &["2 4 A 1", "2 5 B 1"],
        },
        NavCase {
            name: "first_anchor_define",
            query: "
SELECT part, ord, phase, cls, match_no, seq_no, anchor_price
FROM navigation_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no,
        FIRST(A.price) AS anchor_price
    ALL ROWS PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND price >= FIRST(A.price) + 3,
        C AS phase = 'C'
)
ORDER BY part, match_no, seq_no, ord",
            expected_rows: &[
                "1 1 A A 1 1 100",
                "1 2 B B 1 2 100",
                "1 3 B B 1 3 100",
                "1 4 C C 1 4 100",
                "1 9 A A 2 1 120",
                "1 10 B B 2 2 120",
                "1 11 C C 2 3 120",
                "2 1 A A 1 1 80",
                "2 2 B B 1 2 80",
                "2 3 C C 1 3 80",
                "2 4 A A 2 1 90",
                "2 5 B B 2 2 90",
                "2 6 B B 2 3 90",
                "2 7 C C 2 4 90",
            ],
        },
        NavCase {
            name: "last_b_terminal_gate",
            query: "
SELECT part, start_ord, end_ord, last_b_price, c_price, b_rows, match_no
FROM navigation_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        LAST(B.price) AS last_b_price,
        FIRST(C.price) AS c_price,
        COUNT(B.*) AS b_rows,
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C' AND price >= LAST(B.price)
)
ORDER BY part, match_no",
            expected_rows: &[
                "1 1 4 107 108 2 1",
                "1 5 8 94 97 2 2",
                "2 1 3 83 85 1 1",
                "2 4 7 94 95 2 2",
            ],
        },
        NavCase {
            name: "classifier_prev_alternating",
            query: "
WITH t(p, id, v) AS (VALUES
    (1, 1, 1), (1, 2, 1), (1, 3, 2), (1, 4, 1), (1, 5, 10),
    (2, 1, 2), (2, 2, 1), (2, 3, 10), (2, 4, 1), (2, 5, 2), (2, 6, 1), (2, 7, 10)
)
SELECT p, id, cls, mn
FROM t
MATCH_RECOGNIZE (
    PARTITION BY p ORDER BY id
    MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
    ALL ROWS PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN ((A | B){2,5} C)
    DEFINE
        A AS v = 1 AND (PREV(CLASSIFIER()) IS NULL OR PREV(CLASSIFIER()) <> 'A'),
        B AS v = 2,
        C AS v = 10 AND PREV(CLASSIFIER()) = 'A'
)
ORDER BY p, id",
            expected_rows: &[
                "1 2 A 1", "1 3 B 1", "1 4 A 1", "1 5 C 1", "2 1 B 1", "2 2 A 1",
                "2 3 C 1", "2 4 A 2", "2 5 B 2", "2 6 A 2", "2 7 C 2",
            ],
        },
        NavCase {
            name: "classifier_first_last_default_and_physical",
            query: "
WITH t(p, id, v) AS (VALUES
    (1, 1, 0), (1, 2, 1), (1, 3, 2), (1, 4, 3),
    (2, 1, 2), (2, 2, 1), (2, 3, 3)
)
SELECT p, id, cls
FROM t
MATCH_RECOGNIZE (
    PARTITION BY p ORDER BY id
    MEASURES CLASSIFIER() AS cls
    ALL ROWS PER MATCH
    PATTERN ((A | B){2} C)
    DEFINE
        A AS v = 1 AND PREV(CLASSIFIER(), 1, 'START') IN ('START', 'B')
            AND PREV(CLASSIFIER(), 0) = 'A'
            AND LAST(CLASSIFIER()) = 'A',
        B AS v = 2 AND LOWER(PREV(CLASSIFIER(), 1, 'start')) IN ('start', 'a'),
        C AS v = 3 AND FIRST(CLASSIFIER()) = 'A' AND PREV(CLASSIFIER()) = 'B'
)
ORDER BY p, id",
            expected_rows: &["1 2 A", "1 3 B", "1 4 C"],
        },
        NavCase {
            name: "classifier_deep_prev_ambiguous_alternation",
            query: "
WITH t(id) AS (VALUES (0), (1), (2), (3))
SELECT id, cls FROM t
MATCH_RECOGNIZE (
    ORDER BY id
    MEASURES CLASSIFIER() AS cls
    ALL ROWS PER MATCH
    PATTERN (^ (A | B){3} C $)
    DEFINE
        A AS id < 3,
        B AS id < 3,
        C AS id = 3 AND PREV(CLASSIFIER(), 2) = 'B'
)
ORDER BY id",
            expected_rows: &["0 A", "1 B", "2 A", "3 C"],
        },
        NavCase {
            name: "classifier_prev_beyond_register_depth",
            query: "
WITH t(id) AS (VALUES (0),(1),(2),(3),(4),(5),(6),(7),(8),(9),(10),(11),(12),(13),(14),(15),(16),(17),(18),(19),(20),(21),(22),(23),(24),(25),(26),(27),(28),(29),(30),(31),(32))
SELECT id, cls FROM t
MATCH_RECOGNIZE (
    ORDER BY id
    MEASURES CLASSIFIER() AS cls
    ALL ROWS PER MATCH
    PATTERN (^ (A | B){32} C $)
    DEFINE
        A AS id < 32 AND id % 2 = 0,
        B AS id < 32 AND id % 2 = 1,
        C AS id = 32 AND PREV(CLASSIFIER(), 32) = 'A' AND PREV(CLASSIFIER(), 31) = 'B'
)
ORDER BY id",
            expected_rows: &[
                "0 A", "1 B", "2 A", "3 B", "4 A", "5 B", "6 A", "7 B",
                "8 A", "9 B", "10 A", "11 B", "12 A", "13 B", "14 A", "15 B",
                "16 A", "17 B", "18 A", "19 B", "20 A", "21 B", "22 A", "23 B",
                "24 A", "25 B", "26 A", "27 B", "28 A", "29 B", "30 A", "31 B",
                "32 C",
            ],
        },
    ]
}

#[tokio::test(flavor = "multi_thread")]
async fn candidate_navigation_matches_optional_routes_and_layouts() -> TestResult<()> {
    for mode in ["default", "deferred", "accumulator", "without-extraction"] {
        let extra_layouts: &[(usize, usize)] = if mode == "default" {
            &[(8192, 4), (1, 4), (3, 4), (4, 4), (7, 4)]
        } else {
            &[]
        };
        for (batch_size, partitions) in [(1, 1), (2, 4), (3, 2)]
            .into_iter()
            .chain(extra_layouts.iter().copied())
        {
            let mut config = MatchRecognizeConfig::default();
            match mode {
                "deferred" => config.diagnostics.disable_managed_aggregates = true,
                "accumulator" => {
                    config.diagnostics.disable_register_aggregate_backend = true
                }
                "without-extraction" => {
                    config.diagnostics.disable_static_extraction = true
                }
                _ => {}
            }
            let context = setup_with_config(batch_size, partitions, config).await?;
            // Static layout boundaries are covered by the shared suite. One input-
            // navigation witness pins Static dispatch under each optional mode.
            if (batch_size, partitions) == (2, 4) {
                let static_case = &nav_cases()[2];
                confidence::assert_static_query(
                    &context,
                    static_case.query,
                    static_case.expected_rows,
                    &format!("{} under {mode}", static_case.name),
                )
                .await?;
            }
            for case in match_aware_cases() {
                let cross_symbol_prev = matches!(
                    case.name,
                    "cross_symbol_prev_interleaved"
                        | "cross_symbol_prev_repeated"
                        | "cross_symbol_prev_before_match"
                );
                if extra_layouts.contains(&(batch_size, partitions)) && !cross_symbol_prev
                {
                    continue;
                }
                let rows = run_query_lines(&context, case.query, case.name).await?;
                assert_eq!(rows, case.expected_rows, "{} under {mode}", case.name);
                if cross_symbol_prev
                    && mode == "default"
                    && (batch_size, partitions) == (2, 4)
                {
                    let plan = explain_text(&context, case.query, case.name).await?;
                    for expected in [
                        "physical_offsets=[__mr_expr_0=PREV(v, 1)]",
                        "__mr_prev_agg(__mr_expr_",
                    ] {
                        assert!(
                            plan.contains(expected),
                            "{} missing {expected}\n{plan}",
                            case.name
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn prepared_candidate_navigation_retains_typed_expression_identity()
-> TestResult<()> {
    let test_case = match_recognize_test_utils::engines::test_cases::parse_test_case_file(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files/execution/synthetic/clause/metadata_navigation/metadata_navigation__prepared_identities__match_aware.slt"))?;
    let sql = &test_case
        .cases
        .iter()
        .find(|case| case.case_id == "EXS-META-053")
        .unwrap()
        .commands[0]
        .sql;
    let context = setup_context(1, 1).await?;
    assert!(
        explain_text(&context, sql, "prepared candidate identities")
            .await?
            .contains("B: Incremental{vm:direct-expr}")
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn classifier_navigation_uses_registers_direct_expr_and_lane_when_eligible()
-> TestResult<()> {
    let context = setup_context(1, 1).await?;

    let alternating = match_aware_cases()
        .iter()
        .find(|case| case.name == "classifier_prev_alternating")
        .expect("classifier_prev_alternating case");
    let plan = explain_text(&context, alternating.query, alternating.name).await?;
    for expected in [
        "A: Incremental{vm:direct-expr}",
        "C: Incremental{vm:direct-expr}",
        "Registers",
    ] {
        assert!(
            plan.contains(expected),
            "classifier_prev_alternating missing {expected}\n{plan}"
        );
    }
    assert!(
        !plan.contains("lane_scan=[generic:"),
        "classifier_prev_alternating rejected specialized lane scan\n{plan}"
    );
    assert!(
        !plan.contains("Deferred"),
        "classifier_prev_alternating fell back to Deferred\n{plan}"
    );
    let (rows, exec_plan) =
        confidence::run_query_with_plan(&context, alternating.query, alternating.name)
            .await?;
    assert_eq!(rows, alternating.expected_rows);
    assert!(
        confidence::matcher_metric(exec_plan.as_ref(), "route.scan.specialized") > 0,
        "classifier_prev_alternating did not execute specialized lane scan\n{plan}"
    );
    assert!(
        confidence::matcher_metric(exec_plan.as_ref(), "route.evaluator.direct_expr") > 0,
        "classifier_prev_alternating did not execute direct_expr\n{plan}"
    );
    assert_eq!(
        confidence::matcher_metric(exec_plan.as_ref(), "route.evaluator.fallback"),
        0,
        "classifier_prev_alternating fell back during evaluation\n{plan}"
    );

    let deep = match_aware_cases()
        .iter()
        .find(|case| case.name == "classifier_prev_beyond_register_depth")
        .expect("classifier_prev_beyond_register_depth case");
    let deep_plan = explain_text(&context, deep.query, deep.name).await?;
    for expected in ["C: Incremental{vm:direct-expr}", "Accumulator", "Registers"] {
        assert!(
            deep_plan.contains(expected),
            "classifier_prev_beyond_register_depth missing {expected}\n{deep_plan}"
        );
    }
    assert!(
        !deep_plan.contains("Deferred"),
        "classifier_prev_beyond_register_depth fell back to Deferred\n{deep_plan}"
    );

    // Arbitrary classifier expressions inside non-navigation aggregates stay Deferred.
    let deferred_sql = "
WITH t(id, v) AS (VALUES (1, 10), (2, 20))
SELECT id, cls FROM t
MATCH_RECOGNIZE (
    ORDER BY id
    MEASURES CLASSIFIER() AS cls
    ALL ROWS PER MATCH
    PATTERN (A B)
    DEFINE
        A AS v = 10,
        B AS v = 20 AND SUM(CASE WHEN CLASSIFIER() = 'A' THEN v ELSE 0 END) = 10
)";
    let deferred_plan =
        explain_text(&context, deferred_sql, "deferred classifier case").await?;
    assert!(
        deferred_plan.contains("B: Deferred"),
        "complex classifier aggregate should stay Deferred\n{deferred_plan}"
    );
    Ok(())
}
