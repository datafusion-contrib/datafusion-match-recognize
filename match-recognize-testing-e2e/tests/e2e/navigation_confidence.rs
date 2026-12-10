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

use crate::support::navigation as support;

mod stateful;
use support::*;

#[tokio::test(flavor = "multi_thread")]
async fn navigation_outputs_match_literals_across_execution_variants() -> TestResult<()> {
    for variant in execution_variants() {
        let ctx = setup_context(variant.batch_size, variant.target_partitions).await?;
        for case in nav_cases() {
            let label = format!("{} {}", case.name, variant.name);
            // These test_cases either have a total output order or return one row.
            // Sorting here would hide wrong match/sequence delivery order.
            let (rows, plan) =
                confidence::run_query_with_plan(&ctx, case.query, &label).await?;
            assert_eq!(rows, case.expected_rows, "{label}");
            if case.name == "downstream_first_last_respect_qualifying_nulls" {
                let display = datafusion::physical_plan::displayable(plan.as_ref())
                    .indent(true)
                    .to_string();
                assert!(
                    display.contains("AggregateExec"),
                    "{label}: expected downstream AggregateExec\n{display}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn prepared_expression_routes_and_window_phases() -> TestResult<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::{Expr, LogicalPlan};
    use datafusion_match_recognize::planning::MatchMetadataColumn;
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    use std::path::Path;

    let test_case = parse_test_case_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/clause/metadata_navigation/metadata_navigation__prepared_identities.slt",
    ))?;
    let sql_for = |id: &str| {
        test_case
            .cases
            .iter()
            .find(|case| case.case_id == id)
            .expect("owned prepared-expression case")
            .commands[0]
            .sql
            .as_str()
    };
    let ctx = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (id, markers) in [
        ("EXS-META-054", &["A: Static", "row_number()"][..]),
        ("EXS-META-056", &["A: Static", "AggregateExec:"][..]),
    ] {
        let plan = explain_text(&ctx, sql_for(id), id).await?;
        for marker in markers {
            assert!(plan.contains(marker), "{id} missing {marker}\n{plan}");
        }
    }

    let dataframe = ctx.sql(sql_for("EXS-META-055")).await?;
    let mut stages = Vec::new();
    dataframe.logical_plan().apply(|node| {
        match node {
            LogicalPlan::Window(window) => {
                for expr in &window.window_expr {
                    if let Expr::WindowFunction(window) = expr.clone().unalias() {
                        match window.fun.name() {
                            "sum" => stages.push("sum"),
                            "prev" => stages.push("prev"),
                            _ => {}
                        }
                    }
                }
            }
            LogicalPlan::Filter(filter)
                if filter.predicate.column_refs().iter().any(|column| {
                    column.name == MatchMetadataColumn::MatchSequenceNumber.as_ref()
                }) =>
            {
                stages.push("buffer")
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    // The root is visited first: SUM reads filtered rows, PREV retains its buffer.
    assert_eq!(stages, ["sum", "buffer", "prev"]);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn one_row_per_match_prev_next_multi_batch_multi_partition_preserves_order_and_state_names()
-> TestResult<()> {
    use std::collections::HashSet;

    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};

    const CREATE_TABLE: &str = "
CREATE TABLE nav_one_row_multibatch (
    ord INT,
    phase VARCHAR,
    price INT,
    tag VARCHAR
)";
    const INSERT_ROWS: &str = "
INSERT INTO nav_one_row_multibatch VALUES
    (1,  'H', 101, 'h1'),
    (2,  'H', 102, 'h2'),
    (3,  'A', 103, 'm1_a'),
    (4,  'B', 104, 'm1_b1'),
    (5,  'B', 105, 'm1_b2'),
    (6,  'B', 106, 'm1_b3'),
    (7,  'B', 107, 'm1_b4'),
    (8,  'B', 108, 'm1_b5'),
    (9,  'B', 109, 'm1_b6'),
    (10, 'C', 110, 'm1_c'),
    (11, 'H', 111, 'h3'),
    (12, 'H', 112, 'h4'),
    (13, 'A', 113, 'm2_a'),
    (14, 'B', 114, 'm2_b1'),
    (15, 'B', 115, 'm2_b2'),
    (16, 'B', 116, 'm2_b3'),
    (17, 'C', 117, 'm2_c'),
    (18, 'H', 118, 'h5'),
    (19, 'H', 119, 'h6'),
    (20, 'A', 120, 'm3_a'),
    (21, 'B', 121, 'm3_b1'),
    (22, 'B', 122, 'm3_b2'),
    (23, 'C', 123, 'm3_c')
";
    const QUERY: &str = "
SELECT
    match_no,
    prev_price,
    prev_tag,
    prev_a_halo_price,
    prev_b_price,
    next_price,
    next_tag,
    next_halo_price
FROM nav_one_row_multibatch
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        PREV(price, 1, -1) AS prev_price,
        PREV(tag, 2, 'none') AS prev_tag,
        PREV(A.price, 2, -1) AS prev_a_halo_price,
        PREV(B.price, 1, -1) AS prev_b_price,
        NEXT(price, 1, -1) AS next_price,
        NEXT(tag, 2, 'none') AS next_tag,
        NEXT(C.price, 2, -1) AS next_halo_price
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
)
ORDER BY match_no";
    const AGGREGATE_QUERY: &str = "
SELECT
    match_no,
    prev_price,
    prev_tag,
    prev_a_halo_price,
    prev_b_price,
    next_price,
    next_tag,
    next_halo_price
FROM nav_one_row_multibatch
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        PREV(price + 0, 1, -1) AS prev_price,
        PREV(CONCAT(tag, ''), 2, 'none') AS prev_tag,
        PREV(A.price + 0, 2, -1) AS prev_a_halo_price,
        PREV(B.price + 0, 1, -1) AS prev_b_price,
        NEXT(price + 0, 1, -1) AS next_price,
        NEXT(CONCAT(tag, ''), 2, 'none') AS next_tag,
        NEXT(C.price + 0, 2, -1) AS next_halo_price
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
)
ORDER BY match_no";
    const EXPECTED: &[&str] = &[
        "1 109 m1_b5 101 108 111 h4 112",
        "2 116 m2_b2 111 115 118 h6 119",
        "3 122 m3_b1 118 121 -1 none -1",
    ];

    for (batch_size, target_partitions, rounds) in [(1, 1, 1), (1, 4, 4), (2, 4, 4)] {
        let ctx = ConfidenceContextBuilder::new(
            batch_size,
            target_partitions,
            MatchRecognizeConfig::default(),
        )
        .with_table(ConfidenceTableSetup::new(
            "nav_one_row_multibatch",
            CREATE_TABLE,
            INSERT_ROWS,
        ))
        .build()
        .await?;

        for round in 0..rounds {
            let label = format!(
                "one_row_nav batch={batch_size} partitions={target_partitions} round={round}"
            );
            let (rows, plan) =
                support::confidence::run_query_with_plan(&ctx, QUERY, &label).await?;
            assert_eq!(rows, EXPECTED, "{label}");
            let mut direct_agg_modes = Vec::new();
            plan.apply(|node| {
                if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
                    direct_agg_modes.push(*aggregate.mode());
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            assert!(
                direct_agg_modes.is_empty(),
                "{label}: column-only PREV/NEXT ONE ROW should fold into native DirectEdge without AggregateExec, got {direct_agg_modes:?}"
            );

            if round == 0 && target_partitions > 1 {
                let agg_label = format!("{label} aggregate_fallback");
                let (agg_rows, agg_plan) = support::confidence::run_query_with_plan(
                    &ctx,
                    AGGREGATE_QUERY,
                    &agg_label,
                )
                .await?;
                assert_eq!(agg_rows, EXPECTED, "{agg_label}");
                let mut modes = Vec::new();
                let mut state_field_names = Vec::new();
                agg_plan.apply(|node| {
                    if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
                        modes.push(*aggregate.mode());
                        for aggr_expr in aggregate.aggr_expr() {
                            for field in aggr_expr.state_fields()? {
                                state_field_names.push(field.name().clone());
                            }
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;

                assert_eq!(
                    modes,
                    vec![AggregateMode::Single],
                    "{agg_label}: expected collapsed streaming single-partition aggregation"
                );
                let unique_names: HashSet<&str> =
                    state_field_names.iter().map(String::as_str).collect();
                assert_eq!(
                    unique_names.len(),
                    state_field_names.len(),
                    "{agg_label}: duplicate aggregate state columns: {state_field_names:?}"
                );
                assert_eq!(
                    state_field_names
                        .iter()
                        .filter(|name| name.ends_with("[ordering_0]"))
                        .count(),
                    7,
                    "{agg_label}: expected 7 distinct serialized ordering state fields: {state_field_names:?}"
                );
            }
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn define_fallible_null_prev_and_next_with_non_null_default() -> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(2, 1, MatchRecognizeConfig::default())
        .build()
        .await?;

    for (label, nav_fn, values, expected) in [
        ("prev_two_rows", "PREV", "(1, 1), (2, 1)", vec!["1"]),
        ("next_two_rows", "NEXT", "(1, 1), (2, 1)", vec!["2"]),
        ("prev_single_zero_row", "PREV", "(1, 0)", vec!["1"]),
        ("next_single_zero_row", "NEXT", "(1, 0)", vec!["1"]),
    ] {
        let sql = format!(
            "WITH input(ord, x) AS (VALUES {values})
             SELECT ord
             FROM input
             MATCH_RECOGNIZE (
                 ORDER BY ord
                 MEASURES FIRST(A.ord) AS ord
                 ONE ROW PER MATCH
                 PATTERN (A)
                 DEFINE A AS {nav_fn}(CASE WHEN 1 / x > 0 THEN NULL END, 1, 42) = 42
             )
             ORDER BY ord"
        );
        let rows = run_query_lines(&ctx, &sql, label).await?;
        assert_eq!(rows, expected, "{label}");
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn one_row_logical_offset_and_compound_multi_batch_multi_partition()
-> TestResult<()> {
    const CREATE_TABLE: &str = "
CREATE TABLE nav_offset_multibatch (
    ord INT,
    phase VARCHAR,
    price INT
)";
    const INSERT_ROWS: &str = "
INSERT INTO nav_offset_multibatch VALUES
    (1,  'H', 101),
    (2,  'A', 102),
    (3,  'B', 103),
    (4,  'B', 104),
    (5,  'B', 105),
    (6,  'C', 106),
    (7,  'H', 107),
    (8,  'A', 108),
    (9,  'B', 109),
    (10, 'B', 110),
    (11, 'C', 111),
    (12, 'H', 112),
    (13, 'A', 113),
    (14, 'B', 114),
    (15, 'C', 115)
";
    const QUERY: &str = "
SELECT
    match_no,
    fb1,
    lb1,
    pf_a,
    pf_b1,
    nl_c,
    nl_b1
FROM nav_offset_multibatch
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(B.price, 1) AS fb1,
        LAST(B.price, 1) AS lb1,
        PREV(FIRST(A.price), 1, -1) AS pf_a,
        PREV(FIRST(B.price, 1), 1, -1) AS pf_b1,
        NEXT(LAST(C.price), 1, -1) AS nl_c,
        NEXT(LAST(B.price, 1), 1, -1) AS nl_b1
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
)
ORDER BY match_no";
    const EXPECTED: &[&str] = &[
        "1 104 104 101 103 107 105",
        "2 110 109 107 109 112 110",
        "3 NULL NULL 112 -1 -1 -1",
    ];

    for (batch_size, target_partitions, rounds) in [(1, 1, 1), (1, 4, 4), (2, 4, 4)] {
        let ctx = ConfidenceContextBuilder::new(
            batch_size,
            target_partitions,
            MatchRecognizeConfig::default(),
        )
        .with_table(ConfidenceTableSetup::new(
            "nav_offset_multibatch",
            CREATE_TABLE,
            INSERT_ROWS,
        ))
        .build()
        .await?;

        for round in 0..rounds {
            let label = format!(
                "one_row_offset_compound batch={batch_size} partitions={target_partitions} round={round}"
            );
            let rows = run_query_lines(&ctx, QUERY, &label).await?;
            assert_eq!(rows, EXPECTED, "{label}");
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn one_row_cyclic_non_contiguous_logical_offset_and_compound() -> TestResult<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::aggregates::AggregateExec;

    const CREATE_TABLE: &str = "
CREATE TABLE nav_cyclic_offset (
    ord INT,
    phase VARCHAR,
    price INT
)";
    const INSERT_ROWS: &str = "
INSERT INTO nav_cyclic_offset VALUES
    (1,  'H', 100),
    (2,  'A', 101),
    (3,  'B', NULL),
    (4,  'C', 103),
    (5,  'A', 104),
    (6,  'B', 105),
    (7,  'C', 106),
    (8,  'A', 107),
    (9,  'B', 108),
    (10, 'C', 109),
    (11, 'H', 110),
    (12, 'A', 111),
    (13, 'B', 112),
    (14, 'C', 113)
";
    const QUERY: &str = "
SELECT
    match_no,
    fb0,
    fb1,
    fb2,
    fb3,
    la1,
    lc2,
    f4,
    l4,
    pfa0,
    pfb1,
    nfa0,
    nlc0,
    nlb1
FROM nav_cyclic_offset
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(B.price, 0) AS fb0,
        FIRST(B.price, 1) AS fb1,
        FIRST(B.price, 2) AS fb2,
        FIRST(B.price, 3) AS fb3,
        LAST(A.price, 1) AS la1,
        LAST(C.price, 2) AS lc2,
        FIRST(price, 4) AS f4,
        LAST(price, 4) AS l4,
        PREV(FIRST(A.price, 0), 1, -1) AS pfa0,
        PREV(FIRST(B.price, 1), 1, -1) AS pfb1,
        NEXT(FIRST(A.price, 0), 1, -1) AS nfa0,
        NEXT(LAST(C.price, 0), 1, -1) AS nlc0,
        NEXT(LAST(B.price, 1), 1, -1) AS nlb1
    ONE ROW PER MATCH
    PATTERN ((A B C)+)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
)
ORDER BY match_no";
    const EXPECTED: &[&str] = &[
        "1 NULL 105 108 NULL 104 103 105 105 100 104 NULL 110 106",
        "2 112 NULL NULL NULL NULL NULL NULL NULL 110 -1 112 -1 -1",
    ];

    for (batch_size, target_partitions) in [(1, 1), (1, 4), (2, 4), (16, 4)] {
        let ctx = ConfidenceContextBuilder::new(
            batch_size,
            target_partitions,
            MatchRecognizeConfig::default(),
        )
        .with_table(ConfidenceTableSetup::new(
            "nav_cyclic_offset",
            CREATE_TABLE,
            INSERT_ROWS,
        ))
        .build()
        .await?;

        let label =
            format!("one_row_cyclic batch={batch_size} partitions={target_partitions}");
        let (rows, plan) =
            support::confidence::run_query_with_plan(&ctx, QUERY, &label).await?;
        assert_eq!(rows, EXPECTED, "{label}");
        let mut agg_count = 0usize;
        plan.apply(|node| {
            if node.downcast_ref::<AggregateExec>().is_some() {
                agg_count += 1;
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(
            agg_count, 0,
            "{label}: cyclic ONE ROW logical-offset/compound should fold into DirectEdge without AggregateExec"
        );
    }

    Ok(())
}
