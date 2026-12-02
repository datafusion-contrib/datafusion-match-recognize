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

use datafusion_match_recognize::MatchRecognizeConfig;
use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
use std::path::Path;

use crate::support::confidence;

#[allow(unused_imports)]
use confidence::{
    ConfidenceContextBuilder, TestResult, assert_physical_cache, assert_plan_fragments,
    domain_context as context, match_recognize_line, matcher_metric,
    run_query_lines_sorted, run_query_with_plan, sorted_rows,
};

const BINARY_WIDTHS: [usize; 6] = [1, 8, 9, 16, 17, 32];

#[tokio::test(flavor = "multi_thread")]
async fn physical_fallback_cache_preserves_null_fixed_binary_widths() -> TestResult<()> {
    let cached = context(false).await?;
    let mut config = MatchRecognizeConfig::default();
    config.limits.single_row_array_cache_max_entries = 0;
    let uncached = ConfidenceContextBuilder::new(2, 2, config).build().await?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/support/vm_edge_capabilities/vm_edge_capabilities__fixed_binary_domains.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    for case_id in ["EXS-VME-FBIN-029", "EXS-VME-FBIN-030"] {
        let query = test_cases.case_query(case_id)?;
        assert_physical_cache(
            &cached,
            &uncached,
            query,
            &["1 2"],
            &[
                "B: Incremental",
                "@A:Accumulator",
                "lane_scan=[generic:evaluator]",
            ],
            case_id,
        )
        .await?;
    }
    Ok(())
}

fn bytes_literal(bytes: &[u8]) -> String {
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("X'{hex}'")
}

fn binary_literal(bytes: &[u8]) -> String {
    format!(
        "arrow_cast({}, 'FixedSizeBinary({})')",
        bytes_literal(bytes),
        bytes.len()
    )
}

fn ordered_keys(width: usize) -> [String; 5] {
    let zero = vec![0; width];
    let mut low = zero.clone();
    low[0] = 0x7f;
    let mut middle = zero.clone();
    middle[0] = 0x80;
    let mut next = middle.clone();
    next[width - 1] |= 1;
    [zero, low, middle, next, vec![0xff; width]].map(|bytes| bytes_literal(&bytes))
}

fn navigation_query(width: usize, include_arithmetic: bool) -> String {
    let [zero, low, middle, next, high] = ordered_keys(width);
    let default = binary_literal(&vec![0; width]);
    let arithmetic = if include_arithmetic {
        "AND ord + COUNT(A.*) > 3"
    } else {
        ""
    };
    format!(
        r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,{zero}),(1,2,0,{low}),(1,3,0,{middle}),(1,4,1,{next}),
           (2,1,0,{middle}),(2,2,0,{low}),(2,3,0,{zero}),(2,4,1,{next}),
           (3,1,0,{zero}),(3,2,0,{low}),(3,3,0,{next}),(3,4,1,{middle}),
           (4,1,0,{zero}),(4,2,0,{low}),(4,3,0,{middle}),(4,4,1,{high}),
           (5,1,0,{zero}),(5,2,0,{high}),(5,3,0,{low}),(5,4,1,{high})
), src AS (
    SELECT part, ord, phase, arrow_cast(value, 'FixedSizeBinary({width})') AS value FROM raw
)
SELECT part, match_no, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A{{3}} B)
    DEFINE A AS phase = 0,
        B AS phase = 1 AND value > MIN(A.value) AND value >= MAX(A.value)
             AND value > FIRST(A.value) AND value > LAST(A.value)
             AND value != MIN(A.value) AND MIN(A.value) < value
             AND FIRST(A.value) <= MAX(A.value)
             AND PREV(A.value, 2, {default}) = FIRST(A.value)
             AND PREV(A.value, 0, {default}) = LAST(A.value)
             {arithmetic}
) ORDER BY part, match_no"#
    )
}

fn null_and_default_query(width: usize) -> String {
    let [zero, low, middle, _, high] = ordered_keys(width);
    let default = binary_literal(&vec![0; width]);
    format!(
        r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,{low}),(1,2,0,NULL),(1,3,0,{middle}),(1,4,1,{high}),
           (2,1,0,NULL),(2,2,0,{low}),(2,3,0,{middle}),(2,4,1,{high}),
           (3,1,0,{low}),(3,2,1,{high}),
           (4,1,1,{high}),
           (5,1,0,NULL),(5,2,0,NULL),(5,3,1,{high}),
           (6,1,0,{zero}),(6,2,1,{high})
), src AS (
    SELECT part, ord, phase, arrow_cast(value, 'FixedSizeBinary({width})') AS value FROM raw
)
SELECT part, match_no, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A* B)
    DEFINE A AS phase = 0,
        B AS phase = 1 AND (
            (part = 1 AND PREV(A.value, 1, {default}) IS NULL
                AND FIRST(A.value) = MIN(A.value) AND LAST(A.value) = MAX(A.value))
            OR (part = 2 AND FIRST(A.value) IS NULL
                AND PREV(A.value, 2, {default}) IS NULL AND value > MAX(A.value))
            OR (part = 3 AND PREV(A.value, 2, {default}) = {default}
                AND PREV(A.value, 1, {default}) = {default})
            OR (part = 4 AND FIRST(A.value) IS NULL AND LAST(A.value) IS NULL
                AND MIN(A.value) IS NULL AND MAX(A.value) IS NULL
                AND PREV(A.value, 1, {default}) = {default})
            OR (part = 5 AND COUNT(A.*) = 2
                AND MIN(A.value) IS NULL AND MAX(A.value) IS NULL
                AND PREV(A.value, 1, {default}) IS NULL
                AND PREV(A.value, 2, {default}) = {default})
            OR (part = 6 AND MIN(A.value) = {default} AND MAX(A.value) = {default}
                AND FIRST(A.value) = {default} AND LAST(A.value) = {default})
        )
) ORDER BY part, match_no"#
    )
}

fn missing_prev_zero_query(width: usize) -> String {
    let value = bytes_literal(&vec![0x80; width]);
    let default = binary_literal(&vec![0xff; width]);
    format!(
        r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,{value}),(1,2,1,NULL),
           (2,1,0,NULL),(2,2,1,{value}),
           (3,1,1,{value}),(3,2,0,{value}),(3,3,1,{value}),
           (4,1,0,{value}),
           (5,1,0,{value}),(5,2,1,{value}),(5,3,0,{value}),(5,4,1,{value})
), src AS (
    SELECT part, ord, phase, arrow_cast(value, 'FixedSizeBinary({width})') AS value FROM raw
)
SELECT part, match_no, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A B)
    DEFINE A AS phase = 0 AND PREV(B.value, 0, {default}) = {default},
        B AS phase = 1
) ORDER BY part, match_no"#
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn fixed_binary_navigation_and_extrema_use_mixed_backends() -> TestResult<()> {
    let local = context(false).await?;
    let deferred = context(true).await?;
    for width in BINARY_WIDTHS {
        for (name, sql, expected) in [
            (
                "unsigned lexicographic extrema and navigation with arithmetic",
                navigation_query(width, true),
                &["1 1 4", "2 1 4", "4 1 4", "5 1 4"][..],
            ),
            (
                "null history, missing defaults and zero extrema",
                null_and_default_query(width),
                &["1 1 4", "2 1 4", "3 1 2", "4 1 1", "5 1 3", "6 1 2"][..],
            ),
        ] {
            assert_physical_fallback(
                &local,
                &deferred,
                &sql,
                expected,
                &["min(src.value)@A:Registers", "max(src.value)@A:Registers"],
                &format!("FixedSizeBinary({width}): {name}"),
            )
            .await?;
        }
        if width > 8 {
            assert_physical_fallback(
                &local,
                &deferred,
                &navigation_query(width, false),
                &["1 1 4", "2 1 4", "4 1 4", "5 1 4"],
                &["min(src.value)@A:Registers", "max(src.value)@A:Registers"],
                &format!(
                    "FixedSizeBinary({width}): comparison-only extrema and navigation"
                ),
            )
            .await?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn fixed_binary_prev_zero_uses_default_before_symbol_matches() -> TestResult<()> {
    let local = context(false).await?;
    let deferred = context(true).await?;
    for width in BINARY_WIDTHS {
        let sql = missing_prev_zero_query(width);
        let label = format!("FixedSizeBinary({width}): missing PREV(0) default");
        let (mut rows, plan) = run_query_with_plan(&local, &sql, &label).await?;
        rows.sort();
        assert_eq!(
            rows,
            sorted_rows(&["1 1 2", "2 1 2", "3 1 3", "5 1 2", "5 2 4"]),
            "{label}"
        );
        let (mut deferred_rows, deferred_plan) =
            run_query_with_plan(&deferred, &sql, &label).await?;
        deferred_rows.sort();
        assert_eq!(rows, deferred_rows, "{label}: Deferred differs");
        assert!(
            matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
            "{label}: Physical fallback never ran"
        );
        let plan = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(
            &label,
            &plan,
            &[
                "A: Incremental{vm:fallback:source-domain}",
                "@B:Accumulator",
            ],
        );
        assert!(
            !match_recognize_line(&plan).contains("@B:Registers"),
            "{label}: unexpected fixed-binary register state\n{plan}"
        );
        let deferred_plan =
            datafusion::physical_plan::displayable(deferred_plan.as_ref())
                .indent(true)
                .to_string();
        assert_plan_fragments(&label, &deferred_plan, &["A: Deferred"]);
    }
    Ok(())
}

#[allow(dead_code)]
fn default_query(width: usize, default: &str) -> String {
    let value = binary_literal(&vec![0x80; width]);
    format!(
        r#"
WITH src(ord, phase, value) AS (VALUES (1,0,{value}),(2,1,{value}))
SELECT b_ord
FROM src MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A B)
    DEFINE A AS phase = 0,
        B AS phase = 1 AND PREV(A.value, 1, {default}) IS NULL
) ORDER BY b_ord"#
    )
}

// Disabled on branch-55 (DataFusion 55.3): SQL BINARY(N) / FixedSizeBinary type mapping was added in DataFusion 56 (Unsupported SQL type BINARY in DataFusion 55.3).
/*
#[tokio::test(flavor = "multi_thread")]
async fn fixed_binary_defaults_follow_arrow_cast_contract() -> TestResult<()> {
    let local = context(false).await?;
    let deferred = context(true).await?;
    for width in BINARY_WIDTHS {
        let other_width = match width {
            8 => 9,
            9 => 8,
            16 => 1,
            _ => width + 1,
        };
        let null_default =
            format!("arrow_cast(CAST(NULL AS BINARY), 'FixedSizeBinary({other_width})')");
        let sql = default_query(width, &null_default);
        let label =
            format!("FixedSizeBinary({width}) with null default of width {other_width}");
        assert_physical_fallback(&local, &deferred, &sql, &["2"], &[], &label).await?;

        let default = binary_literal(&vec![0x80; other_width]);
        let cast_sql =
            format!("SELECT arrow_cast({default}, 'FixedSizeBinary({width})')");
        assert!(
            run_query_lines_sorted(&local, &cast_sql, &label)
                .await
                .is_err(),
            "Arrow unexpectedly admitted a width-changing fixed binary cast"
        );
        let error =
            run_query_lines_sorted(&local, &default_query(width, &default), &label)
                .await
                .unwrap_err()
                .to_string();
        assert!(
            error.contains("FixedSizeBinary"),
            "{label}: unexpected error {error}"
        );
    }
    Ok(())
}
*/

/// Fixed binary predicates use Physical fallback with accumulator navigation.
/// MIN/MAX use registers when present; Deferred supplies an independent oracle.
async fn assert_physical_fallback(
    context: &datafusion::prelude::SessionContext,
    deferred: &datafusion::prelude::SessionContext,
    sql: &str,
    expected: &[&str],
    aggregate_fragments: &[&str],
    label: &str,
) -> TestResult<()> {
    let (mut rows, plan) = run_query_with_plan(context, sql, label).await?;
    rows.sort();
    assert_eq!(rows, sorted_rows(expected), "{label}");
    let (mut deferred_rows, deferred_plan) =
        run_query_with_plan(deferred, sql, label).await?;
    deferred_rows.sort();
    assert_eq!(rows, deferred_rows, "{label}: Deferred differs");
    assert!(
        matcher_metric(plan.as_ref(), "route.evaluator.fallback") > 0,
        "{label}: Physical fallback never ran"
    );
    let deferred_plan = datafusion::physical_plan::displayable(deferred_plan.as_ref())
        .indent(true)
        .to_string();
    assert_plan_fragments(label, &deferred_plan, &["B: Deferred"]);
    let plan = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert_plan_fragments(
        label,
        &plan,
        &[
            "B: Incremental{vm:fallback:source-domain}",
            "@A:Accumulator",
        ],
    );
    assert_plan_fragments(label, match_recognize_line(&plan), aggregate_fragments);
    Ok(())
}
