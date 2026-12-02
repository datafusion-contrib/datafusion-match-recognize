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

use datafusion::arrow::datatypes::{DataType, TimeUnit};
use datafusion::physical_plan::displayable;
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::MatchRecognizeConfig;
use match_recognize_test_utils::engines::test_cases::{
    SqlTestCommandHeader, parse_test_case_file,
};
use match_recognize_test_utils::tpc_data::{TpcDataset, register_tpc_tables};
use match_recognize_test_utils::tpchgen::ensure_tpch_data;
use std::path::Path;

#[path = "support/confidence.rs"]
mod confidence;

use confidence::{
    ConfidenceContextBuilder, TestResult, assert_direct_registers, assert_physical_cache,
    assert_plan_fragments, domain_context as context, evaluator_read_counts,
    match_recognize_line, run_query_lines, run_query_lines_sorted, run_query_with_plan,
    run_statement, sorted_rows,
};

#[tokio::test(flavor = "multi_thread")]
async fn duration_extrema_preserve_signed_boundaries_and_all_null_state() -> TestResult<()>
{
    let native = context(false).await?;
    let deferred = context(true).await?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/support/vm_edge_capabilities/vm_edge_capabilities__temporal_domains.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    assert_direct_registers(
        &native,
        &deferred,
        test_cases.case_query("EXS-VME-TEMP-007")?,
        &["1 -9223372036854775808 9223372036854775807", "2 NULL NULL"],
        "Duration(Nanosecond) extrema boundaries",
    )
    .await
}
const DOMAINS: &[&str] = &[
    "Date32",
    "Date64",
    "Time32(Second)",
    "Time32(Millisecond)",
    "Time64(Microsecond)",
    "Time64(Nanosecond)",
    "Timestamp(Second, None)",
    "Timestamp(Millisecond, None)",
    "Timestamp(Microsecond, None)",
    "Timestamp(Nanosecond, None)",
    "Timestamp(Second, Some(\"UTC\"))",
    "Timestamp(Millisecond, Some(\"Europe/Paris\"))",
    "Timestamp(Microsecond, Some(\"UTC\"))",
    "Timestamp(Nanosecond, Some(\"America/New_York\"))",
    "Duration(Second)",
    "Duration(Millisecond)",
    "Duration(Microsecond)",
    "Duration(Nanosecond)",
];

async fn benchmark_context() -> TestResult<SessionContext> {
    ensure_tpch_data(0.01)?;
    let context = ConfidenceContextBuilder::new(8192, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    register_tpc_tables(&context, TpcDataset::Tpch, 0.01).await?;
    Ok(context)
}

struct BenchmarkCase {
    sql: String,
    cleanup: Vec<String>,
}

impl BenchmarkCase {
    async fn load(context: &SessionContext, file_name: &str) -> TestResult<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files");
        let diagnostics = root.join("benchmarks/diagnostics").join(file_name);
        let path = if diagnostics.exists() {
            diagnostics
        } else {
            root.join("benchmarks/core").join(file_name)
        };
        let test_case = parse_test_case_file(&path)?;
        assert_eq!(test_case.cases.len(), 1, "{file_name}: expected one case");
        let commands = test_case
            .unowned_commands
            .into_iter()
            .chain(test_case.cases.into_iter().flat_map(|case| case.commands));
        let mut sql = None;
        let mut cleanup = Vec::new();
        for command in commands {
            match command.header {
                SqlTestCommandHeader::Statement { ok: true, .. } => {
                    if sql.is_none() {
                        run_statement(context, &command.sql, file_name).await?;
                    } else {
                        cleanup.push(command.sql);
                    }
                }
                SqlTestCommandHeader::Query { .. } => {
                    assert!(sql.is_none(), "{file_name}: expected one query");
                    sql = Some(
                        command
                            .sql
                            .trim_end_matches(';')
                            .trim_end()
                            .strip_suffix("LIMIT 20")
                            .unwrap_or_else(|| {
                                panic!("{file_name}: expected the test_case output limit")
                            })
                            .trim_end()
                            .to_owned(),
                    );
                }
                header => panic!("{file_name}: unexpected command {header:?}"),
            }
        }
        assert!(!cleanup.is_empty(), "{file_name}: missing cleanup");
        Ok(Self {
            sql: sql.expect("benchmark test_case query"),
            cleanup,
        })
    }

    async fn cleanup(self, context: &SessionContext) -> TestResult<()> {
        for sql in self.cleanup {
            run_statement(context, &sql, "benchmark cleanup").await?;
        }
        Ok(())
    }
}

async fn assert_benchmark_column(
    context: &SessionContext,
    table: &str,
    column: &str,
    expected_type: &DataType,
) -> TestResult<()> {
    let label = format!("{table}.{column}");
    let dataframe = context.table(table).await?;
    let schema = dataframe.schema().as_arrow();
    assert_eq!(
        schema.field_with_name(column)?.data_type(),
        expected_type,
        "{label}"
    );
    let counts = run_query_lines(
        context,
        &format!(
            "SELECT COUNT(*), COUNT({column}), COUNT(DISTINCT {column}) FROM {table}"
        ),
        &label,
    )
    .await?;
    assert_eq!(counts.len(), 1, "{label}");
    let counts = counts[0]
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()?;
    assert!(
        counts[0] > 50_000,
        "{label}: input was truncated: {counts:?}"
    );
    assert!(
        counts[1] > 0 && counts[1] < counts[0],
        "{label}: missing NULL variation: {counts:?}"
    );
    assert!(
        counts[2] > 100,
        "{label}: insufficient distinct values: {counts:?}"
    );
    let constant_partitions = run_query_lines(
        context,
        &format!(
            "SELECT COUNT(*) FROM (SELECT l_suppkey FROM {table} \
             GROUP BY l_suppkey HAVING COUNT(DISTINCT {column}) < 2)"
        ),
        &label,
    )
    .await?;
    assert_eq!(
        constant_partitions,
        ["0"],
        "{label}: constant partition values"
    );
    Ok(())
}

async fn assert_benchmark_order_encoding(
    context: &SessionContext,
    table: &str,
    column: &str,
    word: &str,
) -> TestResult<()> {
    let label = format!("{table}.{column} matches {word}");
    let mismatches = run_query_lines(
        context,
        &format!(
            "SELECT COUNT(*) FROM (SELECT {column}, {word}, \
             DENSE_RANK() OVER (ORDER BY {column} \
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS value_rank, \
             DENSE_RANK() OVER (ORDER BY {word} \
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS word_rank FROM {table}) \
             WHERE value_rank <> word_rank OR ({column} IS NULL) <> ({word} IS NULL)"
        ),
        &label,
    )
    .await?;
    assert_eq!(mismatches, ["0"], "{label}");
    Ok(())
}

fn assert_benchmark_match_lengths(rows: &[String], label: &str) {
    assert!(
        rows.len() > 20,
        "{label}: only the test_case preview was returned"
    );
    let lengths: Vec<usize> = rows
        .iter()
        .map(|row| row.split_whitespace().last().unwrap().parse().unwrap())
        .collect();
    assert!(
        lengths.iter().all(|length| (5..=10).contains(length)),
        "{label}: unexpected match length"
    );
    assert!(
        lengths.iter().any(|length| *length > 5),
        "{label}: no repeated B rows"
    );
    assert!(
        lengths.iter().any(|length| *length < 10),
        "{label}: no matches shorter than the pattern's maximum"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn temporal_benchmarks_preserve_native_routes_and_integer_results() -> TestResult<()>
{
    let context = benchmark_context().await?;
    let cases = [
        (
            "d17_timestamp_navigation.slt.part",
            "mr_bench_q34",
            vec![
                (
                    "event_ns",
                    "event_ns_word",
                    DataType::Timestamp(TimeUnit::Nanosecond, None),
                ),
                (
                    "event_us",
                    "event_us_word",
                    DataType::Timestamp(TimeUnit::Microsecond, None),
                ),
            ],
            Some("event_ns"),
        ),
        (
            "d18_date_extrema.slt.part",
            "mr_bench_q35_reference",
            vec![
                ("ship_day", "ship_day_word", DataType::Date32),
                ("receipt_day", "receipt_day_word", DataType::Date32),
            ],
            None,
        ),
        (
            "d19_time_navigation.slt.part",
            "mr_bench_q36",
            vec![
                (
                    "time_part",
                    "time_part_word",
                    DataType::Time64(TimeUnit::Nanosecond),
                ),
                (
                    "time_order",
                    "time_order_word",
                    DataType::Time64(TimeUnit::Nanosecond),
                ),
            ],
            Some("time_part"),
        ),
        (
            "d20_duration_numeric.slt.part",
            "mr_bench_q37",
            vec![(
                "elapsed",
                "elapsed_word",
                DataType::Duration(TimeUnit::Microsecond),
            )],
            None,
        ),
    ];
    for (file_name, table, columns, prev_column) in cases {
        let test_case = BenchmarkCase::load(&context, file_name).await?;
        let sql = if table == "mr_bench_q35_reference" {
            run_statement(
                &context,
                "CREATE TABLE mr_bench_q35_reference AS SELECT *, \
                 CAST(ship_day AS INT) AS ship_day_word, \
                 CAST(receipt_day AS INT) AS receipt_day_word FROM mr_bench_q35",
                file_name,
            )
            .await?;
            test_case.sql.replace("mr_bench_q35", table)
        } else {
            test_case.sql.clone()
        };
        let mut integer_sql = sql.clone();
        for (column, word, data_type) in columns {
            assert_benchmark_column(&context, table, column, &data_type).await?;
            assert_benchmark_order_encoding(&context, table, column, word).await?;
            integer_sql = integer_sql.replace(column, word);
        }
        let (rows, plan) = run_query_with_plan(&context, &sql, file_name).await?;
        let (_, _, direct_reads) = evaluator_read_counts(&plan)?;
        let plan_text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            direct_reads > 0,
            "{file_name}: direct evaluator was never selected\n{plan_text}"
        );
        assert_plan_fragments(
            file_name,
            &plan_text,
            &["B: Incremental{vm:direct-expr}", "@A:Registers"],
        );
        assert!(
            !match_recognize_line(&plan_text).contains(":Accumulator"),
            "{file_name}: unexpected accumulator\n{plan_text}"
        );
        if let Some(column) = prev_column {
            assert_plan_fragments(
                file_name,
                match_recognize_line(&plan_text),
                &[
                    &format!("physical_offsets=[__mr_expr_0=PREV({column}, 2)]"),
                    "__mr_prev_agg(__mr_expr_0",
                    "StoreLast",
                ],
            );
            assert!(
                !plan_text.contains("WindowAggExec"),
                "{file_name}: PREV should read the offset in the matcher\n{plan_text}"
            );
            assert!(
                !plan_text.contains("PushPrevBuffer"),
                "{file_name}: SQL PREV kept symbol history\n{plan_text}"
            );
        } else {
            assert_plan_fragments(
                file_name,
                &plan_text,
                &["@B:Registers", "Min r", "Max r"],
            );
        }
        assert_benchmark_match_lengths(&rows, file_name);
        assert_eq!(
            rows,
            run_query_lines(&context, &integer_sql, file_name).await?,
            "{file_name}: full ordered output differs from the integer representation"
        );
        if table == "mr_bench_q35_reference" {
            run_statement(&context, "DROP TABLE mr_bench_q35_reference", file_name)
                .await?;
        }
        test_case.cleanup(&context).await?;
    }
    Ok(())
}

fn cast_value(value: &str, domain: &str) -> String {
    let integer = if domain == "Date32" || domain.starts_with("Time32") {
        "INT"
    } else {
        "BIGINT"
    };
    let input = if domain == "Date64" {
        format!("CAST({value} AS {integer}) * 86400000")
    } else {
        format!("CAST({value} AS {integer})")
    };
    format!("arrow_cast({input}, '{domain}')")
}

fn extrema_query(domain: &str, predicate: &str) -> String {
    let value = cast_value("value", domain);
    format!(
        r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,10),(1,2,0,20),(1,3,0,30),(1,4,1,40),
           (2,1,0,30),(2,2,0,20),(2,3,0,10),(2,4,1,40),
           (3,1,0,10),(3,2,0,20),(3,3,0,30),(3,4,1,25)
), src AS (
    SELECT part, ord, phase, {value} AS value FROM raw
)
SELECT part, match_no, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A{{3}} B)
    DEFINE A AS phase = 0,
        B AS phase = 1 AND {predicate}
) ORDER BY part, match_no"#
    )
}

fn null_and_default_query(domain: &str) -> String {
    let value = cast_value("value", domain);
    let zero = cast_value("0", domain);
    format!(
        r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,10),(1,2,0,NULL),(1,3,0,30),(1,4,1,40),
           (2,1,0,NULL),(2,2,0,20),(2,3,0,30),(2,4,1,40),
           (3,1,0,10),(3,2,1,40),
           (4,1,1,40),
           (5,1,0,NULL),(5,2,0,NULL),(5,3,1,40)
), src AS (
    SELECT part, ord, phase, {value} AS value FROM raw
)
SELECT part, match_no, b_ord, a_rows
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord, COUNT(A.*) AS a_rows
    ONE ROW PER MATCH PATTERN (A* B)
    DEFINE A AS phase = 0,
        B AS phase = 1 AND (
            (part = 1 AND PREV(A.value, 1, {zero}) IS NULL
                AND FIRST(A.value) = MIN(A.value)
                AND LAST(A.value) = MAX(A.value))
            OR (part = 2 AND FIRST(A.value) IS NULL
                AND PREV(A.value, 2, {zero}) IS NULL
                AND value > MAX(A.value))
            OR (part = 3 AND PREV(A.value, 2, {zero}) = {zero}
                AND PREV(A.value, 1, {zero}) = {zero})
            OR (part = 4 AND FIRST(A.value) IS NULL AND LAST(A.value) IS NULL
                AND MIN(A.value) IS NULL AND MAX(A.value) IS NULL
                AND PREV(A.value, 1, {zero}) = {zero})
            OR (part = 5 AND COUNT(A.*) = 2
                AND MIN(A.value) IS NULL AND MAX(A.value) IS NULL
                AND PREV(A.value, 1, {zero}) IS NULL
                AND PREV(A.value, 2, {zero}) = {zero})
        )
) ORDER BY part, match_no"#
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn temporal_navigation_and_extrema_use_typed_registers() -> TestResult<()> {
    let native = context(false).await?;
    let deferred = context(true).await?;
    for domain in DOMAINS {
        let zero = cast_value("0", domain);
        let middle = cast_value("20", domain);
        for (name, sql, expected) in [
            (
                "ordered extrema and navigation",
                extrema_query(
                    domain,
                    &format!(
                        "value > MIN(A.value) AND value > MAX(A.value)
                         AND value > FIRST(A.value) AND value > LAST(A.value)
                         AND PREV(A.value, 2, {zero}) = FIRST(A.value)
                         AND PREV(A.value, 0, {zero}) = LAST(A.value)
                         AND ord + COUNT(A.*) > 3"
                    ),
                ),
                &["1 1 4", "2 1 4"][..],
            ),
            (
                "null history and missing defaults",
                null_and_default_query(domain),
                &["1 1 4 3", "2 1 4 3", "3 1 2 1", "4 1 1 0", "5 1 3 2"][..],
            ),
            // Each filter removes the endpoint that its aggregate would otherwise select.
            (
                "filtered extrema",
                extrema_query(
                    domain,
                    &format!(
                        "MIN(A.value) FILTER (WHERE A.ord != 1) = {middle}
                         AND MAX(A.value) FILTER (WHERE A.ord != 3) = {middle}"
                    ),
                ),
                &["1 1 4", "3 1 4"][..],
            ),
        ] {
            assert_direct_registers(
                &native,
                &deferred,
                &sql,
                expected,
                &format!("{domain}: {name}"),
            )
            .await?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn coerced_prev_default_preserves_register_routes() -> TestResult<()> {
    let native = context(false).await?;
    let deferred = context(true).await?;
    // The first partition has a missing history target. The second has an existing NULL.
    let sql = r#"
WITH src(part, ord, phase, event_date, price) AS (
    VALUES (1, 1, 'A', DATE '2024-01-02', 10),
           (1, 2, 'A', DATE '2024-01-03', 20),
           (1, 3, 'B', DATE '2024-01-04', 0),
           (2, 1, 'A', CAST(NULL AS DATE), 10),
           (2, 2, 'A', DATE '2024-01-03', 10),
           (2, 3, 'A', DATE '2024-01-04', 10),
           (2, 4, 'B', DATE '2024-01-05', 0)
)
SELECT part, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A+ B)
    DEFINE A AS phase = 'A',
        B AS phase = 'B' AND SUM(A.price) = 30 AND (
            (part = 1 AND PREV(A.event_date, 2, '2024-01-01') = DATE '2024-01-01')
            OR (part = 2 AND PREV(A.event_date, 2, '2024-01-01') IS NULL)
        )
) ORDER BY part"#;
    assert_direct_registers(
        &native,
        &deferred,
        sql,
        &["1 3", "2 4"],
        "PREV with a quoted date default",
    )
    .await
}

fn comparison_query(
    left_type: &str,
    right_type: &str,
    predicate: &str,
    values: &str,
) -> String {
    let left = cast_value("value", left_type);
    let right = cast_value("value", right_type);
    format!(
        r#"
WITH raw(ord, value) AS (VALUES {values}),
src AS (SELECT ord, {left} AS x, {right} AS y FROM raw)
SELECT start_ord, end_ord
FROM src MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES FIRST(A.ord) AS start_ord, FIRST(B.ord) AS end_ord
    ONE ROW PER MATCH PATTERN (A B)
    DEFINE A AS TRUE, B AS {predicate}
) ORDER BY start_ord"#
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn timestamp_timezones_with_equal_units_use_typed_comparison() -> TestResult<()> {
    let native = context(false).await?;
    let sql = comparison_query(
        "Timestamp(Microsecond, Some(\"UTC\"))",
        "Timestamp(Microsecond, Some(\"Europe/Paris\"))",
        "y > FIRST(A.x)",
        "(1,10),(2,20),(3,30)",
    );
    let label = "same-unit timestamp comparison across two aware timezones";
    let (rows, plan) = run_query_with_plan(&native, &sql, label).await?;
    assert_eq!(rows, sorted_rows(&["1 2"]));
    let plan = displayable(plan.as_ref()).indent(true).to_string();
    assert_plan_fragments(label, &plan, &["B: Incremental{vm:direct-expr}"]);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn temporal_coercion_and_arithmetic_use_physical_fallback() -> TestResult<()> {
    let native = context(false).await?;
    let deferred = context(true).await?;
    for (name, left, right, predicate, values, expected) in [
        (
            "timestamp unit conversion",
            "Timestamp(Second, None)",
            "Timestamp(Millisecond, None)",
            "y < FIRST(A.x)",
            "(1,10),(2,20),(3,30)",
            "1 2",
        ),
        (
            "timestamp awareness conversion",
            "Timestamp(Microsecond, None)",
            "Timestamp(Microsecond, Some(\"UTC\"))",
            "y > FIRST(A.x)",
            "(1,10),(2,20),(3,30)",
            "1 2",
        ),
        (
            "explicit temporal cast",
            "Date32",
            "Date64",
            "y > arrow_cast(FIRST(A.x), 'Date64')",
            "(1,10),(2,20),(3,30)",
            "1 2",
        ),
        (
            "date calendar-month interval arithmetic",
            "Date32",
            "Date32",
            "x > FIRST(A.x) + INTERVAL '1 month'",
            // Jan 31 + one month is Feb 29 (equality rejects); Mar 30 is
            // greater than Feb 29 + one month (Mar 29), so rows 2-3 match.
            "(1, DATE '2024-01-31'), (2, DATE '2024-02-29'), (3, DATE '2024-03-30')",
            "2 3",
        ),
        (
            "zoned timestamp day interval arithmetic",
            "Timestamp(Microsecond, Some(\"UTC\"))",
            "Timestamp(Microsecond, Some(\"UTC\"))",
            "x > FIRST(A.x) + INTERVAL '1 day'",
            // Exactly one day rejects; one day plus one microsecond accepts.
            "(1,0),(2,86400000000),(3,172800000001)",
            "2 3",
        ),
    ] {
        let sql = comparison_query(left, right, predicate, values);
        let (mut rows, plan) = run_query_with_plan(&native, &sql, name).await?;
        rows.sort();
        assert_eq!(rows, sorted_rows(&[expected]), "{name}: unexpected matches");
        assert_eq!(
            rows,
            run_query_lines_sorted(&deferred, &sql, name).await?,
            "{name}: Physical and Deferred differ"
        );
        let plan = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            !match_recognize_line(&plan).contains("B: Incremental{vm:direct-expr}"),
            "{name}: conversion unexpectedly admitted to Typed\n{plan}"
        );
        assert_plan_fragments(name, &plan, &["B: Incremental"]);
    }

    // Calendar-free intervals on Date32, Date64, and naive Timestamps, plus
    // timestamp differences and duration arithmetic, compile to DirectPredicateExpr.
    for (name, ty, predicate) in [
        (
            "date fixed-day interval offset",
            "Date32",
            "x > FIRST(A.x) + INTERVAL '1 day'",
        ),
        (
            "date64 fixed-day interval offset",
            "Date64",
            "x > FIRST(A.x) + INTERVAL '1 day'",
        ),
        (
            "naive timestamp fixed-day interval offset",
            "Timestamp(Microsecond, None)",
            "x >= FIRST(A.x) - INTERVAL '1 day'",
        ),
        (
            "naive nanosecond timestamp interval addition",
            "Timestamp(Nanosecond, None)",
            "x < FIRST(A.x) + INTERVAL '12 hours'",
        ),
        (
            "naive nanosecond timestamp interval subtraction",
            "Timestamp(Nanosecond, None)",
            "x >= FIRST(A.x) - INTERVAL '1 day'",
        ),
        (
            "duration addition",
            "Duration(Microsecond)",
            "x >= FIRST(A.x) + arrow_cast(0, 'Duration(Microsecond)')",
        ),
        (
            "duration subtraction",
            "Duration(Microsecond)",
            "x >= FIRST(A.x) - arrow_cast(0, 'Duration(Microsecond)')",
        ),
        (
            "naive timestamp elapsed duration",
            "Timestamp(Microsecond, None)",
            "x - FIRST(A.x) >= arrow_cast(0, 'Duration(Microsecond)')",
        ),
        (
            "naive timestamp plus duration",
            "Timestamp(Microsecond, None)",
            "x >= FIRST(A.x) + arrow_cast(0, 'Duration(Microsecond)')",
        ),
        (
            "naive timestamp minus duration",
            "Timestamp(Microsecond, None)",
            "x >= FIRST(A.x) - arrow_cast(0, 'Duration(Microsecond)')",
        ),
    ] {
        let sql = comparison_query(ty, ty, predicate, "(1,10),(2,20),(3,30)");
        let (mut rows, plan) = run_query_with_plan(&native, &sql, name).await?;
        rows.sort();
        assert_eq!(rows, sorted_rows(&["1 2"]), "{name}");
        assert_eq!(
            rows,
            run_query_lines_sorted(&deferred, &sql, name).await?,
            "{name}: Typed and Deferred differ"
        );
        let plan = displayable(plan.as_ref()).indent(true).to_string();
        assert_plan_fragments(name, &plan, &["B: Incremental{vm:direct-expr}"]);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn date64_intervals_preserve_arrow_day_truncation_and_calendar_range()
-> TestResult<()> {
    let native = context(false).await?;
    let deferred = context(true).await?;
    for (name, predicate, values, expected, expected_route) in [
        (
            "sub-day addition less than",
            "x < FIRST(A.x) + INTERVAL '12 hours'",
            "(1,10),(2,10)",
            &[][..],
            "B: Incremental{vm:fallback:",
        ),
        (
            "sub-day addition equality",
            "x = FIRST(A.x) + INTERVAL '12 hours'",
            "(1,10),(2,10)",
            &["1 2"][..],
            "B: Incremental{vm:fallback:",
        ),
        (
            "sub-day subtraction equality",
            "x = FIRST(A.x) - INTERVAL '12 hours'",
            "(1,10),(2,10)",
            &["1 2"][..],
            "B: Incremental{vm:fallback:",
        ),
        (
            "Date64 year 2300 is within chrono bounds",
            "x = FIRST(A.x) + INTERVAL '1 day'",
            "(1, DATE '2300-01-01'),(2, DATE '2300-01-02')",
            &["1 2"][..],
            "B: Incremental{vm:direct-expr}",
        ),
    ] {
        let sql = comparison_query("Date64", "Date64", predicate, values);
        let (rows, plan) = run_query_with_plan(&native, &sql, name).await?;
        assert_eq!(rows, sorted_rows(expected), "{name}");
        assert_eq!(
            rows,
            run_query_lines_sorted(&deferred, &sql, name).await?,
            "{name}: Physical and Deferred differ"
        );
        let plan = displayable(plan.as_ref()).indent(true).to_string();
        assert_plan_fragments(name, &plan, &[expected_route]);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn temporal_intervals_preserve_chrono_boundary_errors() -> TestResult<()> {
    use datafusion::arrow::datatypes::{Date32Type, Date64Type};
    use datafusion::physical_plan::collect;

    let native = context(false).await?;
    let deferred = context(true).await?;
    // chrono 0.4.45 reserves one year at either end of its packed date range.
    // Use valid boundary dates: the interval, not the input, must overflow.
    for (date, op) in [("+262142-12-31", "+"), ("-262143-01-01", "-")] {
        let date = date.parse()?;
        let days = Date32Type::from_naive_date(date);
        let millis = Date64Type::from_naive_date(date);
        assert_eq!(Date32Type::to_naive_date_opt(days), Some(date));
        assert_eq!(Date64Type::to_naive_date_opt(millis), Some(date));
        let next_day = if op == "+" { days + 1 } else { days - 1 };
        assert!(Date32Type::to_naive_date_opt(next_day).is_none());
        for (domain, value, day_ticks) in [
            ("Date32", i64::from(days), 1),
            // comparison_query converts Date64's day input to milliseconds.
            ("Date64", i64::from(days), 86_400_000),
            ("Timestamp(Second, None)", millis / 1_000, 86_400),
            ("Timestamp(Millisecond, None)", millis, 86_400_000),
            (
                "Timestamp(Microsecond, None)",
                millis * 1_000,
                86_400_000_000,
            ),
        ] {
            // The old raw checked-integer route silently succeeded here.
            let raw = if domain == "Date64" { millis } else { value };
            assert!(
                if op == "+" {
                    raw.checked_add(day_ticks)
                } else {
                    raw.checked_sub(day_ticks)
                }
                .is_some()
            );
            let label = format!("{domain} {date} {op} one day");
            let sql = comparison_query(
                domain,
                domain,
                &format!("x = FIRST(A.x) {op} INTERVAL '1 day'"),
                &format!("(1,{value}),(2,{value})"),
            );
            let mut errors = Vec::new();
            for (ctx, physical) in [(&native, true), (&deferred, false)] {
                let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
                let plan_text = displayable(plan.as_ref()).indent(true).to_string();
                if physical {
                    assert_plan_fragments(
                        &label,
                        &plan_text,
                        &["B: Incremental{vm:direct-expr}"],
                    );
                }
                let error = collect(plan, ctx.task_ctx())
                    .await
                    .expect_err("interval must cross chrono's calendar boundary");
                let error = error.find_root().to_string();
                let expected = if domain.starts_with("Date") {
                    "Date arithmetic overflow"
                } else {
                    "Timestamp out of range"
                };
                assert!(error.contains(expected), "{label}: {error}");
                errors.push(error);
            }
            assert_eq!(
                errors[0], errors[1],
                "{label}: Physical and Deferred differ"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn physical_fallback_cache_preserves_timestamp_timezones() -> TestResult<()> {
    let cached = context(false).await?;
    let mut config = MatchRecognizeConfig::default();
    config.limits.single_row_array_cache_max_entries = 0;
    let uncached = ConfidenceContextBuilder::new(2, 2, config).build().await?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "test_files/execution/synthetic/support/vm_edge_capabilities/vm_edge_capabilities__temporal_domains.slt",
    );
    let test_cases = parse_test_case_file(&path)?;
    for case_id in ["EXS-VME-TEMP-008", "EXS-VME-TEMP-009"] {
        let query = test_cases.case_query(case_id)?;
        for reverse in [false, true] {
            let sql = if reverse {
                query
                    .replace("Some(\"UTC\")", "Some(\"__swap_timezone__\")")
                    .replace("Some(\"Europe/Paris\")", "Some(\"UTC\")")
                    .replace("Some(\"__swap_timezone__\")", "Some(\"Europe/Paris\")")
            } else {
                query.to_owned()
            };
            let label = format!("{case_id}, reversed timezone order: {reverse}");
            assert_physical_cache(
                &cached,
                &uncached,
                &sql,
                &["1 2"],
                &["B: Incremental", "lane_scan=[generic:evaluator]"],
                &label,
            )
            .await?;
        }
    }
    Ok(())
}
