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

//! Navigation fallbacks, mixed row guards, string extrema, and fallible DEFINE rejection tests.

use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn decimal256_navigation_distinguishes_null_history_and_missing_defaults()
-> TestResult<()> {
    // Use DECIMAL(50,2): full Decimal256 (>38 digits) while staying within
    // AVG's overflow-free managed-accumulator bound (<=52 digits).
    const NULL_HISTORY: &str = r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,1),(1,2,0,NULL),(1,3,0,3),(1,4,1,9),
           (2,1,0,NULL),(2,2,0,1),(2,3,0,3),(2,4,1,9),
           (3,1,0,1),(3,2,1,9),
           (4,1,1,9),
           (5,1,0,NULL),(5,2,0,NULL),(5,3,1,9),
           (6,1,0,0),(6,2,1,9)
), src AS (
    SELECT part, ord, phase, CAST(value AS DECIMAL(50,2)) AS value FROM raw
)
SELECT part, match_no, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A* B)
    DEFINE A AS phase = 0,
        B AS phase = 1 AND (
            (part = 1 AND PREV(A.value, 1, CAST(0 AS DECIMAL(50,2))) IS NULL
                AND FIRST(A.value) = MIN(A.value) AND LAST(A.value) = MAX(A.value))
            OR (part = 2 AND FIRST(A.value) IS NULL
                AND PREV(A.value, 2, CAST(0 AS DECIMAL(50,2))) IS NULL
                AND value > MAX(A.value))
            OR (part = 3 AND PREV(A.value, 2, CAST(0 AS DECIMAL(50,2))) = 0
                AND PREV(A.value, 1, CAST(0 AS DECIMAL(50,2))) = 0)
            OR (part = 4 AND FIRST(A.value) IS NULL AND LAST(A.value) IS NULL
                AND SUM(A.value) IS NULL AND AVG(A.value) IS NULL
                AND MIN(A.value) IS NULL AND MAX(A.value) IS NULL
                AND PREV(A.value, 1, CAST(0 AS DECIMAL(50,2))) = 0)
            OR (part = 5 AND COUNT(A.*) = 2
                AND SUM(A.value) IS NULL AND AVG(A.value) IS NULL
                AND MIN(A.value) IS NULL AND MAX(A.value) IS NULL
                AND PREV(A.value, 1, CAST(0 AS DECIMAL(50,2))) IS NULL
                AND PREV(A.value, 2, CAST(0 AS DECIMAL(50,2))) = 0)
            OR (part = 6 AND MIN(A.value) = 0 AND MAX(A.value) = 0
                AND FIRST(A.value) = 0 AND LAST(A.value) = 0)
        )
) ORDER BY part, match_no"#;
    const MISSING_PREV_ZERO: &str = r#"
WITH raw(part, ord, phase, value) AS (
    VALUES (1,1,0,3),(1,2,1,NULL),
           (2,1,0,NULL),(2,2,1,3),
           (3,1,1,3),(3,2,0,3),(3,3,1,3),
           (4,1,0,3),
           (5,1,0,3),(5,2,1,3),(5,3,0,3),(5,4,1,3)
), src AS (
    SELECT part, ord, phase, CAST(value AS DECIMAL(60,2)) AS value FROM raw
)
SELECT part, match_no, b_ord
FROM src MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH PATTERN (A B)
    DEFINE A AS phase = 0 AND PREV(B.value, 0, CAST(7 AS DECIMAL(60,2))) = 7,
        B AS phase = 1
) ORDER BY part, match_no"#;
    let native = RouteConfig::Default.context(2, 1).await?;
    let deferred = RouteConfig::NoManagedAggregates.context(2, 1).await?;
    for (label, query, expected, evaluator, backend) in [
        (
            "Decimal256 NULL and deep PREV history",
            NULL_HISTORY,
            &["1 1 4", "2 1 4", "3 1 2", "4 1 1", "5 1 3", "6 1 2"][..],
            "B: Incremental{vm:fallback:",
            "@A:Accumulator",
        ),
        (
            "Decimal256 missing PREV(0) default",
            MISSING_PREV_ZERO,
            &["1 1 2", "2 1 2", "3 1 3", "5 1 2", "5 2 4"][..],
            "A: Incremental{vm:fallback:",
            "@B:Accumulator",
        ),
    ] {
        let rows = run_query_lines_sorted(&native, query, label).await?;
        assert_eq!(rows, sorted_rows(expected), "{label}");
        assert_eq!(
            rows,
            run_query_lines_sorted(&deferred, query, label).await?,
            "{label}"
        );
        let plan = explain_text(&native, query, label).await?;
        assert_plan_fragments(label, &plan, &[evaluator, backend]);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn upstream_accumulator_families_keep_typed_predicates_and_null_pair_semantics()
-> TestResult<()> {
    // Compare DEFINE membership with the same upstream aggregate in ordinary
    // GROUP BY. The first partition has positive BIT_AND; the second has no
    // non-NULL pairs and null-only bits; the third interleaves one-sided NULLs
    // with valid pairs.
    const INPUT: &str = "WITH events(part, ord, phase, x, y, bits) AS (VALUES
        (1, 1, 'A', 1.0, 3.0, 1), (1, 2, 'A', 2.0, 5.0, 3),
        (1, 3, 'A', 3.0, 7.0, 3), (1, 4, 'C', NULL, NULL, NULL),
        (2, 1, 'A', NULL, 3.0, NULL), (2, 2, 'A', 2.0, NULL, NULL),
        (2, 3, 'A', NULL, NULL, NULL), (2, 4, 'C', NULL, NULL, NULL),
        (3, 1, 'A', NULL, 9.0, 0), (3, 2, 'A', 1.0, 3.0, 1),
        (3, 3, 'A', 4.0, NULL, NULL), (3, 4, 'A', 3.0, 7.0, 3),
        (3, 5, 'C', NULL, NULL, NULL))";
    let ctx = RouteConfig::Default.context(2, 2).await?;
    for (aggregate, threshold) in [
        ("COVAR_POP(A.x, A.y)", "0.5"),
        ("COVAR_SAMP(A.x, A.y)", "0.5"),
        ("CORR(A.x, A.y)", "0.5"),
        ("REGR_SLOPE(A.y, A.x)", "1.0"),
        ("REGR_INTERCEPT(A.y, A.x)", "0.5"),
        ("REGR_COUNT(A.y, A.x)", "1"),
        ("REGR_R2(A.y, A.x)", "0.5"),
        ("REGR_AVGX(A.y, A.x)", "1.0"),
        // Partition 2 must fail even though its unpaired y is above the cutoff.
        ("REGR_AVGY(A.y, A.x)", "2.5"),
        ("REGR_SXX(A.y, A.x)", "1.0"),
        ("REGR_SYY(A.y, A.x)", "1.0"),
        ("REGR_SXY(A.y, A.x)", "1.0"),
        ("BIT_AND(A.bits)", "0"),
        ("BIT_OR(A.bits)", "1"),
        ("BIT_XOR(A.bits)", "0"),
    ] {
        let predicate = format!("{aggregate} > {threshold}");
        let query = format!(
            "{INPUT} SELECT part FROM events MATCH_RECOGNIZE (
            PARTITION BY part ORDER BY ord ONE ROW PER MATCH
            PATTERN (^ A+ C) DEFINE A AS phase = 'A',
            C AS phase = 'C' AND ({predicate})) ORDER BY part"
        );
        let grouped = format!(
            "{INPUT} SELECT part FROM events WHERE phase = 'A'
            GROUP BY part HAVING {} ORDER BY part",
            predicate.replace("A.", "")
        );
        let (actual, plan) = run_query_with_plan(&ctx, &query, aggregate).await?;
        let expected = run_query_lines(&ctx, &grouped, aggregate).await?;
        assert_eq!(actual, expected, "{aggregate}");
        let explain = DisplayableExecutionPlan::new(plan.as_ref())
            .indent(true)
            .to_string();
        assert_plan_fragments(
            aggregate,
            &explain,
            &["C: Incremental{vm:direct-expr}", "@A:Accumulator"],
        );
        assert!(
            !match_recognize_line(&explain).contains("@A:Registers"),
            "{explain}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn navigation_capacity_falls_back_without_limiting_sql_or_null_semantics()
-> TestResult<()> {
    use datafusion::datasource::MemTable;

    for (data_type, counts) in [
        (DataType::Int64, [16, 17]),
        (DataType::Decimal128(20, 2), [8, 9]),
    ] {
        for count in counts {
            let mut fields = vec![
                Field::new("part", DataType::Int32, false),
                Field::new("ord", DataType::Int32, false),
                Field::new("phase", DataType::Int32, false),
            ];
            let mut columns: Vec<ArrayRef> = vec![
                Arc::new(Int32Array::from(vec![1, 1, 1, 1, 2, 2, 2, 2])),
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 1, 2, 3, 4])),
                Arc::new(Int32Array::from(vec![0, 1, 0, 1, 0, 1, 0, 1])),
            ];
            for column in 0..count {
                fields.push(Field::new(format!("v{column}"), data_type.clone(), true));
                let values = (0..8).map(|row| {
                    let part = row / 4 + 1;
                    let index = row % 4;
                    let value = (100 * part + column + index) as i64;
                    match (part, index) {
                        // The second candidate fails on NULL in the first column.
                        (1, 2) if column == 0 => None,
                        // The second candidate fails only at the final navigation slot.
                        (2, 3) if column + 1 == count => Some(value - 2),
                        _ => Some(value),
                    }
                });
                columns.push(match data_type {
                    DataType::Int64 => {
                        Arc::new(datafusion::arrow::array::Int64Array::from_iter(values))
                            as ArrayRef
                    }
                    DataType::Decimal128(precision, scale) => Arc::new(
                        Decimal128Array::from_iter(
                            values
                                .map(|value| value.map(|value| i128::from(value) * 100)),
                        )
                        .with_precision_and_scale(precision, scale)?,
                    ),
                    _ => unreachable!(),
                });
            }
            let schema = Arc::new(Schema::new(fields));
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns)?;
            // An optional prefix keeps FIRST(A.col) in navigation storage.
            let predicate = (0..count)
                .map(|column| format!("v{column} >= FIRST(A.v{column})"))
                .collect::<Vec<_>>()
                .join(" AND ");
            let query = format!(
                "SELECT part, a_ord, b_ord FROM navigation_capacity_events
                 MATCH_RECOGNIZE (PARTITION BY part ORDER BY ord
                   MEASURES FIRST(A.ord) AS a_ord, FIRST(B.ord) AS b_ord
                   ONE ROW PER MATCH PATTERN (P? A B)
                   DEFINE P AS phase = -1, A AS phase = 0, B AS phase = 1 AND {predicate})"
            );
            for partitions in [1, 2] {
                for route in [RouteConfig::Default, RouteConfig::NoVmAgg] {
                    let label = format!("{data_type:?}/{count}/{partitions}/{route:?}");
                    let ctx = route.context(1, partitions).await?;
                    let table = MemTable::try_new(
                        Arc::clone(&schema),
                        vec![(0..8).map(|row| batch.slice(row, 1)).collect()],
                    )?;
                    ctx.register_table("navigation_capacity_events", Arc::new(table))?;
                    assert_eq!(
                        run_query_lines_sorted(&ctx, &query, &label).await?,
                        sorted_rows(&["1 1 2", "2 1 2"]),
                        "{label}",
                    );
                    let explain = explain_text(&ctx, &query, &label).await?;
                    let backend = if route == RouteConfig::Default && count == counts[0] {
                        "@A:Registers"
                    } else {
                        "@A:Accumulator"
                    };
                    assert_plan_fragments(
                        &label,
                        &explain,
                        &["B: Incremental{vm:direct-expr}", backend],
                    );
                }
            }
        }
    }
    Ok(())
}

/// The same bound offsets feed a static symbol and a match-state predicate.
/// Shifted rows can cross physical batches, but never a SQL partition.
#[tokio::test]
async fn mixed_navigation_classifies_the_ordered_partition_across_batches()
-> TestResult<()> {
    for batch in [1, 2, 3, 7, 16, 8192] {
        let ctx = RouteConfig::Default.context(batch, 2).await?;
        for distance in 1..=5 {
            for keyed in [false, true] {
                let (filter, partition) = if keyed {
                    ("", "PARTITION BY k")
                } else {
                    ("WHERE k = 1", "")
                };
                let sql = format!(
                    "WITH raw(k,i,v) AS (VALUES
                    (1,1,1),(1,2,2),(1,3,3),(1,4,4),(1,5,5),(1,6,6),
                    (2,1,101),(2,2,102),(2,3,103),(2,4,104),(2,5,105),(2,6,106)),
                    t AS (SELECT k, i, CAST(v AS DECIMAL(38,6)) AS v FROM raw {filter})
                    SELECT lo, hi FROM t MATCH_RECOGNIZE (
                       {partition} ORDER BY i
                       MEASURES FIRST(A.i) AS lo, LAST(B.i) AS hi
                       ONE ROW PER MATCH PATTERN (A+ B)
                       DEFINE A AS v < NEXT(v, {distance}),
                              B AS v > MAX(A.v) AND PREV(v, {distance}) IS NOT NULL
                    )"
                );
                let (rows, plan) =
                    run_query_with_plan(&ctx, &sql, "mixed navigation").await?;
                let end = 7 - distance;
                // PREV on B must exist. If the first possible B is too early,
                // the remaining prefix cannot reach a later B.
                let expected = if end > distance {
                    vec![format!("1 {end}"); if keyed { 2 } else { 1 }]
                } else {
                    Vec::new()
                };
                assert_eq!(
                    rows, expected,
                    "batch={batch}, distance={distance}, keyed={keyed}"
                );
                let plan = datafusion::physical_plan::displayable(plan.as_ref())
                    .indent(false)
                    .to_string();
                assert!(
                    plan.contains("static_input=PackedNavigation")
                        && !plan.contains("WindowAggExec"),
                    "{plan}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn mixed_row_guards_preserve_unknown_and_candidate_demand() -> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_parallel_no_partition = true;
    let ctx = ConfidenceContextBuilder::new(1, 1, config).build().await?;
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    ctx.register_udf(create_udf(
        "observe_guarded_row",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |_| {
            counted.fetch_add(1, Ordering::Relaxed);
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
        }),
    ));
    let query = |flag: &str, rhs: &str| {
        format!(
            "WITH t(i,lo,hi,f,y) AS (VALUES
                (1,0,2,TRUE,1), (2,1,3,{flag},0))
             SELECT n FROM t MATCH_RECOGNIZE (ORDER BY i MEASURES COUNT(*) AS n
                ONE ROW PER MATCH PATTERN (A B)
                DEFINE A AS i=1 AND lo<hi,
                       B AS (f OR lo>hi) AND {rhs} AND COUNT(A.*)>0)"
        )
    };
    // A leading FALSE can reject B; UNKNOWN still needs the later operand.
    // Division and the volatile call stay in B's candidate expression.
    for (flag, expected_calls, rows) in [
        ("FALSE", 0, &[][..]),
        ("NULL", 1, &[][..]),
        ("TRUE", 1, &["2"][..]),
    ] {
        calls.store(0, Ordering::Relaxed);
        let (got, plan) = run_query_with_plan(
            &ctx,
            &query(flag, "observe_guarded_row(CAST(y AS BIGINT))"),
            "mixed row guard",
        )
        .await?;
        assert_eq!(got, rows, "guard={flag}");
        assert_eq!(
            calls.load(Ordering::Relaxed),
            expected_calls,
            "guard={flag}"
        );
        let display = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(false)
            .to_string();
        assert!(
            display.contains("static_input=PackedComparisons"),
            "{display}"
        );
        let projection = display
            .lines()
            .filter(|line| line.contains("ProjectionExec"))
            .collect::<String>();
        assert!(
            !projection.contains("observe_guarded_row")
                && !projection.contains(" OR ")
                && !projection.contains(" AND "),
            "{display}"
        );
        let fault =
            run_query_lines(&ctx, &query(flag, "10 / y > 0"), "mixed guarded division")
                .await;
        if expected_calls == 0 {
            assert!(fault?.is_empty());
        } else {
            let error = fault.expect_err("TRUE and UNKNOWN must evaluate the RHS");
            assert!(
                error.to_string().to_lowercase().contains("divide by zero"),
                "{error}"
            );
        }
    }
    // A completely row-only fallible or volatile symbol also belongs to
    // its candidate when a different symbol needs aggregate state.
    let full = |value: i64, predicate: &str| {
        format!(
            "WITH t(i,y) AS (VALUES (1,0),(2,{value}),(3,0))
         SELECT n FROM t MATCH_RECOGNIZE (ORDER BY i MEASURES COUNT(*) AS n
             ONE ROW PER MATCH PATTERN (A B C) DEFINE
             A AS i=1, B AS {predicate}, C AS COUNT(A.*)=1)"
        )
    };
    let safe = full(2, "10/y>1");
    assert_eq!(
        run_query_lines(&ctx, &safe, "row-only mixed division").await?,
        ["3"]
    );
    let error =
        run_query_lines(&ctx, &full(0, "10/y>1"), "reached row-only mixed division")
            .await
            .expect_err("row 2 belongs to B");
    assert!(
        error.to_string().to_lowercase().contains("divide by zero"),
        "{error}"
    );
    calls.store(0, Ordering::Relaxed);
    assert_eq!(
        run_query_lines(
            &ctx,
            &full(2, "observe_guarded_row(CAST(y AS BIGINT))"),
            "row-only mixed volatile"
        )
        .await?,
        ["3"]
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.runtime_env().memory_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn nullable_bin_totals_and_counts_use_compact_register_and_slice_reductions()
-> TestResult<()> {
    let sql = "WITH t(seq,qty,item,txt,flag,ts) AS (VALUES
        (1,4,10,'a',true,TIMESTAMP '2026-01-01 00:00:01'),
        (2,2,NULL,NULL,NULL,NULL),
        (3,7,30,'b',false,TIMESTAMP '2026-01-01 00:00:03'),
        (4,1,40,NULL,true,TIMESTAMP '2026-01-01 00:00:04'),
        (5,NULL,50,'c',NULL,NULL),
        (6,2,NULL,NULL,false,NULL)),
        src AS (SELECT seq,qty,item,txt,arrow_cast(txt,'Utf8View') AS tv,flag,ts FROM t)
        SELECT first_seq,total,n,nt,ntv,nf,nts FROM src MATCH_RECOGNIZE (
          ORDER BY seq MEASURES
            FIRST(X.seq) AS first_seq, SUM(X.qty) AS total,
            COUNT(X.item) AS n, COUNT(X.txt) AS nt, COUNT(X.tv) AS ntv,
            COUNT(X.flag) AS nf, COUNT(X.ts) AS nts
          ONE ROW PER MATCH PATTERN (X+) DEFINE X AS SUM(X.qty) <= 8
        ) ORDER BY first_seq";
    let reg_sql = "WITH t(seq,txt) AS (VALUES (1,'a'),(2,NULL),(3,'b'),(4,'c'))
        SELECT f, nt FROM t MATCH_RECOGNIZE (
          ORDER BY seq MEASURES FIRST(X.seq) AS f, COUNT(X.txt) AS nt
          ONE ROW PER MATCH PATTERN (X+) DEFINE X AS COUNT(X.txt) <= 2
        ) ORDER BY f";
    for batch_size in [1, 32] {
        let ctx = RouteConfig::Default.context(batch_size, 1).await?;
        let (rows, plan) =
            run_query_with_plan(&ctx, sql, "native winner publication").await?;
        assert_eq!(rows, ["1 6 1 1 1 1 1", "3 8 3 2 2 2 2", "6 2 0 0 0 1 0"]);
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let line = match_recognize_line(&analyze);
        assert!(
            line.contains("DirectRegister") && line.contains("DirectSliceAgg"),
            "{line}"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "output.winning_register_values"),
            3,
            "{analyze}"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "output.compact_matches"),
            3,
            "{analyze}"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "output.materializations"),
            0,
            "{analyze}"
        );

        let (reg_rows, reg_plan) =
            run_query_with_plan(&ctx, reg_sql, "nullable text DEFINE count reuse")
                .await?;
        assert_eq!(reg_rows, ["1 2", "4 1"]);
        let reg_analyze = DisplayableExecutionPlan::with_metrics(reg_plan.as_ref())
            .indent(true)
            .to_string();
        let reg_line = match_recognize_line(&reg_analyze);
        assert!(reg_line.contains("DirectRegister"), "{reg_line}");
        assert_eq!(
            matcher_metric(reg_plan.as_ref(), "output.winning_register_values"),
            2
        );
        assert_eq!(
            matcher_metric(reg_plan.as_ref(), "output.materializations"),
            0
        );
    }
    Ok(())
}

#[tokio::test]
async fn bounded_slice_counts_qualifying_rows_across_long_excluded_runs() -> TestResult<()>
{
    let sql = "WITH t AS (
        SELECT i, CAST(1 AS INT) AS weight, CASE WHEN i = 2 THEN NULL ELSE i END AS item
        FROM unnest(generate_series(1,100)) AS series(i))
        SELECT total, n FROM t MATCH_RECOGNIZE (
        ORDER BY i MEASURES SUM(X.weight) AS total, COUNT(X.item) AS n
        ONE ROW PER MATCH PATTERN ((X | {- REST -})+) DEFINE X AS SUM(X.weight) <= 3)";
    let ctx = RouteConfig::Default.context(128, 1).await?;
    let (rows, plan) = run_query_with_plan(&ctx, sql, "long excluded suffix").await?;
    assert_eq!(rows, ["3 2"]);
    for key in ["output.winning_register_values", "output.compact_matches"] {
        assert_eq!(matcher_metric(plan.as_ref(), key), 1, "{key}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn string_ordered_direct_predicates_retained_row_extrema_and_window_absorption()
-> TestResult<()> {
    for batch_size in [2, 32] {
        let local = RouteConfig::Default.context(batch_size, 1).await?;
        let deferred = RouteConfig::NoManagedAggregates
            .context(batch_size, 1)
            .await?;

        for cast_type in ["Utf8", "Utf8View"] {
            let sql = format!(
                r#"
WITH raw(part, ord, prio, clerk) AS (
    VALUES
        (1, 10, '2-HIGH',   'C05'),
        (1,  9, '3-MEDIUM', 'C07'),
        (1,  8, '4-NOT',    'C06'),
        (1,  7, '1-URGENT', 'C06'),
        (2, 10, '1-URGENT', 'C05'),
        (2,  9, '2-HIGH',   'C05'),
        (2,  8, '2-HIGH',   'C09'),
        (2,  7, '1-URGENT', 'C04'),
        (3, 10, '1-URGENT', NULL),
        (3,  9, '2-HIGH',   'C05'),
        (3,  8, '1-URGENT', 'C05'),
        (4, 10, '2-HIGH',   'C03'),
        (4,  9, NULL,       'C04'),
        (4,  8, '1-URGENT', 'C02')
), src AS (
    SELECT part, ord,
           arrow_cast(prio, '{cast_type}') AS prio,
           arrow_cast(clerk, '{cast_type}') AS clerk
    FROM raw
)
SELECT part, match_no, first_ord, last_ord, body_cnt
FROM src MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord DESC
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(HEAD.ord) AS first_ord,
        LAST(TAIL.ord) AS last_ord,
        COUNT(BODY.*) AS body_cnt
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (HEAD BODY+ TAIL)
    DEFINE
        HEAD AS TRUE,
        BODY AS prio >= PREV(prio) AND clerk >= MIN(HEAD.clerk),
        TAIL AS prio < MAX(BODY.prio) AND clerk <= MAX(BODY.clerk)
)
ORDER BY part, match_no"#
            );
            let label = format!("retained_row_string_{cast_type}_bs{batch_size}");
            let (rows, plan) = run_query_with_plan(&local, &sql, &label).await?;
            let expected = run_query_lines(&deferred, &sql, &label).await?;
            assert_eq!(rows, expected, "{label}");
            assert_eq!(rows, ["1 1 10 7 2", "2 1 10 7 2"], "{label}");

            let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
                .indent(true)
                .to_string();
            let line = match_recognize_line(&analyze);
            assert_plan_fragments(
                &label,
                line,
                &[
                    "BODY: Incremental{vm:direct-expr}",
                    "TAIL: Incremental{vm:direct-expr}",
                    "@HEAD:Registers",
                    "@BODY:Registers",
                ],
            );
            assert!(
                !line.contains("lane_scan=[generic"),
                "{label}: expected specialized lane scan\n{analyze}"
            );
            assert!(
                !line.contains("Accumulator"),
                "{label}: unexpected Accumulator backend\n{analyze}"
            );
            assert!(
                !analyze.contains("BoundedWindowAggExec"),
                "{label}: PREV window should be absorbed\n{analyze}"
            );
            assert!(
                analyze.contains("HashGroupedOrderExec"),
                "{label}: expected HashGroupedOrderExec after window absorption\n{analyze}"
            );
            assert!(
                matcher_metric(plan.as_ref(), "route.evaluator.direct_expr") > 0,
                "{label}\n{analyze}"
            );
            assert_eq!(
                matcher_metric(plan.as_ref(), "route.evaluator.fallback"),
                0,
                "{label}\n{analyze}"
            );
            assert!(
                matcher_metric(plan.as_ref(), "route.scan.specialized") > 0,
                "{label}\n{analyze}"
            );
        }

        // Ties, NULL-only groups, and ambiguous alternations over Binary + Utf8.
        let edge_sql = r#"
WITH raw(part, ord, tag, payload) AS (
    VALUES
        (1, 1, 'b', X'02'),
        (1, 2, NULL, NULL),
        (1, 3, 'a', X'01'),
        (1, 4, 'a', X'01'),
        (1, 5, 'b', X'02'),
        (2, 1, NULL, NULL),
        (2, 2, NULL, NULL),
        (2, 3, 'z', X'ff')
)
SELECT part, match_no, first_ord, last_ord
FROM raw MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(ord) AS first_ord,
        LAST(ord) AS last_ord
    ONE ROW PER MATCH
    PATTERN ((A | B)+ C)
    DEFINE
        A AS tag IS NULL OR tag >= MIN(A.tag),
        B AS payload IS NULL OR payload <= MAX(B.payload),
        C AS (MIN(A.tag) IS NULL AND MAX(B.payload) IS NULL)
             OR (tag >= MIN(A.tag) AND payload >= MIN(B.payload))
)
ORDER BY part, match_no"#;
        let label = format!("retained_row_ties_and_nulls_bs{batch_size}");
        let (rows, plan) = run_query_with_plan(&local, edge_sql, &label).await?;
        let expected = run_query_lines(&deferred, edge_sql, &label).await?;
        assert_eq!(rows, expected, "{label}");
        assert_eq!(rows, ["1 1 1 5", "2 1 1 3"], "{label}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let line = match_recognize_line(&analyze);
        assert_plan_fragments(
            &label,
            line,
            &[
                "A: Incremental{vm:direct-expr}",
                "B: Incremental{vm:fallback:source-domain}",
                "C: Incremental{vm:fallback:source-domain}",
                "@A:Registers[Compact]",
                "@B:Registers[Compact]",
            ],
        );
        assert!(
            !line.contains("Accumulator"),
            "{label}: unexpected Accumulator backend\n{analyze}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn define_aggregate_order_by_navigation_and_windows_are_rejected() -> TestResult<()>
{
    const INPUT_PREFIX: &str = "
WITH events(ord, prio, val) AS (
    VALUES
        (1, 30, 100::BIGINT),
        (2,  5, 200::BIGINT),
        (3, 10, 300::BIGINT)
)
SELECT first_ord
FROM events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES FIRST(A.ord) AS first_ord
    ONE ROW PER MATCH
    PATTERN (A+)
    DEFINE A AS ";

    for batch_size in [1, 32] {
        let local = RouteConfig::Default.context(batch_size, 1).await?;
        let deferred = RouteConfig::NoManagedAggregates
            .context(batch_size, 1)
            .await?;

        // Pattern navigation and native input windows inside DEFINE aggregate
        // ORDER BY or FILTER must be rejected cleanly on every route.
        for (route_name, ctx) in [("default", &local), ("deferred", &deferred)] {
            for (kind, predicate, expected_err) in [
                (
                    "order_by_prev",
                    "SUM(val ORDER BY PREV(prio, 1, 0)) > 0",
                    "MATCH_RECOGNIZE source DEFINE aggregates cannot contain navigation",
                ),
                (
                    "order_by_first",
                    "SUM(val ORDER BY FIRST(prio)) > 0",
                    "MATCH_RECOGNIZE source DEFINE aggregates cannot contain navigation",
                ),
                (
                    "filter_last",
                    "SUM(val) FILTER (WHERE LAST(A.prio) > 0) > 0",
                    "MATCH_RECOGNIZE source DEFINE aggregates cannot contain navigation",
                ),
                (
                    "order_by_window",
                    "SUM(val ORDER BY LAG(prio, 1, 0) OVER (ORDER BY ord)) > 0",
                    "DEFINE InputExpr cannot contain window expressions",
                ),
            ] {
                let sql = format!("{INPUT_PREFIX}{predicate}\n)");
                let err = run_query_lines(
                    ctx,
                    &sql,
                    &format!("define_agg_{kind}_{route_name}_bs{batch_size}"),
                )
                .await
                .expect_err("nested navigation or window in aggregate must be rejected");
                assert!(
                    err.to_string().contains(expected_err),
                    "{kind} {route_name} bs={batch_size}: {err}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn fallible_define_disjoint_conjunct_does_not_suppress_division_by_zero()
-> TestResult<()> {
    const FALLIBLE_FIRST_QUERY: &str = "
WITH events(ord, x, y) AS (
    VALUES (1, 1, 1), (2, 1, 0)
)
SELECT match_no
FROM events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A+ B)
    DEFINE
        A AS x = 1 AND COUNT(A.*) >= 1,
        B AS (1 / y > 0) AND x = 2
)";
    const GUARDED_FALLIBLE_QUERY: &str = "
WITH events(ord, x, y) AS (
    VALUES (1, 1, 1), (2, 1, 0)
)
SELECT match_no
FROM events
MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A+ B)
    DEFINE
        A AS x = 1 AND COUNT(A.*) >= 1,
        B AS x = 2 AND (1 / y > 0)
)";

    for batch_size in [1, 32] {
        for (route_name, route_cfg) in [
            ("default", RouteConfig::Default),
            ("no_static_extraction", RouteConfig::NoStaticExtraction),
        ] {
            let ctx = route_cfg.context(batch_size, 1).await?;

            let explain = explain_text(
                &ctx,
                FALLIBLE_FIRST_QUERY,
                &format!("fallible_disjoint_explain_{route_name}_bs{batch_size}"),
            )
            .await?;
            assert!(
                explain.contains("pattern=[A+ B]")
                    && !explain.contains("pattern=[A++ B]"),
                "fallible B must not promote A+ B to A++ B ({route_name}, bs={batch_size}):\n{explain}"
            );

            let err = run_query_lines(
                &ctx,
                FALLIBLE_FIRST_QUERY,
                &format!("fallible_disjoint_exec_{route_name}_bs{batch_size}"),
            )
            .await
            .expect_err("division by zero in B must not be suppressed");
            assert!(
                err.to_string()
                    .to_ascii_lowercase()
                    .contains("divide by zero"),
                "expected divide by zero ({route_name}, bs={batch_size}), got: {err}"
            );

            if matches!(route_cfg, RouteConfig::NoStaticExtraction) {
                let unguarded_explain = explain_text(
                    &ctx,
                    GUARDED_FALLIBLE_QUERY,
                    &format!("unguarded_fallible_explain_{route_name}_bs{batch_size}"),
                )
                .await?;
                assert!(
                    unguarded_explain.contains("pattern=[A+ B]")
                        && !unguarded_explain.contains("pattern=[A++ B]"),
                    "without static extraction, unguarded fallible B must not promote A+ B (bs={batch_size}):\n{unguarded_explain}"
                );
            }
        }
    }
    Ok(())
}
