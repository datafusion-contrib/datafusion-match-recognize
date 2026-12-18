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

//! Chained matchers, one-row summaries, structured casts, and navigation round trips.

use super::*;

#[tokio::test]
async fn chained_one_row_and_row_stream_matchers_roundtrip() -> Result<()> {
    let ctx = export_context().await?;
    let chained_one_row = sql_plan(
        &ctx,
        r#"
        WITH first_pass AS (
            SELECT k, first_ts, last_price
            FROM export_input
            MATCH_RECOGNIZE (
                PARTITION BY k
                ORDER BY ts
                MEASURES
                    FIRST(A.ts) AS first_ts,
                    LAST(A.price) AS last_price
                ONE ROW PER MATCH
                AFTER MATCH SKIP PAST LAST ROW
                PATTERN (A)
                DEFINE A AS price > 0
            )
        )
        SELECT k, start_ts, peak_price, run_len
        FROM first_pass
        MATCH_RECOGNIZE (
            PARTITION BY k
            ORDER BY first_ts
            MEASURES
                FIRST(RISE.first_ts) AS start_ts,
                LAST(RISE.last_price) AS peak_price,
                COUNT(*) AS run_len
            ONE ROW PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (START RISE+)
            DEFINE
                START AS last_price > 0,
                RISE AS last_price > PREV(last_price)
        )
        ORDER BY k, start_ts
        "#,
    )
    .await?;
    let one_row_columns = [
        ("k", DataType::Int64, true),
        ("start_ts", DataType::Int64, true),
        ("peak_price", DataType::Int64, true),
        ("run_len", DataType::Int64, false),
    ];
    let one_row_expected = [
        vec![1_i64.into(), 2_i64.into(), 20_i64.into(), 2_i64.into()],
        vec![2_i64.into(), 2_i64.into(), 7_i64.into(), 3_i64.into()],
    ];
    let optimized = ctx.state().optimize(&chained_one_row)?;
    for plan in [chained_one_row, optimized] {
        assert_roundtrip_output(&ctx, plan.clone(), &one_row_columns, &one_row_expected)
            .await?;
        // Double round-trip (export -> import -> optimize -> export -> import)
        // confirms the sanitizing projection remains exportable as a source boundary.
        let exported = to_substrait_plan_with_match_recognize(&plan, &ctx.state())?;
        let imported =
            from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
        let reoptimized = ctx.state().optimize(&imported)?;
        assert_roundtrip_output(&ctx, reoptimized, &one_row_columns, &one_row_expected)
            .await?;
    }

    let chained_all_rows = sql_plan(
        &ctx,
        r#"
        WITH first_pass AS (
            SELECT k, ts, price, mn, cls
            FROM export_input
            MATCH_RECOGNIZE (
                PARTITION BY k
                ORDER BY ts
                MEASURES
                    MATCH_NUMBER() AS mn,
                    CLASSIFIER() AS cls
                ALL ROWS PER MATCH
                AFTER MATCH SKIP PAST LAST ROW
                PATTERN (LOW HIGH)
                DEFINE
                    LOW AS price <= 10,
                    HIGH AS price > 5
            )
        )
        SELECT k, first_mn, last_cls, total_price
        FROM first_pass
        MATCH_RECOGNIZE (
            PARTITION BY k
            ORDER BY ts
            MEASURES
                FIRST(S.mn) AS first_mn,
                LAST(S.cls) AS last_cls,
                SUM(DISTINCT S.price) AS total_price
            ONE ROW PER MATCH
            PATTERN (S+)
            DEFINE S AS mn >= 1
        )
        ORDER BY k
        "#,
    )
    .await?;
    let all_rows_columns = [
        ("k", DataType::Int64, true),
        ("first_mn", DataType::Int64, true),
        ("last_cls", DataType::Utf8, true),
        ("total_price", DataType::Int64, true),
    ];
    let all_rows_expected = [
        vec![1_i64.into(), 1_i64.into(), "HIGH".into(), 30_i64.into()],
        vec![2_i64.into(), 1_i64.into(), "HIGH".into(), 11_i64.into()],
    ];
    assert_direct_and_optimized_roundtrip_output(
        &ctx,
        chained_all_rows,
        &all_rows_columns,
        &all_rows_expected,
    )
    .await
}

#[tokio::test]
async fn aliased_reserved_inputs_and_table_symbol_qualifiers_roundtrip() -> Result<()> {
    let ctx = export_context().await?;
    ctx.register_batch(
        "__mr_raw_source",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts", DataType::Int64, false),
                Field::new("__mr_value", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30])),
            ],
        )?,
    )?;

    // User aliased both the reserved table qualifier and reserved column name
    // before MATCH_RECOGNIZE; Substrait strips both aliases.
    let aliased_reserved = sql_plan(
        &ctx,
        r#"
        WITH clean AS (
            SELECT ts, __mr_value AS v FROM __mr_raw_source
        )
        SELECT last_v, cnt
        FROM clean
        MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES LAST(A.v) AS last_v, COUNT(*) AS cnt
            ONE ROW PER MATCH
            PATTERN (A+)
            DEFINE A AS v >= 10
        )
        "#,
    )
    .await?;
    assert_direct_and_optimized_roundtrip_output(
        &ctx,
        aliased_reserved.clone(),
        &[
            ("last_v", DataType::Int64, true),
            ("cnt", DataType::Int64, false),
        ],
        &[vec![30_i64.into(), 3_i64.into()]],
    )
    .await?;

    // CTE hides table name `t` so pattern symbol `t` is valid in SQL;
    // Substrait drops `SubqueryAlias: clean` and restores qualifier `t`.
    let aliased_qualifier = sql_plan(
        &ctx,
        r#"
        WITH clean AS (
            SELECT company, ts, price FROM t
        )
        SELECT company, cnt
        FROM clean
        MATCH_RECOGNIZE (
            PARTITION BY company
            ORDER BY ts
            MEASURES COUNT(*) AS cnt
            ONE ROW PER MATCH
            PATTERN (t+)
            DEFINE t AS price > 0
        )
        "#,
    )
    .await?;
    assert_direct_and_optimized_roundtrip_output(
        &ctx,
        aliased_qualifier,
        &[
            ("company", DataType::Utf8, true),
            ("cnt", DataType::Int64, false),
        ],
        &[vec!["acme".into(), 3_i64.into()]],
    )
    .await?;

    // CompletePlan (semantic_node=false) continues to reject reserved __mr_*
    // columns on its input schema rather than renaming them silently.
    let exported =
        to_substrait_plan_with_match_recognize(&aliased_reserved, &ctx.state())?;
    let mut complete = root_payload(&exported)?;
    complete.semantic_node = false;
    complete.semantic_node_finalizes_one_row = false;
    complete.retained_passthrough_input_fields.clear();
    complete.prepared_output_fields.clear();
    complete.summary_output_fields.clear();
    let mut complete_plan = (*exported).clone();
    complete_plan.relations = plan_for_payload(complete).relations;
    let Some(plan_rel::RelType::Rel(root)) = &mut complete_plan.relations[0].rel_type
    else {
        panic!("expected root relation");
    };
    let Some(RelType::ExtensionSingle(extension)) = &mut root.rel_type else {
        panic!("expected extension relation");
    };
    let Some(RelType::Read(read)) = &mut extension.input.as_mut().unwrap().rel_type
    else {
        panic!("expected read relation");
    };
    read.read_type = Some(ReadType::NamedTable(NamedTable {
        names: vec!["__mr_raw_source".to_string()],
        advanced_extension: None,
    }));
    read.base_schema = Some(named_struct(vec![
        ("ts", i64_type()),
        ("__mr_value", i64_type()),
    ]));
    let error = from_substrait_plan_with_match_recognize(&ctx.state(), &complete_plan)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("reserved internal prefix"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn one_row_summary_roundtrip_preserves_identities_across_stored_column_shifts()
-> Result<()> {
    let builder =
        datafusion::execution::SessionStateBuilder::new().with_default_features();
    let ctx = new_match_recognize_context(builder)?;
    ctx.register_batch(
        "t",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("k", DataType::Int64, false),
                Field::new("ts", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![1, 1, 1, 2])),
                Arc::new(Int64Array::from(vec![1, 2, 10, 3])),
            ],
        )?,
    )?;

    // SQL planning sees SubqueryAlias(clean, TableScan(t)); Substrait import
    // preserves the unwrapped TableScan(t) even when table `t` shares a pattern
    // symbol name.
    let direct_unreferenced_id = sql_plan(
        &ctx,
        "SELECT * FROM t AS clean MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES COUNT(t.id) AS c1, COUNT(t.*) AS c2, COUNT(u.*) AS c3
            ONE ROW PER MATCH
            PATTERN (t+ u*)
            DEFINE t AS ts < 10, u AS ts >= 10
        )",
    )
    .await?;
    assert_direct_and_optimized_roundtrip_output(
        &ctx,
        direct_unreferenced_id,
        &[
            ("c1", DataType::Int64, false),
            ("c2", DataType::Int64, false),
            ("c3", DataType::Int64, false),
        ],
        &[vec![3_i64.into(), 3_i64.into(), 1_i64.into()]],
    )
    .await?;

    for (sql, columns, expected_rows) in [
        (
            "SELECT * FROM t AS clean MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES COUNT(t.id) AS c1, COUNT(t.*) AS c2, COUNT(u.*) AS c3
                ONE ROW PER MATCH
                PATTERN (t+ u*)
                DEFINE t AS id > 0 AND ts < 10, u AS ts >= 10
            )",
            vec![
                ("c1", DataType::Int64, false),
                ("c2", DataType::Int64, false),
                ("c3", DataType::Int64, false),
            ],
            vec![vec![3_i64.into(), 3_i64.into(), 1_i64.into()]],
        ),
        (
            "SELECT * FROM t AS clean MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES COUNT(t.id) AS c1, SUM(u.ts) AS s2
                ONE ROW PER MATCH
                PATTERN (t+ u*)
                DEFINE t AS id > 0 AND ts < 10, u AS ts >= 10
            )",
            vec![
                ("c1", DataType::Int64, false),
                ("s2", DataType::Int64, true),
            ],
            vec![vec![3_i64.into(), 10_i64.into()]],
        ),
        // SQL planning sees a CTE Projection (stored_columns=false),
        // while optimization eliminates it before export so import sees
        // TableScan(t) (stored_columns=true). Keeping `id` referenced in DEFINE
        // prevents `OptimizeProjections` from pruning `id` out of the scan when
        // `SELECT c2` prunes `c1` (`COUNT(A.id)`), directly exercising the
        // `__mr_count_summary_1` -> `__mr_count_summary_0` slot shift on import.
        (
            "WITH clean AS (SELECT id, ts FROM t)
            SELECT c2 FROM clean MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES COUNT(A.id) AS c1, COUNT(A.*) AS c2, COUNT(B.*) AS c3
                ONE ROW PER MATCH
                PATTERN (A+ B*)
                DEFINE A AS id > 0 AND ts < 10, B AS ts >= 10
            )",
            vec![("c2", DataType::Int64, false)],
            vec![vec![3_i64.into()]],
        ),
        (
            "WITH clean AS (SELECT id, ts FROM t)
            SELECT * FROM clean MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES COUNT(A.id) AS c1, COUNT(A.*) AS c2, COUNT(B.*) AS c3
                ONE ROW PER MATCH
                PATTERN (A+ B*)
                DEFINE A AS ts < 10, B AS ts >= 10
            )",
            vec![
                ("c1", DataType::Int64, false),
                ("c2", DataType::Int64, false),
                ("c3", DataType::Int64, false),
            ],
            vec![vec![3_i64.into(), 3_i64.into(), 1_i64.into()]],
        ),
        (
            "WITH clean AS (SELECT id + 0 AS id, ts FROM t)
            SELECT c2 FROM clean MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES COUNT(A.id) AS c1, COUNT(A.*) AS c2, COUNT(B.*) AS c3
                ONE ROW PER MATCH
                PATTERN (A+ B*)
                DEFINE A AS id > 0 AND ts < 10, B AS ts >= 10
            )",
            vec![("c2", DataType::Int64, false)],
            vec![vec![3_i64.into()]],
        ),
        (
            "WITH clean AS (SELECT id + 0 AS id, ts FROM t)
            SELECT * FROM clean MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES COUNT(A.id) AS c1, COUNT(A.*) AS c2, COUNT(B.*) AS c3
                ONE ROW PER MATCH
                PATTERN (A+ B*)
                DEFINE A AS ts < 10, B AS ts >= 10
            )",
            vec![
                ("c1", DataType::Int64, false),
                ("c2", DataType::Int64, false),
                ("c3", DataType::Int64, false),
            ],
            vec![vec![3_i64.into(), 3_i64.into(), 1_i64.into()]],
        ),
        // Filter pushdown below MATCH_RECOGNIZE flips TableScan -> Filter
        // (stored_columns true -> false) without any qualifier collision.
        (
            "SELECT k, c1, c2, c3 FROM t MATCH_RECOGNIZE (
                PARTITION BY k ORDER BY ts
                MEASURES COUNT(A.id) AS c1, COUNT(A.*) AS c2, COUNT(B.*) AS c3
                ONE ROW PER MATCH
                PATTERN (A+ B*)
                DEFINE A AS id > 0 AND ts < 10, B AS ts >= 10
            ) WHERE k = 1",
            vec![
                ("k", DataType::Int64, true),
                ("c1", DataType::Int64, false),
                ("c2", DataType::Int64, false),
                ("c3", DataType::Int64, false),
            ],
            vec![vec![1_i64.into(), 2_i64.into(), 2_i64.into(), 1_i64.into()]],
        ),
    ] {
        let direct = sql_plan(&ctx, sql).await?;
        assert_direct_and_optimized_roundtrip_output(
            &ctx,
            direct,
            &columns,
            &expected_rows,
        )
        .await?;
    }

    // Pruned source column (`t.id`) dropped by MatchRecognizeProjectionPushdown
    // (over TableScan and Filter) or SimplifyExpressions (`id IS NOT NULL`)
    // must be recovered on Substrait export.
    for (sql, columns, expected_rows) in [
        (
            "SELECT c2 FROM t MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES SUM(A.id) AS s1, COUNT(A.*) AS c2
                ONE ROW PER MATCH PATTERN (A+ B*)
                DEFINE A AS ts < 10, B AS ts >= 10
            )",
            vec![("c2", DataType::Int64, false)],
            vec![vec![3_i64.into()]],
        ),
        (
            "SELECT k, c2 FROM t MATCH_RECOGNIZE (
                PARTITION BY k ORDER BY ts
                MEASURES SUM(A.id) AS s1, COUNT(A.*) AS c2
                ONE ROW PER MATCH PATTERN (A+ B*)
                DEFINE A AS ts < 10, B AS ts >= 10
            ) WHERE k = 1",
            vec![("k", DataType::Int64, true), ("c2", DataType::Int64, false)],
            vec![vec![1_i64.into(), 2_i64.into()]],
        ),
        (
            "SELECT c1 FROM t MATCH_RECOGNIZE (
                ORDER BY ts MEASURES COUNT(*) AS c1
                ONE ROW PER MATCH PATTERN (A+)
                DEFINE A AS id IS NOT NULL
            )",
            vec![("c1", DataType::Int64, false)],
            vec![vec![4_i64.into()]],
        ),
    ] {
        let direct = sql_plan(&ctx, sql).await?;
        let optimized = ctx.state().optimize(&direct)?;
        let mut pruned_scan = false;
        optimized.apply(|plan| {
            if let LogicalPlan::TableScan(scan) = plan
                && scan
                    .projected_schema
                    .index_of_column(&Column::new(Some("t"), "id"))
                    .is_err()
            {
                pruned_scan = true;
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        assert!(
            pruned_scan,
            "expected OptimizeProjections to prune `t.id`:\n{}",
            optimized.display_indent()
        );
        assert_roundtrip_output(&ctx, direct, &columns, &expected_rows).await?;
        assert_roundtrip_output(&ctx, optimized, &columns, &expected_rows).await?;
    }
    Ok(())
}

#[tokio::test]
async fn structured_struct_casts_export_only_names_a_bare_type_preserves() -> Result<()> {
    let ctx = context_with_input().await?;
    for (fields, preserved) in [(["c0", "c1"], true), (["x", "y"], false)] {
        let [first, second] = fields;
        let cast = format!("CAST(A.s AS STRUCT<{first} BIGINT, {second} BIGINT>)");
        for (measure, define) in [
            (cast.as_str(), "true".to_string()),
            ("LAST(A.ts)", format!("{cast} IS NOT NULL")),
        ] {
            let sql = format!(
                "WITH src AS (
                    SELECT ts, named_struct('{first}', price, '{second}', ts) AS s FROM t)
                SELECT v FROM src MATCH_RECOGNIZE (
                    ORDER BY ts MEASURES {measure} AS v
                    ONE ROW PER MATCH PATTERN (A+) DEFINE A AS {define})"
            );
            let plan = sql_plan(&ctx, &sql).await?;
            if preserved {
                assert_eq!(
                    roundtrip_rows(&ctx, &plan).await?,
                    plan_rows(&ctx, plan).await?,
                    "{sql}"
                );
            } else {
                // A bare Substrait type would rename the fields to c0 and c1.
                assert_export_rejected(&ctx, &plan, "cannot preserve CAST target type");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn structured_timestamptz_casts_require_utc_timezone() -> Result<()> {
    let ctx = context_with_input().await?;
    for (tz, preserved) in [
        ("UTC", true),
        ("America/New_York", false),
        ("+02:00", false),
    ] {
        ctx.sql(&format!("SET datafusion.execution.time_zone = '{tz}'"))
            .await?
            .collect()
            .await?;
        let cast = "CAST(A.ts_text AS TIMESTAMPTZ)";
        for (measure, define) in [
            (cast, "true".to_string()),
            ("LAST(A.ts)", format!("{cast} IS NOT NULL")),
        ] {
            let sql = format!(
                "WITH src AS (
                    SELECT ts, '2024-01-01 00:00:00' AS ts_text FROM t)
                SELECT v FROM src MATCH_RECOGNIZE (
                    ORDER BY ts MEASURES {measure} AS v
                    ONE ROW PER MATCH PATTERN (A+) DEFINE A AS {define})"
            );
            let plan = sql_plan(&ctx, &sql).await?;
            if preserved {
                assert_eq!(
                    roundtrip_rows(&ctx, &plan).await?,
                    plan_rows(&ctx, plan).await?,
                    "{tz}: {sql}"
                );
            } else {
                assert_export_rejected(&ctx, &plan, "cannot preserve CAST target type");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn normalize_summary_expr_desugars_simple_case_before_child_literal_rewrites()
-> Result<()> {
    use crate::substrait::consumer::normalize_wire_expr;
    use datafusion::common::ScalarValue;

    let ctx = context_with_input().await?;
    let state = ctx.state();
    let summary_schema = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new("price", DataType::Int64, true),
        Field::new("d", DataType::Date64, true),
        Field::new("v", DataType::Int64, true),
    ]))?);
    let simple_case = |base: Expr, when: Expr, then: Expr, else_expr: Option<Expr>| {
        Expr::Case(expr::Case {
            expr: Some(Box::new(base)),
            when_then_expr: vec![(Box::new(when), Box::new(then))],
            else_expr: else_expr.map(Box::new),
        })
    };
    let arm_count = |expression: &Expr| match expression {
        Expr::Case(case) => {
            assert!(case.expr.is_none(), "expected searched CASE: {case:?}");
            case.when_then_expr.len()
        }
        other => panic!("expected CASE expression, got {other:?}"),
    };

    let cases = [
        (
            "date64 literal with else",
            simple_case(
                col("d"),
                lit(ScalarValue::Date64(Some(86_400_000))),
                lit(1_i64),
                Some(lit(0_i64)),
            ),
            1,
            1,
        ),
        (
            "date64 literal without else",
            simple_case(
                col("d"),
                lit(ScalarValue::Date64(Some(86_400_000))),
                lit(1_i64),
                None,
            ),
            1,
            1,
        ),
        (
            "cast untyped null with else",
            simple_case(
                col("price"),
                Expr::Cast(expr::Cast::new(
                    Box::new(lit(ScalarValue::Null)),
                    DataType::Int64,
                )),
                lit(1_i64),
                Some(lit(0_i64)),
            ),
            2,
            1,
        ),
        (
            "cast untyped null without else",
            simple_case(
                col("price"),
                Expr::Cast(expr::Cast::new(
                    Box::new(lit(ScalarValue::Null)),
                    DataType::Int64,
                )),
                lit(1_i64),
                None,
            ),
            2,
            1,
        ),
        (
            "aliased non-null literal preserves guard",
            simple_case(
                col("price"),
                lit(1_i64).alias("a"),
                lit(10_i64),
                Some(lit(0_i64)),
            ),
            2,
            2,
        ),
        (
            "non-inert arithmetic preserves guard",
            simple_case(
                col("price"),
                col("v") + lit(1_i64),
                lit(1_i64),
                Some(lit(0_i64)),
            ),
            2,
            2,
        ),
        (
            "nested simple case with cast null and date64",
            simple_case(
                simple_case(
                    col("price"),
                    Expr::Cast(expr::Cast::new(
                        Box::new(lit(ScalarValue::Null)),
                        DataType::Int64,
                    )),
                    lit(1_i64),
                    Some(lit(2_i64)),
                ),
                lit(1_i64),
                simple_case(
                    col("d"),
                    lit(ScalarValue::Date64(Some(86_400_000))),
                    lit(10_i64),
                    Some(lit(20_i64)),
                ),
                Some(lit(0_i64)),
            ),
            1,
            1,
        ),
    ];

    for (label, expression, expected_wire_arms, expected_normalized_arms) in cases {
        let mut producer = MatchRecognizeSubstraitProducer::new(&state);
        let encoded = producer.handle_expr(&expression, &summary_schema)?;
        let extensions = producer.get_extensions();
        let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
        let decoded = consumer
            .consume_expression(&encoded, summary_schema.as_ref())
            .await?;
        assert_eq!(arm_count(&decoded), expected_wire_arms, "{label} wire arms");

        let normalized_planned =
            normalize_wire_expr(expression, summary_schema.as_ref())?;
        let normalized_decoded = normalize_wire_expr(decoded, summary_schema.as_ref())?;
        assert_eq!(
            arm_count(&normalized_planned),
            expected_normalized_arms,
            "{label} normalized arms"
        );
        assert_eq!(
            normalized_planned, normalized_decoded,
            "{label}: planned and wire-decoded summary identities must match"
        );
    }
    Ok(())
}

fn project_native_one_row_summaries(
    native: LogicalPlan,
    aliases: &[&str],
) -> Result<LogicalPlan> {
    let proj: Vec<_> = {
        let node = match_recognize_node(&native).expect("native one-row matcher");
        assert!(node.program().output().finalizes_selected_summaries());
        let summaries = node.program().selected_match_summaries();
        assert_eq!(summaries.len(), aliases.len());
        summaries
            .iter()
            .zip(aliases)
            .map(|(summary, alias)| col(summary.column_name()).alias(*alias))
            .collect()
    };
    LogicalPlanBuilder::from(native).project(proj)?.build()
}

#[tokio::test]
async fn one_row_case_summary_roundtrips_date64_and_cast_null_when_operands() -> Result<()>
{
    use crate::core::RepetitionQuantifier;
    use crate::planning::DefaultMatchRecognizePlanningContext;
    use datafusion::arrow::array::Date64Array;
    use datafusion::common::ScalarValue;
    use proto::expression::literal::LiteralType;

    fn eq_rhs(clause: &proto::expression::if_then::IfClause) -> &Expression {
        use proto::function_argument::ArgType;

        let Some(Expression {
            rex_type: Some(RexType::ScalarFunction(func)),
        }) = clause.r#if.as_ref()
        else {
            panic!(
                "expected scalar function arm condition, got {:?}",
                clause.r#if
            );
        };
        assert_eq!(
            func.arguments.len(),
            2,
            "expected binary equality condition"
        );
        let Some(ArgType::Value(rhs)) = func.arguments[1].arg_type.as_ref() else {
            panic!("expected expression RHS, got {:?}", func.arguments[1]);
        };
        rhs
    }

    async fn assert_if_then_summaries_roundtrip(
        ctx: &SessionContext,
        direct: LogicalPlan,
        aliases: &[&str],
        expect_else: &[bool],
        expected_row: Vec<ScalarValue>,
        check_if_then: impl Fn(&proto::expression::IfThen),
    ) -> Result<()> {
        let state = ctx.state();
        let columns: Vec<_> = aliases
            .iter()
            .map(|&name| (name, DataType::Int64, true))
            .collect();
        let expected = [expected_row];
        let optimized = state.optimize(&direct)?;
        for plan in [direct, optimized] {
            let exported = to_substrait_plan_with_match_recognize(&plan, &state)?;
            let summary_fields = root_payload(&exported)?.summary_output_fields;
            assert_eq!(summary_fields.len(), expect_else.len());
            for (field, &has_else) in summary_fields.iter().zip(expect_else) {
                assert_eq!(field.args.len(), 1);
                let Some(RexType::IfThen(if_then)) = &field.args[0].rex_type else {
                    panic!(
                        "expected RexType::IfThen summary arg, got {:?}",
                        field.args[0].rex_type
                    );
                };
                assert_eq!(if_then.r#else.is_some(), has_else);
                check_if_then(if_then.as_ref());
            }
            assert_roundtrip_output(ctx, plan, &columns, &expected).await?;
        }
        Ok(())
    }

    let ctx = context_with_input().await?;
    ctx.register_batch(
        "case_null_input",
        RecordBatch::try_from_iter([
            ("ts", Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef),
            (
                "price",
                Arc::new(Int64Array::from(vec![Some(10), None, Some(14)])) as ArrayRef,
            ),
        ])?,
    )?;

    // Direction 1: `LAST(CASE A.price WHEN CAST(NULL AS BIGINT) THEN ...)` inside a
    // native OneRowNode summary. Export emits a 2-arm IfThen (leading IS NULL guard +
    // typed NULL equality) while spec.measures encodes CAST(NULL AS BIGINT) as a typed
    // NULL literal; import reconciles them via strip_wire_ambiguous_null_base_guard.
    let ordinary_cast_null = sql_plan(
        &ctx,
        "SELECT total, without_else
        FROM case_null_input MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES
                LAST(CASE A.price WHEN CAST(NULL AS BIGINT) THEN 1 ELSE 2 END) AS total,
                LAST(CASE A.price WHEN CAST(NULL AS BIGINT) THEN 1 END) AS without_else
            ONE ROW PER MATCH
            PATTERN (A+)
            DEFINE A AS true
        )",
    )
    .await?;
    let cast_null_aliases = ["total", "without_else"];
    let cast_null_direct = project_native_one_row_summaries(
        native_one_row_node(&ordinary_cast_null)?,
        &cast_null_aliases,
    )?;
    assert_if_then_summaries_roundtrip(
        &ctx,
        cast_null_direct,
        &cast_null_aliases,
        &[true, false],
        vec![2_i64.into(), ScalarValue::Int64(None)],
        |if_then| {
            assert_eq!(
                if_then.ifs.len(),
                2,
                "expected IS NULL guard + typed NULL equality arm"
            );
            assert!(matches!(
                if_then.ifs[0].r#if.as_ref().and_then(|e| e.rex_type.as_ref()),
                Some(RexType::ScalarFunction(func)) if func.arguments.len() == 1
            ));
            assert!(matches!(
                &eq_rhs(&if_then.ifs[1]).rex_type,
                Some(RexType::Literal(literal))
                    if matches!(
                        &literal.literal_type,
                        Some(LiteralType::Null(ty))
                            if matches!(&ty.kind, Some(r#type::Kind::I64(_)))
                    )
            ));
        },
    )
    .await?;

    // Direction 2: `LAST`/`FIRST(CASE A.value WHEN <Date64 literal> THEN ...)` inside a
    // native OneRowNode summary. Export emits a 1-arm IfThen (inert Date64 literal encoded
    // as CAST(i64 AS Date64)) while spec.measures re-plans with a non-inert CAST WHEN
    // operand; import reconciles them via strip_wire_ambiguous_null_base_guard.
    ctx.register_batch(
        "date64_case_input",
        RecordBatch::try_from_iter([
            ("ord", Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef),
            (
                "value",
                Arc::new(Date64Array::from(vec![
                    None,
                    Some(86_400_000_i64),
                    Some(172_800_000_i64),
                ])) as ArrayRef,
            ),
        ])?,
    )?;
    let date64_input = ctx.table("date64_case_input").await?.logical_plan().clone();
    let date64_case_summary = |last: bool, else_expr: Option<BoundMatchExpr>| {
        let case_expr = Box::new(BoundMatchExpr::Case {
            expr: Some(Box::new(BoundMatchExpr::PatternField(
                MatchPatternFieldRef {
                    symbol: "A".to_string(),
                    column: Column::from_name("value"),
                },
            ))),
            when_then: vec![(
                BoundMatchExpr::Literal(ScalarValue::Date64(Some(172_800_000))),
                BoundMatchExpr::Literal(ScalarValue::Int64(Some(10))),
            )],
            else_expr: else_expr.map(Box::new),
        });
        BoundMatchExpr::Navigation(if last {
            MatchNavigation::Last {
                expr: case_expr,
                offset: None,
            }
        } else {
            MatchNavigation::First {
                expr: case_expr,
                offset: None,
            }
        })
    };
    let date64_spec = BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![MatchRecognizeSortExpr {
            expr: BoundMatchExpr::InputColumn(Column::from_name("ord")),
            direction: MatchRecognizeSortDirection::Asc,
            null_ordering: MatchRecognizeNullOrdering::Last,
        }],
        source_rows_per_match: RowsPerMatch::OneRow,
        after_match_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
            RepetitionQuantifier::OneOrMore,
        ),
        symbols: vec!["A".to_string()],
        definitions: vec![MatchRecognizeDefinition {
            symbol: "A".to_string(),
            predicate: BoundMatchExpr::Literal(ScalarValue::Boolean(Some(true))),
        }],
        measures: [
            ("matched_with_else", true, true),
            ("matched_without_else", true, false),
            ("null_with_else", false, true),
            ("null_without_else", false, false),
        ]
        .into_iter()
        .map(|(name, last, has_else)| MatchRecognizeMeasure {
            name: Some(name.to_string()),
            expression: date64_case_summary(
                last,
                has_else.then(|| BoundMatchExpr::Literal(ScalarValue::Int64(Some(1)))),
            ),
        })
        .collect(),
    };
    let date64_native =
        plan_match_recognize_native_one_row_node_from_source_with_capabilities(
            &mut DefaultMatchRecognizePlanningContext::new(),
            date64_input,
            date64_spec,
            MatchRecognizePlanningCapabilities::default(),
        )?;
    let date64_aliases = [
        "matched_with_else",
        "matched_without_else",
        "null_with_else",
        "null_without_else",
    ];
    let date64_direct = project_native_one_row_summaries(date64_native, &date64_aliases)?;
    assert_if_then_summaries_roundtrip(
        &ctx,
        date64_direct,
        &date64_aliases,
        &[true, false, true, false],
        vec![
            10_i64.into(),
            10_i64.into(),
            1_i64.into(),
            ScalarValue::Int64(None),
        ],
        |if_then| {
            assert_eq!(if_then.ifs.len(), 1, "expected single Date64 equality arm");
            assert!(matches!(
                &eq_rhs(&if_then.ifs[0]).rex_type,
                Some(RexType::Cast(cast))
                    if matches!(
                        cast.r#type.as_ref().and_then(|ty| ty.kind.as_ref()),
                        Some(r#type::Kind::Date(date))
                            if date.type_variation_reference == DATE_64_TYPE_VARIATION_REF
                    ) && matches!(
                        cast.input.as_deref().and_then(|e| e.rex_type.as_ref()),
                        Some(RexType::Literal(literal))
                            if matches!(
                                &literal.literal_type,
                                Some(LiteralType::I64(172_800_000))
                            )
                    )
            ));
        },
    )
    .await
}

#[tokio::test]
async fn one_row_unqualified_simple_case_over_not_null_columns_roundtrips() -> Result<()>
{
    let ctx = context_with_input().await?;
    let c = |v: &[i64]| Arc::new(Int64Array::from(v.to_vec())) as ArrayRef;
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("ts", c(&[1, 2, 3]), false),
        ("price", c(&[2, 10, 4]), false),
    ])?;
    ctx.register_batch("not_null_case_input", batch)?;
    let ordinary = sql_plan(
        &ctx,
        "SELECT s_else, s_no_else, s_qual FROM not_null_case_input MATCH_RECOGNIZE (
             ORDER BY ts MEASURES
                 SUM(CASE price WHEN ts + 1 THEN 1 ELSE 0 END) AS s_else,
                 SUM(CASE price WHEN ts + 1 THEN 1 END) AS s_no_else,
                 SUM(CASE A.price WHEN A.ts + 1 THEN 1 ELSE 0 END) AS s_qual
             ONE ROW PER MATCH PATTERN (A+) DEFINE A AS true)",
    )
    .await?;
    let native = native_one_row_node(&ordinary)?;
    let aliases = ["s_else", "s_no_else", "s_qual"];
    let direct = project_native_one_row_summaries(native.clone(), &aliases)?;
    let state = ctx.state();
    let cols = aliases.map(|n| (n, DataType::Int64, true));
    let exp = [vec![2_i64.into(), 2_i64.into(), 2_i64.into()]];
    let check_arms = |fs: &[payload::SummaryOutputField], n| {
        let ok = |f: &payload::SummaryOutputField| matches!(&f.args[0].rex_type, Some(RexType::IfThen(it)) if it.ifs.len() == n);
        assert!(fs.len() == 3 && fs.iter().all(ok));
    };
    let opt = state.optimize(&direct)?;
    for plan in [direct, opt] {
        let exported = to_substrait_plan_with_match_recognize(&plan, &state)?;
        check_arms(&root_payload(&exported)?.summary_output_fields, 1);
        assert_roundtrip_output(&ctx, plan, &cols, &exp).await?;
    }

    // Legacy V0 compatibility: decode 2-arm IS NULL-guarded summary args over NOT NULL columns.
    let mut prod = MatchRecognizeSubstraitProducer::new(&state);
    let mut root = prod.handle_plan(&native)?;
    let Some(RelType::ExtensionSingle(ext)) = &mut root.rel_type else {
        panic!()
    };
    let mut legacy = decode_detail_payload(ext.detail.as_ref().unwrap())?;
    let src_s = match_recognize_node(&ordinary)
        .unwrap()
        .bound_source()
        .unwrap()
        .input()
        .schema();
    let leg_s = MatchRecognizeOutputSpec::full_from(src_s, &["A".into()])
        .build_df_schema(src_s)?;
    let b = Box::new;
    let when = vec![(b(col("ts") + lit(1_i64)), b(lit(1_i64)))];
    let case = |e: Option<Expr>| {
        Expr::Case(expr::Case::new(
            Some(b(col("price"))),
            when.clone(),
            e.map(b),
        ))
    };
    let g_else = prod.handle_expr(&case(Some(lit(0_i64))), &leg_s)?;
    let g_none = prod.handle_expr(&case(None), &leg_s)?;
    legacy.summary_output_fields[0].args = vec![g_else.clone()];
    legacy.summary_output_fields[1].args = vec![g_none];
    legacy.summary_output_fields[2].args = vec![g_else];
    check_arms(&legacy.summary_output_fields, 2);
    ext.detail = Some(encode_detail(legacy));
    let names = to_substrait_named_struct(&mut prod, native.schema())?.names;
    let rel = plan_rel::RelType::Root(RelRoot {
        input: Some(*root),
        names,
    });
    let legacy_plan = Plan {
        version: Some(version::version_with_producer("datafusion")),
        extensions: prod.get_extensions().into(),
        relations: vec![PlanRel {
            rel_type: Some(rel),
        }],
        expected_type_urls: vec![MATCH_RECOGNIZE_TYPE_URL.to_string()],
        ..Default::default()
    };
    let imp = from_substrait_plan_with_match_recognize(&state, &legacy_plan).await?;
    assert_eq!(plan_rows(&ctx, imp).await?, plan_rows(&ctx, native).await?);

    // Non-matching leading `IS NULL` arm over NOT NULL base must not be stripped.
    let eq_arm = (
        b(Expr::eq(col("price"), col("ts") + lit(1_i64))),
        b(lit(1_i64)),
    );
    let distinct = Expr::Case(expr::Case::new(
        None,
        vec![(b(col("price").is_null()), b(lit(99_i64))), eq_arm],
        Some(b(lit(0_i64))),
    ));
    assert!(matches!(
        consumer::normalize_wire_expr(distinct, src_s)?,
        Expr::Case(c) if c.when_then_expr.len() == 2
    ));
    Ok(())
}

#[tokio::test]
async fn one_row_colliding_non_volatile_summaries_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    let body = "FROM t MATCH_RECOGNIZE (
        ORDER BY ts
        MEASURES
            SUM(CASE A.price WHEN 10 THEN 1 ELSE 0 END) AS s1,
            SUM(CASE WHEN A.price = 10 THEN 1 ELSE 0 END) AS s2,
            SUM(CASE WHEN A.price BETWEEN 10 AND 12 THEN 1 ELSE 0 END) AS b1,
            SUM(CASE WHEN A.price >= 10 AND A.price <= 12 THEN 1 ELSE 0 END) AS b2
        ONE ROW PER MATCH
        PATTERN (A+)
        DEFINE A AS true
    )";

    let ordinary = sql_plan(&ctx, &format!("SELECT s1, s2, b1, b2 {body}")).await?;
    let native = native_one_row_node(&ordinary)?;
    let direct =
        project_native_one_row_summaries(native.clone(), &["s1", "s2", "b1", "b2"])?;
    let columns = [
        ("s1", DataType::Int64, true),
        ("s2", DataType::Int64, true),
        ("b1", DataType::Int64, true),
        ("b2", DataType::Int64, true),
    ];
    let expected = [vec![1_i64.into(), 1_i64.into(), 2_i64.into(), 2_i64.into()]];
    assert_direct_and_optimized_roundtrip_output(&ctx, direct, &columns, &expected)
        .await?;

    let pruned_proj: Vec<_> = {
        let summaries = match_recognize_node(&native)
            .expect("native one-row matcher")
            .program()
            .selected_match_summaries();
        [(1, "s2"), (3, "b2")]
            .into_iter()
            .map(|(idx, alias)| col(summaries[idx].column_name()).alias(alias))
            .collect()
    };
    let pruned = LogicalPlanBuilder::from(native)
        .project(pruned_proj)?
        .build()?;
    let pruned_optimized = ctx.state().optimize(&pruned)?;
    let pruned_node =
        match_recognize_node(&pruned_optimized).expect("pruned one-row matcher");
    assert!(
        pruned_node
            .program()
            .output()
            .finalizes_selected_summaries()
    );
    assert_eq!(pruned_node.program().selected_match_summaries().len(), 2);
    let pruned_columns = [("s2", DataType::Int64, true), ("b2", DataType::Int64, true)];
    let pruned_expected = [vec![1_i64.into(), 2_i64.into()]];
    for plan in [pruned, pruned_optimized] {
        assert_roundtrip_output(&ctx, plan, &pruned_columns, &pruned_expected).await?;
    }
    Ok(())
}

#[tokio::test]
async fn prepared_window_desugared_exprs_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    let cases = [
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (
                ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(A.price BETWEEN 10 AND 20)
            )",
            1_usize,
            vec![vec![2_i64.into()], vec![3_i64.into()]],
        ),
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (
                ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(A.price NOT BETWEEN 12 AND 14)
            )",
            1_usize,
            vec![vec![2_i64.into()]],
        ),
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (
                ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(CASE A.price WHEN 10 THEN 1 ELSE 0 END) = 1
            )",
            1_usize,
            vec![vec![2_i64.into()]],
        ),
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (
                ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(A.price NOT IN (12, 14))
            )",
            1_usize,
            vec![vec![2_i64.into()]],
        ),
        // Two distinct non-volatile prepared windows whose ASTs normalize to
        // the same wire expression; unoptimized exercises `align_semantic_output`
        // disambiguation and optimized exercises CSE under `Window`.
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (
                ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(A.price BETWEEN 10 AND 20)
                    AND PREV(10 <= A.price AND A.price <= 20)
            )",
            2_usize,
            vec![vec![2_i64.into()], vec![3_i64.into()]],
        ),
        // Two distinct prepared windows sharing a subexpression lifted into
        // a CSE `__common_expr_*` projection below `Window`.
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (
                ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(A.price + 1, 1) > 0 AND PREV(A.price + 1, 2) > 0
            )",
            2_usize,
            vec![vec![3_i64.into()]],
        ),
    ];

    for (sql, expected_prepared_count, expected_rows) in cases {
        let direct = sql_plan(&ctx, sql).await?;
        let exported = to_substrait_plan_with_match_recognize(&direct, &ctx.state())?;
        let semantic = root_payload(&exported)?;
        assert_eq!(
            semantic.prepared_output_fields.len(),
            expected_prepared_count
        );
        let optimized = ctx.state().optimize(&direct)?;
        if expected_prepared_count == 2 {
            assert!(
                optimized
                    .display_indent()
                    .to_string()
                    .contains("__common_expr_")
            );
        }
        for plan in [direct, optimized] {
            assert_roundtrip_output(
                &ctx,
                plan,
                &[("ts", DataType::Int64, true)],
                &expected_rows,
            )
            .await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn optimized_stacked_windows_and_merged_cse_keys_roundtrip() -> Result<()> {
    let ctx = export_context().await?;
    let state = ctx.state();
    for (sql, stacked_windows) in [
        (
            "SELECT ts FROM export_input MATCH_RECOGNIZE (ORDER BY ts ALL ROWS PER MATCH
                PATTERN (A+) DEFINE A AS SUM(price + 1) OVER (ORDER BY ts ASC) > 0
                AND SUM(price + 1) OVER (ORDER BY ts DESC) > 0) ORDER BY ts",
            true,
        ),
        (
            "SELECT k, ts FROM export_input MATCH_RECOGNIZE (PARTITION BY k + 1 ORDER BY ts
                ALL ROWS PER MATCH PATTERN (A+ B*)
                DEFINE A AS (k + 1) > 0 AND (price + 1) > 0, B AS (price + 1) < 10) ORDER BY k, ts",
            false,
        ),
        (
            "SELECT k, ts FROM export_input MATCH_RECOGNIZE (PARTITION BY k + 1 ORDER BY ts
                ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS PREV(A.price + 1, 1) > 0 AND PREV(A.price + 1, 2) > 0) ORDER BY k, ts",
            false,
        ),
    ] {
        let direct = sql_plan(&ctx, sql).await?;
        let optimized = state.optimize(&direct)?;
        let display = optimized.display_indent().to_string();
        assert!(display.contains("__common_expr_"), "{display}");
        assert!(
            optimized.exists(|p| Ok(match (stacked_windows, p) {
                (true, LogicalPlan::Window(w)) => {
                    matches!(w.input.as_ref(), LogicalPlan::Window(_))
                }
                (false, LogicalPlan::Projection(p)) => {
                    matches!(p.input.as_ref(), LogicalPlan::TableScan(_))
                        && p.schema.fields().iter().any(|f| f.name().starts_with("__mr_expr_"))
                        && p.schema.fields().iter().any(|f| f.name().starts_with("__common_expr_"))
                }
                _ => false,
            }))?,
            "{display}"
        );
        for plan in [direct, optimized] {
            assert_eq!(roundtrip_rows(&ctx, &plan).await?, plan_rows(&ctx, plan).await?, "{sql}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn caller_window_sharing_cse_with_matcher_window_roundtrips() -> Result<()> {
    use crate::planning::{
        DefaultMatchRecognizePlanningContext, plan_match_recognize_from_source,
    };
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::{
        ExprFunctionExt, SortExpr, WindowFunctionDefinition, expr::WindowFunction,
    };

    let ctx = context_with_input().await?;
    let scan = ctx.table("t").await?.into_unoptimized_plan();
    let caller_w = Expr::WindowFunction(Box::new(WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        vec![col("price") + lit(1_i64)],
    )))
    .order_by(vec![SortExpr::new(col("ts"), true, false)])
    .build()?
    .alias("caller_w");
    let caller_window = LogicalPlanBuilder::from(scan)
        .window(vec![caller_w])?
        .build()?;
    let template = sql_plan(
        &ctx,
        "SELECT out_p FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES LAST(A.price) AS out_p ONE ROW PER MATCH PATTERN (A+) DEFINE A AS PREV(price + 1) > 0)",
    )
    .await?;
    let base_spec = match_recognize_node(&template)
        .unwrap()
        .bound_source()
        .unwrap()
        .canonical_spec()
        .as_spec()
        .clone();
    let caller_m = MatchRecognizeMeasure {
        expression: BoundMatchExpr::InputColumn(Column::from_name("caller_w")),
        name: Some("out_w".into()),
    };
    for keep_price in [true, false] {
        let mut spec = base_spec.clone();
        spec.measures = if keep_price {
            vec![caller_m.clone(), spec.measures[0].clone()]
        } else {
            vec![caller_m.clone()]
        };
        let direct = plan_match_recognize_from_source(
            &mut DefaultMatchRecognizePlanningContext::new(),
            caller_window.clone(),
            spec,
        )?;
        let optimized = ctx.state().optimize(&direct)?;
        assert!(
            optimized.exists(|p| Ok(matches!(
                p,
                LogicalPlan::Window(o) if matches!(
                    o.input.as_ref(),
                    LogicalPlan::Window(c) if matches!(
                        c.input.as_ref(),
                        LogicalPlan::Projection(proj)
                            if proj.schema.fields().iter().any(|f| f.name().starts_with("__common_expr_"))
                    )
                )
            )))?,
            "{}",
            optimized.display_indent()
        );
        for plan in [direct, optimized.clone()] {
            assert_eq!(
                roundtrip_rows(&ctx, &plan).await?,
                plan_rows(&ctx, plan).await?
            );
        }
        if keep_price {
            // A CSE projection below the caller window that also
            // mutates a CSE-referenced source column (`price`) must be rejected.
            let mutated = optimized
                .transform_up(|p| match p {
                    LogicalPlan::Projection(proj)
                        if proj
                            .schema
                            .fields()
                            .iter()
                            .any(|f| f.name().starts_with("__common_expr_")) =>
                    {
                        let exprs = proj
                            .expr
                            .iter()
                            .enumerate()
                            .map(|(i, e)| {
                                let (q, f) = proj.schema.qualified_field(i);
                                if f.name() == "price" {
                                    (col(Column::new(q.cloned(), "price")) + lit(100_i64))
                                        .alias_qualified(q.cloned(), "price")
                                } else {
                                    e.clone()
                                }
                            })
                            .collect();
                        Ok(Transformed::yes(LogicalPlan::Projection(
                            datafusion::logical_expr::Projection::try_new(
                                exprs,
                                Arc::clone(&proj.input),
                            )?,
                        )))
                    }
                    other => Ok(Transformed::no(other)),
                })?
                .data;
            assert!(export_input(match_recognize_node(&mutated).unwrap()).is_err());
        }
    }
    Ok(())
}

#[tokio::test]
async fn logical_offset_and_compound_navigation_roundtrip_sql_execution() -> Result<()> {
    let ctx = export_context().await?;
    for sql in [
        // ONE ROW PER MATCH with FIRST/LAST logical offsets + compound PREV/NEXT.
        "SELECT k, f1, l1, pf1, nl1
         FROM export_input
         MATCH_RECOGNIZE (
             PARTITION BY k
             ORDER BY ts
             MEASURES
                 FIRST(A.price, 1) AS f1,
                 LAST(A.price, 1) AS l1,
                 PREV(FIRST(A.price, 1), 1, -1) AS pf1,
                 NEXT(LAST(A.price, 1), 1, -1) AS nl1
             ONE ROW PER MATCH
             PATTERN (A+)
             DEFINE A AS TRUE
         )
         ORDER BY k",
        // ALL ROWS PER MATCH with logical offset only.
        "SELECT k, ts, f1, l1
         FROM export_input
         MATCH_RECOGNIZE (
             PARTITION BY k
             ORDER BY ts
             MEASURES
                 FIRST(price, 1) AS f1,
                 LAST(price, 1) AS l1
             ALL ROWS PER MATCH
             PATTERN (A+)
             DEFINE A AS TRUE
         )
         ORDER BY k, ts",
        // Compound navigation without explicit inner offset.
        "SELECT k, ts, pf
         FROM export_input
         MATCH_RECOGNIZE (
             PARTITION BY k
             ORDER BY ts
             MEASURES
                 PREV(FIRST(A.price), 1, -9) AS pf
             ALL ROWS PER MATCH
             PATTERN (A+)
             DEFINE A AS ts >= 2
         )
         ORDER BY k, ts",
        // Match-aware DEFINE with logical offset and compound navigation.
        "SELECT k, ts, price
         FROM export_input
         MATCH_RECOGNIZE (
             PARTITION BY k
             ORDER BY ts
             ALL ROWS PER MATCH
             PATTERN (A B+)
             DEFINE
                 A AS ts = 1,
                 B AS LAST(price, 1) IS NOT NULL
                     AND PREV(FIRST(A.price), 1, -1) = -1
         )
         ORDER BY k, ts",
    ] {
        let direct = sql_plan(&ctx, sql).await?;
        let state = ctx.state();
        for plan in [direct.clone(), state.optimize(&direct)?] {
            let exported = to_substrait_plan_with_match_recognize(&plan, &state)?;
            let imported =
                from_substrait_plan_with_match_recognize(&state, &exported).await?;
            assert_eq!(
                plan_rows(&ctx, imported).await?,
                plan_rows(&ctx, plan).await?,
                "{sql}"
            );
        }
    }
    Ok(())
}

async fn rich_types_context(
    table: &str,
    ts_nullable: bool,
    include_tz: bool,
) -> Result<SessionContext> {
    use datafusion::arrow::array::{ListArray, StructArray, TimestampMicrosecondArray};
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::Fields;

    let struct_fields = Fields::from(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("y", DataType::Int64, true),
    ]);
    let list_item = Arc::new(Field::new("elem", DataType::Int64, false));
    let mut fields = vec![
        Field::new("ts", DataType::Int64, ts_nullable),
        Field::new("s", DataType::Struct(struct_fields.clone()), true),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![1, 2, 3])),
        Arc::new(StructArray::new(
            struct_fields,
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3)])) as ArrayRef,
            ],
            None,
        )),
    ];
    if include_tz {
        let tz =
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into()));
        fields.push(Field::new("tz", tz, true));
        arrays.push(Arc::new(
            TimestampMicrosecondArray::from(vec![Some(1_000), Some(2_000), Some(3_000)])
                .with_timezone("America/New_York"),
        ));
    }
    fields.push(Field::new(
        "lst",
        DataType::List(Arc::clone(&list_item)),
        true,
    ));
    arrays.push(Arc::new(ListArray::new(
        list_item,
        OffsetBuffer::new(vec![0, 1, 2, 3].into()),
        Arc::new(Int64Array::from(vec![100, 200, 300])),
        None,
    )));
    let ctx = context_with_input().await?;
    ctx.register_batch(
        table,
        RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?,
    )?;
    Ok(ctx)
}

async fn assert_stages_roundtrip(
    ctx: &SessionContext,
    label: &str,
    stages: Vec<(&str, LogicalPlan, bool)>,
    expect_msg: &str,
    has_fields: impl Fn(&payload::MatchRecognizeRel) -> bool,
) -> Result<()> {
    let state = ctx.state();
    for (stage, plan, expect_fields) in stages {
        let exported = to_substrait_plan_with_match_recognize(&plan, &state)?;
        if expect_fields {
            assert!(
                has_fields(&root_payload(&exported)?),
                "{label} ({stage}): {expect_msg}"
            );
        }
        let imported =
            from_substrait_plan_with_match_recognize(&state, &exported).await?;
        assert_eq!(
            plan_rows(ctx, imported).await?,
            plan_rows(ctx, plan).await?,
            "{label} ({stage})"
        );
    }
    Ok(())
}

async fn assert_prepared_define_roundtrip(
    ctx: &SessionContext,
    sql: &str,
    label: &str,
    with_optimized_stages: bool,
) -> Result<()> {
    let state = ctx.state();
    let direct = sql_plan(ctx, sql).await?;
    let analyzed = state.analyzer().execute_and_check(
        direct.clone(),
        state.config_options(),
        |_, _| {},
    )?;
    let mut stages = vec![
        ("direct", direct.clone(), true),
        ("analyzed", analyzed.clone(), true),
    ];
    if with_optimized_stages {
        let simplified = datafusion::optimizer::Optimizer::with_rules(vec![Arc::new(
            datafusion::optimizer::simplify_expressions::SimplifyExpressions::new(),
        )])
        .optimize(analyzed, &state, |_, _| {})?;
        stages.push(("simplified", simplified, true));
        stages.push(("optimized", state.optimize(&direct)?, false));
    }
    assert_stages_roundtrip(
        ctx,
        label,
        stages,
        "expected retained prepared window field",
        |p| !p.prepared_output_fields.is_empty(),
    )
    .await
}

async fn assert_native_one_row_roundtrip(
    ctx: &SessionContext,
    sql: &str,
    label: &str,
) -> Result<()> {
    let native = native_one_row_node(&sql_plan(ctx, sql).await?)?;
    let optimized = ctx.state().optimize(&native)?;
    assert_stages_roundtrip(
        ctx,
        label,
        vec![("direct", native, true), ("optimized", optimized, true)],
        "expected summary_output_fields",
        |p| !p.summary_output_fields.is_empty(),
    )
    .await
}

#[tokio::test]
async fn analyzed_and_optimized_prepared_define_windows_roundtrip_substrait() -> Result<()>
{
    use datafusion::arrow::array::Int32Array;

    let ctx = context_with_input().await?;
    ctx.register_batch(
        "coerced_input",
        RecordBatch::try_from_iter([
            (
                "k",
                Arc::new(Int64Array::from(vec![1, 1, 1, 1])) as ArrayRef,
            ),
            (
                "ts",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            ),
            (
                "val32",
                Arc::new(Int32Array::from(vec![0, 5, 10, 15])) as ArrayRef,
            ),
        ])?,
    )?;

    // Each query forces a prepared DEFINE window whose live LogicalPlan::Window
    // AST is rewritten by DataFusion's Analyzer (TypeCoercion on Int32 vs Int64
    // literals) or Optimizer (SimplifyExpressions on NOT (val32 = 10)).
    for (label, sql) in [
        (
            "coerced_prev_eq_int32",
            "SELECT k, ts, val32
             FROM coerced_input
             MATCH_RECOGNIZE (
                 PARTITION BY k
                 ORDER BY ts
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS PREV(val32 = 0) IS NULL OR val32 > 0
             )
             ORDER BY k, ts",
        ),
        (
            "simplified_prev_not_eq",
            "SELECT k, ts, val32
             FROM coerced_input
             MATCH_RECOGNIZE (
                 PARTITION BY k
                 ORDER BY ts
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS PREV(NOT (val32 = 10)) IS NULL OR val32 >= 0
             )
             ORDER BY k, ts",
        ),
        (
            "coerced_input_window_sum",
            "SELECT k, ts, val32
             FROM coerced_input
             MATCH_RECOGNIZE (
                 PARTITION BY k
                 ORDER BY ts
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS SUM(val32) OVER () > 0
             )
             ORDER BY k, ts",
        ),
    ] {
        assert_prepared_define_roundtrip(&ctx, sql, label, true).await?;
    }
    Ok(())
}

#[tokio::test]
async fn bare_decoded_wire_types_roundtrip_prepared_windows_and_one_row_summaries()
-> Result<()> {
    let ctx = rich_types_context("rich_types", true, true).await?;

    for col_name in ["s", "tz", "lst"] {
        // 1. Prepared DEFINE window with simple CASE over nullable base (synthesizes
        //    a NULL-base guard literal whose wire type is bare-decoded on import).
        let define_sql = format!(
            "SELECT ts
             FROM rich_types
             MATCH_RECOGNIZE (
                 ORDER BY ts
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS PREV(CASE (A.ts > 0) WHEN (A.ts = 1) THEN A.{col_name} END) IS NULL
                     OR A.ts > 0
             )
             ORDER BY ts"
        );
        assert_prepared_define_roundtrip(
            &ctx,
            &define_sql,
            &format!("define {col_name}"),
            false,
        )
        .await?;

        // 2. Native OneRowNode summary_output_fields with simple CASE over nullable
        //    base (exercises bare_decoded_type normalization in align_semantic_output
        //    for Struct, non-UTC TimestampTz, and non-nullable List without outer
        //    DataFusion Aggregate Substrait encoding).
        let one_row_sql = format!(
            "SELECT mn, picked
             FROM rich_types
             MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES
                     MATCH_NUMBER() AS mn,
                     FIRST(CASE (A.ts > 0) WHEN (A.ts = 1) THEN A.{col_name} END) AS picked
                 ONE ROW PER MATCH
                 PATTERN (A+)
                 DEFINE A AS ts > 0
             )
             ORDER BY mn"
        );
        assert_native_one_row_roundtrip(
            &ctx,
            &one_row_sql,
            &format!("one_row {col_name}"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn compound_non_null_literal_defaults_roundtrip_prepared_windows_and_one_row_summaries()
-> Result<()> {
    let ctx = rich_types_context("compound_defaults", false, false).await?;

    for (label, define_expr) in [
        (
            "struct_default",
            "PREV(s, 1, named_struct('x', CAST(0 AS BIGINT), 'y', CAST(NULL AS BIGINT))) IS NOT NULL",
        ),
        (
            "list_default",
            "PREV(lst, 1, make_array(CAST(1 AS BIGINT), CAST(2 AS BIGINT))) IS NOT NULL",
        ),
    ] {
        let sql = format!(
            "SELECT ts
             FROM compound_defaults
             MATCH_RECOGNIZE (
                 ORDER BY ts
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS {define_expr}
             )
             ORDER BY ts"
        );
        assert_prepared_define_roundtrip(&ctx, &sql, label, false).await?;
    }

    // Native OneRowNode with non-null named_struct default inside PREV summary.
    let one_row_sql = "SELECT mn
        FROM compound_defaults
        MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES
                MATCH_NUMBER() AS mn,
                PREV(A.s, 1, named_struct('x', CAST(0 AS BIGINT), 'y', CAST(NULL AS BIGINT))) AS p_s
            ONE ROW PER MATCH
            PATTERN (A+)
            DEFINE A AS ts > 0
        )
        ORDER BY mn";
    assert_native_one_row_roundtrip(&ctx, one_row_sql, "one_row struct_default").await?;
    Ok(())
}

#[tokio::test]
async fn pre_window_factored_whole_and_partial_predicates_preserve_caller_window_substrait()
-> Result<()> {
    use crate::core::{
        AfterMatchSkip, MatchRecognizeMeasure, MatchRecognizeNullOrdering,
        MatchRecognizeSortDirection, MatchRecognizeSortExpr, Pattern, RowsPerMatch,
        Symbol,
    };
    use crate::planning::{
        BoundMatchExpr, DefaultMatchRecognizePlanningContext, MatchNavigation,
        MatchRecognizeDefinition, plan_match_recognize_from_source,
    };
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::common::Column;
    use datafusion::functions_window::row_number::row_number_udwf;
    use datafusion::logical_expr::{
        ExprFunctionExt, LogicalPlan, LogicalPlanBuilder, Operator, SortExpr, col,
        expr::WindowFunction, lit,
    };

    let ctx = context_with_input().await?;
    ctx.register_batch(
        "win_src",
        RecordBatch::try_from_iter(vec![
            (
                "ord",
                Arc::new(Int64Array::from(vec![1_i64, 2, 3, 4])) as ArrayRef,
            ),
            ("a", Arc::new(Int64Array::from(vec![10, 20, 30, 40]))),
            ("b", Arc::new(Int64Array::from(vec![100, 200, 300, 400]))),
            ("c", Arc::new(Int64Array::from(vec![10, 300, 20, 400]))),
        ])?,
    )?;
    // Caller-owned `ROW_NUMBER()` window feeding a matcher with BOTH a whole
    // row-local symbol (`A`) and a partial row-local + `PREV(ord)` symbol (`B`).
    let scan = ctx.table("win_src").await?.into_unoptimized_plan();
    let rn = Expr::WindowFunction(Box::new(WindowFunction::new(
        datafusion::logical_expr::WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        vec![],
    )))
    .order_by(vec![SortExpr::new(col("ord"), true, false)])
    .build()?
    .alias("rn");
    let caller_window = LogicalPlanBuilder::from(scan).window(vec![rn])?.build()?;
    let spec = BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![MatchRecognizeSortExpr {
            expr: BoundMatchExpr::InputColumn(Column::from_name("ord")),
            direction: MatchRecognizeSortDirection::Asc,
            null_ordering: MatchRecognizeNullOrdering::Last,
        }],
        source_rows_per_match: RowsPerMatch::OneRow,
        after_match_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::Named("B".into())),
        ]),
        symbols: vec!["A".into(), "B".into()],
        definitions: vec![
            MatchRecognizeDefinition {
                symbol: "A".into(),
                predicate: BoundMatchExpr::InputExpr(
                    col("a")
                        .gt_eq(lit(20_i64))
                        .and(col("b").gt_eq(lit(200_i64))),
                ),
            },
            MatchRecognizeDefinition {
                symbol: "B".into(),
                predicate: BoundMatchExpr::Binary {
                    left: Box::new(BoundMatchExpr::InputExpr(
                        col("c").gt_eq(lit(300_i64)),
                    )),
                    op: Operator::And,
                    right: Box::new(BoundMatchExpr::Binary {
                        left: Box::new(BoundMatchExpr::InputColumn(Column::from_name(
                            "ord",
                        ))),
                        op: Operator::Gt,
                        right: Box::new(BoundMatchExpr::Navigation(
                            MatchNavigation::Prev {
                                expr: Box::new(BoundMatchExpr::InputColumn(
                                    Column::from_name("ord"),
                                )),
                                offset: None,
                                default: None,
                            },
                        )),
                    }),
                },
            },
        ],
        measures: vec![MatchRecognizeMeasure {
            expression: BoundMatchExpr::InputColumn(Column::from_name("rn")),
            name: Some("out_rn".into()),
        }],
    };
    let mut planning_ctx = DefaultMatchRecognizePlanningContext::new();
    let direct =
        plan_match_recognize_from_source(&mut planning_ctx, caller_window, spec)?;

    // Verify the pre-window Boolean projection sits strictly between the
    // matcher's LAG Window and the caller's ROW_NUMBER Window, forwarding all
    // caller fields and appending two factored Boolean expressions (A and B).
    let mut found_between_windows = false;
    direct.apply(|node| {
        if let LogicalPlan::Window(matcher_win) = node
            && let LogicalPlan::Projection(proj) = matcher_win.input.as_ref()
            && let LogicalPlan::Window(caller_win) = proj.input.as_ref()
        {
            let caller_len = caller_win.schema.fields().len();
            assert_eq!(proj.expr.len(), caller_len + 2);
            assert!(
                proj.expr[..caller_len]
                    .iter()
                    .all(|e| matches!(e, Expr::Column(_)))
            );
            assert!(proj.expr[caller_len..].iter().enumerate().all(|(i, e)| {
                !matches!(e, Expr::Column(_))
                    && proj.schema.field(caller_len + i).data_type() == &DataType::Boolean
            }));
            found_between_windows = true;
        }
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    })?;
    assert!(
        found_between_windows,
        "expected factored Projection between matcher and caller Window:\n{}",
        direct.display_indent()
    );

    assert_direct_and_optimized_roundtrip_output(
        &ctx,
        direct,
        &[("out_rn", DataType::UInt64, true)],
        &[vec![4_u64.into()]],
    )
    .await
}

#[tokio::test]
async fn normalize_wire_expr_handles_empty_and_mixed_non_nullable_map_literals()
-> Result<()> {
    use datafusion::arrow::array::{ListArray, MapArray, StructArray};
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::Fields;
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::ExprSchemable;

    let (state, schema) = (test_state(), Arc::new(DFSchema::empty()));
    let kv = Fields::from(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("value", DataType::Int64, false),
    ]);
    let entries = Arc::new(Field::new_struct("entries", kv.clone(), false));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["a"])),
        Arc::new(Int64Array::from(vec![1_i64])),
    ];
    let maps = MapArray::new(
        Arc::clone(&entries),
        OffsetBuffer::new(vec![0_i32, 0, 1].into()),
        StructArray::new(kv, cols, None),
        None,
        false,
    );
    let empty_map = ScalarValue::try_from_array(&maps, 0)?;
    let list_field = Arc::new(Field::new("item", DataType::Map(entries, false), true));
    let mixed_list = ScalarValue::List(Arc::new(ListArray::new(
        list_field,
        OffsetBuffer::new(vec![0_i32, 2].into()),
        Arc::new(maps),
        None,
    )));
    for scalar in [empty_map, mixed_list] {
        let expected_type = schema::bare_decoded_type(&scalar.data_type());
        let expr = lit(scalar);
        let mut producer = MatchRecognizeSubstraitProducer::new(&state);
        let encoded = producer.handle_expr(&expr, &schema)?;
        let extensions = producer.get_extensions();
        let decoded = MatchRecognizeSubstraitConsumer::new(&extensions, &state)
            .consume_expression(&encoded, schema.as_ref())
            .await?;
        let normalized = consumer::normalize_wire_expr(expr, schema.as_ref())?;
        assert_eq!(
            normalized,
            consumer::normalize_wire_expr(decoded, schema.as_ref())?
        );
        assert_eq!(normalized.get_type(schema.as_ref())?, expected_type);
    }
    Ok(())
}

#[tokio::test]
async fn filtered_dual_registered_window_measure_preserves_filter_on_roundtrip()
-> Result<()> {
    use datafusion::common::ScalarValue;

    let ctx = context_with_input().await?;
    let sql = "SELECT ts, nv FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES NTH_VALUE(B.price, 1) AS nv ALL ROWS PER MATCH PATTERN (A+ B+) DEFINE A AS price < 14, B AS price >= 14)";
    let direct = sql_plan(&ctx, sql).await?;
    let expected_columns = [("ts", DataType::Int64, true), ("nv", DataType::Int64, true)];
    let expected_rows = [
        vec![1_i64.into(), ScalarValue::Int64(None)],
        vec![2_i64.into(), ScalarValue::Int64(None)],
        vec![3_i64.into(), 14_i64.into()],
    ];
    assert_direct_and_optimized_roundtrip_output(
        &ctx,
        direct,
        &expected_columns,
        &expected_rows,
    )
    .await
}

#[tokio::test]
async fn pruned_table_scan_below_prepared_window_roundtrips() -> Result<()> {
    let builder =
        datafusion::execution::SessionStateBuilder::new().with_default_features();
    let ctx = new_match_recognize_context(builder)?;
    ctx.register_batch(
        "t",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("k", DataType::Int64, false),
                Field::new("ts", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![1, 1, 1, 2])),
                Arc::new(Int64Array::from(vec![1, 2, 10, 3])),
            ],
        )?,
    )?;
    for (sql, columns, expected_rows) in [
        (
            "SELECT ts FROM t MATCH_RECOGNIZE (ORDER BY ts ALL ROWS PER MATCH \
             PATTERN (A+) DEFINE A AS PREV(k) > 0 AND id IS NOT NULL) ORDER BY ts",
            vec![("ts", DataType::Int64, true)],
            vec![vec![2_i64.into()], vec![3_i64.into()], vec![10_i64.into()]],
        ),
        (
            "SELECT c2 FROM t MATCH_RECOGNIZE (ORDER BY ts \
             MEASURES SUM(A.id) AS s1, COUNT(A.*) AS c2 ONE ROW PER MATCH \
             PATTERN (A+) DEFINE A AS PREV(k) > 0 AND id IS NOT NULL)",
            vec![("c2", DataType::Int64, false)],
            vec![vec![3_i64.into()]],
        ),
    ] {
        let direct = sql_plan(&ctx, sql).await?;
        let optimized = ctx.state().optimize(&direct)?;
        let pruned_window_scan = optimized.exists(|plan| {
            let LogicalPlan::Window(window) = plan else {
                return Ok(false);
            };
            let LogicalPlan::TableScan(scan) = window.input.as_ref() else {
                return Ok(false);
            };
            Ok(scan
                .projected_schema
                .index_of_column(&Column::new(Some("t"), "id"))
                .is_err())
        })?;
        assert!(
            pruned_window_scan,
            "expected OptimizeProjections to prune `t.id` beneath Window:\n{}",
            optimized.display_indent()
        );
        assert_roundtrip_output(&ctx, direct, &columns, &expected_rows).await?;
        assert_roundtrip_output(&ctx, optimized, &columns, &expected_rows).await?;
    }
    Ok(())
}

fn non_nullable_pruning_context() -> Result<SessionContext> {
    let builder =
        datafusion::execution::SessionStateBuilder::new().with_default_features();
    let ctx = new_match_recognize_context(builder)?;
    ctx.register_batch(
        "t",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Int64, false),
                Field::new("ts", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 10])),
                Arc::new(Int64Array::from(vec![100, 200, 100])),
                Arc::new(Int64Array::from(vec![1, 2, 3])),
            ],
        )?,
    )?;
    Ok(ctx)
}

#[tokio::test]
async fn pruned_table_scan_below_caller_window_roundtrips() -> Result<()> {
    use crate::planning::{
        DefaultMatchRecognizePlanningContext, plan_match_recognize_from_source,
    };
    use datafusion::functions_window::row_number::row_number_udwf;
    use datafusion::logical_expr::{
        ExprFunctionExt, SortExpr, WindowFunctionDefinition, expr::WindowFunction,
    };

    let ctx = non_nullable_pruning_context()?;
    let scan = ctx.table("t").await?.into_unoptimized_plan();
    let rn = Expr::WindowFunction(Box::new(WindowFunction::new(
        WindowFunctionDefinition::WindowUDF(row_number_udwf()),
        vec![],
    )))
    .order_by(vec![SortExpr::new(col("ts"), true, false)])
    .build()?
    .alias("rn");
    let caller_window = LogicalPlanBuilder::from(scan).window(vec![rn])?.build()?;
    let template = sql_plan(
        &ctx,
        "SELECT c2 FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES COUNT(*) AS c2 \
         ONE ROW PER MATCH PATTERN (A+) DEFINE A AS id IS NOT NULL)",
    )
    .await?;
    let mut spec = match_recognize_node(&template)
        .unwrap()
        .bound_source()
        .unwrap()
        .canonical_spec()
        .as_spec()
        .clone();
    spec.measures = vec![MatchRecognizeMeasure {
        expression: BoundMatchExpr::InputColumn(Column::from_name("rn")),
        name: Some("out_rn".into()),
    }];
    let direct = plan_match_recognize_from_source(
        &mut DefaultMatchRecognizePlanningContext::new(),
        caller_window,
        spec,
    )?;
    let optimized = ctx.state().optimize(&direct)?;
    let pruned_caller_scan = optimized.exists(|plan| {
        Ok(matches!(
            plan,
            LogicalPlan::Window(w)
                if matches!(
                    w.input.as_ref(),
                    LogicalPlan::TableScan(scan)
                        if scan
                            .projected_schema
                            .index_of_column(&Column::new(Some("t"), "id"))
                            .is_err()
                )
        ))
    })?;
    assert!(
        pruned_caller_scan,
        "expected OptimizeProjections to prune `t.id` beneath caller Window:\n{}",
        optimized.display_indent()
    );
    let columns = [("out_rn", DataType::UInt64, true)];
    let expected = [vec![3_u64.into()]];
    assert_roundtrip_output(&ctx, direct, &columns, &expected).await?;
    assert_roundtrip_output(&ctx, optimized, &columns, &expected).await
}

#[tokio::test]
async fn pruned_table_scan_below_cse_and_factored_window_projections_roundtrips()
-> Result<()> {
    let ctx = non_nullable_pruning_context()?;

    // Stacked prepared windows over CSE projection + folded non-nullable DEFINEs
    // (`id` pruned from TableScan and CSE; `a` kept in TableScan but pruned from CSE).
    let stacked_cse_direct = sql_plan(
        &ctx,
        "SELECT ts FROM t MATCH_RECOGNIZE (ORDER BY ts ALL ROWS PER MATCH \
         PATTERN (A+) DEFINE A AS SUM(a + 1) OVER (ORDER BY ts ASC) > 0 \
         AND SUM(a + 1) OVER (ORDER BY ts DESC) > 0 AND a IS NOT NULL AND id IS NOT NULL) \
         ORDER BY ts",
    )
    .await?;
    let stacked_cse_opt = ctx.state().optimize(&stacked_cse_direct)?;
    let has_cse_pruned = stacked_cse_opt.exists(|plan| {
        Ok(matches!(
            plan,
            LogicalPlan::Window(outer)
                if matches!(
                    outer.input.as_ref(),
                    LogicalPlan::Window(inner)
                        if matches!(
                            inner.input.as_ref(),
                            LogicalPlan::Projection(proj)
                                if proj
                                    .schema
                                    .fields()
                                    .iter()
                                    .any(|f| f.name().starts_with("__common_expr_"))
                                    && matches!(
                                        proj.input.as_ref(),
                                        LogicalPlan::TableScan(scan)
                                            if scan
                                                .projected_schema
                                                .index_of_column(&Column::new(Some("t"), "id"))
                                                .is_err()
                                    )
                        )
                )
        ))
    })?;
    assert!(
        has_cse_pruned,
        "expected stacked Windows over CSE Projection and pruned TableScan:\n{}",
        stacked_cse_opt.display_indent()
    );
    let ts_cols = [("ts", DataType::Int64, true)];
    let ts_rows = [vec![1_i64.into()], vec![2_i64.into()], vec![3_i64.into()]];
    assert_roundtrip_output(&ctx, stacked_cse_direct, &ts_cols, &ts_rows).await?;
    assert_roundtrip_output(&ctx, stacked_cse_opt, &ts_cols, &ts_rows).await?;

    // Pre-window factored projection below matcher Window + folded non-nullable
    // `id IS NOT NULL` DEFINE and pruned `SUM(A.id)` summary.
    let factored_direct = sql_plan(
        &ctx,
        "SELECT c2 FROM t MATCH_RECOGNIZE (ORDER BY ts \
         MEASURES SUM(A.id) AS s1, COUNT(*) AS c2 ONE ROW PER MATCH \
         PATTERN (A B) DEFINE A AS a >= 20 AND b >= 200, \
         B AS PREV(ts) > 0 AND id IS NOT NULL)",
    )
    .await?;
    let factored_opt = ctx.state().optimize(&factored_direct)?;
    let has_factored_pruned = factored_opt.exists(|plan| {
        Ok(matches!(
            plan,
            LogicalPlan::Window(w)
                if matches!(
                    w.input.as_ref(),
                    LogicalPlan::Projection(proj)
                        if proj
                            .schema
                            .fields()
                            .iter()
                            .any(|f| f.name().starts_with("__mr_expr_"))
                            && matches!(
                                proj.input.as_ref(),
                                LogicalPlan::TableScan(scan)
                                    if scan
                                        .projected_schema
                                        .index_of_column(&Column::new(Some("t"), "id"))
                                        .is_err()
                            )
                )
        ))
    })?;
    assert!(
        has_factored_pruned,
        "expected pre-window factored Projection over pruned TableScan:\n{}",
        factored_opt.display_indent()
    );
    let cnt_cols = [("c2", DataType::Int64, false)];
    let cnt_rows = [vec![2_i64.into()]];
    assert_roundtrip_output(&ctx, factored_direct, &cnt_cols, &cnt_rows).await?;
    assert_roundtrip_output(&ctx, factored_opt, &cnt_cols, &cnt_rows).await
}

#[tokio::test]
async fn pruned_table_scan_below_caller_window_cse_projection_roundtrips() -> Result<()> {
    use crate::planning::{
        DefaultMatchRecognizePlanningContext, plan_match_recognize_from_source,
    };
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::{
        ExprFunctionExt, SortExpr, WindowFunctionDefinition, expr::WindowFunction,
    };

    let ctx = non_nullable_pruning_context()?;
    let scan = ctx.table("t").await?.into_unoptimized_plan();
    let caller_w = Expr::WindowFunction(Box::new(WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(sum_udaf()),
        vec![col("a") + lit(1_i64)],
    )))
    .order_by(vec![SortExpr::new(col("ts"), true, false)])
    .build()?
    .alias("caller_w");
    let caller_window = LogicalPlanBuilder::from(scan)
        .window(vec![caller_w])?
        .build()?;
    let template = sql_plan(
        &ctx,
        "SELECT c2 FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES COUNT(*) AS c2 \
         ONE ROW PER MATCH PATTERN (A+) DEFINE A AS PREV(a + 1) > 0 AND id IS NOT NULL)",
    )
    .await?;
    let mut spec = match_recognize_node(&template)
        .unwrap()
        .bound_source()
        .unwrap()
        .canonical_spec()
        .as_spec()
        .clone();
    spec.measures = vec![MatchRecognizeMeasure {
        expression: BoundMatchExpr::InputColumn(Column::from_name("caller_w")),
        name: Some("out_w".into()),
    }];
    let direct = plan_match_recognize_from_source(
        &mut DefaultMatchRecognizePlanningContext::new(),
        caller_window,
        spec,
    )?;
    let optimized = ctx.state().optimize(&direct)?;
    let pruned_cse_scan = optimized.exists(|plan| {
        Ok(matches!(
            plan,
            LogicalPlan::Window(outer)
                if matches!(
                    outer.input.as_ref(),
                    LogicalPlan::Window(caller)
                        if matches!(
                            caller.input.as_ref(),
                            LogicalPlan::Projection(proj)
                                if proj
                                    .schema
                                    .fields()
                                    .iter()
                                    .any(|f| f.name().starts_with("__common_expr_"))
                                    && matches!(
                                        proj.input.as_ref(),
                                        LogicalPlan::TableScan(scan)
                                            if scan
                                                .projected_schema
                                                .index_of_column(&Column::new(Some("t"), "id"))
                                                .is_err()
                                    )
                        )
                )
        ))
    })?;
    assert!(
        pruned_cse_scan,
        "expected OptimizeProjections to prune `t.id` beneath caller Window CSE projection:\n{}",
        optimized.display_indent()
    );
    let columns = [("out_w", DataType::Int64, true)];
    let expected = [vec![43_i64.into()]];
    assert_roundtrip_output(&ctx, direct, &columns, &expected).await?;
    assert_roundtrip_output(&ctx, optimized, &columns, &expected).await
}
