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

//! Focused SQL adapter syntax tests.

use datafusion::logical_expr::WindowUDF;
use datafusion::sql::planner::{PlannerContext, SqlToRel};
use datafusion::sql::sqlparser::ast::{MatchRecognizePattern, MatchRecognizeSymbol};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser;

use super::*;

#[test]
fn nested_pattern_symbols_are_collected_once() {
    let pattern = MatchRecognizePattern::Concat(vec![
        MatchRecognizePattern::Symbol(MatchRecognizeSymbol::Named(Ident::new("A"))),
        MatchRecognizePattern::Group(Box::new(MatchRecognizePattern::Exclude(
            MatchRecognizeSymbol::Named(Ident::new("B")),
        ))),
        MatchRecognizePattern::Permute(vec![
            MatchRecognizeSymbol::Named(Ident::new("C")),
            MatchRecognizeSymbol::Named(Ident::new("A")),
        ]),
    ]);

    assert_eq!(
        sql_pattern_to_df(&pattern).symbol_names(),
        BTreeSet::from(["A".to_string(), "B".to_string(), "C".to_string()])
    );
}

#[test]
fn ordinary_qualified_inputs_do_not_become_pattern_fields() {
    for sql in [
        "a.events.value",
        "A.schema.events.value",
        "TRIM(a.events.value)",
        "\"A.events\".value",
    ] {
        let original = parse_expr(sql);
        let adapted = adapt_test_expr(original.clone()).unwrap();
        assert!(!adapted.structured, "{sql}");
        assert_eq!(adapted.expr, parsed_input(original), "{sql}");
    }
    assert!(matches!(
        adapt_test_expr(parse_expr("A.value")).unwrap().expr,
        ParsedMatchExpr::PatternField(_)
    ));
    let error = adapt_test_expr(parse_expr("TRIM(A.value)")).unwrap_err();
    assert!(
        error.to_string().contains("does not support TRIM"),
        "{error}"
    );
}

#[test]
fn structured_sql_forms_keep_matcher_leaves() {
    let field = || {
        ParsedMatchExpr::PatternField(ParsedPatternField {
            symbol: "A".to_string(),
            column: Ident::new("value"),
        })
    };
    for (sql, op) in [
        ("A.value IS DISTINCT FROM 1", Operator::IsDistinctFrom),
        (
            "A.value IS NOT DISTINCT FROM 1",
            Operator::IsNotDistinctFrom,
        ),
    ] {
        assert_eq!(
            adapt_test_expr(parse_expr(sql)).unwrap().expr,
            ParsedMatchExpr::Binary {
                left: Box::new(field()),
                op,
                right: Box::new(parsed_input(parse_expr("1")))
            }
        );
    }
    for sql in ["A.value::TIMESTAMP(3)", "CAST(A.value AS TIMESTAMP(3))"] {
        let SQLExpr::Cast { data_type, .. } = parse_expr(sql) else {
            panic!("{sql}")
        };
        assert_eq!(
            adapt_test_expr(parse_expr(sql)).unwrap().expr,
            ParsedMatchExpr::Cast {
                expr: Box::new(field()),
                data_type
            }
        );
    }
    for (sql, insensitive, similar, negated, escape) in [
        ("A.value LIKE 'x%'", false, false, false, None),
        (
            "A.value NOT ILIKE 'x!%' ESCAPE '!'",
            true,
            false,
            true,
            Some('!'),
        ),
        (
            "A.value LIKE 'xé%' ESCAPE 'é'",
            false,
            false,
            false,
            Some('é'),
        ),
        ("A.value SIMILAR TO 'x%'", false, true, false, None),
    ] {
        let original = parse_expr(sql);
        let expected_pattern = match &original {
            SQLExpr::Like { pattern, .. }
            | SQLExpr::ILike { pattern, .. }
            | SQLExpr::SimilarTo { pattern, .. } => parsed_input((**pattern).clone()),
            _ => unreachable!(),
        };
        let ParsedMatchExpr::Like {
            expr,
            pattern,
            case_insensitive,
            similar: actual_similar,
            negated: actual_negated,
            escape_char,
            ..
        } = adapt_test_expr(original).unwrap().expr
        else {
            panic!("{sql}")
        };
        assert_eq!(
            (
                *expr,
                *pattern,
                case_insensitive,
                actual_similar,
                actual_negated,
                escape_char
            ),
            (
                field(),
                expected_pattern,
                insensitive,
                similar,
                negated,
                escape
            )
        );
    }
    for (sql, start) in [
        (
            "SUBSTRING(A.value FROM 2 FOR 3)",
            parsed_input(parse_expr("2")),
        ),
        (
            "SUBSTRING(A.value FOR 3)",
            ParsedMatchExpr::Literal(ScalarValue::Int64(Some(1))),
        ),
    ] {
        let adapted = adapt_test_expr(parse_expr(sql)).unwrap();
        assert!(adapted.structured, "{sql}");
        assert_eq!(
            adapted.expr,
            ParsedMatchExpr::ScalarFunction {
                name: BUILTIN_SUBSTRING_NAME.to_string(),
                args: vec![field(), start, parsed_input(parse_expr("3"))]
            }
        );
    }
    let adapted = adapt_test_expr(parse_expr("A.\"Price\"")).unwrap();
    assert_eq!(
        adapted.expr,
        ParsedMatchExpr::PatternField(ParsedPatternField {
            symbol: "A".to_string(),
            column: Ident::with_quote('"', "Price")
        })
    );
}

#[test]
fn unsupported_wrappers_report_matcher_context() {
    for (sql, form) in [
        ("TRY_CAST(A.value AS INT)", "TRY_CAST"),
        ("(A.value, 1) = (2, 1)", "tuple"),
        ("TRY_CAST(MATCH_NUMBER() AS INT)", "TRY_CAST"),
        ("(SUM(value), 1)", "tuple"),
        ("(ROW_NUMBER(), 1)", "tuple"),
        ("(SUM(value) OVER (), 1)", "tuple"),
        ("A.value = ANY(ARRAY[1, 2])", "quantified comparison"),
        ("PREV(value) > ALL(ARRAY[1, 2])", "quantified comparison"),
    ] {
        let error = adapt_test_expr(parse_expr(sql)).unwrap_err().to_string();
        assert!(error.contains(&format!("MATCH_RECOGNIZE DEFINE does not support {form} with pattern variables or MATCH_RECOGNIZE functions")), "{sql}: {error}");
    }
    for sql in [
        "TRY_CAST(value AS INT)",
        "(SUM(value) OVER (ORDER BY ts), 1)",
        "(SUM(value) OVER (ROWS UNBOUNDED PRECEDING), 1)",
        "value LIKE 'x%' ESCAPE escape_value",
    ] {
        let expr = parse_expr(sql);
        assert_eq!(
            adapt_test_expr(expr.clone()).unwrap().expr,
            parsed_input(expr),
            "{sql}"
        );
    }
    for sql in [
        "A.value LIKE 'x%' ESCAPE 'xx'",
        "A.value LIKE 'x%' ESCAPE escape_value",
        "value LIKE 'x%' ESCAPE A.value",
    ] {
        let error = adapt_test_expr(parse_expr(sql)).unwrap_err().to_string();
        assert!(
            error.contains("Invalid escape character in LIKE expression"),
            "{sql}: {error}"
        );
    }
}

#[test]
fn wrapped_define_windows_require_explicit_scope() {
    let context = AdapterTestContext(ConfigOptions::default());
    for (window, requires_adaptation) in [
        ("COUNT(*) OVER ()", true),
        ("COUNT(*) OVER (ORDER BY ts)", true),
        (
            "COUNT(*) OVER (PARTITION BY part ROWS UNBOUNDED PRECEDING)",
            true,
        ),
        ("COUNT(*) OVER newest", true),
        ("COUNT(*) OVER (newest)", true),
        ("COUNT(*) OVER (PARTITION BY part ORDER BY ts)", false),
    ] {
        let predicate = format!("TRY_CAST({window} AS BIGINT) = 1");
        let sql = format!(
            "t MATCH_RECOGNIZE (PARTITION BY part ORDER BY ts PATTERN (A)
                DEFINE A AS {predicate})"
        );
        let table_factor = Parser::new(&GenericDialect)
            .try_with_sql(&sql)
            .unwrap()
            .parse_table_factor()
            .unwrap();
        let result = build_parsed_match_clause(&context, &table_factor);
        if requires_adaptation {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains("MATCH_RECOGNIZE DEFINE does not support TRY_CAST"),
                "{window}: {error}"
            );
        } else {
            assert_eq!(
                result.unwrap().definitions[0].predicate,
                parsed_input(parse_expr(&predicate)),
                "{window}"
            );
        }
    }
}

#[test]
fn matcher_order_keeps_its_defaults() {
    for setting in ["nulls_max", "nulls_min"] {
        let mut options = ConfigOptions::default();
        options.sql_parser.default_null_ordering = setting.to_string();
        let context = AdapterTestContext(options);
        let table_factor = Parser::new(&GenericDialect)
            .try_with_sql(
                "t MATCH_RECOGNIZE (
                    ORDER BY ts, ts ASC, ts DESC, ts DESC NULLS FIRST
                    PATTERN (A) DEFINE A AS true)",
            )
            .unwrap()
            .parse_table_factor()
            .unwrap();
        let clause = build_parsed_match_clause(&context, &table_factor).unwrap();
        assert_eq!(
            clause
                .order_by
                .iter()
                .map(|sort| (sort.direction, sort.null_ordering))
                .collect::<Vec<_>>(),
            vec![
                (
                    MatchRecognizeSortDirection::Asc,
                    MatchRecognizeNullOrdering::Last
                ),
                (
                    MatchRecognizeSortDirection::Asc,
                    MatchRecognizeNullOrdering::Last
                ),
                (
                    MatchRecognizeSortDirection::Desc,
                    MatchRecognizeNullOrdering::Last
                ),
                (
                    MatchRecognizeSortDirection::Desc,
                    MatchRecognizeNullOrdering::First
                ),
            ],
            "{setting}"
        );
    }
}

#[test]
fn ordered_set_measures_preserve_parsed_arguments_and_sort() -> Result<()> {
    let context = AdapterTestContext(ConfigOptions::default());
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::new(),
        partition_by: &[],
        order_by: &[],
    };
    let measure = |sql| adapter.adapt_expr(SqlClause::Measures, parse_expr(sql));
    for (sql, leading_value, asc, nulls_first) in [
        (
            "approx_percentile_cont(0.75) WITHIN GROUP (ORDER BY v)",
            true,
            true,
            false,
        ),
        (
            "approx_percentile_cont(0.75 ORDER BY v DESC NULLS LAST)",
            false,
            false,
            false,
        ),
        (
            "approx_percentile_cont(v, 0.75 ORDER BY v DESC NULLS LAST)",
            true,
            false,
            false,
        ),
    ] {
        let ParsedMatchExpr::Aggregate(call) = measure(sql)?.expr else {
            panic!("{sql}")
        };
        let value = parsed_input(parse_expr("v"));
        let mut expected_args = vec![parsed_input(parse_expr("0.75"))];
        if leading_value {
            expected_args.insert(0, value.clone());
        }
        assert_eq!(call.args, expected_args, "{sql}");
        assert_eq!(
            call.order_by,
            vec![MatchExprSort {
                expr: Box::new(value),
                asc,
                nulls_first
            }],
            "{sql}"
        );
    }
    for (sql, reason) in [
        (
            "approx_percentile_cont(0.75 ORDER BY v) WITHIN GROUP (ORDER BY v)",
            "ORDER BY and WITHIN GROUP clauses cannot be used together",
        ),
        (
            "approx_percentile_cont(0.75) WITHIN GROUP (ORDER BY v, ts)",
            "Only a single ordering expression",
        ),
        (
            "sum(v) WITHIN GROUP (ORDER BY ts)",
            "only supported for ordered-set aggregate functions",
        ),
    ] {
        let error = measure(sql).unwrap_err().to_string();
        assert!(error.contains(reason), "{sql}: {error}");
    }
    Ok(())
}

#[test]
fn ordered_set_measures_compare_bound_values() -> Result<()> {
    use datafusion::arrow::datatypes::{Field, Schema};

    let mut context = AdapterTestContext(ConfigOptions::default());
    let schema = DFSchema::try_from_qualified_schema(
        "t",
        &Schema::new(vec![
            Field::new("v", ArrowDataType::Float64, false),
            Field::new("V", ArrowDataType::Float64, false),
        ]),
    )?;
    for (sql, arg_count) in [
        ("approx_percentile_cont(v, 0.75, 100 ORDER BY V)", 3),
        ("approx_percentile_cont(t.v, 0.75, 100 ORDER BY v)", 3),
        ("approx_percentile_cont((v), 0.75, 100 ORDER BY v)", 3),
        ("approx_percentile_cont(A.v, 0.75, 100 ORDER BY A.V)", 3),
        ("approx_percentile_cont(v, 0.75, 100 ORDER BY \"V\")", 4),
        ("approx_percentile_cont(0.75, 100 ORDER BY v)", 3),
        ("approx_percentile_cont(0.75) WITHIN GROUP (ORDER BY v)", 2),
        (
            "approx_percentile_cont(v, 0.75, 100) WITHIN GROUP (ORDER BY v)",
            4,
        ),
    ] {
        let table_sql = format!(
            "t MATCH_RECOGNIZE (MEASURES {sql} + 1 AS p PATTERN (A) DEFINE A AS true)"
        );
        let table_factor = Parser::new(&GenericDialect)
            .try_with_sql(&table_sql)
            .unwrap()
            .parse_table_factor()
            .unwrap();
        let parsed = build_parsed_match_clause(&context, &table_factor)?;
        let bound = bind_parsed_match_clause(&mut context, &schema, parsed)?;
        let BoundMatchExpr::Binary { left, .. } = &bound.measures[0].expression else {
            panic!("expected a binary measure for {sql}");
        };
        let BoundMatchExpr::Aggregate(call) = left.as_ref() else {
            panic!("expected an aggregate for {sql}");
        };
        assert_eq!(call.args.len(), arg_count, "{sql}");
        assert_eq!(
            call.args.first(),
            Some(call.order_by[0].expr.as_ref()),
            "{sql}"
        );
    }
    Ok(())
}

#[test]
fn aggregate_null_treatment_requires_udaf_support() {
    use datafusion::common::DataFusionError;
    use datafusion::logical_expr::expr::NullTreatment::{IgnoreNulls, RespectNulls};

    for sql in [
        "SUM(v IGNORE NULLS)",
        "SUM(v RESPECT NULLS)",
        "SUM(v) IGNORE NULLS",
        "SUM(v) RESPECT NULLS",
    ] {
        let error = adapt_test_expr(parse_expr(sql)).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Plan(reason)
                if reason == "[IGNORE | RESPECT] NULLS are not permitted for sum"),
            "{sql}: {error}"
        );
    }

    for (sql, expected) in [
        ("ARRAY_AGG(v IGNORE NULLS)", IgnoreNulls),
        ("ARRAY_AGG(v) RESPECT NULLS", RespectNulls),
    ] {
        let ParsedMatchExpr::Aggregate(call) =
            adapt_test_expr(parse_expr(sql)).unwrap().expr
        else {
            panic!("expected an aggregate for {sql}");
        };
        assert_eq!(call.null_treatment, Some(expected), "{sql}");
    }
}

#[test]
fn aggregate_rejects_inner_and_outer_null_treatment() {
    use datafusion::sql::sqlparser::ast::NullTreatment::{IgnoreNulls, RespectNulls};

    for inner in [IgnoreNulls, RespectNulls] {
        let SQLExpr::Function(mut func) = parse_expr("SUM(A.value) IGNORE NULLS") else {
            panic!("expected aggregate function");
        };
        // sqlparser accepts a null treatment in either position. Build the
        // duplicate explicitly to exercise the adapter's AST boundary.
        let FunctionArguments::List(args) = &mut func.args else {
            panic!("expected aggregate argument list");
        };
        args.clauses
            .push(FunctionArgumentClause::IgnoreOrRespectNulls(inner));
        let error = adapt_test_expr(SQLExpr::Function(func))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Calling sum: Duplicated null treatment clause"),
            "{error}"
        );
    }
}

#[test]
fn matcher_and_aggregate_order_reject_using() {
    use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;

    let context = AdapterTestContext(ConfigOptions::default());
    let mut table_factor = Parser::new(&GenericDialect)
        .try_with_sql("t MATCH_RECOGNIZE (ORDER BY ts PATTERN (A) DEFINE A AS true)")
        .unwrap()
        .parse_table_factor()
        .unwrap();
    let using_sort = Parser::new(&PostgreSqlDialect {})
        .try_with_sql("ts USING <")
        .unwrap()
        .parse_order_by_expr()
        .unwrap();
    let TableFactor::MatchRecognize { order_by, .. } = &mut table_factor else {
        panic!("expected matcher")
    };
    *order_by = vec![using_sort];
    let matcher_error = build_parsed_match_clause(&context, &table_factor)
        .unwrap_err()
        .to_string();

    let aggregate = Parser::new(&PostgreSqlDialect {})
        .try_with_sql("SUM(value ORDER BY ts USING >)")
        .unwrap()
        .parse_expr()
        .unwrap();
    let aggregate_error = adapt_test_expr(aggregate).unwrap_err().to_string();
    for (entry, error, operator) in [
        ("matcher", matcher_error, "<"),
        ("aggregate", aggregate_error, ">"),
    ] {
        assert!(
            error.contains(&format!("ORDER BY USING is not supported: {operator}")),
            "{entry}: {error}"
        );
    }
}

#[test]
fn injected_windows_keep_whole_partition_frames() {
    let context = AdapterTestContext(ConfigOptions::default());
    let SQLExpr::Function(resolved_order) =
        parse_expr("LAG(value) OVER (ORDER BY ts DESC NULLS LAST)")
    else {
        panic!("expected window")
    };
    let Some(WindowType::WindowSpec(order)) = resolved_order.over else {
        panic!("expected spec")
    };
    let partition_by = [parse_expr("partition_key")];
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &partition_by,
        order_by: &order.order_by,
    };
    let transcript = [
        "LAG(value)",
        "LAG(value) OVER ()",
        "LAG(value) OVER (PARTITION BY other_key)",
        "LAG(value) OVER (ORDER BY ts DESC)",
    ]
    .map(|sql| {
        let SQLExpr::Function(func) = parse_expr(sql) else {
            panic!("{sql}")
        };
        let func = adapter
            .inject_define_window(SqlClause::Define, func)
            .unwrap();
        assert!(
            matches!(&func.over, Some(WindowType::WindowSpec(_))),
            "{sql}"
        );
        format!("{sql}\n=> {func}")
    })
    .join("\n");
    assert_eq!(
        transcript,
        "\
LAG(value)
=> LAG(value) OVER (PARTITION BY partition_key ORDER BY ts DESC NULLS LAST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
LAG(value) OVER ()
=> LAG(value) OVER (PARTITION BY partition_key ORDER BY ts DESC NULLS LAST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
LAG(value) OVER (PARTITION BY other_key)
=> LAG(value) OVER (PARTITION BY other_key ORDER BY ts DESC NULLS LAST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
LAG(value) OVER (ORDER BY ts DESC)
=> LAG(value) OVER (PARTITION BY partition_key ORDER BY ts DESC)"
    );
}

#[test]
fn aggregate_order_uses_session_defaults() {
    for (setting, expected) in [
        ("nulls_max", vec![false, false, true, false]),
        ("nulls_min", vec![true, true, false, false]),
    ] {
        let mut options = ConfigOptions::default();
        options.sql_parser.default_null_ordering = setting.to_string();
        let context = AdapterTestContext(options);
        let adapter = SqlAdapter {
            context: &context,
            pattern_symbols: BTreeSet::from(["A".to_string()]),
            partition_by: &[],
            order_by: &[],
        };
        let adapted = adapter
            .adapt_expr(
                SqlClause::Measures,
                parse_expr("SUM(value ORDER BY ts, ts ASC, ts DESC, ts DESC NULLS LAST)"),
            )
            .unwrap();
        let ParsedMatchExpr::Aggregate(aggregate) = adapted.expr else {
            panic!("expected aggregate")
        };
        assert_eq!(
            aggregate
                .order_by
                .iter()
                .map(|sort| sort.asc)
                .collect::<Vec<_>>(),
            vec![true, true, false, false],
            "{setting}"
        );
        assert_eq!(
            aggregate
                .order_by
                .iter()
                .map(|sort| sort.nulls_first)
                .collect::<Vec<_>>(),
            expected,
            "{setting}"
        );
    }
}

#[tokio::test]
async fn custom_cast_target_fields_are_rejected() -> Result<()> {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{Field, FieldRef, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::planner::TypePlanner;
    use datafusion::prelude::SessionContext;

    #[derive(Debug)]
    struct UuidPlanner(FieldRef);
    impl TypePlanner for UuidPlanner {
        fn plan_type_field(&self, sql_type: &SQLDataType) -> Result<Option<FieldRef>> {
            Ok(matches!(sql_type, SQLDataType::Uuid).then(|| Arc::clone(&self.0)))
        }
    }
    let source_metadata =
        datafusion::arrow::datatypes::Metadata::new().with("origin", "value");
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("value", ArrowDataType::Int64, true)
                .with_metadata(source_metadata.clone()),
        ])),
        vec![Arc::new(Int64Array::from(vec![1]))],
    )?;
    for (target, type_only) in [
        (
            Field::new("", ArrowDataType::Int64, true).with_metadata(
                datafusion::arrow::datatypes::Metadata::new()
                    .with("ARROW:extension:name", "test.int64"),
            ),
            false,
        ),
        (Field::new("named", ArrowDataType::Int64, true), false),
        (Field::new("", ArrowDataType::Int64, false), false),
        (Field::new("", ArrowDataType::Int64, true), true),
    ] {
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_type_planner(Arc::new(UuidPlanner(Arc::new(target.clone()))))
            .with_relation_planners(vec![Arc::new(crate::sql::MatchRecognizePlanner)])
            .build();
        let context = SessionContext::new_with_state(state);
        context.register_batch("t", batch.clone())?;
        let ordinary = context
            .sql("SELECT CAST(value AS UUID) AS u FROM t")
            .await?;
        assert_eq!(
            ordinary.schema().field(0).metadata(),
            if type_only {
                &source_metadata
            } else {
                target.metadata()
            },
            "{target:?}"
        );
        let result = context
            .sql(
                "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY value
            MEASURES CAST(A.value AS UUID) AS u PATTERN (A) DEFINE A AS true)",
            )
            .await;
        if type_only {
            assert_eq!(result?.schema().field(0).metadata(), &source_metadata);
        } else {
            let error = result.expect_err("explicit target field").to_string();
            assert!(
                error.contains("MATCH_RECOGNIZE CAST does not support"),
                "{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn deep_binary_chains_preserve_operand_order_and_symbol_identity() {
    for right_deep in [false, true] {
        let mut expr =
            SQLExpr::CompoundIdentifier(vec![Ident::new("a"), Ident::new("value")]);
        for index in 0..96 {
            let input = SQLExpr::Identifier(Ident::new(format!("value_{index}")));
            expr = if right_deep {
                binary(input, BinaryOperator::Minus, expr)
            } else {
                binary(expr, BinaryOperator::Minus, input)
            };
        }
        let adapted = adapt_test_expr(expr).unwrap();
        assert!(adapted.structured);
        let mut expr = adapted.expr;
        for index in (0..96).rev() {
            let ParsedMatchExpr::Binary { left, op, right } = expr else {
                panic!("expected binary chain at {index}");
            };
            assert_eq!(op, Operator::Minus);
            let (next, input) = if right_deep {
                (right, left)
            } else {
                (left, right)
            };
            assert_eq!(
                *input,
                parsed_input(SQLExpr::Identifier(Ident::new(format!("value_{index}"))))
            );
            expr = *next;
        }
        assert_eq!(
            expr,
            ParsedMatchExpr::PatternField(ParsedPatternField {
                symbol: "A".to_string(),
                column: Ident::new("value"),
            })
        );
    }
}

#[test]
fn binary_adaptation_preserves_original_ordinary_subtrees() {
    let nested = SQLExpr::Nested(Box::new(SQLExpr::Identifier(Ident::new("value"))));
    let ordinary = binary(
        nested.clone(),
        BinaryOperator::Custom("custom_operator".to_string()),
        SQLExpr::Identifier(Ident::new("other")),
    );
    let adapted = adapt_test_expr(ordinary.clone()).unwrap();
    assert!(!adapted.structured);
    assert_eq!(adapted.expr, parsed_input(ordinary.clone()));

    let pattern = SQLExpr::CompoundIdentifier(vec![Ident::new("a"), Ident::new("v")]);
    let adapted = adapt_test_expr(binary(
        pattern.clone(),
        BinaryOperator::Minus,
        ordinary.clone(),
    ))
    .unwrap();
    let ParsedMatchExpr::Binary { right, .. } = adapted.expr else {
        panic!("expected structured parent");
    };
    assert_eq!(*right, parsed_input(ordinary));

    let adapted =
        adapt_test_expr(binary(nested, BinaryOperator::Minus, pattern)).unwrap();
    let ParsedMatchExpr::Binary { left, .. } = adapted.expr else {
        panic!("expected structured parent");
    };
    assert_eq!(
        *left,
        parsed_input(SQLExpr::Identifier(Ident::new("value")))
    );
}

#[test]
fn binary_adaptation_reports_isolated_child_and_operator_failures() {
    let value = || SQLExpr::Identifier(Ident::new("value"));
    for (left, operator, right, message) in [
        (
            SQLExpr::Identifier(Ident::new("__mr_left")),
            BinaryOperator::Plus,
            value(),
            "reserved internal column '__mr_left'",
        ),
        (
            value(),
            BinaryOperator::Plus,
            SQLExpr::Identifier(Ident::new("__mr_right")),
            "reserved internal column '__mr_right'",
        ),
        (
            SQLExpr::CompoundIdentifier(vec![Ident::new("A"), Ident::new("v")]),
            BinaryOperator::Custom("custom_operator".into()),
            value(),
            "does not support binary operator 'custom_operator'",
        ),
    ] {
        let error = adapt_test_expr(binary(left, operator, right))
            .unwrap_err()
            .to_string();
        assert!(error.contains(message), "{error}");
    }
}

fn binary(left: SQLExpr, op: BinaryOperator, right: SQLExpr) -> SQLExpr {
    SQLExpr::BinaryOp {
        left: Box::new(left),
        op,
        right: Box::new(right),
    }
}

fn parse_expr(sql: &str) -> SQLExpr {
    Parser::new(&GenericDialect)
        .try_with_sql(sql)
        .unwrap()
        .parse_expr()
        .unwrap()
}

fn adapt_test_expr(expr: SQLExpr) -> Result<AdaptedSqlExpr> {
    let context = AdapterTestContext(ConfigOptions::default());
    SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &[],
        order_by: &[],
    }
    .adapt_expr(SqlClause::Define, expr)
}

struct AdapterTestContext(ConfigOptions);

impl RelationPlannerContext for AdapterTestContext {
    fn context_provider(&self) -> &dyn ContextProvider {
        self
    }

    fn plan(&mut self, table: TableFactor) -> Result<LogicalPlan> {
        use datafusion::logical_expr::planner::{RelationPlanner, RelationPlanning};

        if matches!(table, TableFactor::MatchRecognize { .. }) {
            let RelationPlanning::Planned(planned) =
                crate::sql::MatchRecognizePlanner.plan_relation(table, self)?
            else {
                unreachable!("MatchRecognizePlanner handles TableFactor::MatchRecognize");
            };
            return Ok(planned.plan);
        }
        datafusion::logical_expr::LogicalPlanBuilder::empty(false).build()
    }

    fn sql_to_expr(
        &mut self,
        expr: SQLExpr,
        schema: &DFSchema,
    ) -> Result<datafusion::logical_expr::Expr> {
        SqlToRel::new(self).sql_to_expr(expr, schema, &mut PlannerContext::new())
    }

    fn sql_expr_to_logical_expr(
        &mut self,
        _: SQLExpr,
        _: &DFSchema,
    ) -> Result<datafusion::logical_expr::Expr> {
        unreachable!("pattern validation precedes expression binding")
    }

    fn normalize_ident(&self, ident: Ident) -> String {
        IdentNormalizer::new(self.0.sql_parser.enable_ident_normalization)
            .normalize(ident)
    }

    fn object_name_to_table_reference(
        &self,
        _: ObjectName,
    ) -> Result<datafusion::common::TableReference> {
        unreachable!("the test input is already planned")
    }
}

#[test]
fn planner_rejects_and_drops_deeply_stacked_quantifiers() {
    use datafusion::common::DataFusionError;
    use datafusion::logical_expr::planner::RelationPlanner;

    let sql = format!(
        "t MATCH_RECOGNIZE (PATTERN (A{}) DEFINE A AS true)",
        "+".repeat(10_000)
    );
    let factor = Parser::new(&GenericDialect)
        .try_with_sql(&sql)
        .unwrap()
        .parse_table_factor()
        .unwrap();
    let mut context = AdapterTestContext(ConfigOptions::default());
    let result = crate::sql::MatchRecognizePlanner.plan_relation(factor, &mut context);
    assert!(
        matches!(result, Err(DataFusionError::Plan(reason)) if reason.contains("possessive quantifiers"))
    );
}

#[test]
fn planner_rejects_and_drops_nested_deeply_stacked_quantifiers() {
    use datafusion::common::DataFusionError;
    use datafusion::logical_expr::planner::RelationPlanner;

    let parse_match_recognize = |pattern: &str| {
        let sql = format!("t MATCH_RECOGNIZE (PATTERN ({pattern}) DEFINE A AS true)");
        Parser::new(&GenericDialect)
            .try_with_sql(&sql)
            .unwrap()
            .parse_table_factor()
            .unwrap()
    };
    let deep_pattern = format!("A{}", "+".repeat(10_000));

    for outer_pattern in ["A", deep_pattern.as_str()] {
        let inner = parse_match_recognize(&deep_pattern);
        let mut outer = parse_match_recognize(outer_pattern);
        let TableFactor::MatchRecognize { table, .. } = &mut outer else {
            panic!("expected MATCH_RECOGNIZE table factor");
        };
        **table = inner;

        let mut context = AdapterTestContext(ConfigOptions::default());
        let result = crate::sql::MatchRecognizePlanner.plan_relation(outer, &mut context);
        assert!(
            matches!(result, Err(DataFusionError::Plan(reason)) if reason.contains("possessive quantifiers")),
            "outer_pattern len={}",
            outer_pattern.len()
        );
    }
}

impl ContextProvider for AdapterTestContext {
    fn get_table_source(
        &self,
        _name: datafusion::common::TableReference,
    ) -> Result<Arc<dyn datafusion::logical_expr::TableSource>> {
        unreachable!("expression adaptation does not resolve tables")
    }

    fn get_function_meta(&self, _name: &str) -> Option<Arc<ScalarUDF>> {
        None
    }

    fn get_higher_order_meta(
        &self,
        _name: &str,
    ) -> Option<Arc<datafusion::logical_expr::HigherOrderUDF>> {
        None
    }

    fn get_aggregate_meta(&self, name: &str) -> Option<Arc<AggregateUDF>> {
        use datafusion::functions_aggregate::approx_percentile_cont::approx_percentile_cont_udaf;
        use datafusion::functions_aggregate::array_agg::array_agg_udaf;
        use datafusion::functions_aggregate::sum::sum_udaf;
        match name {
            "approx_percentile_cont" => Some(approx_percentile_cont_udaf()),
            "array_agg" => Some(array_agg_udaf()),
            "sum" => Some(sum_udaf()),
            _ => None,
        }
    }

    fn get_window_meta(&self, _name: &str) -> Option<Arc<WindowUDF>> {
        None
    }

    fn get_variable_type(&self, _variable_names: &[String]) -> Option<ArrowDataType> {
        None
    }

    fn options(&self) -> &ConfigOptions {
        &self.0
    }

    fn udf_names(&self) -> Vec<String> {
        vec![]
    }

    fn higher_order_function_names(&self) -> Vec<String> {
        vec![]
    }

    fn udaf_names(&self) -> Vec<String> {
        vec![]
    }

    fn udwf_names(&self) -> Vec<String> {
        vec![]
    }
}

#[test]
fn scalar_function_modifiers_require_ordinary_arguments() {
    for (sql, modifier) in [
        ("abs(A.value) FILTER (WHERE enabled)", "FILTER"),
        ("abs(A.value) IGNORE NULLS", "null treatment"),
        ("abs(A.value) RESPECT NULLS", "null treatment"),
        ("abs(A.value) WITHIN GROUP (ORDER BY ts)", "WITHIN GROUP"),
        ("{fn abs(A.value)}", "ODBC function syntax"),
        ("abs(DISTINCT A.value)", "duplicate treatment"),
        ("abs(ALL A.value)", "duplicate treatment"),
    ] {
        let error = adapt_test_expr(parse_expr(sql)).unwrap_err().to_string();
        assert!(
            error.contains(&format!("function 'abs' does not support {modifier}")),
            "{sql}: {error}"
        );

        let ordinary = parse_expr(&sql.replace("A.value", "value"));
        let adapted = adapt_test_expr(ordinary.clone()).unwrap();
        assert!(!adapted.structured, "{sql}");
        assert_eq!(adapted.expr, parsed_input(ordinary), "{sql}");
    }
}

#[test]
fn scalar_function_modifiers_validate_child_expressions() {
    use datafusion::common::DataFusionError;

    for (sql, expected) in [
        (
            "abs(value) FILTER (WHERE A.value > 0)",
            "function 'abs' does not support FILTER",
        ),
        (
            "abs(value) FILTER (WHERE PREV(value) > 0)",
            "function 'abs' does not support FILTER",
        ),
        (
            "abs(value) FILTER (WHERE (SELECT 1) = 1)",
            "cannot contain subqueries",
        ),
        (
            "abs(value) FILTER (WHERE __mr_x > 0)",
            "reserved internal column '__mr_x'",
        ),
        (
            "abs(value) WITHIN GROUP (ORDER BY A.ts)",
            "function 'abs' does not support WITHIN GROUP",
        ),
        (
            "abs(A.value)(value)",
            "function 'abs' does not support function parameters",
        ),
        (
            "abs(A.*)(value)",
            "function 'abs' does not support function parameters",
        ),
        (
            "my_udf(x => value) FILTER (WHERE A.value > 0)",
            "function 'my_udf' does not support FILTER",
        ),
        (
            "TRY_CAST(abs(value) FILTER (WHERE (SELECT 1) = 1) AS INT)",
            "cannot contain subqueries",
        ),
        (
            "TRY_CAST(abs(value) FILTER (WHERE __mr_x > 0) AS INT)",
            "reserved internal column '__mr_x'",
        ),
        (
            "TRY_CAST(abs((SELECT 1))(value) AS INT)",
            "cannot contain subqueries",
        ),
        (
            "value LIKE '%' ESCAPE (SELECT '\\')",
            "cannot contain subqueries",
        ),
        (
            "value LIKE '%' ESCAPE __mr_x",
            "reserved internal column '__mr_x'",
        ),
    ] {
        let error = adapt_test_expr(parse_expr(sql)).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Plan(reason) if reason.contains(expected)),
            "{sql}: {error}"
        );
    }

    let context = AdapterTestContext(ConfigOptions::default());
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &[],
        order_by: &[],
    };
    for clause in [
        SqlClause::Measures,
        SqlClause::PartitionBy,
        SqlClause::OrderBy,
    ] {
        for (sql, expected) in [
            (
                "abs(value) FILTER (WHERE ROW_NUMBER() OVER () > 0)",
                "function 'abs' does not support FILTER",
            ),
            (
                "abs(value) FILTER (WHERE LAG(value) > 0)",
                "function 'abs' does not support FILTER",
            ),
            (
                "abs(value) WITHIN GROUP (ORDER BY SUM(value) OVER ())",
                "function 'abs' does not support WITHIN GROUP",
            ),
            (
                "TRY_CAST(ROW_NUMBER() OVER (PARTITION BY part ORDER BY ts) AS INT)",
                "does not support TRY_CAST",
            ),
        ] {
            let error = adapter.adapt_expr(clause, parse_expr(sql)).unwrap_err();
            assert!(
                matches!(&error, DataFusionError::Plan(reason) if reason.contains(expected)),
                "{clause:?} {sql}: {error}"
            );
        }
    }

    for sql in [
        "abs(value) FILTER (WHERE enabled)",
        "my_udf(x => value) FILTER (WHERE enabled)",
        "TRY_CAST(abs(value) FILTER (WHERE enabled) AS INT)",
    ] {
        let ordinary = parse_expr(sql);
        let adapted = adapt_test_expr(ordinary.clone()).unwrap();
        assert!(!adapted.structured, "{sql}");
        assert_eq!(adapted.expr, parsed_input(ordinary), "{sql}");
    }
}

#[test]
fn structured_function_calls_preserve_registry_identity() {
    for (sql, expected) in [
        ("ABS(A.value)", "abs"),
        ("\"ABS\"(A.value)", "ABS"),
        ("bogus.abs(A.value)", "bogus.abs"),
        ("\"ns\".\"Abs\"(A.value)", "\"ns\".\"Abs\""),
        ("bogus.sum(A.value)", "bogus.sum"),
        ("bogus.first(A.value)", "bogus.first"),
        ("bogus.match_number(A.value)", "bogus.match_number"),
        ("\"SUM\"(A.value)", "SUM"),
        ("\"FIRST\"(A.value)", "FIRST"),
        ("\"LAG\"(A.value)", "LAG"),
        ("\"MATCH_NUMBER\"(A.value)", "MATCH_NUMBER"),
    ] {
        let adapted = adapt_test_expr(parse_expr(sql)).unwrap();
        let ParsedMatchExpr::ScalarFunction { name, .. } = adapted.expr else {
            panic!("{sql} must retain its scalar registry identity");
        };
        assert_eq!(name, expected, "{sql}");
    }
    for sql in ["bogus.match_number()", "\"MATCH_NUMBER\"()"] {
        let expression = parse_expr(sql);
        let adapted = adapt_test_expr(expression.clone()).unwrap();
        assert!(!adapted.structured, "{sql}");
        assert_eq!(adapted.expr, parsed_input(expression), "{sql}");
    }
}

#[tokio::test]
async fn structured_function_lookup_matches_ordinary_sql() -> Result<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::{ColumnarValue, Expr, Volatility, create_udf};
    use datafusion::prelude::SessionContext;

    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_relation_planners(vec![Arc::new(crate::sql::MatchRecognizePlanner)])
        .build();
    let context = SessionContext::new_with_state(state);
    let query = |call: &str| {
        format!(
            "WITH t(v) AS (VALUES (-2)) SELECT x FROM t MATCH_RECOGNIZE (
               ORDER BY v MEASURES {call}(FIRST(A.v)) AS x
               ONE ROW PER MATCH PATTERN (A) DEFINE A AS TRUE)"
        )
    };
    let Err(error) = context.sql(&query("bogus.abs")).await else {
        panic!("a missing qualified function must not resolve native abs");
    };
    let error = error.to_string();
    assert!(error.contains("bogus.abs"), "{error}");

    for (registered, call) in [
        ("ns.abs", "ns.abs"),
        ("ABS", "\"ABS\""),
        ("FIRST", "\"FIRST\""),
        ("MATCH_NUMBER", "\"MATCH_NUMBER\""),
        ("lag", "LAG"),
        ("lead", "LEAD"),
        ("first_value", "FIRST_VALUE"),
        ("last_value", "LAST_VALUE"),
    ] {
        context.register_udf(create_udf(
            registered,
            vec![ArrowDataType::Int64],
            ArrowDataType::Utf8,
            Volatility::Immutable,
            Arc::new(|_| {
                Ok(ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                    "selected exact function".into(),
                ))))
            }),
        ));
        let ordinary = context.sql(&format!("SELECT {call}(-2) AS x")).await?;
        let matched = context.sql(&query(call)).await?;
        assert_eq!(
            matched.schema().field(0).data_type(),
            ordinary.schema().field(0).data_type(),
            "{call} must select the same registered function"
        );
        assert_eq!(matched.schema().field(0).data_type(), &ArrowDataType::Utf8);

        let selected = matched.logical_plan().apply(|plan| {
            plan.apply_expressions(|expr| {
                expr.apply(|expr| {
                    if matches!(expr, Expr::ScalarFunction(func) if func.name() == registered) {
                        return Ok(TreeNodeRecursion::Stop);
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
            })
        })?;
        assert_eq!(
            selected,
            TreeNodeRecursion::Stop,
            "{call} must select the registered scalar UDF {registered}"
        );
    }
    Ok(())
}

#[test]
fn matcher_and_aggregate_order_reject_with_fill() {
    use datafusion::sql::sqlparser::ast::WithFill;

    let context = AdapterTestContext(ConfigOptions::default());
    let mut table_factor = Parser::new(&GenericDialect)
        .try_with_sql("t MATCH_RECOGNIZE (ORDER BY ts PATTERN (A) DEFINE A AS true)")
        .unwrap()
        .parse_table_factor()
        .unwrap();
    let with_fill = WithFill {
        from: None,
        to: None,
        step: Some(parse_expr("1")),
    };
    let TableFactor::MatchRecognize { order_by, .. } = &mut table_factor else {
        panic!("expected matcher")
    };
    order_by[0].with_fill = Some(with_fill.clone());
    let matcher_error = build_parsed_match_clause(&context, &table_factor)
        .unwrap_err()
        .to_string();

    let SQLExpr::Function(mut aggregate) = parse_expr("SUM(value ORDER BY ts)") else {
        panic!("expected aggregate function")
    };
    let FunctionArguments::List(args) = &mut aggregate.args else {
        panic!("expected aggregate argument list")
    };
    let Some(FunctionArgumentClause::OrderBy(items)) = args.clauses.first_mut() else {
        panic!("expected aggregate ORDER BY clause")
    };
    items[0].with_fill = Some(with_fill);
    let aggregate_error = adapt_test_expr(SQLExpr::Function(aggregate))
        .unwrap_err()
        .to_string();

    for (entry, error) in [("matcher", matcher_error), ("aggregate", aggregate_error)] {
        assert!(
            error.contains("ORDER BY WITH FILL is not supported: WITH FILL STEP 1"),
            "{entry}: {error}"
        );
    }
}

#[test]
fn measure_aliases_follow_identifier_normalization() {
    let table_factor = Parser::new(&GenericDialect)
        .try_with_sql(
            "t MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES FIRST(A.price) AS StartPrice, LAST(A.price) AS \"EndPrice\"
                PATTERN (A) DEFINE A AS true)",
        )
        .unwrap()
        .parse_table_factor()
        .unwrap();

    for (enable_ident_normalization, expected) in [
        (
            true,
            vec![Some("startprice".to_string()), Some("EndPrice".to_string())],
        ),
        (
            false,
            vec![Some("StartPrice".to_string()), Some("EndPrice".to_string())],
        ),
    ] {
        let mut options = ConfigOptions::default();
        options.sql_parser.enable_ident_normalization = enable_ident_normalization;
        let context = AdapterTestContext(options);
        let clause = build_parsed_match_clause(&context, &table_factor).unwrap();
        let names = clause
            .measures
            .into_iter()
            .map(|measure| measure.name)
            .collect::<Vec<_>>();
        assert_eq!(names, expected, "normalize={enable_ident_normalization}");
    }
}

#[tokio::test]
async fn measure_aliases_normalize_in_sql_planning() -> Result<()> {
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::SessionContext;

    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_relation_planners(vec![Arc::new(crate::sql::MatchRecognizePlanner)])
        .build();
    let context = SessionContext::new_with_state(state);
    let df = context
        .sql(
            "WITH t(v) AS (VALUES (10))
             SELECT startprice, \"EndPrice\"
             FROM t MATCH_RECOGNIZE (
                 ORDER BY v
                 MEASURES FIRST(A.v) AS StartPrice, LAST(A.v) AS \"EndPrice\"
                 ONE ROW PER MATCH
                 PATTERN (A)
                 DEFINE A AS TRUE
             )",
        )
        .await?;
    let fields = df
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    assert_eq!(fields, vec!["startprice", "EndPrice"]);
    Ok(())
}

#[test]
fn bind_parsed_match_clause_preserves_explicit_output_contract() -> Result<()> {
    use datafusion::arrow::datatypes::{Field, Schema};

    let mut context = AdapterTestContext(ConfigOptions::default());
    let table_factor = Parser::new(&GenericDialect)
        .try_with_sql("t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)")
        .unwrap()
        .parse_table_factor()
        .unwrap();
    let mut clause = build_parsed_match_clause(&context, &table_factor)?;
    clause.definitions.clear();
    clause.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
        MatchRecognizeNamedExpression {
            name: "out_price".to_string(),
            expression: ParsedMatchExpr::PatternField(ParsedPatternField {
                symbol: "A".to_string(),
                column: Ident::new("price"),
            }),
        },
    ]);

    let schema = DFSchema::try_from(Schema::new(vec![Field::new(
        "price",
        ArrowDataType::Int64,
        true,
    )]))?;
    let bound = bind_parsed_match_clause(&mut context, &schema, clause.clone())?;
    assert_eq!(
        bound.output,
        MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
            MatchRecognizeNamedExpression {
                name: "out_price".to_string(),
                expression: BoundMatchExpr::PatternField(MatchPatternFieldRef {
                    symbol: "A".to_string(),
                    column: Column::from_name("price"),
                }),
            },
        ])
    );
    Ok(())
}

#[test]
fn compound_field_access_rejects_pattern_variables_and_preserves_ordinary_inputs() {
    for (sql, form) in [
        ("A.arr[1]", "field access"),
        ("A.arr[1][2]", "field access"),
        ("A.arr[1].field", "field access"),
        ("(A.arr)[1]", "field access"),
        ("arr[A.idx]", "field access"),
        ("A.arr[1] > 0", "field access"),
        ("TRY_CAST(A.arr[1] AS INT)", "TRY_CAST"),
    ] {
        let error = adapt_test_expr(parse_expr(sql)).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "MATCH_RECOGNIZE DEFINE does not support {form} with pattern variables or MATCH_RECOGNIZE functions"
            )),
            "{sql}: {error}"
        );
    }

    for sql in ["t.arr[1]", "a.events.arr[1]", "A[1]"] {
        let original = parse_expr(sql);
        let adapted = adapt_test_expr(original.clone()).unwrap();
        assert!(!adapted.structured, "{sql}");
        assert_eq!(adapted.expr, parsed_input(original), "{sql}");
    }
}

#[test]
fn deep_binary_adaptation_errors_and_ordinary_chains_do_not_overflow() {
    const DEPTH: usize = 10_000;

    for right_deep in [false, true] {
        let mut expr = SQLExpr::Identifier(Ident::new("__mr_bad"));
        for index in 0..DEPTH {
            let other = SQLExpr::Identifier(Ident::new(format!("v_{index}")));
            expr = if right_deep {
                binary(other, BinaryOperator::Plus, expr)
            } else {
                binary(expr, BinaryOperator::Plus, other)
            };
        }
        let error = adapt_test_expr(expr).unwrap_err().to_string();
        assert!(
            error.contains("reserved internal column '__mr_bad'"),
            "right_deep={right_deep}: {error}"
        );
    }

    let mut structured_expr =
        SQLExpr::CompoundIdentifier(vec![Ident::new("A"), Ident::new("value")]);
    for index in 0..DEPTH {
        structured_expr = binary(
            structured_expr,
            BinaryOperator::Plus,
            SQLExpr::Identifier(Ident::new(format!("v_{index}"))),
        );
    }
    let bad_op_expr = binary(
        structured_expr,
        BinaryOperator::Custom("custom_operator".to_string()),
        SQLExpr::Identifier(Ident::new("tail")),
    );
    let error = adapt_test_expr(bad_op_expr).unwrap_err().to_string();
    assert!(
        error.contains("does not support binary operator 'custom_operator'"),
        "{error}"
    );

    let mut ordinary = SQLExpr::Identifier(Ident::new("v_0"));
    for index in 1..DEPTH {
        ordinary = binary(
            ordinary,
            BinaryOperator::Plus,
            SQLExpr::Identifier(Ident::new(format!("v_{index}"))),
        );
    }
    let adapted = adapt_test_expr(ordinary).unwrap();
    assert!(!adapted.structured);
    expression::dismantle_parsed_match_expr(adapted.expr);
}

#[test]
fn render_parsed_match_clause_preserves_derived_and_renders_explicit_output() -> Result<()>
{
    let context = AdapterTestContext(ConfigOptions::default());
    let table_factor = Parser::new(&GenericDialect)
        .try_with_sql("t MATCH_RECOGNIZE (ORDER BY ts PATTERN (A) DEFINE A AS price > 0)")
        .unwrap()
        .parse_table_factor()
        .unwrap();
    let mut clause = build_parsed_match_clause(&context, &table_factor)?;
    let derived_rendered = render_parsed_match_clause(&clause);
    assert!(!derived_rendered.contains("OUTPUT"), "{derived_rendered}");

    clause.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
        MatchRecognizeNamedExpression {
            name: "first_price".to_string(),
            expression: ParsedMatchExpr::PatternField(ParsedPatternField {
                symbol: "A".to_string(),
                column: Ident::new("price"),
            }),
        },
    ]);
    let explicit_rendered = render_parsed_match_clause(&clause);
    assert_eq!(
        explicit_rendered,
        format!("{derived_rendered}\nOUTPUT\n  first_price := A.price")
    );

    clause.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![]);
    let empty_rendered = render_parsed_match_clause(&clause);
    assert_eq!(
        empty_rendered,
        format!("{derived_rendered}\nOUTPUT\n  <empty>")
    );
    Ok(())
}

#[test]
fn aggregate_order_by_preserves_enclosing_clause_for_metadata() -> Result<()> {
    let context = AdapterTestContext(ConfigOptions::default());
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &[],
        order_by: &[],
    };

    for (sql, expected_metadata, expected_asc) in [
        (
            "ARRAY_AGG(v ORDER BY CLASSIFIER())",
            MatchMetadataFunction::Classifier,
            true,
        ),
        (
            "ARRAY_AGG(v ORDER BY MATCH_SEQUENCE_NUMBER() DESC)",
            MatchMetadataFunction::MatchSequenceNumber,
            false,
        ),
        (
            "ARRAY_AGG(v ORDER BY MATCH_NUMBER())",
            MatchMetadataFunction::MatchNumber,
            true,
        ),
        (
            "ARRAY_AGG(v ORDER BY EXCLUDED() DESC)",
            MatchMetadataFunction::Excluded,
            false,
        ),
    ] {
        for clause in [SqlClause::Measures, SqlClause::Define] {
            let ParsedMatchExpr::Aggregate(call) =
                adapter.adapt_expr(clause, parse_expr(sql))?.expr
            else {
                panic!("{sql} under {clause:?}");
            };
            assert_eq!(call.name, "array_agg", "{sql} under {clause:?}");
            assert_eq!(call.order_by.len(), 1, "{sql} under {clause:?}");
            assert_eq!(
                *call.order_by[0].expr,
                ParsedMatchExpr::Metadata(expected_metadata.clone()),
                "{sql} under {clause:?}"
            );
            assert_eq!(call.order_by[0].asc, expected_asc, "{sql} under {clause:?}");
        }
    }

    let ParsedMatchExpr::Aggregate(ordered_set) = adapter
        .adapt_expr(
            SqlClause::Measures,
            parse_expr(
                "approx_percentile_cont(0.5) WITHIN GROUP (ORDER BY MATCH_SEQUENCE_NUMBER())",
            ),
        )?
        .expr
    else {
        panic!("expected ordered-set aggregate");
    };
    assert_eq!(
        ordered_set.args[0],
        ParsedMatchExpr::Metadata(MatchMetadataFunction::MatchSequenceNumber)
    );
    assert_eq!(
        *ordered_set.order_by[0].expr,
        ParsedMatchExpr::Metadata(MatchMetadataFunction::MatchSequenceNumber)
    );

    let measures_window_err = adapter
        .adapt_expr(
            SqlClause::Measures,
            parse_expr("ARRAY_AGG(v ORDER BY LAG(v))"),
        )
        .unwrap_err()
        .to_string();
    assert!(
        measures_window_err.contains("LAG not allowed in MEASURES. Use PREV instead."),
        "{measures_window_err}"
    );

    let top_level_order_err = adapter
        .adapt_expr(SqlClause::OrderBy, parse_expr("CLASSIFIER()"))
        .unwrap_err()
        .to_string();
    assert!(
        top_level_order_err.contains(
            "MATCH_RECOGNIZE metadata function 'classifier' is not valid in ORDER BY"
        ),
        "{top_level_order_err}"
    );

    Ok(())
}

#[test]
fn window_functions_are_rejected_in_partition_and_order_by() {
    let context = AdapterTestContext(ConfigOptions::default());
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &[],
        order_by: &[],
    };

    for (clause, clause_label) in [
        (SqlClause::PartitionBy, "PARTITION BY"),
        (SqlClause::OrderBy, "ORDER BY"),
    ] {
        for (sql, name) in [
            ("LAG(value)", "lag"),
            ("LAG(value) OVER (ORDER BY ts)", "lag"),
            ("LEAD(value)", "lead"),
            ("LEAD(value) OVER (ORDER BY ts)", "lead"),
            ("FIRST_VALUE(value)", "first_value"),
            ("FIRST_VALUE(value) OVER (ORDER BY ts)", "first_value"),
            ("LAST_VALUE(value)", "last_value"),
            ("LAST_VALUE(value) OVER (ORDER BY ts)", "last_value"),
            ("ROW_NUMBER()", "row_number"),
            ("ROW_NUMBER() OVER (ORDER BY ts)", "row_number"),
        ] {
            let error = adapter
                .adapt_expr(clause, parse_expr(sql))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!(
                    "MATCH_RECOGNIZE {clause_label} function '{name}' does not support OVER"
                )),
                "{clause_label} {sql}: {error}"
            );
        }
    }

    for (sql, expected) in [
        (
            "t MATCH_RECOGNIZE (PARTITION BY LAG(value) ORDER BY ts PATTERN (A) DEFINE A AS true)",
            "MATCH_RECOGNIZE PARTITION BY function 'lag' does not support OVER",
        ),
        (
            "t MATCH_RECOGNIZE (ORDER BY FIRST_VALUE(value) OVER (ORDER BY ts) PATTERN (A) DEFINE A AS true)",
            "MATCH_RECOGNIZE ORDER BY function 'first_value' does not support OVER",
        ),
    ] {
        let table_factor = Parser::new(&GenericDialect)
            .try_with_sql(sql)
            .unwrap()
            .parse_table_factor()
            .unwrap();
        let error = build_parsed_match_clause(&context, &table_factor)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{sql}: {error}");
    }
}

#[tokio::test]
async fn aggregate_order_by_metadata_plans_in_sql() -> Result<()> {
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::SessionContext;

    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_relation_planners(vec![Arc::new(crate::sql::MatchRecognizePlanner)])
        .build();
    let context = SessionContext::new_with_state(state);

    let df = context
        .sql(
            "WITH t(ts, v) AS (VALUES (1, 10), (2, 20))
             SELECT vals_by_cls, vals_by_seq
             FROM t MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES
                     ARRAY_AGG(v ORDER BY CLASSIFIER()) AS vals_by_cls,
                     ARRAY_AGG(v ORDER BY MATCH_SEQUENCE_NUMBER() DESC) AS vals_by_seq
                 ONE ROW PER MATCH
                 PATTERN (A B)
                 DEFINE
                     A AS v = 10,
                     B AS v = 20
             )",
        )
        .await?;
    let fields = df
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    assert_eq!(fields, vec!["vals_by_cls", "vals_by_seq"]);

    for (sql, expected) in [
        (
            "WITH t(ts, v) AS (VALUES (1, 10))
             SELECT bad
             FROM t MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES ARRAY_AGG(v ORDER BY SUM(v)) AS bad
                 ONE ROW PER MATCH
                 PATTERN (A)
                 DEFINE A AS TRUE
             )",
            "cannot nest aggregate 'sum'",
        ),
        (
            "WITH t(ts, v) AS (VALUES (1, 10))
             SELECT bad
             FROM t MATCH_RECOGNIZE (
                 ORDER BY ts
                 MEASURES ARRAY_AGG(v ORDER BY PREV(v)) AS bad
                 ONE ROW PER MATCH
                 PATTERN (A)
                 DEFINE A AS TRUE
             )",
            "aggregates cannot contain navigation",
        ),
        (
            "WITH t(ts, v) AS (VALUES (1, 10))
             SELECT *
             FROM t MATCH_RECOGNIZE (
                 PARTITION BY LAG(v)
                 ORDER BY ts
                 PATTERN (A)
                 DEFINE A AS TRUE
             )",
            "MATCH_RECOGNIZE PARTITION BY function 'lag' does not support OVER",
        ),
        (
            "WITH t(ts, v) AS (VALUES (1, 10))
             SELECT *
             FROM t MATCH_RECOGNIZE (
                 ORDER BY FIRST_VALUE(v) OVER (ORDER BY ts)
                 PATTERN (A)
                 DEFINE A AS TRUE
             )",
            "MATCH_RECOGNIZE ORDER BY function 'first_value' does not support OVER",
        ),
    ] {
        let error = context.sql(sql).await.unwrap_err().to_string();
        assert!(error.contains(expected), "{sql}: {error}");
    }

    Ok(())
}

#[test]
fn wildcard_aggregate_rejects_distinct_and_multiple_arguments() -> Result<()> {
    let context = AdapterTestContext(ConfigOptions::default());
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &[],
        order_by: &[],
    };

    for clause in [SqlClause::Define, SqlClause::Measures] {
        for (sql, expected) in [
            (
                "COUNT(DISTINCT *)",
                "MATCH_RECOGNIZE aggregate 'COUNT(DISTINCT *)' is not supported",
            ),
            (
                "COUNT(DISTINCT *, value)",
                "MATCH_RECOGNIZE aggregate 'COUNT(DISTINCT *)' is not supported",
            ),
            (
                "COUNT(*, value)",
                "MATCH_RECOGNIZE aggregate 'COUNT(*)' cannot combine wildcard with other arguments",
            ),
            (
                "COUNT(value, *)",
                "MATCH_RECOGNIZE aggregate 'COUNT(*)' cannot combine wildcard with other arguments",
            ),
            (
                "COUNT(*, *)",
                "MATCH_RECOGNIZE aggregate 'COUNT(*)' cannot combine wildcard with other arguments",
            ),
            (
                "COUNT(*, A.*)",
                "MATCH_RECOGNIZE aggregate 'COUNT(*)' cannot combine wildcard with other arguments",
            ),
            (
                "COUNT(A.*, *)",
                "MATCH_RECOGNIZE aggregate 'COUNT(*)' cannot combine wildcard with other arguments",
            ),
            (
                "SUM(*)",
                "MATCH_RECOGNIZE aggregate 'sum(*)' is only supported for COUNT",
            ),
            (
                "COUNT(DISTINCT A.*)",
                "MATCH_RECOGNIZE aggregate 'COUNT(DISTINCT A.*)' is not supported",
            ),
        ] {
            let error = adapter
                .adapt_expr(clause, parse_expr(sql))
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{clause:?} {sql}: {error}");
        }

        let ParsedMatchExpr::Aggregate(count_star) =
            adapter.adapt_expr(clause, parse_expr("COUNT(*)"))?.expr
        else {
            panic!("COUNT(*) under {clause:?}");
        };
        assert_eq!(count_star.name, "count");
        assert!(!count_star.distinct);
        assert!(count_star.wildcard_symbol.is_none());
        assert!(count_star.filter.is_none());
        assert_eq!(
            count_star.args,
            vec![parsed_input(SQLExpr::Value(
                Value::Number("1".to_string(), false).into()
            ))]
        );

        let ParsedMatchExpr::Aggregate(filtered_count_star) = adapter
            .adapt_expr(clause, parse_expr("COUNT(*) FILTER (WHERE value > 0)"))?
            .expr
        else {
            panic!("COUNT(*) FILTER under {clause:?}");
        };
        assert_eq!(filtered_count_star.name, "count");
        assert!(!filtered_count_star.distinct);
        assert!(filtered_count_star.wildcard_symbol.is_none());
        assert_eq!(
            filtered_count_star.args,
            vec![parsed_input(SQLExpr::Value(
                Value::Number("1".to_string(), false).into()
            ))]
        );
        assert_eq!(
            filtered_count_star.filter,
            Some(Box::new(parsed_input(parse_expr("value > 0"))))
        );
    }

    Ok(())
}

#[test]
fn first_last_and_compound_navigation_adaptation() -> Result<()> {
    let context = AdapterTestContext(ConfigOptions::default());
    let adapter = SqlAdapter {
        context: &context,
        pattern_symbols: BTreeSet::from(["A".to_string()]),
        partition_by: &[],
        order_by: &[],
    };

    for clause in [SqlClause::Define, SqlClause::Measures] {
        let ParsedMatchExpr::Navigation(MatchNavigation::First { expr, offset }) =
            adapter
                .adapt_expr(clause, parse_expr("FIRST(A.value)"))?
                .expr
        else {
            panic!("expected FIRST without offset");
        };
        assert!(matches!(*expr, ParsedMatchExpr::PatternField(_)));
        assert!(offset.is_none());

        let ParsedMatchExpr::Navigation(MatchNavigation::Last { expr, offset }) = adapter
            .adapt_expr(clause, parse_expr("LAST(A.value, 2)"))?
            .expr
        else {
            panic!("expected LAST with offset");
        };
        assert!(matches!(*expr, ParsedMatchExpr::PatternField(_)));
        assert_eq!(
            offset,
            Some(Box::new(ParsedMatchExpr::Literal(ScalarValue::Int64(
                Some(2)
            ))))
        );

        let ParsedMatchExpr::Navigation(MatchNavigation::Prev {
            expr,
            offset,
            default,
        }) = adapter
            .adapt_expr(clause, parse_expr("PREV(FIRST(A.value, 1), 2, 0)"))?
            .expr
        else {
            panic!("expected compound PREV(FIRST(...))");
        };
        assert!(matches!(
            *expr,
            ParsedMatchExpr::Navigation(MatchNavigation::First {
                offset: Some(_),
                ..
            })
        ));
        assert!(offset.is_some());
        assert!(default.is_some());

        for (sql, expected) in [
            (
                "FIRST()",
                "FIRST in MATCH_RECOGNIZE expects one or two arguments",
            ),
            (
                "LAST()",
                "LAST in MATCH_RECOGNIZE expects one or two arguments",
            ),
            (
                "FIRST(A.value, 1, 0)",
                "FIRST in MATCH_RECOGNIZE expects one or two arguments",
            ),
            (
                "LAST(A.value, 1, 0)",
                "LAST in MATCH_RECOGNIZE expects one or two arguments",
            ),
        ] {
            let err = adapter
                .adapt_expr(clause, parse_expr(sql))
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{clause:?} {sql}: {err}");
        }
    }

    Ok(())
}

#[tokio::test]
async fn define_windows_validate_user_child_expressions() -> Result<()> {
    use datafusion::execution::SessionStateBuilder;
    use datafusion::prelude::SessionContext;
    use datafusion::sql::sqlparser::dialect::SnowflakeDialect;

    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_relation_planners(vec![Arc::new(crate::sql::MatchRecognizePlanner)])
        .build();
    let context = SessionContext::new_with_state(state);
    let query = |table: &str, pred: &str| {
        format!(
            "WITH {table}(ts, v) AS (VALUES (1, 10), (2, 20))
             SELECT m FROM {table} MATCH_RECOGNIZE (
                 ORDER BY {table}.ts MEASURES 1 AS m PATTERN (a | x b)
                 DEFINE a AS false, x AS v = 10, b AS {pred}
             )"
        )
    };

    for (pred, expected) in [
        ("LAG(a.v) = 10", "window function 'lag'"),
        ("LAG(PREV(v)) = 10", "window function 'lag'"),
        ("LAG(CLASSIFIER()) = 'x'", "window function 'lag'"),
        ("LAG(SUM(v)) = 10", "window function 'lag'"),
        ("LAG((SELECT 1)) = 1", "cannot contain subqueries"),
        ("LAG(__mr_x) = 10", "reserved internal column '__mr_x'"),
        ("SUM(a.v) OVER () = 10", "window function 'sum'"),
        ("COUNT(a.*) OVER () = 1", "window function 'count'"),
        (
            "SUM(v) FILTER (WHERE a.v > 0) OVER () = 10",
            "window function 'sum'",
        ),
        ("SUM(v) OVER (ORDER BY a.ts) = 10", "window function 'sum'"),
    ] {
        let error = context
            .sql(&query("a", pred))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{pred}: {error}");
    }

    for (table, pred) in [
        ("a", "LAG(v) = 10"),
        ("t", "LAG(t.v) = 10"),
        ("t", "SUM(t.v) OVER () = 30"),
        ("t", "COUNT(*) OVER () = 2"),
        ("t", "ROW_NUMBER() OVER () = 2"),
        ("t", "LAG(v, 1, 0) = 10"),
    ] {
        context.sql(&query(table, pred)).await?;
    }

    let subquery_arg = Parser::new(&SnowflakeDialect)
        .try_with_sql("LAG(SELECT 1)")
        .unwrap()
        .parse_expr()
        .unwrap();
    let error = adapt_test_expr(subquery_arg).unwrap_err().to_string();
    assert!(error.contains("cannot contain subqueries"), "{error}");
    Ok(())
}
