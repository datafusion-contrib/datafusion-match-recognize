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

//! Prepared predicate coercion, projection validation, and canonicalization round trips.

use super::*;

#[tokio::test]
async fn prepared_string_coercion_preserves_source_and_rejects_changed_literals()
-> Result<()> {
    use datafusion::arrow::array::StringViewArray;

    let ctx = context_with_input().await?;
    ctx.register_batch(
        "view_input",
        RecordBatch::try_from_iter([
            ("k", Arc::new(Int64Array::from(vec![1, 1, 1])) as ArrayRef),
            ("ts", Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef),
            (
                "phase",
                Arc::new(StringViewArray::from_iter_values(["A", "A", "B"])) as ArrayRef,
            ),
        ])?,
    )?;
    let direct = sql_plan(
        &ctx,
        "SELECT k, n FROM view_input MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts MEASURES COUNT(*) AS n
            ONE ROW PER MATCH PATTERN (A+) DEFINE A AS phase = 'A') ORDER BY k, n",
    )
    .await?;

    let columns = [("k", DataType::Int64, true), ("n", DataType::Int64, false)];
    for plan in [direct.clone(), ctx.state().optimize(&direct)?] {
        assert_roundtrip_output(
            &ctx,
            plan,
            &columns,
            &[vec![1_i64.into(), 2_i64.into()]],
        )
        .await?;
    }
    let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
        Ok(col("view_input.phase").eq(lit("B")))
    })?;
    let changed = ctx.state().optimize(&changed)?;
    assert_output(
        &ctx,
        changed.clone(),
        &columns,
        &[vec![1_i64.into(), 1_i64.into()]],
    )
    .await?;
    assert_export_rejected(&ctx, &changed, "prepared column");
    Ok(())
}

#[test]
fn prepared_integer_comparisons_require_lossless_domains_and_exact_literals() -> Result<()>
{
    use crate::substrait::export::same_prepared_expression;
    use datafusion::common::ScalarValue;
    let schema = DFSchema::try_from(Schema::new(vec![
        Field::new("v", DataType::Int32, true),
        Field::new("wide", DataType::Int64, true),
        Field::new("unsigned", DataType::UInt64, true),
        Field::new("small_unsigned", DataType::UInt32, true),
    ]))?;
    let compare = |left, op, right| {
        Expr::BinaryExpr(expr::BinaryExpr::new(Box::new(left), op, Box::new(right)))
    };
    let cast = |value, target| Expr::Cast(expr::Cast::new(Box::new(value), target));

    // Each comparison operator has one identity witness; scalar representation
    // boundaries are independent of the operator and use Eq once.
    for (op, value) in [
        (Operator::Eq, Some(i32::MAX)),
        (Operator::NotEq, Some(i32::MAX)),
        (Operator::Lt, Some(i32::MAX)),
        (Operator::LtEq, Some(i32::MAX)),
        (Operator::Gt, Some(i32::MAX)),
        (Operator::GtEq, Some(i32::MAX)),
        (Operator::Eq, Some(i32::MIN)),
        (Operator::Eq, Some(0)),
        (Operator::Eq, None),
    ] {
        let actual = compare(col("v"), op, lit(ScalarValue::Int32(value)));
        let retained = compare(
            cast(col("v"), DataType::Int64),
            op,
            lit(ScalarValue::Int64(value.map(i64::from))),
        );
        assert!(
            same_prepared_expression(&actual, &retained, &schema)?,
            "{retained:?}"
        );
    }
    assert!(!same_prepared_expression(
        &compare(col("v"), Operator::Eq, lit(i32::MIN)),
        &compare(
            cast(col("v"), DataType::Int64),
            Operator::Eq,
            lit(i64::from(i32::MAX) + 1)
        ),
        &schema,
    )?);
    assert!(same_prepared_expression(
        &compare(col("small_unsigned"), Operator::Eq, lit(u32::MAX)),
        &compare(
            cast(col("small_unsigned"), DataType::Int64),
            Operator::Eq,
            lit(i64::from(u32::MAX))
        ),
        &schema,
    )?);
    for (column, target) in [
        ("wide", DataType::Int32),
        ("wide", DataType::UInt64),
        ("unsigned", DataType::Int64),
        ("wide", DataType::Float64),
        ("wide", DataType::Decimal128(20, 0)),
    ] {
        let actual = compare(col(column), Operator::Eq, lit(0_i64));
        let retained = compare(
            cast(col(column), target.clone()),
            Operator::Eq,
            lit(ScalarValue::Int64(Some(0)).cast_to(&target)?),
        );
        assert!(
            !same_prepared_expression(&actual, &retained, &schema)?,
            "unsafe cast {column} to {target}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn prepared_integer_coercion_roundtrips_and_rejects_changed_predicates()
-> Result<()> {
    use datafusion::arrow::array::Int32Array;
    let ctx = context_with_input().await?;
    ctx.register_batch(
        "numeric_input",
        RecordBatch::try_from_iter([
            (
                "ord",
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7])) as ArrayRef,
            ),
            (
                "value",
                Arc::new(Int32Array::from(vec![
                    Some(i32::MIN),
                    Some(0),
                    Some(i32::MAX),
                    None,
                    Some(1),
                    Some(0),
                    Some(-1),
                ])) as ArrayRef,
            ),
        ])?,
    )?;
    let direct = sql_plan(
        &ctx,
        "SELECT n FROM numeric_input MATCH_RECOGNIZE (
        ORDER BY ord MEASURES COUNT(*) AS n ONE ROW PER MATCH
        PATTERN (A+) DEFINE A AS value <> 0)",
    )
    .await?;

    let columns = [("n", DataType::Int64, false)];
    let expected = [
        vec![1_i64.into()],
        vec![1_i64.into()],
        vec![1_i64.into()],
        vec![1_i64.into()],
    ];
    for plan in [direct.clone(), ctx.state().optimize(&direct)?] {
        assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;
    }
    for (optimize, op, literal, rows) in [
        (
            false,
            Operator::Eq,
            0_i32,
            vec![vec![1_i64.into()], vec![1_i64.into()]],
        ),
        (
            true,
            Operator::NotEq,
            1_i32,
            vec![vec![3_i64.into()], vec![2_i64.into()]],
        ),
    ] {
        let changed =
            rewrite_prepared_projection(direct.clone(), "__mr_symbol_a", |expr| {
                Ok(expr
                    .transform_up(|expr| {
                        let Expr::BinaryExpr(mut binary) = expr else {
                            return Ok(Transformed::no(expr));
                        };
                        binary.op = op;
                        binary.right = Box::new(lit(literal));
                        Ok(Transformed::yes(Expr::BinaryExpr(binary)))
                    })?
                    .data)
            })?;
        let changed = if optimize {
            ctx.state().optimize(&changed)?
        } else {
            changed
        };
        assert_output(&ctx, changed.clone(), &columns, &rows).await?;
        assert_export_rejected(&ctx, &changed, "prepared column");
    }
    Ok(())
}

#[tokio::test]
async fn prepared_between_roundtrips_and_rejects_changed_bounds() -> Result<()> {
    let ctx = context_with_input().await?;
    ctx.register_batch(
        "between_input",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from((1..=9).collect::<Vec<_>>())) as ArrayRef,
            ),
            (
                "price",
                Arc::new(Int64Array::from(vec![
                    Some(5),
                    Some(15),
                    Some(18),
                    None,
                    Some(9),
                    Some(10),
                    Some(20),
                    Some(21),
                    None,
                ])) as ArrayRef,
            ),
        ])?,
    )?;
    let columns = [("n", DataType::Int64, false)];
    for (predicate, expected) in [
        (
            "price BETWEEN 10 AND 20",
            vec![vec![2_i64.into()], vec![2_i64.into()]],
        ),
        (
            "price NOT BETWEEN 10 AND 20",
            vec![vec![1_i64.into()], vec![1_i64.into()], vec![1_i64.into()]],
        ),
    ] {
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM between_input MATCH_RECOGNIZE (
                ORDER BY ts MEASURES COUNT(*) AS n ONE ROW PER MATCH
                PATTERN (A+) DEFINE A AS {predicate})"
            ),
        )
        .await?;
        for optimize in [false, true] {
            let plan = if optimize {
                ctx.state().optimize(&direct)?
            } else {
                direct.clone()
            };
            assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;

            for change_low in [false, true] {
                let changed = rewrite_prepared_projection(
                    direct.clone(),
                    "__mr_symbol_a",
                    |expression| {
                        let mut changed = false;
                        let expression = expression
                            .transform_up(|expression| {
                                let Expr::Between(mut between) = expression else {
                                    return Ok(Transformed::no(expression));
                                };
                                if change_low {
                                    between.low = Box::new(lit(11_i64));
                                } else {
                                    between.high = Box::new(lit(19_i64));
                                }
                                changed = true;
                                Ok(Transformed::yes(Expr::Between(between)))
                            })?
                            .data;
                        assert!(changed, "prepared predicate must retain BETWEEN");
                        Ok(expression)
                    },
                )?;
                let changed = if optimize {
                    ctx.state().optimize(&changed)?
                } else {
                    changed
                };
                assert_export_rejected(&ctx, &changed, "prepared column");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn static_division_error_keeps_its_demand_scope_on_roundtrip() -> Result<()> {
    let ctx = export_context().await?;
    for (start, reached) in [(2, false), (1, true)] {
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM export_input MATCH_RECOGNIZE (
                   PARTITION BY k ORDER BY ts MEASURES COUNT(*) AS n
                   ONE ROW PER MATCH PATTERN (A B)
                   DEFINE A AS ts = {start}, B AS 10 / (ts - 2) > 0) ORDER BY k"
            ),
        )
        .await?;
        let optimized = ctx.state().optimize(&direct)?;
        let wire = to_substrait_plan_with_match_recognize(&optimized, &ctx.state())?;
        let imported =
            from_substrait_plan_with_match_recognize(&ctx.state(), &wire).await?;
        for plan in [optimized, imported] {
            if reached {
                let error = plan_rows(&ctx, plan).await.unwrap_err();
                assert!(
                    error.to_string().to_lowercase().contains("divide by zero"),
                    "{error}"
                );
            } else {
                assert_output(
                    &ctx,
                    plan,
                    &[("n", DataType::Int64, false)],
                    &[vec![2_i64.into()], vec![2_i64.into()]],
                )
                .await?;
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn prepared_literal_arithmetic_roundtrips() -> Result<()> {
    let ctx = export_context().await?;
    for bound in ["10 + 2", "20 - 8", "3 * 4", "24 / 2", "25 % 13"] {
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM export_input MATCH_RECOGNIZE (
            ORDER BY k, ts MEASURES COUNT(*) AS n ONE ROW PER MATCH
            PATTERN (A+) DEFINE A AS price > ({bound}))"
            ),
        )
        .await?;
        let optimized = ctx.state().optimize(&direct)?;
        for plan in [direct, optimized] {
            assert_roundtrip_output(
                &ctx,
                plan,
                &[("n", DataType::Int64, false)],
                &[vec![2_i64.into()]],
            )
            .await?;
        }
    }
    let input = ctx.table("export_input").await?;
    let price = col("export_input.price");
    assert!(!export::same_prepared_expression(
        &price.clone().gt(lit(12_i64)),
        &price.gt(lit(1_i64) / lit(0_i64)),
        input.schema(),
    )?);
    Ok(())
}

#[test]
fn prepared_widened_between_requires_lossless_default_cast() -> Result<()> {
    use crate::substrait::export::same_prepared_expression;

    let schema = DFSchema::try_from(Schema::new(vec![
        Field::new("v", DataType::Int32, true),
        Field::new("wide", DataType::Int64, true),
        Field::new("small_unsigned", DataType::UInt32, true),
    ]))?;
    let between = |expr, negated, low, high| {
        Expr::Between(expr::Between {
            expr: Box::new(expr),
            negated,
            low: Box::new(low),
            high: Box::new(high),
        })
    };
    let cast = |value, target| Expr::Cast(expr::Cast::new(Box::new(value), target));

    assert!(same_prepared_expression(
        &col("v").gt_eq(lit(1_i32)).and(col("v").lt_eq(lit(10_i32))),
        &between(
            cast(col("v"), DataType::Int64),
            false,
            lit(1_i64),
            lit(10_i64)
        ),
        &schema,
    )?);
    assert!(same_prepared_expression(
        &col("v").lt(lit(1_i32)).or(col("v").gt(lit(10_i32))),
        &between(
            cast(col("v"), DataType::Int64),
            true,
            lit(1_i64),
            lit(10_i64)
        ),
        &schema,
    )?);
    assert!(same_prepared_expression(
        &col("small_unsigned")
            .gt_eq(lit(1_u32))
            .and(col("small_unsigned").lt_eq(lit(10_u32))),
        &between(
            cast(col("small_unsigned"), DataType::Int64),
            false,
            lit(1_i64),
            lit(10_i64)
        ),
        &schema,
    )?);
    assert!(!same_prepared_expression(
        &col("wide")
            .gt_eq(lit(1_i64))
            .and(col("wide").lt_eq(lit(10_i64))),
        &between(
            cast(col("wide"), DataType::Int32),
            false,
            lit(1_i32),
            lit(10_i32)
        ),
        &schema,
    )?);
    let named_cast = Expr::Cast(expr::Cast {
        expr: Box::new(col("v")),
        field: Arc::new(Field::new("named", DataType::Int64, true)),
    });
    assert!(!same_prepared_expression(
        &col("v").gt_eq(lit(1_i32)).and(col("v").lt_eq(lit(10_i32))),
        &between(named_cast, false, lit(1_i64), lit(10_i64)),
        &schema,
    )?);
    Ok(())
}

#[tokio::test]
async fn prepared_narrow_between_roundtrips_and_rejects_changed_bounds() -> Result<()> {
    use datafusion::arrow::array::Int32Array;

    let ctx = context_with_input().await?;
    ctx.register_batch(
        "narrow_between_input",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from((1..=7).collect::<Vec<_>>())) as ArrayRef,
            ),
            (
                "v",
                Arc::new(Int32Array::from(vec![
                    Some(0),
                    Some(1),
                    Some(5),
                    Some(10),
                    Some(11),
                    None,
                    Some(2),
                ])) as ArrayRef,
            ),
        ])?,
    )?;
    let columns = [("n", DataType::Int64, false)];
    for (predicate, expected) in [
        (
            "v BETWEEN 1 AND 10",
            vec![vec![3_i64.into()], vec![1_i64.into()]],
        ),
        (
            "v NOT BETWEEN 1 AND 10",
            vec![vec![1_i64.into()], vec![1_i64.into()]],
        ),
    ] {
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM narrow_between_input MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A+) DEFINE A AS {predicate})"
            ),
        )
        .await?;
        for optimize in [false, true] {
            let plan = if optimize {
                ctx.state().optimize(&direct)?
            } else {
                direct.clone()
            };
            assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;
        }
        let changed =
            rewrite_prepared_projection(direct, "__mr_symbol_a", |expression| {
                let mut edited = false;
                let expression = expression
                    .transform_up(|expression| {
                        let Expr::Between(mut between) = expression else {
                            return Ok(Transformed::no(expression));
                        };
                        between.high = Box::new(lit(9_i64));
                        edited = true;
                        Ok(Transformed::yes(Expr::Between(between)))
                    })?
                    .data;
                assert!(edited, "prepared predicate must retain BETWEEN");
                Ok(expression)
            })?;
        let changed = ctx.state().optimize(&changed)?;
        assert_export_rejected(&ctx, &changed, "prepared column");
    }
    Ok(())
}

#[test]
fn prepared_in_list_and_boolean_tests_canonicalize_losslessly() -> Result<()> {
    use crate::substrait::export::same_prepared_expression;
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};

    let schema = DFSchema::try_from(Schema::new(vec![
        Field::new("v", DataType::Int32, true),
        Field::new("wide", DataType::Int64, true),
        Field::new("unsigned", DataType::UInt64, true),
        Field::new("small_unsigned", DataType::UInt32, true),
        Field::new("dec", DataType::Decimal128(10, 2), true),
    ]))?;
    let in_list = |expr, list, negated| {
        Expr::InList(expr::InList::new(Box::new(expr), list, negated))
    };
    let cast = |value, target| Expr::Cast(expr::Cast::new(Box::new(value), target));

    for negated in [false, true] {
        let narrow = in_list(
            col("v"),
            vec![
                lit(ScalarValue::Int32(Some(i32::MIN))),
                lit(ScalarValue::Int32(Some(0))),
                lit(ScalarValue::Int32(Some(i32::MAX))),
                lit(ScalarValue::Int32(None)),
            ],
            negated,
        );
        let widened = in_list(
            cast(col("v"), DataType::Int64),
            vec![
                lit(ScalarValue::Int64(Some(i64::from(i32::MIN)))),
                lit(ScalarValue::Int64(Some(0))),
                lit(ScalarValue::Int64(Some(i64::from(i32::MAX)))),
                lit(ScalarValue::Int64(None)),
            ],
            negated,
        );
        assert!(same_prepared_expression(&narrow, &widened, &schema)?);
        let flipped = in_list(
            col("v"),
            vec![
                lit(ScalarValue::Int32(Some(i32::MIN))),
                lit(ScalarValue::Int32(Some(0))),
                lit(ScalarValue::Int32(Some(i32::MAX))),
                lit(ScalarValue::Int32(None)),
            ],
            !negated,
        );
        assert!(!same_prepared_expression(&flipped, &widened, &schema)?);
    }

    assert!(same_prepared_expression(
        &in_list(
            col("small_unsigned"),
            vec![lit(0_u32), lit(u32::MAX)],
            false,
        ),
        &in_list(
            cast(col("small_unsigned"), DataType::Int64),
            vec![lit(0_i64), lit(i64::from(u32::MAX))],
            false,
        ),
        &schema,
    )?);
    let widened_v = cast(col("v"), DataType::Int64);
    assert!(same_prepared_expression(
        &col("wide")
            .eq(widened_v.clone())
            .or(col("wide").eq(lit(1_i64))),
        &col("wide").in_list(vec![col("v"), lit(1_i32)], false),
        &schema,
    )?);
    assert!(same_prepared_expression(
        &col("wide").eq(widened_v),
        &col("wide").in_list(vec![col("v")], false),
        &schema,
    )?);
    assert!(!same_prepared_expression(
        &in_list(col("v"), vec![lit(1_i32), lit(i32::MIN)], false),
        &in_list(
            cast(col("v"), DataType::Int64),
            vec![lit(1_i64), lit(i64::from(i32::MAX) + 1)],
            false,
        ),
        &schema,
    )?);
    for (column, target) in [
        ("wide", DataType::Int32),
        ("wide", DataType::UInt64),
        ("unsigned", DataType::Int64),
    ] {
        let source_type = schema.field_with_unqualified_name(column)?.data_type();
        let actual = in_list(
            col(column),
            vec![lit(ScalarValue::Int64(Some(0)).cast_to(source_type)?)],
            false,
        );
        let retained = in_list(
            cast(col(column), target.clone()),
            vec![lit(ScalarValue::Int64(Some(0)).cast_to(&target)?)],
            false,
        );
        assert!(
            !same_prepared_expression(&actual, &retained, &schema)?,
            "unsafe IN cast {column} to {target}"
        );
    }
    let named_cast = Expr::Cast(expr::Cast {
        expr: Box::new(col("v")),
        field: Arc::new(Field::new("named", DataType::Int64, true)),
    });
    assert!(!same_prepared_expression(
        &in_list(col("v"), vec![lit(1_i32), lit(2_i32)], false),
        &in_list(named_cast, vec![lit(1_i64), lit(2_i64)], false),
        &schema,
    )?);
    assert!(!same_prepared_expression(
        &lit(ScalarValue::Boolean(None)),
        &in_list(
            cast(col("wide"), DataType::Int32),
            vec![lit(ScalarValue::Int32(None))],
            false,
        ),
        &schema,
    )?);
    let fallible = cast(col("wide"), DataType::Int32);
    for (probe, item) in [
        (col("v"), fallible.clone()),
        (col("wide"), cast(fallible.clone(), DataType::Int64)),
        (col("wide"), lit(1_i64) / col("wide")),
        (col("wide"), col("wide") % lit(0_i64)),
        (col("wide"), col("wide") % col("wide")),
        (col("wide"), col("wide") / lit(0_i64)),
        (col("wide"), col("wide") / lit(-1_i64)),
        (col("wide"), col("wide") / col("wide")),
        (col("small_unsigned"), col("small_unsigned") / lit(0_u32)),
        (col("dec"), Expr::Negative(Box::new(col("dec")))),
        (col("v"), Expr::Negative(Box::new(fallible.clone()))),
    ] {
        let comparison = probe.clone().eq(item.clone());
        assert!(!same_prepared_expression(
            &comparison,
            &probe.in_list(vec![item], false),
            &schema,
        )?);
        assert!(!same_prepared_expression(
            &comparison,
            &comparison.clone().or(comparison.clone()),
            &schema,
        )?);
    }
    assert!(!same_prepared_expression(
        &fallible
            .clone()
            .eq(lit(1_i32))
            .or(fallible.clone().eq(lit(2_i32))),
        &in_list(fallible, vec![lit(1_i32), lit(2_i32)], false),
        &schema,
    )?);

    for (value, expected) in [
        (Some(true), [true, false, false, true, false, true]),
        (Some(false), [false, true, true, false, false, true]),
        (None, [false, false, true, true, true, false]),
    ] {
        let operand = lit(ScalarValue::Boolean(value));
        let exprs = [
            Expr::IsTrue(Box::new(operand.clone())),
            Expr::IsFalse(Box::new(operand.clone())),
            Expr::IsNotTrue(Box::new(operand.clone())),
            Expr::IsNotFalse(Box::new(operand.clone())),
            Expr::IsUnknown(Box::new(operand.clone())),
            Expr::IsNotUnknown(Box::new(operand)),
        ];
        for (expr, expected) in exprs.into_iter().zip(expected) {
            assert!(
                same_prepared_expression(&lit(expected), &expr, &schema)?,
                "{expr:?}"
            );
            assert!(
                !same_prepared_expression(&lit(!expected), &expr, &schema)?,
                "{expr:?}"
            );
        }
    }
    let null_define =
        Expr::IsTrue(Box::new(cast(lit(ScalarValue::Null), DataType::Boolean)));
    assert!(same_prepared_expression(
        &lit(false),
        &null_define,
        &schema
    )?);
    assert!(!same_prepared_expression(
        &lit(true),
        &null_define,
        &schema
    )?);
    for (name, volatility) in [
        ("stable_const", Volatility::Stable),
        ("volatile_const", Volatility::Volatile),
    ] {
        let udf = create_udf(
            name,
            vec![DataType::Int32],
            DataType::Int32,
            volatility,
            Arc::new(|args: &[ColumnarValue]| Ok(args[0].clone())),
        );
        assert!(!same_prepared_expression(
            &col("v").eq(lit(1_i32)),
            &col("v").eq(udf.call(vec![lit(1_i32)])),
            &schema,
        )?);
    }
    Ok(())
}

#[tokio::test]
async fn prepared_narrow_in_list_and_null_define_roundtrip() -> Result<()> {
    use datafusion::arrow::array::{BooleanArray, Int32Array};

    let ctx = context_with_input().await?;
    ctx.register_batch(
        "narrow_in_input",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from((1..=7).collect::<Vec<_>>())) as ArrayRef,
            ),
            (
                "v",
                Arc::new(Int32Array::from(vec![
                    Some(1),
                    Some(2),
                    Some(5),
                    Some(3),
                    Some(4),
                    None,
                    Some(6),
                ])) as ArrayRef,
            ),
            (
                "v_required",
                Arc::new(Int32Array::from(vec![1, 2, 5, 3, 4, 0, 6])) as ArrayRef,
            ),
            (
                "s",
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("a"),
                    Some("b"),
                    Some("a"),
                    None,
                    Some("b"),
                    Some("b"),
                ])) as ArrayRef,
            ),
            (
                "b",
                Arc::new(BooleanArray::from(vec![
                    true, true, false, true, false, false, false,
                ])) as ArrayRef,
            ),
        ])?,
    )?;
    let columns = [("n", DataType::Int64, false)];
    for (predicate, expected) in [
        (
            "v IN (1, 2, 3, 4)",
            vec![vec![2_i64.into()], vec![2_i64.into()]],
        ),
        (
            "v NOT IN (1, 2, 3, 4)",
            vec![vec![1_i64.into()], vec![1_i64.into()]],
        ),
        (
            "v IN (1, 2, 3, NULL)",
            vec![vec![2_i64.into()], vec![1_i64.into()]],
        ),
        ("v NOT IN (1, 2, 3, NULL)", vec![]),
        ("v IN (1, 2)", vec![vec![2_i64.into()]]),
        ("v IN (ts, 1)", vec![vec![2_i64.into()]]),
        ("ts IN (v, 1)", vec![vec![2_i64.into()]]),
        (
            "v NOT IN (1, 2, 3)",
            vec![vec![1_i64.into()], vec![1_i64.into()], vec![1_i64.into()]],
        ),
        ("v IN (1, 2, NULL)", vec![vec![2_i64.into()]]),
        ("v NOT IN (1, 2, NULL)", vec![]),
        ("v IN (1)", vec![vec![1_i64.into()]]),
        ("v NOT IN (1)", vec![vec![4_i64.into()], vec![1_i64.into()]]),
        ("v_required IN (1)", vec![vec![1_i64.into()]]),
        ("v_required NOT IN (1)", vec![vec![6_i64.into()]]),
        ("s IN ('a')", vec![vec![2_i64.into()], vec![1_i64.into()]]),
        (
            "s NOT IN ('a')",
            vec![vec![1_i64.into()], vec![2_i64.into()]],
        ),
        (
            "s IN ('a', 'b')",
            vec![vec![4_i64.into()], vec![2_i64.into()]],
        ),
        (
            "s IN ('a', 'b', 'c')",
            vec![vec![4_i64.into()], vec![2_i64.into()]],
        ),
        (
            "s NOT IN ('a', 'c')",
            vec![vec![1_i64.into()], vec![2_i64.into()]],
        ),
        ("s NOT IN ('a', 'b', 'c')", vec![]),
        (
            "s IN ('a', 'b', 'c', 'd')",
            vec![vec![4_i64.into()], vec![2_i64.into()]],
        ),
        (
            "s IN ('a', NULL)",
            vec![vec![2_i64.into()], vec![1_i64.into()]],
        ),
        ("s NOT IN ('a', NULL)", vec![]),
        (
            "s IN ('a', 'a')",
            vec![vec![2_i64.into()], vec![1_i64.into()]],
        ),
        ("b IN (TRUE)", vec![vec![2_i64.into()], vec![1_i64.into()]]),
        (
            "b NOT IN (TRUE)",
            vec![vec![1_i64.into()], vec![3_i64.into()]],
        ),
        ("b IN (TRUE, FALSE)", vec![vec![7_i64.into()]]),
        ("TRUE = b", vec![vec![2_i64.into()], vec![1_i64.into()]]),
        ("FALSE = b", vec![vec![1_i64.into()], vec![3_i64.into()]]),
        ("TRUE != b", vec![vec![1_i64.into()], vec![3_i64.into()]]),
        ("FALSE != b", vec![vec![2_i64.into()], vec![1_i64.into()]]),
        ("'a' = s", vec![vec![2_i64.into()], vec![1_i64.into()]]),
        ("'a' < s", vec![vec![1_i64.into()], vec![2_i64.into()]]),
        (
            "s = lower('A')",
            vec![vec![2_i64.into()], vec![1_i64.into()]],
        ),
        (
            "lower(s) = lower('A')",
            vec![vec![2_i64.into()], vec![1_i64.into()]],
        ),
        (
            "s = 'a' || ''",
            vec![vec![2_i64.into()], vec![1_i64.into()]],
        ),
        (
            "v > 1 AND TRUE",
            vec![vec![4_i64.into()], vec![1_i64.into()]],
        ),
        (
            "TRUE AND v_required > 1",
            vec![vec![4_i64.into()], vec![1_i64.into()]],
        ),
        (
            "v > 1 OR FALSE",
            vec![vec![4_i64.into()], vec![1_i64.into()]],
        ),
        (
            "FALSE OR v_required > 1",
            vec![vec![4_i64.into()], vec![1_i64.into()]],
        ),
        ("v IN (NULL)", vec![]),
        ("v NOT IN (NULL)", vec![]),
        ("NULL = v", vec![]),
        ("NULL != v", vec![]),
        ("NULL < v", vec![]),
        ("NULL", vec![]),
        (
            "CAST(NULL AS BOOLEAN) IS NOT TRUE",
            vec![vec![7_i64.into()]],
        ),
    ] {
        // Keep source columns recoverable when the predicate folds to a literal.
        let order = match predicate {
            "v IN (NULL)" | "v NOT IN (NULL)" | "NULL = v" | "NULL != v" | "NULL < v" => {
                "ts, v"
            }
            "b IN (TRUE, FALSE)" => "ts, b",
            _ => "ts",
        };
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM narrow_in_input MATCH_RECOGNIZE (
                 ORDER BY {order} MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A+) DEFINE A AS {predicate})"
            ),
        )
        .await?;
        for plan in [direct.clone(), ctx.state().optimize(&direct)?] {
            assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;
        }
        if matches!(predicate, "v IN (1, 2, 3, 4)" | "s IN ('a', 'b')") {
            let changed =
                rewrite_prepared_projection(direct, "__mr_symbol_a", |expression| {
                    let mut edited = false;
                    let expression = expression
                        .transform_up(|expression| {
                            let Expr::InList(mut in_list) = expression else {
                                return Ok(Transformed::no(expression));
                            };
                            if predicate == "s IN ('a', 'b')" {
                                in_list.list[1] = lit("z");
                            } else {
                                in_list.negated = !in_list.negated;
                            }
                            edited = true;
                            Ok(Transformed::yes(Expr::InList(in_list)))
                        })?
                        .data;
                    assert!(edited, "prepared predicate must retain IN list");
                    Ok(expression)
                })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "v_required IN (1)" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(col("narrow_in_input.v_required").eq(lit(2_i32)))
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "v > 1 AND TRUE" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(Expr::IsTrue(Box::new(
                    col("narrow_in_input.v").gt(lit(2_i32)),
                )))
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "'a' < s" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(lit("a").gt(col("narrow_in_input.s")).is_true())
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "s = lower('A')" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(col("narrow_in_input.s").eq(lit("b")).is_true())
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "NULL" {
            let changed =
                rewrite_prepared_projection(direct, "__mr_symbol_a", |_| Ok(lit(true)))?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        }
    }
    Ok(())
}

#[tokio::test]
async fn prepared_column_in_list_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    ctx.register_batch(
        "quotes",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from((1..=7).collect::<Vec<_>>())) as ArrayRef,
            ),
            (
                "price",
                Arc::new(Int64Array::from(vec![
                    Some(10),
                    Some(20),
                    Some(30),
                    Some(10),
                    Some(40),
                    None,
                    Some(50),
                ])) as ArrayRef,
            ),
            (
                "bid",
                Arc::new(Int64Array::from(vec![
                    Some(10),
                    Some(19),
                    None,
                    Some(9),
                    Some(39),
                    Some(1),
                    None,
                ])) as ArrayRef,
            ),
            (
                "ask",
                Arc::new(Int64Array::from(vec![
                    Some(11),
                    Some(20),
                    Some(31),
                    None,
                    Some(41),
                    Some(2),
                    Some(50),
                ])) as ArrayRef,
            ),
        ])?,
    )?;
    let columns = [("n", DataType::Int64, false)];
    for (predicate, counts) in [
        ("price IN (bid)", &[1_i64][..]),
        ("price NOT IN (bid)", &[1, 2]),
        ("price IN (bid, ask)", &[2, 1]),
        ("price NOT IN (bid, ask)", &[1]),
        ("price IN (bid, 10)", &[1, 1]),
        ("price NOT IN (bid, 10)", &[1, 1]),
        ("price IN (bid, bid)", &[1]),
        ("price NOT IN (ask, bid, ask)", &[1]),
        ("price IN (price)", &[5, 1]),
        ("price NOT IN (price)", &[]),
        ("ts IN (ts)", &[7]),
        ("price BETWEEN bid AND ask", &[2, 1]),
        ("price NOT BETWEEN bid AND ask", &[]),
        ("price NOT BETWEEN ask AND bid", &[5]),
        ("price BETWEEN bid AND 25", &[2, 1]),
        ("price NOT BETWEEN 15 AND ask", &[1, 1]),
        ("price = 10 OR price = 20 OR price = 30 OR price = 40", &[5]),
        (
            "price != 10 AND price != 20 AND price != 30 AND price != 40",
            &[1],
        ),
    ] {
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM quotes MATCH_RECOGNIZE (
                 ORDER BY ts, ask MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A+) DEFINE A AS {predicate})"
            ),
        )
        .await?;
        let expected = counts.iter().map(|&n| vec![n.into()]).collect::<Vec<_>>();
        for plan in [direct.clone(), ctx.state().optimize(&direct)?] {
            assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;
        }
        if predicate == "price IN (bid, ask)" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(col("quotes.price")
                    .eq(col("quotes.bid"))
                    .or(col("quotes.price").eq(col("quotes.ts")))
                    .is_true())
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "price BETWEEN bid AND ask" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(col("quotes.price")
                    .gt_eq(col("quotes.bid"))
                    .and(col("quotes.price").lt_eq(col("quotes.ts")))
                    .is_true())
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        } else if predicate == "price = 10 OR price = 20 OR price = 30 OR price = 40" {
            let changed = rewrite_prepared_projection(direct, "__mr_symbol_a", |_| {
                Ok(col("quotes.price")
                    .in_list(
                        vec![lit(10_i64), lit(20_i64), lit(30_i64), lit(50_i64)],
                        false,
                    )
                    .is_true())
            })?;
            let changed = ctx.state().optimize(&changed)?;
            assert_export_rejected(&ctx, &changed, "prepared column");
        }
    }
    Ok(())
}

#[tokio::test]
async fn validate_prepared_projection_rejects_untracked_and_rewritten_placeholders()
-> Result<()> {
    let ctx = export_context().await?;
    let match_aware = sql_plan(
        &ctx,
        "SELECT k, n FROM export_input MATCH_RECOGNIZE (
             PARTITION BY k ORDER BY ts
             MEASURES COUNT(*) AS n
             ONE ROW PER MATCH
             PATTERN (A+)
             DEFINE A AS MATCH_SEQUENCE_NUMBER() >= 1 AND SUM(A.price) > 0
         ) ORDER BY k",
    )
    .await?;
    assert!(
        match_recognize_node(&match_aware)
            .expect("match-aware node")
            .program()
            .managed_aggregates()
            .iter()
            .any(|aggregate| aggregate.column_name() == "__mr_managed_agg_0")
    );
    let columns = [("k", DataType::Int64, true), ("n", DataType::Int64, false)];
    let expected = [
        vec![1_i64.into(), 3_i64.into()],
        vec![2_i64.into(), 3_i64.into()],
    ];
    for plan in [match_aware.clone(), ctx.state().optimize(&match_aware)?] {
        assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;
    }

    let rewritten_placeholder =
        rewrite_prepared_projection(match_aware, "__mr_managed_agg_0", |_| {
            Ok(col("export_input.price") + lit(1_i64))
        })?;
    assert_export_rejected(
        &ctx,
        &rewritten_placeholder,
        "rewritten prepared column '__mr_managed_agg_0'",
    );

    let static_plan = sql_plan(
        &ctx,
        "SELECT k, n FROM export_input MATCH_RECOGNIZE (
             PARTITION BY k ORDER BY ts
             MEASURES COUNT(*) AS n
             PATTERN (A+)
             DEFINE A AS price > 12
         ) ORDER BY k",
    )
    .await?;
    let with_extra = rewrite_match_input(static_plan, |input| {
        let LogicalPlan::Projection(projection) = input else {
            panic!("expected prepared projection")
        };
        let mut exprs = projection.expr.clone();
        exprs.push(lit(1_i64).alias("extra_prepared"));
        Ok(LogicalPlan::Projection(
            datafusion::logical_expr::Projection::try_new(
                exprs,
                Arc::clone(&projection.input),
            )?,
        ))
    })?;
    assert_export_rejected(
        &ctx,
        &with_extra,
        "rewritten prepared column 'extra_prepared'",
    );
    Ok(())
}

#[tokio::test]
async fn can_peel_projection_stops_instead_of_propagating_field_not_found() -> Result<()>
{
    use datafusion::common::DataFusionError;

    let ctx = export_context().await?;
    let direct = sql_plan(
        &ctx,
        "SELECT k, n FROM export_input MATCH_RECOGNIZE (
             PARTITION BY k ORDER BY ts
             MEASURES COUNT(*) AS n
             PATTERN (A+)
             DEFINE A AS price > 12
         ) ORDER BY k",
    )
    .await?;
    let rewritten = rewrite_match_input(direct, |input| {
        let LogicalPlan::Projection(projection) = input else {
            panic!("expected prepared projection")
        };
        let renamed_child = LogicalPlanBuilder::from(projection.input.as_ref().clone())
            .project(vec![
                col("export_input.k").alias("raw_k"),
                col("export_input.ts"),
                col("export_input.price"),
            ])?
            .build()?;
        let mut outer_exprs = projection.expr.clone();
        outer_exprs[0] = col("raw_k").alias_qualified(Some("export_input"), "k");
        Ok(LogicalPlan::Projection(
            datafusion::logical_expr::Projection::try_new_with_schema(
                outer_exprs,
                Arc::new(renamed_child),
                Arc::clone(&projection.schema),
            )?,
        ))
    })?;
    let node = match_recognize_node(&rewritten).expect("matcher node");
    let error = export_input(node).unwrap_err();
    assert!(
        matches!(
            error,
            DataFusionError::Plan(ref reason)
                if reason.contains(
                    "rewritten input boundary containing prepared column '__mr_symbol_a'"
                )
        ),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn prepared_widened_cast_and_safe_arithmetic_roundtrip() -> Result<()> {
    use datafusion::arrow::array::{Float64Array, Int16Array, Int32Array};

    let ctx = context_with_input().await?;
    let schema = Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("s", DataType::Int16, true),
        Field::new("f", DataType::Float64, true),
    ]);
    ctx.register_batch(
        "arith_input",
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![Some(4), None, Some(7)])),
                Arc::new(Int32Array::from(vec![Some(6), Some(3), Some(3)])),
                Arc::new(Int16Array::from(vec![Some(10), None, Some(5)])),
                Arc::new(Float64Array::from(vec![Some(1.5), None, Some(-1.0)])),
            ],
        )?,
    )?;
    let columns = [("n", DataType::Int64, false)];
    for (predicate, counts) in [
        ("(a + b) = 10", &[1_i64, 1][..]),
        ("CAST(s AS INT) = 10", &[1]),
        ("(ts % 1) = 0", &[3]),
        ("(f * 1.0) > 0.0", &[1]),
        ("(f / 1.0) > 0.0", &[1]),
        ("CASE WHEN a > 0 THEN 1 ELSE 0 END = 1", &[1, 1]),
        ("(ts / 1) > 0", &[3]),
        ("-(-f) > 0.0", &[1]),
        ("-(-ts) > 0", &[3]),
        ("a BETWEEN 1.0 AND 10.0", &[1, 1]),
        ("(a * 1.0) > 0.0", &[1, 1]),
    ] {
        let direct = sql_plan(
            &ctx,
            &format!(
                "SELECT n FROM arith_input MATCH_RECOGNIZE (
                 ORDER BY ts MEASURES COUNT(*) AS n ONE ROW PER MATCH
                 PATTERN (A+) DEFINE A AS {predicate})"
            ),
        )
        .await?;
        let expected = counts.iter().map(|&n| vec![n.into()]).collect::<Vec<_>>();
        for plan in [direct.clone(), ctx.state().optimize(&direct)?] {
            assert_roundtrip_output(&ctx, plan, &columns, &expected).await?;
        }
    }
    let df_schema = DFSchema::try_from(schema)?;
    let cast = |v, t| Expr::Cast(expr::Cast::new(Box::new(v), t));
    let neg = |v| Expr::Negative(Box::new(v));
    let case = |e: Option<Expr>, w, el: Option<Expr>| {
        Expr::Case(expr::Case::new(
            e.map(Box::new),
            vec![(Box::new(w), Box::new(lit(1_i64)))],
            el.map(Box::new),
        ))
    };
    for (probe, item, allowed) in [
        (
            col("ts"),
            case(None, col("a").gt(lit(0_i32)), Some(lit(0_i64))),
            true,
        ),
        (col("ts"), case(Some(col("a")), lit(4_i32), None), true),
        (
            col("ts"),
            case(Some(col("ts") / lit(0_i64)), lit(1_i64), None),
            false,
        ),
        (col("ts"), col("ts") / lit(1_i64), true),
        (col("ts"), col("ts") / lit(-2_i64), true),
        (col("ts"), neg(neg(col("ts"))), true),
        (col("f"), neg(neg(col("f"))), true),
        (
            col("f"),
            cast(col("a"), DataType::Float64) * lit(1.0_f64),
            true,
        ),
        (cast(col("s"), DataType::Float32), lit(1.0_f32), true),
        (cast(col("a"), DataType::Float32), lit(1.0_f32), false),
        (cast(col("ts"), DataType::Float64), lit(1.0_f64), false),
    ] {
        assert_eq!(
            export::same_prepared_expression(
                &probe.clone().eq(item.clone()),
                &probe.in_list(vec![item], false),
                &df_schema,
            )?,
            allowed,
        );
    }
    Ok(())
}

#[tokio::test]
async fn prepared_decimal128_widening_and_arithmetic_roundtrip() -> Result<()> {
    use datafusion::arrow::array::Decimal128Array;

    let ctx = context_with_input().await?;
    let amount = Decimal128Array::from(vec![
        Some(500),
        Some(1000),
        Some(2000),
        None,
        Some(9950),
        Some(15000),
    ])
    .with_precision_and_scale(7, 2)?;
    ctx.register_batch(
        "dec_input",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef,
            ),
            ("amount", Arc::new(amount) as ArrayRef),
        ])?,
    )?;
    for (pred, n) in [
        ("amount > 100", 1_i64),
        ("amount BETWEEN 10 AND 20", 2),
        ("amount IN (10, 20)", 2),
        ("(amount + CAST(1.00 AS DECIMAL(7, 2))) > 100", 2),
    ] {
        let sql = format!(
            "SELECT n FROM dec_input MATCH_RECOGNIZE (ORDER BY ts MEASURES COUNT(*) AS n ONE ROW PER MATCH PATTERN (A+) DEFINE A AS {pred})"
        );
        let direct = sql_plan(&ctx, &sql).await?;
        for plan in [direct.clone(), ctx.state().optimize(&direct)?] {
            assert_roundtrip_output(
                &ctx,
                plan,
                &[("n", DataType::Int64, false)],
                &[vec![n.into()]],
            )
            .await?;
        }
    }
    Ok(())
}
