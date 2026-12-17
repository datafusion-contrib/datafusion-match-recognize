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

use super::*;
use crate::planning::predicate::{
    PredicateProgramLimits, VmCompileContext, VmCompileError, compile_direct_predicate,
};
use datafusion::logical_expr::{ColumnarValue, Expr, Operator, binary_expr, col, lit};
use datafusion::physical_expr_common::datum::apply_cmp;
use std::sync::Arc;

#[test]
fn match_number_source_checks_sql_bigint_boundary() {
    let mut inputs = Inputs {
        row: DirectRow {
            current: None,
            candidate_start: None,
            sequence: 1,
            match_number: i64::MAX as u64,
        },
        registers: &[],
        nav: NavigationReadView::Empty,
        candidate: None,
        batch: None,
        aggregates: &[],
        symbols: &[],
    };
    assert!(matches!(
        inputs.load(&Source::MatchNumber).unwrap(),
        Value::I64(i64::MAX)
    ));
    inputs.row.match_number += 1;
    let error = inputs
        .load(&Source::MatchNumber)
        .expect_err("overflow must fail");
    assert!(error.to_string().contains("SQL BIGINT"));
}

fn bound(expr: &Expr, schema: &Schema) -> BoundPredicate {
    let context = VmCompileContext::from_fields(schema.fields());
    let plan = compile_direct_predicate(expr, &context).unwrap();
    BoundPredicate::bind_direct_predicate(
        schema,
        &[],
        &ResolvedRowBindings::default(),
        &plan,
    )
    .unwrap()
}
fn run(expr: &Expr) -> VmIrEvalOutcome {
    let predicate = bound(expr, &Schema::empty());
    let mut stats = VmIrEvalStats::default();
    let result = predicate.evaluate(
        |s| match s {
            Source::Const(v) => Ok(v.into_value()),
            Source::Literal(v) => Value::scalar(v),
            _ => panic!("literal"),
        },
        &mut stats,
    );
    VmIrEvalOutcome::new(result, stats)
}
fn eval_batch(
    predicate: &BoundPredicate,
    batch: &RecordBatch,
    row: usize,
) -> Result<VmTriBool, VmError> {
    let inputs = Inputs {
        row: DirectRow {
            current: None,
            candidate_start: None,
            sequence: 1,
            match_number: 1,
        },
        registers: &[],
        nav: NavigationReadView::Empty,
        candidate: None,
        batch: Some((batch, row)),
        aggregates: &[],
        symbols: &[],
    };
    predicate.evaluate(|s| inputs.load(s), &mut VmIrEvalStats::default())
}
fn assert_cmp_matches_datafusion(
    lhs: &ScalarValue,
    rhs: &ScalarValue,
    op: Operator,
) -> VmIrEvalStats {
    let expected = apply_cmp(
        op,
        &ColumnarValue::Scalar(lhs.clone()),
        &ColumnarValue::Scalar(rhs.clone()),
    )
    .unwrap();
    let ColumnarValue::Scalar(expected) = expected else {
        panic!("scalar comparison");
    };
    let result = run(&binary_expr(lit(lhs.clone()), op, lit(rhs.clone())));
    assert_eq!(
        result.result.unwrap(),
        Value::scalar(&expected).unwrap().boolean().unwrap(),
        "{lhs:?} {op} {rhs:?}"
    );
    result.stats
}
#[test]
fn comparisons_match_pinned_datafusion_including_nan_payloads_and_signed_zero() {
    let floats = [
        None,
        Some(-0.0),
        Some(0.0),
        Some(f64::MIN_POSITIVE),
        Some(-1.0),
        Some(1.0),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        Some(f64::NAN),
        Some(-f64::NAN),
        Some(f64::from_bits(0x7ff0000000000042)),
        Some(f64::from_bits(0x7ff8000000000042)),
    ];
    let mut pairs = vec![];
    for a in floats {
        for b in floats {
            pairs.push((ScalarValue::Float64(a), ScalarValue::Float64(b)));
        }
    }
    for (a, b) in [(i64::MIN, i64::MAX), (-1, 0), (1, 1)] {
        pairs.push((ScalarValue::Int64(Some(a)), ScalarValue::Int64(Some(b))));
    }
    pairs.extend([
        (
            ScalarValue::UInt64(Some(u64::MAX)),
            ScalarValue::UInt64(Some(0)),
        ),
        (
            ScalarValue::Decimal128(Some(-999), 3, 2),
            ScalarValue::Decimal128(Some(999), 3, 2),
        ),
        (ScalarValue::Date32(Some(-1)), ScalarValue::Date32(Some(0))),
    ]);
    for (a, b) in pairs {
        for op in [
            Operator::Eq,
            Operator::NotEq,
            Operator::Lt,
            Operator::LtEq,
            Operator::Gt,
            Operator::GtEq,
        ] {
            assert_eq!(assert_cmp_matches_datafusion(&a, &b, op).visited_ops, 4);
        }
    }
}
#[test]
fn three_valued_short_circuit_and_error_work_are_exact() {
    let values = [Some(true), Some(false), None];
    for a in values {
        for b in values {
            let a = lit(ScalarValue::Boolean(a));
            let b = lit(ScalarValue::Boolean(b));
            for op in [Operator::And, Operator::Or] {
                let result = run(&binary_expr(a.clone(), op, b.clone()));
                let scalar = |e: &Expr| {
                    let Expr::Literal(v, _) = e else {
                        unreachable!()
                    };
                    Value::scalar(v).unwrap().boolean().unwrap()
                };
                let (l, r) = (scalar(&a), scalar(&b));
                assert_eq!(
                    result.result.unwrap(),
                    if op == Operator::And {
                        l.and(r)
                    } else {
                        l.or(r)
                    }
                );
                let decisive = (op == Operator::And && l == VmTriBool::False)
                    || (op == Operator::Or && l == VmTriBool::True);
                assert_eq!(result.stats.visited_ops, if decisive { 3 } else { 5 });
            }
        }
    }
    // Both operands fit precision 38, but their sum overflows native i128.
    let max_decimal = lit(ScalarValue::Decimal128(Some(10_i128.pow(38) - 1), 38, 0));
    let overflow = (max_decimal.clone() + max_decimal).gt(lit(ScalarValue::Decimal128(
        Some(0),
        38,
        0,
    )));
    for expr in [
        lit(false).and(overflow.clone()),
        lit(true).or(overflow.clone()),
    ] {
        let result = run(&expr);
        assert!(result.result.is_ok());
        assert_eq!(result.stats.visited_ops, 3);
    }
    for expr in [
        lit(true).and(overflow.clone()),
        lit(false).or(overflow.clone()),
        lit(ScalarValue::Boolean(None)).and(overflow),
    ] {
        let result = run(&expr);
        assert!(matches!(result.result, Err(VmError::Overflow)));
        assert_eq!(result.stats.visited_ops, 5);
    }
    // Nested guards must resume at their own parent, retaining saved outer operands.
    assert_eq!(
        run(&lit(true).and(lit(false).or(lit(true))).and(lit(true)))
            .result
            .unwrap(),
        VmTriBool::True
    );
}
#[test]
fn wrapping_integer_arithmetic_matches_datafusion_binary_expr() {
    use Operator::{Minus, Multiply, Plus};
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{
        BinaryExpr as PhysicalBinaryExpr, Literal as PhysicalLiteral,
    };

    fn pair<T: Into<ScalarValue>>(a: T, b: T) -> (ScalarValue, ScalarValue) {
        (a.into(), b.into())
    }
    fn wrap_case<T: Into<ScalarValue>>(
        l: T,
        op: Operator,
        r: T,
        exp: T,
    ) -> (ScalarValue, Operator, ScalarValue, ScalarValue) {
        (l.into(), op, r.into(), exp.into())
    }

    let empty_batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
    let eval_df = |lhs: &ScalarValue, op: Operator, rhs: &ScalarValue| -> ScalarValue {
        let expr = PhysicalBinaryExpr::new(
            Arc::new(PhysicalLiteral::new(lhs.clone())),
            op,
            Arc::new(PhysicalLiteral::new(rhs.clone())),
        );
        let ColumnarValue::Scalar(scalar) = expr.evaluate(&empty_batch).unwrap() else {
            panic!("expected scalar result for {lhs:?} {op} {rhs:?}");
        };
        scalar
    };

    let cases = [
        pair(i8::MAX, 1),
        pair(i8::MIN, 1),
        pair(i8::MAX, 2),
        pair(i8::MIN, -1),
        pair(100_i8, 100),
        pair(i16::MAX, 1),
        pair(i16::MIN, 1),
        pair(i16::MAX, 2),
        pair(i16::MIN, -1),
        pair(i32::MAX, 1),
        pair(i32::MIN, 1),
        pair(i32::MAX, 2),
        pair(i32::MIN, -1),
        pair(i64::MAX, 1),
        pair(i64::MIN, 1),
        pair(i64::MAX, 2),
        pair(i64::MIN, -1),
        pair(u64::MAX, 1),
        pair(0_u64, 1),
        pair(u64::MAX, 2),
        pair(u64::MAX, u64::MAX),
    ];

    for (lhs, rhs) in cases {
        for op in [Plus, Minus, Multiply] {
            let expected = eval_df(&lhs, op, &rhs);
            let expr = binary_expr(lit(lhs.clone()), op, lit(rhs.clone()))
                .eq(lit(expected.clone()));
            assert_eq!(
                run(&expr).result.unwrap(),
                VmTriBool::True,
                "{lhs:?} {op} {rhs:?} should wrap to {expected:?}"
            );
        }
    }

    // Explicit width-wrapping boundary checks.
    for (lhs, op, rhs, expected) in [
        wrap_case(i8::MAX, Plus, 1, i8::MIN),
        wrap_case(i16::MAX, Plus, 1, i16::MIN),
        wrap_case(i32::MAX, Plus, 1, i32::MIN),
        wrap_case(i64::MAX, Plus, 1, i64::MIN),
        wrap_case(u64::MAX, Plus, 1, 0),
        wrap_case(0_u64, Minus, 1, u64::MAX),
    ] {
        assert_eq!(eval_df(&lhs, op, &rhs), expected);
        assert_eq!(
            run(&binary_expr(lit(lhs), op, lit(rhs)).eq(lit(expected)))
                .result
                .unwrap(),
            VmTriBool::True
        );
    }
}
#[cfg(feature = "sql")]
#[tokio::test]
async fn decimal_overflow_preserves_physical_error() -> datafusion::common::Result<()> {
    use datafusion::arrow::error::ArrowError;
    use datafusion::common::DataFusionError::ArrowError as Arrow;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::{collect, displayable};
    let builder = SessionStateBuilder::new().with_default_features();
    let ctx = crate::new_match_recognize_context(builder)?;
    let x = ScalarValue::Decimal128(Some(10_i128.pow(38) - 1), 38, 0).to_array()?;
    ctx.register_batch("t", RecordBatch::try_from_iter([("x", x)])?)?;
    let df = ctx.sql("SELECT x + x > 0 FROM t").await?;
    let expected = df.collect().await.unwrap_err();
    let sql = "SELECT * FROM t MATCH_RECOGNIZE (
        ALL ROWS PER MATCH PATTERN (A) DEFINE A AS SUM(A.x) + SUM(A.x) > 0)";
    let df = ctx.sql(sql).await?;
    let plan = df.create_physical_plan().await?;
    let display = displayable(plan.as_ref()).indent(true).to_string();
    assert!(display.contains("DirectPredicateExpr"), "{display}");
    let actual = collect(plan, ctx.task_ctx()).await.unwrap_err();
    let (Arrow(actual, _), Arrow(expected, _)) =
        (actual.find_root(), expected.find_root())
    else {
        panic!("expected Arrow errors: {actual}, {expected}");
    };
    assert!(matches!(actual.as_ref(), ArrowError::ArithmeticOverflow(_)));
    assert_eq!(actual.to_string(), expected.to_string());
    Ok(())
}

#[test]
fn checked_temporal_and_decimal_boundaries() {
    use datafusion::arrow::compute::{CastOptions, cast_with_options};
    use datafusion::logical_expr::expr::Cast;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{
        BinaryExpr as PhysicalBinaryExpr, Literal as PhysicalLiteral,
    };

    let empty_batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
    let max_dec = ScalarValue::Decimal128(Some(10_i128.pow(38) - 1), 38, 0);
    let min_dec = ScalarValue::Decimal128(Some(-(10_i128.pow(38) - 1)), 38, 0);
    let large_factor = ScalarValue::Decimal128(Some(2 * 10_i128.pow(19)), 38, 0);
    for (lhs, op, rhs) in [
        (
            ScalarValue::DurationSecond(Some(i64::MAX)),
            Operator::Plus,
            ScalarValue::DurationSecond(Some(1)),
        ),
        (
            ScalarValue::DurationNanosecond(Some(i64::MIN)),
            Operator::Minus,
            ScalarValue::DurationNanosecond(Some(1)),
        ),
        (
            ScalarValue::TimestampNanosecond(Some(i64::MAX), None),
            Operator::Plus,
            ScalarValue::DurationNanosecond(Some(1)),
        ),
        (
            ScalarValue::TimestampNanosecond(Some(i64::MIN), None),
            Operator::Minus,
            ScalarValue::DurationNanosecond(Some(1)),
        ),
        (
            ScalarValue::DurationNanosecond(Some(1)),
            Operator::Plus,
            ScalarValue::TimestampNanosecond(Some(i64::MAX), None),
        ),
        (
            ScalarValue::TimestampNanosecond(Some(i64::MAX), None),
            Operator::Minus,
            ScalarValue::TimestampNanosecond(Some(-1), None),
        ),
        (
            ScalarValue::TimestampMillisecond(Some(i64::MAX), None),
            Operator::Plus,
            ScalarValue::DurationMillisecond(Some(1)),
        ),
        (max_dec.clone(), Operator::Plus, max_dec.clone()),
        (min_dec, Operator::Minus, max_dec.clone()),
        (large_factor.clone(), Operator::Multiply, large_factor),
    ] {
        let df_expr = PhysicalBinaryExpr::new(
            Arc::new(PhysicalLiteral::new(lhs.clone())),
            op,
            Arc::new(PhysicalLiteral::new(rhs.clone())),
        );
        assert!(
            df_expr.evaluate(&empty_batch).is_err(),
            "DataFusion BinaryExpr should reject overflow for {lhs:?} {op} {rhs:?}"
        );
        let expr = binary_expr(lit(lhs.clone()), op, lit(rhs.clone())).is_not_null();
        assert!(
            matches!(run(&expr).result, Err(VmError::Overflow)),
            "direct predicate should return Overflow for {lhs:?} {op} {rhs:?}"
        );
    }
    let cast = |value, ty| Expr::Cast(Cast::new(Box::new(lit(value)), ty));
    for (value, p, s, ok) in [
        (999, 3, 2, true),
        (1000, 3, 2, false),
        (-1000, 3, 2, false),
        (0, 38, 38, true),
    ] {
        let scalar = ScalarValue::Decimal128(Some(value), 38, 2);
        let target = DataType::Decimal128(p, s);
        let arrow = cast_with_options(
            &scalar.to_array().unwrap(),
            &target,
            &CastOptions {
                safe: false,
                ..Default::default()
            },
        );
        assert_eq!(arrow.is_ok(), ok);
        let e = cast(scalar, target).is_not_null();
        assert_eq!(run(&e).result.is_ok(), ok);
    }
}

#[test]
fn decimal_arithmetic_matches_physical_expr_beyond_declared_precision() {
    use datafusion::arrow::datatypes::Field;
    use datafusion::common::DFSchema;
    use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion::physical_expr::{
        create_physical_expr, execution_props::ExecutionProps,
    };

    let decimal = |v| ScalarValue::Decimal128(v, 38, 0);
    let literal = |v| lit(decimal(Some(v)));
    let abs = |expr| datafusion::functions::math::abs().call(vec![expr]);
    let six = 6 * 10_i128.pow(37);
    let twelve = 2 * six;
    let half_min = -(1_i128 << 126);
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Decimal128(38, 0), false),
        Field::new("expected", DataType::Decimal128(38, 0), true),
    ]));
    let df_schema = DFSchema::try_from(schema.as_ref().clone()).unwrap();

    // Columns can hold out-of-precision coefficients produced by SUM. Using columns
    // also exercises NegativeExpr's Arrow array path rather than scalar negation.
    for (input, expr, expected) in [
        (six, col("x") + literal(six), Some(twelve)),
        (
            six,
            Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                Box::new(col("x") + col("x")),
                DataType::Decimal128(38, 0),
            )),
            Some(twelve),
        ),
        (six, col("x") - literal(-six), Some(twelve)),
        (six, col("x") * literal(2), Some(twelve)),
        (
            10_i128.pow(38) - 1,
            col("x") + literal(1),
            Some(10_i128.pow(38)),
        ),
        (twelve, abs(col("x")), Some(twelve)),
        (-twelve, abs(col("x")), Some(twelve)),
        (i128::MIN, abs(col("x")), Some(i128::MIN)),
        (half_min, abs(col("x") + col("x")), Some(i128::MIN)),
        (twelve, -col("x"), Some(-twelve)),
        (i128::MIN, -col("x"), None),
        (half_min, -(col("x") + col("x")), None),
        (i128::MAX, col("x") + literal(1), None),
        (i128::MIN, col("x") - literal(1), None),
        (twelve, col("x") * literal(2), None),
    ] {
        let expected_scalar = decimal(expected);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                decimal(Some(input)).to_array().unwrap(),
                expected_scalar.to_array().unwrap(),
            ],
        )
        .unwrap();
        let physical = create_physical_expr(
            &expr,
            &df_schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )
        .unwrap()
        .evaluate(&batch);
        let predicate = bound(&expr.clone().eq(col("expected")), &schema);
        let direct = eval_batch(&predicate, &batch, 0);
        if expected.is_some() {
            let actual = physical.unwrap().into_array(1).unwrap();
            assert_eq!(
                ScalarValue::try_from_array(&actual, 0).unwrap(),
                expected_scalar,
                "PhysicalExpr: {expr}, input {input}"
            );
            assert_eq!(
                direct.unwrap(),
                VmTriBool::True,
                "Direct: {expr}, input {input}"
            );
        } else {
            assert!(physical.is_err(), "PhysicalExpr: {expr}, input {input}");
            assert!(
                matches!(direct, Err(VmError::Overflow)),
                "Direct: {expr}, input {input}"
            );
        }
    }
}

#[test]
fn decimal_to_float_matches_arrow_single_rounding() {
    use datafusion::arrow::compute::cast;
    for value in [
        0,
        1,
        -1,
        (1_i128 << 53) + 1,
        10_i128.pow(37) - 1,
        -(10_i128.pow(37) - 1),
    ] {
        for scale in [-20, -1, 0, 2, 22, 37] {
            let scalar = ScalarValue::Decimal128(Some(value), 38, scale);
            let expected = cast(&scalar.to_array().unwrap(), &DataType::Float64).unwrap();
            let Value::F64(actual) = Value::scalar(&scalar)
                .unwrap()
                .cast(VmScalarType::Float64)
                .unwrap()
            else {
                unreachable!()
            };
            let expected = expected
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0);
            assert_eq!(actual.to_bits(), expected.to_bits(), "{value}, {scale}");
        }
    }
}
#[test]
fn strings_are_borrowed_across_all_arrow_layouts_and_nulls() {
    for a in [
        ScalarValue::Utf8(Some("anchor".into())),
        ScalarValue::LargeUtf8(Some("anchor".into())),
        ScalarValue::Utf8View(Some("anchor".into())),
    ] {
        let array = ScalarValue::iter_to_array([
            a.clone(),
            ScalarValue::try_from(a.data_type()).unwrap(),
            a.clone(),
        ])
        .unwrap()
        .slice(1, 2);
        let arrow_ptr = match array.data_type() {
            DataType::Utf8 => array.as_string::<i32>().value(1).as_ptr(),
            DataType::LargeUtf8 => array.as_string::<i64>().value(1).as_ptr(),
            DataType::Utf8View => array.as_string_view().value(1).as_ptr(),
            other => unreachable!("unexpected string type: {other}"),
        };
        let Value::Str(value) = array_value(array.as_ref(), 1).unwrap() else {
            unreachable!()
        };
        let pointer = value.as_ptr();
        assert_eq!(pointer, arrow_ptr);
        for b in [
            ScalarValue::Utf8(Some("anchor".into())),
            ScalarValue::LargeUtf8(Some("anchor".into())),
            ScalarValue::Utf8View(Some("other".into())),
        ] {
            let schema = Schema::new(vec![datafusion::arrow::datatypes::Field::new(
                "s",
                a.data_type(),
                true,
            )]);
            let batch =
                RecordBatch::try_new(Arc::new(schema.clone()), vec![array.clone()])
                    .unwrap();
            let predicate = bound(&col("s").eq(lit(b.clone())), &schema);
            for row in 0..2 {
                let result = eval_batch(&predicate, &batch, row).unwrap();
                assert_eq!(
                    result,
                    if row == 0 {
                        VmTriBool::Unknown
                    } else if b == ScalarValue::Utf8View(Some("other".into())) {
                        VmTriBool::False
                    } else {
                        VmTriBool::True
                    }
                );
            }
        }
        let Value::Str(reread) = array_value(array.as_ref(), 1).unwrap() else {
            unreachable!()
        };
        assert_eq!(reread, value);
        assert_eq!(reread.as_ptr(), pointer);
    }
}

#[test]
fn abs_is_not_total_and_overflows_on_signed_min() {
    use super::super::vm_scratch::bind_state_cells;
    use crate::core::vm::{AggregateLayout, AggregateValueSource, RegisterLayout};
    use crate::execution::matching::predicate_test_helper::compile;
    use datafusion::functions::math::abs;
    let schema = Schema::empty();
    let aggregate = AggregateLayout {
        value_source: AggregateValueSource::Register { slot: 0 },
        ..Default::default()
    };
    let builder = RegisterLayout::builder(1, vec![aggregate]);
    let layout = builder.try_build().unwrap();
    let (cells, _) = bind_state_cells(&schema, &layout, &[DataType::Int64]).unwrap();
    let sum = col("__mr_managed_agg_0");
    for (expr, total) in [(sum.clone(), true), (abs().call(vec![sum]), false)] {
        let plan = compile(expr.gt(lit(0_i64)), &[VmScalarType::Int64], vec![]);
        let rows = ResolvedRowBindings::default();
        let predicate =
            BoundPredicate::bind_direct_predicate(&schema, &cells, &rows, &plan).unwrap();
        assert_eq!(predicate.has_total_register_predicate(), total);
    }
    let result = run(&abs().call(vec![lit(i64::MIN)]).gt(lit(0_i64)));
    assert!(matches!(result.result, Err(VmError::Overflow)));
}

#[test]
fn mixed_scale_decimal_add_sub_matches_datafusion_and_rejects_scale_shrink() {
    let price = lit(ScalarValue::Decimal128(Some(12345), 15, 2)); // 123.45
    let delta = lit(ScalarValue::Decimal128(Some(1000), 20, 0)); // 1000
    let neg_delta = lit(ScalarValue::Decimal128(Some(-200), 20, 0)); // -200
    let zero_int = lit(ScalarValue::Decimal128(Some(0), 20, 0));
    let null_int = lit(ScalarValue::Decimal128(None, 20, 0));

    // Exact D07 shape: Decimal128(15, 2) + Decimal128(20, 0) -> Decimal128(23, 2)
    let sum_expected = lit(ScalarValue::Decimal128(Some(112345), 23, 2));
    assert_eq!(
        run(&(price.clone() + delta.clone()).eq(sum_expected))
            .result
            .unwrap(),
        VmTriBool::True
    );
    // Reversed operand scales & subtraction with negative result
    let diff_expected = lit(ScalarValue::Decimal128(Some(-87655), 23, 2));
    assert_eq!(
        run(&(price.clone() - delta.clone()).eq(diff_expected))
            .result
            .unwrap(),
        VmTriBool::True
    );
    let rev_expected = lit(ScalarValue::Decimal128(Some(87655), 23, 2));
    assert_eq!(
        run(&(delta.clone() - price.clone()).eq(rev_expected))
            .result
            .unwrap(),
        VmTriBool::True
    );
    let neg_sum = lit(ScalarValue::Decimal128(Some(-7655), 23, 2));
    assert_eq!(
        run(&(price.clone() + neg_delta).eq(neg_sum))
            .result
            .unwrap(),
        VmTriBool::True
    );
    // Zero and NULL operands
    let same_expected = lit(ScalarValue::Decimal128(Some(12345), 23, 2));
    assert_eq!(
        run(&(price.clone() + zero_int).eq(same_expected))
            .result
            .unwrap(),
        VmTriBool::True
    );
    assert_eq!(
        run(&(price.clone() + null_int).eq(lit(ScalarValue::Decimal128(Some(0), 23, 2))))
            .result
            .unwrap(),
        VmTriBool::Unknown
    );
    // Negative scale + positive scale (no scale reduction)
    let neg_scale = lit(ScalarValue::Decimal128(Some(3), 5, -2)); // 300
    let pos_scale = lit(ScalarValue::Decimal128(Some(45), 5, 2)); // 0.45
    assert_eq!(
        run(&(neg_scale + pos_scale).eq(lit(ScalarValue::Decimal128(
            Some(30045),
            10,
            2
        ))))
        .result
        .unwrap(),
        VmTriBool::True
    );
    // Rescaling overflow propagates VmError::Overflow
    assert!(matches!(
        Value::Decimal(i128::MAX / 2, 38, 0).binary(
            VmBinaryOp::Add,
            VmScalarType::Decimal128 {
                precision: 38,
                scale: 2,
            },
            Value::Decimal(1, 38, 2),
        ),
        Err(VmError::Overflow)
    ));
    // Rescaling to scale 2 exceeds native i128, not just declared precision.
    let wide_a = lit(ScalarValue::Decimal128(Some(1), 38, 2));
    let wide_b = lit(ScalarValue::Decimal128(Some(10_i128.pow(37)), 38, 0));
    assert!(matches!(
        run(&(wide_a + wide_b).is_null()).result,
        Err(VmError::Overflow)
    ));
    // Scale gap > 38 cannot form 10^diff in i128 and falls back at compile time
    let neg_wide = lit(ScalarValue::Decimal128(Some(1), 10, -20));
    let pos_wide = lit(ScalarValue::Decimal128(Some(1), 20, 20));
    assert!(
        compile_direct_predicate(
            &(neg_wide + pos_wide).is_null(),
            &VmCompileContext::default()
        )
        .is_err()
    );
}

#[test]
fn direct_small_and_large_stacks_agree_with_instrumented_evaluation() {
    let small_stack =
        VmCompileContext::default().with_program_limits(PredicateProgramLimits {
            max_eval_stack: 8,
            ..PredicateProgramLimits::MAX
        });
    for right_assoc in [false, true] {
        for terms in [1, 2, 8, 20] {
            for truth in [Some(true), Some(false), None] {
                let mut expr = lit(ScalarValue::Boolean(truth));
                for _ in 1..terms {
                    expr = if right_assoc {
                        lit(2i64).gt(lit(1i64)).and(expr)
                    } else {
                        expr.and(lit(2i64).gt(lit(1i64)))
                    };
                }
                let small_result = compile_direct_predicate(&expr, &small_stack);
                if right_assoc && terms > 8 {
                    assert_eq!(small_result, Err(VmCompileError::StackDepthExceeded));
                } else {
                    assert!(small_result.is_ok());
                }
                let predicate = bound(&expr, &Schema::empty());
                assert_eq!(predicate.ops.len() <= 8, terms <= 2);
                let mut stats = VmIrEvalStats::default();
                let expected = predicate
                    .evaluate(
                        |s| match s {
                            Source::Const(v) => Ok(v.into_value()),
                            Source::Literal(v) => Value::scalar(v),
                            _ => unreachable!(),
                        },
                        &mut stats,
                    )
                    .unwrap();
                let actual = predicate.evaluate_direct_row::<false>(
                    DirectRow {
                        current: None,
                        candidate_start: None,
                        sequence: 1,
                        match_number: 1,
                    },
                    &[],
                    NavigationReadView::Empty,
                );
                assert_eq!(actual, Some(expected == VmTriBool::True));
                assert!(stats.visited_ops > 0);
                if right_assoc {
                    assert_eq!(stats.and_short_circuits, 0);
                }
            }
        }
    }
}

#[test]
fn resolved_navigation_sources_preserve_missing_defaults_nulls_and_classifiers() {
    use super::super::vm_scratch::source_tests::bind_navigation;
    use crate::core::vm::NavigationLocation;
    for (domain, default, present) in [
        (
            NavigationValueDomain::Primitive,
            ScalarValue::Int64(Some(77)),
            Value::I64(1),
        ),
        (
            NavigationValueDomain::Decimal128,
            ScalarValue::Decimal128(Some(77), 20, 2),
            Value::Decimal(1, 20, 2),
        ),
        (
            NavigationValueDomain::Classifier,
            ScalarValue::Utf8(Some("default".into())),
            Value::Str("A"),
        ),
    ] {
        let ty = crate::planning::predicate::vm_scalar_type_from_data_type(
            &default.data_type(),
        )
        .unwrap();
        let (cell, layout, writer) = bind_navigation(
            default.data_type(),
            NavigationLocation::Last(0),
            domain,
            Some(default.clone()),
            Some(0),
        )
        .unwrap();
        let source = Source::Managed(0, cell, ty);
        let mut words = vec![0; layout.frame_words()];
        let symbols = [None, Some("A".into())];
        for (state, expected) in [Value::scalar(&default).unwrap(), Value::Null, present]
            .into_iter()
            .enumerate()
        {
            if state > 0 {
                layout
                    .view_mut(&mut words)
                    .unwrap()
                    .apply_update(writer, [1, 0], state == 1)
                    .unwrap();
            }
            let inputs = Inputs {
                row: DirectRow {
                    current: None,
                    candidate_start: None,
                    sequence: 1,
                    match_number: 1,
                },
                registers: &[1],
                nav: layout.view(&words).unwrap(),
                candidate: None,
                batch: None,
                aggregates: &[],
                symbols: &symbols,
            };
            assert_eq!(inputs.load(&source).unwrap(), expected);
            let zero_count = Inputs {
                registers: &[0],
                ..inputs
            };
            assert!(matches!(zero_count.load(&source).unwrap(), Value::Null));
        }
    }
}

#[test]
fn column_binding_accepts_nullability_changes_and_checks_nulls_at_runtime() {
    use datafusion::arrow::datatypes::Field;

    let schema = Schema::new(vec![Field::new("x", DataType::Int64, false)]);
    let context = VmCompileContext::from_fields(schema.fields());
    let plan = compile_direct_predicate(&col("x").gt(lit(0_i64)), &context).unwrap();
    for actual_nullable in [true, false] {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "x",
            DataType::Int64,
            actual_nullable,
        )]));
        let predicate = BoundPredicate::bind_direct_predicate(
            &schema,
            &[],
            &ResolvedRowBindings::default(),
            &plan,
        )
        .unwrap();
        let values = if actual_nullable {
            vec![Some(1), None]
        } else {
            vec![Some(1), Some(-1)]
        };
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))])
                .unwrap();
        for (row, expected) in [
            VmTriBool::True,
            if actual_nullable {
                VmTriBool::Unknown
            } else {
                VmTriBool::False
            },
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(eval_batch(&predicate, &batch, row).unwrap(), expected);
        }
        let wrong_type =
            Schema::new(vec![Field::new("x", DataType::Float64, actual_nullable)]);
        let error = BoundPredicate::bind_direct_predicate(
            &wrong_type,
            &[],
            &ResolvedRowBindings::default(),
            &plan,
        )
        .expect_err("scalar type mismatch must still fail");
        assert!(error.to_string().contains("has VM type"));
    }
}

fn date32_bound(mut lo: i64, mut hi: i64, want_max: bool) -> i64 {
    use datafusion::arrow::datatypes::Date32Type;
    while lo < hi {
        let mid = lo + (hi - lo + i64::from(want_max)) / 2;
        match (
            want_max,
            Date32Type::to_naive_date_opt(mid as i32).is_some(),
        ) {
            (true, true) => lo = mid,
            (true, false) => hi = mid - 1,
            (false, true) => hi = mid,
            (false, false) => lo = mid + 1,
        }
    }
    lo
}

#[test]
fn temporal_interval_arithmetic_matches_arrow_across_dates_and_naive_timestamps() {
    use Operator::{Minus, Plus};
    use datafusion::arrow::compute::kernels::numeric::{
        add as arrow_add, sub as arrow_sub,
    };
    use datafusion::arrow::datatypes::{IntervalDayTime, IntervalMonthDayNano};

    let d32 = |v| ScalarValue::Date32(Some(v));
    let d64 = |v| ScalarValue::Date64(Some(v));
    let ts_s = |v| ScalarValue::TimestampSecond(Some(v), None);
    let ts_ms = |v| ScalarValue::TimestampMillisecond(Some(v), None);
    let ts_us = |v| ScalarValue::TimestampMicrosecond(Some(v), None);
    let ts_ns = |v| ScalarValue::TimestampNanosecond(Some(v), None);
    let day_time =
        |d, ms| ScalarValue::IntervalDayTime(Some(IntervalDayTime::new(d, ms)));
    let mdn = |m, d, ns| {
        ScalarValue::IntervalMonthDayNano(Some(IntervalMonthDayNano::new(m, d, ns)))
    };
    let arrow_eval = |lhs: &ScalarValue, rhs: &ScalarValue, op| {
        let l = lhs.to_array_of_size(1).unwrap();
        let r = rhs.to_array_of_size(1).unwrap();
        match op {
            Plus => arrow_add(&l, &r),
            Minus => arrow_sub(&l, &r),
            _ => unreachable!(),
        }
    };
    let check_matches =
        |lhs: &ScalarValue, op, rhs: &ScalarValue, expected: &ScalarValue| {
            let arith = binary_expr(lit(lhs.clone()), op, lit(rhs.clone()));
            let check = if expected.is_null() {
                arith.is_null()
            } else {
                arith.eq(lit(expected.clone()))
            };
            assert_eq!(
                run(&check).result.unwrap(),
                VmTriBool::True,
                "mismatch for {lhs:?} {op} {rhs:?} -> expected {expected:?}"
            );
        };
    let max_days = date32_bound(0, i64::from(i32::MAX), true);
    let min_days = date32_bound(i64::from(i32::MIN), 0, false);

    // Valid (base, interval, op) cases tested directly against Arrow's kernels.
    let cases = [
        (d32(19_000), day_time(14, 0), Plus),
        (d32(19_000), day_time(14, 0), Minus),
        (d32(19_000), mdn(0, -7, 0), Plus),
        (d32(19_000), ScalarValue::IntervalDayTime(None), Plus),
        (d64(19_000 * 86_400_000), day_time(14, 0), Plus),
        (d64(19_000 * 86_400_000), mdn(0, 7, 0), Minus),
        // Non-midnight Date64 values (positive and negative) must match Arrow's normalization.
        (d64(12_345), day_time(1, 0), Plus),
        (d64(-1), day_time(0, 0), Plus),
        (d64(-86_399_999), day_time(1, 0), Plus),
        (d64(-86_400_001), day_time(2, 0), Minus),
        (ts_s(1_700_000_000), day_time(2, 5_000), Plus),
        (ts_s(1_700_000_000), mdn(0, 1, 3_000_000_000), Minus),
        (ts_ms(1_700_000_000_123), day_time(1, 250), Plus),
        (ts_ms(1_700_000_000_123), mdn(0, 0, 5_000_000), Minus),
        (ts_us(1_700_000_000_123_456), day_time(1, 500), Plus),
        (ts_us(1_700_000_000_123_456), mdn(0, 0, 7_000), Minus),
        (ts_ns(1_700_000_000_000_000_001), mdn(0, 3, 42), Plus),
        // Valid values at exact calendar bounds (exercising the cold Arrow-delegated path)
        // must still succeed and match Arrow.
        (d32(max_days as i32 - 1), day_time(1, 0), Plus),
        (d32(min_days as i32 + 1), day_time(1, 0), Minus),
        (ts_s(max_days * 86_400), day_time(0, 1_000), Plus),
    ];

    for (base, interval, op) in cases {
        let expected_arr = arrow_eval(&base, &interval, op).unwrap();
        let expected_scalar = ScalarValue::try_from_array(&expected_arr, 0).unwrap();
        check_matches(&base, op, &interval, &expected_scalar);
        // Commutative `interval + base` must also compile and match for Plus.
        if op == Plus {
            check_matches(&interval, Plus, &base, &expected_scalar);
        }
    }

    // Chrono calendar boundary checks for Date32, Date64, and TimestampSecond/Millisecond/Microsecond.
    let overflow_cases = [
        (d32(max_days as i32), mdn(0, 1, 0), Plus),
        (d32(min_days as i32), mdn(0, 1, 0), Minus),
        (ts_s(max_days * 86_400 + 86_399), day_time(0, 1_000), Plus),
        (ts_s(min_days * 86_400), day_time(0, 1_000), Minus),
        (
            ts_ms(max_days * 86_400_000 + 86_399_999),
            day_time(0, 1),
            Plus,
        ),
        (
            ts_us(max_days * 86_400_000_000 + 86_399_999_999),
            mdn(0, 0, 1_000),
            Plus,
        ),
        (d64(max_days * 86_400_000), mdn(0, 1, 0), Plus),
    ];
    for (base, interval, op) in overflow_cases {
        assert!(
            arrow_eval(&base, &interval, op).is_err(),
            "expected Arrow overflow for {base:?} {op} {interval:?}"
        );
        let expr = binary_expr(lit(base.clone()), op, lit(interval.clone())).is_null();
        assert!(
            matches!(run(&expr).result, Err(VmError::Overflow)),
            "expected VmError::Overflow for {base:?} {op} {interval:?}"
        );
    }

    // Calendar-dependent (months != 0), sub-unit remainder, mixed-sign, or timezone-aware
    // intervals must remain rejected by compile_direct_predicate.
    for (lhs, rhs) in [
        (d32(10), mdn(1, 0, 0)),
        (d32(10), day_time(0, 500)),
        (ts_s(10), day_time(0, 500)),
        (ts_s(10), day_time(1, -1_000)),
        (
            ScalarValue::TimestampSecond(Some(10), Some("UTC".into())),
            day_time(1, 0),
        ),
    ] {
        let expr = binary_expr(lit(lhs), Plus, lit(rhs)).is_null();
        assert!(
            compile_direct_predicate(&expr, &VmCompileContext::default()).is_err(),
            "expected compile rejection for {expr}"
        );
    }
}

#[test]
fn float32_comparisons_and_widening_integer_arithmetic_work_directly() {
    // Finite Float32 comparison (NaN payloads, signed zero, and NULLs are covered below).
    assert_eq!(
        run(&lit(1.5_f32).lt(lit(2.5_f32))).result.unwrap(),
        VmTriBool::True
    );
    // Float32 arithmetic still falls back to preserve single-precision rounding.
    assert!(
        compile_direct_predicate(
            &(lit(1.0_f32) + lit(2.0_f32)).is_null(),
            &VmCompileContext::default()
        )
        .is_err()
    );

    // Widening signed & unsigned integer arithmetic with wrapping at the wider width.
    assert_eq!(
        run(&(lit(100_i8) + lit(200_i16)).eq(lit(300_i16)))
            .result
            .unwrap(),
        VmTriBool::True
    );
    assert_eq!(
        run(&(lit(i32::MAX) + lit(1_i64)).eq(lit(i64::from(i32::MAX) + 1)))
            .result
            .unwrap(),
        VmTriBool::True
    );
    assert_eq!(
        run(&(lit(10_i32) - lit(5_i64)).eq(lit(5_i64)))
            .result
            .unwrap(),
        VmTriBool::True
    );
    assert_eq!(
        run(&(lit(200_u8) + lit(100_u16)).eq(lit(300_u16)))
            .result
            .unwrap(),
        VmTriBool::True
    );
    assert_eq!(
        run(&(lit(u8::MAX) + lit(1_u8)).eq(lit(0_u8)))
            .result
            .unwrap(),
        VmTriBool::True
    );
}

#[test]
fn float32_nan_payloads_and_signed_zero_match_pinned_datafusion() {
    use datafusion::arrow::datatypes::Field;
    use datafusion::logical_expr::expr::Cast;

    let snan = f32::from_bits(0x7fa1_2345);
    let qnan = f32::from_bits(0x7fe1_2345);
    let neg_nan = -f32::NAN;
    let pos_nan = f32::NAN;

    // Direct parity with pinned DataFusion across all comparison and distinctness ops.
    let values = [
        None,
        Some(-0.0_f32),
        Some(0.0_f32),
        Some(f32::NEG_INFINITY),
        Some(f32::INFINITY),
        Some(neg_nan),
        Some(pos_nan),
        Some(snan),
        Some(qnan),
    ];
    let ops = [
        Operator::Eq,
        Operator::NotEq,
        Operator::Lt,
        Operator::LtEq,
        Operator::Gt,
        Operator::GtEq,
        Operator::IsDistinctFrom,
        Operator::IsNotDistinctFrom,
    ];
    for a in values {
        for b in values {
            let (lhs, rhs) = (ScalarValue::Float32(a), ScalarValue::Float32(b));
            for op in ops {
                assert_cmp_matches_datafusion(&lhs, &rhs, op);
            }
        }
    }

    // Explicit spot checks for sNaN vs qNaN, signed zeros, and signed NaNs.
    for (lhs, op, rhs, expected) in [
        (snan, Operator::Eq, qnan, VmTriBool::False),
        (snan, Operator::Lt, qnan, VmTriBool::True),
        (snan, Operator::IsDistinctFrom, qnan, VmTriBool::True),
        (snan, Operator::Eq, snan, VmTriBool::True),
        (snan, Operator::IsDistinctFrom, snan, VmTriBool::False),
        (-0.0_f32, Operator::Eq, 0.0_f32, VmTriBool::True),
        (-0.0_f32, Operator::Lt, 0.0_f32, VmTriBool::False),
        (
            -0.0_f32,
            Operator::IsDistinctFrom,
            0.0_f32,
            VmTriBool::False,
        ),
        (neg_nan, Operator::Eq, pos_nan, VmTriBool::False),
        (neg_nan, Operator::Lt, pos_nan, VmTriBool::True),
        (neg_nan, Operator::IsDistinctFrom, pos_nan, VmTriBool::True),
    ] {
        assert_eq!(
            run(&binary_expr(lit(lhs), op, lit(rhs))).result.unwrap(),
            expected,
            "{lhs:?} ({:#010x}) {op} {rhs:?} ({:#010x})",
            lhs.to_bits(),
            rhs.to_bits(),
        );
    }

    // All Float32 value constructors and array reads preserve exact f32 bit patterns.
    let scalar = ScalarValue::Float32(Some(snan));
    let array = Float32Array::from(vec![snan, qnan]);
    for value in [
        Value::scalar(&scalar).unwrap(),
        Value::word(u64::from(snan.to_bits()), VmScalarType::Float32).unwrap(),
        Value::F32(snan).owned().unwrap(),
        Value::F32(snan).cast(VmScalarType::Float32).unwrap(),
        array_value(&array, 0).unwrap(),
    ] {
        let Value::F32(bits) = value else {
            panic!("expected Value::F32, got {value:?}");
        };
        assert_eq!(bits.to_bits(), snan.to_bits());
    }

    // Column reads through Inputs::load preserve Float32 NaN payload ordering.
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Float32, true),
        Field::new("b", DataType::Float32, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float32Array::from(vec![snan])) as ArrayRef,
            Arc::new(Float32Array::from(vec![qnan])) as ArrayRef,
        ],
    )
    .unwrap();
    for (expr, expected) in [
        (col("a").eq(col("b")), VmTriBool::False),
        (col("a").lt(col("b")), VmTriBool::True),
        (
            binary_expr(col("a"), Operator::IsDistinctFrom, col("b")),
            VmTriBool::True,
        ),
    ] {
        let predicate = bound(&expr, &schema);
        assert_eq!(
            eval_batch(&predicate, &batch, 0).unwrap(),
            expected,
            "{expr}"
        );
    }

    // Explicit Float32 -> Float64 cast widens cleanly while unsupported casts reject.
    let cast_expr = Expr::Cast(Cast::new(Box::new(lit(1.5_f32)), DataType::Float64));
    assert_eq!(
        run(&cast_expr.eq(lit(1.5_f64))).result.unwrap(),
        VmTriBool::True
    );
    assert_eq!(
        Value::F32(1.5_f32).cast(VmScalarType::Float64).unwrap(),
        Value::F64(1.5_f64)
    );
    assert_eq!(
        Value::Null.cast(VmScalarType::Float32).unwrap(),
        Value::Null
    );
    assert!(matches!(
        Value::F32(1.5_f32).cast(VmScalarType::Int64),
        Err(VmError::TypeMismatch)
    ));
    assert!(matches!(
        Value::I64(1).cast(VmScalarType::Float32),
        Err(VmError::TypeMismatch)
    ));
}

#[test]
fn is_distinct_from_and_general_coalesce_preserve_nulls_and_short_circuit_errors() {
    use datafusion::logical_expr::Case;

    // IS [NOT] DISTINCT FROM across NULLs, strings, ints, floats (NaN, ±0.0).
    let null_i64 = lit(ScalarValue::Int64(None));
    let null_str = lit(ScalarValue::Utf8(None));
    for (expr, expected) in [
        (
            binary_expr(null_i64.clone(), Operator::IsDistinctFrom, null_i64.clone()),
            VmTriBool::False,
        ),
        (
            binary_expr(
                null_i64.clone(),
                Operator::IsNotDistinctFrom,
                null_i64.clone(),
            ),
            VmTriBool::True,
        ),
        (
            binary_expr(null_i64.clone(), Operator::IsDistinctFrom, lit(5_i64)),
            VmTriBool::True,
        ),
        (
            binary_expr(lit(5_i64), Operator::IsNotDistinctFrom, null_i64.clone()),
            VmTriBool::False,
        ),
        (
            binary_expr(lit("AIR"), Operator::IsDistinctFrom, lit("RAIL")),
            VmTriBool::True,
        ),
        (
            binary_expr(lit("AIR"), Operator::IsNotDistinctFrom, lit("AIR")),
            VmTriBool::True,
        ),
        (
            binary_expr(lit("AIR"), Operator::IsDistinctFrom, null_str),
            VmTriBool::True,
        ),
        (
            binary_expr(lit(f64::NAN), Operator::IsDistinctFrom, lit(f64::NAN)),
            VmTriBool::False,
        ),
        (
            binary_expr(lit(-0.0_f64), Operator::IsNotDistinctFrom, lit(0.0_f64)),
            VmTriBool::True,
        ),
    ] {
        assert_eq!(run(&expr).result.unwrap(), expected, "{expr}");
    }

    // General 2-arg COALESCE lowered as `CASE WHEN x IS NOT NULL THEN x ELSE y END`.
    let case_coalesce = |x: Expr, y: Expr| {
        Expr::Case(Case::new(
            None,
            vec![(Box::new(x.clone().is_not_null()), Box::new(x))],
            Some(Box::new(y)),
        ))
    };
    let fallible_abs = datafusion::functions::math::abs().call(vec![lit(i64::MIN)]);

    // When `left` is non-null, `right` MUST NOT be evaluated (preserves SQL error timing).
    let short_circuited =
        case_coalesce(lit(42_i64), fallible_abs.clone()).eq(lit(42_i64));
    assert_eq!(run(&short_circuited).result.unwrap(), VmTriBool::True);

    // When `left` is NULL, `right` IS evaluated and its overflow surfaces.
    let reached = case_coalesce(null_i64.clone(), fallible_abs).eq(lit(0_i64));
    assert!(matches!(run(&reached).result, Err(VmError::Overflow)));

    // Direct 2-arg ScalarFunction COALESCE also compiles and evaluates.
    let fn_coalesce =
        datafusion::functions::core::coalesce().call(vec![null_i64, lit(50_i64)]);
    assert_eq!(
        run(&fn_coalesce.gt_eq(lit(42_i64))).result.unwrap(),
        VmTriBool::True
    );
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn temporal_interval_overflow_preserves_physical_error()
-> datafusion::common::Result<()> {
    use datafusion::arrow::array::Date32Array;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::{collect, displayable};
    let builder = SessionStateBuilder::new().with_default_features();
    let ctx = crate::new_match_recognize_context(builder)?;
    let max_day = date32_bound(0, i64::from(i32::MAX), true) as i32;
    let d: ArrayRef = Arc::new(Date32Array::from(vec![max_day, max_day]));
    ctx.register_batch("t", RecordBatch::try_from_iter([("d", d)])?)?;
    let expected = ctx
        .sql("SELECT d + INTERVAL '1 day' > d FROM t")
        .await?
        .collect()
        .await
        .unwrap_err();
    let sql = "SELECT * FROM t MATCH_RECOGNIZE (
        ALL ROWS PER MATCH
        PATTERN (A B)
        DEFINE A AS true, B AS B.d <= PREV(B.d) + INTERVAL '1 day'
    )";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let display = displayable(plan.as_ref()).indent(true).to_string();
    assert!(display.contains("DirectPredicateExpr"), "{display}");
    let actual = collect(plan, ctx.task_ctx()).await.unwrap_err();
    assert_eq!(
        actual.find_root().to_string(),
        expected.find_root().to_string()
    );
    Ok(())
}

#[test]
fn direct_sql_like_matches_arrow_kernels_across_ascii_utf8_escapes_and_long_patterns() {
    use datafusion::arrow::compute::{ilike, like};
    use datafusion::logical_expr::expr::Like;

    let haystacks = [
        "",
        "a",
        "aa",
        "abc",
        "ABC",
        "a%b",
        "a_b",
        "a\\b",
        "a\\",
        "a%\\",
        "ab\\c",
        "foo\nbar",
        "foo\0bar",
        "/department/electronics/product/1234",
        "/DEPARTMENT/ELECTRONICS/PRODUCT/1234",
        "café",
        "CAFÉ",
        "cafà",
        "é\\",
        "Straße",
        "STRASSE",
        "Kelvin",
        "kelvin",
        "ſtrong",
        "strong",
        "αβγ",
        "ΑΒΓ",
        "🎉🚀",
        "🎉🎉🚀",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaab",
    ];
    let long_pattern = format!("/department/%/{}/%", "a".repeat(260));
    let patterns = [
        "",
        "%",
        "%%",
        "_",
        "__",
        "a",
        "abc",
        "ABC",
        "a%c",
        "%b%",
        "a\\%b",
        "a\\_b",
        "a\\\\b",
        "a\\",
        "a\\\\",
        "a\\\\%",
        "%\\",
        "foo_bar",
        "foo%bar",
        "/department/%/product/%",
        "%electronics%",
        "/department/%",
        "caf_",
        "caf%",
        "caf\\é",
        "%\\é",
        "é\\",
        "α_γ",
        "🎉_",
        "🎉__",
        "%🚀",
        "%\\🚀",
        "ſ%",
        "s%",
        "K%",
        "k%",
        "%a%a%a%a%b",
        "%a%a%a%a%c",
        long_pattern.as_str(),
    ];

    for &haystack in &haystacks {
        let arr = StringArray::from(vec![haystack]);
        for &pattern in &patterns {
            let pat_scalar = StringArray::new_scalar(pattern);
            for case_insensitive in [false, true] {
                let expected = if case_insensitive {
                    ilike(&arr, &pat_scalar).unwrap().value(0)
                } else {
                    like(&arr, &pat_scalar).unwrap().value(0)
                };
                let actual = eval_like(haystack, pattern, case_insensitive).unwrap();
                assert_eq!(
                    actual, expected,
                    "haystack={haystack:?} pattern={pattern:?} ilike={case_insensitive}"
                );
            }
        }
    }

    // Verify DirectPredicate compilation, negation, NULL propagation, ESCAPE '\',
    // Utf8 -> Utf8View widening casts, and non-backslash escape rejection.
    let make_like = |negated, expr, pattern, escape_char, case_insensitive| {
        Expr::Like(Like::new(
            negated,
            Box::new(expr),
            Box::new(pattern),
            escape_char,
            case_insensitive,
        ))
    };
    let null_str = lit(ScalarValue::Utf8(None));
    let eval_lit = |expr: &Expr| {
        let predicate = bound(expr, &Schema::empty());
        assert!(!predicate.has_direct_readers());
        assert!(!predicate.has_total_register_predicate());
        let mut stats = VmIrEvalStats::default();
        predicate
            .evaluate(
                |s| match s {
                    Source::Const(v) => Ok(v.into_value()),
                    Source::Literal(v) => Value::scalar(v),
                    _ => unreachable!(),
                },
                &mut stats,
            )
            .unwrap()
    };

    for (expr, expected) in [
        (
            make_like(
                false,
                lit("/dept/a/item/1"),
                lit("/dept/%/item/%"),
                None,
                false,
            ),
            VmTriBool::True,
        ),
        (
            make_like(
                true,
                lit("/dept/a/item/1"),
                lit("/dept/%/item/%"),
                None,
                false,
            ),
            VmTriBool::False,
        ),
        (
            make_like(
                false,
                lit("/DEPT/ELECTRONICS/1"),
                lit("%electronics%"),
                Some('\\'),
                true,
            ),
            VmTriBool::True,
        ),
        (
            make_like(
                true,
                lit("/DEPT/ELECTRONICS/1"),
                lit("%books%"),
                Some('\\'),
                true,
            ),
            VmTriBool::True,
        ),
        (
            make_like(false, null_str.clone(), lit("%"), None, false),
            VmTriBool::Unknown,
        ),
        (
            make_like(true, lit("abc"), null_str.clone(), None, false),
            VmTriBool::Unknown,
        ),
        (
            make_like(
                false,
                lit(ScalarValue::Utf8View(Some("hello_world".into()))),
                Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                    Box::new(lit("hello\\_w%")),
                    DataType::Utf8View,
                )),
                Some('\\'),
                false,
            ),
            VmTriBool::True,
        ),
    ] {
        assert_eq!(eval_lit(&expr), expected, "{expr}");
    }

    // Non-backslash escape characters must stay on the PhysicalExpr fallback.
    let bad_escape = make_like(false, lit("a!%"), lit("a!%"), Some('!'), false);
    assert!(compile_direct_predicate(&bad_escape, &VmCompileContext::default()).is_err());

    // Unsafe literal-only patterns (including Cast-wrapped and COALESCE-wrapped
    // patterns) must stay on the PhysicalExpr fallback so NULL haystacks cannot
    // mask Arrow's `op_scalar` `CompiledTooBig` error, and dynamic ILIKE with
    // oversized wildcard-free ASCII patterns must preserve `op_binary` errors.
    let huge_ascii = "a".repeat(300_000);
    assert!(
        eval_like("a", &huge_ascii, true).is_err(),
        "oversized wildcard-free ASCII ILIKE must match Arrow op_binary CompiledTooBig"
    );
    let cast_huge = make_like(
        false,
        lit(ScalarValue::LargeUtf8(None)),
        Expr::Cast(datafusion::logical_expr::expr::Cast::new(
            Box::new(lit(huge_ascii.clone())),
            DataType::LargeUtf8,
        )),
        None,
        true,
    );
    assert!(compile_direct_predicate(&cast_huge, &VmCompileContext::default()).is_err());
    let coalesce_huge = make_like(
        false,
        null_str,
        datafusion::functions::core::coalesce()
            .call(vec![lit(ScalarValue::Utf8(None)), lit(huge_ascii)]),
        None,
        true,
    );
    assert!(
        compile_direct_predicate(&coalesce_huge, &VmCompileContext::default()).is_err()
    );
}

#[test]
fn fused_f64_casts_and_temporal_intervals_run_on_primitive_direct_path() {
    use super::super::vm_scratch::{bind_state_cells, source_tests::bind_navigation};
    use crate::core::vm::{
        AggregateLayout, AggregateValueSource, NavigationLocation, RegisterLayout,
    };
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::predicate_test_helper::compile;
    use crate::execution::storage::collection::BatchCollection;
    use datafusion::arrow::datatypes::{Field, IntervalDayTime};
    use datafusion::logical_expr::expr::Cast;

    let cast_f64 = |e: Expr| Expr::Cast(Cast::new(Box::new(e), DataType::Float64));

    // 1. Decimal128 column + CandidateStart + RegisterD128 + Navigation + Decimal literal
    //    all fuse to `primitive_direct == true` and agree with `Inputs::load` across
    //    fast-path (|raw| <= 2^53), slow-path (|raw| > 2^53), NULL, and cross-batch
    //    `NO_NULLS = true` current + nullable `candidate_start`.
    let dec_ty = DataType::Decimal128(38, 2);
    let schema = Arc::new(Schema::new(vec![Field::new("d", dec_ty.clone(), true)]));
    let aggs = vec![
        AggregateLayout {
            value_source: AggregateValueSource::CandidateStart { column: "d".into() },
            ..Default::default()
        },
        AggregateLayout {
            value_source: AggregateValueSource::RegisterD128 { slot: 0 },
            ..Default::default()
        },
    ];
    let layout = RegisterLayout::builder(2, aggs).try_build().unwrap();
    let (mut cells, _) =
        bind_state_cells(&schema, &layout, &[dec_ty.clone(), dec_ty.clone()]).unwrap();
    let (nav_cell, nav_layout, nav_writer) = bind_navigation(
        dec_ty.clone(),
        NavigationLocation::Last(0),
        NavigationValueDomain::Decimal128,
        Some(ScalarValue::Decimal128(Some(500), 38, 2)),
        None,
    )
    .unwrap();
    cells.push(nav_cell);

    let vm_dec = VmScalarType::Decimal128 {
        precision: 38,
        scale: 2,
    };
    let dec_lit = lit(ScalarValue::Decimal128(Some(100), 38, 2)); // 1.00
    let expr = (cast_f64(col("d")) + cast_f64(col("__mr_managed_agg_1")))
        .gt_eq(cast_f64(col("__mr_managed_agg_2")) + cast_f64(dec_lit))
        .and(cast_f64(col("__mr_managed_agg_0")).is_not_null());
    let plan = compile(expr, &[vm_dec, vm_dec, vm_dec], vec![("d", vm_dec)]);
    let pred = BoundPredicate::bind_direct_predicate(
        &schema,
        &cells,
        &ResolvedRowBindings::default(),
        &plan,
    )
    .unwrap();
    assert!(pred.primitive_direct);
    assert!(
        pred.sources
            .iter()
            .any(|s| matches!(s, Source::ColumnAsF64(0)))
    );
    assert!(
        pred.sources
            .iter()
            .filter(|s| matches!(s, Source::ManagedAsF64(..)))
            .count()
            == 3
    );

    let big = (1_i128 << 53) + 17;
    let non_null_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(
            Decimal128Array::from(vec![Some(1234), Some(-big), Some(big)])
                .with_precision_and_scale(38, 2)
                .unwrap(),
        )],
    )
    .unwrap();
    let nullable_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(
            Decimal128Array::from(vec![None, Some(250)])
                .with_precision_and_scale(38, 2)
                .unwrap(),
        )],
    )
    .unwrap();
    let memory = new_unbounded_state_memory();
    let mut coll =
        BatchCollection::try_new(vec![nullable_batch, non_null_batch], schema).unwrap();
    assert!(
        coll.bind_input_chunk(0, &[0], &memory, &mut |_| Ok(()))
            .unwrap()
    );
    assert!(
        coll.bind_input_chunk(1, &[0], &memory, &mut |_| Ok(()))
            .unwrap()
    );
    assert!(!coll.bound_batch(0).unwrap().all_bound_non_null());
    assert!(coll.bound_batch(1).unwrap().all_bound_non_null());

    let reg_sum = big;
    let registers = [reg_sum as u64, (reg_sum >> 64) as u64];
    let mut nav_words = vec![0; nav_layout.frame_words()];
    for nav_state in [0_u8, 1, 2] {
        if nav_state == 1 {
            nav_layout
                .view_mut(&mut nav_words)
                .unwrap()
                .apply_update(nav_writer, [0, 0], true)
                .unwrap();
        } else if nav_state == 2 {
            let v: i128 = 1000;
            nav_layout
                .view_mut(&mut nav_words)
                .unwrap()
                .apply_update(nav_writer, [v as u64, (v >> 64) as u64], false)
                .unwrap();
        }
        let nav = nav_layout.view(&nav_words).unwrap();
        for start_row in 0..2 {
            for cur_row in 0..3 {
                let row = DirectRow {
                    current: coll.bound_row(1, cur_row),
                    candidate_start: coll.bound_row(0, start_row),
                    sequence: 1,
                    match_number: 1,
                };
                let inputs = Inputs {
                    row,
                    registers: &registers,
                    nav,
                    candidate: None,
                    batch: None,
                    aggregates: &[],
                    symbols: &[],
                };
                let expected = pred
                    .evaluate(|s| inputs.load(s), &mut VmIrEvalStats::default())
                    .unwrap()
                    == VmTriBool::True;
                assert_eq!(
                    pred.evaluate_direct_row::<false>(row, &registers, nav),
                    Some(expected),
                    "NO_NULLS=false mismatch: nav={nav_state} start={start_row} cur={cur_row}"
                );
                // Current batch (1) is non-null while candidate_start batch (0) has NULL at row 0.
                assert_eq!(
                    pred.evaluate_direct_row::<true>(row, &registers, nav),
                    Some(expected),
                    "NO_NULLS=true mismatch: nav={nav_state} start={start_row} cur={cur_row}"
                );
            }
        }
    }

    // 2. Date32 + Interval promotes to `primitive_direct == true` and still returns
    //    `None` on calendar overflow so Lane replays the physical evaluator.
    let date_schema =
        Arc::new(Schema::new(vec![Field::new("dt", DataType::Date32, false)]));
    let interval = lit(ScalarValue::IntervalDayTime(Some(IntervalDayTime::new(
        14, 0,
    ))));
    let date_pred = bound(
        &binary_expr(col("dt"), Operator::Plus, interval).gt(col("dt")),
        &date_schema,
    );
    assert!(date_pred.primitive_direct);
    let max_day = date32_bound(0, i64::from(i32::MAX), true) as i32;
    let date_batch = RecordBatch::try_new(
        Arc::clone(&date_schema),
        vec![Arc::new(Date32Array::from(vec![19_000, max_day]))],
    )
    .unwrap();
    let mut date_coll = BatchCollection::try_new(vec![date_batch], date_schema).unwrap();
    assert!(
        date_coll
            .bind_input_chunk(0, &[0], &memory, &mut |_| Ok(()))
            .unwrap()
    );
    let ok_row = DirectRow {
        current: date_coll.bound_row(0, 0),
        candidate_start: None,
        sequence: 1,
        match_number: 1,
    };
    let overflow_row = DirectRow {
        current: date_coll.bound_row(0, 1),
        candidate_start: None,
        sequence: 1,
        match_number: 1,
    };
    assert_eq!(
        date_pred.evaluate_direct_row::<true>(ok_row, &[], NavigationReadView::Empty),
        Some(true)
    );
    assert_eq!(
        date_pred.evaluate_direct_row::<true>(
            overflow_row,
            &[],
            NavigationReadView::Empty
        ),
        None
    );
}
