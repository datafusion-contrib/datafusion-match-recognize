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
use datafusion::arrow::datatypes::DataType;
use datafusion::common::ScalarValue;
use datafusion::logical_expr::expr::WindowFunction;
use datafusion::logical_expr::{Expr, WindowFunctionDefinition, col, lit};

#[test]
fn row_columns_are_numbered_in_first_use_order_per_predicate() {
    use datafusion::arrow::datatypes::{Field, Schema};

    let schema = Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("y", DataType::Int64, false),
    ]);
    let context = VmCompileContext::from_fields(schema.fields());
    let expr = col("y").gt(col("x")).and(col("y").gt(lit(0_i64)));
    let first = compile_direct_predicate(&expr, &context).unwrap();
    assert_eq!(first.row_columns(), ["y", "x"]);
    let second = compile_direct_predicate(&col("x").is_null(), &context).unwrap();
    assert_eq!(second.row_columns(), ["x"]);
}

#[test]
fn unsupported_domains_and_operations_fall_back_as_whole_expressions() {
    let decimal = lit(ScalarValue::Decimal128(Some(100), 10, 2));
    let wide_decimal = lit(ScalarValue::Decimal128(Some(1_000_000), 30, 20));
    for expr in [
        (lit(1_i64) / lit(0_i64)).is_null(),
        (lit(1_i64) % lit(2_i64)).is_null(),
        (lit(1_f32) + lit(2_f32)).is_null(),
        (decimal.clone() / decimal.clone()).is_null(),
        (wide_decimal.clone() * wide_decimal).is_null(),
        decimal.clone().eq(lit(1_i64)),
        lit(ScalarValue::Decimal256(
            Some(datafusion::arrow::datatypes::i256::ONE),
            40,
            0,
        ))
        .is_null(),
        lit(ScalarValue::FixedSizeBinary(1, Some(vec![1]))).is_null(),
        lit(1_i64).between(lit(0_i64), lit(2_i64)),
        lit(1_i64).in_list(vec![lit(1_i64)], false),
    ] {
        assert!(
            compile_direct_predicate(&expr, &VmCompileContext::default()).is_err(),
            "{expr}"
        );
        assert!(
            compile_direct_predicate(&lit(false).and(expr), &VmCompileContext::default())
                .is_err()
        );
    }
    let cast = Expr::Cast(datafusion::logical_expr::expr::Cast::new(
        Box::new(decimal),
        DataType::Decimal128(10, 1),
    ));
    assert!(
        compile_direct_predicate(&cast.is_null(), &VmCompileContext::default()).is_err()
    );
}
#[test]
fn budgets_bound_source_nodes_and_live_stack_without_reordering() {
    let expr = (lit(1_i64) - lit(2_i64)).gt(lit(0_i64));
    compile_direct_predicate(&expr, &VmCompileContext::default()).unwrap();
    for (limits, error) in [
        (
            PredicateProgramLimits {
                max_operations: 5,
                ..PredicateProgramLimits::MAX
            },
            VmCompileError::ProgramTooLarge,
        ),
        (
            PredicateProgramLimits {
                max_eval_stack: 1,
                ..PredicateProgramLimits::MAX
            },
            VmCompileError::StackDepthExceeded,
        ),
        (
            PredicateProgramLimits {
                max_ir_nodes: 4,
                ..PredicateProgramLimits::MAX
            },
            VmCompileError::ExpressionTooLarge,
        ),
    ] {
        assert_eq!(
            compile_direct_predicate(
                &expr,
                &VmCompileContext::default().with_program_limits(limits)
            ),
            Err(error)
        );
    }
    let missing =
        compile_direct_predicate(&col("absent").is_null(), &VmCompileContext::default());
    assert_eq!(missing, Err(VmCompileError::BindingFailure));
}

fn support_context(ty: Option<VmScalarType>) -> VmCompileContext {
    let mut context = VmCompileContext::default();
    let managed = ty.map(|ty| VmSourceRef::ManagedSlot { slot_idx: 0, ty });
    context.columns.insert(
        "__mr_managed_agg_0".into(),
        managed.map_or(VmColumn::Unsupported, VmColumn::Bound),
    );
    context
        .columns
        .insert("x".into(), ty.map_or(VmColumn::Unsupported, VmColumn::Row));
    context
        .columns
        .insert("__mr_classifier_a".into(), VmColumn::Unsupported);
    context
}

fn direct_prev(column_name: &str, classifier_name: &str) -> Expr {
    let args = vec![
        col(column_name),
        lit(ScalarValue::UInt64(Some(1))),
        lit(ScalarValue::Null),
        col(classifier_name),
    ];
    Expr::WindowFunction(Box::new(WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(
            crate::functions::udaf::mr_prev_udaf(),
        ),
        params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
            &[],
            args,
        ),
    }))
}

#[test]
fn missing_managed_placeholder_reports_unsupported_source_domain() {
    let context = support_context(None);
    let error =
        compile_direct_predicate(&col("__mr_managed_agg_0").gt(lit(0_i64)), &context)
            .unwrap_err();
    assert_eq!(error, VmCompileError::UnsupportedSourceDomain);
}

#[test]
fn compile_predicate_accepts_q16_decimal_subtraction() {
    let decimal_scalar = VmScalarType::Decimal128 {
        precision: 15,
        scale: 2,
    };
    let context = support_context(Some(decimal_scalar));
    let diff = col("x") - col("__mr_managed_agg_0");
    let limit = lit(ScalarValue::Decimal128(Some(200), 16, 2));
    let abs_expr = datafusion::functions::math::abs()
        .call(vec![diff.clone()])
        .lt_eq(limit.clone());

    assert!(compile_direct_predicate(&abs_expr, &context).is_ok());
    assert!(compile_direct_predicate(&diff.lt_eq(limit), &context).is_ok());
}

#[test]
fn managed_values_compile_while_raw_navigation_calls_fall_back() {
    for (threshold, should_compile) in [
        (
            ScalarValue::Decimal256(
                Some(datafusion::arrow::datatypes::i256::from_i128(0)),
                50,
                2,
            ),
            false,
        ),
        (
            ScalarValue::FixedSizeBinary(4, Some(vec![1, 2, 3, 4])),
            false,
        ),
        (ScalarValue::Utf8(Some("anchor".into())), true),
        (ScalarValue::LargeUtf8(Some("anchor".into())), true),
        (ScalarValue::Utf8View(Some("anchor".into())), true),
    ] {
        let ty = vm_scalar_type_from_data_type(&threshold.data_type());
        assert_eq!(ty.is_some(), should_compile);
        let context = support_context(ty);
        let threshold = lit(threshold);
        let result = compile_direct_predicate(
            &col("__mr_managed_agg_0").eq(threshold.clone()),
            &context,
        );
        assert_eq!(result.is_ok(), should_compile);
        let direct = direct_prev("x", "__mr_classifier_a").eq(threshold);
        assert!(compile_direct_predicate(&direct, &context).is_err());
    }
}

#[test]
fn coalesce_columnar_kind_guards_negation_and_like() {
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::logical_expr::expr::{Case, Like};

    let schema = Schema::new(vec![
        Field::new("x", DataType::Int8, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("pat", DataType::Utf8, true),
    ]);
    let context = VmCompileContext::from_fields(schema.fields());
    let case_coalesce = |first: Expr, second: Expr| {
        Expr::Case(Case::new(
            None,
            vec![(Box::new(first.clone().is_not_null()), Box::new(first))],
            Some(Box::new(second)),
        ))
    };

    for dynamic in [
        (-datafusion::functions::core::coalesce().call(vec![col("x"), lit(-128_i8)]))
            .lt(lit(0_i8)),
        (-case_coalesce(col("x"), lit(-128_i8))).lt(lit(0_i8)),
        (-case_coalesce(lit(-128_i8), lit(ScalarValue::Int8(None)))).lt(lit(0_i8)),
        Expr::Like(Like::new(
            false,
            Box::new(col("s")),
            Box::new(case_coalesce(col("pat"), lit("a%"))),
            None,
            false,
        )),
    ] {
        assert_eq!(
            compile_direct_predicate(&dynamic, &context),
            Err(VmCompileError::EmissionFailure),
            "{dynamic}"
        );
    }

    // Unsimplified ScalarOrScalar CASE always returns Array, so negation wraps.
    let plan = compile_direct_predicate(
        &(-case_coalesce(lit(-128_i8), lit(0_i8))).lt(lit(0_i8)),
        &context,
    )
    .unwrap();
    assert!(plan.nodes().iter().any(|n| matches!(
        n,
        PredicateNode::Unary {
            op: VmUnaryOp::Neg,
            ..
        }
    )));
    assert!(!plan.nodes().iter().any(|n| matches!(
        n,
        PredicateNode::Unary {
            op: VmUnaryOp::CheckedNeg,
            ..
        }
    )));
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn negated_coalesce_null_fallback_preserves_physical_overflow()
-> datafusion::common::Result<()> {
    use datafusion::arrow::array::{ArrayRef, Int8Array, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::SessionStateBuilder;
    use std::sync::Arc;

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    ctx.register_batch(
        "t",
        RecordBatch::try_from_iter([
            ("ord", Arc::new(Int32Array::from(vec![1])) as ArrayRef),
            ("x", Arc::new(Int8Array::from(vec![None])) as ArrayRef),
        ])?,
    )?;
    let expected = ctx
        .sql("SELECT -COALESCE(x, CAST(-128 AS TINYINT)) < 0 FROM t")
        .await?
        .collect()
        .await
        .unwrap_err();
    let actual = ctx
        .sql(
            "SELECT ord FROM t MATCH_RECOGNIZE (
                ORDER BY ord ALL ROWS PER MATCH PATTERN (A)
                DEFINE A AS -COALESCE(x, CAST(-128 AS TINYINT)) < 0
            )",
        )
        .await?
        .collect()
        .await
        .unwrap_err();
    assert_eq!(
        actual.find_root().strip_backtrace(),
        expected.find_root().strip_backtrace()
    );
    Ok(())
}
