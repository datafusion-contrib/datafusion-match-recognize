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
    let plan = compile_direct_predicate(&expr, &VmCompileContext::default()).unwrap();
    assert_eq!(plan.value_slots(), 2);
    for (limits, error) in [
        (
            PredicateProgramLimits {
                max_operations: 5,
                max_eval_stack: 64,
            },
            VmCompileError::ProgramTooLarge,
        ),
        (
            PredicateProgramLimits {
                max_operations: 768,
                max_eval_stack: 1,
            },
            VmCompileError::StackDepthExceeded,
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
    let context = VmCompileContext::try_new(
        vec![],
        vec![],
        VmCompileLimits {
            max_ir_nodes: 4,
            max_constants: 256,
        },
    )
    .unwrap();
    assert_eq!(
        compile_direct_predicate(&expr, &context),
        Err(VmCompileError::ExpressionTooLarge)
    );
    let missing =
        compile_direct_predicate(&col("absent").is_null(), &VmCompileContext::default());
    assert_eq!(missing, Err(VmCompileError::BindingFailure));
}

fn support_context(
    managed_columns: Vec<VmManagedPredicateColumn>,
    input_columns: Vec<VmPredicateInputColumn>,
) -> VmCompileContext {
    VmCompileContext::try_new(managed_columns, input_columns, Default::default()).unwrap()
}

fn managed_col(name: &str, ty: Option<VmScalarType>) -> VmManagedPredicateColumn {
    VmManagedPredicateColumn::new(0, name.to_string(), ty)
}

fn row_col(name: &str, ty: Option<VmType>) -> VmPredicateInputColumn {
    VmPredicateInputColumn::new(name.to_string(), ty, VmPredicateInputRole::RowValue)
}

fn direct_prev(column_name: &str, classifier_name: &str) -> Expr {
    let args = vec![
        col(column_name),
        lit(ScalarValue::UInt64(Some(1))),
        lit(ScalarValue::Null),
        crate::planning::logical::is_matched_expr(),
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
    let context = support_context(
        vec![managed_col("__mr_managed_agg_0", None)],
        vec![row_col("x", Some(VmType::nullable(VmScalarType::Int64)))],
    );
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
    let context = support_context(
        vec![managed_col("__mr_managed_agg_0", Some(decimal_scalar))],
        vec![row_col(
            "l_quantity",
            Some(VmType::nullable(decimal_scalar)),
        )],
    );
    let diff = col("l_quantity") - col("__mr_managed_agg_0");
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
        let ty = vm_type_from_data_type(&threshold.data_type(), true);
        assert_eq!(ty.is_some(), should_compile);
        let context = support_context(
            vec![managed_col("managed", ty.map(|ty| ty.scalar))],
            vec![
                row_col("x", ty),
                VmPredicateInputColumn::new(
                    "__mr_classifier_a".to_string(),
                    Some(VmType::nullable(VmScalarType::Bool)),
                    VmPredicateInputRole::Classifier,
                ),
            ],
        );
        let threshold = lit(threshold);
        let result =
            compile_direct_predicate(&col("managed").eq(threshold.clone()), &context);
        assert_eq!(result.is_ok(), should_compile);
        let direct = direct_prev("x", "__mr_classifier_a").eq(threshold);
        assert!(compile_direct_predicate(&direct, &context).is_err());
    }
}
