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

//! DataFusion `WindowUDF` implementation shared by the four navigation functions.
//!
//! Public factories choose `FIRST`, `LAST`, `PREV`, or `NEXT` through
//! [`NavigationKind`]. The implementation supplies the common signature, return field,
//! documentation, and evaluator construction required by DataFusion. The
//! evaluator modules implement the actual row lookup.

use std::hash::{Hash, Hasher};
use std::sync::LazyLock;

use datafusion::arrow::datatypes::{DataType, FieldRef};
use datafusion::logical_expr::{
    Documentation, PartitionEvaluator, Signature, TypeSignature, Volatility,
    WindowUDFImpl,
};
use datafusion_common::plan_err;
use datafusion_functions_window_common::field::WindowUDFFieldArgs;
use datafusion_functions_window_common::partition::PartitionEvaluatorArgs;

use crate::functions::navigation_common::{
    LogicalAnchor, NavigationKind, coerce_shift_navigation_types,
    extract_bool_from_exprs, extract_default_from_exprs,
    extract_logical_offset_from_exprs, extract_offset_from_exprs,
    navigation_return_field,
};

use super::evaluators::{MatchRecognizeEdgeEvaluator, MatchRecognizeShiftEvaluator};

fn build_edge_documentation(
    description: &'static str,
    syntax: &'static str,
) -> Documentation {
    Documentation::builder(
        datafusion::logical_expr::window_doc_sections::DOC_SECTION_ANALYTICAL,
        description,
        syntax,
    )
    .with_argument("expression", "Expression to operate on")
    .with_argument(
        "classifier_mask",
        "Optional Boolean. Restrict to rows matching the symbol.",
    )
    .build()
}

fn build_shift_documentation(
    description: &'static str,
    syntax: &'static str,
    offset_help: &'static str,
) -> Documentation {
    Documentation::builder(
        datafusion::logical_expr::window_doc_sections::DOC_SECTION_ANALYTICAL,
        description,
        syntax,
    )
    .with_argument("expression", "Expression to operate on")
    .with_argument("offset", offset_help)
    .with_argument("default", "Default value if offset is out of bounds")
    .with_argument(
        "classifier_mask",
        "Optional Boolean mask selecting anchor rows; the offset still counts physical rows.",
    )
    .build()
}

fn documentation(kind: NavigationKind) -> &'static Documentation {
    match kind {
        NavigationKind::First => {
            static DOC: LazyLock<Documentation> = LazyLock::new(|| {
                build_edge_documentation(
                    "Returns the first value in a MATCH_RECOGNIZE pattern match. This function can only be used within MATCH_RECOGNIZE clauses.",
                    "first(expression[, classifier_mask])",
                )
            });
            &DOC
        }
        NavigationKind::Last => {
            static DOC: LazyLock<Documentation> = LazyLock::new(|| {
                build_edge_documentation(
                    "Returns the last value in a MATCH_RECOGNIZE pattern match. This function can only be used within MATCH_RECOGNIZE clauses.",
                    "last(expression[, classifier_mask])",
                )
            });
            &DOC
        }
        NavigationKind::Prev => {
            static DOC: LazyLock<Documentation> = LazyLock::new(|| {
                build_shift_documentation(
                    "Returns a value from a previous row in a MATCH_RECOGNIZE pattern match. This function can only be used within MATCH_RECOGNIZE clauses.",
                    "prev(expression[, offset[, default[, classifier_mask]]])",
                    "Non-negative integer. Number of rows to look back. Defaults to 1.",
                )
            });
            &DOC
        }
        NavigationKind::Next => {
            static DOC: LazyLock<Documentation> = LazyLock::new(|| {
                build_shift_documentation(
                    "Returns a value from a following row in a MATCH_RECOGNIZE pattern match. This function can only be used within MATCH_RECOGNIZE clauses.",
                    "next(expression[, offset[, default[, classifier_mask]]])",
                    "Non-negative integer. Number of rows to look ahead. Defaults to 1.",
                )
            });
            &DOC
        }
    }
}

/// DataFusion `WindowUDF` selected by the four public singleton factories.
#[derive(Debug)]
pub(crate) struct NavigationWindowUdf {
    signature: Signature,
    kind: NavigationKind,
}

impl NavigationWindowUdf {
    pub(crate) fn new(kind: NavigationKind) -> Self {
        let signature = if kind.is_edge() {
            Signature::one_of(
                vec![
                    TypeSignature::Any(1),
                    TypeSignature::Any(2),
                    TypeSignature::Any(3),
                ],
                Volatility::Immutable,
            )
        } else {
            Signature::user_defined(Volatility::Immutable)
        };
        Self { signature, kind }
    }
}

impl PartialEq for NavigationWindowUdf {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
    }
}

impl Eq for NavigationWindowUdf {}

impl Hash for NavigationWindowUdf {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
    }
}

impl WindowUDFImpl for NavigationWindowUdf {
    fn name(&self) -> &str {
        self.kind.window_name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn partition_evaluator(
        &self,
        partition_evaluator_args: PartitionEvaluatorArgs,
    ) -> datafusion_common::Result<Box<dyn PartitionEvaluator>> {
        let exprs = partition_evaluator_args.input_exprs();
        if self.kind.is_edge() {
            let (mask_provided, offset) = match exprs.len() {
                1 => (false, 0),
                2 => (true, 0),
                3 => (true, extract_logical_offset_from_exprs(exprs, 1)?),
                actual => {
                    return plan_err!(
                        "MATCH_RECOGNIZE {} window function expects 1, 2, or 3 arguments, got {actual}",
                        self.kind.window_name()
                    );
                }
            };
            return Ok(Box::new(MatchRecognizeEdgeEvaluator::new(
                mask_provided,
                offset,
                self.kind,
                partition_evaluator_args.input_fields()[0].data_type(),
            )));
        }

        let (mask_provided, anchor) = match exprs.len() {
            3 => (false, LogicalAnchor::Last(0)),
            4 => (true, LogicalAnchor::Last(0)),
            6 => {
                let is_first = extract_bool_from_exprs(exprs, 3)?;
                let logical_offset = extract_logical_offset_from_exprs(exprs, 4)?;
                let anchor = if is_first {
                    LogicalAnchor::First(logical_offset)
                } else {
                    LogicalAnchor::Last(logical_offset)
                };
                (true, anchor)
            }
            actual => {
                return plan_err!(
                    "MATCH_RECOGNIZE {} window function expects 3, 4, or 6 arguments, got {actual}",
                    self.kind.window_name()
                );
            }
        };
        Ok(Box::new(MatchRecognizeShiftEvaluator::new(
            mask_provided,
            anchor,
            extract_offset_from_exprs(exprs, 1)?,
            extract_default_from_exprs(exprs, 2)?,
            self.kind,
            partition_evaluator_args.input_fields()[0].data_type(),
        )))
    }

    fn coerce_types(
        &self,
        arg_types: &[DataType],
    ) -> datafusion_common::Result<Vec<DataType>> {
        if self.kind.is_edge() {
            if !matches!(arg_types.len(), 1..=3) {
                return plan_err!(
                    "MATCH_RECOGNIZE {} window function expects 1, 2, or 3 arguments, got {}",
                    self.kind.window_name(),
                    arg_types.len()
                );
            }
            return Ok(arg_types.to_vec());
        }
        if !matches!(arg_types.len(), 3 | 4 | 6) {
            return plan_err!(
                "MATCH_RECOGNIZE {} window function expects 3, 4, or 6 arguments, got {}",
                self.kind.window_name(),
                arg_types.len()
            );
        }
        Ok(coerce_shift_navigation_types(arg_types))
    }

    fn field(
        &self,
        field_args: WindowUDFFieldArgs,
    ) -> datafusion_common::Result<FieldRef> {
        Ok(navigation_return_field(
            self.kind,
            field_args.input_fields(),
            field_args.name(),
        ))
    }

    fn documentation(&self) -> Option<&Documentation> {
        Some(documentation(self.kind))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
    use datafusion::physical_expr::{PhysicalExpr, expressions::Literal};
    use datafusion_common::ScalarValue;
    use datafusion_functions_window_common::field::WindowUDFFieldArgs;
    use datafusion_functions_window_common::partition::PartitionEvaluatorArgs;

    #[test]
    fn dictionary_input_fields_disable_bounded_evaluators() {
        let scalar = ScalarValue::Dictionary(
            Box::new(DataType::Int8),
            Box::new(ScalarValue::Utf8(Some("same".to_string()))),
        );
        for udf in [
            crate::functions::udwf::mr_first_udwf(),
            crate::functions::udwf::mr_last_udwf(),
            crate::functions::udwf::mr_prev_udwf(),
            crate::functions::udwf::mr_next_udwf(),
        ] {
            let mut scalars = vec![scalar.clone()];
            if matches!(udf.name(), "prev" | "next") {
                scalars.extend([ScalarValue::Int64(Some(1)), ScalarValue::Null]);
            }
            let fields: Vec<FieldRef> = scalars
                .iter()
                .map(|value| Arc::new(Field::new("arg", value.data_type(), true)))
                .collect();
            let args: Vec<Arc<dyn PhysicalExpr>> = scalars
                .into_iter()
                .map(|value| Arc::new(Literal::new(value)) as Arc<dyn PhysicalExpr>)
                .collect();
            let evaluator = udf
                .partition_evaluator_factory(PartitionEvaluatorArgs::new(
                    &args, &fields, false, false,
                ))
                .unwrap();
            assert!(!evaluator.supports_bounded_execution());
        }
    }

    #[test]
    fn field_preserves_first_input_metadata_and_nullability() {
        let value_metadata = HashMap::from([
            ("unit".to_string(), "usd".to_string()),
            ("source".to_string(), "tape".to_string()),
        ]);
        let default_metadata = HashMap::from([("unit".to_string(), "eur".to_string())]);
        let value_field: FieldRef = Arc::new(
            Field::new("price", DataType::Int32, false)
                .with_metadata(value_metadata.clone()),
        );
        let offset_field: FieldRef =
            Arc::new(Field::new("offset", DataType::Int64, false));
        let default_field: FieldRef = Arc::new(
            Field::new("default", DataType::Int32, true).with_metadata(default_metadata),
        );
        let mask_field: FieldRef = Arc::new(Field::new("mask", DataType::Boolean, false));

        for (udf, input_fields) in [
            (
                crate::functions::udwf::mr_first_udwf(),
                vec![Arc::clone(&value_field), Arc::clone(&mask_field)],
            ),
            (
                crate::functions::udwf::mr_last_udwf(),
                vec![Arc::clone(&value_field), Arc::clone(&mask_field)],
            ),
            (
                crate::functions::udwf::mr_prev_udwf(),
                vec![
                    Arc::clone(&value_field),
                    Arc::clone(&offset_field),
                    Arc::clone(&default_field),
                    Arc::clone(&mask_field),
                ],
            ),
            (
                crate::functions::udwf::mr_next_udwf(),
                vec![
                    Arc::clone(&value_field),
                    Arc::clone(&offset_field),
                    Arc::clone(&default_field),
                    Arc::clone(&mask_field),
                ],
            ),
        ] {
            let return_field = udf
                .field(WindowUDFFieldArgs::new(&input_fields, "nav_out"))
                .unwrap();
            assert_eq!(return_field.name(), "nav_out");
            assert_eq!(return_field.data_type(), &DataType::Int32);
            assert!(return_field.is_nullable());
            assert_eq!(return_field.metadata(), &value_metadata);

            let empty_field = udf
                .field(WindowUDFFieldArgs::new(&[], "empty_out"))
                .unwrap();
            assert_eq!(empty_field.name(), "empty_out");
            assert_eq!(empty_field.data_type(), &DataType::Null);
            assert!(empty_field.is_nullable());
            assert!(empty_field.metadata().is_empty());
        }
    }

    #[test]
    fn shift_factories_check_platform_offsets() {
        for udf in [
            crate::functions::udwf::mr_prev_udwf(),
            crate::functions::udwf::mr_next_udwf(),
        ] {
            for offset in [
                -1,
                0,
                1,
                i64::from(u32::MAX),
                i64::from(u32::MAX) + 1,
                i64::MAX,
            ] {
                let args: Vec<Arc<dyn PhysicalExpr>> = [7, offset, -1]
                    .into_iter()
                    .map(|value| {
                        Arc::new(Literal::new(ScalarValue::Int64(Some(value))))
                            as Arc<dyn PhysicalExpr>
                    })
                    .collect();
                let fields: Vec<FieldRef> = (0..3)
                    .map(|index| {
                        Arc::new(Field::new(
                            format!("arg{index}"),
                            DataType::Int64,
                            false,
                        ))
                    })
                    .collect();
                let evaluator = udf.partition_evaluator_factory(
                    PartitionEvaluatorArgs::new(&args, &fields, false, false),
                );
                if offset < 0 {
                    let error = evaluator.unwrap_err();
                    assert!(error.to_string().contains("offset must be non-negative"));
                } else if usize::try_from(offset).is_err() {
                    let error = evaluator.unwrap_err();
                    assert!(error.to_string().contains("cannot be represented as usize"));
                } else {
                    let mut evaluator = evaluator.unwrap();
                    let values: Vec<ArrayRef> = [7, offset, -1]
                        .into_iter()
                        .map(|value| Arc::new(Int64Array::from(vec![value])) as ArrayRef)
                        .collect();
                    let result = evaluator.evaluate_all(&values, 1).unwrap();
                    let result = result.as_any().downcast_ref::<Int64Array>().unwrap();
                    assert_eq!(result.value(0), if offset == 0 { 7 } else { -1 });
                }
            }
        }
    }

    #[test]
    fn shift_udwf_coerces_null_value_to_default_type_and_preserves_non_null_types() {
        use datafusion::logical_expr::type_coercion::functions::fields_with_udf;
        use datafusion_common::DataFusionError;

        let make_shift_fields = |val: Field,
                                 def: DataType,
                                 arity: usize|
         -> Vec<FieldRef> {
            let mut fields: Vec<FieldRef> = vec![
                Arc::new(val),
                Arc::new(Field::new("offset", DataType::UInt64, false)),
                Arc::new(Field::new("default", def, true)),
            ];
            match arity {
                3 => {}
                4 => fields.push(Arc::new(Field::new("mask", DataType::Boolean, false))),
                6 => {
                    fields.push(Arc::new(Field::new(
                        "is_first",
                        DataType::Boolean,
                        false,
                    )));
                    fields.push(Arc::new(Field::new("lo", DataType::UInt64, false)));
                    fields.push(Arc::new(Field::new("mask", DataType::Boolean, false)));
                }
                _ => unreachable!(),
            }
            fields
        };

        for udf in [
            crate::functions::udwf::mr_prev_udwf(),
            crate::functions::udwf::mr_next_udwf(),
        ] {
            for arity in [3usize, 4, 6] {
                // Untyped NULL value with concrete default refines arg 0 and field().
                let null_val_fields = make_shift_fields(
                    Field::new("val", DataType::Null, true),
                    DataType::Int64,
                    arity,
                );
                let null_val_types: Vec<DataType> = null_val_fields
                    .iter()
                    .map(|field| field.data_type().clone())
                    .collect();
                let mut expected_coerced = null_val_types.clone();
                expected_coerced[0] = DataType::Int64;
                assert_eq!(
                    udf.coerce_types(&null_val_types).unwrap(),
                    expected_coerced,
                    "{} arity={arity}",
                    udf.name()
                );
                let coerced_fields =
                    fields_with_udf(&null_val_fields, udf.as_ref()).unwrap();
                assert_eq!(coerced_fields[0].data_type(), &DataType::Int64);
                assert_eq!(coerced_fields[2].data_type(), &DataType::Int64);
                let return_field = udf
                    .field(WindowUDFFieldArgs::new(&null_val_fields, "nav_out"))
                    .unwrap();
                assert_eq!(return_field.name(), "nav_out");
                assert_eq!(return_field.data_type(), &DataType::Int64);
                assert!(return_field.is_nullable());

                // Both value and default NULL remain DataType::Null cleanly.
                let all_null_fields = make_shift_fields(
                    Field::new("val", DataType::Null, true),
                    DataType::Null,
                    arity,
                );
                let coerced_all_null =
                    fields_with_udf(&all_null_fields, udf.as_ref()).unwrap();
                assert_eq!(coerced_all_null[0].data_type(), &DataType::Null);
                assert_eq!(
                    udf.field(WindowUDFFieldArgs::new(&all_null_fields, "nav_out"))
                        .unwrap()
                        .data_type(),
                    &DataType::Null
                );

                // Non-Null value keeps exact type (no widening) and preserves Arrow metadata.
                let metadata = HashMap::from([("unit".to_string(), "usd".to_string())]);
                let non_null_fields = make_shift_fields(
                    Field::new("price", DataType::Int32, false)
                        .with_metadata(metadata.clone()),
                    DataType::Int64,
                    arity,
                );
                let coerced_non_null =
                    fields_with_udf(&non_null_fields, udf.as_ref()).unwrap();
                assert_eq!(coerced_non_null[0].data_type(), &DataType::Int32);
                assert_eq!(coerced_non_null[2].data_type(), &DataType::Int64);
                let ret = udf
                    .field(WindowUDFFieldArgs::new(&non_null_fields, "nav_out"))
                    .unwrap();
                assert_eq!(ret.data_type(), &DataType::Int32);
                assert!(ret.is_nullable());
                assert_eq!(ret.metadata(), &metadata);

                let decimal_fields = make_shift_fields(
                    Field::new("l_discount", DataType::Decimal128(15, 2), true),
                    DataType::Int64,
                    arity,
                );
                let coerced_decimal =
                    fields_with_udf(&decimal_fields, udf.as_ref()).unwrap();
                assert_eq!(coerced_decimal[0].data_type(), &DataType::Decimal128(15, 2));
                assert_eq!(coerced_decimal[2].data_type(), &DataType::Int64);
            }

            // Invalid arity returns a Plan error from coerce_types.
            let bad_fields = make_shift_fields(
                Field::new("val", DataType::Null, true),
                DataType::Int64,
                3,
            );
            let bad_types: Vec<DataType> = bad_fields[..2]
                .iter()
                .map(|field| field.data_type().clone())
                .collect();
            assert!(matches!(
                udf.coerce_types(&bad_types),
                Err(DataFusionError::Plan(_))
            ));
            assert!(fields_with_udf(&bad_fields[..2], udf.as_ref()).is_err());
        }

        // Edge UDWFs (FIRST/LAST) have no default and leave Null values unchanged.
        for udf in [
            crate::functions::udwf::mr_first_udwf(),
            crate::functions::udwf::mr_last_udwf(),
        ] {
            let edge_3: Vec<FieldRef> = vec![
                Arc::new(Field::new("val", DataType::Null, true)),
                Arc::new(Field::new("lo", DataType::UInt64, false)),
                Arc::new(Field::new("mask", DataType::Boolean, false)),
            ];
            for arity in [1usize, 2, 3] {
                let slice = &edge_3[..arity];
                let coerced = fields_with_udf(slice, udf.as_ref()).unwrap();
                assert_eq!(coerced[0].data_type(), &DataType::Null);
                assert_eq!(
                    udf.field(WindowUDFFieldArgs::new(slice, "edge_out"))
                        .unwrap()
                        .data_type(),
                    &DataType::Null
                );
            }
        }
    }

    #[test]
    fn shift_udwf_evaluates_coerced_null_with_default_and_all_null() {
        use datafusion::arrow::array::{Array, BooleanArray, NullArray};

        // 1. Unmasked 3-arg PREV(NULL, 1, 42) and NEXT(NULL, 1, 42) after Null->Int64 coercion.
        let unmasked_args: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Literal::new(ScalarValue::Int64(None))),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
            Arc::new(Literal::new(ScalarValue::Int64(Some(42)))),
        ];
        let unmasked_fields: Vec<FieldRef> = vec![
            Arc::new(Field::new("val", DataType::Int64, true)),
            Arc::new(Field::new("offset", DataType::UInt64, false)),
            Arc::new(Field::new("default", DataType::Int64, false)),
        ];
        let null_int64_values: Vec<ArrayRef> =
            vec![Arc::new(Int64Array::from(vec![None::<i64>, None]))];

        let mut prev_eval = crate::functions::udwf::mr_prev_udwf()
            .partition_evaluator_factory(PartitionEvaluatorArgs::new(
                &unmasked_args,
                &unmasked_fields,
                false,
                false,
            ))
            .unwrap();
        let prev_out = prev_eval.evaluate_all(&null_int64_values, 2).unwrap();
        assert_eq!(
            prev_out.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(vec![Some(42), None])
        );
        assert_eq!(
            prev_eval.evaluate(&null_int64_values, &(0..1)).unwrap(),
            ScalarValue::Int64(Some(42))
        );

        let mut next_eval = crate::functions::udwf::mr_next_udwf()
            .partition_evaluator_factory(PartitionEvaluatorArgs::new(
                &unmasked_args,
                &unmasked_fields,
                false,
                false,
            ))
            .unwrap();
        let next_out = next_eval.evaluate_all(&null_int64_values, 2).unwrap();
        assert_eq!(
            next_out.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(vec![None, Some(42)])
        );
        assert_eq!(
            next_eval.evaluate(&null_int64_values, &(1..2)).unwrap(),
            ScalarValue::Int64(Some(42))
        );

        // 2. Compound 6-arg PREV(FIRST(NULL, 0), 1, 42) after Null->Int64 coercion.
        let compound_args: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Literal::new(ScalarValue::Int64(None))),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
            Arc::new(Literal::new(ScalarValue::Int64(Some(42)))),
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(0)))),
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ];
        let compound_fields: Vec<FieldRef> = vec![
            Arc::new(Field::new("val", DataType::Int64, true)),
            Arc::new(Field::new("offset", DataType::UInt64, false)),
            Arc::new(Field::new("default", DataType::Int64, false)),
            Arc::new(Field::new("is_first", DataType::Boolean, false)),
            Arc::new(Field::new("lo", DataType::UInt64, false)),
            Arc::new(Field::new("mask", DataType::Boolean, false)),
        ];
        let compound_values: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![None::<i64>, None])),
            Arc::new(BooleanArray::from(vec![true, false])),
        ];
        let mut compound_eval = crate::functions::udwf::mr_prev_udwf()
            .partition_evaluator_factory(PartitionEvaluatorArgs::new(
                &compound_args,
                &compound_fields,
                false,
                false,
            ))
            .unwrap();
        let compound_out = compound_eval.evaluate_all(&compound_values, 2).unwrap();
        assert_eq!(
            compound_out.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(vec![Some(42), Some(42)])
        );
        assert!(!compound_eval.supports_bounded_execution());

        // 3. All-Null PREV(NULL, 1, NULL) and NEXT(NULL, 1, NULL) (unmasked & masked).
        let all_null_args: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Literal::new(ScalarValue::Null)),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
            Arc::new(Literal::new(ScalarValue::Null)),
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ];
        let all_null_fields: Vec<FieldRef> = vec![
            Arc::new(Field::new("val", DataType::Null, true)),
            Arc::new(Field::new("offset", DataType::UInt64, false)),
            Arc::new(Field::new("default", DataType::Null, true)),
            Arc::new(Field::new("mask", DataType::Boolean, false)),
        ];
        let all_null_values: Vec<ArrayRef> = vec![
            Arc::new(NullArray::new(2)),
            Arc::new(BooleanArray::from(vec![true, false])),
        ];
        for udf in [
            crate::functions::udwf::mr_prev_udwf(),
            crate::functions::udwf::mr_next_udwf(),
        ] {
            for arity in [3usize, 4] {
                let mut eval = udf
                    .partition_evaluator_factory(PartitionEvaluatorArgs::new(
                        &all_null_args[..arity],
                        &all_null_fields[..arity],
                        false,
                        false,
                    ))
                    .unwrap();
                let vals = if arity == 3 {
                    &all_null_values[..1]
                } else {
                    &all_null_values[..]
                };
                let out = eval.evaluate_all(vals, 2).unwrap();
                assert_eq!(out.data_type(), &DataType::Null);
                assert_eq!(out.len(), 2);
                assert_eq!(out.logical_null_count(), 2);
                if arity == 3 {
                    assert_eq!(eval.evaluate(vals, &(0..1)).unwrap(), ScalarValue::Null);
                } else {
                    assert!(!eval.supports_bounded_execution());
                }
            }
        }
    }
}
