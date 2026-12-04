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
use crate::core::RepetitionQuantifier;
use crate::planning::DefaultMatchRecognizePlanningContext;
use crate::substrait::decode::decode_source_expr;
use datafusion::arrow::datatypes::Metadata;
use datafusion::common::ScalarValue;
use datafusion::logical_expr::expr::{
    NullTreatment, WindowFunction, WindowFunctionParams,
};
use datafusion::logical_expr::{
    SortExpr, WindowFrame, WindowFrameBound, WindowFrameUnits, WindowFunctionDefinition,
    col, lit,
};
use datafusion_substrait::substrait::proto::aggregate_function::AggregationInvocation;

const WINDOW_WRAPPER_PREFIX_V1: &str = "match_recognize_window_modifiers_v1__";

async fn decode_test_detail(detail: &Any) -> Result<DecodedMatchRecognizeDetail> {
    let state = test_state();
    let extensions = Extensions::default();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    decode_match_recognize_detail(&consumer, detail, &test_schema()).await
}

#[tokio::test]
async fn export_rejects_udf_with_reserved_substring_wire_name() -> Result<()> {
    use datafusion::common::DataFusionError;
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};

    let ctx = context_with_input().await?;
    ctx.register_udf(create_udf(
        "__mr_builtin_substr",
        vec![DataType::Utf8, DataType::Int64],
        DataType::Utf8,
        Volatility::Immutable,
        Arc::new(|_| Ok(ColumnarValue::Scalar(ScalarValue::from("custom")))),
    ));
    let df = ctx
        .sql(
            "SELECT __mr_builtin_substr(company, 2) FROM t MATCH_RECOGNIZE (
             PARTITION BY company ORDER BY ts
             ONE ROW PER MATCH PATTERN (A) DEFINE A AS TRUE
         )",
        )
        .await?;
    let error = to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())
        .unwrap_err();
    assert!(
        matches!(&error, DataFusionError::Plan(message)
        if message.contains("__mr_builtin_substr") && message.contains("reserved")),
        "{error}"
    );
    Ok(())
}

#[test]
fn repetition_wire_preserves_preference_bounds_and_groups() -> Result<()> {
    use crate::substrait::decode::decode_pattern;
    use crate::substrait::producer::encode_pattern;
    use crate::substrait::quantifier::{decode, encode};
    use RepetitionQuantifier as Q;

    for (quantifier, expected) in [
        (Q::ZeroOrMore, (1, 0, 0)),
        (Q::OneOrMore, (2, 0, 0)),
        (Q::AtMostOne, (3, 0, 0)),
        (Q::Exactly(0), (4, 0, 0)),
        (Q::Exactly(2), (4, 2, 0)),
        (Q::AtLeast(1), (5, 1, 0)),
        (Q::AtMost(1), (6, 0, 1)),
        (Q::Range(2, 2), (7, 2, 2)),
        (Q::Range(1, 3), (7, 1, 3)),
        (Q::ZeroOrMorePossessive, (8, 0, 0)),
        (Q::OneOrMorePossessive, (9, 0, 0)),
        (Q::AtMostOnePossessive, (10, 0, 0)),
        (Q::ExactlyPossessive(0), (11, 0, 0)),
        (Q::AtLeastPossessive(1), (12, 1, 0)),
        (Q::AtMostPossessive(1), (13, 0, 1)),
        (Q::RangePossessive(2, 2), (14, 2, 2)),
        (Q::ZeroOrMoreReluctant, (15, 0, 0)),
        (Q::OneOrMoreReluctant, (16, 0, 0)),
        (Q::AtMostOneReluctant, (17, 0, 0)),
        (Q::ExactlyReluctant(0), (18, 0, 0)),
        (Q::AtLeastReluctant(1), (19, 1, 0)),
        (Q::AtMostReluctant(1), (20, 0, 1)),
        (Q::RangeReluctant(2, 2), (21, 2, 2)),
    ] {
        let (wire, lower, upper) = encode(&quantifier);
        assert_eq!((wire, lower, upper), expected);
        assert_eq!(decode(wire, lower, upper)?, quantifier);
    }
    let nested = Pattern::Repetition(
        Box::new(Pattern::Group(Box::new(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            Q::OneOrMore,
        )))),
        Q::RangeReluctant(1, 3),
    );
    assert_eq!(decode_pattern(Some(encode_pattern(&nested)?))?, nested);
    for (wire, lower, upper, reason) in [
        (1, 1, 0, "must not set lower/upper bounds"),
        (2, 0, 1, "must not set lower/upper bounds"),
        (4, 0, 1, "must not set upper"),
        (6, 1, 0, "must not set lower"),
        (7, 3, 2, "lower bound 3 exceeds upper bound 2"),
    ] {
        let name = payload::RepetitionQuantifier::try_from(wire).unwrap();
        assert_eq!(
            decode(wire, lower, upper).unwrap_err().to_string(),
            datafusion::common::DataFusionError::Plan(format!(
                "repetition quantifier {name:?} {reason}"
            ))
            .to_string()
        );
    }
    for (wire, message) in [
        (22, "unknown repetition quantifier 22"),
        (0, "repetition quantifier is unspecified"),
    ] {
        assert_eq!(
            decode(wire, 0, 0).unwrap_err().to_string(),
            datafusion::common::DataFusionError::Plan(message.into()).to_string(),
        );
    }
    Ok(())
}

#[test]
fn pattern_export_matches_prost_nesting_limit() -> Result<()> {
    // Root RowPattern costs one level, each list or repetition costs two,
    // and a named leaf costs one more than a scalar anchor.
    for (leaf, groups) in [
        (Pattern::Symbol(Symbol::End), 93),
        (Pattern::Symbol(Symbol::Named("A".into())), 92),
    ] {
        let repeated =
            Pattern::Repetition(Box::new(leaf), RepetitionQuantifier::OneOrMore);
        let mixed = Pattern::Alternation(vec![Pattern::Concat(vec![repeated])]);
        let pattern = (0..groups).fold(mixed, |child, _| Pattern::Group(Box::new(child)));
        let detail = payload::MatchRecognizeRel {
            pattern: Some(producer::encode_pattern(&pattern)?),
            ..Default::default()
        };
        let decoded = wire::decode_detail(&detail.encode_to_vec())?;
        assert_eq!(decode::decode_pattern(decoded.pattern)?, pattern);

        let error =
            producer::encode_pattern(&Pattern::Group(Box::new(pattern))).unwrap_err();
        assert!(
            matches!(error, datafusion::common::DataFusionError::Plan(ref message)
            if message.contains("wire nesting limit")),
            "{error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn reluctant_pattern_requires_feature() -> Result<()> {
    let mut payload = base_payload();
    let pattern = Pattern::Concat(vec![
        Pattern::Group(Box::new(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            RepetitionQuantifier::AtMostOneReluctant,
        ))),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]);
    payload.pattern = Some(producer::encode_pattern(&pattern)?);
    let error = decode_test_detail(&encode_detail(payload.clone()))
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains(MATCH_RECOGNIZE_RELUCTANT_QUANTIFIERS_FEATURE),
        "{error}"
    );
    payload
        .required_features
        .push(MATCH_RECOGNIZE_RELUCTANT_QUANTIFIERS_FEATURE.into());
    let decoded = decode_test_detail(&encode_detail(payload)).await?;
    assert_eq!(decoded.spec.pattern, pattern);
    Ok(())
}

#[tokio::test]
async fn possessive_markers_are_decodable_but_rejected_by_executable_import() -> Result<()>
{
    let ctx = context_with_input().await?;
    let named = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
    let mut patterns = [
        RepetitionQuantifier::ZeroOrMorePossessive,
        RepetitionQuantifier::OneOrMorePossessive,
        RepetitionQuantifier::AtMostOnePossessive,
        RepetitionQuantifier::ExactlyPossessive(2),
        RepetitionQuantifier::AtLeastPossessive(2),
        RepetitionQuantifier::AtMostPossessive(2),
        RepetitionQuantifier::RangePossessive(1, 3),
    ]
    .into_iter()
    .map(|quantifier| {
        Pattern::Concat(vec![
            named("A"),
            Pattern::Repetition(Box::new(named("B")), quantifier),
        ])
    })
    .collect::<Vec<_>>();
    patterns.extend([
        Pattern::Concat(vec![
            Pattern::Repetition(
                Box::new(Pattern::Concat(vec![named("A"), named("B")])),
                RepetitionQuantifier::OneOrMorePossessive,
            ),
            named("A"),
        ]),
        Pattern::Concat(vec![
            Pattern::Repetition(
                Box::new(Pattern::Alternation(vec![
                    Pattern::Concat(vec![]),
                    named("A"),
                ])),
                RepetitionQuantifier::ZeroOrMorePossessive,
            ),
            named("B"),
        ]),
        Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Start),
            Pattern::Group(Box::new(Pattern::Repetition(
                Box::new(named("A")),
                RepetitionQuantifier::OneOrMorePossessive,
            ))),
            named("B"),
            Pattern::Symbol(Symbol::End),
        ]),
    ]);
    for pattern in patterns {
        let mut payload = base_payload();
        payload.pattern = Some(producer::encode_pattern(&pattern)?);
        let inspected = decode_test_detail(&encode_detail(payload.clone())).await?;
        assert_eq!(inspected.spec.pattern, pattern);
        let error = from_substrait_plan_with_match_recognize(
            &ctx.state(),
            &plan_for_payload(payload),
        )
        .await
        .expect_err("wire inspection must not admit an internal optimization marker");
        assert!(
            error.to_string().contains("internal optimizer markers"),
            "{pattern}: {error}"
        );
    }
    Ok(())
}

#[test]
fn source_wire_preserves_merging_and_unknown_fields() {
    use payload::source_expression::Kind;
    use prost::encoding::{WireType, encode_key, encode_varint};

    let binary = |left, op, right| payload::SourceExpression {
        kind: Some(Kind::Binary(payload::BinaryExpr { left, op, right })),
    };
    let left = Some(Box::new(input_field(1)));
    let right = Some(Box::new(input_field(2)));
    let op = payload::BinaryOperator::Plus as i32;
    let mut bytes = binary(left.clone(), 0, None).encode_to_vec();
    bytes.extend(binary(None, op, right.clone()).encode_to_vec());
    let mut unknown = Vec::new();
    encode_key(99, WireType::StartGroup, &mut unknown);
    encode_key(1, WireType::Varint, &mut unknown);
    encode_varint(7, &mut unknown);
    encode_key(99, WireType::EndGroup, &mut unknown);
    // Reserved former source-name field is skipped like any unknown field.
    encode_key(2, WireType::LengthDelimited, &mut unknown);
    encode_varint(3, &mut unknown);
    unknown.extend(b"old");
    for empty in [&[][..], unknown.as_slice()] {
        assert_eq!(
            payload::SourceExpression::decode(empty).unwrap(),
            payload::SourceExpression::default()
        );
    }
    bytes.extend(unknown);
    assert_eq!(
        payload::SourceExpression::decode(bytes.as_slice()).unwrap(),
        binary(left, op, right)
    );
    bytes.extend(input_field(3).encode_to_vec());
    assert_eq!(
        payload::SourceExpression::decode(bytes.as_slice()).unwrap(),
        input_field(3)
    );
}

#[test]
fn source_wire_has_separate_depth_and_field_limits() -> Result<()> {
    let chain = |levels| {
        let mut expression = pattern_field("B", 2);
        for _ in 0..levels {
            expression = payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Binary(
                    payload::BinaryExpr {
                        left: Some(Box::new(expression)),
                        op: payload::BinaryOperator::Plus as i32,
                        right: Some(Box::new(input_field(2))),
                    },
                )),
            };
        }
        payload::MatchRecognizeRel {
            partition_expressions: vec![expression],
            ..Default::default()
        }
    };
    // 66 binary operations exceed Prost's old limit of 100 wire frames.
    for depth in [66, wire::MAX_SOURCE_DEPTH - 1] {
        let original = chain(depth);
        assert_eq!(wire::decode_detail(&original.encode_to_vec())?, original);
    }
    let error =
        wire::decode_detail(&chain(wire::MAX_SOURCE_DEPTH).encode_to_vec()).unwrap_err();
    assert!(error.to_string().contains("exceeds depth"), "{error}");

    let mut wide = payload::MatchRecognizeRel {
        partition_expressions: vec![input_field(0); wire::MAX_SOURCE_FIELDS],
        ..Default::default()
    };
    assert_eq!(wire::decode_detail(&wide.encode_to_vec())?, wide);
    wide.partition_expressions.push(input_field(0));
    let error = wire::decode_detail(&wide.encode_to_vec()).unwrap_err();
    assert!(error.to_string().contains("wire fields"), "{error}");

    let mut unary_tree = input_field(0);
    for _ in 0..127 {
        unary_tree = payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Unary(
                payload::UnaryExpr {
                    op: "not".into(),
                    expr: Some(Box::new(unary_tree)),
                },
            )),
        };
    }
    let mut dense = payload::MatchRecognizeRel {
        partition_expressions: vec![unary_tree; wire::MAX_SOURCE_FIELDS / 128],
        ..Default::default()
    };
    assert_eq!(wire::decode_detail(&dense.encode_to_vec())?, dense);
    dense.partition_expressions.push(input_field(0));
    let error = wire::decode_detail(&dense.encode_to_vec()).unwrap_err();
    assert!(error.to_string().contains("kind fields"), "{error}");
    // Failure must release the scoped budget for the next payload.
    assert_eq!(wire::decode_detail(&chain(66).encode_to_vec())?, chain(66));
    Ok(())
}

#[test]
fn source_wire_rejects_excessive_empty_repeated_elements() -> Result<()> {
    let empty_partitions = payload::MatchRecognizeRel {
        partition_expressions: vec![
            payload::SourceExpression::default();
            wire::MAX_SOURCE_FIELDS + 1
        ],
        ..Default::default()
    };
    let error = wire::decode_detail(&empty_partitions.encode_to_vec()).unwrap_err();
    assert!(error.to_string().contains("wire fields"), "{error}");

    let empty_args = payload::MatchRecognizeRel {
        partition_expressions: vec![payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::ScalarFunction(
                payload::ScalarFunctionCall {
                    name: "f".into(),
                    args: vec![
                        payload::SourceExpression::default();
                        wire::MAX_SOURCE_FIELDS + 1
                    ],
                },
            )),
        }],
        ..Default::default()
    };
    let error = wire::decode_detail(&empty_args.encode_to_vec()).unwrap_err();
    assert!(error.to_string().contains("wire fields"), "{error}");

    // Failure must release the scoped budget for the next payload.
    let small = payload::MatchRecognizeRel {
        partition_expressions: vec![input_field(0)],
        ..Default::default()
    };
    assert_eq!(wire::decode_detail(&small.encode_to_vec())?, small);
    Ok(())
}

#[test]
fn source_wire_rejects_oversized_detail_before_decoding() {
    let error = wire::decode_detail(&vec![0; wire::MAX_DETAIL_BYTES + 1]).unwrap_err();
    assert!(error.to_string().contains("detail exceeds"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn source_decode_handles_allowed_depth_on_worker_stack() -> Result<()> {
    tokio::spawn(async {
        let state = test_state();
        let schema = Arc::new(test_schema());
        let column = |name| BoundMatchExpr::InputColumn(Column::from_name(name));
        // One worst-case binary depth exercises the worker stack; shallow
        // NOT/mixed witnesses retain every optional wrapper and sort child.
        for (chain, depth) in [(0, wire::MAX_SOURCE_DEPTH), (1, 4), (2, 13)] {
            let mut expected = column("price");
            for level in 0..depth - 1 {
                expected = match if chain < 2 { chain } else { level % 12 } {
                    0 => BoundMatchExpr::Binary {
                        left: Box::new(expected),
                        op: Operator::Plus,
                        right: Box::new(column("ts")),
                    },
                    1 => BoundMatchExpr::Unary {
                        op: MatchUnaryOperator::Not,
                        expr: Box::new(expected),
                    },
                    2 => BoundMatchExpr::Cast {
                        expr: Box::new(expected),
                        data_type: DataType::Int64,
                    },
                    3 => BoundMatchExpr::Alias {
                        expr: Box::new(expected),
                        name: "value".into(),
                    },
                    4 => BoundMatchExpr::Navigation(MatchNavigation::Prev {
                        expr: Box::new(expected),
                        offset: Some(Box::new(BoundMatchExpr::Literal(
                            ScalarValue::Int64(Some(2)),
                        ))),
                        default: Some(Box::new(BoundMatchExpr::Literal(
                            ScalarValue::Int64(Some(-7)),
                        ))),
                    }),
                    5 => BoundMatchExpr::Case {
                        expr: Some(Box::new(column("ts"))),
                        when_then: vec![(BoundMatchExpr::InputExpr(lit(true)), expected)],
                        else_expr: Some(Box::new(column("price"))),
                    },
                    6 => BoundMatchExpr::Aggregate(MatchAggregateCall {
                        name: "sum".into(),
                        args: vec![expected],
                        distinct: true,
                        filter: Some(Box::new(BoundMatchExpr::InputExpr(lit(true)))),
                        order_by: vec![MatchExprSort {
                            expr: Box::new(column("ts")),
                            asc: false,
                            nulls_first: true,
                        }],
                        null_treatment: Some(NullTreatment::IgnoreNulls),
                        wildcard_symbol: None,
                    }),
                    7 => BoundMatchExpr::ScalarFunction {
                        name: "abs".into(),
                        args: vec![expected],
                    },
                    8 => BoundMatchExpr::Predicate {
                        kind: MatchPredicateKind::IsNull,
                        expr: Box::new(expected),
                    },
                    9 => BoundMatchExpr::Between {
                        expr: Box::new(expected),
                        negated: true,
                        low: Box::new(column("ts")),
                        high: Box::new(column("price")),
                    },
                    10 => BoundMatchExpr::InList {
                        expr: Box::new(expected),
                        list: vec![column("ts"), column("price")],
                        negated: true,
                    },
                    _ => BoundMatchExpr::Navigation(MatchNavigation::Last {
                        expr: Box::new(expected),
                        offset: None,
                    }),
                };
            }
            let mut producer = MatchRecognizeSubstraitProducer::new(&state);
            let original = payload::MatchRecognizeRel {
                required_features: vec![
                    MATCH_RECOGNIZE_POSITIONAL_FIELD_REFS_FEATURE.into(),
                ],
                partition_expressions: vec![producer::encode_source_expr(
                    &mut producer,
                    &schema,
                    &expected,
                )?],
                ..Default::default()
            };
            let mut decoded = wire::decode_detail(&original.encode_to_vec())?;
            let extensions = producer.get_extensions();
            let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
            let symbols = BTreeSet::new();
            assert_eq!(
                decode_source_expr(
                    &consumer,
                    &schema,
                    &symbols,
                    decoded.partition_expressions.pop().unwrap()
                )
                .await?,
                expected
            );
        }
        Ok(())
    })
    .await
    .expect("source decoder worker")
}

fn positional_payload() -> payload::MatchRecognizeRel {
    let mut payload = base_payload();
    payload.partition_expressions = vec![input_field(0)];
    payload.sorts[0].expr = Some(input_field(1));
    payload.definitions.clear();
    payload.measures[0].expression = Some(pattern_field("B", 2));
    payload
}

#[tokio::test]
async fn positional_fields_preserve_zero_and_current_input_order() -> Result<()> {
    let state = test_state();
    let extensions = Extensions::default();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    for relations in [["left", "right"], ["right", "left"]] {
        let schema = DFSchema::new_with_metadata(
            relations
                .into_iter()
                .map(|relation| {
                    (
                        Some(TableReference::bare(relation)),
                        Arc::new(Field::new("id", DataType::Int64, true)),
                    )
                })
                .collect(),
            Metadata::new(),
        )?;
        let symbols = BTreeSet::from(["b".to_string()]);
        for (index, relation) in relations.into_iter().enumerate() {
            let index = u32::try_from(index).expect("two-field test schema");
            let expected = Column::new(Some(relation), "id");
            let restored = input_field(index);
            assert_eq!(
                decode_source_expr(&consumer, &schema, &symbols, restored).await?,
                BoundMatchExpr::InputColumn(expected.clone())
            );
            let restored = pattern_field("B", index);
            assert_eq!(
                decode_source_expr(&consumer, &schema, &symbols, restored).await?,
                BoundMatchExpr::PatternField(MatchPatternFieldRef {
                    symbol: "B".into(),
                    column: expected,
                })
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn positional_payloads_require_valid_references() -> Result<()> {
    decode_test_detail(&encode_detail(base_payload())).await?;
    for (expression, message) in [
        (
            payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Alias(
                    payload::AliasExpr {
                        expr: Some(Box::new(input_field(3))),
                        name: "wrapped".into(),
                    },
                )),
            },
            "out of bounds",
        ),
        (
            payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::PatternField(
                    payload::PatternFieldRef {
                        symbol: "B".into(),
                        input_field: None,
                    },
                )),
            },
            "requires input_field",
        ),
        (input_field(3), "out of bounds"),
        (pattern_field("B", 3), "out of bounds"),
        (pattern_field("unknown", 2), "unknown symbol"),
    ] {
        let mut payload = positional_payload();
        payload.measures[0].expression = Some(expression);
        let error = decode_test_detail(&encode_detail(payload))
            .await
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    let mut missing_feature = base_payload();
    missing_feature
        .required_features
        .retain(|feature| feature != MATCH_RECOGNIZE_POSITIONAL_FIELD_REFS_FEATURE);
    let error = decode_test_detail(&encode_detail(missing_feature))
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains(
            "missing required feature match_recognize.positional_field_refs_v2"
        ),
        "{error}"
    );
    // Both semantic boundaries have valid retained/prepared output controls.
    // Their retained-index rejection uses this common validation path.
    for (indices, message) in [
        (vec![3], "out of bounds"),
        (vec![0, 0], "duplicate input_field"),
        (vec![0, 1, 2], "exceeds the output field count"),
    ] {
        let mut payload = positional_payload();
        payload.semantic_node = true;
        payload
            .required_features
            .push(DATAFUSION_WINDOW_MODIFIERS_FEATURE.into());
        payload.retained_passthrough_input_fields = indices;
        let error = decode_test_detail(&encode_detail(payload))
            .await
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    let mut payload = positional_payload();
    payload.retained_passthrough_input_fields = vec![0];
    let error = decode_test_detail(&encode_detail(payload))
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires positional semantic-node output"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn source_expression_admission_rejects_roles_and_unspecified_sort() -> Result<()> {
    decode_test_detail(&encode_detail(base_payload())).await?;
    decode_test_detail(&encode_detail(payload_with_measure_aggregate_order_by(
        payload::NullOrdering::First,
    )))
    .await?;
    let mut wildcard_args = base_payload();
    wildcard_args.measures[0].expression = Some(payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Aggregate(
            payload::AggregateCall {
                name: "count".into(),
                args: vec![input_field(2)],
                wildcard_symbol: Some("A".into()),
                ..Default::default()
            },
        )),
    });
    for (payload, diagnostic) in [
        (wildcard_args, "positional arguments"),
        (
            payload_with_measure_aggregate_order_by(payload::NullOrdering::Unspecified),
            "null ordering is unspecified",
        ),
    ] {
        let error = decode_test_detail(&encode_detail(payload))
            .await
            .unwrap_err();
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
    Ok(())
}

fn encode_test_window(
    state: &SessionState,
    schema: &DFSchemaRef,
    window: &WindowFunction,
) -> Result<(proto::expression::WindowFunction, Extensions)> {
    let mut producer = MatchRecognizeSubstraitProducer::new(state);
    let encoded = producer.handle_window_function(window, schema)?;
    let Some(RexType::WindowFunction(encoded)) = encoded.rex_type else {
        panic!("window expression");
    };
    Ok((encoded, producer.get_extensions()))
}

fn test_window(
    with_filter: bool,
    null_treatment: Option<NullTreatment>,
    distinct: bool,
) -> WindowFunction {
    let count = DefaultMatchRecognizePlanningContext::new()
        .aggregate_udf("count")
        .expect("default COUNT aggregate");
    WindowFunction {
        fun: WindowFunctionDefinition::AggregateUDF(count),
        params: WindowFunctionParams {
            args: vec![col("price")],
            partition_by: vec![col("company")],
            order_by: vec![SortExpr::new(col("ts"), true, false)],
            window_frame: WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::Null),
                WindowFrameBound::CurrentRow,
            ),
            filter: with_filter.then(|| Box::new(col("price").gt(lit(10_i64)))),
            null_treatment,
            distinct,
        },
    }
}

#[tokio::test]
async fn prepared_output_fields_validate_identity_and_positions() -> Result<()> {
    let state = test_state();
    let schema = Arc::new(test_schema());
    let window = test_window(false, None, false);
    let expression = Expr::WindowFunction(Box::new(window));
    let mut producer = MatchRecognizeSubstraitProducer::new(&state);
    let encoded = producer.handle_expr(&expression, &schema)?;
    let non_window = producer.handle_expr(&lit(1_i64), &schema)?;
    let extensions = producer.get_extensions();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let mut valid = positional_payload();
    valid.semantic_node = true;
    valid.semantic_node_finalizes_one_row = true;
    valid.required_features.extend([
        DATAFUSION_WINDOW_MODIFIERS_FEATURE.into(),
        DATAFUSION_SEMANTIC_ONE_ROW_FEATURE.into(),
    ]);
    valid.retained_passthrough_input_fields = vec![0];
    valid.prepared_output_fields = vec![payload::PreparedOutputField {
        output_field: 1,
        expression: Some(encoded),
    }];
    let decoded =
        decode_match_recognize_detail(&consumer, &encode_detail(valid.clone()), &schema)
            .await?;
    assert_eq!(
        decoded.prepared_output_fields,
        vec![(1, expression.clone())]
    );
    let mut row_stream = valid.clone();
    row_stream.semantic_node_finalizes_one_row = false;
    row_stream
        .required_features
        .retain(|feature| feature != DATAFUSION_SEMANTIC_ONE_ROW_FEATURE);
    let decoded =
        decode_match_recognize_detail(&consumer, &encode_detail(row_stream), &schema)
            .await?;
    assert_eq!(decoded.boundary, MatchRecognizeBoundary::RowStreamNode);
    assert_eq!(decoded.prepared_output_fields, vec![(1, expression)]);
    for (case, message) in [
        ("non-native", "requires positional semantic-node output"),
        ("bounds", "out of bounds"),
        ("overlap", "overlaps the ordinary-source"),
        ("duplicate", "duplicate output_field"),
        ("missing", "missing expression"),
        ("non-window", "must be a window expression"),
    ] {
        let mut payload = valid.clone();
        match case {
            "non-native" => {
                payload.semantic_node = false;
                payload.semantic_node_finalizes_one_row = false;
                payload.retained_passthrough_input_fields.clear();
            }
            "bounds" => payload.prepared_output_fields[0].output_field = 2,
            "overlap" => payload.prepared_output_fields[0].output_field = 0,
            "duplicate" => payload
                .prepared_output_fields
                .push(payload.prepared_output_fields[0].clone()),
            "missing" => payload.prepared_output_fields[0].expression = None,
            "non-window" => {
                payload.prepared_output_fields[0].expression = Some(non_window.clone());
            }
            _ => unreachable!("table cases are exhaustive"),
        }
        let error =
            decode_match_recognize_detail(&consumer, &encode_detail(payload), &schema)
                .await
                .unwrap_err();
        assert!(error.to_string().contains(message), "{case}: {error}");
    }
    Ok(())
}

#[tokio::test]
async fn summary_output_fields_validate_identity_and_positions() -> Result<()> {
    use crate::core::MatchRecognizeOutputSpec;

    let state = test_state();
    let schema = Arc::new(test_schema());
    let summary_schema =
        MatchRecognizeOutputSpec::full_from(&schema, &["A".into(), "B".into()])
            .build_df_schema(&schema)?;
    let window = Expr::WindowFunction(Box::new(test_window(false, None, false)));
    let mut producer = MatchRecognizeSubstraitProducer::new(&state);
    let encoded_window = producer.handle_expr(&window, &schema)?;
    let encoded_arg = producer.handle_expr(&lit(1_i64), &summary_schema)?;
    let encoded_filter =
        producer.handle_expr(&col("__mr_classifier_a"), &summary_schema)?;
    let encoded_sort = producer.handle_expr(&col("ts"), &summary_schema)?;
    let extensions = producer.get_extensions();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let mut valid = positional_payload();
    valid.semantic_node = true;
    valid.semantic_node_finalizes_one_row = true;
    valid.required_features.extend([
        DATAFUSION_WINDOW_MODIFIERS_FEATURE.into(),
        DATAFUSION_SEMANTIC_ONE_ROW_FEATURE.into(),
    ]);
    valid.retained_passthrough_input_fields = vec![0];
    valid.summary_output_fields = vec![payload::SummaryOutputField {
        output_field: 1,
        function_name: "count".into(),
        args: vec![encoded_arg],
        distinct: false,
        filter: Some(encoded_filter),
        order_by: vec![payload::SummarySortExpr {
            expr: Some(encoded_sort),
            direction: payload::SortDirection::Asc as i32,
            null_ordering: payload::NullOrdering::Last as i32,
        }],
        null_treatment: payload::NullTreatment::RespectNulls as i32,
    }];
    let decoded =
        decode_match_recognize_detail(&consumer, &encode_detail(valid.clone()), &schema)
            .await?;
    assert_eq!(
        decoded.summary_output_fields,
        vec![(
            1,
            DecodedSummaryAggregate {
                function_name: "count".into(),
                args: vec![lit(1_i64)],
                distinct: false,
                filter: Some(col("__mr_classifier_a")),
                order_by: vec![SortExpr::new(col("ts"), true, false)],
                null_treatment: Some(NullTreatment::RespectNulls),
            }
        )]
    );

    for (case, message) in [
        ("non-semantic", "requires one-row semantic-node output"),
        ("row-stream", "requires one-row semantic-node output"),
        ("bounds", "out of bounds"),
        ("overlap-prefix", "overlaps the ordinary-source"),
        ("overlap-prepared", "overlaps prepared_output_fields"),
        ("duplicate", "duplicate output_field"),
        ("missing-fn", "missing function_name"),
        ("missing-sort-expr", "missing expr"),
        ("unspecified-dir", "sort direction is unspecified"),
        ("unspecified-nulls", "null ordering is unspecified"),
    ] {
        let mut payload = valid.clone();
        match case {
            "non-semantic" => {
                payload.semantic_node = false;
                payload.semantic_node_finalizes_one_row = false;
                payload.retained_passthrough_input_fields.clear();
                payload
                    .required_features
                    .retain(|feature| feature != DATAFUSION_SEMANTIC_ONE_ROW_FEATURE);
            }
            "row-stream" => {
                payload.semantic_node_finalizes_one_row = false;
                payload
                    .required_features
                    .retain(|feature| feature != DATAFUSION_SEMANTIC_ONE_ROW_FEATURE);
            }
            "bounds" => payload.summary_output_fields[0].output_field = 2,
            "overlap-prefix" => payload.summary_output_fields[0].output_field = 0,
            "overlap-prepared" => {
                payload
                    .prepared_output_fields
                    .push(payload::PreparedOutputField {
                        output_field: 1,
                        expression: Some(encoded_window.clone()),
                    });
            }
            "duplicate" => payload
                .summary_output_fields
                .push(payload.summary_output_fields[0].clone()),
            "missing-fn" => payload.summary_output_fields[0].function_name.clear(),
            "missing-sort-expr" => {
                payload.summary_output_fields[0].order_by[0].expr = None;
            }
            "unspecified-dir" => {
                payload.summary_output_fields[0].order_by[0].direction =
                    payload::SortDirection::Unspecified as i32;
            }
            "unspecified-nulls" => {
                payload.summary_output_fields[0].order_by[0].null_ordering =
                    payload::NullOrdering::Unspecified as i32;
            }
            _ => unreachable!("table cases are exhaustive"),
        }
        let error =
            decode_match_recognize_detail(&consumer, &encode_detail(payload), &schema)
                .await
                .unwrap_err();
        assert!(error.to_string().contains(message), "{case}: {error}");
    }
    Ok(())
}

#[tokio::test]
async fn filtered_window_output_contracts_preserve_list_nullability_and_float_variations()
-> Result<()> {
    let state = test_state();
    let schema = Arc::new(test_schema());
    let list = |nullability| Type {
        kind: Some(r#type::Kind::List(Box::new(r#type::List {
            r#type: Some(Box::new(Type {
                kind: Some(r#type::Kind::I64(r#type::I64 {
                    type_variation_reference: 0,
                    nullability,
                })),
            })),
            type_variation_reference: 0,
            nullability: r#type::Nullability::Nullable as i32,
        }))),
    };
    let float = |variation| Type {
        kind: Some(r#type::Kind::Fp64(r#type::Fp64 {
            type_variation_reference: variation,
            nullability: r#type::Nullability::Nullable as i32,
        })),
    };
    for (function, expected_type, invalid_types) in [
        (
            datafusion::functions_aggregate::array_agg::array_agg_udaf(),
            list(r#type::Nullability::Nullable as i32),
            vec![
                list(r#type::Nullability::Required as i32),
                list(0),
                list(333),
            ],
        ),
        (
            datafusion::functions_aggregate::average::avg_udaf(),
            float(0),
            vec![float(u32::MAX)],
        ),
    ] {
        let mut expected = test_window(true, None, false);
        expected.fun = WindowFunctionDefinition::AggregateUDF(function);
        let (encoded, extensions) = encode_test_window(&state, &schema, &expected)?;
        assert_eq!(encoded.output_type, Some(expected_type));
        let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
        assert_eq!(
            consumer.consume_window_function(&encoded, &schema).await?,
            Expr::WindowFunction(Box::new(expected))
        );
        for invalid_type in invalid_types {
            let mut invalid = encoded.clone();
            invalid.output_type = Some(invalid_type);
            let error = consumer
                .consume_window_function(&invalid, &schema)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("output_type"), "{error}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn window_output_accepts_equivalent_nested_type_anchors() -> Result<()> {
    let state = test_state();
    let data_type = DataType::List(Arc::new(Field::new("item", DataType::Float16, true)));
    let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new("price", data_type, true),
        Field::new("company", DataType::Utf8, false),
        Field::new("ts", DataType::Int64, false),
    ]))?);
    let mut window = test_window(false, Some(NullTreatment::IgnoreNulls), false);
    window.fun = WindowFunctionDefinition::WindowUDF(state.udwf("first_value")?);
    let (mut encoded, mut extensions) = encode_test_window(&state, &schema, &window)?;
    extensions.types.insert(4, FLOAT_16_TYPE_NAME.into());
    extensions.types.insert(9, FLOAT_16_TYPE_NAME.into());
    extensions.types.insert(11, NULL_TYPE_NAME.into());
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let expected = Expr::WindowFunction(Box::new(window));
    for (anchor, nullable, valid) in [
        (4, true, true),
        (9, true, true),
        (10, true, false),
        (11, true, false),
        (4, false, false),
    ] {
        let Some(r#type::Kind::List(list)) =
            encoded.output_type.as_mut().and_then(|ty| ty.kind.as_mut())
        else {
            panic!("expected list result");
        };
        let Some(r#type::Kind::UserDefined(item)) =
            list.r#type.as_mut().and_then(|ty| ty.kind.as_mut())
        else {
            panic!("expected fp16 item");
        };
        item.type_reference = anchor;
        item.nullability = if nullable {
            r#type::Nullability::Nullable
        } else {
            r#type::Nullability::Required
        } as i32;

        let result = consumer.consume_window_function(&encoded, &schema).await;
        if valid {
            assert_eq!(result?, expected);
        } else {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("output_type"), "{error}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn nested_window_output_types_preserve_inferred_field_properties() -> Result<()> {
    use datafusion::arrow::datatypes::Metadata;
    use datafusion::logical_expr::ExprSchemable;

    let state = test_state();
    let metadata = Metadata::new().with("origin", "nested-input");
    for data_type in [
        DataType::List(Arc::new(
            Field::new("payload", DataType::Int64, false).with_metadata(metadata.clone()),
        )),
        DataType::Map(
            Arc::new(Field::new(
                "custom_entries",
                DataType::Struct(
                    vec![
                        Field::new("custom_key", DataType::Utf8, false)
                            .with_metadata(metadata.clone()),
                        Field::new("custom_value", DataType::Int64, false)
                            .with_metadata(metadata.clone()),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        ),
    ] {
        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("company", DataType::Utf8, false),
            Field::new("price", data_type.clone(), true),
            Field::new("ts", DataType::Int64, false),
            Field::new("keep", DataType::Boolean, false),
        ]))?);
        let mut window = test_window(true, None, false);
        window.fun = WindowFunctionDefinition::WindowUDF(state.udwf("first_value")?);
        window.params.filter = Some(Box::new(col("keep")));
        let original = Expr::WindowFunction(Box::new(window.clone()));

        let (encoded, extensions) = encode_test_window(&state, &schema, &window)?;
        let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
        let decoded = consumer.consume_window_function(&encoded, &schema).await?;
        let (_, field) = decoded.to_field(&schema)?;
        assert_eq!(field.data_type(), &data_type);
        assert!(field.is_nullable());
        assert_eq!(decoded, original);
    }
    Ok(())
}

#[tokio::test]
async fn window_modifiers_roundtrip_with_expected_wrappers_and_invocations() -> Result<()>
{
    let state = test_state();
    let schema = Arc::new(test_schema());
    for (filter, nulls, distinct, wrapped) in [
        (true, Some(NullTreatment::IgnoreNulls), true, true),
        (false, None, true, false),
        (false, Some(NullTreatment::RespectNulls), false, true),
    ] {
        let window = test_window(filter, nulls, distinct);
        let (encoded, extensions) = encode_test_window(&state, &schema, &window)?;
        assert_eq!(
            extensions.functions[&encoded.function_reference]
                .starts_with(WINDOW_WRAPPER_PREFIX_V1),
            wrapped
        );
        assert_eq!(
            encoded.invocation,
            if distinct {
                AggregationInvocation::Distinct as i32
            } else {
                AggregationInvocation::All as i32
            }
        );
        let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
        assert_eq!(
            consumer.consume_window_function(&encoded, &schema).await?,
            Expr::WindowFunction(Box::new(window))
        );
    }
    Ok(())
}

#[tokio::test]
async fn window_wrapper_options_are_exact_and_require_extension_consumption() -> Result<()>
{
    let state = test_state();
    let schema = Arc::new(test_schema());
    let window = test_window(true, Some(NullTreatment::IgnoreNulls), true);
    let (encoded, extensions) = encode_test_window(&state, &schema, &window)?;
    assert_eq!(
        encoded
            .options
            .iter()
            .map(|option| (
                option.name.as_str(),
                option
                    .preference
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
            ))
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            (
                "match_recognize.window_modifiers_v1.filter",
                vec!["LAST_ARGUMENT_V1:1"]
            ),
            (
                "match_recognize.window_modifiers_v1.null_treatment",
                vec!["IGNORE_NULLS"]
            ),
        ])
    );
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let generic = datafusion_substrait::logical_plan::consumer::from_window_function(
        &consumer, &encoded, &schema,
    )
    .await
    .unwrap_err();
    assert!(generic.to_string().contains("not supported"), "{generic}");
    Ok(())
}

#[tokio::test]
async fn window_modifiers_accept_inferred_output_and_complete_phase() -> Result<()> {
    let state = test_state();
    let schema = Arc::new(test_schema());
    let window = test_window(true, Some(NullTreatment::IgnoreNulls), true);
    let mut typed_null_window = window.clone();
    typed_null_window.params.window_frame.start_bound =
        WindowFrameBound::Preceding(ScalarValue::UInt64(None));
    let (encoded, extensions) = encode_test_window(&state, &schema, &typed_null_window)?;
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let expected = Expr::WindowFunction(Box::new(window));
    let mut absent_output = encoded.clone();
    absent_output.output_type = None;
    assert_eq!(
        consumer
            .consume_window_function(&absent_output, &schema)
            .await?,
        expected
    );
    let mut complete = encoded.clone();
    complete.phase = 3;
    assert_eq!(
        consumer.consume_window_function(&complete, &schema).await?,
        expected
    );
    Ok(())
}

#[tokio::test]
async fn window_modifiers_reject_malformed_envelopes() -> Result<()> {
    let state = test_state();
    let schema = Arc::new(test_schema());
    let window = test_window(true, Some(NullTreatment::IgnoreNulls), true);
    let (encoded, extensions) = encode_test_window(&state, &schema, &window)?;
    let signature = &extensions.functions[&encoded.function_reference];
    let original_signature = signature.strip_prefix(WINDOW_WRAPPER_PREFIX_V1).unwrap();
    let original_anchor = extensions
        .functions
        .iter()
        .find_map(|(anchor, name)| (name == original_signature).then_some(*anchor))
        .unwrap();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);

    // Each malformed envelope changes one field on the valid wrapper.
    let mut failures = vec![];
    let mut no_modifiers = encoded.clone();
    no_modifiers.arguments.pop();
    no_modifiers.options.clear();
    failures.push((no_modifiers, "wrapper has no modifiers"));
    let mut overflowing = encoded.clone();
    overflowing
        .options
        .iter_mut()
        .find(|option| option.name.ends_with(".filter"))
        .unwrap()
        .preference = vec![format!("LAST_ARGUMENT_V1:{}", usize::MAX)];
    failures.push((overflowing, "overflows usize"));
    let mut partial = encoded.clone();
    partial.phase = 1;
    failures.push((partial, "aggregation phase"));
    let mut unsigned = i64_type();
    let Some(r#type::Kind::I64(integer)) = &mut unsigned.kind else {
        unreachable!()
    };
    integer.type_variation_reference = UNSIGNED_INTEGER_TYPE_VARIATION_REF;
    integer.nullability = r#type::Nullability::Required as i32;
    let mut unknown = unsigned.clone();
    let Some(r#type::Kind::I64(integer)) = &mut unknown.kind else {
        unreachable!()
    };
    integer.type_variation_reference = u32::MAX;
    for output in [
        Type::default(),
        string_type(),
        i64_type(),
        unsigned,
        unknown,
    ] {
        let mut invalid = encoded.clone();
        invalid.output_type = Some(output);
        failures.push((invalid, "output_type"));
    }
    let mut deprecated = encoded.clone();
    #[expect(deprecated)]
    deprecated.args.push(Expression::default());
    failures.push((deprecated, "deprecated args"));
    let mut no_sort_expr = encoded.clone();
    no_sort_expr.sorts[0].expr = None;
    failures.push((no_sort_expr, "missing its expression"));
    let mut no_sort_kind = encoded.clone();
    no_sort_kind.sorts[0].sort_kind = None;
    failures.push((no_sort_kind, "missing its sort kind"));
    let mut missing_filter = encoded.clone();
    missing_filter.arguments.pop();
    failures.push((missing_filter, "expected 1 function arguments"));
    let mut unwrapped = encoded.clone();
    unwrapped.function_reference = original_anchor;
    failures.push((unwrapped, "require the versioned wrapper"));
    let mut future_version = encoded;
    future_version.options[0].name = "match_recognize.window_modifiers_v2.filter".into();
    failures.push((future_version, "unsupported Substrait window option"));
    for (invalid, reason) in failures {
        let error = consumer
            .consume_window_function(&invalid, &schema)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(reason),
            "expected {reason}: {error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn output_boundaries_require_coherent_markers_and_exact_window_support() {
    use MatchRecognizeBoundary::{CompletePlan, OneRowNode, RowStreamNode};
    for (label, semantic, finalizes, window, marker, expected) in [
        ("complete", false, false, false, false, Ok(CompletePlan)),
        ("row stream", true, false, true, false, Ok(RowStreamNode)),
        ("one row", true, true, true, true, Ok(OneRowNode)),
        (
            "missing window capability",
            true,
            false,
            false,
            false,
            Err(DATAFUSION_WINDOW_MODIFIERS_FEATURE),
        ),
        (
            "missing one-row marker",
            true,
            true,
            true,
            false,
            Err(DATAFUSION_SEMANTIC_ONE_ROW_FEATURE),
        ),
        (
            "unexpected one-row marker",
            true,
            false,
            true,
            true,
            Err("must agree"),
        ),
        (
            "missing semantic flag",
            false,
            true,
            true,
            true,
            Err("requires semantic_node=true"),
        ),
    ] {
        let mut payload = positional_payload();
        payload.semantic_node = semantic;
        payload.semantic_node_finalizes_one_row = finalizes;
        if window {
            payload
                .required_features
                .push(DATAFUSION_WINDOW_MODIFIERS_FEATURE.into());
        }
        if marker {
            payload
                .required_features
                .push(DATAFUSION_SEMANTIC_ONE_ROW_FEATURE.into());
        }
        let actual = decode_test_detail(&encode_detail(payload)).await;
        match expected {
            Ok(boundary) => assert_eq!(actual.unwrap().boundary, boundary, "{label}"),
            Err(diagnostic) => {
                let error = actual.unwrap_err();
                assert!(error.to_string().contains(diagnostic), "{label}: {error}");
            }
        }
    }
}

#[tokio::test]
async fn explicit_empty_output_contract_is_not_derived() -> Result<()> {
    let mut payload = base_payload();
    payload.output_contract = Some(payload::OutputContract {
        kind: Some(payload::output_contract::Kind::Explicit(
            payload::ExplicitOutput {
                expressions: vec![],
            },
        )),
    });
    let decoded = decode_test_detail(&encode_detail(payload)).await?;
    match decoded.spec.output {
        MatchRecognizeOutputContract::ExplicitNamedExpressions(expressions) => {
            assert!(expressions.is_empty());
        }
        MatchRecognizeOutputContract::Derived => {
            panic!("explicit empty output must not decode as derived")
        }
    }
    Ok(())
}

#[test]
fn local_type_encoding_matches_datafusion_variations() -> Result<()> {
    let state = test_state();
    let extensions = Extensions::default();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let mut producer = MatchRecognizeSubstraitProducer::new(&state);
    let samples = vec![
        DataType::UInt64,
        DataType::LargeUtf8,
        DataType::LargeBinary,
        DataType::Decimal256(30, 2),
        DataType::Timestamp(TimeUnit::Nanosecond, None),
        DataType::Time64(TimeUnit::Nanosecond),
        DataType::Interval(IntervalUnit::MonthDayNano),
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
    ];

    let schema = Arc::new(DFSchema::empty());
    let mut upstream =
        datafusion_substrait::logical_plan::producer::DefaultSubstraitProducer::new(
            &state,
        );
    for sample in samples {
        let encoded = to_substrait_type(&mut producer, &sample, true)?;
        // The upstream cast(NULL AS T) producer supplies an independent wire
        // oracle without using this crate's local encoder or decoder.
        let typed_null = upstream.handle_expr(
            &Expr::Cast(expr::Cast::new(
                Box::new(lit(ScalarValue::Null)),
                sample.clone(),
            )),
            &schema,
        )?;
        let Some(RexType::Literal(proto::expression::Literal {
            literal_type: Some(proto::expression::literal::LiteralType::Null(native)),
            ..
        })) = typed_null.rex_type
        else {
            panic!("typed NULL");
        };
        assert_eq!(encoded, native);
        assert_eq!(decode_data_type(&consumer, &native)?, sample);
    }
    let required = to_substrait_type(&mut producer, &DataType::Int64, false)?;
    assert_eq!(
        required,
        Type {
            kind: Some(r#type::Kind::I64(r#type::I64 {
                type_variation_reference: 0,
                nullability: r#type::Nullability::Required as i32
            }))
        }
    );
    assert!(!substrait_type_is_nullable(&required)?);
    Ok(())
}

#[tokio::test]
async fn structured_cast_export_rejects_types_a_bare_type_cannot_preserve() -> Result<()>
{
    let state = test_state();
    let schema = Arc::new(test_schema());
    let cast = |data_type: DataType| BoundMatchExpr::Cast {
        expr: Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
            symbol: "B".into(),
            column: Column::new_unqualified("price"),
        })),
        data_type,
    };
    let int64 = |name: &str, nullable| Field::new(name, DataType::Int64, nullable);
    let pair = |names: [&str; 2]| {
        DataType::Struct(names.map(|name| Arc::new(int64(name, true))).into())
    };
    let list_of = |element: Field| DataType::List(Arc::new(element));
    let map_of = |key: Field, value: Field, sorted| {
        DataType::Map(
            Arc::new(Field::new_struct(
                "entries",
                [Arc::new(key), Arc::new(value)],
                false,
            )),
            sorted,
        )
    };
    let string_key = Field::new("key", DataType::Utf8, false);

    // A CAST payload stores a bare Substrait type, so only names, element
    // nullability and metadata that its decoder recreates can roundtrip.
    for data_type in [
        DataType::Int64,
        DataType::Utf8View,
        DataType::Decimal128(20, 3),
        DataType::Timestamp(TimeUnit::Microsecond, None),
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        pair(["c0", "c1"]),
        DataType::Struct(vec![int64("c0", false)].into()),
        list_of(int64("item", true)),
        DataType::LargeList(Arc::new(Field::new("item", pair(["c0", "c1"]), true))),
        map_of(string_key.clone(), int64("value", true), false),
    ] {
        let mut producer = MatchRecognizeSubstraitProducer::new(&state);
        let encoded = producer::encode_source_expr(
            &mut producer,
            &schema,
            &cast(data_type.clone()),
        )?;
        let extensions = producer.get_extensions();
        let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
        assert_eq!(
            decode_source_expr(
                &consumer,
                &schema,
                &BTreeSet::from(["b".to_string()]),
                encoded,
            )
            .await?,
            cast(data_type),
        );
    }

    let metadata = Metadata::new().with("origin", "cast-target");
    for data_type in [
        DataType::Timestamp(TimeUnit::Nanosecond, Some("America/New_York".into())),
        DataType::Timestamp(TimeUnit::Microsecond, Some("+02:00".into())),
        list_of(Field::new(
            "item",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/New_York".into())),
            true,
        )),
        pair(["x", "y"]),
        DataType::Struct(vec![int64("c0", true).with_metadata(metadata)].into()),
        list_of(int64("item", false)),
        list_of(int64("element", true)),
        list_of(Field::new("item", pair(["x", "y"]), true)),
        DataType::LargeList(Arc::new(int64("item", false))),
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(pair(["x", "y"]))),
        map_of(string_key.clone(), int64("value", false), false),
        map_of(string_key.clone(), int64("value", true), true),
        map_of(
            string_key,
            Field::new("value", pair(["x", "y"]), true),
            false,
        ),
    ] {
        let mut producer = MatchRecognizeSubstraitProducer::new(&state);
        let error = producer::encode_source_expr(
            &mut producer,
            &schema,
            &cast(data_type.clone()),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot preserve CAST target type"),
            "{data_type}: {error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn structured_casts_use_detail_and_plan_type_registries() -> Result<()> {
    let ctx = context_with_input().await?;
    let state = ctx.state();
    let target = |anchor| Type {
        kind: Some(r#type::Kind::UserDefined(r#type::UserDefined {
            type_reference: anchor,
            type_variation_reference: 0,
            nullability: r#type::Nullability::Nullable as i32,
            type_parameters: vec![],
        })),
    };
    let cast_payload = |anchor| {
        let mut payload = base_payload();
        payload.measures[0].expression = Some(payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Cast(payload::CastExpr {
                expr: Some(Box::new(pattern_field("B", 2))),
                data_type: Some(target(anchor)),
            })),
        });
        payload.output_schema = Some(named_struct(vec![
            ("company", string_type()),
            ("last_price", target(anchor)),
        ]));
        payload
    };

    // Declared low anchors must override the native decoder's legacy intervals.
    for anchor in [1, 7] {
        for (name, expected_type) in
            [("fp16", DataType::Float16), ("null", DataType::Null)]
        {
            let mut extensions = Extensions::default();
            extensions.types.insert(anchor, name.into());
            let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
            let payload = cast_payload(anchor);
            let decoded = decode_match_recognize_detail(
                &consumer,
                &encode_detail(payload.clone()),
                &test_schema(),
            )
            .await?;
            assert_eq!(
                decoded.spec.measures[0].expression,
                BoundMatchExpr::Cast {
                    expr: Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
                        symbol: "B".into(),
                        column: Column::new_unqualified("price"),
                    })),
                    data_type: expected_type.clone(),
                },
                "{name} at anchor {anchor}"
            );
            let mut wire = plan_for_payload(payload);
            wire.extensions = extensions.into();
            let plan = from_substrait_plan_with_match_recognize(&state, &wire).await?;
            assert_eq!(plan.schema().field(1).data_type(), &expected_type);
        }
    }

    // Use a nonlegacy reference: undeclared 1/2/3 retain upstream interval support.
    let payload = cast_payload(7);
    let error = decode_test_detail(&encode_detail(payload.clone()))
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("user defined type with ref 7"),
        "{error}"
    );
    let error =
        from_substrait_plan_with_match_recognize(&state, &plan_for_payload(payload))
            .await
            .unwrap_err();
    assert!(
        error.to_string().contains("user defined type with ref 7"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn first_and_last_reject_offset_and_default_presence() -> Result<()> {
    let ctx = context_with_input().await?;
    let state = ctx.state();
    let null = payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::InputExpression(
            Expression {
                rex_type: Some(RexType::Literal(proto::expression::Literal {
                    literal_type: Some(proto::expression::literal::LiteralType::Null(
                        i64_type(),
                    )),
                    nullable: true,
                    type_variation_reference: 0,
                })),
            },
        )),
    };
    let navigation_payload = |kind: payload::NavigationKind, offset, default| {
        let mut payload = base_payload();
        payload.measures[0].expression = Some(payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Navigation(
                payload::NavigationFunction {
                    kind: kind as i32,
                    expr: Some(Box::new(pattern_field("B", 2))),
                    offset,
                    default,
                },
            )),
        });
        payload
    };
    let expr = Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
        symbol: "B".into(),
        column: Column::new_unqualified("price"),
    }));
    let diagnostic = "FIRST/LAST navigation does not support default";
    for (kind, expected) in [
        (
            payload::NavigationKind::First,
            MatchNavigation::First {
                expr: expr.clone(),
                offset: None,
            },
        ),
        (
            payload::NavigationKind::Last,
            MatchNavigation::Last {
                expr: expr.clone(),
                offset: None,
            },
        ),
    ] {
        let valid = navigation_payload(kind, None, None);
        let decoded = decode_test_detail(&encode_detail(valid.clone())).await?;
        assert_eq!(
            decoded.spec.measures[0].expression,
            BoundMatchExpr::Navigation(expected)
        );
        let plan =
            from_substrait_plan_with_match_recognize(&state, &plan_for_payload(valid))
                .await?;
        assert_eq!(plan.schema().field(1).data_type(), &DataType::Int64);

        // Logical offsets on FIRST/LAST require the logical_navigation_offset feature.
        for offset_val in [0_i64, 1_i64] {
            let mut payload =
                navigation_payload(kind, Some(Box::new(source_i64(offset_val))), None);
            let error = decode_test_detail(&encode_detail(payload.clone()))
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(MATCH_RECOGNIZE_LOGICAL_NAVIGATION_OFFSET_FEATURE),
                "{kind:?} offset={offset_val}: {error}"
            );
            payload
                .required_features
                .push(MATCH_RECOGNIZE_LOGICAL_NAVIGATION_OFFSET_FEATURE.into());
            let decoded = decode_test_detail(&encode_detail(payload.clone())).await?;
            let expected_offset = Some(Box::new(BoundMatchExpr::Literal(
                ScalarValue::Int64(Some(offset_val)),
            )));
            let expected_with_offset = match kind {
                payload::NavigationKind::First => MatchNavigation::First {
                    expr: expr.clone(),
                    offset: expected_offset,
                },
                payload::NavigationKind::Last => MatchNavigation::Last {
                    expr: expr.clone(),
                    offset: expected_offset,
                },
                _ => unreachable!(),
            };
            assert_eq!(
                decoded.spec.measures[0].expression,
                BoundMatchExpr::Navigation(expected_with_offset)
            );
            let plan = from_substrait_plan_with_match_recognize(
                &state,
                &plan_for_payload(payload),
            )
            .await?;
            assert_eq!(plan.schema().field(1).data_type(), &DataType::Int64);
        }

        for (offset, default) in [
            (None, Some(Box::new(source_i64(99)))),
            (None, Some(Box::new(null.clone()))),
            (
                Some(Box::new(source_i64(1))),
                Some(Box::new(source_i64(99))),
            ),
        ] {
            let payload = navigation_payload(kind, offset, default);
            let error = decode_test_detail(&encode_detail(payload.clone()))
                .await
                .unwrap_err();
            assert!(error.to_string().contains(diagnostic), "{kind:?}: {error}");
            let error = from_substrait_plan_with_match_recognize(
                &state,
                &plan_for_payload(payload),
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains(diagnostic), "{kind:?}: {error}");
        }
    }

    let literal = |value| Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(value)));
    for (offset, expected_offset) in [(source_i64(0), Some(0)), (null.clone(), None)] {
        for (kind, expected) in [
            (
                payload::NavigationKind::Prev,
                MatchNavigation::Prev {
                    expr: expr.clone(),
                    offset: Some(literal(expected_offset)),
                    default: Some(literal(None)),
                },
            ),
            (
                payload::NavigationKind::Next,
                MatchNavigation::Next {
                    expr: expr.clone(),
                    offset: Some(literal(expected_offset)),
                    default: Some(literal(None)),
                },
            ),
        ] {
            let payload = navigation_payload(
                kind,
                Some(Box::new(offset.clone())),
                Some(Box::new(null.clone())),
            );
            let decoded = decode_test_detail(&encode_detail(payload.clone())).await?;
            assert_eq!(
                decoded.spec.measures[0].expression,
                BoundMatchExpr::Navigation(expected)
            );
            let planned = from_substrait_plan_with_match_recognize(
                &state,
                &plan_for_payload(payload),
            )
            .await;
            if expected_offset.is_none() {
                let error = planned.expect_err("NULL navigation offset must be rejected");
                assert!(
                    error
                        .to_string()
                        .contains("non-null, non-negative integer literal"),
                    "{kind:?}: {error}"
                );
            } else {
                planned?;
            }
        }
    }

    // Compound navigation requires MATCH_RECOGNIZE_COMPOUND_NAVIGATION_FEATURE, and
    // also MATCH_RECOGNIZE_LOGICAL_NAVIGATION_OFFSET_FEATURE if the inner edge has an offset.
    let compound_payload =
        |outer: payload::NavigationKind,
         inner: payload::NavigationKind,
         inner_offset: Option<Box<payload::SourceExpression>>| {
            let mut payload = base_payload();
            payload.measures[0].expression = Some(payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Navigation(
                    payload::NavigationFunction {
                        kind: outer as i32,
                        expr: Some(Box::new(payload::SourceExpression {
                            kind: Some(payload::source_expression::Kind::Navigation(
                                payload::NavigationFunction {
                                    kind: inner as i32,
                                    expr: Some(Box::new(pattern_field("B", 2))),
                                    offset: inner_offset,
                                    default: None,
                                },
                            )),
                        })),
                        offset: Some(Box::new(source_i64(1))),
                        default: Some(Box::new(source_i64(-1))),
                    },
                )),
            });
            payload
        };

    let mut plain_compound = compound_payload(
        payload::NavigationKind::Prev,
        payload::NavigationKind::First,
        None,
    );
    let err = decode_test_detail(&encode_detail(plain_compound.clone()))
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains(MATCH_RECOGNIZE_COMPOUND_NAVIGATION_FEATURE),
        "{err}"
    );
    plain_compound
        .required_features
        .push(MATCH_RECOGNIZE_COMPOUND_NAVIGATION_FEATURE.into());
    decode_test_detail(&encode_detail(plain_compound.clone())).await?;
    from_substrait_plan_with_match_recognize(&state, &plan_for_payload(plain_compound))
        .await?;

    let mut offset_compound = compound_payload(
        payload::NavigationKind::Next,
        payload::NavigationKind::Last,
        Some(Box::new(source_i64(1))),
    );
    offset_compound
        .required_features
        .push(MATCH_RECOGNIZE_COMPOUND_NAVIGATION_FEATURE.into());
    let err = decode_test_detail(&encode_detail(offset_compound.clone()))
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains(MATCH_RECOGNIZE_LOGICAL_NAVIGATION_OFFSET_FEATURE),
        "{err}"
    );
    offset_compound
        .required_features
        .push(MATCH_RECOGNIZE_LOGICAL_NAVIGATION_OFFSET_FEATURE.into());
    decode_test_detail(&encode_detail(offset_compound.clone())).await?;
    from_substrait_plan_with_match_recognize(&state, &plan_for_payload(offset_compound))
        .await?;

    Ok(())
}

#[test]
fn local_named_struct_flattens_nested_field_names() -> Result<()> {
    let state = test_state();
    let mut producer = MatchRecognizeSubstraitProducer::new(&state);
    let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new(
            "payload",
            DataType::Struct(vec![Field::new("nested", DataType::Int64, true)].into()),
            true,
        ),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(vec![Field::new("leaf", DataType::Utf8, true)].into()),
                true,
            ))),
            true,
        ),
    ]))?);

    let named = to_substrait_named_struct(&mut producer, &schema)?;
    assert_eq!(named.names, vec!["payload", "nested", "items", "leaf"]);
    Ok(())
}

#[test]
fn source_sort_wire_tags_are_pinned() -> Result<()> {
    let sort = payload::SourceSortExpr {
        expr: Some(input_field(1)),
        direction: payload::SortDirection::Desc as i32,
        null_ordering: payload::NullOrdering::First as i32,
    };
    let bytes = sort.encode_to_vec();
    assert_eq!(
        bytes,
        vec![0x0a, 0x03, 0x80, 0x01, 0x01, 0x10, 0x02, 0x18, 0x01]
    );
    Ok(())
}

#[tokio::test]
async fn full_plan_metadata_requires_features_and_preserves_bool_or_int64_output()
-> Result<()> {
    let ctx = context_with_input().await?;
    for (function, feature, name, wire_type, expected_type, diagnostic) in [
        (
            payload::MetadataFunction::MatchSequenceNumber,
            DATAFUSION_MATCH_SEQUENCE_NUMBER_FEATURE,
            "seq",
            i64_type(),
            DataType::Int64,
            "MATCH_SEQUENCE_NUMBER",
        ),
        (
            payload::MetadataFunction::Excluded,
            DATAFUSION_EXCLUDED_FEATURE,
            "excluded",
            bool_type(),
            DataType::Boolean,
            "EXCLUDED",
        ),
    ] {
        let mut valid = base_payload();
        valid.measures.push(payload::RowPatternMeasure {
            name: Some(name.into()),
            expression: Some(metadata(function)),
        });
        valid.output_schema = Some(named_struct(vec![
            ("company", string_type()),
            ("last_price", i64_type()),
            (name, wire_type),
        ]));
        valid.required_features.push(feature.into());
        let plan = from_substrait_plan_with_match_recognize(
            &ctx.state(),
            &plan_for_payload(valid.clone()),
        )
        .await?;
        assert_eq!(plan.schema().field(2).name(), name);
        assert_eq!(plan.schema().field(2).data_type(), &expected_type);
        valid
            .required_features
            .retain(|declared| declared != feature);
        let error = from_substrait_plan_with_match_recognize(
            &ctx.state(),
            &plan_for_payload(valid),
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "source adapter does not enable metadata function {diagnostic}"
            )),
            "{error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn extension_dispatch_rejects_emit_and_foreign_urls_from_valid_inputs() -> Result<()>
{
    let ctx = context_with_input().await?;
    let state = ctx.state();
    let extensions = Extensions::default();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let plan = plan_for_payload(base_payload());
    let Some(plan_rel::RelType::Rel(relation)) = plan.relations[0].rel_type.as_ref()
    else {
        panic!("relation");
    };
    let Some(RelType::ExtensionSingle(valid)) = relation.rel_type.as_ref() else {
        panic!("extension");
    };
    consumer.consume_extension_single(valid).await?;
    decode_test_detail(valid.detail.as_ref().unwrap()).await?;
    let mut emit = valid.clone();
    emit.common = Some(RelCommon {
        emit_kind: Some(EmitKind::Emit(proto::rel_common::Emit {
            output_mapping: vec![0],
        })),
        ..Default::default()
    });
    let mut foreign = valid.clone();
    foreign.detail.as_mut().unwrap().type_url =
        "type.googleapis.com/example.OtherRel".into();
    let foreign_detail = foreign.detail.as_ref().unwrap().clone();
    for (relation, diagnostic) in [
        (emit, "common.emit"),
        (foreign, "rejected unknown ExtensionSingleRel type URL"),
    ] {
        let error = consumer
            .consume_extension_single(&relation)
            .await
            .unwrap_err();
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
    let error = decode_test_detail(&foreign_detail).await.unwrap_err();
    assert!(
        error.to_string().contains("unknown MATCH_RECOGNIZE"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn output_schema_contract_checks_name_type_nullability_and_count() -> Result<()> {
    let ctx = context_with_input().await?;
    let state = ctx.state();
    let valid = base_payload();
    let plan = from_substrait_plan_with_match_recognize(
        &state,
        &plan_for_payload(valid.clone()),
    )
    .await?;
    let mut producer = MatchRecognizeSubstraitProducer::new(&state);
    let field = plan.schema().field(1);
    let declared = valid.output_schema.as_ref().unwrap();
    let mut name = declared.clone();
    name.names[1] = "wrong_name".into();
    let mut data_type = declared.clone();
    data_type.r#struct.as_mut().unwrap().types[1] =
        to_substrait_type(&mut producer, &DataType::Utf8, field.is_nullable())?;
    let mut nullability = declared.clone();
    nullability.r#struct.as_mut().unwrap().types[1] =
        to_substrait_type(&mut producer, field.data_type(), !field.is_nullable())?;
    let mut count = declared.clone();
    count.names.push("extra".into());
    count.r#struct.as_mut().unwrap().types.push(i64_type());
    for (schema, diagnostic) in [
        (name, "output schema mismatch"),
        (data_type, "output schema mismatch"),
        (nullability, "nullable"),
        (count, "planned 2 fields but payload declares 3"),
    ] {
        let mut payload = valid.clone();
        payload.output_schema = Some(schema);
        let error =
            from_substrait_plan_with_match_recognize(&state, &plan_for_payload(payload))
                .await
                .unwrap_err();
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn after_match_skip_rejects_unused_symbol_on_past_last_row_and_to_next_row()
-> Result<()> {
    use datafusion::common::DataFusionError;

    for (kind, expected) in [
        (
            payload::AfterMatchSkipKind::PastLastRow,
            AfterMatchSkip::PastLastRow,
        ),
        (
            payload::AfterMatchSkipKind::ToNextRow,
            AfterMatchSkip::ToNextRow,
        ),
    ] {
        assert_eq!(
            decode::decode_after_match_skip(Some(payload::AfterMatchSkip {
                kind: kind as i32,
                symbol: String::new(),
            }))?,
            expected
        );
        let mut payload = base_payload();
        payload.after_match_skip = Some(payload::AfterMatchSkip {
            kind: kind as i32,
            symbol: "A".into(),
        });
        let error = decode_test_detail(&encode_detail(payload))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &error,
                DataFusionError::Plan(message)
                    if message.contains(&format!("AFTER MATCH SKIP {kind:?} must not set symbol"))
            ),
            "{kind:?}: {error}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn distinct_from_requires_feature() -> Result<()> {
    for (wire_op, expected_op) in [
        (
            payload::BinaryOperator::IsDistinctFrom,
            Operator::IsDistinctFrom,
        ),
        (
            payload::BinaryOperator::IsNotDistinctFrom,
            Operator::IsNotDistinctFrom,
        ),
    ] {
        let mut payload = base_payload();
        payload.definitions[0].predicate = Some(payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Binary(
                payload::BinaryExpr {
                    left: Some(Box::new(pattern_field("A", 2))),
                    op: wire_op as i32,
                    right: Some(Box::new(source_i64(10))),
                },
            )),
        });
        let error = decode_test_detail(&encode_detail(payload.clone()))
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(MATCH_RECOGNIZE_DISTINCT_FROM_FEATURE),
            "{wire_op:?}: {error}"
        );
        payload
            .required_features
            .push(MATCH_RECOGNIZE_DISTINCT_FROM_FEATURE.into());
        let decoded = decode_test_detail(&encode_detail(payload)).await?;
        assert!(matches!(
            &decoded.spec.definitions[0].predicate,
            BoundMatchExpr::Binary { op, .. } if *op == expected_op
        ));
    }
    Ok(())
}

#[tokio::test]
async fn distinct_from_next_zero_and_shadowed_table_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    let batch = RecordBatch::try_from_iter(vec![
        (
            "company",
            Arc::new(StringArray::from(vec!["acme", "acme", "acme", "acme"])) as _,
        ),
        ("ts", Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as _),
        (
            "price",
            Arc::new(Int64Array::from(vec![None, None, Some(10), Some(10)])) as _,
        ),
    ])?;
    ctx.register_batch("t_null", batch)?;

    let distinct_sql =
        "SELECT company, changed, same_as_first FROM t_null MATCH_RECOGNIZE (
        PARTITION BY company ORDER BY ts
        MEASURES
            LAST(a.price) IS DISTINCT FROM FIRST(a.price) AS changed,
            LAST(b.price) IS NOT DISTINCT FROM FIRST(b.price) AS same_as_first
        ONE ROW PER MATCH
        PATTERN (a+ b+)
        DEFINE
            a AS a.price IS NOT DISTINCT FROM PREV(a.price),
            b AS b.price IS DISTINCT FROM PREV(b.price)
    ) ORDER BY company";
    let df = ctx.sql(distinct_sql).await?;
    let expected = pretty_format_batches(&df.clone().collect().await?)?.to_string();
    let exported =
        to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())?;
    let payload = root_payload(&exported)?;
    assert!(
        payload
            .required_features
            .iter()
            .any(|feature| feature == MATCH_RECOGNIZE_DISTINCT_FROM_FEATURE),
        "expected distinct_from_v1 feature in {:?}",
        payload.required_features
    );
    let imported =
        from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
    let actual = pretty_format_batches(
        &ctx.execute_logical_plan(imported).await?.collect().await?,
    )?
    .to_string();
    assert_eq!(actual, expected);

    // B3: NEXT(..., 0) exports with CURRENT ROW upper bound.
    let next_zero_sql = "SELECT company, cur_p FROM t MATCH_RECOGNIZE (
        PARTITION BY company ORDER BY ts
        MEASURES NEXT(a.price, 0) AS cur_p
        ALL ROWS PER MATCH
        PATTERN (a+)
        DEFINE a AS NEXT(price, 0) >= 10
    ) ORDER BY company, ts";
    let df = ctx.sql(next_zero_sql).await?;
    let expected = pretty_format_batches(&df.clone().collect().await?)?.to_string();
    let exported =
        to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())?;
    let imported =
        from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
    let actual = pretty_format_batches(
        &ctx.execute_logical_plan(imported).await?.collect().await?,
    )?
    .to_string();
    assert_eq!(actual, expected);

    // V5b: Pattern symbol matching the input table name round-trips cleanly.
    let shadowed_sql = "SELECT company, p FROM t MATCH_RECOGNIZE (
        PARTITION BY t.company ORDER BY t.ts
        MEASURES LAST(t.price) AS p
        ONE ROW PER MATCH
        PATTERN (t b+)
        DEFINE t AS t.price = 10, b AS b.price > 10
    ) ORDER BY company";
    let df = ctx.sql(shadowed_sql).await?;
    let expected = pretty_format_batches(&df.clone().collect().await?)?.to_string();
    let exported =
        to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())?;
    let imported =
        from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
    let actual = pretty_format_batches(
        &ctx.execute_logical_plan(imported).await?.collect().await?,
    )?
    .to_string();
    assert_eq!(actual, expected);

    Ok(())
}

fn source_string(value: &str) -> payload::SourceExpression {
    payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::InputExpression(
            Expression {
                rex_type: Some(RexType::Literal(proto::expression::Literal {
                    literal_type: Some(proto::expression::literal::LiteralType::String(
                        value.to_string(),
                    )),
                    nullable: true,
                    type_variation_reference: 0,
                })),
            },
        )),
    }
}

#[tokio::test]
async fn like_decodes_variants_and_preserves_static_define_analysis() -> Result<()> {
    for (negated, case_insensitive, similar, escape_char) in [
        (false, false, false, None),
        (true, true, false, Some("!")),
        (false, false, false, Some("§")),
        (false, false, true, None),
        (true, false, true, Some("!")),
    ] {
        let mut payload = base_payload();
        payload.definitions[0].predicate = Some(payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
                negated,
                expr: Some(Box::new(pattern_field("A", 0))),
                pattern: Some(Box::new(source_string("a%"))),
                escape_char: escape_char.map(str::to_string),
                case_insensitive,
                similar,
            })),
        });
        let decoded = decode_test_detail(&encode_detail(payload)).await?;
        assert!(matches!(
            &decoded.spec.definitions[0].predicate,
            BoundMatchExpr::Like {
                negated: got_negated,
                escape_char: got_escape,
                case_insensitive: got_ci,
                similar: got_similar,
                ..
            } if *got_negated == negated
                && *got_escape == escape_char.and_then(|s| s.chars().next())
                && *got_ci == case_insensitive
                && *got_similar == similar
        ));
    }

    // Pure-input Kind::Like in DEFINE still analyzes as static (no match-aware DEFINE required).
    let mut payload = base_payload();
    payload.definitions[0].predicate = Some(payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
            negated: false,
            expr: Some(Box::new(input_field(0))),
            pattern: Some(Box::new(source_string("a%"))),
            escape_char: None,
            case_insensitive: false,
            similar: false,
        })),
    });
    payload.definitions[1].predicate = Some(payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Binary(
            payload::BinaryExpr {
                left: Some(Box::new(input_field(2))),
                op: payload::BinaryOperator::Gt as i32,
                right: Some(Box::new(source_i64(10))),
            },
        )),
    });
    let decoded = decode_test_detail(&encode_detail(payload)).await?;
    let ctx = context_with_input().await?;
    let input = ctx.table("t").await?.into_unoptimized_plan();
    let mut planning_context = DefaultMatchRecognizePlanningContext::default();
    let requirements = analyze_match_recognize_requirements(
        &mut planning_context,
        &input,
        &decoded.spec,
        decoded.capabilities,
    )?;
    assert!(!requirements.requires_match_aware_defines());
    Ok(())
}

#[tokio::test]
async fn like_rejects_malformed_wire_payloads() -> Result<()> {
    let cases = [
        (
            payload::LikeExpr {
                negated: false,
                expr: None,
                pattern: Some(Box::new(source_string("a%"))),
                escape_char: None,
                case_insensitive: false,
                similar: false,
            },
            "LIKE expression missing expr",
        ),
        (
            payload::LikeExpr {
                negated: false,
                expr: Some(Box::new(pattern_field("A", 0))),
                pattern: None,
                escape_char: None,
                case_insensitive: false,
                similar: false,
            },
            "LIKE pattern expression missing pattern",
        ),
        (
            payload::LikeExpr {
                negated: false,
                expr: Some(Box::new(pattern_field("A", 0))),
                pattern: Some(Box::new(source_string("a%"))),
                escape_char: Some(String::new()),
                case_insensitive: false,
                similar: false,
            },
            "escape_char must be a single character",
        ),
        (
            payload::LikeExpr {
                negated: false,
                expr: Some(Box::new(pattern_field("A", 0))),
                pattern: Some(Box::new(source_string("a%"))),
                escape_char: Some("ab".into()),
                case_insensitive: false,
                similar: false,
            },
            "escape_char must be a single character",
        ),
        (
            payload::LikeExpr {
                negated: false,
                expr: Some(Box::new(pattern_field("A", 0))),
                pattern: Some(Box::new(source_string("a%"))),
                escape_char: Some("§§".into()),
                case_insensitive: false,
                similar: false,
            },
            "escape_char must be a single character",
        ),
        (
            payload::LikeExpr {
                negated: false,
                expr: Some(Box::new(pattern_field("A", 0))),
                pattern: Some(Box::new(source_string("a%"))),
                escape_char: None,
                case_insensitive: true,
                similar: true,
            },
            "SIMILAR TO does not support case_insensitive",
        ),
    ];

    for (like, expected_fragment) in cases {
        let mut payload = base_payload();
        payload.definitions[0].predicate = Some(payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Like(like)),
        });
        let error = decode_test_detail(&encode_detail(payload))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &error,
                datafusion::common::DataFusionError::Plan(message)
                if message.contains(expected_fragment)
            ),
            "expected '{expected_fragment}', got: {error}"
        );
    }
    Ok(())
}

#[test]
fn like_respects_source_depth_budget() -> Result<()> {
    let chain = |levels| {
        let mut expression = pattern_field("B", 0);
        for _ in 0..levels {
            expression = payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
                    negated: false,
                    expr: Some(Box::new(expression)),
                    pattern: Some(Box::new(input_field(0))),
                    escape_char: None,
                    case_insensitive: false,
                    similar: false,
                })),
            };
        }
        payload::MatchRecognizeRel {
            partition_expressions: vec![expression],
            ..Default::default()
        }
    };
    let within_limit = chain(wire::MAX_SOURCE_DEPTH - 1);
    assert_eq!(
        wire::decode_detail(&within_limit.encode_to_vec())?,
        within_limit
    );
    let error =
        wire::decode_detail(&chain(wire::MAX_SOURCE_DEPTH).encode_to_vec()).unwrap_err();
    assert!(error.to_string().contains("exceeds depth"), "{error}");
    Ok(())
}

#[tokio::test]
async fn like_ilike_similar_to_escape_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    let batch = RecordBatch::try_from_iter(vec![
        ("ts", Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])) as _),
        (
            "name",
            Arc::new(StringArray::from(vec![
                Some("apple"),
                Some("x_one"),
                Some("X2"),
                Some("y_end"),
                None,
            ])) as _,
        ),
        (
            "mask",
            Arc::new(StringArray::from(vec![
                Some("z%"),
                Some("a%"),
                Some("a%"),
                Some("x%"),
                Some("a%"),
            ])) as _,
        ),
    ])?;
    ctx.register_batch("t_like", batch)?;

    let structured_queries = [
        // ONE ROW PER MATCH covering LIKE, NOT LIKE, ILIKE, NOT ILIKE, ESCAPE '\'
        // in DEFINE, PREV(), LAST(), and dynamic pattern column in MEASURES.
        "SELECT m_like, m_nlike, m_ilike, m_nilike, m_dyn
         FROM t_like MATCH_RECOGNIZE (
             ORDER BY ts
             MEASURES
                 LAST(b.name) LIKE 'x%' AS m_like,
                 LAST(b.name) NOT LIKE 'z%' AS m_nlike,
                 LAST(b.name) ILIKE 'X%' AS m_ilike,
                 LAST(b.name) NOT ILIKE 'Z%' AS m_nilike,
                 a.name LIKE b.mask AS m_dyn
             ONE ROW PER MATCH
             PATTERN (a b+)
             DEFINE
                 a AS a.name LIKE 'a%' AND a.name NOT LIKE 'z%',
                 b AS (b.name LIKE 'x\\_%' ESCAPE '\\' OR b.name ILIKE 'X%')
                     AND b.name NOT ILIKE 'Z%'
                     AND PREV(name) LIKE '%'
         )",
        // ALL ROWS PER MATCH covering SIMILAR TO and NOT SIMILAR TO in DEFINE plus
        // ILIKE and navigation LIKE in MEASURES.
        "SELECT ts, cl, is_x, prev_not_z
         FROM t_like MATCH_RECOGNIZE (
             ORDER BY ts
             MEASURES
                 CLASSIFIER() AS cl,
                 b.name ILIKE 'X%' AS is_x,
                 PREV(name) NOT LIKE 'z%' AS prev_not_z
             ALL ROWS PER MATCH
             PATTERN (a b+)
             DEFINE
                 a AS a.name NOT SIMILAR TO '(x|X)%',
                 b AS b.name SIMILAR TO '(x|X|y)%'
         ) ORDER BY ts",
    ];
    for sql in structured_queries {
        let df = ctx.sql(sql).await?;
        let expected = pretty_format_batches(&df.clone().collect().await?)?.to_string();
        let exported =
            to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())?;
        let imported =
            from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
        let actual = pretty_format_batches(
            &ctx.execute_logical_plan(imported).await?.collect().await?,
        )?
        .to_string();
        assert_eq!(actual, expected, "mismatch for query:\n{sql}");
    }

    // Pure-input LIKE stays on InputExpression (not structured Kind::Like).
    let pure_input_sql = "SELECT ts FROM t_like MATCH_RECOGNIZE (
        ORDER BY ts
        MEASURES LAST(b.ts) AS ts
        ONE ROW PER MATCH
        PATTERN (a b+)
        DEFINE b AS name LIKE 'x%'
    )";
    let df = ctx.sql(pure_input_sql).await?;
    let expected = pretty_format_batches(&df.clone().collect().await?)?.to_string();
    let exported =
        to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())?;
    let payload = root_payload(&exported)?;
    let b_def = payload
        .definitions
        .iter()
        .find(|def| def.symbol.eq_ignore_ascii_case("b"))
        .expect("B definition");
    assert!(matches!(
        b_def.predicate.as_ref().and_then(|expr| expr.kind.as_ref()),
        Some(payload::source_expression::Kind::InputExpression(_))
    ));
    let imported =
        from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
    let actual = pretty_format_batches(
        &ctx.execute_logical_plan(imported).await?.collect().await?,
    )?
    .to_string();
    assert_eq!(actual, expected);

    // Non-backslash LIKE ESCAPE (ASCII and non-ASCII) and SIMILAR TO ESCAPE round-trip
    // cleanly at the logical Substrait layer (DataFusion's physical planner currently
    // rejects executing custom escape characters other than '\\' on LIKE or any escape
    // on SIMILAR TO).
    for (sql, expected_escape, expected_similar) in [
        (
            "SELECT ts FROM t_like MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES LAST(b.ts) AS ts
                ONE ROW PER MATCH
                PATTERN (a b+)
                DEFINE b AS b.name LIKE 'x!_%' ESCAPE '!'
            )",
            "!",
            false,
        ),
        (
            "SELECT ts FROM t_like MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES LAST(b.ts) AS ts
                ONE ROW PER MATCH
                PATTERN (a b+)
                DEFINE b AS b.name LIKE 'x§_%' ESCAPE '§'
            )",
            "§",
            false,
        ),
        (
            "SELECT ts FROM t_like MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES LAST(b.ts) AS ts
                ONE ROW PER MATCH
                PATTERN (a b+)
                DEFINE b AS b.name SIMILAR TO '(x|y)%' ESCAPE '!'
            )",
            "!",
            true,
        ),
    ] {
        let df = ctx.sql(sql).await?;
        let exported =
            to_substrait_plan_with_match_recognize(df.logical_plan(), &ctx.state())?;
        let payload = root_payload(&exported)?;
        let b_def = payload
            .definitions
            .iter()
            .find(|def| def.symbol.eq_ignore_ascii_case("b"))
            .expect("B definition");
        assert!(matches!(
            b_def.predicate.as_ref().and_then(|expr| expr.kind.as_ref()),
            Some(payload::source_expression::Kind::Like(like))
                if like.escape_char.as_deref() == Some(expected_escape)
                    && like.similar == expected_similar
        ));
        let imported =
            from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
        let reexported = to_substrait_plan_with_match_recognize(&imported, &ctx.state())?;
        let reparsed = root_payload(&reexported)?;
        assert_eq!(reparsed.definitions, payload.definitions);
    }

    // CompletePlan (semantic_node = false) payloads from external producers execute
    // pure-input Kind::Like in DEFINE as static and SIMILAR TO / ESCAPE '\' in MEASURES.
    let mut external = base_payload();
    external.definitions[0].predicate = Some(payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
            negated: false,
            expr: Some(Box::new(input_field(0))),
            pattern: Some(Box::new(source_string("ac%"))),
            escape_char: None,
            case_insensitive: false,
            similar: false,
        })),
    });
    external.definitions[1].predicate = Some(payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Binary(
            payload::BinaryExpr {
                left: Some(Box::new(input_field(2))),
                op: payload::BinaryOperator::Gt as i32,
                right: Some(Box::new(source_i64(10))),
            },
        )),
    });
    external.measures = vec![
        payload::RowPatternMeasure {
            name: Some("esc_ok".into()),
            expression: Some(payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
                    negated: false,
                    expr: Some(Box::new(pattern_field("B", 0))),
                    pattern: Some(Box::new(source_string("a\\c%"))),
                    escape_char: Some("\\".into()),
                    case_insensitive: false,
                    similar: false,
                })),
            }),
        },
        payload::RowPatternMeasure {
            name: Some("sim_ok".into()),
            expression: Some(payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
                    negated: false,
                    expr: Some(Box::new(pattern_field("B", 0))),
                    pattern: Some(Box::new(source_string("(ac|bd)%"))),
                    escape_char: None,
                    case_insensitive: false,
                    similar: true,
                })),
            }),
        },
    ];
    external.output_schema = Some(named_struct(vec![
        ("company", string_type()),
        ("esc_ok", bool_type()),
        ("sim_ok", bool_type()),
    ]));
    let imported = from_substrait_plan_with_match_recognize(
        &ctx.state(),
        &plan_for_payload(external),
    )
    .await?;
    let batches = ctx.execute_logical_plan(imported).await?.collect().await?;
    assert_eq!(
        pretty_format_batches(&batches)?.to_string(),
        "+---------+--------+--------+\n\
         | company | esc_ok | sim_ok |\n\
         +---------+--------+--------+\n\
         | acme    | true   | true   |\n\
         +---------+--------+--------+"
    );

    // Optimized plans whose prepared static projections were simplified or
    // precomputed for LIKE (constant equality, '%', '%%', ESCAPE '\') and
    // SIMILAR TO must still peel cleanly on Substrait export.
    for predicate in [
        "A.name LIKE 'x1'",
        "A.name LIKE 'x_1'",
        "A.name LIKE '%'",
        "A.name LIKE '%%x%%'",
        "A.name LIKE 'x\\_%' ESCAPE '\\'",
        "A.name LIKE arrow_cast('x1', 'Utf8View')",
        "A.name SIMILAR TO '(x|y)%'",
    ] {
        let sql = format!(
            "SELECT mn FROM t_like
             MATCH_RECOGNIZE (
               ORDER BY ts
               MEASURES MATCH_NUMBER() AS mn
               ONE ROW PER MATCH
               PATTERN (A B)
               DEFINE A AS {predicate}, B AS B.ts > 0
             )"
        );
        let logical = ctx.state().create_logical_plan(&sql).await?;
        let optimized = ctx.state().optimize(&logical)?;
        let exported = to_substrait_plan_with_match_recognize(&optimized, &ctx.state())?;
        let imported =
            from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
        let expected = ctx.execute_logical_plan(logical).await?.collect().await?;
        let actual = ctx.execute_logical_plan(imported).await?.collect().await?;
        assert_eq!(
            pretty_format_batches(&actual)?.to_string(),
            pretty_format_batches(&expected)?.to_string(),
            "optimized export round-trip mismatch for {predicate}"
        );
    }

    Ok(())
}
