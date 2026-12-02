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
use crate::new_match_recognize_context;
use datafusion::arrow::array::{Int64Array, StringArray};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::Column;
use datafusion::logical_expr::{LogicalPlanBuilder, col, lit};
use datafusion::prelude::SessionContext;
use datafusion_substrait::substrait::proto::expression::RexType;
use datafusion_substrait::substrait::proto::plan_rel;
use datafusion_substrait::substrait::proto::read_rel::{NamedTable, ReadType};
use datafusion_substrait::substrait::proto::rel::RelType;
use datafusion_substrait::substrait::proto::r#type;
use datafusion_substrait::substrait::proto::{
    Expression, NamedStruct, PlanRel, ReadRel, Rel, RelCommon, Type,
};

fn input_field(index: u32) -> payload::SourceExpression {
    payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::InputField(index)),
    }
}

fn pattern_field(symbol: &str, index: u32) -> payload::SourceExpression {
    payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::PatternField(
            payload::PatternFieldRef {
                symbol: symbol.to_string(),
                input_field: Some(index),
            },
        )),
    }
}

fn metadata(function: payload::MetadataFunction) -> payload::SourceExpression {
    payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Metadata(function as i32)),
    }
}

fn simple_pattern() -> payload::RowPattern {
    payload::RowPattern {
        kind: Some(payload::row_pattern::Kind::List(payload::PatternList {
            kind: payload::PatternListKind::Concat as i32,
            patterns: vec![
                payload::RowPattern {
                    kind: Some(payload::row_pattern::Kind::NamedSymbol(
                        payload::NamedSymbol {
                            name: "A".to_string(),
                        },
                    )),
                },
                payload::RowPattern {
                    kind: Some(payload::row_pattern::Kind::Repetition(
                        payload::PatternRepetition {
                            pattern: Some(Box::new(payload::RowPattern {
                                kind: Some(payload::row_pattern::Kind::NamedSymbol(
                                    payload::NamedSymbol {
                                        name: "B".to_string(),
                                    },
                                )),
                            })),
                            quantifier: payload::RepetitionQuantifier::OneOrMore as i32,
                            lower: 0,
                            upper: 0,
                        },
                    )),
                },
            ],
        })),
    }
}

fn i64_type() -> Type {
    Type {
        kind: Some(r#type::Kind::I64(r#type::I64 {
            type_variation_reference: 0,
            nullability: r#type::Nullability::Nullable as i32,
        })),
    }
}

fn string_type() -> Type {
    Type {
        kind: Some(r#type::Kind::String(r#type::String {
            type_variation_reference: 0,
            nullability: r#type::Nullability::Nullable as i32,
        })),
    }
}

fn bool_type() -> Type {
    Type {
        kind: Some(r#type::Kind::Bool(r#type::Boolean {
            type_variation_reference: 0,
            nullability: r#type::Nullability::Nullable as i32,
        })),
    }
}

fn named_struct(fields: Vec<(&str, Type)>) -> NamedStruct {
    NamedStruct {
        names: fields.iter().map(|(name, _)| name.to_string()).collect(),
        r#struct: Some(r#type::Struct {
            types: fields.into_iter().map(|(_, typ)| typ).collect(),
            nullability: r#type::Nullability::Nullable as i32,
            type_variation_reference: 0,
        }),
    }
}

fn derived_output_contract() -> payload::OutputContract {
    payload::OutputContract {
        kind: Some(payload::output_contract::Kind::Derived(
            payload::DerivedOutput {},
        )),
    }
}

fn encode_detail(payload: payload::MatchRecognizeRel) -> Any {
    Any {
        type_url: MATCH_RECOGNIZE_TYPE_URL.to_string(),
        value: payload.encode_to_vec().into(),
    }
}

fn test_state() -> SessionState {
    datafusion::execution::SessionStateBuilder::new()
        .with_default_features()
        .build()
}

fn source_i64(value: i64) -> payload::SourceExpression {
    payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::InputExpression(
            Expression {
                rex_type: Some(RexType::Literal(proto::expression::Literal {
                    literal_type: Some(proto::expression::literal::LiteralType::I64(
                        value,
                    )),
                    nullable: true,
                    type_variation_reference: 0,
                })),
            },
        )),
    }
}

fn base_payload() -> payload::MatchRecognizeRel {
    payload::MatchRecognizeRel {
        schema_version: Some(0),
        required_features: vec![
            MATCH_RECOGNIZE_EXTENSION_FEATURE.to_string(),
            MATCH_RECOGNIZE_POSITIONAL_FIELD_REFS_FEATURE.to_string(),
        ],
        partition_expressions: vec![input_field(0)],
        sorts: vec![payload::SourceSortExpr {
            expr: Some(input_field(1)),
            direction: payload::SortDirection::Asc as i32,
            null_ordering: payload::NullOrdering::Last as i32,
        }],
        rows_per_match: payload::RowsPerMatch::OneRow as i32,
        after_match_skip: Some(payload::AfterMatchSkip {
            kind: payload::AfterMatchSkipKind::PastLastRow as i32,
            symbol: String::new(),
        }),
        pattern: Some(simple_pattern()),
        symbols: vec!["A".to_string(), "B".to_string()],
        definitions: vec![
            payload::PatternDefinition {
                symbol: "A".to_string(),
                predicate: Some(payload::SourceExpression {
                    kind: Some(payload::source_expression::Kind::Binary(
                        payload::BinaryExpr {
                            left: Some(Box::new(input_field(2))),
                            op: payload::BinaryOperator::Gt as i32,
                            right: Some(Box::new(source_i64(0))),
                        },
                    )),
                }),
            },
            payload::PatternDefinition {
                symbol: "B".to_string(),
                predicate: Some(payload::SourceExpression {
                    kind: Some(payload::source_expression::Kind::Binary(
                        payload::BinaryExpr {
                            left: Some(Box::new(pattern_field("B", 2))),
                            op: payload::BinaryOperator::Gt as i32,
                            right: Some(Box::new(source_i64(10))),
                        },
                    )),
                }),
            },
        ],
        measures: vec![payload::RowPatternMeasure {
            name: Some("last_price".to_string()),
            expression: Some(pattern_field("B", 2)),
        }],
        output_schema: Some(named_struct(vec![
            ("company", string_type()),
            ("last_price", i64_type()),
        ])),
        output_contract: Some(derived_output_contract()),
        semantic_node: false,
        semantic_node_finalizes_one_row: false,
        retained_passthrough_input_fields: vec![],
        prepared_output_fields: vec![],
        summary_output_fields: vec![],
    }
}

fn payload_with_measure_aggregate_order_by(
    null_ordering: payload::NullOrdering,
) -> payload::MatchRecognizeRel {
    let mut payload = base_payload();
    payload.measures = vec![payload::RowPatternMeasure {
        name: Some("sum_price".to_string()),
        expression: Some(payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::Aggregate(
                payload::AggregateCall {
                    name: "sum".to_string(),
                    args: vec![pattern_field("B", 2)],
                    distinct: false,
                    filter: None,
                    order_by: vec![payload::SourceSortExpr {
                        expr: Some(input_field(1)),
                        direction: payload::SortDirection::Asc as i32,
                        null_ordering: null_ordering as i32,
                    }],
                    null_treatment: payload::NullTreatment::Unspecified as i32,
                    wildcard_symbol: None,
                },
            )),
        }),
    }];
    payload.output_schema = Some(named_struct(vec![
        ("company", string_type()),
        ("sum_price", i64_type()),
    ]));
    payload
}

fn test_schema() -> DFSchema {
    DFSchema::try_from(Schema::new(vec![
        Field::new("company", DataType::Utf8, true),
        Field::new("ts", DataType::Int64, true),
        Field::new("price", DataType::Int64, true),
    ]))
    .unwrap()
}

async fn context_with_input() -> Result<SessionContext> {
    let builder =
        datafusion::execution::SessionStateBuilder::new().with_default_features();
    let ctx = new_match_recognize_context(builder)?;
    let batch = RecordBatch::try_from_iter(vec![
        (
            "company",
            Arc::new(StringArray::from(vec!["acme", "acme", "acme"])) as _,
        ),
        ("ts", Arc::new(Int64Array::from(vec![1, 2, 3])) as _),
        ("price", Arc::new(Int64Array::from(vec![10, 12, 14])) as _),
    ])?;
    ctx.register_batch("t", batch)?;
    Ok(ctx)
}

fn plan_for_payload(payload: payload::MatchRecognizeRel) -> Plan {
    Plan {
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Rel(Rel {
                rel_type: Some(RelType::ExtensionSingle(Box::new(ExtensionSingleRel {
                    common: None,
                    input: Some(Box::new(Rel {
                        rel_type: Some(RelType::Read(Box::new(ReadRel {
                            common: None,
                            base_schema: Some(named_struct(vec![
                                ("company", string_type()),
                                ("ts", i64_type()),
                                ("price", i64_type()),
                            ])),
                            filter: None,
                            best_effort_filter: None,
                            projection: None,
                            advanced_extension: None,
                            read_type: Some(ReadType::NamedTable(NamedTable {
                                names: vec!["t".to_string()],
                                advanced_extension: None,
                            })),
                        }))),
                    })),
                    detail: Some(encode_detail(payload)),
                }))),
            })),
        }],
        expected_type_urls: vec![MATCH_RECOGNIZE_TYPE_URL.to_string()],
        ..Default::default()
    }
}

fn root_rel(plan: &Plan) -> &Rel {
    let Some(plan_rel::RelType::Root(root)) =
        plan.relations.first().and_then(|rel| rel.rel_type.as_ref())
    else {
        panic!("expected root relation");
    };
    root.input.as_ref().expect("root input")
}

fn decode_detail_payload(detail: &Any) -> Result<payload::MatchRecognizeRel> {
    payload::MatchRecognizeRel::decode(detail.value.as_ref())
        .map_err(|err| datafusion::common::DataFusionError::Plan(err.to_string()))
}

fn root_payload(plan: &Plan) -> Result<payload::MatchRecognizeRel> {
    let mut details = Vec::new();
    collect_match_recognize_details(root_rel(plan), &mut details);
    let [detail] = details.as_slice() else {
        panic!("expected exactly one MATCH_RECOGNIZE detail");
    };
    decode_detail_payload(detail)
}

fn collect_match_recognize_details<'a>(rel: &'a Rel, out: &mut Vec<&'a Any>) {
    match rel.rel_type.as_ref().expect("rel type") {
        RelType::ExtensionSingle(extension) => {
            if let Some(detail) = extension.detail.as_ref()
                && detail.type_url == MATCH_RECOGNIZE_TYPE_URL
            {
                out.push(detail);
            }
            if let Some(input) = extension.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Project(project) => {
            if let Some(input) = project.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Filter(filter) => {
            if let Some(input) = filter.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Fetch(fetch) => {
            if let Some(input) = fetch.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Aggregate(aggregate) => {
            if let Some(input) = aggregate.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Sort(sort) => {
            if let Some(input) = sort.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Window(window) => {
            if let Some(input) = window.input.as_ref() {
                collect_match_recognize_details(input, out);
            }
        }
        RelType::Set(set) => {
            for input in &set.inputs {
                collect_match_recognize_details(input, out);
            }
        }
        _ => {}
    }
}

mod codec;
mod roundtrip;

mod define_admission;
