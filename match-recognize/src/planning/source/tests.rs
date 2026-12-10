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

use std::sync::Arc;

use crate::core::{
    AfterMatchSkip, MatchRecognizeDefinition, MatchRecognizeMeasure,
    MatchRecognizeNamedExpression, MatchRecognizeOutputContract, Pattern, RowsPerMatch,
    Symbol,
};
use datafusion::arrow::datatypes::{DataType, Field, Metadata, Schema};
use datafusion::common::{Column, DFSchema, Result, ScalarValue, TableReference};
use datafusion::logical_expr::{EmptyRelation, Expr, LogicalPlan, Operator};

use super::*;
use crate::planning::DefaultMatchRecognizePlanningContext;
use crate::planning::expressions::test_support::bound_binary;
use crate::planning::logical::BoundMatchSource;

fn arrow_schema(fields: &[&str]) -> Schema {
    Schema::new(
        fields
            .iter()
            .map(|name| Field::new(*name, DataType::Int64, true))
            .collect::<Vec<_>>(),
    )
}

fn qualified_schema(qualifier: &str, fields: &[&str]) -> DFSchema {
    DFSchema::try_from_qualified_schema(qualifier, &arrow_schema(fields))
        .expect("qualified schema")
}

fn canonicalize_default(
    schema: &DFSchema,
    spec: BoundMatchSpec,
) -> Result<CanonicalBoundMatchSpec> {
    canonicalize_bound_match_spec(
        schema,
        spec,
        MatchRecognizePlanningCapabilities::default(),
    )
}

fn base_spec(expression: BoundMatchExpr) -> BoundMatchSpec {
    BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![],
        source_rows_per_match: RowsPerMatch::OneRow,
        after_match_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
        symbols: vec!["A".to_string()],
        definitions: vec![],
        measures: vec![MatchRecognizeMeasure {
            name: Some("m".to_string()),
            expression,
        }],
        output: MatchRecognizeOutputContract::Derived,
    }
}

#[test]
fn source_and_low_level_builders_reject_caller_possessive_markers() -> Result<()> {
    use crate::core::{MatchRecognizeOutputSpec, RepetitionQuantifier, symbol_col_name};
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput, MatchRecognize,
    };
    use datafusion::logical_expr::lit;

    let source_input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(qualified_schema("t", &["price"])),
    });
    let low_level_input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::try_from(Schema::new(vec![Field::new(
            symbol_col_name("A"),
            DataType::Boolean,
            false,
        )]))?),
    });
    let low_level_program = |pattern| LogicalMatchProgramInput {
        partition_by: vec![],
        order_by: vec![],
        after_skip: AfterMatchSkip::PastLastRow,
        pattern,
        symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
        match_aware: None,
        output: LogicalMatchOutput::rows(
            RowsPerMatch::OneRow,
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        ),
        symbol_relationships: crate::planning::SymbolRelationships::default(),
    };
    let named = || Pattern::Symbol(Symbol::Named("A".into()));
    for quantifier in [
        RepetitionQuantifier::ZeroOrMorePossessive,
        RepetitionQuantifier::OneOrMorePossessive,
        RepetitionQuantifier::AtMostOnePossessive,
        RepetitionQuantifier::ExactlyPossessive(2),
        RepetitionQuantifier::AtLeastPossessive(2),
        RepetitionQuantifier::AtMostPossessive(2),
        RepetitionQuantifier::RangePossessive(1, 3),
    ] {
        let repeated = Pattern::Repetition(Box::new(named()), quantifier);
        for pattern in [
            repeated.clone(),
            Pattern::Group(Box::new(repeated.clone())),
            Pattern::Concat(vec![named(), repeated.clone()]),
            Pattern::Alternation(vec![named(), repeated.clone()]),
            Pattern::Repetition(Box::new(repeated), RepetitionQuantifier::Exactly(2)),
        ] {
            let mut spec =
                base_spec(BoundMatchExpr::InputColumn(Column::from_name("price")));
            spec.pattern = pattern.clone();
            let source_error = BoundMatchSource::try_new(
                &mut DefaultMatchRecognizePlanningContext::new(),
                source_input.clone(),
                spec,
                MatchRecognizePlanningCapabilities::default(),
            )
            .expect_err("source must reject caller-supplied optimizer markers");
            let low_level_error = MatchRecognize::try_new(
                low_level_input.clone(),
                low_level_program(pattern.clone()),
            )
            .expect_err("low-level public construction must apply the same boundary");
            for error in [source_error, low_level_error] {
                assert!(
                    error.to_string().contains("internal optimizer markers"),
                    "{pattern}: {error}"
                );
            }
        }
    }

    for quantifier in [
        RepetitionQuantifier::OneOrMore,
        RepetitionQuantifier::OneOrMoreReluctant,
    ] {
        let pattern = Pattern::Repetition(Box::new(named()), quantifier);
        let mut spec = base_spec(BoundMatchExpr::InputColumn(Column::from_name("price")));
        spec.pattern = pattern.clone();
        BoundMatchSource::try_new(
            &mut DefaultMatchRecognizePlanningContext::new(),
            source_input.clone(),
            spec,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        MatchRecognize::try_new(low_level_input.clone(), low_level_program(pattern))?;
    }
    Ok(())
}

#[test]
fn shared_expression_tree_maps_only_adapter_owned_leaves() -> Result<()> {
    type ParsedExpr = MatchExpr<&'static str, &'static str, (&'static str, &'static str)>;

    let parsed = ParsedExpr::Binary {
        left: Box::new(ParsedExpr::InputExpr("price + tax")),
        op: Operator::Gt,
        right: Box::new(ParsedExpr::Navigation(MatchNavigation::Prev {
            expr: Box::new(ParsedExpr::PatternField(("A", "price"))),
            offset: Some(Box::new(ParsedExpr::InputColumn("offset"))),
            default: Some(Box::new(ParsedExpr::Literal(ScalarValue::Int64(Some(0))))),
        })),
    };

    let mut mapped_inputs = 0;
    let mut mapped_columns = 0;
    let mut mapped_patterns = 0;
    let bound = parsed.try_map_adapter_parts(
        &mut |input| {
            mapped_inputs += 1;
            Ok(input.to_ascii_uppercase())
        },
        &mut |column| {
            mapped_columns += 1;
            Ok(column.to_ascii_uppercase())
        },
        &mut |(symbol, column)| {
            mapped_patterns += 1;
            Ok(format!("{symbol}.{column}"))
        },
        &mut |data_type| Ok(data_type),
    )?;

    assert_eq!((mapped_inputs, mapped_columns, mapped_patterns), (1, 1, 1));

    let expected: MatchExpr<String, String, String> = MatchExpr::Binary {
        left: Box::new(MatchExpr::InputExpr("PRICE + TAX".into())),
        op: Operator::Gt,
        right: Box::new(MatchExpr::Navigation(MatchNavigation::Prev {
            expr: Box::new(MatchExpr::PatternField("A.price".into())),
            offset: Some(Box::new(MatchExpr::InputColumn("OFFSET".into()))),
            default: Some(Box::new(MatchExpr::Literal(ScalarValue::Int64(Some(0))))),
        })),
    };
    assert_eq!(bound, expected);
    Ok(())
}

#[test]
fn canonicalizes_unqualified_columns_to_schema_qualifier() -> Result<()> {
    let schema = qualified_schema("t", &["company", "price"]);
    let spec = BoundMatchSpec {
        partition_by: vec![BoundMatchExpr::InputColumn(Column::from_name("company"))],
        ..base_spec(BoundMatchExpr::PatternField(MatchPatternFieldRef {
            symbol: "A".to_string(),
            column: Column::from_name("price"),
        }))
    };

    let canonical = canonicalize_default(&schema, spec)?;
    let canonical = canonical.as_spec();

    assert_eq!(
        canonical.partition_by,
        [BoundMatchExpr::InputColumn(Column::new(
            Some("t"),
            "company"
        ))]
    );
    Ok(())
}

#[test]
fn canonicalizes_deep_binary_chains_without_reordering_operands() -> Result<()> {
    let mut fields = vec!["price".to_string()];
    fields.extend((0..96).map(|index| format!("value_{index}")));
    let field_refs = fields.iter().map(String::as_str).collect::<Vec<_>>();
    let schema = qualified_schema("t", &field_refs);
    for right_deep in [false, true] {
        let mut expr = BoundMatchExpr::PatternField(MatchPatternFieldRef {
            symbol: "a".to_string(),
            column: Column::from_name("price"),
        });
        for index in 0..96 {
            let column = Column::from_name(format!("value_{index}"));
            let input = if index % 2 == 0 {
                BoundMatchExpr::InputColumn(column)
            } else {
                BoundMatchExpr::InputExpr(Expr::Column(column))
            };
            let (left, right) = if right_deep {
                (input, expr)
            } else {
                (expr, input)
            };
            expr = bound_binary(left, Operator::Minus, right);
        }
        let canonical = canonicalize_default(&schema, base_spec(expr))?;
        let mut expr = &canonical.as_spec().measures[0].expression;
        for index in (0..96).rev() {
            let BoundMatchExpr::Binary { left, op, right } = expr else {
                panic!("expected binary chain at {index}");
            };
            assert_eq!(*op, Operator::Minus);
            let (next, input) = if right_deep {
                (right, left)
            } else {
                (left, right)
            };
            let column = Column::new(Some("t"), format!("value_{index}"));
            let expected = if index % 2 == 0 {
                BoundMatchExpr::InputColumn(column)
            } else {
                BoundMatchExpr::InputExpr(Expr::Column(column))
            };
            assert_eq!(input.as_ref(), &expected);
            expr = next;
        }
        assert_eq!(
            expr,
            &BoundMatchExpr::PatternField(MatchPatternFieldRef {
                symbol: "A".to_string(),
                column: Column::new(Some("t"), "price"),
            })
        );
    }
    Ok(())
}

#[test]
fn binary_canonicalization_reports_isolated_unknown_symbols() {
    let schema = qualified_schema("t", &["price"]);
    let field = |symbol: &str| {
        BoundMatchExpr::PatternField(MatchPatternFieldRef {
            symbol: symbol.to_string(),
            column: Column::from_name("price"),
        })
    };
    for (left, right, expected) in [
        ("missing_left", "a", "missing_left"),
        ("a", "missing_right", "missing_right"),
    ] {
        let error = canonicalize_default(
            &schema,
            base_spec(bound_binary(field(left), Operator::Minus, field(right))),
        )
        .expect_err("unknown pattern symbol should fail")
        .to_string();
        assert!(
            error.contains(&format!("pattern field symbol '{expected}'")),
            "{error}"
        );
    }
}

fn on_small_stack<R: Send + 'static>(
    name: &str,
    f: impl FnOnce() -> R + Send + 'static,
) -> R {
    std::thread::Builder::new()
        .name(name.into())
        .stack_size(512 * 1024)
        .spawn(f)
        .expect("small-stack test thread")
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
}

type AdapterExpr = MatchExpr<usize, (), (), ()>;

fn adapter_binary(left: AdapterExpr, op: Operator, right: AdapterExpr) -> AdapterExpr {
    AdapterExpr::Binary {
        left: Box::new(left),
        op,
        right: Box::new(right),
    }
}

fn adapter_chain(
    start: usize,
    terms: usize,
    op: Operator,
    right_deep: bool,
) -> AdapterExpr {
    let leaf = AdapterExpr::InputExpr;
    if right_deep {
        (start..start + terms - 1)
            .rev()
            .fold(leaf(start + terms - 1), |r, i| {
                adapter_binary(leaf(i), op, r)
            })
    } else {
        (start + 1..start + terms)
            .fold(leaf(start), |l, i| adapter_binary(l, op, leaf(i)))
    }
}

fn assert_adapter_chain(
    expr: AdapterExpr,
    start: usize,
    terms: usize,
    expected_op: Operator,
    right_deep: bool,
) {
    // Tear down iteratively so recursive Drop cannot mask stack limits.
    let step = |expr: AdapterExpr, index: usize| {
        let AdapterExpr::Binary { left, op, right } = expr else {
            panic!("expected binary at operand {index}");
        };
        assert_eq!(op, expected_op);
        let (leaf, next) = if right_deep {
            (*left, *right)
        } else {
            (*right, *left)
        };
        assert_eq!(leaf, AdapterExpr::InputExpr(index));
        next
    };
    let (final_expr, final_index) = if right_deep {
        (
            (start..start + terms - 1).fold(expr, step),
            start + terms - 1,
        )
    } else {
        ((start + 1..start + terms).rev().fold(expr, step), start)
    };
    assert_eq!(final_expr, AdapterExpr::InputExpr(final_index));
}

fn map_adapter(
    expr: AdapterExpr,
    fail_at: Option<usize>,
) -> (Vec<usize>, Result<AdapterExpr>) {
    let mut seen = Vec::new();
    let mapped = expr.try_map_adapter_parts(
        &mut |value| {
            seen.push(value);
            if fail_at == Some(value) {
                return datafusion::common::plan_err!("stop at operand {value}");
            }
            Ok(value)
        },
        &mut Ok,
        &mut Ok,
        &mut Ok,
    );
    (seen, mapped)
}

fn assert_adapter_map_stops_at(expr: AdapterExpr, failure: usize) {
    let (seen, mapped) = map_adapter(expr, Some(failure));
    assert_eq!(seen, (0..=failure).collect::<Vec<_>>());
    assert_eq!(
        mapped.unwrap_err().to_string(),
        format!("Error during planning: stop at operand {failure}")
    );
}

fn price_col() -> BoundMatchExpr {
    BoundMatchExpr::InputColumn(Column::from_name("price"))
}

fn bound_binary_chain(
    terms: usize,
    right_deep: bool,
    first: BoundMatchExpr,
    last: BoundMatchExpr,
) -> BoundMatchExpr {
    assert!(terms >= 2);
    if right_deep {
        let tail = (1..terms - 1).fold(last, |right, _| {
            bound_binary(price_col(), Operator::Plus, right)
        });
        bound_binary(first, Operator::Plus, tail)
    } else {
        let head = (1..terms - 1).fold(first, |left, _| {
            bound_binary(left, Operator::Plus, price_col())
        });
        bound_binary(head, Operator::Plus, last)
    }
}

#[test]
fn binary_adapter_mapping_preserves_order_and_tears_down_deep_chains() -> Result<()> {
    on_small_stack("adapter binary mapping", || {
        const TERMS: usize = 2_000;
        for (right_deep, op) in [(false, Operator::And), (true, Operator::Minus)] {
            // At TERMS, the mapped left chain and unvisited right tail are both deep.
            let pair = || {
                adapter_binary(
                    adapter_chain(0, TERMS, op, right_deep),
                    Operator::Plus,
                    adapter_chain(TERMS, TERMS, op, right_deep),
                )
            };
            let (seen, mapped) = map_adapter(pair(), None);
            assert_eq!(seen, (0..2 * TERMS).collect::<Vec<_>>());
            let AdapterExpr::Binary {
                left,
                op: root_op,
                right,
            } = mapped?
            else {
                panic!("expected two mapped chains");
            };
            assert_eq!(root_op, Operator::Plus);
            assert_adapter_chain(*left, 0, TERMS, op, right_deep);
            assert_adapter_chain(*right, TERMS, TERMS, op, right_deep);

            assert_adapter_map_stops_at(pair(), TERMS);
        }
        Ok(())
    })
}

#[test]
fn binary_adapter_mapping_stops_at_the_first_operand_error() {
    on_small_stack("adapter binary mapping error", || {
        const TERMS: usize = 2_000;
        let left_chain = |start| adapter_chain(start, TERMS, Operator::Minus, false);
        for failure in [0, TERMS / 2, TERMS - 1] {
            // The right chain is still pending when mapping fails within the left.
            assert_adapter_map_stops_at(
                adapter_binary(
                    left_chain(0),
                    Operator::Minus,
                    AdapterExpr::Alias {
                        expr: Box::new(left_chain(TERMS)),
                        name: "pending".into(),
                    },
                ),
                failure,
            );
        }
        for (args, failure) in [
            (vec![AdapterExpr::InputExpr(0), left_chain(1)], 0),
            (vec![left_chain(0), AdapterExpr::InputExpr(TERMS)], TERMS),
        ] {
            assert_adapter_map_stops_at(
                AdapterExpr::ScalarFunction {
                    name: "f".into(),
                    args,
                },
                failure,
            );
        }
        // The mapped child must stay guarded until the cast mapper succeeds.
        let expr = AdapterExpr::Cast {
            expr: Box::new(left_chain(0)),
            data_type: (),
        };
        let mapped: Result<AdapterExpr> =
            expr.try_map_adapter_parts(&mut Ok, &mut Ok, &mut Ok, &mut |_| {
                datafusion::common::plan_err!("invalid cast target")
            });
        assert!(
            mapped
                .unwrap_err()
                .to_string()
                .contains("invalid cast target")
        );
    });
}

#[test]
fn try_fold_binary_tears_down_deep_trees_on_leaf_error() {
    on_small_stack("binary fold error teardown", || {
        use datafusion::logical_expr::expr::BinaryExpr;

        const TERMS: usize = 2_000;
        let schema = qualified_schema("t", &["price"]);
        let missing = || {
            BoundMatchExpr::PatternField(MatchPatternFieldRef {
                symbol: "missing".into(),
                column: Column::from_name("price"),
            })
        };
        let left_chain = |first| bound_binary_chain(TERMS, false, first, price_col());
        let right_chain = |first| bound_binary_chain(TERMS, true, first, price_col());
        let assert_err = |expr, expected: &str| {
            let error = canonicalize_default(&schema, base_spec(expr)).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        };

        // Both left-deep and right-deep trees exercise tearing down a deep
        // already-built left value and a deep unvisited right subtree.
        for expr in [
            bound_binary(
                missing(),
                Operator::Plus,
                BoundMatchExpr::Alias {
                    expr: Box::new(left_chain(price_col())),
                    name: "pending".into(),
                },
            ),
            bound_binary(
                left_chain(price_col()),
                Operator::Plus,
                left_chain(missing()),
            ),
            bound_binary(
                right_chain(price_col()),
                Operator::Plus,
                right_chain(missing()),
            ),
        ] {
            assert_err(expr, "pattern field symbol 'missing'");
        }

        // Fail before, between, and after deep siblings so both completed
        // and unvisited children must be disposed without recursive Drop.
        for failed_child in 0..3 {
            let children = || {
                (0..3)
                    .map(|index| {
                        if index == failed_child {
                            missing()
                        } else {
                            left_chain(price_col())
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let mut in_children = children().into_iter();
            let mut case_children = children().into_iter();
            let mut aggregate_children = children().into_iter();
            let mut nav_children = children().into_iter();
            let mut next_children = children().into_iter();
            let mut between_children = children().into_iter();
            let mut like_children = children().into_iter();
            for expr in [
                BoundMatchExpr::Aggregate(MatchAggregateCall {
                    name: "sum".into(),
                    args: vec![aggregate_children.next().unwrap()],
                    distinct: false,
                    filter: aggregate_children.next().map(Box::new),
                    order_by: vec![MatchExprSort {
                        expr: Box::new(aggregate_children.next().unwrap()),
                        asc: false,
                        nulls_first: true,
                    }],
                    null_treatment: None,
                    wildcard_symbol: None,
                }),
                BoundMatchExpr::Navigation(MatchNavigation::Prev {
                    expr: Box::new(nav_children.next().unwrap()),
                    offset: nav_children.next().map(Box::new),
                    default: nav_children.next().map(Box::new),
                }),
                BoundMatchExpr::Navigation(MatchNavigation::Next {
                    expr: Box::new(next_children.next().unwrap()),
                    offset: next_children.next().map(Box::new),
                    default: next_children.next().map(Box::new),
                }),
                BoundMatchExpr::Between {
                    expr: Box::new(between_children.next().unwrap()),
                    negated: false,
                    low: Box::new(between_children.next().unwrap()),
                    high: Box::new(between_children.next().unwrap()),
                },
                BoundMatchExpr::Like {
                    expr: Box::new(like_children.next().unwrap()),
                    pattern: Box::new(bound_binary(
                        like_children.next().unwrap(),
                        Operator::Plus,
                        like_children.next().unwrap(),
                    )),
                    negated: false,
                    escape_char: None,
                    case_insensitive: false,
                    similar: false,
                },
                BoundMatchExpr::ScalarFunction {
                    name: "coalesce".into(),
                    args: children(),
                },
                BoundMatchExpr::Case {
                    expr: None,
                    when_then: vec![(
                        case_children.next().unwrap(),
                        case_children.next().unwrap(),
                    )],
                    else_expr: case_children.next().map(Box::new),
                },
                BoundMatchExpr::InList {
                    expr: Box::new(in_children.next().unwrap()),
                    list: in_children.collect(),
                    negated: false,
                },
            ] {
                assert_err(expr, "pattern field symbol 'missing'");
            }
        }

        // Aggregate name/wildcard errors happen before visiting any child.
        // Every argument, filter, and ordering expression is still pending.
        for (name, wildcard_symbol, expected) in [
            ("__mr_bad", None, "reserved internal prefix"),
            ("first", None, "structured source expression"),
            (
                "count",
                Some("missing".to_string()),
                "aggregate wildcard symbol 'missing'",
            ),
        ] {
            let expr = BoundMatchExpr::Aggregate(MatchAggregateCall {
                name: name.into(),
                args: vec![left_chain(price_col())],
                distinct: false,
                filter: Some(Box::new(right_chain(price_col()))),
                order_by: vec![MatchExprSort {
                    expr: Box::new(left_chain(price_col())),
                    asc: true,
                    nulls_first: false,
                }],
                null_treatment: None,
                wildcard_symbol,
            });
            assert_err(expr, expected);
        }
        assert_err(
            BoundMatchExpr::Alias {
                expr: Box::new(left_chain(price_col())),
                name: "__mr_bad".into(),
            },
            "reserved internal prefix",
        );

        // Also verify folding into DataFusion Expr::BinaryExpr iteratively
        // tears down both pending MatchExprs and built Exprs on leaf error.
        let mut visited = 0usize;
        let expr = bound_binary(
            right_chain(price_col()),
            Operator::Plus,
            right_chain(missing()),
        );
        let error = expr
            .try_fold_binary(
                |leaf| {
                    visited += 1;
                    match leaf {
                        BoundMatchExpr::InputColumn(column) => Ok(Expr::Column(column)),
                        other => datafusion::common::plan_err!(
                            "stop at leaf {visited}: {other}"
                        ),
                    }
                },
                |left, op, right| {
                    Expr::BinaryExpr(BinaryExpr::new(Box::new(left), op, Box::new(right)))
                },
                |expr| {
                    if let Expr::BinaryExpr(BinaryExpr { left, right, .. }) = expr {
                        let mut pending = vec![left, right];
                        while let Some(expr) = pending.pop() {
                            if let Expr::BinaryExpr(BinaryExpr { left, right, .. }) =
                                *expr
                            {
                                pending.push(left);
                                pending.push(right);
                            }
                        }
                    }
                },
            )
            .expect_err("leaf error should stop binary fold");
        assert_eq!(visited, TERMS + 1);
        assert!(
            error
                .to_string()
                .contains(&format!("stop at leaf {}", TERMS + 1)),
            "{error}"
        );
    });
}

#[test]
fn deep_binary_validation_and_metadata_collection_are_iterative() {
    on_small_stack("deep binary validate and capabilities", || {
        const TERMS: usize = 4_000;
        let schema = qualified_schema("t", &["price"]);
        let compound_nav = || {
            BoundMatchExpr::Navigation(MatchNavigation::First {
                expr: Box::new(BoundMatchExpr::Navigation(MatchNavigation::Last {
                    expr: Box::new(price_col()),
                    offset: None,
                })),
                offset: None,
            })
        };
        let bad_wildcard = || {
            BoundMatchExpr::Aggregate(MatchAggregateCall {
                name: "sum".into(),
                args: vec![],
                distinct: false,
                filter: None,
                order_by: vec![],
                null_treatment: None,
                wildcard_symbol: Some("A".into()),
            })
        };

        for right_deep in [false, true] {
            let chain = |first, last| bound_binary_chain(TERMS, right_deep, first, last);
            let canonical =
                canonicalize_default(&schema, base_spec(chain(price_col(), price_col())))
                    .expect("valid deep source should canonicalize");
            assert_eq!(canonical.as_spec().measures.len(), 1);
            drop(canonical);

            let mut spec = base_spec(chain(
                BoundMatchExpr::Metadata(MatchMetadataFunction::MatchSequenceNumber),
                BoundMatchExpr::Metadata(MatchMetadataFunction::Excluded),
            ));
            let required = MatchRecognizePlanningCapabilities::required_for_spec(&spec)
                .expect("deep binary capability scan should succeed");
            assert!(required.match_sequence_number());
            assert!(required.excluded());
            let err = MatchRecognizePlanningCapabilities::restricted(false, true)
                .validate_for_spec(&spec)
                .expect_err("restricted capabilities should reject deep metadata");
            assert!(err.to_string().contains("MATCH_SEQUENCE_NUMBER"), "{err}");
            validate::validate_clause_source_expr(
                validate::SourceClause::Measures,
                &spec.measures[0].expression,
            )
            .expect("valid deep binary expression should pass validation");
            spec.measures.pop().unwrap().expression.drop_binary_tree();

            // Left-to-right error order must hold regardless of chain shape.
            for (first, last, expected) in [
                (
                    compound_nav(),
                    bad_wildcard(),
                    "only PREV/NEXT may directly wrap FIRST/LAST",
                ),
                (bad_wildcard(), compound_nav(), "only supported for COUNT"),
            ] {
                let expr = chain(first, last);
                let err = validate::validate_clause_source_expr(
                    validate::SourceClause::Measures,
                    &expr,
                )
                .expect_err("invalid deep binary expression should fail");
                assert!(err.to_string().contains(expected), "{err}");
                expr.drop_binary_tree();
            }

            // Early consuming canonicalization failures must also drop deep trees iteratively.
            let err = canonicalize_bound_match_spec(
                &schema,
                base_spec(chain(
                    BoundMatchExpr::Metadata(MatchMetadataFunction::MatchSequenceNumber),
                    BoundMatchExpr::Metadata(MatchMetadataFunction::Excluded),
                )),
                MatchRecognizePlanningCapabilities::restricted(false, true),
            )
            .expect_err(
                "consuming restricted canonicalization should reject deep metadata",
            );
            assert!(err.to_string().contains("MATCH_SEQUENCE_NUMBER"), "{err}");

            let mut dup_spec = base_spec(chain(price_col(), price_col()));
            dup_spec.symbols.push("a".into());
            let err = canonicalize_default(&schema, dup_spec).expect_err(
                "consuming canonicalization should reject duplicate symbols safely",
            );
            assert!(
                err.to_string().to_lowercase().contains("duplicate"),
                "{err}"
            );

            // End-to-end clause validation must safely dispose a binary chain
            // even when its root is a nonbinary structured expression.
            for wrapper in 0..10 {
                let expr = chain(price_col(), compound_nav());
                let expr = match wrapper {
                    0 => expr,
                    1 => BoundMatchExpr::Alias {
                        expr: Box::new(expr),
                        name: "wrapped".into(),
                    },
                    2 => BoundMatchExpr::Unary {
                        op: MatchUnaryOperator::Plus,
                        expr: Box::new(expr),
                    },
                    3 => BoundMatchExpr::ScalarFunction {
                        name: "coalesce".into(),
                        args: vec![expr],
                    },
                    4 => BoundMatchExpr::Cast {
                        expr: Box::new(expr),
                        data_type: DataType::Int64,
                    },
                    5 => BoundMatchExpr::Predicate {
                        kind: MatchPredicateKind::IsNull,
                        expr: Box::new(expr),
                    },
                    6 => BoundMatchExpr::Case {
                        expr: None,
                        when_then: vec![(price_col(), expr)],
                        else_expr: None,
                    },
                    7 => BoundMatchExpr::InList {
                        expr: Box::new(price_col()),
                        list: vec![expr],
                        negated: false,
                    },
                    8 => BoundMatchExpr::Like {
                        expr: Box::new(expr),
                        pattern: Box::new(price_col()),
                        negated: false,
                        escape_char: None,
                        case_insensitive: false,
                        similar: false,
                    },
                    _ => BoundMatchExpr::Between {
                        expr: Box::new(price_col()),
                        low: Box::new(price_col()),
                        high: Box::new(expr),
                        negated: false,
                    },
                };
                let err = canonicalize_default(&schema, base_spec(expr))
                    .expect_err("wrapped chain with invalid navigation should fail");
                assert!(
                    err.to_string()
                        .contains("only PREV/NEXT may directly wrap FIRST/LAST"),
                    "{err}"
                );
            }
        }
    });
}

#[test]
fn rejects_ambiguous_unqualified_source_columns() -> Result<()> {
    let left = qualified_schema("t1", &["price"]);
    let right = qualified_schema("t2", &["price"]);
    let schema = left.join(&right)?;

    let err = canonicalize_default(
        &schema,
        base_spec(BoundMatchExpr::InputColumn(Column::from_name("price"))),
    )
    .expect_err("ambiguous unqualified column should fail");

    let datafusion::common::DataFusionError::SchemaError(error, _) = err.find_root()
    else {
        panic!("expected schema ambiguity, got {err}");
    };
    assert!(
        matches!(error.as_ref(), datafusion::common::SchemaError::AmbiguousReference { field } if field.name() == "price")
    );
    Ok(())
}

#[test]
fn allows_pattern_symbol_matching_input_table_qualifier() -> Result<()> {
    let schema = qualified_schema("A", &["price"]);
    let canonical = canonicalize_default(
        &schema,
        base_spec(BoundMatchExpr::InputColumn(Column::from_name("price"))),
    )?;
    assert_eq!(canonical.as_spec().symbols, vec!["A"]);
    Ok(())
}

#[test]
fn rejects_zero_upper_bound_quantifiers_and_zero_column_one_row_output() {
    use crate::core::RepetitionQuantifier as Q;

    let schema = qualified_schema("t", &["price"]);
    for bad_q in [
        Q::Exactly(0),
        Q::AtMost(0),
        Q::Range(0, 0),
        Q::ExactlyReluctant(0),
        Q::AtMostReluctant(0),
        Q::RangeReluctant(0, 0),
    ] {
        let mut spec = base_spec(BoundMatchExpr::InputColumn(Column::from_name("price")));
        spec.pattern = Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
            bad_q.clone(),
        );
        let error = canonicalize_default(&schema, spec)
            .expect_err("zero upper-bound quantifier must fail");
        assert!(
            error
                .to_string()
                .contains("quantifier upper bound must be greater than zero"),
            "{bad_q:?}: {error}"
        );
    }

    let mut zero_col = base_spec(BoundMatchExpr::InputColumn(Column::from_name("price")));
    zero_col.measures.clear();
    let error = canonicalize_default(&schema, zero_col)
        .expect_err("ONE ROW PER MATCH without PARTITION BY or MEASURES must fail");
    assert!(
        error
            .to_string()
            .contains("ONE ROW PER MATCH requires at least one PARTITION BY or MEASURES"),
        "{error}"
    );
}

#[test]
fn raw_input_columns_and_exprs_cannot_hide_pattern_qualified_fields() {
    let schema = qualified_schema("t", &["price"]);
    let column = Column::new(Some(TableReference::bare("A")), "price");
    for (expression, expected) in [
        (
            BoundMatchExpr::InputColumn(column.clone()),
            "pattern symbol qualifier",
        ),
        (
            BoundMatchExpr::InputExpr(Expr::Column(column)),
            "use BoundMatchExpr::PatternField",
        ),
    ] {
        let error = canonicalize_default(&schema, base_spec(expression)).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn gates_datafusion_metadata_extensions_by_capability() {
    let schema = qualified_schema("t", &["price"]);
    let spec = base_spec(BoundMatchExpr::Metadata(
        MatchMetadataFunction::MatchSequenceNumber,
    ));

    let err = canonicalize_bound_match_spec(
        &schema,
        spec.clone(),
        MatchRecognizePlanningCapabilities::restricted(false, false),
    )
    .expect_err("restricted adapter must reject MatchSequenceNumber");
    assert!(
        err.to_string()
            .contains("does not enable metadata function")
    );

    canonicalize_bound_match_spec(
        &schema,
        spec,
        MatchRecognizePlanningCapabilities::restricted(true, false),
    )
    .expect("declared feature should permit MatchSequenceNumber");
}

#[test]
fn derives_required_capabilities_from_actual_metadata_usage() -> Result<()> {
    let base = MatchRecognizePlanningCapabilities::required_for_spec(&base_spec(
        BoundMatchExpr::InputColumn(Column::from_name("price")),
    ))?;
    assert!(!base.match_sequence_number());
    assert!(!base.excluded());

    let spec = base_spec(BoundMatchExpr::Aggregate(MatchAggregateCall {
        name: "sum".to_string(),
        args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
        distinct: false,
        filter: Some(Box::new(BoundMatchExpr::Metadata(
            MatchMetadataFunction::MatchSequenceNumber,
        ))),
        order_by: vec![MatchExprSort {
            expr: Box::new(BoundMatchExpr::Navigation(MatchNavigation::Next {
                expr: Box::new(BoundMatchExpr::InputColumn(Column::from_name("price"))),
                offset: Some(Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(
                    Some(1),
                )))),
                default: Some(Box::new(BoundMatchExpr::Metadata(
                    MatchMetadataFunction::Excluded,
                ))),
            })),
            asc: true,
            nulls_first: false,
        }],
        null_treatment: None,
        wildcard_symbol: None,
    }));

    let derived = MatchRecognizePlanningCapabilities::required_for_spec(&spec)?;
    assert!(derived.match_sequence_number());
    assert!(derived.excluded());
    Ok(())
}

#[test]
fn rejects_wildcard_aggregate_with_positional_arguments() {
    let schema = qualified_schema("t", &["price"]);
    let spec = base_spec(BoundMatchExpr::Aggregate(MatchAggregateCall {
        name: "count".to_string(),
        args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
        distinct: false,
        filter: None,
        order_by: vec![],
        null_treatment: None,
        wildcard_symbol: Some("A".to_string()),
    }));

    let err = canonicalize_default(&schema, spec)
        .expect_err("wildcard aggregate must not also accept positional arguments");

    assert!(err.to_string().contains("positional arguments"));
}

#[test]
fn bound_source_canonicalization_qualifies_columns_and_is_idempotent() -> Result<()> {
    let input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(qualified_schema("t", &["price"])),
    });
    let capabilities = MatchRecognizePlanningCapabilities::default();
    let source = BoundMatchSource::try_new(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input.clone(),
        base_spec(BoundMatchExpr::InputColumn(Column::from_name("price"))),
        capabilities,
    )?;
    assert_eq!(
        source.canonical_spec().as_spec().measures[0].expression,
        BoundMatchExpr::InputColumn(Column::new(Some("t"), "price")),
    );
    let repeated = BoundMatchSource::try_new(
        &mut DefaultMatchRecognizePlanningContext::new(),
        source.input().clone(),
        source.canonical_spec().as_spec().clone(),
        source.capabilities(),
    )?;

    assert_eq!(source.canonical_spec(), repeated.canonical_spec());
    Ok(())
}

#[test]
fn source_schema_reserves_top_level_nested_and_unreferenced_qualifier_names() {
    for (qualifier, field, expression) in [
        (
            None,
            Field::new("__mr_bad", DataType::Int64, true),
            BoundMatchExpr::InputColumn(Column::from_name("__mr_bad")),
        ),
        (
            None,
            Field::new(
                "payload",
                DataType::Struct(
                    vec![Field::new("__mr_nested", DataType::Int64, true)].into(),
                ),
                true,
            ),
            BoundMatchExpr::Literal(ScalarValue::Int64(Some(1))),
        ),
        (
            Some(TableReference::partial("__mr_schema", "t")),
            Field::new("price", DataType::Int64, true),
            BoundMatchExpr::Literal(ScalarValue::Int64(Some(1))),
        ),
    ] {
        let schema = DFSchema::new_with_metadata(
            vec![(qualifier, Arc::new(field))],
            Metadata::new(),
        )
        .unwrap();
        let error = canonicalize_default(&schema, base_spec(expression)).unwrap_err();
        assert!(
            error.to_string().contains("reserved internal prefix"),
            "{error}"
        );
    }
}

#[test]
fn source_input_windows_reject_reserved_internal_aggregate_names() {
    use crate::functions::udaf::mr_prev_udaf;
    use datafusion::logical_expr::expr::WindowFunction;
    use datafusion::logical_expr::{WindowFunctionDefinition, col, lit};

    let input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(qualified_schema("t", &["price"])),
    });
    let window = Expr::WindowFunction(Box::new(WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(mr_prev_udaf()),
        vec![col("price"), lit(1_i64), lit(0_i64), lit(true), lit(true)],
    )));
    let spec = BoundMatchSpec {
        definitions: vec![MatchRecognizeDefinition {
            symbol: "A".to_string(),
            predicate: BoundMatchExpr::InputExpr(window.gt(lit(0_i64))),
        }],
        ..base_spec(BoundMatchExpr::InputColumn(Column::from_name("price")))
    };
    let error = BoundMatchSource::try_new(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input,
        spec,
        MatchRecognizePlanningCapabilities::default(),
    )
    .expect_err("programmatic input windows must preserve the internal namespace");
    assert!(
        error.to_string().contains(
            "InputExpr window function '__mr_prev_agg' uses a reserved internal prefix"
        ),
        "{error}"
    );
}

#[test]
fn canonicalizes_expression_level_pattern_symbols() -> Result<()> {
    let schema = qualified_schema("t", &["price"]);
    let spec = BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![],
        source_rows_per_match: RowsPerMatch::OneRow,
        after_match_skip: AfterMatchSkip::ToLast("B".to_string()),
        pattern: Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("a".to_string())),
            Pattern::Symbol(Symbol::Named("B".to_string())),
        ]),
        symbols: vec!["b".to_string(), "A".to_string()],
        definitions: vec![MatchRecognizeDefinition {
            symbol: "a".to_string(),
            predicate: BoundMatchExpr::Literal(ScalarValue::Boolean(Some(true))),
        }],
        measures: vec![
            MatchRecognizeMeasure {
                name: Some("field".to_string()),
                expression: BoundMatchExpr::PatternField(MatchPatternFieldRef {
                    symbol: "a".to_string(),
                    column: Column::from_name("price"),
                }),
            },
            MatchRecognizeMeasure {
                name: Some("count_a".to_string()),
                expression: BoundMatchExpr::Aggregate(MatchAggregateCall {
                    name: "count".to_string(),
                    args: vec![],
                    distinct: false,
                    filter: None,
                    order_by: vec![],
                    null_treatment: None,
                    wildcard_symbol: Some("a".to_string()),
                }),
            },
        ],
        output: MatchRecognizeOutputContract::Derived,
    };

    let canonical = canonicalize_default(&schema, spec)?;
    let canonical = canonical.as_spec();
    assert_eq!(canonical.symbols, vec!["A", "b"]);
    assert_eq!(
        canonical.after_match_skip,
        AfterMatchSkip::ToLast("b".to_string())
    );
    assert_eq!(canonical.definitions[0].symbol, "A");
    let BoundMatchExpr::PatternField(field) = &canonical.measures[0].expression else {
        panic!("expected pattern field");
    };
    assert_eq!(field.symbol, "A");
    let BoundMatchExpr::Aggregate(aggregate) = &canonical.measures[1].expression else {
        panic!("expected aggregate");
    };
    assert_eq!(aggregate.wildcard_symbol.as_deref(), Some("A"));
    Ok(())
}

#[test]
fn rejects_row_pattern_constructs_in_partition_by() {
    let schema = qualified_schema("t", &["price"]);
    let spec = BoundMatchSpec {
        partition_by: vec![BoundMatchExpr::Metadata(MatchMetadataFunction::Classifier)],
        ..base_spec(BoundMatchExpr::InputColumn(Column::from_name("price")))
    };
    let err = canonicalize_default(&schema, spec)
        .expect_err("partition by cannot contain MR metadata");

    assert!(
        err.to_string()
            .contains("PARTITION BY expression cannot contain")
    );
}

#[test]
fn rejects_mr_reserved_names_as_scalar_functions_and_allows_custom_mr_prefixed_udfs() {
    let schema = qualified_schema("t", &["price"]);
    for name in [
        "prev",
        "next",
        "first",
        "last",
        "classifier",
        "match_number",
    ] {
        let err = canonicalize_default(
            &schema,
            base_spec(BoundMatchExpr::ScalarFunction {
                name: name.to_string(),
                args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
            }),
        )
        .expect_err("reserved MR function should use structured expression");

        assert!(
            err.to_string().contains("structured source expression"),
            "{name}: {err}"
        );
    }
    // Only `__mr_*` is reserved internally; ordinary custom functions named
    // `mr_first`/`mr_last`/`mr_prev`/`mr_next` are allowed.
    for name in ["mr_first", "mr_last", "mr_prev", "mr_next"] {
        canonicalize_default(
            &schema,
            base_spec(BoundMatchExpr::ScalarFunction {
                name: name.to_string(),
                args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
            }),
        )
        .unwrap_or_else(|err| {
            panic!("custom scalar UDF '{name}' should be allowed: {err}")
        });
        canonicalize_default(
            &schema,
            base_spec(BoundMatchExpr::Aggregate(MatchAggregateCall {
                name: name.to_string(),
                args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
                distinct: false,
                filter: None,
                order_by: vec![],
                null_treatment: None,
                wildcard_symbol: None,
            })),
        )
        .unwrap_or_else(|err| panic!("custom UDAF '{name}' should be allowed: {err}"));
    }
}

#[test]
fn rejects_mr_reserved_names_as_aggregates() {
    let schema = qualified_schema("t", &["price"]);
    for name in [
        "prev",
        "next",
        "first",
        "last",
        "classifier",
        "match_number",
    ] {
        let err = canonicalize_default(
            &schema,
            base_spec(BoundMatchExpr::Aggregate(MatchAggregateCall {
                name: name.to_string(),
                args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
                distinct: false,
                filter: None,
                order_by: vec![],
                null_treatment: None,
                wildcard_symbol: None,
            })),
        )
        .expect_err(
            "reserved MR function name should not bypass structured source expressions",
        );

        assert!(
            err.to_string().contains("structured source expression"),
            "{name}: {err}"
        );
    }
    for name in [
        "__mr_first_agg",
        "__mr_last_agg",
        "__MR_FIRST_AGG",
        "__MR_LAST_AGG",
        "__mr_prev_agg",
        "__mr_next_agg",
        "__MR_PREV_AGG",
        "__MR_NEXT_AGG",
    ] {
        let err = canonicalize_default(
            &schema,
            base_spec(BoundMatchExpr::Aggregate(MatchAggregateCall {
                name: name.to_string(),
                args: vec![BoundMatchExpr::InputColumn(Column::from_name("price"))],
                distinct: false,
                filter: None,
                order_by: vec![],
                null_treatment: None,
                wildcard_symbol: None,
            })),
        )
        .expect_err("internal aggregate function prefix must be rejected");

        assert!(
            err.to_string().contains("reserved internal prefix"),
            "{name}: {err}"
        );
    }
}

#[test]
fn rejects_navigation_in_aggregate_arguments_before_lowering() {
    let schema = qualified_schema("t", &["price"]);
    let value = Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
        symbol: "A".into(),
        column: Column::from_name("price"),
    }));

    for (navigation, wrapped, clause) in [
        (
            MatchNavigation::First {
                expr: value.clone(),
                offset: None,
            },
            false,
            "MEASURES",
        ),
        (
            MatchNavigation::Last {
                expr: value.clone(),
                offset: None,
            },
            false,
            "DEFINE",
        ),
        (
            MatchNavigation::Prev {
                expr: value.clone(),
                offset: None,
                default: None,
            },
            false,
            "explicit output",
        ),
        (
            MatchNavigation::Next {
                expr: value.clone(),
                offset: None,
                default: None,
            },
            false,
            "MEASURES",
        ),
        (
            MatchNavigation::First {
                expr: value.clone(),
                offset: None,
            },
            true,
            "MEASURES",
        ),
    ] {
        let argument = BoundMatchExpr::Navigation(navigation.clone());
        let argument = if wrapped {
            BoundMatchExpr::ScalarFunction {
                name: "abs".into(),
                args: vec![argument],
            }
        } else {
            argument
        };
        let aggregate = BoundMatchExpr::Aggregate(MatchAggregateCall {
            name: "sum".into(),
            args: vec![argument],
            distinct: false,
            filter: None,
            order_by: vec![],
            null_treatment: None,
            wildcard_symbol: None,
        });
        let mut spec = base_spec(aggregate.clone());
        if clause == "DEFINE" {
            spec.definitions.push(MatchRecognizeDefinition {
                symbol: "A".into(),
                predicate: bound_binary(
                    aggregate,
                    Operator::Gt,
                    BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
                ),
            });
            spec.measures.clear();
        } else if clause == "explicit output" {
            spec.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
                MatchRecognizeNamedExpression {
                    name: "m".into(),
                    expression: aggregate,
                },
            ]);
            spec.measures.clear();
        }
        let error = canonicalize_default(&schema, spec).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("aggregates cannot contain navigation"),
            "{navigation:?}, wrapped={wrapped}, clause={clause}: {error}"
        );
    }

    // Filters and ordering are also lowered under aggregate scope and must
    // reject nested navigation before self-LAST simplification can hide it.
    for (label, filter, order_by) in [
        (
            "filter",
            Some(Box::new(BoundMatchExpr::Predicate {
                kind: MatchPredicateKind::IsNotNull,
                expr: Box::new(BoundMatchExpr::Navigation(MatchNavigation::Last {
                    expr: value.clone(),
                    offset: None,
                })),
            })),
            vec![],
        ),
        (
            "order_by",
            None,
            vec![MatchExprSort {
                expr: Box::new(BoundMatchExpr::Navigation(MatchNavigation::First {
                    expr: value.clone(),
                    offset: None,
                })),
                asc: true,
                nulls_first: false,
            }],
        ),
    ] {
        let aggregate = BoundMatchExpr::Aggregate(MatchAggregateCall {
            name: "sum".into(),
            args: vec![*value.clone()],
            distinct: false,
            filter,
            order_by,
            null_treatment: None,
            wildcard_symbol: None,
        });
        for clause in ["DEFINE", "MEASURES"] {
            let mut spec = base_spec(aggregate.clone());
            if clause == "DEFINE" {
                spec.definitions.push(MatchRecognizeDefinition {
                    symbol: "A".into(),
                    predicate: bound_binary(
                        aggregate.clone(),
                        Operator::Gt,
                        BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
                    ),
                });
                spec.measures.clear();
            }
            let error = canonicalize_default(&schema, spec).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("aggregates cannot contain navigation"),
                "{label}, clause={clause}: {error}"
            );
        }
    }
}

#[test]
fn validates_compound_and_nested_navigation_in_every_source_context() {
    fn price() -> BoundMatchExpr {
        BoundMatchExpr::InputColumn(Column::from_name("price"))
    }

    fn first(expr: BoundMatchExpr, offset: Option<BoundMatchExpr>) -> BoundMatchExpr {
        BoundMatchExpr::Navigation(MatchNavigation::First {
            expr: Box::new(expr),
            offset: offset.map(Box::new),
        })
    }

    fn last(expr: BoundMatchExpr, offset: Option<BoundMatchExpr>) -> BoundMatchExpr {
        BoundMatchExpr::Navigation(MatchNavigation::Last {
            expr: Box::new(expr),
            offset: offset.map(Box::new),
        })
    }

    fn prev(
        expr: BoundMatchExpr,
        offset: Option<BoundMatchExpr>,
        default: Option<BoundMatchExpr>,
    ) -> BoundMatchExpr {
        BoundMatchExpr::Navigation(MatchNavigation::Prev {
            expr: Box::new(expr),
            offset: offset.map(Box::new),
            default: default.map(Box::new),
        })
    }

    fn next(
        expr: BoundMatchExpr,
        offset: Option<BoundMatchExpr>,
        default: Option<BoundMatchExpr>,
    ) -> BoundMatchExpr {
        BoundMatchExpr::Navigation(MatchNavigation::Next {
            expr: Box::new(expr),
            offset: offset.map(Box::new),
            default: default.map(Box::new),
        })
    }

    let literal = || BoundMatchExpr::Literal(ScalarValue::Int64(Some(1)));
    let define_spec = |predicate| BoundMatchSpec {
        definitions: vec![MatchRecognizeDefinition {
            symbol: "A".to_string(),
            predicate,
        }],
        ..base_spec(literal())
    };
    let measure_spec = |rows_per_match, expression| BoundMatchSpec {
        source_rows_per_match: rows_per_match,
        ..base_spec(expression)
    };
    let schema = qualified_schema("t", &["price"]);

    // Direct PREV/NEXT wrapping FIRST/LAST is valid compound navigation.
    for (name, valid) in [
        (
            "DEFINE PREV(FIRST(price))",
            define_spec(prev(first(price(), None), None, None)),
        ),
        (
            "ONE ROW NEXT(LAST(price, 1), 1, 1)",
            measure_spec(
                RowsPerMatch::OneRow,
                next(
                    last(price(), Some(literal())),
                    Some(literal()),
                    Some(literal()),
                ),
            ),
        ),
        (
            "ALL ROWS PREV(LAST(price, 1), 1)",
            measure_spec(
                RowsPerMatch::AllRows(crate::core::EmptyMatchesMode::Show),
                prev(last(price(), Some(literal())), Some(literal()), None),
            ),
        ),
    ] {
        canonicalize_default(&schema, valid)
            .unwrap_or_else(|err| panic!("{name} should pass source validation: {err}"));
    }

    // Any other navigation nesting must fail at the source boundary.
    let invalid_cases = [
        (
            "FIRST(LAST(price))",
            measure_spec(RowsPerMatch::OneRow, first(last(price(), None), None)),
        ),
        (
            "FIRST(PREV(price))",
            measure_spec(RowsPerMatch::OneRow, first(prev(price(), None, None), None)),
        ),
        (
            "PREV(PREV(price))",
            measure_spec(
                RowsPerMatch::OneRow,
                prev(prev(price(), None, None), None, None),
            ),
        ),
        (
            "PREV(FIRST(price) + 1)",
            measure_spec(
                RowsPerMatch::OneRow,
                prev(
                    bound_binary(first(price(), None), Operator::Plus, literal()),
                    None,
                    None,
                ),
            ),
        ),
        (
            "PREV(FIRST(LAST(price)))",
            define_spec(prev(first(last(price(), None), None), None, None)),
        ),
        (
            "FIRST offset navigation",
            measure_spec(
                RowsPerMatch::OneRow,
                first(price(), Some(last(price(), None))),
            ),
        ),
        (
            "ONE ROW offset",
            measure_spec(
                RowsPerMatch::OneRow,
                prev(price(), Some(first(price(), None)), None),
            ),
        ),
        (
            "ALL ROWS default",
            measure_spec(
                RowsPerMatch::AllRows(crate::core::EmptyMatchesMode::Show),
                prev(price(), Some(literal()), Some(first(price(), None))),
            ),
        ),
    ];

    for (name, invalid) in invalid_cases {
        let err = canonicalize_default(&schema, invalid)
            .expect_err("invalid nested navigation must fail at the source boundary");
        assert!(
            err.to_string()
                .contains("only PREV/NEXT may directly wrap FIRST/LAST"),
            "{name}: {err}"
        );
    }
}
