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

//! Decodes the protobuf extension message into the validated source
//! specification used by planning.

use super::consumer::decode_input_field;
use super::schema::decode_data_type;
use super::*;

pub(super) fn validate_payload_source_roles(
    payload: &payload::MatchRecognizeRel,
) -> Result<()> {
    if !payload.retained_passthrough_input_fields.is_empty() && !payload.semantic_node {
        return plan_err!(
            "MATCH_RECOGNIZE retained_passthrough_input_fields requires positional semantic-node output"
        );
    }
    if !payload.prepared_output_fields.is_empty() && !payload.semantic_node {
        return plan_err!(
            "MATCH_RECOGNIZE prepared_output_fields requires positional semantic-node output"
        );
    }
    if !payload.summary_output_fields.is_empty()
        && (!payload.semantic_node || !payload.semantic_node_finalizes_one_row)
    {
        return plan_err!(
            "MATCH_RECOGNIZE summary_output_fields requires one-row semantic-node output"
        );
    }
    let pattern_symbols = payload
        .symbols
        .iter()
        .map(|symbol| symbol.to_ascii_lowercase())
        .collect::<BTreeSet<_>>();

    for expr in &payload.partition_expressions {
        validate_payload_source_expr(expr, &pattern_symbols)?;
    }
    for sort in &payload.sorts {
        validate_optional_payload_expr(sort.expr.as_ref(), &pattern_symbols)?;
    }
    for definition in &payload.definitions {
        validate_optional_payload_expr(definition.predicate.as_ref(), &pattern_symbols)?;
    }
    for measure in &payload.measures {
        validate_optional_payload_expr(measure.expression.as_ref(), &pattern_symbols)?;
    }
    if let Some(payload::output_contract::Kind::Explicit(explicit)) = payload
        .output_contract
        .as_ref()
        .and_then(|output| output.kind.as_ref())
    {
        for expression in &explicit.expressions {
            validate_optional_payload_expr(
                expression.expression.as_ref(),
                &pattern_symbols,
            )?;
        }
    }
    Ok(())
}

fn validate_optional_payload_expr(
    expr: Option<&payload::SourceExpression>,
    pattern_symbols: &BTreeSet<String>,
) -> Result<()> {
    match expr {
        Some(expr) => validate_payload_source_expr(expr, pattern_symbols),
        None => Ok(()),
    }
}

fn validate_payload_source_expr(
    expr: &payload::SourceExpression,
    pattern_symbols: &BTreeSet<String>,
) -> Result<()> {
    use payload::source_expression::Kind;

    let mut pending = vec![expr];
    let mut children = Vec::new();
    while let Some(expr) = pending.pop() {
        let Some(kind) = &expr.kind else {
            continue;
        };
        match kind {
            Kind::PatternField(field) => {
                if field.input_field.is_none() {
                    return plan_err!(
                        "MATCH_RECOGNIZE Substrait pattern_field requires input_field"
                    );
                }
                if !pattern_symbols.contains(&field.symbol.to_ascii_lowercase()) {
                    return plan_err!(
                        "MATCH_RECOGNIZE Substrait pattern_field references unknown symbol '{}'",
                        field.symbol
                    );
                }
            }
            Kind::Aggregate(aggregate) => {
                if let Some(symbol) = &aggregate.wildcard_symbol {
                    if !pattern_symbols.contains(&symbol.to_ascii_lowercase()) {
                        return plan_err!(
                            "MATCH_RECOGNIZE Substrait aggregate wildcard references unknown symbol '{symbol}'"
                        );
                    }
                    if !aggregate.name.eq_ignore_ascii_case("count") {
                        return plan_err!(
                            "MATCH_RECOGNIZE Substrait aggregate '{}({symbol}.*)' is only supported for COUNT",
                            aggregate.name
                        );
                    }
                    if !aggregate.args.is_empty() {
                        return plan_err!(
                            "MATCH_RECOGNIZE Substrait COUNT({symbol}.*) cannot also contain positional arguments"
                        );
                    }
                    if aggregate.distinct {
                        return plan_err!(
                            "MATCH_RECOGNIZE Substrait COUNT(DISTINCT {symbol}.*) is not supported"
                        );
                    }
                }
            }
            Kind::InputField(_)
            | Kind::Navigation(_)
            | Kind::Alias(_)
            | Kind::ScalarFunction(_)
            | Kind::Unary(_)
            | Kind::Binary(_)
            | Kind::Case(_)
            | Kind::Predicate(_)
            | Kind::Between(_)
            | Kind::InList(_)
            | Kind::Cast(_)
            | Kind::InputExpression(_)
            | Kind::Metadata(_) => {}
        }
        source_children(kind, &mut children)?;
        pending.extend(children.drain(..).rev().map(|(expr, _)| expr));
    }
    Ok(())
}

/// Child order is shared by validation and iterative decoding. The flag applies
/// only to a direct navigation offset/default literal, which planning represents
/// as `Literal` rather than an importer-native `InputExpr`.
fn source_children<'a>(
    kind: &'a payload::source_expression::Kind,
    children: &mut Vec<(&'a payload::SourceExpression, bool)>,
) -> Result<()> {
    use payload::source_expression::Kind;

    fn push<'child>(
        out: &mut Vec<(&'child payload::SourceExpression, bool)>,
        expr: Option<&'child payload::SourceExpression>,
        message: &str,
    ) -> Result<()> {
        let expr = expr.ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(message.to_string())
        })?;
        out.push((expr, false));
        Ok(())
    }

    children.clear();
    match kind {
        Kind::Navigation(navigation) => {
            if matches!(
                payload::NavigationKind::try_from(navigation.kind),
                Ok(payload::NavigationKind::First | payload::NavigationKind::Last)
            ) && navigation.default.is_some()
            {
                return plan_err!(
                    "MATCH_RECOGNIZE FIRST/LAST navigation does not support default arguments"
                );
            }
            push(
                children,
                navigation.expr.as_deref(),
                "navigation expression missing",
            )?;
            children.extend(navigation.offset.as_deref().map(|expr| (expr, true)));
            children.extend(navigation.default.as_deref().map(|expr| (expr, true)));
        }
        Kind::Aggregate(aggregate) => {
            children.extend(aggregate.args.iter().map(|arg| (arg, false)));
            children.extend(aggregate.filter.as_deref().map(|expr| (expr, false)));
            for sort in &aggregate.order_by {
                push(
                    children,
                    sort.expr.as_ref(),
                    "aggregate ORDER BY sort expression missing expr",
                )?;
            }
        }
        Kind::Alias(alias) => {
            push(children, alias.expr.as_deref(), "alias expression missing")?
        }
        Kind::ScalarFunction(function) => {
            children.extend(function.args.iter().map(|arg| (arg, false)));
        }
        Kind::Unary(unary) => {
            push(children, unary.expr.as_deref(), "unary expression missing")?
        }
        Kind::Binary(binary) => {
            push(
                children,
                binary.left.as_deref(),
                "binary left expression missing",
            )?;
            push(
                children,
                binary.right.as_deref(),
                "binary right expression missing",
            )?;
        }
        Kind::Case(case) => {
            children.extend(case.expr.as_deref().map(|expr| (expr, false)));
            for pair in &case.when_then {
                push(children, pair.when.as_ref(), "CASE expression missing WHEN")?;
                push(children, pair.then.as_ref(), "CASE expression missing THEN")?;
            }
            children.extend(case.else_expr.as_deref().map(|expr| (expr, false)));
        }
        Kind::Predicate(predicate) => {
            push(
                children,
                predicate.expr.as_deref(),
                "predicate expression missing",
            )?;
        }
        Kind::Between(between) => {
            push(
                children,
                between.expr.as_deref(),
                "BETWEEN expression missing",
            )?;
            push(
                children,
                between.low.as_deref(),
                "BETWEEN low expression missing",
            )?;
            push(
                children,
                between.high.as_deref(),
                "BETWEEN high expression missing",
            )?;
        }
        Kind::InList(in_list) => {
            push(children, in_list.expr.as_deref(), "IN expression missing")?;
            children.extend(in_list.list.iter().map(|expr| (expr, false)));
        }
        Kind::Cast(cast) => {
            push(children, cast.expr.as_deref(), "CAST expression missing")?
        }
        Kind::InputExpression(_)
        | Kind::InputField(_)
        | Kind::PatternField(_)
        | Kind::Metadata(_) => {}
    }
    Ok(())
}

pub(super) async fn decode_exprs(
    consumer: &impl SubstraitConsumer,
    input_schema: &DFSchema,
    exprs: Vec<payload::SourceExpression>,
) -> Result<Vec<BoundMatchExpr>> {
    let mut out = Vec::with_capacity(exprs.len());
    for expr in exprs {
        out.push(decode_source_expr(consumer, input_schema, expr).await?);
    }
    Ok(out)
}

pub(super) async fn decode_source_expr(
    consumer: &impl SubstraitConsumer,
    input_schema: &DFSchema,
    expr: payload::SourceExpression,
) -> Result<BoundMatchExpr> {
    use payload::source_expression::Kind;

    enum Step<'a> {
        Visit(&'a payload::SourceExpression, bool),
        Build(&'a Kind, usize),
    }

    // Polling one recursive async future per source node overflows ordinary
    // worker stacks well before the wire depth limit. Keep wrappers on this
    // explicit stack; only native expression leaves enter DataFusion's codec.
    let mut pending = vec![Step::Visit(&expr, false)];
    let mut values = Vec::new();
    let mut children = Vec::new();
    while let Some(step) = pending.pop() {
        match step {
            Step::Build(kind, start) => {
                let value = rebuild_source_expr(consumer, kind, values.drain(start..))?;
                values.push(value);
            }
            Step::Visit(expr, navigation_arg) => {
                let kind = expr.kind.as_ref().ok_or_else(|| {
                    datafusion::common::DataFusionError::Plan(
                        "MATCH_RECOGNIZE source expression missing kind".to_string(),
                    )
                })?;
                let value = match kind {
                    Kind::InputExpression(expr) => {
                        let expr =
                            consumer.consume_expression(expr, input_schema).await?;
                        match expr {
                            Expr::Literal(value, None) if navigation_arg => {
                                BoundMatchExpr::Literal(value)
                            }
                            expr => BoundMatchExpr::InputExpr(expr),
                        }
                    }
                    Kind::InputField(index) => BoundMatchExpr::InputColumn(
                        decode_input_field(input_schema, *index)?,
                    ),
                    Kind::PatternField(field) => {
                        BoundMatchExpr::PatternField(MatchPatternFieldRef {
                            symbol: field.symbol.clone(),
                            column: decode_input_field(
                                input_schema,
                                field.input_field.ok_or_else(|| {
                                    datafusion::common::DataFusionError::Plan(
                                        "MATCH_RECOGNIZE Substrait pattern_field requires input_field".into(),
                                    )
                                })?,
                            )?,
                        })
                    }
                    Kind::Metadata(metadata) => {
                        BoundMatchExpr::Metadata(decode_metadata(*metadata)?)
                    }
                    kind => {
                        source_children(kind, &mut children)?;
                        pending.push(Step::Build(kind, values.len()));
                        pending.extend(
                            children
                                .drain(..)
                                .rev()
                                .map(|(expr, arg)| Step::Visit(expr, arg)),
                        );
                        continue;
                    }
                };
                values.push(value);
            }
        }
    }
    Ok(values.pop().expect("one decoded source expression"))
}

fn rebuild_source_expr(
    consumer: &impl SubstraitConsumer,
    kind: &payload::source_expression::Kind,
    mut children: impl Iterator<Item = BoundMatchExpr>,
) -> Result<BoundMatchExpr> {
    use payload::source_expression::Kind;

    // source_children validates required slots and schedules every child once.
    let mut next = || children.next().expect("decoded source child");
    Ok(match kind {
        Kind::Navigation(navigation) => {
            let expr = Box::new(next());
            let offset = navigation.offset.as_ref().map(|_| Box::new(next()));
            let default = navigation.default.as_ref().map(|_| Box::new(next()));
            let kind =
                payload::NavigationKind::try_from(navigation.kind).map_err(|_| {
                    datafusion::common::DataFusionError::Plan(format!(
                        "unknown navigation kind {}",
                        navigation.kind
                    ))
                })?;
            BoundMatchExpr::Navigation(match kind {
                payload::NavigationKind::First => MatchNavigation::First { expr, offset },
                payload::NavigationKind::Last => MatchNavigation::Last { expr, offset },
                payload::NavigationKind::Prev => MatchNavigation::Prev {
                    expr,
                    offset,
                    default,
                },
                payload::NavigationKind::Next => MatchNavigation::Next {
                    expr,
                    offset,
                    default,
                },
                payload::NavigationKind::Unspecified => {
                    return plan_err!("navigation function kind is unspecified");
                }
            })
        }
        Kind::Aggregate(aggregate) => {
            let args = (0..aggregate.args.len()).map(|_| next()).collect();
            let filter = aggregate.filter.as_ref().map(|_| Box::new(next()));
            let order_by = aggregate
                .order_by
                .iter()
                .map(|sort| {
                    Ok(MatchExprSort {
                        expr: Box::new(next()),
                        asc: matches!(
                            decode_sort_direction(sort.direction, "aggregate ORDER BY")?,
                            MatchRecognizeSortDirection::Asc
                        ),
                        nulls_first: matches!(
                            decode_null_ordering(
                                sort.null_ordering,
                                "aggregate ORDER BY"
                            )?,
                            MatchRecognizeNullOrdering::First
                        ),
                    })
                })
                .collect::<Result<_>>()?;
            BoundMatchExpr::Aggregate(MatchAggregateCall {
                name: aggregate.name.clone(),
                args,
                distinct: aggregate.distinct,
                filter,
                order_by,
                null_treatment: decode_null_treatment(aggregate.null_treatment)?,
                wildcard_symbol: aggregate.wildcard_symbol.clone(),
            })
        }
        Kind::Alias(alias) => BoundMatchExpr::Alias {
            expr: Box::new(next()),
            name: alias.name.clone(),
        },
        Kind::ScalarFunction(function) => BoundMatchExpr::ScalarFunction {
            name: function.name.clone(),
            args: children.collect(),
        },
        Kind::Unary(unary) => BoundMatchExpr::Unary {
            op: decode_unary_operator(&unary.op)?,
            expr: Box::new(next()),
        },
        Kind::Binary(binary) => BoundMatchExpr::Binary {
            left: Box::new(next()),
            op: decode_binary_operator(binary.op)?,
            right: Box::new(next()),
        },
        Kind::Case(case) => BoundMatchExpr::Case {
            expr: case.expr.as_ref().map(|_| Box::new(next())),
            when_then: (0..case.when_then.len())
                .map(|_| (next(), next()))
                .collect(),
            else_expr: case.else_expr.as_ref().map(|_| Box::new(next())),
        },
        Kind::Predicate(predicate) => BoundMatchExpr::Predicate {
            kind: decode_predicate_kind(predicate.kind)?,
            expr: Box::new(next()),
        },
        Kind::Between(between) => BoundMatchExpr::Between {
            expr: Box::new(next()),
            negated: between.negated,
            low: Box::new(next()),
            high: Box::new(next()),
        },
        Kind::InList(in_list) => BoundMatchExpr::InList {
            expr: Box::new(next()),
            list: children.collect(),
            negated: in_list.negated,
        },
        Kind::Cast(cast) => BoundMatchExpr::Cast {
            expr: Box::new(next()),
            data_type: decode_data_type(
                consumer,
                cast.data_type.as_ref().ok_or_else(|| {
                    datafusion::common::DataFusionError::Plan(
                        "CAST expression missing data_type".to_string(),
                    )
                })?,
            )?,
        },
        Kind::InputExpression(_)
        | Kind::InputField(_)
        | Kind::PatternField(_)
        | Kind::Metadata(_) => unreachable!("source leaves do not need rebuilding"),
    })
}

pub(super) async fn decode_source_sorts(
    consumer: &impl SubstraitConsumer,
    input_schema: &DFSchema,
    sorts: Vec<payload::SourceSortExpr>,
) -> Result<Vec<MatchRecognizeSortExpr<BoundMatchExpr>>> {
    let mut out = Vec::with_capacity(sorts.len());
    for sort in sorts {
        let expr = sort.expr.ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(
                "ORDER BY sort expression missing expr".to_string(),
            )
        })?;
        out.push(MatchRecognizeSortExpr {
            expr: decode_source_expr(consumer, input_schema, expr).await?,
            direction: decode_sort_direction(sort.direction, "ORDER BY")?,
            null_ordering: decode_null_ordering(sort.null_ordering, "ORDER BY")?,
        });
    }
    Ok(out)
}

pub(super) async fn decode_definitions(
    consumer: &impl SubstraitConsumer,
    input_schema: &DFSchema,
    definitions: Vec<payload::PatternDefinition>,
) -> Result<Vec<MatchRecognizeDefinition<BoundMatchExpr>>> {
    let mut out = Vec::with_capacity(definitions.len());
    for definition in definitions {
        let predicate = definition.predicate.ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(format!(
                "DEFINE {} missing predicate",
                definition.symbol
            ))
        })?;
        out.push(MatchRecognizeDefinition {
            symbol: definition.symbol,
            predicate: decode_source_expr(consumer, input_schema, predicate).await?,
        });
    }
    Ok(out)
}

pub(super) async fn decode_measures(
    consumer: &impl SubstraitConsumer,
    input_schema: &DFSchema,
    measures: Vec<payload::RowPatternMeasure>,
) -> Result<Vec<MatchRecognizeMeasure<BoundMatchExpr>>> {
    let mut out = Vec::with_capacity(measures.len());
    for measure in measures {
        let expression = measure.expression.ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(
                "MEASURES entry missing expression".to_string(),
            )
        })?;
        out.push(MatchRecognizeMeasure {
            name: measure.name,
            expression: decode_source_expr(consumer, input_schema, expression).await?,
        });
    }
    Ok(out)
}

pub(super) async fn decode_output_contract(
    consumer: &impl SubstraitConsumer,
    input_schema: &DFSchema,
    output: Option<payload::OutputContract>,
) -> Result<MatchRecognizeOutputContract<BoundMatchExpr>> {
    let output = output.ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE payload missing output_contract".to_string(),
        )
    })?;
    let kind = output.kind.ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE output_contract missing kind".to_string(),
        )
    })?;

    let output = match kind {
        payload::output_contract::Kind::Derived(_) => {
            return Ok(MatchRecognizeOutputContract::Derived);
        }
        payload::output_contract::Kind::Explicit(explicit) => explicit.expressions,
    };

    let mut expressions = Vec::with_capacity(output.len());
    for expr in output {
        let expression = expr.expression.ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(format!(
                "explicit output expression '{}' missing expression",
                expr.name
            ))
        })?;
        expressions.push(MatchRecognizeNamedExpression {
            name: expr.name,
            expression: decode_source_expr(consumer, input_schema, expression).await?,
        });
    }
    Ok(MatchRecognizeOutputContract::ExplicitNamedExpressions(
        expressions,
    ))
}

pub(super) fn decode_metadata(metadata: i32) -> Result<MatchMetadataFunction> {
    match payload::MetadataFunction::try_from(metadata).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown metadata function {metadata}"
        ))
    })? {
        payload::MetadataFunction::Classifier => Ok(MatchMetadataFunction::Classifier),
        payload::MetadataFunction::MatchNumber => Ok(MatchMetadataFunction::MatchNumber),
        payload::MetadataFunction::MatchSequenceNumber => {
            Ok(MatchMetadataFunction::MatchSequenceNumber)
        }
        payload::MetadataFunction::Excluded => Ok(MatchMetadataFunction::Excluded),
        payload::MetadataFunction::Unspecified => {
            plan_err!("metadata function is unspecified")
        }
    }
}

pub(super) fn decode_null_treatment(
    null_treatment: i32,
) -> Result<Option<expr::NullTreatment>> {
    match payload::NullTreatment::try_from(null_treatment).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown null treatment {null_treatment}"
        ))
    })? {
        payload::NullTreatment::Unspecified => Ok(None),
        payload::NullTreatment::RespectNulls => {
            Ok(Some(expr::NullTreatment::RespectNulls))
        }
        payload::NullTreatment::IgnoreNulls => Ok(Some(expr::NullTreatment::IgnoreNulls)),
    }
}

pub(super) fn decode_sort_direction(
    direction: i32,
    clause: &str,
) -> Result<MatchRecognizeSortDirection> {
    match payload::SortDirection::try_from(direction).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown {clause} sort direction {direction}"
        ))
    })? {
        payload::SortDirection::Asc => Ok(MatchRecognizeSortDirection::Asc),
        payload::SortDirection::Desc => Ok(MatchRecognizeSortDirection::Desc),
        payload::SortDirection::Unspecified => {
            plan_err!("{clause} sort direction is unspecified")
        }
    }
}

pub(super) fn decode_null_ordering(
    null_ordering: i32,
    clause: &str,
) -> Result<MatchRecognizeNullOrdering> {
    match payload::NullOrdering::try_from(null_ordering).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown {clause} null ordering {null_ordering}"
        ))
    })? {
        payload::NullOrdering::First => Ok(MatchRecognizeNullOrdering::First),
        payload::NullOrdering::Last => Ok(MatchRecognizeNullOrdering::Last),
        payload::NullOrdering::Unspecified => {
            plan_err!("{clause} null ordering is unspecified")
        }
    }
}

pub(super) fn decode_unary_operator(op: &str) -> Result<MatchUnaryOperator> {
    match op.trim().to_ascii_lowercase().as_str() {
        "not" => Ok(MatchUnaryOperator::Not),
        "-" | "negative" => Ok(MatchUnaryOperator::Minus),
        "+" => Ok(MatchUnaryOperator::Plus),
        _ => plan_err!(
            "MATCH_RECOGNIZE Substrait payload contains unsupported unary operator '{}'",
            op
        ),
    }
}

pub(super) fn decode_binary_operator(op: i32) -> Result<Operator> {
    match payload::BinaryOperator::try_from(op).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!("unknown binary operator {op}"))
    })? {
        payload::BinaryOperator::Eq => Ok(Operator::Eq),
        payload::BinaryOperator::NotEq => Ok(Operator::NotEq),
        payload::BinaryOperator::Lt => Ok(Operator::Lt),
        payload::BinaryOperator::LtEq => Ok(Operator::LtEq),
        payload::BinaryOperator::Gt => Ok(Operator::Gt),
        payload::BinaryOperator::GtEq => Ok(Operator::GtEq),
        payload::BinaryOperator::Plus => Ok(Operator::Plus),
        payload::BinaryOperator::Minus => Ok(Operator::Minus),
        payload::BinaryOperator::Multiply => Ok(Operator::Multiply),
        payload::BinaryOperator::Divide => Ok(Operator::Divide),
        payload::BinaryOperator::Modulo => Ok(Operator::Modulo),
        payload::BinaryOperator::And => Ok(Operator::And),
        payload::BinaryOperator::Or => Ok(Operator::Or),
        payload::BinaryOperator::Unspecified => {
            plan_err!("binary operator is unspecified")
        }
    }
}

pub(super) fn decode_predicate_kind(kind: i32) -> Result<MatchPredicateKind> {
    match payload::PredicateKind::try_from(kind).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown predicate kind {kind}"
        ))
    })? {
        payload::PredicateKind::IsNull => Ok(MatchPredicateKind::IsNull),
        payload::PredicateKind::IsNotNull => Ok(MatchPredicateKind::IsNotNull),
        payload::PredicateKind::IsTrue => Ok(MatchPredicateKind::IsTrue),
        payload::PredicateKind::IsFalse => Ok(MatchPredicateKind::IsFalse),
        payload::PredicateKind::IsUnknown => Ok(MatchPredicateKind::IsUnknown),
        payload::PredicateKind::IsNotTrue => Ok(MatchPredicateKind::IsNotTrue),
        payload::PredicateKind::IsNotFalse => Ok(MatchPredicateKind::IsNotFalse),
        payload::PredicateKind::IsNotUnknown => Ok(MatchPredicateKind::IsNotUnknown),
        payload::PredicateKind::Unspecified => {
            plan_err!("predicate kind is unspecified")
        }
    }
}

pub(super) fn decode_rows_per_match(rows_per_match: i32) -> Result<RowsPerMatch> {
    match payload::RowsPerMatch::try_from(rows_per_match).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown rows_per_match {rows_per_match}"
        ))
    })? {
        payload::RowsPerMatch::OneRow => Ok(RowsPerMatch::OneRow),
        payload::RowsPerMatch::AllRowsShowEmpty => {
            Ok(RowsPerMatch::AllRows(EmptyMatchesMode::Show))
        }
        payload::RowsPerMatch::AllRowsOmitEmpty => {
            Ok(RowsPerMatch::AllRows(EmptyMatchesMode::Omit))
        }
        payload::RowsPerMatch::AllRowsWithUnmatched => {
            Ok(RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched))
        }
        payload::RowsPerMatch::Unspecified => {
            plan_err!("rows_per_match must be explicit in Substrait payload")
        }
    }
}

pub(super) fn decode_after_match_skip(
    skip: Option<payload::AfterMatchSkip>,
) -> Result<AfterMatchSkip> {
    let skip = skip.ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "AFTER MATCH SKIP must be explicit in Substrait payload".to_string(),
        )
    })?;
    let kind = payload::AfterMatchSkipKind::try_from(skip.kind).map_err(|_| {
        datafusion::common::DataFusionError::Plan(format!(
            "unknown AFTER MATCH SKIP kind {}",
            skip.kind
        ))
    })?;
    match kind {
        payload::AfterMatchSkipKind::PastLastRow
        | payload::AfterMatchSkipKind::ToNextRow
            if !skip.symbol.is_empty() =>
        {
            plan_err!(
                "AFTER MATCH SKIP {kind:?} must not set symbol '{}'",
                skip.symbol
            )
        }
        payload::AfterMatchSkipKind::PastLastRow => Ok(AfterMatchSkip::PastLastRow),
        payload::AfterMatchSkipKind::ToNextRow => Ok(AfterMatchSkip::ToNextRow),
        payload::AfterMatchSkipKind::ToFirst => Ok(AfterMatchSkip::ToFirst(skip.symbol)),
        payload::AfterMatchSkipKind::ToLast => Ok(AfterMatchSkip::ToLast(skip.symbol)),
        payload::AfterMatchSkipKind::Unspecified => {
            plan_err!("AFTER MATCH SKIP kind is unspecified")
        }
    }
}

pub(super) fn decode_pattern(pattern: Option<payload::RowPattern>) -> Result<Pattern> {
    use payload::row_pattern::Kind;

    let pattern = pattern.ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE payload missing pattern".to_string(),
        )
    })?;
    match pattern.kind.ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE pattern missing kind".to_string(),
        )
    })? {
        Kind::Symbol(symbol) => {
            match payload::PatternSymbol::try_from(symbol).map_err(|_| {
                datafusion::common::DataFusionError::Plan(format!(
                    "unknown pattern symbol {symbol}"
                ))
            })? {
                payload::PatternSymbol::Start => Ok(Pattern::Symbol(Symbol::Start)),
                payload::PatternSymbol::End => Ok(Pattern::Symbol(Symbol::End)),
                payload::PatternSymbol::Unspecified => {
                    plan_err!("pattern symbol is unspecified")
                }
            }
        }
        Kind::NamedSymbol(symbol) => Ok(Pattern::Symbol(Symbol::Named(symbol.name))),
        Kind::Exclude(symbol) => Ok(Pattern::Exclude(Symbol::Named(symbol.name))),
        Kind::Permute(symbols) => Ok(Pattern::Permute(
            symbols.names.into_iter().map(Symbol::Named).collect(),
        )),
        Kind::List(list) => {
            let patterns = list
                .patterns
                .into_iter()
                .map(Some)
                .map(decode_pattern)
                .collect::<Result<Vec<_>>>()?;
            match payload::PatternListKind::try_from(list.kind).map_err(|_| {
                datafusion::common::DataFusionError::Plan(format!(
                    "unknown pattern list kind {}",
                    list.kind
                ))
            })? {
                payload::PatternListKind::Concat => Ok(Pattern::Concat(patterns)),
                payload::PatternListKind::Alternation => {
                    Ok(Pattern::Alternation(patterns))
                }
                payload::PatternListKind::Unspecified => {
                    plan_err!("pattern list kind is unspecified")
                }
            }
        }
        Kind::Group(pattern) => {
            Ok(Pattern::Group(Box::new(decode_pattern(Some(*pattern))?)))
        }
        Kind::Repetition(repetition) => {
            let pattern = repetition.pattern.ok_or_else(|| {
                datafusion::common::DataFusionError::Plan(
                    "pattern repetition missing inner pattern".to_string(),
                )
            })?;
            Ok(Pattern::Repetition(
                Box::new(decode_pattern(Some(*pattern))?),
                quantifier::decode(
                    repetition.quantifier,
                    repetition.lower,
                    repetition.upper,
                )?,
            ))
        }
    }
}
