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

use std::collections::BTreeSet;

use crate::core::{Pattern, is_reserved_internal_column_name};
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, Result, TableReference, plan_err};
use datafusion::logical_expr::Expr;

use super::bind::CanonicalSymbolMap;
use super::expr::{BoundMatchExpr, MatchNavigation};
use super::spec::BoundMatchSpec;

#[derive(Clone, Copy)]
pub(super) enum SourceClause {
    PartitionBy,
    OrderBy,
    Define,
    Measures,
    ExplicitOutput,
}

impl SourceClause {
    fn name(self) -> &'static str {
        match self {
            Self::PartitionBy => "PARTITION BY",
            Self::OrderBy => "ORDER BY",
            Self::Define => "DEFINE",
            Self::Measures => "MEASURES",
            Self::ExplicitOutput => "explicit output",
        }
    }

    fn allows_row_pattern_constructs(self) -> bool {
        matches!(self, Self::Define | Self::Measures | Self::ExplicitOutput)
    }

    fn allows_input_expr_windows(self) -> bool {
        matches!(self, Self::Define)
    }
}
pub(super) fn validate_clause_source_expr(
    clause: SourceClause,
    expr: &BoundMatchExpr,
) -> Result<()> {
    let mut pending = vec![(expr, false, false)];
    while let Some((expr, within_navigation, within_aggregate)) = pending.pop() {
        if within_aggregate && matches!(expr, BoundMatchExpr::Navigation(_)) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} aggregates cannot contain navigation",
                clause.name()
            );
        }
        if within_navigation && matches!(expr, BoundMatchExpr::Navigation(_)) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} navigation cannot nest this navigation call; only PREV/NEXT may directly wrap FIRST/LAST",
                clause.name()
            );
        }

        match expr {
            BoundMatchExpr::InputExpr(expr) => {
                if !clause.allows_input_expr_windows()
                    && input_expr_contains_window(expr)?
                {
                    return plan_err!(
                        "MATCH_RECOGNIZE source {} expression cannot contain window expressions",
                        clause.name()
                    );
                }
            }
            BoundMatchExpr::PatternField(_)
            | BoundMatchExpr::Metadata(_)
            | BoundMatchExpr::Navigation(_)
            | BoundMatchExpr::Aggregate(_)
                if !clause.allows_row_pattern_constructs() =>
            {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} expression cannot contain MATCH_RECOGNIZE constructs",
                    clause.name()
                );
            }
            BoundMatchExpr::Aggregate(aggregate) => {
                if let Some(symbol) = &aggregate.wildcard_symbol {
                    if !aggregate.name.eq_ignore_ascii_case("count") {
                        return plan_err!(
                            "MATCH_RECOGNIZE aggregate '{}({symbol}.*)' is only supported for COUNT",
                            aggregate.name
                        );
                    }
                    if !aggregate.args.is_empty() {
                        return plan_err!(
                            "MATCH_RECOGNIZE aggregate 'COUNT({symbol}.*)' cannot also contain positional arguments"
                        );
                    }
                    if aggregate.distinct {
                        return plan_err!(
                            "MATCH_RECOGNIZE aggregate 'COUNT(DISTINCT {symbol}.*)' is not supported"
                        );
                    }
                }
            }
            _ => {}
        }

        let child_start = pending.len();
        if let BoundMatchExpr::Navigation(
            MatchNavigation::Prev {
                expr: inner,
                offset,
                default,
            }
            | MatchNavigation::Next {
                expr: inner,
                offset,
                default,
            },
        ) = expr
            && let BoundMatchExpr::Navigation(
                MatchNavigation::First {
                    expr: inner_expr,
                    offset: inner_offset,
                }
                | MatchNavigation::Last {
                    expr: inner_expr,
                    offset: inner_offset,
                },
            ) = inner.as_ref()
        {
            // Compound navigation: physical PREV/NEXT directly wrapping logical
            // FIRST/LAST. Neither operand may contain any further navigation.
            pending.push((inner_expr, true, within_aggregate));
            if let Some(inner_offset) = inner_offset {
                pending.push((inner_offset, true, within_aggregate));
            }
            if let Some(offset) = offset {
                pending.push((offset, true, within_aggregate));
            }
            if let Some(default) = default {
                pending.push((default, true, within_aggregate));
            }
        } else {
            let within_navigation =
                within_navigation || matches!(expr, BoundMatchExpr::Navigation(_));
            // Keep aggregate validation ahead of lowering, which can erase self LAST
            // inside aggregate arguments, FILTER, or ORDER BY.
            let within_aggregate =
                within_aggregate || matches!(expr, BoundMatchExpr::Aggregate(_));
            expr.try_for_each_child(|child| {
                pending.push((child, within_navigation, within_aggregate));
                Ok(())
            })?;
        }
        pending[child_start..].reverse();
    }
    Ok(())
}

fn input_expr_contains_window(expr: &Expr) -> Result<bool> {
    let mut contains_window = false;
    expr.apply(|node| {
        if matches!(node, Expr::WindowFunction(_)) {
            contains_window = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(contains_window)
}

pub(super) fn validate_input_expr(
    input_schema: &DFSchema,
    pattern_symbols: &CanonicalSymbolMap,
    expr: &Expr,
) -> Result<()> {
    expr.apply(|node| {
        classify_input_expr_node(input_schema, pattern_symbols, node)?;
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

fn classify_input_expr_node(
    input_schema: &DFSchema,
    pattern_symbols: &CanonicalSymbolMap,
    expr: &Expr,
) -> Result<()> {
    match expr {
        Expr::Alias(alias) => {
            reject_reserved_identifier("InputExpr alias", &alias.name)?;
            if let Some(relation) = &alias.relation {
                reject_reserved_relation("InputExpr alias qualifier", relation)?;
            }
            Ok(())
        }
        Expr::Column(column) => {
            validate_column_identifiers("InputExpr column", column)?;
            if let Some(relation) = &column.relation
                && pattern_symbols.contains_relation(relation)
                && input_schema.qualified_field_from_column(column).is_err()
            {
                return plan_err!(
                    "MATCH_RECOGNIZE source InputExpr cannot use pattern-qualified column '{}.{}'; use BoundMatchExpr::PatternField",
                    relation.table(),
                    column.name()
                );
            }
            Ok(())
        }
        Expr::ScalarVariable(_, _) => {
            plan_err!("MATCH_RECOGNIZE source InputExpr cannot contain scalar variables")
        }
        Expr::Literal(_, metadata) => {
            if metadata.is_some() {
                return plan_err!(
                    "MATCH_RECOGNIZE source InputExpr cannot contain literal field metadata"
                );
            }
            Ok(())
        }
        Expr::BinaryExpr(_) => Ok(()),
        Expr::Like(_) | Expr::SimilarTo(_) => Ok(()),
        Expr::Not(_)
        | Expr::IsNotNull(_)
        | Expr::IsNull(_)
        | Expr::IsTrue(_)
        | Expr::IsFalse(_)
        | Expr::IsUnknown(_)
        | Expr::IsNotTrue(_)
        | Expr::IsNotFalse(_)
        | Expr::IsNotUnknown(_)
        | Expr::Negative(_)
        | Expr::Between(_)
        | Expr::Case(_)
        | Expr::Cast(_)
        | Expr::TryCast(_)
        | Expr::InList(_) => Ok(()),
        Expr::ScalarFunction(function) => {
            let name = function.name();
            reject_reserved_identifier("InputExpr scalar function", name)?;
            if crate::planning::define::is_metadata_placeholder(&function.func) {
                return plan_err!(
                    "MATCH_RECOGNIZE source InputExpr cannot contain metadata placeholder '{}'; use BoundMatchExpr::Metadata",
                    name
                );
            }
            Ok(())
        }
        Expr::AggregateFunction(_) => {
            plan_err!(
                "MATCH_RECOGNIZE source InputExpr cannot contain aggregate expressions; use BoundMatchExpr::Aggregate"
            )
        }
        Expr::WindowFunction(window) => {
            reject_reserved_identifier("InputExpr window function", window.fun.name())?;
            if crate::planning::define::is_navigation_window(&window.fun) {
                return plan_err!(
                    "MATCH_RECOGNIZE source InputExpr cannot contain MATCH_RECOGNIZE window function '{}'; use structured navigation source expressions",
                    window.fun.name()
                );
            }
            Ok(())
        }
        Expr::Exists(_)
        | Expr::InSubquery(_)
        | Expr::SetComparison(_)
        | Expr::ScalarSubquery(_) => {
            plan_err!("MATCH_RECOGNIZE source InputExpr cannot contain subqueries")
        }
        #[allow(deprecated)]
        Expr::Wildcard { .. } => {
            plan_err!("MATCH_RECOGNIZE source InputExpr cannot contain wildcards")
        }
        Expr::GroupingSet(_) => {
            plan_err!("MATCH_RECOGNIZE source InputExpr cannot contain grouping sets")
        }
        Expr::Placeholder(_) => {
            plan_err!("MATCH_RECOGNIZE source InputExpr cannot contain placeholders")
        }
        Expr::OuterReferenceColumn(_, _) => {
            plan_err!(
                "MATCH_RECOGNIZE source InputExpr cannot contain outer reference columns"
            )
        }
        Expr::Unnest(_) => {
            plan_err!("MATCH_RECOGNIZE source InputExpr cannot contain UNNEST")
        }
        Expr::HigherOrderFunction(_) | Expr::Lambda(_) | Expr::LambdaVariable(_) => {
            plan_err!(
                "MATCH_RECOGNIZE source InputExpr cannot contain higher-order or lambda expressions"
            )
        }
    }
}
pub(super) fn validate_pattern_symbols_and_quantifiers(
    spec: &BoundMatchSpec,
) -> Result<()> {
    for symbol in &spec.symbols {
        reject_reserved_identifier("pattern symbol", symbol)?;
    }
    validate_source_pattern_quantifiers(&spec.pattern)
}

/// Possessive forms encode proven optimizer decisions, not source semantics.
/// Reject them before lowering so composite, nullable, or anchored caller
/// patterns cannot rely on the runtime's narrower row-local suppression rule.
/// Also reject zero upper-bound or inverted quantifiers (`{0}`, `{0,0}`, `{,0}`,
/// `{m,n}` with `m > n`).
pub(crate) fn validate_source_pattern_quantifiers(pattern: &Pattern) -> Result<()> {
    match pattern {
        Pattern::Repetition(inner, quantifier) => {
            if quantifier.is_possessive() {
                return plan_err!(
                    "MATCH_RECOGNIZE possessive quantifiers are internal optimizer markers and cannot be supplied in a source pattern"
                );
            }
            let bounds = quantifier.bounds();
            if let Some(max) = bounds.max {
                if bounds.min > max {
                    return plan_err!(
                        "MATCH_RECOGNIZE pattern quantifier lower bound {} exceeds upper bound {}",
                        bounds.min,
                        max
                    );
                }
                if max == 0 {
                    return plan_err!(
                        "MATCH_RECOGNIZE pattern quantifier upper bound must be greater than zero"
                    );
                }
            }
            validate_source_pattern_quantifiers(inner)
        }
        Pattern::Group(inner) => validate_source_pattern_quantifiers(inner),
        Pattern::Concat(patterns) | Pattern::Alternation(patterns) => {
            for pattern in patterns {
                validate_source_pattern_quantifiers(pattern)?;
            }
            Ok(())
        }
        Pattern::Symbol(_) | Pattern::Exclude(_) | Pattern::Permute(_) => Ok(()),
    }
}

/// Reject pattern symbols that coincide with an input table qualifier, ignoring
/// ASCII case. The first collision in `symbols` determines the diagnostic.
///
/// Retained for SemVer compatibility with `0.56.0`; `MATCH_RECOGNIZE` now
/// resolves pattern variables and input table qualifiers per clause.
#[deprecated(
    since = "0.56.1",
    note = "MATCH_RECOGNIZE now resolves pattern variables and input table qualifiers per clause; this helper is no longer called by the planner"
)]
pub fn validate_pattern_qualifiers<'a>(
    input_schema: &DFSchema,
    symbols: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let input_qualifiers = input_schema
        .iter()
        .filter_map(|(qualifier, _)| qualifier)
        .map(|qualifier| qualifier.table().to_ascii_lowercase())
        .collect::<BTreeSet<_>>();
    for symbol in symbols {
        if input_qualifiers.contains(&symbol.to_ascii_lowercase()) {
            return plan_err!(
                "MATCH_RECOGNIZE pattern symbol '{}' is ambiguous with an input qualifier; rename the pattern symbol or table alias",
                symbol
            );
        }
    }
    Ok(())
}

pub(super) fn validate_input_schema_identifiers(input_schema: &DFSchema) -> Result<()> {
    for (qualifier, field) in input_schema.iter() {
        validate_arrow_field_identifiers(field)?;
        if let Some(qualifier) = qualifier {
            reject_reserved_relation("source input qualifier", qualifier)?;
        }
    }
    Ok(())
}

fn validate_arrow_field_identifiers(field: &Field) -> Result<()> {
    reject_reserved_input_column_identifier(field.name())?;
    validate_data_type_identifiers(field.data_type())
}

fn validate_data_type_identifiers(data_type: &DataType) -> Result<()> {
    match data_type {
        DataType::List(field)
        | DataType::ListView(field)
        | DataType::LargeList(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => validate_arrow_field_identifiers(field),
        DataType::Struct(fields) => {
            for field in fields {
                validate_arrow_field_identifiers(field)?;
            }
            Ok(())
        }
        DataType::Dictionary(_, value_type) => validate_data_type_identifiers(value_type),
        DataType::RunEndEncoded(run_ends, values) => {
            validate_arrow_field_identifiers(run_ends)?;
            validate_arrow_field_identifiers(values)
        }
        _ => Ok(()),
    }
}

pub(super) fn validate_column_identifiers(context: &str, column: &Column) -> Result<()> {
    reject_reserved_identifier(context, column.name())?;
    if let Some(relation) = &column.relation {
        reject_reserved_relation(context, relation)?;
    }
    Ok(())
}

fn reject_reserved_relation(context: &str, relation: &TableReference) -> Result<()> {
    for part in [
        relation.catalog(),
        relation.schema(),
        Some(relation.table()),
    ]
    .into_iter()
    .flatten()
    {
        reject_reserved_identifier(context, part)?;
    }
    Ok(())
}

pub(super) fn reject_reserved_identifier(context: &str, name: &str) -> Result<()> {
    if is_reserved_internal_column_name(name) {
        return plan_err!(
            "MATCH_RECOGNIZE source {context} '{}' uses a reserved internal prefix",
            name
        );
    }
    Ok(())
}

fn reject_reserved_input_column_identifier(name: &str) -> Result<()> {
    if is_reserved_internal_column_name(name) {
        return plan_err!(
            "MATCH_RECOGNIZE input column '{}' uses reserved internal prefix '__mr_'; alias the column before MATCH_RECOGNIZE",
            name
        );
    }
    Ok(())
}

pub(super) fn is_mr_reserved_function_name(name: &str) -> bool {
    // Function names are registry keys; noncanonical quoted spellings can name
    // distinct user functions. Reserved `__mr_*` identifiers are rejected
    // before this check, and direct placeholder implementations are checked
    // after binding.
    matches!(
        name,
        "classifier"
            | "match_number"
            | "match_sequence_number"
            | "excluded"
            | "first"
            | "last"
            | "prev"
            | "next"
    )
}
