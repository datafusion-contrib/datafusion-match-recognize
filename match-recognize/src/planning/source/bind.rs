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

use std::collections::BTreeMap;

use crate::core::{
    AfterMatchSkip, MatchRecognizeOutputContract, Pattern, RowsPerMatch, Symbol,
};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{
    Column, DFSchema, Result, ScalarValue, TableReference, plan_err,
};
use datafusion::logical_expr::Expr;

use super::capabilities::MatchRecognizePlanningCapabilities;
use super::expr::{BoundMatchExpr, MatchPatternFieldRef};
use super::spec::{BoundMatchSpec, CanonicalBoundMatchSpec};
use super::validate::{
    SourceClause, is_mr_reserved_function_name, reject_reserved_identifier,
    validate_clause_source_expr, validate_column_identifiers, validate_input_expr,
    validate_input_schema_identifiers, validate_pattern_symbols_and_quantifiers,
};

pub(super) struct CanonicalSymbolMap {
    by_key: BTreeMap<String, String>,
}

fn symbol_key(symbol: &str) -> String {
    symbol.to_ascii_lowercase()
}

impl CanonicalSymbolMap {
    fn new(symbols: &[String]) -> Self {
        Self {
            by_key: symbols
                .iter()
                .map(|symbol| (symbol_key(symbol), symbol.clone()))
                .collect(),
        }
    }

    fn canonical_symbols(&self) -> Vec<String> {
        self.by_key.values().cloned().collect()
    }

    fn canonicalize(&self, context: &str, symbol: String) -> Result<String> {
        reject_reserved_identifier(context, &symbol)?;
        let key = symbol_key(&symbol);
        self.by_key.get(&key).cloned().ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(format!(
                "MATCH_RECOGNIZE source {context} '{symbol}' references an unknown pattern symbol"
            ))
        })
    }

    pub(super) fn contains_relation(&self, relation: &TableReference) -> bool {
        self.by_key.contains_key(&symbol_key(relation.table()))
    }
}

pub(crate) fn canonicalize_bound_match_spec(
    input_schema: &DFSchema,
    spec: BoundMatchSpec,
    capabilities: MatchRecognizePlanningCapabilities,
) -> Result<CanonicalBoundMatchSpec> {
    let mut canonical = CanonicalBoundMatchSpec::new(spec);
    let spec = canonical.as_spec_mut();
    spec.validate()
        .map_err(|err| datafusion::common::DataFusionError::Plan(err.to_string()))?;
    capabilities.validate_for_spec(spec)?;
    crate::planning::type_validation::validate_schema(input_schema)?;
    validate_input_schema_identifiers(input_schema)?;
    validate_pattern_symbols_and_quantifiers(spec)?;

    let pattern_symbols = CanonicalSymbolMap::new(&spec.symbols);
    spec.symbols = pattern_symbols.canonical_symbols();
    let pattern = std::mem::replace(&mut spec.pattern, Pattern::Concat(Vec::new()));
    spec.pattern = canonicalize_pattern_symbols(pattern, &pattern_symbols)?;
    let skip = std::mem::replace(&mut spec.after_match_skip, AfterMatchSkip::PastLastRow);
    spec.after_match_skip = canonicalize_after_match_skip(skip, &pattern_symbols)?;
    for expr in &mut spec.partition_by {
        let raw = std::mem::replace(expr, BoundMatchExpr::Literal(ScalarValue::Null));
        *expr = canonicalize_clause_expr(
            input_schema,
            &pattern_symbols,
            SourceClause::PartitionBy,
            raw,
        )?;
    }
    for sort in &mut spec.order_by {
        let raw =
            std::mem::replace(&mut sort.expr, BoundMatchExpr::Literal(ScalarValue::Null));
        sort.expr = canonicalize_clause_expr(
            input_schema,
            &pattern_symbols,
            SourceClause::OrderBy,
            raw,
        )?;
    }
    for definition in &mut spec.definitions {
        let symbol = std::mem::take(&mut definition.symbol);
        definition.symbol = pattern_symbols.canonicalize("DEFINE symbol", symbol)?;
        let raw = std::mem::replace(
            &mut definition.predicate,
            BoundMatchExpr::Literal(ScalarValue::Null),
        );
        definition.predicate = canonicalize_clause_expr(
            input_schema,
            &pattern_symbols,
            SourceClause::Define,
            raw,
        )?;
    }
    for measure in &mut spec.measures {
        if let Some(name) = &measure.name {
            reject_reserved_identifier("MEASURES name", name)?;
        }
        let raw = std::mem::replace(
            &mut measure.expression,
            BoundMatchExpr::Literal(ScalarValue::Null),
        );
        measure.expression = canonicalize_clause_expr(
            input_schema,
            &pattern_symbols,
            SourceClause::Measures,
            raw,
        )?;
    }
    if let MatchRecognizeOutputContract::ExplicitNamedExpressions(expressions) =
        &mut spec.output
    {
        for expr in expressions {
            reject_reserved_identifier("explicit output name", &expr.name)?;
            let raw = std::mem::replace(
                &mut expr.expression,
                BoundMatchExpr::Literal(ScalarValue::Null),
            );
            expr.expression = canonicalize_clause_expr(
                input_schema,
                &pattern_symbols,
                SourceClause::ExplicitOutput,
                raw,
            )?;
        }
    }

    if spec.source_rows_per_match == RowsPerMatch::OneRow
        && matches!(spec.output, MatchRecognizeOutputContract::Derived)
        && spec.partition_by.is_empty()
        && spec.measures.is_empty()
    {
        return plan_err!(
            "MATCH_RECOGNIZE ONE ROW PER MATCH requires at least one PARTITION BY or MEASURES expression"
        );
    }

    Ok(canonical)
}

fn canonicalize_clause_expr(
    input_schema: &DFSchema,
    pattern_symbols: &CanonicalSymbolMap,
    clause: SourceClause,
    expr: BoundMatchExpr,
) -> Result<BoundMatchExpr> {
    let expr = canonicalize_source_expr(input_schema, pattern_symbols, expr)?;
    if let Err(err) = validate_clause_source_expr(clause, &expr) {
        expr.drop_binary_tree();
        return Err(err);
    }
    Ok(expr)
}

fn canonicalize_pattern_symbols(
    pattern: Pattern,
    symbols: &CanonicalSymbolMap,
) -> Result<Pattern> {
    match pattern {
        Pattern::Symbol(symbol) => Ok(Pattern::Symbol(canonicalize_pattern_symbol(
            symbol, symbols,
        )?)),
        Pattern::Exclude(symbol) => Ok(Pattern::Exclude(canonicalize_pattern_symbol(
            symbol, symbols,
        )?)),
        Pattern::Permute(permuted) => Ok(Pattern::Permute(
            permuted
                .into_iter()
                .map(|symbol| canonicalize_pattern_symbol(symbol, symbols))
                .collect::<Result<Vec<_>>>()?,
        )),
        Pattern::Concat(patterns) => Ok(Pattern::Concat(
            patterns
                .into_iter()
                .map(|pattern| canonicalize_pattern_symbols(pattern, symbols))
                .collect::<Result<Vec<_>>>()?,
        )),
        Pattern::Group(pattern) => Ok(Pattern::Group(Box::new(
            canonicalize_pattern_symbols(*pattern, symbols)?,
        ))),
        Pattern::Alternation(patterns) => Ok(Pattern::Alternation(
            patterns
                .into_iter()
                .map(|pattern| canonicalize_pattern_symbols(pattern, symbols))
                .collect::<Result<Vec<_>>>()?,
        )),
        Pattern::Repetition(pattern, quantifier) => Ok(Pattern::Repetition(
            Box::new(canonicalize_pattern_symbols(*pattern, symbols)?),
            quantifier,
        )),
    }
}

fn canonicalize_pattern_symbol(
    symbol: Symbol,
    symbols: &CanonicalSymbolMap,
) -> Result<Symbol> {
    match symbol {
        Symbol::Named(name) => {
            Ok(Symbol::Named(symbols.canonicalize("pattern symbol", name)?))
        }
        Symbol::Start | Symbol::End => Ok(symbol),
    }
}

fn canonicalize_after_match_skip(
    after_match_skip: AfterMatchSkip,
    symbols: &CanonicalSymbolMap,
) -> Result<AfterMatchSkip> {
    match after_match_skip {
        AfterMatchSkip::ToFirst(symbol) => Ok(AfterMatchSkip::ToFirst(
            symbols.canonicalize("AFTER MATCH SKIP target", symbol)?,
        )),
        AfterMatchSkip::ToLast(symbol) => Ok(AfterMatchSkip::ToLast(
            symbols.canonicalize("AFTER MATCH SKIP target", symbol)?,
        )),
        AfterMatchSkip::PastLastRow | AfterMatchSkip::ToNextRow => Ok(after_match_skip),
    }
}

fn canonicalize_source_expr(
    input_schema: &DFSchema,
    pattern_symbols: &CanonicalSymbolMap,
    expr: BoundMatchExpr,
) -> Result<BoundMatchExpr> {
    expr.try_map_parts_with(
        &mut |node| match node {
            BoundMatchExpr::Aggregate(aggregate) => {
                reject_reserved_identifier("aggregate function name", &aggregate.name)?;
                if is_mr_reserved_function_name(&aggregate.name) {
                    return plan_err!(
                        "MATCH_RECOGNIZE source aggregate '{}' must use a structured source expression",
                        aggregate.name
                    );
                }
                if let Some(symbol) = aggregate.wildcard_symbol.take() {
                    aggregate.wildcard_symbol = Some(
                        pattern_symbols
                            .canonicalize("aggregate wildcard symbol", symbol)?,
                    );
                }
                Ok(())
            }
            BoundMatchExpr::Alias { name, .. } => {
                reject_reserved_identifier("source alias", name)
            }
            BoundMatchExpr::ScalarFunction { name, args } => {
                if name.as_str() == crate::planning::BUILTIN_SUBSTRING_NAME {
                    if !matches!(args.len(), 2 | 3) {
                        return plan_err!(
                            "MATCH_RECOGNIZE SUBSTRING expects two or three arguments"
                        );
                    }
                } else {
                    reject_reserved_identifier("scalar function name", name)?;
                }
                if is_mr_reserved_function_name(name) {
                    return plan_err!(
                        "MATCH_RECOGNIZE source scalar function '{}' must use a structured source expression",
                        name
                    );
                }
                Ok(())
            }
            _ => Ok(()),
        },
        &mut |input| {
            validate_input_expr(input_schema, pattern_symbols, &input)?;
            canonicalize_input_expr_columns(input_schema, input)
        },
        &mut |column| {
            canonicalize_source_column(
                input_schema,
                pattern_symbols,
                "input column",
                column,
            )
        },
        &mut |field| {
            let symbol =
                pattern_symbols.canonicalize("pattern field symbol", field.symbol)?;
            Ok(MatchPatternFieldRef {
                symbol,
                column: canonicalize_source_column(
                    input_schema,
                    pattern_symbols,
                    "pattern field source column",
                    field.column,
                )?,
            })
        },
        &mut Ok,
        &mut |_| {},
    )
}

fn canonicalize_column(input_schema: &DFSchema, column: Column) -> Result<Column> {
    validate_column_identifiers("source column", &column)?;
    let (qualifier, field) = input_schema.qualified_field_from_column(&column)?;
    Ok(Column::new(qualifier.cloned(), field.name().clone()))
}

fn canonicalize_source_column(
    input_schema: &DFSchema,
    pattern_symbols: &CanonicalSymbolMap,
    context: &str,
    column: Column,
) -> Result<Column> {
    if let Some(relation) = &column.relation
        && pattern_symbols.contains_relation(relation)
        && input_schema.qualified_field_from_column(&column).is_err()
    {
        return plan_err!(
            "MATCH_RECOGNIZE source {context} '{}.{}' uses pattern symbol qualifier '{}'; source-column qualifiers must identify input relations",
            relation,
            column.name,
            relation.table()
        );
    }
    canonicalize_column(input_schema, column)
}

fn canonicalize_input_expr_columns(input_schema: &DFSchema, expr: Expr) -> Result<Expr> {
    Ok(expr
        .transform_up(|node| match node {
            Expr::Column(column) => Ok(Transformed::yes(Expr::Column(
                canonicalize_column(input_schema, column)?,
            ))),
            other => Ok(Transformed::no(other)),
        })?
        .data)
}
