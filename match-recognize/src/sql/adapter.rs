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

//! SQL adapter for source-level MATCH_RECOGNIZE planning.

use std::collections::BTreeSet;
use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use crate::core::{
    MatchRecognizeDefinition, MatchRecognizeMeasure, MatchRecognizeNamedExpression,
    MatchRecognizeNullOrdering, MatchRecognizeOutputContract,
    MatchRecognizeSortDirection, MatchRecognizeSortExpr, MatchRecognizeSpec,
    MatchRecognizeSpecError, is_reserved_internal_column_name,
};
use crate::planning::{
    BUILTIN_SUBSTRING_NAME, BoundMatchExpr, BoundMatchSpec, MatchAggregateCall,
    MatchExpr, MatchExprSort, MatchMetadataFunction, MatchNavigation,
    MatchPatternFieldRef, MatchPredicateKind, MatchRecognizePlanningContext,
    MatchUnaryOperator, plan_match_recognize_from_source,
};
use datafusion::arrow::datatypes::DataType as ArrowDataType;
use datafusion::common::Column;
use datafusion::common::config::ConfigOptions;
use datafusion::common::{DFSchema, Result, ScalarValue, internal_err, plan_err};
use datafusion::logical_expr::planner::{ContextProvider, RelationPlannerContext};
use datafusion::logical_expr::{AggregateUDF, LogicalPlan, Operator, ScalarUDF};
use datafusion::sql::planner::IdentNormalizer;
#[cfg(any(test, feature = "test-support"))]
use datafusion::sql::sqlparser::ast::TableFactor;
use datafusion::sql::sqlparser::ast::{
    AccessExpr, AfterMatchSkip as SQLAfterMatchSkip, BinaryOperator, CastKind,
    CeilFloorKind, DataType as SQLDataType, DateTimeField, DuplicateTreatment,
    Expr as SQLExpr, Function, FunctionArg, FunctionArgExpr, FunctionArgumentClause,
    FunctionArguments, Ident, MatchRecognizePattern as SQLMatchRecognizePattern,
    Measure as SQLMeasure, ObjectName, OrderByExpr, OrderBySort,
    RowsPerMatch as SQLRowsPerMatch, SymbolDefinition as SQLSymbolDefinition,
    UnaryOperator, Value, ValueWithSpan, WindowFrame, WindowFrameBound, WindowFrameUnits,
    WindowSpec, WindowType,
};

use crate::sql::conversions::{convert_after_match_skip, convert_rows_per_match};
use crate::sql::parser::pattern::{
    dismantle_sql_pattern, sql_pattern_to_df, validate_sql_pattern,
};

/// A source column qualified by a row-pattern symbol.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedPatternField {
    symbol: String,
    column: Ident,
}

impl Display for ParsedPatternField {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.symbol, self.column)
    }
}

/// A source expression whose leaves still contain SQL parser values.
pub type ParsedMatchExpr =
    MatchExpr<Box<SQLExpr>, String, ParsedPatternField, SQLDataType>;
/// A parsed source clause ready for schema binding.
pub type ParsedMatchClause = MatchRecognizeSpec<ParsedMatchExpr>;

fn parsed_input(expr: SQLExpr) -> ParsedMatchExpr {
    MatchExpr::InputExpr(Box::new(expr))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SqlClause {
    PartitionBy,
    OrderBy,
    Define,
    Measures,
}

#[derive(Debug)]
struct AdaptedSqlExpr {
    expr: ParsedMatchExpr,
    structured: bool,
}

struct SqlAdapter<'a> {
    context: &'a dyn ContextProvider,
    pattern_symbols: BTreeSet<String>,
    partition_by: &'a [SQLExpr],
    order_by: &'a [OrderByExpr],
}

/// Bind a parsed clause to `input` and build its DataFusion logical plan.
///
/// # Errors
///
/// Returns a planning error when a pattern-symbol qualifier is ambiguous with
/// an input qualifier, binding fails, or source planning rejects the request.
pub(crate) fn plan_sql_match_recognize(
    context: &mut dyn RelationPlannerContext,
    input: LogicalPlan,
    parsed_clause: ParsedMatchClause,
) -> Result<LogicalPlan> {
    reject_ambiguous_pattern_table_qualifiers(input.schema(), &parsed_clause)?;
    let bound_spec = bind_parsed_match_clause(context, input.schema(), parsed_clause)?;
    plan_bound_match(context, input, bound_spec)
}

/// Owned SQL `MATCH_RECOGNIZE` clause fields for source adaptation.
///
/// Drops the SQL pattern iteratively so deeply stacked quantifiers from
/// `sqlparser` cannot overflow the stack on return or early error.
pub(crate) struct SqlMatchRecognizeParts {
    pub(crate) partition_by: Vec<SQLExpr>,
    pub(crate) order_by: Vec<OrderByExpr>,
    pub(crate) measures: Vec<SQLMeasure>,
    pub(crate) rows_per_match: Option<SQLRowsPerMatch>,
    pub(crate) after_match_skip: Option<SQLAfterMatchSkip>,
    pub(crate) pattern: SQLMatchRecognizePattern,
    pub(crate) symbols: Vec<SQLSymbolDefinition>,
}

impl Drop for SqlMatchRecognizeParts {
    fn drop(&mut self) {
        dismantle_sql_pattern(&mut self.pattern);
    }
}

/// Convert a SQL parser `MATCH_RECOGNIZE` table factor into a source clause.
///
/// # Errors
///
/// Returns a planning error when `table_factor` is not `MATCH_RECOGNIZE`, its
/// pattern or symbol names are invalid, an expression cannot be represented by
/// the source model, or the completed source specification is inconsistent.
#[cfg(any(test, feature = "test-support"))]
pub fn build_parsed_match_clause(
    context: &dyn ContextProvider,
    table_factor: &TableFactor,
) -> Result<ParsedMatchClause> {
    let TableFactor::MatchRecognize {
        partition_by,
        order_by,
        measures,
        rows_per_match,
        after_match_skip,
        pattern,
        symbols,
        ..
    } = table_factor
    else {
        return plan_err!(
            "SQL MATCH_RECOGNIZE adapter requires a MATCH_RECOGNIZE table factor"
        );
    };

    build_parsed_match_clause_parts(
        context,
        SqlMatchRecognizeParts {
            partition_by: partition_by.clone(),
            order_by: order_by.clone(),
            measures: measures.clone(),
            rows_per_match: rows_per_match.clone(),
            after_match_skip: after_match_skip.clone(),
            pattern: pattern.clone(),
            symbols: symbols.clone(),
        },
    )
}

pub(crate) fn build_parsed_match_clause_parts(
    context: &dyn ContextProvider,
    mut parts: SqlMatchRecognizeParts,
) -> Result<ParsedMatchClause> {
    validate_sql_pattern(&parts.pattern)?;
    let df_pattern = sql_pattern_to_df(&parts.pattern);
    let pattern_symbols = df_pattern.symbol_names();
    reject_reserved_pattern_symbols(&pattern_symbols)?;

    // Matcher defaults also govern the windows injected into DEFINE. Resolve
    // them once; explicit ORDER BY lists inside OVER keep their SQL defaults.
    for sort in &mut parts.order_by {
        syntax::sort_ascending(sort)?;
        sort.options.sort.get_or_insert(OrderBySort::Asc);
        sort.options.nulls_first = Some(sort.options.nulls_first.unwrap_or(false));
    }

    // Adapt DEFINE before consuming PARTITION BY and ORDER BY so window
    // injection can inspect the resolved SQL keys without cloning clauses first.
    let symbols = std::mem::take(&mut parts.symbols);
    let (definitions, pattern_symbols) = {
        let adapter = SqlAdapter {
            context,
            pattern_symbols,
            partition_by: &parts.partition_by,
            order_by: &parts.order_by,
        };
        let definitions = symbols
            .into_iter()
            .map(|symbol| {
                let predicate =
                    adapter.adapt_clause_expr(SqlClause::Define, symbol.definition)?;
                Ok(MatchRecognizeDefinition {
                    symbol: symbol.symbol.value,
                    predicate,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        (definitions, adapter.pattern_symbols)
    };

    let adapter = SqlAdapter {
        context,
        pattern_symbols,
        partition_by: &[],
        order_by: &[],
    };
    let parsed_partition_by = std::mem::take(&mut parts.partition_by)
        .into_iter()
        .map(|expr| adapter.adapt_clause_expr(SqlClause::PartitionBy, expr))
        .collect::<Result<Vec<_>>>()?;
    let parsed_order_by = std::mem::take(&mut parts.order_by)
        .into_iter()
        .map(|sort| {
            let asc = matches!(sort.options.sort, None | Some(OrderBySort::Asc));
            let nulls_first = sort.options.nulls_first.unwrap_or(false);
            let expr = adapter.adapt_clause_expr(SqlClause::OrderBy, sort.expr)?;
            Ok(MatchRecognizeSortExpr {
                expr,
                direction: if asc {
                    MatchRecognizeSortDirection::Asc
                } else {
                    MatchRecognizeSortDirection::Desc
                },
                null_ordering: if nulls_first {
                    MatchRecognizeNullOrdering::First
                } else {
                    MatchRecognizeNullOrdering::Last
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let normalizer =
        IdentNormalizer::new(context.options().sql_parser.enable_ident_normalization);
    let measures = std::mem::take(&mut parts.measures)
        .into_iter()
        .map(|measure| {
            let expression =
                adapter.adapt_clause_expr(SqlClause::Measures, measure.expr)?;
            Ok(MatchRecognizeMeasure {
                name: Some(normalizer.normalize(measure.alias)),
                expression,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let spec = MatchRecognizeSpec {
        partition_by: parsed_partition_by,
        order_by: parsed_order_by,
        source_rows_per_match: convert_rows_per_match(parts.rows_per_match.take()),
        after_match_skip: convert_after_match_skip(parts.after_match_skip.take()),
        pattern: df_pattern,
        symbols: adapter.pattern_symbols.into_iter().collect(),
        definitions,
        measures,
        output: MatchRecognizeOutputContract::Derived,
    };
    spec.try_new().map_err(|err| {
        datafusion::common::DataFusionError::Plan(match err {
            MatchRecognizeSpecError::UnknownSkipTarget { symbol } => format!(
                "AFTER MATCH SKIP target symbol '{symbol}' is not in MATCH_RECOGNIZE pattern"
            ),
            MatchRecognizeSpecError::UnknownDefinition { symbol } => format!(
                "MATCH_RECOGNIZE DEFINE symbol '{symbol}' is not in MATCH_RECOGNIZE pattern"
            ),
            err => format!("Invalid MATCH_RECOGNIZE SQL source spec: {err}"),
        })
    })
}

mod binding;
mod expression;
mod rendering;
mod syntax;

use binding::{bind_parsed_match_clause, plan_bound_match};
use rendering::reject_ambiguous_pattern_table_qualifiers;
use syntax::reject_reserved_pattern_symbols;

#[cfg(any(test, feature = "test-support"))]
pub use rendering::render_parsed_match_clause;

#[cfg(test)]
mod tests;
