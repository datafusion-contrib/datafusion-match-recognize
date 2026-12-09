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

//! Prepare DEFINE predicates and their inputs for logical program construction.

mod managed;
mod process;
#[cfg(test)]
mod tests;

use super::MatchRecognizeRequirements;
use super::cross_symbol_navigation::materialize_cross_symbol_navigation;
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, RowsPerMatch, SymbolEvalMode,
    classifier_bits_col_name,
};
use crate::planning::logical::utils::{build_match_aware_schema, prepare_windows};
use crate::planning::logical::{
    ExecutableMatchProgramInput, LogicalSymbolInput, LoweredMatchSpec,
    ManagedAggregateInput, StaticExtractionInput,
};
use crate::planning::phases::{PreparedInput, SymbolPlan, SymbolPlanPredicate};
use crate::planning::static_extraction::{StaticAnalysis, StaticExtraction};
use crate::planning::{ManagedAggregate, MatchRecognizePlanningContext, NamedExpr};
use datafusion::arrow::datatypes::{DataType, FieldRef};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{
    Column, DFSchema, Result, ScalarValue, TableReference, plan_err,
};
use datafusion::logical_expr::expr::Cast;
use datafusion::logical_expr::{
    Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder, SortExpr, lit,
};
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub(crate) use managed::direct_widening_column;
pub(crate) use process::expr_can_produce_undeclared_nulls;
pub use process::process_defines;
#[cfg(feature = "substrait")]
pub(crate) use process::static_define_predicate_expr;

use managed::{SymbolPlanner, expr_uses_match_metadata};
#[cfg(test)]
use managed::{
    aggregate_requires_define_demand, canonicalize_managed_aggregates, current_row_last,
    expr_uses_deferred_match_metadata, expr_uses_local_match_metadata,
    prepare_aggregate_args, prepare_anchor_arithmetic,
};
use process::add_default_defines;
#[cfg(test)]
use process::{promote_resolved_history_symbols, unresolved_history_columns};

/// Probe an expression's post-coercion field without retaining casts on the
/// original expression, leaving session-aware `TypeCoercion` to materialize
/// casts (including timestamps) later.
fn probe_coerced_field(
    expr: &Expr,
    schema: &DFSchema,
) -> Result<(Option<TableReference>, FieldRef)> {
    expr.clone()
        .rewrite(&mut TypeCoercionRewriter::new(schema))?
        .data
        .to_field(schema)
}

/// Coerce an untyped `DataType::Null` DEFINE predicate to `DataType::Boolean`
/// via `CAST`, preserving fallible or volatile subexpressions.
pub(crate) fn coerce_define_predicate(
    name: &str,
    predicate: &mut Expr,
    schema: &DFSchema,
) -> Result<()> {
    // Probe without retaining casts so session-aware `TypeCoercion` still owns
    // timestamp casts and reports invalid subexpressions cleanly.
    let data_type = probe_coerced_field(predicate, schema)
        .map(|(_, field)| field.data_type().clone())
        .or_else(|_| predicate.get_type(schema))?;
    match data_type {
        DataType::Boolean => Ok(()),
        DataType::Null => {
            let inner = std::mem::replace(predicate, lit(true));
            *predicate = Expr::Cast(Cast::new(Box::new(inner), DataType::Boolean));
            Ok(())
        }
        data_type => plan_err!(
            "MATCH_RECOGNIZE DEFINE predicate for symbol '{name}' must be Boolean, got {data_type}"
        ),
    }
}

pub(crate) fn prepare_input_from_logical_spec(
    context: &mut dyn MatchRecognizePlanningContext,
    input: LogicalPlan,
    spec: &LoweredMatchSpec,
    order_by: &[SortExpr],
    requirements: &MatchRecognizeRequirements,
    source_keys_are_volatile: bool,
) -> Result<PreparedInput> {
    prepare_input_from_planned_symbols(
        context,
        input,
        spec.symbols.iter().cloned().collect(),
        spec.definitions
            .iter()
            .map(|definition| NamedExpr {
                name: definition.symbol.clone(),
                expr: definition.predicate.clone(),
            })
            .collect(),
        &spec.partition_by,
        order_by,
        &spec.source_rows_per_match,
        requirements.requires_match_aware_defines(),
        source_keys_are_volatile,
    )
}

fn passthrough_projection_exprs(input: &LogicalPlan) -> Vec<Expr> {
    input
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let qualifier = input.schema().qualified_field(i).0.cloned();
            let col = Column::new(qualifier, f.name());
            Expr::Column(col)
        })
        .collect()
}

fn coerce_planned_define_types(
    schema: &DFSchema,
    symbols: &mut [NamedExpr],
) -> Result<()> {
    for symbol in symbols {
        coerce_define_predicate(&symbol.name, &mut symbol.expr, schema)?;
    }
    Ok(())
}

fn append_missing_managed_aggregate_placeholders(
    projection_exprs: &mut Vec<Expr>,
    schema: &DFSchema,
    managed_aggregates: &[ManagedAggregate],
) -> Result<()> {
    use datafusion::common::metadata::FieldMetadata;

    for agg in managed_aggregates {
        let col_name = agg.column_name();
        if schema.has_column_with_unqualified_name(&col_name) {
            continue;
        }
        let (_, field) =
            probe_coerced_field(&Expr::AggregateFunction(agg.func.clone()), schema)?;
        let val = ScalarValue::try_from(field.data_type())?;
        let metadata =
            (!field.metadata().is_empty()).then(|| FieldMetadata::from(field.as_ref()));
        projection_exprs.push(Expr::Literal(val, metadata).alias(col_name));
    }
    Ok(())
}

fn build_prepare_input_projection(
    input: LogicalPlan,
    all_symbol_names: &BTreeSet<String>,
    prepared_exprs: &[NamedExpr],
    requires_match_metadata_placeholders: bool,
    managed_aggregates: &[ManagedAggregate],
) -> Result<LogicalPlan> {
    let mut projection_exprs = passthrough_projection_exprs(&input);

    // Calculate each prepared aggregate argument once per row. The VM can then
    // read a column instead of reevaluating the expression for every candidate.
    for NamedExpr { name, expr } in prepared_exprs {
        if input.schema().has_column_with_unqualified_name(name) {
            continue;
        }
        projection_exprs.push(expr.clone().alias(name));
    }

    if requires_match_metadata_placeholders {
        // Runtime replaces these placeholder values with match metadata.
        for col in MatchMetadataColumn::all() {
            let col_name = col.as_ref();
            if input.schema().has_column_with_unqualified_name(col_name) {
                continue;
            }

            let val = match col {
                MatchMetadataColumn::PathId => ScalarValue::Int64(Some(0)),
                MatchMetadataColumn::MatchSequenceNumber => ScalarValue::Int64(None),
                MatchMetadataColumn::MatchNumber => ScalarValue::Int64(None),
                // Keep classifier placeholder nullable to match runtime metadata semantics.
                MatchMetadataColumn::Classifier => ScalarValue::Utf8(None),
                MatchMetadataColumn::Excluded => ScalarValue::Boolean(None),
            };
            projection_exprs.push(lit(val).alias(col_name));
        }

        // Runtime fills one classifier bitset column for every pattern variable.
        for name in all_symbol_names {
            let col_name = classifier_bits_col_name(name);
            if input.schema().has_column_with_unqualified_name(&col_name) {
                continue;
            }
            projection_exprs.push(lit(ScalarValue::Boolean(None)).alias(col_name));
        }
    }

    if !managed_aggregates.is_empty() {
        // Managed aggregate arguments may reference aliases introduced by this
        // same projection (for example prepared aggregate columns or
        // metadata/classifier placeholders), so placeholder type inference must
        // see the post-coercion projected schema even though the returned plan
        // keeps the original expressions in a single final projection node.
        let placeholder_fields = projection_exprs
            .iter()
            .map(|expr| probe_coerced_field(expr, input.schema()))
            .collect::<Result<Vec<_>>>()?;
        let placeholder_schema = DFSchema::new_with_metadata(
            placeholder_fields,
            input.schema().metadata().clone(),
        )?;
        append_missing_managed_aggregate_placeholders(
            &mut projection_exprs,
            &placeholder_schema,
            managed_aggregates,
        )?;
    }

    LogicalPlanBuilder::from(input)
        .project(projection_exprs)?
        .build()
}

fn replace_managed_columns(
    expr: &mut Expr,
    replacements: &BTreeMap<String, Column>,
) -> Result<()> {
    if !replacements.is_empty() {
        *expr = expr
            .clone()
            .transform_up(|node| {
                if let Expr::Column(column) = &node
                    && column.relation.is_none()
                    && let Some(replacement) = replacements.get(&column.name)
                {
                    return Ok(Transformed::yes(Expr::Column(replacement.clone())));
                }
                Ok(Transformed::no(node))
            })?
            .data;
    }
    Ok(())
}

/// The complete value must be safe even on rows that no candidate accepts.
pub(crate) fn is_safe_input_expr(expr: &Expr, base_schema: &DFSchema) -> bool {
    expr.column_refs()
        .into_iter()
        .all(|column| base_schema.is_column_from_schema(column))
        && crate::planning::expr_safety::can_discard_scalar(expr, Some(base_schema))
}

#[expect(
    clippy::too_many_arguments,
    reason = "input preparation keeps source volatility alongside executable key bindings"
)]
pub(super) fn prepare_input_from_planned_symbols(
    context: &mut dyn MatchRecognizePlanningContext,
    mut input: LogicalPlan,
    pattern_vars: BTreeSet<String>,
    mut planned_symbols: Vec<NamedExpr>,
    partition_by: &[Expr],
    order_by: &[SortExpr],
    rows_per_match: &RowsPerMatch,
    requires_match_aware: bool,
    source_keys_are_volatile: bool,
) -> Result<PreparedInput> {
    let table_schema = Arc::clone(input.schema());
    // Source validation has already checked original names; prepared key columns
    // may legitimately use private names by this point.
    let define_schema = if requires_match_aware {
        build_match_aware_schema(input.schema(), &pattern_vars)?
    } else {
        Arc::clone(input.schema())
    };
    coerce_planned_define_types(&define_schema, &mut planned_symbols)?;

    // ONE ROW finalization may still need a downstream Aggregate over row output.
    let matcher_rows_per_match = match rows_per_match {
        RowsPerMatch::OneRow => RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        other => other.clone(),
    };
    // Only static ONE ROW queries can retire unused source columns ahead of
    // input windows (ALL ROWS exposes every source column unless pruned later).
    let live_source_columns = (!requires_match_aware
        && matches!(rows_per_match, RowsPerMatch::OneRow))
    .then(|| {
        partition_by
            .iter()
            .chain(order_by.iter().map(|sort| &sort.expr))
            .flat_map(|expr| expr.column_refs().into_iter().cloned())
            .collect()
    });
    if !requires_match_aware {
        let mut symbol_plans = planned_symbols
            .into_iter()
            .map(|definition| SymbolPlan {
                name: definition.name,
                predicate: SymbolPlanPredicate::Static(definition.expr),
            })
            .collect();
        add_default_defines(&pattern_vars, &mut symbol_plans);
        return Ok(PreparedInput {
            input,
            matcher_rows_per_match,
            requires_match_aware,
            pattern_vars,
            managed_aggregates: Vec::new(),
            prepared_exprs: Vec::new(),
            symbol_plans,
            // Static relationships are analyzed after deterministic input windows
            // have been lowered onto shared columns in process_defines.
            symbol_relationships: Default::default(),
            live_source_columns,
        });
    }

    let classifier_symbols = pattern_vars
        .iter()
        .map(|symbol| (classifier_bits_col_name(symbol), symbol.clone()))
        .collect::<BTreeMap<_, _>>();
    let classifier_columns = classifier_symbols.keys().cloned().collect::<BTreeSet<_>>();
    let static_analysis = StaticAnalysis::new(&classifier_columns);

    // Bind volatile input windows before deriving local and Deferred copies
    // of one source condition. Both copies must read the same input occurrence.
    let (input_with_windows, volatile_windows) = prepare_windows(
        input,
        planned_symbols
            .iter_mut()
            .map(|definition| &mut definition.expr),
        [],
        |expr| {
            expr.is_volatile()
                && crate::planning::define::is_static(expr, static_analysis)
        },
    )?;
    input = input_with_windows;

    let disable_managed = context.match_recognize_options().disable_managed_aggregates;
    let (prepared_input, mut prepared_exprs) = if source_keys_are_volatile {
        // The matcher uses prepared key columns, but cross-symbol navigation
        // keeps its existing Deferred route for volatile source keys.
        (input, Vec::new())
    } else {
        materialize_cross_symbol_navigation(
            input,
            &mut planned_symbols,
            &table_schema,
            partition_by,
            order_by,
            static_analysis,
            !disable_managed,
            context.options(),
        )?
    };
    input = prepared_input;
    prepared_exprs.extend(volatile_windows);

    // Compare conditions before aggregate extraction replaces parts with
    // internal columns; only the original conditions preserve every relationship.
    let relationship_schema = build_match_aware_schema(input.schema(), &pattern_vars)?;
    let symbol_relationships =
        crate::planning::symbol_relationships::analyze_all_symbol_relationships(
            &planned_symbols,
            &relationship_schema,
            context.options(),
        );

    let mut planner = SymbolPlanner::new(input.schema(), partition_by);
    let mut symbol_plans = Vec::new();
    for definition in planned_symbols {
        symbol_plans.push(planner.plan_symbol(
            definition,
            input.schema(),
            &classifier_symbols,
            static_analysis,
            disable_managed,
            context.options(),
        )?);
    }
    let SymbolPlanner {
        managed_aggregates,
        bindings,
        ..
    } = planner;

    log::debug!(
        "prepare_input: total extracted managed aggregates: {}",
        managed_aggregates.len()
    );

    let requires_match_metadata_placeholders =
        symbol_plans.iter().any(|plan| {
            plan.predicate.mode().requires_deferred()
                || plan
                    .predicate
                    .expressions()
                    .into_iter()
                    .flatten()
                    .any(|expr| expr_uses_match_metadata(expr, &classifier_symbols))
        }) || managed_aggregates.iter().any(|agg| {
            agg.func
                .params
                .args
                .iter()
                .any(|expr| expr_uses_match_metadata(expr, &classifier_symbols))
                || agg.func.params.order_by.iter().any(|sort_expr| {
                    expr_uses_match_metadata(&sort_expr.expr, &classifier_symbols)
                })
                || agg.func.params.filter.as_ref().is_some_and(|expr| {
                    expr_uses_match_metadata(expr.as_ref(), &classifier_symbols)
                })
        });

    let aggregate_exprs = bindings.into_named_exprs();
    let input = build_prepare_input_projection(
        input,
        &pattern_vars,
        &aggregate_exprs,
        requires_match_metadata_placeholders,
        &managed_aggregates,
    )?;

    prepared_exprs.extend(aggregate_exprs);
    Ok(PreparedInput {
        input,
        matcher_rows_per_match,
        requires_match_aware,
        pattern_vars,
        managed_aggregates,
        prepared_exprs,
        symbol_plans,
        symbol_relationships,
        live_source_columns,
    })
}

/// Mutable planning form for match-aware DEFINEs, separate from static membership.
pub enum CandidatePredicate {
    Local(Expr),
    History {
        expr: Expr,
        local: Option<LocalHistoryPredicate>,
    },
}

pub struct LocalHistoryPredicate {
    pub expr: Expr,
    pub history_columns: BTreeSet<String>,
}

impl CandidatePredicate {
    pub(crate) fn into_logical(self, name: String) -> LogicalSymbolInput {
        match self {
            Self::Local(expr) => LogicalSymbolInput::incremental(name, expr),
            Self::History { expr, local: None } => {
                LogicalSymbolInput::deferred(name, expr)
            }
            Self::History {
                expr,
                local: Some(local),
            } => LogicalSymbolInput::hybrid(name, local.expr, expr),
        }
    }
}

impl SymbolPlanPredicate {
    pub(crate) fn candidate(predicate: CandidatePredicate) -> Self {
        Self::MatchAware(Box::new(predicate))
    }

    #[cfg(test)]
    pub(crate) fn match_aware(&self) -> Option<&CandidatePredicate> {
        match self {
            Self::MatchAware(predicate) => Some(predicate),
            Self::Static(_) | Self::Demanded(_) => None,
        }
    }

    pub fn mode(&self) -> SymbolEvalMode {
        use CandidatePredicate::{History, Local};
        match self {
            Self::Static(_) | Self::Demanded(_) => SymbolEvalMode::Static,
            Self::MatchAware(predicate) => match predicate.as_ref() {
                Local(_) => SymbolEvalMode::Incremental,
                History { local: None, .. } => SymbolEvalMode::Deferred,
                History { local: Some(_), .. } => SymbolEvalMode::Hybrid,
            },
        }
    }

    pub fn expressions(&self) -> [Option<&Expr>; 2] {
        use CandidatePredicate::{History, Local};
        match self {
            Self::Static(expr) | Self::Demanded(expr) => [Some(expr), None],
            Self::MatchAware(predicate) => match predicate.as_ref() {
                Local(expr) | History { expr, local: None } => [Some(expr), None],
                History {
                    expr,
                    local: Some(local),
                } => [Some(&local.expr), Some(expr)],
            },
        }
    }

    pub fn expressions_mut(&mut self) -> [Option<&mut Expr>; 2] {
        use CandidatePredicate::{History, Local};
        match self {
            Self::Static(expr) | Self::Demanded(expr) => [Some(expr), None],
            Self::MatchAware(predicate) => match predicate.as_mut() {
                Local(expr) | History { expr, local: None } => [Some(expr), None],
                History {
                    expr,
                    local: Some(local),
                } => [Some(&mut local.expr), Some(expr)],
            },
        }
    }
}

pub(crate) fn into_program_input(
    managed_aggregates: Vec<ManagedAggregate>,
    static_extractions: Vec<StaticExtraction>,
) -> Option<ExecutableMatchProgramInput> {
    ExecutableMatchProgramInput::new(
        static_extractions
            .into_iter()
            .map(|extraction| {
                StaticExtractionInput::new(
                    extraction.expr,
                    extraction.kind,
                    extraction.symbols,
                )
            })
            .collect(),
        managed_aggregates
            .into_iter()
            .map(|aggregate| ManagedAggregateInput::new(aggregate.func, aggregate.symbol))
            .collect(),
    )
}
