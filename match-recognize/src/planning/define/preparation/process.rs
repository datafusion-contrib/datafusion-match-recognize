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

//! Refine prepared `DEFINE` predicates: default symbols, input windows,
//! history-symbol promotion, static extraction, and row-level projection.

use super::{CandidatePredicate, passthrough_projection_exprs, replace_managed_columns};
use crate::core::{classifier_bits_col_name, symbol_col_name};
use crate::planning::expr_safety::{
    boolean_transport_narrows, can_discard_scalar, can_precompute,
};
use crate::planning::hybrid_guard::is_deferred_dependent_expr;
use crate::planning::logical::utils::{ExprBindings, prepare_windows};
use crate::planning::phases::{
    PreparedInput, ProcessedDefines, SymbolPlan, SymbolPlanPredicate,
};
use crate::planning::static_extraction::{
    ExtractionContext, StaticAnalysis, StaticExtraction, extract_static_subexpressions,
};
use crate::planning::{
    ManagedAggregate, MatchRecognizePlanningContext, NamedExpr,
    can_have_nulls_outside_bitmap,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Column, DFSchema, Result, ScalarValue};
use datafusion::logical_expr::utils::{conjunction, iter_conjunction};
use datafusion::logical_expr::{
    BinaryExpr, Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder, Operator, lit,
};
use std::collections::{BTreeMap, BTreeSet};

/// Keep unresolved aggregate columns and all candidate classifier bitsets.
pub(super) fn unresolved_history_columns(
    define_name: &str,
    columns: &BTreeSet<String>,
    managed_aggregates: &[ManagedAggregate],
    local_symbols: &BTreeSet<String>,
    classifier_columns: &BTreeSet<String>,
) -> BTreeSet<String> {
    columns
        .iter()
        .filter(|column_name| {
            let Some(aggregate) = managed_aggregates
                .iter()
                .find(|aggregate| aggregate.column_name() == **column_name)
            else {
                return true;
            };
            aggregate.symbol.as_deref().is_some_and(|source| {
                source == define_name || !local_symbols.contains(source)
            })
        })
        .cloned()
        .chain(classifier_columns.iter().cloned())
        .collect()
}

pub(super) fn promote_resolved_history_symbols(
    symbol_plans: &mut [SymbolPlan],
    managed_aggregates: &[ManagedAggregate],
) {
    let classifier_columns = symbol_plans
        .iter()
        .map(|plan| classifier_bits_col_name(&plan.name))
        .collect();
    let mut local_symbols = symbol_plans
        .iter()
        .filter(|plan| !plan.predicate.mode().requires_deferred())
        .map(|plan| plan.name.clone())
        .collect::<BTreeSet<_>>();

    loop {
        let mut promoted_any = false;
        for plan in symbol_plans.iter_mut() {
            let SymbolPlanPredicate::MatchAware(predicate) = &mut plan.predicate else {
                continue;
            };
            let CandidatePredicate::History {
                local: Some(local), ..
            } = predicate.as_ref()
            else {
                continue;
            };
            let unresolved = unresolved_history_columns(
                &plan.name,
                &local.history_columns,
                managed_aggregates,
                &local_symbols,
                &classifier_columns,
            );
            if !is_deferred_dependent_expr(&local.expr, &unresolved) {
                **predicate = CandidatePredicate::Local(local.expr.clone());
                local_symbols.insert(plan.name.clone());
                promoted_any = true;
            }
        }
        if !promoted_any {
            break;
        }
    }
}

/// A remaining history predicate evaluates its original aggregate again in
/// Deferred. Volatile occurrences never share state; drop it to evaluate each once.
fn discard_volatile_history_aggregates(
    input: LogicalPlan,
    symbol_plans: &mut [SymbolPlan],
    managed_aggregates: &mut Vec<ManagedAggregate>,
) -> Result<LogicalPlan> {
    let mut dropped = BTreeSet::new();
    let mut demoted_symbols = BTreeSet::new();
    for plan in symbol_plans.iter() {
        if !plan.predicate.mode().requires_deferred() {
            continue;
        }
        for aggregate in managed_aggregates.iter() {
            let own_symbol = aggregate.symbol.as_deref() == Some(plan.name.as_str())
                || (aggregate.symbol.is_none() && symbol_plans.len() == 1);
            if !own_symbol
                || !Expr::AggregateFunction(aggregate.func.clone()).is_volatile()
            {
                continue;
            }
            dropped.insert(aggregate.id);
            demoted_symbols.insert(plan.name.clone());
        }
    }
    if dropped.is_empty() {
        return Ok(input);
    }
    for plan in symbol_plans.iter_mut() {
        if demoted_symbols.contains(&plan.name)
            && let SymbolPlanPredicate::MatchAware(predicate) = &mut plan.predicate
            && let CandidatePredicate::History { local, .. } = predicate.as_mut()
        {
            *local = None;
        }
    }
    let dropped_columns = managed_aggregates
        .iter()
        .filter(|aggregate| dropped.contains(&aggregate.id))
        .map(ManagedAggregate::column_name)
        .collect::<BTreeSet<_>>();
    managed_aggregates.retain(|aggregate| !dropped.contains(&aggregate.id));
    let mut replacements = BTreeMap::new();
    for (id, aggregate) in managed_aggregates.iter_mut().enumerate() {
        let old_column = aggregate.column_name();
        aggregate.id = id;
        replacements.insert(old_column, Column::from_name(aggregate.column_name()));
    }
    for plan in symbol_plans {
        for expr in plan.predicate.expressions_mut().into_iter().flatten() {
            replace_managed_columns(expr, &replacements)?;
        }
        if let SymbolPlanPredicate::MatchAware(predicate) = &mut plan.predicate
            && let CandidatePredicate::History {
                local: Some(local), ..
            } = predicate.as_mut()
        {
            local.history_columns = local
                .history_columns
                .iter()
                .map(|column| {
                    replacements
                        .get(column)
                        .map_or_else(|| column.clone(), |new| new.name.clone())
                })
                .collect();
        }
    }
    // The input already has typed placeholders. Drop unused columns and rename
    // the retained slots to their dense IDs, preserving each placeholder's type.
    let projection = passthrough_projection_exprs(&input)
        .into_iter()
        .filter_map(|expr| {
            let Expr::Column(column) = &expr else {
                unreachable!("passthrough expressions are columns");
            };
            if dropped_columns.contains(&column.name) {
                None
            } else if let Some(replacement) = replacements.get(&column.name) {
                Some(expr.alias(&replacement.name))
            } else {
                Some(expr)
            }
        })
        .collect::<Vec<_>>();
    LogicalPlanBuilder::from(input).project(projection)?.build()
}

pub(super) fn add_default_defines(
    pattern_vars: &BTreeSet<String>,
    symbol_plans: &mut Vec<SymbolPlan>,
) {
    for name in pattern_vars {
        if !symbol_plans
            .iter()
            .any(|plan| plan.name.eq_ignore_ascii_case(name))
        {
            let plan = SymbolPlan {
                name: name.clone(),
                predicate: SymbolPlanPredicate::Static(lit(true)),
            };
            symbol_plans.push(plan);
        }
    }

    symbol_plans.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
    });
}

fn plan_define_windows(
    input: LogicalPlan,
    analysis: StaticAnalysis<'_>,
    symbol_plans: &mut [SymbolPlan],
    prepared_exprs: &mut Vec<NamedExpr>,
) -> Result<LogicalPlan> {
    let (input, bindings) = prepare_windows(
        input,
        symbol_plans
            .iter_mut()
            .flat_map(|plan| plan.predicate.expressions_mut().into_iter().flatten()),
        [],
        |expr| crate::planning::define::is_static(expr, analysis),
    )?;
    prepared_exprs.extend(bindings);
    Ok(input)
}

/// Precompute match-independent parts of `DEFINE` and replace them with their
/// generated column names.
fn extract_static_extractions(
    analysis: StaticAnalysis<'_>,
    input_schema: &DFSchema,
    symbol_plans: &mut [SymbolPlan],
) -> Vec<StaticExtraction> {
    let mut extraction_ctx = ExtractionContext::new(input_schema);

    for plan in symbol_plans {
        if plan.predicate.static_expr().is_some() {
            continue;
        }
        for expr in plan.predicate.expressions_mut().into_iter().flatten() {
            *expr = extract_static_subexpressions(
                expr.clone(),
                analysis,
                &mut extraction_ctx,
                &plan.name,
            );
        }
    }

    let static_extractions = extraction_ctx.extractions;
    log::debug!(
        "process_defines: extracted {} static sub-expressions",
        static_extractions.len()
    );
    static_extractions
}

fn contains_nulls_outside_bitmap(data_type: &DataType) -> bool {
    if can_have_nulls_outside_bitmap(data_type) {
        return true;
    }
    match data_type {
        DataType::List(field)
        | DataType::ListView(field)
        | DataType::LargeList(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => contains_nulls_outside_bitmap(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| contains_nulls_outside_bitmap(field.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| contains_nulls_outside_bitmap(field.data_type())),
        _ => false,
    }
}

fn is_guaranteed_non_null_boolean_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::IsTrue(_)
            | Expr::IsFalse(_)
            | Expr::IsNotTrue(_)
            | Expr::IsNotFalse(_)
            | Expr::IsUnknown(_)
            | Expr::IsNotUnknown(_)
            | Expr::IsNull(_)
            | Expr::IsNotNull(_)
            | Expr::Literal(ScalarValue::Boolean(Some(_)), _)
            | Expr::BinaryExpr(BinaryExpr {
                op: Operator::IsDistinctFrom | Operator::IsNotDistinctFrom,
                ..
            })
    )
}

/// Return whether `expr` is declared non-nullable by DataFusion's schema rules
/// yet can still evaluate to logical SQL `NULL`s because it reads a column
/// whose encoded representation (`Dictionary`/`RunEndEncoded`/`Null`) can store
/// nulls outside the outer validity bitmap.
pub(crate) fn expr_can_produce_undeclared_nulls(expr: &Expr, schema: &DFSchema) -> bool {
    !expr.nullable(schema).unwrap_or(true)
        && !is_guaranteed_non_null_boolean_expr(expr)
        && expr.column_refs().into_iter().any(|column| {
            schema
                .qualified_field_from_column(column)
                .is_ok_and(|(_, field)| contains_nulls_outside_bitmap(field.data_type()))
        })
}

/// Lower a static `DEFINE` predicate for row-level projection, wrapping in
/// `IS TRUE` whenever evaluation can yield SQL `NULL` (including undeclared
/// logical nulls from non-nullable encoded columns).
pub(crate) fn static_define_predicate_expr(
    expr: &Expr,
    schema: &DFSchema,
) -> Result<Expr> {
    if expr.nullable(schema)? || expr_can_produce_undeclared_nulls(expr, schema) {
        Ok(Expr::IsTrue(Box::new(expr.clone())))
    } else {
        Ok(expr.clone())
    }
}

fn build_define_projection(
    input: LogicalPlan,
    symbol_plans: &[SymbolPlan],
    static_extractions: &[StaticExtraction],
) -> Result<LogicalPlan> {
    let mut projection_exprs = passthrough_projection_exprs(&input);

    projection_exprs.extend(
        static_extractions
            .iter()
            .map(|e| e.expr.clone().alias(&e.column_name)),
    );

    for plan in symbol_plans {
        let expr = match &plan.predicate {
            SymbolPlanPredicate::Static(expr) => {
                static_define_predicate_expr(expr, input.schema())?
            }
            SymbolPlanPredicate::Demanded(_) => lit(true),
            // A candidate evaluator owns this result; no input field reads it.
            SymbolPlanPredicate::MatchAware(_) => continue,
        };
        projection_exprs.push(expr.alias(symbol_col_name(&plan.name)));
    }

    LogicalPlanBuilder::from(input)
        .project(projection_exprs)?
        .build()
}

/// Add defaults, Window nodes, mode refinements, optional static columns, and
/// the final row-level `DEFINE` projection.
pub fn process_defines(
    context: &mut dyn MatchRecognizePlanningContext,
    prepared: PreparedInput,
) -> Result<ProcessedDefines> {
    let PreparedInput {
        mut input,
        requires_match_aware,
        pattern_vars,
        mut managed_aggregates,
        mut prepared_exprs,
        mut symbol_plans,
        mut symbol_relationships,
        live_source_columns,
        ..
    } = prepared;

    add_default_defines(&pattern_vars, &mut symbol_plans);
    let static_extractions = if requires_match_aware {
        let mut generated_match_columns = BTreeSet::new();
        for symbol in &pattern_vars {
            generated_match_columns.insert(classifier_bits_col_name(symbol));
            generated_match_columns.insert(symbol_col_name(symbol));
        }
        generated_match_columns
            .extend(managed_aggregates.iter().map(ManagedAggregate::column_name));
        let static_analysis = StaticAnalysis::new(&generated_match_columns);
        input = plan_define_windows(
            input,
            static_analysis,
            &mut symbol_plans,
            &mut prepared_exprs,
        )?;
        promote_resolved_history_symbols(&mut symbol_plans, &managed_aggregates);
        input = discard_volatile_history_aggregates(
            input,
            &mut symbol_plans,
            &mut managed_aggregates,
        )?;
        if context.match_recognize_options().disable_static_extraction {
            Vec::new()
        } else {
            extract_static_extractions(static_analysis, input.schema(), &mut symbol_plans)
        }
    } else {
        let base_width = input.schema().fields().len();
        let (prepared, window_exprs) = prepare_windows(
            input,
            symbol_plans
                .iter_mut()
                .flat_map(|plan| plan.predicate.expressions_mut().into_iter().flatten()),
            [],
            |_| true,
        )?;
        input = prepared;
        let has_added_windows = !window_exprs.is_empty();
        prepared_exprs.extend(window_exprs);

        // Analyze after deterministic windows share columns. Volatile window
        // occurrences retain independent bindings and cannot prove relationships.
        let relationships = symbol_plans
            .iter()
            .map(|plan| NamedExpr {
                name: plan.name.clone(),
                expr: plan
                    .predicate
                    .static_expr()
                    .expect("static planning")
                    .clone(),
            })
            .collect::<Vec<_>>();
        symbol_relationships =
            crate::planning::symbol_relationships::analyze_all_symbol_relationships(
                &relationships,
                input.schema(),
                context.options(),
            );
        if has_added_windows && let Some(live) = &live_source_columns {
            input = factor_pre_window_static_predicates(
                input,
                base_width,
                &mut symbol_plans,
                &mut prepared_exprs,
                live,
            )?;
        }
        for plan in &mut symbol_plans {
            let expr = plan.predicate.static_expr().expect("static planning");
            if !can_precompute(expr, input.schema()) {
                // All-static programs must retain demanded_expr(): physical planning
                // uses it to select PackedNavigation. Mixed programs instead use
                // CandidatePredicate::Local, chosen during aggregate extraction.
                plan.predicate = SymbolPlanPredicate::Demanded(expr.clone());
            }
        }
        Vec::new()
    };
    input = build_define_projection(input, &symbol_plans, &static_extractions)?;

    Ok(ProcessedDefines {
        input,
        symbol_plans,
        managed_aggregates,
        static_extractions,
        prepared_exprs,
        symbol_relationships,
    })
}

fn is_pre_window_row_local_expr(expr: &Expr, base_schema: &DFSchema) -> bool {
    if matches!(expr, Expr::Column(_) | Expr::Literal(..))
        || !can_discard_scalar(expr, Some(base_schema))
        || expr.get_type(base_schema).ok() != Some(DataType::Boolean)
    {
        return false;
    }
    let refs = expr.column_refs();
    !refs.is_empty()
        && refs.into_iter().all(|col| {
            !col.name.starts_with("__mr_")
                && base_schema.qualified_field_from_column(col).is_ok()
        })
}

/// Hoist row-local, discard-safe static DEFINE predicates (or their row-local
/// `AND` conjuncts) below matcher-owned input `Window` layers when jointly
/// retiring wide source columns across the window and its upstream exchange.
///
/// Unwinds only leading `Window` layers that added fields beyond `base_width`
/// so caller-owned `LogicalPlan::Window` nodes remain intact, and runs after
/// `analyze_all_symbol_relationships`.
fn factor_pre_window_static_predicates(
    input: LogicalPlan,
    base_width: usize,
    symbol_plans: &mut [SymbolPlan],
    prepared_exprs: &mut Vec<NamedExpr>,
    live_source_columns: &BTreeSet<Column>,
) -> Result<LogicalPlan> {
    let mut window_layers = Vec::new();
    let mut cursor = &input;
    while cursor.schema().fields().len() > base_width {
        let LogicalPlan::Window(window) = cursor else {
            return Ok(input);
        };
        window_layers.push(window.window_expr.clone());
        cursor = window.input.as_ref();
    }
    if window_layers.is_empty() {
        return Ok(input);
    }
    let base_plan = cursor;
    let base_schema = base_plan.schema();
    let collect_base_cols = |expr: &Expr, out: &mut BTreeSet<usize>| {
        out.extend(
            expr.column_refs()
                .into_iter()
                .filter_map(|c| base_schema.index_of_column(c).ok()),
        );
    };

    let mut kept: BTreeSet<usize> = live_source_columns
        .iter()
        .filter_map(|c| base_schema.index_of_column(c).ok())
        .collect();
    for expr in window_layers.iter().flatten() {
        collect_base_cols(expr, &mut kept);
    }

    struct PreWindowCandidate {
        symbol_idx: usize,
        hoisted: Expr,
        residual: Option<Expr>,
        hoisted_cols: BTreeSet<usize>,
    }

    let mut candidates = Vec::new();
    for (symbol_idx, plan) in symbol_plans.iter().enumerate() {
        let Some(expr) = plan.predicate.static_expr() else {
            continue;
        };
        if !can_precompute(expr, input.schema()) {
            collect_base_cols(expr, &mut kept);
            continue;
        }
        let (hoistable, residual): (Vec<_>, Vec<_>) = iter_conjunction(expr)
            .cloned()
            .partition(|c| is_pre_window_row_local_expr(c, base_schema));
        if hoistable.is_empty() {
            collect_base_cols(expr, &mut kept);
            continue;
        }
        let mut hoisted_cols = BTreeSet::new();
        let (hoisted, residual) = if residual.is_empty() {
            let coerced = static_define_predicate_expr(expr, base_schema)?;
            collect_base_cols(&coerced, &mut hoisted_cols);
            (coerced, None)
        } else {
            let prefix = conjunction(hoistable).expect("non-empty hoistable");
            // Non-nullable Dictionary/encoded operands can still yield NULLs;
            // keep partial 3VL prefixes in place so no undeclared NULL leaks.
            if expr_can_produce_undeclared_nulls(&prefix, base_schema) {
                collect_base_cols(expr, &mut kept);
                continue;
            }
            let rem = conjunction(residual).expect("non-empty residual");
            collect_base_cols(&prefix, &mut hoisted_cols);
            collect_base_cols(&rem, &mut kept);
            (prefix, Some(rem))
        };
        candidates.push(PreWindowCandidate {
            symbol_idx,
            hoisted,
            residual,
            hoisted_cols,
        });
    }

    candidates.retain(|c| c.hoisted_cols.iter().any(|col| !kept.contains(col)));
    if candidates.is_empty() {
        return Ok(input);
    }
    let retired_cols: BTreeSet<usize> = candidates
        .iter()
        .flat_map(|c| c.hoisted_cols.iter().copied())
        .filter(|c| !kept.contains(c))
        .collect();
    let retired_types: Vec<_> = retired_cols
        .iter()
        .map(|&c| base_schema.field(c).data_type())
        .collect();
    if !boolean_transport_narrows(&retired_types, candidates.len()) {
        return Ok(input);
    }

    let mut bindings = ExprBindings::new(input.schema(), []);
    for candidate in candidates {
        let col = bindings.register(candidate.hoisted);
        let new_expr = match candidate.residual {
            None => Expr::Column(col),
            Some(rem) => Expr::Column(col).and(rem),
        };
        symbol_plans[candidate.symbol_idx].predicate =
            SymbolPlanPredicate::Static(new_expr);
    }
    let mut pre_window_exprs = passthrough_projection_exprs(base_plan);
    pre_window_exprs.extend(bindings.aliased_expressions_from(0));
    let mut rebuilt = LogicalPlanBuilder::from(base_plan.clone())
        .project(pre_window_exprs)?
        .build()?;
    for layer in window_layers.into_iter().rev() {
        rebuilt = LogicalPlanBuilder::from(rebuilt).window(layer)?.build()?;
    }
    prepared_exprs.extend(bindings.into_named_exprs());
    Ok(rebuilt)
}
