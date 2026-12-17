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
    MatchMetadataColumn, MatchRecognizeOutputSpec, MatchRecognizeSortDirection,
    NavigationOffsets, RowsPerMatch,
};
use crate::planning::NamedExpr;
use crate::planning::bound_expr_lowering::LoweredSourceMatch;
use crate::planning::logical::{BoundMatchSource, LoweredMatchSpec};
use datafusion::common::{Column, DFSchema, Result};
use datafusion::logical_expr::{Expr, Extension, LogicalPlan, SortExpr};

use crate::planning::MatchRecognizePlanningContext;
use crate::planning::measures;
use crate::planning::phases::{
    AssembledNode, MatcherNodeSpec, MatcherOutputMode, assemble_node_from_logical_parts,
    finalize_output_with_navigation_offsets, materialize_partition_keys,
    prepare_input_from_logical_spec, process_defines,
};
use crate::planning::source::{BoundMatchSpec, MatchRecognizePlanningCapabilities};

struct AssembledSourceMatch {
    node: AssembledNode,
    rows_per_match: RowsPerMatch,
    table_schema: Arc<DFSchema>,
    source_partition_by: Vec<Expr>,
    source_order_by: Vec<SortExpr>,
    navigation_offsets: NavigationOffsets,
}

/// Turn a bound `MATCH_RECOGNIZE` request into a complete logical plan.
///
/// This uses the default source capabilities. It canonicalizes and validates
/// the request against `input`, lowers its expressions, builds the semantic
/// [`crate::planning::MatchRecognize`] node, and adds the final projection or
/// aggregation required by the requested output mode.
///
/// # Example
///
/// This one-symbol request accepts each input row because an omitted `DEFINE`
/// condition defaults to true.
///
/// ```rust
/// use datafusion::logical_expr::{LogicalPlan, LogicalPlanBuilder, lit};
/// use datafusion_match_recognize::planning::{
///     AfterMatchSkip, BoundMatchSpec, DefaultMatchRecognizePlanningContext,
///     EmptyMatchesMode, Pattern, RowsPerMatch, Symbol,
///     plan_match_recognize_from_source,
/// };
///
/// # fn build() -> datafusion::error::Result<LogicalPlan> {
/// let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?.build()?;
/// let spec = BoundMatchSpec {
///     partition_by: vec![],
///     order_by: vec![],
///     source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
///     after_match_skip: AfterMatchSkip::PastLastRow,
///     pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
///     symbols: vec!["A".to_string()],
///     definitions: vec![],
///     measures: vec![],
/// };
/// let mut context = DefaultMatchRecognizePlanningContext::new();
/// plan_match_recognize_from_source(&mut context, input, spec)
/// # }
/// # build()?;
/// # Ok::<(), datafusion::error::DataFusionError>(())
/// ```
///
/// # Errors
///
/// Returns an error when the request is inconsistent with `input`, contains an
/// invalid or unsupported clause, cannot be lowered with `context`, or cannot
/// produce a valid output plan.
pub fn plan_match_recognize_from_source(
    context: &mut dyn MatchRecognizePlanningContext,
    input: LogicalPlan,
    spec: BoundMatchSpec,
) -> Result<LogicalPlan> {
    plan_match_recognize_from_source_with_capabilities(
        context,
        input,
        spec,
        MatchRecognizePlanningCapabilities::default(),
    )
}

/// Turn a bound request into a complete logical plan while enforcing source
/// capabilities.
///
/// In addition to the semantic node and its prepared input, the returned plan
/// contains the projection or aggregation that produces the requested table
/// output.
///
/// # Errors
///
/// Returns an error when the request is inconsistent with `input`, uses a
/// feature disabled by `capabilities`, contains an invalid or unsupported
/// clause, cannot be lowered with `context`, or cannot produce a valid output
/// plan.
pub fn plan_match_recognize_from_source_with_capabilities(
    context: &mut dyn MatchRecognizePlanningContext,
    input: LogicalPlan,
    spec: BoundMatchSpec,
    capabilities: MatchRecognizePlanningCapabilities,
) -> Result<LogicalPlan> {
    let assembled = assemble_match_recognize_from_source(
        context,
        input,
        spec,
        capabilities,
        NativeOneRowPlanningPolicy::Opportunistic,
    )?;
    finalize_output_with_navigation_offsets(
        assembled.node,
        &assembled.rows_per_match,
        &assembled.table_schema,
        assembled.navigation_offsets,
        &assembled.source_partition_by,
        &assembled.source_order_by,
    )
}

/// Build the `MatchRecognize` node and its prepared input without final output
/// projection or aggregation.
///
/// A Substrait consumer uses this form when surrounding standard relations
/// already perform those final output steps. The returned plan is therefore not
/// a replacement for the complete-plan helpers when the caller expects the
/// source request's final table schema.
///
/// # Errors
///
/// Returns an error when the request is inconsistent with `input`, uses a
/// feature disabled by `capabilities`, contains an invalid or unsupported
/// clause, or cannot be lowered with `context`.
pub fn plan_match_recognize_node_from_source_with_capabilities(
    context: &mut dyn MatchRecognizePlanningContext,
    input: LogicalPlan,
    spec: BoundMatchSpec,
    capabilities: MatchRecognizePlanningCapabilities,
) -> Result<LogicalPlan> {
    let assembled = assemble_match_recognize_from_source(
        context,
        input,
        spec,
        capabilities,
        NativeOneRowPlanningPolicy::Disabled,
    )?;
    Ok(LogicalPlan::Extension(Extension {
        node: Arc::new(assembled.node.matcher),
    }))
}

/// Build a semantic node that must perform native ONE ROW finalization.
///
/// This is used when an interchange payload records that surrounding standard
/// relations were planned against the native one-row node boundary. Planning
/// fails instead of silently rebuilding the row-stream boundary when the
/// complete measure program is no longer eligible.
///
/// # Errors
///
/// Returns the same planning errors as
/// [`plan_match_recognize_node_from_source_with_capabilities`], and returns an
/// error when the complete measure program cannot be finalized inside the
/// semantic node.
#[cfg(feature = "substrait")]
pub(crate) fn plan_match_recognize_native_one_row_node_from_source_with_capabilities(
    context: &mut dyn MatchRecognizePlanningContext,
    input: LogicalPlan,
    spec: BoundMatchSpec,
    capabilities: MatchRecognizePlanningCapabilities,
) -> Result<LogicalPlan> {
    let assembled = assemble_match_recognize_from_source(
        context,
        input,
        spec,
        capabilities,
        NativeOneRowPlanningPolicy::Required,
    )?;
    Ok(LogicalPlan::Extension(Extension {
        node: Arc::new(assembled.node.matcher),
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeOneRowPlanningPolicy {
    Disabled,
    Opportunistic,
    #[cfg(feature = "substrait")]
    Required,
}

impl NativeOneRowPlanningPolicy {
    const fn allows_native(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    const fn is_required(self) -> bool {
        #[cfg(feature = "substrait")]
        {
            matches!(self, Self::Required)
        }
        #[cfg(not(feature = "substrait"))]
        {
            false
        }
    }
}

fn assemble_match_recognize_from_source(
    context: &mut dyn MatchRecognizePlanningContext,
    input: LogicalPlan,
    spec: BoundMatchSpec,
    capabilities: MatchRecognizePlanningCapabilities,
    native_one_row_policy: NativeOneRowPlanningPolicy,
) -> Result<AssembledSourceMatch> {
    let (bound_source, lowered) =
        BoundMatchSource::try_new_and_lower(context, input, spec, capabilities)?;
    let bound_source = Arc::new(bound_source);
    let LoweredSourceMatch {
        input,
        mut spec,
        navigation_offsets,
        source_partition_by,
        source_order_by,
        mut volatile_key_exprs,
    } = lowered;
    let requirements = bound_source.requirements();
    // The public projection uses the source schema and expressions.
    let table_schema = Arc::clone(bound_source.input().schema());
    let (input, key_exprs) = materialize_partition_keys(input, &mut spec)?;

    let pattern_info = spec.pattern.structural_info();
    let table_rows_per_match = spec.source_rows_per_match.clone();
    let partition_by = spec.partition_by.clone();
    let order_by = spec_order_by_to_sort_exprs(&spec);
    let after_match_skip = spec.after_match_skip.clone();
    let mut measures_exprs = std::mem::take(&mut spec.measures)
        .into_iter()
        .map(|measure| NamedExpr {
            name: measure.name.expect("validated source measure has a name"),
            expr: measure.expression,
        })
        .collect::<Vec<_>>();
    // Capture source columns read by MEASURES before `simplify_one_row_measures`
    // rewrites them, so pre-window factoring never credits measure operands as retired.
    let measure_source_columns: Vec<Column> = if !requirements
        .requires_match_aware_defines()
        && matches!(table_rows_per_match, RowsPerMatch::OneRow)
    {
        measures_exprs
            .iter()
            .flat_map(|measure| measure.expr.column_refs().into_iter().cloned())
            .collect()
    } else {
        Vec::new()
    };
    let mut pre_define_summary_schema = None;
    let mut native_summaries = if native_one_row_policy.allows_native()
        && matches!(table_rows_per_match, RowsPerMatch::OneRow)
    {
        let summary_input_schema =
            summary_input_schema(input.schema(), &spec.symbols, navigation_offsets)?;
        let define_windows = datafusion::logical_expr::utils::find_window_exprs(
            spec.definitions
                .iter()
                .map(|definition| &definition.predicate),
        );
        measures::simplify_one_row_measures(
            &mut measures_exprs,
            &partition_by,
            &define_windows,
            &input,
            summary_input_schema.as_ref(),
            pattern_info.min_match_rows() > 0,
        )?;
        let summaries = measures::plan_selected_match_summaries(
            &measures_exprs,
            summary_input_schema.as_ref(),
            &measures::one_row_group_exprs(&partition_by),
            true,
        );
        pre_define_summary_schema = Some(summary_input_schema);
        summaries
    } else {
        None
    };
    // Materializing validated row-level partition keys preserves DEFINE dependencies.
    let mut prepared = prepare_input_from_logical_spec(
        context,
        input,
        &spec,
        &order_by,
        requirements,
        !volatile_key_exprs.is_empty(),
    )?;
    if let Some(live) = &mut prepared.live_source_columns {
        live.extend(measure_source_columns);
    }
    prepared.prepared_exprs.append(&mut volatile_key_exprs);
    prepared.prepared_exprs.extend(key_exprs);
    let matcher_rows_per_match = prepared.matcher_rows_per_match.clone();
    let processed = process_defines(context, prepared)?;
    if native_summaries.is_none()
        && native_one_row_policy.allows_native()
        && matches!(table_rows_per_match, RowsPerMatch::OneRow)
        && !processed.prepared_exprs.is_empty()
    {
        native_summaries = plan_summaries_with_prepared_exprs(
            &measures_exprs,
            &processed,
            &spec.symbols,
            &partition_by,
            navigation_offsets,
        )?;
    }
    if native_summaries.is_none()
        && native_one_row_policy.is_required()
        && let Some(summary_input_schema) = pre_define_summary_schema
    {
        // Legacy V0 Substrait OneRowNode payloads may carry non-direct measures
        // that Substrait import expands via `grouped_output_plan`.
        native_summaries = measures::plan_selected_match_summaries(
            &measures_exprs,
            summary_input_schema.as_ref(),
            &measures::one_row_group_exprs(&partition_by),
            false,
        );
    }
    if native_one_row_policy.is_required() && native_summaries.is_none() {
        return datafusion::common::plan_err!(
            "MATCH_RECOGNIZE semantic node requires native ONE ROW finalization, but its complete measure program is not eligible"
        );
    }
    let matcher_output = match native_summaries {
        Some(plan) => {
            measures_exprs = plan.measures_exprs;
            MatcherOutputMode::SelectedSummaries(plan.summaries)
        }
        None => MatcherOutputMode::Rows(matcher_rows_per_match),
    };

    let matcher = assemble_node_from_logical_parts(
        processed,
        MatcherNodeSpec {
            partition_by,
            order_by,
            after_match_skip,
            pattern: spec.pattern,
            output: matcher_output,
            navigation_offsets,
            bound_source,
        },
    )?;

    Ok(AssembledSourceMatch {
        node: AssembledNode {
            matcher,
            measures_exprs,
            has_exclusions: pattern_info.has_exclusions(),
        },
        rows_per_match: table_rows_per_match,
        table_schema,
        source_partition_by,
        source_order_by,
        navigation_offsets,
    })
}

fn summary_input_schema(
    input_schema: &Arc<DFSchema>,
    symbols: &[String],
    navigation_offsets: NavigationOffsets,
) -> Result<Arc<DFSchema>> {
    use crate::core::classifier_bits_col_name;
    use std::collections::BTreeSet;
    use std::str::FromStr;

    let classifier_columns: BTreeSet<String> = symbols
        .iter()
        .map(|s| classifier_bits_col_name(s))
        .collect();
    let passthrough_indices = input_schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| {
            MatchMetadataColumn::from_str(field.name()).is_err()
                && !classifier_columns.contains(field.name())
        })
        .map(|(i, _)| i)
        .collect();
    MatchRecognizeOutputSpec::with_validated_navigation_offsets(
        passthrough_indices,
        MatchMetadataColumn::public_output().to_vec(),
        symbols.to_vec(),
        navigation_offsets,
    )
    .build_df_schema(input_schema)
}

fn plan_summaries_with_prepared_exprs(
    measures_exprs: &[NamedExpr],
    processed: &crate::planning::phases::ProcessedDefines,
    symbols: &[String],
    partition_by: &[Expr],
    navigation_offsets: NavigationOffsets,
) -> Result<Option<measures::SelectedMatchSummaryPlan>> {
    use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
    use datafusion::logical_expr::col;
    use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;

    let input_schema = processed.input.schema();
    let mut input_coercer = TypeCoercionRewriter::new(input_schema.as_ref());
    let prepared: Vec<_> = processed
        .prepared_exprs
        .iter()
        .filter(|item| {
            item.name.starts_with("__mr_expr_")
                && !item.expr.is_volatile()
                && datafusion::logical_expr::utils::find_window_exprs(std::iter::once(
                    &item.expr,
                ))
                .is_empty()
                && input_schema.has_column_with_unqualified_name(&item.name)
        })
        .map(|item| {
            let coerced = item.expr.clone().rewrite(&mut input_coercer).data().ok();
            (&item.expr, coerced, item.name.as_str())
        })
        .collect();
    if prepared.is_empty() {
        return Ok(None);
    }
    let summary_schema = summary_input_schema(input_schema, symbols, navigation_offsets)?;
    let mut summary_coercer = TypeCoercionRewriter::new(summary_schema.as_ref());
    let mut try_replace = |expr: &mut Expr| -> bool {
        let coerced = expr.clone().rewrite(&mut summary_coercer).data().ok();
        let matched = prepared.iter().find_map(|(orig, prep_coerced, name)| {
            (*orig == expr
                || prep_coerced.as_ref() == Some(expr)
                || coerced
                    .as_ref()
                    .is_some_and(|c| *orig == c || prep_coerced.as_ref() == Some(c)))
            .then_some(*name)
        });
        let Some(name) = matched else {
            return false;
        };
        *expr = col(name);
        true
    };
    let mut any_substituted = false;
    let rewritten: Vec<NamedExpr> = measures_exprs
        .iter()
        .map(|measure| {
            let expr = measure
                .expr
                .clone()
                .transform_down(|node| {
                    let Expr::AggregateFunction(mut aggr) = node else {
                        return Ok(Transformed::no(node));
                    };
                    if let [arg] = aggr.params.args.as_mut_slice()
                        && (try_replace(arg)
                            || match arg {
                                Expr::Cast(cast) => try_replace(cast.expr.as_mut()),
                                _ => false,
                            })
                    {
                        any_substituted = true;
                        return Ok(Transformed::yes(Expr::AggregateFunction(aggr)));
                    }
                    Ok(Transformed::no(Expr::AggregateFunction(aggr)))
                })?
                .data;
            Ok(NamedExpr {
                name: measure.name.clone(),
                expr,
            })
        })
        .collect::<Result<_>>()?;
    if !any_substituted {
        return Ok(None);
    }
    Ok(measures::plan_selected_match_summaries(
        &rewritten,
        summary_schema.as_ref(),
        &measures::one_row_group_exprs(partition_by),
        true,
    ))
}

fn spec_order_by_to_sort_exprs(spec: &LoweredMatchSpec) -> Vec<SortExpr> {
    spec.order_by
        .iter()
        .map(|sort| {
            let asc = matches!(sort.direction, MatchRecognizeSortDirection::Asc);
            let nulls_first = matches!(
                sort.null_ordering,
                crate::core::MatchRecognizeNullOrdering::First
            );
            SortExpr::new(sort.expr.clone(), asc, nulls_first)
        })
        .collect()
}
