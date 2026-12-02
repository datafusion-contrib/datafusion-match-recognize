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

//! Prepares physical navigation windows while retaining candidate symbol anchors.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, ExprSchema, Result, ScalarValue};
use datafusion::logical_expr::expr::{
    Case, WindowFunction, WindowFunctionDefinition, WindowFunctionParams,
};
use datafusion::logical_expr::utils::{find_aggregate_exprs, find_window_exprs};
use datafusion::logical_expr::{
    Expr, ExprSchemable, LogicalPlan, SortExpr, WindowFrame, WindowFrameBound,
    WindowFrameUnits, lit,
};
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;
use datafusion_hash_grouped_order::gather::contains_dictionary;

use crate::planning::NamedExpr;
use crate::planning::define::StaticAnalysis;
use crate::planning::expr_safety::scalar_value_type_is_safe;
use crate::planning::logical::utils::causal_window_frame;
use crate::planning::logical::utils::materialize_windows;

#[derive(Debug)]
struct CrossSymbolNavigationRewrite {
    source: Expr,
    value: NavigationValue,
    value_type: DataType,
    default: ScalarValue,
    is_matched: Expr,
    classifier_mask: Expr,
    compound_anchor: Option<(Expr, Expr)>,
}

#[derive(Debug)]
enum NavigationValue {
    Prepared(Expr),
    Candidate {
        expr: Expr,
        inputs: Vec<(Column, Expr)>,
        presence: Expr,
    },
}

impl NavigationValue {
    fn windows(&self) -> impl Iterator<Item = &Expr> {
        let (inputs, last) = match self {
            Self::Prepared(window) => ([].as_slice(), window),
            Self::Candidate {
                inputs, presence, ..
            } => (inputs.as_slice(), presence),
        };
        inputs
            .iter()
            .map(|(_, window)| window)
            .chain(std::iter::once(last))
    }
}

fn eligible_cross_symbol_navigation(
    expr: &Expr,
    table_schema: &Arc<DFSchema>,
    partition_by: &[Expr],
    order_by: &[SortExpr],
    static_analysis: StaticAnalysis<'_>,
    rewrite_next: bool,
    options: &ConfigOptions,
) -> Option<CrossSymbolNavigationRewrite> {
    let Expr::WindowFunction(window) = expr else {
        return None;
    };
    let WindowFunctionDefinition::AggregateUDF(function) = &window.fun else {
        return None;
    };
    let prev = function.as_ref() == crate::functions::udaf::mr_prev_udaf().as_ref();
    let next = rewrite_next
        && function.as_ref() == crate::functions::udaf::mr_next_udaf().as_ref();
    let is_compound = window.params.args.len() == 7;
    if (!prev && !next)
        || (!is_compound && window.params.args.len() != 5)
        || window.params.filter.is_some()
        || window.params.distinct
        || window.params.null_treatment.is_some()
    {
        return None;
    }

    if is_compound {
        let (
            Expr::Literal(ScalarValue::Boolean(Some(_)), _),
            Expr::Literal(logical_offset, _),
        ) = (&window.params.args[5], &window.params.args[6])
        else {
            return None;
        };
        crate::planning::bound_expr_lowering::literal_nonnegative_u64(logical_offset)?;
    }

    let value = &window.params.args[0];
    if value.is_volatile()
        || !crate::planning::define::is_static(value, static_analysis)
        || !value
            .column_refs()
            .into_iter()
            .all(|column| table_schema.is_column_from_schema(column))
        || !find_aggregate_exprs(std::iter::once(value)).is_empty()
        || !find_window_exprs(std::iter::once(value)).is_empty()
    {
        return None;
    }
    // Probe the analyzed type without moving evaluation out of candidate scope.
    // Raw branch types do not establish coercion validity or the final type.
    let value_type = value
        .clone()
        .rewrite(&mut TypeCoercionRewriter::new(table_schema.as_ref()))
        .ok()?
        .data
        .get_type(table_schema.as_ref())
        .ok()?;
    // Rewriting introduces typed NULLs in CASE, window defaults and managed
    // placeholders, so their result type must support ScalarValue expansion.
    // Native LAG/LEAD rebuilds dictionaries without deduplicating values, so even
    // repeated values can overflow a narrow key type when materialized as a batch.
    if !scalar_value_type_is_safe(&value_type) || contains_dictionary(&value_type) {
        return None;
    }
    let Expr::Literal(offset_value, _) = &window.params.args[1] else {
        return None;
    };
    let offset =
        crate::planning::bound_expr_lowering::literal_nonnegative_u64(offset_value)?;
    if (prev || is_compound) && offset == 0 {
        return None;
    }
    let mask_valid = match &window.params.args[4] {
        // At this phase, generated match columns are exactly the known symbol
        // classifiers.
        Expr::Column(mask) => {
            mask.relation.is_none()
                && mask.name.starts_with("__mr_classifier_")
                && !crate::planning::define::is_static(
                    &window.params.args[4],
                    static_analysis,
                )
        }
        // Unqualified compound navigation (`PREV(FIRST(x, lo), po)`) uses the
        // match-row validity mask and still needs partition-wide LAG/LEAD to
        // reach physical rows outside the candidate match.
        other if is_compound => {
            other == &crate::planning::logical::valid_match_row_expr()
        }
        _ => false,
    };
    if !mask_valid {
        return None;
    }
    let Expr::Literal(default, _) =
        crate::planning::bound_expr_lowering::simplified_literal(
            &window.params.args[2],
            options,
        )?
    else {
        return None;
    };
    if !scalar_value_type_is_safe(&default.data_type())
        || contains_dictionary(&default.data_type())
    {
        return None;
    }
    // An untyped NULL value takes the default's type. Otherwise navigation
    // treats NULL defaults as the value type and casts non-null defaults to it.
    // Declining an uncastable default keeps the cast error in Deferred scope.
    let window_default = if value_type.is_null() {
        default
    } else if default.is_null() {
        ScalarValue::Null
    } else {
        default.cast_to(&value_type).ok()?
    };
    let (function, frame) = if prev {
        (
            datafusion::functions_window::lead_lag::lag_udwf(),
            causal_window_frame(),
        )
    } else {
        (
            datafusion::functions_window::lead_lag::lead_udwf(),
            WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::CurrentRow,
                WindowFrameBound::Following(ScalarValue::UInt64(Some(offset))),
            ),
        )
    };
    let shift = |value, default| {
        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(Arc::clone(&function)),
            params: WindowFunctionParams {
                args: vec![value, window.params.args[1].clone(), default],
                partition_by: partition_by.to_vec(),
                order_by: order_by.to_vec(),
                window_frame: frame.clone(),
                filter: None,
                distinct: false,
                null_treatment: None,
            },
        }))
    };
    let prepare_value = crate::planning::expr_safety::can_precompute(value, table_schema);
    let value = if prepare_value {
        NavigationValue::Prepared(shift(value.clone(), lit(window_default.clone())))
    } else {
        // Candidate-only expressions shift their columns individually, each with
        // a NULL default. Safe result types alone do not make those inputs safe.
        if !value.column_refs().into_iter().all(|column| {
            table_schema.data_type(column).is_ok_and(|data_type| {
                scalar_value_type_is_safe(data_type) && !contains_dictionary(data_type)
            })
        }) {
            return None;
        }
        NavigationValue::Candidate {
            expr: value.clone(),
            inputs: value
                .column_refs()
                .into_iter()
                .cloned()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|column| {
                    let shifted =
                        shift(Expr::Column(column.clone()), lit(ScalarValue::Null));
                    (column, shifted)
                })
                .collect(),
            // A real target whose input fields are all NULL still exists. The
            // marker distinguishes it from an absent anchor or target.
            presence: shift(lit(1_i64), lit(ScalarValue::Null)),
        }
    };

    Some(CrossSymbolNavigationRewrite {
        source: expr.clone(),
        value,
        value_type,
        default: window_default,
        is_matched: window.params.args[3].clone(),
        classifier_mask: window.params.args[4].clone(),
        compound_anchor: is_compound
            .then(|| (window.params.args[5].clone(), window.params.args[6].clone())),
    })
}

/// Prepare physical offsets, then select values at the qualified symbol anchor.
///
/// The input window moves through physical rows in partition order, including
/// rows before the candidate match. Qualified `PREV(0)` selects the latest
/// accepted `S` anchor and retains the default when no such anchor exists.
/// Values proven infallible use one prepared window and one navigation state.
/// Other compound values evaluate only after selection: preparing the complete
/// expression would expose errors in unrelated input rows.
#[expect(
    clippy::too_many_arguments,
    reason = "navigation preparation keeps source bindings and rewrite policy explicit"
)]
pub(super) fn materialize_cross_symbol_navigation(
    input: LogicalPlan,
    definitions: &mut [NamedExpr],
    table_schema: &Arc<DFSchema>,
    partition_by: &[Expr],
    order_by: &[SortExpr],
    static_analysis: StaticAnalysis<'_>,
    rewrite_next: bool,
    options: &ConfigOptions,
) -> Result<(LogicalPlan, Vec<NamedExpr>)> {
    if partition_by.iter().any(Expr::is_volatile)
        || order_by.iter().any(|sort| sort.expr.is_volatile())
    {
        return Ok((input, Vec::new()));
    }

    let mut rewrites = Vec::new();
    for definition in definitions.iter() {
        definition.expr.apply(|node| {
            if let Some(rewrite) = eligible_cross_symbol_navigation(
                node,
                table_schema,
                partition_by,
                order_by,
                static_analysis,
                rewrite_next,
                options,
            ) && !rewrites.iter().any(|known: &CrossSymbolNavigationRewrite| {
                known.source == rewrite.source
            }) {
                rewrites.push(rewrite);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    if rewrites.is_empty() {
        return Ok((input, Vec::new()));
    }

    let static_windows =
        find_window_exprs(definitions.iter().map(|definition| &definition.expr));
    let window_exprs = rewrites
        .iter()
        .flat_map(|rewrite| rewrite.value.windows().cloned())
        .chain(
            static_windows
                .into_iter()
                .filter(|expr| crate::planning::define::is_static(expr, static_analysis)),
        )
        .collect::<Vec<_>>();
    let (input, bindings) = materialize_windows(input, &window_exprs, [])?;

    let mut replacements = Vec::with_capacity(rewrites.len());
    for rewrite in &rewrites {
        let select = |window: &Expr, default: Expr| -> Result<Expr> {
            let mut args = vec![
                Expr::Column(bindings.column(window)?),
                lit(0_u64),
                default,
                rewrite.is_matched.clone(),
                rewrite.classifier_mask.clone(),
            ];
            if let Some((is_first, lo)) = &rewrite.compound_anchor {
                args.push(is_first.clone());
                args.push(lo.clone());
            }
            Ok(Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(
                    crate::functions::udaf::mr_prev_udaf(),
                ),
                params:
                    crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                        partition_by,
                        args,
                    ),
            })))
        };
        let replacement = match &rewrite.value {
            NavigationValue::Prepared(window) => {
                select(window, lit(rewrite.default.clone()))?
            }
            NavigationValue::Candidate {
                expr,
                inputs,
                presence,
            } => {
                let selected = inputs
                    .iter()
                    .map(|(column, window)| {
                        Ok((column.clone(), select(window, lit(ScalarValue::Null))?))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()?;
                let value = expr
                    .clone()
                    .transform_up(|node| {
                        if let Expr::Column(column) = &node
                            && let Some(selected) = selected.get(column)
                        {
                            return Ok(Transformed::yes(selected.clone()));
                        }
                        Ok(Transformed::no(node))
                    })?
                    .data;
                // Match the navigation accumulator's result type rather than letting
                // CASE infer a common type from an independently typed default.
                let default = if rewrite.default.data_type().is_null() {
                    ScalarValue::try_from(&rewrite.value_type)?
                } else {
                    rewrite.default.clone()
                };
                Expr::Case(Case::new(
                    None,
                    vec![(
                        Box::new(select(presence, lit(ScalarValue::Null))?.is_not_null()),
                        Box::new(value),
                    )],
                    Some(Box::new(lit(default))),
                ))
            }
        };
        replacements.push((rewrite.source.clone(), replacement));
    }

    for definition in definitions {
        let rewritten = definition
            .expr
            .clone()
            .transform_up(|node| {
                if let Some((_, replacement)) =
                    replacements.iter().find(|(source, _)| source == &node)
                {
                    Ok(Transformed::yes(replacement.clone()))
                } else {
                    Ok(Transformed::no(node))
                }
            })?
            .data;
        definition.expr = bindings.rebase(&rewritten)?;
    }

    Ok((input, bindings.into_named_exprs()))
}

#[cfg(test)]
mod tests {
    use super::super::preparation::{
        CandidatePredicate, prepare_input_from_planned_symbols,
    };
    use super::*;
    use crate::core::{
        EmptyMatchesMode, MatchMetadataColumn, RowsPerMatch, classifier_bits_col_name,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::logical_expr::{EmptyRelation, col};

    use crate::planning::MatchRecognizePlanningContext;
    use crate::planning::logical::valid_match_row_expr;
    use crate::planning::phases::PreparedInput;

    struct NavigationContext {
        options: ConfigOptions,
        disable_managed: bool,
    }

    impl MatchRecognizePlanningContext for NavigationContext {
        fn options(&self) -> &ConfigOptions {
            &self.options
        }

        fn match_recognize_options(
            &self,
        ) -> crate::planning::MatchRecognizePlanningOptions {
            crate::planning::MatchRecognizePlanningOptions {
                disable_managed_aggregates: self.disable_managed,
                ..Default::default()
            }
        }
    }

    fn prepare_scoped_prev(
        depth: u64,
        value: Expr,
        partition_by: &[Expr],
        order_by: &[SortExpr],
        disable_managed: bool,
    ) -> PreparedInput {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![
                Field::new("v", DataType::Int64, true),
                Field::new("d", DataType::Decimal128(37, 0), true),
                Field::new("e", DataType::Decimal128(37, 0), true),
            ]))
            .expect("schema"),
        );
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema,
        });
        let prev = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(
                crate::functions::udaf::mr_prev_udaf(),
            ),
            params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                partition_by,
                vec![
                    value,
                    lit(depth),
                    lit(-1_i64),
                    valid_match_row_expr(),
                    col(classifier_bits_col_name("A")),
                ],
            ),
        }))
        .gt(lit(0_i64));
        let definitions = [("A", lit(true)), ("B", prev)]
            .into_iter()
            .map(|(name, expr)| NamedExpr {
                name: name.into(),
                expr,
            })
            .collect();
        let mut context = NavigationContext {
            options: Default::default(),
            disable_managed,
        };
        prepare_input_from_planned_symbols(
            &mut context,
            input,
            BTreeSet::from(["A".into(), "B".into()]),
            definitions,
            partition_by,
            order_by,
            &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            true,
            false,
        )
        .expect("navigation preparation")
    }

    #[test]
    fn unsafe_types_and_decorated_navigation_stay_deferred() -> Result<()> {
        use datafusion::logical_expr::expr::NullTreatment;

        let ree = DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int16, false)),
            Arc::new(Field::new("values", DataType::Int64, true)),
        );
        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("r", ree.clone(), true),
            Field::new("v", DataType::Int64, true),
        ]))?);
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();
        for function in [
            crate::functions::udaf::mr_prev_udaf(),
            crate::functions::udaf::mr_next_udaf(),
        ] {
            let navigation = |value, default| {
                let args = vec![
                    value,
                    lit(1_u64),
                    default,
                    valid_match_row_expr(),
                    col(classifier_bits_col_name("A")),
                ];
                WindowFunction {
                    fun: WindowFunctionDefinition::AggregateUDF(Arc::clone(&function)),
                    params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(&[], args),
                }
            };
            let plain = navigation(col("v"), lit(ScalarValue::Null));
            assert!(
                eligible_cross_symbol_navigation(
                    &Expr::WindowFunction(Box::new(plain.clone())),
                    &schema,
                    &[],
                    &[],
                    analysis,
                    true,
                    &options,
                )
                .is_some()
            );
            let mut filtered = plain.clone();
            filtered.params.filter = Some(Box::new(lit(false)));
            let mut distinct = plain.clone();
            distinct.params.distinct = true;
            let mut ignore_nulls = plain.clone();
            ignore_nulls.params.null_treatment = Some(NullTreatment::IgnoreNulls);
            let mut respect_nulls = plain;
            respect_nulls.params.null_treatment = Some(NullTreatment::RespectNulls);
            let fallible_value = |value: Expr| {
                Expr::Case(Case::new(
                    None,
                    vec![(
                        Box::new((lit(1_i64) / col("v")).gt(lit(0_i64))),
                        Box::new(value.clone()),
                    )],
                    Some(Box::new(value)),
                ))
            };
            // A safe Boolean expression can still be prepared without shifting
            // its REE input or synthesizing an REE literal.
            assert!(
                eligible_cross_symbol_navigation(
                    &Expr::WindowFunction(Box::new(navigation(
                        col("r").is_null(),
                        lit(false)
                    ))),
                    &schema,
                    &[],
                    &[],
                    analysis,
                    true,
                    &options,
                )
                .is_some()
            );
            for window in [
                navigation(col("r"), lit(ScalarValue::Null)),
                navigation(fallible_value(col("r")), lit(ScalarValue::Null)),
                // The result is Boolean, but shifting r still needs an unsafe NULL.
                navigation(fallible_value(col("r").is_null()), lit(false)),
                navigation(lit(ScalarValue::Null), lit(ScalarValue::try_from(&ree)?)),
                filtered,
                distinct,
                ignore_nulls,
                respect_nulls,
            ] {
                let expr = Expr::WindowFunction(Box::new(window));
                assert!(
                    eligible_cross_symbol_navigation(
                        &expr,
                        &schema,
                        &[],
                        &[],
                        analysis,
                        true,
                        &options,
                    )
                    .is_none(),
                    "{expr}"
                );
                let mut context = NavigationContext {
                    options: options.clone(),
                    disable_managed: false,
                };
                let prepared = prepare_input_from_planned_symbols(
                    &mut context,
                    LogicalPlan::EmptyRelation(EmptyRelation {
                        produce_one_row: false,
                        schema: Arc::clone(&schema),
                    }),
                    symbols.clone(),
                    vec![
                        NamedExpr {
                            name: "A".into(),
                            expr: lit(true),
                        },
                        NamedExpr {
                            name: "B".into(),
                            expr: expr.is_not_null(),
                        },
                    ],
                    &[],
                    &[],
                    &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                    true,
                    false,
                )?;
                assert!(prepared.prepared_exprs.is_empty());
                assert!(prepared.managed_aggregates.is_empty());
                assert!(matches!(
                    prepared.symbol_plans[1].predicate.match_aware(),
                    Some(CandidatePredicate::History { local: None, .. })
                ));
            }
            for (first, offset) in [
                (lit(ScalarValue::Boolean(None)), lit(1_u64)),
                (col("v").is_null(), lit(1_u64)),
                (lit(true), col("v")),
                (lit(false), lit(-1_i64)),
            ] {
                let mut window = navigation(col("v"), lit(ScalarValue::Null));
                window.params.args.extend([first, offset]);
                assert!(
                    eligible_cross_symbol_navigation(
                        &Expr::WindowFunction(Box::new(window)),
                        &schema,
                        &[],
                        &[],
                        analysis,
                        true,
                        &options,
                    )
                    .is_none()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn dictionary_navigation_declines_eager_windows_and_candidate_input_shifts()
    -> Result<()> {
        let dictionary =
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();
        for data_type in [
            dictionary.clone(),
            DataType::Struct(vec![Field::new("d", dictionary, true)].into()),
        ] {
            let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
                Field::new("v", data_type.clone(), true),
                Field::new("n", DataType::Int64, true),
            ]))?);
            // The Boolean result is safe, but candidate evaluation would shift
            // the dictionary-bearing input before selecting the target row.
            let candidate = Expr::Case(Case::new(
                None,
                vec![(
                    Box::new((lit(1_i64) / col("n")).gt(lit(0_i64))),
                    Box::new(col("v").is_null()),
                )],
                Some(Box::new(lit(false))),
            ));
            assert_eq!(candidate.get_type(schema.as_ref())?, DataType::Boolean);
            assert!(!crate::planning::expr_safety::can_precompute(
                &candidate, &schema
            ));
            for function in [
                crate::functions::udaf::mr_prev_udaf(),
                crate::functions::udaf::mr_next_udaf(),
            ] {
                // Five arguments represent qualified PREV/NEXT. Seven retain
                // the FIRST/LAST anchor and its logical offset.
                for anchor in [None, Some(true), Some(false)] {
                    for (value, default, eligible) in [
                        (col("v"), ScalarValue::Null, false),
                        (candidate.clone(), ScalarValue::Boolean(None), false),
                        (
                            lit(ScalarValue::Null),
                            ScalarValue::try_from(&data_type)?,
                            false,
                        ),
                        // Preparing IS NULL does not materialize the dictionary.
                        (col("v").is_null(), ScalarValue::Boolean(None), true),
                    ] {
                        let mut args = vec![
                            value,
                            lit(1_u64),
                            lit(default),
                            valid_match_row_expr(),
                            col(classifier_bits_col_name("A")),
                        ];
                        if let Some(is_first) = anchor {
                            args.extend([lit(is_first), lit(0_u64)]);
                        }
                        let nav = Expr::WindowFunction(Box::new(WindowFunction {
                            fun: WindowFunctionDefinition::AggregateUDF(Arc::clone(&function)),
                            params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(&[], args),
                        }));
                        assert_eq!(
                            eligible_cross_symbol_navigation(
                                &nav,
                                &schema,
                                &[],
                                &[],
                                analysis,
                                true,
                                &options,
                            )
                            .is_some(),
                            eligible,
                            "{data_type}: {nav}"
                        );
                        if eligible {
                            continue;
                        }
                        let mut definitions = vec![NamedExpr {
                            name: "B".into(),
                            expr: nav.clone(),
                        }];
                        let (input, bindings) = materialize_cross_symbol_navigation(
                            LogicalPlan::EmptyRelation(EmptyRelation {
                                produce_one_row: false,
                                schema: Arc::clone(&schema),
                            }),
                            &mut definitions,
                            &schema,
                            &[],
                            &[],
                            analysis,
                            true,
                            &options,
                        )?;
                        assert!(bindings.is_empty(), "{data_type}: {nav}");
                        assert!(matches!(input, LogicalPlan::EmptyRelation(_)));
                        assert_eq!(definitions[0].expr, nav);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_type_navigation_preserves_coerced_defaults_and_rejects_invalid_values()
    -> Result<()> {
        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("i", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
            Field::new("items", DataType::new_list(DataType::Int64, true), true),
        ]))?);
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();
        // Symbol qualification has been lowered to the classifier mask here.
        let navigation = |value: Expr, default: ScalarValue| {
            Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(
                    crate::functions::udaf::mr_prev_udaf(),
                ),
                params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                    &[],
                    vec![value, lit(1_u64), lit(default), valid_match_row_expr(),
                         col(classifier_bits_col_name("A"))],
                ),
            }))
        };
        let case = |condition: Expr, other: Expr| {
            Expr::Case(Case::new(
                None,
                vec![(Box::new(condition), Box::new(col("i")))],
                Some(Box::new(other)),
            ))
        };
        for (value, candidate) in [
            (
                datafusion::functions::core::coalesce().call(vec![col("i"), col("f")]),
                false,
            ),
            (case(col("i").gt(lit(0_i64)), col("f")), false),
            (case((lit(1_i64) / col("i")).gt(lit(0_i64)), col("f")), true),
        ] {
            for default in [ScalarValue::Float64(Some(1.5)), ScalarValue::Null] {
                let nav = navigation(value.clone(), default.clone());
                let rewrite = eligible_cross_symbol_navigation(
                    &nav,
                    &schema,
                    &[],
                    &[],
                    analysis,
                    false,
                    &options,
                )
                .expect("mixed numeric branches must be eligible");
                assert_eq!(rewrite.value_type, DataType::Float64);
                assert_eq!(rewrite.default, default);
                assert_eq!(
                    matches!(rewrite.value, NavigationValue::Candidate { .. }),
                    candidate
                );
                if !candidate {
                    let NavigationValue::Prepared(Expr::WindowFunction(window)) =
                        rewrite.value
                    else {
                        panic!("expected prepared navigation");
                    };
                    assert_eq!(window.params.args[2], lit(default));
                    continue;
                }
                let mut definitions = vec![NamedExpr {
                    name: "B".into(),
                    expr: nav,
                }];
                materialize_cross_symbol_navigation(
                    LogicalPlan::EmptyRelation(EmptyRelation {
                        produce_one_row: false,
                        schema: Arc::clone(&schema),
                    }),
                    &mut definitions,
                    &schema,
                    &[],
                    &[],
                    analysis,
                    false,
                    &options,
                )?;
                let Expr::Case(rewritten) = &definitions[0].expr else {
                    panic!("fallible value must retain candidate evaluation");
                };
                let expected = if default.is_null() {
                    ScalarValue::Float64(None)
                } else {
                    default
                };
                assert_eq!(rewritten.else_expr.as_deref(), Some(&lit(expected)));
            }
        }
        for value in [
            datafusion::functions::core::coalesce().call(vec![col("i"), col("items")]),
            case(col("i").gt(lit(0_i64)), col("items")),
        ] {
            assert!(
                eligible_cross_symbol_navigation(
                    &navigation(value, ScalarValue::Float64(Some(1.5))),
                    &schema,
                    &[],
                    &[],
                    analysis,
                    false,
                    &options,
                )
                .is_none(),
                "invalid branch coercion must decline the rewrite"
            );
        }
        Ok(())
    }

    #[test]
    fn cross_symbol_prev_uses_input_lag_in_all_modes() {
        for disable_managed in [false, true] {
            for depth in [0, 2] {
                let prepared = prepare_scoped_prev(
                    depth,
                    col("v"),
                    &[],
                    &[SortExpr::new(col("v"), true, false)],
                    disable_managed,
                );
                assert_eq!(
                    prepared.input.display_indent().to_string().contains("lag("),
                    depth > 0
                );
                if disable_managed {
                    let Some(CandidatePredicate::History { expr, local: None }) =
                        prepared.symbol_plans[1].predicate.match_aware()
                    else {
                        panic!(
                            "managed-disabled navigation must retain its rewritten residual"
                        )
                    };
                    assert!(expr.exists(|node| Ok(matches!(node, Expr::WindowFunction(window)
                        if matches!(&window.params.args[1], Expr::Literal(ScalarValue::UInt64(Some(0)), _))
                            && (depth == 0 || matches!(&window.params.args[0], Expr::Column(column)
                                if prepared.prepared_exprs.iter().any(|expr| expr.name == column.name)))))).unwrap());
                } else {
                    let aggregates = &prepared.managed_aggregates;
                    assert_eq!(aggregates.len(), 1);
                    assert_eq!(aggregates[0].func.params.args[1], lit(0_u64));
                }
            }
        }
    }

    #[test]
    fn compound_prev_prepares_only_safe_values_and_preserves_each_lag_input() {
        let cast = Expr::Cast(datafusion::logical_expr::expr::Cast::new(
            Box::new(col("v")),
            DataType::Float64,
        ));
        for (value, expected_inputs) in [
            (col("d") + col("e"), vec![col("d") + col("e")]),
            (col("d") - col("e"), vec![col("d") - col("e")]),
            (col("d") / col("e"), vec![col("d"), col("e"), lit(1_i64)]),
            (col("v") + col("v"), vec![col("v"), lit(1_i64)]),
            (cast.clone(), vec![cast]),
        ] {
            let prepared = prepare_scoped_prev(1, value.clone(), &[], &[], false);
            assert_eq!(
                prepared.managed_aggregates.len(),
                expected_inputs.len(),
                "{value}"
            );
            let inputs = prepared
                .prepared_exprs
                .iter()
                .map(|named| {
                    let Expr::WindowFunction(window) = &named.expr else {
                        panic!("prepared LAG window")
                    };
                    assert_eq!(
                        window.fun,
                        WindowFunctionDefinition::WindowUDF(
                            datafusion::functions_window::lead_lag::lag_udwf()
                        )
                    );
                    assert_eq!(window.params.args[1], lit(1_u64));
                    assert!(window.params.partition_by.is_empty());
                    assert!(window.params.order_by.is_empty());
                    window.params.args[0].clone()
                })
                .collect::<Vec<_>>();
            assert_eq!(inputs, expected_inputs, "{value}");
        }
    }

    #[test]
    fn compound_next_preserves_an_independently_typed_null_default() {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![Field::new(
                "v",
                DataType::Decimal128(15, 2),
                true,
            )]))
            .unwrap(),
        );
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let next = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(
                crate::functions::udaf::mr_next_udaf(),
            ),
            params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                &[],
                vec![
                    col("v") + col("v"),
                    lit(2_u64),
                    lit(ScalarValue::Boolean(None)),
                    valid_match_row_expr(),
                    col(classifier_bits_col_name("A")),
                ],
            ),
        }));
        let rewrite = eligible_cross_symbol_navigation(
            &next,
            &schema,
            &[],
            &[],
            StaticAnalysis::new(&symbols, &classifiers),
            true,
            &ConfigOptions::default(),
        )
        .unwrap();
        let NavigationValue::Prepared(Expr::WindowFunction(window)) = rewrite.value
        else {
            panic!("infallible NEXT must retain physical input navigation");
        };
        assert_eq!(window.params.args[2], lit(ScalarValue::Null));
        assert_eq!(
            Expr::WindowFunction(window)
                .get_type(schema.as_ref())
                .unwrap(),
            DataType::Decimal128(16, 2)
        );
    }

    #[test]
    fn compound_prev_null_value_preserves_typed_null_default() -> Result<()> {
        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![Field::new(
            "v",
            DataType::Int64,
            true,
        )]))?);
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        // Exercise both prepared values and values evaluated only at the candidate.
        for (value, candidate) in [
            (lit(ScalarValue::Null), false),
            (
                Expr::Case(Case::new(
                    None,
                    vec![(
                        Box::new((lit(1_i64) / col("v")).gt(lit(0_i64))),
                        Box::new(lit(ScalarValue::Null)),
                    )],
                    None,
                )),
                true,
            ),
        ] {
            // Lowered PREV(FIRST(value, 0), 1, CAST(NULL AS BOOLEAN)).
            let prev = Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(crate::functions::udaf::mr_prev_udaf()),
                params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                    &[],
                    vec![value, lit(1_u64), lit(ScalarValue::Boolean(None)),
                         valid_match_row_expr(), valid_match_row_expr(), lit(true), lit(0_u64)],
                ),
            }));
            let mut definitions = vec![NamedExpr {
                name: "B".into(),
                expr: prev,
            }];
            let (input, bindings) = materialize_cross_symbol_navigation(
                LogicalPlan::EmptyRelation(EmptyRelation {
                    produce_one_row: false,
                    schema: Arc::clone(&schema),
                }),
                &mut definitions,
                &schema,
                &[],
                &[],
                StaticAnalysis::new(&symbols, &classifiers),
                false,
                &ConfigOptions::default(),
            )?;
            assert!(!bindings.is_empty(), "navigation must be rewritten");
            assert_eq!(matches!(&definitions[0].expr, Expr::Case(_)), candidate);
            let expression_schema =
                crate::planning::logical::utils::build_match_aware_schema(
                    input.schema(),
                    &symbols,
                )?;
            assert_eq!(
                definitions[0].expr.get_type(&expression_schema)?,
                DataType::Boolean
            );
        }
        Ok(())
    }

    #[test]
    fn declined_cross_symbol_prev_remains_deferred() {
        let random = datafusion::functions::math::random().call(vec![]);
        for (value, partition_by, order_by) in [
            (
                col("v") + random.clone(),
                vec![],
                vec![SortExpr::new(col("v"), true, false)],
            ),
            (
                col("v"),
                vec![random.clone()],
                vec![SortExpr::new(col("v"), true, false)],
            ),
            (col("v"), vec![], vec![SortExpr::new(random, true, false)]),
        ] {
            let prepared = prepare_scoped_prev(2, value, &partition_by, &order_by, false);
            assert!(prepared.managed_aggregates.is_empty());
            assert!(matches!(
                prepared.symbol_plans[1].predicate.match_aware(),
                Some(CandidatePredicate::History { local: None, .. })
            ));
        }
    }

    #[test]
    fn metadata_and_unqualified_navigation_values_remain_deferred() {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![Field::new("v", DataType::Int64, true)]))
                .expect("schema"),
        );
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let static_analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();

        let make_nav = |is_next: bool, value: Expr, default: Expr, mask: Expr| {
            let mut params =
                crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                    &[],
                    vec![value, lit(1_u64), default, valid_match_row_expr(), mask],
                );
            let udaf = if is_next {
                params.window_frame = WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::CurrentRow,
                    WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
                );
                crate::functions::udaf::mr_next_udaf()
            } else {
                crate::functions::udaf::mr_prev_udaf()
            };
            Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(udaf),
                params,
            }))
        };

        let classifier_is_not_null =
            col(MatchMetadataColumn::Classifier.as_ref()).is_not_null();
        let cast_match_number = Expr::Cast(datafusion::logical_expr::expr::Cast::new(
            Box::new(col(MatchMetadataColumn::MatchNumber.as_ref())),
            DataType::Int64,
        ));
        let cast_v_plus_match_number =
            Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                Box::new(col("v") + col(MatchMetadataColumn::MatchNumber.as_ref())),
                DataType::Int64,
            ));
        let cast_missing_column = Expr::Cast(datafusion::logical_expr::expr::Cast::new(
            Box::new(col("missing")),
            DataType::Int64,
        ));
        let mask_a = col(classifier_bits_col_name("A"));

        for (label, nav) in [
            (
                "unqualified NEXT(CLASSIFIER() IS NOT NULL)",
                make_nav(
                    true,
                    classifier_is_not_null.clone(),
                    lit(false),
                    valid_match_row_expr(),
                ),
            ),
            (
                "scoped NEXT(CLASSIFIER() IS NOT NULL)",
                make_nav(true, classifier_is_not_null, lit(false), mask_a.clone()),
            ),
            (
                "unqualified NEXT(CAST(MATCH_NUMBER() AS BIGINT))",
                make_nav(
                    true,
                    cast_match_number.clone(),
                    lit(0_i64),
                    valid_match_row_expr(),
                ),
            ),
            (
                "scoped NEXT(CAST(MATCH_NUMBER() AS BIGINT))",
                make_nav(true, cast_match_number, lit(0_i64), mask_a.clone()),
            ),
            (
                "scoped PREV(CAST(v + MATCH_NUMBER() AS BIGINT))",
                make_nav(false, cast_v_plus_match_number, lit(0_i64), mask_a.clone()),
            ),
            (
                "unqualified NEXT(v) with validity mask",
                make_nav(true, col("v"), lit(0_i64), valid_match_row_expr()),
            ),
            (
                "NEXT(v) with unknown classifier mask",
                make_nav(true, col("v"), lit(0_i64), col("__mr_classifier_unknown")),
            ),
            (
                "scoped PREV(CAST(missing AS BIGINT))",
                make_nav(false, cast_missing_column, lit(0_i64), mask_a.clone()),
            ),
        ] {
            assert!(
                eligible_cross_symbol_navigation(
                    &nav,
                    &schema,
                    &[],
                    &[],
                    static_analysis,
                    true,
                    &options,
                )
                .is_none(),
                "{label} must remain Deferred"
            );
        }

        // Positive control: a static scoped NEXT over a table column is eligible.
        let eligible_next = make_nav(true, col("v"), lit(0_i64), mask_a.clone());
        assert!(
            eligible_cross_symbol_navigation(
                &eligible_next,
                &schema,
                &[],
                &[],
                static_analysis,
                true,
                &options,
            )
            .is_some()
        );

        // End-to-end input preparation keeps metadata navigation Deferred without FieldNotFound.
        for (label, predicate) in [
            (
                "NEXT(CLASSIFIER() IS NOT NULL, 1, false)",
                make_nav(
                    true,
                    col(MatchMetadataColumn::Classifier.as_ref()).is_not_null(),
                    lit(false),
                    valid_match_row_expr(),
                ),
            ),
            (
                "NEXT(CAST(MATCH_NUMBER() AS BIGINT), 1, 0) > 0",
                make_nav(
                    true,
                    Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                        Box::new(col(MatchMetadataColumn::MatchNumber.as_ref())),
                        DataType::Int64,
                    )),
                    lit(0_i64),
                    valid_match_row_expr(),
                )
                .gt(lit(0_i64)),
            ),
            (
                "PREV(CAST(A.v + MATCH_NUMBER() AS BIGINT), 1, 0) > 0",
                make_nav(
                    false,
                    Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                        Box::new(
                            col("v") + col(MatchMetadataColumn::MatchNumber.as_ref()),
                        ),
                        DataType::Int64,
                    )),
                    lit(0_i64),
                    mask_a,
                )
                .gt(lit(0_i64)),
            ),
        ] {
            let input = LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: false,
                schema: Arc::clone(&schema),
            });
            let definitions = [("A", lit(true)), ("B", predicate)]
                .into_iter()
                .map(|(name, expr)| NamedExpr {
                    name: name.into(),
                    expr,
                })
                .collect();
            let mut context = NavigationContext {
                options: ConfigOptions::default(),
                disable_managed: false,
            };
            let prepared = prepare_input_from_planned_symbols(
                &mut context,
                input,
                symbols.clone(),
                definitions,
                &[],
                &[],
                &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                true,
                false,
            )
            .unwrap_or_else(|err| panic!("{label}: unexpected planning error: {err}"));
            let plan_text = prepared.input.display_indent().to_string();
            assert!(
                !plan_text.contains("lag(") && !plan_text.contains("lead("),
                "{label}: {plan_text}"
            );
            assert!(prepared.managed_aggregates.is_empty(), "{label}");
            assert!(
                matches!(
                    prepared.symbol_plans[1].predicate.match_aware(),
                    Some(CandidatePredicate::History { local: None, .. })
                ),
                "{label}"
            );
        }
    }

    #[test]
    fn bare_column_next_normalizes_typed_null_default_to_untyped_null() {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![
                Field::new("d", DataType::Date32, true),
                Field::new("dec", DataType::Decimal128(15, 2), true),
                Field::new("v", DataType::Int64, true),
            ]))
            .unwrap(),
        );
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let static_analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();

        for column in ["d", "dec"] {
            let next = Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(
                    crate::functions::udaf::mr_next_udaf(),
                ),
                params:
                    crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                        &[],
                        vec![
                            col(column),
                            lit(1_u64),
                            lit(ScalarValue::Boolean(None)),
                            valid_match_row_expr(),
                            col(classifier_bits_col_name("A")),
                        ],
                    ),
            }));
            let rewrite = eligible_cross_symbol_navigation(
                &next,
                &schema,
                &[],
                &[],
                static_analysis,
                true,
                &options,
            )
            .unwrap_or_else(|| panic!("bare-column NEXT({column}) must be eligible"));
            let NavigationValue::Prepared(Expr::WindowFunction(window)) = rewrite.value
            else {
                panic!("bare-column NEXT({column}) must prepare a LEAD window");
            };
            assert_eq!(
                window.fun,
                WindowFunctionDefinition::WindowUDF(
                    datafusion::functions_window::lead_lag::lead_udwf()
                )
            );
            assert_eq!(
                window.params.args[2],
                lit(ScalarValue::Null),
                "bare-column NEXT({column}) must normalize typed NULL default to untyped Null"
            );
        }

        // Positive control: a non-null default on bare-column NEXT is preserved.
        let next_with_default = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(
                crate::functions::udaf::mr_next_udaf(),
            ),
            params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                &[],
                vec![
                    col("v"),
                    lit(1_u64),
                    lit(-1_i64),
                    valid_match_row_expr(),
                    col(classifier_bits_col_name("A")),
                ],
            ),
        }));
        let rewrite = eligible_cross_symbol_navigation(
            &next_with_default,
            &schema,
            &[],
            &[],
            static_analysis,
            true,
            &options,
        )
        .unwrap();
        let NavigationValue::Prepared(Expr::WindowFunction(window)) = rewrite.value
        else {
            panic!("bare-column NEXT(v) must prepare a LEAD window");
        };
        assert_eq!(window.params.args[2], lit(-1_i64));
    }

    #[test]
    fn navigation_coerces_non_null_defaults_to_value_type_and_defers_uncastable() {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![
                Field::new("v", DataType::Int32, true),
                Field::new("s", DataType::Int16, true),
            ]))
            .expect("schema"),
        );
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let static_analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();
        let make_nav = |is_next: bool, value: Expr, default: Expr| {
            let mut params =
                crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                    &[],
                    vec![
                        value,
                        lit(1_u64),
                        default,
                        valid_match_row_expr(),
                        col(classifier_bits_col_name("A")),
                    ],
                );
            let udaf = if is_next {
                params.window_frame = WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::CurrentRow,
                    WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
                );
                crate::functions::udaf::mr_next_udaf()
            } else {
                crate::functions::udaf::mr_prev_udaf()
            };
            Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(udaf),
                params,
            }))
        };
        let cast_s_i32 = Expr::Cast(datafusion::logical_expr::expr::Cast::new(
            Box::new(col("s")),
            DataType::Int32,
        ));

        for (label, is_next, value, default, expected_default) in [
            (
                "PREV(A.v, 1, 0.5)",
                false,
                col("v"),
                lit(0.5_f64),
                lit(0_i32),
            ),
            (
                "NEXT(A.v, 1, 0.5)",
                true,
                col("v"),
                lit(0.5_f64),
                lit(0_i32),
            ),
            ("PREV(A.v, 1, 1)", false, col("v"), lit(1_i64), lit(1_i32)),
            ("NEXT(A.v, 1, 1)", true, col("v"), lit(1_i64), lit(1_i32)),
            (
                "PREV(A.v, 1, '42')",
                false,
                col("v"),
                lit("42"),
                lit(42_i32),
            ),
            (
                "compound PREV(CAST(A.s AS INT), 1, 0.5)",
                false,
                cast_s_i32.clone(),
                lit(0.5_f64),
                lit(0_i32),
            ),
            (
                "compound NEXT(CAST(A.s AS INT), 1, 0.5)",
                true,
                cast_s_i32.clone(),
                lit(0.5_f64),
                lit(0_i32),
            ),
        ] {
            let nav = make_nav(is_next, value, default);
            let rewrite = eligible_cross_symbol_navigation(
                &nav,
                &schema,
                &[],
                &[],
                static_analysis,
                true,
                &options,
            )
            .unwrap_or_else(|| panic!("{label} must be eligible"));
            assert_eq!(lit(rewrite.default), expected_default, "{label}");
            let NavigationValue::Prepared(Expr::WindowFunction(window)) = rewrite.value
            else {
                panic!("{label} must prepare a physical window");
            };
            assert_eq!(window.params.args[2], expected_default, "{label}");
            assert_eq!(
                Expr::WindowFunction(window)
                    .get_type(schema.as_ref())
                    .unwrap(),
                DataType::Int32,
                "{label} must preserve value type Int32"
            );
        }

        for (label, is_next, value, default) in [
            (
                "bare PREV uncastable string",
                false,
                col("v"),
                lit("not_an_int"),
            ),
            (
                "bare NEXT uncastable string",
                true,
                col("v"),
                lit("not_an_int"),
            ),
            ("bare PREV overflow", false, col("v"), lit(i64::MAX)),
            (
                "compound PREV uncastable string",
                false,
                cast_s_i32,
                lit("not_an_int"),
            ),
            (
                "candidate PREV uncastable string",
                false,
                col("v") + col("v"),
                lit("not_an_int"),
            ),
        ] {
            let nav = make_nav(is_next, value, default);
            assert!(
                eligible_cross_symbol_navigation(
                    &nav,
                    &schema,
                    &[],
                    &[],
                    static_analysis,
                    true,
                    &options,
                )
                .is_none(),
                "{label} must fall back to Deferred"
            );
        }
    }

    #[test]
    fn compound_seven_arg_navigation_rewrites_qualified_and_unqualified_and_declines_zero_offset()
     {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![Field::new("v", DataType::Int64, true)]))
                .expect("schema"),
        );
        let symbols = BTreeSet::from(["A".into(), "B".into()]);
        let classifiers = BTreeSet::from([classifier_bits_col_name("A")]);
        let static_analysis = StaticAnalysis::new(&symbols, &classifiers);
        let options = ConfigOptions::default();

        fn make_compound(
            is_next: bool,
            po: u64,
            mask: Expr,
            is_first: bool,
            lo: u64,
        ) -> Expr {
            let udaf = if is_next {
                crate::functions::udaf::mr_next_udaf()
            } else {
                crate::functions::udaf::mr_prev_udaf()
            };
            let params =
                crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                    &[],
                    vec![
                        col("v"),
                        lit(po),
                        lit(-1_i64),
                        valid_match_row_expr(),
                        mask,
                        lit(is_first),
                        lit(lo),
                    ],
                );
            Expr::WindowFunction(Box::new(WindowFunction {
                fun: WindowFunctionDefinition::AggregateUDF(udaf),
                params,
            }))
        }

        for (label, is_next, mask, is_first, lo) in [
            (
                "qualified PREV(FIRST(A.v, 1), 2)",
                false,
                col(classifier_bits_col_name("A")),
                true,
                1,
            ),
            (
                "qualified NEXT(LAST(A.v, 2), 2)",
                true,
                col(classifier_bits_col_name("A")),
                false,
                2,
            ),
            (
                "unqualified PREV(FIRST(v, 1), 2)",
                false,
                valid_match_row_expr(),
                true,
                1,
            ),
            (
                "unqualified NEXT(FIRST(v, 0), 2)",
                true,
                valid_match_row_expr(),
                true,
                0,
            ),
        ] {
            let nav = make_compound(is_next, 2, mask.clone(), is_first, lo);
            let rewrite = eligible_cross_symbol_navigation(
                &nav,
                &schema,
                &[],
                &[],
                static_analysis,
                true,
                &options,
            )
            .unwrap_or_else(|| panic!("{label} must be eligible"));
            assert_eq!(
                rewrite.compound_anchor,
                Some((lit(is_first), lit(lo))),
                "{label}"
            );
            assert_eq!(rewrite.classifier_mask, mask, "{label}");
        }

        // Physical offset 0 on compound 7-arg navigation is declined so Deferred reads directly.
        for is_next in [false, true] {
            let nav = make_compound(is_next, 0, valid_match_row_expr(), true, 1);
            assert!(
                eligible_cross_symbol_navigation(
                    &nav,
                    &schema,
                    &[],
                    &[],
                    static_analysis,
                    true,
                    &options,
                )
                .is_none()
            );
        }
    }
}
