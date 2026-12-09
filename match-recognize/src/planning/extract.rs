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

//! Managed-aggregate extraction for DEFINE planning.
//!
//! This pass rewrites eligible aggregate expressions into
//! `__mr_managed_agg_*` placeholder columns while preserving partial
//! extraction. Shared helpers recognize navigation calls, check for
//! scalar-only expressions, and remove internal ordering and symbol filters
//! when the rewrite requires it.

use crate::core::{MatchMetadataColumn, managed_aggregate_col_name};
use crate::planning::define::StaticAnalysis;
use crate::planning::logical::valid_match_row_expr;
use crate::planning::navigation_names::NavigationFunctionFamily;
use crate::planning::semantic_metadata::{
    is_managed_classifier_navigation_window, is_sole_internal_sequence_ordering,
    is_structural_match_partition_column, window_references_semantic_metadata,
};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::expr::AggregateFunction;
use datafusion::logical_expr::utils::expr_to_columns;
use datafusion::logical_expr::{
    Expr, SortExpr, Volatility, WindowFunctionDefinition, expr,
};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

/// Result of managed aggregate extraction from a DEFINE predicate.
#[derive(Debug, Clone)]
pub(super) struct ManagedAggregateExtraction {
    /// Rewritten expression where extracted aggregates are replaced with
    /// `__mr_managed_agg_*` placeholder columns.
    pub(super) rewritten_expr: Expr,
    /// Managed aggregates extracted from the expression.
    pub(super) managed_aggregates: Vec<ManagedAggregate>,
    /// True when expression parts remain that require Deferred evaluation.
    pub(super) has_deferred_dependent_subexpr: bool,
}

fn managed_window_target(
    fun: &WindowFunctionDefinition,
    args: &[Expr],
    symbol: Option<&str>,
) -> Option<(Arc<datafusion::logical_expr::AggregateUDF>, Vec<Expr>)> {
    use crate::functions::{udaf, udwf};
    use datafusion::logical_expr::lit;

    let expected_mask = || {
        symbol
            .map(crate::planning::bound_expr_lowering::classifier_mask_expr)
            .unwrap_or_else(valid_match_row_expr)
    };
    let matches_mask = |expr: &Expr| {
        expr == &expected_mask()
            || (symbol.is_none()
                && (expr == &crate::planning::logical::is_matched_expr()
                    || matches!(
                        expr,
                        Expr::Literal(ScalarValue::Boolean(Some(true)), _,)
                    )))
    };

    match fun {
        WindowFunctionDefinition::WindowUDF(udf)
            if udf.as_ref() == udwf::mr_first_udwf().as_ref()
                || udf.as_ref() == udwf::mr_last_udwf().as_ref() =>
        {
            let family = NavigationFunctionFamily::from_window_udf(udf.as_ref())?;
            match args {
                [value] => Some((family.internal_udaf(), vec![value.clone()])),
                [value, mask] if mask == &expected_mask() => {
                    Some((family.internal_udaf(), vec![value.clone()]))
                }
                [value, Expr::Literal(offset, _), mask] if mask == &expected_mask() => {
                    let offset =
                        crate::planning::bound_expr_lowering::literal_nonnegative_u64(
                            offset,
                        )?;
                    if offset == 0 {
                        Some((family.internal_udaf(), vec![value.clone()]))
                    } else {
                        Some((family.offset_udaf(), vec![value.clone(), lit(offset)]))
                    }
                }
                _ => None,
            }
        }
        WindowFunctionDefinition::WindowUDF(_) => None,
        WindowFunctionDefinition::AggregateUDF(udf)
            if udf.as_ref() == udaf::mr_first_offset_udaf().as_ref()
                || udf.as_ref() == udaf::mr_last_offset_udaf().as_ref() =>
        {
            let family = NavigationFunctionFamily::from_aggregate_udf(udf.as_ref())?;
            let [value, Expr::Literal(offset, _)] = args else {
                return None;
            };
            let offset =
                crate::planning::bound_expr_lowering::literal_nonnegative_u64(offset)?;
            if offset == 0 {
                Some((family.internal_udaf(), vec![value.clone()]))
            } else {
                Some((udf.clone(), vec![value.clone(), lit(offset)]))
            }
        }
        // NEXT remains non-causal until source planning rewrites it to LEAD + PREV(0).
        WindowFunctionDefinition::AggregateUDF(udf)
            if udf.as_ref() == udaf::mr_next_udaf().as_ref() =>
        {
            None
        }
        WindowFunctionDefinition::AggregateUDF(udf)
            if udf.as_ref() == udaf::mr_prev_udaf().as_ref() =>
        {
            let [
                _,
                Expr::Literal(offset, _),
                _,
                is_matched,
                mask,
                logical_offset @ ..,
            ] = args
            else {
                return None;
            };
            let offset =
                crate::planning::bound_expr_lowering::literal_nonnegative_u64(offset)?;
            let is_matched_ok = *is_matched
                == crate::planning::logical::is_matched_expr()
                || *is_matched == valid_match_row_expr()
                || matches!(
                    is_matched,
                    Expr::Literal(ScalarValue::Boolean(Some(true)), _)
                );
            if !is_matched_ok || !matches_mask(mask) {
                return None;
            }
            match logical_offset {
                // Scoped physical offsets must see every candidate row on Deferred
                // until source planning materializes the shift as LAG + PREV(0).
                [] if symbol.is_none() || offset == 0 => {}
                [
                    Expr::Literal(ScalarValue::Boolean(Some(_)), _),
                    Expr::Literal(logical_offset, _),
                ] if offset == 0
                    && crate::planning::bound_expr_lowering::literal_nonnegative_u64(
                        logical_offset,
                    )
                    .is_some() => {}
                _ => return None,
            }
            Some((udf.clone(), args.to_vec()))
        }
        WindowFunctionDefinition::AggregateUDF(udf) => Some((udf.clone(), args.to_vec())),
    }
}

/// The runtime already restricts updates to accepted rows and the optional
/// symbol. Other FILTER conditions must remain on the Deferred operation.
fn is_runtime_membership_filter(
    filter: Option<&Expr>,
    classifier_symbols: &BTreeMap<String, String>,
) -> bool {
    match filter {
        None | Some(Expr::Literal(ScalarValue::Boolean(Some(true)), _)) => true,
        Some(Expr::Column(column)) => {
            column.relation.is_none() && classifier_symbols.contains_key(&column.name)
        }
        _ => false,
    }
}

pub(super) fn matching_managed_aggregate_id(
    aggregates: &[ManagedAggregate],
    candidate: &ManagedAggregate,
) -> Option<usize> {
    // Each volatile call owns its state, including calls with volatile arguments.
    if candidate.func.func.signature().volatility == Volatility::Volatile
        || Expr::AggregateFunction(candidate.func.clone()).is_volatile()
    {
        return None;
    }
    aggregates
        .iter()
        .find(|existing| {
            Arc::ptr_eq(&existing.func.func, &candidate.func.func)
                && existing.func.params == candidate.func.params
                && existing.symbol == candidate.symbol
        })
        .map(|existing| existing.id)
}

pub(super) fn contains_match_scoped_call(
    expr: &Expr,
    analysis: StaticAnalysis<'_>,
) -> Result<bool> {
    expr.exists(|node| {
        Ok(match node {
            Expr::AggregateFunction(_) => true,
            Expr::WindowFunction(window) => {
                crate::planning::define::is_match_scoped_window(window, analysis)
            }
            _ => false,
        })
    })
}

/// Extract managed aggregates from an expression, preserving partial extraction.
pub(super) fn extract_managed_aggregates(
    expr: Expr,
    start_id: &mut usize,
    classifier_symbols: &BTreeMap<String, String>,
    analysis: StaticAnalysis<'_>,
    match_partition_by: &[Expr],
) -> Result<ManagedAggregateExtraction> {
    log::debug!("extract_managed_aggregates: checking expr: {expr:?}");
    let mut aggregates = Vec::new();

    let rewritten = expr.transform_up(|e| match e {
        Expr::WindowFunction(wf) => {
            let func_name = wf.fun.name();

            let supported_name = is_ordinary_aggregate_name(func_name)
                || match &wf.fun {
                    WindowFunctionDefinition::AggregateUDF(udaf) => {
                        NavigationFunctionFamily::from_aggregate_udf(udaf).is_some()
                    }
                    WindowFunctionDefinition::WindowUDF(udwf) => {
                        NavigationFunctionFamily::from_window_udf(udwf).is_some()
                    }
                };
            let scalar_inputs = wf
                .params
                .args
                .iter()
                .all(|arg| is_expr_scalar(arg, &aggregates))
                && wf
                    .params
                    .order_by
                    .iter()
                    .all(|sort| is_expr_scalar(&sort.expr, &aggregates))
                && wf
                    .params
                    .filter
                    .as_deref()
                    .is_none_or(|filter| is_expr_scalar(filter, &aggregates));
            let semantic_metadata = window_references_semantic_metadata(&wf);

            if supported_name
                && scalar_inputs
                && is_runtime_membership_filter(
                    wf.params.filter.as_deref(),
                    classifier_symbols,
                )
                && (!semantic_metadata || is_managed_classifier_navigation_window(&wf))
                && is_causal_frame(&wf.params.window_frame)
            {
                let symbol = find_symbol_in_filter_or_args(
                    wf.params.filter.as_deref(),
                    &wf.params.args,
                    classifier_symbols,
                );

                if is_match_scoped_partition_by(
                    &wf.params.partition_by,
                    match_partition_by,
                ) && let Some((udaf, args)) =
                    managed_window_target(&wf.fun, &wf.params.args, symbol.as_deref())
                {
                    let managed = ManagedAggregate {
                        id: *start_id,
                        func: AggregateFunction {
                            func: udaf,
                            params: expr::AggregateFunctionParams {
                                args,
                                distinct: wf.params.distinct,
                                filter: None,
                                // Preserve user aggregate decorators, but drop the
                                // MATCH_RECOGNIZE-internal runtime sequence columns.
                                order_by: strip_internal_match_ordering(
                                    &wf.params.order_by,
                                ),
                                null_treatment: wf.params.null_treatment,
                            },
                        },
                        symbol,
                    };
                    let column_name = if let Some(id) =
                        matching_managed_aggregate_id(&aggregates, &managed)
                    {
                        managed_aggregate_col_name(id)
                    } else {
                        *start_id += 1;
                        let column_name = managed.column_name();
                        aggregates.push(managed);
                        column_name
                    };
                    return Ok(Transformed::yes(Expr::Column(
                        datafusion::common::Column::from_name(column_name),
                    )));
                }
            }
            Ok(Transformed::no(Expr::WindowFunction(wf)))
        }
        _ => Ok(Transformed::no(e)),
    })?;

    let has_match_aware_remaining =
        contains_match_scoped_call(&rewritten.data, analysis)?;

    Ok(ManagedAggregateExtraction {
        rewritten_expr: rewritten.data,
        managed_aggregates: aggregates,
        has_deferred_dependent_subexpr: has_match_aware_remaining,
    })
}

/// Shared family names; callers retain their own identity and NULL policies.
pub(crate) fn is_ordinary_aggregate_name(func_name: &str) -> bool {
    matches!(
        func_name.to_ascii_lowercase().as_str(),
        "count"
            | "sum"
            | "avg"
            | "mean"
            | "min"
            | "max"
            | "bit_and"
            | "bit_or"
            | "bit_xor"
            | "bool_and"
            | "bool_or"
            | "stddev"
            | "stddev_samp"
            | "stddev_pop"
            | "var"
            | "var_samp"
            | "var_pop"
            | "covar"
            | "covar_samp"
            | "covar_pop"
            | "covariance"
            | "covariance_samp"
            | "covariance_pop"
            | "corr"
            | "correlation"
            | "regr_slope"
            | "regr_intercept"
            | "regr_r2"
            | "regr_avgx"
            | "regr_avgy"
            | "regr_count"
            | "regr_sxx"
            | "regr_syy"
            | "regr_sxy"
    )
}

fn is_expr_scalar(expr: &Expr, managed: &[ManagedAggregate]) -> bool {
    !expr
        .exists(|node| {
            if matches!(
                node,
                Expr::AggregateFunction(_)
                    | Expr::WindowFunction(_)
                    | Expr::ScalarSubquery(_)
                    | Expr::Exists(_)
                    | Expr::InSubquery(_)
                    | Expr::SetComparison(_)
            ) {
                return Ok(true);
            }
            if let Expr::Column(c) = node
                && managed
                    .iter()
                    .any(|aggregate| c.name == aggregate.column_name())
            {
                return Ok(true);
            }
            Ok(false)
        })
        .unwrap_or(true)
}

/// Return whether a window partitions strictly by match scope (optionally
/// prefixed by the `MATCH_RECOGNIZE` partition keys, which are constant within
/// a match).
fn is_match_scoped_partition_by(
    partition_by: &[Expr],
    match_partition_by: &[Expr],
) -> bool {
    let Some((last, prefix)) = partition_by.split_last() else {
        return false;
    };
    is_structural_match_partition_column(last)
        && (prefix.is_empty() || prefix == match_partition_by)
}

fn is_causal_frame(frame: &datafusion::logical_expr::WindowFrame) -> bool {
    use datafusion::logical_expr::{WindowFrameBound, WindowFrameUnits};
    matches!(
        frame.units,
        WindowFrameUnits::Rows | WindowFrameUnits::Range
    ) && matches!(
        frame.start_bound,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None))
    ) && matches!(frame.end_bound, WindowFrameBound::CurrentRow)
}

/// Remove MATCH_RECOGNIZE-internal ordering columns from an aggregate ORDER BY list.
///
/// Rewritten DEFINE window expressions without a user-authored `ORDER BY` carry
/// the sole synthetic sequence ordering
/// `ORDER BY __mr_match_sequence_number ASC NULLS LAST`. Strip that sole
/// synthetic ordering (and any matcher-internal `__mr_path_id` keys), while
/// preserving user/data-column ordering decorators and never deleting
/// `__mr_match_sequence_number` from a multi-key or non-canonical ordering.
fn strip_internal_match_ordering(order_by: &[SortExpr]) -> Vec<SortExpr> {
    if is_sole_internal_sequence_ordering(order_by) {
        return Vec::new();
    }
    order_by
        .iter()
        .filter(|sort_expr| !references_path_id_column(&sort_expr.expr))
        .cloned()
        .collect()
}

fn references_path_id_column(expr: &Expr) -> bool {
    let mut columns = HashSet::new();
    let _ = expr_to_columns(expr, &mut columns);
    columns
        .iter()
        .any(|c| c.name == MatchMetadataColumn::PathId.as_ref())
}

fn find_symbol_in_expr(
    expr: &Expr,
    classifier_symbols: &BTreeMap<String, String>,
) -> Option<String> {
    let mut columns = HashSet::new();
    let _ = expr_to_columns(expr, &mut columns);
    let mut symbol = None;
    for column in columns {
        let Some(candidate) = classifier_symbols.get(&column.name) else {
            continue;
        };
        if symbol.is_some_and(|current| current != candidate) {
            return None;
        }
        symbol = Some(candidate);
    }
    symbol.cloned()
}

fn find_symbol_in_filter_or_args(
    filter: Option<&Expr>,
    args: &[Expr],
    classifier_symbols: &BTreeMap<String, String>,
) -> Option<String> {
    filter
        .and_then(|expr| find_symbol_in_expr(expr, classifier_symbols))
        .or_else(|| {
            args.iter()
                .find_map(|expr| find_symbol_in_expr(expr, classifier_symbols))
        })
}

/// Runtime backend selected for a managed aggregate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Copy)]
#[cfg_attr(feature = "proto", derive(serde::Serialize, serde::Deserialize))]
pub enum ManagedAggregateBackend {
    /// Local managed-accumulator execution using `Box<dyn Accumulator>`.
    /// This is separate from Deferred predicate evaluation; the accumulator is
    /// still updated in the local row loop.
    Accumulator,
    /// VM-owned state or a proved candidate-input projection, without an accumulator.
    Registers,
}

/// Aggregate backends present in one executable match program.
///
/// The empty case is explicit so callers do not have to choose between
/// conflicting interpretations of `Iterator::all` on an empty aggregate set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedAggregateBackendSet {
    /// The program contains no managed aggregates.
    Empty,
    /// Every managed aggregate stores its state in registers.
    RegistersOnly,
    /// At least one managed aggregate uses a local DataFusion accumulator.
    HasAccumulator,
}

impl ManagedAggregateBackendSet {
    /// Derive the aggregate backend set once from planned backends.
    pub fn from_backends(
        backends: impl IntoIterator<Item = ManagedAggregateBackend>,
    ) -> Self {
        let mut saw_aggregate = false;
        for backend in backends {
            saw_aggregate = true;
            if backend == ManagedAggregateBackend::Accumulator {
                return Self::HasAccumulator;
            }
        }
        if saw_aggregate {
            Self::RegistersOnly
        } else {
            Self::Empty
        }
    }

    /// Whether aggregate state is entirely register-backed and non-empty.
    pub const fn is_registers_only(self) -> bool {
        matches!(self, Self::RegistersOnly)
    }

    /// Whether the row loop must allocate and update local accumulators.
    pub const fn requires_accumulator_state(self) -> bool {
        matches!(self, Self::HasAccumulator)
    }

    /// Whether active matches can use the fixed-size state layout that stores
    /// aggregate state entirely in VM registers.
    pub const fn supports_lifted_state(self) -> bool {
        !matches!(self, Self::HasAccumulator)
    }
}

/// The function and pattern variable for an incrementally updated aggregate.
/// Physical planning selects its runtime backend later.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ManagedAggregate {
    /// Unique identifier for this aggregate within the MATCH_RECOGNIZE node.
    pub(crate) id: usize,
    /// The aggregate function.
    pub(crate) func: AggregateFunction,
    /// Pattern symbol controlling updates.
    ///
    /// When present, the aggregate updates only when this symbol is matched.
    /// Without a symbol, it updates on every matched row.
    pub(crate) symbol: Option<String>,
}

/// Whether a call has no DISTINCT, FILTER, ORDER BY, or null-treatment options.
/// Argument count and aggregate identity are checked separately by each caller.
pub(crate) fn is_plain_aggregate(func: &AggregateFunction) -> bool {
    !func.params.distinct
        && func.params.filter.is_none()
        && func.params.order_by.is_empty()
        && func.params.null_treatment.is_none()
}

impl ManagedAggregate {
    pub(crate) fn column_name(&self) -> String {
        managed_aggregate_col_name(self.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functions::{udaf, udwf};
    use crate::planning::expressions::test_support::with_same_name_custom_aggregate;
    use MatchMetadataColumn as Meta;
    use WindowFunctionDefinition::{AggregateUDF, WindowUDF};
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::Column;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::functions_aggregate::first_last::first_value_udaf;
    use datafusion::functions_aggregate::min_max::max;
    use datafusion::functions_aggregate::sum::{sum, sum_udaf};
    use datafusion::functions_window::lead_lag::lag_udwf;
    use datafusion::functions_window::nth_value::{first_value_udwf, last_value_udwf};
    use datafusion::logical_expr::expr::{
        NullTreatment, WindowFunction, WindowFunctionParams,
    };
    use datafusion::logical_expr::{
        AccumulatorFactoryFunction, WindowFrame, WindowFrameBound, WindowFrameUnits, col,
        create_udaf, lit,
    };

    fn meta_col(column: MatchMetadataColumn) -> Expr {
        col(column.as_ref())
    }

    fn seq_asc() -> SortExpr {
        SortExpr::new(meta_col(Meta::MatchSequenceNumber), true, false)
    }

    fn window_with(configure: impl FnOnce(&mut WindowFunction)) -> Expr {
        let mut window = WindowFunction {
            fun: AggregateUDF(count_udaf()),
            params: WindowFunctionParams {
                args: vec![col("x")],
                partition_by: vec![col("__mr_match_number")],
                order_by: vec![],
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    WindowFrameBound::CurrentRow,
                ),
                filter: Some(Box::new(col("__mr_classifier_a"))),
                null_treatment: None,
                distinct: false,
            },
        };
        configure(&mut window);
        Expr::WindowFunction(Box::new(window))
    }

    fn nav_window(fun: WindowFunctionDefinition, args: Vec<Expr>) -> Expr {
        window_with(|w| {
            w.fun = fun;
            w.params.args = args;
            w.params.filter = None;
        })
    }

    fn prev_compound_window(offset: u64, mask: Expr) -> Expr {
        nav_window(
            AggregateUDF(udaf::mr_prev_udaf()),
            vec![
                col("x"),
                lit(offset),
                lit(-1_i64),
                valid_match_row_expr(),
                mask,
                lit(true),
                lit(1_u64),
            ],
        )
    }

    fn match_window(aggregate: Expr) -> Expr {
        let Expr::AggregateFunction(agg) = aggregate else {
            panic!("expected aggregate expression");
        };
        window_with(|w| {
            w.fun = AggregateUDF(agg.func);
            w.params.args = agg.params.args;
            w.params.order_by = agg.params.order_by;
            w.params.filter = agg.params.filter;
            w.params.null_treatment = agg.params.null_treatment;
            w.params.distinct = agg.params.distinct;
        })
    }

    fn extract_with_partition_by(
        expr: Expr,
        next_id: &mut usize,
        match_partition_by: &[Expr],
    ) -> Result<ManagedAggregateExtraction> {
        let symbols = BTreeMap::from([("__mr_classifier_a".to_owned(), "A".to_owned())]);
        let classifiers = symbols.keys().cloned().collect();
        extract_managed_aggregates(
            expr,
            next_id,
            &symbols,
            StaticAnalysis::new(&classifiers),
            match_partition_by,
        )
    }

    fn extract(expr: Expr, next_id: &mut usize) -> Result<ManagedAggregateExtraction> {
        extract_with_partition_by(expr, next_id, &[])
    }

    fn assert_deferred(expr: Expr, match_partition_by: &[Expr]) {
        let mut next_id = 0;
        let extraction =
            extract_with_partition_by(expr.clone(), &mut next_id, match_partition_by)
                .expect("extract succeeds");
        assert!(extraction.managed_aggregates.is_empty(), "expr={expr}");
        assert_eq!(extraction.rewritten_expr, expr);
        assert!(extraction.has_deferred_dependent_subexpr, "expr={expr}");
        assert_eq!(next_id, 0);
    }

    fn assert_single_managed(
        expr: Expr,
        match_partition_by: &[Expr],
    ) -> ManagedAggregate {
        let mut next_id = 0;
        let extraction =
            extract_with_partition_by(expr.clone(), &mut next_id, match_partition_by)
                .expect("extract succeeds");
        assert_eq!(next_id, 1, "expr={expr}");
        assert_eq!(extraction.rewritten_expr, col("__mr_managed_agg_0"));
        assert!(!extraction.has_deferred_dependent_subexpr, "expr={expr}");
        let [managed]: [ManagedAggregate; 1] = extraction
            .managed_aggregates
            .try_into()
            .unwrap_or_else(|aggs| panic!("expected 1 managed aggregate, got {aggs:?}"));
        assert_eq!(managed.id, 0);
        managed
    }

    #[test]
    fn managed_window_target_rules() {
        for (udf, expected) in [
            (first_value_udwf(), false),
            (last_value_udwf(), false),
            (udwf::mr_prev_udwf(), false),
            (udwf::mr_next_udwf(), false),
            (udwf::mr_first_udwf(), true),
            (udwf::mr_last_udwf(), true),
        ] {
            assert_eq!(
                managed_window_target(&WindowUDF(udf), &[col("x")], None).is_some(),
                expected
            );
        }

        let args = vec![col("x"), col("__mr_classifier_a")];
        let pkg = WindowUDF(udwf::mr_first_udwf());
        let native = AggregateUDF(first_value_udaf());
        for (fun, args, symbol, expected) in [
            (&pkg, args.clone(), Some("A"), Some(vec![col("x")])),
            (&pkg, vec![col("x")], None, Some(vec![col("x")])),
            (
                &pkg,
                vec![col("x"), valid_match_row_expr()],
                None,
                Some(vec![col("x")]),
            ),
            (&pkg, vec![col("x"), col("arbitrary")], None, None),
            (
                &pkg,
                vec![col("x"), col("__mr_classifier_b")],
                Some("A"),
                None,
            ),
            (&native, args.clone(), Some("A"), Some(args)),
        ] {
            assert_eq!(
                managed_window_target(fun, &args, symbol).map(|(_, a)| a),
                expected
            );
        }
    }

    #[test]
    fn managed_extraction_preserves_scalar_wrappers() {
        let product = Expr::Cast(expr::Cast::new(Box::new(col("x")), DataType::Int64))
            * Expr::Cast(expr::Cast::new(Box::new(lit(0_i64)), DataType::Int64));
        let wrappers: [fn(Expr) -> Expr; 7] = [
            |v| v.lt(lit(0_i64)),
            |v| v.gt_eq(lit(0_i64)),
            |v| v.lt_eq(lit(0_i64)),
            |v| v.gt_eq(lit(ScalarValue::Int64(None))),
            Expr::is_null,
            Expr::is_not_null,
            |v| v.clone().is_null().or(v.gt_eq(lit(0_i64))),
        ];
        for aggregate in [window_with(|_| {}), match_window(sum(product))] {
            let Expr::WindowFunction(window) = &aggregate else {
                unreachable!();
            };
            for wrap in wrappers {
                let mut next_id = 0;
                let extraction = extract(wrap(aggregate.clone()), &mut next_id).unwrap();
                let [managed] = extraction.managed_aggregates.as_slice() else {
                    panic!("one managed aggregate");
                };
                assert_eq!((managed.id, next_id), (0, 1));
                assert_eq!(extraction.rewritten_expr, wrap(col("__mr_managed_agg_0")));
                assert_eq!(managed.func.params.args, window.params.args);
                assert!(!extraction.has_deferred_dependent_subexpr);
            }
        }
    }

    #[test]
    fn managed_aggregate_dedup_and_identity_boundaries() {
        let agg = match_window(sum(col("x")));
        let mut next_id = 0;
        let extraction = extract(
            agg.clone().gt(lit(10_i64)).or(agg.lt(lit(20_i64))),
            &mut next_id,
        )
        .expect("extract succeeds");
        assert_eq!((extraction.managed_aggregates.len(), next_id), (1, 1));
        assert_eq!(
            extraction.rewritten_expr,
            col("__mr_managed_agg_0")
                .gt(lit(10_i64))
                .or(col("__mr_managed_agg_0").lt(lit(20_i64)))
        );
        assert!(!is_expr_scalar(
            &col(extraction.managed_aggregates[0].column_name()),
            &extraction.managed_aggregates,
        ));
        assert!(is_expr_scalar(
            &col("__mr_managed_agg_fake"),
            &extraction.managed_aggregates,
        ));

        let custom = || with_same_name_custom_aggregate(window_with(|_| {}), "count");
        let (left, right) = (custom(), custom());
        assert_eq!(left, right);
        let mut next_id = 0;
        let extracted = extract(left.lt(right), &mut next_id).unwrap();
        assert_eq!(extracted.managed_aggregates.len(), 2);
        assert_eq!(
            extracted.rewritten_expr,
            col("__mr_managed_agg_0").lt(col("__mr_managed_agg_1"))
        );

        let accumulator: AccumulatorFactoryFunction =
            Arc::new(|args| count_udaf().accumulator(args));
        // Keep a recognized family name while making the aggregate itself
        // volatile; argument volatility is an independent identity boundary.
        let volatile_fn = Arc::new(create_udaf(
            "max",
            vec![DataType::Int32],
            Arc::new(DataType::Int64),
            Volatility::Volatile,
            accumulator,
            Arc::new(vec![DataType::Int64]),
        ));
        let volatile_window = window_with(|w| w.fun = AggregateUDF(volatile_fn));
        for (kind, expression, expected) in [
            ("ordinary", match_window(max(col("x"))), 1),
            (
                "volatile argument",
                match_window(max(datafusion::functions::math::random().call(vec![]))),
                2,
            ),
            ("volatile aggregate", volatile_window, 2),
        ] {
            let mut next_id = 0;
            let extracted =
                extract(expression.clone().lt(expression), &mut next_id).unwrap();
            assert_eq!(
                (extracted.managed_aggregates.len(), next_id),
                (expected, expected),
                "{kind}"
            );
            assert_eq!(
                extracted
                    .managed_aggregates
                    .iter()
                    .map(|a| a.id)
                    .collect::<Vec<_>>(),
                (0..expected).collect::<Vec<_>>()
            );
            assert_eq!(
                extracted.rewritten_expr,
                col("__mr_managed_agg_0")
                    .lt(col(format!("__mr_managed_agg_{}", expected - 1)))
            );
            assert!(!extracted.has_deferred_dependent_subexpr);
        }
    }

    #[test]
    fn deferred_extraction_rejects_unmanaged_windows() {
        let multi_key = vec![seq_asc(), SortExpr::new(col("x"), false, true)];
        let static_lag = lag_udwf().call(vec![col("y"), lit(1_u64), lit(0_i64)]);
        let volatile = datafusion::functions::math::random()
            .call(vec![])
            .gt(lit(0_i64));

        // Same-name custom navigation and non-causal / SUBSET compound PREV.
        for expr in [
            with_same_name_custom_aggregate(window_with(|_| {}), "prev"),
            with_same_name_custom_aggregate(window_with(|_| {}), "mr_prev"),
            prev_compound_window(1, valid_match_row_expr()),
            prev_compound_window(
                0,
                col("__mr_classifier_a").or(col("__mr_classifier_b")),
            ),
        ] {
            assert_deferred(expr, &[]);
        }
        for metadata in [
            Meta::Classifier,
            Meta::MatchNumber,
            Meta::MatchSequenceNumber,
            Meta::Excluded,
        ] {
            assert_deferred(
                window_with(|w| w.params.args = vec![meta_col(metadata)]),
                &[],
            );
        }
        // Metadata and remaining user filters must stay deferred.
        for filter in [
            meta_col(Meta::Excluded),
            meta_col(Meta::MatchNumber).gt(lit(0_i64)),
            lit(false),
            col("x").gt(lit(0_i64)),
            col("__mr_classifier_a").and(col("x").gt(lit(0_i64))),
            Expr::Column(Column::new(Some("t"), "__mr_classifier_a")),
            col("__mr_classifier_unknown"),
            volatile,
        ] {
            assert_deferred(
                window_with(|w| w.params.filter = Some(Box::new(filter))),
                &[],
            );
        }
        for order_expr in [meta_col(Meta::Excluded), meta_col(Meta::MatchNumber)] {
            assert_deferred(
                window_with(|w| {
                    w.params.order_by = vec![SortExpr::new(order_expr, true, false)]
                }),
                &[],
            );
        }
        for arg in [col("x"), meta_col(Meta::Classifier)] {
            assert_deferred(
                window_with(|w| {
                    w.fun = AggregateUDF(first_value_udaf());
                    w.params.args = vec![arg];
                    w.params.order_by = multi_key.clone();
                }),
                &[],
            );
        }
        for udaf in [sum_udaf(), first_value_udaf()] {
            assert_deferred(
                window_with(|w| {
                    w.fun = AggregateUDF(udaf);
                    w.params.filter = None;
                    w.params.order_by =
                        vec![SortExpr::new(static_lag.clone(), false, true)];
                }),
                &[],
            );
        }
        for rejected_partition in [
            vec![],
            vec![meta_col(Meta::MatchSequenceNumber)],
            vec![meta_col(Meta::Classifier)],
            vec![meta_col(Meta::Excluded)],
            vec![col("__mr_classifier_a")],
            vec![meta_col(Meta::MatchNumber) + lit(1_i64)],
            vec![col("extra")],
            vec![col("extra"), meta_col(Meta::MatchNumber)],
            vec![col("k"), col("extra"), meta_col(Meta::MatchNumber)],
            vec![meta_col(Meta::MatchNumber), col("extra")],
        ] {
            assert_deferred(
                window_with(|w| w.params.partition_by = rejected_partition),
                &[col("k")],
            );
        }
    }

    #[test]
    fn single_managed_extraction_rules() {
        let managed = assert_single_managed(
            nav_window(AggregateUDF(first_value_udaf()), vec![col("x"), lit(1_i64)]),
            &[],
        );
        assert_eq!(managed.func.params.args, vec![col("x"), lit(1_i64)]);

        let managed = assert_single_managed(
            window_with(|w| {
                w.params.partition_by = vec![meta_col(Meta::PathId)];
                w.params.filter = Some(Box::new(lit(true)));
            }),
            &[],
        );
        assert_eq!((managed.symbol, managed.func.params.filter), (None, None));
        assert_eq!(managed.func.params.args, [col("x")]);

        let user_order = vec![SortExpr::new(col("x"), false, true)];
        for (distinct, order_by, expected_order, null_treatment) in [
            (true, vec![], vec![], None),
            (
                false,
                user_order.clone(),
                user_order,
                Some(NullTreatment::IgnoreNulls),
            ),
            (false, vec![], vec![], None),
            (false, vec![seq_asc()], vec![], None),
        ] {
            let managed = assert_single_managed(
                window_with(|w| {
                    w.params.distinct = distinct;
                    w.params.order_by = order_by;
                    w.params.null_treatment = null_treatment;
                }),
                &[],
            );
            assert_eq!(managed.symbol.as_deref(), Some("A"));
            assert_eq!(managed.func.func.as_ref(), count_udaf().as_ref());
            assert_eq!(
                managed.func.params,
                expr::AggregateFunctionParams {
                    args: vec![col("x")],
                    distinct,
                    filter: None,
                    order_by: expected_order,
                    null_treatment,
                }
            );
        }

        for function in [udwf::mr_first_udwf(), udwf::mr_last_udwf()] {
            for symbol in [None, Some("A")] {
                let mask = symbol
                    .map(crate::planning::bound_expr_lowering::classifier_mask_expr)
                    .unwrap_or_else(valid_match_row_expr);
                let managed = assert_single_managed(
                    nav_window(WindowUDF(function.clone()), vec![col("x"), mask]),
                    &[],
                );
                assert_eq!(managed.symbol.as_deref(), symbol);
                assert_eq!(managed.func.params.args, [col("x")]);
            }
        }

        for accepted_partition in [
            vec![col("k"), meta_col(Meta::MatchNumber)],
            vec![meta_col(Meta::MatchNumber)],
            vec![meta_col(Meta::PathId)],
        ] {
            let managed = assert_single_managed(
                window_with(|w| w.params.partition_by = accepted_partition),
                &[col("k")],
            );
            assert_eq!(managed.symbol.as_deref(), Some("A"));
        }

        for arg in [col("x"), meta_col(Meta::Classifier)] {
            let managed = assert_single_managed(
                window_with(|w| {
                    w.fun = AggregateUDF(first_value_udaf());
                    w.params.args = vec![arg];
                    w.params.order_by = vec![seq_asc()];
                }),
                &[],
            );
            assert!(managed.func.params.order_by.is_empty());
        }

        for expr in [
            nav_window(
                WindowUDF(udwf::mr_first_udwf()),
                vec![col("x"), lit(1_u64), valid_match_row_expr()],
            ),
            nav_window(
                WindowUDF(udwf::mr_last_udwf()),
                vec![col("x"), lit(2_u64), valid_match_row_expr()],
            ),
            nav_window(
                AggregateUDF(udaf::mr_first_offset_udaf()),
                vec![col("x"), lit(1_u64)],
            ),
            nav_window(
                AggregateUDF(udaf::mr_last_offset_udaf()),
                vec![col("x"), lit(1_u64)],
            ),
            prev_compound_window(0, valid_match_row_expr()),
        ] {
            assert_single_managed(expr, &[]);
        }
    }

    #[test]
    fn partial_extraction_keeps_deferred_subexpressions() {
        let local = window_with(|_| {});
        let deferred = window_with(|w| w.params.args = vec![meta_col(Meta::Classifier)]);
        let mut next_id = 0;
        let extraction = extract(
            local.gt(lit(0_i64)).and(deferred.gt(lit(0_i64))),
            &mut next_id,
        )
        .expect("extract succeeds");
        assert_eq!((extraction.managed_aggregates.len(), next_id), (1, 1));
        assert!(extraction.has_deferred_dependent_subexpr);

        // Match-scoped navigation (FIRST) inside ORDER BY must not allow
        // the outer call to extract against a managed placeholder column.
        let inner_first = nav_window(
            WindowUDF(udwf::mr_first_udwf()),
            vec![col("y"), valid_match_row_expr()],
        );
        for udaf in [sum_udaf(), first_value_udaf()] {
            let expr = window_with(|w| {
                w.fun = AggregateUDF(udaf);
                w.params.filter = None;
                w.params.order_by =
                    vec![SortExpr::new(inner_first.clone() + col("z"), false, true)];
            });
            let mut next_id = 0;
            let extracted = extract(expr.clone(), &mut next_id).unwrap();
            assert!(extracted.has_deferred_dependent_subexpr, "expr={expr}");
            assert!(matches!(extracted.rewritten_expr, Expr::WindowFunction(_)));
            assert_eq!((extracted.managed_aggregates.len(), next_id), (1, 1));
        }
    }

    #[test]
    fn strip_internal_match_ordering_only_drops_sole_sequence_key_or_path_id() {
        let seq = seq_asc();
        let path_asc = SortExpr::new(meta_col(Meta::PathId), true, false);
        let x_desc = SortExpr::new(col("x"), false, true);

        assert!(strip_internal_match_ordering(std::slice::from_ref(&seq)).is_empty());
        assert_eq!(
            strip_internal_match_ordering(&[seq.clone(), x_desc.clone()]),
            vec![seq, x_desc.clone()]
        );
        assert_eq!(
            strip_internal_match_ordering(&[path_asc, x_desc.clone()]),
            vec![x_desc]
        );
    }

    #[test]
    fn aggregate_backend_sets_keep_empty_register_and_accumulator_policies() {
        use ManagedAggregateBackend::{Accumulator, Registers};
        use ManagedAggregateBackendSet as Set;
        for (backends, expected, flags) in [
            (vec![], Set::Empty, (false, true, false)),
            (vec![Registers], Set::RegistersOnly, (true, true, false)),
            (vec![Accumulator], Set::HasAccumulator, (false, false, true)),
            (
                vec![Registers, Accumulator],
                Set::HasAccumulator,
                (false, false, true),
            ),
        ] {
            let actual = Set::from_backends(backends);
            assert_eq!(actual, expected);
            assert_eq!(
                (
                    actual.is_registers_only(),
                    actual.supports_lifted_state(),
                    actual.requires_accumulator_state()
                ),
                flags
            );
        }
    }
}
