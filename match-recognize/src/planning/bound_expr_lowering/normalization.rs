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

//! Expression lowering and clause-specific normalization.

use super::functions::*;
use super::*;
use crate::functions::navigation_common::nullable_navigation_data_type;
use crate::planning::define::{StaticAnalysis, is_static};
use crate::planning::expr_safety::scalar_value_type_is_safe;
use crate::planning::logical::utils::causal_window_frame;
use crate::planning::logical::{
    is_matched_expr, sequence_sort_expr, valid_match_row_expr,
};
use datafusion::common::ExprSchema;
use datafusion::common::tree_node::{Transformed, TransformedResult};
use datafusion::functions::core::expr_fn::coalesce;
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;
use datafusion_hash_grouped_order::gather::contains_dictionary;

/// Wrap `arg` in `CASE WHEN filter THEN arg END`, preserving Arrow field
/// metadata when `arg` carries any (DataFusion's `Expr::Case` drops metadata).
fn nullable_filtered_arg_preserving_metadata(
    filter: Expr,
    arg: Expr,
    schema: &DFSchema,
) -> Expr {
    let field = arg
        .clone()
        .rewrite(&mut TypeCoercionRewriter::new(schema))
        .and_then(|rewritten| rewritten.data.to_field(schema))
        .ok()
        .map(|(_, field)| field);
    let guarded = nullable_filtered_arg(filter, arg);
    let Some(field) = field.filter(|field| !field.metadata().is_empty()) else {
        return guarded;
    };
    let target =
        datafusion::arrow::datatypes::Field::new("", field.data_type().clone(), true)
            .with_metadata(field.metadata().clone());
    Expr::Cast(datafusion::logical_expr::expr::Cast::new_from_field(
        Box::new(guarded),
        Arc::new(target),
    ))
}

fn guard_navigation_default(
    navigation: Expr,
    has_non_null_default: bool,
    schema: &DFSchema,
) -> Expr {
    if !has_non_null_default {
        return navigation;
    }
    let matched_rows = Expr::AggregateFunction(AggregateFunction::new_udf(
        datafusion::functions_aggregate::count::count_udaf(),
        vec![lit(1_i64)],
        false,
        Some(Box::new(is_matched_expr())),
        vec![],
        None,
    ));
    nullable_filtered_arg_preserving_metadata(
        matched_rows.gt(lit(0_i64)),
        navigation,
        schema,
    )
}

impl BoundExprLowerer<'_> {
    pub(super) fn input_column_expr(&self, column: &Column) -> Result<Expr> {
        self.input_schema.qualified_field_from_column(column)?;
        Ok(Expr::Column(column.clone()))
    }

    pub(super) fn lower_expr(
        &mut self,
        clause: SourceClause<'_>,
        role: ExprRole,
        expr: BoundMatchExpr,
    ) -> Result<LoweredExpr> {
        match expr {
            BoundMatchExpr::InputExpr(expr) => {
                // Source validation admits input windows only in DEFINE.
                // Within DEFINE they can supply scalar predicates, but cannot
                // be nested in match navigation or aggregation.
                if matches!(clause, SourceClause::Define { .. })
                    && role != ExprRole::Scalar
                    && expr.exists(|node| Ok(matches!(node, Expr::WindowFunction(_))))?
                {
                    return plan_err!(
                        "MATCH_RECOGNIZE source DEFINE InputExpr cannot contain window expressions; use structured navigation or aggregate source expressions"
                    );
                }
                let has_universal_rpv = !expr.column_refs().is_empty();
                let expr = if matches!(clause, SourceClause::Define { .. })
                    && role == ExprRole::Scalar
                {
                    self.rewrite_define_input_windows(expr)?
                } else if matches!(role, ExprRole::Scalar)
                    && matches!(
                        clause,
                        SourceClause::Measures | SourceClause::ExplicitOutput
                    )
                {
                    expr.transform_up(|expr| match expr {
                        Expr::Column(column) => self
                            .lower_expr(clause, role, BoundMatchExpr::InputColumn(column))
                            .map(|lowered| Transformed::yes(lowered.expr)),
                        expr => Ok(Transformed::no(expr)),
                    })
                    .data()?
                } else {
                    expr
                };
                // Input windows are allowed only in scalar DEFINEs, where
                // they are materialized upstream and need no output padding.
                let mut lowered = LoweredExpr::new(expr);
                if !matches!(role, ExprRole::Scalar) {
                    lowered.has_universal_rpv = has_universal_rpv;
                }
                Ok(lowered)
            }
            BoundMatchExpr::InputColumn(column) => {
                if is_reserved_internal_column_name(column.name()) {
                    return plan_err!(
                        "MATCH_RECOGNIZE source {} expression cannot reference internal column '{}'",
                        source_clause_name(clause),
                        column.name()
                    );
                }
                let mut lowered = LoweredExpr::new(self.input_column_expr(&column)?);
                lowered.has_universal_rpv = true;
                self.apply_scalar_leaf_semantics(clause, role, lowered)
            }
            BoundMatchExpr::PatternField(field) => {
                if !self.pattern_symbols.contains(&field.symbol) {
                    return plan_err!(
                        "MATCH_RECOGNIZE source {} expression references unknown pattern symbol '{}'",
                        source_clause_name(clause),
                        field.symbol
                    );
                }
                if matches!(clause, SourceClause::PartitionBy | SourceClause::OrderBy) {
                    return plan_err!(
                        "MATCH_RECOGNIZE source {} expression cannot contain pattern field reference '{}.{}'",
                        source_clause_name(clause),
                        field.symbol,
                        field.column.flat_name()
                    );
                }
                let lowered = LoweredExpr::with_symbol(
                    self.input_column_expr(&field.column)?,
                    field.symbol,
                );
                self.apply_scalar_leaf_semantics(clause, role, lowered)
            }
            BoundMatchExpr::Metadata(metadata) => {
                self.normalize_metadata(clause, role, metadata)
            }
            BoundMatchExpr::Navigation(nav) => self.normalize_navigation(clause, nav),
            BoundMatchExpr::Aggregate(aggregate) => {
                self.normalize_aggregate(clause, role, aggregate)
            }
            BoundMatchExpr::Alias { expr, name } => {
                let mut lowered = self.lower_expr(clause, role, *expr)?;
                lowered.expr = lowered.expr.alias(name);
                Ok(lowered)
            }
            BoundMatchExpr::ScalarFunction { name, args } => {
                let mut lowered_args = Vec::with_capacity(args.len());
                let mut out = LoweredExpr::new(lit(true));
                for arg in args {
                    let lowered = self.lower_expr(clause, role, arg)?;
                    lowered_args.push(out.take_child(lowered));
                }
                let udf = if name == crate::planning::BUILTIN_SUBSTRING_NAME {
                    Some(datafusion::functions::unicode::substr())
                } else {
                    self.context.scalar_udf(&name)
                };
                let Some(udf) = udf else {
                    return plan_err!(
                        "MATCH_RECOGNIZE source {} scalar function '{}' is not available in the planning context",
                        source_clause_name(clause),
                        name
                    );
                };
                if crate::planning::define::is_metadata_placeholder(&udf) {
                    return plan_err!(
                        "MATCH_RECOGNIZE source {} scalar function '{}' is a metadata placeholder; use BoundMatchExpr::Metadata",
                        source_clause_name(clause),
                        name
                    );
                }
                out.expr =
                    Expr::ScalarFunction(ScalarFunction::new_udf(udf, lowered_args));
                Ok(out)
            }
            BoundMatchExpr::Unary { op, expr } => {
                let mut lowered = self.lower_expr(clause, role, *expr)?;
                lowered.expr = match op {
                    MatchUnaryOperator::Not => Expr::Not(Box::new(lowered.expr)),
                    MatchUnaryOperator::Minus => Expr::Negative(Box::new(lowered.expr)),
                    MatchUnaryOperator::Plus => {
                        let data_type =
                            lowered.expr.get_type(self.expression_schema.as_ref())?;
                        if !data_type.is_numeric()
                            && !matches!(
                                data_type,
                                DataType::Interval(_) | DataType::Timestamp(..)
                            )
                        {
                            return plan_err!(
                                "Unary operator '+' only supports numeric, interval and timestamp types"
                            );
                        }
                        lowered.expr
                    }
                };
                Ok(lowered)
            }
            expr @ BoundMatchExpr::Binary { .. } => expr.try_fold_binary(
                |leaf| self.lower_expr(clause, role, leaf),
                |mut left, op, right| {
                    let right = left.take_child(right);
                    left.expr = Expr::BinaryExpr(BinaryExpr::new(
                        Box::new(left.expr),
                        op,
                        Box::new(right),
                    ));
                    left
                },
                drop_lowered_binary_expr,
            ),
            BoundMatchExpr::Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive,
                similar,
            } => {
                let mut lowered = self.lower_expr(clause, role, *expr)?;
                let pattern = self.lower_expr(clause, role, *pattern)?;
                let pattern = lowered.take_child(pattern);
                let like = datafusion::logical_expr::expr::Like::new(
                    negated,
                    Box::new(lowered.expr),
                    Box::new(pattern),
                    escape_char,
                    case_insensitive,
                );
                lowered.expr = if similar {
                    Expr::SimilarTo(like)
                } else {
                    Expr::Like(like)
                };
                Ok(lowered)
            }
            BoundMatchExpr::Case {
                expr,
                when_then,
                else_expr,
            } => {
                let mut out = LoweredExpr::new(lit(true));
                let base = if let Some(expr) = expr {
                    let lowered = self.lower_expr(clause, role, *expr)?;
                    Some(Box::new(out.take_child(lowered)))
                } else {
                    None
                };
                let when_then_expr = when_then
                    .into_iter()
                    .map(|(when, then)| {
                        let when = self.lower_expr(clause, role, when)?;
                        let then = self.lower_expr(clause, role, then)?;
                        Ok((
                            Box::new(out.take_child(when)),
                            Box::new(out.take_child(then)),
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let else_expr = if let Some(expr) = else_expr {
                    let lowered = self.lower_expr(clause, role, *expr)?;
                    Some(Box::new(out.take_child(lowered)))
                } else {
                    None
                };
                out.expr = Expr::Case(Case::new(base, when_then_expr, else_expr));
                Ok(out)
            }
            BoundMatchExpr::Predicate { kind, expr } => {
                let mut lowered = self.lower_expr(clause, role, *expr)?;
                lowered.expr = match kind {
                    MatchPredicateKind::IsNull => Expr::IsNull(Box::new(lowered.expr)),
                    MatchPredicateKind::IsNotNull => {
                        Expr::IsNotNull(Box::new(lowered.expr))
                    }
                    MatchPredicateKind::IsTrue => Expr::IsTrue(Box::new(lowered.expr)),
                    MatchPredicateKind::IsFalse => Expr::IsFalse(Box::new(lowered.expr)),
                    MatchPredicateKind::IsUnknown => {
                        Expr::IsUnknown(Box::new(lowered.expr))
                    }
                    MatchPredicateKind::IsNotTrue => {
                        Expr::IsNotTrue(Box::new(lowered.expr))
                    }
                    MatchPredicateKind::IsNotFalse => {
                        Expr::IsNotFalse(Box::new(lowered.expr))
                    }
                    MatchPredicateKind::IsNotUnknown => {
                        Expr::IsNotUnknown(Box::new(lowered.expr))
                    }
                };
                Ok(lowered)
            }
            BoundMatchExpr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                let mut lowered = self.lower_expr(clause, role, *expr)?;
                let low = self.lower_expr(clause, role, *low)?;
                let high = self.lower_expr(clause, role, *high)?;
                let low = lowered.take_child(low);
                let high = lowered.take_child(high);
                lowered.expr =
                    Expr::Between(datafusion::logical_expr::expr::Between::new(
                        Box::new(lowered.expr),
                        negated,
                        Box::new(low),
                        Box::new(high),
                    ));
                Ok(lowered)
            }
            BoundMatchExpr::InList {
                expr,
                list,
                negated,
            } => {
                let mut out = self.lower_expr(clause, role, *expr)?;
                let list = list
                    .into_iter()
                    .map(|item| {
                        let lowered = self.lower_expr(clause, role, item)?;
                        Ok(out.take_child(lowered))
                    })
                    .collect::<Result<Vec<_>>>()?;
                out.expr = Expr::InList(datafusion::logical_expr::expr::InList::new(
                    Box::new(out.expr),
                    list,
                    negated,
                ));
                Ok(out)
            }
            BoundMatchExpr::Cast { expr, data_type } => {
                use datafusion::arrow::datatypes::TimeUnit;

                let mut lowered = self.lower_expr(clause, role, *expr)?;
                if let DataType::Timestamp(TimeUnit::Nanosecond, timezone) = &data_type {
                    // Lowering can introduce metadata and implicit LAST calls.
                    // Infer their types against the matcher row schema so every
                    // frontend preserves DataFusion SQL's Int64-as-seconds rule.
                    if lowered.expr.get_type(self.expression_schema.as_ref())?
                        == DataType::Int64
                    {
                        lowered.expr =
                            Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                                Box::new(lowered.expr),
                                DataType::Timestamp(TimeUnit::Second, timezone.clone()),
                            ));
                    }
                }
                lowered.expr = Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                    Box::new(lowered.expr),
                    data_type,
                ));
                Ok(lowered)
            }
            BoundMatchExpr::Literal(value) => {
                Ok(LoweredExpr::new(Expr::Literal(value, None)))
            }
        }
    }

    pub(super) fn normalize_metadata(
        &mut self,
        clause: SourceClause<'_>,
        role: ExprRole,
        metadata: MatchMetadataFunction,
    ) -> Result<LoweredExpr> {
        if matches!(clause, SourceClause::PartitionBy | SourceClause::OrderBy) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} expression cannot contain metadata function {}",
                source_clause_name(clause),
                metadata
            );
        }
        if let (
            SourceClause::Define { symbol },
            ExprRole::Scalar,
            &MatchMetadataFunction::Classifier,
        ) = (clause, role, &metadata)
        {
            return Ok(LoweredExpr::new(lit(symbol.to_string())));
        }

        let column = match metadata {
            MatchMetadataFunction::Classifier => MatchMetadataColumn::Classifier,
            MatchMetadataFunction::MatchNumber => MatchMetadataColumn::MatchNumber,
            MatchMetadataFunction::MatchSequenceNumber => {
                MatchMetadataColumn::MatchSequenceNumber
            }
            MatchMetadataFunction::Excluded => MatchMetadataColumn::Excluded,
        };
        let mut lowered = LoweredExpr::new(col(column.as_ref()));
        match metadata {
            MatchMetadataFunction::Classifier => lowered.has_universal_rpv = true,
            MatchMetadataFunction::MatchSequenceNumber
            | MatchMetadataFunction::Excluded => lowered.has_row_metadata = true,
            MatchMetadataFunction::MatchNumber => {}
        }
        if matches!(role, ExprRole::Scalar) && self.use_match_level_aggregate(clause) {
            return if matches!(metadata, MatchMetadataFunction::MatchNumber) {
                Ok(lowered)
            } else {
                self.scalar_last_value(lowered, valid_match_row_expr())
            };
        }
        self.apply_scalar_leaf_semantics(clause, role, lowered)
    }

    pub(super) fn normalize_navigation(
        &mut self,
        clause: SourceClause<'_>,
        nav: BoundMatchNavigation,
    ) -> Result<LoweredExpr> {
        use NavigationKind::{First, Last, Next, Prev};

        match nav {
            MatchNavigation::First { expr, offset } => {
                self.normalize_first_last(clause, First, *expr, offset)
            }
            MatchNavigation::Last { expr, offset } => {
                self.normalize_first_last(clause, Last, *expr, offset)
            }
            MatchNavigation::Prev {
                expr,
                offset,
                default,
            } => self.normalize_prev_next(clause, Prev, *expr, offset, default),
            MatchNavigation::Next {
                expr,
                offset,
                default,
            } => self.normalize_prev_next(clause, Next, *expr, offset, default),
        }
    }

    pub(super) fn normalize_first_last(
        &mut self,
        clause: SourceClause<'_>,
        kind: NavigationKind,
        expr: BoundMatchExpr,
        offset: Option<Box<BoundMatchExpr>>,
    ) -> Result<LoweredExpr> {
        let name = kind.window_name();
        if matches!(clause, SourceClause::PartitionBy | SourceClause::OrderBy) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} expression cannot contain {}",
                source_clause_name(clause),
                name.to_ascii_uppercase()
            );
        }

        let offset_expr = offset
            .map(|expr| self.lower_expr(clause, ExprRole::RowLevel, *expr))
            .transpose()?;
        let logical_offset = logical_navigation_offset(
            offset_expr.as_ref().map(|lowered| &lowered.expr),
            name,
            self.context.options(),
        )?;

        let value = self.lower_expr(clause, ExprRole::FirstLastArg, expr)?;
        require_navigation_rpv(&value, source_clause_name(clause), name)?;
        let symbol = single_rpv(&value, source_clause_name(clause), name)?;
        // Running DEFINE semantics include the current row in its defining symbol.
        // Its LAST(VE, 0) value is therefore just the input value, without match state.
        if kind == NavigationKind::Last
            && logical_offset.is_zero()
            && self.current_row != CurrentRow::Disabled
            && matches!(clause, SourceClause::Define { symbol: define_symbol }
                if symbol.as_deref().is_none_or(|symbol| define_symbol.eq_ignore_ascii_case(symbol)))
            // Keep volatile values in their existing candidate evaluation path.
            && !value.expr.is_volatile()
            && is_static(&value.expr, StaticAnalysis::new(&BTreeSet::new()))
        {
            self.current_row = CurrentRow::Applied;
            return Ok(LoweredExpr {
                expr: value.expr,
                symbols: BTreeSet::new(),
                has_universal_rpv: false,
                has_row_metadata: false,
                max_prev_offset: value.max_prev_offset,
                max_next_offset: value.max_next_offset,
            });
        }
        let classifier_mask = symbol.as_deref().map(classifier_mask_expr);
        let mut out = value;
        if let Some(offset) = &offset_expr {
            out.merge_offsets(offset);
        }
        out.expr = if self.use_match_level_aggregate(clause) {
            let filter = classifier_mask
                .map(|mask| first_last_unqualified_filter_expr(clause).and(mask))
                .unwrap_or_else(|| first_last_unqualified_filter_expr(clause));
            // Lowered arguments can read match metadata as well as input fields.
            let (_, value_field) = out.expr.to_field(self.expression_schema.as_ref())?;
            let needs_nullable_ree =
                nullable_navigation_data_type(value_field.data_type())
                    != *value_field.data_type();
            if logical_offset.is_zero() && !needs_nullable_ree {
                let carrier_type =
                    native_match_edge_carrier_type(value_field.data_type());
                // DataFusion's ordered groups accumulator does not cover Boolean
                // or Dictionary values. Lossless fixed-width casts keep those
                // values on native primitive states. Byte dictionaries must stay
                // encoded: decoding before aggregation can expand input without
                // pool admission and prevents direct-edge column extraction.
                let aggregate_value = if let Some(carrier_type) = &carrier_type {
                    Expr::Cast(datafusion::logical_expr::expr::Cast::new(
                        Box::new(out.expr),
                        carrier_type.clone(),
                    ))
                } else {
                    out.expr
                };
                let aggregate = Expr::AggregateFunction(AggregateFunction::new_udf(
                    kind.internal_udaf(),
                    vec![aggregate_value],
                    false,
                    Some(Box::new(filter)),
                    vec![sequence_sort_expr()],
                    None,
                ));
                if carrier_type.is_some() {
                    // An unmatched symbol makes FIRST/LAST NULL even for a
                    // non-null argument. Restore the logical type and metadata,
                    // never the argument's non-null constraint: physical casts
                    // with an explicit target report its nullability verbatim.
                    // Without metadata this stays a type-only cast.
                    let target = datafusion::arrow::datatypes::Field::new(
                        "",
                        value_field.data_type().clone(),
                        true,
                    )
                    .with_metadata(value_field.metadata().clone());
                    Expr::Cast(datafusion::logical_expr::expr::Cast::new_from_field(
                        Box::new(aggregate),
                        Arc::new(target),
                    ))
                } else {
                    aggregate
                }
            } else {
                let lo_lit = Expr::Literal(
                    ScalarValue::UInt64(Some(logical_offset.as_u64())),
                    None,
                );
                Expr::AggregateFunction(AggregateFunction::new_udf(
                    kind.matcher_udaf(),
                    vec![out.expr, lo_lit],
                    false,
                    Some(Box::new(filter)),
                    vec![sequence_sort_expr()],
                    None,
                ))
            }
        } else {
            let mask = classifier_mask
                .unwrap_or_else(|| first_last_unqualified_filter_expr(clause));
            let args = if logical_offset.is_zero() {
                vec![out.expr, mask]
            } else {
                let lo_lit = Expr::Literal(
                    ScalarValue::UInt64(Some(logical_offset.as_u64())),
                    None,
                );
                vec![out.expr, lo_lit, mask]
            };
            let params = WindowFunctionParams {
                args,
                partition_by: self.match_aware_partition_by(),
                order_by: vec![sequence_sort_expr()],
                window_frame: causal_window_frame(),
                filter: None,
                distinct: false,
                null_treatment: None,
            };
            window_expr(
                WindowFunctionDefinition::WindowUDF(kind.matcher_udwf()),
                params,
            )
        };
        out.symbols.clear();
        out.has_universal_rpv = false;
        out.has_row_metadata = false;
        Ok(out)
    }

    fn lower_prev_next_offset_and_default(
        &mut self,
        clause: SourceClause<'_>,
        name: &str,
        offset: Option<Box<BoundMatchExpr>>,
        default: Option<Box<BoundMatchExpr>>,
    ) -> Result<(NavigationOffset, Option<LoweredExpr>)> {
        let offset_expr = offset
            .map(|expr| self.lower_expr(clause, ExprRole::RowLevel, *expr))
            .transpose()?;
        let offset_value =
            navigation_offset(offset_expr.as_ref().map(|lowered| &lowered.expr), name)?;
        let mut default_expr = default
            .map(|expr| self.lower_expr(clause, ExprRole::NavigationDefault, *expr))
            .transpose()?;
        if let Some(default) = &mut default_expr {
            if !default.symbols.is_empty() {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} {} default expression cannot be symbol-qualified",
                    source_clause_name(clause),
                    name.to_ascii_uppercase()
                );
            }
            let Some(literal) = simplified_literal(&default.expr, self.context.options())
            else {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} {} default must be a constant expression that simplifies to a literal",
                    source_clause_name(clause),
                    name.to_ascii_uppercase()
                );
            };
            default.expr = literal;
        }
        Ok((offset_value, default_expr))
    }

    pub(super) fn normalize_prev_next(
        &mut self,
        clause: SourceClause<'_>,
        kind: NavigationKind,
        expr: BoundMatchExpr,
        offset: Option<Box<BoundMatchExpr>>,
        default: Option<Box<BoundMatchExpr>>,
    ) -> Result<LoweredExpr> {
        let name = kind.window_name();
        if matches!(clause, SourceClause::PartitionBy | SourceClause::OrderBy) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} expression cannot contain {}",
                source_clause_name(clause),
                name.to_ascii_uppercase()
            );
        }

        // Handle compound navigation: PREV/NEXT directly wrapping FIRST/LAST.
        let (expr, compound_anchor) = match expr {
            BoundMatchExpr::Navigation(MatchNavigation::First {
                expr: inner_expr,
                offset: inner_offset,
            }) => (*inner_expr, Some((NavigationKind::First, inner_offset))),
            BoundMatchExpr::Navigation(MatchNavigation::Last {
                expr: inner_expr,
                offset: inner_offset,
            }) => (*inner_expr, Some((NavigationKind::Last, inner_offset))),
            other => (other, None),
        };

        let (offset_value, default_expr) =
            self.lower_prev_next_offset_and_default(clause, name, offset, default)?;
        let offset_lit =
            Expr::Literal(ScalarValue::UInt64(Some(offset_value.as_u64())), None);
        let default = default_expr
            .map(|default| default.expr)
            .unwrap_or_else(|| Expr::Literal(ScalarValue::Null, None));
        let has_non_null_default =
            matches!(&default, Expr::Literal(value, _) if !value.is_null());

        let compound_anchor = if let Some((inner_kind, inner_offset)) = compound_anchor {
            let inner_offset_expr = inner_offset
                .map(|expr| self.lower_expr(clause, ExprRole::RowLevel, *expr))
                .transpose()?;
            let logical_offset = logical_navigation_offset(
                inner_offset_expr.as_ref().map(|lowered| &lowered.expr),
                inner_kind.window_name(),
                self.context.options(),
            )?;

            // LAST(VE, 0) is the default logical navigation; keep the standard
            // physical-navigation path so every fast path applies.
            if inner_kind == NavigationKind::Last && logical_offset.is_zero() {
                None
            } else {
                // Only an untyped NULL default can be discarded: a typed NULL may
                // refine an untyped NULL value to the default's concrete type.
                if offset_value.is_zero()
                    && matches!(&default, Expr::Literal(value, _) if value.data_type().is_null())
                {
                    let lo_box = (!logical_offset.is_zero()).then(|| {
                        Box::new(BoundMatchExpr::Literal(ScalarValue::UInt64(Some(
                            logical_offset.as_u64(),
                        ))))
                    });
                    return self.normalize_first_last(clause, inner_kind, expr, lo_box);
                }
                Some((inner_kind == NavigationKind::First, logical_offset))
            }
        } else {
            None
        };

        let value = self.lower_expr(clause, ExprRole::NavigationValue, expr)?;
        require_navigation_rpv(&value, source_clause_name(clause), name)?;
        let symbol = single_rpv(&value, source_clause_name(clause), name)?;
        let mut out = LoweredExpr::new(lit(true));
        out.merge_offsets(&value);
        if kind == NavigationKind::Prev {
            out.max_prev_offset = out.max_prev_offset.max(offset_value);
        } else {
            out.max_next_offset = out.max_next_offset.max(offset_value);
        }

        let is_self_symbol_define = match (clause, symbol.as_deref()) {
            (
                SourceClause::Define {
                    symbol: define_symbol,
                },
                Some(nav_symbol),
            ) => define_symbol.eq_ignore_ascii_case(nav_symbol),
            _ => false,
        };
        let is_partition_navigation = compound_anchor.is_none()
            && matches!(clause, SourceClause::Define { .. })
            && (symbol.is_none() || is_self_symbol_define);

        let is_static_partition_navigation = is_partition_navigation
            && is_static(&value.expr, StaticAnalysis::new(&BTreeSet::new()));
        // Precomputing a fallible non-volatile value inside LAG/LEAD would
        // raise errors on input rows no candidate ever reaches. Shift only
        // its referenced columns and a presence marker so the matcher
        // evaluates the expression when the symbol is demanded.
        let defer_fallible_value = is_static_partition_navigation
            && !value.expr.is_volatile()
            && !can_precompute(&value.expr, self.input_schema)
            && find_window_exprs(std::iter::once(&value.expr)).is_empty()
            && find_aggregate_exprs(std::iter::once(&value.expr)).is_empty();
        // Probe coercions only to check type safety, choose the default type,
        // and detect Arrow field metadata. Preserve the original value for
        // session-aware TypeCoercion after lowering, so timestamp casts do not
        // bake in UTC.
        let probed_value_field = if is_static_partition_navigation {
            value
                .expr
                .clone()
                .rewrite(&mut TypeCoercionRewriter::new(self.input_schema))
                .and_then(|rewritten| rewritten.data.to_field(self.input_schema))
                .ok()
                .map(|(_, field)| field)
        } else {
            None
        };
        let default_type_is_safe = matches!(
            &default,
            Expr::Literal(default_value, _)
                if scalar_value_type_is_safe(&default_value.data_type())
                    && !contains_dictionary(&default_value.data_type())
        );
        // Native LAG/LEAD rebuilds dictionaries without deduplicating values, so
        // repeated values can overflow narrow key types; unsafe scalar types
        // (such as REE) cannot synthesize typed NULLs or defaults in CASE/LAG.
        // Fallible demand-evaluated values also shift each referenced input
        // column individually and wrap the result in `Expr::Case`, which strips
        // Arrow field metadata in DataFusion.
        let input_value_field = probed_value_field.filter(|field| {
            default_type_is_safe
                && scalar_value_type_is_safe(field.data_type())
                && !contains_dictionary(field.data_type())
                && (!defer_fallible_value
                    || (field.metadata().is_empty()
                        && value.expr.column_refs().into_iter().all(|column| {
                            self.input_schema.data_type(column).is_ok_and(|data_type| {
                                scalar_value_type_is_safe(data_type)
                                    && !contains_dictionary(data_type)
                            })
                        })))
        });

        let value_expr = if input_value_field.is_none() && !offset_value.is_zero() {
            // Non-zero PREV/NEXT can step onto leading/trailing halo rows whose
            // `__mr_match_sequence_number` carries internal sentinels (`-d` /
            // `MAX_VALID_MATCH_SEQUENCE_NUMBER + d`). Mask out-of-match rows to
            // SQL NULL so sentinels never leak or overflow user expressions.
            Self::mask_halo_sequence_number(value.expr)?
        } else {
            value.expr
        };

        out.expr = if let Some(value_field) = input_value_field {
            let partition_shift = |arg: Expr, shift_default: Expr| {
                window_expr(
                    WindowFunctionDefinition::WindowUDF(kind.standard_udwf()),
                    WindowFunctionParams {
                        args: vec![arg, offset_lit.clone(), shift_default],
                        partition_by: self.partition_by.clone(),
                        order_by: self.order_by.clone(),
                        window_frame: navigation_frame(
                            kind,
                            offset_value,
                            WindowFrameBound::CurrentRow,
                        ),
                        filter: None,
                        distinct: false,
                        null_treatment: None,
                    },
                )
            };
            if defer_fallible_value {
                let value_type = value_field.data_type().clone();
                let shifted_value = value_expr
                    .transform_up(|node| match node {
                        Expr::Column(column) => Ok(Transformed::yes(partition_shift(
                            Expr::Column(column),
                            lit(ScalarValue::Null),
                        ))),
                        other => Ok(Transformed::no(other)),
                    })
                    .data()?;
                let else_expr = if value_type.is_null() {
                    // Preserve the default's own type when the deferred value is
                    // Null-typed so CASE refines Null to the default's type,
                    // matching LAG/LEAD coercion.
                    default
                } else {
                    match &default {
                        Expr::Literal(value, _) if value.is_null() => {
                            lit(ScalarValue::try_from(&value_type)?)
                        }
                        Expr::Literal(value, _) if value.data_type() != value_type => {
                            lit(value.cast_to(&value_type)?)
                        }
                        _ => default,
                    }
                };
                Expr::Case(Case::new(
                    None,
                    vec![(
                        Box::new(
                            partition_shift(lit(1_i64), lit(ScalarValue::Null))
                                .is_not_null(),
                        ),
                        Box::new(shifted_value),
                    )],
                    Some(Box::new(else_expr)),
                ))
            } else {
                // LAG/LEAD casts non-null defaults to the value type, but its
                // physical default parser cannot cast every typed NULL. Let
                // it construct the correctly typed NULL instead. A Null-typed
                // value must still take its type from the original default.
                let default = if matches!(&default, Expr::Literal(value, _)
                    if value.is_null() && !value.data_type().is_null())
                    && !value_field.data_type().is_null()
                {
                    lit(ScalarValue::Null)
                } else {
                    default
                };
                partition_shift(value_expr, default)
            }
        } else if self.use_match_level_aggregate(clause)
            || matches!(clause, SourceClause::Define { .. })
        {
            let mask = if compound_anchor.is_some() {
                symbol
                    .as_deref()
                    .map(classifier_mask_expr)
                    .unwrap_or_else(|| first_last_unqualified_filter_expr(clause))
            } else if is_partition_navigation {
                // Lookahead has a non-null classifier but no valid match sequence.
                valid_match_row_expr()
            } else {
                symbol
                    .as_deref()
                    .map(classifier_mask_expr)
                    .unwrap_or_else(is_matched_expr)
            };
            let mut args = vec![value_expr, offset_lit, default, is_matched_expr(), mask];
            if let Some((is_first, logical_offset)) = compound_anchor {
                args.extend([lit(is_first), lit(logical_offset.as_u64())]);
            }
            if matches!(clause, SourceClause::Define { .. }) {
                // A zero physical offset reads the anchor row itself, so
                // NEXT(..., 0, default) needs no lookahead rows on Deferred.
                let kind = if offset_value.is_zero() {
                    NavigationKind::Prev
                } else {
                    kind
                };
                let params = WindowFunctionParams {
                    args,
                    partition_by: self.match_aware_partition_by(),
                    order_by: vec![sequence_sort_expr()],
                    window_frame: navigation_frame(
                        kind,
                        offset_value,
                        WindowFrameBound::CurrentRow,
                    ),
                    filter: None,
                    distinct: false,
                    null_treatment: None,
                };
                window_expr(
                    WindowFunctionDefinition::AggregateUDF(kind.matcher_udaf()),
                    params,
                )
            } else {
                let navigation = Expr::AggregateFunction(AggregateFunction {
                    func: kind.matcher_udaf(),
                    params: canonical_navigation_aggregate_params(args),
                });
                guard_navigation_default(
                    navigation,
                    has_non_null_default,
                    self.expression_schema.as_ref(),
                )
            }
        } else {
            let mut args = vec![value_expr, offset_lit, default];
            if let Some((is_first, logical_offset)) = compound_anchor {
                // ALL ROWS: 6-arg window signature keeps mask last.
                args.extend([
                    lit(is_first),
                    lit(logical_offset.as_u64()),
                    symbol
                        .as_deref()
                        .map(classifier_mask_expr)
                        .unwrap_or_else(|| first_last_unqualified_filter_expr(clause)),
                ]);
            } else if let Some(symbol) = symbol.as_deref() {
                args.push(classifier_mask_expr(symbol));
            }
            let navigation = window_expr(
                WindowFunctionDefinition::WindowUDF(kind.matcher_udwf()),
                WindowFunctionParams {
                    args,
                    partition_by: self.match_aware_partition_by(),
                    order_by: vec![sequence_sort_expr()],
                    window_frame: navigation_frame(
                        kind,
                        offset_value,
                        WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    ),
                    filter: None,
                    distinct: false,
                    null_treatment: None,
                },
            );
            // Empty matches have no navigation anchor, even with buffer rows.
            nullable_filtered_arg_preserving_metadata(
                is_matched_expr(),
                navigation,
                self.expression_schema.as_ref(),
            )
        };
        Ok(out)
    }

    fn mask_halo_sequence_number(expr: Expr) -> Result<Expr> {
        let seq_name = MatchMetadataColumn::MatchSequenceNumber.as_ref();
        expr.transform_up(|node| match node {
            Expr::Column(col) if col.relation.is_none() && col.name == seq_name => {
                Ok(Transformed::yes(Expr::Case(Case::new(
                    None,
                    vec![(
                        Box::new(valid_match_row_expr()),
                        Box::new(Expr::Column(col)),
                    )],
                    None,
                ))))
            }
            other => Ok(Transformed::no(other)),
        })
        .data()
    }

    pub(super) fn normalize_aggregate(
        &mut self,
        clause: SourceClause<'_>,
        role: ExprRole,
        mut aggregate: BoundMatchAggregateCall,
    ) -> Result<LoweredExpr> {
        if matches!(clause, SourceClause::PartitionBy | SourceClause::OrderBy) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} expression cannot contain aggregate '{}'",
                source_clause_name(clause),
                aggregate.name
            );
        }
        if matches!(
            role,
            ExprRole::AggregateArg
                | ExprRole::NavigationValue
                | ExprRole::NavigationDefault
                | ExprRole::FirstLastArg
        ) {
            return plan_err!(
                "MATCH_RECOGNIZE source {} expression cannot nest aggregate '{}' in {:?}",
                source_clause_name(clause),
                aggregate.name,
                role
            );
        }
        // Source adapters preserve exact registry keys for quoted names/aliases.
        let Some(udaf) = self.context.aggregate_udf(&aggregate.name) else {
            return plan_err!(
                "MATCH_RECOGNIZE source {} aggregate '{}' is not available in the planning context",
                source_clause_name(clause),
                aggregate.name
            );
        };
        if udaf.as_ref() == crate::functions::udaf::mr_first_offset_udaf().as_ref()
            || udaf.as_ref() == crate::functions::udaf::mr_last_offset_udaf().as_ref()
            || udaf.as_ref() == crate::functions::udaf::mr_prev_udaf().as_ref()
            || udaf.as_ref() == crate::functions::udaf::mr_next_udaf().as_ref()
        {
            return plan_err!(
                "MATCH_RECOGNIZE source {} aggregate '{}' must use a structured navigation expression",
                source_clause_name(clause),
                aggregate.name
            );
        }
        let is_builtin_count = udaf.as_ref()
            == datafusion::functions_aggregate::count::count_udaf().as_ref();
        if is_builtin_count
            && !aggregate.distinct
            && aggregate.wildcard_symbol.is_none()
            && (aggregate.args.is_empty()
                || matches!(
                    aggregate.args.as_slice(),
                    [BoundMatchExpr::Metadata(
                        MatchMetadataFunction::Classifier
                            | MatchMetadataFunction::MatchNumber
                            | MatchMetadataFunction::MatchSequenceNumber
                            | MatchMetadataFunction::Excluded
                    )]
                ))
        {
            // COUNT() and COUNT(*) both count rows. The literal gives FILTER
            // lowering an argument to wrap in CASE. SQL-visible metadata is
            // also non-null on accepted rows, so COUNT(metadata()) needs no history.
            aggregate.args = vec![BoundMatchExpr::Literal(ScalarValue::Int64(Some(1)))];
        }

        let mut out = LoweredExpr::new(lit(true));
        let mut args = Vec::new();
        let mut symbols = BTreeSet::new();
        if let Some(symbol) = &aggregate.wildcard_symbol {
            if !is_builtin_count {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} aggregate '{}({}.*)' is only supported for the built-in COUNT implementation",
                    source_clause_name(clause),
                    aggregate.name,
                    symbol
                );
            }
            if aggregate.distinct {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} aggregate 'COUNT(DISTINCT {}.*)' is not supported",
                    source_clause_name(clause),
                    symbol
                );
            }
            symbols.insert(symbol.clone());
            args.push(lit(1_i64));
        } else {
            for arg in aggregate.args {
                let lowered = self.lower_expr(clause, ExprRole::AggregateArg, arg)?;
                out.merge_offsets(&lowered);
                symbols.extend(lowered.symbols.iter().cloned());
                args.push(lowered.expr);
            }
        }
        if symbols.len() > 1 {
            return plan_err!(
                "MATCH_RECOGNIZE source {} aggregate '{}' cannot mix pattern symbols: {:?}",
                source_clause_name(clause),
                aggregate.name,
                symbols
            );
        }

        if is_builtin_count
            && matches!(self.rows_per_match, RowsPerMatch::AllRows(_))
            && matches!(
                clause,
                SourceClause::Measures | SourceClause::ExplicitOutput
            )
            && !aggregate.distinct
            && aggregate.wildcard_symbol.is_none()
            && symbols.is_empty()
            && aggregate.filter.is_none()
            && aggregate.order_by.is_empty()
            && aggregate.null_treatment.is_none()
            && matches!(args.as_slice(), [Expr::Literal(value, _)] if !value.is_null())
        {
            // Valid match paths have one consuming step per input row; anchors
            // add no step. The selected-row sequence counts those steps from one,
            // including excluded rows. The final measure projection runs after
            // navigation-buffer filtering, so this is the running constant count.
            // Empty and unmatched markers have no classifier and contribute zero.
            // Coalesce preserves COUNT's non-null result despite nullable metadata.
            return Ok(LoweredExpr::new(Expr::Case(Case::new(
                None,
                vec![(
                    Box::new(is_matched_expr()),
                    Box::new(coalesce(vec![
                        col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
                        lit(0_i64),
                    ])),
                )],
                Some(Box::new(lit(0_i64))),
            ))));
        }

        let filter = aggregate
            .filter
            .map(|filter| self.lower_expr(clause, ExprRole::AggregateArg, *filter))
            .transpose()?;
        if let Some(filter) = &filter {
            out.merge_offsets(filter);
            symbols.extend(filter.symbols.iter().cloned());
        }
        if symbols.len() > 1 {
            return plan_err!(
                "All arguments and filters for MATCH_RECOGNIZE source {} aggregate '{}' must reference the same pattern symbol, got {:?}",
                source_clause_name(clause),
                aggregate.name,
                symbols
            );
        }
        let mut order_by = aggregate
            .order_by
            .into_iter()
            .map(|sort| self.normalize_source_sort(clause, sort))
            .collect::<Result<Vec<_>>>()?;

        let mut filter_expr = filter.map(|filter| filter.expr);
        // Validate every user FILTER before folding can erase it or put it
        // inside a CASE whose condition accepts permissive Boolean casts.
        if let Some(filter) = &filter_expr {
            let filter_type = filter
                .clone()
                .rewrite(&mut TypeCoercionRewriter::new(
                    self.expression_schema.as_ref(),
                ))?
                .data
                .get_type(self.expression_schema.as_ref())?;
            if !matches!(filter_type, DataType::Boolean | DataType::Null) {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} aggregate '{}' FILTER must be Boolean, got {filter_type}",
                    source_clause_name(clause),
                    aggregate.name
                );
            }
        }
        if matches!(clause, SourceClause::Define { .. })
            && let Some(user_filter) = &filter_expr
            && fold_define_aggregate_filter(
                udaf.as_ref(),
                user_filter,
                &mut args,
                &mut order_by,
                self.expression_schema.as_ref(),
            )
        {
            filter_expr = None;
        }

        if let Some(symbol) = symbols.iter().next() {
            filter_expr = Some(and_optional_filter(
                filter_expr,
                classifier_mask_expr(symbol),
            ));
        } else if matches!(
            clause,
            SourceClause::Measures | SourceClause::ExplicitOutput
        ) {
            filter_expr = Some(and_optional_filter(filter_expr, is_matched_expr()));
        }

        // Selected-row aggregation and ALL ROWS window materialization guard
        // observable arguments behind this effective filter. Doing that at the
        // plan boundary lets a volatile filter be shared with its CASE guards.
        out.expr = if self.use_match_level_aggregate(clause) {
            Expr::AggregateFunction(AggregateFunction::new_udf(
                udaf,
                args,
                aggregate.distinct,
                filter_expr.map(Box::new),
                order_by,
                aggregate.null_treatment,
            ))
        } else {
            // In ALL ROWS PER MATCH, the lowered window runs directly in a
            // DataFusion WindowAggr whose ORDER BY defines the causal running
            // frame and must stay `__mr_match_sequence_number ASC`. DEFINE
            // aggregates are instead evaluated over the candidate prefix by
            // managed or Deferred execution, which applies aggregate-local
            // ORDER BY within that prefix.
            if !order_by.is_empty() && !matches!(clause, SourceClause::Define { .. }) {
                return plan_err!(
                    "MATCH_RECOGNIZE source {} aggregate '{}' ORDER BY is not supported with ALL ROWS PER MATCH",
                    source_clause_name(clause),
                    aggregate.name
                );
            }
            window_expr(
                WindowFunctionDefinition::AggregateUDF(udaf),
                WindowFunctionParams {
                    args,
                    partition_by: self.match_aware_partition_by(),
                    order_by: if order_by.is_empty() {
                        vec![sequence_sort_expr()]
                    } else {
                        order_by
                    },
                    window_frame: causal_window_frame(),
                    filter: filter_expr.map(Box::new),
                    distinct: aggregate.distinct,
                    null_treatment: aggregate.null_treatment,
                },
            )
        };
        out.symbols.clear();
        out.has_universal_rpv = false;
        out.has_row_metadata = false;
        Ok(out)
    }

    pub(super) fn normalize_source_sort(
        &mut self,
        clause: SourceClause<'_>,
        sort: BoundMatchExprSort,
    ) -> Result<SortExpr> {
        let lowered = self.lower_expr(clause, ExprRole::AggregateArg, *sort.expr)?;
        if !lowered.symbols.is_empty() {
            return plan_err!(
                "MATCH_RECOGNIZE source {} aggregate ORDER BY cannot contain pattern field references",
                source_clause_name(clause)
            );
        }
        Ok(SortExpr::new(lowered.expr, sort.asc, sort.nulls_first))
    }

    pub(super) fn apply_scalar_leaf_semantics(
        &mut self,
        clause: SourceClause<'_>,
        role: ExprRole,
        lowered: LoweredExpr,
    ) -> Result<LoweredExpr> {
        if matches!(role, ExprRole::RowLevel) && !lowered.symbols.is_empty() {
            return plan_err!(
                "MATCH_RECOGNIZE source {} expression cannot contain pattern field references",
                source_clause_name(clause)
            );
        }
        if matches!(
            role,
            ExprRole::AggregateArg
                | ExprRole::NavigationValue
                | ExprRole::NavigationDefault
                | ExprRole::FirstLastArg
        ) {
            return Ok(lowered);
        }
        if matches!(
            clause,
            SourceClause::Measures | SourceClause::ExplicitOutput
        ) && matches!(self.rows_per_match, RowsPerMatch::OneRow)
        {
            let filter = lowered
                .symbols
                .iter()
                .next()
                .map(|symbol| classifier_mask_expr(symbol))
                .unwrap_or_else(is_matched_expr);
            return self.scalar_last_value(lowered, filter);
        }
        if !lowered.symbols.is_empty()
            && matches!(
                clause,
                SourceClause::Define { .. }
                    | SourceClause::Measures
                    | SourceClause::ExplicitOutput
            )
        {
            let symbol = single_symbol(
                &lowered.symbols,
                source_clause_name(clause),
                "pattern field reference",
            )?;
            let expr = self.normalize_first_last(
                clause,
                NavigationKind::Last,
                BoundMatchExpr::PatternField(MatchPatternFieldRef {
                    symbol: symbol.expect("single_symbol returned Some"),
                    column: column_ref(&lowered.expr)?,
                }),
                None,
            )?;
            return Ok(expr);
        }
        if matches!(
            clause,
            SourceClause::Measures | SourceClause::ExplicitOutput
        ) && matches!(&lowered.expr, Expr::Column(column)
            if !is_reserved_internal_column_name(column.name()))
        {
            let (_, value_field) =
                lowered.expr.to_field(self.expression_schema.as_ref())?;
            if nullable_navigation_data_type(value_field.data_type())
                != *value_field.data_type()
            {
                return self.normalize_first_last(
                    clause,
                    NavigationKind::Last,
                    BoundMatchExpr::InputColumn(column_ref(&lowered.expr)?),
                    None,
                );
            }
            return Ok(LoweredExpr {
                expr: nullable_filtered_arg_preserving_metadata(
                    is_matched_expr(),
                    lowered.expr,
                    self.expression_schema.as_ref(),
                ),
                ..lowered
            });
        }
        Ok(lowered)
    }

    fn scalar_last_value(
        &self,
        lowered: LoweredExpr,
        filter: Expr,
    ) -> Result<LoweredExpr> {
        let (_, value_field) = lowered.expr.to_field(self.expression_schema.as_ref())?;
        let needs_nullable_ree = nullable_navigation_data_type(value_field.data_type())
            != *value_field.data_type();
        let (udaf, args) = if needs_nullable_ree {
            (
                NavigationKind::Last.matcher_udaf(),
                vec![lowered.expr, lit(0_u64)],
            )
        } else {
            (NavigationKind::Last.internal_udaf(), vec![lowered.expr])
        };
        let expr = Expr::AggregateFunction(AggregateFunction::new_udf(
            udaf,
            args,
            false,
            Some(Box::new(filter)),
            vec![sequence_sort_expr()],
            None,
        ));
        Ok(LoweredExpr {
            expr,
            symbols: BTreeSet::new(),
            has_universal_rpv: false,
            has_row_metadata: false,
            max_prev_offset: lowered.max_prev_offset,
            max_next_offset: lowered.max_next_offset,
        })
    }

    pub(super) fn use_match_level_aggregate(&self, clause: SourceClause<'_>) -> bool {
        matches!(
            clause,
            SourceClause::Measures | SourceClause::ExplicitOutput
        ) && matches!(self.rows_per_match, RowsPerMatch::OneRow)
    }

    fn match_aware_partition_by(&self) -> Vec<Expr> {
        let mut partition_by = self.partition_by.clone();
        partition_by.push(col(MatchMetadataColumn::MatchNumber.as_ref()));
        partition_by
    }

    fn rewrite_define_input_windows(&self, expr: Expr) -> Result<Expr> {
        let rewrite_partition = !self.source_partition_by.is_empty()
            && self.partition_by != self.source_partition_by;
        let rewrite_order =
            !self.source_order_by.is_empty() && self.order_by != self.source_order_by;
        if !rewrite_partition && !rewrite_order {
            return Ok(expr);
        }
        expr.transform_up(|node| match node {
            Expr::WindowFunction(mut window) => {
                let mut changed = false;
                if rewrite_partition
                    && window.params.partition_by == self.source_partition_by
                {
                    window.params.partition_by = self.partition_by.clone();
                    changed = true;
                }
                if rewrite_order && window.params.order_by == self.source_order_by {
                    window.params.order_by = self.order_by.clone();
                    changed = true;
                }
                Ok(if changed {
                    Transformed::yes(Expr::WindowFunction(window))
                } else {
                    Transformed::no(Expr::WindowFunction(window))
                })
            }
            other => Ok(Transformed::no(other)),
        })
        .data()
    }
}

fn drop_lowered_binary_expr(lowered: LoweredExpr) {
    if let Expr::BinaryExpr(BinaryExpr { left, right, .. }) = lowered.expr {
        let mut pending = vec![left, right];
        while let Some(expr) = pending.pop() {
            if let Expr::BinaryExpr(BinaryExpr { left, right, .. }) = *expr {
                pending.push(left);
                pending.push(right);
            }
        }
    }
}

fn native_match_edge_carrier_type(data_type: &DataType) -> Option<DataType> {
    use DataType::*;

    match data_type {
        Boolean => Some(Int8),
        Dictionary(_, value_type)
            if matches!(
                value_type.as_ref(),
                Int8 | Int16
                    | Int32
                    | Int64
                    | UInt8
                    | UInt16
                    | UInt32
                    | UInt64
                    | Float16
                    | Float32
                    | Float64
                    | Decimal32(_, _)
                    | Decimal64(_, _)
                    | Decimal128(_, _)
                    | Decimal256(_, _)
                    | Date32
                    | Date64
                    | Time32(datafusion::arrow::datatypes::TimeUnit::Second)
                    | Time32(datafusion::arrow::datatypes::TimeUnit::Millisecond)
                    | Time64(datafusion::arrow::datatypes::TimeUnit::Microsecond)
                    | Time64(datafusion::arrow::datatypes::TimeUnit::Nanosecond)
                    | Timestamp(_, _)
            ) =>
        {
            Some(value_type.as_ref().clone())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::source::{MatchNavigation, MatchPatternFieldRef};
    use datafusion::arrow::datatypes::{Field, Schema};

    #[test]
    fn byte_dictionary_edges_preserve_encoded_columns() -> Result<()> {
        for value_type in [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::Binary,
            DataType::LargeBinary,
            DataType::BinaryView,
        ] {
            let data_type =
                DataType::Dictionary(Box::new(DataType::UInt8), Box::new(value_type));
            let input_schema = DFSchema::try_from(Schema::new(vec![Field::new(
                "payload",
                data_type.clone(),
                false,
            )]))?;
            let pattern_symbols = BTreeSet::from(["A".to_string()]);
            let expression_schema = build_match_aware_schema(
                &Arc::new(input_schema.clone()),
                &pattern_symbols,
            )?;
            let mut context = datafusion::common::config::ConfigOptions::default();
            let mut lowerer = BoundExprLowerer {
                context: &mut context,
                input_schema: &input_schema,
                expression_schema,
                rows_per_match: RowsPerMatch::OneRow,
                pattern_symbols,
                source_partition_by: vec![],
                source_order_by: vec![],
                partition_by: vec![],
                order_by: vec![],
                current_row: CurrentRow::Disabled,
            };
            for first in [true, false] {
                let expr = Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
                    symbol: "A".into(),
                    column: Column::from_name("payload"),
                }));
                let navigation = if first {
                    MatchNavigation::First { expr, offset: None }
                } else {
                    MatchNavigation::Last { expr, offset: None }
                };
                let lowered = lowerer.lower_expr(
                    SourceClause::Measures,
                    ExprRole::Scalar,
                    BoundMatchExpr::Navigation(navigation),
                )?;
                let Expr::AggregateFunction(aggregate) = &lowered.expr else {
                    panic!("byte dictionary edges must not require carrier casts");
                };
                assert_eq!(aggregate.params.args, vec![col("payload")]);
                assert_eq!(lowered.expr.get_type(&input_schema)?, data_type);
                assert!(lowered.expr.nullable(&input_schema)?);
            }
        }
        assert_eq!(
            native_match_edge_carrier_type(&DataType::Boolean),
            Some(DataType::Int8)
        );
        assert_eq!(
            native_match_edge_carrier_type(&DataType::Dictionary(
                Box::new(DataType::UInt8),
                Box::new(DataType::Int64),
            )),
            Some(DataType::Int64)
        );
        Ok(())
    }
}
