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

//! Logical inputs for predicates evaluated from match history.

use std::collections::{BTreeSet, HashMap};
use std::str::FromStr;
use std::sync::Arc;

use crate::core::{
    MAX_VALID_MATCH_SEQUENCE_NUMBER, MIN_VALID_MATCH_SEQUENCE_NUMBER,
    MatchMetadataColumn, NavigationOffset, classifier_bits_col_name,
};
use crate::functions::navigation_common::{
    NavigationKind, nullable_navigation_data_type,
};
use crate::functions::udaf::mr_prev_udaf;
use datafusion::arrow::datatypes::{FieldRef, Schema};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    DFSchema, DFSchemaRef, DataFusionError, Result, ScalarValue, internal_err, plan_err,
};
use datafusion::logical_expr::WindowFrameBound::{CurrentRow, Following};
use datafusion::logical_expr::WindowFrameUnits::Rows;
use datafusion::logical_expr::WindowFunctionDefinition::{AggregateUDF, WindowUDF};
use datafusion::logical_expr::expr::Case;
use datafusion::logical_expr::expr_rewriter::normalize_col_with_schemas_and_ambiguity_check;
use datafusion::logical_expr::{Expr, ExprSchemable, WindowFrame, col, lit};

use crate::planning::logical::utils::build_match_aware_schema;
use crate::planning::logical::utils::causal_window_frame;
use crate::planning::logical::{
    LogicalMatchProgram, LogicalSymbolId, sequence_sort_expr, valid_match_row_expr,
};

/// Semantic owner of one field in the logical Deferred history schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeferredHistorySlotOwner {
    /// A field inherited from the matcher input at the given ordinal.
    Input {
        /// Zero-based field position in the matcher input schema.
        ordinal: usize,
    },
    /// A runtime-provided match metadata field.
    Metadata(MatchMetadataColumn),
    /// A runtime-provided classifier bit for one logical symbol.
    Classifier(LogicalSymbolId),
}

type HistoryOwner = DeferredHistorySlotOwner;

/// One normalized accumulator-backed operation shared by history predicates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredOperationSpec {
    result_field: FieldRef,
    expr: Expr,
}

impl DeferredOperationSpec {
    /// Return the normalized DataFusion result field.
    pub const fn result_field(&self) -> &FieldRef {
        &self.result_field
    }

    /// Return the normalized DataFusion window expression.
    pub const fn expr(&self) -> &Expr {
        &self.expr
    }
}

/// One Deferred predicate aligned with its logical symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredPredicateSpec {
    symbol_id: LogicalSymbolId,
    expr: Expr,
    operation_indices: Vec<usize>,
    extra_ordinals: Vec<usize>,
    max_lookahead_rows: NavigationOffset,
    max_lookbehind_rows: NavigationOffset,
}

impl DeferredPredicateSpec {
    /// Return the predicate's logical symbol identity.
    pub const fn symbol_id(&self) -> LogicalSymbolId {
        self.symbol_id
    }

    /// Operations demanded by this symbol, in shared operation-table order.
    pub fn operation_indices(&self) -> &[usize] {
        &self.operation_indices
    }

    /// History columns read directly by this symbol's predicate.
    pub fn extra_ordinals(&self) -> &[usize] {
        &self.extra_ordinals
    }

    /// Following rows needed by this symbol's operations only.
    pub const fn max_lookahead_rows(&self) -> NavigationOffset {
        self.max_lookahead_rows
    }

    /// Preceding rows needed by this symbol's operations only.
    pub const fn max_lookbehind_rows(&self) -> NavigationOffset {
        self.max_lookbehind_rows
    }

    /// Return the predicate expression rebased to operation outputs.
    pub const fn expr(&self) -> &Expr {
        &self.expr
    }
}

/// Checked logical inputs needed to compile the Deferred evaluator directly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredProgramSpec {
    history_schema: DFSchemaRef,
    history_owners: Vec<HistoryOwner>,
    predicate_input_schema: DFSchemaRef,
    operations: Vec<DeferredOperationSpec>,
    predicates: Vec<Option<DeferredPredicateSpec>>,
    max_lookahead_rows: NavigationOffset,
}

impl DeferredProgramSpec {
    /// Return the qualified logical schema supplied by match history.
    pub const fn history_schema(&self) -> &DFSchemaRef {
        &self.history_schema
    }

    /// Return history field owners in schema order.
    pub fn history_owners(&self) -> &[DeferredHistorySlotOwner] {
        &self.history_owners
    }

    /// Return the history-plus-operation schema used to bind predicates.
    pub const fn predicate_input_schema(&self) -> &DFSchemaRef {
        &self.predicate_input_schema
    }

    /// Return accumulator-backed operations in dense result-slot order.
    pub fn operations(&self) -> &[DeferredOperationSpec] {
        &self.operations
    }

    /// Return the dense predicate table aligned with logical symbol IDs.
    pub fn predicates(&self) -> &[Option<DeferredPredicateSpec>] {
        &self.predicates
    }

    /// Return the greatest number of following rows required by a Deferred operation.
    pub const fn max_lookahead_rows(&self) -> NavigationOffset {
        self.max_lookahead_rows
    }

    /// Return the greatest number of preceding rows required by a Deferred operation.
    #[cfg(test)]
    pub(crate) fn max_lookbehind_rows(&self) -> NavigationOffset {
        self.predicates
            .iter()
            .flatten()
            .map(DeferredPredicateSpec::max_lookbehind_rows)
            .max()
            .unwrap_or(NavigationOffset::ZERO)
    }

    /// Return whether Deferred evaluation owns a history-backed operation.
    pub fn has_history_operations(&self) -> bool {
        !self.operations.is_empty()
    }

    /// Return whether any Deferred operation reads rows after the current row.
    #[cfg(feature = "internal-bench")]
    pub const fn has_lookahead(&self) -> bool {
        !self.max_lookahead_rows.is_zero()
    }

    /// Return unique label and exclusion dependencies in dense predicate order.
    /// Same-range candidate histories share input rows, match number and sequence.
    /// Direct classifier nullness tests inspect that shared row structure, not
    /// label values; classifier-bit masks still depend on their logical symbols.
    pub fn predicate_history_dependencies(
        &self,
    ) -> Result<Vec<Vec<DeferredHistorySlotOwner>>> {
        let collect =
            |expr: &Expr,
             schema: &DFSchema,
             operations: &[Vec<DeferredHistorySlotOwner>]| {
                let mut dependencies = Vec::new();
                let mut add = |owner| {
                    if matches!(
                        owner,
                        HistoryOwner::Classifier(_)
                            | HistoryOwner::Metadata(
                                MatchMetadataColumn::Classifier
                                    | MatchMetadataColumn::Excluded
                            )
                    ) && !dependencies.contains(&owner)
                    {
                        dependencies.push(owner);
                    }
                };
                expr.apply(|node| {
                    if let Expr::IsNull(inner) | Expr::IsNotNull(inner) = node
                        && let Expr::Column(column) = inner.as_ref()
                        && self
                            .history_owners
                            .get(schema.index_of_column(column)?)
                            .is_some_and(|&owner| {
                                owner
                                    == HistoryOwner::Metadata(
                                        MatchMetadataColumn::Classifier,
                                    )
                            })
                    {
                        return Ok(TreeNodeRecursion::Jump);
                    }
                    if let Expr::Column(column) = node {
                        let index = schema.index_of_column(column)?;
                        if let Some(&owner) = self.history_owners.get(index) {
                            add(owner);
                        } else {
                            for &owner in &operations[index - self.history_owners.len()] {
                                add(owner);
                            }
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
                Ok(dependencies)
            };
        let operation_dependencies = self
            .operations
            .iter()
            .map(|operation| collect(operation.expr(), &self.history_schema, &[]))
            .collect::<Result<Vec<_>>>()?;
        self.predicates
            .iter()
            .map(|predicate| {
                let Some(predicate) = predicate else {
                    return Ok(Vec::new());
                };
                collect(
                    predicate.expr(),
                    &self.predicate_input_schema,
                    &operation_dependencies,
                )
            })
            .collect()
    }
}

pub(crate) fn is_dense<T>(items: &[T], id: impl Fn(&T) -> usize) -> bool {
    items.iter().enumerate().all(|(i, item)| id(item) == i)
}

fn internal(detail: impl Into<String>) -> DataFusionError {
    DataFusionError::Internal(detail.into())
}

fn literal_nonnegative_u64(expr: &Expr) -> Option<u64> {
    let Expr::Literal(value, _) = expr else {
        return None;
    };
    crate::planning::bound_expr_lowering::literal_nonnegative_u64(value)
}

fn compound_anchor(args: &[Expr]) -> Option<(bool, u64)> {
    let [
        _,
        _,
        _,
        _,
        Expr::Literal(ScalarValue::Boolean(Some(is_first)), _),
        lo,
    ] = args
    else {
        return None;
    };
    literal_nonnegative_u64(lo).map(|lo| (*is_first, lo))
}

fn effective_halo_offset(raw_offset: u64, args: &[Expr], is_prev: bool) -> u64 {
    match compound_anchor(args) {
        Some((is_first, lo)) if is_first == is_prev => raw_offset.saturating_sub(lo),
        _ => raw_offset,
    }
}

fn lookahead_frame(args: &[Expr], current_frame: &WindowFrame) -> WindowFrame {
    let raw_offset = match &current_frame.end_bound {
        Following(value) if !value.is_null() => {
            crate::planning::bound_expr_lowering::literal_nonnegative_u64(value)
        }
        _ => Some(args.get(1).and_then(literal_nonnegative_u64).unwrap_or(1)),
    };
    let Some(raw_offset) = raw_offset else {
        return WindowFrame::new_bounds(
            Rows,
            CurrentRow,
            current_frame.end_bound.clone(),
        );
    };
    let effective = effective_halo_offset(raw_offset, args, false);
    if effective == 0 {
        return causal_window_frame();
    }
    WindowFrame::new_bounds(
        Rows,
        CurrentRow,
        Following(ScalarValue::UInt64(Some(effective))),
    )
}

fn normalize_deferred_expr(expr: Expr) -> Result<Expr> {
    expr.transform(|expr| {
        let Expr::WindowFunction(mut window) = expr else {
            return Ok(Transformed::no(expr));
        };
        window.params.partition_by = vec![col(MatchMetadataColumn::PathId.as_ref())];
        // The worker replays the candidate prefix in sequence order. Keep only
        // ordering that the aggregate must apply within that prefix.
        if matches!(window.fun, WindowUDF(_))
            || window.params.order_by.as_slice() == [sequence_sort_expr()]
        {
            window.params.order_by.clear();
        }
        window.params.window_frame =
            if NavigationKind::from_window_definition(&window.fun)
                == Some(NavigationKind::Next)
            {
                lookahead_frame(&window.params.args, &window.params.window_frame)
            } else {
                causal_window_frame()
            };
        Ok(Transformed::yes(Expr::WindowFunction(window)))
    })
    .map(|transformed| transformed.data)
}

fn normalize_columns(expr: Expr, schema: &DFSchema) -> Result<Expr> {
    let schemas = [schema];
    normalize_col_with_schemas_and_ambiguity_check(expr, &[&schemas], &[])
}

fn build_history_schema(
    program: &LogicalMatchProgram,
    input_schema: &DFSchema,
) -> Result<(DFSchemaRef, Vec<HistoryOwner>)> {
    use DeferredHistorySlotOwner::{Classifier, Input, Metadata};

    let names: BTreeSet<_> = program.symbol_names().map(str::to_owned).collect();
    let generated = MatchMetadataColumn::all()
        .into_iter()
        .map(|column| (column.as_ref().to_string(), Metadata(column)))
        .chain(program.symbols().iter().map(|symbol| {
            (
                classifier_bits_col_name(symbol.name()),
                Classifier(symbol.id()),
            )
        }))
        .collect::<HashMap<_, _>>();
    let schema = build_match_aware_schema(&Arc::new(input_schema.clone()), &names)?;
    let slots = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            generated
                .get(field.name())
                .copied()
                .or((index < input_schema.fields().len())
                    .then_some(Input { ordinal: index }))
                .ok_or_else(|| internal("Deferred history has an unowned field"))
        })
        .collect::<Result<_>>()?;
    Ok((schema, slots))
}

fn predicate_input_schema(
    history_schema: &DFSchemaRef,
    operation_fields: &[FieldRef],
) -> Result<DFSchemaRef> {
    let operation_schema = DFSchema::try_from(Schema::new(operation_fields.to_vec()))?;
    Ok(Arc::new(history_schema.join(&operation_schema)?))
}

fn bind_window_results(
    expr: Expr,
    history_schema: &DFSchemaRef,
    shared_slots: &mut HashMap<Expr, usize>,
    operations: &mut Vec<DeferredOperationSpec>,
) -> Result<Expr> {
    expr.transform_down(|nested| {
        if !matches!(nested, Expr::WindowFunction(_)) {
            return Ok(Transformed::no(nested));
        }
        // Volatile windows with equal syntax are still separate evaluations.
        let shareable = !nested.is_volatile();
        let index = match (shareable, shared_slots.get(&nested)) {
            (true, Some(&index)) => index,
            _ => {
                let source = shareable.then(|| nested.clone());
                let normalized = normalize_columns(nested, history_schema.as_ref())?;
                let index = operations.len();
                operations.push(compile_operation(index, normalized, history_schema)?);
                if let Some(source) = source {
                    shared_slots.insert(source, index);
                }
                index
            }
        };
        Ok(Transformed::yes(col(operations[index]
            .result_field()
            .name())))
    })
    .map(|transformed| transformed.data)
}

fn compile_operation(
    index: usize,
    expr: Expr,
    schema: &DFSchemaRef,
) -> Result<DeferredOperationSpec> {
    let Expr::WindowFunction(mut window) = expr else {
        return plan_err!("MATCH_RECOGNIZE Deferred operation is not a window");
    };
    if matches!(window.fun, WindowUDF(_)) && window.params.filter.is_some() {
        return plan_err!("MATCH_RECOGNIZE Deferred WindowUDF FILTER is unsupported");
    }
    if let WindowUDF(source) = &window.fun {
        let Some(family) = NavigationKind::from_window_udf(source) else {
            return plan_err!(
                "MATCH_RECOGNIZE WindowUDF '{}' is unsupported",
                source.name()
            );
        };
        let package_edge =
            family.is_edge() && source.as_ref() == family.matcher_udwf().as_ref();
        let mut target_udaf = family.internal_udaf();
        if package_edge {
            match window.params.args.len() {
                1 => {}
                2 => window.params.filter = window.params.args.pop().map(Box::new),
                3 => {
                    window.params.filter = window.params.args.pop().map(Box::new);
                    target_udaf = family.matcher_udaf();
                }
                _ => {
                    return plan_err!(
                        "MATCH_RECOGNIZE Deferred {} expects a value, optional logical offset, and optional row mask",
                        source.name()
                    );
                }
            }
        } else if family.is_edge() && window.params.args.len() != 1 {
            return plan_err!(
                "MATCH_RECOGNIZE Deferred {} expects one value",
                source.name()
            );
        }
        if family.is_edge() && window.params.args.len() == 1 {
            // Native FIRST_VALUE/LAST_VALUE keep non-nullable REE value fields
            // and fail when 0 matched rows produce a NULL scalar.
            let arg_type = window.params.args[0].get_type(schema.as_ref())?;
            if nullable_navigation_data_type(&arg_type) != arg_type {
                window.params.args.push(lit(0_u64));
                target_udaf = family.matcher_udaf();
            }
        }
        window.fun = AggregateUDF(target_udaf);
    }
    if let AggregateUDF(udaf) = &window.fun
        && NavigationKind::from_aggregate_udf(udaf).is_some_and(NavigationKind::is_shift)
        && matches!(window.params.args.len(), 4 | 6)
        && literal_nonnegative_u64(&window.params.args[1]) == Some(0)
        && !matches!(
            &window.params.args[3],
            Expr::Literal(ScalarValue::Boolean(Some(true)), _)
        )
    {
        // Zero-offset PREV/NEXT only reads an anchor row, so filtering by the
        // anchor mask prevents evaluating fallible or volatile inputs on
        // non-anchor candidate rows.
        let anchor = window.params.args[3].clone();
        let filter = match window.params.filter.take() {
            None => Box::new(anchor),
            Some(existing) if *existing == anchor && !existing.is_volatile() => existing,
            Some(existing) => Box::new(Expr::Case(Case::new(
                None,
                vec![(existing, Box::new(anchor))],
                Some(Box::new(lit(false))),
            ))),
        };
        window.params.filter = Some(filter);
    }
    // Display names can omit casts. Give each operation its own result name,
    // avoiding even qualified history fields when predicates bind the name.
    let mut result_name = format!("__mr_deferred_result_{index}");
    while schema
        .fields()
        .iter()
        .any(|field| field.name() == &result_name)
    {
        result_name.push('_');
    }
    let result_field = Expr::WindowFunction(window.clone())
        .alias(result_name)
        .to_field(schema.as_ref())?
        .1;
    Ok(DeferredOperationSpec {
        result_field,
        expr: Expr::WindowFunction(window),
    })
}

fn compact_history(
    history_schema: &DFSchemaRef,
    history_owners: &mut Vec<HistoryOwner>,
    predicate_input_schema: &DFSchemaRef,
    operations: &[DeferredOperationSpec],
    predicates: &[Option<DeferredPredicateSpec>],
) -> Result<DFSchemaRef> {
    let predicate_columns = predicates
        .iter()
        .flatten()
        .flat_map(|predicate| predicate.expr().column_refs())
        .map(|column| predicate_input_schema.index_of_column(column))
        .collect::<Result<BTreeSet<_>>>()?;
    let mut required = predicate_columns
        .iter()
        .copied()
        .filter(|&index| index < history_owners.len())
        .collect::<BTreeSet<_>>();
    // The runtime identifies a real path row independently of predicate inputs.
    required.extend(
        history_owners
            .iter()
            .enumerate()
            .filter_map(|(index, owner)| {
                (*owner == HistoryOwner::Metadata(MatchMetadataColumn::PathId))
                    .then_some(index)
            }),
    );
    for operation in operations {
        for column in operation.expr().column_refs() {
            required.insert(history_schema.index_of_column(column)?);
        }
    }

    // Expressions have already been qualified against the full schema. The
    // compact schema keeps each referenced field's name and qualifier.
    let mut qualified_fields = Vec::with_capacity(required.len());
    let mut compact_owners = Vec::with_capacity(required.len());
    for source in required {
        let (qualifier, field) = history_schema.qualified_field(source);
        qualified_fields.push((qualifier.cloned(), Arc::clone(field)));
        compact_owners.push(history_owners[source]);
    }
    *history_owners = compact_owners;
    let schema = Arc::new(DFSchema::new_with_metadata(
        qualified_fields,
        history_schema.metadata().clone(),
    )?);
    Ok(schema)
}

fn operation_lookahead_rows(
    operation: &DeferredOperationSpec,
) -> Result<NavigationOffset> {
    let Expr::WindowFunction(window) = operation.expr() else {
        return Ok(NavigationOffset::ZERO);
    };
    let Following(offset) = &window.params.window_frame.end_bound else {
        return Ok(NavigationOffset::ZERO);
    };
    let offset = crate::planning::bound_expr_lowering::literal_nonnegative_u64(offset)
        .ok_or_else(|| {
            internal("Deferred lookahead frame does not have a finite nonnegative offset")
        })?;
    NavigationOffset::try_from_u64(offset).ok_or_else(|| {
        DataFusionError::Plan(format!(
            "MATCH_RECOGNIZE lookahead offset {offset} cannot be represented on this execution platform"
        ))
    })
}

fn expr_references_row_scoped_metadata(expr: &Expr) -> bool {
    expr.exists(|node| {
        let Expr::Column(column) = node else {
            return Ok(false);
        };
        Ok(matches!(
            MatchMetadataColumn::from_str(&column.name),
            Ok(MatchMetadataColumn::Classifier
                | MatchMetadataColumn::MatchSequenceNumber
                | MatchMetadataColumn::Excluded)
        ))
    })
    .unwrap_or(false)
}

fn operation_lookbehind_rows(
    operation: &DeferredOperationSpec,
) -> Result<NavigationOffset> {
    let Expr::WindowFunction(window) = operation.expr() else {
        return Ok(NavigationOffset::ZERO);
    };
    let AggregateUDF(udaf) = &window.fun else {
        return Ok(NavigationOffset::ZERO);
    };
    if udaf.as_ref() != mr_prev_udaf().as_ref()
        || window
            .params
            .args
            .first()
            .is_some_and(expr_references_row_scoped_metadata)
    {
        return Ok(NavigationOffset::ZERO);
    }
    let raw_offset = match window.params.args.get(1) {
        Some(Expr::Literal(value, _)) if value.is_null() => 1,
        Some(arg) => literal_nonnegative_u64(arg).ok_or_else(|| {
            internal(
                "Deferred lookbehind operation does not have a finite nonnegative offset",
            )
        })?,
        None => 1,
    };
    let offset = effective_halo_offset(raw_offset, &window.params.args, true);
    NavigationOffset::try_from_u64(offset).ok_or_else(|| {
        DataFusionError::Plan(format!(
            "MATCH_RECOGNIZE lookbehind offset {offset} cannot be represented on this execution platform"
        ))
    })
}

fn protect_causal_operations_from_halo(
    operations: &mut [DeferredOperationSpec],
    operation_halos: &[(NavigationOffset, NavigationOffset)],
    max_lookahead_rows: NavigationOffset,
    max_lookbehind_rows: NavigationOffset,
) -> Result<()> {
    debug_assert_eq!(operations.len(), operation_halos.len());
    if max_lookahead_rows.is_zero() && max_lookbehind_rows.is_zero() {
        return Ok(());
    }

    let seq = || col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
    for (operation, &(op_lookahead, op_lookbehind)) in
        operations.iter_mut().zip(operation_halos)
    {
        let (lower, upper) = match (!op_lookahead.is_zero(), !op_lookbehind.is_zero()) {
            (false, false) => (Some(valid_match_row_expr()), None),
            (false, true) => (
                if max_lookbehind_rows > op_lookbehind {
                    i64::try_from(op_lookbehind.as_usize())
                        .ok()
                        .and_then(i64::checked_neg)
                        .map(|min| seq().gt_eq(lit(min)))
                } else {
                    None
                },
                (!max_lookahead_rows.is_zero())
                    .then(|| seq().lt_eq(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER))),
            ),
            (true, false) => (
                (!max_lookbehind_rows.is_zero())
                    .then(|| seq().gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER))),
                if max_lookahead_rows > op_lookahead {
                    i64::try_from(op_lookahead.as_usize())
                        .ok()
                        .and_then(|d| MAX_VALID_MATCH_SEQUENCE_NUMBER.checked_add(d))
                        .map(|max| seq().lt_eq(lit(max)))
                } else {
                    None
                },
            ),
            (true, true) => (None, None),
        };
        let guard = match (lower, upper) {
            (Some(lower), Some(upper)) => lower.and(upper),
            (Some(bound), None) | (None, Some(bound)) => bound,
            (None, None) => continue,
        };
        let Expr::WindowFunction(window) = &mut operation.expr else {
            return internal_err!("Deferred operation is not a normalized window");
        };
        // Guard existing filters with searched CASE instead of eager AND so
        // halo rows outside the operation's allowed range never evaluate
        // fallible or volatile FILTER predicates.
        let filter = match window.params.filter.take() {
            None => Box::new(guard),
            Some(existing) if *existing == guard => existing,
            Some(existing) => Box::new(Expr::Case(Case::new(
                None,
                vec![(Box::new(guard), existing)],
                Some(Box::new(lit(false))),
            ))),
        };
        window.params.filter = Some(filter);
    }
    Ok(())
}

pub(crate) fn compile_deferred_program(
    program: &LogicalMatchProgram,
    input_schema: &DFSchema,
) -> Result<Option<DeferredProgramSpec>> {
    let mut defines = Vec::new();
    for symbol in program.symbols() {
        if let Some(expr) = symbol.predicate().deferred_expr() {
            defines.push((
                symbol.id(),
                symbol.name().to_string(),
                normalize_deferred_expr(expr.clone())?,
            ));
        }
    }
    if defines.is_empty() {
        return Ok(None);
    }
    defines.sort_by(|(_, left, _), (_, right, _)| left.cmp(right));
    let (full_history_schema, mut history_owners) =
        build_history_schema(program, input_schema)?;
    let mut operations = Vec::new();
    let mut shared_slots = HashMap::new();
    let defines = defines
        .into_iter()
        .map(|(id, name, expr)| {
            let expr = bind_window_results(
                expr,
                &full_history_schema,
                &mut shared_slots,
                &mut operations,
            )?;
            Ok((id, name, expr))
        })
        .collect::<Result<Vec<_>>>()?;
    let fields = operations
        .iter()
        .map(|op| Arc::clone(op.result_field()))
        .collect::<Vec<_>>();
    let full_predicate_input_schema =
        predicate_input_schema(&full_history_schema, &fields)?;
    let mut predicates = vec![None; program.symbols().len()];
    for (symbol_id, symbol_name, define) in defines {
        let expr = normalize_columns(define, full_predicate_input_schema.as_ref())
            .map_err(|error| {
                DataFusionError::Plan(format!(
                    "MATCH_RECOGNIZE Deferred DEFINE {symbol_name:?} ({symbol_id:?}): {error}"
                ))
            })?;
        expr.to_field(full_predicate_input_schema.as_ref())?;
        predicates[symbol_id.index()] = Some(DeferredPredicateSpec {
            symbol_id,
            expr,
            operation_indices: Vec::new(),
            extra_ordinals: Vec::new(),
            max_lookahead_rows: NavigationOffset::ZERO,
            max_lookbehind_rows: NavigationOffset::ZERO,
        });
    }
    let operation_halos = operations
        .iter()
        .map(|operation| {
            Ok((
                operation_lookahead_rows(operation)?,
                operation_lookbehind_rows(operation)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let (max_lookahead_rows, max_lookbehind_rows) = operation_halos.iter().fold(
        (NavigationOffset::ZERO, NavigationOffset::ZERO),
        |(max_la, max_lb), &(op_la, op_lb)| (max_la.max(op_la), max_lb.max(op_lb)),
    );
    protect_causal_operations_from_halo(
        &mut operations,
        &operation_halos,
        max_lookahead_rows,
        max_lookbehind_rows,
    )?;
    let history_schema = compact_history(
        &full_history_schema,
        &mut history_owners,
        &full_predicate_input_schema,
        &operations,
        &predicates,
    )?;
    let predicate_input_schema = predicate_input_schema(&history_schema, &fields)?;
    for predicate in predicates.iter_mut().flatten() {
        let referenced = predicate
            .expr
            .column_refs()
            .into_iter()
            .map(|column| predicate_input_schema.index_of_column(column))
            .collect::<Result<BTreeSet<_>>>()?;
        for index in referenced {
            if index < history_owners.len() {
                predicate.extra_ordinals.push(index);
            } else {
                let operation = index - history_owners.len();
                let (op_la, op_lb) = operation_halos[operation];
                predicate.operation_indices.push(operation);
                predicate.max_lookahead_rows = predicate.max_lookahead_rows.max(op_la);
                predicate.max_lookbehind_rows = predicate.max_lookbehind_rows.max(op_lb);
            }
        }
    }
    Ok(Some(DeferredProgramSpec {
        history_schema,
        history_owners,
        predicate_input_schema,
        operations,
        predicates,
        max_lookahead_rows,
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::core::{
        AfterMatchSkip, MatchRecognizeOutputSpec, Pattern, RowsPerMatch, Symbol,
    };
    use crate::functions::udaf::mr_next_udaf;
    use datafusion::arrow::datatypes::{DataType, Field, Metadata, Schema};
    use datafusion::common::{Column, TableReference};
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::expr::WindowFunction;
    use datafusion::logical_expr::{Expr, lit};

    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
    };
    use crate::planning::symbol_relationships::SymbolRelationships;

    use super::*;

    fn program_input(
        pattern: Pattern,
        symbols: Vec<LogicalSymbolInput>,
    ) -> LogicalMatchProgramInput {
        LogicalMatchProgramInput {
            partition_by: vec![],
            order_by: vec![],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern,
            symbols,
            match_aware: crate::planning::logical::ExecutableMatchProgramInput::new(
                vec![],
                vec![],
            ),
            output: LogicalMatchOutput::rows(
                RowsPerMatch::OneRow,
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
            ),
            symbol_relationships: SymbolRelationships::default(),
        }
    }

    #[test]
    fn unsupported_windows_fail_in_lexical_symbol_order() -> Result<()> {
        use datafusion::functions_window::rank::{dense_rank_udwf, rank_udwf};

        let symbol = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
        let predicate = |udwf: Arc<datafusion::logical_expr::WindowUDF>| {
            udwf.call(vec![]).gt(lit(0_u64))
        };
        let program = LogicalMatchProgram::try_new(program_input(
            Pattern::Concat(vec![symbol("Z"), symbol("A")]),
            vec![
                LogicalSymbolInput::deferred("Z", predicate(dense_rank_udwf())),
                LogicalSymbolInput::deferred("A", predicate(rank_udwf())),
            ],
        ))?;
        let error = compile_deferred_program(&program, &DFSchema::empty())
            .expect_err("unsupported Deferred WindowUDF should fail");
        let DataFusionError::Plan(detail) = error else {
            panic!("unsupported Deferred WindowUDF should be a planning error")
        };
        assert_eq!(detail, "MATCH_RECOGNIZE WindowUDF 'rank' is unsupported");
        Ok(())
    }

    #[test]
    fn operation_results_distinguish_casts_and_avoid_history_names() -> Result<()> {
        let qualifier = TableReference::bare("events");
        let schema = Arc::new(DFSchema::new_with_metadata(
            ["value", "__mr_deferred_result_0", "__mr_deferred_result_0_"]
                .into_iter()
                .map(|name| {
                    (
                        Some(qualifier.clone()),
                        Arc::new(Field::new(name, DataType::Utf8, true)),
                    )
                })
                .collect(),
            HashMap::new(),
        )?);
        let value = Expr::Column(Column::new(Some(qualifier), "value"));
        let last = |value| {
            Expr::WindowFunction(Box::new(WindowFunction::new(
                WindowUDF(crate::functions::udwf::mr_last_udwf()),
                vec![value],
            )))
        };
        let plain = last(value.clone());
        let cast = last(Expr::Cast(datafusion::logical_expr::expr::Cast::new(
            Box::new(value.clone()),
            DataType::Int64,
        )));
        assert_eq!(
            plain.schema_name().to_string(),
            cast.schema_name().to_string()
        );

        for (index, expr, name, data_type) in [
            (0, cast, "__mr_deferred_result_0__", DataType::Int64),
            (1, plain, "__mr_deferred_result_1", DataType::Utf8),
        ] {
            let operation = compile_operation(index, expr, &schema)?;
            let field = operation.result_field();
            assert_eq!(field.name(), name);
            assert_eq!(field.data_type(), &data_type);
            assert_eq!(operation.expr().column_refs(), value.column_refs());
        }
        Ok(())
    }

    #[test]
    fn equal_deferred_windows_share_a_result_only_when_nonvolatile() -> Result<()> {
        use datafusion::logical_expr::when;

        let input = DFSchema::try_from(Schema::new(vec![Field::new(
            "value",
            DataType::Float64,
            false,
        )]))?;
        let classifier = col(MatchMetadataColumn::Classifier.as_ref());
        for (value, slots) in [
            (col("value"), 1),
            (datafusion::functions::math::random().call(vec![]), 2),
        ] {
            let argument =
                when(classifier.clone().eq(lit("A")), value).otherwise(lit(0.0))?;
            let sum = Expr::WindowFunction(Box::new(WindowFunction::new(
                AggregateUDF(sum_udaf()),
                vec![argument],
            )));
            let program = LogicalMatchProgram::try_new(program_input(
                Pattern::Symbol(Symbol::Named("A".into())),
                vec![LogicalSymbolInput::deferred("A", sum.clone().gt(sum))],
            ))?;

            let spec = compile_deferred_program(&program, &input)?.unwrap();
            let operations = spec.operations();
            assert_eq!(operations.len(), slots);
            let predicate = spec.predicates()[0].as_ref().unwrap().expr();
            let Expr::BinaryExpr(comparison) = predicate else {
                panic!("expected a comparison, got {predicate:?}");
            };
            assert_eq!(
                comparison.left.as_ref(),
                &col(operations[0].result_field().name())
            );
            assert_eq!(
                comparison.right.as_ref(),
                &col(operations[slots - 1].result_field().name())
            );
        }
        Ok(())
    }

    #[test]
    fn deferred_match_edges_become_native_filtered_aggregates() -> Result<()> {
        let metadata = Metadata::new().with("source", "value");
        let schema = Arc::new(DFSchema::try_from(Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int64, true).with_metadata(metadata.clone()),
            Field::new("mask", DataType::Boolean, true),
        ])))?);
        for (package_window, native_window, aggregate) in [
            (
                crate::functions::udwf::mr_first_udwf(),
                datafusion::functions_window::nth_value::first_value_udwf(),
                datafusion::functions_aggregate::first_last::first_value_udaf(),
            ),
            (
                crate::functions::udwf::mr_last_udwf(),
                datafusion::functions_window::nth_value::last_value_udwf(),
                datafusion::functions_aggregate::first_last::last_value_udaf(),
            ),
        ] {
            let expr = Expr::WindowFunction(Box::new(WindowFunction::new(
                WindowUDF(package_window.clone()),
                vec![col("value"), col("mask")],
            )));
            let operation = compile_operation(0, expr, &schema)?;
            let field = operation.result_field();
            let Expr::WindowFunction(window) = operation.expr() else {
                panic!("deferred edge must remain a window operation");
            };
            assert!(matches!(
                &window.fun,
                AggregateUDF(actual) if actual.as_ref() == aggregate.as_ref()
            ));
            assert_eq!(window.params.args, vec![col("value")]);
            assert_eq!(window.params.filter.as_deref(), Some(&col("mask")));
            assert_eq!(field.metadata(), &metadata);

            let expr = Expr::WindowFunction(Box::new(WindowFunction::new(
                WindowUDF(package_window),
                vec![col("value")],
            )));
            let operation = compile_operation(0, expr, &schema)?;
            let Expr::WindowFunction(window) = operation.expr() else {
                panic!("unmasked deferred edge must remain a window operation");
            };
            assert_eq!(window.params.args, vec![col("value")]);
            assert_eq!(window.params.filter, None);

            let expr = Expr::WindowFunction(Box::new(WindowFunction::new(
                WindowUDF(native_window),
                vec![col("value")],
            )));
            let operation = compile_operation(0, expr, &schema)?;
            let field = operation.result_field();
            let Expr::WindowFunction(window) = operation.expr() else {
                panic!("native deferred edge must remain a window operation");
            };
            assert!(matches!(
                &window.fun,
                AggregateUDF(actual) if actual.as_ref() == aggregate.as_ref()
            ));
            assert_eq!(window.params.args, vec![col("value")]);
            assert_eq!(window.params.filter, None);
            assert_eq!(field.metadata(), &metadata);
        }
        Ok(())
    }

    #[test]
    fn deferred_logical_offset_edges_compile_to_offset_aggregates() -> Result<()> {
        let metadata = Metadata::new().with("source", "value");
        let schema = Arc::new(DFSchema::try_from(Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int64, true).with_metadata(metadata.clone()),
            Field::new("mask", DataType::Boolean, true),
        ])))?);
        for (package_window, offset_aggregate) in [
            (
                crate::functions::udwf::mr_first_udwf(),
                crate::functions::udaf::mr_first_offset_udaf(),
            ),
            (
                crate::functions::udwf::mr_last_udwf(),
                crate::functions::udaf::mr_last_offset_udaf(),
            ),
        ] {
            let expr = Expr::WindowFunction(Box::new(WindowFunction::new(
                WindowUDF(package_window),
                vec![col("value"), lit(2_u64), col("mask")],
            )));
            let operation = compile_operation(0, expr, &schema)?;
            let Expr::WindowFunction(window) = operation.expr() else {
                panic!("deferred logical-offset edge must remain a window operation");
            };
            assert!(matches!(
                &window.fun,
                AggregateUDF(actual) if actual.as_ref() == offset_aggregate.as_ref()
            ));
            assert_eq!(window.params.args, vec![col("value"), lit(2_u64)]);
            assert_eq!(window.params.filter.as_deref(), Some(&col("mask")));
            assert_eq!(operation.result_field().metadata(), &metadata);
        }
        Ok(())
    }

    #[test]
    fn deferred_non_nullable_ree_edges_compile_to_offset_aggregates() -> Result<()> {
        use crate::functions::udaf::{mr_first_offset_udaf, mr_last_offset_udaf};
        use crate::functions::udwf::{mr_first_udwf, mr_last_udwf};
        use datafusion::functions_window::nth_value::{
            first_value_udwf, last_value_udwf,
        };

        let metadata = Metadata::new().with("source", "ree");
        let ree = DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int16, false)),
            Arc::new(Field::new("values", DataType::Int64, false)),
        );
        let expected_type = nullable_navigation_data_type(&ree);
        let schema = Arc::new(DFSchema::try_from(Arc::new(Schema::new(vec![
            Field::new("ree", ree, false).with_metadata(metadata.clone()),
            Field::new("mask", DataType::Boolean, true),
        ])))?);
        let (r, m) = (col("ree"), col("mask"));
        for (pkg, native, offset_agg) in [
            (mr_first_udwf(), first_value_udwf(), mr_first_offset_udaf()),
            (mr_last_udwf(), last_value_udwf(), mr_last_offset_udaf()),
        ] {
            for (udwf, args, want_args, want_filter) in [
                (
                    pkg.clone(),
                    vec![r.clone(), m.clone()],
                    vec![r.clone(), lit(0_u64)],
                    Some(&m),
                ),
                (
                    pkg.clone(),
                    vec![r.clone()],
                    vec![r.clone(), lit(0_u64)],
                    None,
                ),
                (native, vec![r.clone()], vec![r.clone(), lit(0_u64)], None),
                (
                    pkg,
                    vec![r.clone(), lit(2_u64), m.clone()],
                    vec![r.clone(), lit(2_u64)],
                    Some(&m),
                ),
            ] {
                let expr = Expr::WindowFunction(Box::new(WindowFunction::new(
                    WindowUDF(udwf),
                    args,
                )));
                let op = compile_operation(0, expr, &schema)?;
                let Expr::WindowFunction(w) = op.expr() else {
                    panic!("deferred REE edge must remain a window operation");
                };
                assert!(
                    matches!(&w.fun, AggregateUDF(a) if a.as_ref() == offset_agg.as_ref())
                );
                assert_eq!(w.params.args, want_args);
                assert_eq!(w.params.filter.as_deref(), want_filter);
                assert_eq!(op.result_field().data_type(), &expected_type);
                assert!(op.result_field().is_nullable());
                assert_eq!(op.result_field().metadata(), &metadata);
            }
        }
        Ok(())
    }

    #[test]
    fn compacted_history_keeps_only_qualified_dependencies_and_runtime_identity()
    -> Result<()> {
        let qualifier = TableReference::bare("events");
        let input_schema = DFSchema::new_with_metadata(
            ["used", "unused_text", "unused_flag"]
                .into_iter()
                .zip([DataType::Int64, DataType::Utf8, DataType::Boolean])
                .map(|(name, data_type)| {
                    (
                        Some(qualifier.clone()),
                        Arc::new(Field::new(name, data_type, true)),
                    )
                })
                .collect(),
            HashMap::new(),
        )?;
        let used = Expr::Column(Column::new(Some(qualifier.clone()), "used"));
        let aggregate = Expr::WindowFunction(Box::new(WindowFunction::new(
            AggregateUDF(sum_udaf()),
            vec![used],
        )));
        let predicate = aggregate
            .gt(lit(0_i64))
            .and(col(MatchMetadataColumn::MatchNumber.as_ref()).gt(lit(0_i64)));
        let program = LogicalMatchProgram::try_new(program_input(
            Pattern::Symbol(Symbol::Named("A".into())),
            vec![LogicalSymbolInput::deferred("A", predicate)],
        ))?;

        let spec = compile_deferred_program(&program, &input_schema)?
            .expect("deferred symbol must produce a validated Deferred program");
        assert_eq!(
            spec.history_owners(),
            &[
                DeferredHistorySlotOwner::Input { ordinal: 0 },
                DeferredHistorySlotOwner::Metadata(MatchMetadataColumn::MatchNumber),
                DeferredHistorySlotOwner::Metadata(MatchMetadataColumn::PathId),
            ]
        );
        assert_eq!(spec.history_schema().fields().len(), 3);
        assert_eq!(spec.history_schema().qualified_field(0).0, Some(&qualifier));
        assert!(
            spec.history_schema()
                .iter()
                .skip(1)
                .all(|(qualifier, _)| qualifier.is_none())
        );
        assert_eq!(
            spec.predicates()[0]
                .as_ref()
                .unwrap()
                .extra_ordinals()
                .iter()
                .map(|&slot| spec.history_owners()[slot])
                .collect::<Vec<_>>(),
            vec![DeferredHistorySlotOwner::Metadata(
                MatchMetadataColumn::MatchNumber
            )]
        );
        Ok(())
    }

    #[test]
    fn predicate_dependencies_follow_history_values_and_operation_masks() -> Result<()> {
        let input_schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            true,
        )]))?;
        let classifier = col(MatchMetadataColumn::Classifier.as_ref());
        let classifier_owner = HistoryOwner::Metadata(MatchMetadataColumn::Classifier);
        let count = |value| {
            Expr::WindowFunction(Box::new(WindowFunction::new(
                AggregateUDF(datafusion::functions_aggregate::count::count_udaf()),
                vec![value],
            )))
            .gt(lit(0_i64))
        };
        let first = |mask| {
            Expr::WindowFunction(Box::new(WindowFunction::new(
                WindowUDF(crate::functions::udwf::mr_first_udwf()),
                vec![col("value"), mask],
            )))
            .gt(lit(0_i64))
        };
        let mut own_symbol_sum =
            WindowFunction::new(AggregateUDF(sum_udaf()), vec![col("value")]);
        own_symbol_sum.params.filter = Some(Box::new(col(classifier_bits_col_name("A"))));
        for (predicate, dependencies) in [
            (classifier.clone().is_null(), vec![]),
            (classifier.clone().is_not_null(), vec![]),
            (
                classifier
                    .clone()
                    .is_null()
                    .or(classifier.clone().eq(lit("A"))),
                vec![classifier_owner],
            ),
            (
                count(classifier.clone()).and(classifier.clone().eq(lit("A"))),
                vec![classifier_owner],
            ),
            (
                classifier.clone().eq(lit("A")).is_null(),
                vec![classifier_owner],
            ),
            (
                col(MatchMetadataColumn::Excluded.as_ref()),
                vec![HistoryOwner::Metadata(MatchMetadataColumn::Excluded)],
            ),
            (first(classifier.clone().is_not_null()), vec![]),
            (
                first(
                    col(classifier_bits_col_name("B"))
                        .and(classifier.clone().is_not_null()),
                ),
                vec![HistoryOwner::Classifier(LogicalSymbolId::for_test(0))],
            ),
            (
                Expr::WindowFunction(Box::new(own_symbol_sum)).gt(lit(0_i64)),
                vec![HistoryOwner::Classifier(LogicalSymbolId::for_test(1))],
            ),
            (
                count(col(MatchMetadataColumn::MatchSequenceNumber.as_ref()))
                    .and(col(MatchMetadataColumn::MatchNumber.as_ref()).gt(lit(0_i64)))
                    .and(col(MatchMetadataColumn::PathId.as_ref()).gt(lit(0_i64))),
                vec![],
            ),
            (count(col("value")), vec![]),
        ] {
            let program = LogicalMatchProgram::try_new(program_input(
                Pattern::Concat(vec![
                    Pattern::Symbol(Symbol::Named("B".into())),
                    Pattern::Symbol(Symbol::Named("A".into())),
                ]),
                vec![
                    LogicalSymbolInput::static_("B", lit(true)),
                    LogicalSymbolInput::deferred("A", predicate),
                ],
            ))?;
            let spec = compile_deferred_program(&program, &input_schema)?.unwrap();
            assert_eq!(
                spec.predicate_history_dependencies()?,
                vec![vec![], dependencies]
            );
        }
        Ok(())
    }

    #[test]
    fn lookahead_protection_short_circuits_existing_filters_with_case() -> Result<()> {
        let input_schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "x",
            DataType::Int64,
            true,
        )]))?;
        let path_row = valid_match_row_expr();
        let fallible_filter = (lit(1_i64) / col("x")).gt(lit(0_i64));

        let mut filtered_agg = WindowFunction::new(
            AggregateUDF(datafusion::functions_aggregate::array_agg::array_agg_udaf()),
            vec![col("x")],
        );
        filtered_agg.params.filter = Some(Box::new(fallible_filter.clone()));

        let path_row_edge = WindowFunction::new(
            WindowUDF(crate::functions::udwf::mr_first_udwf()),
            vec![col("x"), path_row.clone()],
        );

        let unfiltered_sum =
            WindowFunction::new(AggregateUDF(sum_udaf()), vec![col("x")]);

        let next = WindowFunction::new(
            AggregateUDF(mr_next_udaf()),
            vec![col("x"), lit(1_u64), lit(0_i64), path_row.clone()],
        );

        let predicate = Expr::WindowFunction(Box::new(filtered_agg))
            .is_not_null()
            .and(Expr::WindowFunction(Box::new(path_row_edge)).gt(lit(0_i64)))
            .and(Expr::WindowFunction(Box::new(unfiltered_sum)).gt(lit(0_i64)))
            .and(Expr::WindowFunction(Box::new(next)).gt(lit(0_i64)));

        let program = LogicalMatchProgram::try_new(program_input(
            Pattern::Symbol(Symbol::Named("A".into())),
            vec![LogicalSymbolInput::deferred("A", predicate)],
        ))?;
        let spec = compile_deferred_program(&program, &input_schema)?
            .expect("deferred symbol must compile");
        assert_eq!(spec.max_lookahead_rows(), NavigationOffset::ONE);
        assert_eq!(spec.operations().len(), 4);
        assert!(
            !spec
                .history_owners()
                .contains(&HistoryOwner::Metadata(MatchMetadataColumn::Classifier))
        );

        let filters: Vec<Option<&Expr>> = spec
            .operations()
            .iter()
            .map(|operation| {
                let Expr::WindowFunction(window) = operation.expr() else {
                    panic!("expected window operation, got {:?}", operation.expr());
                };
                window.params.filter.as_deref()
            })
            .collect();

        // 1. Existing non-path_row FILTER is guarded with searched CASE, not eager AND.
        let expected_case = Expr::Case(Case::new(
            None,
            vec![(Box::new(path_row.clone()), Box::new(fallible_filter))],
            Some(Box::new(lit(false))),
        ));
        assert_eq!(filters[0], Some(&expected_case));
        assert!(!matches!(filters[0], Some(Expr::BinaryExpr(_))));

        // 2. Existing FILTER equal to valid_match_row_expr() is kept unchanged.
        assert_eq!(filters[1], Some(&path_row));

        // 3. Unfiltered causal aggregate receives valid_match_row_expr().
        assert_eq!(filters[2], Some(&path_row));

        // 4. Lookahead NEXT operation itself is not filtered to path_row.
        assert_eq!(filters[3], None);
        Ok(())
    }

    #[test]
    fn lookbehind_protection_guards_causal_operations_and_tracks_narrow_offsets()
    -> Result<()> {
        use datafusion::functions_aggregate::array_agg::array_agg_udaf;
        use datafusion::logical_expr::when;

        let xf = Field::new("x", DataType::Int64, true);
        let schema = DFSchema::try_from(Schema::new(vec![xf]))?;
        let (x, path_row) = (col("x"), valid_match_row_expr());
        let cls = col(MatchMetadataColumn::Classifier.as_ref());
        let fallible = (lit(1_i64) / x.clone()).gt(lit(0_i64));
        let agg = |f, args| WindowFunction::new(AggregateUDF(f), args);
        let win = |f, args| Expr::WindowFunction(Box::new(agg(f, args)));
        let prev = |v, o: u64, d| {
            let args = vec![v, lit(o), d, path_row.clone()];
            win(mr_prev_udaf(), args)
        };
        let mut filt = agg(array_agg_udaf(), vec![x.clone()]);
        filt.params.filter = Some(Box::new(fallible.clone()));
        let (sum, gt0) = (win(sum_udaf(), vec![x.clone()]), |e: Expr| e.gt(lit(0_i64)));
        // A also checks PREV(CLASSIFIER(), 1, 'START'): lookbehind stays 0 with halo filter.
        let a = gt0(sum.clone()).and(prev(cls.clone(), 1, lit("START")).is_not_null());
        let b = Expr::WindowFunction(Box::new(filt))
            .is_not_null()
            .and(gt0(sum))
            .and(gt0(prev(x.clone(), 0, lit(0_i64))))
            .and(gt0(prev(x.clone(), 2, lit(0_i64))));
        let sym = |n: &str| Pattern::Symbol(Symbol::Named(n.into()));
        let def = LogicalSymbolInput::deferred;
        let program = LogicalMatchProgram::try_new(program_input(
            Pattern::Concat(vec![sym("A"), sym("B")]),
            vec![def("A", a), def("B", b)],
        ))?;
        let spec = compile_deferred_program(&program, &schema)?.expect("deferred");
        let (zero, two) = (
            NavigationOffset::ZERO,
            NavigationOffset::try_new(2).unwrap(),
        );
        let lb = |i: usize| spec.predicates()[i].as_ref().unwrap().max_lookbehind_rows();
        let (la, max_lb) = (spec.max_lookahead_rows(), spec.max_lookbehind_rows());
        assert_eq!((la, max_lb, lb(0), lb(1)), (zero, two, zero, two));
        assert_eq!(spec.operations().len(), 5);
        let f = |i: usize| match spec.operations()[i].expr() {
            Expr::WindowFunction(w) => w.params.filter.as_deref(),
            e => panic!("expected window operation, got {e:?}"),
        };
        let case = when(path_row.clone(), fallible).otherwise(lit(false))?;
        let pr = Some(&path_row);
        assert_eq!([0, 1, 2, 3, 4].map(f), [pr, pr, Some(&case), pr, None]);

        // Mixed PREV(x + MATCH_NUMBER()) + NEXT(x) isolates opposite halos and keeps MATCH_NUMBER lookbehind.
        let mn = col(MatchMetadataColumn::MatchNumber.as_ref());
        let seq = col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
        let next = win(
            mr_next_udaf(),
            vec![x.clone(), lit(1_u64), lit(0_i64), path_row.clone()],
        );
        let mixed = LogicalMatchProgram::try_new(program_input(
            Pattern::Concat(vec![sym("A"), sym("B")]),
            vec![
                def("A", prev(cls.clone(), 1, lit("START")).is_not_null()),
                def("B", gt0(prev(x + mn, 1, lit(0_i64))).and(gt0(next))),
            ],
        ))?;
        let mspec = compile_deferred_program(&mixed, &schema)?.expect("deferred");
        let mlb = |i: usize| {
            mspec.predicates()[i]
                .as_ref()
                .unwrap()
                .max_lookbehind_rows()
        };
        let one = NavigationOffset::ONE;
        assert_eq!(
            (
                mspec.max_lookahead_rows(),
                mspec.max_lookbehind_rows(),
                mlb(0),
                mlb(1)
            ),
            (one, one, zero, one)
        );
        let mf = |i: usize| match mspec.operations()[i].expr() {
            Expr::WindowFunction(w) => w.params.filter.as_deref(),
            e => panic!("{e:?}"),
        };
        let pg = seq.clone().lt_eq(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER));
        let ng = seq.gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER));
        assert_eq!([0, 1, 2].map(mf), [pr, Some(&pg), Some(&ng)]);
        Ok(())
    }

    #[test]
    fn halo_depth_guards_and_compound_anchor_shrinkage() -> Result<()> {
        let xf = Field::new("x", DataType::Int64, true);
        let schema = DFSchema::try_from(Schema::new(vec![xf]))?;
        let (x, pr) = (col("x"), valid_match_row_expr());
        let seq = col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
        let nav = |f, o: u64, anchor: Option<(bool, u64)>, following: bool| {
            let mut args = vec![x.clone(), lit(o), lit(0_i64), pr.clone()];
            if let Some((is_first, lo)) = anchor {
                args.extend([lit(is_first), lit(lo)]);
            }
            let mut wf = WindowFunction::new(AggregateUDF(f), args);
            if following {
                let bound = Following(ScalarValue::UInt64(Some(o)));
                wf.params.window_frame = WindowFrame::new_bounds(Rows, CurrentRow, bound);
            }
            Expr::WindowFunction(Box::new(wf))
        };
        let compile = |pred: Expr| -> Result<DeferredProgramSpec> {
            let pat = Pattern::Symbol(Symbol::Named("A".into()));
            let p = LogicalMatchProgram::try_new(program_input(
                pat,
                vec![LogicalSymbolInput::deferred("A", pred)],
            ))?;
            Ok(compile_deferred_program(&p, &schema)?.expect("deferred"))
        };
        let filters = |spec: &DeferredProgramSpec| -> Vec<Option<Expr>> {
            spec.operations()
                .iter()
                .map(|op| match op.expr() {
                    Expr::WindowFunction(w) => w.params.filter.as_deref().cloned(),
                    e => panic!("{e:?}"),
                })
                .collect()
        };
        let p2 = nav(mr_prev_udaf(), 2, None, false);
        let p1 = nav(mr_prev_udaf(), 1, None, false);
        let n2 = nav(mr_next_udaf(), 2, None, true);
        let n1 = nav(mr_next_udaf(), 1, None, true);
        let min_g = seq.clone().gt_eq(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER));
        let max_g = seq.clone().lt_eq(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER));
        let p1_g = seq.clone().gt_eq(lit(-1_i64));
        let n1_g = seq.lt_eq(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER + 1));
        assert_eq!(
            filters(&compile((p2.clone() + p1.clone()).gt(lit(0_i64)))?),
            vec![None, Some(p1_g.clone())]
        );
        assert_eq!(
            filters(&compile((n2.clone() + n1.clone()).gt(lit(0_i64)))?),
            vec![None, Some(n1_g.clone())]
        );
        assert_eq!(
            filters(&compile((p2 + p1 + n2 + n1).gt(lit(0_i64)))?),
            vec![
                Some(max_g.clone()),
                Some(p1_g.and(max_g)),
                Some(min_g.clone()),
                Some(min_g.and(n1_g)),
            ]
        );
        for (f, o, anchor, following, want) in [
            (mr_prev_udaf(), 1, Some((true, 1)), false, (0, 0)),
            (mr_prev_udaf(), 3, Some((true, 1)), false, (0, 2)),
            (mr_prev_udaf(), 2, Some((false, 1)), false, (0, 2)),
            (mr_next_udaf(), 1, Some((false, 1)), true, (0, 0)),
            (mr_next_udaf(), 3, Some((false, 1)), true, (2, 0)),
            (mr_next_udaf(), 2, Some((true, 1)), true, (2, 0)),
        ] {
            let spec = compile(nav(f, o, anchor, following).gt(lit(0_i64)))?;
            let got = (
                spec.max_lookahead_rows().as_usize(),
                spec.max_lookbehind_rows().as_usize(),
            );
            assert_eq!(got, want);
            if want.0 == 0 && following {
                let Expr::WindowFunction(w) = spec.operations()[0].expr() else {
                    panic!("expected window");
                };
                assert_eq!(w.params.window_frame, causal_window_frame());
            }
        }
        Ok(())
    }

    #[test]
    fn zero_offset_shift_installs_anchor_filter_before_halo_protection() -> Result<()> {
        let mask_col = classifier_bits_col_name("A");
        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new(mask_col.as_str(), DataType::Boolean, true),
            Field::new("keep", DataType::Boolean, true),
        ]))?);
        let (x, anchor, keep) = (col("x"), col(mask_col.as_str()), col("keep"));
        let op_filter = |expr: Expr| -> Result<Option<Expr>> {
            let op = compile_operation(0, expr, &schema)?;
            let Expr::WindowFunction(w) = op.expr() else {
                panic!("expected window operation, got {:?}", op.expr());
            };
            Ok(w.params.filter.as_deref().cloned())
        };
        let win = |udaf, args: Vec<Expr>, filter: Option<Expr>| {
            let mut w = WindowFunction::new(AggregateUDF(udaf), args);
            w.params.filter = filter.map(Box::new);
            Expr::WindowFunction(Box::new(w))
        };

        // 4-arg and 6-arg zero-offset PREV/NEXT (u64 and i64) install args[3].
        for udaf in [mr_prev_udaf(), mr_next_udaf()] {
            for offset in [lit(0_u64), lit(0_i64)] {
                let args4 = vec![x.clone(), offset.clone(), lit(-1_i64), anchor.clone()];
                assert_eq!(
                    op_filter(win(udaf.clone(), args4, None))?,
                    Some(anchor.clone())
                );
                let args6 = vec![
                    x.clone(),
                    offset,
                    lit(-1_i64),
                    anchor.clone(),
                    lit(true),
                    lit(0_u64),
                ];
                assert_eq!(
                    op_filter(win(udaf.clone(), args6, None))?,
                    Some(anchor.clone())
                );
            }
            // Trivially true anchor mask does not add a filter.
            let trivial = vec![x.clone(), lit(0_u64), lit(-1_i64), lit(true)];
            assert_eq!(op_filter(win(udaf.clone(), trivial.clone(), None))?, None);
            assert_eq!(
                op_filter(win(udaf.clone(), trivial, Some(keep.clone())))?,
                Some(keep.clone())
            );
            // Existing filter combines via searched CASE WHEN existing THEN anchor ELSE false END.
            let with_existing = vec![x.clone(), lit(0_u64), lit(-1_i64), anchor.clone()];
            let expected_combined = Expr::Case(Case::new(
                None,
                vec![(Box::new(keep.clone()), Box::new(anchor.clone()))],
                Some(Box::new(lit(false))),
            ));
            assert_eq!(
                op_filter(win(udaf.clone(), with_existing.clone(), Some(keep.clone())))?,
                Some(expected_combined)
            );
            assert_eq!(
                op_filter(win(udaf.clone(), with_existing, Some(anchor.clone())))?,
                Some(anchor.clone())
            );
            // Non-zero offsets must keep non-anchor physical neighbors unfiltered.
            for offset in [lit(1_u64), lit(1_i64)] {
                let nonzero = vec![x.clone(), offset, lit(-1_i64), anchor.clone()];
                assert_eq!(op_filter(win(udaf.clone(), nonzero, None))?, None);
            }
        }

        // Halo protection wraps the installed anchor filter in searched CASE.
        let input_schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "x",
            DataType::Int64,
            true,
        )]))?;
        let path_row = valid_match_row_expr();
        let prev0 = win(
            mr_prev_udaf(),
            vec![
                lit(10_i64) / x.clone(),
                lit(0_u64),
                lit(-1_i64),
                anchor.clone(),
            ],
            None,
        );
        let next1 = win(
            mr_next_udaf(),
            vec![x, lit(1_u64), lit(0_i64), path_row.clone()],
            None,
        );
        let sym = |n: &str| Pattern::Symbol(Symbol::Named(n.into()));
        let program = LogicalMatchProgram::try_new(program_input(
            Pattern::Concat(vec![sym("A"), sym("B")]),
            vec![
                LogicalSymbolInput::static_("A", lit(true)),
                LogicalSymbolInput::deferred(
                    "B",
                    prev0.gt(lit(0_i64)).and(next1.gt(lit(0_i64))),
                ),
            ],
        ))?;
        let spec = compile_deferred_program(&program, &input_schema)?.expect("deferred");
        assert_eq!(spec.operations().len(), 2);
        let filters: Vec<Option<&Expr>> = spec
            .operations()
            .iter()
            .map(|op| match op.expr() {
                Expr::WindowFunction(w) => w.params.filter.as_deref(),
                e => panic!("expected window operation, got {e:?}"),
            })
            .collect();
        let expected_halo = Expr::Case(Case::new(
            None,
            vec![(Box::new(path_row), Box::new(anchor))],
            Some(Box::new(lit(false))),
        ));
        assert_eq!(filters, vec![Some(&expected_halo), None]);
        Ok(())
    }
}
