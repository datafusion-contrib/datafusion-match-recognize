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

//! Small helpers shared by several logical-planning steps.
//!
//! They replace calculated expressions with plan columns, build the final
//! `ROWS PER MATCH` projection, and create canonical window frames for source
//! expressions and conditions for match-aware DEFINEs.

use crate::core::pattern::{EmptyMatchesMode, RowsPerMatch};
use crate::core::{
    MatchMetadataColumn, MatchRecognizeOutputSpec, classifier_bits_col_name,
};
use crate::planning::NamedExpr;
use datafusion::arrow::compute::can_cast_types;
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion::common::{Column, DFSchema, DFSchemaRef, Result, TableReference};
use datafusion::logical_expr::expr::{Case, Cast};
use datafusion::logical_expr::{
    Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder, SortExpr, WindowFrame,
    WindowFrameBound, WindowFrameUnits, WindowFunctionDefinition,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Create `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`.
///
/// Navigation and causal aggregate windows share this frame in selected-match
/// output and conditions for match-aware DEFINEs.
pub fn causal_window_frame() -> WindowFrame {
    WindowFrame::new_bounds(
        WindowFrameUnits::Rows,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
        WindowFrameBound::CurrentRow,
    )
}

/// Build the final `MATCH_RECOGNIZE` output projection.
///
/// - `OneRow`: project only `partition_by_exprs` plus `MEASURES`.
/// - `AllRows`: project partition columns, order columns, `MEASURES`,
///   then remaining input columns. Input columns are de-duplicated.
/// - With `UNMATCHED`: wrap measures with
///   `CASE WHEN __mr_match_number IS NOT NULL THEN <measure> END`
///   unless a direct metadata column (or a RunEndEncoded FIRST/LAST window
///   column whose mask is already false on unmatched rows) supplies the NULL.
pub(crate) fn rows_projection_expr(
    rows_per_match: &RowsPerMatch,
    plan: &LogicalPlan,
    table_schema: &DFSchemaRef,
    partition_by_exprs: &[Expr],
    order_by_exprs: &[SortExpr],
    measures_exprs: &[NamedExpr],
) -> Vec<Expr> {
    let one_row = matches!(rows_per_match, RowsPerMatch::OneRow);
    let (mut exprs, mut seen_input_indices) = if one_row {
        (partition_by_exprs.to_vec(), HashSet::new())
    } else {
        all_rows_leading_input_exprs(table_schema, partition_by_exprs, order_by_exprs)
    };

    let with_unmatched = matches!(
        rows_per_match,
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched)
    );

    exprs.extend(measures_exprs.iter().map(|named| {
        // Remove nested aliases before assigning the one user-visible name.
        let unaliased = named.expr.clone().unalias_nested().data;

        let mut metadata = None;
        let projected = if with_unmatched && !is_null_on_unmatched_row(&unaliased, plan) {
            let match_number_not_null = Expr::Column(Column::from_name(
                MatchMetadataColumn::MatchNumber.as_ref(),
            ))
            .is_not_null();
            let guarded = match unaliased.to_field(plan.schema()) {
                Ok((_, field)) => {
                    if !field.metadata().is_empty() {
                        metadata = Some(field.metadata().into());
                    }
                    widen_nullable_ree_expr(unaliased, &field).0
                }
                Err(_) => unaliased,
            };
            Expr::Case(Case::new(
                None,
                vec![(Box::new(match_number_not_null), Box::new(guarded))],
                None,
            ))
        } else {
            unaliased
        };
        match metadata {
            Some(metadata) => projected.alias_with_metadata(&named.name, Some(metadata)),
            None => projected.alias(&named.name),
        }
    }));

    if !one_row {
        for idx in 0..table_schema.fields().len() {
            push_input_column_by_index(
                table_schema,
                idx,
                &mut seen_input_indices,
                &mut exprs,
            );
        }
    }

    exprs
}

fn is_null_on_unmatched_row(expr: &Expr, plan: &LogicalPlan) -> bool {
    match expr {
        // Identity metadata-preserving casts keep NULLs NULL on unmatched rows.
        Expr::Cast(cast)
            if cast
                .expr
                .get_type(plan.schema())
                .is_ok_and(|dt| dt == *cast.field.data_type()) =>
        {
            return is_null_on_unmatched_row(&cast.expr, plan);
        }
        // Single-branch `CASE WHEN __mr_classifier IS NOT NULL THEN x END` is
        // already NULL on every unmatched row; avoid redundant outer CASE
        // nesting when `x` does not need REE widening/canonicalization.
        Expr::Case(case)
            if case.expr.is_none()
                && case.else_expr.is_none()
                && matches!(
                    case.when_then_expr.as_slice(),
                    [(when, then)]
                        if **when == super::is_matched_expr()
                            && then.get_type(plan.schema()).map_or(true, |dt| {
                                widened_ree_guard_type(&dt, is_bare_column(then))
                                    .is_none()
                            })
                ) =>
        {
            return true;
        }
        _ => {}
    }
    let Expr::Column(c) = expr else {
        return false;
    };
    if c.relation.is_some() {
        return false;
    }
    if matches!(
        c.name.parse::<MatchMetadataColumn>(),
        Ok(MatchMetadataColumn::Classifier
            | MatchMetadataColumn::MatchNumber
            | MatchMetadataColumn::MatchSequenceNumber)
    ) {
        return true;
    }
    // `mr_first`/`mr_last` windows already mask on `__mr_classifier` (false on
    // every unmatched row), so skipping the outer `CASE` avoids redundant
    // `nullif` evaluation and keeps custom REE field names/metadata intact.
    if !plan
        .schema()
        .field_with_unqualified_name(&c.name)
        .is_ok_and(|f| crate::execution::storage::contains_run_end_encoded(f.data_type()))
    {
        return false;
    }
    let first = crate::functions::udwf::mr_first_udwf();
    let last = crate::functions::udwf::mr_last_udwf();
    let mut cursor = plan;
    loop {
        match cursor {
            LogicalPlan::Filter(filter) => cursor = &filter.input,
            LogicalPlan::Window(window) => {
                if window.window_expr.iter().any(|expr| {
                    expr.qualified_name().1 == c.name
                        && matches!(
                            expr.clone().unalias(),
                            Expr::WindowFunction(wf)
                                if matches!(
                                    &wf.fun,
                                    WindowFunctionDefinition::WindowUDF(u)
                                        if u.as_ref() == first.as_ref() || u.as_ref() == last.as_ref()
                                )
                        )
                }) {
                    return true;
                }
                cursor = &window.input;
            }
            _ => return false,
        }
    }
}

fn all_rows_leading_input_exprs(
    table_schema: &DFSchemaRef,
    partition_by_exprs: &[Expr],
    order_by_exprs: &[SortExpr],
) -> (Vec<Expr>, HashSet<usize>) {
    let mut exprs = Vec::new();
    let mut seen = HashSet::new();

    for expr in partition_by_exprs {
        push_input_columns_from_expr(table_schema, expr, &mut seen, &mut exprs);
    }
    for sort_expr in order_by_exprs {
        push_input_columns_from_expr(
            table_schema,
            &sort_expr.expr,
            &mut seen,
            &mut exprs,
        );
    }

    (exprs, seen)
}

fn push_input_columns_from_expr(
    table_schema: &DFSchemaRef,
    expr: &Expr,
    seen: &mut HashSet<usize>,
    exprs: &mut Vec<Expr>,
) {
    let mut indices = expr
        .column_refs()
        .iter()
        .filter_map(|col| schema_index_of_column(table_schema, col))
        .collect::<Vec<_>>();
    indices.sort_unstable();

    for idx in indices {
        push_input_column_by_index(table_schema, idx, seen, exprs);
    }
}

fn push_input_column_by_index(
    table_schema: &DFSchemaRef,
    idx: usize,
    seen: &mut HashSet<usize>,
    exprs: &mut Vec<Expr>,
) {
    if !seen.insert(idx) {
        return;
    }

    let (qualifier, field) = table_schema.qualified_field(idx);
    let col_expr = Expr::Column(Column::new(qualifier.cloned(), field.name()));
    // Strip the input table qualifier on the anonymous MATCH_RECOGNIZE output
    // table whenever the bare field name is unique in the input schema.
    if qualifier.is_some()
        && table_schema
            .fields()
            .iter()
            .filter(|candidate| candidate.name() == field.name())
            .count()
            == 1
    {
        exprs.push(col_expr.alias(field.name()));
    } else {
        exprs.push(col_expr);
    }
}

/// Resolve a column against a schema, falling back to name-only matching when
/// qualifier-preserving lookup does not succeed.
pub fn schema_index_of_column(schema: &DFSchemaRef, col: &Column) -> Option<usize> {
    schema
        .maybe_index_of_column(col)
        .or_else(|| schema_index_of_name(schema, &col.name))
}

/// Resolve an unqualified field name against a schema.
pub fn schema_index_of_name(schema: &DFSchemaRef, name: &str) -> Option<usize> {
    schema
        .fields()
        .iter()
        .position(|field| field.name() == name)
}

/// Extend a set of required column indices from expression column references.
pub fn extend_required_indices_from_exprs<'a>(
    required: &mut HashSet<usize>,
    schema: &DFSchemaRef,
    exprs: impl IntoIterator<Item = &'a Expr>,
) {
    for expr in exprs {
        for col in expr.column_refs() {
            if let Some(idx) = schema_index_of_column(schema, col) {
                required.insert(idx);
            }
        }
    }
}

/// Extend a set of required column indices from unqualified column names.
pub fn extend_required_indices_from_names(
    required: &mut HashSet<usize>,
    schema: &DFSchemaRef,
    names: impl IntoIterator<Item = String>,
) {
    for name in names {
        if let Some(idx) = schema_index_of_name(schema, &name) {
            required.insert(idx);
        }
    }
}

/// Remap a passthrough field by its qualified identity. Projection can
/// remove one field while keeping a field of the same name from another relation.
pub fn remap_field_index(
    source_schema: &DFSchemaRef,
    source_idx: usize,
    target_schema: &DFSchemaRef,
) -> Option<usize> {
    let (qualifier, field) = source_schema.qualified_field(source_idx);
    match qualifier {
        Some(relation) => {
            target_schema.index_of_column_by_name(Some(relation), field.name())
        }
        None => target_schema.iter().position(|(qualifier, target)| {
            qualifier.is_none() && target.name() == field.name()
        }),
    }
}

/// Collect distinct output-column indices, including declared subquery correlations.
pub fn required_output_indices(schema: &DFSchemaRef, exprs: &[Expr]) -> Vec<usize> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};

    let mut required = Vec::new();
    let mut pending = exprs.iter().collect::<Vec<_>>();
    while let Some(expr) = pending.pop() {
        match expr {
            Expr::Column(column) | Expr::OuterReferenceColumn(_, column) => {
                // A same-named field from another relation is not interchangeable.
                if let Some(idx) = schema.maybe_index_of_column(column) {
                    required.push(idx);
                }
            }
            // Subquery-local columns belong to a different schema. Visit only
            // the declared outer dependencies, plus ordinary expression children.
            Expr::ScalarSubquery(subquery) => pending.extend(&subquery.outer_ref_columns),
            Expr::Exists(expr) => pending.extend(&expr.subquery.outer_ref_columns),
            Expr::InSubquery(expr) => pending.extend(&expr.subquery.outer_ref_columns),
            Expr::SetComparison(expr) => pending.extend(&expr.subquery.outer_ref_columns),
            _ => {}
        }
        expr.apply_children(|child| {
            pending.push(child);
            Ok(TreeNodeRecursion::Continue)
        })
        .expect("expression child traversal is infallible");
    }
    required.sort_unstable();
    required.dedup();
    required
}

/// Remap passthrough output columns to a new child schema after projection
/// pushdown or other child-schema rewrites.
pub(in crate::planning::logical) fn remap_output_spec(
    output_spec: &MatchRecognizeOutputSpec,
    old_input_schema: &DFSchemaRef,
    new_child_schema: &DFSchemaRef,
) -> MatchRecognizeOutputSpec {
    let remapped_passthrough = output_spec
        .passthrough_input_indices()
        .iter()
        .filter_map(|&old_idx| {
            remap_field_index(old_input_schema, old_idx, new_child_schema)
        })
        .collect();

    MatchRecognizeOutputSpec::with_validated_navigation_offsets(
        remapped_passthrough,
        output_spec.metadata_columns().to_vec(),
        output_spec.classifier_bitset_symbols().to_vec(),
        output_spec.navigation_offsets(),
    )
}

/// A pruned row selection and the retained summary positions owned by its
/// logical output mode.
pub(in crate::planning::logical) struct PrunedOutputSpec {
    pub(in crate::planning::logical) spec: MatchRecognizeOutputSpec,
    pub(in crate::planning::logical) summary_positions: Vec<usize>,
}

/// Prune a row selection and its trailing summary positions down to the
/// required output indices.
///
/// Returns `None` when the required indices keep the existing spec intact.
pub(in crate::planning::logical) fn prune_output_spec(
    output_spec: &MatchRecognizeOutputSpec,
    summary_count: usize,
    required_indices: &[usize],
) -> Option<PrunedOutputSpec> {
    let passthrough_count = output_spec.passthrough_input_indices().len();
    let metadata_count = output_spec.metadata_columns().len();
    let classifier_count = output_spec.classifier_bitset_symbols().len();

    let mut required_passthrough_positions = Vec::new();
    let mut required_metadata = Vec::new();
    let mut required_classifiers = Vec::new();
    let mut required_summary_positions = Vec::new();

    for &idx in required_indices {
        if idx < passthrough_count {
            required_passthrough_positions.push(idx);
            continue;
        }

        let generated_idx = idx - passthrough_count;
        if generated_idx < metadata_count {
            if let Some(&metadata_col) = output_spec.metadata_columns().get(generated_idx)
                && !required_metadata.contains(&metadata_col)
            {
                required_metadata.push(metadata_col);
            }
            continue;
        }

        let classifier_idx = generated_idx - metadata_count;
        if classifier_idx < classifier_count {
            let symbol = &output_spec.classifier_bitset_symbols()[classifier_idx];
            if !required_classifiers
                .iter()
                .any(|existing| existing == symbol)
            {
                required_classifiers.push(symbol.clone());
            }
            continue;
        }

        let summary_idx = classifier_idx - classifier_count;
        if summary_idx < summary_count
            && !required_summary_positions.contains(&summary_idx)
        {
            required_summary_positions.push(summary_idx);
        }
    }

    if required_passthrough_positions.len() == passthrough_count
        && required_metadata.len() == metadata_count
        && required_classifiers.len() == output_spec.classifier_bitset_symbols().len()
        && required_summary_positions.len() == summary_count
    {
        return None;
    }

    let required_passthrough_input_indices = required_passthrough_positions
        .into_iter()
        .map(|pos| output_spec.passthrough_input_indices()[pos])
        .collect();

    Some(PrunedOutputSpec {
        spec: MatchRecognizeOutputSpec::with_validated_navigation_offsets(
            required_passthrough_input_indices,
            required_metadata,
            required_classifiers,
            output_spec.navigation_offsets(),
        ),
        summary_positions: required_summary_positions,
    })
}

fn push_generated_field(
    qualified_fields: &mut Vec<(Option<TableReference>, Arc<Field>)>,
    table_schema: &DFSchemaRef,
    field: Arc<Field>,
) {
    // Prepared matcher inputs may already carry this generated field.
    if table_schema.has_column_with_unqualified_name(field.name()) {
        return;
    }
    qualified_fields.push((None, field));
}

/// Describe columns whose values depend on candidate state during semantic source inspection.
///
/// The schema includes input columns, internal match metadata, and one
/// `__mr_classifier_<symbol>` column per pattern variable. Planning uses it
/// to identify candidate dependencies and bind candidate predicates.
pub fn build_match_aware_schema(
    table_schema: &DFSchemaRef,
    define_symbol_names: &BTreeSet<String>,
) -> Result<DFSchemaRef> {
    // Preserve qualifiers on input columns.
    let mut qualified_fields = table_schema
        .iter()
        .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
        .collect::<Vec<_>>();

    // Internal metadata columns are unqualified.
    for col in MatchMetadataColumn::all() {
        push_generated_field(&mut qualified_fields, table_schema, col.arrow_field());
    }

    // Each pattern variable gets an unqualified classifier column.
    for symbol_name in define_symbol_names {
        let name = classifier_bits_col_name(symbol_name);
        let field = Arc::new(Field::new(name, DataType::Boolean, true));
        push_generated_field(&mut qualified_fields, table_schema, field);
    }

    // Keep the qualifiers collected above when constructing the schema.
    Ok(Arc::new(DFSchema::new_with_metadata(
        qualified_fields,
        HashMap::new(),
    )?))
}

/// Bind full expressions to columns without deriving identity from display names.
///
/// Direct columns retain their qualifiers. Calculated outputs receive names
/// distinct from every input field and every output reserved by the caller.
pub(crate) struct ExprBindings {
    entries: Vec<(Expr, Column)>,
    by_expr: HashMap<Expr, usize>,
    names: HashSet<String>,
}

impl ExprBindings {
    pub(crate) fn new<'a>(
        schema: &DFSchema,
        reserved: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            entries: Vec::new(),
            by_expr: HashMap::new(),
            names: schema
                .fields()
                .iter()
                .map(|field| field.name().clone())
                .chain(reserved.into_iter().map(str::to_owned))
                .collect(),
        }
    }

    /// Return the expression to calculate, reusing an existing exact binding.
    pub(crate) fn bind(&mut self, expr: Expr) -> Expr {
        let column = self.register(expr.clone());
        if matches!(expr, Expr::Column(_)) {
            expr
        } else {
            expr.alias(column.name)
        }
    }

    /// Give an expression one output identity, retaining direct column qualifiers.
    pub(crate) fn register(&mut self, expr: Expr) -> Column {
        if let Some(index) = self.by_expr.get(&expr) {
            return self.entries[*index].1.clone();
        }
        let column = if let Expr::Column(column) = &expr {
            self.names.insert(column.name.clone());
            column.clone()
        } else {
            self.fresh_column()
        };
        self.by_expr.insert(expr.clone(), self.entries.len());
        self.entries.push((expr, column.clone()));
        column
    }

    fn fresh_column(&mut self) -> Column {
        let mut name = format!("__mr_expr_{}", self.entries.len());
        while !self.names.insert(name.clone()) {
            name.push('_');
        }
        Column::from_name(name)
    }

    /// Bind one occurrence, sharing only expressions with stable values.
    pub(crate) fn register_occurrence(&mut self, expr: Expr) -> Column {
        if expr.is_volatile() {
            let column = self.fresh_column();
            self.entries.push((expr, column.clone()));
            column
        } else {
            self.register(expr)
        }
    }

    pub(crate) fn column(&self, expr: &Expr) -> Result<Column> {
        self.by_expr
            .get(expr)
            .map(|index| self.entries[*index].1.clone())
            .ok_or_else(|| {
                datafusion::common::internal_datafusion_err!(
                    "MATCH_RECOGNIZE expression has no prepared output binding: {expr}"
                )
            })
    }

    pub(crate) fn rebase(&self, expr: &Expr) -> Result<Expr> {
        expr.clone()
            .transform_down(|nested| {
                if let Some(index) = self.by_expr.get(&nested) {
                    Ok(Transformed::yes(Expr::Column(
                        self.entries[*index].1.clone(),
                    )))
                } else {
                    Ok(Transformed::no(nested))
                }
            })
            .data()
    }

    /// Rebase matching non-literal expressions onto their bound output columns.
    ///
    /// Literals remain valid after aggregation and may be required as constant
    /// arguments by scalar functions such as `get_field`.
    pub(crate) fn rebase_non_literal(&self, expr: &Expr) -> Result<Expr> {
        expr.clone()
            .transform_down(|nested| {
                if !matches!(nested, Expr::Literal(..))
                    && let Some(index) = self.by_expr.get(&nested)
                {
                    Ok(Transformed::yes(Expr::Column(
                        self.entries[*index].1.clone(),
                    )))
                } else {
                    Ok(Transformed::no(nested))
                }
            })
            .data()
    }

    pub(crate) fn binding_count(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn aliased_expressions_from(
        &self,
        first: usize,
    ) -> impl Iterator<Item = Expr> + '_ {
        self.entries[first..]
            .iter()
            .map(|(expr, column)| expr.clone().alias(&column.name))
    }

    pub(crate) fn into_named_exprs(self) -> Vec<NamedExpr> {
        self.entries
            .into_iter()
            .filter_map(|(expr, column)| {
                (!matches!(expr, Expr::Column(_))).then_some(NamedExpr {
                    name: column.name,
                    expr,
                })
            })
            .collect()
    }
}

/// Materialize eligible window occurrences and replace them with their columns.
pub(crate) fn prepare_windows<'a, 'expr>(
    plan: LogicalPlan,
    expressions: impl IntoIterator<Item = &'expr mut Expr>,
    reserved: impl IntoIterator<Item = &'a str>,
    eligible: impl Fn(&Expr) -> bool,
) -> Result<(LogicalPlan, Vec<NamedExpr>)> {
    let mut bindings = None;
    let mut reserved = Some(reserved);
    for expression in expressions {
        let original =
            std::mem::replace(expression, datafusion::logical_expr::lit(false));
        *expression = original
            .transform_down(|node| {
                if !matches!(node, Expr::WindowFunction(_)) {
                    return Ok(Transformed::no(node));
                }
                if !eligible(&node) {
                    return Ok(Transformed::new(node, false, TreeNodeRecursion::Jump));
                }
                let bindings = bindings.get_or_insert_with(|| {
                    ExprBindings::new(
                        plan.schema(),
                        reserved.take().expect("window bindings initialize once"),
                    )
                });
                let column = bindings.register_occurrence(node);
                Ok(Transformed::yes(Expr::Column(column)))
            })
            .data()?;
    }
    let Some(bindings) = bindings else {
        return Ok((plan, Vec::new()));
    };
    let plan = materialize_bound_windows(plan, &bindings)?;
    Ok((plan, bindings.into_named_exprs()))
}

/// Add explicitly named, already identified windows in native sort-key order.
pub(crate) fn materialize_windows<'a>(
    plan: LogicalPlan,
    window_exprs: &[Expr],
    reserved: impl IntoIterator<Item = &'a str>,
) -> Result<(LogicalPlan, ExprBindings)> {
    let mut bindings = ExprBindings::new(plan.schema(), reserved);
    for expr in window_exprs {
        bindings.register(expr.clone());
    }
    let plan = materialize_bound_windows(plan, &bindings)?;
    Ok((plan, bindings))
}

/// Return the canonical nullable target type when wrapping `data_type` inside
/// a nullable `CASE` guard requires widening or canonicalization and Arrow
/// supports casting to that target, or `None` otherwise.
///
/// - For a bare `Column` (`is_column == true`), `CaseExpr` uses
///   `InfallibleExprOrNull` (`nullif`). Non-`RunEndEncoded` top-level
///   containers carry their own validity bitmap (updated in place without
///   touching children) or cannot be cast by Arrow (`Union`), so they are left
///   untouched. Inside a top-level `RunEndEncoded`, `nullif` -> `take_run`
///   preserves custom field names and metadata when every reachable
///   `RunEndEncoded` `values` field is already nullable; widening is only
///   required when a reachable `RunEndEncoded` has non-nullable `values`.
/// - For any non-`Column` expression (`is_column == false`), `CaseExpr` runs
///   `filter_record_batch` and `scatter` (`take`). `filter_struct` /
///   `filter_run_end_array` -> `RunArray::try_new` resets reachable
///   `RunEndEncoded` child arrays to canonical `"run_ends"` / `"values"` names,
///   nullable `values`, and empty child metadata (even inside a top-level
///   `Struct`), and `scatter` propagates null take indices through
///   `RunEndEncoded`, `Struct`, and non-empty `FixedSizeList` into reachable
///   `RunEndEncoded` descendants.
///
/// Whenever widening or canonicalization is required, every reachable
/// `RunEndEncoded` node along `RunEndEncoded`, `Struct`, and non-empty
/// `FixedSizeList` paths is canonicalized to Arrow's `"run_ends"` / `"values"`
/// child field names, nullable `values`, and empty child metadata, while
/// `Struct` and `FixedSizeList` preserve child field names, nullability, and
/// metadata. Types without reachable non-canonical `RunEndEncoded` nodes (such
/// as plain types, `List`/`LargeList`/`Map`, or already-canonical trees) match
/// `target == *data_type` and return `None`.
fn widened_ree_guard_type(data_type: &DataType, is_column: bool) -> Option<DataType> {
    fn has_non_nullable_ree(data_type: &DataType) -> bool {
        match data_type {
            DataType::RunEndEncoded(_, values) => {
                !values.is_nullable() || has_non_nullable_ree(values.data_type())
            }
            DataType::Struct(fields) => {
                fields.iter().any(|f| has_non_nullable_ree(f.data_type()))
            }
            DataType::FixedSizeList(item, size) if *size > 0 => {
                has_non_nullable_ree(item.data_type())
            }
            _ => false,
        }
    }
    fn canonical_nullable_ree(data_type: &DataType) -> DataType {
        match data_type {
            DataType::RunEndEncoded(run_ends, values) => DataType::RunEndEncoded(
                Arc::new(Field::new(
                    Field::REE_RUN_ENDS_FIELD_DEFAULT_NAME,
                    run_ends.data_type().clone(),
                    false,
                )),
                Arc::new(Field::new(
                    Field::REE_VALUES_FIELD_DEFAULT_NAME,
                    canonical_nullable_ree(values.data_type()),
                    true,
                )),
            ),
            DataType::Struct(fields) => {
                DataType::Struct(
                    fields
                        .iter()
                        .map(|field| {
                            Arc::new(field.as_ref().clone().with_data_type(
                                canonical_nullable_ree(field.data_type()),
                            ))
                        })
                        .collect(),
                )
            }
            DataType::FixedSizeList(item, size) if *size > 0 => DataType::FixedSizeList(
                Arc::new(
                    item.as_ref()
                        .clone()
                        .with_data_type(canonical_nullable_ree(item.data_type())),
                ),
                *size,
            ),
            _ => data_type.clone(),
        }
    }
    if is_column
        && (!matches!(data_type, DataType::RunEndEncoded(_, _))
            || !has_non_nullable_ree(data_type))
    {
        return None;
    }
    let target = canonical_nullable_ree(data_type);
    if target == *data_type {
        return None;
    }
    can_cast_types(data_type, &target).then_some(target)
}

fn is_bare_column(expr: &Expr) -> bool {
    match expr {
        Expr::Column(_) => true,
        Expr::Alias(alias) => is_bare_column(&alias.expr),
        _ => false,
    }
}

/// Widen or canonicalize `RunEndEncoded` values fields before wrapping `expr`
/// in a nullable `CASE` guard.
///
/// Arrow `nullif` and `CASE` null-scattering cannot introduce SQL NULLs into a
/// `RunEndEncoded` array whose `values` field is non-nullable, and non-column
/// `CASE` evaluation resets custom `RunEndEncoded` child field names/metadata
/// via `filter_run_end_array` / `RunArray::try_new`.
fn widen_nullable_ree_expr(expr: Expr, field: &Field) -> (Expr, DataType) {
    let Some(target_type) =
        widened_ree_guard_type(field.data_type(), is_bare_column(&expr))
    else {
        return (expr, field.data_type().clone());
    };
    let target =
        Field::new("", target_type.clone(), true).with_metadata(field.metadata().clone());
    (
        Expr::Cast(Cast::new_from_field(Box::new(expr), Arc::new(target))),
        target_type,
    )
}

/// Guard `value` behind `CASE WHEN guard THEN value END`, widening non-nullable
/// `RunEndEncoded` values fields and preserving Arrow field metadata through
/// both logical and physical planning.
///
/// `Expr::Case` does not inherit field metadata from its value branch, and
/// DataFusion's `create_physical_expr` discards `Alias.metadata` for
/// non-literals, so an identity target-field `Cast` carries the metadata into
/// physical window and aggregate arguments.
pub(crate) fn guard_value_preserving_metadata(
    guard: Expr,
    value: &mut Expr,
    schema: &DFSchema,
) -> Result<()> {
    let (_, field) = value.to_field(schema)?;
    let (guarded_input, target_type) = widen_nullable_ree_expr(value.clone(), &field);
    let selected = Expr::Case(Case::new(
        None,
        vec![(Box::new(guard), Box::new(guarded_input))],
        None,
    ));
    *value = if field.metadata().is_empty() {
        selected
    } else {
        let target =
            Field::new("", target_type, true).with_metadata(field.metadata().clone());
        Expr::Cast(Cast::new_from_field(Box::new(selected), Arc::new(target)))
    };
    Ok(())
}

/// Guard only the value input: filtering rows would change physical offsets.
/// Callers supply the mask position for the window or aggregate signature.
pub(crate) fn guard_navigation_value(
    args: &mut [Expr],
    mask_index: Option<usize>,
    previous: bool,
    schema: &DFSchema,
) -> Result<()> {
    use crate::core::{MAX_VALID_MATCH_SEQUENCE_NUMBER, MIN_VALID_MATCH_SEQUENCE_NUMBER};
    use crate::functions::navigation_common::scalar_to_usize;
    use crate::planning::logical::is_matched_expr;
    use datafusion::logical_expr::{col, lit};

    if crate::planning::expr_safety::can_discard_scalar(&args[0], Some(schema)) {
        return Ok(());
    }
    let literal_offset = match args.get(1) {
        Some(Expr::Literal(scalar, _)) => scalar_to_usize(scalar).ok(),
        _ => None,
    };
    // Distinguish 6-arg compound UDWF `[..., is_first, lo, mask]` (`Some(5)`)
    // from 6-arg compound UDAF `[..., mask, is_first, lo]` (`Some(3)`).
    let compound_anchor = match (&*args, mask_index) {
        (
            [
                _,
                _,
                _,
                Expr::Literal(ScalarValue::Boolean(Some(is_first)), _),
                Expr::Literal(lo, _),
                _,
            ],
            Some(5),
        )
        | (
            [
                _,
                _,
                _,
                _,
                Expr::Literal(ScalarValue::Boolean(Some(is_first)), _),
                Expr::Literal(lo, _),
            ],
            Some(3),
        ) => scalar_to_usize(lo).ok().map(|lo| (*is_first, lo)),
        _ => None,
    };
    let effective_halo = match (literal_offset, compound_anchor) {
        (Some(offset), Some((is_first, lo))) if is_first == previous => {
            Some(offset.saturating_sub(lo))
        }
        (offset, _) => offset,
    };
    let guard = if literal_offset == Some(0) {
        // At offset zero the target is the symbol's logical anchor itself.
        mask_index.map_or_else(is_matched_expr, |index| args[index].clone())
    } else if effective_halo == Some(0) {
        // `PREV(FIRST(..., lo), k)` and `NEXT(LAST(..., lo), k)` with `lo >= k`
        // have at least `lo` matched rows between anchor and boundary, so they
        // never reach outside the match.
        is_matched_expr()
    } else {
        // Empty markers have sequence 1 but no classifier. Halo rows also lack
        // classifiers, but belong to a match and use directional sentinels:
        // `-d` for leading `PREV` rows and `MAX_VALID_MATCH_SEQUENCE_NUMBER + d`
        // for trailing `NEXT` rows at distance `d >= 1`. Bound the halo to this
        // call's reachable depth so sibling measures or shallower compound
        // anchors cannot force evaluation on unreachable rows.
        let sequence = col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
        let halo_depth = effective_halo.and_then(|offset| i64::try_from(offset).ok());
        let halo = if previous {
            let base = sequence.clone().lt(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER));
            match halo_depth.and_then(i64::checked_neg) {
                Some(min_halo) => base.and(sequence.gt_eq(lit(min_halo))),
                None => base,
            }
        } else {
            let base = sequence.clone().gt(lit(MAX_VALID_MATCH_SEQUENCE_NUMBER));
            match halo_depth
                .and_then(|depth| MAX_VALID_MATCH_SEQUENCE_NUMBER.checked_add(depth))
            {
                Some(max_halo) => base.and(sequence.lt_eq(lit(max_halo))),
                None => base,
            }
        };
        is_matched_expr().or(col(MatchMetadataColumn::MatchNumber.as_ref())
            .is_not_null()
            .and(halo))
    };
    guard_value_preserving_metadata(guard, &mut args[0], schema)
}

fn materialize_bound_windows(
    plan: LogicalPlan,
    bindings: &ExprBindings,
) -> Result<LogicalPlan> {
    let mut windows = bindings.aliased_expressions_from(0).collect::<Vec<_>>();
    for expr in &mut windows {
        let expr = match expr {
            Expr::Alias(alias) => alias.expr.as_mut(),
            other => other,
        };
        let Expr::WindowFunction(window) = expr else {
            continue;
        };
        let WindowFunctionDefinition::WindowUDF(function) = &window.fun else {
            continue;
        };
        use crate::functions::udwf::{
            mr_first_udwf, mr_last_udwf, mr_next_udwf, mr_prev_udwf,
        };
        if !window
            .params
            .partition_by
            .contains(&Expr::Column(Column::from_name(
                MatchMetadataColumn::MatchNumber.as_ref(),
            )))
        {
            continue;
        }
        if function.as_ref() == mr_prev_udwf().as_ref()
            || function.as_ref() == mr_next_udwf().as_ref()
        {
            // Plain windows have 3 args, qualified windows 4, compound ones 6.
            let mask_index = match window.params.args.len() {
                3 => None,
                4 => Some(3),
                6 => Some(5),
                _ => continue,
            };
            guard_navigation_value(
                &mut window.params.args,
                mask_index,
                function.as_ref() == mr_prev_udwf().as_ref(),
                plan.schema(),
            )?;
            continue;
        }
        if function.as_ref() != mr_first_udwf().as_ref()
            && function.as_ref() != mr_last_udwf().as_ref()
        {
            continue;
        }
        let (value, mask) = match window.params.args.as_mut_slice() {
            [value, mask] | [value, _, mask] => (value, mask),
            _ => continue,
        };
        if crate::planning::expr_safety::can_discard_scalar(value, Some(plan.schema())) {
            continue;
        }
        // FIRST/LAST use a mask argument rather than FILTER. Window executors
        // evaluate values eagerly, so rejected and marker rows must skip any
        // fallible or volatile work before the navigation evaluator sees it.
        guard_value_preserving_metadata(mask.clone(), value, plan.schema())?;
    }
    // Windows retain their input fields, so temporary columns must not take
    // any of the already allocated window output names.
    let reserved = bindings
        .entries
        .iter()
        .map(|(_, column)| column.name.clone())
        .collect::<Vec<_>>();
    // ALL ROWS aggregate windows evaluate args before FILTER too. Prepare
    // guards here, where a volatile filter can be materialized once and shared
    // with its arguments without changing DEFINE or navigation evaluation.
    let plan =
        crate::planning::measures::prepare_filtered_inputs(
            plan,
            windows.iter_mut().filter_map(|expr| {
                let expr = match expr {
                    Expr::Alias(alias) => alias.expr.as_mut(),
                    other => other,
                };
                let Expr::WindowFunction(window) = expr else {
                    return None;
                };
                if !matches!(window.fun, WindowFunctionDefinition::AggregateUDF(_))
                    || !window.params.partition_by.contains(&Expr::Column(
                        Column::from_name(MatchMetadataColumn::MatchNumber.as_ref()),
                    ))
                {
                    return None;
                }
                Some((
                    &mut window.params.filter,
                    &mut window.params.args,
                    &mut window.params.order_by,
                ))
            }),
            &reserved,
        )?;
    let plan = LogicalPlanBuilder::window_plan(plan, windows)?;
    // Native window planning checks nesting and field types under aliases, but
    // its FILTER check still needs bare expressions. Aliased ROW_NUMBER also
    // omits uniqueness metadata; no matcher decision depends on that FD.
    if let Some((expr, _)) = bindings.entries.iter().find(|(expr, _)| {
        matches!(expr,
            Expr::WindowFunction(window)
                if !matches!(window.fun, WindowFunctionDefinition::AggregateUDF(_))
                    && window.params.filter.is_some()
        )
    }) {
        return datafusion::common::plan_err!(
            "FILTER clause can only be used with aggregate window functions. Found in '{expr}'"
        );
    }
    Ok(plan)
}

#[cfg(test)]
mod schema_utils_tests {
    use super::{build_match_aware_schema, prune_output_spec, remap_output_spec};
    use crate::core::MatchRecognizeOutputSpec;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::DFSchema;
    use std::collections::BTreeSet;
    use std::sync::Arc;

    #[test]
    fn match_aware_schema_uses_current_metadata_and_classifier_nullability() {
        let table_schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![
                Field::new("x", DataType::Int32, true),
                Field::new("__mr_path_id", DataType::Int64, false),
            ]))
            .expect("schema"),
        );
        let symbols = BTreeSet::from(["A".into(), "B".into(), "İA".into()]);
        let extended = build_match_aware_schema(&table_schema, &symbols).expect("schema");
        let expected = vec![
            Field::new("x", DataType::Int32, true),
            Field::new("__mr_path_id", DataType::Int64, false),
            Field::new("__mr_classifier", DataType::Utf8, true),
            Field::new("__mr_match_number", DataType::Int64, true),
            Field::new("__mr_match_sequence_number", DataType::Int64, true),
            Field::new("__mr_excluded", DataType::Boolean, true),
            Field::new("__mr_classifier_a", DataType::Boolean, true),
            Field::new("__mr_classifier_b", DataType::Boolean, true),
            Field::new("__mr_classifier_İa", DataType::Boolean, true),
        ];
        assert_eq!(extended.as_arrow(), &Schema::new(expected));
    }

    #[test]
    fn pruning_and_remapping_preserve_row_selection() {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![Field::new(
                "x",
                DataType::Int32,
                false,
            )]))
            .expect("schema"),
        );
        let output = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);

        let pruned = prune_output_spec(&output, 0, &[])
            .expect("the passthrough column should be removed")
            .spec;
        let remapped = remap_output_spec(&output, &schema, &schema);

        assert!(pruned.is_empty());
        assert_eq!(remapped.passthrough_input_indices(), [0]);
    }

    #[test]
    fn output_requirements_follow_declared_correlations_without_local_columns()
    -> datafusion::common::Result<()> {
        use datafusion::common::{Column, TableReference};
        use datafusion::logical_expr::expr::{SetComparison, SetQuantifier};
        use datafusion::logical_expr::expr_fn::{
            exists, in_subquery, out_ref_col, scalar_subquery,
        };
        use datafusion::logical_expr::{Expr, LogicalPlanBuilder, Operator, col, lit};

        let schema = Arc::new(DFSchema::new_with_metadata(
            [
                ("left", "id"),
                ("right", "id"),
                ("left", "Price"),
                ("left", "price"),
            ]
            .into_iter()
            .map(|(relation, name)| {
                (
                    Some(TableReference::bare(relation)),
                    Arc::new(Field::new(name, DataType::Int64, false)),
                )
            })
            .collect(),
            datafusion::arrow::datatypes::Metadata::new(),
        )?);
        let inner = Arc::new(
            LogicalPlanBuilder::empty(true)
                .project(vec![lit(7_i64).alias("id")])?
                .alias("left")?
                .filter(col("left.id").gt(out_ref_col(DataType::Int64, "right.id")))?
                .project(vec![col("left.id")])?
                .build()?,
        );
        let scalar = scalar_subquery(Arc::clone(&inner));
        let Expr::ScalarSubquery(subquery) = scalar.clone() else {
            unreachable!()
        };
        for (expr, expected) in [
            (scalar, vec![1]),
            (exists(Arc::clone(&inner)), vec![1]),
            (in_subquery(col("left.id"), inner), vec![0, 1]),
            (
                Expr::SetComparison(SetComparison::new(
                    Box::new(col("left.id")),
                    subquery,
                    Operator::Eq,
                    SetQuantifier::Any,
                )),
                vec![0, 1],
            ),
        ] {
            assert_eq!(super::required_output_indices(&schema, &[expr]), expected);
        }
        assert_eq!(
            super::required_output_indices(
                &schema,
                &[
                    out_ref_col(DataType::Int64, Column::new(Some("left"), "Price")),
                    out_ref_col(DataType::Int64, Column::new(Some("missing"), "id")),
                ]
            ),
            vec![2]
        );
        let uncorrelated = Arc::new(
            LogicalPlanBuilder::empty(true)
                .project(vec![lit(1_i64).alias("id")])?
                .alias("left")?
                .build()?,
        );
        assert!(
            super::required_output_indices(&schema, &[scalar_subquery(uncorrelated)])
                .is_empty()
        );
        Ok(())
    }
}

#[cfg(test)]
mod expr_rebasing_tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{ExprSchema, ScalarValue};
    use datafusion::functions_window::lead_lag::lag_udwf;
    use datafusion::logical_expr::{ExprSchemable, col, lit};

    #[test]
    fn bindings_distinguish_nan_payloads() {
        let first = col("qty") + lit(f64::from_bits(0x7ff8_0000_0000_0001));
        let second = col("qty") + lit(f64::from_bits(0x7ff8_0000_0000_0002));
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
        let mut bindings = ExprBindings::new(&DFSchema::empty(), []);
        let column = bindings.register(first.clone());
        assert_eq!(bindings.register(first), column);
        assert_ne!(bindings.register(second), column);
        assert_eq!(bindings.into_named_exprs().len(), 2);
    }

    #[test]
    fn bindings_preserve_types_qualifiers_and_first_seen_order() -> Result<()> {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "__mr_expr_0",
            DataType::Int64,
            false,
        )]))?;
        let expressions = [
            col("right.qty") + lit(2_i64),
            col("left.qty") + lit(2_i64),
            col("right.qty") + lit(2_i32),
            col("right.qty") - lit(2_i64),
        ];
        let names = ["__mr_expr_0__", "__mr_expr_1", "__mr_expr_2", "__mr_expr_3"];
        let mut bindings = ExprBindings::new(&schema, ["__mr_expr_0_"]);
        for (expr, name) in expressions.iter().zip(names) {
            assert_eq!(bindings.register(expr.clone()), Column::from_name(name));
        }
        let first = Column::from_name(names[0]);
        assert_eq!(bindings.register(expressions[0].clone()), first);
        assert_eq!(bindings.column(&expressions[0])?, first);
        assert_eq!(bindings.rebase(&expressions[0])?, Expr::Column(first));
        assert_eq!(
            bindings.into_named_exprs(),
            expressions
                .into_iter()
                .zip(names)
                .map(|(expr, name)| NamedExpr {
                    name: name.into(),
                    expr
                })
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn bindings_distinguish_equal_display_names_and_preserve_columns() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(7_i64), lit(9_i64)]])?
            .project(vec![
                col("column1").alias("x"),
                col("column2").alias("__mr_expr_0"),
            ])?
            .alias("t")?
            .build()?;
        let plain = lag_udwf().call(vec![col("t.x"), lit(1_u64), lit(ScalarValue::Null)]);
        let cast = lag_udwf().call(vec![
            col("t.x").cast_to(&DataType::Float64, input.schema())?,
            lit(1_u64),
            lit(ScalarValue::Null),
        ]);
        assert_eq!(
            plain.schema_name().to_string(),
            cast.schema_name().to_string()
        );
        let (plan, mut bindings) = materialize_windows(
            input,
            &[plain.clone(), cast.clone(), plain.clone()],
            ["__mr_expr_0_"],
        )?;
        let plain_column = bindings.column(&plain)?;
        let cast_column = bindings.column(&cast)?;
        assert_ne!(plain_column, cast_column);
        for column in [&plain_column, &cast_column] {
            assert!(!["__mr_expr_0", "__mr_expr_0_"].contains(&column.name.as_str()));
        }
        assert_eq!(
            plan.schema().field_from_column(&plain_column)?.data_type(),
            &DataType::Int64
        );
        assert_eq!(
            plan.schema().field_from_column(&cast_column)?.data_type(),
            &DataType::Float64
        );
        let LogicalPlan::Window(window) = &plan else {
            panic!("expected window")
        };
        assert_eq!(
            window.window_expr.len(),
            2,
            "repeated expressions share one output"
        );
        let direct = col("t.x");
        assert_eq!(bindings.bind(direct.clone()), direct);
        assert_eq!(bindings.rebase(&direct)?, direct);
        assert_eq!(
            bindings.rebase(&(plain + cast))?,
            Expr::Column(plain_column) + Expr::Column(cast_column)
        );
        assert_eq!(bindings.into_named_exprs().len(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn masked_match_navigation_guards_values_and_preserves_metadata() -> Result<()>
    {
        use crate::core::{
            MAX_VALID_MATCH_SEQUENCE_NUMBER, MIN_VALID_MATCH_SEQUENCE_NUMBER,
        };
        use crate::functions::udwf::{
            mr_first_udwf, mr_last_udwf, mr_next_udwf, mr_prev_udwf,
        };
        use crate::planning::logical::is_matched_expr;
        use datafusion::arrow::datatypes::Metadata;
        use datafusion::logical_expr::EmptyRelation;
        use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
        use datafusion::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};
        use datafusion::prelude::SessionContext;

        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("denom", DataType::Int64, false),
            Field::new("mask", DataType::Boolean, true),
            Field::new(
                MatchMetadataColumn::Classifier.as_ref(),
                DataType::Utf8,
                true,
            ),
            Field::new(
                MatchMetadataColumn::MatchSequenceNumber.as_ref(),
                DataType::Int64,
                true,
            ),
            Field::new(
                MatchMetadataColumn::MatchNumber.as_ref(),
                DataType::Int64,
                true,
            ),
        ]))?);
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema,
        });
        let state = SessionContext::new().state();
        let planner = DefaultPhysicalPlanner::default();
        let metadata = Metadata::new().with("unit", "widgets");
        let fallible = Expr::Cast(Cast::new_from_field(
            Box::new(lit(1_i64) / col("denom")),
            Arc::new(Field::new("value", DataType::Int64, true).with_metadata(metadata)),
        ));
        for function in [
            mr_first_udwf(),
            mr_last_udwf(),
            mr_prev_udwf(),
            mr_next_udwf(),
        ] {
            let shift = function == mr_prev_udwf() || function == mr_next_udwf();
            for with_offset in [false, true] {
                for (value, needs_guard) in [
                    (fallible.clone(), true),
                    (datafusion::functions::math::random().call(vec![]), true),
                    (col("denom"), false),
                    (lit(42_i64), false),
                ] {
                    let mut args = vec![value.clone()];
                    if shift {
                        args.extend([lit(u64::from(with_offset)), lit(99_i64)]);
                        if with_offset {
                            args.extend([lit(true), lit(0_u64)]);
                        }
                    } else if with_offset {
                        args.push(lit(1_u64));
                    }
                    args.push(col("mask"));
                    let expected_args = args.clone();
                    let Expr::WindowFunction(mut window) = function.call(args) else {
                        unreachable!()
                    };
                    window.params.partition_by = vec![Expr::Column(Column::from_name(
                        MatchMetadataColumn::MatchNumber.as_ref(),
                    ))];
                    window.params.window_frame = causal_window_frame();
                    let original = Expr::WindowFunction(window);
                    let expected_field = original.to_field(input.schema().as_ref())?.1;
                    let (plan, bindings) = materialize_windows(
                        input.clone(),
                        std::slice::from_ref(&original),
                        [],
                    )?;
                    let output_col = bindings.column(&original)?;
                    let actual_field = plan.schema().field_from_column(&output_col)?;
                    assert_eq!(actual_field.data_type(), expected_field.data_type());
                    assert_eq!(actual_field.is_nullable(), expected_field.is_nullable());
                    assert_eq!(actual_field.metadata(), expected_field.metadata());
                    let physical = planner.create_physical_plan(&plan, &state).await?;
                    assert!(
                        physical.is::<WindowAggExec>()
                            || physical.is::<BoundedWindowAggExec>(),
                        "expected window operator, got {}",
                        physical.name()
                    );
                    let physical_schema = physical.schema();
                    let physical_field =
                        physical_schema.field_with_name(&output_col.name)?;
                    assert_eq!(physical_field.data_type(), expected_field.data_type());
                    assert_eq!(
                        physical_field.is_nullable(),
                        expected_field.is_nullable()
                    );
                    assert_eq!(physical_field.metadata(), expected_field.metadata());
                    let LogicalPlan::Window(window) = &plan else {
                        panic!("window plan")
                    };
                    let Expr::Alias(alias) = &window.window_expr[0] else {
                        panic!("window alias")
                    };
                    let Expr::WindowFunction(actual) = alias.expr.as_ref() else {
                        panic!("window expression")
                    };
                    assert_eq!(actual.params.args[1..], expected_args[1..]);
                    assert!(actual.params.filter.is_none());
                    if needs_guard {
                        let guarded = &actual.params.args[0];
                        let expected_value_field =
                            value.to_field(input.schema().as_ref())?.1;
                        assert_eq!(
                            guarded.metadata(input.schema())?,
                            value.metadata(input.schema())?
                        );
                        let physical_guarded = state
                            .create_physical_expr(guarded.clone(), input.schema())?;
                        assert_eq!(
                            physical_guarded
                                .return_field(input.schema().as_arrow())?
                                .metadata(),
                            expected_value_field.metadata()
                        );
                        let guarded = if expected_value_field.metadata().is_empty() {
                            guarded
                        } else {
                            let Expr::Cast(cast) = guarded else {
                                panic!(
                                    "metadata-bearing guard must wrap CASE in a target-field Cast"
                                );
                            };
                            assert_eq!(
                                cast.field.as_ref(),
                                &Field::new(
                                    "",
                                    expected_value_field.data_type().clone(),
                                    true,
                                )
                                .with_metadata(expected_value_field.metadata().clone())
                            );
                            cast.expr.as_ref()
                        };
                        let guard = if shift && with_offset {
                            let seq =
                                col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
                            let halo = if function == mr_prev_udwf() {
                                seq.clone()
                                    .lt(lit(MIN_VALID_MATCH_SEQUENCE_NUMBER))
                                    .and(seq.gt_eq(lit(-1_i64)))
                            } else {
                                let hi = MAX_VALID_MATCH_SEQUENCE_NUMBER;
                                seq.clone().gt(lit(hi)).and(seq.lt_eq(lit(hi + 1)))
                            };
                            is_matched_expr().or(col(
                                MatchMetadataColumn::MatchNumber.as_ref()
                            )
                            .is_not_null()
                            .and(halo))
                        } else {
                            col("mask")
                        };
                        assert_eq!(
                            guarded,
                            &Expr::Case(Case::new(
                                None,
                                vec![(Box::new(guard), Box::new(value))],
                                None,
                            ))
                        );
                    } else {
                        let expected = LogicalPlanBuilder::window_plan(
                            input.clone(),
                            bindings.aliased_expressions_from(0),
                        )?;
                        assert_eq!(
                            plan, expected,
                            "discardable values keep the original plan"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn match_edge_guards_require_a_mask_and_match_partition() -> Result<()> {
        use crate::functions::udwf::{mr_first_udwf, mr_last_udwf};

        let input = LogicalPlanBuilder::values(vec![vec![lit(7_i64)]])?
            .project(vec![
                col("column1").alias("denom"),
                lit(true).alias("mask"),
                lit(1_i64).alias(MatchMetadataColumn::MatchNumber.as_ref()),
            ])?
            .build()?;
        for function in [mr_first_udwf(), mr_last_udwf()] {
            for match_scoped in [false, true] {
                let value = lit(1_i64) / col("denom");
                let args = if match_scoped {
                    vec![value]
                } else {
                    vec![value, col("mask")]
                };
                let Expr::WindowFunction(mut window) = function.call(args) else {
                    unreachable!()
                };
                if match_scoped {
                    window.params.partition_by = vec![Expr::Column(Column::from_name(
                        MatchMetadataColumn::MatchNumber.as_ref(),
                    ))];
                }
                let original = Expr::WindowFunction(window);
                let (plan, bindings) =
                    materialize_windows(input.clone(), &[original], [])?;
                let expected = LogicalPlanBuilder::window_plan(
                    input.clone(),
                    bindings.aliased_expressions_from(0),
                )?;
                assert_eq!(plan, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn aliased_windows_retain_filter_and_nesting_errors() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(7_i64)]])?.build()?;
        let plain =
            lag_udwf().call(vec![col("column1"), lit(1_u64), lit(ScalarValue::Null)]);
        let Expr::WindowFunction(mut filtered) = plain.clone() else {
            unreachable!()
        };
        filtered.params.filter = Some(Box::new(lit(true)));
        let nested = lag_udwf().call(vec![plain, lit(1_u64), lit(ScalarValue::Null)]);
        for (expr, expected) in [
            (
                Expr::WindowFunction(filtered),
                "FILTER clause can only be used with aggregate window functions",
            ),
            (nested, "Window function calls cannot be nested"),
        ] {
            let error = match materialize_windows(input.clone(), &[expr], []) {
                Err(error) => error,
                Ok(_) => panic!("invalid window was accepted"),
            };
            assert!(error.to_string().contains(expected), "{error}");
        }
        Ok(())
    }

    #[test]
    fn rebase_non_literal_preserves_literals_while_rebasing_computed_keys() -> Result<()>
    {
        let mut bindings = ExprBindings::new(&DFSchema::empty(), []);
        let lit_expr = lit("a");
        let computed = col("price") + lit(1_i64);
        let lit_col = bindings.register(lit_expr.clone());
        let computed_col = bindings.register(computed.clone());

        assert_eq!(bindings.rebase(&lit_expr)?, Expr::Column(lit_col));
        assert_eq!(bindings.rebase_non_literal(&lit_expr)?, lit_expr);
        assert_eq!(
            bindings.rebase_non_literal(&computed)?,
            Expr::Column(computed_col.clone())
        );
        let get_field_call =
            datafusion::functions::core::get_field().call(vec![col("s"), lit("a")]);
        assert_eq!(
            bindings.rebase_non_literal(&get_field_call)?,
            get_field_call
        );
        assert_eq!(
            bindings.rebase_non_literal(&(computed + lit("a")))?,
            Expr::Column(computed_col) + lit("a")
        );
        Ok(())
    }

    #[test]
    fn guard_navigation_value_bounds_halo_depth_to_call_offset() -> Result<()> {
        use crate::core::{
            MAX_VALID_MATCH_SEQUENCE_NUMBER as HI, MIN_VALID_MATCH_SEQUENCE_NUMBER as LO,
        };
        use crate::planning::logical::is_matched_expr;

        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("denom", DataType::Int64, false),
            Field::new("mask", DataType::Boolean, true),
        ]))?;
        let val = lit(1_i64) / col("denom");
        let seq = col(MatchMetadataColumn::MatchSequenceNumber.as_ref());
        let in_match = |halo: Expr| {
            is_matched_expr().or(col(MatchMetadataColumn::MatchNumber.as_ref())
                .is_not_null()
                .and(halo))
        };
        let cases = [
            (lit(0_i64), true, col("mask")),
            (
                lit(2_u64),
                true,
                in_match(seq.clone().lt(lit(LO)).and(seq.clone().gt_eq(lit(-2_i64)))),
            ),
            (
                lit(2_i64),
                false,
                in_match(seq.clone().gt(lit(HI)).and(seq.clone().lt_eq(lit(HI + 2)))),
            ),
            (col("denom"), true, in_match(seq.clone().lt(lit(LO)))),
            (
                lit((HI as u64) + 2),
                false,
                in_match(seq.clone().gt(lit(HI))),
            ),
        ];
        for (offset, previous, expected) in cases {
            let mut args = vec![val.clone(), offset, lit(ScalarValue::Null), col("mask")];
            guard_navigation_value(&mut args, Some(3), previous, &schema)?;
            assert_eq!(
                args[0],
                Expr::Case(Case::new(
                    None,
                    vec![(Box::new(expected), Box::new(val.clone()))],
                    None
                ))
            );
        }
        // Compound anchors: PREV(FIRST(..., lo), k) / NEXT(LAST(..., lo), k)
        // shrink reachable halo depth by `lo` (0 => matched rows only).
        let compound_cases = [
            (lit(1_u64), true, true, 1_u64, is_matched_expr()),
            (lit(1_u64), false, false, 1_u64, is_matched_expr()),
            (
                lit(3_u64),
                true,
                true,
                1_u64,
                in_match(seq.clone().lt(lit(LO)).and(seq.clone().gt_eq(lit(-2_i64)))),
            ),
            (
                lit(1_u64),
                true,
                false,
                1_u64,
                in_match(seq.clone().lt(lit(LO)).and(seq.gt_eq(lit(-1_i64)))),
            ),
        ];
        for (offset, previous, is_first, lo, expected) in compound_cases {
            let expected_case = Expr::Case(Case::new(
                None,
                vec![(Box::new(expected), Box::new(val.clone()))],
                None,
            ));
            let mut udwf = vec![
                val.clone(),
                offset.clone(),
                lit(ScalarValue::Null),
                lit(is_first),
                lit(lo),
                col("mask"),
            ];
            guard_navigation_value(&mut udwf, Some(5), previous, &schema)?;
            assert_eq!(udwf[0], expected_case);
            for mask in [col("mask"), lit(true)] {
                let mut udaf = vec![
                    val.clone(),
                    offset.clone(),
                    lit(ScalarValue::Null),
                    mask,
                    lit(is_first),
                    lit(lo),
                ];
                guard_navigation_value(&mut udaf, Some(3), previous, &schema)?;
                assert_eq!(udaf[0], expected_case);
            }
        }
        Ok(())
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn sibling_navigation_measures_skip_unreachable_halo_rows() -> Result<()> {
        use datafusion::arrow::array::{Array, ArrayRef, Int64Array};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::SessionStateBuilder;

        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let seqs = Arc::new(Int64Array::from(vec![1_i64, 2, 3])) as ArrayRef;
        for (table, denoms, match_seq, dir, anchor, cond, expected_row) in [
            (
                "prev_t",
                vec![0_i64, 1, 1],
                3,
                "PREV",
                "FIRST",
                "seq >= 2",
                "| 1 | 1   |",
            ),
            (
                "next_t",
                vec![1_i64, 1, 0],
                1,
                "NEXT",
                "LAST",
                "seq <= 2",
                "| 1 | 3   |",
            ),
        ] {
            let batch = RecordBatch::try_from_iter(vec![
                ("seq", Arc::clone(&seqs)),
                ("denom", Arc::new(Int64Array::from(denoms)) as ArrayRef),
            ])?;
            ctx.register_batch(table, batch)?;
            for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH"] {
                let sql = format!(
                    "SELECT v, ctx FROM {table} MATCH_RECOGNIZE (ORDER BY seq \
                     MEASURES {dir}(1 / denom, 1) AS v, {dir}(seq, 2) AS ctx \
                     {rows} PATTERN (A) DEFINE A AS seq = {match_seq})"
                );
                let batches = ctx.sql(&sql).await?.collect().await?;
                datafusion::common::assert_batches_eq!(
                    [
                        "+---+-----+",
                        "| v | ctx |",
                        "+---+-----+",
                        expected_row,
                        "+---+-----+"
                    ],
                    &batches
                );
                let compound_sql = format!(
                    "SELECT v FROM {table} MATCH_RECOGNIZE (ORDER BY seq \
                     MEASURES {dir}({anchor}(1 / denom, 1), 1) AS v \
                     {rows} PATTERN (A+) DEFINE A AS {cond})"
                );
                let compound = ctx.sql(&compound_sql).await?.collect().await?;
                let expected = if rows.starts_with("ONE") {
                    vec!["+---+", "| v |", "+---+", "| 1 |", "+---+"]
                } else {
                    // Default ALL ROWS uses RUNNING semantics: row 1 has no
                    // offset-1 anchor yet (NULL), row 2 reads the matched row.
                    vec!["+---+", "| v |", "+---+", "|   |", "| 1 |", "+---+"]
                };
                datafusion::common::assert_batches_eq!(expected, &compound);
            }
        }
        // PREV/NEXT(MATCH_SEQUENCE_NUMBER(), 1) must mask internal halo
        // sentinels (-1 / MAX_VALID_MATCH_SEQUENCE_NUMBER + 1) to SQL NULL.
        let define_batches = ctx
            .sql(
                "SELECT seq FROM prev_t MATCH_RECOGNIZE (ORDER BY seq \
                 ALL ROWS PER MATCH PATTERN (A) \
                 DEFINE A AS seq = 2 AND NEXT(MATCH_SEQUENCE_NUMBER(), 1) IS NULL \
                 AND NEXT(MATCH_SEQUENCE_NUMBER() * 2, 1) IS NULL)",
            )
            .await?
            .collect()
            .await?;
        datafusion::common::assert_batches_eq!(
            ["+-----+", "| seq |", "+-----+", "| 2   |", "+-----+"],
            &define_batches
        );
        for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH"] {
            let m = ctx
                .sql(&format!(
                    "SELECT p, n FROM prev_t MATCH_RECOGNIZE (ORDER BY seq \
                     MEASURES PREV(MATCH_SEQUENCE_NUMBER(), 1) AS p, \
                              NEXT(MATCH_SEQUENCE_NUMBER(), 1) AS n \
                     {rows} PATTERN (A) DEFINE A AS seq = 2)"
                ))
                .await?
                .collect()
                .await?;
            datafusion::common::assert_batches_eq!(
                [
                    "+---+---+",
                    "| p | n |",
                    "+---+---+",
                    "|   |   |",
                    "+---+---+"
                ],
                &m
            );
        }
        // Bare measure over custom-named REE column in ALL ROWS WITH
        // UNMATCHED ROWS avoids nested CASE -> filter_run_end_array schema error.
        let ree_type = DataType::RunEndEncoded(
            Arc::new(Field::new("custom_runs", DataType::Int32, false)),
            Arc::new(Field::new("custom_vals", DataType::Int64, true)),
        );
        let ree = datafusion::arrow::array::RunArray::try_new(
            &datafusion::arrow::array::Int32Array::from(vec![1_i32, 3]),
            &Int64Array::from(vec![Some(10_i64), Some(20)]),
        )?
        .into_data()
        .into_builder()
        .data_type(ree_type.clone())
        .build()?;
        let ree_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("seq", DataType::Int64, false),
                Field::new("r", ree_type.clone(), true),
            ])),
            vec![Arc::clone(&seqs), datafusion::arrow::array::make_array(ree)],
        )?;
        ctx.register_batch("ree_t", ree_batch)?;
        // Drop outer `ORDER BY` so DataFusion does not add a multi-partition
        // `SortPreservingMergeExec` (upstream Arrow 60 REE interleave resets
        // custom child field names); `MatchRecognize` already preserves `seq`.
        let ree_out = ctx
            .sql(
                "SELECT seq, m FROM ree_t MATCH_RECOGNIZE (ORDER BY seq \
                 MEASURES r AS m ALL ROWS PER MATCH WITH UNMATCHED ROWS \
                 PATTERN (A) DEFINE A AS seq = 2)",
            )
            .await?
            .collect()
            .await?;
        assert_eq!(ree_out[0].schema().field(1).data_type(), &ree_type);
        datafusion::common::assert_batches_eq!(
            [
                "+-----+----+",
                "| seq | m  |",
                "+-----+----+",
                "| 1   |    |",
                "| 2   | 20 |",
                "| 3   |    |",
                "+-----+----+"
            ],
            &ree_out
        );
        Ok(())
    }

    #[test]
    fn widened_ree_guard_type_canonicalizes_non_column_struct_and_fsl() {
        let ree = |runs: &str, vals: &str, nullable: bool| {
            DataType::RunEndEncoded(
                Arc::new(Field::new(runs, DataType::Int32, false)),
                Arc::new(Field::new(vals, DataType::Int64, nullable)),
            )
        };
        let canonical = ree("run_ends", "values", true);
        let non_null = ree("run_ends", "values", false);
        let custom_nullable = ree("custom_runs", "custom_vals", true);
        let struct_of = |dt| DataType::Struct(vec![Field::new("r", dt, false)].into());
        let fsl_of = |dt, len| {
            DataType::FixedSizeList(Arc::new(Field::new("elem", dt, false)), len)
        };
        let expected_struct = struct_of(canonical.clone());
        let expected_fsl = fsl_of(canonical, 2);

        for inner in [non_null.clone(), custom_nullable] {
            let s = struct_of(inner.clone());
            assert_eq!(widened_ree_guard_type(&s, true), None);
            assert_eq!(
                widened_ree_guard_type(&s, false),
                Some(expected_struct.clone())
            );
            let f = fsl_of(inner, 2);
            assert_eq!(widened_ree_guard_type(&f, true), None);
            assert_eq!(
                widened_ree_guard_type(&f, false),
                Some(expected_fsl.clone())
            );
        }
        assert_eq!(
            widened_ree_guard_type(&struct_of(DataType::Int64), false),
            None
        );
        assert_eq!(widened_ree_guard_type(&expected_struct, false), None);
        assert_eq!(widened_ree_guard_type(&expected_fsl, false), None);
        assert_eq!(widened_ree_guard_type(&fsl_of(non_null, 0), false), None);
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn non_nullable_ree_guarded_measures_preserve_results() -> Result<()> {
        use datafusion::arrow::array::{
            Array, ArrayRef, FixedSizeListArray, Int32Array, Int64Array, RunArray,
            StructArray, make_array,
        };
        use datafusion::arrow::datatypes::{Fields, Metadata, UnionFields, UnionMode};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::common::assert_batches_eq;
        use datafusion::execution::SessionStateBuilder;

        let ree_dt = |runs: &str, vals: &str, value_type: DataType, nullable| {
            DataType::RunEndEncoded(
                Arc::new(Field::new(runs, DataType::Int32, false)),
                Arc::new(Field::new(vals, value_type, nullable)),
            )
        };
        let ree_type = ree_dt("run_ends", "values", DataType::Int64, false);
        let nullable_ree = ree_dt("run_ends", "values", DataType::Int64, true);
        let custom_nullable_ree =
            ree_dt("custom_runs", "custom_vals", DataType::Int64, true);
        let custom_ree = DataType::RunEndEncoded(
            Arc::new(
                Field::new("custom_runs", DataType::Int32, false)
                    .with_metadata(Metadata::new().with("runs_tag", "r")),
            ),
            Arc::new(
                Field::new("custom_vals", DataType::Int64, false)
                    .with_metadata(Metadata::new().with("vals_tag", "v")),
            ),
        );
        let ree_nested_ree_type = ree_dt(
            "outer_runs",
            "outer_vals",
            custom_nullable_ree.clone(),
            false,
        );
        let widened_ree_nested_ree_type =
            ree_dt("run_ends", "values", nullable_ree.clone(), true);
        let mixed_struct_fields: Fields = vec![
            Field::new("a", custom_ree.clone(), false),
            Field::new("b", custom_nullable_ree.clone(), true),
        ]
        .into();
        let ree_mixed_struct_type = ree_dt(
            "outer_runs",
            "outer_vals",
            DataType::Struct(mixed_struct_fields.clone()),
            true,
        );
        let widened_ree_mixed_struct_type = ree_dt(
            "run_ends",
            "values",
            DataType::Struct(
                vec![
                    Field::new("a", nullable_ree.clone(), false),
                    Field::new("b", nullable_ree.clone(), true),
                ]
                .into(),
            ),
            true,
        );
        let simple_union_type = DataType::Union(
            UnionFields::try_new(
                [0, 1],
                [
                    Field::new("i", DataType::Int64, true),
                    Field::new("j", DataType::Int64, true),
                ],
            )?,
            UnionMode::Sparse,
        );
        let ree_union_type =
            ree_dt("run_ends", "values", simple_union_type.clone(), false);
        let ree_dict_union_type = ree_dt(
            "run_ends",
            "values",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(simple_union_type)),
            false,
        );
        let struct_field_meta = Metadata::new().with("struct_tag", "s");
        let fsl_item_meta = Metadata::new().with("item_tag", "f");
        let struct_fields: Fields = vec![
            Field::new("r", custom_ree.clone(), false)
                .with_metadata(struct_field_meta.clone()),
        ]
        .into();
        let ree_struct_type = ree_dt(
            "outer_runs",
            "outer_vals",
            DataType::Struct(struct_fields.clone()),
            true,
        );
        let widened_ree_struct_type = ree_dt(
            "run_ends",
            "values",
            DataType::Struct(
                vec![
                    Field::new("r", nullable_ree.clone(), false)
                        .with_metadata(struct_field_meta),
                ]
                .into(),
            ),
            true,
        );
        let fsl_item_field = Arc::new(
            Field::new("elem", custom_ree.clone(), false)
                .with_metadata(fsl_item_meta.clone()),
        );
        let ree_fsl_type = ree_dt(
            "outer_runs",
            "outer_vals",
            DataType::FixedSizeList(Arc::clone(&fsl_item_field), 2),
            true,
        );
        let widened_ree_fsl_type = ree_dt(
            "run_ends",
            "values",
            DataType::FixedSizeList(
                Arc::new(
                    Field::new("elem", nullable_ree.clone(), false)
                        .with_metadata(fsl_item_meta),
                ),
                2,
            ),
            true,
        );
        let meta = Metadata::new().with("unit", "ticks");
        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("mask", DataType::Boolean, true),
            Field::new("r", ree_type.clone(), false).with_metadata(meta.clone()),
            Field::new("cr", custom_ree.clone(), false).with_metadata(meta.clone()),
            Field::new("rs", ree_struct_type.clone(), true).with_metadata(meta.clone()),
            Field::new("rf", ree_fsl_type.clone(), true).with_metadata(meta.clone()),
            Field::new("cn", custom_nullable_ree.clone(), true),
            Field::new(
                "s",
                DataType::Struct(vec![Field::new("r", ree_type.clone(), false)].into()),
                true,
            ),
            Field::new("ru", ree_union_type.clone(), false),
            Field::new("rdu", ree_dict_union_type.clone(), false),
        ]))?;
        assert_eq!(
            widened_ree_guard_type(
                &ree_dt("outer_runs", "outer_vals", custom_ree.clone(), true),
                true,
            ),
            Some(widened_ree_nested_ree_type.clone())
        );
        assert_eq!(
            widened_ree_guard_type(&ree_nested_ree_type, true),
            Some(widened_ree_nested_ree_type.clone())
        );
        assert_eq!(
            widened_ree_guard_type(&ree_mixed_struct_type, true),
            Some(widened_ree_mixed_struct_type.clone())
        );
        assert_eq!(
            widened_ree_guard_type(
                &ree_dt(
                    "outer_runs",
                    "outer_vals",
                    DataType::Struct(
                        vec![Field::new("b", custom_nullable_ree.clone(), true)].into(),
                    ),
                    false,
                ),
                true,
            ),
            Some(ree_dt(
                "run_ends",
                "values",
                DataType::Struct(
                    vec![Field::new("b", nullable_ree.clone(), true)].into(),
                ),
                true,
            ))
        );
        assert_eq!(widened_ree_guard_type(&custom_nullable_ree, true), None);
        assert_eq!(
            widened_ree_guard_type(&custom_nullable_ree, false),
            Some(nullable_ree.clone())
        );
        assert_eq!(widened_ree_guard_type(&nullable_ree, false), None);
        assert_eq!(widened_ree_guard_type(&ree_union_type, true), None);
        assert_eq!(widened_ree_guard_type(&ree_union_type, false), None);
        assert_eq!(widened_ree_guard_type(&ree_dict_union_type, true), None);
        assert_eq!(
            widened_ree_guard_type(&ree_struct_type, true),
            Some(widened_ree_struct_type.clone())
        );
        assert_eq!(
            widened_ree_guard_type(&ree_fsl_type, true),
            Some(widened_ree_fsl_type.clone())
        );
        assert_eq!(
            widened_ree_guard_type(
                &ree_dt(
                    "outer_runs",
                    "outer_vals",
                    DataType::FixedSizeList(Arc::clone(&fsl_item_field), 0),
                    true,
                ),
                true,
            ),
            None
        );
        assert_eq!(
            widened_ree_guard_type(
                &DataType::FixedSizeList(Arc::clone(&fsl_item_field), 2),
                true,
            ),
            None
        );
        for (col_name, expected_type) in [
            ("r", &nullable_ree),
            ("cr", &nullable_ree),
            ("rs", &widened_ree_struct_type),
            ("rf", &widened_ree_fsl_type),
        ] {
            let mut expr = col(col_name);
            guard_value_preserving_metadata(col("mask"), &mut expr, &schema)?;
            let (_, field) = expr.to_field(&schema)?;
            assert_eq!(
                (field.data_type(), field.metadata()),
                (expected_type, &meta)
            );
        }
        for col_name in ["cn", "s", "ru", "rdu"] {
            let mut expr = col(col_name);
            guard_value_preserving_metadata(col("mask"), &mut expr, &schema)?;
            assert_eq!(
                expr,
                Expr::Case(Case::new(
                    None,
                    vec![(Box::new(col("mask")), Box::new(col(col_name)))],
                    None,
                ))
            );
        }

        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let seq = Arc::new(Int64Array::from(vec![1_i64, 2, 3])) as ArrayRef;
        let vals = Int64Array::from(vec![10_i64, 20]);
        let make_ree =
            |runs: Vec<i32>, values: &dyn Array, dt: &DataType| -> Result<ArrayRef> {
                Ok(make_array(
                    RunArray::try_new(&Int32Array::from(runs), values)?
                        .into_data()
                        .into_builder()
                        .data_type(dt.clone())
                        .build()?,
                ))
            };
        let register = |table: &str,
                        col_name: &str,
                        dt: DataType,
                        nullable: bool,
                        array: ArrayRef|
         -> Result<()> {
            ctx.register_batch(
                table,
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![
                        Field::new("seq", DataType::Int64, false),
                        Field::new(col_name, dt, nullable),
                    ])),
                    vec![Arc::clone(&seq), array],
                )?,
            )?;
            Ok(())
        };
        for (table, dt, nullable) in [
            ("non_null_ree", ree_type.clone(), false),
            ("custom_non_null_ree", custom_ree.clone(), false),
            ("custom_nullable_ree", custom_nullable_ree.clone(), true),
        ] {
            let array = make_ree(vec![1, 3], &vals, &dt)?;
            register(table, "r", dt, nullable, array)?;
        }
        let cases: [(&str, &str, &str, usize, &[&str]); 2] = [
            (
                "c1, c2, f",
                "ONE ROW PER MATCH",
                "",
                2,
                &[
                    "+----+----+----+",
                    "| c1 | c2 | f  |",
                    "+----+----+----+",
                    "| 1  | 1  | 10 |",
                    "+----+----+----+",
                ],
            ),
            (
                "seq, c1, c2, f",
                "ALL ROWS PER MATCH WITH UNMATCHED ROWS",
                " ORDER BY seq",
                3,
                &[
                    "+-----+----+----+----+",
                    "| seq | c1 | c2 | f  |",
                    "+-----+----+----+----+",
                    "| 1   | 1  | 1  | 10 |",
                    "| 2   | 1  | 1  | 10 |",
                    "| 3   |    |    |    |",
                    "+-----+----+----+----+",
                ],
            ),
        ];
        for table in ["non_null_ree", "custom_non_null_ree", "custom_nullable_ree"] {
            for (select, mode, order, f_idx, expected) in cases {
                let sql = format!(
                    "SELECT {select} FROM {table} MATCH_RECOGNIZE (ORDER BY seq \
                     MEASURES COUNT(CASE WHEN TRUE THEN A.r ELSE A.r END) AS c1, \
                              COUNT(CASE WHEN A.seq > 0 THEN A.r ELSE A.r END) AS c2, \
                              FIRST(CASE WHEN TRUE THEN A.r ELSE A.r END) AS f \
                     {mode} PATTERN (A B) DEFINE A AS seq = 1, B AS seq = 2){order}"
                );
                let out = ctx.sql(&sql).await?.collect().await?;
                assert_eq!(out[0].schema().field(f_idx).data_type(), &nullable_ree);
                assert_batches_eq!(expected, &out);
            }
        }
        let custom_nullable_rows = ctx
            .sql(
                "SELECT seq, m, c FROM custom_nullable_ree MATCH_RECOGNIZE (ORDER BY seq \
                 MEASURES CASE WHEN seq > 0 THEN r ELSE r END AS m, \
                          CASE WHEN CLASSIFIER() IS NOT NULL THEN r END AS c \
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS \
                 PATTERN (A B) DEFINE A AS seq = 1, B AS seq = 2) ORDER BY seq",
            )
            .await?
            .collect()
            .await?;
        for col_idx in [1, 2] {
            assert_eq!(
                custom_nullable_rows[0].schema().field(col_idx).data_type(),
                &nullable_ree
            );
        }
        assert_batches_eq!(
            &[
                "+-----+----+----+",
                "| seq | m  | c  |",
                "+-----+----+----+",
                "| 1   | 10 | 10 |",
                "| 2   | 20 | 20 |",
                "| 3   |    |    |",
                "+-----+----+----+",
            ],
            &custom_nullable_rows
        );

        // Outer REE wrapping nested REE / Struct / non-empty FixedSizeList
        // reaching a non-nullable REE must canonicalize every reachable REE
        // before CASE/nullif.
        let struct_values = StructArray::try_new(
            struct_fields,
            vec![make_ree(vec![1, 2], &vals, &custom_ree)?],
            None,
        )?;
        let fsl_values = FixedSizeListArray::try_new(
            fsl_item_field,
            2,
            make_ree(vec![2, 4], &vals, &custom_ree)?,
            None,
        )?;
        let inner_nullable_ree = make_ree(vec![1, 2], &vals, &custom_nullable_ree)?;
        let mixed_struct_values = StructArray::try_new(
            mixed_struct_fields,
            vec![
                make_ree(vec![1, 2], &vals, &custom_ree)?,
                Arc::clone(&inner_nullable_ree),
            ],
            None,
        )?;
        let nested_cases: [(&str, &str, &str, &[&str]); 2] = [
            (
                "c1",
                "ONE ROW PER MATCH",
                "",
                &["+----+", "| c1 |", "+----+", "| 1  |", "+----+"],
            ),
            (
                "seq, c1",
                "ALL ROWS PER MATCH WITH UNMATCHED ROWS",
                " ORDER BY seq",
                &[
                    "+-----+----+",
                    "| seq | c1 |",
                    "+-----+----+",
                    "| 1   | 1  |",
                    "| 2   | 1  |",
                    "| 3   |    |",
                    "+-----+----+",
                ],
            ),
        ];
        for (table, values, dt, nullable, expected_dt) in [
            (
                "ree_struct",
                Arc::new(struct_values) as ArrayRef,
                ree_struct_type,
                true,
                &widened_ree_struct_type,
            ),
            (
                "ree_fsl",
                Arc::new(fsl_values) as ArrayRef,
                ree_fsl_type,
                true,
                &widened_ree_fsl_type,
            ),
            (
                "ree_nested_ree",
                inner_nullable_ree,
                ree_nested_ree_type,
                false,
                &widened_ree_nested_ree_type,
            ),
            (
                "ree_mixed_struct",
                Arc::new(mixed_struct_values) as ArrayRef,
                ree_mixed_struct_type,
                true,
                &widened_ree_mixed_struct_type,
            ),
        ] {
            let array = make_ree(vec![1, 3], values.as_ref(), &dt)?;
            register(table, "x", dt, nullable, array)?;
            for (select, mode, order, expected) in nested_cases {
                let out = ctx
                    .sql(&format!(
                        "SELECT {select} FROM {table} MATCH_RECOGNIZE (ORDER BY seq \
                         MEASURES COUNT(CASE WHEN TRUE THEN A.x ELSE A.x END) AS c1 \
                         {mode} PATTERN (A B) DEFINE A AS seq = 1, B AS seq = 2){order}"
                    ))
                    .await?
                    .collect()
                    .await?;
                assert_batches_eq!(expected, &out);
            }
            let first_out = ctx
                .sql(&format!(
                    "SELECT seq, f FROM {table} MATCH_RECOGNIZE (ORDER BY seq \
                     MEASURES FIRST(CASE WHEN TRUE THEN A.x ELSE A.x END) AS f \
                     ALL ROWS PER MATCH WITH UNMATCHED ROWS \
                     PATTERN (A B) DEFINE A AS seq = 1, B AS seq = 2)"
                ))
                .await?
                .collect()
                .await?;
            assert_eq!(first_out[0].schema().field(1).data_type(), expected_dt);
            assert_eq!(
                first_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
                3
            );
            assert_eq!(
                first_out
                    .iter()
                    .map(|batch| batch.column(1).logical_null_count())
                    .sum::<usize>(),
                1
            );
        }

        // Top-level Struct wrapping non-nullable or custom-named REE behind a
        // non-column measure must canonicalize inner REE fields before CASE
        // filtering/scattering (avoids SortExec::take panic and m['r'] mismatch).
        let expected_struct =
            DataType::Struct(vec![Field::new("r", nullable_ree.clone(), false)].into());
        let struct_cases: [(&str, &DataType, &[&str]); 2] = [
            (
                "seq, m",
                &expected_struct,
                &[
                    "+-----+---------+",
                    "| seq | m       |",
                    "+-----+---------+",
                    "| 1   | {r: 10} |",
                    "| 2   | {r: 20} |",
                    "| 3   |         |",
                    "+-----+---------+",
                ],
            ),
            (
                "seq, m['r'] AS r",
                &nullable_ree,
                &[
                    "+-----+----+",
                    "| seq | r  |",
                    "+-----+----+",
                    "| 1   | 10 |",
                    "| 2   | 20 |",
                    "| 3   |    |",
                    "+-----+----+",
                ],
            ),
        ];
        for (table, r_dt) in [
            ("struct_non_null_ree", ree_type),
            ("struct_custom_nullable_ree", custom_nullable_ree),
        ] {
            let s_fields: Fields = vec![Field::new("r", r_dt.clone(), false)].into();
            let s_array = Arc::new(StructArray::try_new(
                s_fields.clone(),
                vec![make_ree(vec![1, 3], &vals, &r_dt)?],
                None,
            )?) as ArrayRef;
            register(table, "s", DataType::Struct(s_fields), true, s_array)?;
            let mr = format!(
                "FROM {table} MATCH_RECOGNIZE (ORDER BY seq \
                 MEASURES CASE WHEN seq > 0 THEN s ELSE s END AS m \
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS \
                 PATTERN (A B) DEFINE A AS seq = 1, B AS seq = 2) ORDER BY seq"
            );
            for (proj, expected_dt, expected_rows) in struct_cases {
                let out = ctx
                    .sql(&format!("SELECT {proj} {mr}"))
                    .await?
                    .collect()
                    .await?;
                assert_eq!(out[0].schema().field(1).data_type(), expected_dt);
                assert_batches_eq!(expected_rows, &out);
            }
        }
        Ok(())
    }
}
