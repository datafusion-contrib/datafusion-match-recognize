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

//! Recover the current source input without moving row-changing boundaries.

use std::borrow::Cow;

use super::*;
use crate::core::{MatchMetadataColumn, classifier_bits_col_name, symbol_col_name};
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion::logical_expr::simplify::SimplifyContext;
use datafusion::logical_expr::{
    ExprSchemable, Filter, Limit, Operator, Projection, Sort, SubqueryAlias,
    TableScanBuilder, Volatility, Window, lit,
};
use datafusion::optimizer::simplify_expressions::ExprSimplifier;

/// Derive the input relation to use when exporting a matcher node.
///
/// This removes identity projections and generated windows used to prepare
/// matching. Filters and other source operators remain in their current place.
/// Custom producers must export this relation alongside the detail returned by
/// [`encode_match_recognize_detail`].
///
/// # Errors
///
/// Returns an error if the node has no retained source, source references cannot
/// be recovered, or a rewrite interleaves row-changing operations with matcher
/// preparation. Recomputing navigation across such a boundary can change rows.
pub fn export_input(node: &MatchRecognize) -> Result<LogicalPlan> {
    let source = node.bound_source().ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE Substrait export requires the logical node's retained BoundMatchSource"
                .into(),
        )
    })?;
    let spec = source.canonical_spec().as_spec();
    let mut required = BTreeSet::new();
    for expression in spec
        .partition_by
        .iter()
        .chain(spec.order_by.iter().map(|sort| &sort.expr))
        .chain(
            spec.definitions
                .iter()
                .map(|definition| &definition.predicate),
        )
        .chain(spec.measures.iter().map(|measure| &measure.expression))
    {
        collect_columns(expression, &mut required)?;
    }
    // Visible source values matter even when no predicate or measure uses them.
    for &index in node.program().output().spec().passthrough_input_indices() {
        let (qualifier, field) = node.input().schema().qualified_field(index);
        let column = Column::new(qualifier.cloned(), field.name());
        if source
            .input()
            .schema()
            .qualified_field_from_column(&column)
            .is_ok()
        {
            required.insert(column);
        }
    }

    let mut input = node.input();
    loop {
        // A source projection or window can itself expose only source fields.
        // Keep it rather than peeling into columns excluded by its contract.
        if has_columns(input.schema(), &required)
            && source_fields_only(input.schema(), source.input().schema())
        {
            return Ok(input.clone());
        }
        let child = match input {
            LogicalPlan::Projection(projection) => {
                let Some((_, peeled)) = try_peel_projection(
                    projection,
                    &required,
                    node,
                    source.input().schema(),
                    false,
                )?
                else {
                    break;
                };
                peeled.as_ref()
            }
            LogicalPlan::Window(_) => {
                let source_schema = source.input().schema();
                let is_caller_window = |w: &Window| {
                    w.window_expr
                        .iter()
                        .any(|e| node.prepared_expr(&e.qualified_name().1).is_none())
                };
                // Collect consecutive matcher-prepared windows, stopping at a
                // clean source boundary or a caller-owned window carrying CSE
                // helper columns.
                let mut windows = Vec::new();
                let mut below = input;
                while let LogicalPlan::Window(inner) = below {
                    if (source_fields_only(below.schema(), source_schema)
                        && (has_columns(below.schema(), &required)
                            || is_caller_window(inner)))
                        || (is_caller_window(inner)
                            && source_fields_plus_cse(below.schema(), source_schema))
                    {
                        break;
                    }
                    windows.push(inner);
                    below = inner.input.as_ref();
                }
                let mut wrapped_caller = None;
                let (cse, window_input) = match below {
                    LogicalPlan::Window(caller_win)
                        if is_caller_window(caller_win)
                            && source_fields_plus_cse(below.schema(), source_schema) =>
                    {
                        let Some((wrapped, cse_layers)) = wrap_caller_window_without_cse(
                            below,
                            &required,
                            source_schema,
                        )?
                        else {
                            return plan_err!(
                                "MATCH_RECOGNIZE Substrait export cannot preserve rewritten CSE projection below caller window"
                            );
                        };
                        wrapped_caller = Some(wrapped);
                        (WindowCse::UnderCaller(cse_layers), below)
                    }
                    LogicalPlan::Projection(cse_proj)
                        if is_cse_projection(cse_proj, source_schema) =>
                    {
                        let Some((cse_exprs, child_plan)) = try_peel_projection(
                            cse_proj,
                            &required,
                            node,
                            source_schema,
                            true,
                        )?
                        else {
                            return plan_err!(
                                "MATCH_RECOGNIZE Substrait export cannot preserve rewritten CSE projection below prepared window"
                            );
                        };
                        (
                            WindowCse::Peeled(cse_proj.schema.as_ref(), cse_exprs),
                            child_plan.as_ref(),
                        )
                    }
                    _ => (WindowCse::None, below),
                };
                // Source windows remain above the boundary checked earlier.
                // Validate peeled windows bottom-up against the schema below them.
                let recovered_window_input = if wrapped_caller.is_none()
                    && !has_columns(window_input.schema(), &required)
                {
                    recover_pruned_columns_for_validation(
                        window_input,
                        &required,
                        source_schema,
                        node,
                    )?
                } else {
                    None
                };
                let mut current_schema = Cow::Borrowed(
                    wrapped_caller
                        .as_ref()
                        .or(recovered_window_input.as_ref())
                        .map_or(window_input.schema().as_ref(), |p| p.schema().as_ref()),
                );
                let total = windows.len();
                for (layer_idx, layer) in windows.into_iter().rev().enumerate() {
                    let window_exprs = match &cse {
                        WindowCse::Peeled(cse_schema, cse_exprs) => {
                            Cow::Owned(inline_projection_exprs(
                                layer.window_expr.clone(),
                                cse_schema,
                                cse_exprs,
                                None,
                            )?)
                        }
                        WindowCse::UnderCaller(cse_layers) => {
                            let mut exprs = layer.window_expr.clone();
                            for cse_proj in cse_layers {
                                exprs = inline_projection_exprs(
                                    exprs,
                                    &cse_proj.schema,
                                    &cse_proj.expr,
                                    Some(source_schema),
                                )?;
                            }
                            Cow::Owned(exprs)
                        }
                        WindowCse::None => Cow::Borrowed(layer.window_expr.as_slice()),
                    };
                    for expr in window_exprs.as_ref() {
                        let (_, name) = expr.qualified_name();
                        let unchanged = match node.prepared_expr(&name) {
                            Some(expected) => {
                                let expected = inline_missing_prepared_exprs(
                                    expected.clone(),
                                    current_schema.as_ref(),
                                    node,
                                )?;
                                same_prepared_expression(
                                    &expr.clone().unalias(),
                                    &expected,
                                    current_schema.as_ref(),
                                )?
                            }
                            None => false,
                        };
                        if !unchanged {
                            return plan_err!(
                                "MATCH_RECOGNIZE Substrait export cannot preserve rewritten prepared window '{name}'"
                            );
                        }
                    }
                    if layer_idx + 1 < total {
                        let added_start = layer.input.schema().fields().len();
                        let fields = current_schema
                            .iter()
                            .chain(layer.schema.iter().skip(added_start))
                            .map(|(q, f)| (q.cloned(), Arc::clone(f)))
                            .collect();
                        current_schema = Cow::Owned(DFSchema::new_with_metadata(
                            fields,
                            current_schema.metadata().clone(),
                        )?);
                    }
                }
                drop(current_schema);
                if let Some(wrapped) = wrapped_caller {
                    return Ok(wrapped);
                }
                if total == 0 {
                    break;
                }
                window_input
            }
            _ => break,
        };
        input = child;
    }
    let input = if !has_columns(input.schema(), &required)
        && let Some(recovered) =
            recover_pruned_table_scan(input, &required, source.input().schema())?
    {
        Cow::Owned(recovered)
    } else {
        Cow::Borrowed(input)
    };
    for column in &required {
        input.schema().qualified_field_from_column(column).map_err(|error| {
            datafusion::common::DataFusionError::Plan(format!(
                "MATCH_RECOGNIZE Substrait export cannot recover source column '{column}' from the current input: {error}"
            ))
        })?;
    }
    // A retained boundary above prepared fields would change when those fields
    // are recalculated. In particular, LAG/LEAD must see the same row population.
    for (qualifier, field) in input.schema().iter() {
        let column = Column::new(qualifier.cloned(), field.name());
        if source
            .input()
            .schema()
            .qualified_field_from_column(&column)
            .is_err()
        {
            return plan_err!(
                "MATCH_RECOGNIZE Substrait export cannot preserve a rewritten input boundary containing prepared column '{column}'"
            );
        }
    }
    Ok(input.into_owned())
}

fn collect_columns(
    expression: &BoundMatchExpr,
    columns: &mut BTreeSet<Column>,
) -> Result<()> {
    match expression {
        BoundMatchExpr::InputExpr(expression) => {
            columns.extend(expression.column_refs().into_iter().cloned());
        }
        BoundMatchExpr::InputColumn(column) => {
            columns.insert(column.clone());
        }
        BoundMatchExpr::PatternField(field) => {
            columns.insert(field.column.clone());
        }
        _ => {}
    }
    expression.try_for_each_child(|child| collect_columns(child, columns))
}

fn has_columns(schema: &DFSchema, columns: &BTreeSet<Column>) -> bool {
    columns
        .iter()
        .all(|column| schema.qualified_field_from_column(column).is_ok())
}

fn source_fields_only(schema: &DFSchema, source: &DFSchema) -> bool {
    schema.iter().all(|(qualifier, field)| {
        source
            .qualified_field_from_column(&Column::new(qualifier.cloned(), field.name()))
            .is_ok()
    })
}

/// Widen a pruned `TableScan.projection` beneath safe single-input wrappers
/// (`SubqueryAlias`, `Filter`, `Limit`, `Sort`, `Window`) to recover required
/// source columns dropped by projection pushdown.
fn recover_pruned_table_scan(
    plan: &LogicalPlan,
    required: &BTreeSet<Column>,
    source: &DFSchema,
) -> Result<Option<LogicalPlan>> {
    recover_pruned_columns(plan, required, source, None)
}

/// Like [`recover_pruned_table_scan`], but for intermediate schema validation
/// only: also passes through verified CSE or matcher-prepared projections that
/// sit beneath `Window` layers and pruned unused source columns.
fn recover_pruned_columns_for_validation(
    plan: &LogicalPlan,
    required: &BTreeSet<Column>,
    source: &DFSchema,
    node: &MatchRecognize,
) -> Result<Option<LogicalPlan>> {
    recover_pruned_columns(plan, required, source, Some(node))
}

fn recover_pruned_columns(
    plan: &LogicalPlan,
    required: &BTreeSet<Column>,
    source: &DFSchema,
    validation_node: Option<&MatchRecognize>,
) -> Result<Option<LogicalPlan>> {
    if has_columns(plan.schema(), required) {
        return Ok(None);
    }
    let missing: Vec<&Column> = required
        .iter()
        .filter(|column| plan.schema().qualified_field_from_column(column).is_err())
        .collect();
    recover_pruned_table_scan_inner(plan, &missing, source, None, validation_node)
}

fn recover_pruned_table_scan_inner(
    plan: &LogicalPlan,
    missing: &[&Column],
    source: &DFSchema,
    outer_alias: Option<&TableReference>,
    validation_node: Option<&MatchRecognize>,
) -> Result<Option<LogicalPlan>> {
    match plan {
        LogicalPlan::SubqueryAlias(alias) => {
            let Some(child) = recover_pruned_table_scan_inner(
                alias.input.as_ref(),
                missing,
                source,
                outer_alias.or(Some(&alias.alias)),
                None,
            )?
            else {
                return Ok(None);
            };
            Ok(Some(LogicalPlan::SubqueryAlias(SubqueryAlias::try_new(
                Arc::new(child),
                alias.alias.clone(),
            )?)))
        }
        LogicalPlan::Filter(filter) => {
            let Some(child) = recover_pruned_table_scan_inner(
                filter.input.as_ref(),
                missing,
                source,
                outer_alias,
                None,
            )?
            else {
                return Ok(None);
            };
            Ok(Some(LogicalPlan::Filter(Filter::try_new(
                filter.predicate.clone(),
                Arc::new(child),
            )?)))
        }
        LogicalPlan::Limit(limit) => {
            let Some(child) = recover_pruned_table_scan_inner(
                limit.input.as_ref(),
                missing,
                source,
                outer_alias,
                None,
            )?
            else {
                return Ok(None);
            };
            Ok(Some(LogicalPlan::Limit(Limit {
                skip: limit.skip.clone(),
                fetch: limit.fetch.clone(),
                input: Arc::new(child),
            })))
        }
        LogicalPlan::Sort(sort) => {
            let Some(child) = recover_pruned_table_scan_inner(
                sort.input.as_ref(),
                missing,
                source,
                outer_alias,
                None,
            )?
            else {
                return Ok(None);
            };
            Ok(Some(LogicalPlan::Sort(Sort {
                expr: sort.expr.clone(),
                input: Arc::new(child),
                fetch: sort.fetch,
            })))
        }
        LogicalPlan::Window(window) => {
            let Some(child) = recover_pruned_table_scan_inner(
                window.input.as_ref(),
                missing,
                source,
                outer_alias,
                validation_node,
            )?
            else {
                return Ok(None);
            };
            Ok(Some(LogicalPlan::Window(Window::try_new(
                window.window_expr.clone(),
                Arc::new(child),
            )?)))
        }
        LogicalPlan::Projection(projection) => {
            let Some(node) = validation_node else {
                return Ok(None);
            };
            let child_schema = projection.input.schema();
            let mut has_helper = false;
            for (index, (q, f)) in projection.schema.iter().enumerate() {
                let col = Column::new(q.cloned(), f.name());
                if is_cse_field(q, f, source)
                    || (q.is_none()
                        && source.qualified_field_from_column(&col).is_err()
                        && is_prepared_projection_field(node, f.name()))
                {
                    has_helper = true;
                    continue;
                }
                if source.qualified_field_from_column(&col).is_err() {
                    return Ok(None);
                }
                let Expr::Column(projected) = projection.expr[index].clone().unalias()
                else {
                    return Ok(None);
                };
                let (Ok(projected_field), Ok(expected_field)) = (
                    child_schema.qualified_field_from_column(&projected),
                    child_schema.qualified_field_from_column(&col),
                ) else {
                    return Ok(None);
                };
                if projected_field != expected_field {
                    return Ok(None);
                }
            }
            if !has_helper {
                return Ok(None);
            }
            let child_missing: Vec<&Column> = missing
                .iter()
                .copied()
                .filter(|col| child_schema.qualified_field_from_column(col).is_err())
                .collect();
            let effective_child = if child_missing.is_empty() {
                Cow::Borrowed(projection.input.as_ref())
            } else {
                let Some(recovered) = recover_pruned_table_scan_inner(
                    projection.input.as_ref(),
                    &child_missing,
                    source,
                    outer_alias,
                    validation_node,
                )?
                else {
                    return Ok(None);
                };
                Cow::Owned(recovered)
            };
            let mut exprs = projection.expr.clone();
            let mut added = BTreeSet::new();
            for &col in missing {
                let (Ok((u_q, u_f)), Ok((s_q, s_f))) = (
                    effective_child.schema().qualified_field_from_column(col),
                    source.qualified_field_from_column(col),
                ) else {
                    return Ok(None);
                };
                if u_q != s_q
                    || u_f.name() != s_f.name()
                    || u_f.data_type() != s_f.data_type()
                    || u_f.is_nullable() != s_f.is_nullable()
                {
                    return Ok(None);
                }
                let recovered_col = Column::new(u_q.cloned(), u_f.name());
                if projection.schema.index_of_column(&recovered_col).is_err()
                    && added.insert(recovered_col.clone())
                {
                    exprs.push(Expr::Column(recovered_col));
                }
            }
            if added.is_empty() && matches!(effective_child, Cow::Borrowed(_)) {
                return Ok(None);
            }
            Ok(Some(LogicalPlan::Projection(Projection::try_new(
                exprs,
                Arc::new(effective_child.into_owned()),
            )?)))
        }
        LogicalPlan::TableScan(scan) => {
            let Some(existing_proj) = &scan.projection else {
                return Ok(None);
            };
            let exposed_qualifier = outer_alias.unwrap_or(&scan.table_name);
            let table_schema = scan.source.schema();
            let mut widened = existing_proj.clone();
            for &column in missing {
                let Ok((source_qualifier, source_field)) =
                    source.qualified_field_from_column(column)
                else {
                    return Ok(None);
                };
                if !source_qualifier
                    .is_some_and(|qualifier| exposed_qualifier.resolved_eq(qualifier))
                    || column
                        .relation
                        .as_ref()
                        .is_some_and(|relation| !relation.resolved_eq(exposed_qualifier))
                {
                    return Ok(None);
                }
                let mut matches = table_schema
                    .fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, field)| field.name() == source_field.name());
                let (Some((index, scan_field)), None) = (matches.next(), matches.next())
                else {
                    return Ok(None);
                };
                if scan_field.data_type() != source_field.data_type()
                    || scan_field.is_nullable() != source_field.is_nullable()
                {
                    return Ok(None);
                }
                if !widened.contains(&index) {
                    widened.push(index);
                }
            }
            if widened.len() == existing_proj.len() {
                return Ok(None);
            }
            let rebuilt = TableScanBuilder::from(scan.clone())
                .with_projection(Some(widened))
                .build()?;
            Ok(Some(LogicalPlan::TableScan(rebuilt)))
        }
        _ => Ok(None),
    }
}

enum WindowCse<'a> {
    None,
    Peeled(&'a DFSchema, Vec<Expr>),
    UnderCaller(Vec<&'a Projection>),
}

fn is_cse_field(
    qualifier: Option<&TableReference>,
    field: &Field,
    source: &DFSchema,
) -> bool {
    qualifier.is_none()
        && field.name().starts_with("__common_expr_")
        && source
            .qualified_field_from_column(&Column::new(
                None::<TableReference>,
                field.name(),
            ))
            .is_err()
}

fn source_fields_plus_cse(schema: &DFSchema, source: &DFSchema) -> bool {
    let mut has_cse = false;
    for (qualifier, field) in schema.iter() {
        if is_cse_field(qualifier, field, source) {
            has_cse = true;
        } else if source
            .qualified_field_from_column(&Column::new(qualifier.cloned(), field.name()))
            .is_err()
        {
            return false;
        }
    }
    has_cse
}

fn is_cse_projection(projection: &Projection, source: &DFSchema) -> bool {
    projection
        .schema
        .iter()
        .any(|(q, f)| is_cse_field(q, f, source))
}

fn wrap_caller_window_without_cse<'a>(
    below: &'a LogicalPlan,
    required: &BTreeSet<Column>,
    source_schema: &DFSchema,
) -> Result<Option<(LogicalPlan, Vec<&'a Projection>)>> {
    let mut caller_windows = Vec::new();
    let mut cursor = below;
    while let LogicalPlan::Window(w) = cursor {
        caller_windows.push(w);
        cursor = w.input.as_ref();
    }
    let mut cse_layers = Vec::new();
    while let LogicalPlan::Projection(cse_proj) = cursor {
        if !is_cse_projection(cse_proj, source_schema) {
            break;
        }
        cse_layers.push(cse_proj);
        cursor = cse_proj.input.as_ref();
    }
    if cse_layers.is_empty() {
        return Ok(None);
    }
    let missing: Vec<&Column> = required
        .iter()
        .filter(|col| below.schema().qualified_field_from_column(col).is_err())
        .collect();
    // When inlining CSE expressions from below a caller window into matcher
    // windows validated against `below.schema()`, every non-CSE column
    // referenced by those CSE expressions (and all non-CSE columns when
    // rebuilding layers to recover pruned `missing` columns) must pass through
    // identically so inlining never aliases a rewritten or re-qualified column.
    let mut cse_referenced = BTreeSet::new();
    for cse_proj in &cse_layers {
        for (index, (q, f)) in cse_proj.schema.iter().enumerate() {
            if is_cse_field(q, f, source_schema) {
                for col in cse_proj.expr[index].column_refs() {
                    cse_referenced.insert(col.name.clone());
                }
            }
        }
    }
    for cse_proj in &cse_layers {
        let child_schema = cse_proj.input.schema();
        for (index, (q, f)) in cse_proj.schema.iter().enumerate() {
            if is_cse_field(q, f, source_schema) {
                continue;
            }
            let col = Column::new(q.cloned(), f.name());
            if missing.is_empty() && !cse_referenced.contains(f.name()) {
                continue;
            }
            let Expr::Column(projected) = cse_proj.expr[index].clone().unalias() else {
                return Ok(None);
            };
            let (Ok(projected_field), Ok(expected_field)) = (
                child_schema.qualified_field_from_column(&projected),
                child_schema.qualified_field_from_column(&col),
            ) else {
                return Ok(None);
            };
            if projected_field != expected_field {
                return Ok(None);
            }
        }
    }
    let rebuilt = if missing.is_empty() {
        Arc::new(below.clone())
    } else {
        // Recover DEFINE-only source columns pruned from pure CSE helper
        // projections and any pruned `TableScan` beneath them.
        let missing_required: BTreeSet<Column> =
            missing.iter().copied().cloned().collect();
        let recovered_cursor =
            recover_pruned_table_scan(cursor, &missing_required, source_schema)?;
        let effective_cursor = recovered_cursor.as_ref().unwrap_or(cursor);
        let mut recovered = BTreeSet::new();
        for col in missing {
            let (Ok((u_q, u_f)), Ok((s_q, s_f))) = (
                effective_cursor.schema().qualified_field_from_column(col),
                source_schema.qualified_field_from_column(col),
            ) else {
                return Ok(None);
            };
            if u_q != s_q
                || u_f.name() != s_f.name()
                || u_f.data_type() != s_f.data_type()
                || u_f.is_nullable() != s_f.is_nullable()
            {
                return Ok(None);
            }
            recovered.insert(Column::new(u_q.cloned(), u_f.name()));
        }
        let mut plan = Arc::new(recovered_cursor.unwrap_or_else(|| cursor.clone()));
        for cse_proj in cse_layers.iter().rev() {
            let mut exprs = cse_proj.expr.clone();
            for col in &recovered {
                if cse_proj.schema.index_of_column(col).is_err() {
                    exprs.push(Expr::Column(col.clone()));
                }
            }
            plan = Arc::new(LogicalPlan::Projection(Projection::try_new(exprs, plan)?));
        }
        for caller_win in caller_windows.iter().rev() {
            plan = Arc::new(LogicalPlan::Window(Window::try_new(
                caller_win.window_expr.clone(),
                plan,
            )?));
        }
        plan
    };
    let proj_exprs = rebuilt
        .schema()
        .iter()
        .filter(|&(q, f)| !is_cse_field(q, f, source_schema))
        .map(|(q, f)| Expr::Column(Column::new(q.cloned(), f.name())))
        .collect();
    let wrapped = LogicalPlan::Projection(Projection::try_new(proj_exprs, rebuilt)?);
    Ok(Some((wrapped, cse_layers)))
}

fn inline_projection_exprs(
    exprs: Vec<Expr>,
    schema: &DFSchema,
    projection_exprs: &[Expr],
    cse_only_source: Option<&DFSchema>,
) -> Result<Vec<Expr>> {
    exprs
        .into_iter()
        .map(|expr| {
            expr.transform_up(|sub| match sub {
                Expr::Column(col) => match schema.index_of_column(&col) {
                    Ok(idx)
                        if cse_only_source.is_none_or(|source| {
                            let (q, f) = schema.qualified_field(idx);
                            is_cse_field(q, f, source)
                        }) =>
                    {
                        Ok(Transformed::yes(projection_exprs[idx].clone().unalias()))
                    }
                    _ => Ok(Transformed::no(Expr::Column(col))),
                },
                other => Ok(Transformed::no(other)),
            })
            .data()
        })
        .collect()
}

/// Inline DataFusion's `__common_expr_*` CSE helper projections into `projection`
/// so rewritten prepared predicates validate against the underlying schema.
fn compose_cse_projections<'a>(
    projection: &'a Projection,
    source: &DFSchema,
) -> Result<(Vec<Expr>, &'a Arc<LogicalPlan>)> {
    let mut exprs = projection.expr.clone();
    let mut child = &projection.input;
    while let LogicalPlan::Projection(inner) = child.as_ref() {
        if !is_cse_projection(inner, source) {
            break;
        }
        exprs = inline_projection_exprs(exprs, &inner.schema, &inner.expr, None)?;
        child = &inner.input;
    }
    Ok((exprs, child))
}

fn try_peel_projection<'a>(
    projection: &'a Projection,
    required: &BTreeSet<Column>,
    node: &MatchRecognize,
    source: &DFSchema,
    allow_cse: bool,
) -> Result<Option<(Vec<Expr>, &'a Arc<LogicalPlan>)>> {
    let (exprs, child_plan) = compose_cse_projections(projection, source)?;
    let child = child_plan.schema();
    let recovered_child = if !has_columns(child, required) {
        recover_pruned_columns_for_validation(
            child_plan.as_ref(),
            required,
            source,
            node,
        )?
    } else {
        None
    };
    let validation_schema = recovered_child
        .as_ref()
        .map_or(child.as_ref(), |plan| plan.schema().as_ref());
    // Required source columns can be pruned across several preparation layers.
    // Validate each layer, then require those columns at the recovered boundary.
    validate_prepared_projection(
        &projection.schema,
        &exprs,
        validation_schema,
        node,
        source,
        allow_cse,
    )?;
    for column in required {
        // Optimizer pruning can remove a DEFINE input here while its child still
        // supplies it to a static predicate. Recover it by peeling this layer.
        let Ok(index) = projection.schema.index_of_column(column) else {
            continue;
        };
        let Expr::Column(projected) = exprs[index].clone().unalias() else {
            return Ok(None);
        };
        let (Ok(projected_field), Ok(required_field)) = (
            child.qualified_field_from_column(&projected),
            child.qualified_field_from_column(column),
        ) else {
            return Ok(None);
        };
        if projected_field != required_field {
            return Ok(None);
        }
    }
    Ok(Some((exprs, child_plan)))
}

fn validate_prepared_projection(
    schema: &DFSchema,
    exprs: &[Expr],
    child: &DFSchema,
    node: &MatchRecognize,
    source: &DFSchema,
    allow_cse: bool,
) -> Result<()> {
    for (index, (qualifier, field)) in schema.iter().enumerate() {
        let column = Column::new(qualifier.cloned(), field.name());
        if source.qualified_field_from_column(&column).is_ok()
            || (allow_cse && is_cse_field(qualifier, field, source))
        {
            continue;
        }
        let actual = exprs[index].clone().unalias();
        let unchanged = if let Ok(original) = child.qualified_field_from_column(&column) {
            matches!(&actual, Expr::Column(projected)
                if child.qualified_field_from_column(projected)? == original)
        } else if let Some(symbol) = node
            .program()
            .symbols()
            .iter()
            .find(|symbol| symbol_col_name(symbol.name()) == *field.name())
        {
            let expected = match symbol.predicate().static_expr() {
                _ if symbol.demanded_expr().is_some() => lit(true),
                Some(expr) => {
                    let expr = inline_missing_prepared_exprs(expr.clone(), child, node)?;
                    crate::planning::static_define_predicate_expr(&expr, child)?
                }
                None => lit(true),
            };
            same_prepared_expression(&actual, &expected, child)?
        } else if let Some(expected) = prepared_expression(node, field.name()) {
            let expected = inline_missing_prepared_exprs(expected.clone(), child, node)?;
            same_prepared_expression(&actual, &expected, child)?
        } else {
            // Initial preparation also introduces runtime-owned literal placeholders.
            is_runtime_placeholder_column(node, field.name())
                && matches!(actual, Expr::Literal(..))
        };
        if !unchanged {
            return plan_err!(
                "MATCH_RECOGNIZE Substrait export cannot preserve rewritten prepared column '{column}': current expression {actual:?}, retained preparation {:?}",
                prepared_expression(node, field.name())
            );
        }
    }
    Ok(())
}

fn is_prepared_projection_field(node: &MatchRecognize, name: &str) -> bool {
    node.program()
        .symbols()
        .iter()
        .any(|symbol| symbol_col_name(symbol.name()) == name)
        || prepared_expression(node, name).is_some()
        || is_runtime_placeholder_column(node, name)
}

fn is_runtime_placeholder_column(node: &MatchRecognize, name: &str) -> bool {
    MatchMetadataColumn::all()
        .iter()
        .any(|column| column.as_ref() == name)
        || node
            .program()
            .symbols()
            .iter()
            .any(|symbol| classifier_bits_col_name(symbol.name()) == name)
        || node
            .program()
            .managed_aggregates()
            .iter()
            .any(|aggregate| aggregate.column_name() == name)
}

/// Compare retained preparation at the current input types.
///
/// First apply DataFusion's type coercion to the retained expression. If the
/// optimized projection still differs, delegate safe, non-fallible subtrees
/// (bound columns, lossless widening casts over safe subtrees, pure literals,
/// wrapping integer `+`/`-`/`*`, safe integer `/` and `%` by literal divisors,
/// overflow-free `Decimal128` `+`/`-`/`*`, signed-integer and float unary `-`,
/// same-width `Float32`/`Float64` arithmetic, `CASE`, comparisons, Boolean
/// connectives, `BETWEEN`, `IN` lists, and default-escape `LIKE`) directly to
/// DataFusion's own [`ExprSimplifier`] so optimizer rewrites stay in lockstep
/// without simplifying functions, volatile expressions, or fallible casts.
pub(super) fn same_prepared_expression(
    actual: &Expr,
    expected: &Expr,
    schema: &DFSchema,
) -> Result<bool> {
    if actual == expected {
        return Ok(true);
    }
    let context = SimplifyContext::builder()
        .with_schema(Arc::new(schema.clone()))
        .build();
    let simplifier = ExprSimplifier::new(context);
    let coerced = simplifier.coerce(expected.clone(), schema)?;
    if actual == &coerced {
        return Ok(true);
    }
    let actual = canonical_prepared_tree(actual.clone(), schema, &simplifier)?;
    let coerced = canonical_prepared_tree(coerced, schema, &simplifier)?;
    Ok(actual == coerced)
}

fn simplify_to_fixpoint(
    mut expr: Expr,
    simplifier: &ExprSimplifier,
) -> Transformed<Expr> {
    let mut changed = false;
    for _ in 0..4 {
        let Ok(next) = simplifier.simplify(expr.clone()) else {
            return Transformed::new(
                expr,
                changed,
                if changed {
                    TreeNodeRecursion::Jump
                } else {
                    TreeNodeRecursion::Continue
                },
            );
        };
        if next == expr {
            break;
        }
        expr = next;
        changed = true;
    }
    Transformed::new(expr, changed, TreeNodeRecursion::Jump)
}

fn canonical_prepared_tree(
    expression: Expr,
    schema: &DFSchema,
    simplifier: &ExprSimplifier,
) -> Result<Expr> {
    Ok(expression
        .transform_down_up(
            |node| {
                if is_simplifier_safe_expr(&node, schema)? {
                    return Ok(simplify_to_fixpoint(node, simplifier));
                }
                Ok(Transformed::no(node))
            },
            |node| {
                if let Expr::BinaryExpr(binary) = &node
                    && let Some(identity) = match binary.op {
                        Operator::And => Some(true),
                        Operator::Or => Some(false),
                        _ => None,
                    }
                {
                    let (left, right) = (binary.left.as_ref(), binary.right.as_ref());
                    for (literal, other) in [(left, right), (right, left)] {
                        if matches!(
                            literal,
                            Expr::Literal(ScalarValue::Boolean(Some(v)), None) if *v == identity
                        ) && other.get_type(schema)? == DataType::Boolean
                        {
                            return Ok(Transformed::yes(other.clone()));
                        }
                    }
                }
                Ok(Transformed::no(node))
            },
        )?
        .data)
}

fn is_default_cast_field(field: &Field) -> bool {
    field == &Field::new("", field.data_type().clone(), true)
}

fn is_pure_literal_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(..) => true,
        Expr::Cast(cast) => {
            is_default_cast_field(&cast.field) && is_pure_literal_expr(&cast.expr)
        }
        Expr::TryCast(cast) => {
            is_default_cast_field(&cast.field) && is_pure_literal_expr(&cast.expr)
        }
        Expr::Negative(inner)
        | Expr::Not(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::IsTrue(inner)
        | Expr::IsFalse(inner)
        | Expr::IsNotTrue(inner)
        | Expr::IsNotFalse(inner)
        | Expr::IsUnknown(inner)
        | Expr::IsNotUnknown(inner) => is_pure_literal_expr(inner),
        Expr::BinaryExpr(binary) => {
            is_pure_literal_expr(&binary.left) && is_pure_literal_expr(&binary.right)
        }
        Expr::Between(between) => {
            is_pure_literal_expr(&between.expr)
                && is_pure_literal_expr(&between.low)
                && is_pure_literal_expr(&between.high)
        }
        Expr::InList(in_list) => {
            is_pure_literal_expr(&in_list.expr)
                && in_list.list.iter().all(is_pure_literal_expr)
        }
        Expr::Like(like) => {
            is_pure_literal_expr(&like.expr) && is_pure_literal_expr(&like.pattern)
        }
        Expr::SimilarTo(like) => {
            is_pure_literal_expr(&like.expr) && is_pure_literal_expr(&like.pattern)
        }
        Expr::Case(case) => {
            case.expr.as_deref().is_none_or(is_pure_literal_expr)
                && case
                    .when_then_expr
                    .iter()
                    .all(|(w, t)| is_pure_literal_expr(w) && is_pure_literal_expr(t))
                && case.else_expr.as_deref().is_none_or(is_pure_literal_expr)
        }
        Expr::ScalarFunction(func)
            if func.func.signature().volatility == Volatility::Immutable =>
        {
            func.args.iter().all(is_pure_literal_expr)
        }
        _ => false,
    }
}

fn is_simplifier_safe_expr(expr: &Expr, schema: &DFSchema) -> Result<bool> {
    if is_pure_literal_expr(expr) {
        return Ok(true);
    }
    match expr {
        Expr::Column(_) => Ok(true),
        Expr::Cast(cast) => {
            if !is_default_cast_field(&cast.field)
                || !is_simplifier_safe_expr(&cast.expr, schema)?
            {
                return Ok(false);
            }
            let source_type = cast.expr.get_type(schema)?;
            let target_type = cast.field.data_type();
            Ok(source_type == *target_type
                || (((source_type.is_integer() && target_type.is_integer())
                    || matches!(
                        (&source_type, target_type),
                        (DataType::Decimal128(..), DataType::Decimal128(..))
                    ))
                    && crate::planning::cast_is_safe(&source_type, target_type))
                || matches!(
                    (&source_type, target_type),
                    (
                        DataType::Float32
                            | DataType::Int8
                            | DataType::Int16
                            | DataType::Int32
                            | DataType::UInt8
                            | DataType::UInt16
                            | DataType::UInt32,
                        DataType::Float64
                    ) | (
                        DataType::Int8
                            | DataType::Int16
                            | DataType::UInt8
                            | DataType::UInt16,
                        DataType::Float32
                    ) | (DataType::Utf8, DataType::LargeUtf8 | DataType::Utf8View)
                        | (DataType::Utf8View, DataType::LargeUtf8)
                ))
        }
        Expr::Negative(inner) => Ok(is_simplifier_safe_expr(inner, schema)?
            && matches!(
                inner.get_type(schema)?,
                DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::Float32
                    | DataType::Float64
            )),
        Expr::Not(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::IsTrue(inner)
        | Expr::IsFalse(inner)
        | Expr::IsNotTrue(inner)
        | Expr::IsNotFalse(inner)
        | Expr::IsUnknown(inner)
        | Expr::IsNotUnknown(inner) => is_simplifier_safe_expr(inner, schema),
        Expr::Case(case) => {
            if let Some(expr) = case.expr.as_deref()
                && !is_simplifier_safe_expr(expr, schema)?
            {
                return Ok(false);
            }
            for (when, then) in &case.when_then_expr {
                if !is_simplifier_safe_expr(when, schema)?
                    || !is_simplifier_safe_expr(then, schema)?
                {
                    return Ok(false);
                }
            }
            case.else_expr
                .as_deref()
                .map_or(Ok(true), |expr| is_simplifier_safe_expr(expr, schema))
        }
        Expr::Between(between) => Ok(is_simplifier_safe_expr(&between.expr, schema)?
            && is_simplifier_safe_expr(&between.low, schema)?
            && is_simplifier_safe_expr(&between.high, schema)?),
        Expr::InList(in_list) => {
            if !is_simplifier_safe_expr(&in_list.expr, schema)? {
                return Ok(false);
            }
            for item in &in_list.list {
                if !is_simplifier_safe_expr(item, schema)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Expr::Like(like) if like.escape_char.unwrap_or('\\') == '\\' => {
            Ok(is_simplifier_safe_expr(&like.expr, schema)?
                && is_simplifier_safe_expr(&like.pattern, schema)?)
        }
        Expr::BinaryExpr(binary)
            if matches!(
                binary.op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
                    | Operator::And
                    | Operator::Or
                    | Operator::IsDistinctFrom
                    | Operator::IsNotDistinctFrom
            ) =>
        {
            Ok(is_simplifier_safe_expr(&binary.left, schema)?
                && is_simplifier_safe_expr(&binary.right, schema)?)
        }
        Expr::BinaryExpr(binary)
            if matches!(
                binary.op,
                Operator::Plus
                    | Operator::Minus
                    | Operator::Multiply
                    | Operator::Divide
                    | Operator::Modulo
            ) =>
        {
            let (lt, rt) = (
                binary.left.get_type(schema)?,
                binary.right.get_type(schema)?,
            );
            let same_float =
                lt == rt && matches!(lt, DataType::Float32 | DataType::Float64);
            let is_decimal_operand =
                |t: &DataType| matches!(t, DataType::Decimal128(..) | DataType::Null);
            let safe_op = same_float
                || match binary.op {
                    Operator::Plus | Operator::Minus | Operator::Multiply => {
                        (lt.is_integer() && (rt == lt || rt.is_null()))
                            || (rt.is_integer() && lt.is_null())
                            || (is_decimal_operand(&lt)
                                && is_decimal_operand(&rt)
                                && crate::planning::decimal128_arithmetic_type(
                                    &lt, binary.op, &rt,
                                )
                                .is_some())
                    }
                    Operator::Divide | Operator::Modulo => {
                        lt.is_integer()
                            && rt == lt
                            && matches!(
                                binary.right.as_ref(),
                                Expr::Literal(divisor, _)
                                    if integer_literal_is_safe_divisor(
                                        divisor,
                                        binary.op == Operator::Modulo,
                                    )
                            )
                    }
                    _ => false,
                };
            Ok(safe_op
                && is_simplifier_safe_expr(&binary.left, schema)?
                && is_simplifier_safe_expr(&binary.right, schema)?)
        }
        _ => Ok(false),
    }
}

fn integer_literal_is_safe_divisor(value: &ScalarValue, allow_neg_one: bool) -> bool {
    match value {
        ScalarValue::Int8(Some(value)) => *value != 0 && (allow_neg_one || *value != -1),
        ScalarValue::Int16(Some(value)) => *value != 0 && (allow_neg_one || *value != -1),
        ScalarValue::Int32(Some(value)) => *value != 0 && (allow_neg_one || *value != -1),
        ScalarValue::Int64(Some(value)) => *value != 0 && (allow_neg_one || *value != -1),
        ScalarValue::UInt8(Some(value)) => *value != 0,
        ScalarValue::UInt16(Some(value)) => *value != 0,
        ScalarValue::UInt32(Some(value)) => *value != 0,
        ScalarValue::UInt64(Some(value)) => *value != 0,
        _ => false,
    }
}

fn inline_missing_prepared_exprs(
    mut expr: Expr,
    schema: &DFSchema,
    node: &MatchRecognize,
) -> Result<Expr> {
    const MAX_DEPTH: usize = 8;
    for _ in 0..MAX_DEPTH {
        let transformed = expr.transform_up(|sub| {
            if let Expr::Column(col) = &sub
                && col.relation.is_none()
                && schema.index_of_column(col).is_err()
                && let Some(prepared) = prepared_expression(node, &col.name)
                && !matches!(prepared, Expr::WindowFunction(_))
            {
                return Ok(Transformed::yes(prepared.clone()));
            }
            Ok(Transformed::no(sub))
        })?;
        expr = transformed.data;
        if !transformed.transformed {
            return Ok(expr);
        }
    }
    plan_err!(
        "MATCH_RECOGNIZE Substrait export exceeded maximum prepared expression expansion depth"
    )
}

fn prepared_expression<'a>(node: &'a MatchRecognize, name: &str) -> Option<&'a Expr> {
    node.program()
        .static_extractions()
        .iter()
        .find(|extraction| extraction.column_name() == name)
        .map(|extraction| extraction.expr())
        .or_else(|| node.prepared_expr(name))
}
