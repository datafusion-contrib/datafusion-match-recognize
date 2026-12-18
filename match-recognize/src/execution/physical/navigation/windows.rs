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

//! Verify and map upstream SQL `LAG`/`LEAD` window operators to physical row shifts.

use super::is_infallible_physical_expr;
use crate::planning::logical::MatchRecognize;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::functions_window::lead_lag::{WindowShift, WindowShiftKind};
use datafusion::logical_expr::{Expr, LogicalPlan, WindowFunctionDefinition};
use datafusion::physical_expr::expressions::{
    Column, LambdaExpr, LambdaVariable, Literal,
};
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::window::{StandardWindowExpr, WindowExpr};
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::windows::{
    BoundedWindowAggExec, WindowAggExec, WindowUDFExpr,
};
use datafusion::physical_plan::{ExecutionPlan, PhysicalExpr};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// The physical UDF keeps null treatment private. Match each discarded window
/// output to its canonical logical call, including the direction before any reversal.
fn logical_directions(mr: &MatchRecognize) -> Option<HashMap<String, bool>> {
    let mut node = mr.input();
    loop {
        match node {
            LogicalPlan::Projection(projection) => node = projection.input.as_ref(),
            LogicalPlan::SubqueryAlias(alias) => node = alias.input.as_ref(),
            _ => break,
        }
    }
    let mut directions = HashMap::new();
    while let LogicalPlan::Window(window) = node {
        for (i, expr) in window.window_expr.iter().enumerate() {
            let Expr::WindowFunction(function) = expr.clone().unalias() else {
                return None;
            };
            let WindowFunctionDefinition::WindowUDF(udf) = &function.fun else {
                return None;
            };
            let shift = udf.inner().downcast_ref::<WindowShift>()?;
            if function.params.null_treatment.is_some()
                || function.params.filter.is_some()
                || function.params.distinct
            {
                return None;
            }
            let name = window
                .schema
                .field(window.input.schema().fields().len() + i)
                .name();
            if directions
                .insert(name.clone(), *shift.kind() == WindowShiftKind::Lead)
                .is_some()
            {
                return None;
            }
        }
        node = window.input.as_ref();
        while let LogicalPlan::SubqueryAlias(alias) = node {
            node = alias.input.as_ref();
        }
    }
    (!directions.is_empty()).then_some(directions)
}

type WindowInput<'a> = (&'a [Arc<dyn WindowExpr>], &'a Arc<dyn ExecutionPlan>);

fn window_input(node: &Arc<dyn ExecutionPlan>) -> Option<WindowInput<'_>> {
    if let Some(exec) = node.downcast_ref::<BoundedWindowAggExec>() {
        Some((exec.window_expr(), exec.input()))
    } else {
        let exec = node.downcast_ref::<WindowAggExec>()?;
        Some((exec.window_expr(), exec.input()))
    }
}

type PhysicalShift = (Column, i64, Option<Arc<ScalarValue>>);

enum WindowShiftSource {
    Column(Column),
    Expr(Arc<dyn PhysicalExpr>),
}

type WindowShiftSpec = (WindowShiftSource, i64, Option<Arc<ScalarValue>>);

fn window_shift(
    expr: &dyn WindowExpr,
    lead: bool,
    schema: &datafusion::arrow::datatypes::Schema,
) -> Option<WindowShiftSpec> {
    let standard = expr.as_any().downcast_ref::<StandardWindowExpr>()?;
    let udf = standard
        .get_standard_func_expr()
        .as_any()
        .downcast_ref::<WindowUDFExpr>()?;
    let shift = udf.fun().inner().downcast_ref::<WindowShift>()?;
    if lead != (*shift.kind() == WindowShiftKind::Lead) {
        return None;
    }
    let output_type = expr.field().ok()?.data_type().clone();
    let args = udf.args();
    let arg0 = args.first()?;
    let (source, source_type) = if let Some(col) = arg0.downcast_ref::<Column>() {
        let ty = schema.fields().get(col.index())?.data_type().clone();
        (WindowShiftSource::Column(col.clone()), ty)
    } else {
        // Non-column shift operands (e.g. infallible casts) can be projected
        // onto the base input without changing SQL error timing or volatility.
        if !is_infallible_physical_expr(arg0, schema) {
            return None;
        }
        let ty = arg0.data_type(schema).ok()?;
        (WindowShiftSource::Expr(Arc::clone(arg0)), ty)
    };
    let (signed_offset, default) =
        parse_shift_offset_default(args, &source_type, &output_type, lead)?;
    Some((source, signed_offset, default))
}

fn parse_shift_offset_default(
    args: &[Arc<dyn PhysicalExpr>],
    source_type: &DataType,
    output_type: &DataType,
    lead: bool,
) -> Option<(i64, Option<Arc<ScalarValue>>)> {
    // DataFusion's `WindowShift` can refine a `DataType::Null` source column to
    // the 3rd argument's type even when that default is a typed NULL literal.
    // Reject any shift whose output type differs from the source operand.
    if output_type != source_type {
        return None;
    }
    let offset = match args.get(1) {
        None => 1,
        Some(expr) => match expr.downcast_ref::<Literal>()?.value() {
            ScalarValue::Int64(Some(v)) if *v >= 0 => *v,
            ScalarValue::UInt64(Some(v)) => i64::try_from(*v).ok()?,
            _ => return None,
        },
    };
    let default = match args.get(2) {
        Some(arg) if args.len() == 3 => {
            let literal = arg.downcast_ref::<Literal>()?.value();
            if literal.is_null() {
                // WindowShift casts typed NULL defaults too. Keep the SQL window
                // when that cast fails so it still reports DataFusion's error.
                if !literal.data_type().is_null() && source_type != &literal.data_type() {
                    literal.cast_to(source_type).ok()?;
                }
                None
            } else {
                // DataFusion's `WindowShift` casts typed default literals to
                // `source`'s type when `source` is not `DataType::Null`, and
                // refines a `Null` source column to the default's type instead.
                if source_type.is_null()
                    || source_type.is_nested()
                    || matches!(
                        source_type,
                        DataType::Dictionary(..)
                            | DataType::Union(..)
                            | DataType::RunEndEncoded(..)
                    )
                {
                    return None;
                }
                let coerced = if source_type == &literal.data_type() {
                    literal.clone()
                } else {
                    literal.cast_to(source_type).ok()?
                };
                if coerced.is_null()
                    || matches!(&coerced, ScalarValue::Utf8(Some(s)) if s.len() > i32::MAX as usize)
                    || matches!(&coerced, ScalarValue::Binary(Some(b)) if b.len() > i32::MAX as usize)
                {
                    return None;
                }
                Some(Arc::new(coerced))
            }
        }
        None => None,
        _ => return None,
    };
    Some((if lead { offset } else { -offset }, default))
}

#[cfg(test)]
pub(super) fn literal_default_shift(
    args: &[Arc<dyn PhysicalExpr>],
    output_type: &DataType,
    lead: bool,
    schema: &datafusion::arrow::datatypes::Schema,
) -> Option<PhysicalShift> {
    let source = args.first()?.downcast_ref::<Column>()?;
    let source_type = schema.fields().get(source.index())?.data_type();
    let (signed_offset, default) =
        parse_shift_offset_default(args, source_type, output_type, lead)?;
    Some((source.clone(), signed_offset, default))
}

pub(in crate::execution) type ShiftMap = HashMap<usize, PhysicalShift>;

pub(in crate::execution) type CheckedWindows = (
    Arc<dyn ExecutionPlan>,
    ShiftMap,
    Vec<(Arc<dyn PhysicalExpr>, Column)>,
);

fn contains_lambda(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.exists(|e| Ok(e.is::<LambdaExpr>() || e.is::<LambdaVariable>()))
        .unwrap_or(true)
}

pub(in crate::execution) fn checked_windows_on(
    mut input: &Arc<dyn ExecutionPlan>,
    raw: &[ProjectionExpr],
    mr: &MatchRecognize,
    partition: &[Arc<dyn PhysicalExpr>],
    order: &[PhysicalSortExpr],
) -> Option<CheckedWindows> {
    window_input(input)?;
    // DataFusion 56 assigns `LambdaVariable` indices from `input_schema.fields().len()`;
    // replacing the window child with a narrower base input or wider synthetic
    // projection shifts lambda slots or aliases them onto captured columns.
    if raw.iter().any(|p| contains_lambda(&p.expr)) {
        return None;
    }
    let mut directions = logical_directions(mr)?;
    // The matcher binds keys against its public prefix. Windows bind against
    // the unprojected input. Compare those expressions in the same coordinate space.
    let rebase = |expr: &Arc<dyn PhysicalExpr>| {
        let column = expr.downcast_ref::<Column>()?;
        Some(Arc::clone(&raw.get(column.index())?.expr))
    };
    let keys = partition.iter().map(rebase).collect::<Option<Vec<_>>>()?;
    // Nested and encoded partition keys can require key-comparison scratch
    // outside a head. Keep the upstream SQL window evaluator for them.
    let top_schema = input.schema();
    if !keys.iter().all(|key| {
        key.data_type(top_schema.as_ref()).is_ok_and(|ty| {
            !ty.is_nested()
                && !matches!(ty, DataType::Dictionary(..) | DataType::RunEndEncoded(..))
        })
    }) {
        return None;
    }
    let sort = order
        .iter()
        .map(|s| {
            Some(PhysicalSortExpr {
                expr: rebase(&s.expr)?,
                options: s.options,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let mut raw_shifts: Vec<(usize, WindowShiftSpec)> = Vec::new();
    while let Some((windows, child)) = window_input(input) {
        let start = child.schema().fields().len();
        let fields = input.schema();
        for (i, window) in windows.iter().enumerate() {
            if window.partition_by() != keys || window.order_by() != sort {
                return None;
            }
            let lead = directions.remove(fields.field(start + i).name())?;
            raw_shifts.push((
                start + i,
                window_shift(window.as_ref(), lead, &child.schema())?,
            ));
        }
        input = child;
    }
    if !directions.is_empty() {
        return None;
    }
    let base_schema = input.schema();
    let width = base_schema.fields().len();
    let mut any_computed = false;
    for &(_, (ref src, ..)) in &raw_shifts {
        match src {
            WindowShiftSource::Column(col) => {
                if col.index() >= width {
                    return None;
                }
            }
            WindowShiftSource::Expr(expr) => {
                if !collect_columns(expr).iter().all(|c| c.index() < width) {
                    return None;
                }
                any_computed = true;
            }
        }
    }
    if !any_computed {
        let shifts = raw_shifts
            .into_iter()
            .map(|(slot, (src, offset, default))| {
                let WindowShiftSource::Column(col) = src else {
                    unreachable!("no computed shift sources");
                };
                (slot, (col, offset, default))
            })
            .collect();
        return Some((Arc::clone(input), shifts, Vec::new()));
    }

    // Place deduplicated computed shift operands strictly after all window
    // ordinals (`top_len..`) so their column indices are disjoint from `shifts`
    // keys (`width..top_len`) and identical infallible subtrees in `raw` can
    // reuse them directly (allowing DataFusion to drop unused raw inputs).
    let top_len = top_schema.fields().len();
    let existing_names: HashSet<&str> = top_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .chain(raw.iter().map(|p| p.alias.as_str()))
        .collect();
    let mut computed: Vec<(Arc<dyn PhysicalExpr>, Column)> = Vec::new();
    let mut shifts = HashMap::with_capacity(raw_shifts.len());
    for (slot, (src, offset, default)) in raw_shifts {
        match src {
            WindowShiftSource::Column(col) => {
                shifts.insert(slot, (col, offset, default));
            }
            WindowShiftSource::Expr(expr) => {
                let col = if let Some((_, existing)) =
                    computed.iter().find(|(e, _)| e.eq(&expr))
                {
                    existing.clone()
                } else {
                    let next_idx = top_len + computed.len();
                    let alias = format!("__mr_window_arg_{next_idx}");
                    if existing_names.contains(alias.as_str()) {
                        return None;
                    }
                    let col = Column::new(&alias, next_idx);
                    computed.push((expr, col.clone()));
                    col
                };
                shifts.insert(slot, (col, offset, default));
            }
        }
    }
    let mut proj_exprs = Vec::with_capacity(top_len + computed.len());
    for (i, field) in base_schema.fields().iter().enumerate() {
        proj_exprs.push(ProjectionExpr::new(
            Arc::new(Column::new(field.name(), i)),
            field.name(),
        ));
    }
    for slot in width..top_len {
        let alias = format!("__mr_window_unused_{slot}");
        if existing_names.contains(alias.as_str()) {
            return None;
        }
        let null = ScalarValue::try_from(top_schema.field(slot).data_type()).ok()?;
        proj_exprs.push(ProjectionExpr::new(Arc::new(Literal::new(null)), alias));
    }
    for (expr, col) in &computed {
        proj_exprs.push(ProjectionExpr::new(Arc::clone(expr), col.name()));
    }
    let projected = ProjectionExec::try_new(proj_exprs, Arc::clone(input)).ok()?;
    Some((
        Arc::new(projected) as Arc<dyn ExecutionPlan>,
        shifts,
        computed,
    ))
}

/// Replace exact occurrences of infallible pre-projected window operands inside
/// `exprs` with their synthetic source columns so the matcher evaluates them
/// once and DataFusion can prune now-unread raw inputs beneath the sort.
pub(in crate::execution) fn reuse_computed_window_args(
    exprs: &[ProjectionExpr],
    computed: &[(Arc<dyn PhysicalExpr>, Column)],
) -> Vec<ProjectionExpr> {
    // Only reuse operands that reference at least one column: rewriting literals
    // or column-free constants into `Column` turns `ColumnarValue::Scalar` into
    // `ColumnarValue::Array`, breaking scalar-argument functions such as
    // `date_trunc`, `date_part`, and `get_field`.
    let reusable: Vec<_> = computed
        .iter()
        .filter(|(e, _)| !collect_columns(e).is_empty())
        .collect();
    if reusable.is_empty() {
        return exprs.to_vec();
    }
    exprs
        .iter()
        .map(|proj| {
            let rewritten = Arc::clone(&proj.expr)
                .transform_down(|node| {
                    if node.is::<LambdaExpr>() || node.is::<LambdaVariable>() {
                        return Ok(Transformed::new(
                            node,
                            false,
                            TreeNodeRecursion::Jump,
                        ));
                    }
                    if let Some((_, col)) =
                        reusable.iter().copied().find(|(e, _)| e.eq(&node))
                    {
                        Ok(Transformed::new(
                            Arc::new(col.clone()) as Arc<dyn PhysicalExpr>,
                            true,
                            TreeNodeRecursion::Jump,
                        ))
                    } else {
                        Ok(Transformed::no(node))
                    }
                })
                .map(|t| t.data)
                .unwrap_or_else(|_| Arc::clone(&proj.expr));
            ProjectionExpr::new(rewritten, proj.alias.clone())
        })
        .collect()
}
