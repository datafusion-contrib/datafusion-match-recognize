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
use datafusion::logical_expr::{ExprSchemable, Operator, Projection, Volatility, lit};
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
    if let MatchRecognizeOutputContract::ExplicitNamedExpressions(expressions) =
        &spec.output
    {
        for expression in expressions {
            collect_columns(&expression.expression, &mut required)?;
        }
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
                peeled
            }
            LogicalPlan::Window(window) => {
                let source_schema = source.input().schema();
                // Collect consecutive non-boundary windows so a shared CSE
                // projection beneath the deepest layer inlines into every layer.
                let mut windows = vec![window];
                let mut below = &window.input;
                while let LogicalPlan::Window(inner) = below.as_ref() {
                    if has_columns(below.schema(), &required)
                        && source_fields_only(below.schema(), source_schema)
                    {
                        break;
                    }
                    windows.push(inner);
                    below = &inner.input;
                }
                let (cse, window_input) = match below.as_ref() {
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
                        (Some((cse_proj.schema.as_ref(), cse_exprs)), child_plan)
                    }
                    _ => (None, below),
                };
                // Source windows remain above the boundary checked earlier.
                // Validate peeled windows bottom-up against the schema below them.
                let mut current_schema = Cow::Borrowed(window_input.schema().as_ref());
                let total = windows.len();
                for (layer_idx, layer) in windows.into_iter().rev().enumerate() {
                    let window_exprs = match &cse {
                        Some((cse_schema, cse_exprs)) => {
                            Cow::Owned(inline_projection_exprs(
                                layer.window_expr.clone(),
                                cse_schema,
                                cse_exprs,
                            )?)
                        }
                        None => Cow::Borrowed(layer.window_expr.as_slice()),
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
                window_input
            }
            _ => break,
        };
        input = child;
    }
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
    Ok(input.clone())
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

fn is_cse_projection(projection: &Projection, source: &DFSchema) -> bool {
    projection.schema.iter().any(|(q, f)| {
        q.is_none()
            && f.name().starts_with("__common_expr_")
            && source
                .qualified_field_from_column(&Column::new(
                    None::<TableReference>,
                    f.name(),
                ))
                .is_err()
    })
}

fn inline_projection_exprs(
    exprs: Vec<Expr>,
    schema: &DFSchema,
    projection_exprs: &[Expr],
) -> Result<Vec<Expr>> {
    exprs
        .into_iter()
        .map(|expr| {
            expr.transform_up(|sub| match sub {
                Expr::Column(col) => match schema.index_of_column(&col) {
                    Ok(idx) => {
                        Ok(Transformed::yes(projection_exprs[idx].clone().unalias()))
                    }
                    Err(_) => Ok(Transformed::no(Expr::Column(col))),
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
        exprs = inline_projection_exprs(exprs, &inner.schema, &inner.expr)?;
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
    // Required source columns can be pruned across several preparation layers.
    // Validate each layer, then require those columns at the recovered boundary.
    validate_prepared_projection(
        &projection.schema,
        &exprs,
        child,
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
            || (allow_cse
                && qualifier.is_none()
                && field.name().starts_with("__common_expr_"))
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
/// signed-integer and float unary `-`, same-width `Float32`/`Float64`
/// arithmetic, `CASE`, comparisons, Boolean connectives, `BETWEEN`, `IN` lists,
/// and default-escape `LIKE`) directly to DataFusion's own [`ExprSimplifier`]
/// so optimizer rewrites stay in lockstep without simplifying functions,
/// volatile expressions, or fallible casts.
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
                || lossless_integer_widening(&source_type, target_type)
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
            let safe_op = same_float
                || match binary.op {
                    Operator::Plus | Operator::Minus | Operator::Multiply => {
                        (lt.is_integer() && (rt == lt || rt.is_null()))
                            || (rt.is_integer() && lt.is_null())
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

fn integer_domain(data_type: &DataType) -> Option<(bool, u8)> {
    match data_type {
        DataType::Int8 => Some((true, 8)),
        DataType::Int16 => Some((true, 16)),
        DataType::Int32 => Some((true, 32)),
        DataType::Int64 => Some((true, 64)),
        DataType::UInt8 => Some((false, 8)),
        DataType::UInt16 => Some((false, 16)),
        DataType::UInt32 => Some((false, 32)),
        DataType::UInt64 => Some((false, 64)),
        _ => None,
    }
}

fn lossless_integer_widening(source: &DataType, target: &DataType) -> bool {
    let (Some((source_signed, source_bits)), Some((target_signed, target_bits))) =
        (integer_domain(source), integer_domain(target))
    else {
        return false;
    };
    match (source_signed, target_signed) {
        (true, true) | (false, false) => source_bits <= target_bits,
        (false, true) => source_bits < target_bits,
        (true, false) => false,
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
