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

//! Shared expression preparation for executable program construction.

use std::sync::Arc;

use crate::planning::logical::LogicalSymbolId;
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::catalog::Session;
use datafusion::common::{
    DFSchema, DataFusionError, Result, internal_err, plan_datafusion_err, plan_err,
};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{Expr, simplify::SimplifyContext};
use datafusion::optimizer::simplify_expressions::ExprSimplifier;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_planner::PhysicalPlanner;

/// Classify caller-controlled DEFINE binding failures at their owning boundary.
fn predicate_plan_error(
    error: DataFusionError,
    symbol_id: LogicalSymbolId,
) -> DataFusionError {
    DataFusionError::Plan(format!("MATCH_RECOGNIZE DEFINE for {symbol_id:?}: {error}"))
}

/// Reject a physical DEFINE expression whose result cannot drive a predicate.
pub(crate) fn validate_predicate_type(
    expression: &dyn PhysicalExpr,
    schema: &Schema,
    symbol_id: LogicalSymbolId,
) -> Result<()> {
    let data_type = expression
        .data_type(schema)
        .map_err(|error| predicate_plan_error(error, symbol_id))?;
    match data_type {
        DataType::Boolean => Ok(()),
        data_type => plan_err!(
            "MATCH_RECOGNIZE DEFINE for {symbol_id:?} has type {data_type}, expected Boolean"
        ),
    }
}

/// Coerce and plan a DEFINE before validating it against its execution schema.
pub(crate) fn plan_predicate_expr(
    expr: Expr,
    schema: &DFSchema,
    symbol_id: LogicalSymbolId,
    planner: &dyn PhysicalPlanner,
    state: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Arc<dyn PhysicalExpr>> {
    // Demanded static DEFINEs bypass the input projection's analyzer. Use the
    // same coercion as Session::create_physical_expr, including CASE/function
    // arguments and typed NULLs, without folding or evaluating the predicate.
    let context = SimplifyContext::builder()
        .with_schema(Arc::new(schema.clone()))
        .with_config_options(Arc::new(state.config_options().clone()))
        .build();
    ExprSimplifier::new(context)
        .coerce(expr, schema)
        .and_then(|expr| planner.create_physical_expr(&expr, schema, state, planning_ctx))
        .map_err(|error| predicate_plan_error(error, symbol_id))
}

/// Scalar UDFs cache their return field from the DFSchema during lowering.
/// Preserve qualifiers, but bind against the actual Arrow fields and metadata.
pub(crate) fn physical_backed_schema(
    logical: &DFSchema,
    physical: &Schema,
) -> Result<DFSchema> {
    if logical.fields().len() != physical.fields().len() {
        return internal_err!(
            "MATCH_RECOGNIZE logical and physical schema widths disagree ({} vs {})",
            logical.fields().len(),
            physical.fields().len()
        );
    }
    DFSchema::new_with_metadata(
        logical
            .iter()
            .zip(physical.fields())
            .map(|((qualifier, _), field)| (qualifier.cloned(), Arc::clone(field)))
            .collect(),
        physical.metadata().clone(),
    )
}

/// Normalize an aggregate's ordering requirement for unordered matcher input.
///
/// Matcher rows arrive chronologically rather than in an aggregate's `ORDER BY`
/// order, so reject accumulators that strictly require presorted input and tell
/// beneficial-ordering accumulators to sort internally using the separately
/// evaluated sort keys.
pub(crate) fn normalize_unordered_aggregate_ordering(
    aggregate: Arc<AggregateFunctionExpr>,
    route: &str,
) -> Result<Arc<AggregateFunctionExpr>> {
    let sensitivity = aggregate.order_sensitivity();
    if sensitivity.hard_requires() {
        return plan_err!(
            "MATCH_RECOGNIZE {route} aggregate '{}' cannot apply ORDER BY because its accumulator requires presorted input",
            aggregate.fun().name()
        );
    }
    if sensitivity.is_beneficial() {
        return Arc::clone(&aggregate)
            .with_beneficial_ordering(false)?
            .map(Arc::new)
            .ok_or_else(|| {
                plan_datafusion_err!(
                    "MATCH_RECOGNIZE {route} aggregate '{}' cannot accept unordered input for ORDER BY",
                    aggregate.fun().name()
                )
            });
    }
    Ok(aggregate)
}

/// Recognize a supported immutable DataFusion built-in aggregate by exact
/// `Arc::ptr_eq` on `AggregateUDF::inner()`, never by function name alone.
pub(crate) fn exact_supported_builtin(
    fun: &datafusion::logical_expr::AggregateUDF,
) -> Option<&'static str> {
    use datafusion::functions_aggregate::{
        average::avg_udaf,
        bool_and_or::{bool_and_udaf, bool_or_udaf},
        count::count_udaf,
        min_max::{max_udaf, min_udaf},
        sum::sum_udaf,
    };
    use datafusion::logical_expr::Volatility;

    if fun.signature().volatility != Volatility::Immutable {
        return None;
    }
    let (name, canonical) = match fun.name() {
        "count" => ("count", count_udaf()),
        "sum" => ("sum", sum_udaf()),
        "avg" => ("avg", avg_udaf()),
        "min" => ("min", min_udaf()),
        "max" => ("max", max_udaf()),
        "bool_and" => ("bool_and", bool_and_udaf()),
        "bool_or" => ("bool_or", bool_or_udaf()),
        _ => return None,
    };
    Arc::ptr_eq(fun.inner(), canonical.inner()).then_some(name)
}
