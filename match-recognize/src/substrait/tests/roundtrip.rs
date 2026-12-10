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

use super::*;
use crate::core::MatchRecognizeOutputSpec;
use crate::planning::logical::{
    LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
};
use datafusion::arrow::array::ArrayRef;
use datafusion::common::tree_node::{Transformed, TreeNode};

mod bindings_and_keys;
mod optimized_and_payload;
mod output_schema;
mod prepared_predicates;
mod stateful;
mod summaries_and_navigation;

pub(super) fn match_recognize_node(plan: &LogicalPlan) -> Option<&MatchRecognize> {
    if let LogicalPlan::Extension(extension) = plan
        && let Some(node) = extension.node.as_any().downcast_ref::<MatchRecognize>()
    {
        return Some(node);
    }
    plan.inputs().into_iter().find_map(match_recognize_node)
}

fn native_one_row_node(plan: &LogicalPlan) -> Result<LogicalPlan> {
    let source = match_recognize_node(plan)
        .expect("one-row matcher")
        .bound_source()
        .expect("bound source");
    plan_match_recognize_native_one_row_node_from_source_with_capabilities(
        &mut crate::planning::DefaultMatchRecognizePlanningContext::new(),
        source.input().clone(),
        source.canonical_spec().as_spec().clone(),
        source.capabilities(),
    )
}

async fn export_context() -> Result<SessionContext> {
    let ctx = context_with_input().await?;
    for (name, columns) in [
        (
            "export_input",
            [
                ("k", vec![1, 1, 1, 2, 2, 2]),
                ("ts", vec![1, 2, 3, 1, 2, 3]),
                ("price", vec![10, 20, 15, 5, 6, 7]),
            ],
        ),
        (
            "alias_input",
            [
                ("ts", vec![1, 2, 3]),
                ("a", vec![1, 1, 2]),
                ("b", vec![10, 20, 20]),
            ],
        ),
    ] {
        ctx.register_batch(
            name,
            RecordBatch::try_from_iter(columns.into_iter().map(|(name, values)| {
                (name, Arc::new(Int64Array::from(values)) as ArrayRef)
            }))?,
        )?;
    }
    Ok(ctx)
}

async fn plan_rows(ctx: &SessionContext, plan: LogicalPlan) -> Result<String> {
    let batches = ctx.execute_logical_plan(plan).await?.collect().await?;
    Ok(pretty_format_batches(&batches)?.to_string())
}

pub(super) async fn assert_output(
    ctx: &SessionContext,
    plan: LogicalPlan,
    columns: &[(&str, DataType, bool)],
    expected_rows: &[Vec<datafusion::common::ScalarValue>],
) -> Result<()> {
    let expected_schema = columns
        .iter()
        .map(|(name, ty, nullable)| ((*name).to_owned(), ty.clone(), *nullable))
        .collect::<Vec<_>>();
    let fields = |schema: &DFSchema| {
        schema
            .fields()
            .iter()
            .map(|field| {
                (
                    field.name().clone(),
                    field.data_type().clone(),
                    field.is_nullable(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(fields(plan.schema()), expected_schema);
    let batches = ctx.execute_logical_plan(plan).await?.collect().await?;
    let mut rows = vec![];
    for batch in batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|array| {
                        datafusion::common::ScalarValue::try_from_array(array, row)
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
    }
    assert_eq!(rows, expected_rows);
    Ok(())
}

pub(super) async fn assert_roundtrip_output(
    ctx: &SessionContext,
    plan: LogicalPlan,
    columns: &[(&str, DataType, bool)],
    expected_rows: &[Vec<datafusion::common::ScalarValue>],
) -> Result<()> {
    let exported = to_substrait_plan_with_match_recognize(&plan, &ctx.state())?;
    let imported =
        from_substrait_plan_with_match_recognize(&ctx.state(), &exported).await?;
    for (stage, candidate) in [("native", plan), ("round trip", imported)] {
        assert_output(ctx, candidate, columns, expected_rows)
            .await
            .map_err(|error| {
                datafusion::common::DataFusionError::Context(
                    stage.to_owned(),
                    Box::new(error),
                )
            })?;
    }
    Ok(())
}

async fn assert_direct_and_optimized_roundtrip_output(
    ctx: &SessionContext,
    plan: LogicalPlan,
    columns: &[(&str, DataType, bool)],
    expected_rows: &[Vec<datafusion::common::ScalarValue>],
) -> Result<()> {
    let optimized = ctx.state().optimize(&plan)?;
    for candidate in [plan, optimized] {
        assert_roundtrip_output(ctx, candidate, columns, expected_rows).await?;
    }
    Ok(())
}

async fn sql_plan(ctx: &SessionContext, sql: &str) -> Result<LogicalPlan> {
    Ok(ctx.sql(sql).await?.logical_plan().clone())
}

fn project_input_column(
    input: &LogicalPlan,
    name: &str,
    value: Expr,
) -> Result<LogicalPlan> {
    let exprs = input
        .schema()
        .columns()
        .into_iter()
        .map(|column| {
            if column.name == name {
                value.clone().alias_qualified(column.relation, column.name)
            } else {
                Expr::Column(column)
            }
        })
        .collect();
    Ok(LogicalPlan::Projection(
        datafusion::logical_expr::Projection::try_new_with_schema(
            exprs,
            Arc::new(input.clone()),
            Arc::clone(input.schema()),
        )?,
    ))
}

fn rewrite_prepared_projection(
    plan: LogicalPlan,
    name: &str,
    edit: impl Fn(Expr) -> Result<Expr>,
) -> Result<LogicalPlan> {
    let changed = std::cell::Cell::new(0);
    let result = rewrite_match_input(plan, |input| {
        Ok(input
            .clone()
            .transform_up(|plan| {
                let LogicalPlan::Projection(projection) = &plan else {
                    return Ok(Transformed::no(plan));
                };
                let mut exprs = projection.expr.clone();
                let mut found = false;
                for expression in &mut exprs {
                    if let Expr::Alias(alias) = expression
                        && alias.name == name
                    {
                        *alias.expr = edit(alias.expr.as_ref().clone())?;
                        changed.set(changed.get() + 1);
                        found = true;
                    }
                }
                if !found {
                    return Ok(Transformed::no(plan));
                }
                Ok(Transformed::yes(LogicalPlan::Projection(
                    datafusion::logical_expr::Projection::try_new_with_schema(
                        exprs,
                        Arc::clone(&projection.input),
                        Arc::clone(&projection.schema),
                    )?,
                )))
            })?
            .data)
    })?;
    assert!(changed.get() > 0, "prepared alias {name} must be edited");
    Ok(result)
}

fn assert_export_rejected(ctx: &SessionContext, plan: &LogicalPlan, expected: &str) {
    let error = to_substrait_plan_with_match_recognize(plan, &ctx.state()).unwrap_err();
    assert!(error.to_string().contains(expected), "{error}");
}

fn rewrite_match_input(
    plan: LogicalPlan,
    rewrite: impl Fn(&LogicalPlan) -> Result<LogicalPlan>,
) -> Result<LogicalPlan> {
    Ok(plan
        .transform_up(|plan| {
            let LogicalPlan::Extension(extension) = &plan else {
                return Ok(Transformed::no(plan));
            };
            let Some(node) = extension.node.as_any().downcast_ref::<MatchRecognize>()
            else {
                return Ok(Transformed::no(plan));
            };
            let node = extension.node.with_exprs_and_inputs(
                extension.node.expressions(),
                vec![rewrite(node.input())?],
            )?;
            Ok(Transformed::yes(LogicalPlan::Extension(Extension { node })))
        })?
        .data)
}

async fn roundtrip_rows(ctx: &SessionContext, plan: &LogicalPlan) -> Result<String> {
    let state = ctx.state();
    let exported = to_substrait_plan_with_match_recognize(plan, &state)?;
    let imported = from_substrait_plan_with_match_recognize(&state, &exported).await?;
    plan_rows(ctx, imported).await
}

fn replace_column_with_lag(
    input: &LogicalPlan,
    name: &str,
    value: Expr,
    default: Expr,
) -> Result<LogicalPlan> {
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{
        SortExpr, WindowFrame, WindowFrameBound, WindowFrameUnits,
    };
    let mut lag = datafusion::functions_window::lead_lag::lag_udwf().call(vec![
        value,
        lit(1_u64),
        default,
    ]);
    let Expr::WindowFunction(window) = &mut lag else {
        unreachable!()
    };
    window.params.partition_by = vec![col("export_input.k")];
    window.params.order_by = vec![SortExpr::new(col("export_input.ts"), true, false)];
    window.params.window_frame = WindowFrame::new_bounds(
        WindowFrameUnits::Rows,
        WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
        WindowFrameBound::CurrentRow,
    );
    LogicalPlanBuilder::from(input.clone())
        .project(
            input
                .schema()
                .columns()
                .into_iter()
                .filter(|column| column.name != name)
                .map(Expr::Column),
        )?
        .window(vec![lag.alias(name)])?
        .project(input.schema().columns().into_iter().map(Expr::Column))?
        .build()
}

async fn required_list_input_context() -> Result<SessionContext> {
    use datafusion::arrow::array::ListArray;
    use datafusion::arrow::buffer::OffsetBuffer;

    let ctx = context_with_input().await?;
    let child = Arc::new(Field::new("item", DataType::Int64, false));
    let payload = Arc::new(ListArray::try_new(
        Arc::clone(&child),
        OffsetBuffer::new(vec![0_i32, 2, 3].into()),
        Arc::new(Int64Array::from(vec![10, 20, 30])),
        None,
    )?);
    ctx.register_batch(
        "list_payload_input",
        RecordBatch::try_from_iter_with_nullable([
            (
                "id",
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                true,
            ),
            ("payload", payload as ArrayRef, true),
        ])?,
    )?;
    Ok(ctx)
}
