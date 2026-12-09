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
use crate::execution::classification::{StaticClassification, StaticRule};
use crate::planning::logical::MatchRecognize;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::DFSchema;
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::{Expr, LogicalPlan, Operator, WindowFunctionDefinition};
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr,
    Literal,
};
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::{ExecutionPlan, PhysicalExpr};
use datafusion::prelude::SessionContext;
use std::{collections::HashSet, sync::Arc};

#[test]
fn null_tests_retain_upstream_columns() -> Result<()> {
    let ctx = SessionContext::new();
    let schema = Schema::new(vec![
        Field::new("inv", DataType::Int64, false),
        Field::new("previous", DataType::Int64, true),
    ]);
    let df_schema = DFSchema::try_from(schema.clone())?;
    let source = Column::new("inv", 0);
    let shifts = ShiftMap::from([(1, (source.clone(), -1, None))]);
    for sql in [
        "CASE WHEN inv IS NULL THEN 5 ELSE inv END IS NOT NULL",
        "CASE WHEN previous IS NULL THEN 5 ELSE previous END IS NOT NULL",
        "COALESCE(inv, 5) IS NOT NULL",
        "COALESCE(previous, 5) IS NOT NULL",
        "inv IS NULL",
    ] {
        let logical = ctx.parse_sql_expr(sql, &df_schema)?;
        let physical = ctx.create_physical_expr(logical, &df_schema)?;
        let mut raw = vec![];
        assert!(
            bind_atom(&physical, &shifts, 1, &mut raw, &schema, &HashSet::new())
                .is_some()
        );
        assert_eq!(raw.len(), 1, "{sql}");
        assert_eq!(raw[0].expr.downcast_ref::<Column>(), Some(&source));
    }
    Ok(())
}

#[test]
fn rejected_expression_preserves_raw_projection() {
    let schema = Schema::new(vec![
        Field::new("kept", DataType::Int32, false),
        Field::new("available", DataType::Int32, false),
        Field::new("unbound_offset", DataType::Int32, true),
    ]);
    // The left operand adds a projection before the unbound right operand fails.
    let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("available", 1)),
        Operator::Eq,
        Arc::new(Column::new("unbound_offset", 2)),
    ));
    let kept = ProjectionExpr::new(Arc::new(Column::new("kept", 0)), "original");
    {
        let mut raw = vec![kept.clone()];
        assert!(
            expression_rule(&expr, &ShiftMap::new(), 2, &mut raw, &schema, false)
                .is_none()
        );
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].alias, kept.alias);
        assert!(Arc::ptr_eq(&raw[0].expr, &kept.expr));
    }
}

#[test]
fn ordered_expression_probes_bind_only_infallible_rules() -> Result<()> {
    let ctx = SessionContext::new();
    let schema = Schema::new(vec![
        Field::new("v", DataType::Int64, false),
        Field::new("previous", DataType::Int64, true),
    ]);
    let logical_schema = DFSchema::try_from(schema.clone())?;
    let shifts = ShiftMap::from([(1, (Column::new("v", 0), -1, None))]);
    for sql in ["10 / v > 0", "random() < previous"] {
        let logical = ctx.parse_sql_expr(sql, &logical_schema)?;
        let physical = ctx.create_physical_expr(logical, &logical_schema)?;
        assert!(bind_rule(&physical, &shifts, 1, &mut Vec::new(), &schema).is_none());
    }
    for sql in ["v >= 1", "v IN (1, 3, NULL) OR v = previous"] {
        let logical = ctx.parse_sql_expr(sql, &logical_schema)?;
        let physical = ctx.create_physical_expr(logical, &logical_schema)?;
        assert!(
            bind_rule(&physical, &shifts, 1, &mut Vec::new(), &schema).is_some(),
            "{sql}: {physical}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn flatten_projections_preserves_fallible_in_list_item() -> Result<()> {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::collect;

    let batch = RecordBatch::try_from_iter([(
        "a",
        Arc::new(Int64Array::from(vec![0])) as datafusion::arrow::array::ArrayRef,
    )])?;
    let base = DataSourceExec::from_data_source(MemorySourceConfig::try_new(
        &[vec![batch.clone()]],
        batch.schema(),
        None,
    )?);
    let inv = Arc::new(BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        Operator::Divide,
        Arc::new(Column::new("a", 0)),
    ));
    let inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(Arc::new(Column::new("a", 0)), "a"),
            ProjectionExpr::new(inv, "inv"),
        ],
        base,
    )?);
    let in_list = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("a", 0)),
        vec![
            Arc::new(Column::new("a", 0)),
            Arc::new(Column::new("inv", 1)),
        ],
        false,
        &inner.schema(),
    )?);
    let outer = ProjectionExec::try_new(
        vec![ProjectionExpr::new(in_list, "found")],
        Arc::clone(&inner),
    )?;
    let (input, exprs) = flatten_projections(&outer);
    assert!(Arc::ptr_eq(input, &inner));
    let plan = Arc::new(ProjectionExec::try_new(exprs, Arc::clone(input))?);
    let error = collect(plan, Arc::new(TaskContext::default()))
        .await
        .unwrap_err();
    assert!(
        error.to_string().to_lowercase().contains("divide by zero"),
        "{error}"
    );
    Ok(())
}

#[test]
fn flatten_projections_preserves_volatile_in_list_item() -> Result<()> {
    use datafusion::physical_plan::empty::EmptyExec;

    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Float64, false)]));
    let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
    let ctx = SessionContext::new();
    let random = ctx
        .create_physical_expr(ctx.parse_sql_expr("random()", &df_schema)?, &df_schema)?;
    let inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(Arc::new(Column::new("a", 0)), "a"),
            ProjectionExpr::new(random, "r"),
        ],
        Arc::new(EmptyExec::new(schema)),
    )?);
    let in_list = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("a", 0)),
        vec![Arc::new(Column::new("a", 0)), Arc::new(Column::new("r", 1))],
        false,
        &inner.schema(),
    )?);
    let outer = ProjectionExec::try_new(
        vec![ProjectionExpr::new(in_list, "found")],
        Arc::clone(&inner),
    )?;
    let (input, _) = flatten_projections(&outer);
    assert!(Arc::ptr_eq(input, &inner));
    Ok(())
}

#[test]
fn flatten_projections_composes_cse_layers_and_guards_volatile_reuse() -> Result<()> {
    use datafusion::physical_plan::empty::EmptyExec;

    let base_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("prev_a", DataType::Int64, true),
    ]));
    let base: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&base_schema)));
    let cmp_lt: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("a", 0)),
        Operator::Lt,
        Arc::new(Column::new("prev_a", 1)),
    ));
    let inner = Arc::new(ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(Arc::clone(&cmp_lt), "__common_expr_1"),
            ProjectionExpr::new(Arc::new(Column::new("a", 0)), "a"),
        ],
        Arc::clone(&base),
    )?);
    let outer = ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(Arc::new(Column::new("a", 1)), "a"),
            ProjectionExpr::new(
                Arc::new(Column::new("__common_expr_1", 0)),
                "__mr_symbol_dip1",
            ),
            ProjectionExpr::new(
                Arc::new(Column::new("__common_expr_1", 0)),
                "__mr_symbol_dip2",
            ),
        ],
        inner,
    )?;
    let (flat_input, flat_exprs) = flatten_projections(&outer);
    assert!(Arc::ptr_eq(flat_input, &base));
    assert_eq!(flat_exprs.len(), 3);
    assert_eq!(flat_exprs[0].expr.as_ref().to_string(), "a@0");
    assert_eq!(
        flat_exprs[1].expr.as_ref().to_string(),
        cmp_lt.as_ref().to_string()
    );
    assert_eq!(
        flat_exprs[2].expr.as_ref().to_string(),
        cmp_lt.as_ref().to_string()
    );

    // A volatile shared CSE column must not be duplicated by flattening.
    let ctx = SessionContext::new();
    let df_schema = DFSchema::try_from(base_schema.as_ref().clone())?;
    let rand_expr = ctx.create_physical_expr(
        ctx.parse_sql_expr("random() > 0.5", &df_schema)?,
        &df_schema,
    )?;
    let volatile_inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
        vec![ProjectionExpr::new(rand_expr, "__common_expr_v")],
        Arc::clone(&base),
    )?);
    let volatile_outer = ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(
                Arc::new(Column::new("__common_expr_v", 0)),
                "__mr_symbol_a",
            ),
            ProjectionExpr::new(
                Arc::new(Column::new("__common_expr_v", 0)),
                "__mr_symbol_b",
            ),
        ],
        Arc::clone(&volatile_inner),
    )?;
    let (kept_input, _) = flatten_projections(&volatile_outer);
    assert!(Arc::ptr_eq(kept_input, &volatile_inner));

    // Same-expression duplicate reference (`r - r`) to a volatile column must
    // not be flattened even though only one outer projection mentions `r`.
    let r_expr = ctx
        .create_physical_expr(ctx.parse_sql_expr("random()", &df_schema)?, &df_schema)?;
    let single_volatile_inner: Arc<dyn ExecutionPlan> =
        Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr::new(r_expr, "r")],
            Arc::clone(&base),
        )?);
    let r_schema = DFSchema::try_from(single_volatile_inner.schema().as_ref().clone())?;
    let r_minus_r =
        ctx.create_physical_expr(ctx.parse_sql_expr("r - r", &r_schema)?, &r_schema)?;
    let single_volatile_outer = ProjectionExec::try_new(
        vec![ProjectionExpr::new(r_minus_r, "diff")],
        Arc::clone(&single_volatile_inner),
    )?;
    let (kept_input, _) = flatten_projections(&single_volatile_outer);
    assert!(Arc::ptr_eq(kept_input, &single_volatile_inner));

    // Unused fallible expression (`1 / a` with count == 0) must not be dropped.
    let fallible_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("prev_a", DataType::Int64, true),
        Field::new("flag", DataType::Boolean, false),
    ]));
    let fallible_base: Arc<dyn ExecutionPlan> =
        Arc::new(EmptyExec::new(Arc::clone(&fallible_schema)));
    let fallible_df = DFSchema::try_from(fallible_schema.as_ref().clone())?;
    let div_expr = ctx
        .create_physical_expr(ctx.parse_sql_expr("1 / a", &fallible_df)?, &fallible_df)?;
    let fallible_inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(div_expr, "inv"),
            ProjectionExpr::new(Arc::new(Column::new("flag", 2)), "flag"),
            ProjectionExpr::new(Arc::new(Column::new("a", 0)), "a"),
        ],
        Arc::clone(&fallible_base),
    )?);
    let drop_fallible_outer = ProjectionExec::try_new(
        vec![ProjectionExpr::new(Arc::new(Column::new("a", 2)), "a")],
        Arc::clone(&fallible_inner),
    )?;
    let (kept_input, _) = flatten_projections(&drop_fallible_outer);
    assert!(Arc::ptr_eq(kept_input, &fallible_inner));

    // Fallible expression referenced inside CASE short-circuit must not flatten.
    let fallible_inner_df = DFSchema::try_from(fallible_inner.schema().as_ref().clone())?;
    let case_inv = ctx.create_physical_expr(
        ctx.parse_sql_expr("CASE WHEN flag THEN inv ELSE 0 END", &fallible_inner_df)?,
        &fallible_inner_df,
    )?;
    let case_fallible_outer = ProjectionExec::try_new(
        vec![ProjectionExpr::new(case_inv, "guarded")],
        Arc::clone(&fallible_inner),
    )?;
    let (kept_input, _) = flatten_projections(&case_fallible_outer);
    assert!(Arc::ptr_eq(kept_input, &fallible_inner));

    // CSE-shared infallible comparison inside AND still flattens cleanly.
    let safe_inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(Arc::clone(&cmp_lt), "__common_expr_1"),
            ProjectionExpr::new(Arc::new(Column::new("flag", 2)), "flag"),
            ProjectionExpr::new(Arc::new(Column::new("a", 0)), "a"),
        ],
        Arc::clone(&fallible_base),
    )?);
    let safe_inner_df = DFSchema::try_from(safe_inner.schema().as_ref().clone())?;
    let and_cmp = ctx.create_physical_expr(
        ctx.parse_sql_expr("flag AND __common_expr_1", &safe_inner_df)?,
        &safe_inner_df,
    )?;
    let safe_outer = ProjectionExec::try_new(
        vec![
            ProjectionExpr::new(Arc::new(Column::new("a", 2)), "a"),
            ProjectionExpr::new(and_cmp, "__mr_symbol_dip"),
        ],
        Arc::clone(&safe_inner),
    )?;
    let (flat_input, flat_exprs) = flatten_projections(&safe_outer);
    assert!(Arc::ptr_eq(flat_input, &fallible_base));
    assert_eq!(flat_exprs.len(), 2);
    assert_eq!(flat_exprs[0].expr.as_ref().to_string(), "a@0");
    let and_expr = flat_exprs[1]
        .expr
        .downcast_ref::<BinaryExpr>()
        .expect("flattened AND expression");
    assert_eq!(*and_expr.op(), Operator::And);
    assert_eq!(and_expr.left().as_ref().to_string(), "flag@2");
    assert_eq!(
        and_expr.right().as_ref().to_string(),
        cmp_lt.as_ref().to_string()
    );
    Ok(())
}

#[test]
fn flatten_projections_allows_unconditional_fallible_and_infallible_casts_or_wrapping_ops()
-> Result<()> {
    use datafusion::physical_plan::empty::EmptyExec;

    let schema = Arc::new(Schema::new(vec![
        Field::new("i32_col", DataType::Int32, false),
        Field::new("i64_col", DataType::Int64, false),
        Field::new("flag", DataType::Boolean, false),
    ]));
    let base: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
    let col_i32: Arc<dyn PhysicalExpr> = Arc::new(Column::new("i32_col", 0));
    let col_i64: Arc<dyn PhysicalExpr> = Arc::new(Column::new("i64_col", 1));
    let col_flag: Arc<dyn PhysicalExpr> = Arc::new(Column::new("flag", 2));
    let lit1: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Int64(Some(1))));
    let c_non_null: Arc<dyn PhysicalExpr> =
        Arc::new(IsNotNullExpr::new(Arc::new(Column::new("c", 0))));
    let flag_and_c: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("flag", 1)),
        Operator::And,
        Arc::clone(&c_non_null),
    ));
    let flattens = |expr, outs: Vec<ProjectionExpr>| -> Result<bool> {
        let inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(expr, "c"),
                ProjectionExpr::new(Arc::clone(&col_flag), "flag"),
            ],
            Arc::clone(&base),
        )?);
        let outer = ProjectionExec::try_new(outs, inner)?;
        Ok(Arc::ptr_eq(flatten_projections(&outer).0, &base))
    };

    // Fallible CSE (`1 / i64_col`) flattens when another output evaluates it unconditionally.
    let div: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&lit1),
        Operator::Divide,
        Arc::clone(&col_i64),
    ));
    assert!(flattens(
        div,
        vec![
            ProjectionExpr::new(Arc::clone(&flag_and_c), "short_circuited"),
            ProjectionExpr::new(c_non_null, "unconditional"),
        ],
    )?);

    // Lossless widening CastExpr and wrapping integer BinaryExpr flatten even inside AND;
    // narrowing CastExpr and checked BinaryExpr (`fail_on_overflow = true`) do not.
    let checked_sub: Arc<dyn PhysicalExpr> = Arc::new(
        BinaryExpr::new(Arc::clone(&col_i64), Operator::Minus, Arc::clone(&lit1))
            .with_fail_on_overflow(true),
    );
    for (expr, expected) in [
        (
            Arc::new(CastExpr::new(col_i32, DataType::Int64, None))
                as Arc<dyn PhysicalExpr>,
            true,
        ),
        (
            Arc::new(CastExpr::new(Arc::clone(&col_i64), DataType::Int32, None)),
            false,
        ),
        (
            Arc::new(BinaryExpr::new(Arc::clone(&col_i64), Operator::Minus, lit1)),
            true,
        ),
        (Arc::clone(&checked_sub), false),
    ] {
        assert_eq!(
            flattens(
                expr,
                vec![ProjectionExpr::new(Arc::clone(&flag_and_c), "g")]
            )?,
            expected
        );
    }

    // Checked physical BinaryExpr (`fail_on_overflow = true`) is also rejected by expression_rule.
    let checked_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        checked_sub,
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::Int64(Some(0)))),
    ));
    let mut raw = vec![ProjectionExpr::new(col_i64, "i64_col")];
    assert!(
        expression_rule(&checked_pred, &ShiftMap::new(), 3, &mut raw, &schema, false)
            .is_none()
    );
    Ok(())
}

#[test]
fn infallible_physical_expr_rejects_unsafe_comparisons_in_list_and_safe_casts()
-> Result<()> {
    use DataType::*;
    use datafusion::arrow::compute::CastOptions;
    use datafusion::physical_plan::empty::EmptyExec;

    let dict = |v| Dictionary(Box::new(Int8), Box::new(v));
    let ree = RunEndEncoded(
        Arc::new(Field::new("run_ends", Int32, false)),
        Arc::new(Field::new("values", Int64, true)),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("da", dict(dict(Utf8)), true),
        Field::new("db", dict(dict(Utf8)), true),
        Field::new("ra", ree.clone(), true),
        Field::new("rb", ree, true),
        Field::new("dec", Decimal128(10, 0), true),
        Field::new("i64", Int64, false),
        Field::new("flag", Boolean, false),
    ]));
    let base: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
    let (da, db) = (col_p("da", 0), col_p("db", 1));
    let (ra, rb) = (col_p("ra", 2), col_p("rb", 3));
    let (dec, i64_c, flag) = (col_p("dec", 4), col_p("i64", 5), col_p("flag", 6));
    let safe_cast = |e: Arc<dyn PhysicalExpr>, ty| -> Arc<dyn PhysicalExpr> {
        Arc::new(CastExpr::new(
            e,
            ty,
            Some(CastOptions {
                safe: true,
                ..Default::default()
            }),
        ))
    };
    let and_guard = bin_p(
        col_p("flag", 1),
        Operator::And,
        Arc::new(IsNotNullExpr::new(col_p("c", 0))),
    );
    let cases: [(&str, Arc<dyn PhysicalExpr>, bool); 11] = [
        (
            "nested_dict_eq",
            bin_p(Arc::clone(&da), Operator::Eq, Arc::clone(&db)),
            true,
        ),
        (
            "nested_dict_lt",
            bin_p(Arc::clone(&da), Operator::Lt, Arc::clone(&db)),
            true,
        ),
        (
            "nested_dict_in",
            Arc::new(InListExpr::try_new(da, vec![db], false, &schema)?),
            true,
        ),
        (
            "ree_in",
            Arc::new(InListExpr::try_new(ra, vec![rb], false, &schema)?),
            true,
        ),
        (
            "safe_dec_overflow",
            safe_cast(Arc::clone(&dec), Decimal128(10, 5)),
            true,
        ),
        ("safe_bad_cast", safe_cast(Arc::clone(&flag), Date32), true),
        (
            "non_bool_not",
            Arc::new(NotExpr::new(Arc::clone(&i64_c))),
            false,
        ),
        (
            "non_bool_and",
            bin_p(Arc::clone(&i64_c), Operator::And, Arc::clone(&flag)),
            false,
        ),
        (
            "non_bool_or",
            bin_p(Arc::clone(&flag), Operator::Or, i64_c),
            false,
        ),
        ("safe_dec_widen", safe_cast(dec, Decimal128(15, 5)), false),
        ("bool_not", Arc::new(NotExpr::new(Arc::clone(&flag))), false),
    ];
    let transcript = cases
        .into_iter()
        .map(|(label, expr, check_flatten)| -> Result<String> {
            let inf = is_infallible_physical_expr(&expr, &schema);
            if !check_flatten {
                return Ok(format!("{label}: inf={inf}"));
            }
            let inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
                vec![
                    ProjectionExpr::new(expr, "c"),
                    ProjectionExpr::new(Arc::clone(&flag), "flag"),
                ],
                Arc::clone(&base),
            )?);
            let outer_and = ProjectionExec::try_new(
                vec![ProjectionExpr::new(Arc::clone(&and_guard), "g")],
                Arc::clone(&inner),
            )?;
            let outer_drop = ProjectionExec::try_new(
                vec![ProjectionExpr::new(col_p("flag", 1), "flag")],
                Arc::clone(&inner),
            )?;
            let flat_and = !Arc::ptr_eq(flatten_projections(&outer_and).0, &inner);
            let flat_drop = !Arc::ptr_eq(flatten_projections(&outer_drop).0, &inner);
            Ok(format!(
                "{label}: inf={inf} flat_and={flat_and} flat_drop={flat_drop}"
            ))
        })
        .collect::<Result<Vec<_>>>()?
        .join("\n");
    assert_eq!(
        transcript,
        "\
nested_dict_eq: inf=false flat_and=false flat_drop=false
nested_dict_lt: inf=false flat_and=false flat_drop=false
nested_dict_in: inf=false flat_and=false flat_drop=false
ree_in: inf=false flat_and=false flat_drop=false
safe_dec_overflow: inf=false flat_and=false flat_drop=false
safe_bad_cast: inf=false flat_and=false flat_drop=false
non_bool_not: inf=false
non_bool_and: inf=false
non_bool_or: inf=false
safe_dec_widen: inf=true
bool_not: inf=true"
    );
    Ok(())
}

#[tokio::test]
async fn infallible_static_navigation_rejects_nested_and_encoded_partition_keys()
-> Result<()> {
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeOutputSpec, NavigationOffsets,
        Pattern, RowsPerMatch, Symbol, symbol_col_name,
    };
    use crate::execution::physical::MatchRecognizeQueryPlanner;
    use crate::planning::SymbolRelationships;
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
    };
    use datafusion::execution::context::QueryPlanner;
    use datafusion::functions_window::lead_lag::lead_udwf;
    use datafusion::logical_expr::{
        EmptyRelation, Extension, LogicalPlanBuilder, WindowFrame, WindowFrameBound,
        WindowFrameUnits, col,
        expr::{WindowFunction, WindowFunctionParams},
        lit,
    };
    use datafusion::physical_plan::displayable;

    async fn plan_for_key_type(
        ctx: &SessionContext,
        planner: &MatchRecognizeQueryPlanner,
        key_type: DataType,
    ) -> Result<String> {
        let base = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::try_from(Schema::new(vec![
                Field::new("p", key_type, true),
                Field::new("seq", DataType::Int64, false),
                Field::new("x", DataType::Int64, false),
            ]))?),
        });
        let next_x = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(lead_udwf()),
            params: WindowFunctionParams {
                args: vec![col("x")],
                partition_by: vec![col("p")],
                order_by: vec![col("seq").sort(true, false)],
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::CurrentRow,
                    WindowFrameBound::Following(ScalarValue::UInt64(Some(1))),
                ),
                filter: None,
                distinct: false,
                null_treatment: None,
            },
        }))
        .alias("__mr_expr_0");
        let windowed = LogicalPlanBuilder::from(base)
            .window(vec![next_x])?
            .build()?;
        let projected = LogicalPlanBuilder::from(windowed)
            .project(vec![
                col("p"),
                col("seq"),
                col("x"),
                Expr::IsTrue(Box::new(col("__mr_expr_0").gt(col("x"))))
                    .alias(symbol_col_name("A")),
            ])?
            .build()?;
        let mr = MatchRecognize::try_new(
            projected,
            LogicalMatchProgramInput {
                partition_by: vec![col("p")],
                order_by: vec![col("seq").sort(true, false)],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".into())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                    MatchRecognizeOutputSpec::with_validated_navigation_offsets(
                        vec![0, 1, 2],
                        vec![],
                        vec![],
                        NavigationOffsets::ZERO,
                    ),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;
        let logical = LogicalPlan::Extension(Extension { node: Arc::new(mr) });
        let physical = planner.create_physical_plan(&logical, &ctx.state()).await?;
        Ok(displayable(physical.as_ref()).indent(true).to_string())
    }

    let ctx = SessionContext::new();
    let planner = MatchRecognizeQueryPlanner::new();
    let primitive = plan_for_key_type(&ctx, &planner, DataType::Int64).await?;
    assert!(
        primitive.contains("static_input=PackedNavigation")
            && !primitive.contains("WindowAggExec"),
        "primitive PARTITION BY key should absorb NEXT window:\n{primitive}"
    );

    for (label, key_type) in [
        (
            "List",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        ),
        (
            "Dictionary",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int64)),
        ),
        (
            "RunEndEncoded",
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", DataType::Int64, true)),
            ),
        ),
    ] {
        let plan = plan_for_key_type(&ctx, &planner, key_type).await?;
        assert!(
            plan.contains("WindowAggExec") && !plan.contains("PackedNavigation"),
            "{label} PARTITION BY key must keep WindowAggExec instead of PackedNavigation:\n{plan}"
        );
    }
    Ok(())
}

#[test]
fn coalesce_shifted_comparison_binds_exact_3vl_formula() -> Result<()> {
    use crate::execution::classification::NavigationInput;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let ctx = SessionContext::new();
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("prev_x", DataType::Int64, true),
        Field::new("next_x", DataType::Int64, true),
    ]));
    let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
    let shifts = ShiftMap::from([
        (1, (Column::new("x", 0), -1, None)),
        (2, (Column::new("x", 0), 1, None)),
    ]);

    let sql_cases = [
        "COALESCE(prev_x, 0) < x",
        "CASE WHEN prev_x IS NOT NULL THEN prev_x ELSE 0 END < x",
        "x >= COALESCE(next_x, 100)",
        "x >= CASE WHEN next_x IS NULL THEN 100 ELSE next_x END",
        "COALESCE(prev_x, 10) = x",
        "COALESCE(prev_x, CAST(NULL AS BIGINT)) < x",
        "COALESCE(prev_x, 5) IS NOT NULL",
        "COALESCE(prev_x, CAST(NULL AS BIGINT)) IS NULL",
    ];
    let mut raw = Vec::new();
    let mut rules = Vec::new();
    for sql in sql_cases {
        let logical = ctx.parse_sql_expr(sql, &df_schema)?;
        let physical = ctx.create_physical_expr(logical, &df_schema)?;
        let simplified = PhysicalExprSimplifier::new(&schema).simplify(physical)?;
        let rule = bind_rule(&simplified, &shifts, 1, &mut raw, &schema)
            .unwrap_or_else(|| panic!("expected native rule for {sql}: {simplified}"));
        assert!(
            !matches!(rule, StaticRule::Expr(_)),
            "expected native non-expression rule for {sql}, got {rule:?}"
        );
        rules.push(rule);
    }
    let classification =
        StaticClassification::for_predicates(rules).expect("valid static rules");
    // Partition values: [Some(10), Some(10), None, Some(5), Some(100), Some(-1)]
    // Covers: partition start (prev=NULL), tie with prev & default (10),
    // current NULL, post-NULL in-partition prev=NULL, partition end (next=NULL), negative x.
    let xs: Vec<Option<i64>> =
        vec![Some(10), Some(10), None, Some(5), Some(100), Some(-1)];
    let n = xs.len();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)])),
        vec![Arc::new(Int64Array::from(xs.clone())) as ArrayRef],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let memory = MemoryConsumer::new("coalesce-3vl").register(&pool);
    let mut history = SharedHistoryBuffer::new(batch.schema(), memory.new_empty());
    history.append(batch.clone())?;
    let range = 0..n;
    let nav_input = NavigationInput {
        origin: 0,
        ranges: std::slice::from_ref(&range),
        first_start: 0,
        last_end: n,
    };
    let mut masks = Vec::new();
    classification.append(&batch, 0..n, &mut masks)?;
    classification
        .navigation
        .as_ref()
        .expect("shifted coalesce rules require navigation")
        .classify(&history, nav_input, (0, &batch), 0, &mut masks, &memory)?;
    for i in 0..n {
        let x = xs[i];
        let prev = if i == 0 { None } else { xs[i - 1] };
        let next = if i + 1 == n { None } else { xs[i + 1] };
        let expected = [
            // COALESCE(prev_x, 0) < x
            x.is_some_and(|xv| prev.unwrap_or(0) < xv),
            // CASE WHEN prev_x IS NOT NULL THEN prev_x ELSE 0 END < x
            x.is_some_and(|xv| prev.unwrap_or(0) < xv),
            // x >= COALESCE(next_x, 100)
            x.is_some_and(|xv| xv >= next.unwrap_or(100)),
            // x >= CASE WHEN next_x IS NULL THEN 100 ELSE next_x END
            x.is_some_and(|xv| xv >= next.unwrap_or(100)),
            // COALESCE(prev_x, 10) = x
            x.is_some_and(|xv| prev.unwrap_or(10) == xv),
            // COALESCE(prev_x, NULL) < x
            matches!((prev, x), (Some(p), Some(xv)) if p < xv),
            // COALESCE(prev_x, 5) IS NOT NULL
            true,
            // COALESCE(prev_x, NULL) IS NULL
            prev.is_none(),
        ];
        for (bit, &want) in expected.iter().enumerate() {
            let got = (masks[i] & (1u64 << bit)) != 0;
            assert_eq!(
                got, want,
                "row {i} ({}) mismatch: x={x:?}, prev={prev:?}, next={next:?}",
                sql_cases[bit]
            );
        }
    }
    Ok(())
}

#[test]
fn shifted_literal_comparisons_absorb_defaults_and_nulls_across_partitions() -> Result<()>
{
    use crate::execution::classification::NavigationInput;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;
    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let ctx = SessionContext::new();
    let schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int32, true),
        Field::new("prev2_def", DataType::Int32, true),
        Field::new("next1_def", DataType::Int32, true),
        Field::new("prev1_null", DataType::Int32, true),
    ]));
    let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
    let shifts = ShiftMap::from([
        (
            1,
            (
                Column::new("qty", 0),
                -2,
                Some(Arc::new(ScalarValue::Int32(Some(-1)))),
            ),
        ),
        (
            2,
            (
                Column::new("qty", 0),
                1,
                Some(Arc::new(ScalarValue::Int32(Some(0)))),
            ),
        ),
        (3, (Column::new("qty", 0), -1, None)),
    ]);

    let sql_cases = [
        "prev2_def >= 500",
        "next1_def >= 0",
        "prev1_null >= 500",
        "prev2_def >= 500 AND (qty IS NULL OR qty < 50)",
        "qty > 600 AND next1_def >= 0",
        "prev2_def < 0",
    ];
    let mut raw = Vec::new();
    let mut rules = Vec::new();
    for sql in sql_cases {
        let logical = ctx.parse_sql_expr(sql, &df_schema)?;
        let physical = ctx.create_physical_expr(logical, &df_schema)?;
        let simplified = PhysicalExprSimplifier::new(&schema).simplify(physical)?;
        let rule = bind_rule(&simplified, &shifts, 1, &mut raw, &schema)
            .unwrap_or_else(|| panic!("expected native rule for {sql}: {simplified}"));
        assert!(
            matches!(
                rule,
                StaticRule::NeighborLiteral(..) | StaticRule::Formula(_)
            ),
            "expected native NeighborLiteral/Formula for {sql}, got {rule:?}"
        );
        rules.push(rule);
    }
    let classification =
        StaticClassification::for_predicates(rules).expect("valid static rules");
    // Three partitions of lengths 1, 2, and 5 split across two batches to test
    // edge defaults, in-partition NULLs, and cross-batch shifts.
    let qtys: Vec<Option<i32>> = vec![
        // Partition 0 (len 1): [0..1]
        Some(700),
        // Partition 1 (len 2): [1..3]
        Some(650),
        None,
        // Partition 2 (len 5): [3..8]
        Some(500),
        None,
        Some(20),
        Some(700),
        Some(-5),
    ];
    let b0 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("qty", DataType::Int32, true)])),
        vec![Arc::new(Int32Array::from(qtys[0..4].to_vec())) as ArrayRef],
    )?;
    let b1 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("qty", DataType::Int32, true)])),
        vec![Arc::new(Int32Array::from(qtys[4..8].to_vec())) as ArrayRef],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let memory = MemoryConsumer::new("shifted-literal-3vl").register(&pool);
    let mut history = SharedHistoryBuffer::new(b0.schema(), memory.new_empty());
    history.append(b0.clone())?;
    history.append(b1.clone())?;

    let partitions = [0..1, 1..3, 3..8];
    let nav_input = NavigationInput {
        origin: 0,
        ranges: &partitions,
        first_start: 0,
        last_end: qtys.len(),
    };
    let nav = classification.navigation.as_ref().expect("navigation");
    let mut masks = vec![0_u64; qtys.len()];
    nav.classify(&history, nav_input, (0, &b0), 0, &mut masks[0..4], &memory)?;
    nav.classify(&history, nav_input, (4, &b1), 0, &mut masks[4..8], &memory)?;

    for (i, &qty) in qtys.iter().enumerate() {
        let p = &partitions[partitions.partition_point(|r| r.end <= i)];
        let prev2 = if i >= p.start + 2 {
            qtys[i - 2]
        } else {
            Some(-1)
        };
        let next1 = if i + 1 < p.end { qtys[i + 1] } else { Some(0) };
        let prev1 = if i > p.start { qtys[i - 1] } else { None };
        let expected = [
            prev2.is_some_and(|v| v >= 500),
            next1.is_some_and(|v| v >= 0),
            prev1.is_some_and(|v| v >= 500),
            prev2.is_some_and(|v| v >= 500) && qty.is_none_or(|v| v < 50),
            qty.is_some_and(|v| v > 600) && next1.is_some_and(|v| v >= 0),
            prev2.is_some_and(|v| v < 0),
        ];
        for (bit, &want) in expected.iter().enumerate() {
            let got = (masks[i] & (1_u64 << bit)) != 0;
            assert_eq!(
                got, want,
                "row {i} ({}) mismatch: qty={qty:?}, prev2={prev2:?}, next1={next1:?}, prev1={prev1:?}",
                sql_cases[bit]
            );
        }
    }
    Ok(())
}

#[test]
fn dictionary_coalesce_comparisons_preserve_merge_errors() -> Result<()> {
    use datafusion::common::config::ConfigOptions;
    use datafusion::functions::core::coalesce;

    // Merging 128 values from y with one dictionary default exhausts Int8
    // keys. Binding must retain the upstream kernel rather than replacing
    // it with a Formula that never performs that fallible dictionary merge.
    for value_type in [DataType::Utf8, DataType::Utf8View] {
        let ty =
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type.clone()));
        let schema = Schema::new(vec![
            Field::new("x", ty.clone(), true),
            Field::new("y", ty.clone(), true),
            Field::new("shifted_y", ty.clone(), true),
        ]);
        let value = match value_type {
            DataType::Utf8 => ScalarValue::Utf8(Some("default".into())),
            DataType::Utf8View => ScalarValue::Utf8View(Some("default".into())),
            _ => unreachable!(),
        };
        let default: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(
            ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(value)),
        ));
        for shift in [None, Some(0), Some(-1), Some(1)] {
            let shifts = shift.map_or_else(ShiftMap::new, |offset| {
                ShiftMap::from([(2, (Column::new("y", 1), offset, None))])
            });
            let y: Arc<dyn PhysicalExpr> = Arc::new(if shift.is_some() {
                Column::new("shifted_y", 2)
            } else {
                Column::new("y", 1)
            });
            let coalesced: Vec<Arc<dyn PhysicalExpr>> = vec![
                Arc::new(ScalarFunctionExpr::new(
                    "coalesce",
                    coalesce(),
                    vec![Arc::clone(&y), Arc::clone(&default)],
                    Arc::new(Field::new("coalesce", ty.clone(), true)),
                    Arc::new(ConfigOptions::new()),
                )),
                Arc::new(CaseExpr::try_new(
                    None,
                    vec![(
                        Arc::new(IsNullExpr::new(Arc::clone(&y))),
                        Arc::clone(&default),
                    )],
                    Some(Arc::clone(&y)),
                )?),
                Arc::new(CaseExpr::try_new(
                    None,
                    vec![(Arc::new(IsNotNullExpr::new(Arc::clone(&y))), Arc::clone(&y))],
                    Some(Arc::clone(&default)),
                )?),
            ];
            for expr in coalesced {
                assert!(coalesce_column_literal(&expr).is_some());
                for reversed in [false, true] {
                    let x: Arc<dyn PhysicalExpr> = Arc::new(Column::new("x", 0));
                    let (left, op, right) = if reversed {
                        (Arc::clone(&expr), Operator::Gt, x)
                    } else {
                        (x, Operator::Lt, Arc::clone(&expr))
                    };
                    let comparison: Arc<dyn PhysicalExpr> =
                        Arc::new(BinaryExpr::new(left, op, right));
                    let mut raw = Vec::new();
                    assert!(
                        bind_coalesce_comparison(
                            &comparison,
                            &shifts,
                            2,
                            &mut raw,
                            &schema
                        )
                        .is_none(),
                        "dictionary merge must remain upstream: {comparison}, shift={shift:?}"
                    );
                    assert!(
                        bind_rule(&comparison, &shifts, 2, &mut raw, &schema).is_none()
                    );
                    assert!(raw.is_empty());
                }
                for comparison in [
                    bin_p(Arc::clone(&expr), Operator::Eq, Arc::clone(&default)),
                    bin_p(Arc::clone(&default), Operator::NotEq, Arc::clone(&expr)),
                    Arc::new(InListExpr::try_new(
                        Arc::clone(&expr),
                        vec![Arc::clone(&default)],
                        false,
                        &schema,
                    )?) as Arc<dyn PhysicalExpr>,
                ] {
                    let mut raw = Vec::new();
                    assert!(
                        bind_coalesce_comparison(
                            &comparison,
                            &shifts,
                            2,
                            &mut raw,
                            &schema
                        )
                        .is_none(),
                        "dictionary literal coalesce must remain upstream: {comparison}, shift={shift:?}"
                    );
                    assert!(
                        bind_rule(&comparison, &shifts, 2, &mut raw, &schema).is_none()
                    );
                    assert!(raw.is_empty());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn coalesce_column_literal_requires_builtin_coalesce_func_identity() {
    use datafusion::common::config::ConfigOptions;
    use datafusion::functions::core::coalesce;
    use datafusion::logical_expr::{Volatility, create_udf};

    let schema = Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("prev_x", DataType::Int64, true),
    ]);
    let shifts = ShiftMap::from([(1, (Column::new("x", 0), -1, None))]);
    let args: Vec<Arc<dyn PhysicalExpr>> = vec![
        Arc::new(Column::new("prev_x", 1)),
        Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
    ];
    let return_field = Arc::new(Field::new("coalesce", DataType::Int64, true));
    let config = Arc::new(ConfigOptions::new());

    let custom_udf = create_udf(
        "coalesce",
        vec![DataType::Int64, DataType::Int64],
        DataType::Int64,
        Volatility::Immutable,
        Arc::new(|args| Ok(args[0].clone())),
    );
    let custom_call: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "coalesce",
        Arc::new(custom_udf),
        args.clone(),
        Arc::clone(&return_field),
        Arc::clone(&config),
    ));
    assert!(coalesce_column_literal(&custom_call).is_none());

    let custom_is_not_null: Arc<dyn PhysicalExpr> =
        Arc::new(IsNotNullExpr::new(Arc::clone(&custom_call)));
    let custom_cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&custom_call),
        Operator::Lt,
        Arc::new(Column::new("x", 0)),
    ));
    let mut raw = Vec::new();
    assert!(bind_rule(&custom_is_not_null, &shifts, 1, &mut raw, &schema).is_none());
    assert!(bind_rule(&custom_cmp, &shifts, 1, &mut raw, &schema).is_none());
    assert!(raw.is_empty());

    let builtin_call: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "coalesce",
        coalesce(),
        args,
        return_field,
        config,
    ));
    let (col, lit) = coalesce_column_literal(&builtin_call)
        .expect("built-in CoalesceFunc should match");
    assert_eq!(col.index(), 1);
    assert_eq!(lit, &ScalarValue::Int64(Some(5)));

    let builtin_is_not_null: Arc<dyn PhysicalExpr> =
        Arc::new(IsNotNullExpr::new(Arc::clone(&builtin_call)));
    let builtin_cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&builtin_call),
        Operator::Lt,
        Arc::new(Column::new("x", 0)),
    ));
    assert!(matches!(
        bind_rule(&builtin_is_not_null, &shifts, 1, &mut raw, &schema),
        Some(StaticRule::Constant(true))
    ));
    assert!(matches!(
        bind_rule(&builtin_cmp, &shifts, 1, &mut raw, &schema),
        Some(StaticRule::Formula(_))
    ));
}

#[tokio::test]
async fn null_defaults_preserve_window_cast_errors() -> Result<()> {
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeOutputSpec, Pattern,
        RowsPerMatch, Symbol, symbol_col_name,
    };
    use crate::execution::physical::MatchRecognizeQueryPlanner;
    use crate::planning::SymbolRelationships;
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
    };
    use datafusion::execution::context::QueryPlanner;
    use datafusion::functions_window::lead_lag::lag_udwf;
    use datafusion::logical_expr::{
        Extension, LogicalPlanBuilder, WindowFrame, WindowFrameBound, WindowFrameUnits,
        col,
        expr::{WindowFunction, WindowFunctionParams},
        lit,
    };
    use datafusion::physical_plan::{collect, displayable};

    let ctx = SessionContext::new();
    for (source, default_null, absorbed) in [
        (
            ScalarValue::Date32(Some(1)),
            ScalarValue::Boolean(None),
            false,
        ),
        (ScalarValue::Date32(Some(1)), ScalarValue::Null, true),
        (ScalarValue::Int64(Some(1)), ScalarValue::Int64(None), true),
        (ScalarValue::Int32(Some(1)), ScalarValue::Int64(None), true),
    ] {
        let label = format!("LAG({:?}, 1, {default_null:?})", source.data_type());
        let cast_result = default_null.cast_to(&source.data_type());
        // Exercise the same admission check used by window_shift. DataFusion
        // rejects uncastable defaults before a physical WindowExpr exists.
        let schema = Schema::new(vec![Field::new("v", source.data_type(), true)]);
        let args: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Column::new("v", 0)),
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            Arc::new(Literal::new(default_null.clone())),
        ];
        assert_eq!(
            literal_default_shift(&args, &source.data_type(), false, &schema).is_some(),
            absorbed,
            "{label}",
        );
        let base = LogicalPlanBuilder::values(vec![
            vec![lit(1_i64), lit(source.clone())],
            vec![lit(2_i64), lit(source)],
        ])?
        .project(vec![col("column1").alias("seq"), col("column2").alias("v")])?
        .build()?;
        // Use a typed literal, as after SQL constant folding of CAST(NULL AS ...).
        let prev = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(lag_udwf()),
            params: WindowFunctionParams {
                args: vec![col("v"), lit(1_i64), lit(default_null)],
                partition_by: vec![],
                order_by: vec![col("seq").sort(true, false)],
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
                    WindowFrameBound::CurrentRow,
                ),
                filter: None,
                distinct: false,
                null_treatment: None,
            },
        }))
        .alias("__mr_expr_0");
        let input = LogicalPlanBuilder::from(base)
            .window(vec![prev])?
            .project(vec![
                col("seq"),
                col("v"),
                col("__mr_expr_0").is_null().alias(symbol_col_name("A")),
            ])?
            .build()?;
        let mr = MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![col("seq").sort(true, false)],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".into())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                    MatchRecognizeOutputSpec::new(vec![0, 1], vec![], vec![]),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;
        let logical = LogicalPlan::Extension(Extension { node: Arc::new(mr) });
        let physical = MatchRecognizeQueryPlanner::new()
            .create_physical_plan(&logical, &ctx.state())
            .await;
        if !absorbed {
            let expected = cast_result.expect_err("Boolean NULL cannot cast to Date32");
            let error =
                physical.expect_err("DataFusion must preserve the default cast error");
            assert!(
                error.to_string().contains(&expected.to_string()),
                "{label}: {error}"
            );
            continue;
        }
        let physical = physical?;
        let plan = displayable(physical.as_ref()).indent(true).to_string();
        assert_eq!(
            plan.contains("PackedNavigation"),
            absorbed,
            "{label}:\n{plan}"
        );
        assert_eq!(
            plan.contains("WindowAggExec"),
            !absorbed,
            "{label}:\n{plan}"
        );
        let schema = physical.schema();
        let batches = collect(physical, ctx.task_ctx()).await?;
        let batch = datafusion::arrow::compute::concat_batches(&schema, &batches)?;
        assert_eq!(batch.num_rows(), 1, "{label}");
        assert_eq!(
            ScalarValue::try_from_array(batch.column(0), 0)?,
            ScalarValue::Int64(Some(1)),
            "{label} must match only the out-of-partition NULL"
        );
    }
    Ok(())
}

#[tokio::test]
async fn null_source_window_with_typed_null_default_is_not_absorbed() -> Result<()> {
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeOutputSpec, NavigationOffsets,
        Pattern, RowsPerMatch, Symbol, symbol_col_name,
    };
    use crate::execution::physical::MatchRecognizeQueryPlanner;
    use crate::planning::SymbolRelationships;
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput,
    };
    use datafusion::execution::context::QueryPlanner;
    use datafusion::functions_window::lead_lag::lag_udwf;
    use datafusion::logical_expr::{
        Extension, LogicalPlanBuilder, WindowFrame, WindowFrameBound, WindowFrameUnits,
        col,
        expr::{WindowFunction, WindowFunctionParams},
        lit,
    };
    use datafusion::physical_plan::{collect, displayable};

    async fn run_case(
        ctx: &SessionContext,
        planner: &MatchRecognizeQueryPlanner,
        default_null: ScalarValue,
        predicate: Expr,
    ) -> Result<(String, usize)> {
        let base = LogicalPlanBuilder::values(vec![
            vec![lit(1_i64), lit(ScalarValue::Null)],
            vec![lit(2_i64), lit(ScalarValue::Null)],
        ])?
        .project(vec![col("column1").alias("seq"), col("column2").alias("n")])?
        .build()?;
        let prev_n = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(lag_udwf()),
            params: WindowFunctionParams {
                args: vec![col("n"), lit(1_i64), lit(default_null)],
                partition_by: vec![],
                order_by: vec![col("seq").sort(true, false)],
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(Some(1))),
                    WindowFrameBound::CurrentRow,
                ),
                filter: None,
                distinct: false,
                null_treatment: None,
            },
        }))
        .alias("__mr_expr_0");
        let windowed = LogicalPlanBuilder::from(base)
            .window(vec![prev_n])?
            .build()?;
        let projected = LogicalPlanBuilder::from(windowed)
            .project(vec![
                col("seq"),
                col("n"),
                predicate.alias(symbol_col_name("A")),
            ])?
            .build()?;
        let mr = MatchRecognize::try_new(
            projected,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![col("seq").sort(true, false)],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Symbol(Symbol::Named("A".into())),
                symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
                match_aware: None,
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                    MatchRecognizeOutputSpec::with_validated_navigation_offsets(
                        vec![0, 1],
                        vec![],
                        vec![],
                        NavigationOffsets::ZERO,
                    ),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;
        let logical = LogicalPlan::Extension(Extension { node: Arc::new(mr) });
        let physical = planner.create_physical_plan(&logical, &ctx.state()).await?;
        let plan = displayable(physical.as_ref()).indent(true).to_string();
        let batches = collect(physical, ctx.task_ctx()).await?;
        let total_rows = batches.iter().map(|b| b.num_rows()).sum();
        Ok((plan, total_rows))
    }

    let ctx = SessionContext::new();
    let planner = MatchRecognizeQueryPlanner::new();
    for (label, default_null, predicate) in [
        (
            "CAST(NULL AS BIGINT)",
            ScalarValue::Int64(None),
            Expr::IsTrue(Box::new(col("__mr_expr_0").gt(lit(0_i64)))),
        ),
        (
            "CAST(NULL AS BOOLEAN)",
            ScalarValue::Boolean(None),
            Expr::IsTrue(Box::new(col("__mr_expr_0"))),
        ),
    ] {
        let (plan, rows) = run_case(&ctx, &planner, default_null, predicate).await?;
        assert!(
            plan.contains("WindowAggExec") && !plan.contains("PackedNavigation"),
            "LAG(null_col, 1, {label}) must keep WindowAggExec instead of PackedNavigation:\n{plan}"
        );
        assert_eq!(rows, 0, "LAG(null_col, 1, {label}) should yield 0 matches");
    }

    // Defensively verify bind_atom (Boolean branch) and expression_rule reject
    // mismatched shifted source types even if supplied directly.
    let schema = Schema::new(vec![
        Field::new("n", DataType::Null, true),
        Field::new("prev_i64", DataType::Int64, true),
        Field::new("prev_bool", DataType::Boolean, true),
    ]);
    let shifts = ShiftMap::from([
        (1, (Column::new("n", 0), -1, None)),
        (2, (Column::new("n", 0), -1, None)),
    ]);
    let bool_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("prev_bool", 2));
    let cmp_i64: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("prev_i64", 1)),
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::Int64(Some(0)))),
    ));
    let mut raw = Vec::new();
    assert!(
        bind_atom(&bool_col, &shifts, 1, &mut raw, &schema, &HashSet::new()).is_none()
    );
    assert!(bind_rule(&bool_col, &shifts, 1, &mut raw, &schema).is_none());
    assert!(bind_rule(&cmp_i64, &shifts, 1, &mut raw, &schema).is_none());
    assert!(expression_rule(&cmp_i64, &shifts, 1, &mut raw, &schema, false).is_none());
    assert!(raw.is_empty());
    Ok(())
}

#[test]
fn in_list_all_null_validates_probe_and_null_casts() -> Result<()> {
    let ctx = SessionContext::new();
    let schema = Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("d", DataType::Date32, true),
        Field::new("unbound", DataType::Int64, true),
    ]);
    let df_schema = DFSchema::try_from(schema.clone())?;
    let shifts = ShiftMap::new();
    let cast_null_i64: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
        Arc::new(Literal::new(ScalarValue::Null)),
        DataType::Int64,
        None,
    ));
    let cast_null_f64: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
        Arc::new(Literal::new(ScalarValue::Null)),
        DataType::Float64,
        None,
    ));

    // Fallible LHS (`1 / x`) and volatile LHS (`random()`) with an all-NULL
    // IN list must not collapse to Constant(false).
    let div: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        Operator::Divide,
        Arc::new(Column::new("x", 0)),
    ));
    let fallible_in: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        div,
        vec![Arc::clone(&cast_null_i64)],
        false,
        &schema,
    )?);
    let random = ctx
        .create_physical_expr(ctx.parse_sql_expr("random()", &df_schema)?, &df_schema)?;
    let volatile_in: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        random,
        vec![cast_null_f64],
        false,
        &schema,
    )?);
    // Unbound column (`index >= width` not present in `shifts`) must be rejected.
    let unbound_in: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("unbound", 2)),
        vec![Arc::clone(&cast_null_i64)],
        false,
        &schema,
    )?);
    // Uncastable NULL cast (`CAST(CAST(NULL AS BOOLEAN) AS DATE)`) must be rejected.
    let bad_null_cast: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
        Arc::new(Literal::new(ScalarValue::Boolean(None))),
        DataType::Date32,
        None,
    ));
    let bad_cast_in: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("d", 1)),
        vec![bad_null_cast],
        false,
        &schema,
    )?);

    for (label, expr) in [
        ("fallible LHS", fallible_in),
        ("volatile LHS", volatile_in),
        ("unbound column LHS", unbound_in),
        ("uncastable NULL cast", bad_cast_in),
    ] {
        let mut raw = Vec::new();
        assert!(
            bind_rule(&expr, &shifts, 2, &mut raw, &schema).is_none(),
            "{label} must not bind"
        );
        assert!(raw.is_empty(), "{label} must not mutate raw");
    }

    // Even a bound column probe with an all-NULL IN list must not collapse to
    // Constant(false), so ProjectionPushdown cannot prune upstream fallible
    // or volatile projections feeding that column.
    let all_null_col: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("x", 0)),
        vec![Arc::clone(&cast_null_i64)],
        false,
        &schema,
    )?);
    // Mixed list with an uncastable NULL cast must also be rejected.
    let mixed_bad_cast: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("d", 1)),
        vec![
            Arc::new(Literal::new(ScalarValue::Date32(Some(1)))),
            Arc::new(CastExpr::new(
                Arc::new(Literal::new(ScalarValue::Boolean(None))),
                DataType::Date32,
                None,
            )),
        ],
        false,
        &schema,
    )?);
    for (label, expr) in [
        ("all-NULL column probe", all_null_col),
        ("mixed uncastable NULL cast", mixed_bad_cast),
    ] {
        let mut raw = Vec::new();
        assert!(
            bind_rule(&expr, &shifts, 2, &mut raw, &schema).is_none(),
            "{label} must not bind"
        );
        assert!(raw.is_empty(), "{label} must not mutate raw");
    }

    // Non-null + castable NULL list preserves Literal/ColumnFormula binding.
    let mut raw = Vec::new();
    let mixed_in: Arc<dyn PhysicalExpr> = Arc::new(InListExpr::try_new(
        Arc::new(Column::new("x", 0)),
        vec![
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            cast_null_i64,
        ],
        false,
        &schema,
    )?);
    assert!(matches!(
        bind_rule(&mixed_in, &shifts, 2, &mut raw, &schema),
        Some(StaticRule::Literal(
            0,
            Operator::Eq,
            ScalarValue::Int64(Some(1))
        ))
    ));
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn projected_cast_reuses_column_without_retaining_dead_source_column() -> Result<()>
{
    use crate::execution::physical::classification::comparison_expr;
    use datafusion::arrow::array::{ArrayRef, Decimal128Array, Int64Array, RecordBatch};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::displayable;
    use datafusion_hash_grouped_order::HashGroupedOrderExec;

    // Unit check: excluded target slots are never reused as operands.
    let schema = Schema::new(vec![Field::new(
        "raw_price",
        DataType::Decimal128(15, 2),
        false,
    )]);
    let cast_expr: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
        Arc::new(Column::new("raw_price", 0)),
        DataType::Float64,
        None,
    ));
    let cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&cast_expr),
        Operator::GtEq,
        Arc::new(Literal::new(ScalarValue::Float64(Some(100.0)))),
    ));
    let mut raw = vec![ProjectionExpr::new(Arc::clone(&cast_expr), "p")];
    let rule = bind_rule_excluding(
        &cmp,
        &ShiftMap::new(),
        1,
        &mut raw,
        &schema,
        &HashSet::new(),
    );
    assert!(matches!(
        rule,
        Some(StaticRule::Literal(
            0,
            Operator::GtEq,
            ScalarValue::Float64(Some(100.0))
        ))
    ));
    assert_eq!(raw.len(), 1, "must not append duplicate raw_price column");

    // Excluded slot must not be reused.
    let mut excluded_raw = vec![ProjectionExpr::new(Arc::clone(&cast_expr), "p")];
    let excluded_rule = bind_rule_excluding(
        &cmp,
        &ShiftMap::new(),
        1,
        &mut excluded_raw,
        &schema,
        &HashSet::from([0]),
    );
    assert!(matches!(excluded_rule, Some(StaticRule::Expr(_))));
    assert_eq!(excluded_raw.len(), 2);

    // Projected Boolean BinaryExpr (without its operand projected separately)
    // still reuses the projected Boolean column directly.
    let mut bool_raw = vec![ProjectionExpr::new(Arc::clone(&cmp), "is_high")];
    let bool_rule = bind_rule_excluding(
        &cmp,
        &ShiftMap::new(),
        1,
        &mut bool_raw,
        &schema,
        &HashSet::new(),
    );
    assert!(matches!(
        bool_rule,
        Some(StaticRule::Literal(
            0,
            Operator::Eq,
            ScalarValue::Boolean(Some(true))
        ))
    ));
    assert_eq!(bool_raw.len(), 1);

    // comparison_expr accepts only strict comparisons against non-NULL literals.
    let distinct: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&cast_expr),
        Operator::IsDistinctFrom,
        Arc::new(Literal::new(ScalarValue::Float64(Some(100.0)))),
    ));
    let null_eq: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        cast_expr,
        Operator::Eq,
        Arc::new(Literal::new(ScalarValue::Float64(None))),
    ));
    assert!(comparison_expr(&distinct).is_none());
    assert!(comparison_expr(&null_eq).is_none());

    // End-to-end SQL check: CTE cast drops dead Decimal128 source column
    // and unlocks PackedComparisons pre-sort pruning on HashGroupedOrderExec.
    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("raw_price", DataType::Decimal128(15, 2), false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 1, 2, 2, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1, 2, 3, 1, 2, 3])) as ArrayRef,
            Arc::new(
                Decimal128Array::from(vec![5000, 15000, 20000, 1000, 2000, 3000])
                    .with_precision_and_scale(15, 2)?,
            ) as ArrayRef,
        ],
    )?;
    ctx.register_batch("orders_cte", batch)?;
    let df = ctx
        .sql(
            "WITH ord AS (
                 SELECT k, ts, CAST(raw_price AS DOUBLE) AS p FROM orders_cte
             )
             SELECT k, last_p
             FROM ord
             MATCH_RECOGNIZE (
                 PARTITION BY k ORDER BY ts
                 MEASURES LAST(HIGH.p) AS last_p
                 ONE ROW PER MATCH
                 PATTERN (LOW HIGH{2,})
                 DEFINE LOW AS p < 100.0, HIGH AS p >= 150.0
             )",
        )
        .await?;
    let plan = df.clone().create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        rendered.contains("packed_comparisons="),
        "expected PackedComparisons pre-sort pruning:\n{rendered}"
    );
    let mut stack = vec![Arc::clone(&plan)];
    let mut grouped_schema = None;
    while let Some(node) = stack.pop() {
        if let Some(group) = node.downcast_ref::<HashGroupedOrderExec>() {
            grouped_schema = Some(group.input().schema());
            break;
        }
        stack.extend(node.children().into_iter().cloned());
    }
    let grouped_schema = grouped_schema
        .unwrap_or_else(|| panic!("expected HashGroupedOrderExec in plan:\n{rendered}"));
    let field_names: Vec<&str> = grouped_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(
        field_names,
        ["k", "ts", "p"],
        "dead raw_price source column must not be carried alongside cast p:\n{rendered}"
    );
    let rows: usize = df.collect().await?.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 1);
    Ok(())
}

fn col_p(name: &str, idx: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, idx))
}

fn lit_p(value: ScalarValue) -> Arc<dyn PhysicalExpr> {
    Arc::new(Literal::new(value))
}

fn bin_p(
    left: Arc<dyn PhysicalExpr>,
    op: Operator,
    right: Arc<dyn PhysicalExpr>,
) -> Arc<dyn PhysicalExpr> {
    Arc::new(BinaryExpr::new(left, op, right))
}

fn coalesce_p(
    col: Arc<dyn PhysicalExpr>,
    lit: ScalarValue,
    ty: DataType,
) -> Arc<dyn PhysicalExpr> {
    use datafusion::common::config::ConfigOptions;
    use datafusion::functions::core::coalesce;

    Arc::new(ScalarFunctionExpr::new(
        "coalesce",
        coalesce(),
        vec![col, lit_p(lit)],
        Arc::new(Field::new("c", ty, true)),
        Arc::new(ConfigOptions::new()),
    ))
}

#[test]
fn coalesce_null_tests_reject_unsupported_merge_types() -> Result<()> {
    let dict = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let shifts = ShiftMap::new();
    let d_lit = |v| ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(v));
    let d_str = || ScalarValue::Utf8(Some("d".into()));
    let ree = DataType::RunEndEncoded(
        Arc::new(Field::new("r", DataType::Int32, false)),
        Arc::new(Field::new("v", DataType::Utf8, true)),
    );
    let nested = DataType::Struct(vec![Field::new("d", dict.clone(), true)].into());
    for (ty, lits) in [
        (nested, [d_str(), ScalarValue::Null]),
        (ree, [d_str(), ScalarValue::Null]),
        (dict, [d_lit(d_str()), d_lit(ScalarValue::Utf8(None))]),
    ] {
        let schema = Schema::new(vec![Field::new("c", ty.clone(), true)]);
        let col = col_p("c", 0);
        for lit in lits {
            let coal = coalesce_p(Arc::clone(&col), lit.clone(), ty.clone());
            let case: Arc<dyn PhysicalExpr> = Arc::new(CaseExpr::try_new(
                None,
                vec![(Arc::new(IsNullExpr::new(Arc::clone(&col))), lit_p(lit))],
                Some(Arc::clone(&col)),
            )?);
            for inner in [coal, case] {
                assert!(coalesce_column_literal(&inner).is_some());
                let is_null: Arc<dyn PhysicalExpr> =
                    Arc::new(IsNullExpr::new(Arc::clone(&inner)));
                let is_not_null: Arc<dyn PhysicalExpr> =
                    Arc::new(IsNotNullExpr::new(inner));
                for e in [is_null, is_not_null] {
                    let mut raw = Vec::new();
                    assert!(
                        bind_atom(&e, &shifts, 1, &mut raw, &schema, &HashSet::new())
                            .is_none()
                            && bind_rule(&e, &shifts, 1, &mut raw, &schema).is_none()
                            && raw.is_empty()
                    );
                }
            }
        }
    }
    let small = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
    let oob = col_p("oob", 9);
    for e in [
        Arc::clone(&oob),
        bin_p(oob, Operator::Eq, lit_p(ScalarValue::Int64(Some(1)))),
    ] {
        assert!(bind_rule(&e, &shifts, 10, &mut Vec::new(), &small).is_none());
    }
    Ok(())
}

#[test]
fn bind_formula_rolls_back_raw_on_speculative_fallback() -> Result<()> {
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
        Field::new("flag", DataType::Boolean, false),
    ]);
    let (a, b, flag) = (col_p("a", 0), col_p("b", 1), col_p("flag", 2));
    let cmp_plus = bin_p(
        Arc::clone(&a),
        Operator::Eq,
        bin_p(
            Arc::clone(&b),
            Operator::Plus,
            lit_p(ScalarValue::Int64(Some(1))),
        ),
    );
    let c_alias = bin_p(
        Arc::clone(&a),
        Operator::Eq,
        coalesce_p(Arc::clone(&b), ScalarValue::Int64(Some(0)), DataType::Int64),
    );
    let c_mismatch = bin_p(
        a,
        Operator::Eq,
        coalesce_p(b, ScalarValue::Int32(Some(0)), DataType::Int64),
    );
    for (alias, projected, rhs) in [
        (
            "cmp",
            Arc::clone(&cmp_plus),
            Arc::new(IsNullExpr::new(Arc::clone(&cmp_plus))) as Arc<dyn PhysicalExpr>,
        ),
        (
            "cmp",
            Arc::clone(&cmp_plus),
            Arc::new(IsNotNullExpr::new(cmp_plus)) as Arc<dyn PhysicalExpr>,
        ),
        ("b", Arc::clone(&c_alias), c_alias),
        ("cmp", Arc::clone(&c_mismatch), c_mismatch),
    ] {
        let expr = bin_p(Arc::clone(&flag), Operator::And, rhs);
        let mut raw = vec![
            ProjectionExpr::new(Arc::clone(&flag), "flag"),
            ProjectionExpr::new(projected, alias),
        ];
        assert!(matches!(
            bind_rule(&expr, &ShiftMap::new(), 3, &mut raw, &schema),
            Some(StaticRule::Formula(_))
        ));
        assert_eq!(
            raw.len(),
            2,
            "speculative fallback leaked column for {alias}"
        );
    }
    Ok(())
}

#[test]
fn flatten_projections_stops_at_lambda_expr() -> Result<()> {
    use datafusion::physical_expr::expressions::{LambdaExpr, LambdaVariable};
    use datafusion::physical_plan::empty::EmptyExec;

    let s2 = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let s1 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let df1 = DFSchema::try_from(s1.as_ref().clone())?;
    let ctx = SessionContext::new();
    let div = bin_p(
        lit_p(ScalarValue::Int64(Some(1))),
        Operator::Divide,
        col_p("a", 0),
    );
    let rand = ctx.create_physical_expr(ctx.parse_sql_expr("random()", &df1)?, &df1)?;
    for (schema, alias, inner_expr, ty, bare_var) in [
        (s2, "a", col_p("a", 0), DataType::Int64, true),
        (Arc::clone(&s1), "inv", div, DataType::Int64, false),
        (s1, "r", rand, DataType::Float64, false),
    ] {
        let inner: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![ProjectionExpr::new(inner_expr, alias)],
            Arc::new(EmptyExec::new(schema)),
        )?);
        let x: Arc<dyn PhysicalExpr> =
            Arc::new(LambdaVariable::new(1, Arc::new(Field::new("x", ty, false))));
        let body = bin_p(Arc::clone(&x), Operator::Plus, col_p(alias, 0));
        let lam: Arc<dyn PhysicalExpr> =
            Arc::new(LambdaExpr::try_new(vec!["x".into()], body)?);
        for expr in std::iter::once(lam).chain(bare_var.then_some(x)) {
            let outer = ProjectionExec::try_new(
                vec![ProjectionExpr::new(expr, "out")],
                Arc::clone(&inner),
            )?;
            assert!(
                Arc::ptr_eq(flatten_projections(&outer).0, &inner),
                "{alias}"
            );
        }
    }
    Ok(())
}

#[test]
fn expression_rule_rejects_non_boolean_root_expressions() -> Result<()> {
    use crate::execution::classification::NavigationInput;
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::record_batch::RecordBatch;

    let schema = Schema::new(vec![
        Field::new("n", DataType::Null, true),
        Field::new("x", DataType::Int64, true),
        Field::new("same_x", DataType::Int64, false),
    ]);
    let shifts = ShiftMap::from([(2, (Column::new("x", 1), 0, None))]);
    for expr in [
        col_p("n", 0),
        col_p("x", 1),
        bin_p(
            col_p("x", 1),
            Operator::Plus,
            lit_p(ScalarValue::Int64(Some(1))),
        ),
    ] {
        let mut raw = Vec::new();
        assert!(
            expression_rule(&expr, &shifts, 2, &mut raw, &schema, false).is_none()
                && expression_rule(&expr, &shifts, 2, &mut raw, &schema, true).is_none()
                && bind_rule(&expr, &shifts, 2, &mut raw, &schema).is_none()
                && raw.is_empty()
        );
    }
    // Shift-0 leaf inherits source_field nullability (nullable `x`, not `same_x`).
    let pred: Arc<dyn PhysicalExpr> = Arc::new(NotExpr::new(bin_p(
        col_p("same_x", 2),
        Operator::Eq,
        lit_p(ScalarValue::Int64(Some(0))),
    )));
    let rule = expression_rule(&pred, &shifts, 2, &mut Vec::new(), &schema, false)
        .expect("Boolean shift-0 expression must bind");
    let cls = StaticClassification::for_predicates(vec![rule]).expect("valid rule");
    let batch = RecordBatch::try_from_iter([(
        "x",
        Arc::new(Int64Array::from(vec![Some(1), None, Some(0)])) as ArrayRef,
    )])?;
    let mem = new_unbounded_state_memory();
    let mut history = SharedHistoryBuffer::new(batch.schema(), mem.new_empty());
    history.append(batch.clone())?;
    let range = 0..3;
    let nav = NavigationInput {
        origin: 0,
        ranges: std::slice::from_ref(&range),
        first_start: 0,
        last_end: 3,
    };
    let mut masks = vec![0; 3];
    cls.navigation.as_ref().expect("nav").classify(
        &history,
        nav,
        (0, &batch),
        0,
        &mut masks,
        &mem,
    )?;
    assert_eq!(masks, [1, 0, 0]);
    Ok(())
}

#[test]
fn coalesce_literal_in_list_and_boolean_bind_exact_3vl() -> Result<()> {
    use crate::execution::classification::NavigationInput;
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;
    use datafusion::arrow::array::{
        Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, StringArray,
        StringViewArray,
    };
    use datafusion::arrow::record_batch::RecordBatch;

    let ctx = SessionContext::new();
    let mem = new_unbounded_state_memory();

    let bind_native_sql = |sqls: &[&str],
                           shifts: &ShiftMap,
                           width: usize,
                           schema: &Arc<Schema>|
     -> Result<Vec<StaticRule>> {
        let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
        let mut raw = Vec::new();
        let mut rules = Vec::new();
        for &sql in sqls {
            let logical = ctx.parse_sql_expr(sql, &df_schema)?;
            let physical = ctx.create_physical_expr(logical, &df_schema)?;
            let simplified = PhysicalExprSimplifier::new(schema).simplify(physical)?;
            let rule = bind_rule(&simplified, shifts, width, &mut raw, schema)
                .unwrap_or_else(|| {
                    panic!("expected native rule for {sql}: {simplified}")
                });
            assert!(
                !matches!(rule, StaticRule::Expr(_)),
                "expected native non-expression rule for {sql}, got {rule:?}"
            );
            rules.push(rule);
        }
        Ok(rules)
    };

    let classify = |rules: Vec<StaticRule>,
                    batch: &RecordBatch,
                    ranges: &[std::ops::Range<usize>]|
     -> Result<Vec<u64>> {
        let cls = StaticClassification::for_predicates(rules).expect("valid rules");
        let mut history = SharedHistoryBuffer::new(batch.schema(), mem.new_empty());
        history.append(batch.clone())?;
        let nav_input = NavigationInput {
            origin: 0,
            ranges,
            first_start: 0,
            last_end: batch.num_rows(),
        };
        let mut masks = Vec::new();
        cls.append(batch, 0..batch.num_rows(), &mut masks)?;
        cls.navigation.as_ref().expect("nav").classify(
            &history,
            nav_input,
            (0, batch),
            0,
            &mut masks,
            &mem,
        )?;
        Ok(masks)
    };

    // 1. Utf8 & Utf8View: COALESCE <op> lit, swapped, CASE/CoalesceFunc, IN / NOT IN,
    //    nested 3-arg defaults, unshifted shift==0, and Boolean COALESCE(cmp, true/false).
    for text_ty in [DataType::Utf8, DataType::Utf8View] {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", text_ty.clone(), true),
            Field::new("next_s", text_ty.clone(), true),
            Field::new("next_def_x", text_ty.clone(), true),
            Field::new("next_def_o", text_ty.clone(), true),
        ]));
        let lit_str = |v: &str| match text_ty {
            DataType::Utf8 => ScalarValue::Utf8(Some(v.into())),
            DataType::Utf8View => ScalarValue::Utf8View(Some(v.into())),
            _ => unreachable!(),
        };
        let shifts = ShiftMap::from([
            (1, (Column::new("s", 0), 1, None)),
            (2, (Column::new("s", 0), 1, Some(Arc::new(lit_str("X"))))),
            (3, (Column::new("s", 0), 1, Some(Arc::new(lit_str("O"))))),
        ]);
        let sql_cases = [
            "COALESCE(next_s, 'O') = 'O'",
            "COALESCE(next_s, 'NONE') <> 'RAIL'",
            "COALESCE(next_s, 'NONE') = 'O'",
            "'O' = COALESCE(next_s, 'O')",
            "'RAIL' <> COALESCE(next_s, 'NONE')",
            "CASE WHEN next_s IS NOT NULL THEN next_s ELSE 'O' END = 'O'",
            "CASE WHEN next_s IS NULL THEN 'O' ELSE next_s END = 'O'",
            "COALESCE(next_s, 'NONE') IN ('AIR', 'RAIL')",
            "COALESCE(next_s, 'NONE') IN ('AIR', 'NONE')",
            "COALESCE(next_s, 'NONE') IN ('AIR', NULL)",
            "COALESCE(next_s, 'NONE') IN ('NONE', NULL)",
            "COALESCE(next_s, 'NONE') NOT IN ('AIR', 'RAIL', 'SHIP', 'FOB')",
            "COALESCE(next_s, 'RAIL') NOT IN ('AIR', 'RAIL', 'SHIP', 'FOB')",
            "COALESCE(next_def_x, 'O') = 'O'",
            "COALESCE(next_def_o, 'X') = 'O'",
            "COALESCE(s, 'O') = 'O'",
            "COALESCE(s, 'NONE') = 'O'",
            "COALESCE(s, 'RAIL') NOT IN ('AIR', 'RAIL', 'SHIP', 'FOB')",
            "COALESCE(next_s = 'O', true)",
            "COALESCE(next_s = 'O', false)",
            "COALESCE(next_s = s, true)",
        ];
        let mut rules = bind_native_sql(&sql_cases, &shifts, 1, &schema)?;
        assert!(matches!(rules[2], StaticRule::NeighborLiteral(..)));
        assert!(matches!(rules[16], StaticRule::Literal(..)));
        assert!(matches!(rules[17], StaticRule::ColumnFormula(..)));
        // Unsimplified ScalarFunctionExpr(CoalesceFunc) directly.
        let raw_coalesce = bin_p(
            coalesce_p(col_p("next_s", 1), lit_str("O"), text_ty.clone()),
            Operator::Eq,
            lit_p(lit_str("O")),
        );
        let raw_rule = bind_rule(&raw_coalesce, &shifts, 1, &mut Vec::new(), &schema)
            .expect("unsimplified CoalesceFunc must bind natively");
        assert!(!matches!(raw_rule, StaticRule::Expr(_)));
        rules.push(raw_rule);

        // Mismatched Utf8 vs Utf8View physical COALESCE default must be rejected.
        let wrong_default = match text_ty {
            DataType::Utf8 => ScalarValue::Utf8View(Some("O".into())),
            DataType::Utf8View => ScalarValue::Utf8(Some("O".into())),
            _ => unreachable!(),
        };
        let bad_coalesce = bin_p(
            coalesce_p(col_p("next_s", 1), wrong_default, text_ty.clone()),
            Operator::Eq,
            lit_p(lit_str("O")),
        );
        assert!(
            bind_coalesce_comparison(&bad_coalesce, &shifts, 1, &mut Vec::new(), &schema)
                .is_none(),
            "mismatched physical string fallback type must be rejected"
        );

        let vals = [Some("O"), None, Some("RAIL"), Some("AIR"), Some("O")];
        let col_arr: ArrayRef = match text_ty {
            DataType::Utf8 => Arc::new(StringArray::from(vals.to_vec())),
            DataType::Utf8View => Arc::new(StringViewArray::from(vals.to_vec())),
            _ => unreachable!(),
        };
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("s", text_ty.clone(), true)])),
            vec![col_arr],
        )?;
        let ranges = [0..3, 3..5];
        let masks = classify(rules, &batch, &ranges)?;
        for (i, &s) in vals.iter().enumerate() {
            let p = &ranges[ranges.partition_point(|r| r.end <= i)];
            let next_s = if i + 1 < p.end { vals[i + 1] } else { None };
            let next_def_x = if i + 1 < p.end {
                vals[i + 1]
            } else {
                Some("X")
            };
            let next_def_o = if i + 1 < p.end {
                vals[i + 1]
            } else {
                Some("O")
            };
            let expected = [
                next_s.unwrap_or("O") == "O",
                next_s.unwrap_or("NONE") != "RAIL",
                next_s.unwrap_or("NONE") == "O",
                "O" == next_s.unwrap_or("O"),
                "RAIL" != next_s.unwrap_or("NONE"),
                next_s.unwrap_or("O") == "O",
                next_s.unwrap_or("O") == "O",
                matches!(next_s.unwrap_or("NONE"), "AIR" | "RAIL"),
                matches!(next_s.unwrap_or("NONE"), "AIR" | "NONE"),
                next_s.unwrap_or("NONE") == "AIR",
                next_s.unwrap_or("NONE") == "NONE",
                !matches!(next_s.unwrap_or("NONE"), "AIR" | "RAIL" | "SHIP" | "FOB"),
                !matches!(next_s.unwrap_or("RAIL"), "AIR" | "RAIL" | "SHIP" | "FOB"),
                next_def_x.unwrap_or("O") == "O",
                next_def_o.unwrap_or("X") == "O",
                s.unwrap_or("O") == "O",
                s.unwrap_or("NONE") == "O",
                !matches!(s.unwrap_or("RAIL"), "AIR" | "RAIL" | "SHIP" | "FOB"),
                next_s.is_none_or(|v| v == "O"),
                next_s == Some("O"),
                match (next_s, s) {
                    (Some(a), Some(b)) => a == b,
                    _ => true,
                },
                next_s.unwrap_or("O") == "O",
            ];
            for (bit, &want) in expected.iter().enumerate() {
                assert_eq!(
                    (masks[i] & (1u64 << bit)) != 0,
                    want,
                    "{text_ty:?} row {i} bit {bit}"
                );
            }
        }
    }

    // 2. Int64 swapped order, NULL defaults, current-COALESCE vs shifted, and rejections.
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new("prev_x", DataType::Int64, true),
        ]));
        let shifts = ShiftMap::from([(1, (Column::new("x", 0), -1, None))]);

        // NULL RHS must not bind via coalesce comparison (never collapsing to Constant);
        // all-NULL IN, NULL in NOT IN, and mismatched typed-NULL fallback must reject entirely.
        let prev_c5 = coalesce_p(
            col_p("prev_x", 1),
            ScalarValue::Int64(Some(5)),
            DataType::Int64,
        );
        let null_rhs = bin_p(
            Arc::clone(&prev_c5),
            Operator::Eq,
            lit_p(ScalarValue::Int64(None)),
        );
        assert!(
            bind_coalesce_comparison(&null_rhs, &shifts, 1, &mut Vec::new(), &schema)
                .is_none()
        );
        assert!(matches!(
            bind_rule(&null_rhs, &shifts, 1, &mut Vec::new(), &schema),
            None | Some(StaticRule::Expr(_))
        ));
        for rejected in [
            Arc::new(InListExpr::try_new(
                Arc::clone(&prev_c5),
                vec![lit_p(ScalarValue::Int64(None))],
                false,
                &schema,
            )?) as Arc<dyn PhysicalExpr>,
            Arc::new(InListExpr::try_new(
                prev_c5,
                vec![
                    lit_p(ScalarValue::Int64(Some(1))),
                    lit_p(ScalarValue::Int64(None)),
                ],
                true,
                &schema,
            )?) as Arc<dyn PhysicalExpr>,
            bin_p(
                coalesce_p(
                    col_p("prev_x", 1),
                    ScalarValue::Boolean(None),
                    DataType::Int64,
                ),
                Operator::Eq,
                lit_p(ScalarValue::Int64(Some(5))),
            ),
        ] {
            let mut raw = Vec::new();
            assert!(
                bind_coalesce_comparison(&rejected, &shifts, 1, &mut raw, &schema)
                    .is_none()
                    && bind_rule(&rejected, &shifts, 1, &mut raw, &schema).is_none(),
                "must reject {rejected}"
            );
        }

        let sql_cases = [
            "100 > COALESCE(prev_x, 0)",
            "100 > COALESCE(prev_x, 200)",
            "COALESCE(prev_x, CAST(NULL AS BIGINT)) < 10",
            "COALESCE(x, 0) < prev_x",
            "prev_x > COALESCE(x, 0)",
            "prev_x NOT IN (5, 10, 15, 20)",
        ];
        let rules = bind_native_sql(&sql_cases, &shifts, 1, &schema)?;
        let xs = [Some(5), None, Some(150), Some(-10), Some(50)];
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)])),
            vec![Arc::new(Int64Array::from(xs.to_vec())) as ArrayRef],
        )?;
        let masks = classify(rules, &batch, std::slice::from_ref(&(0..xs.len())))?;
        for (i, &x) in xs.iter().enumerate() {
            let prev = if i == 0 { None } else { xs[i - 1] };
            let expected = [
                100 > prev.unwrap_or(0),
                100 > prev.unwrap_or(200),
                prev.is_some_and(|p| p < 10),
                prev.is_some_and(|p| x.unwrap_or(0) < p),
                prev.is_some_and(|p| p > x.unwrap_or(0)),
                prev.is_some_and(|p| !matches!(p, 5 | 10 | 15 | 20)),
            ];
            for (bit, &want) in expected.iter().enumerate() {
                assert_eq!((masks[i] & (1u64 << bit)) != 0, want, "row {i} bit {bit}");
            }
        }
    }

    // 3. Bare Boolean COALESCE(next_b, true/false/NULL).
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Boolean, true),
            Field::new("next_b", DataType::Boolean, true),
        ]));
        let shifts = ShiftMap::from([(1, (Column::new("b", 0), 1, None))]);
        let exprs = [
            coalesce_p(
                col_p("next_b", 1),
                ScalarValue::Boolean(Some(true)),
                DataType::Boolean,
            ),
            coalesce_p(
                col_p("next_b", 1),
                ScalarValue::Boolean(Some(false)),
                DataType::Boolean,
            ),
            coalesce_p(
                col_p("next_b", 1),
                ScalarValue::Boolean(None),
                DataType::Boolean,
            ),
            Arc::new(CaseExpr::try_new(
                None,
                vec![(
                    Arc::new(IsNotNullExpr::new(col_p("next_b", 1))),
                    col_p("next_b", 1),
                )],
                Some(lit_p(ScalarValue::Boolean(Some(true)))),
            )?) as Arc<dyn PhysicalExpr>,
        ];
        let mut raw = Vec::new();
        let rules: Vec<_> = exprs
            .into_iter()
            .map(|e| {
                let r = bind_rule(&e, &shifts, 1, &mut raw, &schema)
                    .unwrap_or_else(|| panic!("expected native rule for {e}"));
                assert!(!matches!(r, StaticRule::Expr(_)));
                r
            })
            .collect();
        let bs = [Some(true), None, Some(false), Some(true)];
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("b", DataType::Boolean, true)])),
            vec![Arc::new(BooleanArray::from(bs.to_vec())) as ArrayRef],
        )?;
        let masks = classify(rules, &batch, std::slice::from_ref(&(0..bs.len())))?;
        for (i, &mask) in masks.iter().enumerate() {
            let next_b = if i + 1 < bs.len() { bs[i + 1] } else { None };
            let expected = [
                next_b.unwrap_or(true),
                next_b.unwrap_or(false),
                next_b == Some(true),
                next_b.unwrap_or(true),
            ];
            for (bit, &want) in expected.iter().enumerate() {
                assert_eq!((mask & (1u64 << bit)) != 0, want, "bool row {i} bit {bit}");
            }
        }
    }

    // 4. Float64 NaN / -NaN / -0.0 / +0.0 / Inf parity against DataFusion PhysicalExpr::evaluate.
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("f", DataType::Float64, true),
            Field::new("next_f", DataType::Float64, true),
        ]));
        let shifts = ShiftMap::from([(1, (Column::new("f", 0), 1, None))]);
        let fs = vec![
            Some(-0.0),
            Some(0.0),
            None,
            Some(f64::INFINITY),
            Some(f64::NAN),
            Some(-f64::NAN),
            Some(f64::NEG_INFINITY),
            Some(1.0),
        ];
        let next_fs: Vec<_> = (0..fs.len())
            .map(|i| if i + 1 < fs.len() { fs[i + 1] } else { None })
            .collect();
        let eval_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(fs.clone())) as ArrayRef,
                Arc::new(Float64Array::from(next_fs)) as ArrayRef,
            ],
        )?;
        let base_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, true)])),
            vec![Arc::new(Float64Array::from(fs.clone())) as ArrayRef],
        )?;
        let ops = [
            Operator::Eq,
            Operator::NotEq,
            Operator::Lt,
            Operator::LtEq,
            Operator::Gt,
            Operator::GtEq,
        ];
        let specials = [f64::NAN, -f64::NAN, f64::INFINITY, -0.0, 0.0];
        for &default_val in &specials {
            for &rhs_val in &specials {
                for op in ops {
                    let expr = bin_p(
                        coalesce_p(
                            col_p("next_f", 1),
                            ScalarValue::Float64(Some(default_val)),
                            DataType::Float64,
                        ),
                        op,
                        lit_p(ScalarValue::Float64(Some(rhs_val))),
                    );
                    let rule = bind_rule(&expr, &shifts, 1, &mut Vec::new(), &schema)
                        .expect("float coalesce must bind");
                    assert!(!matches!(rule, StaticRule::Expr(_)));
                    let masks = classify(
                        vec![rule],
                        &base_batch,
                        std::slice::from_ref(&(0..fs.len())),
                    )?;
                    let expected_arr =
                        expr.evaluate(&eval_batch)?.into_array(fs.len())?;
                    let expected_bools = expected_arr.as_boolean();
                    for (i, &mask) in masks.iter().enumerate() {
                        let got = (mask & 1) != 0;
                        let want = expected_bools.is_valid(i) && expected_bools.value(i);
                        assert_eq!(
                            got, want,
                            "float mismatch row {i} default={default_val:?} op={op} rhs={rhs_val:?}"
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

#[test]
fn expression_rule_handles_primitive_case_and_coalesce_safely() -> Result<()> {
    let ctx = SessionContext::new();
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Float64, true),
        Field::new("x", DataType::Int64, true),
        Field::new("s", DataType::Utf8View, true),
        Field::new("prev_x", DataType::Int64, true),
        Field::new("next_x", DataType::Int64, true),
        Field::new("next_p", DataType::Float64, true),
        Field::new("next_s", DataType::Utf8View, true),
    ]));
    let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
    let shifts = ShiftMap::from([
        (3, (Column::new("x", 1), -1, None)),
        (4, (Column::new("x", 1), 1, None)),
        (5, (Column::new("p", 0), 1, None)),
        (6, (Column::new("s", 2), 1, None)),
    ]);

    // Infallible primitive CASE / COALESCE compound expressions bind via expression_rule.
    for sql in [
        "COALESCE(next_p, 0.0) * 2.0 > p",
        "COALESCE(prev_x, 0) < COALESCE(next_x, 100)",
        "CASE WHEN prev_x > 0 THEN prev_x ELSE 1 END < x",
    ] {
        let logical = ctx.parse_sql_expr(sql, &df_schema)?;
        let physical = ctx.create_physical_expr(logical, &df_schema)?;
        let simplified = PhysicalExprSimplifier::new(&schema).simplify(physical)?;
        let mut raw = Vec::new();
        let rule =
            bind_rule(&simplified, &shifts, 3, &mut raw, &schema).unwrap_or_else(|| {
                panic!("expected expression_rule for {sql}: {simplified}")
            });
        assert!(matches!(rule, StaticRule::Expr(_)), "{sql}: {rule:?}");
    }

    // Fallible CASE branch must NOT reorder when allow_fallible is false.
    let fallible = ctx.create_physical_expr(
        ctx.parse_sql_expr("CASE WHEN x > 0 THEN 10 / x ELSE 0 END > 1", &df_schema)?,
        &df_schema,
    )?;
    assert!(
        expression_rule(&fallible, &shifts, 3, &mut Vec::new(), &schema, false).is_none()
    );
    assert!(
        expression_rule(&fallible, &shifts, 3, &mut Vec::new(), &schema, true).is_some()
    );

    // Text intermediate CASE / COALESCE stays out of OffsetExpression (bounded scratch).
    let text_case = bin_p(
        coalesce_p(
            col_p("next_s", 6),
            ScalarValue::Utf8View(Some("O".into())),
            DataType::Utf8View,
        ),
        Operator::Eq,
        lit_p(ScalarValue::Utf8View(Some("O".into()))),
    );
    assert!(
        expression_rule(&text_case, &shifts, 3, &mut Vec::new(), &schema, false)
            .is_none()
    );

    // Programmatic uncoerced physical CASE, COALESCE, and binary trees must be rejected.
    let bad_case: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(CaseExpr::try_new(
            None,
            vec![(
                bin_p(
                    col_p("x", 1),
                    Operator::Gt,
                    lit_p(ScalarValue::Int64(Some(0))),
                ),
                col_p("x", 1),
            )],
            Some(lit_p(ScalarValue::Int32(Some(1)))),
        )?),
        Operator::Gt,
        lit_p(ScalarValue::Int64(Some(0))),
    ));
    let bad_coalesce = bin_p(
        coalesce_p(col_p("x", 1), ScalarValue::Int32(Some(1)), DataType::Int64),
        Operator::Gt,
        lit_p(ScalarValue::Int64(Some(0))),
    );
    let i32_1 = || lit_p(ScalarValue::Int32(Some(1)));
    let i64_0 = || lit_p(ScalarValue::Int64(Some(0)));
    let null = || lit_p(ScalarValue::Null);
    let bad_binaries = [
        bin_p(i32_1(), Operator::Eq, col_p("x", 1)),
        bin_p(
            bin_p(i32_1(), Operator::Plus, col_p("x", 1)),
            Operator::Gt,
            i64_0(),
        ),
        bin_p(col_p("x", 1), Operator::Eq, null()),
        bin_p(
            bin_p(col_p("x", 1), Operator::Gt, i64_0()),
            Operator::And,
            null(),
        ),
        bin_p(
            bin_p(
                lit_p(ScalarValue::Decimal128(Some(100), 10, 2)),
                Operator::Plus,
                col_p("x", 1),
            ),
            Operator::Gt,
            lit_p(ScalarValue::Decimal128(Some(0), 23, 2)),
        ),
    ];
    for expr in [bad_case, bad_coalesce].into_iter().chain(bad_binaries) {
        for allow_fallible in [false, true] {
            let mut raw = Vec::new();
            assert!(
                expression_rule(&expr, &shifts, 3, &mut raw, &schema, allow_fallible)
                    .is_none(),
                "uncoerced expr must be rejected (allow_fallible={allow_fallible}): {expr}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn coalesce_navigation_absorbs_windows_and_preserves_and_guard_3vl() -> Result<()> {
    use datafusion::arrow::array::{ArrayRef, Float64Array, Int64Array, StringViewArray};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::displayable;

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("status", DataType::Utf8View, true),
            Field::new("p", DataType::Float64, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 1, 1, 2, 2, 2, 3, 3, 3])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 1, 2, 3, 1, 2, 3])) as ArrayRef,
            Arc::new(StringViewArray::from(vec![
                Some("F"),
                Some("O"),
                None,
                Some("O"),
                Some("F"),
                Some("O"),
                Some("F"),
                Some("O"),
                Some("O"),
                Some("O"),
            ])) as ArrayRef,
            Arc::new(Float64Array::from(vec![
                Some(10.0),
                Some(25.0),
                Some(30.0),
                Some(60.0),
                Some(10.0),
                Some(25.0),
                Some(5.0),
                None,
                Some(10.0),
                Some(25.0),
            ])) as ArrayRef,
        ],
    )?;
    ctx.register_batch("events", batch)?;

    // 1. Portable COALESCE(NEXT(...), 'O') = 'O', Boolean COALESCE(NEXT(...) = 'O', true),
    //    and 4-item COALESCE(...) NOT IN (...) all absorb ALL windows into PackedNavigation.
    let base_sql = "
        SELECT k, ts, status
        FROM events
        MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts
            MEASURES FIRST(OUTAGE.ts) AS ts, LAST(OUTAGE.status) AS status
            ONE ROW PER MATCH
            PATTERN (SPIKE OUTAGE)
            DEFINE
                SPIKE AS p >= 2.0 * PREV(p),
                OUTAGE AS status = 'O' AND {PRED}
        )
        ORDER BY k, ts";
    for (pred, rewrite) in [
        (
            "COALESCE(NEXT(status, 1), 'O') = 'O'",
            "(NEXT(status, 1) IS NULL OR NEXT(status, 1) = 'O')",
        ),
        (
            "COALESCE(NEXT(status, 1) = 'O', true)",
            "(NEXT(status, 1) IS NULL OR NEXT(status, 1) = 'O')",
        ),
        (
            "COALESCE(NEXT(status, 1), 'NONE') NOT IN ('F', 'X', 'Y', 'Z')",
            "(NEXT(status, 1) IS NULL OR NEXT(status, 1) NOT IN ('F', 'X', 'Y', 'Z'))",
        ),
        (
            "COALESCE(NEXT(status, 1), 'NONE') NOT IN ('F', 'X01', 'X02', 'X03', 'X04', 'X05', 'X06', 'X07', 'X08', 'X09', 'X10', 'X11', 'X12', 'X13', 'X14', 'X15', 'X16', 'X17', 'X18', 'X19')",
            "(NEXT(status, 1) IS NULL OR NEXT(status, 1) NOT IN ('F', 'X01', 'X02', 'X03', 'X04', 'X05', 'X06', 'X07', 'X08', 'X09', 'X10', 'X11', 'X12', 'X13', 'X14', 'X15', 'X16', 'X17', 'X18', 'X19'))",
        ),
    ] {
        let sql = base_sql.replace("{PRED}", pred);
        let rewrite_sql = base_sql.replace("{PRED}", rewrite);
        let df = ctx.sql(&sql).await?;
        let plan = df.clone().create_physical_plan().await?;
        let rendered = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            rendered.contains("static_input=PackedNavigation")
                && !rendered.contains("WindowAggExec"),
            "{pred} must absorb windows into PackedNavigation:\n{rendered}"
        );
        let got = df.collect().await?;
        let want = ctx.sql(&rewrite_sql).await?.collect().await?;
        assert_eq!(got, want, "result mismatch for {pred}");
    }

    // 1b. Multi-symbol COALESCE over the same shifted column triggers DataFusion CSE
    //     hoisting `next IS NOT NULL`, widening `__mr_symbol_*` schema nullability.
    let multi_cse_sql = "
        SELECT k, ts
        FROM events
        MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts
            MEASURES FIRST(A.ts) AS ts
            ONE ROW PER MATCH
            PATTERN (A B)
            DEFINE
                A AS COALESCE(NEXT(status, 1), 'O') = 'O',
                B AS COALESCE(NEXT(status, 1), 'F') = 'F'
        )
        ORDER BY k, ts";
    let multi_cse_rewrite = "
        SELECT k, ts
        FROM events
        MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts
            MEASURES FIRST(A.ts) AS ts
            ONE ROW PER MATCH
            PATTERN (A B)
            DEFINE
                A AS NEXT(status, 1) IS NULL OR NEXT(status, 1) = 'O',
                B AS NEXT(status, 1) IS NULL OR NEXT(status, 1) = 'F'
        )
        ORDER BY k, ts";
    let df_cse = ctx.sql(multi_cse_sql).await?;
    let cse_plan = df_cse.clone().create_physical_plan().await?;
    let cse_rendered = displayable(cse_plan.as_ref()).indent(true).to_string();
    assert!(
        cse_rendered.contains("static_input=PackedNavigation")
            && !cse_rendered.contains("WindowAggExec"),
        "multi-symbol CSE COALESCE must absorb windows:\n{cse_rendered}"
    );
    assert_eq!(
        df_cse.collect().await?,
        ctx.sql(multi_cse_rewrite).await?.collect().await?,
        "multi-symbol CSE COALESCE result mismatch"
    );

    // 2. Unshifted COALESCE in a nullable AND guard preserves exact 3VL (FALSE vs UNKNOWN)
    //    short-circuiting: FALSE must short-circuit `1 / z > 0`, whereas UNKNOWN must not.
    let guard_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("y", DataType::Int64, true),
            Field::new("z", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
            Arc::new(Int64Array::from(vec![None])) as ArrayRef,
            Arc::new(Int64Array::from(vec![0])) as ArrayRef,
        ],
    )?;
    ctx.register_batch("guard_events", guard_batch)?;

    // `COALESCE(y, 0) = 10` on `y = NULL` is FALSE (not UNKNOWN), so `AND` short-circuits
    // before evaluating `1 / z > 0`.
    let non_null_guard_sql = "
        SELECT seq
        FROM guard_events
        MATCH_RECOGNIZE (
            ORDER BY seq
            MEASURES FIRST(A.seq) AS seq
            ONE ROW PER MATCH
            PATTERN (A)
            DEFINE
                A AS COALESCE(y, 0) = 10 AND (1 / z > 0 OR COUNT(A.y) > 0)
        )";
    let non_null_guard_rows: usize = ctx
        .sql(non_null_guard_sql)
        .await?
        .collect()
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(non_null_guard_rows, 0);

    // `COALESCE(y, CAST(NULL AS BIGINT)) = 10` on `y = NULL` is UNKNOWN, so `AND` must
    // still evaluate the RHS and raise divide-by-zero.
    let null_guard_sql = "
        SELECT seq
        FROM guard_events
        MATCH_RECOGNIZE (
            ORDER BY seq
            MEASURES FIRST(A.seq) AS seq
            ONE ROW PER MATCH
            PATTERN (A)
            DEFINE
                A AS COALESCE(y, CAST(NULL AS BIGINT)) = 10 AND (1 / z > 0 OR COUNT(A.y) > 0)
        )";
    let err = ctx
        .sql(null_guard_sql)
        .await?
        .collect()
        .await
        .expect_err("UNKNOWN COALESCE guard must not short-circuit fallible RHS");
    assert!(
        err.to_string().to_lowercase().contains("divide by zero"),
        "unexpected error: {err}"
    );

    // 3. Primitive COALESCE in arithmetic expression absorbs via expression_rule.
    let expr_sql = "
        SELECT k, ts
        FROM events
        MATCH_RECOGNIZE (
            PARTITION BY k ORDER BY ts
            MEASURES FIRST(A.ts) AS ts
            ONE ROW PER MATCH
            PATTERN (A)
            DEFINE
                A AS COALESCE(NEXT(p, 1), 0.0) * 2.0 > p
        )
        ORDER BY k, ts";
    let df_expr = ctx.sql(expr_sql).await?;
    let expr_plan = df_expr.clone().create_physical_plan().await?;
    let expr_rendered = displayable(expr_plan.as_ref()).indent(true).to_string();
    assert!(
        expr_rendered.contains("static_input=PackedNavigation")
            && !expr_rendered.contains("WindowAggExec"),
        "primitive COALESCE arithmetic must absorb windows:\n{expr_rendered}"
    );
    let rows: usize = df_expr
        .collect()
        .await?
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert!(rows > 0);
    Ok(())
}

#[tokio::test]
async fn strict_comparison_null_test_validates_arrow_leaf_types() -> Result<()> {
    use super::binding::bind_strict_comparison_null_test;
    use DataType::*;

    let d = |v| Dictionary(Box::new(Int8), Box::new(v));
    let r = |v| {
        let ends = Arc::new(Field::new("run_ends", Int32, false));
        RunEndEncoded(ends, Arc::new(Field::new("values", v, true)))
    };
    let (sh, ex) = (ShiftMap::new(), HashSet::new());
    for (lt, rt, ok) in [
        (d(d(Utf8)), d(d(Utf8)), false),
        (r(r(Int64)), r(r(Int64)), false),
        (d(r(Int64)), d(r(Int64)), false),
        (Int32, Int64, false),
        (Utf8, Utf8View, false),
        (Decimal128(10, 2), Decimal128(10, 3), false),
        (Decimal128(0, 0), Decimal128(0, 0), false),
        (d(Utf8), Utf8, true),
    ] {
        let s = Schema::new(vec![Field::new("a", lt, true), Field::new("b", rt, true)]);
        let cmp = bin_p(col_p("a", 0), Operator::Eq, col_p("b", 1));
        for null in [true, false] {
            let mut raw = Vec::new();
            let got =
                bind_strict_comparison_null_test(&cmp, null, &sh, 2, &mut raw, &s, &ex);
            assert_eq!(got.is_some(), ok, "{s} (null={null})");
            assert!(ok || raw.is_empty(), "{s}");
        }
        if ok {
            let is_null: Arc<dyn PhysicalExpr> = Arc::new(IsNullExpr::new(cmp));
            let rule = bind_rule(&is_null, &sh, 2, &mut Vec::new(), &s);
            assert!(
                matches!(rule, Some(StaticRule::Formula(_))),
                "{s}: {rule:?}"
            );
        }
    }

    let bad_s = Schema::new(vec![
        Field::new("x", Int64, true),
        Field::new("p", Int32, true),
    ]);
    let bad_sh = ShiftMap::from([(1, (Column::new("x", 0), -1, None))]);
    for e in [
        Arc::new(IsNullExpr::new(col_p("p", 1))) as Arc<dyn PhysicalExpr>,
        bin_p(col_p("x", 0), Operator::Eq, col_p("p", 1)),
    ] {
        assert!(bind_atom(&e, &bad_sh, 1, &mut Vec::new(), &bad_s, &ex).is_none());
    }

    #[cfg(feature = "sql")]
    {
        use datafusion::arrow::array::{
            ArrayRef, DictionaryArray, Int8Array, Int32Array, Int64Array, RunArray,
            StringArray,
        };
        use datafusion::arrow::datatypes::{Int8Type, Int32Type};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::execution::SessionStateBuilder;

        let inner_d = DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![Some(0)]),
            Arc::new(StringArray::from(vec!["a"])),
        )?;
        let dict_a: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![Some(0), None]),
            Arc::new(inner_d),
        )?);
        let ends = Int32Array::from(vec![1, 2]);
        let inner_r = RunArray::<Int32Type>::try_new(
            &ends,
            &Int64Array::from(vec![Some(10), None]),
        )?;
        let ree_a: ArrayRef = Arc::new(RunArray::<Int32Type>::try_new(&ends, &inner_r)?);
        let seq: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        let batch = RecordBatch::try_from_iter_with_nullable([
            ("seq", seq, false),
            ("dict_a", Arc::clone(&dict_a), true),
            ("dict_b", dict_a, true),
            ("ree_a", Arc::clone(&ree_a), true),
            ("ree_b", ree_a, true),
        ])?;
        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        ctx.register_batch("t", batch)?;
        for pred in [
            "(dict_a = dict_b) IS NULL",
            "(dict_a = dict_b) IS NOT NULL",
            "(ree_a = ree_b) IS NULL",
            "(ree_a = ree_b) IS NOT NULL",
        ] {
            let sql = format!(
                "WITH s AS (SELECT seq, {pred} AS f FROM t) SELECT seq FROM s \
                 MATCH_RECOGNIZE (ORDER BY seq MEASURES FIRST(A.seq) AS seq \
                 ONE ROW PER MATCH PATTERN (A) DEFINE A AS f)"
            );
            let err = ctx.sql(&sql).await?.collect().await.expect_err(pred);
            assert!(
                err.to_string().contains("Invalid comparison operation"),
                "{err}"
            );
        }
    }
    Ok(())
}
