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
use crate::compat::{Metadata, MetadataExt};
use crate::core::MatchSummaryField;
use crate::core::{MatchRecognizeOutputSpec, classifier_bits_col_name};
use crate::planning::logical::{
    LogicalSelectedMatchSummary, selected_row_filter_expr, sequence_sort_expr,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::DFSchema;
use datafusion::common::DFSchemaRef;
use datafusion::functions_aggregate::{
    array_agg::array_agg,
    count::count,
    covariance::covar_pop,
    first_last::{first_value_udaf, last_value_udaf},
    nth_value::nth_value,
    sum::sum,
};
use datafusion::logical_expr::expr::{AggregateFunction, NullTreatment};
use datafusion::logical_expr::utils::find_aggregate_exprs;
use datafusion::logical_expr::{AggregateUDF, ExprFunctionExt, col, lit};
use std::sync::Arc;

use crate::planning::expressions::test_support::SameNameCustomAggregate;
fn stored_input(schema: &DFSchema) -> Result<LogicalPlan> {
    datafusion::logical_expr::logical_plan::builder::table_scan(
        Some("t"),
        schema.as_arrow(),
        None,
    )?
    .build()
}

fn is_direct_aggregate(aggregate: &AggregateFunction) -> bool {
    let expr = Expr::AggregateFunction(aggregate.clone());
    let field = expr.to_field(summary_input_schema().as_ref()).unwrap().1;
    LogicalSelectedMatchSummary::new(MatchSummaryField::new(0, field), aggregate.clone())
        .selected_path_summary()
        .is_some()
}

fn canonical_count(filter: Expr) -> Expr {
    let Expr::AggregateFunction(mut aggregate) = count(lit(1_i64)) else {
        panic!("expected count aggregate")
    };
    aggregate.params.filter = Some(Box::new(filter));
    Expr::AggregateFunction(aggregate)
}

fn scalar_last_value(expr: Expr) -> Expr {
    Expr::AggregateFunction(AggregateFunction::new_udf(
        last_value_udaf(),
        vec![expr],
        false,
        Some(Box::new(
            col(MatchMetadataColumn::Classifier.as_ref()).is_not_null(),
        )),
        vec![sequence_sort_expr()],
        None,
    ))
}

fn matcher_edge_summary(func: Arc<AggregateUDF>) -> AggregateFunction {
    AggregateFunction::new_udf(
        func,
        vec![col("value")],
        false,
        Some(Box::new(selected_row_filter_expr())),
        vec![sequence_sort_expr()],
        None,
    )
}

#[test]
fn partition_key_measures_share_counts_and_preserve_key_fields() -> Result<()> {
    let metadata = Metadata::new().with("unit", "key");
    let input = Arc::new(DFSchema::try_from_qualified_schema(
        "t",
        &Schema::new(vec![
            Field::new("value", DataType::Int64, false).with_metadata(metadata.clone()),
            Field::new("nullable", DataType::Int64, true),
        ]),
    )?);
    let symbols = vec!["A".to_string()];
    let schema =
        MatchRecognizeOutputSpec::full_from(&input, &symbols).build_df_schema(&input)?;
    let named = |name: &str, expr| NamedExpr {
        name: name.to_string(),
        expr,
    };
    let mut nullable_first = matcher_edge_summary(first_value_udaf());
    nullable_first.params.args = vec![col("nullable")];
    let mut key_count = match count(col("value")) {
        Expr::AggregateFunction(aggregate) => aggregate,
        _ => unreachable!(),
    };
    key_count.params.filter = Some(Box::new(col(classifier_bits_col_name("A"))));
    let mut nullable_count = key_count.clone();
    nullable_count.params.args = vec![col("nullable")];
    let mut measures = vec![
        named(
            "first_key",
            Expr::AggregateFunction(matcher_edge_summary(first_value_udaf())),
        ),
        named("last_key", scalar_last_value(col("value"))),
        named("nullable_first", Expr::AggregateFunction(nullable_first)),
        named("count_key", Expr::AggregateFunction(key_count)),
        named("count_nullable", Expr::AggregateFunction(nullable_count)),
    ];
    assert!(measures[0].expr.nullable(schema.as_ref())?);
    simplify_one_row_measures(
        &mut measures,
        &[col("t.value"), col("t.nullable")],
        &[],
        &stored_input(input.as_ref())?,
        schema.as_ref(),
        true,
    )?;
    assert_eq!(measures[0].expr, col("t.value"));
    assert_eq!(measures[1].expr, col("t.value"));
    let field = measures[0].expr.to_field(schema.as_ref())?.1;
    // Row-stream passthrough fields remain conservatively nullable even
    // when the original input field is required.
    assert!(field.is_nullable());
    assert_eq!(field.metadata(), &metadata);
    assert!(measures[2].expr.nullable(schema.as_ref())?);
    assert!(!measures[3].expr.nullable(schema.as_ref())?);
    assert!(!measures[4].expr.nullable(schema.as_ref())?);
    assert!(matches!(measures[3].expr, Expr::AggregateFunction(_)));
    assert!(matches!(measures[4].expr, Expr::Case(_)));
    let plan = plan_selected_match_summaries(
        &measures,
        schema.as_ref(),
        &[col("t.value"), col("t.nullable")],
        true,
    )
    .expect("partition edges no longer require unbounded navigation state");
    assert_eq!(plan.summaries.len(), 1, "both counts share their row count");
    assert_eq!(plan.summaries[0].aggregate().params.args, [lit(1_i64)]);
    Ok(())
}

#[test]
fn filtered_aggregate_constants_remain_foldable() -> Result<()> {
    use datafusion::functions_aggregate::{
        approx_percentile_cont::approx_percentile_cont_udaf, nth_value::nth_value_udaf,
        string_agg::string_agg_udaf, sum::sum_udaf,
    };
    use datafusion::logical_expr::{Operator, binary_expr};

    let input = stored_input(&summary_input_schema())?;
    let index = lit(1_i64) + lit(1_i64);
    let delimiter = binary_expr(lit(","), Operator::StringConcat, lit(" "));
    let percentile = vec![col("value"), lit(0.5_f64), lit(50_i64) + lit(50_i64)];
    for (function, args, guarded) in [
        (nth_value_udaf(), vec![col("value"), index], false),
        (string_agg_udaf(), vec![lit("x"), delimiter], false),
        (approx_percentile_cont_udaf(), percentile, false),
        (sum_udaf(), vec![lit(1_i64) / lit(0_i64)], true),
    ] {
        let Expr::AggregateFunction(mut aggregate) = function.call(args.clone()) else {
            unreachable!();
        };
        aggregate.params.filter = Some(Box::new(col("flag")));
        let params = &mut aggregate.params;
        let plan = prepare_filtered_inputs(
            input.clone(),
            [(&mut params.filter, &mut params.args, &mut params.order_by)],
            &[],
        )?;
        if guarded {
            assert!(matches!(&params.args[0], Expr::Column(_)));
            let LogicalPlan::Projection(projection) = plan else {
                panic!("fallible constant must retain its CASE guard");
            };
            assert!(projection.expr.iter().any(|expr| {
                expr.exists(|node| Ok(matches!(node, Expr::Case(_))))
                    .unwrap()
            }));
        } else {
            assert_eq!(params.args, args);
            assert_eq!(plan, input);
        }
    }
    Ok(())
}

#[test]
fn selected_aggregate_guards_share_filters_and_preserve_output_fields() -> Result<()> {
    use datafusion::functions_aggregate::{
        array_agg::array_agg_udaf, count::count_udaf, sum::sum_udaf,
    };
    use datafusion::logical_expr::expr::Cast;
    let schema = DFSchema::try_from(Schema::new(vec![
        Field::new("denom", DataType::Int64, false),
        Field::new("selected", DataType::Boolean, false),
    ]))?;
    let input = stored_input(&schema)?;
    let metadata = Metadata::new().with("unit", "widgets");
    let value = Expr::Cast(Cast::new_from_field(
        Box::new(lit(1_i64) / col("denom")),
        Arc::new(Field::new("value", DataType::Int64, true).with_metadata(metadata)),
    ));
    for function in [
        sum_udaf(),
        count_udaf(),
        first_value_udaf(),
        last_value_udaf(),
        array_agg_udaf(),
    ] {
        let original = Expr::AggregateFunction(AggregateFunction::new_udf(
            function,
            vec![value.clone()],
            false,
            Some(Box::new(
                datafusion::functions::math::random()
                    .call(vec![])
                    .gt(lit(0.5_f64)),
            )),
            vec![],
            None,
        ))
        .alias("m");
        let expected = original.to_field(input.schema().as_ref())?.1;
        let plan = aggregate_selected_rows(input.clone(), vec![], vec![original])?;
        let actual = plan.schema().field(0);
        assert_eq!(actual.data_type(), expected.data_type());
        assert_eq!(actual.is_nullable(), expected.is_nullable());
        assert_eq!(actual.metadata(), expected.metadata());
        let LogicalPlan::Aggregate(aggregate) = &plan else {
            panic!("aggregate")
        };
        let Expr::Alias(alias) = &aggregate.aggr_expr[0] else {
            panic!("alias")
        };
        let Expr::AggregateFunction(function) = alias.expr.as_ref() else {
            panic!("aggregate expression")
        };
        let Some(filter) = function.params.filter.as_deref() else {
            panic!("FILTER must remain")
        };
        assert!(matches!(filter, Expr::Column(_)));
        assert!(matches!(&function.params.args[0], Expr::Column(_)));
        let LogicalPlan::Projection(values) = aggregate.input.as_ref() else {
            panic!("guarded values")
        };
        assert!(values.expr.iter().any(|expr| expr.exists(|node| {
            Ok(matches!(node, Expr::Case(case) if case.when_then_expr[0].0.as_ref() == filter))
        }).unwrap()));
        let LogicalPlan::Projection(filters) = values.input.as_ref() else {
            panic!("shared filters")
        };
        assert_eq!(
            filters
                .expr
                .iter()
                .filter(|expr| expr.is_volatile())
                .count(),
            1
        );
        assert!(values.expr.iter().all(|expr| !expr.is_volatile()));
    }
    let safe = sum(col("denom"))
        .filter(col("selected"))
        .build()?
        .alias("m");
    let expected = LogicalPlanBuilder::from(input.clone())
        .aggregate(Vec::<Expr>::new(), vec![safe.clone()])?
        .build()?;
    assert_eq!(
        aggregate_selected_rows(input, vec![], vec![safe])?,
        expected
    );
    Ok(())
}

#[test]
fn partition_reductions_preserve_coercion_and_unsupported_type_errors() -> Result<()> {
    use datafusion::functions_aggregate::{
        bit_and_or_xor::{bit_and_udaf, bit_or_udaf},
        min_max::{max_udaf, min_udaf},
    };
    let item = Arc::new(Field::new("item", DataType::Int64, true));
    let map = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Int64, false),
                    Field::new("value", DataType::Int64, true),
                ]
                .into(),
            ),
            false,
        )),
        false,
    );
    let flat_list = DataType::List(Arc::clone(&item));
    let flat_struct =
        DataType::Struct(vec![Field::new("a", DataType::Int64, true)].into());
    let nested_struct =
        DataType::Struct(vec![Field::new("a", flat_struct.clone(), true)].into());
    let unsupported = [
        DataType::List(Arc::new(Field::new("item", flat_list.clone(), true))),
        DataType::List(Arc::new(Field::new("item", flat_struct.clone(), true))),
        DataType::LargeList(Arc::new(Field::new("item", flat_list.clone(), true))),
        DataType::FixedSizeList(Arc::new(Field::new("item", flat_struct, true)), 1),
        DataType::Struct(vec![Field::new("a", flat_list.clone(), true)].into()),
        map,
        DataType::ListView(Arc::clone(&item)),
        DataType::LargeListView(Arc::clone(&item)),
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Int64)),
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            item,
        ),
        DataType::Union(
            datafusion::arrow::datatypes::UnionFields::empty(),
            datafusion::arrow::datatypes::UnionMode::Sparse,
        ),
    ];
    let cases = unsupported
        .iter()
        .flat_map(|data_type| {
            [
                data_type.clone(),
                DataType::List(Arc::new(Field::new("item", data_type.clone(), true))),
                DataType::Struct(
                    vec![Field::new("nested", data_type.clone(), true)].into(),
                ),
            ]
        })
        .chain([
            flat_list.clone(),
            nested_struct.clone(),
            DataType::Boolean,
            DataType::Utf8,
            DataType::Float64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
        ]);
    for data_type in cases {
        let input = Arc::new(DFSchema::try_from(Schema::new(vec![Field::new(
            "p",
            data_type.clone(),
            true,
        )]))?);
        let schema = MatchRecognizeOutputSpec::full_from(&input, &["A".into()])
            .build_df_schema(&input)?;
        for function in [min_udaf(), max_udaf(), bit_and_udaf(), bit_or_udaf()] {
            // Raw integers fold for all four reductions; Boolean, string,
            // flat lists and recursively flat structs also support extrema.
            let folds = data_type.is_integer()
                || ((matches!(data_type, DataType::Boolean | DataType::Utf8)
                    || data_type == flat_list
                    || data_type == nested_struct)
                    && matches!(function.name(), "min" | "max"));
            let original = Expr::AggregateFunction(AggregateFunction::new_udf(
                function,
                vec![col("p")],
                false,
                Some(Box::new(is_matched_expr())),
                vec![],
                None,
            ));
            let mut measures = [NamedExpr {
                name: "m".into(),
                expr: original.clone(),
            }];
            simplify_one_row_measures(
                &mut measures,
                &[col("p")],
                &[],
                &stored_input(&input)?,
                &schema,
                true,
            )?;
            assert_eq!(
                measures[0].expr,
                if folds { col("p") } else { original },
                "{data_type:?}"
            );
        }
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 TypeCoercion does not apply session time_zone when coercing aware vs naive timestamps (fixed in DataFusion 56).
/*
#[test]
fn direct_summary_outer_timestamps_keep_session_coercion() -> Result<()> {
    use datafusion::arrow::datatypes::TimeUnit;
    use datafusion::common::config::ConfigOptions;
    use datafusion::logical_expr::{Operator, expr::BinaryExpr};
    use datafusion::optimizer::analyzer::{AnalyzerRule, type_coercion::TypeCoercion};

    let input = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new(
            "aware",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            true,
        ),
        Field::new(
            "naive",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
    ]))?);
    let schema = MatchRecognizeOutputSpec::full_from(&input, &["A".into()])
        .build_df_schema(&input)?;
    for op in [Operator::Eq, Operator::Minus] {
        let expr = Expr::BinaryExpr(BinaryExpr::new(
            Box::new(scalar_last_value(col("aware"))),
            op,
            Box::new(scalar_last_value(col("naive"))),
        ));
        let plan = one_row_summaries(
            &[NamedExpr {
                name: "m".into(),
                expr,
            }],
            &schema,
            true,
        )
        .expect("direct timestamp edge summaries");
        assert_eq!(plan.summaries.len(), 2);
        let left = col(plan.summaries[0].field().column_name());
        let right = col(plan.summaries[1].field().column_name());
        assert_eq!(
            plan.measures_exprs[0].expr,
            Expr::BinaryExpr(BinaryExpr::new(Box::new(left), op, Box::new(right)))
        );
        let result_schema = DFSchema::new_with_metadata(
            plan.summaries
                .iter()
                .map(|summary| (None, summary.field().arrow_field()))
                .collect::<Vec<_>>(),
            HashMap::new(),
        )?;
        let projection = LogicalPlanBuilder::from(stored_input(&result_schema)?)
            .project(vec![plan.measures_exprs[0].expr.clone()])?
            .build()?;
        let mut options = ConfigOptions::default();
        options.set("datafusion.execution.time_zone", "+02:00")?;
        let analyzed = TypeCoercion::new().analyze(projection, &options)?;
        assert!(
            analyzed.display_indent().to_string().contains("+02:00"),
            "{analyzed:?}"
        );
    }
    Ok(())
}
*/

#[test]
fn non_key_count_requires_a_logically_non_null_input_column() -> Result<()> {
    let symbols = ["A".to_owned(), "B".to_owned()];
    let source = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new("required", DataType::Utf8, false),
        Field::new("counted", DataType::Int64, false),
        Field::new("optional", DataType::Int64, true),
        Field::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            false,
        ),
        Field::new(
            "runs",
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", DataType::Int64, true)),
            ),
            false,
        ),
    ]))?);
    let private = MatchRecognizeOutputSpec::full_from(&source, &symbols)
        .build_df_schema(&source)?;
    let mut define = datafusion::logical_expr::expr::WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(
            datafusion::functions_aggregate::count::count_udaf(),
        ),
        vec![col("t.counted")],
    );
    define.params.filter = Some(Box::new(col(classifier_bits_col_name("A"))));
    let defines = [Expr::WindowFunction(Box::new(define))];
    for (symbol, arg, folds) in [
        ("A", col("required"), true),
        ("A", col("counted"), false),
        ("B", col("counted"), true),
        ("A", col("optional"), false),
        ("A", col("dict"), false),
        ("A", col("runs"), false),
        (
            "A",
            datafusion::logical_expr::cast(col("required"), DataType::Int64),
            false,
        ),
    ] {
        let filter = col(classifier_bits_col_name(symbol));
        let Expr::AggregateFunction(count_rows) = canonical_count(filter) else {
            unreachable!()
        };
        let mut counted = count_rows.clone();
        counted.params.args = vec![arg];
        let initial = Expr::AggregateFunction(counted);
        let mut measures = [NamedExpr {
            name: "n".into(),
            expr: initial.clone(),
        }];
        simplify_one_row_measures(
            &mut measures,
            &[],
            &defines,
            &stored_input(&source)?,
            &private,
            false,
        )?;
        let expected = if folds {
            Expr::AggregateFunction(count_rows.clone())
        } else {
            initial
        };
        assert_eq!(measures[0].expr, expected);
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 Min/Max aggregate return_field drops Arrow field metadata, preventing metadata-preserving simplification (fixed in DataFusion 56).
/*
#[test]
fn partition_key_idempotent_reductions_preserve_values_and_guards() -> Result<()> {
    use datafusion::functions_aggregate::{
        average::avg_udaf,
        bit_and_or_xor::{bit_and_udaf, bit_or_udaf, bit_xor_udaf},
        bool_and_or::{bool_and_udaf, bool_or_udaf},
        min_max::{max_udaf, min_udaf},
    };

    let metadata = Metadata::new().with("unit", "key");
    let input = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new("value", DataType::Int64, true),
        Field::new("tagged", DataType::Int64, true).with_metadata(metadata.clone()),
        Field::new("flag", DataType::Boolean, true),
        Field::new("floating", DataType::Float64, true),
        Field::new(
            "nested",
            DataType::Struct(vec![Field::new("f", DataType::Float64, true)].into()),
            true,
        ),
    ]))?);
    let symbols = vec!["A".to_string()];
    let schema =
        MatchRecognizeOutputSpec::full_from(&input, &symbols).build_df_schema(&input)?;
    let keys = ["value", "tagged", "flag", "floating", "nested"].map(col);
    let classified = col(MatchMetadataColumn::Classifier.as_ref()).is_not_null();
    let aggregate = |function, argument| {
        AggregateFunction::new_udf(
            function,
            vec![argument],
            false,
            Some(Box::new(classified.clone())),
            vec![],
            None,
        )
    };
    let simplify = |aggregate: AggregateFunction, nonempty| -> Result<Expr> {
        let mut measures = [NamedExpr {
            name: "measure".into(),
            expr: Expr::AggregateFunction(aggregate),
        }];
        simplify_one_row_measures(
            &mut measures,
            &keys,
            &[],
            &stored_input(input.as_ref())?,
            schema.as_ref(),
            nonempty,
        )?;
        let [measure] = measures;
        Ok(measure.expr)
    };
    for (function, key) in [
        (min_udaf(), "value"),
        (max_udaf(), "value"),
        (bool_and_udaf(), "flag"),
        (bool_or_udaf(), "flag"),
        (bit_and_udaf(), "value"),
        (bit_or_udaf(), "value"),
        (min_udaf(), "tagged"),
        (max_udaf(), "tagged"),
    ] {
        let result = simplify(aggregate(Arc::clone(&function), col(key)), true)?;
        assert_eq!(result, col(key), "{}({key})", function.name());
        assert!(result.nullable(schema.as_ref())?);
        if key == "tagged" {
            assert_eq!(result.to_field(schema.as_ref())?.1.metadata(), &metadata);
        }
    }

    let min = aggregate(min_udaf(), col("value"));
    let mut symbol = min.clone();
    symbol.params.filter = Some(Box::new(col(classifier_bits_col_name("A"))));
    let mut filtered = min.clone();
    filtered.params.filter =
        Some(Box::new(classified.clone().and(col("value").gt(lit(0)))));
    let mut distinct = min.clone();
    distinct.params.distinct = true;
    let mut ordered = min.clone();
    ordered.params.order_by = vec![sequence_sort_expr()];
    let mut float_first = aggregate(first_value_udaf(), col("floating"));
    float_first.params.filter = Some(Box::new(selected_row_filter_expr()));
    float_first.params.order_by = vec![sequence_sort_expr()];
    let mut nested_float_last = aggregate(last_value_udaf(), col("nested"));
    nested_float_last.params.order_by = vec![sequence_sort_expr()];
    for (name, original, nonempty) in [
        ("symbol", symbol, true),
        ("user filter", filtered, true),
        ("DISTINCT", distinct, true),
        ("ordering", ordered, true),
        ("empty match", min, false),
        ("float FIRST", float_first, true),
        ("nested float LAST", nested_float_last, true),
        ("float MIN", aggregate(min_udaf(), col("floating")), true),
        ("float MAX", aggregate(max_udaf(), col("floating")), true),
        (
            "nested float MIN",
            aggregate(min_udaf(), col("nested")),
            true,
        ),
        (
            "nested float MAX",
            aggregate(max_udaf(), col("nested")),
            true,
        ),
        ("AVG", aggregate(avg_udaf(), col("value")), true),
        ("BIT_XOR", aggregate(bit_xor_udaf(), col("value")), true),
        (
            "BIT_AND field metadata",
            aggregate(bit_and_udaf(), col("tagged")),
            true,
        ),
        (
            "same-name UDAF",
            aggregate(
                Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
                    name: "min",
                })),
                col("value"),
            ),
            true,
        ),
    ] {
        assert_eq!(
            simplify(original.clone(), nonempty)?,
            Expr::AggregateFunction(original),
            "{name}",
        );
    }
    Ok(())
}
*/

#[test]
fn partition_key_measure_guards_keep_history_and_decorators() -> Result<()> {
    let schema = summary_input_schema();
    let key = col("value");
    let edge = matcher_edge_summary(first_value_udaf());
    let mut qualified = edge.clone();
    qualified.params.filter = qualified
        .params
        .filter
        .map(|filter| Box::new(filter.and(col(classifier_bits_col_name("A")))));
    let mut base = match count(key.clone()) {
        Expr::AggregateFunction(aggregate) => aggregate,
        _ => unreachable!(),
    };
    base.params.filter = Some(Box::new(col(classifier_bits_col_name("A"))));
    let mut distinct = base.clone();
    distinct.params.distinct = true;
    let mut filtered = base.clone();
    filtered.params.filter = Some(Box::new(
        col(classifier_bits_col_name("A")).and(key.clone().gt(lit(0_i64))),
    ));
    let mut ordered = base.clone();
    ordered.params.order_by = vec![sequence_sort_expr()];
    let mut custom = base;
    custom.func = Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
        name: "count",
    }));
    let mut ignore_nulls = edge.clone();
    ignore_nulls.params.null_treatment = Some(NullTreatment::IgnoreNulls);
    let volatile = datafusion::logical_expr::create_udf(
        "volatile_key",
        vec![DataType::Int64],
        DataType::Int64,
        datafusion::logical_expr::Volatility::Volatile,
        Arc::new(|args| Ok(args[0].clone())),
    )
    .call(vec![key.clone()]);
    let mut volatile_edge = edge.clone();
    volatile_edge.params.args = vec![volatile.clone()];
    let mut measures = [
        qualified,
        distinct,
        filtered,
        ordered,
        custom,
        ignore_nulls,
        volatile_edge,
    ]
    .into_iter()
    .map(|aggregate| NamedExpr {
        name: "guarded".into(),
        expr: Expr::AggregateFunction(aggregate),
    })
    .collect::<Vec<_>>();
    let original = measures.clone();
    simplify_one_row_measures(
        &mut measures,
        &[key.clone(), volatile],
        &[],
        &stored_input(schema.as_ref())?,
        schema.as_ref(),
        true,
    )?;
    assert_eq!(measures, original);
    let mut nullable_pattern = vec![NamedExpr {
        name: "empty_edge".into(),
        expr: Expr::AggregateFunction(edge),
    }];
    let original = nullable_pattern.clone();
    simplify_one_row_measures(
        &mut nullable_pattern,
        &[key],
        &[],
        &stored_input(schema.as_ref())?,
        schema.as_ref(),
        false,
    )?;
    assert_eq!(nullable_pattern, original);
    Ok(())
}

fn summary_input_schema() -> DFSchemaRef {
    let input = Arc::new(
        DFSchema::try_from(Schema::new(vec![
            Field::new("value", DataType::Int64, true),
            Field::new("flag", DataType::Boolean, true),
        ]))
        .expect("input schema"),
    );
    MatchRecognizeOutputSpec::full_from(&input, &["A".to_string()])
        .build_df_schema(&input)
        .expect("selected-row schema")
}

fn one_row_summaries(
    measures: &[NamedExpr],
    schema: &DFSchema,
    direct_only: bool,
) -> Option<SelectedMatchSummaryPlan> {
    plan_selected_match_summaries(measures, schema, &[], direct_only)
}

#[test]
fn aggregate_bindings_preserve_filtered_keys_and_computed_outputs() -> Result<()> {
    let input = LogicalPlanBuilder::values(vec![vec![lit(1_u64), lit(42_i64)]])?
        .project(vec![
            col("column1").alias("__mr_match_number"),
            col("column2").alias("price"),
            lit("A").alias("__mr_classifier"),
            lit(1_i64).alias("__mr_match_sequence_number"),
        ])?
        .build()?;
    let sum_price = sum(col("price"));
    let sum_cast = sum(col("price").cast_to(&DataType::Float64, input.schema())?);
    assert_eq!(
        sum_price.schema_name().to_string(),
        sum_cast.schema_name().to_string()
    );
    let key = (col("price") + lit(1_i64)).alias_qualified(Some("group"), "key");
    let measure =
        col("__mr_match_number") + scalar_last_value(col("price")) + sum_price + sum_cast;
    let (plan, measures, partitions) = apply_aggregate_and_rebase_measures(
        input,
        vec![NamedExpr {
            expr: measure,
            name: "score".into(),
        }],
        std::slice::from_ref(&key),
    )?;
    let LogicalPlan::Aggregate(aggregate) = &plan else {
        panic!("expected aggregate")
    };
    assert_eq!(
        aggregate.aggr_expr.len(),
        3,
        "filtered LAST_VALUE must retain its empty-match result"
    );
    assert_ne!(
        aggregate.aggr_expr[1].clone().unalias(),
        aggregate.aggr_expr[2].clone().unalias()
    );
    assert_eq!(partitions[0].qualified_name(), key.qualified_name());
    for expr in [&measures[0].expr, &partitions[0]] {
        assert!(find_aggregate_exprs([expr]).is_empty());
        assert!(
            expr.column_refs()
                .iter()
                .all(|column| plan.schema().index_of_column(column).is_ok())
        );
    }
    assert!(
        measures[0]
            .expr
            .column_refs()
            .iter()
            .any(|column| column.name == "__mr_match_number")
    );
    Ok(())
}

#[test]
fn legacy_summary_fields_rebase_the_complete_scalar_measure_program() {
    let all = canonical_count(col("flag"));
    let total = sum(col("value"));
    let Expr::AggregateFunction(count_aggregate) = all.clone() else {
        unreachable!()
    };
    let Expr::AggregateFunction(sum_aggregate) = total.clone() else {
        unreachable!()
    };
    let measures = vec![NamedExpr {
        expr: all + total * lit(2_i64),
        name: "score".to_string(),
    }];
    let schema = summary_input_schema();

    let plan = one_row_summaries(&measures, &schema, false)
        .expect("complete aggregate program should use selected summaries");

    assert_eq!(
        plan.summaries,
        [
            LogicalSelectedMatchSummary::new(
                MatchSummaryField::new(
                    0,
                    Arc::new(Field::new("count", DataType::Int64, false))
                ),
                count_aggregate
            ),
            LogicalSelectedMatchSummary::new(
                MatchSummaryField::new(
                    1,
                    Arc::new(Field::new("sum", DataType::Int64, true))
                ),
                sum_aggregate
            ),
        ]
    );
    assert_eq!(
        plan.measures_exprs,
        [NamedExpr {
            name: "score".into(),
            expr: col("__mr_count_summary_0") + col("__mr_count_summary_1") * lit(2_i64)
        }]
    );
}

#[test]
fn native_reductions_require_builtins_and_canonical_selected_rows() -> Result<()> {
    use datafusion::logical_expr::ExprFunctionExt;
    let input = Arc::new(DFSchema::try_from(Schema::new(vec![
        Field::new("value", DataType::Int32, true),
        Field::new("wide", DataType::Decimal128(26, 3), true),
    ]))?);
    let schema = MatchRecognizeOutputSpec::full_from(&input, &["A".to_string()])
        .build_df_schema(&input)?;
    let scope = col(classifier_bits_col_name("A"));
    let scoped = |expr: Expr| expr.filter(scope.clone()).build();
    let sum_value = scoped(sum(col("value")))?;
    let cases = [
        (canonical_count(scope.clone()), true),
        (sum_value.clone(), true),
        (scoped(count(col("value")))?, true),
        (
            scoped(datafusion::functions_aggregate::min_max::min(col("value")))?,
            true,
        ),
        (
            scoped(datafusion::functions_aggregate::min_max::max(col("value")))?,
            true,
        ),
        (
            scoped(datafusion::functions_aggregate::average::avg(col("value")))?,
            true,
        ),
        (
            scoped(datafusion::functions_aggregate::average::avg(col("wide")))?,
            false,
        ),
        (sum(col("value")), false),
        (scoped(sum(col("value") + lit(1_i32)))?, false),
        (
            sum(col("value")).distinct().filter(scope.clone()).build()?,
            false,
        ),
        (
            sum(col("value"))
                .filter(scope.clone().and(col("value").gt(lit(0_i32))))
                .build()?,
            false,
        ),
        (
            scoped(sum(col(MatchMetadataColumn::MatchNumber.as_ref())))?,
            false,
        ),
    ];
    for (expr, expected) in cases {
        // One unsupported leaf keeps the whole measure on ordinary aggregation.
        let measures = [NamedExpr {
            name: "total".into(),
            expr: sum_value.clone() + expr,
        }];
        assert_eq!(
            one_row_summaries(&measures, &schema, true).is_some(),
            expected,
            "{measures:?}"
        );
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 Count::order_sensitivity defaults to HardRequirement instead of Insensitive (fixed in DataFusion 56).
/*
#[test]
fn legacy_summary_fields_preserve_udaf_and_decorators() {
    let Expr::AggregateFunction(mut filtered_count) = count(col("value")) else {
        panic!("expected aggregate")
    };
    filtered_count.params.filter = Some(Box::new(col("flag")));

    let Expr::AggregateFunction(mut ordered_last) =
        last_value(col("value"), vec![col("value").sort(true, false)])
    else {
        panic!("expected aggregate")
    };
    assert_eq!(
        ordered_last.func.order_sensitivity(),
        AggregateOrderSensitivity::Beneficial
    );
    ordered_last.params.null_treatment = Some(NullTreatment::IgnoreNulls);

    let measures = vec![
        NamedExpr {
            expr: Expr::AggregateFunction(filtered_count.clone()),
            name: "filtered_count".to_string(),
        },
        NamedExpr {
            expr: Expr::AggregateFunction(ordered_last.clone()),
            name: "ordered_last".to_string(),
        },
    ];
    let schema = summary_input_schema();
    let plan = one_row_summaries(&measures, &schema, false)
        .expect("legacy fields retain the full aggregate expressions");

    assert_eq!(plan.summaries[0].aggregate(), &filtered_count);
    assert_eq!(plan.summaries[1].aggregate(), &ordered_last);
    assert!(one_row_summaries(&measures, &schema, true).is_none());

    {
        let Expr::AggregateFunction(mut aggregate) = count(col("value")) else {
            panic!("expected aggregate")
        };
        aggregate.params.order_by = vec![col("value").sort(true, false)];
        assert_eq!(
            aggregate.func.order_sensitivity(),
            AggregateOrderSensitivity::Insensitive
        );
        let insensitive = one_row_summaries(
            &[NamedExpr {
                expr: Expr::AggregateFunction(aggregate.clone()),
                name: "ordered_insensitive".to_string(),
            }],
            &schema,
            false,
        )
        .expect("an insensitive UDAF does not need an unbounded selected-row sort");
        assert_eq!(insensitive.summaries[0].aggregate(), &aggregate);
    }
}
*/

#[test]
fn protected_ordering_uses_an_ordinary_aggregate() {
    let Expr::AggregateFunction(mut aggregate) = covar_pop(col("value"), col("value"))
    else {
        unreachable!()
    };
    aggregate.params.filter = Some(Box::new(col("flag")));
    aggregate.params.order_by = vec![col("value").sort(true, false)];
    let measures = [NamedExpr {
        expr: Expr::AggregateFunction(aggregate.clone()),
        name: "covar".into(),
    }];
    let schema = summary_input_schema();
    assert!(one_row_summaries(&measures, &schema, true).is_none());
    let legacy = one_row_summaries(&measures, &schema, false).unwrap();
    let coerced = legacy.summaries[0].aggregate();
    assert_eq!(coerced.func, aggregate.func);
    assert_eq!(coerced.params.filter, aggregate.params.filter);
    assert_eq!(coerced.params.order_by, aggregate.params.order_by);
    assert!(
        coerced
            .params
            .args
            .iter()
            .all(|argument| argument.get_type(&schema).unwrap() == DataType::Float64)
    );
}

#[test]
fn direct_navigation_requires_input_endpoints() {
    let schema = summary_input_schema();
    let shift_args = || vec![col("value"), lit(1_i64), lit(0_i64), lit(true), lit(true)];
    let mut navigation = vec![
        ("first", matcher_edge_summary(first_value_udaf())),
        ("last", matcher_edge_summary(last_value_udaf())),
    ];
    navigation.extend([
        (
            "prev",
            AggregateFunction {
                func: crate::functions::udaf::mr_prev_udaf(),
                params:
                    crate::planning::bound_expr_lowering::canonical_navigation_aggregate_params(
                        shift_args(),
                    ),
            },
        ),
        (
            "next",
            AggregateFunction {
                func: crate::functions::udaf::mr_next_udaf(),
                params:
                    crate::planning::bound_expr_lowering::canonical_navigation_aggregate_params(
                        shift_args(),
                    ),
            },
        ),
    ]);
    for (name, navigation) in navigation {
        let measures = vec![NamedExpr {
            expr: Expr::AggregateFunction(navigation.clone()),
            name: name.to_string(),
        }];
        let plan = one_row_summaries(&measures, &schema, false).unwrap_or_else(|| {
            panic!("legacy boundary must retain the {name} expression")
        });
        assert_eq!(plan.summaries[0].aggregate(), &navigation);
        assert_eq!(
            one_row_summaries(&measures, &schema, true).is_some(),
            matches!(name, "first" | "last"),
            "direct {name}"
        );
    }
}

#[test]
fn direct_edges_require_a_complete_input_column_program() {
    let schema = summary_input_schema();
    let edge = matcher_edge_summary(first_value_udaf());
    let mut implicit = matcher_edge_summary(last_value_udaf());
    implicit.params.filter = Some(Box::new(col("__mr_classifier_a")));
    let leaves = vec![
        NamedExpr {
            name: "span".into(),
            expr: Expr::AggregateFunction(implicit)
                - Expr::AggregateFunction(edge.clone()),
        },
        NamedExpr {
            name: "n".into(),
            expr: canonical_count(is_matched_expr()),
        },
    ];
    let plan =
        one_row_summaries(&leaves, &schema, true).expect("direct counts and edges");
    let qualified_last = plan.summaries[0].selected_path_summary().unwrap();
    assert_eq!(qualified_last.classifier, Some("__mr_classifier_a"));
    assert!(
        qualified_last
            .edge
            .as_ref()
            .is_some_and(|edge| edge.column.name == "value" && edge.last)
    );
    let mut mixed = leaves.clone();
    mixed.push(NamedExpr {
        name: "total".into(),
        expr: sum(col("value")),
    });
    assert!(one_row_summaries(&mixed, &schema, true).is_none());
    assert!(one_row_summaries(&mixed, &schema, false).is_some());
    let mut computed = edge;
    computed.params.args = vec![col("value") + lit(2_i64)];
    let computed = [NamedExpr {
        name: "computed".into(),
        expr: Expr::AggregateFunction(computed),
    }];
    assert!(one_row_summaries(&computed, &schema, true).is_none());
    assert!(one_row_summaries(&computed, &schema, false).is_some());
}

#[test]
fn metadata_endpoints_preserve_scope_and_empty_marker_filter() {
    use crate::planning::logical::{MetadataEndpoint, valid_match_row_expr};

    let valid = valid_match_row_expr();
    let selected = selected_row_filter_expr();
    let scoped = selected.clone().and(col("__mr_classifier_a"));
    let schema = summary_input_schema();
    for (column, filter, expected, classifier) in [
        (
            "__mr_classifier",
            valid.clone(),
            MetadataEndpoint::Classifier { last: true },
            None,
        ),
        (
            "__mr_classifier",
            scoped.clone(),
            MetadataEndpoint::Classifier { last: false },
            Some("__mr_classifier_a"),
        ),
        (
            "__mr_match_sequence_number",
            valid,
            MetadataEndpoint::Sequence {
                last: true,
                include_empty: true,
            },
            None,
        ),
        (
            "__mr_match_sequence_number",
            selected,
            MetadataEndpoint::Sequence {
                last: false,
                include_empty: false,
            },
            None,
        ),
        (
            "__mr_match_sequence_number",
            scoped,
            MetadataEndpoint::Sequence {
                last: true,
                include_empty: false,
            },
            Some("__mr_classifier_a"),
        ),
    ] {
        let function = if expected.last() {
            last_value_udaf()
        } else {
            first_value_udaf()
        };
        let mut aggregate = matcher_edge_summary(function);
        aggregate.params.args = vec![col(column)];
        aggregate.params.filter = Some(Box::new(filter));
        let measures = [NamedExpr {
            expr: Expr::AggregateFunction(aggregate),
            name: "edge".into(),
        }];
        let summaries = one_row_summaries(&measures, &schema, true).unwrap();
        let path = summaries.summaries[0].selected_path_summary().unwrap();
        assert_eq!(
            (path.metadata, path.classifier),
            (Some(expected), classifier)
        );
        assert!(path.edge.is_none());
    }
    let mut unsupported = matcher_edge_summary(last_value_udaf());
    unsupported.params.args = vec![col("__mr_excluded")];
    assert!(!is_direct_aggregate(&unsupported));
    unsupported.params.args = vec![col("__mr_classifier")];
    unsupported.params.filter = Some(Box::new(col("flag")));
    assert!(!is_direct_aggregate(&unsupported));
}

#[test]
fn matcher_edge_summary_requires_the_native_match_shape() {
    let canonical = matcher_edge_summary(first_value_udaf());
    assert!(is_direct_aggregate(&canonical));
    let mut qualified = canonical.clone();
    qualified.params.filter = qualified
        .params
        .filter
        .take()
        .map(|filter| Box::new((*filter).and(col("__mr_classifier_a"))));
    assert!(is_direct_aggregate(&qualified));

    let mut altered = Vec::new();
    let mut missing_filter = canonical.clone();
    missing_filter.params.filter = None;
    altered.push(("missing filter", missing_filter));
    let mut different_filter = canonical.clone();
    different_filter.params.filter = Some(Box::new(lit(true)));
    altered.push(("different filter", different_filter));
    let mut different_order = canonical.clone();
    different_order.params.order_by = vec![col("value").sort(true, false)];
    altered.push(("different order", different_order));
    let mut ignore_nulls = canonical.clone();
    ignore_nulls.params.null_treatment = Some(NullTreatment::IgnoreNulls);
    altered.push(("IGNORE NULLS", ignore_nulls));
    let mut distinct = canonical.clone();
    distinct.params.distinct = true;
    altered.push(("DISTINCT", distinct));

    for (name, aggregate) in altered {
        assert!(
            !is_direct_aggregate(&aggregate),
            "{name} must not be mistaken for the matcher-owned form",
        );
    }

    let ordinary = AggregateFunction::new_udf(
        first_value_udaf(),
        vec![col("value")],
        false,
        None,
        vec![],
        None,
    );
    assert!(!is_direct_aggregate(&ordinary));

    let foreign = AggregateFunction {
        func: Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
            name: "first_value",
        })),
        params: canonical.params,
    };
    assert!(!is_direct_aggregate(&foreign));
}

#[test]
fn selected_summaries_compute_filtered_keys_and_preserve_match_metadata() {
    let schema = summary_input_schema();
    let measures = vec![
        NamedExpr {
            expr: scalar_last_value(col("value")),
            name: "partition_value".to_string(),
        },
        NamedExpr {
            expr: sum(col("value")),
            name: "total".to_string(),
        },
        NamedExpr {
            expr: col("__mr_match_number"),
            name: "match_number".to_string(),
        },
    ];

    let plan = plan_selected_match_summaries(
        &measures,
        &schema,
        &[col("value"), col("__mr_match_number")],
        false,
    )
    .expect("filtered keys require summary state while metadata remains a group key");

    assert_eq!(plan.summaries.len(), 2);
    assert_eq!(plan.measures_exprs[0].expr, col("__mr_count_summary_0"));
    assert_eq!(plan.measures_exprs[1].expr, col("__mr_count_summary_1"));
    assert_eq!(plan.measures_exprs[2].expr, col("__mr_match_number"));
}

#[test]
fn distinct_materializing_custom_and_parameterized_calls_use_datafusion() {
    use datafusion::logical_expr::expr::Placeholder;
    let schema = summary_input_schema();
    let scope = col(classifier_bits_col_name("A"));
    let scoped_count = count(col("value")).filter(scope.clone()).build().unwrap();
    let scoped_sum = sum(col("value")).filter(scope.clone()).build().unwrap();
    for expr in [scoped_count.clone(), scoped_sum] {
        assert!(
            one_row_summaries(
                &[NamedExpr {
                    expr: expr.clone(),
                    name: "value".into(),
                }],
                &schema,
                true,
            )
            .is_some(),
            "{expr} should admit direct summary"
        );
    }
    let custom_count =
        crate::planning::expressions::test_support::with_same_name_custom_aggregate(
            scoped_count.clone(),
            "count",
        );
    assert!(!custom_count.nullable(schema.as_ref()).unwrap());
    let Expr::AggregateFunction(mut distinct_count) = scoped_count else {
        unreachable!()
    };
    distinct_count.params.distinct = true;
    let param = Expr::Placeholder(Placeholder::new_with_field(
        "$1".into(),
        Some(Arc::new(Field::new("", DataType::Int64, true))),
    ));
    for expr in [
        Expr::AggregateFunction(distinct_count),
        array_agg(col("value")),
        nth_value(col("value"), -2, vec![]),
        datafusion::functions_aggregate::grouping::grouping(col("value")),
        custom_count,
        sum(col("value") + param).filter(scope).build().unwrap(),
    ] {
        let measures = [NamedExpr {
            expr,
            name: "value".into(),
        }];
        assert!(
            one_row_summaries(&measures, &schema, true).is_none(),
            "{measures:?}"
        );
    }
}

#[test]
fn selected_summary_admission_is_complete_program_and_cardinality_safe() {
    let schema = summary_input_schema();

    let empty = one_row_summaries(&[], &schema, true)
        .expect("empty measures still select matcher-owned one-row cardinality");
    assert!(empty.summaries.is_empty());

    assert!(
        one_row_summaries(
            &[NamedExpr {
                expr: lit(1_i64),
                name: "scalar".to_string(),
            }],
            &schema,
            true
        )
        .is_some()
    );
}

#[test]
fn selected_summaries_deduplicate_exact_aggregate_leaves() {
    let total = sum(col("value"));
    let measures = vec![NamedExpr {
        expr: total.clone() + total,
        name: "twice".to_string(),
    }];
    let schema = summary_input_schema();

    let plan = one_row_summaries(&measures, &schema, false)
        .expect("repeated exact aggregate should share one summary output");

    assert_eq!(plan.summaries.len(), 1);
    assert_eq!(
        plan.measures_exprs,
        [NamedExpr {
            name: "twice".into(),
            expr: col("__mr_count_summary_0") + col("__mr_count_summary_0")
        }]
    );
}

#[test]
fn literal_partition_key_does_not_rebase_literal_measure_arguments() -> Result<()> {
    let input = LogicalPlanBuilder::values(vec![vec![lit(1_u64), lit(42_i64)]])?
        .project(vec![
            col("column1").alias("__mr_match_number"),
            datafusion::functions::core::named_struct()
                .call(vec![lit("a"), col("column2")])
                .alias("s"),
            lit("A").alias("__mr_classifier"),
            lit(1_i64).alias("__mr_match_sequence_number"),
        ])?
        .build()?;
    let first_struct = Expr::AggregateFunction(AggregateFunction::new_udf(
        first_value_udaf(),
        vec![col("s")],
        false,
        Some(Box::new(selected_row_filter_expr())),
        vec![sequence_sort_expr()],
        None,
    ));
    let measure =
        datafusion::functions::core::get_field().call(vec![first_struct, lit("a")]);
    let (plan, measures, partitions) = apply_aggregate_and_rebase_measures(
        input,
        vec![NamedExpr {
            expr: measure,
            name: "f".into(),
        }],
        &[lit("a")],
    )?;
    assert_eq!(partitions.len(), 1);
    assert!(
        matches!(
            &partitions[0],
            Expr::Alias(alias) if matches!(alias.expr.as_ref(), Expr::Column(_))
        ),
        "literal partition key still selects its bound aggregate group column: {:?}",
        partitions[0]
    );
    let Expr::ScalarFunction(call) = &measures[0].expr else {
        panic!("expected get_field call, got {:?}", measures[0].expr);
    };
    assert_eq!(call.args.len(), 2);
    assert_eq!(
        call.args[1],
        lit("a"),
        "literal argument inside measure must stay a literal"
    );
    let (_, field) = measures[0].expr.to_field(plan.schema())?;
    assert_eq!(field.data_type(), &DataType::Int64);
    Ok(())
}

#[test]
fn navigation_window_classification_matches_only_prev_and_next_udwfs() {
    use crate::functions::udwf::{
        mr_first_udwf, mr_last_udwf, mr_next_udwf, mr_prev_udwf,
    };
    use datafusion::functions_window::lead_lag::{lag_udwf, lead_udwf};
    use datafusion::logical_expr::expr::WindowFunction;

    for (udf, expected) in [
        (mr_prev_udwf(), true),
        (mr_next_udwf(), true),
        (mr_first_udwf(), false),
        (mr_last_udwf(), false),
        (lag_udwf(), false),
        (lead_udwf(), false),
    ] {
        let expr = Expr::WindowFunction(Box::new(WindowFunction::new(
            WindowFunctionDefinition::WindowUDF(Arc::clone(&udf)),
            vec![col("value")],
        )));
        assert_eq!(is_navigation_window_expr(&expr), expected, "{}", udf.name());
    }
}
