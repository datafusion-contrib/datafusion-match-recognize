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
use crate::planning::extract;
use crate::planning::logical::utils::ExprBindings;
use crate::planning::phases::ProcessedDefines;
use datafusion::common::config::ConfigOptions;
use datafusion::logical_expr::expr::BinaryExpr;
use datafusion::logical_expr::{Operator, WindowFunctionDefinition};

#[cfg(test)]
mod static_tests {
    use super::*;
    use crate::core::{
        AfterMatchSkip, MatchRecognizeDefinition, MatchRecognizeOutputContract, Pattern,
        Symbol,
    };
    use crate::planning::bound_expr_lowering::lower_bound_match_spec;
    use crate::planning::logical::BoundMatchSource;
    use crate::planning::source::{BoundMatchSpec, MatchRecognizePlanningCapabilities};
    use crate::planning::{BoundMatchExpr, DefaultMatchRecognizePlanningContext};
    use datafusion::logical_expr::col;

    #[test]
    fn prepare_input_preserves_canonical_mixed_case_symbol_order() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?
            .project(vec![col("column1").alias("v")])?
            .build()?;
        for (pattern_symbols, expected) in
            [(["B", "a"], ["a", "B"]), (["UP", "down"], ["down", "UP"])]
        {
            let [first, second] = pattern_symbols;
            let spec = BoundMatchSpec {
                partition_by: vec![],
                order_by: vec![],
                source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                after_match_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Concat(vec![
                    Pattern::Symbol(Symbol::Named(first.to_owned())),
                    Pattern::Symbol(Symbol::Named(second.to_owned())),
                ]),
                symbols: vec![first.to_owned(), second.to_owned()],
                definitions: vec![MatchRecognizeDefinition {
                    symbol: first.to_owned(),
                    predicate: BoundMatchExpr::InputExpr(col("v").gt(lit(0_i64))),
                }],
                measures: vec![],
                output: MatchRecognizeOutputContract::Derived,
            };
            let mut context = DefaultMatchRecognizePlanningContext::new();
            let source = BoundMatchSource::try_new(
                &mut context,
                input.clone(),
                spec.clone(),
                MatchRecognizePlanningCapabilities::default(),
            )?;
            assert!(!source.requirements().requires_match_aware_defines());
            let lowered =
                lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
            let prepared = prepare_input_from_logical_spec(
                &mut context,
                lowered.input,
                &lowered.spec,
                &[],
                source.requirements(),
                false,
            )?;
            let prepared_names = prepared
                .symbol_plans
                .iter()
                .map(|plan| plan.name.as_str())
                .collect::<Vec<_>>();
            assert_eq!(prepared_names, expected);

            let processed = process_defines(&mut context, prepared)?;
            let processed_names = processed
                .symbol_plans
                .iter()
                .map(|plan| plan.name.as_str())
                .collect::<Vec<_>>();
            assert_eq!(processed_names, expected);

            crate::planning::plan_match_recognize_from_source(
                &mut context,
                input.clone(),
                spec,
            )?;
        }
        Ok(())
    }

    #[test]
    fn prepare_input_coerces_null_define_predicates_and_preserves_demand() -> Result<()> {
        use crate::planning::MatchNavigation;
        use datafusion::arrow::datatypes::{Field, Schema};
        use datafusion::common::ScalarValue;
        use datafusion::logical_expr::EmptyRelation;
        use std::sync::Arc;

        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::try_from(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("null_col", DataType::Null, true),
            ]))?),
        });
        let make_spec = |predicate: BoundMatchExpr| BoundMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".to_owned())),
            symbols: vec!["A".to_owned()],
            definitions: vec![MatchRecognizeDefinition {
                symbol: "A".to_owned(),
                predicate,
            }],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        };

        let infallible_case = BoundMatchExpr::Case {
            expr: None,
            when_then: vec![(
                BoundMatchExpr::InputExpr(col("id").gt(lit(0_i64))),
                BoundMatchExpr::Literal(ScalarValue::Null),
            )],
            else_expr: None,
        };
        let prev_null = BoundMatchExpr::Navigation(MatchNavigation::Prev {
            expr: Box::new(BoundMatchExpr::InputColumn(Column::from_name("null_col"))),
            offset: None,
            default: None,
        });
        for predicate in [
            BoundMatchExpr::Literal(ScalarValue::Null),
            BoundMatchExpr::InputColumn(Column::from_name("null_col")),
            infallible_case,
            prev_null,
        ] {
            let mut context = DefaultMatchRecognizePlanningContext::new();
            let spec = make_spec(predicate);
            let source = BoundMatchSource::try_new(
                &mut context,
                input.clone(),
                spec.clone(),
                MatchRecognizePlanningCapabilities::default(),
            )?;
            assert!(!source.requirements().requires_match_aware_defines());
            let lowered =
                lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
            let prepared = prepare_input_from_logical_spec(
                &mut context,
                lowered.input,
                &lowered.spec,
                &[],
                source.requirements(),
                false,
            )?;
            assert!(matches!(
                prepared.symbol_plans[0].predicate.static_expr(),
                Some(Expr::Cast(cast)) if cast.field.data_type() == &DataType::Boolean
            ));
            let processed = process_defines(&mut context, prepared)?;
            assert!(matches!(
                &processed.symbol_plans[0].predicate,
                SymbolPlanPredicate::Static(Expr::Cast(_))
            ));
            crate::planning::plan_match_recognize_from_source(
                &mut context,
                input.clone(),
                spec,
            )?;
        }

        // Fallible Null-typed DEFINE must remain demanded, not constant-folded.
        let fallible_case = BoundMatchExpr::Case {
            expr: None,
            when_then: vec![(
                BoundMatchExpr::InputExpr((lit(1_i64) / col("id")).gt(lit(0_i64))),
                BoundMatchExpr::Literal(ScalarValue::Null),
            )],
            else_expr: None,
        };
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let fallible_spec = make_spec(fallible_case);
        let source = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            fallible_spec.clone(),
            MatchRecognizePlanningCapabilities::default(),
        )?;
        assert!(!source.requirements().requires_match_aware_defines());
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            source.requirements(),
            false,
        )?;
        let processed = process_defines(&mut context, prepared)?;
        assert!(matches!(
            &processed.symbol_plans[0].predicate,
            SymbolPlanPredicate::Demanded(Expr::Cast(cast))
                if cast.field.data_type() == &DataType::Boolean
                    && matches!(cast.expr.as_ref(), Expr::Case(_))
        ));
        crate::planning::plan_match_recognize_from_source(
            &mut context,
            input.clone(),
            fallible_spec,
        )?;

        for (predicate, expected) in [
            (
                BoundMatchExpr::Literal(ScalarValue::Int64(Some(1))),
                "must be Boolean, got Int64",
            ),
            (
                BoundMatchExpr::Literal(ScalarValue::Utf8(Some("x".into()))),
                "must be Boolean, got Utf8",
            ),
        ] {
            let error = crate::planning::plan_match_recognize_from_source(
                &mut context,
                input.clone(),
                make_spec(predicate),
            )
            .expect_err("non-Boolean non-Null DEFINE predicate must be rejected");
            assert!(error.to_string().contains(expected), "{error}");
        }
        Ok(())
    }

    #[test]
    fn process_defines_proves_disjoint_static_prev_and_isolates_volatile_windows()
    -> Result<()> {
        use crate::planning::MatchNavigation;
        use datafusion::arrow::datatypes::{Field, Schema};
        use datafusion::logical_expr::EmptyRelation;
        use std::sync::Arc;

        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::try_from(Schema::new(vec![
                Field::new("ts", DataType::Int64, false),
                Field::new("price", DataType::Int64, false),
            ]))?),
        });

        let make_spec =
            |down_rhs: BoundMatchExpr, up_rhs: BoundMatchExpr| BoundMatchSpec {
                partition_by: vec![],
                order_by: vec![],
                source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                after_match_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Concat(vec![
                    Pattern::Symbol(Symbol::Named("DOWN".to_owned())),
                    Pattern::Symbol(Symbol::Named("UP".to_owned())),
                ]),
                symbols: vec!["DOWN".to_owned(), "UP".to_owned()],
                definitions: vec![
                    MatchRecognizeDefinition {
                        symbol: "DOWN".to_owned(),
                        predicate: BoundMatchExpr::Binary {
                            left: Box::new(BoundMatchExpr::InputColumn(
                                Column::from_name("price"),
                            )),
                            op: Operator::Lt,
                            right: Box::new(down_rhs),
                        },
                    },
                    MatchRecognizeDefinition {
                        symbol: "UP".to_owned(),
                        predicate: BoundMatchExpr::Binary {
                            left: Box::new(BoundMatchExpr::InputColumn(
                                Column::from_name("price"),
                            )),
                            op: Operator::Gt,
                            right: Box::new(up_rhs),
                        },
                    },
                ],
                measures: vec![],
                output: MatchRecognizeOutputContract::Derived,
            };

        // Deterministic PREV(price) lowers onto one shared column, so DOWN and UP are disjoint.
        let prev_price = || {
            BoundMatchExpr::Navigation(MatchNavigation::Prev {
                expr: Box::new(BoundMatchExpr::InputColumn(Column::from_name("price"))),
                offset: None,
                default: None,
            })
        };
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let det_spec = make_spec(prev_price(), prev_price());
        let source = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            det_spec,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        assert!(!source.requirements().requires_match_aware_defines());
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            source.requirements(),
            false,
        )?;
        let processed = process_defines(&mut context, prepared)?;
        assert_eq!(
            processed.symbol_relationships.disjoint,
            vec![("DOWN".to_owned(), "UP".to_owned())]
        );

        // Volatile PREV(random() + price) gets distinct window columns and must not prove disjointness.
        let prev_random = || {
            BoundMatchExpr::Navigation(MatchNavigation::Prev {
                expr: Box::new(BoundMatchExpr::InputExpr(
                    datafusion::functions::math::random().call(vec![]) + col("price"),
                )),
                offset: None,
                default: None,
            })
        };
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let vol_spec = make_spec(prev_random(), prev_random());
        let source = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            vol_spec,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        assert!(!source.requirements().requires_match_aware_defines());
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            source.requirements(),
            false,
        )?;
        let processed = process_defines(&mut context, prepared)?;
        assert!(processed.symbol_relationships.disjoint.is_empty());
        assert!(processed.symbol_relationships.implies.is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::common::ExprSchema;
    use datafusion::functions_aggregate::{
        average::avg,
        count::count,
        min_max::{max, min},
        sum::sum,
    };
    use datafusion::logical_expr::expr::{
        BinaryExpr, Case, WindowFunction, WindowFunctionDefinition, WindowFunctionParams,
    };
    use datafusion::logical_expr::{
        AccumulatorFactoryFunction, AggregateUDF, EmptyRelation, Operator, Volatility,
        WindowFrame, WindowFrameBound, WindowFrameUnits, col, create_udaf,
    };

    use crate::planning::expressions::test_support::SameNameCustomAggregate;
    use crate::planning::{DefaultMatchRecognizePlanningContext, ManagedAggregate};

    fn prepared_aggregates(prepared: &PreparedInput) -> &[ManagedAggregate] {
        &prepared.managed_aggregates
    }

    fn pattern_vars(vars: &[&str]) -> BTreeSet<String> {
        vars.iter().map(|var| var.to_string()).collect()
    }

    fn match_window(expr: Expr, filter: Option<Expr>) -> Expr {
        let Expr::AggregateFunction(agg) = expr else {
            panic!("expected aggregate expression");
        };
        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(agg.func),
            params: WindowFunctionParams {
                args: agg.params.args,
                partition_by: vec![col("__mr_match_number")],
                order_by: agg.params.order_by,
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    WindowFrameBound::CurrentRow,
                ),
                filter: filter.map(Box::new).or(agg.params.filter),
                null_treatment: agg.params.null_treatment,
                distinct: agg.params.distinct,
            },
        }))
    }

    fn count_qty_window(partition_by: Vec<Expr>, filter: Option<Expr>) -> Expr {
        let Expr::AggregateFunction(count_agg) = count(col("qty")) else {
            panic!("expected count aggregate expression");
        };

        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(count_agg.func),
            params: WindowFunctionParams {
                args: count_agg.params.args,
                partition_by,
                order_by: vec![],
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    WindowFrameBound::CurrentRow,
                ),
                filter: filter.map(Box::new),
                null_treatment: None,
                distinct: false,
            },
        }))
    }

    fn managed_aggregate(id: usize, expr: Expr, symbol: &str) -> ManagedAggregate {
        let Expr::AggregateFunction(func) = expr else {
            panic!("expected aggregate function");
        };
        ManagedAggregate {
            id,
            func,
            symbol: Some(symbol.into()),
        }
    }

    fn planned_symbol(name: &str, expr: Expr) -> NamedExpr {
        NamedExpr {
            name: name.into(),
            expr,
        }
    }

    #[test]
    fn unsafe_managed_return_types_stay_deferred_without_placeholders() -> Result<()> {
        use datafusion::functions_aggregate::first_last::first_value;

        for run_ends in [DataType::Int16, DataType::Int32] {
            let data_type = DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", run_ends, false)),
                Arc::new(Field::new("values", DataType::Int64, true)),
            );
            let schema = DFSchema::try_from(Schema::new(vec![Field::new(
                "qty", data_type, true,
            )]))?;
            let masks = BTreeMap::from([(classifier_bits_col_name("A"), "A".into())]);
            let mask_names = masks.keys().cloned().collect();
            let expr = match_window(
                first_value(col("qty"), vec![]),
                Some(col(classifier_bits_col_name("A"))),
            )
            .is_not_null();
            let mut planner = SymbolPlanner::new(&schema, &[]);
            let plan = planner.plan_symbol(
                planned_symbol("A", expr.clone()),
                &schema,
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )?;
            assert!(matches!(plan.predicate.match_aware(),
                Some(CandidatePredicate::History { expr: actual, local: None }) if actual == &expr));
            assert!(planner.managed_aggregates.is_empty());
            assert!(planner.bindings.into_named_exprs().is_empty());
        }
        Ok(())
    }

    #[test]
    fn volatile_own_symbol_aggregates_survive_only_resolved_history() -> Result<()> {
        for source_is_local in [false, true] {
            let schema = Arc::new(DFSchema::try_from(Schema::new(vec![Field::new(
                "qty",
                DataType::Int64,
                true,
            )]))?);
            let source = if source_is_local {
                lit(true)
            } else {
                col(MatchMetadataColumn::Classifier.as_ref()).eq(lit("A"))
            };
            let predicate = match_window(
                sum(datafusion::functions::math::random().call(vec![])),
                Some(col(classifier_bits_col_name("B"))),
            )
            .gt(lit(0.0_f64))
            .and(
                match_window(count(col("qty")), Some(col(classifier_bits_col_name("A"))))
                    .gt(lit(0_i64)),
            );
            // Promotion happens after static windows are bound. Such a window
            // must not cause the otherwise local volatile occurrence to be dropped.
            let predicate = if source_is_local {
                predicate.and(
                    datafusion::functions_window::lead_lag::lag_udwf()
                        .call(vec![col("qty"), lit(1_u64), lit(0_i64)])
                        .gt(lit(0_i64)),
                )
            } else {
                predicate
            };
            let mut context = DefaultMatchRecognizePlanningContext::new();
            let prepared = prepare_input_from_planned_symbols(
                &mut context,
                LogicalPlan::EmptyRelation(EmptyRelation {
                    produce_one_row: false,
                    schema,
                }),
                pattern_vars(&["A", "B", "C"]),
                vec![
                    planned_symbol("A", source),
                    planned_symbol("B", predicate.clone()),
                    planned_symbol(
                        "C",
                        match_window(
                            count(col("qty")),
                            Some(col(classifier_bits_col_name("C"))),
                        )
                        .gt(lit(0_i64)),
                    ),
                ],
                &[],
                &[],
                &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                true,
                false,
            )?;
            let processed = process_defines(&mut context, prepared)?;
            assert_eq!(
                processed.managed_aggregates.len(),
                if source_is_local { 3 } else { 2 }
            );
            for (id, aggregate) in processed.managed_aggregates.iter().enumerate() {
                assert_eq!(aggregate.id, id);
            }
            assert_eq!(
                processed
                    .managed_aggregates
                    .iter()
                    .any(|aggregate| Expr::AggregateFunction(aggregate.func.clone())
                        .is_volatile()),
                source_is_local
            );
            let b = &processed.symbol_plans[1];
            if source_is_local {
                assert_eq!(b.predicate.mode(), SymbolEvalMode::Incremental);
            } else {
                assert_eq!(
                    processed
                        .input
                        .schema()
                        .data_type(&Column::from_name("__mr_managed_agg_0"))?,
                    &DataType::Int64
                );
                assert!(
                    !processed
                        .input
                        .schema()
                        .has_column_with_unqualified_name("__mr_managed_agg_2")
                );
                assert!(matches!(b.predicate.match_aware(),
                    Some(CandidatePredicate::History { expr, local: None }) if expr == &predicate));
                assert!(matches!(processed.symbol_plans[2].predicate.match_aware(),
                    Some(CandidatePredicate::Local(expr)) if expr == &col("__mr_managed_agg_1").gt(lit(0_i64))));
            }
        }
        Ok(())
    }

    #[test]
    fn classifier_bits_block_history_promotion_and_symbol_matching_is_exact() {
        let aggregate = managed_aggregate(0, count(col("qty")), "MiXeD");
        let history_columns = BTreeSet::from([aggregate.column_name()]);
        let classifier = classifier_bits_col_name("MiXeD");
        let mut plans = vec![
            SymbolPlan {
                name: "MiXeD".into(),
                predicate: SymbolPlanPredicate::Static(lit(true)),
            },
            SymbolPlan {
                name: "B".into(),
                predicate: SymbolPlanPredicate::candidate(CandidatePredicate::History {
                    expr: lit(true),
                    local: Some(LocalHistoryPredicate {
                        expr: col(aggregate.column_name())
                            .gt(lit(0_i64))
                            .and(col(&classifier)),
                        history_columns: history_columns.clone(),
                    }),
                }),
            },
        ];
        promote_resolved_history_symbols(&mut plans, std::slice::from_ref(&aggregate));
        assert_eq!(plans[1].predicate.mode(), SymbolEvalMode::Hybrid);
        for (source_name, resolved) in [("MiXeD", true), ("mixed", false)] {
            let unresolved = unresolved_history_columns(
                "B",
                &history_columns,
                std::slice::from_ref(&aggregate),
                &BTreeSet::from([source_name.into()]),
                &BTreeSet::from([classifier.clone()]),
            );
            assert!(unresolved.contains(&classifier));
            assert_eq!(unresolved.contains(&aggregate.column_name()), !resolved);
        }
        // Matching a differently cased DEFINE name must agree with plan_symbol.
        assert!(
            unresolved_history_columns(
                "mixed",
                &history_columns,
                &[aggregate],
                &BTreeSet::from(["MiXeD".into()]),
                &BTreeSet::new(),
            )
            .is_empty()
        );
    }

    #[test]
    fn cross_symbol_observable_inputs_leave_no_managed_state() {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int64,
            false,
        )]))
        .unwrap();
        let vars = pattern_vars(&["A", "B"]);
        let masks = vars
            .iter()
            .map(|s| (classifier_bits_col_name(s), s.clone()))
            .collect::<BTreeMap<_, _>>();
        let mask_names = masks.keys().cloned().collect();
        for scope in [None, Some("A"), Some("B")] {
            for arg in [
                lit(1_i64) / col("qty"),
                datafusion::functions::math::random().call(vec![]),
            ] {
                let predicate = match_window(
                    sum(arg),
                    scope.map(|symbol| col(classifier_bits_col_name(symbol))),
                )
                .gt(lit(0_i64));
                let mut planner = SymbolPlanner::new(&schema, &[]);
                let plan = planner
                    .plan_symbol(
                        planned_symbol("B", predicate.clone()),
                        &schema,
                        &masks,
                        StaticAnalysis::new(&mask_names),
                        false,
                        &ConfigOptions::default(),
                    )
                    .unwrap();
                if scope == Some("B") {
                    assert_eq!(planner.managed_aggregates.len(), 1);
                } else {
                    assert!(planner.managed_aggregates.is_empty());
                    assert!(matches!(plan.predicate.match_aware(),
                        Some(CandidatePredicate::History { expr, local: None }) if expr == &predicate));
                    // A declined attempt cannot leave holes in canonical IDs.
                    planner
                        .plan_symbol(
                            planned_symbol(
                                "B",
                                match_window(count(lit(1_i64)), None).gt(lit(0_i64)),
                            ),
                            &schema,
                            &masks,
                            StaticAnalysis::new(&mask_names),
                            false,
                            &ConfigOptions::default(),
                        )
                        .unwrap();
                    assert_eq!(planner.managed_aggregates.len(), 1);
                    assert_eq!(planner.managed_aggregates[0].id, 0);
                }
            }
        }
    }

    #[test]
    fn ordinary_cross_symbol_inputs_remain_eligible_for_fast_routes() {
        for data_type in [
            DataType::Int64,
            DataType::Float64,
            DataType::Decimal128(12, 2),
            DataType::Decimal256(50, 2),
        ] {
            let schema = DFSchema::try_from(Schema::new(vec![Field::new(
                "price", data_type, true,
            )]))
            .unwrap();
            for call in [
                sum(col("price")),
                avg(col("price")),
                count(col("price")),
                min(col("price")),
                max(col("price")),
            ] {
                let mut aggregate = managed_aggregate(0, call, "A");
                for scope in [Some("A"), Some("B"), None] {
                    aggregate.symbol = scope.map(str::to_owned);
                    assert!(
                        !aggregate_requires_define_demand(
                            &aggregate, "B", false, &schema
                        ),
                        "{aggregate:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn prepared_and_metadata_navigation_inputs_remain_managed() -> Result<()> {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int32,
            true,
        )]))?;
        let vars = pattern_vars(&["A", "B"]);
        let masks = vars
            .iter()
            .map(|s| (classifier_bits_col_name(s), s.clone()))
            .collect::<BTreeMap<_, _>>();
        let mask_names = masks.keys().cloned().collect();
        for call in [
            sum(lit(0_i64)),
            sum(Expr::Cast(Cast::new(Box::new(col("qty")), DataType::Int64))),
            sum(col("__mr_expr_0")),
            datafusion::functions_aggregate::first_last::first_value(
                col(MatchMetadataColumn::Classifier.as_ref()),
                vec![crate::planning::logical::sequence_sort_expr()],
            ),
            crate::functions::udaf::mr_prev_udaf().call(vec![
                col("__mr_expr_0"),
                lit(0_u64),
                lit(ScalarValue::Null),
                crate::planning::logical::valid_match_row_expr(),
                col(classifier_bits_col_name("A")),
            ]),
        ] {
            let mut planner = SymbolPlanner::new(&schema, &[]);
            planner.bindings.register(lit(0_i64));
            planner.plan_symbol(
                planned_symbol(
                    "B",
                    match_window(call.clone(), Some(col(classifier_bits_col_name("A"))))
                        .is_not_null(),
                ),
                &schema,
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )?;
            assert_eq!(planner.managed_aggregates.len(), 1, "{call}");
        }
        // A generated-looking name without an input binding is not trusted.
        let aggregate = managed_aggregate(0, sum(col("__mr_expr_missing")), "A");
        assert!(aggregate_requires_define_demand(
            &aggregate, "B", false, &schema
        ));
        Ok(())
    }

    #[test]
    fn opaque_and_volatile_udafs_require_define_demand_even_on_their_own_symbol() {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int64,
            false,
        )]))
        .unwrap();
        for volatility in [Volatility::Immutable, Volatility::Volatile] {
            let accumulator: AccumulatorFactoryFunction = Arc::new(|args| {
                datafusion::functions_aggregate::count::count_udaf().accumulator(args)
            });
            let udf = create_udaf(
                "sum",
                vec![DataType::Int64],
                Arc::new(DataType::Int64),
                volatility,
                accumulator,
                Arc::new(vec![DataType::Int64]),
            );
            let aggregate = managed_aggregate(0, udf.call(vec![col("qty")]), "A");
            for symbol in ["A", "B"] {
                assert!(aggregate_requires_define_demand(
                    &aggregate, symbol, false, &schema
                ));
            }
        }
    }

    #[test]
    fn unsupported_distinct_and_non_orderable_extrema_require_define_demand() -> Result<()>
    {
        use crate::functions::udaf::mr_prev_udaf;
        use crate::planning::logical::utils::build_match_aware_schema;
        use crate::planning::logical::valid_match_row_expr;
        use datafusion::arrow::datatypes::{TimeUnit, UnionFields, UnionMode};
        use datafusion::functions_aggregate::{
            average::avg_udaf, count::count_udaf, first_last::first_value,
            stddev::stddev_udaf,
        };
        use datafusion::logical_expr::expr::AggregateFunction;

        let map_type = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", DataType::Int64, true),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        );
        let dict = |values: DataType| {
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(values))
        };
        let ree = |values: DataType| {
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", values, true)),
            )
        };
        let union_type = DataType::Union(
            UnionFields::from_iter([(
                0,
                Arc::new(Field::new("value", DataType::Int64, true)),
            )]),
            UnionMode::Sparse,
        );
        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
            Field::new("x", DataType::Float64, true),
            Field::new("dur", DataType::Duration(TimeUnit::Second), true),
            Field::new("null_col", DataType::Null, true),
            Field::new("map_col", map_type, true),
            Field::new("dict_dur", dict(DataType::Duration(TimeUnit::Second)), true),
            Field::new("dict_dec256", dict(DataType::Decimal256(70, 2)), true),
            Field::new("ree_dur", ree(DataType::Duration(TimeUnit::Second)), true),
            Field::new("ree_dec", ree(DataType::Decimal128(10, 2)), true),
            Field::new("ree_i64", ree(DataType::Int64), true),
            Field::new("union_col", union_type, true),
        ]))?;
        let vars = pattern_vars(&["A", "B"]);
        let masks = vars
            .iter()
            .map(|symbol| (classifier_bits_col_name(symbol), symbol.clone()))
            .collect::<BTreeMap<_, _>>();
        let mask_names = masks.keys().cloned().collect();
        let demand_schema = build_match_aware_schema(&Arc::new(schema.clone()), &vars)?;
        let agg = |udaf, args, distinct| {
            Expr::AggregateFunction(AggregateFunction::new_udf(
                udaf,
                args,
                distinct,
                None,
                vec![],
                None,
            ))
        };
        let avg_call = |name, distinct| agg(avg_udaf(), vec![col(name)], distinct);
        let first_by = |name| first_value(col("x"), vec![col(name).sort(true, false)]);
        let prev_call = |default| {
            mr_prev_udaf().call(vec![
                col("a"),
                lit(0_u64),
                default,
                valid_match_row_expr(),
                col(classifier_bits_col_name("B")),
            ])
        };

        // Direct accumulators that fail at construction (unsupported DISTINCT,
        // unaccepted coerced AVG types, uncastable shift defaults, or unsafe
        // ORDER BY types) stay demanded even on their own symbol.
        for (label, filter_symbol, call, expected_demanded) in [
            (
                "stddev distinct",
                "B",
                agg(stddev_udaf(), vec![col("x")], true),
                true,
            ),
            (
                "multi-arg count distinct",
                "B",
                agg(count_udaf(), vec![col("a"), col("b")], true),
                true,
            ),
            ("avg distinct duration", "B", avg_call("dur", true), true),
            ("avg null", "B", avg_call("null_col", false), true),
            ("avg distinct null", "B", avg_call("null_col", true), true),
            (
                "avg distinct dict duration",
                "B",
                avg_call("dict_dur", true),
                true,
            ),
            ("avg ree duration", "B", avg_call("ree_dur", false), true),
            ("avg ree decimal", "B", avg_call("ree_dec", false), true),
            (
                "mr_prev uncastable default",
                "B",
                prev_call(lit("not_an_int")),
                true,
            ),
            ("first_value order by ree", "B", first_by("ree_i64"), true),
            (
                "first_value order by union",
                "A",
                first_by("union_col"),
                true,
            ),
            ("min map", "B", min(col("map_col")), true),
            ("max map", "B", max(col("map_col")), true),
            (
                "stddev plain",
                "B",
                agg(stddev_udaf(), vec![col("x")], false),
                false,
            ),
            (
                "single-arg count distinct",
                "B",
                agg(count_udaf(), vec![col("a")], true),
                false,
            ),
            ("avg int", "B", avg_call("a", false), false),
            ("avg distinct float", "B", avg_call("x", true), false),
            ("avg duration plain", "B", avg_call("dur", false), false),
            (
                "mr_prev castable default",
                "B",
                prev_call(lit(0_i64)),
                false,
            ),
            ("first_value order by int", "B", first_by("a"), false),
        ] {
            let mut managed = managed_aggregate(0, call.clone(), "B");
            for (scope, only_pattern_symbol) in [
                (Some("B"), false),
                (Some("A"), false),
                (None, false),
                (None, true),
            ] {
                managed.symbol = scope.map(str::to_owned);
                assert_eq!(
                    aggregate_requires_define_demand(
                        &managed,
                        "B",
                        only_pattern_symbol,
                        &demand_schema,
                    ),
                    expected_demanded,
                    "{label}, scope={scope:?}, only_pattern_symbol={only_pattern_symbol}"
                );
            }

            let predicate =
                match_window(call, Some(col(classifier_bits_col_name(filter_symbol))))
                    .is_not_null();
            let mut planner = SymbolPlanner::new(&schema, &[]);
            let plan = planner.plan_symbol(
                planned_symbol("B", predicate.clone()),
                &schema,
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )?;
            if expected_demanded {
                assert!(
                    matches!(
                        plan.predicate.match_aware(),
                        Some(CandidatePredicate::History { expr, local: None })
                            if expr == &predicate
                    ),
                    "{label}: expected Deferred"
                );
                assert!(planner.managed_aggregates.is_empty(), "{label}");
            } else {
                assert_eq!(planner.managed_aggregates.len(), 1, "{label}");
            }
        }

        // Cross-symbol and unscoped MIN/MAX require a non-null orderable scalar type,
        // and wide coerced Decimal256 AVG inputs stay demanded across symbols.
        for (label, call, expected_cross_demanded) in [
            ("min null", min(col("null_col")), true),
            ("max null", max(col("null_col")), true),
            ("min float", min(col("x")), false),
            ("max float", max(col("x")), false),
            ("avg dict decimal256(>52)", avg(col("dict_dec256")), true),
        ] {
            let mut managed = managed_aggregate(0, call.clone(), "A");
            for (scope, expected) in [
                (Some("A"), expected_cross_demanded),
                (None, expected_cross_demanded),
                (Some("B"), false),
            ] {
                managed.symbol = scope.map(str::to_owned);
                assert_eq!(
                    aggregate_requires_define_demand(&managed, "B", false, &schema),
                    expected,
                    "{label}, scope={scope:?}"
                );
            }

            let predicate =
                match_window(call, Some(col(classifier_bits_col_name("A")))).is_null();
            let mut planner = SymbolPlanner::new(&schema, &[]);
            let plan = planner.plan_symbol(
                planned_symbol("B", predicate.clone()),
                &schema,
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )?;
            if expected_cross_demanded {
                assert!(
                    matches!(
                        plan.predicate.match_aware(),
                        Some(CandidatePredicate::History { expr, local: None })
                            if expr == &predicate
                    ),
                    "{label}: expected Deferred"
                );
                assert!(planner.managed_aggregates.is_empty(), "{label}");
            } else {
                assert_eq!(planner.managed_aggregates.len(), 1, "{label}");
            }
        }
        Ok(())
    }

    #[test]
    fn proposed_last_uses_only_the_exact_undecorated_local_input() {
        use datafusion::functions_aggregate::first_last::last_value;
        use datafusion::logical_expr::expr::NullTreatment;

        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int64,
            true,
        )]))
        .unwrap();
        let mut last = managed_aggregate(0, last_value(col("qty"), vec![]), "B");
        let qty = Column::from_name("qty");
        assert_eq!(current_row_last(&last, "B", &schema), Some(&qty));
        assert_eq!(current_row_last(&last, "A", &schema), None);
        last.symbol = None;
        last.func.params.null_treatment = Some(NullTreatment::RespectNulls);
        last.func.params.order_by = vec![crate::planning::logical::sequence_sort_expr()];
        assert_eq!(current_row_last(&last, "B", &schema), Some(&qty));
        let mut decorated = last.clone();
        decorated.func.params.null_treatment = Some(NullTreatment::IgnoreNulls);
        assert!(current_row_last(&decorated, "B", &schema).is_none());
        let mut decorated = last.clone();
        decorated.func.params.order_by = vec![col("qty").sort(false, false)];
        assert!(current_row_last(&decorated, "B", &schema).is_none());
        let mut decorated = last.clone();
        decorated.func.params.filter = Some(Box::new(col("qty").gt(lit(0_i64))));
        assert!(current_row_last(&decorated, "B", &schema).is_none());
        let mut decorated = last.clone();
        decorated.func.params.distinct = true;
        assert!(current_row_last(&decorated, "B", &schema).is_none());
        let mut foreign = last.clone();
        foreign.func.func =
            Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
                name: "last_value",
            }));
        assert!(current_row_last(&foreign, "B", &schema).is_none());
        for arg in [col("__mr_managed_agg_1"), col("qty") / lit(0_i64)] {
            last.func.params.args = vec![arg];
            assert!(current_row_last(&last, "B", &schema).is_none());
        }
    }

    #[test]
    fn proposed_last_preserves_candidate_mode_and_other_symbol_history() {
        use datafusion::functions_aggregate::first_last::last_value;
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int64,
            true,
        )]))
        .unwrap();
        let vars = pattern_vars(&["A", "B"]);
        let masks = vars
            .iter()
            .map(|s| (classifier_bits_col_name(s), s.clone()))
            .collect::<BTreeMap<_, _>>();
        let mask_names = masks.keys().cloned().collect();
        let last = match_window(
            last_value(col("qty"), vec![]),
            Some(col(classifier_bits_col_name("B"))),
        );
        let predicate = last.clone().gt(lit(0_i64));
        let mut planner = SymbolPlanner::new(&schema, &[]);
        let mut plan = |symbol: &str, expr| {
            planner
                .plan_symbol(
                    planned_symbol(symbol, expr),
                    &schema,
                    &masks,
                    StaticAnalysis::new(&mask_names),
                    false,
                    &ConfigOptions::default(),
                )
                .unwrap()
        };
        let cross = plan("A", predicate.clone());
        assert!(
            matches!(cross.predicate.match_aware(), Some(CandidatePredicate::History { expr, local: Some(local) }) if local.expr == col("__mr_managed_agg_0").gt(lit(0_i64)) && expr == &predicate && local.history_columns.contains("__mr_managed_agg_0"))
        );
        let local = plan("B", predicate);
        assert!(
            matches!(local.predicate.match_aware(), Some(CandidatePredicate::Local(expr)) if expr == &col("qty").gt(lit(0_i64)))
        );
        let nested = match_window(sum(last), None).gt(lit(0_i64));
        let history = plan("B", nested.clone());
        assert!(
            matches!(history.predicate.match_aware(), Some(CandidatePredicate::History { expr, local: None }) if expr == &nested)
        );
        assert_eq!(planner.managed_aggregates.len(), 1);
        assert_eq!(planner.managed_aggregates[0].symbol.as_deref(), Some("B"));
    }

    #[test]
    fn declined_symbol_leaves_no_aggregate_ids_or_prepared_inputs() {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Float64,
            false,
        )]))
        .unwrap();
        let vars = pattern_vars(&["A", "B"]);
        let classifiers = vars
            .iter()
            .map(|symbol| (classifier_bits_col_name(symbol), symbol.clone()))
            .collect::<BTreeMap<_, _>>();
        let classifier_columns = classifiers.keys().cloned().collect();
        let mut deferred = count_qty_window(vec![col("__mr_match_number")], None);
        let Expr::WindowFunction(window) = &mut deferred else {
            unreachable!()
        };
        window.params.args = vec![col(MatchMetadataColumn::Classifier.as_ref())];
        let declined_arg = col("qty") + lit(2_f64);
        let declined = match_window(sum(declined_arg.clone()), None)
            .gt(lit(0_i64))
            .and(deferred.gt(lit(0_i64)));
        let accepted_arg = col("qty") + lit(1_f64);
        let accepted = match_window(
            sum(accepted_arg.clone()),
            Some(col(classifier_bits_col_name("B"))),
        );
        let plan_symbol = |planner: &mut SymbolPlanner, name: &str, expr| {
            planner
                .plan_symbol(
                    planned_symbol(name, expr),
                    &schema,
                    &classifiers,
                    StaticAnalysis::new(&classifier_columns),
                    false,
                    &ConfigOptions::default(),
                )
                .unwrap()
        };
        let mut planner = SymbolPlanner::new(&schema, &[]);

        let declined_plan = plan_symbol(&mut planner, "A", declined.clone());
        assert!(
            matches!(declined_plan.predicate.match_aware(), Some(CandidatePredicate::History { expr, local: None }) if expr == &declined)
        );
        assert!(planner.managed_aggregates.is_empty());
        assert!(planner.bindings.column(&declined_arg).is_err());
        assert!(planner.bindings.column(&accepted_arg).is_err());

        let accepted_plan = plan_symbol(&mut planner, "B", accepted.gt(lit(0_i64)));
        assert!(
            matches!(accepted_plan.predicate.match_aware(), Some(CandidatePredicate::Local(expr))
            if expr == &col("__mr_managed_agg_0").gt(lit(0_i64)))
        );
        let [aggregate] = planner.managed_aggregates.as_slice() else {
            panic!("only the accepted symbol may publish an aggregate")
        };
        assert_eq!(aggregate.id, 0);
        assert_eq!(aggregate.symbol.as_deref(), Some("B"));
        assert_eq!(aggregate.func.params.args, [col("__mr_expr_0")]);
        assert_eq!(
            planner.bindings.into_named_exprs(),
            [NamedExpr {
                name: "__mr_expr_0".into(),
                expr: accepted_arg
            }]
        );
    }

    #[test]
    fn shared_cross_define_aggregate_keeps_dependency_and_dense_ids() {
        let shared = managed_aggregate(0, max(col("discount")), "B");
        let mut canonical = vec![shared.clone()];
        let mut extracted = vec![
            ManagedAggregate { id: 1, ..shared },
            managed_aggregate(2, count(col("qty")), "C"),
        ];
        let mut rewritten = col("__mr_managed_agg_1")
            .gt(lit(0_i64))
            .and(col("__mr_managed_agg_2").gt(lit(0_i64)));

        canonicalize_managed_aggregates(&mut rewritten, &mut extracted, &mut canonical)
            .expect("canonicalization succeeds");

        assert_eq!(canonical.len(), 2);
        assert_eq!(
            canonical.iter().map(|agg| agg.id).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(
            extracted.iter().map(|agg| agg.id).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(
            rewritten,
            col("__mr_managed_agg_0")
                .gt(lit(0_i64))
                .and(col("__mr_managed_agg_1").gt(lit(0_i64)))
        );
        assert!(
            extracted
                .iter()
                .any(|agg| agg.symbol.as_deref() == Some("B")),
            "the consumer still sees its cross-symbol dependency"
        );
    }

    #[test]
    fn volatile_managed_aggregates_are_not_shared() {
        let volatile_arg = max(datafusion::functions::math::random().call(vec![]));
        let accumulator: AccumulatorFactoryFunction = Arc::new(|args| {
            datafusion::functions_aggregate::count::count_udaf().accumulator(args)
        });
        let volatile_udaf = Arc::new(create_udaf(
            "volatile_max",
            vec![DataType::Int64],
            Arc::new(DataType::Int64),
            Volatility::Volatile,
            accumulator,
            Arc::new(vec![DataType::Int64]),
        ));
        let Expr::AggregateFunction(mut volatile_func) = max(col("discount")) else {
            panic!("expected aggregate function");
        };
        volatile_func.func = volatile_udaf;

        for aggregate_expr in [volatile_arg, Expr::AggregateFunction(volatile_func)] {
            let first = managed_aggregate(0, aggregate_expr, "B");
            let mut canonical = Vec::new();
            let mut first_extraction = vec![first.clone()];
            let mut first_rewritten = col("__mr_managed_agg_0");
            canonicalize_managed_aggregates(
                &mut first_rewritten,
                &mut first_extraction,
                &mut canonical,
            )
            .expect("first canonicalization succeeds");

            let mut second_extraction = vec![ManagedAggregate { id: 1, ..first }];
            let mut second_rewritten = col("__mr_managed_agg_1");
            canonicalize_managed_aggregates(
                &mut second_rewritten,
                &mut second_extraction,
                &mut canonical,
            )
            .expect("second canonicalization succeeds");

            assert_eq!(canonical.len(), 2);
            assert_eq!(second_extraction[0].id, 1);
            assert_eq!(second_rewritten, col("__mr_managed_agg_1"));
        }
    }

    #[test]
    fn prepare_input_shares_cross_define_max_without_losing_hybrid_dependency() {
        let schema = Arc::new(
            DFSchema::try_from(Schema::new(vec![Field::new(
                "discount",
                DataType::Int64,
                false,
            )]))
            .expect("schema"),
        );
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema,
        });
        let predicate = match_window(
            max(col("discount")),
            Some(col(classifier_bits_col_name("B"))),
        )
        .gt(lit(0_i64));
        let planned_symbols = ["B", "C"]
            .into_iter()
            .map(|name| planned_symbol(name, predicate.clone()))
            .collect();

        let prepared = prepare_input_from_planned_symbols(
            &mut DefaultMatchRecognizePlanningContext::new(),
            input,
            pattern_vars(&["B", "C"]),
            planned_symbols,
            &[],
            &[],
            &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            true,
            false,
        )
        .expect("input preparation succeeds");

        assert_eq!(prepared_aggregates(&prepared).len(), 1);
        assert_eq!(prepared_aggregates(&prepared)[0].id, 0);
        assert_eq!(
            prepared_aggregates(&prepared)[0].symbol.as_deref(),
            Some("B")
        );
        let expected_local = col("__mr_managed_agg_0").gt(lit(0_i64));
        assert!(matches!(
            prepared.symbol_plans[0].predicate.match_aware(),
            Some(CandidatePredicate::Local(local)) if local == &expected_local
        ));
        assert!(matches!(
            prepared.symbol_plans[1].predicate.match_aware(),
            Some(CandidatePredicate::History { local: Some(local), .. })
                if local.expr == expected_local
                    && local.history_columns == BTreeSet::from(["__mr_managed_agg_0".into()])
        ));
    }

    #[test]
    fn placeholder_inference_preserves_aggregate_argument_metadata() -> Result<()> {
        use datafusion::arrow::datatypes::{FieldRef, Metadata};
        use datafusion::functions_aggregate::count::count_udaf;
        use datafusion::logical_expr::function::AccumulatorArgs;
        use datafusion::logical_expr::{Accumulator, AggregateUDFImpl, Signature};

        #[derive(Debug, PartialEq, Eq, Hash)]
        struct TaggedCount;

        impl AggregateUDFImpl for TaggedCount {
            fn name(&self) -> &str {
                "count"
            }

            fn signature(&self) -> &Signature {
                static SIGNATURE: std::sync::LazyLock<Signature> =
                    std::sync::LazyLock::new(|| Signature::any(1, Volatility::Immutable));
                &SIGNATURE
            }

            fn return_type(&self, _: &[DataType]) -> Result<DataType> {
                Ok(DataType::Int64)
            }

            fn return_field(&self, args: &[FieldRef]) -> Result<FieldRef> {
                if !args[0].metadata().contains_key("tag") {
                    return datafusion::common::plan_err!(
                        "count requires a tagged argument"
                    );
                }
                count_udaf().return_field(args)
            }

            fn accumulator(
                &self,
                args: AccumulatorArgs<'_>,
            ) -> Result<Box<dyn Accumulator>> {
                count_udaf().accumulator(args)
            }
        }

        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::try_from(Schema::new(vec![
                Field::new("qty", DataType::Int32, false)
                    .with_metadata(Metadata::new().with("tag", "quantity")),
            ]))?),
        });
        let call = AggregateUDF::new_from_impl(TaggedCount).call(vec![col("qty")]);
        coerce_planned_define_types(
            input.schema(),
            &mut [planned_symbol("A", call.clone().gt(lit(0_i64)))],
        )?;
        let agg = managed_aggregate(0, call, "A");
        let mut projection = vec![];
        append_missing_managed_aggregate_placeholders(
            &mut projection,
            input.schema(),
            &[agg],
        )?;
        assert_eq!(
            projection,
            [lit(ScalarValue::Int64(None)).alias("__mr_managed_agg_0")]
        );
        Ok(())
    }

    #[test]
    fn equal_custom_aggregate_values_with_distinct_implementations_are_not_shared() {
        let Expr::AggregateFunction(mut first_func) = max(col("discount")) else {
            panic!("expected aggregate function");
        };
        first_func.func =
            Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
                name: "max",
            }));
        let mut second_func = first_func.clone();
        second_func.func =
            Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
                name: "max",
            }));
        assert_eq!(first_func, second_func);
        assert!(!Arc::ptr_eq(&first_func.func, &second_func.func));

        let mut canonical = vec![ManagedAggregate {
            id: 0,
            func: first_func,
            symbol: Some("B".into()),
        }];
        let mut extracted = vec![ManagedAggregate {
            id: 1,
            func: second_func,
            symbol: Some("B".into()),
        }];
        let mut rewritten = col("__mr_managed_agg_1");

        canonicalize_managed_aggregates(&mut rewritten, &mut extracted, &mut canonical)
            .expect("canonicalization succeeds");

        assert_eq!(canonical.len(), 2);
        assert_eq!(extracted[0].id, 1);
        assert_eq!(rewritten, col("__mr_managed_agg_1"));
    }

    #[test]
    fn aggregate_projection_requires_safe_arithmetic() {
        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("qty", DataType::Int64, false),
            Field::new("price", DataType::Float64, false),
            Field::new("amount", DataType::Decimal128(12, 2), false),
        ]))
        .expect("schema");

        for op in [
            Operator::Plus,
            Operator::Minus,
            Operator::Multiply,
            Operator::Divide,
            Operator::Modulo,
        ] {
            for (column, value, safe) in [
                ("qty", ScalarValue::Int64(Some(2)), op != Operator::Divide),
                (
                    "qty",
                    ScalarValue::Int64(Some(0)),
                    !matches!(op, Operator::Divide | Operator::Modulo),
                ),
                ("price", ScalarValue::Float64(Some(2.0)), true),
                ("price", ScalarValue::Float64(Some(0.0)), true),
                (
                    "amount",
                    ScalarValue::Decimal128(Some(200), 12, 2),
                    matches!(op, Operator::Plus | Operator::Minus | Operator::Multiply),
                ),
            ] {
                let expr = Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(col(column)),
                    op,
                    Box::new(lit(value)),
                ));

                for (name, aggregate) in [
                    ("sum", sum as fn(Expr) -> Expr),
                    ("avg", avg),
                    ("min", min),
                    ("max", max),
                    ("count", count),
                ] {
                    // SUM covers the common operator proof; one operation checks
                    // each additional built-in's preparation entry point.
                    if name != "sum" && op != Operator::Multiply {
                        continue;
                    }
                    let Expr::AggregateFunction(func) = aggregate(expr.clone()) else {
                        unreachable!()
                    };
                    let mut aggregates = [ManagedAggregate {
                        id: 0,
                        func,
                        symbol: Some("A".into()),
                    }];
                    let mut planner = ExprBindings::new(&schema, []);
                    prepare_aggregate_args(&mut aggregates, &mut planner, &schema);
                    let projections = planner.into_named_exprs();
                    assert_eq!(projections.len(), usize::from(safe), "{expr}");
                    if safe {
                        let expected = if name == "avg" && column == "qty" {
                            Expr::Cast(Cast::new(
                                Box::new(expr.clone()),
                                DataType::Float64,
                            ))
                        } else {
                            expr.clone()
                        };
                        assert_eq!(projections[0].expr, expected);
                        assert_eq!(
                            aggregates[0].func.params.args,
                            [col(&projections[0].name)]
                        );
                    } else {
                        assert_eq!(
                            aggregates[0].func.params.args.as_slice(),
                            std::slice::from_ref(&expr)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn filtered_aggregate_preparation_requires_safe_input_values() {
        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("qty", DataType::Int32, true),
            Field::new("flag", DataType::Boolean, true),
            Field::new("text", DataType::Utf8, true),
        ]))
        .unwrap();
        let cast = || col("text").cast_to(&DataType::Int64, &schema).unwrap();
        let window = Expr::WindowFunction(Box::new(WindowFunction::new(
            WindowFunctionDefinition::AggregateUDF(
                datafusion::functions_aggregate::sum::sum_udaf(),
            ),
            vec![col("qty")],
        )));
        for (label, condition, value, safe) in [
            ("boolean condition", col("flag"), col("qty"), true),
            (
                "comparison condition",
                col("qty").gt_eq(lit(1_i64)),
                col("qty"),
                true,
            ),
            (
                "boolean NULL condition",
                lit(ScalarValue::Boolean(None)),
                col("qty"),
                true,
            ),
            (
                "untyped NULL condition",
                lit(ScalarValue::Null),
                col("qty"),
                false,
            ),
            ("nonboolean condition", col("qty"), col("qty"), false),
            (
                "throwing condition",
                cast().gt(lit(0_i64)),
                col("qty"),
                false,
            ),
            ("throwing value", col("flag"), cast(), false),
            (
                "division value",
                col("flag"),
                col("qty") / lit(0_i64),
                false,
            ),
            ("aggregate value", col("flag"), sum(col("qty")), false),
            ("window value", col("flag"), window, false),
            ("missing value", col("flag"), col("missing"), false),
            (
                "metadata value",
                col("flag"),
                col("__mr_match_number"),
                false,
            ),
            (
                "volatile value",
                col("flag"),
                datafusion::functions::math::random().call(vec![]),
                false,
            ),
        ] {
            let arg = Expr::Case(Case::new(
                None,
                vec![(Box::new(condition), Box::new(value))],
                None,
            ));
            for (expr, widens) in [(sum(arg.clone()), true), (count(arg.clone()), false)]
            {
                // The CASE safety walk is shared by all four functions. COUNT
                // owns every rejection; SUM also checks all safe widening forms
                // and a throwing-value refusal through its separate entry path.
                if widens && !safe && label != "throwing value" {
                    continue;
                }
                let Expr::AggregateFunction(func) = expr else {
                    unreachable!()
                };
                let mut aggregates = [ManagedAggregate {
                    id: 0,
                    func,
                    symbol: Some("A".into()),
                }];
                let mut planner = ExprBindings::new(&schema, []);
                prepare_aggregate_args(&mut aggregates, &mut planner, &schema);
                let projections = planner.into_named_exprs();
                assert_eq!(
                    projections.len(),
                    usize::from(safe),
                    "{label}: {arg}, widens={widens}"
                );
                if safe {
                    let expected = if widens {
                        arg.clone().cast_to(&DataType::Int64, &schema).unwrap()
                    } else {
                        arg.clone()
                    };
                    assert_eq!(projections[0].expr, expected);
                    assert_eq!(
                        aggregates[0].func.params.args,
                        [col(&projections[0].name)]
                    );
                } else {
                    assert_eq!(
                        aggregates[0].func.params.args.as_slice(),
                        std::slice::from_ref(&arg)
                    );
                }
            }
        }
        let case = Expr::Case(Case::new(
            None,
            vec![(Box::new(col("flag")), Box::new(col("text")))],
            None,
        ));
        let cast_case = case.cast_to(&DataType::Int64, &schema).unwrap();
        assert!(!is_safe_input_expr(&cast_case, &schema));
        let case = Expr::Case(Case::new(
            None,
            vec![(Box::new(col("flag")), Box::new(col("qty")))],
            None,
        ));
        for (target, safe) in [(DataType::Int64, true), (DataType::Int16, false)] {
            assert_eq!(
                is_safe_input_expr(
                    &case.clone().cast_to(&target, &schema).unwrap(),
                    &schema
                ),
                safe
            );
        }
    }

    #[test]
    fn aggregate_preparation_preserves_call_identity_and_decorators() {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int32,
            false,
        )]))
        .unwrap();
        let argument = Expr::Case(Case::new(
            None,
            vec![(Box::new(lit(true)), Box::new(col("qty")))],
            None,
        ));
        #[derive(Clone, Copy, Debug)]
        enum Shape {
            Plain,
            Custom,
            Distinct,
            Filter,
            Order,
            IgnoreNulls,
            ExtraArg,
            NoArgs,
        }
        use Shape::*;
        let sum_shapes: &[(Shape, bool)] = &[
            (Plain, true),
            (Custom, false),
            (Distinct, true),
            (Filter, true),
            (Order, true),
            (IgnoreNulls, true),
            (ExtraArg, false),
            (NoArgs, false),
        ];
        let count_shapes: &[(Shape, bool)] = &[
            (Plain, true),
            (Custom, false),
            (Distinct, false),
            (Filter, false),
            (Order, false),
            (IgnoreNulls, false),
            (ExtraArg, false),
            (NoArgs, false),
        ];
        // COUNT covers shared decorator guards; AVG/MIN/MAX check function identity.
        let identity_shapes: &[(Shape, bool)] = &[(Plain, true), (Custom, false)];
        let sum_argument = argument.clone().cast_to(&DataType::Int64, &schema).unwrap();
        let avg_argument = argument
            .clone()
            .cast_to(&DataType::Float64, &schema)
            .unwrap();
        for (expr, name, expected_projection, shapes) in [
            (sum(argument.clone()), "sum", sum_argument, sum_shapes),
            (avg(argument.clone()), "avg", avg_argument, identity_shapes),
            (
                count(argument.clone()),
                "count",
                argument.clone(),
                count_shapes,
            ),
            (
                min(argument.clone()),
                "min",
                argument.clone(),
                identity_shapes,
            ),
            (
                max(argument.clone()),
                "max",
                argument.clone(),
                identity_shapes,
            ),
        ] {
            let Expr::AggregateFunction(builtin) = expr else {
                unreachable!()
            };
            for &(shape, prepares) in shapes {
                let mut func = builtin.clone();
                match shape {
                    Custom => {
                        func.func = Arc::new(AggregateUDF::new_from_impl(
                            SameNameCustomAggregate { name },
                        ))
                    }
                    Distinct => func.params.distinct = true,
                    Filter => {
                        func.params.filter = Some(Box::new(col("qty").is_not_null()))
                    }
                    Order => func.params.order_by = vec![col("qty").sort(true, false)],
                    IgnoreNulls => {
                        func.params.null_treatment = Some(
                            datafusion::logical_expr::expr::NullTreatment::IgnoreNulls,
                        )
                    }
                    ExtraArg => func.params.args.push(argument.clone()),
                    NoArgs => func.params.args.clear(),
                    Plain => {}
                }
                let mut aggregates = [ManagedAggregate {
                    id: 0,
                    func: func.clone(),
                    symbol: Some("A".into()),
                }];
                let mut planner = ExprBindings::new(&schema, []);
                prepare_aggregate_args(&mut aggregates, &mut planner, &schema);
                let projections = planner.into_named_exprs();
                assert_eq!(
                    projections.len(),
                    usize::from(prepares),
                    "{name}, shape={shape:?}"
                );
                if prepares {
                    assert_eq!(
                        aggregates[0].func.params.args,
                        [col(&projections[0].name)]
                    );
                    assert_eq!(projections[0].expr, expected_projection);
                    aggregates[0].func.params.args = func.params.args.clone();
                }
                assert_eq!(aggregates[0].func, func);
            }
        }
    }

    #[test]
    fn window_ordered_only_by_path_id_requires_deferred_evaluation() {
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "qty",
            DataType::Int64,
            true,
        )]))
        .unwrap();
        let Expr::WindowFunction(mut window) = count_qty_window(vec![], None) else {
            unreachable!()
        };
        window.params.order_by =
            vec![col(MatchMetadataColumn::PathId.as_ref()).sort(true, false)];
        let predicate = Expr::WindowFunction(window).gt(lit(0_i64));
        let plan = SymbolPlanner::new(&schema, &[])
            .plan_symbol(
                planned_symbol("A", predicate.clone()),
                &schema,
                &BTreeMap::new(),
                StaticAnalysis::new(&BTreeSet::new()),
                false,
                &ConfigOptions::default(),
            )
            .unwrap();

        assert!(matches!(
            plan.predicate.match_aware(),
            Some(CandidatePredicate::History { expr, local: None }) if expr == &predicate
        ));
    }

    #[test]
    fn managed_window_classification_distinguishes_match_scope_from_plain_rows() {
        let generated = BTreeSet::from(["__mr_classifier_b".into()]);
        for (expression, match_scoped) in [
            (
                count_qty_window(
                    vec![col("__mr_match_number")],
                    Some(col("__mr_classifier_b")),
                )
                .gt(lit(0_i64)),
                true,
            ),
            (count_qty_window(vec![col("part")], None), false),
        ] {
            assert_eq!(
                extract::contains_match_scoped_call(
                    &expression,
                    StaticAnalysis::new(&generated)
                )
                .unwrap(),
                match_scoped
            );
            assert!(!expr_uses_local_match_metadata(&expression));
        }
    }

    #[test]
    fn excluded_is_local_only_outside_match_history_calls() {
        let classifiers = BTreeMap::new();
        let direct = Expr::Not(Box::new(col(MatchMetadataColumn::Excluded.as_ref())));
        assert!(expr_uses_local_match_metadata(&direct));
        assert!(!expr_uses_deferred_match_metadata(&direct, &classifiers));

        let nested = count_qty_window(
            vec![col("__mr_match_number")],
            Some(col(MatchMetadataColumn::Excluded.as_ref())),
        )
        .gt(lit(0_i64));
        assert!(!expr_uses_local_match_metadata(&nested));
        assert!(expr_uses_deferred_match_metadata(&nested, &classifiers));
    }

    #[test]
    fn ordinary_windows_with_public_metadata_require_deferred_evaluation() {
        let classifiers = BTreeMap::new();
        for metadata in [
            MatchMetadataColumn::Classifier,
            MatchMetadataColumn::MatchNumber,
            MatchMetadataColumn::MatchSequenceNumber,
            MatchMetadataColumn::Excluded,
        ] {
            let mut window = count_qty_window(vec![col("input_part")], None);
            let Expr::WindowFunction(call) = &mut window else {
                unreachable!()
            };
            call.params.args = vec![col(metadata.as_ref())];
            assert!(
                expr_uses_deferred_match_metadata(&window, &classifiers),
                "{metadata:?}"
            );
        }
    }

    #[test]
    fn direct_metadata_keeps_the_existing_local_boundary() {
        let classifiers = BTreeMap::new();
        for (metadata, is_local, is_deferred) in [
            (MatchMetadataColumn::Classifier, false, true),
            (MatchMetadataColumn::MatchNumber, true, false),
            (MatchMetadataColumn::MatchSequenceNumber, true, false),
            (MatchMetadataColumn::Excluded, true, false),
        ] {
            let expr = col(metadata.as_ref());
            assert_eq!(expr_uses_local_match_metadata(&expr), is_local);
            assert_eq!(
                expr_uses_deferred_match_metadata(&expr, &classifiers),
                is_deferred
            );
        }

        let classifiers = BTreeMap::from([("__mr_classifier_b".into(), "B".into())]);
        for (name, expected) in [
            ("__mr_classifier_b", true),
            ("__mr_classifier_fake", false),
            (r#""__mr_classifier_B""#, false),
        ] {
            assert_eq!(expr_uses_match_metadata(&col(name), &classifiers), expected);
        }
    }

    #[test]
    fn match_scoped_tautology_retains_managed_evaluation_and_fallible_terms() {
        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("qty", DataType::Int64, true),
            Field::new(
                MatchMetadataColumn::MatchNumber.as_ref(),
                DataType::Int64,
                false,
            ),
        ]))
        .unwrap();
        let sum_zero = Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::AggregateUDF(
                datafusion::functions_aggregate::sum::sum_udaf(),
            ),
            params: WindowFunctionParams {
                args: vec![col("qty") * lit(0_i64)],
                partition_by: vec![col(MatchMetadataColumn::MatchNumber.as_ref())],
                order_by: vec![],
                window_frame: WindowFrame::new_bounds(
                    WindowFrameUnits::Rows,
                    WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                    WindowFrameBound::CurrentRow,
                ),
                filter: None,
                null_treatment: None,
                distinct: false,
            },
        }));
        let masks = BTreeMap::from([(classifier_bits_col_name("A"), "A".into())]);
        let mask_names = masks.keys().cloned().collect();
        let tautology = sum_zero.clone().is_null().or(sum_zero.gt_eq(lit(0_i64)));
        let aggregate_plan = SymbolPlanner::new(&schema, &[])
            .plan_symbol(
                planned_symbol("A", tautology.clone()),
                &schema,
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )
            .unwrap();
        let aggregate_column = col("__mr_managed_agg_0");
        let expected = aggregate_column
            .clone()
            .is_null()
            .or(aggregate_column.gt_eq(lit(0_i64)));
        assert!(matches!(
            aggregate_plan.predicate.match_aware(),
            Some(CandidatePredicate::Local(expr)) if expr == &expected
        ));

        let fallible = (col("qty") / lit(1_i64)).gt(lit(0_i64));
        let local_plan = SymbolPlanner::new(&schema, &[])
            .plan_symbol(
                planned_symbol("A", tautology.and(fallible.clone())),
                &schema,
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )
            .unwrap();
        assert!(matches!(
            local_plan.predicate.match_aware(),
            Some(CandidatePredicate::Local(expr)) if expr == &expected.and(fallible)
        ));
    }

    #[test]
    fn prepare_input_coerces_null_define_predicates_in_match_aware_mode() -> Result<()> {
        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("null_col", DataType::Null, true),
        ]))?);
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::clone(&schema),
        });
        let fallible_case = Expr::Case(Case::new(
            None,
            vec![(
                Box::new((lit(1_i64) / col("id")).gt(lit(0_i64))),
                Box::new(lit(ScalarValue::Null)),
            )],
            None,
        ));
        let agg = match_window(sum(col("id")), Some(col(classifier_bits_col_name("C"))));
        let match_aware_case = Expr::Case(Case::new(
            None,
            vec![(
                Box::new(agg.gt(lit(0_i64))),
                Box::new(lit(ScalarValue::Null)),
            )],
            None,
        ));
        let planned_symbols = vec![
            planned_symbol("A", lit(ScalarValue::Null)),
            planned_symbol("B", fallible_case),
            planned_symbol("C", match_aware_case),
            planned_symbol("D", col("null_col")),
        ];

        let prepared = prepare_input_from_planned_symbols(
            &mut DefaultMatchRecognizePlanningContext::new(),
            input,
            pattern_vars(&["A", "B", "C", "D"]),
            planned_symbols,
            &[],
            &[],
            &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            true,
            false,
        )?;

        assert!(matches!(
            &prepared.symbol_plans[0].predicate,
            SymbolPlanPredicate::Static(Expr::Cast(cast))
                if cast.field.data_type() == &DataType::Boolean
        ));
        assert!(matches!(
            prepared.symbol_plans[1].predicate.match_aware(),
            Some(CandidatePredicate::Local(Expr::Cast(cast)))
                if cast.field.data_type() == &DataType::Boolean
                    && matches!(cast.expr.as_ref(), Expr::Case(_))
        ));
        assert!(matches!(
            prepared.symbol_plans[2].predicate.match_aware(),
            Some(CandidatePredicate::Local(Expr::Cast(cast)))
                if cast.field.data_type() == &DataType::Boolean
                    && matches!(cast.expr.as_ref(), Expr::Case(_))
        ));
        assert!(matches!(
            &prepared.symbol_plans[3].predicate,
            SymbolPlanPredicate::Static(Expr::Cast(cast))
                if cast.field.data_type() == &DataType::Boolean
        ));
        assert_eq!(prepared_aggregates(&prepared).len(), 1);

        for (expr, expected) in [
            (lit(1_i64), "must be Boolean, got Int64"),
            (lit("x"), "must be Boolean, got Utf8"),
        ] {
            let error = coerce_planned_define_types(
                schema.as_ref(),
                &mut [planned_symbol("A", expr)],
            )
            .expect_err("non-Boolean non-Null DEFINE predicate must be rejected");
            assert!(error.to_string().contains(expected), "{error}");
        }
        Ok(())
    }

    #[test]
    fn mixed_type_case_managed_aggregates_probe_coerced_placeholder_and_accumulator()
    -> Result<()> {
        use datafusion::functions_aggregate::first_last::first_value;

        let schema = Arc::new(DFSchema::try_from(Schema::new(vec![
            Field::new("i", DataType::Int64, false),
            Field::new("f", DataType::Float64, false),
            Field::new(
                "arr",
                DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
                true,
            ),
        ]))?);
        let safe_case = Expr::Case(Case::new(
            None,
            vec![(Box::new(col("i").gt(lit(0_i64))), Box::new(col("i")))],
            Some(Box::new(col("f"))),
        ));
        let fallible_case = Expr::Case(Case::new(
            None,
            vec![(
                Box::new((lit(1_i64) / col("i")).gt(lit(0_i64))),
                Box::new(col("i")),
            )],
            Some(Box::new(col("f"))),
        ));
        let first_pred = match_window(
            first_value(safe_case.clone(), vec![]),
            Some(col(classifier_bits_col_name("A"))),
        )
        .gt(lit(0_i64));
        let sum_pred = match_window(
            sum(fallible_case.clone()),
            Some(col(classifier_bits_col_name("B"))),
        )
        .gt(lit(0_i64));

        let prepared = prepare_input_from_planned_symbols(
            &mut DefaultMatchRecognizePlanningContext::new(),
            LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: false,
                schema: Arc::clone(&schema),
            }),
            pattern_vars(&["A", "B"]),
            vec![
                planned_symbol("A", first_pred),
                planned_symbol("B", sum_pred),
            ],
            &[],
            &[],
            &RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            true,
            false,
        )?;

        assert_eq!(prepared.managed_aggregates.len(), 2);
        assert_eq!(
            prepared.prepared_exprs,
            vec![NamedExpr {
                name: "__mr_expr_0".into(),
                expr: safe_case.clone(),
            }]
        );
        assert_eq!(
            prepared.managed_aggregates[0].func.params.args,
            [col("__mr_expr_0")]
        );
        assert_eq!(
            prepared.managed_aggregates[1].func.params.args,
            [fallible_case]
        );
        for (slot, symbol) in [(0, "A"), (1, "B")] {
            assert_eq!(
                prepared
                    .input
                    .schema()
                    .data_type(&Column::from_name(format!("__mr_managed_agg_{slot}")))?,
                &DataType::Float64
            );
            assert!(matches!(
                prepared.symbol_plans[slot].predicate.match_aware(),
                Some(CandidatePredicate::Local(_))
            ));
            assert!(!aggregate_requires_define_demand(
                &prepared.managed_aggregates[slot],
                symbol,
                false,
                prepared.input.schema(),
            ));
        }

        // Uncoercible CASE branches or non-Boolean WHEN must decline managed extraction.
        let masks = BTreeMap::from([(classifier_bits_col_name("A"), "A".into())]);
        let mask_names = masks.keys().cloned().collect();
        let bad_branches = Expr::Case(Case::new(
            None,
            vec![(Box::new(col("i").gt(lit(0_i64))), Box::new(col("i")))],
            Some(Box::new(col("arr"))),
        ));
        let bad_when = Expr::Case(Case::new(
            None,
            vec![(Box::new(col("arr")), Box::new(col("i")))],
            Some(Box::new(col("f"))),
        ));
        for call in [first_value(bad_branches, vec![]), sum(bad_when)] {
            assert!(aggregate_requires_define_demand(
                &managed_aggregate(0, call.clone(), "A"),
                "A",
                true,
                schema.as_ref(),
            ));
            let predicate = match_window(call, Some(col(classifier_bits_col_name("A"))))
                .is_not_null();
            let mut planner = SymbolPlanner::new(schema.as_ref(), &[]);
            let plan = planner.plan_symbol(
                planned_symbol("A", predicate.clone()),
                schema.as_ref(),
                &masks,
                StaticAnalysis::new(&mask_names),
                false,
                &ConfigOptions::default(),
            )?;
            assert!(matches!(
                plan.predicate.match_aware(),
                Some(CandidatePredicate::History { expr, local: None })
                    if expr == &predicate
            ));
            assert!(planner.managed_aggregates.is_empty());
        }

        // `coerce_define_predicate` probes coerced CASE types without mutating valid predicates.
        let null_or_bool = Expr::Case(Case::new(
            None,
            vec![(
                Box::new(col("i").gt(lit(0_i64))),
                Box::new(lit(ScalarValue::Null)),
            )],
            Some(Box::new(lit(true))),
        ));
        let mut valid = [planned_symbol("A", null_or_bool.clone())];
        coerce_planned_define_types(schema.as_ref(), &mut valid)?;
        assert_eq!(valid[0].expr, null_or_bool);

        let error = coerce_planned_define_types(
            schema.as_ref(),
            &mut [planned_symbol("A", safe_case)],
        )
        .expect_err("Float64 CASE DEFINE predicate must be rejected");
        assert!(
            error.to_string().contains("must be Boolean, got Float64"),
            "{error}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod processing_tests {
    use super::*;
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeDefinition,
        MatchRecognizeOutputContract, Pattern, RepetitionQuantifier, RowsPerMatch,
        Symbol,
    };
    use crate::planning::bound_expr_lowering::lower_bound_match_spec;
    use crate::planning::expressions::test_support::bound_binary;
    use crate::planning::logical::BoundMatchSource;
    use crate::planning::source::{BoundMatchSpec, MatchRecognizePlanningCapabilities};
    use crate::planning::{
        BoundMatchAggregateCall, BoundMatchExpr, DefaultMatchRecognizePlanningContext,
        MatchPatternFieldRef,
    };
    use datafusion::common::{Column, ScalarValue};
    use datafusion::logical_expr::{Operator, col};

    #[test]
    fn add_default_defines_sorts_mixed_case_symbols_in_canonical_order() {
        for ([first, second], expected) in
            [(["B", "a"], ["a", "B"]), (["UP", "down"], ["down", "UP"])]
        {
            let pattern_vars = BTreeSet::from([first.to_owned(), second.to_owned()]);
            let mut symbol_plans = vec![SymbolPlan {
                name: first.to_owned(),
                predicate: SymbolPlanPredicate::Static(lit(true)),
            }];
            add_default_defines(&pattern_vars, &mut symbol_plans);
            let names = symbol_plans
                .iter()
                .map(|plan| plan.name.as_str())
                .collect::<Vec<_>>();
            assert_eq!(names, expected);
        }
    }

    #[test]
    fn process_defines_preserves_canonical_mixed_case_symbol_order() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?
            .project(vec![col("column1").alias("v")])?
            .build()?;
        let spec = BoundMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(Pattern::Symbol(Symbol::Named("B".to_owned()))),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Symbol(Symbol::Named("a".to_owned())),
            ]),
            symbols: vec!["B".to_owned(), "a".to_owned()],
            definitions: vec![MatchRecognizeDefinition {
                symbol: "B".to_owned(),
                predicate: bound_binary(
                    BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
                        name: "sum".into(),
                        args: vec![BoundMatchExpr::PatternField(MatchPatternFieldRef {
                            symbol: "B".to_owned(),
                            column: Column::from_name("v"),
                        })],
                        wildcard_symbol: None,
                        distinct: false,
                        filter: None,
                        order_by: vec![],
                        null_treatment: None,
                    }),
                    Operator::Gt,
                    BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
                ),
            }],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        };
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let source = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            spec.clone(),
            MatchRecognizePlanningCapabilities::default(),
        )?;
        assert!(source.requirements().requires_match_aware_defines());
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            &crate::planning::define::requirements_for_lowered(&lowered.spec),
            false,
        )?;
        let processed = process_defines(&mut context, prepared)?;
        let names = processed
            .symbol_plans
            .iter()
            .map(|plan| plan.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(names, ["a", "B"]);

        crate::planning::plan_match_recognize_from_source(&mut context, input, spec)?;
        Ok(())
    }

    #[test]
    fn aggregate_order_by_rejects_source_nesting() -> Result<()> {
        use crate::planning::{BoundMatchExprSort, MatchNavigation};

        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?
            .project(vec![col("column1").alias("v")])?
            .build()?;
        let make_spec = |order_by: Vec<BoundMatchExprSort>| BoundMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".to_owned())),
            symbols: vec!["A".to_owned()],
            definitions: vec![MatchRecognizeDefinition {
                symbol: "A".to_owned(),
                predicate: bound_binary(
                    BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
                        name: "sum".into(),
                        args: vec![BoundMatchExpr::InputColumn(Column::from_name("v"))],
                        wildcard_symbol: None,
                        distinct: false,
                        filter: None,
                        order_by,
                        null_treatment: None,
                    }),
                    Operator::Gt,
                    BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
                ),
            }],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        };

        let lag_window = datafusion::functions_window::lead_lag::lag_udwf().call(vec![
            col("v"),
            lit(1_u64),
            lit(0_i64),
        ]);
        let mut context = DefaultMatchRecognizePlanningContext::new();
        // At the source boundary, both navigation (PREV/FIRST) and native
        // input windows inside aggregate ORDER BY are rejected cleanly.
        let sort_with = |expr| {
            vec![BoundMatchExprSort {
                expr: Box::new(expr),
                asc: false,
                nulls_first: true,
            }]
        };
        for navigation in [
            MatchNavigation::Prev {
                expr: Box::new(BoundMatchExpr::InputColumn(Column::from_name("v"))),
                offset: Some(Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(
                    Some(1),
                )))),
                default: Some(Box::new(BoundMatchExpr::Literal(ScalarValue::Int64(
                    Some(0),
                )))),
            },
            MatchNavigation::First {
                expr: Box::new(BoundMatchExpr::InputColumn(Column::from_name("v"))),
                offset: None,
            },
        ] {
            let err = BoundMatchSource::try_new(
                &mut context,
                input.clone(),
                make_spec(sort_with(BoundMatchExpr::Navigation(navigation))),
                MatchRecognizePlanningCapabilities::default(),
            )
            .expect_err("navigation inside aggregate ORDER BY must be rejected");
            assert!(
                err.to_string().contains(
                    "MATCH_RECOGNIZE source DEFINE aggregates cannot contain navigation"
                ),
                "{err}"
            );
        }
        let err = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            make_spec(sort_with(BoundMatchExpr::InputExpr(lag_window))),
            MatchRecognizePlanningCapabilities::default(),
        )
        .map(|_| ())
        .expect_err("input window inside aggregate ORDER BY must be rejected");
        assert!(
            err.to_string()
                .contains("DEFINE InputExpr cannot contain window expressions"),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn promoted_history_symbol_emits_no_dead_or_duplicate_static_extractions()
    -> Result<()> {
        use crate::core::SymbolEvalMode;
        use crate::planning::expressions::test_support::classifier_window;
        use crate::planning::logical::LoweredMatchSpec;
        use datafusion::functions_aggregate::count::count;

        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64), lit(12.0_f64)]])?
            .project(vec![
                col("column1").alias("v"),
                col("column2").alias("price"),
            ])?
            .build()?;
        let pattern = Pattern::Concat(vec![
            Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("A".to_owned()))),
                RepetitionQuantifier::ZeroOrMore,
            ),
            Pattern::Symbol(Symbol::Named("B".to_owned())),
        ]);
        let assert_single_live_extraction =
            |processed: &ProcessedDefines, expected_expr: &Expr| {
                let b_plan = processed
                    .symbol_plans
                    .iter()
                    .find(|plan| plan.name == "B")
                    .expect("symbol B plan");
                assert_eq!(b_plan.predicate.mode(), SymbolEvalMode::Incremental);
                let b_expr = b_plan.predicate.expressions()[0]
                    .expect("promoted local predicate for B");
                let extractions = &processed.static_extractions;
                assert_eq!(extractions.len(), 1);
                assert_eq!(&extractions[0].expr, expected_expr);
                let referenced: BTreeSet<&str> = b_expr
                    .column_refs()
                    .into_iter()
                    .map(|column| column.name.as_str())
                    .collect();
                assert!(referenced.contains(extractions[0].column_name.as_str()));
                let projected_static: Vec<&str> = processed
                    .input
                    .schema()
                    .fields()
                    .iter()
                    .map(|field| field.name().as_str())
                    .filter(|name| name.starts_with("__mr_static_"))
                    .collect();
                assert_eq!(projected_static, vec![extractions[0].column_name.as_str()]);
            };

        // 1) Repeated conjuncts retain ordinary evaluation after algebraic
        //    simplification was retired. Promotion still produces one live static
        //    extraction rather than separate local and history copies.
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let price_gt_10 = col("price").gt(lit(10.0_f64));
        let count_a = classifier_window(count(lit(1_i64)), "A");
        let lowered_spec = LoweredMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: pattern.clone(),
            symbols: vec!["A".to_owned(), "B".to_owned()],
            definitions: vec![
                MatchRecognizeDefinition {
                    symbol: "A".to_owned(),
                    predicate: col("v").gt(lit(0_i64)),
                },
                MatchRecognizeDefinition {
                    symbol: "B".to_owned(),
                    predicate: price_gt_10
                        .clone()
                        .and(price_gt_10.clone())
                        .and(count_a.gt(lit(0_i64))),
                },
            ],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        };
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            input.clone(),
            &lowered_spec,
            &[],
            &crate::planning::define::requirements_for_lowered(&lowered_spec),
            false,
        )?;
        let processed = process_defines(&mut context, prepared)?;
        assert_single_live_extraction(&processed, &price_gt_10.clone().and(price_gt_10));

        // 2) Full source lowering where current-row LAST_VALUE(B.price) exposes a
        //    wider static prefix in local.expr than in History.expr before promotion.
        let bound_spec = BoundMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern,
            symbols: vec!["A".to_owned(), "B".to_owned()],
            definitions: vec![
                MatchRecognizeDefinition {
                    symbol: "A".to_owned(),
                    predicate: BoundMatchExpr::InputExpr(col("v").gt(lit(0_i64))),
                },
                MatchRecognizeDefinition {
                    symbol: "B".to_owned(),
                    predicate: bound_binary(
                        bound_binary(
                            BoundMatchExpr::InputExpr(col("price").gt(lit(5.0_f64))),
                            Operator::And,
                            bound_binary(
                                BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
                                    name: "last_value".into(),
                                    args: vec![BoundMatchExpr::PatternField(
                                        MatchPatternFieldRef {
                                            symbol: "B".to_owned(),
                                            column: Column::from_name("price"),
                                        },
                                    )],
                                    wildcard_symbol: None,
                                    distinct: false,
                                    filter: None,
                                    order_by: vec![],
                                    null_treatment: None,
                                }),
                                Operator::Gt,
                                BoundMatchExpr::Literal(ScalarValue::Float64(Some(10.0))),
                            ),
                        ),
                        Operator::And,
                        bound_binary(
                            BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
                                name: "count".into(),
                                args: vec![],
                                wildcard_symbol: Some("A".to_owned()),
                                distinct: false,
                                filter: None,
                                order_by: vec![],
                                null_treatment: None,
                            }),
                            Operator::Gt,
                            BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
                        ),
                    ),
                },
            ],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        };
        let source = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            bound_spec.clone(),
            MatchRecognizePlanningCapabilities::default(),
        )?;
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            &crate::planning::define::requirements_for_lowered(&lowered.spec),
            false,
        )?;
        let processed = process_defines(&mut context, prepared)?;
        let expected_combined = col("price")
            .gt(lit(5.0_f64))
            .and(col("price").gt(lit(10.0_f64)));
        assert_single_live_extraction(&processed, &expected_combined);
        crate::planning::plan_match_recognize_from_source(
            &mut context,
            input,
            bound_spec,
        )?;
        Ok(())
    }
}

#[cfg(all(test, feature = "sql"))]
mod aggregate_demand_tests {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::{Result, ScalarValue};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::{Volatility, create_udf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn unreached_defines_do_not_evaluate_aggregate_arguments() -> Result<()> {
        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        for (values, pattern, define_a, expected) in [
            ("(0, 0)", "A B?", "id = 0", 1),
            ("(0, 0), (1, 2)", "A B", "COUNT(A.*) > 1", 0),
        ] {
            for argument in [
                "1 / A.x",
                "1 / x",
                "CAST(CAST(A.x AS VARCHAR) || 'bad' AS BIGINT)",
            ] {
                let query = format!(
                    "WITH t(id, x) AS (VALUES {values})
                     SELECT id FROM t MATCH_RECOGNIZE (
                         ORDER BY id ALL ROWS PER MATCH PATTERN ({pattern})
                         DEFINE A AS {define_a}, B AS SUM({argument}) > 0)"
                );
                let batches = ctx.sql(&query).await?.collect().await?;
                assert_eq!(
                    batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                    expected,
                    "{query}"
                );
            }
        }
        // Demand still reports the original failure when B is reached.
        let error = ctx
            .sql(
                "WITH t(id, x) AS (VALUES (0, 0), (1, 2))
                 SELECT id FROM t MATCH_RECOGNIZE (
                     ORDER BY id ALL ROWS PER MATCH PATTERN (A B)
                     DEFINE A AS id = 0, B AS SUM(1 / A.x) > 0)",
            )
            .await?
            .collect()
            .await
            .expect_err("B must evaluate the division when reached");
        assert!(
            error.to_string().to_lowercase().contains("divide"),
            "{error}"
        );

        let batches = ctx
            .sql(
                "WITH t(id, x) AS (VALUES (0, 0))
             SELECT id FROM t MATCH_RECOGNIZE (
                 ORDER BY id ALL ROWS PER MATCH PATTERN (A)
                 DEFINE A AS id = 1 AND SUM(1 / A.x) > 0)",
            )
            .await?
            .collect()
            .await?;
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            0
        );
        Ok(())
    }

    #[tokio::test]
    async fn unreached_defines_do_not_call_volatile_aggregate_arguments() -> Result<()> {
        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        let calls = Arc::new(AtomicUsize::new(0));
        let udf_calls = Arc::clone(&calls);
        ctx.register_udf(create_udf(
            "volatile_probe",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Volatile,
            Arc::new(move |args| {
                udf_calls.fetch_add(1, Ordering::SeqCst);
                Ok(args[0].clone())
            }),
        ));
        for argument in ["A.x", "x"] {
            let query = format!(
                "WITH t(id, x) AS (VALUES (0, CAST(0 AS BIGINT)))
                 SELECT id FROM t MATCH_RECOGNIZE (
                     ORDER BY id ALL ROWS PER MATCH PATTERN (A B?)
                     DEFINE A AS id = 0, B AS SUM(volatile_probe({argument})) > 0)"
            );
            let batches = ctx.sql(&query).await?.collect().await?;
            assert_eq!(
                batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                1
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0, "{query}");
            assert_eq!(
                ScalarValue::try_from_array(batches[0].column(0), 0)?,
                ScalarValue::Int64(Some(0))
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn mixed_type_case_inside_managed_aggregates_executes_cleanly() -> Result<()> {
        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )?;
        for (query, expected_rows) in [
            (
                "WITH t(id, i, f) AS (VALUES
                     (1, CAST(0 AS BIGINT), CAST(1.5 AS DOUBLE)),
                     (2, CAST(2 AS BIGINT), CAST(0.5 AS DOUBLE)))
                 SELECT id FROM t MATCH_RECOGNIZE (
                     ORDER BY id ALL ROWS PER MATCH PATTERN (A+)
                     DEFINE A AS FIRST(CASE WHEN i > 0 THEN i ELSE f END) > 0)",
                2,
            ),
            (
                "WITH t(id, i, f) AS (VALUES
                     (1, CAST(2 AS BIGINT), CAST(0.5 AS DOUBLE)),
                     (2, CAST(1 AS BIGINT), CAST(1.5 AS DOUBLE)))
                 SELECT id FROM t MATCH_RECOGNIZE (
                     ORDER BY id ALL ROWS PER MATCH PATTERN (A+)
                     DEFINE A AS SUM(CASE WHEN 1 / i > 0 THEN i ELSE f END) > 0)",
                2,
            ),
            (
                "WITH t(id, i, f) AS (VALUES
                     (1, CAST(0 AS BIGINT), CAST(1.5 AS DOUBLE)))
                 SELECT id FROM t MATCH_RECOGNIZE (
                     ORDER BY id ALL ROWS PER MATCH PATTERN (A)
                     DEFINE A AS id = 2 AND SUM(CASE WHEN 1 / i > 0 THEN i ELSE f END) > 0)",
                0,
            ),
        ] {
            let batches = ctx.sql(query).await?.collect().await?;
            assert_eq!(
                batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                expected_rows,
                "{query}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod anchor_tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::{
        col,
        expr::{NullTreatment, WindowFunction},
        lit,
    };

    fn anchor(value: Expr, last: bool) -> Expr {
        Expr::WindowFunction(Box::new(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(if last {
                crate::functions::udwf::mr_last_udwf()
            } else {
                crate::functions::udwf::mr_first_udwf()
            }),
            params: crate::planning::bound_expr_lowering::canonical_define_navigation_window_params(
                &[],
                vec![value, col("__mr_classifier_A")],
            ),
        }))
    }

    #[test]
    fn preserves_anchor_scope_operand_order_and_null_policy() -> Result<()> {
        let options = ConfigOptions::default();
        let schema = DFSchema::try_from(Schema::new(vec![Field::new(
            "price",
            DataType::Float64,
            true,
        )]))?;
        for last in [false, true] {
            let value = col("price");
            for (expr, expected) in [
                (
                    anchor(value.clone(), last) * lit(1.05_f64),
                    anchor(value.clone() * lit(1.05_f64), last),
                ),
                (
                    lit(2_f64) - anchor(value.clone(), last),
                    anchor(lit(2_f64) - value.clone(), last),
                ),
            ] {
                assert_eq!(
                    prepare_anchor_arithmetic(expr, &schema, &options)?,
                    expected
                );
            }
            let mut ignored = anchor(value, last);
            let Expr::WindowFunction(window) = &mut ignored else {
                unreachable!()
            };
            window.params.null_treatment = Some(NullTreatment::IgnoreNulls);
            let expr = ignored * lit(1.05_f64);
            assert_eq!(
                prepare_anchor_arithmetic(expr.clone(), &schema, &options)?,
                expr
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_fallible_arithmetic_and_admits_bounded_decimal_arithmetic() -> Result<()> {
        let options = ConfigOptions::default();
        let schema = DFSchema::empty();
        let decimal =
            |precision, value| lit(ScalarValue::Decimal128(Some(value), precision, 2));
        for expr in [
            anchor(lit(i64::MAX), false) + lit(1_u64),
            anchor(decimal(38, 1), false) + decimal(38, 1),
            anchor(decimal(20, 1), false) * decimal(19, 1),
            anchor(lit(1_f64), false) / lit(0_f64),
        ] {
            assert_eq!(
                prepare_anchor_arithmetic(expr.clone(), &schema, &options)?,
                expr
            );
        }
        let value = decimal(15, 1);
        let amount = decimal(15, 2);
        for op in [Operator::Plus, Operator::Minus, Operator::Multiply] {
            let binary = |left, right| {
                Expr::BinaryExpr(BinaryExpr::new(Box::new(left), op, Box::new(right)))
            };
            assert_eq!(
                prepare_anchor_arithmetic(
                    binary(anchor(value.clone(), false), amount.clone()),
                    &schema,
                    &options
                )?,
                anchor(binary(value.clone(), amount.clone()), false)
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod payload_tests {
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeDefinition,
        MatchRecognizeOutputContract, Pattern, RowsPerMatch, Symbol,
    };
    use crate::planning::DefaultMatchRecognizePlanningContext;
    use crate::planning::define::preparation::{
        prepare_input_from_logical_spec, process_defines,
    };
    use crate::planning::define::requirements_for_lowered;
    use crate::planning::logical::LoweredMatchSpec;
    use crate::planning::phases::SymbolPlanPredicate;
    use datafusion::common::Result;
    use datafusion::logical_expr::{LogicalPlanBuilder, col, lit};

    #[test]
    fn static_phases_have_no_match_aware_payload() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i64)]])?.build()?;
        let spec = LoweredMatchSpec {
            partition_by: vec![],
            order_by: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".into())),
            symbols: vec!["A".into()],
            definitions: vec![MatchRecognizeDefinition {
                symbol: "A".into(),
                predicate: col("column1").gt(lit(0_i64)),
            }],
            measures: vec![],
            output: MatchRecognizeOutputContract::Derived,
        };
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let requirements = requirements_for_lowered(&spec);
        let prepared = prepare_input_from_logical_spec(
            &mut context,
            input,
            &spec,
            &[],
            &requirements,
            false,
        )?;
        assert!(prepared.managed_aggregates.is_empty());
        let processed = process_defines(&mut context, prepared)?;
        assert!(processed.managed_aggregates.is_empty());
        assert!(processed.static_extractions.is_empty());
        assert!(matches!(
            processed.symbol_plans[0].predicate,
            SymbolPlanPredicate::Static(_)
        ));
        Ok(())
    }
}
