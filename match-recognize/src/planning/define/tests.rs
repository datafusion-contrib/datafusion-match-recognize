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
use crate::core::{
    AfterMatchSkip, EmptyMatchesMode, MatchRecognizeDefinition,
    MatchRecognizeOutputContract, MatchRecognizeOutputSpec, Pattern, RowsPerMatch,
    Symbol, symbol_col_name,
};
use crate::planning::BoundMatchExpr;
use crate::planning::bound_expr_lowering::lower_bound_match_spec;
use crate::planning::expressions::test_support::bound_binary;
use crate::planning::logical::{
    LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput, MatchRecognize,
};
use crate::planning::{
    BoundMatchAggregateCall, DefaultMatchRecognizePlanningContext, MatchMetadataFunction,
    MatchNavigation, MatchPatternFieldRef,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Column, ScalarValue};
use datafusion::logical_expr::ExprSchemable;
use datafusion::logical_expr::{LogicalPlanBuilder, Operator, col, lit};

fn input() -> Result<LogicalPlan> {
    LogicalPlanBuilder::values(vec![
        vec![lit(1_i64)],
        vec![lit(2_i64)],
        vec![lit(3_i64)],
    ])?
    .project(vec![col("column1").alias("v")])?
    .build()
}
fn spec(predicate: BoundMatchExpr) -> BoundMatchSpec {
    BoundMatchSpec {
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
    }
}
fn compare(value: BoundMatchExpr) -> BoundMatchExpr {
    bound_binary(
        value,
        Operator::Gt,
        BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
    )
}
fn field(symbol: &str) -> BoundMatchExpr {
    BoundMatchExpr::PatternField(MatchPatternFieldRef {
        symbol: symbol.to_owned(),
        column: Column::from_name("v"),
    })
}
fn requirements(predicate: BoundMatchExpr) -> Result<MatchRecognizeRequirements> {
    analyze_match_recognize_requirements(
        &mut DefaultMatchRecognizePlanningContext::new(),
        &input()?,
        &spec(predicate),
        MatchRecognizePlanningCapabilities::default(),
    )
}

#[test]
fn admission_uses_normalized_dependencies_and_not_syntax() -> Result<()> {
    let count_predicate = compare(BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
        name: "count".into(),
        args: vec![],
        wildcard_symbol: Some("A".into()),
        distinct: false,
        filter: None,
        order_by: vec![],
        null_treatment: None,
    }));
    // Count bounds no longer participate in semantic admission.
    assert!(requirements(count_predicate.clone())?.requires_match_aware_defines());
    crate::planning::plan_match_recognize_from_source(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input()?,
        spec(count_predicate),
    )?;
    for predicate in [
        BoundMatchExpr::InputExpr(col("v").gt(lit(0_i64))),
        compare(field("A")),
        compare(BoundMatchExpr::Navigation(MatchNavigation::Last {
            expr: Box::new(field("A")),
            offset: None,
        })),
        compare(BoundMatchExpr::Navigation(MatchNavigation::Prev {
            expr: Box::new(field("A")),
            offset: None,
            default: None,
        })),
        bound_binary(
            BoundMatchExpr::Metadata(MatchMetadataFunction::Classifier),
            Operator::Eq,
            BoundMatchExpr::Literal(ScalarValue::Utf8(Some("A".into()))),
        ),
    ] {
        assert!(
            !requirements(predicate.clone())?.requires_match_aware_defines(),
            "{predicate:?}"
        );
        crate::planning::plan_match_recognize_from_source(
            &mut DefaultMatchRecognizePlanningContext::new(),
            input()?,
            spec(predicate),
        )?;
    }
    Ok(())
}

#[test]
fn input_windows_in_define_require_scalar_role() -> Result<()> {
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::logical_expr::WindowFunctionDefinition;
    use datafusion::logical_expr::expr::WindowFunction;

    let window =
        BoundMatchExpr::InputExpr(Expr::WindowFunction(Box::new(WindowFunction::new(
            WindowFunctionDefinition::AggregateUDF(sum_udaf()),
            vec![col("v")],
        ))));
    assert!(!requirements(compare(window.clone()))?.requires_match_aware_defines());

    let navigation = BoundMatchExpr::Navigation(MatchNavigation::Last {
        expr: Box::new(window),
        offset: None,
    });
    let error = requirements(compare(navigation)).expect_err(
        "a native input window inside match navigation must fail during source planning",
    );
    assert!(
        error
            .to_string()
            .contains("DEFINE InputExpr cannot contain window expressions"),
        "{error}"
    );
    Ok(())
}

#[test]
fn dotted_input_alias_remains_static_in_complete_planning() -> Result<()> {
    use datafusion::common::TableReference;

    // Construct the literal identifier directly: parsing "src.A" as a multipart
    // table reference would hide the difference this regression exercises.
    let input = LogicalPlanBuilder::from(input()?)
        .alias(TableReference::bare("src.A"))?
        .build()?;
    let request = spec(BoundMatchExpr::InputExpr(col("v").gt(lit(0_i64))));
    let requirements = analyze_match_recognize_requirements(
        &mut DefaultMatchRecognizePlanningContext::new(),
        &input,
        &request,
        MatchRecognizePlanningCapabilities::default(),
    )?;
    assert!(!requirements.requires_match_aware_defines());
    crate::planning::plan_match_recognize_from_source(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input,
        request,
    )?;
    Ok(())
}

#[test]
fn candidate_metadata_requires_match_aware_evaluation_even_without_history() -> Result<()>
{
    for metadata in [
        MatchMetadataFunction::MatchNumber,
        MatchMetadataFunction::MatchSequenceNumber,
        MatchMetadataFunction::Excluded,
    ] {
        let excluded = metadata == MatchMetadataFunction::Excluded;
        let predicate = if excluded {
            BoundMatchExpr::Metadata(metadata)
        } else {
            compare(BoundMatchExpr::Metadata(metadata))
        };
        let mut request = spec(predicate);
        if excluded {
            // A symbol name does not determine exclusion: the same symbol is
            // used on both sides of the exclusion boundary in this pattern.
            request.pattern = Pattern::Alternation(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Exclude(Symbol::Named("A".into())),
            ]);
        }
        let requirement = analyze_match_recognize_requirements(
            &mut DefaultMatchRecognizePlanningContext::new(),
            &input()?,
            &request,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        assert!(requirement.requires_match_aware_defines());
        assert_eq!(requirement.definitions()[0].symbol(), "A");
        crate::planning::plan_match_recognize_from_source(
            &mut DefaultMatchRecognizePlanningContext::new(),
            input()?,
            request,
        )?;
    }
    Ok(())
}

#[test]
fn deterministic_row_casts_need_no_match_aware_state() -> Result<()> {
    let ordinary = BoundMatchExpr::InputExpr(
        col("v")
            .cast_to(&DataType::Int8, input()?.schema())?
            .gt(lit(0_i64)),
    );
    assert!(!requirements(ordinary)?.requires_match_aware_defines());
    let candidate = compare(BoundMatchExpr::Cast {
        expr: Box::new(field("A")),
        data_type: DataType::Int8,
    });
    assert!(!requirements(candidate)?.requires_match_aware_defines());
    Ok(())
}

#[tokio::test]
async fn volatile_define_occurrences_are_absent_from_the_input_projection() -> Result<()>
{
    assert_volatile_input_occurrences(None).await
}

#[tokio::test]
async fn identical_volatile_boolean_operands_belong_to_the_matcher() -> Result<()> {
    for operator in [Operator::And, Operator::Or] {
        assert_volatile_input_occurrences(Some(operator)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn custom_volatile_calls_stay_in_candidate_predicates() -> Result<()> {
    use crate::core::SymbolEvalMode;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::{Volatility, create_udf};
    use datafusion::prelude::SessionContext;
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let udf = create_udf(
        "custom_volatile",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(|_| datafusion::common::exec_err!("custom volatile call ran eagerly")),
    );
    let call = BoundMatchExpr::InputExpr(udf.call(vec![col("v")]));
    let window_input = create_udf(
        "observe_window_input",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(|args| Ok(args[0].clone())),
    );
    let previous = BoundMatchExpr::Navigation(MatchNavigation::Prev {
        expr: Box::new(BoundMatchExpr::InputExpr(window_input.call(vec![col("v")]))),
        offset: None,
        default: None,
    });
    let predicate = |count_symbol: &str| {
        let count = BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
            name: "count".into(),
            args: vec![],
            wildcard_symbol: Some(count_symbol.into()),
            distinct: false,
            filter: None,
            order_by: vec![],
            null_treatment: None,
        });
        let comparison = |limit| {
            let threshold = BoundMatchExpr::Literal(ScalarValue::Int64(Some(limit)));
            bound_binary(
                call.clone(),
                Operator::Eq,
                bound_binary(count.clone(), Operator::LtEq, threshold),
            )
        };
        bound_binary(
            bound_binary(comparison(1), Operator::And, comparison(2)),
            Operator::And,
            bound_binary(previous.clone(), Operator::Eq, previous.clone()),
        )
    };

    // Same-symbol counts produce one Incremental predicate per symbol. Crossed
    // counts leave a local and Deferred expression for each Hybrid predicate.
    for (count_for_a, count_for_b, mode, expression_count) in [
        ("A", "B", SymbolEvalMode::Incremental, 1),
        ("B", "A", SymbolEvalMode::Hybrid, 2),
    ] {
        let input = input()?;
        let mut source = spec(predicate(count_for_a));
        source.pattern = Pattern::Alternation(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::Named("B".into())),
        ]);
        source.symbols.push("B".into());
        source.definitions.push(MatchRecognizeDefinition {
            symbol: "B".into(),
            predicate: predicate(count_for_b),
        });
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let source = BoundMatchSource::try_new(
            &mut context,
            input.clone(),
            source,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        let prepared = preparation::prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            source.requirements(),
            false,
        )?;
        let window_names = prepared
            .prepared_exprs
            .iter()
            .filter(|item| matches!(item.expr, Expr::WindowFunction(_)))
            .map(|item| item.name.as_str())
            .collect::<BTreeSet<_>>();
        assert_eq!(window_names.len(), 4, "{mode:?}");
        let mut symbol_windows = BTreeSet::new();
        for plan in &prepared.symbol_plans {
            let mut forms =
                plan.predicate
                    .expressions()
                    .into_iter()
                    .flatten()
                    .map(|expr| {
                        expr.column_refs()
                            .into_iter()
                            .map(|column| column.name.as_str())
                            .filter(|name| window_names.contains(name))
                            .collect::<BTreeSet<_>>()
                    });
            let local = forms.next().expect("candidate has a local predicate");
            assert_eq!(local.len(), 2, "{}", plan.name);
            for deferred in forms {
                assert_eq!(local, deferred, "{}", plan.name);
            }
            assert!(symbol_windows.is_disjoint(&local), "{}", plan.name);
            symbol_windows.extend(local);
        }
        assert_eq!(symbol_windows, window_names, "{mode:?}");
        let prepared = preparation::process_defines(&mut context, prepared)?;
        assert_eq!(prepared.symbol_plans.len(), 2);
        for plan in &prepared.symbol_plans {
            assert_eq!(plan.predicate.mode(), mode, "{}", plan.name);
            let expressions = plan.predicate.expressions();
            assert_eq!(expressions.iter().flatten().count(), expression_count);
            for expr in expressions.into_iter().flatten() {
                let mut calls = 0;
                expr.apply(|node| {
                    if matches!(node, Expr::ScalarFunction(function) if function.func.as_ref() == &udf)
                    {
                        calls += 1;
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
                assert_eq!(calls, 2, "{}: {expr}", plan.name);
            }
        }
        // Any eager candidate scalar call would fail the input projection.
        let batches = SessionContext::new()
            .execute_logical_plan(prepared.input)
            .await?
            .collect()
            .await?;
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            3
        );
    }
    Ok(())
}

async fn assert_volatile_input_occurrences(
    single_definition_operator: Option<Operator>,
) -> Result<()> {
    use datafusion::logical_expr::{Volatility, create_udf};
    use datafusion::prelude::{SessionConfig, SessionContext};
    use std::sync::Arc;

    let udf = create_udf(
        "observed_volatile",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(|_| datafusion::common::exec_err!("volatile DEFINE ran eagerly")),
    );
    for batch_size in [1, 2] {
        let predicate = BoundMatchExpr::InputExpr(udf.call(vec![col("v")]));
        let input = input()?;
        let mut source = spec(predicate.clone());
        if let Some(operator) = single_definition_operator {
            source.definitions[0].predicate =
                bound_binary(predicate.clone(), operator, predicate);
        } else {
            source.pattern = Pattern::Alternation(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::Named("B".into())),
            ]);
            source.symbols.push("B".into());
            source.definitions.push(MatchRecognizeDefinition {
                symbol: "B".into(),
                predicate,
            });
        }
        let source = BoundMatchSource::try_new(
            &mut DefaultMatchRecognizePlanningContext::new(),
            input.clone(),
            source,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        let mut context = DefaultMatchRecognizePlanningContext::new();
        let lowered =
            lower_bound_match_spec(&mut context, &input, source.canonical_spec())?;
        assert!(!source.requirements().requires_match_aware_defines());
        let prepared = preparation::prepare_input_from_logical_spec(
            &mut context,
            lowered.input,
            &lowered.spec,
            &[],
            source.requirements(),
            false,
        )?;
        let prepared = preparation::process_defines(&mut context, prepared)?;
        let output = SessionContext::new_with_config(
            SessionConfig::new().with_batch_size(batch_size),
        )
        .execute_logical_plan(prepared.input)
        .await?
        .collect()
        .await?;
        assert_eq!(
            output.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            3
        );
        let mut occurrences = 0;
        for plan in prepared.symbol_plans {
            let crate::planning::phases::SymbolPlanPredicate::Demanded(expr) =
                plan.predicate
            else {
                panic!("volatile DEFINE must stay with the matcher");
            };
            use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
            expr.apply(|node| {
                if matches!(node, Expr::ScalarFunction(f) if f.func.as_ref() == &udf) {
                    occurrences += 1;
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        assert_eq!(occurrences, 2);
    }
    Ok(())
}

fn static_program(expression: Expr) -> LogicalMatchProgramInput {
    LogicalMatchProgramInput {
        partition_by: vec![],
        order_by: vec![],
        after_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Symbol(Symbol::Named("A".into())),
        symbols: vec![LogicalSymbolInput::static_("A", expression)],
        match_aware: crate::planning::logical::ExecutableMatchProgramInput::new(
            vec![],
            vec![],
        ),
        output: LogicalMatchOutput::rows(
            RowsPerMatch::OneRow,
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        ),
        symbol_relationships: Default::default(),
    }
}

#[test]
fn low_level_static_tag_cannot_smuggle_candidate_state_or_missing_bindings() -> Result<()>
{
    let child = LogicalPlanBuilder::from(input()?)
        .project(vec![lit(true).alias(symbol_col_name("A"))])?
        .build()?;
    for expression in [
        col("__mr_match_number").gt(lit(0_i64)),
        col("__mr_managed_agg_0").gt(lit(0_i64)),
        crate::functions::udf::match_number()
            .call(vec![])
            .gt(lit(0_u64)),
        crate::functions::udf::match_sequence_number()
            .call(vec![])
            .gt(lit(0_u64)),
        crate::functions::udf::classifier()
            .call(vec![])
            .eq(lit("A")),
        crate::functions::udf::excluded().call(vec![]),
    ] {
        let error = MatchRecognize::try_new(child.clone(), static_program(expression))
            .unwrap_err()
            .to_string();
        assert!(error.contains("match-aware DEFINE"), "{error}");
        assert!(error.contains("supplied as static input"), "{error}");
        assert!(
            error.contains("plan_match_recognize_from_source"),
            "{error}"
        );
        assert!(
            error.contains("match-aware 'LogicalSymbolInput'"),
            "{error}"
        );
    }
    assert!(MatchRecognize::try_new(input()?, static_program(lit(true))).is_err());
    assert!(MatchRecognize::try_new(child.clone(), static_program(lit(1_i64))).is_err());
    MatchRecognize::try_new(child, static_program(lit(true)))?;
    Ok(())
}

#[test]
fn low_level_static_tag_rejects_raw_navigation_windows() -> Result<()> {
    use crate::functions::udaf::{mr_next_udaf, mr_prev_udaf};
    use crate::functions::udwf::{
        mr_first_udwf, mr_last_udwf, mr_next_udwf, mr_prev_udwf,
    };
    use datafusion::functions_aggregate::first_last::{
        first_value_udaf, last_value_udaf,
    };
    use datafusion::functions_window::lead_lag::lag_udwf;
    use datafusion::logical_expr::{WindowFunctionDefinition, expr::WindowFunction};

    let patterns = BTreeSet::from(["A".into()]);
    let generated = BTreeSet::new();
    let analysis = StaticAnalysis::new(&generated);
    let child = LogicalPlanBuilder::from(input()?)
        .project(vec![lit(true).alias(symbol_col_name("A"))])?
        .build()?;

    for (fun, args) in [
        (
            WindowFunctionDefinition::WindowUDF(mr_first_udwf()),
            vec![col("v")],
        ),
        (
            WindowFunctionDefinition::WindowUDF(mr_last_udwf()),
            vec![col("v")],
        ),
        (
            WindowFunctionDefinition::WindowUDF(mr_prev_udwf()),
            vec![col("v"), lit(1_i64), lit(0_i64)],
        ),
        (
            WindowFunctionDefinition::WindowUDF(mr_next_udwf()),
            vec![col("v"), lit(1_i64), lit(0_i64)],
        ),
        (
            WindowFunctionDefinition::AggregateUDF(mr_prev_udaf()),
            vec![col("v"), lit(1_i64), lit(0_i64), lit(true), lit(true)],
        ),
        (
            WindowFunctionDefinition::AggregateUDF(mr_next_udaf()),
            vec![col("v"), lit(1_i64), lit(0_i64), lit(true), lit(true)],
        ),
    ] {
        let name = fun.name().to_owned();
        let window = WindowFunction::new(fun, args);
        assert!(is_match_scoped_window(&window, analysis), "{name}");
        let expression = Expr::WindowFunction(Box::new(window)).gt(lit(0_i64));
        assert!(!is_static(&expression, analysis), "{name}");
        let error = MatchRecognize::try_new(child.clone(), static_program(expression))
            .unwrap_err()
            .to_string();
        assert!(error.contains("match-aware DEFINE"), "{name}: {error}");
        assert!(
            error.contains("supplied as static input"),
            "{name}: {error}"
        );
    }

    for (fun, args) in [
        (
            WindowFunctionDefinition::WindowUDF(lag_udwf()),
            vec![col("v"), lit(1_i64), lit(0_i64)],
        ),
        (
            WindowFunctionDefinition::AggregateUDF(first_value_udaf()),
            vec![col("v")],
        ),
        (
            WindowFunctionDefinition::AggregateUDF(last_value_udaf()),
            vec![col("v")],
        ),
    ] {
        let name = fun.name().to_owned();
        let window = WindowFunction::new(fun, args);
        assert!(!is_match_scoped_window(&window, analysis), "{name}");
        let expr = Expr::WindowFunction(Box::new(window)).gt(lit(0_i64));
        assert!(is_static(&expr, analysis), "{name}");
        validate_static_predicate("A", &expr, &patterns)?;
    }
    Ok(())
}

#[test]
fn raw_metadata_placeholders_require_structured_source_but_same_named_udfs_are_static()
-> Result<()> {
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    use std::sync::Arc;
    struct ScalarContext {
        options: datafusion::common::config::ConfigOptions,
        function: Arc<datafusion::logical_expr::ScalarUDF>,
    }
    impl MatchRecognizePlanningContext for ScalarContext {
        fn options(&self) -> &datafusion::common::config::ConfigOptions {
            &self.options
        }
        fn scalar_udf(
            &self,
            name: &str,
        ) -> Option<Arc<datafusion::logical_expr::ScalarUDF>> {
            // A context may resolve an ordinary registry alias to a metadata
            // object, so validation must inspect the resolved implementation.
            (name == "resolved_scalar").then(|| Arc::clone(&self.function))
        }
    }
    use crate::functions::udf;
    for (name, placeholder) in [
        ("match_number", udf::match_number()),
        ("match_sequence_number", udf::match_sequence_number()),
        ("classifier", udf::classifier()),
        ("excluded", udf::excluded()),
    ] {
        let expression = placeholder.call(vec![]).is_not_null();
        let error = requirements(BoundMatchExpr::InputExpr(expression))
            .unwrap_err()
            .to_string();
        assert!(error.contains("use BoundMatchExpr::Metadata"), "{error}");
        let named = BoundMatchExpr::ScalarFunction {
            name: "resolved_scalar".into(),
            args: vec![],
        };
        let error = analyze_match_recognize_requirements(
            &mut ScalarContext {
                options: Default::default(),
                function: placeholder,
            },
            &input()?,
            &spec(named.clone()),
            MatchRecognizePlanningCapabilities::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("use BoundMatchExpr::Metadata"), "{error}");
        let custom = create_udf(
            name,
            vec![],
            DataType::Boolean,
            Volatility::Volatile,
            Arc::new(|_| Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))),
        );
        let expression = custom.call(vec![]);
        let custom_requirements = analyze_match_recognize_requirements(
            &mut DefaultMatchRecognizePlanningContext::new(),
            &input()?,
            &spec(BoundMatchExpr::InputExpr(expression.clone())),
            MatchRecognizePlanningCapabilities::restricted(false, false),
        )?;
        assert!(!custom_requirements.requires_match_aware_defines());
        let custom_requirements = analyze_match_recognize_requirements(
            &mut ScalarContext {
                options: Default::default(),
                function: Arc::new(custom),
            },
            &input()?,
            &spec(named),
            MatchRecognizePlanningCapabilities::restricted(false, false),
        )?;
        assert!(!custom_requirements.requires_match_aware_defines());
        validate_static_predicate("A", &expression, &BTreeSet::from(["A".into()]))?;
    }
    Ok(())
}

#[test]
fn pure_count_metadata_comparison_retains_candidate_evaluation() -> Result<()> {
    let predicate = bound_binary(
        BoundMatchExpr::Aggregate(BoundMatchAggregateCall {
            name: "count".into(),
            args: vec![compare(BoundMatchExpr::Metadata(
                MatchMetadataFunction::MatchNumber,
            ))],
            wildcard_symbol: None,
            distinct: false,
            filter: None,
            order_by: vec![],
            null_treatment: None,
        }),
        Operator::GtEq,
        BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
    );
    assert!(requirements(predicate.clone())?.requires_match_aware_defines());
    crate::planning::plan_match_recognize_from_source(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input()?,
        spec(predicate),
    )?;
    Ok(())
}

#[test]
fn pattern_symbol_matching_input_table_qualifier_keeps_static_defines_static()
-> Result<()> {
    use crate::core::{
        MatchRecognizeNullOrdering, MatchRecognizeSortDirection, MatchRecognizeSortExpr,
    };
    use datafusion::arrow::datatypes::Field;
    use datafusion::common::{DFSchema, TableReference};
    use datafusion::logical_expr::{EmptyRelation, WindowFunctionDefinition, expr};
    use std::sync::Arc;

    let qualified_input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::new_with_metadata(
            vec![
                (
                    Some(TableReference::bare("t")),
                    Arc::new(Field::new("k", DataType::Int64, false)),
                ),
                (
                    Some(TableReference::bare("t")),
                    Arc::new(Field::new("v", DataType::Int64, false)),
                ),
            ],
            std::collections::HashMap::new(),
        )?),
    });

    let build_spec = |pattern,
                      symbols: Vec<&str>,
                      defines: Vec<(&str, BoundMatchExpr)>| {
        BoundMatchSpec {
            partition_by: vec![BoundMatchExpr::InputColumn(Column::new(Some("t"), "k"))],
            order_by: vec![MatchRecognizeSortExpr {
                expr: BoundMatchExpr::InputColumn(Column::new(Some("t"), "v")),
                direction: MatchRecognizeSortDirection::Asc,
                null_ordering: MatchRecognizeNullOrdering::Last,
            }],
            measures: vec![],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern,
            symbols: symbols.into_iter().map(str::to_owned).collect(),
            definitions: defines
                .into_iter()
                .map(|(symbol, predicate)| MatchRecognizeDefinition {
                    symbol: symbol.to_owned(),
                    predicate,
                })
                .collect(),
            output: MatchRecognizeOutputContract::Derived,
        }
    };

    let t_v_col = Column::new(Some("t"), "v");
    let t_k_col = Column::new(Some("t"), "k");
    let bare_gt_zero =
        BoundMatchExpr::InputExpr(Expr::Column(t_v_col.clone()).gt(lit(0_i64)));
    let self_qualified_gt_zero = bound_binary(
        BoundMatchExpr::PatternField(MatchPatternFieldRef {
            symbol: "T".into(),
            column: t_v_col.clone(),
        }),
        Operator::Gt,
        BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
    );
    let prev_self = bound_binary(
        BoundMatchExpr::Navigation(MatchNavigation::Prev {
            expr: Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
                symbol: "T".into(),
                column: t_v_col.clone(),
            })),
            offset: None,
            default: None,
        }),
        Operator::Gt,
        BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
    );
    let mut input_window = expr::WindowFunction::new(
        WindowFunctionDefinition::AggregateUDF(
            datafusion::functions_aggregate::sum::sum_udaf(),
        ),
        vec![Expr::Column(t_v_col.clone())],
    );
    input_window.params.partition_by = vec![Expr::Column(t_k_col)];
    let window_gt_zero = BoundMatchExpr::InputExpr(
        Expr::Column(t_v_col.clone()).lt(Expr::WindowFunction(Box::new(input_window))),
    );

    // Every input-only DEFINE (bare column, self-qualified column, self PREV,
    // input window, and sibling bare column) stays static and plans cleanly.
    for (label, spec) in [
        (
            "bare column on table-named symbol",
            build_spec(
                Pattern::Symbol(Symbol::Named("T".into())),
                vec!["T"],
                vec![("T", bare_gt_zero.clone())],
            ),
        ),
        (
            "self-qualified column on table-named symbol",
            build_spec(
                Pattern::Symbol(Symbol::Named("T".into())),
                vec!["T"],
                vec![("T", self_qualified_gt_zero)],
            ),
        ),
        (
            "self PREV on table-named symbol",
            build_spec(
                Pattern::Symbol(Symbol::Named("T".into())),
                vec!["T"],
                vec![("T", prev_self)],
            ),
        ),
        (
            "input window on table-named symbol",
            build_spec(
                Pattern::Symbol(Symbol::Named("T".into())),
                vec!["T"],
                vec![("T", window_gt_zero)],
            ),
        ),
        (
            "sibling bare column when table-named symbol is declared",
            build_spec(
                Pattern::Concat(vec![
                    Pattern::Symbol(Symbol::Named("T".into())),
                    Pattern::Symbol(Symbol::Named("A".into())),
                ]),
                vec!["T", "A"],
                vec![("T", bare_gt_zero.clone()), ("A", bare_gt_zero)],
            ),
        ),
    ] {
        let reqs = analyze_match_recognize_requirements(
            &mut DefaultMatchRecognizePlanningContext::new(),
            &qualified_input,
            &spec,
            MatchRecognizePlanningCapabilities::default(),
        )?;
        assert!(
            !reqs.requires_match_aware_defines(),
            "{label}: expected static DEFINEs, got {reqs:?}"
        );
        crate::planning::plan_match_recognize_from_source(
            &mut DefaultMatchRecognizePlanningContext::new(),
            qualified_input.clone(),
            spec,
        )?;
    }

    // Cross-symbol PatternField referencing table-named symbol `T` inside `DEFINE A`
    // remains match-aware (reads the last matched `T` row, not current row).
    let cross_symbol_spec = build_spec(
        Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Named("T".into())),
            Pattern::Symbol(Symbol::Named("A".into())),
        ]),
        vec!["T", "A"],
        vec![(
            "A",
            bound_binary(
                BoundMatchExpr::PatternField(MatchPatternFieldRef {
                    symbol: "T".into(),
                    column: t_v_col,
                }),
                Operator::Gt,
                BoundMatchExpr::Literal(ScalarValue::Int64(Some(0))),
            ),
        )],
    );
    let cross_reqs = analyze_match_recognize_requirements(
        &mut DefaultMatchRecognizePlanningContext::new(),
        &qualified_input,
        &cross_symbol_spec,
        MatchRecognizePlanningCapabilities::default(),
    )?;
    assert!(cross_reqs.requires_match_aware_defines());
    crate::planning::plan_match_recognize_from_source(
        &mut DefaultMatchRecognizePlanningContext::new(),
        qualified_input,
        cross_symbol_spec,
    )?;
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn define_preserves_arrow_field_metadata_and_allows_custom_mr_prefixed_udf()
-> Result<()> {
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::exec_err;
    use datafusion::logical_expr::{
        ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
        Signature, Volatility,
    };
    use datafusion::physical_plan::collect;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct RequireTagUdf {
        signature: Signature,
    }
    impl ScalarUDFImpl for RequireTagUdf {
        fn name(&self) -> &str {
            "require_tag"
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, _: &[DataType]) -> Result<DataType> {
            Ok(DataType::Boolean)
        }
        fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            let tag = args.arg_fields[0]
                .metadata()
                .get("unit")
                .map(String::as_str);
            if tag != Some("cents") {
                return exec_err!("expected metadata unit=cents, got {tag:?}");
            }
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
        }
    }

    // Non-precomputable UDF that preserves Arrow field metadata on its output.
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct TagPassUdf {
        signature: Signature,
    }
    impl ScalarUDFImpl for TagPassUdf {
        fn name(&self) -> &str {
            "tag_pass"
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
            Ok(arg_types[0].clone())
        }
        fn return_field_from_args(
            &self,
            args: ReturnFieldArgs,
        ) -> Result<datafusion::arrow::datatypes::FieldRef> {
            Ok(Arc::clone(&args.arg_fields[0]))
        }
        fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            Ok(args.args[0].clone())
        }
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct CustomMrLastUdf {
        signature: Signature,
    }
    impl ScalarUDFImpl for CustomMrLastUdf {
        fn name(&self) -> &str {
            "mr_last"
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
            Ok(arg_types[0].clone())
        }
        fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            Ok(args.args[0].clone())
        }
    }

    let tagged_qty = Field::new("qty", DataType::Int64, true)
        .with_metadata(HashMap::from([("unit".to_string(), "cents".to_string())]));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        tagged_qty,
        Field::new("x", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
            Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(30)])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        ],
    )?;

    let ctx = crate::new_match_recognize_context(
        datafusion::execution::SessionStateBuilder::new().with_default_features(),
    )?;
    ctx.register_udf(ScalarUDF::new_from_impl(RequireTagUdf {
        signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
    }));
    ctx.register_udf(ScalarUDF::new_from_impl(TagPassUdf {
        signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
    }));
    ctx.register_udf(ScalarUDF::new_from_impl(CustomMrLastUdf {
        signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
    }));
    ctx.register_batch("tagged_events", batch)?;

    for (label, sql, expected_rows, tagged_output_cols) in [
        // Managed aggregate placeholder preserves Arrow field metadata.
        (
            "managed_first_metadata",
            "SELECT id FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 ALL ROWS PER MATCH
                 PATTERN (A B)
                 DEFINE A AS true, B AS require_tag(FIRST(A.qty))
             )",
            2usize,
            &[][..],
        ),
        // Cross-symbol fallible PREV with metadata stays on Deferred.
        (
            "cross_symbol_fallible_prev_metadata",
            "SELECT id FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 ALL ROWS PER MATCH
                 PATTERN (A B)
                 DEFINE A AS true, B AS require_tag(PREV(tag_pass(A.qty)))
             )",
            2usize,
            &[][..],
        ),
        // Self-symbol fallible PREV (both unqualified and qualified) preserves metadata.
        (
            "self_symbol_unqualified_fallible_prev_metadata",
            "SELECT id FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS require_tag(PREV(tag_pass(qty)))
             )",
            3usize,
            &[][..],
        ),
        (
            "self_symbol_qualified_fallible_prev_metadata",
            "SELECT id FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS require_tag(PREV(tag_pass(A.qty)))
             )",
            3usize,
            &[][..],
        ),
        // Custom scalar UDF named `mr_last` works with pattern-qualified args.
        (
            "custom_mr_last_udf",
            "SELECT id, m FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 MEASURES mr_last(A.qty) AS m
                 ALL ROWS PER MATCH
                 PATTERN (A+)
                 DEFINE A AS mr_last(A.qty) > 0
             )",
            3usize,
            &[][..],
        ),
        // ONE ROW PREV with non-null default preserves Arrow field metadata.
        (
            "one_row_prev_with_default_metadata",
            "SELECT m, ok FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 MEASURES
                     PREV(qty, 1, 0) AS m,
                     require_tag(PREV(qty, 1, 0)) AS ok
                 ONE ROW PER MATCH
                 PATTERN (A B)
                 DEFINE A AS true, B AS true
             )",
            1usize,
            &["m"][..],
        ),
        // ALL ROWS PREV and bare column measures preserve Arrow field metadata.
        (
            "all_rows_prev_and_bare_measure_metadata",
            "SELECT p, pok, q, qok FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 MEASURES
                     PREV(qty, 1) AS p,
                     require_tag(PREV(qty, 1)) AS pok,
                     qty AS q,
                     require_tag(qty) AS qok
                 ALL ROWS PER MATCH OMIT EMPTY MATCHES
                 PATTERN (A B)
                 DEFINE A AS true, B AS true
             )",
            2usize,
            &["p", "q"][..],
        ),
        // ALL ROWS WITH UNMATCHED ROWS preserves measure Arrow field metadata.
        (
            "all_rows_with_unmatched_measure_metadata",
            "SELECT f, p, q FROM tagged_events MATCH_RECOGNIZE (
                 ORDER BY id
                 MEASURES
                     FIRST(A.qty) AS f,
                     PREV(qty, 1) AS p,
                     qty AS q
                 ALL ROWS PER MATCH WITH UNMATCHED ROWS
                 PATTERN (A B)
                 DEFINE A AS id >= 2, B AS true
             )",
            3usize,
            &["f", "p", "q"][..],
        ),
        // Disabled on branch-55 (DataFusion 55): DataFusion 55's built-in `Min`
        // UDAF `return_field` drops Arrow field metadata (fixed in DataFusion 56).
        // (
        //     "define_filtered_aggregate_metadata",
        //     "SELECT id FROM tagged_events MATCH_RECOGNIZE (
        //          ORDER BY id
        //          ALL ROWS PER MATCH
        //          PATTERN (A+)
        //          DEFINE A AS require_tag(MIN(qty) FILTER (WHERE x > 0))
        //      )",
        //     3usize,
        //     &[][..],
        // ),
    ] {
        let plan = ctx
            .sql(sql)
            .await
            .map_err(|e| {
                datafusion::common::DataFusionError::Context(
                    label.to_string(),
                    Box::new(e),
                )
            })?
            .create_physical_plan()
            .await
            .map_err(|e| {
                datafusion::common::DataFusionError::Context(
                    label.to_string(),
                    Box::new(e),
                )
            })?;
        for &col_name in tagged_output_cols {
            let field = plan.schema().field_with_name(col_name)?.clone();
            assert_eq!(
                field.metadata().get("unit").map(String::as_str),
                Some("cents"),
                "{label}: output column `{col_name}` lost Arrow field metadata"
            );
        }
        let batches = collect(plan, ctx.task_ctx()).await.map_err(|e| {
            datafusion::common::DataFusionError::Context(label.to_string(), Box::new(e))
        })?;
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, expected_rows, "{label}");
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn define_handles_logical_nulls_in_non_nullable_encoded_columns() -> Result<()> {
    use datafusion::arrow::array::{
        ArrayRef, DictionaryArray, Int8Array, Int32Array, Int64Array, RunArray,
        StringArray,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Int8Type, Int32Type, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::collect;
    use std::sync::Arc;

    // Non-nullable REE and Dictionary fields whose inner values carry logical NULLs.
    let ree1: ArrayRef = Arc::new(RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![1, 2, 3]),
        &StringArray::from(vec![Some("a"), None, Some("b")]),
    )?);
    let ree2: ArrayRef = Arc::new(RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2, 3]),
        &StringArray::from(vec![Some("a"), Some("b")]),
    )?);
    let dict1: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0_i8, 1_i8, 2_i8]),
        Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])),
    )?);
    let dict2: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0_i8, 0_i8, 1_i8]),
        Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
    )?);

    let schema = Arc::new(Schema::new(vec![
        Field::new("ord", DataType::Int64, false),
        Field::new("r1", ree1.data_type().clone(), false),
        Field::new("r2", ree2.data_type().clone(), false),
        Field::new("d1", dict1.data_type().clone(), false),
        Field::new("d2", dict2.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
            ree1,
            ree2,
            dict1,
            dict2,
        ],
    )?;

    let ctx = crate::new_match_recognize_context(
        datafusion::execution::SessionStateBuilder::new().with_default_features(),
    )?;
    ctx.register_batch("encoded", batch)?;

    for (label, sql) in [
        (
            "static_ree_eq",
            "SELECT ord FROM encoded MATCH_RECOGNIZE (
                 ORDER BY ord
                 ALL ROWS PER MATCH
                 PATTERN (A)
                 DEFINE A AS r1 = r2
             ) ORDER BY ord",
        ),
        (
            "static_dict_eq",
            "SELECT ord FROM encoded MATCH_RECOGNIZE (
                 ORDER BY ord
                 ALL ROWS PER MATCH
                 PATTERN (A)
                 DEFINE A AS d1 = d2
             ) ORDER BY ord",
        ),
        (
            "match_aware_ree_and_guard",
            "SELECT ord FROM encoded MATCH_RECOGNIZE (
                 ORDER BY ord
                 ALL ROWS PER MATCH
                 PATTERN (A)
                 DEFINE A AS r1 = r2 AND COUNT(ord) > 0
             ) ORDER BY ord",
        ),
        (
            "match_aware_dict_and_guard",
            "SELECT ord FROM encoded MATCH_RECOGNIZE (
                 ORDER BY ord
                 ALL ROWS PER MATCH
                 PATTERN (A)
                 DEFINE A AS d1 = d2 AND COUNT(ord) > 0
             ) ORDER BY ord",
        ),
    ] {
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let batches = collect(plan, ctx.task_ctx()).await?;
        let ords: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ords, vec![1, 3], "{label}");
    }
    Ok(())
}
