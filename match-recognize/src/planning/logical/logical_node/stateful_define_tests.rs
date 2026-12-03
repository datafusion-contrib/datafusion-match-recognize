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
    AfterMatchSkip, MatchMetadataColumn, MatchRecognizeOutputContract,
    MatchRecognizeOutputSpec, MatchSummaryField, NavigationOffsets, Pattern,
    RepetitionQuantifier, RowsPerMatch, Symbol, SymbolEvalMode,
    managed_aggregate_col_name,
};
use crate::planning::logical::ExtractionKind;
use crate::planning::logical::{
    InternalSlotOwner, LogicalMatchOutput, LogicalMatchProgramInput,
    LogicalSelectedMatchSummary, LogicalSymbolId, LogicalSymbolInput,
    ManagedAggregateInput, StaticExtractionInput,
};
use crate::planning::predicate::VmSourceRef;
use crate::planning::source::{BoundMatchSpec, MatchRecognizePlanningCapabilities};
use crate::planning::symbol_relationships::SymbolRelationships;
use crate::planning::{
    DefaultMatchRecognizePlanningContext, ManagedAggregateBackend, MatchCompilerOptions,
    RoutedPredicate, compile_match_program,
};
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::{DataFusionError, Result};
use datafusion::functions_aggregate::{count::count, sum::sum};
use datafusion::logical_expr::{
    ExprSchemable, LogicalPlan, LogicalPlanBuilder, UserDefinedLogicalNodeCore, col, lit,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

fn named_symbol(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.to_string()))
}

fn static_symbols(names: &[&str]) -> Vec<LogicalSymbolInput> {
    names
        .iter()
        .map(|name| LogicalSymbolInput::static_(*name, lit(true)))
        .collect()
}

fn source_spec() -> BoundMatchSpec {
    BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![],
        source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        after_match_skip: AfterMatchSkip::PastLastRow,
        pattern: named_symbol("A"),
        symbols: vec!["A".to_string()],
        definitions: vec![],
        measures: vec![],
        output: MatchRecognizeOutputContract::Derived,
    }
}

fn bound_source(input: LogicalPlan) -> Result<Arc<BoundMatchSource>> {
    Ok(Arc::new(BoundMatchSource::try_new(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input,
        source_spec(),
        MatchRecognizePlanningCapabilities::default(),
    )?))
}

fn program_input() -> LogicalMatchProgramInput {
    LogicalMatchProgramInput {
        partition_by: vec![],
        order_by: vec![],
        after_skip: AfterMatchSkip::PastLastRow,
        pattern: named_symbol("A"),
        symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
        match_aware: ExecutableMatchProgramInput::new(vec![], vec![]),
        output: LogicalMatchOutput::rows(
            RowsPerMatch::OneRow,
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        ),
        symbol_relationships: SymbolRelationships::default(),
    }
}

fn match_aware_input(
    program: &mut LogicalMatchProgramInput,
) -> &mut ExecutableMatchProgramInput {
    program
        .match_aware
        .get_or_insert_with(|| ExecutableMatchProgramInput {
            static_extractions: vec![],
            managed_aggregates: vec![],
        })
}

fn selected_summary_program(
    input: &LogicalPlan,
    private_input_spec: MatchRecognizeOutputSpec,
) -> Result<LogicalMatchProgramInput> {
    let ordinary_input_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
    let private_schema = ordinary_input_spec.build_df_schema(input.schema())?;
    let Expr::AggregateFunction(aggregate) = sum(col("value")) else {
        unreachable!()
    };
    let (_, field) =
        Expr::AggregateFunction(aggregate.clone()).to_field(private_schema.as_ref())?;
    let output_id = 7;
    let mut program = program_input();
    program.partition_by = vec![col("value")];
    program.output = LogicalMatchOutput::selected_summaries(
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        private_input_spec,
        vec![LogicalSelectedMatchSummary::new(
            MatchSummaryField::new(output_id, field),
            aggregate,
        )],
    );
    Ok(program)
}

fn managed_sum(arg: &str, symbol: Option<&str>) -> ManagedAggregateInput {
    let Expr::AggregateFunction(func) = sum(col(arg)) else {
        unreachable!()
    };
    ManagedAggregateInput::new(func, symbol.map(str::to_string))
}

fn managed_distinct_count(arg: &str, symbol: Option<&str>) -> ManagedAggregateInput {
    let Expr::AggregateFunction(mut func) = count(col(arg)) else {
        unreachable!()
    };
    func.params.distinct = true;
    ManagedAggregateInput::new(func, symbol.map(str::to_string))
}

#[test]
fn logical_program_validation_rejects_unsupported_managed_aggregate_inputs() {
    for metadata in [
        MatchMetadataColumn::Classifier,
        MatchMetadataColumn::MatchNumber,
        MatchMetadataColumn::MatchSequenceNumber,
        MatchMetadataColumn::Excluded,
    ] {
        let Expr::AggregateFunction(func) = count(col(metadata.as_ref())) else {
            unreachable!()
        };
        let mut input = program_input();
        match_aware_input(&mut input).managed_aggregates =
            vec![ManagedAggregateInput::new(func, Some("A".to_string()))];

        let error = LogicalMatchProgram::try_new(input)
            .expect_err("semantic match metadata must not enter managed state");
        assert!(
            error.to_string().contains("cannot read match metadata"),
            "{metadata:?}: {error}"
        );
    }
    for filter in [lit(false), lit(true), col("__mr_classifier_a")] {
        let Expr::AggregateFunction(mut func) = count(col("value")) else {
            unreachable!()
        };
        func.params.filter = Some(Box::new(filter.clone()));
        let mut input = program_input();
        match_aware_input(&mut input).managed_aggregates =
            vec![ManagedAggregateInput::new(func, Some("A".to_string()))];

        let error = LogicalMatchProgram::try_new(input)
            .expect_err("managed runtime cannot evaluate a retained FILTER");
        assert!(
            error.to_string().contains("cannot retain FILTER"),
            "{filter}: {error}"
        );
    }
}

#[test]
fn logical_program_validation_keeps_matcher_owned_navigation_inputs() -> Result<()> {
    let classifier = col(MatchMetadataColumn::Classifier.as_ref());
    let func = datafusion::logical_expr::expr::AggregateFunction {
        func: crate::functions::udaf::mr_prev_udaf(),
        params: datafusion::logical_expr::expr::AggregateFunctionParams {
            args: vec![
                col("value"),
                lit(datafusion::common::ScalarValue::UInt64(Some(1))),
                lit(datafusion::common::ScalarValue::Null),
                classifier.clone().is_not_null(),
                classifier.is_not_null(),
            ],
            distinct: false,
            filter: None,
            order_by: vec![datafusion::logical_expr::SortExpr::new(
                col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
                true,
                false,
            )],
            null_treatment: None,
        },
    };
    let mut input = program_input();
    match_aware_input(&mut input).managed_aggregates =
        vec![ManagedAggregateInput::new(func, Some("A".to_string()))];

    LogicalMatchProgram::try_new(input)?;
    Ok(())
}

fn managed_slot_input(count: usize) -> Result<LogicalPlan> {
    LogicalPlanBuilder::empty(false)
        .project((0..count).map(|id| lit(0_i64).alias(managed_aggregate_col_name(id))))?
        .build()
}

fn four_mode_program(
    managed_aggregates: Vec<ManagedAggregateInput>,
) -> LogicalMatchProgramInput {
    let mut program = program_input();
    program.pattern = Pattern::Concat(["A", "B", "C", "D"].map(named_symbol).to_vec());
    program.symbols = vec![
        LogicalSymbolInput::static_("A", lit(true)),
        LogicalSymbolInput::incremental("B", lit(false)),
        LogicalSymbolInput::deferred("C", lit(1_i64).eq(lit(1_i64))),
        LogicalSymbolInput::hybrid(
            "D",
            col("__mr_managed_agg_0").gt(lit(0_i64)),
            lit(2_i64).eq(lit(2_i64)),
        ),
    ];
    match_aware_input(&mut program).managed_aggregates = managed_aggregates;
    program
}

#[test]
fn residual_hybrid_compiles_distinct_accumulator_results_by_exact_type() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project([
            lit(0_i64).alias("v0"),
            lit(0_i64).alias("v1"),
            lit(0_i64).alias("__mr_managed_agg_0"),
            lit(0_i64).alias("__mr_managed_agg_1"),
        ])?
        .build()?;
    let node = prepared_node(
        input,
        four_mode_program(vec![
            managed_distinct_count("v0", Some("C")),
            managed_sum("v1", Some("A")),
        ]),
    )?;
    let routed = compile_match_program(
        node.program(),
        node.input().schema(),
        MatchCompilerOptions::default(),
    )?;

    assert!(matches!(
        routed.symbols()[3].predicate_outcome(),
        RoutedPredicate::Direct(plan)
            if plan.sources().any(|source| matches!(source, VmSourceRef::ManagedSlot { slot_idx: 0, .. }
            ))
    ));
    assert_eq!(routed.symbols()[3].mode(), SymbolEvalMode::Hybrid);
    assert_eq!(
        routed
            .aggregates()
            .iter()
            .map(|aggregate| aggregate.backend())
            .collect::<Vec<_>>(),
        vec![
            ManagedAggregateBackend::Accumulator,
            ManagedAggregateBackend::Registers,
        ]
    );
    Ok(())
}

fn compile_hybrid_guard(
    guard: Expr,
    aggregates: Vec<ManagedAggregateInput>,
) -> Result<crate::planning::RoutedMatchProgram> {
    let slots =
        (0..aggregates.len()).map(|id| lit(0_i64).alias(managed_aggregate_col_name(id)));
    let input = LogicalPlanBuilder::empty(false)
        .project(std::iter::once(lit(1_i64).alias("value")).chain(slots))?
        .build()?;
    let mut program = program_input();
    program.pattern = named_symbol("D");
    program.symbols = vec![LogicalSymbolInput::hybrid(
        "D",
        guard.and(sum(col("value")).gt(lit(0_i64))),
        lit(true),
    )];
    match_aware_input(&mut program).managed_aggregates = aggregates;
    let node = prepared_node(input, program)?;
    compile_match_program(
        node.program(),
        node.input().schema(),
        MatchCompilerOptions::default(),
    )
}

#[test]
fn row_only_hybrid_guard_leaf_keeps_mixed_backends() -> Result<()> {
    let routed = compile_hybrid_guard(
        col("value").gt(lit(0_i64)),
        vec![
            managed_sum("value", Some("D")),
            managed_distinct_count("value", Some("D")),
        ],
    )?;

    assert!(matches!(
        routed.symbols()[0].predicate_outcome(),
        RoutedPredicate::Rejected(_)
    ));
    assert_eq!(
        routed
            .aggregates()
            .iter()
            .map(|aggregate| aggregate.backend())
            .collect::<Vec<_>>(),
        vec![
            ManagedAggregateBackend::Registers,
            ManagedAggregateBackend::Accumulator,
        ]
    );
    Ok(())
}

#[test]
fn hybrid_guard_reading_mixed_managed_slots_keeps_register_backend() -> Result<()> {
    let routed = compile_hybrid_guard(
        col("__mr_managed_agg_0").gt(col("__mr_managed_agg_1")),
        vec![
            managed_sum("value", Some("D")),
            managed_distinct_count("value", Some("D")),
        ],
    )?;

    assert!(matches!(
        routed.symbols()[0].predicate_outcome(),
        RoutedPredicate::Rejected(_)
    ));
    assert_eq!(
        routed
            .aggregates()
            .iter()
            .map(|aggregate| aggregate.backend())
            .collect::<Vec<_>>(),
        vec![
            ManagedAggregateBackend::Registers,
            ManagedAggregateBackend::Accumulator,
        ]
    );
    Ok(())
}

#[test]
fn non_vm_hybrid_guard_leaf_keeps_owned_register_backend() -> Result<()> {
    let routed = compile_hybrid_guard(
        col("value").in_list(vec![lit(1_i64)], true),
        vec![managed_sum("value", Some("D"))],
    )?;

    assert!(matches!(
        routed.symbols()[0].predicate_outcome(),
        RoutedPredicate::Rejected(_)
    ));
    assert_eq!(
        routed.aggregates()[0].backend(),
        ManagedAggregateBackend::Registers
    );
    Ok(())
}

#[test]
fn expression_adapter_rebuilds_owned_roles() -> Result<()> {
    let mut program =
        four_mode_program(vec![managed_sum("v0", Some("C")), managed_sum("v1", None)]);
    program.partition_by = vec![lit(1_i64), lit(2_i64)];
    program.order_by = vec![lit(3_i64).sort(true, false), lit(4_i64).sort(false, true)];
    let node = prepared_node(managed_slot_input(2)?, program)?;
    let slot_names = node
        .program()
        .matcher_input_slots()
        .iter()
        .map(|slot| node.program().internal_slot_name(slot.owner()).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        slot_names,
        [
            "__mr_managed_agg_0",
            "__mr_managed_agg_1",
            "__mr_symbol_a",
            "__mr_symbol_b",
            "__mr_symbol_c",
            "__mr_symbol_d",
        ]
        .map(String::from)
    );
    let guard = |node: &MatchRecognize| {
        node.program().symbols()[3]
            .predicate()
            .hybrid_guard()
            .cloned()
    };
    let old_guard = guard(&node);
    let rebuild = |exprs| node.with_exprs_and_inputs(exprs, vec![node.input().clone()]);
    let unchanged = rebuild(node.expressions())?;
    assert!(Arc::ptr_eq(&unchanged.program, &node.program));
    assert!(Arc::ptr_eq(&unchanged.schema, &node.schema));
    let mut exprs = node.expressions();
    exprs[0] = lit(10_i64).alias("partition");
    exprs[2] = lit(12_i64).alias("order");
    exprs[5] = lit(false).or(col("__mr_managed_agg_0").gt(lit(1_i64)));
    exprs[6] = lit(false);
    exprs[8] = count(col("v2")).alias("__mr_managed_agg_0");

    let rebuilt = rebuild(exprs.clone())?;
    assert_eq!(rebuilt.expressions(), exprs);
    assert_ne!(guard(&rebuilt), old_guard);
    for count in [9, 11] {
        let mut invalid = exprs.clone();
        invalid.resize(count, lit(true));
        assert!(rebuild(invalid).is_err());
    }
    let mut invalid = exprs;
    invalid[8] = lit(0_i64).alias("__mr_managed_agg_0");
    assert!(rebuild(invalid).is_err());

    Ok(())
}

#[test]
fn simplify_expressions_preserves_aliased_guards_and_demotes_folded_hybrids() -> Result<()>
{
    use crate::planning::hybrid_guard::LogicalHybridGuardExpr as Guard;
    use datafusion::logical_expr::Extension;
    use datafusion::optimizer::simplify_expressions::SimplifyExpressions;
    use datafusion::optimizer::{Optimizer, OptimizerContext};

    let input = LogicalPlanBuilder::empty(false)
        .project([
            lit(1_i64).alias("x"),
            lit(true).alias("flag"),
            lit(0_i64).alias("__mr_managed_agg_0"),
            lit(0_i64).alias("__mr_managed_agg_1"),
        ])?
        .build()?;
    let optimizer = Optimizer::with_rules(vec![Arc::new(SimplifyExpressions::new())]);
    let context = OptimizerContext::new();
    let build_node = |b_local: Expr| -> Result<MatchRecognize> {
        let mut program = program_input();
        program.pattern = Pattern::Concat(["A", "B", "C"].map(named_symbol).to_vec());
        program.symbols = vec![
            LogicalSymbolInput::deferred("A", col("x").gt(lit(0_i64))),
            LogicalSymbolInput::hybrid("B", b_local, col("x").gt(lit(0_i64))),
            LogicalSymbolInput::hybrid(
                "C",
                col("x")
                    .gt(lit(1_i64) + lit(1_i64))
                    .and(col("__mr_managed_agg_1").gt(lit(0_i64))),
                col("x").gt(lit(1_i64) + lit(1_i64)),
            ),
        ];
        match_aware_input(&mut program).managed_aggregates =
            vec![managed_sum("x", Some("A")), managed_sum("x", Some("B"))];
        prepared_node(input.clone(), program)
    };

    for b_local in [
        lit(false).and(col("__mr_managed_agg_0").gt(lit(0_i64))),
        lit(true).or(col("__mr_managed_agg_0").gt(lit(0_i64))),
    ] {
        let node = build_node(b_local)?;
        let plan = LogicalPlan::Extension(Extension {
            node: Arc::new(node),
        });
        let LogicalPlan::Extension(extension) =
            optimizer.optimize(plan, &context, |_, _| {})?
        else {
            panic!("expected MatchRecognize extension node");
        };
        let optimized = extension
            .node
            .as_any()
            .downcast_ref::<MatchRecognize>()
            .expect("expected MatchRecognize node");

        let b_predicate = optimized.program().symbols()[1].predicate();
        assert_eq!(b_predicate.mode(), SymbolEvalMode::Deferred);
        assert_eq!(b_predicate.local_expr(), None);
        assert_eq!(b_predicate.hybrid_guard(), None);

        let expected_guard = Guard::And(
            Box::new(Guard::Local(col("x").gt(lit(2_i64)))),
            Box::new(Guard::Unknown),
        );
        let c_predicate = optimized.program().symbols()[2].predicate();
        assert_eq!(c_predicate.mode(), SymbolEvalMode::Hybrid);
        assert!(matches!(c_predicate.local_expr(), Some(Expr::Alias(_))));
        assert_eq!(c_predicate.hybrid_guard(), Some(&expected_guard));

        let routed = compile_match_program(
            optimized.program(),
            optimized.input().schema(),
            MatchCompilerOptions::default(),
        )?;
        assert_eq!(routed.symbols()[1].mode(), SymbolEvalMode::Deferred);
        assert_eq!(routed.symbols()[2].mode(), SymbolEvalMode::Hybrid);
        assert_eq!(
            routed.symbols()[2].evaluator().hybrid_guard(),
            Some(&expected_guard)
        );
        assert!(matches!(
            routed.symbols()[2].predicate_outcome(),
            RoutedPredicate::Direct(_)
        ));
    }

    // Direct rebuild with a folded aliased local expression also demotes to Deferred.
    let node = build_node(col("flag").and(col("__mr_managed_agg_0").gt(lit(0_i64))))?;
    let mut exprs = node.expressions();
    exprs[0] = col("flag").alias("absorbed");
    let rebuilt = node.with_exprs_and_inputs(exprs, vec![node.input().clone()])?;
    assert_eq!(
        rebuilt.program().symbols()[1].predicate().mode(),
        SymbolEvalMode::Deferred
    );
    assert_eq!(
        rebuilt.program().symbols()[2].predicate().mode(),
        SymbolEvalMode::Hybrid
    );

    Ok(())
}

#[test]
fn programmatic_input_rejects_generated_history_collisions() -> Result<()> {
    for name in [MatchMetadataColumn::PathId.as_ref(), "__mr_classifier_a"] {
        let input = LogicalPlanBuilder::empty(false)
            .project(vec![lit(1_i64).alias(name)])?
            .build()?;
        assert!(prepared_node(input, program_input()).is_err());
    }

    let output_id = 7;
    let summary = MatchSummaryField::new(
        output_id,
        Arc::new(Field::new("ignored", DataType::Int64, false)),
    );
    let name = summary.column_name();
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(1_i64).alias(name.as_str())])?
        .build()?;
    let mut program = program_input();
    let Expr::AggregateFunction(aggregate) = count(lit(1_i64)) else {
        unreachable!()
    };
    program.output = LogicalMatchOutput::selected_summaries(
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        vec![LogicalSelectedMatchSummary::new(summary, aggregate)],
    );
    assert!(prepared_node(input, program).is_err());
    Ok(())
}

#[test]
fn summary_dependencies_survive_child_projection_and_private_spec_remaps() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![
            lit(1_i64).alias("early"),
            lit(2_i64).alias("middle"),
            lit(3_i64).alias("late"),
        ])?
        .build()?;
    let private_input_spec = MatchRecognizeOutputSpec::new(vec![0, 1, 2], vec![], vec![]);
    let private_schema = private_input_spec.build_df_schema(input.schema())?;
    let Expr::AggregateFunction(aggregate) = sum(col("late")) else {
        unreachable!()
    };
    let (_, field) =
        Expr::AggregateFunction(aggregate.clone()).to_field(private_schema.as_ref())?;
    let output_id = 7;
    let mut program = program_input();
    program.partition_by = vec![col("late")];
    program.output = LogicalMatchOutput::selected_summaries(
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        private_input_spec,
        vec![LogicalSelectedMatchSummary::new(
            MatchSummaryField::new(output_id, field),
            aggregate.clone(),
        )],
    );
    let node = prepared_node(input.clone(), program)?;

    assert_eq!(
        node.program()
            .selected_match_summary_input_spec()
            .expect("native summary program")
            .passthrough_input_indices(),
        [2]
    );
    assert_eq!(node.necessary_children_exprs(&[0]), Some(vec![vec![2, 3]]));

    let projected_child = LogicalPlanBuilder::from(node.input().clone())
        .project(vec![col("late"), col("__mr_symbol_a")])?
        .build()?;
    let rebuilt =
        node.with_exprs_and_inputs(node.expressions(), vec![projected_child])?;

    assert_eq!(
        rebuilt
            .program()
            .selected_match_summary_input_spec()
            .expect("native summary program")
            .passthrough_input_indices(),
        [0]
    );
    assert_eq!(rebuilt.program().selected_match_summaries().len(), 1);
    assert_eq!(
        rebuilt.program().selected_match_summaries()[0].aggregate(),
        &aggregate
    );
    Ok(())
}

#[test]
fn summary_necessary_children_exprs_preserves_qualified_duplicate_input_column()
-> Result<()> {
    use crate::core::symbol_col_name;
    use datafusion::arrow::datatypes::Metadata;
    use datafusion::common::{DFSchema, TableReference};
    use datafusion::logical_expr::Values;

    let price = Arc::new(Field::new("price", DataType::Int64, false));
    let symbol = symbol_col_name("A");
    let schema = Arc::new(DFSchema::new_with_metadata(
        vec![
            (Some(TableReference::bare("lhs")), Arc::clone(&price)),
            (Some(TableReference::bare("rhs")), price),
            (
                None,
                Arc::new(Field::new(symbol.clone(), DataType::Boolean, false)),
            ),
        ],
        Metadata::new(),
    )?);
    let input = LogicalPlan::Values(Values {
        values: vec![vec![lit(1_i64), lit(2_i64), lit(true)]],
        schema,
    });
    let private_input_spec = MatchRecognizeOutputSpec::new(vec![1], vec![], vec![]);
    let private_schema = private_input_spec.build_df_schema(input.schema())?;
    let Expr::AggregateFunction(aggregate) = sum(col("price")) else {
        unreachable!()
    };
    let (_, field) =
        Expr::AggregateFunction(aggregate.clone()).to_field(private_schema.as_ref())?;
    let mut program = program_input();
    program.match_aware = None;
    program.output = LogicalMatchOutput::selected_summaries(
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        private_input_spec,
        vec![LogicalSelectedMatchSummary::new(
            MatchSummaryField::new(0, field),
            aggregate,
        )],
    );
    let node = MatchRecognize::try_new(input, program)?;

    // Unqualified `col("price")` in the selected summary refers to `rhs.price`
    // (index 1) from the private input spec, not `lhs.price` (index 0).
    assert_eq!(node.necessary_children_exprs(&[0]), Some(vec![vec![1, 2]]));

    let projected_child = LogicalPlanBuilder::from(node.input().clone())
        .project(vec![col("rhs.price"), col(symbol)])?
        .build()?;
    let rebuilt =
        node.with_exprs_and_inputs(node.expressions(), vec![projected_child])?;
    assert_eq!(
        rebuilt
            .program()
            .selected_match_summary_input_spec()
            .expect("native summary program")
            .passthrough_input_indices(),
        [0]
    );
    Ok(())
}

#[test]
fn necessary_children_exprs_keeps_managed_aggregate_order_by_columns() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![
            lit(1_i64).alias("value"),
            lit(2_i64).alias("ord"),
            lit(1_i64).alias(managed_aggregate_col_name(0)),
            lit(true).alias("__mr_symbol_a"),
        ])?
        .build()?;
    let Expr::AggregateFunction(aggregate) =
        datafusion::functions_aggregate::first_last::first_value(
            col("value"),
            vec![col("ord").sort(true, false)],
        )
    else {
        unreachable!()
    };
    let mut program = program_input();
    match_aware_input(&mut program).managed_aggregates =
        vec![ManagedAggregateInput::new(aggregate, None)];
    program.output = LogicalMatchOutput::rows(
        RowsPerMatch::OneRow,
        MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]),
    );
    let node = prepared_node(input, program)?;

    assert_eq!(
        node.necessary_children_exprs(&[0]),
        Some(vec![vec![0, 1, 2, 3]])
    );
    Ok(())
}

#[test]
fn unprepared_float_keys_keep_unbounded_edge_summaries_downstream() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(0.0_f64).alias("value")])?
        .build()?;
    let rows = MatchRecognizeOutputSpec::new(
        vec![0],
        MatchMetadataColumn::public_output().to_vec(),
        vec![],
    );
    let Expr::AggregateFunction(mut edge) =
        datafusion::functions_aggregate::first_last::first_value(
            col("value"),
            vec![sequence_sort_expr()],
        )
    else {
        unreachable!()
    };
    edge.params.filter = Some(Box::new(
        crate::planning::logical::selected_row_filter_expr(),
    ));
    let schema = rows.build_df_schema(input.schema())?;
    let (_, field) = Expr::AggregateFunction(edge.clone()).to_field(schema.as_ref())?;
    let mut program = program_input();
    program.partition_by = vec![col("value")];
    program.pattern =
        Pattern::Repetition(Box::new(named_symbol("A")), RepetitionQuantifier::OneOrMore);
    program.output = LogicalMatchOutput::selected_summaries(
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        rows,
        vec![LogicalSelectedMatchSummary::new(
            MatchSummaryField::new(0, field),
            edge,
        )],
    );
    assert!(
        prepared_node(input, program)?
            .grouped_output_plan()?
            .is_some()
    );
    Ok(())
}

#[test]
fn unbounded_distinct_programmatic_aggregates_use_datafusion() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(1_i64).alias("value")])?
        .build()?;
    let private_input_spec = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![MatchMetadataColumn::Classifier],
        vec![],
    );
    let private_schema = private_input_spec.build_df_schema(input.schema())?;
    let mut program = program_input();
    program.partition_by = vec![col("value")];
    program.pattern =
        Pattern::Repetition(Box::new(named_symbol("A")), RepetitionQuantifier::OneOrMore);
    for distinct in [false, true] {
        let Expr::AggregateFunction(mut aggregate) = count(col("value")) else {
            unreachable!()
        };
        aggregate.params.filter =
            Some(Box::new(crate::planning::logical::is_matched_expr()));
        aggregate.params.distinct = distinct;
        let (_, field) = Expr::AggregateFunction(aggregate.clone())
            .to_field(private_schema.as_ref())?;
        program.output = LogicalMatchOutput::selected_summaries(
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
            private_input_spec.clone(),
            vec![LogicalSelectedMatchSummary::new(
                MatchSummaryField::new(4, field),
                aggregate,
            )],
        );
        let node = prepared_node(input.clone(), program.clone())?;
        assert_eq!(
            node.grouped_output_plan()?.is_some(),
            distinct,
            "distinct={distinct}"
        );
    }
    Ok(())
}

#[test]
fn selected_summary_sealing_validates_private_classifier_symbols() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(1_i64).alias("value")])?
        .build()?;

    for (symbols, expected) in [
        (vec!["a".to_string()], "must use canonical symbol 'A'"),
        (vec!["B".to_string()], "references unknown symbol 'B'"),
        (
            vec!["A".to_string(), "A".to_string()],
            "contains a duplicate symbol",
        ),
    ] {
        let private_input_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], symbols);
        let program = selected_summary_program(&input, private_input_spec)?;
        let error = prepared_node(input.clone(), program)
            .expect_err("malformed private classifier contract must be rejected");
        assert!(
            matches!(&error, DataFusionError::Plan(message) if message.contains(expected)),
            "{error}"
        );
    }
    prepared_node(
        input.clone(),
        selected_summary_program(
            &input,
            MatchRecognizeOutputSpec::new(vec![0], vec![], vec!["A".into()]),
        )?,
    )?;
    Ok(())
}

#[test]
fn selected_summary_sealing_rejects_navigation_offset_mismatch() {
    let Expr::AggregateFunction(aggregate) = count(lit(1_i64)) else {
        unreachable!()
    };
    let field = MatchSummaryField::new(
        0,
        Arc::new(Field::new("ignored", DataType::Int64, false)),
    );
    let visible_spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![])
        .with_navigation_offsets(
            NavigationOffsets::try_from_raw(0, 1).expect("valid navigation offset"),
        );
    let mut program = program_input();
    program.output = LogicalMatchOutput::selected_summaries(
        visible_spec,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        vec![LogicalSelectedMatchSummary::new(field, aggregate)],
    );

    let error = LogicalMatchProgram::try_new(program)
        .expect_err("selected-summary row selections must agree on navigation reach");
    assert!(error.to_string().contains("same navigation offsets"));
}

#[test]
fn selected_summary_sealing_rejects_private_path_id() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(1_i64).alias("value")])?
        .build()?;
    let private_input_spec =
        MatchRecognizeOutputSpec::new(vec![0], vec![MatchMetadataColumn::PathId], vec![]);
    let program = selected_summary_program(&input, private_input_spec)?;

    let error = prepared_node(input, program)
        .expect_err("the private row stream must not expose path identity");
    assert!(
        error.to_string().contains("internal path ID"),
        "unexpected error: {error}"
    );
    Ok(())
}

#[test]
fn pruning_summary_fields_prunes_operations_by_stable_id() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(2_i64).alias("first"), lit(3_i64).alias("second")])?
        .build()?;
    let private_input_spec = MatchRecognizeOutputSpec::new(vec![0, 1], vec![], vec![]);
    let private_schema = private_input_spec.build_df_schema(input.schema())?;
    let aggregates = [sum(col("first")), count(col("second"))]
        .into_iter()
        .map(|expr| match expr {
            Expr::AggregateFunction(aggregate) => aggregate,
            _ => unreachable!(),
        })
        .collect::<Vec<_>>();
    let output_ids = [3, 9];
    let fields = output_ids
        .iter()
        .zip(&aggregates)
        .map(|(&output_id, aggregate)| {
            let (_, field) = Expr::AggregateFunction(aggregate.clone())
                .to_field(private_schema.as_ref())?;
            Ok(MatchSummaryField::new(output_id, field))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut program = program_input();
    program.partition_by = vec![col("second")];
    program.output = LogicalMatchOutput::selected_summaries(
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        private_input_spec,
        fields
            .iter()
            .zip(&aggregates)
            .map(|(field, aggregate)| {
                LogicalSelectedMatchSummary::new(field.clone(), aggregate.clone())
            })
            .collect(),
    );
    let node = prepared_node(input, program)?;

    let retained_output = node
        .pruned_output_for_projection_exprs(&[col(fields[1].column_name())])
        .expect("the first summary should be pruned");
    let retained = node.rebuild_with_output(retained_output)?;
    assert_eq!(retained.program().selected_match_summaries().len(), 1);
    assert_eq!(
        retained.program().selected_match_summaries()[0].output_id(),
        9
    );
    assert_eq!(
        retained.program().selected_match_summaries()[0].aggregate(),
        &aggregates[1]
    );
    assert_eq!(
        retained
            .program()
            .selected_match_summary_input_spec()
            .expect("selected-summary mode retains a private row stream")
            .passthrough_input_indices(),
        [1]
    );

    let empty_output = retained
        .pruned_output_for_projection_exprs(&[])
        .expect("the remaining summary should be pruned");
    let empty = retained.rebuild_with_output(empty_output)?;
    assert!(empty.program().selected_match_summaries().is_empty());
    assert!(
        empty
            .program()
            .selected_match_summary_input_spec()
            .expect("selected-summary mode survives empty projection")
            .passthrough_input_indices()
            .is_empty()
    );
    Ok(())
}

#[test]
fn necessary_children_exprs_keeps_runtime_static_extraction_columns() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![
            lit(1_i64).alias("part"),
            lit(true).alias("__mr_static_predicate_and_0"),
            lit(true).alias("__mr_symbol_a"),
        ])?
        .build()?;
    let mut program = program_input();
    match_aware_input(&mut program).static_extractions =
        vec![StaticExtractionInput::new(
            col("part").gt(lit(0_i64)),
            ExtractionKind::BooleanAnd,
            vec!["a".to_string()],
        )];
    assert!(prepared_node(input.clone(), program.clone()).is_err());
    match_aware_input(&mut program).static_extractions =
        vec![StaticExtractionInput::new(
            col("part").gt(lit(0_i64)),
            ExtractionKind::BooleanAnd,
            vec!["A".to_string()],
        )];
    program.output = LogicalMatchOutput::rows(
        RowsPerMatch::OneRow,
        MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]),
    );
    let node = prepared_node(input, program)?;
    assert!(matches!(
        node.program().matcher_input_slots()[0].owner(),
        InternalSlotOwner::StaticExtraction(_)
    ));

    let required = node
        .necessary_children_exprs(&[0])
        .expect("MatchRecognize should report child requirements");
    assert_eq!(required[0], vec![0, 1, 2]);
    Ok(())
}

#[test]
fn rewrite_remaps_same_width_reordered_child() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(1_i64).alias("x"), lit(2_i64).alias("y")])?
        .build()?;
    let attachment = bound_source(input.clone())?;
    let mut program = program_input();
    program.output = LogicalMatchOutput::rows(
        RowsPerMatch::OneRow,
        MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]),
    );
    let input = crate::planning::expressions::test_support::prepare_symbol_fields(
        input,
        ["A".to_owned()],
    )?;
    let node =
        MatchRecognize::try_new_with_source(input, program, Arc::clone(&attachment))?;

    let rebuilt_input = LogicalPlanBuilder::empty(false)
        .project(vec![
            lit(2_i64).alias("y"),
            lit(1_i64).alias("x"),
            lit(true).alias("__mr_symbol_a"),
        ])?
        .build()?;
    let rebuilt = node.with_exprs_and_inputs(node.expressions(), vec![rebuilt_input])?;

    assert_eq!(
        rebuilt.program().output_spec().passthrough_input_indices(),
        [1]
    );
    assert_eq!(rebuilt.schema.field(0).name(), "x");
    assert_eq!(rebuilt.bound_source(), Some(attachment.as_ref()));
    Ok(())
}

#[test]
fn bound_source_does_not_change_lowered_logical_identity() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false)
        .project(vec![lit(1_i64).alias("x")])?
        .build()?;
    let build_program = || {
        let mut program = program_input();
        program.output = LogicalMatchOutput::rows(
            RowsPerMatch::OneRow,
            MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]),
        );
        program
    };
    let left = prepared_node(input.clone(), build_program())?;
    let right = MatchRecognize::try_new_with_source(
        left.input().clone(),
        build_program(),
        bound_source(input.clone())?,
    )?;

    assert_eq!(left, right);
    let mut left_hasher = DefaultHasher::new();
    left.hash(&mut left_hasher);
    let mut right_hasher = DefaultHasher::new();
    right.hash(&mut right_hasher);
    assert_eq!(left_hasher.finish(), right_hasher.finish());
    assert_eq!(left.partial_cmp(&right), Some(Ordering::Equal));

    let mut different_program = build_program();
    different_program.symbols = vec![LogicalSymbolInput::static_("A", lit(false))];
    let different = prepared_node(input, different_program)?;
    assert_eq!(left.partial_cmp(&different), None);
    Ok(())
}

#[test]
fn prepared_exprs_change_logical_identity() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false).build()?;
    let node = prepared_node(input, program_input())?;
    let left = node
        .clone()
        .with_prepared_exprs(vec![(lit(1_i64), "key").into()]);
    let right = node.with_prepared_exprs(vec![(lit(2_i64), "key").into()]);
    assert_ne!(left, right);
    assert_eq!(left.partial_cmp(&right), None);
    Ok(())
}

#[test]
fn checked_program_rejects_malformed_symbol_tables() -> Result<()> {
    let input = LogicalPlanBuilder::empty(false).build()?;
    let pattern = Pattern::Concat(vec![named_symbol("A"), named_symbol("B")]);
    let valid_symbols = || static_symbols(&["A", "B"]);
    let program = |symbols| LogicalMatchProgramInput {
        pattern: pattern.clone(),
        symbols,
        ..program_input()
    };

    let duplicate = program(static_symbols(&["A", "a"]));
    assert!(prepared_node(input.clone(), duplicate).is_err());

    let missing = program(static_symbols(&["A"]));
    assert!(prepared_node(input.clone(), missing).is_err());

    let mut foreign = program(valid_symbols());
    foreign.output = LogicalMatchOutput::rows(
        RowsPerMatch::OneRow,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec!["C".into()]),
    );
    let error = prepared_node(input.clone(), foreign).unwrap_err();
    assert!(
        matches!(&error, DataFusionError::Plan(message) if message.contains("classifier output"))
    );
    let mut duplicate_output = program(valid_symbols());
    duplicate_output.output = LogicalMatchOutput::rows(
        RowsPerMatch::OneRow,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec!["A".into(), "A".into()]),
    );
    let error = prepared_node(input.clone(), duplicate_output).unwrap_err();
    assert!(
        matches!(&error, DataFusionError::Plan(message) if message.contains("duplicate symbol"))
    );

    let source = BoundMatchSource::try_new(
        &mut DefaultMatchRecognizePlanningContext::new(),
        input.clone(),
        BoundMatchSpec {
            pattern: pattern.clone(),
            symbols: vec!["A".to_string(), "B".to_string()],
            ..source_spec()
        },
        MatchRecognizePlanningCapabilities::default(),
    )?;
    let input = crate::planning::expressions::test_support::prepare_symbol_fields(
        input,
        ["A".into(), "B".into()],
    )?;
    let source = Arc::new(source);
    MatchRecognize::try_new_with_source(
        input.clone(),
        program(valid_symbols()),
        Arc::clone(&source),
    )?;

    let reordered = program(static_symbols(&["B", "A"]));
    let error =
        MatchRecognize::try_new_with_source(input, reordered, source).unwrap_err();
    assert!(
        matches!(&error, DataFusionError::Plan(message) if message == "MATCH_RECOGNIZE logical symbol order differs from canonical source order"),
        "{error}"
    );
    Ok(())
}

#[test]
fn checked_program_assigns_dense_ids_and_predicate_modes() -> Result<()> {
    for (symbol, needs_state) in [
        (LogicalSymbolInput::static_("A", lit(true)), false),
        (LogicalSymbolInput::incremental("A", lit(true)), true),
    ] {
        let checked = LogicalMatchProgram::try_new(LogicalMatchProgramInput {
            symbols: vec![symbol],
            match_aware: None,
            ..program_input()
        })?;
        assert_eq!(checked.match_aware().is_some(), needs_state);
        assert_eq!(checked.requires_match_aware_defines(), needs_state);
    }
    let input = managed_slot_input(1)?;
    let mut program = four_mode_program(vec![managed_sum("value", Some("C"))]);
    program.after_skip = AfterMatchSkip::ToLast("C".into());
    program.output = LogicalMatchOutput::rows(
        RowsPerMatch::OneRow,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec!["D".into(), "B".into()]),
    );

    let mut foreign_aggregate = program.clone();
    foreign_aggregate
        .match_aware
        .as_mut()
        .unwrap()
        .managed_aggregates[0] = managed_sum("value", Some("X"));
    assert!(prepared_node(input.clone(), foreign_aggregate).is_err());

    let mut invalid_hybrid = program.clone();
    invalid_hybrid.symbols[3] = LogicalSymbolInput::hybrid("D", lit(true), lit(true));
    assert!(prepared_node(input.clone(), invalid_hybrid).is_err());

    let node = prepared_node(input, program)?;
    let program = node.program();
    let aggregate = &program.managed_aggregates()[0];
    let logical_id = LogicalSymbolId::for_test;
    assert_eq!(aggregate.id().index(), 0);
    assert_eq!(aggregate.symbol(), Some(logical_id(2)));
    assert_eq!(program.after_skip_target(), Some(logical_id(2)));
    assert_eq!(
        program.output_spec().classifier_bitset_symbols(),
        ["D", "B"]
    );
    let expected = [
        SymbolEvalMode::Static,
        SymbolEvalMode::Incremental,
        SymbolEvalMode::Deferred,
        SymbolEvalMode::Hybrid,
    ];
    for (index, (symbol, mode)) in program.symbols().iter().zip(expected).enumerate() {
        assert_eq!(symbol.id().index(), index);
        assert_eq!(symbol.predicate().mode(), mode);
    }
    Ok(())
}

#[test]
fn programmatic_static_null_predicate_coerces_to_boolean_while_rejecting_non_boolean()
-> Result<()> {
    use datafusion::arrow::datatypes::Schema;
    use datafusion::common::{DFSchema, ScalarValue};
    use datafusion::logical_expr::EmptyRelation;

    let input = LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::try_from(Schema::new(vec![Field::new(
            "null_col",
            DataType::Null,
            true,
        )]))?),
    });
    for predicate in [lit(ScalarValue::Null), col("null_col")] {
        let mut program = program_input();
        program.symbols = vec![LogicalSymbolInput::static_("A", predicate.clone())];
        let node = prepared_node(input.clone(), program)?;
        assert_eq!(
            node.program().symbols()[0].predicate().static_expr(),
            Some(&Expr::Cast(Cast::new(
                Box::new(predicate),
                DataType::Boolean
            )))
        );
    }
    for (predicate, expected) in [
        (lit(1_i64), "must be Boolean, got Int64"),
        (lit("x"), "must be Boolean, got Utf8"),
    ] {
        let mut program = program_input();
        program.symbols = vec![LogicalSymbolInput::static_("A", predicate)];
        let error = prepared_node(input.clone(), program)
            .expect_err("non-Boolean non-Null static predicate must be rejected");
        assert!(error.to_string().contains(expected), "{error}");
    }
    Ok(())
}

#[test]
fn simplify_expressions_rewrites_demanded_static_defines() -> Result<()> {
    use datafusion::logical_expr::Extension;
    use datafusion::optimizer::simplify_expressions::SimplifyExpressions;
    use datafusion::optimizer::{Optimizer, OptimizerContext};

    let input = LogicalPlanBuilder::empty(false)
        .project([lit("abc").alias("s")])?
        .build()?;
    let arrow_cast_expr =
        datafusion::functions::core::arrow_cast().call(vec![lit("a"), lit("Utf8View")]);
    let mut program = program_input();
    program.symbols = vec![LogicalSymbolInput::demanded(
        "A",
        col("s").gt_eq(arrow_cast_expr),
    )];
    let node = prepared_node(input, program)?;
    let optimizer = Optimizer::with_rules(vec![Arc::new(SimplifyExpressions::new())]);
    let plan = LogicalPlan::Extension(Extension {
        node: Arc::new(node),
    });
    let LogicalPlan::Extension(extension) =
        optimizer.optimize(plan, &OptimizerContext::new(), |_, _| {})?
    else {
        panic!("expected MatchRecognize extension node");
    };
    let optimized = extension
        .node
        .as_any()
        .downcast_ref::<MatchRecognize>()
        .expect("expected MatchRecognize node");
    let demanded = optimized.program().symbols()[0]
        .demanded_expr()
        .expect("demanded symbol remains demanded");
    assert!(
        !demanded
            .clone()
            .unalias()
            .to_string()
            .contains("arrow_cast"),
        "SimplifyExpressions must simplify arrow_cast in demanded static defines: {demanded}"
    );
    Ok(())
}

fn prepared_node(
    input: LogicalPlan,
    program: LogicalMatchProgramInput,
) -> Result<MatchRecognize> {
    let input = crate::planning::expressions::test_support::prepare_symbol_fields(
        input,
        program.symbols.iter().map(|symbol| symbol.name.clone()),
    )?;
    MatchRecognize::try_new(input, program)
}
