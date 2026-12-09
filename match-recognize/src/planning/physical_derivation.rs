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

//! Derives the data needed to turn a logical `MatchRecognize` node into an
//! executable matcher.
//!
//! The logical node records query meaning. This module makes runtime choices:
//! it selects local or history evaluation and aggregate backends, compiles
//! predicates and binds register writers, and prepares bounded history inputs.

use crate::core::vm::RegisterWriter;
use crate::core::{MatchMetadataColumn, classifier_bits_col_name};
use crate::planning::deferred_program::{
    DeferredOperationSpec, DeferredProgramSpec, compile_deferred_program,
};
use crate::planning::expr_safety::{
    can_discard_scalar, can_precompute, scalar_ordering_type_is_safe,
    scalar_value_type_is_safe,
};
use crate::planning::hybrid_guard::LogicalHybridGuardExpr;
use crate::planning::logical::{
    ExtractionKind, InternalSlotOwner, LogicalMatchProgram, LogicalSymbol,
};
use crate::planning::predicate::{
    VmCompileContext, VmManagedPredicateColumn, VmMetadataComparisonColumn,
    VmPredicateInputColumn, VmPredicateInputRole, compile_direct_predicate,
    vm_type_from_data_type,
};
use crate::planning::vm_assembly::{
    AggregateAssembly, AssembledMatchVm, VmAssemblyDowngrade, assemble_match_vm_state,
    build_aggregate_assemblies,
};
use crate::planning::{
    ManagedAggregateBackend, MatchCompilerOptions, RoutedEvaluator, RoutedHistoryGuard,
    RoutedMatchProgram, RoutedPredicate, RoutedSymbol,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DFSchema, DataFusionError, Result, internal_err};
use datafusion::logical_expr::expr::WindowFunction;
use datafusion::logical_expr::type_coercion::functions::fields_with_udf;
use datafusion::logical_expr::{
    AggregateUDF, Expr, ExprSchemable, Volatility, WindowFunctionDefinition,
};
use std::collections::{BTreeMap, BTreeSet};

fn deferred_aggregate_is_infallible(
    udaf: &AggregateUDF,
    window: &WindowFunction,
    result_type: &DataType,
    history_schema: &DFSchema,
) -> bool {
    // LoweredAggregateBuilder instantiates accumulators lazily without
    // SingleDistinctToGroupBy, so DISTINCT aggregates can fail at execution
    // time and must not enable speculative Hybrid guard short-circuiting.
    if udaf.signature().volatility != Volatility::Immutable || window.params.distinct {
        return false;
    }
    let Ok(arg_fields) = window
        .params
        .args
        .iter()
        .map(|arg| arg.to_field(history_schema).map(|(_, field)| field))
        .collect::<Result<Vec<_>>>()
    else {
        return false;
    };
    let Ok(coerced_fields) = fields_with_udf(&arg_fields, udaf) else {
        return false;
    };
    // LoweredAggregateBuilder does not coerce aggregate arguments, so every
    // input must already match its coerced UDF type.
    if coerced_fields.len() != arg_fields.len()
        || !arg_fields
            .iter()
            .zip(&coerced_fields)
            .all(|(source, target)| source.data_type() == target.data_type())
    {
        return false;
    }
    if udaf == datafusion::functions_aggregate::count::count_udaf().as_ref() {
        return true;
    }
    if arg_fields.len() != 1 {
        return false;
    }
    if udaf == datafusion::functions_aggregate::sum::sum_udaf().as_ref() {
        return matches!(
            result_type,
            DataType::Int64 | DataType::UInt64 | DataType::Float64
        );
    }
    if udaf == datafusion::functions_aggregate::average::avg_udaf().as_ref() {
        return *result_type == DataType::Float64;
    }
    if udaf == datafusion::functions_aggregate::min_max::min_udaf().as_ref()
        || udaf == datafusion::functions_aggregate::min_max::max_udaf().as_ref()
    {
        return arg_fields[0].data_type() == result_type
            && !result_type.is_null()
            && scalar_ordering_type_is_safe(result_type);
    }
    if udaf == datafusion::functions_aggregate::bool_and_or::bool_and_udaf().as_ref()
        || udaf == datafusion::functions_aggregate::bool_and_or::bool_or_udaf().as_ref()
    {
        return *result_type == DataType::Boolean;
    }
    if udaf == datafusion::functions_aggregate::first_last::first_value_udaf().as_ref()
        || udaf == datafusion::functions_aggregate::first_last::last_value_udaf().as_ref()
    {
        return arg_fields[0].data_type() == result_type
            && scalar_value_type_is_safe(result_type)
            && window.params.order_by.iter().all(|sort| {
                sort.expr
                    .get_type(history_schema)
                    .is_ok_and(|data_type| scalar_ordering_type_is_safe(&data_type))
            });
    }
    false
}

fn deferred_operation_is_safe(
    operation: &DeferredOperationSpec,
    history_schema: &DFSchema,
) -> bool {
    let Expr::WindowFunction(window) = operation.expr() else {
        return false;
    };
    let WindowFunctionDefinition::AggregateUDF(udaf) = &window.fun else {
        return false;
    };
    if operation.expr().is_volatile()
        || !deferred_aggregate_is_infallible(
            udaf.as_ref(),
            window.as_ref(),
            operation.result_field().data_type(),
            history_schema,
        )
    {
        return false;
    }
    let safe_scalar = |expr: &Expr| can_discard_scalar(expr, Some(history_schema));
    window.params.args.iter().all(safe_scalar)
        && window.params.filter.as_deref().is_none_or(|filter| {
            safe_scalar(filter)
                && matches!(filter.get_type(history_schema), Ok(DataType::Boolean))
        })
        && window
            .params
            .order_by
            .iter()
            .all(|sort| safe_scalar(&sort.expr))
}

fn deferred_predicate_is_safe(
    predicate: &crate::planning::deferred_program::DeferredPredicateSpec,
    deferred: &DeferredProgramSpec,
) -> bool {
    if !can_discard_scalar(
        predicate.expr(),
        Some(deferred.predicate_input_schema().as_ref()),
    ) {
        return false;
    }
    // Deferred checks evaluate only their own operations and direct history values.
    let history_schema = deferred.history_schema().as_ref();
    predicate.extra_ordinals().iter().all(|&index| {
        history_schema
            .fields()
            .get(index)
            .is_some_and(|field| scalar_value_type_is_safe(field.data_type()))
    }) && predicate.operation_indices().iter().all(|&index| {
        deferred_operation_is_safe(&deferred.operations()[index], history_schema)
    })
}

fn route_symbol(
    logical: &LogicalSymbol,
    writers: Vec<RegisterWriter>,
    context: &VmCompileContext,
    input_schema: &DFSchema,
    deferred: Option<&DeferredProgramSpec>,
) -> RoutedSymbol {
    let predicate = logical.predicate();
    let local = logical.demanded_expr().or_else(|| predicate.local_expr());
    let routed_predicate = local
        .map(|expr| {
            compile_direct_predicate(expr, context)
                .map(RoutedPredicate::Direct)
                .unwrap_or_else(RoutedPredicate::Rejected)
        })
        .unwrap_or(RoutedPredicate::NotApplicable);
    let hybrid_guard = predicate.hybrid_guard().filter(|_| {
        // Looking past an unresolved operand can evaluate a later term
        // early or skip the unresolved term. Prove both the local scalar
        // expression and the deferred predicate (including every shared
        // deferred operation's aggregate, arguments, FILTER, and ORDER BY)
        // safe before allowing speculative short-circuiting.
        let local_safe = local.is_some_and(|expr| {
            !expr.is_volatile() && can_precompute(expr, input_schema)
        });
        local_safe
            && deferred.is_some_and(|deferred| {
                deferred.predicates()[logical.id().index()]
                    .as_ref()
                    .is_some_and(|predicate| {
                        deferred_predicate_is_safe(predicate, deferred)
                    })
            })
    });
    let evaluator = if predicate.deferred_expr().is_some() {
        RoutedEvaluator::History {
            local_guard: local.cloned().map(|source| RoutedHistoryGuard {
                source,
                // Keep the guard disabled when speculative evaluation
                // cannot prove the same error scope in both bindings.
                expression: hybrid_guard
                    .cloned()
                    .unwrap_or(LogicalHybridGuardExpr::Unknown),
            }),
        }
    } else if let Some(local) = local {
        RoutedEvaluator::Local(local.clone())
    } else {
        RoutedEvaluator::Static
    };
    RoutedSymbol::new(logical.id(), evaluator, writers, routed_predicate)
}

fn vm_predicate_inputs(
    program: &LogicalMatchProgram,
    input_schema: &DFSchema,
) -> Result<Vec<VmPredicateInputColumn>> {
    let mut claimed_names = BTreeSet::new();
    let mut inputs = Vec::new();
    let mut next_static_predicate_idx = 0;
    let mut next_static_scalar_idx = 0;

    for requirement in program.matcher_input_slots() {
        let owner = requirement.owner();
        let name = program.internal_slot_name(owner).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "MATCH_RECOGNIZE routed compiler has no name for matcher slot {owner:?}"
            ))
        })?;
        claimed_names.insert(name.clone());
        let role = match owner {
            InternalSlotOwner::ManagedAggregate(_)
            | InternalSlotOwner::SymbolResult(_) => continue,
            InternalSlotOwner::StaticExtraction(id) => {
                match program.static_extractions()[id.index()].kind() {
                    ExtractionKind::BooleanAnd | ExtractionKind::BooleanOr => {
                        let bool_idx = next_static_predicate_idx;
                        next_static_predicate_idx += 1;
                        VmPredicateInputRole::StaticPredicate { bool_idx }
                    }
                    ExtractionKind::Scalar => {
                        let scalar_idx = next_static_scalar_idx;
                        next_static_scalar_idx += 1;
                        VmPredicateInputRole::StaticScalar { scalar_idx }
                    }
                }
            }
        };
        inputs.push(VmPredicateInputColumn::new(
            name,
            vm_type_from_data_type(requirement.data_type(), requirement.nullable()),
            role,
        ));
    }

    claimed_names.extend(
        MatchMetadataColumn::all()
            .into_iter()
            .map(|metadata| metadata.as_ref().to_string()),
    );
    for (metadata, role) in [
        (
            MatchMetadataColumn::MatchNumber,
            VmMetadataComparisonColumn::MatchNumber,
        ),
        (
            MatchMetadataColumn::MatchSequenceNumber,
            VmMetadataComparisonColumn::MatchSequenceNumber,
        ),
    ] {
        let name = metadata.as_ref().to_string();
        inputs.push(VmPredicateInputColumn::new(
            name,
            vm_type_from_data_type(&metadata.data_type(), metadata.is_nullable()),
            VmPredicateInputRole::Metadata(role),
        ));
    }

    for symbol in program.symbols() {
        let name = classifier_bits_col_name(symbol.name());
        claimed_names.insert(name.clone());
        inputs.push(VmPredicateInputColumn::new(
            name,
            vm_type_from_data_type(&DataType::Boolean, true),
            VmPredicateInputRole::Classifier,
        ));
    }

    let mut row_name_counts = BTreeMap::new();
    for field in input_schema.fields() {
        *row_name_counts.entry(field.name().as_str()).or_insert(0) += 1;
    }
    for field in input_schema.fields() {
        if claimed_names.insert(field.name().clone()) {
            // Qualified input columns can share a basename. The plan binds by
            // name, so retain one unsupported descriptor instead of choosing
            // a field or rejecting predicates that only read unique sources.
            let ty = if row_name_counts[field.name().as_str()] == 1 {
                vm_type_from_data_type(field.data_type(), field.is_nullable())
            } else {
                None
            };
            inputs.push(VmPredicateInputColumn::new(
                field.name().to_string(),
                ty,
                VmPredicateInputRole::RowValue,
            ));
        }
    }
    Ok(inputs)
}

/// Compile all evaluator, aggregate, predicate, and state-update decisions.
pub fn compile_match_program(
    program: &LogicalMatchProgram,
    input_schema: &DFSchema,
    options: MatchCompilerOptions,
) -> Result<RoutedMatchProgram> {
    let input_columns = vm_predicate_inputs(program, input_schema)?;
    let context = predicate_compile_context(program, &input_columns)?;
    let deferred = compile_deferred_program(program, input_schema)?;
    let mut aggregates = build_aggregate_assemblies(program, input_schema, options);
    let outcome = assemble_match_vm_state(program, &aggregates, input_schema);
    let (assembly, downgrade_reason) =
        cohere_match_vm_state(program.symbols().len(), &mut aggregates, outcome);
    let AssembledMatchVm {
        register_writers,
        register_layout,
    } = assembly;
    if register_writers.len() != program.symbols().len() {
        return internal_err!(
            "MATCH_RECOGNIZE routed symbol tables are misaligned: logical={}, state={}",
            program.symbols().len(),
            register_writers.len()
        );
    }
    let symbols = program
        .symbols()
        .iter()
        .zip(register_writers)
        .map(|(symbol, writers)| {
            route_symbol(symbol, writers, &context, input_schema, deferred.as_ref())
        })
        .collect();
    let aggregates = aggregates
        .into_iter()
        .map(AggregateAssembly::into_routed)
        .collect();
    RoutedMatchProgram::try_new(
        symbols,
        aggregates,
        register_layout,
        downgrade_reason,
        deferred,
    )
}

fn cohere_match_vm_state(
    symbol_count: usize,
    aggregates: &mut [AggregateAssembly],
    outcome: Result<AssembledMatchVm, VmAssemblyDowngrade>,
) -> (AssembledMatchVm, Option<VmAssemblyDowngrade>) {
    match outcome {
        Ok(assembly) => (assembly, None),
        Err(reason) => {
            for aggregate in aggregates.iter_mut() {
                aggregate.backend = ManagedAggregateBackend::Accumulator;
            }
            log::warn!(
                "MATCH_RECOGNIZE VM assembly downgraded register aggregates: {reason:?}"
            );
            (
                AssembledMatchVm::empty(symbol_count, aggregates.len()),
                Some(reason),
            )
        }
    }
}

/// Exact predicate source descriptors for one match program.
fn predicate_compile_context(
    program: &LogicalMatchProgram,
    input_columns: &[VmPredicateInputColumn],
) -> Result<VmCompileContext> {
    VmCompileContext::try_new(
        managed_predicate_columns(program)?,
        input_columns.to_vec(),
        Default::default(),
    )
    .map_err(|error| {
        DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE predicate inputs failed validation: {error:?}"
        ))
    })
}

fn managed_predicate_columns(
    program: &LogicalMatchProgram,
) -> Result<Vec<VmManagedPredicateColumn>> {
    let aggregates = program.managed_aggregates();
    let mut columns = vec![None; aggregates.len()];
    for requirement in program.matcher_input_slots() {
        let InternalSlotOwner::ManagedAggregate(id) = requirement.owner() else {
            continue;
        };
        let index = id.index();
        let Some(aggregate) = aggregates
            .get(index)
            .filter(|aggregate| aggregate.id() == id)
        else {
            return internal_err!(
                "MATCH_RECOGNIZE managed predicate slot {index} has no dense aggregate owner"
            );
        };
        if columns[index].is_some() {
            return internal_err!(
                "MATCH_RECOGNIZE managed predicate slot {index} is declared more than once"
            );
        }
        columns[index] = Some(VmManagedPredicateColumn::new(
            index,
            aggregate.column_name(),
            vm_type_from_data_type(requirement.data_type(), requirement.nullable())
                .map(|ty| ty.scalar),
        ));
    }
    columns
        .into_iter()
        .enumerate()
        .map(|(index, column)| {
            column.ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE managed aggregate {index} has no predicate input slot"
                ))
            })
        })
        .collect()
}

#[cfg(test)]
mod match_vm_plan_tests {
    use std::sync::Arc;

    use crate::core::vm::{AggregateLayout, MAX_REGISTERS, RegisterLayout, VmTier};
    use crate::core::{
        AfterMatchSkip, MatchRecognizeOutputSpec, Pattern, RowsPerMatch, Symbol,
        classifier_bits_col_name,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Schema, UnionFields, UnionMode};
    use datafusion::common::{DFSchema, Result, ScalarValue};
    use datafusion::functions_aggregate::array_agg::array_agg_udaf;
    use datafusion::functions_aggregate::average::avg_udaf;
    use datafusion::functions_aggregate::count::{count, count_udaf};
    use datafusion::functions_aggregate::first_last::{
        first_value_udaf, last_value_udaf,
    };
    use datafusion::functions_aggregate::min_max::{max_udaf, min_udaf};
    use datafusion::functions_aggregate::sum::{sum, sum_udaf};
    use datafusion::logical_expr::expr::{Cast, WindowFunction};
    use datafusion::logical_expr::{
        AggregateUDF, EmptyRelation, Expr, LogicalPlan, WindowFunctionDefinition, col,
        lit,
    };

    use super::{
        AggregateAssembly, AssembledMatchVm, LogicalHybridGuardExpr,
        ManagedAggregateBackend, MatchCompilerOptions, RoutedMatchProgram,
        VmAssemblyDowngrade, build_aggregate_assemblies, cohere_match_vm_state,
        compile_match_program, deferred_aggregate_is_infallible,
    };
    use crate::planning::logical::{
        LogicalMatchOutput, LogicalMatchProgram, LogicalMatchProgramInput,
        LogicalSymbolInput, ManagedAggregateInput, MatchRecognize,
    };

    fn list_of(element: DataType) -> DataType {
        DataType::List(Arc::new(Field::new("item", element, true)))
    }

    fn run_end_type() -> DataType {
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new("values", DataType::Int64, true)),
        )
    }

    fn a_mask() -> Expr {
        col(classifier_bits_col_name("A"))
    }

    fn agg_window_fn(udaf: Arc<AggregateUDF>, arg: Expr) -> WindowFunction {
        WindowFunction::new(WindowFunctionDefinition::AggregateUDF(udaf), vec![arg])
    }

    fn agg_window(
        udaf: Arc<AggregateUDF>,
        arg: Expr,
        filter: Option<Expr>,
        order_by: Option<Expr>,
    ) -> Expr {
        let mut window = agg_window_fn(udaf, arg);
        window.params.filter = filter.map(Box::new);
        if let Some(sort) = order_by {
            window.params.order_by = vec![sort.sort(true, true)];
        }
        Expr::WindowFunction(Box::new(window))
    }

    fn sum_window(arg: Expr, filter: Option<Expr>, order_by: Option<Expr>) -> Expr {
        agg_window(sum_udaf(), arg, filter, order_by)
    }

    fn distinct_window(udaf: Arc<AggregateUDF>, arg: Expr) -> Expr {
        let mut window = agg_window_fn(udaf, arg);
        window.params.distinct = true;
        Expr::WindowFunction(Box::new(window))
    }

    fn b_guard_expr(deferred: Expr) -> Expr {
        deferred.or(col("ord").eq(lit(2_i64)))
    }

    fn expected_active_guard() -> LogicalHybridGuardExpr {
        LogicalHybridGuardExpr::Or(
            Box::new(LogicalHybridGuardExpr::Unknown),
            Box::new(LogicalHybridGuardExpr::Local(col("ord").eq(lit(2_i64)))),
        )
    }

    fn mixed_aggregates() -> Vec<AggregateAssembly> {
        let Expr::AggregateFunction(count) = count(lit(1_i64)) else {
            unreachable!()
        };
        let program = LogicalMatchProgram::try_new(LogicalMatchProgramInput {
            partition_by: vec![],
            order_by: vec![],
            after_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".into())),
            symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
            match_aware: crate::planning::logical::ExecutableMatchProgramInput::new(
                vec![],
                vec![
                    ManagedAggregateInput::new(count.clone(), None),
                    ManagedAggregateInput::new(count, None),
                ],
            ),
            output: LogicalMatchOutput::rows(
                RowsPerMatch::OneRow,
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
            ),
            symbol_relationships: Default::default(),
        })
        .unwrap();
        let mut aggregates = build_aggregate_assemblies(
            &program,
            &DFSchema::empty(),
            MatchCompilerOptions::default(),
        );
        aggregates[1].backend = ManagedAggregateBackend::Accumulator;
        aggregates
    }

    #[test]
    fn assembly_failure_atomically_downgrades_all_register_routes() {
        let mut aggregates = mixed_aggregates();
        let reason = VmAssemblyDowngrade::RegisterCapacity {
            aggregate_id: 0,
            used: MAX_REGISTERS,
            required: 1,
            capacity: MAX_REGISTERS,
        };

        let (assembly, downgrade_reason) =
            cohere_match_vm_state(2, &mut aggregates, Err(reason.clone()));

        let AssembledMatchVm {
            register_writers: symbols,
            register_layout: layout,
        } = assembly;
        assert!(aggregates.iter().all(|aggregate| {
            aggregate.backend == ManagedAggregateBackend::Accumulator
        }));
        assert_eq!(downgrade_reason, Some(reason));
        assert!(symbols.iter().all(Vec::is_empty));
        assert_eq!(layout.vm_tier(), VmTier::Compact);
        assert_eq!(
            layout.aggregates(),
            vec![AggregateLayout::default(); aggregates.len()]
        );
    }

    #[test]
    fn mixed_accumulator_and_standard_navigation_preserves_register_routes() {
        let mut aggregates = mixed_aggregates();
        let assembly = AssembledMatchVm {
            register_writers: vec![Vec::new(); 2],
            register_layout: RegisterLayout::builder(
                0,
                vec![AggregateLayout::default(); aggregates.len()],
            )
            .vm_tier(VmTier::Standard)
            .try_build()
            .unwrap(),
        };

        let (assembly, downgrade_reason) =
            cohere_match_vm_state(2, &mut aggregates, Ok(assembly));

        assert_eq!(aggregates[0].backend, ManagedAggregateBackend::Registers);
        assert_eq!(aggregates[1].backend, ManagedAggregateBackend::Accumulator);
        assert_eq!(downgrade_reason, None);
        let AssembledMatchVm {
            register_writers: symbols,
            register_layout: layout,
        } = assembly;
        assert_eq!(layout.vm_tier(), VmTier::Standard);
        assert!(symbols.iter().all(Vec::is_empty));
        assert_eq!(
            layout.aggregates(),
            vec![AggregateLayout::default(); aggregates.len()]
        );
    }

    fn compile_hybrid_b_routed_with_schema(
        extra_fields: Vec<Field>,
        a_deferred: Expr,
        b_deferred_lhs: Expr,
        options: MatchCompilerOptions,
    ) -> Result<RoutedMatchProgram> {
        let mut fields = vec![
            Field::new("ord", DataType::Int64, false),
            Field::new("x", DataType::Int64, false),
            Field::new("__mr_managed_agg_0", DataType::Int64, true),
        ];
        fields.extend(extra_fields);
        let input_schema = Arc::new(DFSchema::try_from(Schema::new(fields))?);
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::clone(&input_schema),
        });
        let Expr::AggregateFunction(sum_x) = sum(col("x")) else {
            unreachable!()
        };
        let node = MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern: Pattern::Concat(vec![
                    Pattern::Symbol(Symbol::Named("A".into())),
                    Pattern::Symbol(Symbol::Named("B".into())),
                ]),
                symbols: vec![
                    LogicalSymbolInput::deferred("A", a_deferred),
                    LogicalSymbolInput::hybrid(
                        "B",
                        b_guard_expr(col("__mr_managed_agg_0").gt(lit(0_i64))),
                        b_guard_expr(b_deferred_lhs),
                    ),
                ],
                match_aware: crate::planning::logical::ExecutableMatchProgramInput::new(
                    vec![],
                    vec![ManagedAggregateInput::new(sum_x, Some("A".into()))],
                ),
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::OneRow,
                    MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                ),
                symbol_relationships: Default::default(),
            },
        )?;
        compile_match_program(node.program(), input_schema.as_ref(), options)
    }

    fn compile_hybrid_b_guard_with_schema(
        extra_fields: Vec<Field>,
        a_deferred: Expr,
        b_deferred_lhs: Expr,
    ) -> Result<LogicalHybridGuardExpr> {
        let routed = compile_hybrid_b_routed_with_schema(
            extra_fields,
            a_deferred,
            b_deferred_lhs,
            MatchCompilerOptions::default(),
        )?;
        Ok(routed.symbols()[1]
            .evaluator()
            .hybrid_guard()
            .expect("B must retain Hybrid route")
            .clone())
    }

    fn safe_a_deferred() -> Expr {
        sum_window(col("x"), None, None).gt(lit(0_i64))
    }

    fn compile_hybrid_b_guard(b_deferred_lhs: Expr) -> Result<LogicalHybridGuardExpr> {
        compile_hybrid_b_guard_with_schema(vec![], safe_a_deferred(), b_deferred_lhs)
    }

    fn compile_hybrid_b_guard_with_field(
        name: &str,
        ty: DataType,
        b_deferred_lhs: Expr,
    ) -> Result<LogicalHybridGuardExpr> {
        compile_hybrid_b_guard_with_schema(
            vec![Field::new(name, ty, true)],
            safe_a_deferred(),
            b_deferred_lhs,
        )
    }

    #[test]
    fn hybrid_guard_checks_shared_deferred_operation_safety() -> Result<()> {
        let random = || datafusion::functions::math::random().call(vec![]);
        let x_as_f64 = || Expr::Cast(Cast::new(Box::new(col("x")), DataType::Float64));
        let active = expected_active_guard();
        let unknown = LogicalHybridGuardExpr::Unknown;
        let safe_b = sum_window(col("x"), Some(a_mask()), None).gt(lit(0_i64));

        assert_eq!(compile_hybrid_b_guard(safe_b.clone())?, active);

        // A fallible operation demanded only by A cannot disable B's guard.
        let fallible_a = sum_window(lit(10_i64) / col("x"), None, None).gt(lit(0_i64));
        assert_eq!(
            compile_hybrid_b_guard_with_schema(vec![], fallible_a, safe_b.clone())?,
            active,
            "unreferenced fallible deferred operation must preserve Hybrid guard"
        );

        // Coerced AVG(CAST(x AS Float64)) and typed Boolean(None) filter keep the
        // guard; uncoerced AVG(Int64) disables it because LoweredAggregateBuilder
        // does not coerce args.
        for safe_expr in [
            agg_window(avg_udaf(), x_as_f64(), Some(a_mask()), None).gt(lit(0.0_f64)),
            sum_window(col("x"), Some(lit(ScalarValue::Boolean(None))), None)
                .gt(lit(0_i64)),
        ] {
            assert_eq!(compile_hybrid_b_guard(safe_expr)?, active);
        }

        for (label, unsafe_b) in [
            (
                "fallible arg",
                sum_window(lit(10_i64) / col("x"), Some(a_mask()), None).gt(lit(0_i64)),
            ),
            (
                "fallible filter",
                sum_window(
                    col("x"),
                    Some((lit(10_i64) / col("x")).gt(lit(0_i64))),
                    None,
                )
                .gt(lit(0_i64)),
            ),
            (
                "non-boolean filter",
                sum_window(col("x"), Some(col("x")), None).gt(lit(0_i64)),
            ),
            (
                "untyped null filter",
                sum_window(col("x"), Some(lit(ScalarValue::Null)), None).gt(lit(0_i64)),
            ),
            (
                "untyped null filter on FIRST_VALUE",
                agg_window(
                    first_value_udaf(),
                    col("x"),
                    Some(lit(ScalarValue::Null)),
                    None,
                )
                .gt(lit(0_i64)),
            ),
            (
                "fallible order_by",
                sum_window(col("x"), Some(a_mask()), Some(lit(10_i64) / col("x")))
                    .gt(lit(0_i64)),
            ),
            (
                "volatile arg",
                sum_window(random(), Some(a_mask()), None).gt(lit(0.0_f64)),
            ),
            (
                "volatile filter",
                sum_window(col("x"), Some(random().gt(lit(0.0_f64))), None)
                    .gt(lit(0_i64)),
            ),
            (
                "volatile order_by",
                sum_window(col("x"), Some(a_mask()), Some(random())).gt(lit(0_i64)),
            ),
            (
                "uncoerced AVG(Int64)",
                agg_window(avg_udaf(), col("x"), Some(a_mask()), None).gt(lit(0.0_f64)),
            ),
            (
                "unproven aggregate UDAF",
                agg_window(array_agg_udaf(), col("x"), None, None).is_not_null(),
            ),
            (
                "SUM(DISTINCT Int64)",
                distinct_window(sum_udaf(), col("x")).gt(lit(0_i64)),
            ),
            (
                "AVG(DISTINCT Float64)",
                distinct_window(avg_udaf(), x_as_f64()).gt(lit(0.0_f64)),
            ),
            (
                "COUNT(DISTINCT Int64)",
                distinct_window(count_udaf(), col("x")).gt(lit(0_i64)),
            ),
        ] {
            assert_eq!(
                compile_hybrid_b_guard(unsafe_b)?,
                unknown,
                "{label} must disable speculative Hybrid guard short-circuiting"
            );
        }

        // DataType::Null column filters fail in BoundHistoryProgram::prepare_inputs.
        assert_eq!(
            compile_hybrid_b_guard_with_field(
                "null_flag",
                DataType::Null,
                agg_window(first_value_udaf(), col("x"), Some(col("null_flag")), None)
                    .gt(lit(0_i64)),
            )?,
            unknown,
            "DataType::Null column filter must disable Hybrid guard"
        );

        // FIRST_VALUE / LAST_VALUE ORDER BY accepts scalar keys and rejects
        // nested, Dictionary, and RunEndEncoded sort keys.
        let int_list = list_of(DataType::Int64);
        let run_end = run_end_type();
        let list_run_end = list_of(run_end.clone());
        let struct_with_list = DataType::Struct(
            vec![Arc::new(Field::new("a", int_list.clone(), true))].into(),
        );
        let dictionary =
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        for (label, key_type, expect_active) in [
            ("scalar Int64", DataType::Int64, true),
            ("nested List<List<Int64>>", list_of(int_list), false),
            ("Struct<List<Int64>>", struct_with_list, false),
            ("Dictionary", dictionary, false),
            ("RunEndEncoded", run_end.clone(), false),
        ] {
            let expected = if expect_active { &active } else { &unknown };
            for udaf in [first_value_udaf(), last_value_udaf()] {
                let actual = compile_hybrid_b_guard_with_field(
                    "k",
                    key_type.clone(),
                    agg_window(
                        Arc::clone(&udaf),
                        col("x"),
                        Some(a_mask()),
                        Some(col("k")),
                    )
                    .gt(lit(0_i64)),
                )?;
                assert_eq!(&actual, expected, "{} ORDER BY {label}", udaf.name());
            }
        }

        // FIRST_VALUE / LAST_VALUE on RunEndEncoded (directly or nested) must
        // suppress the Hybrid guard while Int64 keeps it active.
        for udaf in [first_value_udaf(), last_value_udaf()] {
            assert_eq!(
                compile_hybrid_b_guard(
                    agg_window(Arc::clone(&udaf), col("x"), Some(a_mask()), None)
                        .is_not_null()
                )?,
                active
            );
            for (label, extra_type) in [
                ("RunEndEncoded", run_end.clone()),
                ("List<RunEndEncoded>", list_run_end.clone()),
            ] {
                assert_eq!(
                    compile_hybrid_b_guard_with_field(
                        "ree",
                        extra_type,
                        agg_window(Arc::clone(&udaf), col("ree"), Some(a_mask()), None)
                            .is_not_null(),
                    )?,
                    unknown,
                    "{}({label}) must disable Hybrid guard",
                    udaf.name()
                );
            }
        }

        // Only RunEndEncoded extras demanded by B disable B's Hybrid guard.
        for (label, extra_type) in [
            ("RunEndEncoded", run_end),
            ("List<RunEndEncoded>", list_run_end),
        ] {
            assert_eq!(
                compile_hybrid_b_guard_with_field(
                    "ree",
                    extra_type.clone(),
                    safe_b.clone().and(col("ree").is_not_null()),
                )?,
                unknown,
                "{label} in B predicate_extras must disable Hybrid guard"
            );
            assert_eq!(
                compile_hybrid_b_guard_with_schema(
                    vec![Field::new("ree", extra_type, true)],
                    safe_a_deferred().and(col("ree").is_not_null()),
                    safe_b.clone(),
                )?,
                active,
                "{label} in A predicate_extras must preserve B Hybrid guard"
            );
        }
        Ok(())
    }

    #[test]
    fn deferred_aggregate_infallibility_matrix() -> Result<()> {
        let union_type = DataType::Union(
            UnionFields::from_iter([(
                0,
                Arc::new(Field::new("value", DataType::Int64, true)),
            )]),
            UnionMode::Dense,
        );
        let int_list = list_of(DataType::Int64);
        let run_end = run_end_type();
        let list_run_end = list_of(run_end.clone());
        let schema = DFSchema::try_from(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("f32", DataType::Float32, false),
            Field::new("f64", DataType::Float64, false),
            Field::new("u", union_type, true),
            Field::new("null_col", DataType::Null, true),
            Field::new("list_i64", int_list.clone(), true),
            Field::new("ree", run_end.clone(), true),
            Field::new("list_ree", list_run_end.clone(), true),
        ]))?;

        let check = |udaf: &Arc<AggregateUDF>,
                     arg_col: &str,
                     order_col: Option<&str>,
                     distinct: bool,
                     result_type: &DataType| {
            let mut window = agg_window_fn(Arc::clone(udaf), col(arg_col));
            window.params.distinct = distinct;
            if let Some(order_col) = order_col {
                window.params.order_by = vec![col(order_col).sort(true, true)];
            }
            deferred_aggregate_is_infallible(udaf.as_ref(), &window, result_type, &schema)
        };

        for (udaf, arg_col, result_type) in [
            (sum_udaf(), "x", DataType::Int64),
            (sum_udaf(), "f64", DataType::Float64),
            (avg_udaf(), "f64", DataType::Float64),
            (count_udaf(), "x", DataType::Int64),
            (count_udaf(), "list_i64", DataType::Int64),
            (min_udaf(), "x", DataType::Int64),
            (max_udaf(), "x", DataType::Int64),
        ] {
            assert!(
                check(&udaf, arg_col, None, false, &result_type),
                "non-distinct {}({arg_col}) should remain infallible",
                udaf.name()
            );
            assert!(
                !check(&udaf, arg_col, None, true, &result_type),
                "DISTINCT {}({arg_col}) must not be treated as infallible",
                udaf.name()
            );
        }

        for (udaf, arg_col, result_type) in [
            (sum_udaf(), "f64", DataType::Float32),
            (sum_udaf(), "f32", DataType::Float64),
            (min_udaf(), "null_col", DataType::Null),
            (max_udaf(), "null_col", DataType::Null),
        ] {
            assert!(
                !check(&udaf, arg_col, None, false, &result_type),
                "{}({arg_col})->{result_type} must not be infallible",
                udaf.name()
            );
        }

        for udaf in [first_value_udaf(), last_value_udaf()] {
            for (arg_col, order_col, result_type, expected) in [
                ("x", None, DataType::Int64, true),
                ("list_i64", None, int_list.clone(), true),
                ("ree", None, run_end.clone(), false),
                ("list_ree", None, list_run_end.clone(), false),
                ("x", Some("u"), DataType::Int64, false),
            ] {
                assert_eq!(
                    check(&udaf, arg_col, order_col, false, &result_type),
                    expected,
                    "{}({arg_col}, order={order_col:?})",
                    udaf.name()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn hybrid_symbol_preserves_guard_with_accumulator_state() -> Result<()> {
        let routed = compile_hybrid_b_routed_with_schema(
            vec![],
            safe_a_deferred(),
            sum_window(col("x"), None, None).gt(lit(0_i64)),
            MatchCompilerOptions::new(true),
        )?;
        assert_eq!(
            routed.aggregates()[0].backend(),
            ManagedAggregateBackend::Accumulator
        );
        assert_eq!(
            routed.symbols()[1].evaluator().hybrid_guard(),
            Some(&expected_active_guard())
        );
        Ok(())
    }
}
