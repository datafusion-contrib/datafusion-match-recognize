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

use crate::core::metadata::MatchMetadataColumn;
use crate::core::vm::NavigationSource;
use std::{collections::HashMap, sync::Arc};

use crate::core::vm::{
    AggregateKind, AggregateLayout, AggregateValueSource, MAX_REGISTERS, NavSlotInfo,
    NavigationLayout, NavigationLocation, NavigationValueDomain, PrevBufferInfo,
    RegisterLayout, RegisterWriter, SlotValueType, VmTier,
};
use crate::core::{
    AfterMatchSkip, MatchRecognizeOutputSpec, Pattern, RowsPerMatch, Symbol,
};
use crate::planning::logical::{
    ExtractionKind, LogicalMatchOutput, LogicalMatchProgram, LogicalMatchProgramInput,
    LogicalSymbolInput, ManagedAggregateInput, StaticExtractionInput,
};
use crate::planning::predicate::{
    DirectPredicatePlan, PredicateNode, VmBinaryOp, VmCompileError, VmLiteral,
    VmScalarType, VmSourceRef, VmType,
};
use crate::planning::{
    ManagedAggregate, ManagedAggregateBackend, MatchCompilerOptions, NamedExpr,
    RoutedPredicate, compile_match_program,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{DFSchema, ScalarValue, TableReference};
use datafusion::functions_aggregate::count::count;
use datafusion::functions_aggregate::sum::sum;
use datafusion::logical_expr::{Expr, ExprSchemable, col, lit};

use super::super::{
    AssembledMatchVm, VmAssemblyDowngrade, assemble_match_vm_state,
    build_aggregate_assemblies,
};
use super::support::{
    TestNavigationAggregate, make_int64_schema, make_managed_aggregate,
    make_same_name_custom_aggregate, make_vm_max_aggregate, make_vm_navigation_aggregate,
    make_vm_prev_aggregate, make_vm_sum_aggregate,
};
use crate::planning::SymbolRelationships;

fn schema_with_int64_managed_placeholders(count: usize) -> DFSchema {
    let mut fields = vec![Field::new("value", DataType::Int64, false)];
    fields.extend(
        (0..count).map(|id| {
            Field::new(format!("__mr_managed_agg_{id}"), DataType::Int64, true)
        }),
    );
    DFSchema::try_from(Arc::new(Schema::new(fields))).unwrap()
}

fn schema_with_column(name: &str, data_type: DataType) -> DFSchema {
    schema_with_named_columns([(name, data_type, true)])
}

fn schema_with_named_columns<N: AsRef<str>>(
    columns: impl IntoIterator<Item = (N, DataType, bool)>,
) -> DFSchema {
    DFSchema::try_from(Arc::new(Schema::new(
        columns
            .into_iter()
            .map(|(name, data_type, nullable)| {
                Field::new(name.as_ref(), data_type, nullable)
            })
            .collect::<Vec<_>>(),
    )))
    .unwrap()
}

fn define(name: &str, expr: Expr) -> NamedExpr {
    (expr, name).into()
}

fn cast_expr(expr: Expr, data_type: DataType) -> Expr {
    Expr::Cast(datafusion::logical_expr::expr::Cast::new(
        Box::new(expr),
        data_type,
    ))
}

fn schema_with_float_columns(names: &[&str]) -> DFSchema {
    schema_with_named_columns(names.iter().map(|name| (*name, DataType::Float64, true)))
}

fn schema_with_case_insensitive_duplicate() -> DFSchema {
    DFSchema::new_with_metadata(
        vec![
            (
                Some(TableReference::bare("left")),
                Arc::new(Field::new("Value", DataType::Int64, true)),
            ),
            (
                Some(TableReference::bare("right")),
                Arc::new(Field::new("value", DataType::Int64, true)),
            ),
        ],
        HashMap::new(),
    )
    .unwrap()
}

fn logical_program(
    aggregates: &[ManagedAggregate],
    defines: &[NamedExpr],
    symbols: &[String],
    schema: &DFSchema,
) -> LogicalMatchProgram {
    let mut static_extractions = Vec::new();
    if schema
        .fields()
        .iter()
        .any(|field| field.name() == "__mr_static_predicate_and_0")
    {
        static_extractions.push(StaticExtractionInput::new(
            lit(true),
            ExtractionKind::BooleanAnd,
            symbols.to_vec(),
        ));
    }
    if schema
        .fields()
        .iter()
        .any(|field| field.name() == "__mr_static_scalar_0")
    {
        static_extractions.push(StaticExtractionInput::new(
            lit(0_i64),
            ExtractionKind::Scalar,
            symbols.to_vec(),
        ));
    }
    LogicalMatchProgram::try_new(LogicalMatchProgramInput {
        partition_by: vec![],
        order_by: vec![],
        after_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Concat(
            symbols
                .iter()
                .cloned()
                .map(Symbol::Named)
                .map(Pattern::Symbol)
                .collect(),
        ),
        symbols: symbols
            .iter()
            .map(
                |name| match defines.iter().find(|define| define.name == *name) {
                    Some(define) => LogicalSymbolInput::incremental(
                        name.as_str(),
                        define.expr.clone(),
                    ),
                    None => LogicalSymbolInput::static_(name.as_str(), lit(true)),
                },
            )
            .collect(),
        match_aware: crate::planning::logical::ExecutableMatchProgramInput::new(
            static_extractions,
            aggregates
                .iter()
                .map(|aggregate| {
                    ManagedAggregateInput::new(
                        aggregate.func.clone(),
                        aggregate.symbol.clone(),
                    )
                })
                .collect(),
        ),
        output: LogicalMatchOutput::rows(
            RowsPerMatch::OneRow,
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        ),
        symbol_relationships: SymbolRelationships::default(),
    })
    .unwrap()
}

#[test]
fn duplicate_input_basenames_only_reject_predicates_that_read_them() {
    let symbols = vec!["A".to_string()];
    for right_type in [DataType::Int64, DataType::Utf8] {
        let schema = DFSchema::new_with_metadata(
            vec![
                (
                    Some(TableReference::bare("left")),
                    Arc::new(Field::new("value", DataType::Int64, true)),
                ),
                (
                    Some(TableReference::bare("right")),
                    Arc::new(Field::new("value", right_type, true)),
                ),
                (None, Arc::new(Field::new("unique", DataType::Int64, true))),
            ],
            HashMap::new(),
        )
        .unwrap();
        for (predicate, supported) in [
            (col("left.value").gt(lit(0_i64)), false),
            (col("right.value").is_null(), false),
            (col("unique").gt(lit(0_i64)), true),
        ] {
            let defines = vec![define("A", predicate.clone())];
            let program = logical_program(&[], &defines, &symbols, &schema)
                .with_matcher_input_slots(&schema)
                .unwrap();
            let routed =
                compile_match_program(&program, &schema, MatchCompilerOptions::default())
                    .unwrap();
            let symbol = &routed.symbols()[0];
            assert_eq!(symbol.evaluator().local_predicate(), Some(&predicate));
            if supported {
                assert!(matches!(
                    symbol.predicate_outcome(),
                    RoutedPredicate::Direct(_)
                ));
            } else {
                assert_eq!(
                    symbol.predicate_outcome(),
                    &RoutedPredicate::Rejected(VmCompileError::UnsupportedSourceDomain)
                );
            }
        }
    }
}

#[test]
fn mixed_aggregate_backends_preserve_register_count() {
    let schema = schema_with_int64_managed_placeholders(2);
    let symbols = vec!["B".to_string()];
    // A compound-argument COUNT uses an accumulator alongside register COUNT(1).
    let aggregates = [count(lit(1_i64)), count(col("value").is_not_null())]
        .into_iter()
        .enumerate()
        .map(|(id, expr)| {
            let Expr::AggregateFunction(func) = expr else {
                panic!("expected aggregate function");
            };
            ManagedAggregate {
                id,
                func,
                symbol: Some("B".to_string()),
            }
        })
        .collect::<Vec<_>>();
    let defines = vec![define(
        "B",
        col("__mr_managed_agg_0")
            .lt_eq(lit(3_i64))
            .and(col("__mr_managed_agg_1").gt_eq(lit(1_i64))),
    )];
    let program = logical_program(&aggregates, &defines, &symbols, &schema)
        .with_matcher_input_slots(&schema)
        .unwrap();
    let routed =
        compile_match_program(&program, &schema, MatchCompilerOptions::default())
            .unwrap();
    assert_eq!(
        routed.aggregates()[0].backend(),
        ManagedAggregateBackend::Registers
    );
    assert_eq!(
        routed.aggregates()[1].backend(),
        ManagedAggregateBackend::Accumulator
    );
}

fn assemble_vm_state_outcome(
    aggregates: &[ManagedAggregate],
    defines: &[NamedExpr],
    symbols: &[String],
    schema: &DFSchema,
) -> Result<AssembledMatchVm, VmAssemblyDowngrade> {
    let program = logical_program(aggregates, defines, symbols, schema);
    let assemblies =
        build_aggregate_assemblies(&program, schema, MatchCompilerOptions::default());
    assemble_match_vm_state(&program, &assemblies, schema)
}

fn compile_predicates(
    aggregates: &[ManagedAggregate],
    defines: &[NamedExpr],
    symbols: &[String],
    schema: &DFSchema,
) -> Vec<RoutedPredicate> {
    let program = with_static_slots(
        logical_program(aggregates, defines, symbols, schema),
        schema,
    )
    .unwrap();
    let routed =
        compile_match_program(&program, schema, MatchCompilerOptions::default()).unwrap();
    routed
        .symbols()
        .iter()
        .map(|symbol| symbol.predicate_outcome().clone())
        .collect()
}

fn value_domain_routes(
    aggregates: &[ManagedAggregate],
    schema: &DFSchema,
) -> Vec<ManagedAggregateBackend> {
    let mut symbols = Vec::new();
    for symbol in aggregates
        .iter()
        .filter_map(|aggregate| aggregate.symbol.as_ref())
    {
        if !symbols.contains(symbol) {
            symbols.push(symbol.clone());
        }
    }
    if symbols.is_empty() {
        symbols.push("A".to_string());
    }
    let program = logical_program(aggregates, &[], &symbols, schema);
    let assemblies =
        build_aggregate_assemblies(&program, schema, MatchCompilerOptions::default());
    assemblies
        .into_iter()
        .map(|assembly| assembly.backend)
        .collect()
}

fn assemble_success(
    aggregates: &[ManagedAggregate],
    defines: &[NamedExpr],
    symbols: &[String],
    schema: &DFSchema,
) -> (Vec<Vec<RegisterWriter>>, RegisterLayout) {
    match assemble_vm_state_outcome(aggregates, defines, symbols, schema) {
        Ok(assembly) => (assembly.register_writers, assembly.register_layout),
        Err(reason) => {
            panic!("expected successful state-update assembly, got {reason:?}")
        }
    }
}

fn accumulate(aggregate: usize, input: usize, nullable: bool) -> RegisterWriter {
    RegisterWriter::Accumulate {
        aggregate,
        input,
        nullable,
    }
}

// Navigation ownership and storage live entirely in the register layout.
// Exhaustive destructuring makes additions to the metadata structs visible here.
fn navigation_transcript(
    writers: &[Vec<RegisterWriter>],
    layout: &RegisterLayout,
) -> String {
    let NavigationLayout {
        num_nav_slots,
        num_prev_buffers,
        first_slots,
        first_offsets,
        last_slots,
        prev_slots,
        prev_buffer_slots,
    } = layout.navigation_layout().expect("navigation layout");
    let column_name = |domain: NavigationValueDomain, value_idx: usize| match domain {
        NavigationValueDomain::Primitive => layout.nav_column_names()[value_idx].as_str(),
        NavigationValueDomain::Decimal128 => {
            layout.nav_d128_column_names()[value_idx].as_str()
        }
        NavigationValueDomain::Classifier => MatchMetadataColumn::Classifier.as_ref(),
    };
    let mut lines = vec![
        format!(
            "inputs: Primitive={:?} Decimal128={:?}",
            layout.nav_column_names(),
            layout.nav_d128_column_names(),
        ),
        format!("navigation: slots={num_nav_slots} buffers={num_prev_buffers}"),
    ];
    for (kind, slots) in [
        ("FIRST", first_slots),
        ("LAST", last_slots),
        ("PREV", prev_slots),
    ] {
        for (
            idx,
            NavSlotInfo {
                symbol_idx,
                nav_slot,
                value_idx,
                domain,
            },
        ) in slots.iter().enumerate()
        {
            let column_name = column_name(*domain, *value_idx);
            let offset_suffix = if kind == "FIRST" {
                let offset = first_offsets.get(idx).copied().unwrap_or(0);
                if offset > 0 {
                    format!(" offset={offset}")
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            lines.push(format!(
                "{kind} scope={symbol_idx:?} column={column_name} domain={domain:?} width={} slot={nav_slot} input={value_idx}{offset_suffix}",
                domain.storage_width(),
            ));
        }
    }
    for PrevBufferInfo {
        symbol_idx,
        depth,
        buffer_idx,
        value_idx,
        domain,
    } in prev_buffer_slots
    {
        let column_name = column_name(*domain, *value_idx);
        lines.push(format!(
            "PREV buffer scope={symbol_idx:?} column={column_name} domain={domain:?} width={} buffer={buffer_idx} depth={depth} input={value_idx}",
            domain.storage_width(),
        ));
    }
    for (index, aggregate) in layout.aggregates().iter().enumerate() {
        lines.push(format!("aggregate {index} <- {:?}", aggregate.value_source));
    }
    assert!(writers.iter().all(Vec::is_empty));
    lines.join("\n")
}

fn compiled_predicate(
    outcomes: &[RoutedPredicate],
    index: usize,
) -> &DirectPredicatePlan {
    let RoutedPredicate::Direct(plan) = &outcomes[index] else {
        panic!("expected typed predicate program for symbol {index}")
    };
    plan
}

#[test]
fn navigation_assembly_derives_ordered_artifacts_from_one_plan() {
    let aggregates = vec![
        make_vm_navigation_aggregate(
            Some("A"),
            0,
            "z_value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 2,
                default_value: ScalarValue::Null,
            },
        ),
        make_vm_navigation_aggregate(
            Some("B"),
            1,
            "a_wide",
            "__mr_classifier_b",
            TestNavigationAggregate::First,
        ),
        make_vm_navigation_aggregate(
            None,
            2,
            "m_amount",
            "__mr_classifier",
            TestNavigationAggregate::Last,
        ),
        make_vm_navigation_aggregate(
            Some("A"),
            3,
            "z_value",
            "__mr_classifier_a",
            TestNavigationAggregate::Last,
        ),
        make_vm_navigation_aggregate(
            Some("A"),
            4,
            "z_value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 1,
                default_value: ScalarValue::Int64(Some(-7)),
            },
        ),
        make_vm_navigation_aggregate(
            None,
            5,
            "m_amount",
            "__mr_classifier",
            TestNavigationAggregate::Prev {
                depth: 0,
                default_value: ScalarValue::Null,
            },
        ),
    ];
    let symbols = vec!["A".to_string(), "B".to_string()];
    let schema = |primitive_nullable| {
        schema_with_named_columns([
            ("z_value", DataType::Int64, primitive_nullable),
            ("a_wide", DataType::Decimal128(30, 6), false),
            ("m_amount", DataType::Decimal128(20, 2), false),
        ])
    };

    let expected = assemble_success(&aggregates, &[], &symbols, &schema(true));
    // Two independently constructed plans can expose accidental HashMap iteration order.
    assert_eq!(
        assemble_success(&aggregates, &[], &symbols, &schema(true)),
        expected
    );

    let (symbol_writers, layout) = expected;
    assert_eq!(
        navigation_transcript(&symbol_writers, &layout),
        r#"inputs: Primitive=["z_value"] Decimal128=["a_wide", "m_amount"]
navigation: slots=4 buffers=1
FIRST scope=Some(1) column=a_wide domain=Decimal128 width=2 slot=0 input=0
LAST scope=None column=m_amount domain=Decimal128 width=2 slot=2 input=1
PREV buffer scope=Some(0) column=z_value domain=Primitive width=1 buffer=0 depth=2 input=0
aggregate 0 <- Navigation(NavigationSource { location: PrevBuffer { index: 0, depth: 2 }, domain: Primitive, default_value: None })
aggregate 1 <- Navigation(NavigationSource { location: First(0), domain: Decimal128, default_value: None })
aggregate 2 <- Navigation(NavigationSource { location: Last(2), domain: Decimal128, default_value: None })
aggregate 3 <- Navigation(NavigationSource { location: PrevBuffer { index: 0, depth: 0 }, domain: Primitive, default_value: None })
aggregate 4 <- Navigation(NavigationSource { location: PrevBuffer { index: 0, depth: 1 }, domain: Primitive, default_value: Some(Int64(-7)) })
aggregate 5 <- Navigation(NavigationSource { location: Last(2), domain: Decimal128, default_value: None })"#
    );

    let (nonnullable_symbols, nonnullable_layout) =
        assemble_success(&aggregates, &[], &symbols, &schema(false));
    assert_eq!(nonnullable_symbols, symbol_writers);
    assert_eq!(
        nonnullable_layout.navigation_layout(),
        layout.navigation_layout()
    );
    assert_eq!(nonnullable_layout.aggregates(), layout.aggregates());
    assert_eq!(
        nonnullable_layout.nav_column_names(),
        layout.nav_column_names()
    );
    assert_eq!(
        nonnullable_layout.nav_d128_column_names(),
        layout.nav_d128_column_names()
    );
}

#[test]
fn navigation_scopes_share_row_inputs_but_keep_separate_state() {
    for (data_type, expected) in [
        (
            DataType::Int64,
            r#"inputs: Primitive=["value"] Decimal128=[]
navigation: slots=2 buffers=0
FIRST scope=Some(1) column=value domain=Primitive width=1 slot=0 input=0
LAST scope=None column=value domain=Primitive width=1 slot=1 input=0
aggregate 0 <- CandidateStart { column: "value" }
aggregate 1 <- Navigation(NavigationSource { location: First(0), domain: Primitive, default_value: None })
aggregate 2 <- Navigation(NavigationSource { location: Last(1), domain: Primitive, default_value: None })"#,
        ),
        (
            DataType::Decimal128(20, 2),
            r#"inputs: Primitive=[] Decimal128=["value"]
navigation: slots=4 buffers=0
FIRST scope=Some(1) column=value domain=Decimal128 width=2 slot=0 input=0
LAST scope=None column=value domain=Decimal128 width=2 slot=2 input=0
aggregate 0 <- CandidateStart { column: "value" }
aggregate 1 <- Navigation(NavigationSource { location: First(0), domain: Decimal128, default_value: None })
aggregate 2 <- Navigation(NavigationSource { location: Last(2), domain: Decimal128, default_value: None })"#,
        ),
    ] {
        let aggregates = [
            make_vm_navigation_aggregate(
                Some("A"),
                0,
                "value",
                "__mr_classifier_a",
                TestNavigationAggregate::First,
            ),
            make_vm_navigation_aggregate(
                Some("B"),
                1,
                "value",
                "__mr_classifier_b",
                TestNavigationAggregate::First,
            ),
            make_vm_navigation_aggregate(
                None,
                2,
                "value",
                "__mr_classifier",
                TestNavigationAggregate::Last,
            ),
        ];
        let schema = schema_with_column("value", data_type);
        let (writers, layout) =
            assemble_success(&aggregates, &[], &["A".into(), "B".into()], &schema);
        assert_eq!(navigation_transcript(&writers, &layout), expected);
    }
}

#[test]
fn equal_prev_requests_share_storage_and_updates_but_keep_distinct_defaults() {
    let aggregates = [
        make_vm_navigation_aggregate(
            Some("A"),
            0,
            "value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 2,
                default_value: ScalarValue::Int64(Some(11)),
            },
        ),
        make_vm_navigation_aggregate(
            Some("A"),
            1,
            "value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 2,
                default_value: ScalarValue::Int64(Some(22)),
            },
        ),
    ];
    let symbols = ["A".to_string()];
    let schema = schema_with_column("value", DataType::Int64);

    let (symbol_writers, layout) = assemble_success(&aggregates, &[], &symbols, &schema);

    assert_eq!(
        navigation_transcript(&symbol_writers, &layout),
        r#"inputs: Primitive=["value"] Decimal128=[]
navigation: slots=0 buffers=1
PREV buffer scope=Some(0) column=value domain=Primitive width=1 buffer=0 depth=2 input=0
aggregate 0 <- Navigation(NavigationSource { location: PrevBuffer { index: 0, depth: 2 }, domain: Primitive, default_value: Some(Int64(11)) })
aggregate 1 <- Navigation(NavigationSource { location: PrevBuffer { index: 0, depth: 2 }, domain: Primitive, default_value: Some(Int64(22)) })"#
    );
}

#[test]
fn offset_zero_prev_sources_preserve_defaults_in_every_navigation_domain() {
    let aggregates = [
        make_vm_navigation_aggregate(
            Some("A"),
            0,
            "primitive_value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 0,
                default_value: ScalarValue::Int64(Some(11)),
            },
        ),
        make_vm_navigation_aggregate(
            Some("A"),
            1,
            "decimal128_value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 0,
                default_value: ScalarValue::Int64(Some(22)),
            },
        ),
        make_vm_navigation_aggregate(
            Some("A"),
            2,
            "decimal_other_value",
            "__mr_classifier_a",
            TestNavigationAggregate::Prev {
                depth: 0,
                default_value: ScalarValue::Int64(Some(33)),
            },
        ),
    ];
    let schema = schema_with_named_columns([
        ("primitive_value", DataType::Int64, true),
        ("decimal128_value", DataType::Decimal128(20, 2), true),
        ("decimal_other_value", DataType::Decimal128(30, 2), true),
    ]);

    let (_, layout) = assemble_success(&aggregates, &[], &["A".to_string()], &schema);

    assert_eq!(
        layout
            .aggregates()
            .iter()
            .map(|aggregate| aggregate.value_source.clone())
            .collect::<Vec<_>>(),
        [
            AggregateValueSource::Navigation(NavigationSource {
                location: NavigationLocation::Last(0),
                domain: NavigationValueDomain::Primitive,
                default_value: Some(ScalarValue::Int64(Some(11))),
            }),
            AggregateValueSource::Navigation(NavigationSource {
                location: NavigationLocation::Last(1),
                domain: NavigationValueDomain::Decimal128,
                default_value: Some(ScalarValue::Decimal128(Some(2200), 20, 2)),
            }),
            AggregateValueSource::Navigation(NavigationSource {
                location: NavigationLocation::Last(3),
                domain: NavigationValueDomain::Decimal128,
                default_value: Some(ScalarValue::Decimal128(Some(3300), 30, 2)),
            }),
        ]
    );
}

#[test]
fn unsigned_sum_keeps_exact_register_routing() {
    for (data_type, expected_word) in [
        (DataType::UInt8, SlotValueType::Int64),
        (DataType::UInt16, SlotValueType::Int64),
        (DataType::UInt32, SlotValueType::Int64),
        (DataType::UInt64, SlotValueType::UInt64),
    ] {
        let schema = schema_with_column("value", data_type);
        let aggregates = vec![make_vm_sum_aggregate("B", 0, "value")];

        assert_eq!(
            value_domain_routes(&aggregates, &schema),
            [ManagedAggregateBackend::Registers]
        );

        let Ok(assembly) =
            assemble_vm_state_outcome(&aggregates, &[], &["B".to_string()], &schema)
        else {
            panic!("widened unsigned SUM must assemble into exact u64 register words")
        };
        assert_eq!(
            assembly.register_layout.aggregates()[0]
                .slot
                .unwrap()
                .value_type,
            expected_word
        );
        // Narrow unsigned inputs fit signed words; SUM still exposes UInt64.
        let defines = [define(
            "B",
            col("__mr_managed_agg_0").eq(lit(ScalarValue::UInt64(Some(0)))),
        )];
        let (_, result_field) = Expr::AggregateFunction(aggregates[0].func.clone())
            .to_field(&schema)
            .unwrap();
        assert_eq!(result_field.data_type(), &DataType::UInt64);
        let predicate_schema = schema_with_named_columns([
            ("value", schema.field(0).data_type().clone(), true),
            (
                "__mr_managed_agg_0",
                result_field.data_type().clone(),
                result_field.is_nullable(),
            ),
        ]);
        let predicates =
            compile_predicates(&aggregates, &defines, &["B".into()], &predicate_schema);
        assert_eq!(
            compiled_predicate(&predicates, 0).nodes()[0],
            PredicateNode::Source(VmSourceRef::ManagedSlot {
                slot_idx: 0,
                ty: VmType::nullable(VmScalarType::UInt64)
            })
        );
        assert_eq!(assembly.register_writers[0], [accumulate(0, 0, true)]);
        assert!(matches!(
            assembly.register_layout.aggregates(),
            [AggregateLayout {
                value_source: AggregateValueSource::Register { slot: 0 },
                nonnull_count_slot: Some(1),
                ..
            }]
        ));
    }
}

#[test]
fn uint64_extrema_bind_unsigned_min_and_max_writers() {
    use datafusion::functions_aggregate::min_max::{max, min};

    let aggregates = vec![
        make_managed_aggregate("A", 0, min(col("value"))),
        make_managed_aggregate("A", 1, max(col("value"))),
    ];
    let (symbol_writers, layout) = assemble_success(
        &aggregates,
        &[],
        &["A".to_string()],
        &schema_with_column("value", DataType::UInt64),
    );

    assert!(
        layout
            .aggregates()
            .iter()
            .all(|aggregate| aggregate.slot.unwrap().value_type == SlotValueType::UInt64)
    );
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().agg_kind,
        AggregateKind::Min
    );
    assert_eq!(
        layout.aggregates()[1].slot.unwrap().agg_kind,
        AggregateKind::Max
    );
    assert_eq!(
        symbol_writers[0],
        [accumulate(0, 0, true), accumulate(1, 0, true)]
    );
}

#[test]
fn variance_projections_share_one_exact_online_state() {
    let aggregates = vec![
        make_managed_aggregate(
            "A",
            0,
            datafusion::functions_aggregate::variance::var_sample(col("x")),
        ),
        make_managed_aggregate(
            "A",
            1,
            datafusion::functions_aggregate::stddev::stddev_pop(col("x")),
        ),
    ];
    let (symbol_writers, layout) = assemble_success(
        &aggregates,
        &[],
        &["A".to_string()],
        &schema_with_float_columns(&["x"]),
    );

    assert_eq!(layout.num_slots(), 3);
    assert_eq!(
        layout
            .aggregates()
            .iter()
            .map(|aggregate| aggregate.slot.unwrap().start_slot)
            .collect::<Vec<_>>(),
        [0, 0]
    );
    assert_eq!(layout.row_input_names(), vec!["x"]);
    assert_eq!(symbol_writers[0], [accumulate(0, 0, true)]);
}

#[test]
fn noncanonical_float_state_cast_sources_still_downgrade() {
    use datafusion::functions_aggregate::variance::var_pop;

    for data_type in [DataType::Decimal256(40, 2), DataType::Utf8] {
        let aggregates = vec![make_managed_aggregate(
            "A",
            0,
            var_pop(cast_expr(col("value"), DataType::Float64)),
        )];

        assert_eq!(
            value_domain_routes(&aggregates, &schema_with_column("value", data_type)),
            [ManagedAggregateBackend::Accumulator]
        );
    }
}

#[test]
fn statistical_state_sharing_respects_symbol_and_input_boundaries() {
    let mut unqualified = make_managed_aggregate(
        "A",
        3,
        datafusion::functions_aggregate::variance::var_pop(col("x")),
    );
    unqualified.symbol = None;
    let aggregates = vec![
        make_managed_aggregate(
            "A",
            0,
            datafusion::functions_aggregate::variance::var_sample(col("x")),
        ),
        make_managed_aggregate(
            "B",
            1,
            datafusion::functions_aggregate::stddev::stddev(col("x")),
        ),
        make_managed_aggregate(
            "A",
            2,
            datafusion::functions_aggregate::variance::var_pop(col("z")),
        ),
        unqualified,
    ];
    let (symbol_writers, layout) = assemble_success(
        &aggregates,
        &[],
        &["A".to_string(), "B".to_string()],
        &schema_with_float_columns(&["x", "z"]),
    );

    assert_eq!(layout.num_slots(), 12);
    assert_eq!(
        layout
            .aggregates()
            .iter()
            .map(|aggregate| aggregate.slot.unwrap().start_slot)
            .collect::<Vec<_>>(),
        [0, 3, 6, 9]
    );
    assert_eq!(
        symbol_writers,
        [
            vec![
                accumulate(0, 0, true),
                accumulate(2, 1, true),
                accumulate(3, 0, true)
            ],
            vec![accumulate(1, 0, true), accumulate(3, 0, true)]
        ]
    );
}

#[test]
fn nullable_count_keeps_registers_for_null_only_arrow_bindings() {
    let schema = schema_with_column("label", DataType::Utf8);
    for (expression, expected_inputs, expected_writers) in [
        (
            count(col("label")),
            vec!["label"],
            vec![RegisterWriter::Count {
                aggregate: 0,
                input: Some(0),
            }],
        ),
        (
            count(lit(1_i64)),
            vec![],
            vec![RegisterWriter::Count {
                aggregate: 0,
                input: None,
            }],
        ),
    ] {
        let aggregate = vec![make_managed_aggregate("B", 0, expression)];
        assert_eq!(
            value_domain_routes(&aggregate, &schema),
            [ManagedAggregateBackend::Registers]
        );
        let (writers, layout) = assemble_success(&aggregate, &[], &["B".into()], &schema);
        assert_eq!(layout.row_input_names(), expected_inputs);
        assert_eq!(writers[0], expected_writers);
    }
}

#[test]
fn recipe_admission_rejects_custom_implementations() {
    let schema = make_int64_schema();
    let custom = [make_same_name_custom_aggregate("A", 0, "value", "sum")];
    assert_eq!(
        value_domain_routes(&custom, &schema),
        vec![ManagedAggregateBackend::Accumulator]
    );
}

#[test]
fn ambiguous_input_columns_atomically_downgrade_all_vm_artifacts() {
    let aggregates = vec![
        make_vm_sum_aggregate("A", 0, "Value"),
        make_vm_prev_aggregate("A", 1, "value", "__mr_classifier_a"),
    ];
    let defines = vec![define("A", col("__mr_managed_agg_0").gt(col("value")))];
    let symbols = vec!["A".to_string()];
    let schema = schema_with_case_insensitive_duplicate();

    assert_eq!(
        assemble_vm_state_outcome(&aggregates, &defines, &symbols, &schema,),
        Err(VmAssemblyDowngrade::AmbiguousInputColumn {
            column: "Value".to_string(),
        })
    );
}

#[test]
fn register_capacity_boundary_is_an_atomic_downgrade() {
    let exact_sums = MAX_REGISTERS / 2;
    let columns: Vec<String> = (0..=exact_sums).map(|i| format!("val_{i}")).collect();
    let schema = schema_with_named_columns(
        columns.iter().map(|c| (c.as_str(), DataType::Int64, true)),
    );
    let symbols = vec!["B".to_string()];
    let aggregates = (0..=exact_sums)
        .map(|id| make_vm_sum_aggregate("B", id, &columns[id]))
        .collect::<Vec<_>>();

    let (_, layout) = assemble_success(&aggregates[..exact_sums], &[], &symbols, &schema);
    assert_eq!(layout.num_slots(), MAX_REGISTERS);

    assert_eq!(
        assemble_vm_state_outcome(&aggregates, &[], &symbols, &schema,),
        Err(VmAssemblyDowngrade::RegisterCapacity {
            aggregate_id: exact_sums,
            used: MAX_REGISTERS,
            required: 2,
            capacity: MAX_REGISTERS,
        })
    );

    let routed_schema = schema_with_named_columns(
        columns
            .iter()
            .map(|c| (c.clone(), DataType::Int64, true))
            .chain(
                (0..=exact_sums)
                    .map(|id| (format!("__mr_managed_agg_{id}"), DataType::Int64, true)),
            ),
    );
    let defines = vec![define("B", col("__mr_managed_agg_0").gt(lit(0_i64)))];
    let program = logical_program(&aggregates, &defines, &symbols, &routed_schema)
        .with_matcher_input_slots(&routed_schema)
        .unwrap();
    let routed =
        compile_match_program(&program, &routed_schema, MatchCompilerOptions::default())
            .unwrap();

    assert_eq!(
        routed.downgrade_reason(),
        Some(&VmAssemblyDowngrade::RegisterCapacity {
            aggregate_id: exact_sums,
            used: MAX_REGISTERS,
            required: 2,
            capacity: MAX_REGISTERS,
        })
    );
    assert!(routed.aggregates().iter().all(|aggregate| {
        aggregate.backend() == ManagedAggregateBackend::Accumulator
    }));
    assert_eq!(routed.register_layout().num_slots(), 0);
    assert!(routed.symbols()[0].register_writers().is_empty());
    assert!(matches!(
        routed.symbols()[0].predicate_outcome(),
        RoutedPredicate::Direct(plan)
            if plan.sources().any(|source| matches!(source, VmSourceRef::ManagedSlot { slot_idx: 0, .. }))
    ));
}

#[test]
fn navigation_domain_capacity_boundaries_are_atomic_downgrades() {
    // B follows A so FIRST(B.col) needs an actual navigation slot.
    let symbols = ["A".to_string(), "B".to_string()];

    for (label, data_type, width) in [
        ("primitive", DataType::Int64, 1),
        ("decimal128", DataType::Decimal128(20, 2), 2),
    ] {
        let exact_slot_count = MAX_NAV_SLOTS / width;
        let exact_buffer_count = MAX_PREV_BUFFERS / width;
        let columns = (0..=exact_slot_count.max(exact_buffer_count))
            .map(|index| format!("{label}_{index}"))
            .collect::<Vec<_>>();
        let schema = schema_with_named_columns(
            columns
                .iter()
                .map(|name| (name.clone(), data_type.clone(), true)),
        );

        for (resource, navigation, exact_count, nav_slots, prev_buffers) in [
            (
                "FIRST slots",
                TestNavigationAggregate::First,
                exact_slot_count,
                MAX_NAV_SLOTS,
                0,
            ),
            (
                "PREV buffers",
                TestNavigationAggregate::Prev {
                    depth: 2,
                    default_value: ScalarValue::Null,
                },
                exact_buffer_count,
                0,
                MAX_PREV_BUFFERS,
            ),
        ] {
            let aggregates = columns
                .iter()
                .enumerate()
                .map(|(id, name)| {
                    make_vm_navigation_aggregate(
                        Some("B"),
                        id,
                        name,
                        "__mr_classifier_b",
                        navigation.clone(),
                    )
                })
                .collect::<Vec<_>>();
            let (_, exact_layout) =
                assemble_success(&aggregates[..exact_count], &[], &symbols, &schema);
            let exact_navigation = exact_layout
                .navigation_layout()
                .expect("exact navigation capacity must produce a layout");
            assert_eq!(
                exact_navigation.num_nav_slots, nav_slots,
                "{label} {resource}"
            );
            assert_eq!(
                exact_navigation.num_prev_buffers, prev_buffers,
                "{label} {resource}"
            );
            assert_eq!(
                assemble_vm_state_outcome(&aggregates, &[], &symbols, &schema),
                Err(VmAssemblyDowngrade::NavigationCapacity {
                    nav_slots,
                    prev_buffers,
                }),
                "{label} {resource} overflow must discard the partial assembly"
            );
        }
    }
}

#[test]
fn accumulator_only_assembly_has_no_partial_vm_state() {
    let schema = make_int64_schema();
    let symbols = vec!["B".to_string()];
    let mut aggregate = make_vm_sum_aggregate("B", 0, "value");
    aggregate.func.params.distinct = true;
    let aggregates = vec![aggregate];

    let outcome = assemble_vm_state_outcome(&aggregates, &[], &symbols, &schema);
    let Ok(assembly) = outcome else {
        panic!("accumulator-only planning must be a successful empty assembly")
    };
    assert_eq!(assembly.register_writers.len(), symbols.len());
    assert!(assembly.register_writers.iter().all(Vec::is_empty));
    assert_eq!(assembly.register_layout.vm_tier(), VmTier::Compact);
    assert_eq!(
        assembly.register_layout.aggregates(),
        vec![AggregateLayout::default(); aggregates.len()]
    );

    let ambiguous_schema = schema_with_case_insensitive_duplicate();
    let outcome =
        assemble_vm_state_outcome(&aggregates, &[], &symbols, &ambiguous_schema);
    assert!(
        outcome.is_ok(),
        "an accumulator-only plan does not bind VM input names"
    );
}

#[test]
fn schema_metadata_lookup_matches_case_insensitive_domain_gate() {
    let aggregates = vec![make_vm_sum_aggregate("B", 0, "amount")];
    let defines = vec![define("B", col("__mr_managed_agg_0").gt(lit(0_i64)))];
    let symbols = vec!["B".to_string()];
    let schema = DFSchema::try_from(Arc::new(Schema::new(vec![
        Field::new("Amount", DataType::Decimal128(18, 2), true),
        Field::new("__mr_managed_agg_0", DataType::Decimal128(28, 2), true),
    ])))
    .unwrap();

    let (symbol_writers, layout) =
        assemble_success(&aggregates, &defines, &symbols, &schema);

    assert_eq!(
        layout.aggregates()[0].slot.unwrap().value_type,
        SlotValueType::Decimal128
    );
    assert_eq!(layout.aggregates()[0].slot.unwrap().scale, 2);
    assert_eq!(symbol_writers[0], [accumulate(0, 0, true)]);
}

#[test]
fn unsupported_value_domains_downgrade_vm_strategies() {
    let schema = schema_with_column("label", DataType::Utf8);
    let aggregates = vec![make_vm_sum_aggregate("A", 0, "label")];

    assert_eq!(
        value_domain_routes(&aggregates, &schema),
        [ManagedAggregateBackend::Accumulator]
    );

    let float64_schema = schema_with_column("value", DataType::Float64);
    let float64_extrema = vec![make_vm_max_aggregate("A", 3, "value")];
    let (writers, layout) =
        assemble_success(&float64_extrema, &[], &["A".into()], &float64_schema);
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().value_type,
        SlotValueType::Float64
    );
    assert_eq!(writers[0], [accumulate(0, 0, true)]);
}

#[test]
fn float32_extrema_and_navigation_use_exact_register_paths() {
    let schema = schema_with_column("value", DataType::Float32);
    let symbols = vec!["A".to_string()];
    let extrema = vec![make_vm_max_aggregate("A", 0, "value")];
    let (writers, layout) = assemble_success(&extrema, &[], &symbols, &schema);
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().value_type,
        SlotValueType::Float32
    );
    assert_eq!(writers[0], [accumulate(0, 0, true)]);
    let navigation = vec![make_vm_prev_aggregate("A", 0, "value", "__mr_classifier_a")];
    let (writers, layout) = assemble_success(&navigation, &[], &symbols, &schema);
    assert_eq!(layout.nav_column_names(), ["value"]);
    assert_eq!(
        layout.aggregates()[0].value_source,
        AggregateValueSource::Navigation(NavigationSource {
            location: NavigationLocation::Prev(0),
            domain: NavigationValueDomain::Primitive,
            default_value: None,
        })
    );
    assert!(writers[0].is_empty());
    let navigation = layout.navigation_layout().unwrap();
    assert_eq!(navigation.prev_slots.len(), 1);
    assert_eq!(navigation.prev_slots, navigation.last_slots);
    assert_eq!(navigation.prev_slots[0].nav_slot, 0);
    assert_eq!(navigation.prev_slots[0].symbol_idx, Some(0));
}

#[test]
fn row_inputs_preserve_bindings_with_mixed_backends() {
    use datafusion::functions_aggregate::min_max::min;

    let mut accumulator = make_managed_aggregate("A", 1, sum(col("value")));
    accumulator.func.params.distinct = true;
    // Quoted names retain their spelling until row-input interning.
    let aggregates = vec![
        make_managed_aggregate("A", 0, sum(col("\"Value\""))),
        accumulator,
        make_managed_aggregate("A", 2, min(col("value"))),
        make_managed_aggregate("A", 3, sum(col("\"VALUE\""))),
    ];
    let schema = schema_with_named_columns([
        ("Value", DataType::Float32, true),
        ("other", DataType::Float64, false),
    ]);
    let (writers, layout) =
        assemble_success(&aggregates, &[], &["A".to_string()], &schema);

    assert_eq!(layout.row_input_names(), ["Value", "value"]);
    assert_eq!(layout.row_input_as_float(), [true, false]);
    assert!(layout.aggregates()[1].slot.is_none());
    // Aggregate 3 ("VALUE") deduplicates onto aggregate 0 ("Value")'s SUM slots.
    assert_eq!(layout.aggregates()[3].slot, layout.aggregates()[0].slot);
    assert_eq!(
        layout.aggregates()[3].nonnull_count_slot,
        layout.aggregates()[0].nonnull_count_slot
    );
    assert_eq!(writers[0], [accumulate(0, 0, true), accumulate(2, 1, true)]);
}

#[test]
fn float32_sum_and_avg_keep_float64_accumulation_state() {
    use datafusion::functions_aggregate::average::avg;

    let schema = schema_with_column("value", DataType::Float32);
    let symbols = vec!["A".to_string()];
    let aggregates = vec![
        make_vm_sum_aggregate("A", 0, "value"),
        make_managed_aggregate("A", 1, avg(col("value"))),
    ];

    let (symbol_writers, layout) = assemble_success(&aggregates, &[], &symbols, &schema);
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().value_type,
        SlotValueType::Float64
    );
    assert_eq!(
        layout.aggregates()[1].slot.unwrap().value_type,
        SlotValueType::Float64
    );
    assert_eq!(layout.row_input_names(), vec!["value"]);
    assert_eq!(layout.row_input_as_float(), vec![true]);

    // SUM and AVG on the same symbol+column share one 2-slot register state.
    assert_eq!(layout.num_slots(), 2);
    assert_eq!(symbol_writers[0], [accumulate(0, 0, true)]);
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().start_slot,
        layout.aggregates()[1].slot.unwrap().start_slot
    );
    assert_eq!(layout.aggregates()[0].nonnull_count_slot, Some(1));
    assert_eq!(layout.aggregates()[1].nonnull_count_slot, None);
    assert_eq!(
        layout.aggregates()[1].slot.unwrap().agg_kind,
        AggregateKind::Avg
    );
}

#[test]
fn decimal128_avg_routes_by_sum_state_width() {
    use datafusion::functions_aggregate::average::avg;

    for (precision, expected_backend) in [
        (25, ManagedAggregateBackend::Registers),
        (26, ManagedAggregateBackend::Accumulator),
    ] {
        let schema = schema_with_column("value", DataType::Decimal128(precision, 2));
        let aggregates = vec![make_managed_aggregate("A", 0, avg(col("value")))];
        let backends = value_domain_routes(&aggregates, &schema);
        assert_eq!(backends, vec![expected_backend], "precision {precision}");
    }

    let schema = schema_with_column("value", DataType::Decimal128(38, 2));
    let aggregates = vec![make_managed_aggregate(
        "A",
        0,
        avg(cast_expr(col("value"), DataType::Float64)),
    )];
    assert_eq!(
        value_domain_routes(&aggregates, &schema),
        vec![ManagedAggregateBackend::Registers],
        "an explicit Float64 AVG has Float64 state regardless of source precision"
    );
    let (_, layout) = assemble_success(&aggregates, &[], &["A".into()], &schema);
    let slot = layout.aggregates()[0].slot.unwrap();
    assert_eq!((slot.value_type, slot.scale), (SlotValueType::Float64, 0));
}

#[test]
fn navigation_recipes_require_canonical_offsets_and_shapes() {
    use crate::core::{MAX_FIRST_OFFSET, MAX_PREV_DEPTH};
    use ManagedAggregateBackend::{Accumulator, Registers};

    let schema = make_int64_schema();
    for navigation in [
        TestNavigationAggregate::First,
        TestNavigationAggregate::Last,
    ] {
        let aggregate = make_vm_navigation_aggregate(
            Some("A"),
            0,
            "value",
            "__mr_classifier_a",
            navigation,
        );
        for (args, expected) in [
            (vec![col("value"), lit(0_u64)], Registers),
            (vec![col("value"), lit(0_i64)], Accumulator),
            (
                vec![col("value"), lit(ScalarValue::UInt64(None))],
                Accumulator,
            ),
            (vec![col("value"), lit(u64::MAX)], Accumulator),
            (vec![col("value"), lit(0_u64), lit(true)], Accumulator),
            (vec![col("value") + lit(1_i64)], Accumulator),
        ] {
            let mut aggregate = aggregate.clone();
            aggregate.func.params.args = args;
            assert_eq!(value_domain_routes(&[aggregate], &schema), [expected]);
        }
    }
    let aggregate = make_vm_prev_aggregate("A", 0, "value", "__mr_classifier_a");
    for (depth, default, mask, tail, expected) in [
        (lit(1_u64), lit(7_i64), lit(true), vec![], Registers),
        (lit(1_i64), lit(7_i64), lit(true), vec![], Accumulator),
        (lit(1_u64), lit(7_i64), lit(false), vec![], Accumulator),
        (lit(1_u64), col("value"), lit(true), vec![], Accumulator),
        (
            lit(0_u64),
            lit(7_i64),
            lit(true),
            vec![lit(true)],
            Accumulator,
        ),
        (
            lit(0_u64),
            lit(7_i64),
            lit(true),
            vec![lit(true), lit(MAX_FIRST_OFFSET as u64)],
            Registers,
        ),
        (
            lit(0_u64),
            lit(7_i64),
            lit(true),
            vec![lit(false), lit(MAX_PREV_DEPTH as u64)],
            Registers,
        ),
        (
            lit(1_u64),
            lit(7_i64),
            lit(true),
            vec![lit(true), lit(0_u64)],
            Accumulator,
        ),
        (
            lit(0_u64),
            lit(7_i64),
            lit(true),
            vec![lit(true), lit(0_i64)],
            Accumulator,
        ),
        (
            lit(0_u64),
            lit(7_i64),
            lit(true),
            vec![lit(true), lit(u64::MAX)],
            Accumulator,
        ),
    ] {
        let mut aggregate = aggregate.clone();
        aggregate.func.params.args = vec![col("value"), depth, default, mask, lit(true)];
        aggregate.func.params.args.extend(tail);
        assert_eq!(value_domain_routes(&[aggregate], &schema), [expected]);
    }
}

#[test]
fn unsupported_prev_default_downgrades_vm_strategy() {
    let schema = make_int64_schema();
    let aggregates = vec![make_vm_navigation_aggregate(
        Some("A"),
        0,
        "value",
        "__mr_classifier_a",
        TestNavigationAggregate::Prev {
            depth: 1,
            default_value: ScalarValue::Utf8(Some("bad_default".to_string())),
        },
    )];

    assert_eq!(
        value_domain_routes(&aggregates, &schema),
        [ManagedAggregateBackend::Accumulator]
    );
}

#[test]
fn typed_compile_failure_emits_no_predicate_plan_but_keeps_register_writers() {
    let aggregates = vec![make_vm_sum_aggregate("B", 0, "value")];
    let defines = vec![define(
        "B",
        col("__mr_managed_agg_0").eq(lit("not_numeric")),
    )];
    let symbols = vec!["B".to_string()];
    let schema = schema_with_int64_managed_placeholders(1);
    let program = with_static_slots(
        logical_program(&aggregates, &defines, &symbols, &schema),
        &schema,
    )
    .unwrap();
    let routed =
        compile_match_program(&program, &schema, MatchCompilerOptions::default())
            .unwrap();
    let [symbol] = routed.symbols() else {
        panic!("expected one routed symbol");
    };
    assert_eq!(symbol.register_writers(), [accumulate(0, 0, false)]);
    assert_eq!(
        symbol.predicate_outcome(),
        &RoutedPredicate::Rejected(VmCompileError::UnsupportedNumericTypeCombination)
    );
}

#[test]
fn max_aggregates_track_empty_input_even_without_null_check() {
    let aggregates = vec![make_vm_max_aggregate("B", 0, "value")];
    let defines = vec![define("B", col("__mr_managed_agg_0").gt(lit(10_i64)))];
    let symbols = vec!["B".to_string()];
    let schema = schema_with_int64_managed_placeholders(1);

    let (_symbol_writers, layout) =
        assemble_success(&aggregates, &defines, &symbols, &schema);

    assert!(
        layout.aggregates()[0].nonnull_count_slot.is_some(),
        "MAX uses a sentinel register while accumulating, so scratch hydration needs a count slot for SQL empty-input NULL semantics"
    );
}

#[test]
fn direct_predicate_binds_mixed_managed_static_extraction_and_metadata_sources() {
    let aggregates = vec![make_vm_sum_aggregate("B", 0, "value")];
    let defines = vec![define(
        "B",
        col("__mr_managed_agg_0")
            .gt(col("__mr_static_scalar_0"))
            .and(col("__mr_match_number").gt(lit(0_i64)))
            .and(col("__mr_static_predicate_and_0")),
    )];
    let symbols = vec!["B".to_string()];
    let schema = schema_with_named_columns([
        ("value", DataType::Int64, false),
        ("__mr_managed_agg_0", DataType::Int64, true),
        ("__mr_static_scalar_0", DataType::Int64, true),
        ("__mr_static_predicate_and_0", DataType::Boolean, true),
    ]);
    let (writers, _) = assemble_success(&aggregates, &defines, &symbols, &schema);
    assert_eq!(writers[0], [accumulate(0, 0, false)]);
    let predicates = compile_predicates(&aggregates, &defines, &symbols, &schema);
    let plan = compiled_predicate(&predicates, 0);
    let int = VmType::nullable(VmScalarType::Int64);
    let boolean = VmType::nullable(VmScalarType::Bool);
    assert_eq!(
        plan.nodes(),
        [
            PredicateNode::Source(VmSourceRef::ManagedSlot {
                slot_idx: 0,
                ty: int
            }),
            PredicateNode::Source(VmSourceRef::StaticScalar {
                scalar_idx: 0,
                ty: int
            }),
            PredicateNode::Binary {
                op: VmBinaryOp::Gt,
                out_ty: boolean,
                left: 0,
                right: 1
            },
            PredicateNode::Source(VmSourceRef::MatchNumber),
            PredicateNode::Source(VmSourceRef::Literal(VmLiteral::Int64(Some(0)))),
            PredicateNode::Binary {
                op: VmBinaryOp::Gt,
                out_ty: VmType::non_null(VmScalarType::Bool),
                left: 3,
                right: 4
            },
            PredicateNode::Binary {
                op: VmBinaryOp::And,
                out_ty: boolean,
                left: 2,
                right: 5
            },
            PredicateNode::Source(VmSourceRef::StaticPredicate { bool_idx: 0 }),
            PredicateNode::Binary {
                op: VmBinaryOp::And,
                out_ty: boolean,
                left: 6,
                right: 7
            },
        ]
    );
    assert!(plan.row_columns().is_empty());
}

#[test]
fn direct_predicate_supports_navigation_arithmetic_with_managed_slots() {
    let aggregates = vec![
        make_vm_sum_aggregate("B", 0, "value"),
        make_vm_prev_aggregate("A", 1, "value", "__mr_classifier_a"),
    ];
    let defines = vec![define(
        "B",
        col("__mr_managed_agg_0").lt_eq(col("__mr_managed_agg_1") + lit(5_i64)),
    )];
    let symbols = vec!["A".to_string(), "B".to_string()];
    let schema = schema_with_int64_managed_placeholders(2);
    let (writers, layout) = assemble_success(&aggregates, &defines, &symbols, &schema);
    assert!(writers[0].is_empty());
    let navigation = layout.navigation_layout().unwrap();
    assert_eq!(navigation.prev_slots.len(), 1);
    assert_eq!(navigation.prev_slots, navigation.last_slots);
    assert_eq!(navigation.prev_slots[0].nav_slot, 0);
    assert_eq!(navigation.prev_slots[0].symbol_idx, Some(0));
    assert_eq!(writers[1], [accumulate(0, 0, false)]);
    assert_eq!(
        layout.aggregates()[1].value_source,
        AggregateValueSource::Navigation(NavigationSource {
            location: NavigationLocation::Prev(0),
            domain: NavigationValueDomain::Primitive,
            default_value: None,
        })
    );
    let predicates = compile_predicates(&aggregates, &defines, &symbols, &schema);
    let plan = compiled_predicate(&predicates, 1);
    let int = VmType::nullable(VmScalarType::Int64);
    assert_eq!(
        plan.nodes(),
        [
            PredicateNode::Source(VmSourceRef::ManagedSlot {
                slot_idx: 0,
                ty: int
            }),
            PredicateNode::Source(VmSourceRef::ManagedSlot {
                slot_idx: 1,
                ty: int
            }),
            PredicateNode::Source(VmSourceRef::Literal(VmLiteral::Int64(Some(5)))),
            PredicateNode::Binary {
                op: VmBinaryOp::Add,
                out_ty: int,
                left: 1,
                right: 2
            },
            PredicateNode::Binary {
                op: VmBinaryOp::Le,
                out_ty: VmType::nullable(VmScalarType::Bool),
                left: 0,
                right: 3
            },
        ]
    );
    assert_eq!(plan.value_slots(), 3);
    assert!(plan.row_columns().is_empty());
}

fn with_static_slots(
    program: LogicalMatchProgram,
    schema: &DFSchema,
) -> datafusion::common::Result<LogicalMatchProgram> {
    let mut fields = (0..schema.fields().len())
        .map(|index| {
            let (qualifier, field) = schema.qualified_field(index);
            (qualifier.cloned(), Arc::clone(field))
        })
        .collect::<Vec<_>>();
    for symbol in program.symbols() {
        if symbol.predicate().static_expr().is_some() {
            let name = symbol.result_column_name();
            if !fields.iter().any(|(_, field)| field.name() == &name) {
                fields.push((None, Arc::new(Field::new(name, DataType::Boolean, false))));
            }
        }
    }
    let schema = DFSchema::new_with_metadata(fields, schema.metadata().clone())?;
    program.with_matcher_input_slots(&schema)
}

#[test]
fn decimal256_uses_accumulators_except_for_count_and_leading_first() {
    use datafusion::functions_aggregate::{
        average::avg,
        min_max::{max, min},
    };
    let schema = schema_with_column("value", DataType::Decimal256(50, 2));
    for expression in [
        sum(col("value")),
        avg(col("value")),
        min(col("value")),
        max(col("value")),
    ] {
        let aggregate = make_managed_aggregate("A", 0, expression);
        assert_eq!(
            value_domain_routes(&[aggregate], &schema),
            [ManagedAggregateBackend::Accumulator],
        );
    }
    let first = make_vm_navigation_aggregate(
        Some("A"),
        0,
        "value",
        "__mr_classifier_a",
        TestNavigationAggregate::First,
    );
    assert_eq!(
        value_domain_routes(&[first], &schema),
        [ManagedAggregateBackend::Registers],
    );
    for navigation in [
        TestNavigationAggregate::Last,
        TestNavigationAggregate::Prev {
            depth: 1,
            default_value: ScalarValue::Null,
        },
    ] {
        let aggregate = make_vm_navigation_aggregate(
            Some("A"),
            0,
            "value",
            "__mr_classifier_a",
            navigation,
        );
        assert_eq!(
            value_domain_routes(&[aggregate], &schema),
            [ManagedAggregateBackend::Accumulator],
        );
    }
    let count = make_managed_aggregate("A", 0, count(col("value")));
    assert_eq!(
        value_domain_routes(&[count], &schema),
        [ManagedAggregateBackend::Registers],
    );
}

#[test]
fn coalesced_last_offsets_share_one_prev_buffer_up_to_max_prev_depth() {
    let schema = schema_with_column("value", DataType::Int64);
    let symbols = vec!["A".to_string()];
    // Mix depths 0, 1, 5, 10, and MAX_PREV_DEPTH (31) on the same column+scope.
    let depths = [0usize, 1, 5, 10, crate::core::vm::MAX_PREV_DEPTH];
    let aggregates: Vec<_> = depths
        .iter()
        .enumerate()
        .map(|(id, &depth)| {
            make_vm_navigation_aggregate(
                Some("A"),
                id,
                "value",
                "__mr_classifier_a",
                if depth == 0 {
                    TestNavigationAggregate::Last
                } else {
                    TestNavigationAggregate::Prev {
                        depth,
                        default_value: ScalarValue::Null,
                    }
                },
            )
        })
        .collect();

    let (_, layout) = assemble_success(&aggregates, &[], &symbols, &schema);
    let nav = layout.navigation_layout().expect("navigation layout");
    assert_eq!(nav.num_nav_slots, 0);
    assert_eq!(nav.num_prev_buffers, 1);
    assert_eq!(nav.prev_buffer_slots.len(), 1);
    assert_eq!(
        nav.prev_buffer_slots[0].depth,
        crate::core::vm::MAX_PREV_DEPTH
    );
    for (id, &depth) in depths.iter().enumerate() {
        assert_eq!(
            layout.aggregates()[id].value_source,
            AggregateValueSource::Navigation(NavigationSource {
                location: NavigationLocation::PrevBuffer { index: 0, depth },
                domain: NavigationValueDomain::Primitive,
                default_value: None,
            })
        );
    }

    // Exceeding MAX_PREV_DEPTH still routes to Accumulator rather than overflowing.
    let too_deep = [make_vm_navigation_aggregate(
        Some("A"),
        0,
        "value",
        "__mr_classifier_a",
        TestNavigationAggregate::Prev {
            depth: crate::core::vm::MAX_PREV_DEPTH + 1,
            default_value: ScalarValue::Null,
        },
    )];
    assert_eq!(
        value_domain_routes(&too_deep, &schema),
        vec![ManagedAggregateBackend::Accumulator]
    );
}

#[test]
fn sum_and_avg_deduplicate_slots_in_both_orders_and_across_decimals() {
    use datafusion::functions_aggregate::average::avg;

    let schema = schema_with_named_columns([
        ("f", DataType::Float64, true),
        ("d", DataType::Decimal128(18, 2), true),
    ]);
    let symbols = vec!["A".to_string(), "B".to_string()];

    // AVG before SUM on Float64, and SUM before AVG on Decimal128(18, 2),
    // plus a different symbol ("B") that must NOT share state with "A".
    let aggregates = vec![
        make_managed_aggregate("A", 0, avg(col("f"))),
        make_managed_aggregate("A", 1, sum(col("f"))),
        make_managed_aggregate("A", 2, sum(col("d"))),
        make_managed_aggregate("A", 3, avg(col("d"))),
        make_managed_aggregate("B", 4, sum(col("f"))),
    ];
    let (writers, layout) = assemble_success(&aggregates, &[], &symbols, &schema);

    // A.f (AVG+SUM): 2 slots; A.d (SUM+AVG): 3 slots (2 d128 + 1 count); B.f (SUM): 2 slots.
    assert_eq!(layout.num_slots(), 7);
    assert_eq!(writers[0], [accumulate(0, 0, true), accumulate(2, 1, true)]);
    assert_eq!(writers[1], [accumulate(4, 0, true)]);

    // AVG-first and SUM-second share identical start_slot; AVG embeds its count
    // inside slot_count (nonnull_count_slot == None), while SUM points at that
    // same count word via nonnull_count_slot == Some(start_slot + 1).
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().start_slot,
        layout.aggregates()[1].slot.unwrap().start_slot
    );
    assert_eq!(layout.aggregates()[0].nonnull_count_slot, None);
    assert_eq!(layout.aggregates()[1].nonnull_count_slot, Some(1));
    assert_eq!(
        layout.aggregates()[0].slot.unwrap().agg_kind,
        AggregateKind::Avg
    );
    assert_eq!(
        layout.aggregates()[1].slot.unwrap().agg_kind,
        AggregateKind::Additive
    );

    // Decimal128 SUM-first and AVG-second share 2-word sum + 1-word count.
    assert_eq!(
        layout.aggregates()[2].slot.unwrap().start_slot,
        layout.aggregates()[3].slot.unwrap().start_slot
    );
    assert_eq!(layout.aggregates()[2].nonnull_count_slot, Some(4));
    assert_eq!(layout.aggregates()[3].nonnull_count_slot, None);

    // Symbol B keeps an independent slot.
    assert_ne!(
        layout.aggregates()[4].slot.unwrap().start_slot,
        layout.aggregates()[0].slot.unwrap().start_slot
    );
}

use crate::core::vm::{MAX_NAV_SLOTS, MAX_PREV_BUFFERS};
