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

//! Nullable end-anchor candidates must consume from their own physical start.

use super::*;

fn end_anchor() -> Pattern {
    Pattern::Symbol(Symbol::End)
}

fn run(
    pattern: Pattern,
    batch: &RecordBatch,
    symbols: &[&str],
    skip: AfterMatchSkip,
    rows_per_match: RowsPerMatch,
    budget: usize,
) -> RecordBatch {
    let compiled = compile_test_pattern(pattern.clone(), symbols);
    let mut matcher = test_matcher_with_skip_target(
        batch,
        NormalizedPattern::Ast(pattern),
        compiled,
        &skip,
        None,
        rows_per_match,
        &MatchRecognizeConfig::default(),
    );
    let (output, metrics, yielded, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, batch, budget);
    if budget != 0 {
        assert!(yielded, "the directed case must cover resumable execution");
    }
    let matches = i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref())
        .into_iter()
        .max()
        .unwrap_or(0) as usize;
    assert_selected_path_counts(&metrics, matches);
    output
}

fn physical_ids(output: &RecordBatch) -> Vec<u32> {
    array_at::<UInt32Array>(output, column_index(output, "id"))
        .iter()
        .flatten()
        .collect()
}

#[test]
fn nullable_end_anchor_starts_after_a_rejected_row() {
    for budget in [0, 1] {
        for (qualifying, expected) in [
            (vec![false, true, true], vec![2, 3]),
            (vec![true, false, true, true, true], vec![3, 4, 5]),
        ] {
            let ids = (1..=qualifying.len() as u32).collect::<Vec<_>>();
            let batch = make_batch(&ids, &[("A", qualifying)]);
            let output = run(
                concat(vec![
                    rep(sym("A"), RepetitionQuantifier::ZeroOrMore),
                    end_anchor(),
                ]),
                &batch,
                &["A"],
                AfterMatchSkip::PastLastRow,
                RowsPerMatch::AllRows(EmptyMatchesMode::Show),
                budget,
            );
            assert_eq!(physical_ids(&output), expected);
            assert_eq!(
                i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref()),
                vec![1; expected.len()],
            );
        }
    }
}

#[test]
fn end_anchor_alternation_preserves_physical_matches_without_terminal_empty() {
    for budget in [0, 1] {
        let batch = make_batch(&[1, 2, 3], &[("A", vec![true, false, true])]);
        let output = run(
            alt(vec![sym("A"), end_anchor()]),
            &batch,
            &["A"],
            AfterMatchSkip::PastLastRow,
            RowsPerMatch::OneRow,
            budget,
        );
        assert_eq!(physical_ids(&output), vec![1, 3]);
        assert_eq!(
            i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref()),
            vec![1, 2],
        );
    }
}

#[test]
fn nullable_end_anchor_keeps_the_real_alternation_path() {
    for budget in [0, 1] {
        let batch = make_batch(
            &[1, 2, 3],
            &[
                ("A", vec![false, true, true]),
                ("B", vec![true, false, false]),
            ],
        );
        let output = run(
            concat(vec![
                rep(
                    alt(vec![sym("A"), sym("B")]),
                    RepetitionQuantifier::ZeroOrMore,
                ),
                end_anchor(),
            ]),
            &batch,
            &["A", "B"],
            AfterMatchSkip::PastLastRow,
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            budget,
        );
        assert_eq!(physical_ids(&output), vec![1, 2, 3]);
        assert_eq!(
            i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref()),
            vec![1, 1, 1],
        );
    }
}

#[test]
fn successful_end_anchored_matches_emit_only_physical_starts() {
    let batch = make_batch(&[1, 2, 3], &[("A", vec![true, true, true])]);
    for budget in [0, 1] {
        for (skip, expected_matches, expected_ids) in [
            (AfterMatchSkip::PastLastRow, vec![1, 1, 1], vec![1, 2, 3]),
            (
                AfterMatchSkip::ToNextRow,
                vec![1, 1, 1, 2, 2, 3],
                vec![1, 2, 3, 2, 3, 3],
            ),
        ] {
            let output = run(
                concat(vec![
                    rep(sym("A"), RepetitionQuantifier::ZeroOrMore),
                    end_anchor(),
                ]),
                &batch,
                &["A"],
                skip,
                RowsPerMatch::OneRow,
                budget,
            );
            // This controlled matcher test_case exposes selected physical steps;
            // SQL's upper one-row aggregate is outside this test boundary.
            assert_eq!(
                i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref()),
                expected_matches,
            );
            assert_eq!(physical_ids(&output), expected_ids);
            assert_eq!(output.num_rows(), expected_ids.len());
        }
    }
}

#[test]
fn rejected_nullable_end_anchor_emits_no_terminal_empty_match() {
    let batch = make_batch(&[1, 2, 3], &[("A", vec![false, false, false])]);
    for rows_per_match in [
        RowsPerMatch::OneRow,
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
    ] {
        let pattern = concat(vec![
            rep(sym("A"), RepetitionQuantifier::ZeroOrMore),
            end_anchor(),
        ]);
        let compiled = compile_test_pattern(pattern.clone(), &["A"]);
        let mut matcher = test_matcher_with_skip_target(
            &batch,
            NormalizedPattern::Ast(pattern),
            compiled,
            &AfterMatchSkip::ToNextRow,
            None,
            rows_per_match,
            &MatchRecognizeConfig::default(),
        );
        let (batches, metrics, yielded, _, _) =
            run_partitioned_matcher_to_batches(&mut matcher, &batch, 1);
        assert!(yielded, "the directed case must cover resumable execution");
        assert!(batches.is_empty());
        assert_selected_path_counts(&metrics, 0);
    }
}

#[test]
fn bounded_end_anchor_skips_impossible_partition_prefix_starts() {
    let batch = make_batch(
        &[1, 2, 3, 4, 5, 6],
        &[
            ("A", vec![true, true, true, true, true, true]),
            ("B", vec![true, true, true, true, true, true]),
        ],
    );
    let pattern = Pattern::Concat(vec![sym("A"), sym("B"), Pattern::Symbol(Symbol::End)]);
    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A", "B"],
        &AfterMatchSkip::PastLastRow,
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
    );

    let (out, metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);

    assert_eq!(out.num_rows(), 2);
    let ids = array_at::<UInt32Array>(&out, 0);
    assert_eq!(ids.value(0), 5);
    assert_eq!(ids.value(1), 6);
    assert_eq!(metrics.accepted_edges.value(), 2);
}

#[test]
fn unbounded_end_anchor_preserves_early_partition_starts() {
    let batch = make_batch(&[1, 2, 3, 4], &[("A", vec![true, true, true, true])]);
    let pattern = Pattern::Concat(vec![
        rep(sym("A"), RepetitionQuantifier::OneOrMore),
        Pattern::Symbol(Symbol::End),
    ]);
    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A"],
        &AfterMatchSkip::ToNextRow,
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
    );

    let (out, _metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);

    assert_eq!(out.num_rows(), 10);
    let ids = array_at::<UInt32Array>(&out, 0);
    assert_eq!(ids.value(0), 1);
    assert_match_rows(
        &out,
        &[1, 2, 3, 4, 2, 3, 4, 3, 4, 4],
        &[1, 1, 1, 1, 2, 2, 2, 3, 3, 4],
        &[1, 2, 3, 4, 1, 2, 3, 1, 2, 1],
        Some("A"),
    );
}

#[test]
fn bounded_end_anchor_gates_prefix_skip_on_can_skip_candidate_evaluation() {
    use crate::execution::matching::build_test_executable;

    let batch = make_batch(&[1, 2, 3, 4], &[("A", vec![true; 4]), ("B", vec![true; 4])]);
    let pattern = concat(vec![sym("A"), sym("B"), end_anchor()]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;

    for (allow_skip, expected_calls) in [(false, 4), (true, 1)] {
        let calls = Arc::new(AtomicUsize::new(0));
        let predicate = Arc::new(CountingBoolExpr::returning(Arc::clone(&calls), false))
            as Arc<dyn PhysicalExpr>;
        let programs =
            test_symbol_programs_for_automaton(&compiled, &[(a, predicate)], 0);
        let mut executable = build_test_executable(
            batch.schema(),
            NormalizedPattern::Ast(pattern.clone()),
            Arc::clone(&compiled),
            |input| input.symbols.symbol_programs = programs,
        )
        .unwrap();
        assert!(!executable.can_skip_candidate_evaluation);
        executable.can_skip_candidate_evaluation = allow_skip;
        let matcher = PatternMatcher::from_executable(&executable, &config);
        let output = test_output_program(&batch, &compiled, vec![], RowsPerMatch::OneRow);
        let mut driver = CollectionTestDriver::try_new_with_matcher(
            batch.clone(),
            16,
            output,
            matcher,
        )
        .unwrap();
        assert_eq!(
            driver
                .step(crate::config::YieldPolicy::Disabled, None)
                .unwrap(),
            MrComputeStep::Complete
        );
        assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
    }
}

#[test]
fn fallible_define_on_short_and_trailing_min_match_rows_tails_raises_error() {
    use crate::core::MatchSummaryField;
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::build_test_executable;
    use crate::execution::matching::{
        ExecutableDirectCountSummary, ExecutableOutputPlan,
    };
    use crate::execution::storage::accumulator::MatchAccumulator;
    use crate::planning::predicate::{
        VmPredicateInputColumn, VmPredicateInputRole, VmType,
    };
    use datafusion::arrow::array::UInt64Array;
    use datafusion::common::{ScalarValue, config::ConfigOptions};
    use datafusion::logical_expr::{Operator, col, lit};
    use datafusion::physical_expr::ScalarFunctionExpr;
    use datafusion::physical_expr::expressions::{
        BinaryExpr as PhysicalBinaryExpr, Column as PhysicalColumn,
        Literal as PhysicalLiteral,
    };

    let pattern = concat(vec![sym("A"), sym("B")]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
    assert_eq!(compiled.min_match_rows(), 2);
    let sym_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let sym_b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let direct_plan = predicate_test_helper::compile(
        col("__mr_managed_agg_0").gt_eq(lit(1_i64)).and(
            datafusion::functions::math::abs()
                .call(vec![col("v")])
                .gt_eq(lit(0_i64)),
        ),
        &[VmScalarType::Int64],
        vec![VmPredicateInputColumn::new(
            "v".into(),
            Some(VmType::non_null(VmScalarType::Int64)),
            VmPredicateInputRole::RowValue,
        )],
    );
    let layout = RegisterLayout::builder(
        1,
        vec![AggregateLayout {
            slot: Some(SlotInfo::int64(0)),
            value_source: AggregateValueSource::Register { slot: 0 },
            ..Default::default()
        }],
    )
    .vm_tier(VmTier::Compact)
    .try_build()
    .unwrap();

    for (label, values, b_flags) in [
        ("one-row partition", vec![i64::MIN], vec![false]),
        (
            "trailing row after failed start",
            vec![1, i64::MIN],
            vec![false, false],
        ),
        (
            "trailing row after match",
            vec![1, 200, i64::MIN],
            vec![false, true, false],
        ),
    ] {
        let rows = values.len();
        let bit_a = 1_u64 << sym_a.index();
        let bit_b = 1_u64 << sym_b.index();
        let packed: Vec<u64> = b_flags
            .iter()
            .map(|&b| bit_a | if b { bit_b } else { 0 })
            .collect();
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("__mr_symbol_b", DataType::Boolean, false),
            Field::new("__mr_lane_mask", DataType::UInt64, false),
        ]));
        let base_batch = RecordBatch::try_new(
            base_schema,
            vec![
                Arc::new(Int64Array::from_iter_values(1..=rows as i64)) as ArrayRef,
                Arc::new(Int64Array::from(values)),
                Arc::new(BooleanArray::from(b_flags)),
                Arc::new(UInt64Array::from(packed)),
            ],
        )
        .unwrap();
        let (batch, count_agg, agg_col_name) = add_count_register(base_batch, sym_a);
        let schema = batch.schema();
        let lane_col_idx = schema.index_of("__mr_lane_mask").unwrap();
        let count_col = Arc::new(PhysicalColumn::new(
            &agg_col_name,
            schema.index_of(&agg_col_name).unwrap(),
        ));
        let v_col: Arc<dyn PhysicalExpr> =
            Arc::new(PhysicalColumn::new("v", schema.index_of("v").unwrap()));
        let count_ge_one = Arc::new(PhysicalBinaryExpr::new(
            count_col,
            Operator::GtEq,
            Arc::new(PhysicalLiteral::new(ScalarValue::Int64(Some(1)))),
        ));
        let abs_v: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "abs",
            datafusion::functions::math::abs(),
            vec![v_col],
            Arc::new(Field::new("abs", DataType::Int64, false)),
            Arc::new(ConfigOptions::new()),
        ));
        let abs_ge_zero = Arc::new(PhysicalBinaryExpr::new(
            abs_v,
            Operator::GtEq,
            Arc::new(PhysicalLiteral::new(ScalarValue::Int64(Some(0)))),
        ));
        let local_predicate: Arc<dyn PhysicalExpr> = Arc::new(PhysicalBinaryExpr::new(
            count_ge_one,
            Operator::And,
            abs_ge_zero,
        ));
        let direct_output = ExecutableOutputPlan::try_direct_counts(
            schema.as_ref(),
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
            Arc::from([]),
            vec![ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    0,
                    Arc::new(Field::new("n", DataType::Int64, false)),
                ),
                None,
            )],
            compiled.as_ref(),
        )
        .unwrap();

        for force_generic in [false, true] {
            let programs = SymbolProgramTable::try_new(
                vec![
                    test_user_symbol_program(
                        sym_a,
                        SymbolEvalMode::Incremental,
                        Some(Arc::clone(&local_predicate)),
                        None,
                        vec![RegisterWriter::Count {
                            aggregate: 0,
                            input: None,
                        }],
                        Some(direct_plan.clone()),
                    ),
                    test_user_symbol_program(
                        sym_b,
                        SymbolEvalMode::Static,
                        None,
                        None,
                        vec![],
                        None,
                    ),
                ],
                layout.clone(),
            )
            .unwrap();
            let agg_clone = count_agg.clone();
            let matcher_output = Arc::clone(&direct_output);
            let executable = build_test_executable(
                Arc::clone(&schema),
                NormalizedPattern::Ast(pattern.clone()),
                Arc::clone(&compiled),
                move |input| {
                    input.symbols.symbol_programs = programs;
                    input.aggregate_programs = vec![agg_clone];
                    input.output = matcher_output;
                },
            )
            .unwrap();
            assert!(!executable.can_skip_candidate_evaluation);
            let mut matcher = PatternMatcher::from_executable(
                &executable,
                &MatchRecognizeConfig::default(),
            );
            matcher.program.packed_lane_column = Some(lane_col_idx);
            assert!(
                matcher
                    .program
                    .base_variant()
                    .lane_scan_program()
                    .is_some_and(|lane| lane.supports_direct_loop()),
                "fallible direct DEFINE must admit direct loop ({label})"
            );
            matcher.force_generic_scan_for_test(force_generic);
            let output =
                test_output_program(&batch, &compiled, vec![], RowsPerMatch::OneRow);
            let mut driver = CollectionTestDriver::try_new_with_matcher(
                batch.clone(),
                16,
                output,
                matcher,
            )
            .unwrap();
            driver.enable_matcher_metrics();
            driver.accumulator = MatchAccumulator::try_new_unbounded(
                Arc::clone(&compiled),
                16,
                Arc::clone(&direct_output),
            )
            .unwrap();
            assert!(driver.accumulator.can_append_direct_winner());
            let slots = driver.matcher.bound_input_slots();
            let memory = new_unbounded_state_memory();
            while !driver
                .collection
                .bind_input_chunk(0, &slots, &memory, &mut |_| Ok(()))
                .unwrap()
            {}
            let Err(err) = driver.step(crate::config::YieldPolicy::Disabled, None) else {
                panic!(
                    "{label} (force_generic={force_generic}) must raise numeric overflow"
                );
            };
            assert_eq!(
                driver.metrics.route_scan_bound_input.value() > 0,
                !force_generic,
                "{label} (force_generic={force_generic}) bound-input route"
            );
            if force_generic {
                assert_eq!(driver.metrics.route_scan_direct_linear.value(), 0);
                assert_eq!(driver.metrics.route_scan_continuous.value(), 0);
            } else if rows > 1 {
                // Completed prefixes must run continuously before the failing tail.
                // A one-row overflow hands off before these completion counters
                // advance; bound-input accounting above also includes ordinary Lane.
                assert!(driver.metrics.route_scan_direct_linear.value() > 0);
                assert!(driver.metrics.route_scan_continuous.value() > 0);
            }
            assert!(
                err.to_string()
                    .to_ascii_lowercase()
                    .contains("overflow on abs"),
                "{label} (force_generic={force_generic}) unexpected error: {err}"
            );
        }
    }
}
