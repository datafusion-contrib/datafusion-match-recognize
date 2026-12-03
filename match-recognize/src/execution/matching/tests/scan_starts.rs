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

//! Candidate-start guards, fast-forwarding, and impossible partition tails.

use super::*;

#[test]
fn candidate_start_fast_forward_yields_after_advancing_row() {
    let batch = make_batch(&[10, 20, 30], &[("A", vec![false, false, true])]);
    let compiled = compile_single_a_pattern();
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    let row_count = batch.num_rows();
    let output_spec =
        test_output_program(&batch, compiled.as_ref(), vec![], RowsPerMatch::OneRow);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        single_a_normalized_pattern(),
        Arc::clone(&compiled),
        &config,
        16,
        output_spec,
        |input| {
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(RowsPerMatch::OneRow);
        },
    )
    .unwrap();
    driver.enable_matcher_metrics();

    let first = driver
        .step(crate::config::YieldPolicy::from_test_budget(1), None)
        .unwrap();

    assert_eq!(first, MrComputeStep::Yield);
    let scan_ctx = driver.scratch.as_ref().unwrap();
    assert_eq!(scan_ctx.cursor.row_idx, 1);
    assert!(!scan_ctx.has_live_continuation());
    assert!(driver.accumulator.is_empty());
    assert!(driver.pending_output.is_empty());

    driver.assert_bound_head();
    let resumed = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .unwrap();
    assert_eq!(resumed, MrComputeStep::Complete);
    let active = driver
        .scratch
        .as_ref()
        .unwrap()
        .active_variant
        .as_ref()
        .unwrap()
        .resolve(driver.matcher.program.base_variant());
    assert!(Arc::ptr_eq(active, driver.matcher.program.base_variant()));

    driver.flush_output(row_count, true, None).unwrap();
    let output = driver.concat_output();
    let ids = array_at::<UInt32Array>(&output, 0);
    assert_eq!(ids.values(), &[30]);
}

#[test]
fn candidate_start_guard_skips_impossibilities_without_replacing_residual_predicate() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("__mr_symbol_a", DataType::Boolean, false),
            Field::new("necessary", DataType::Boolean, false),
        ])),
        vec![
            Arc::new(UInt32Array::from(vec![10, 20, 30, 40])),
            Arc::new(BooleanArray::from(vec![false, false, false, true])),
            Arc::new(BooleanArray::from(vec![false, false, true, true])),
        ],
    )
    .unwrap();
    let compiled = compile_single_a_pattern();
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let predicate: Arc<dyn PhysicalExpr> =
        Arc::new(datafusion::physical_expr::expressions::BinaryExpr::new(
            Arc::new(datafusion::physical_expr::expressions::Column::new("id", 0)),
            datafusion::logical_expr::Operator::Gt,
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                datafusion::scalar::ScalarValue::UInt32(Some(30)),
            )),
        ));
    for (local, guard, starts) in [(false, false, 1), (true, false, 4), (true, true, 2)] {
        let local = if local {
            vec![(a, Arc::clone(&predicate))]
        } else {
            vec![]
        };
        let programs = test_symbol_programs_for_automaton(compiled.as_ref(), &local, 0);
        let mut matcher = build_test_matcher(
            batch.schema(),
            single_a_normalized_pattern(),
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |input| {
                input.symbols.symbol_programs = programs;
                if guard {
                    input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                        symbol_id: a,
                        column: ResolvedBoolColumn::new_validated(2),
                        kind: StaticPredicateKind::BooleanAnd,
                        expr_display: "id >= 30".into(),
                    }];
                }
            },
        )
        .unwrap();
        let (out, metrics, _, _, _) =
            run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);
        assert_eq!(u32_values(&out, "id"), [40]);
        assert_eq!(
            metrics.route_scan_specialized.value() + metrics.route_scan_generic.value(),
            starts
        );
    }
}

#[test]
fn candidate_start_successor_guard_skips_impossible_two_row_scans() {
    let batch = make_batch(
        &[10, 20, 30, 40, 50],
        &[
            ("A", vec![true, true, false, true, false]),
            ("B", vec![false, false, true, false, false]),
        ],
    );
    let pattern = concat(vec![sym("A"), sym("B")]);
    let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
    let compiled = compile_test_pattern(pattern, &["A", "B"]);
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    let mut matcher = build_test_matcher(
        batch.schema(),
        normalized_pattern,
        compiled,
        &config,
        |input| {
            input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
            input.set_rows_per_match(RowsPerMatch::AllRows(EmptyMatchesMode::Show));
        },
    )
    .unwrap();

    let (output, metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);

    assert_eq!(u32_values(&output, "id"), vec![20, 30]);
    assert_eq!(
        metrics.route_scan_specialized.value() + metrics.route_scan_generic.value(),
        1,
        "only the A row whose successor can match B should start a scan"
    );
    assert_eq!(metrics.accepted_edges.value(), 2);
}

#[test]
fn positive_minimum_stops_impossible_partition_tail_starts() {
    let batch = make_batch(
        &[1, 2, 3, 4],
        &[
            ("A", vec![true, true, true, true]),
            ("B", vec![true, true, true, true]),
            ("C", vec![true, true, true, true]),
        ],
    );
    let pattern = Pattern::Concat(vec![sym("A"), sym("B"), sym("C")]);
    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A", "B", "C"],
        &AfterMatchSkip::PastLastRow,
        RowsPerMatch::OneRow,
    );

    let (out, metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);

    assert_eq!(out.num_rows(), 3);
    let ids = array_at::<UInt32Array>(&out, 0);
    assert_eq!(ids.value(0), 1);
    assert_eq!(ids.value(1), 2);
    assert_eq!(ids.value(2), 3);
    assert_eq!(metrics.accepted_edges.value(), 3);
}

#[test]
fn two_row_start_window_preserves_overlapping_permutations_across_words_and_yields() {
    let rows: Vec<u32> = (0..72).collect();
    let batch = make_batch(
        &rows,
        &[
            ("A", vec![true; rows.len()]),
            ("B", vec![true; rows.len()]),
            ("C", vec![true; rows.len()]),
            ("D", rows.iter().map(|&i| i == 65).collect()),
            ("E", rows.iter().map(|&i| i == 64 || i == 66).collect()),
        ],
    );
    let pattern = concat(vec![
        sym("A"),
        Pattern::Alternation(vec![sym("B"), sym("C")]),
        permute_pattern(&["D", "E"]),
    ]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C", "D", "E"]);
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;

    for (skip, ids) in [
        (
            ResolvedAfterMatchSkip::ToNextRow,
            vec![62, 63, 64, 65, 63, 64, 65, 66],
        ),
        (ResolvedAfterMatchSkip::PastLastRow, vec![62, 63, 64, 65]),
    ] {
        let build = || {
            build_test_matcher(
                batch.schema(),
                NormalizedPattern::Ast(pattern.clone()),
                Arc::clone(&compiled),
                &config,
                |input| {
                    input.after_match_skip = skip.clone();
                    input.set_rows_per_match(RowsPerMatch::AllRows(
                        EmptyMatchesMode::Show,
                    ));
                },
            )
            .unwrap()
        };
        let mut oracle = build();
        oracle.force_generic_scan_for_test(true);
        let (expected, _, _, _, _) =
            run_partitioned_matcher_to_batch(&mut oracle, &batch, 0);
        assert_eq!(u32_values(&expected, "id"), ids);
        for budget in [0, 1, 7] {
            let mut matcher = build();
            let plan = matcher.program.base_variant().start_symbol_plan();
            assert!(plan.enabled_successor_conditions().is_some());
            let (actual, _, yielded, _, _) =
                run_partitioned_matcher_to_batch(&mut matcher, &batch, budget);
            assert_eq!(actual, expected);
            assert_eq!(yielded, budget != 0);
        }
    }
}

#[test]
fn fourth_row_rejection_is_left_to_the_matcher() {
    use super::super::symbol_columns::{CandidateStarts, MultiBatchBoolColumns};
    let batch = make_batch(
        &[0, 1, 2, 3, 4, 5],
        &[("A", vec![true; 6]), ("B", vec![false; 6])],
    );
    let pattern = concat(vec![sym("A"), sym("A"), sym("A"), sym("B")]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    let mut complete = build_test_matcher(
        batch.schema(),
        NormalizedPattern::Ast(pattern.clone()),
        Arc::clone(&compiled),
        &config,
        |_| {},
    )
    .unwrap();
    let (batches, _, _, _, _) =
        run_partitioned_matcher_to_batches(&mut complete, &batch, 0);
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    let output = test_output_program(&batch, &compiled, vec![], RowsPerMatch::OneRow);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        NormalizedPattern::Ast(pattern),
        compiled,
        &config,
        16,
        output,
        |_| {},
    )
    .unwrap();
    let plan = driver.matcher.program.base_variant().start_symbol_plan();
    let view =
        MultiBatchBoolColumns::for_range(Arc::clone(&driver.bool_columns), 0, 6).unwrap();
    let mut starts = CandidateStarts::default();
    let mut reads = 0;
    let error = starts
        .next(0, &view, plan, &mut |_| {
            reads += 1;
            if reads == 1 {
                return datafusion::common::exec_err!("cancel start guard");
            }
            Ok(())
        })
        .unwrap_err();
    assert!(error.to_string().contains("cancel start guard"));
    assert_eq!(starts.next(0, &view, plan, &mut |_| Ok(())).unwrap(), 0);
    assert_eq!(starts.next(4, &view, plan, &mut |_| Ok(())).unwrap(), 4);

    let signal = Arc::new(AtomicBool::new(false));
    driver.matcher.services.abort_signal = Some(Arc::clone(&signal));
    assert_eq!(
        driver
            .step(crate::config::YieldPolicy::from_test_budget(1), None)
            .unwrap(),
        MrComputeStep::Yield
    );
    signal.store(true, Ordering::SeqCst);
    let error = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .unwrap_err();
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert!(driver.pending_output.is_empty());
}

#[test]
fn a_later_missing_static_symbol_cannot_hide_a_demanded_residual_error() {
    let pattern = concat(vec![sym("A"), sym("B"), sym("C")]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C"]);
    let batch = make_batch(
        &[0, 1, 2],
        &[
            ("A", vec![true; 3]),
            ("B", vec![true; 3]),
            ("C", vec![false; 3]),
        ],
    );
    let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let predicate =
        Arc::new(CountingBoolExpr::failing(Arc::clone(&calls))) as Arc<dyn PhysicalExpr>;
    let programs = test_symbol_programs_for_automaton(&compiled, &[(b, predicate)], 0);
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    let output = test_output_program(&batch, &compiled, vec![], RowsPerMatch::OneRow);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        NormalizedPattern::Ast(pattern),
        compiled,
        &config,
        16,
        output,
        |input| {
            input.symbols.symbol_programs = programs;
            input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                symbol_id: b,
                column: ResolvedBoolColumn::new_validated(2),
                kind: StaticPredicateKind::BooleanAnd,
                expr_display: "leading guard".into(),
            }];
        },
    )
    .unwrap();
    // B's leading AND is a necessary condition. Its residual still runs before C.
    assert!(
        driver
            .matcher
            .program
            .base_variant()
            .start_symbol_plan()
            .enabled_successor_conditions()
            .is_some()
    );
    let error = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("counting physical expression failure"),
        "{error}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn packed_anchor_windows_resume_across_a_growing_head() {
    use crate::execution::classification::PackedAnchors;
    use crate::execution::identity::CollectionHeadGeneration;
    use crate::execution::storage::collection::BatchCollection;
    use crate::nfa::RequiredAnchor;
    use datafusion::arrow::array::UInt64Array;

    let rows = 2048;
    let ids = (0..rows as u32).collect::<Vec<_>>();
    let c = (0..rows)
        .map(|i| matches!(i, 512 | 1101 | 1102 | 1700))
        .collect::<Vec<_>>();
    let input = make_batch(&ids, &[("A", vec![true; rows]), ("C", c.clone())]);
    let packed =
        UInt64Array::from_iter_values(c.iter().map(|&hit| 2 | ((hit as u64) << 2)));
    let mut cols = input.columns().to_vec();
    cols.push(Arc::new(packed));
    let mut fields = input.schema().fields().to_vec();
    fields.push(Arc::new(Field::new("packed", DataType::UInt64, false)));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap();
    let pattern = concat(vec![
        rep(sym("A"), RepetitionQuantifier::Range(1, 4)),
        sym("C"),
    ]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "C"]);
    let run = |budget, pruning| {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true; // isolate the packed bounds
        let output = test_output_program(&batch, &compiled, vec![], RowsPerMatch::OneRow);
        let mut driver = CollectionTestDriver::try_new(
            batch.clone(),
            NormalizedPattern::Ast(pattern.clone()),
            Arc::clone(&compiled),
            &config,
            rows,
            output,
            |input| {
                input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
                input.set_rows_per_match(RowsPerMatch::OneRow);
            },
        )
        .unwrap();
        driver.enable_matcher_metrics();
        if pruning {
            let plan = &mut driver.matcher.program;
            plan.packed_anchors = Some(Arc::new(PackedAnchors {
                column: 3,
                clauses: compiled
                    .required_anchors()
                    .iter()
                    .map(|c| RequiredAnchor {
                        mask: c.mask << 1,
                        ..*c
                    })
                    .collect(),
                start_mask: 2,
                bounded_jump: true,
            }));
        }
        let first = batch.slice(0, 512);
        let second = batch.slice(512, rows - 512);
        let mut yields = 0;
        for (batches, closed) in
            [(vec![first.clone()], false), (vec![first, second], true)]
        {
            driver
                .replace_collection(
                    BatchCollection::try_new(batches, batch.schema()).unwrap(),
                )
                .unwrap();
            driver.final_flush = closed;
            driver.end_row = driver.collection.num_rows();
            yields += finish_local_collection(&mut driver, budget, 200_000);
            if !closed {
                assert!(driver.scratch.as_ref().unwrap().cursor.row_idx <= 508);
                driver.head_generation =
                    CollectionHeadGeneration::new(driver.head_generation.get() + 1);
            }
        }
        assert!(yields > 1);
        driver.flush_output(rows, true, None).unwrap();
        (
            driver.concat_output(),
            driver.metrics.candidate_starts.value(),
        )
    };
    let (control, control_starts) = run(7, false);
    // The first four matches start before the 512-row head boundary and end
    // on the first row of the appended batch. Adjacent C rows also overlap.
    let expected_ids = [
        (508, 512),
        (509, 512),
        (510, 512),
        (511, 512),
        (1097, 1101),
        (1098, 1102),
        (1099, 1102),
        (1100, 1102),
        (1101, 1102),
        (1696, 1700),
        (1697, 1700),
        (1698, 1700),
        (1699, 1700),
    ]
    .into_iter()
    .flat_map(|(start, end)| start..=end)
    .collect::<Vec<u32>>();
    assert_eq!(u32_values(&control, "id"), expected_ids);
    for budget in [1, 2, 3, 7] {
        let (actual, starts) = run(budget, true);
        assert_eq!(u32_values(&actual, "id"), expected_ids);
        assert_eq!(actual, control);
        assert!(
            starts < control_starts,
            "packed anchors must prune candidate starts: budget={budget}, packed={starts}, control={control_starts}"
        );
    }
}
