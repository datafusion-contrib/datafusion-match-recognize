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

//! Selected-output transactions, failed commits, and resource cleanup.

use super::*;
use crate::core::MatchSummaryField;
use crate::execution::matching::{ExecutableDirectCountSummary, ExecutableOutputPlan};
use crate::execution::storage::accumulator::MatchAccumulator;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;

fn assert_selected_commit_retry_is_rejected(driver: &mut CollectionTestDriver) {
    driver.scratch.as_mut().unwrap().reset_for_partition(0, 1);
    assert!(driver.scratch.as_ref().unwrap().collection.is_poisoned());
    assert_eq!(driver.accumulator.take_matches_total(), 0);
    let snapshot = |driver: &CollectionTestDriver| {
        let scan = driver.scratch.as_ref().unwrap();
        format!(
            "{:?}",
            (
                &scan.aggregation.scratch.array_arena,
                &scan.scan_state.governor,
                &scan.partition,
                scan.cursor,
                (
                    scan.collection.bound_partition_id(),
                    scan.collection.head_generation(),
                    scan.collection.provider_backing().is_some(),
                    driver.pending_output.len(),
                ),
            )
        )
    };
    driver.matcher.perturb_poisoned_retry_settings_for_test();

    for head in [1, 2] {
        driver.head_generation = CollectionHeadGeneration::new(head);
        let before = snapshot(driver);
        let error = driver
            .step(crate::config::YieldPolicy::Disabled, None)
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("terminally poisoned"), "{error}");
        assert_eq!(snapshot(driver), before);
        assert_eq!(driver.accumulator.take_matches_total(), 0);
        assert!(driver.pending_output.is_empty());
    }
}

fn drive_selected_output(
    driver: &mut CollectionTestDriver,
    cancel: bool,
    observe: impl Fn(&CollectionTestDriver, &mut Vec<&'static str>) -> bool,
) -> Vec<&'static str> {
    let abort = Arc::new(AtomicBool::new(false));
    driver.matcher.services.abort_signal = Some(Arc::clone(&abort));
    let mut transcript = Vec::new();
    for _ in 0..10_000 {
        let progress = driver.step(crate::config::YieldPolicy::from_test_budget(1), None);
        if abort.load(Ordering::Relaxed) {
            let error =
                progress.expect_err("resumed selected output must honor cancellation");
            assert!(error.to_string().contains("cancelled"), "{error}");
            assert_failed_selected_commit_state(driver, 0, 1);
            assert!(driver.scratch.as_ref().unwrap().selected_output.is_none());
            transcript.push("cancelled");
            break;
        }
        match progress.unwrap() {
            MrComputeStep::Complete => {
                transcript.push("complete");
                break;
            }
            MrComputeStep::Yield => {
                let scan = driver.scratch.as_ref().unwrap();
                if scan.selected_output.is_some() {
                    assert!(
                        driver.pending_output.is_empty(),
                        "selected prefix must stay private"
                    );
                    assert_eq!(scan.partition.next_match_number, 1);
                    assert_eq!(scan.cursor.row_idx, 0);
                    assert_eq!(driver.accumulator.take_matches_total(), 0);
                    let staged = observe(driver, &mut transcript);
                    if cancel && staged {
                        abort.store(true, Ordering::Relaxed);
                    }
                }
                driver.assert_bound_head();
            }
        }
    }
    transcript
}

#[test]
fn selected_output_chunks_preserve_atomicity_and_cancel_without_publication() {
    const ROWS: usize = 1025;
    let test_case = |force_generic, disable_compact, batch_size| {
        let ids = (0..ROWS as u32).collect::<Vec<_>>();
        let batch = make_batch(&ids, &[("A", vec![true; ROWS])]);
        let pattern = rep(sym("A"), RepetitionQuantifier::OneOrMore);
        let compiled = compile_test_pattern(pattern.clone(), &["A"]);
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
        let mut config = deterministic_test_config();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = disable_compact;
        config.limits.cancellation_poll_interval = 1;
        let symbol_programs = compact_symbol_programs(compiled.as_ref());
        let mut driver = CollectionTestDriver::try_new(
            batch,
            NormalizedPattern::Ast(pattern),
            compiled,
            &config,
            batch_size,
            output,
            move |input| {
                input.symbols.symbol_programs = symbol_programs;
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        driver.matcher.force_generic_scan_for_test(force_generic);
        driver.enable_matcher_metrics();
        driver
    };

    for (force_generic, disable_compact, batch_size) in [
        (false, false, 31),
        (true, false, 31),
        (true, true, 1024),
        (true, true, 2048),
    ] {
        let mut baseline = test_case(force_generic, disable_compact, batch_size);
        assert!(matches!(
            baseline
                .step(crate::config::YieldPolicy::Disabled, None)
                .unwrap(),
            MrComputeStep::Complete
        ));
        baseline.flush_output(ROWS, true, None).unwrap();
        let expected = baseline.concat_output();
        assert_match_rows(
            &expected,
            &(0..ROWS as u32).collect::<Vec<_>>(),
            &vec![1; ROWS],
            &(1..=ROWS as i64).collect::<Vec<_>>(),
            None,
        );
        assert_eq!(
            output_array::<StringArray>(
                &expected,
                MatchMetadataColumn::Classifier.as_ref()
            ),
            &StringArray::from(vec!["A"; ROWS])
        );
        assert_eq!(
            baseline.metrics.route_path_compact.value() > 0,
            !disable_compact,
            "Lane and compact General use compressed selected paths"
        );

        assert_eq!(
            baseline.metrics.route_scan_specialized.value() > 0,
            !force_generic
        );
        assert_eq!(
            baseline.metrics.route_scan_generic.value() > 0,
            force_generic
        );

        for cancel in [false, true] {
            let mut driver = test_case(force_generic, disable_compact, batch_size);
            let saw_fill = std::cell::Cell::new(false);
            let transcript =
                drive_selected_output(&mut driver, cancel, |driver, transcript| {
                    saw_fill.set(
                        saw_fill.get()
                            || driver
                                .scratch
                                .as_ref()
                                .unwrap()
                                .selected_output
                                .as_ref()
                                .unwrap()
                                .is_filling(),
                    );
                    if driver.metrics.output_materializations.value() == 0
                        && transcript.is_empty()
                    {
                        transcript.push("selected output pending");
                    }
                    let staged = (!force_generic
                        || driver.metrics.output_materializations.value() == 1)
                        && !driver.accumulator.is_empty();
                    if staged && !transcript.contains(&"private output staged") {
                        transcript.push("private output staged");
                    }
                    staged
                });
            let oversized_fill = force_generic && ROWS > batch_size.max(256);
            assert_eq!(saw_fill.get(), oversized_fill);
            let mut expected_transcript = Vec::new();
            if !force_generic || oversized_fill {
                expected_transcript.push("selected output pending");
            }
            expected_transcript.extend([
                "private output staged",
                if cancel { "cancelled" } else { "complete" },
            ]);
            assert_eq!(transcript, expected_transcript);
            if !cancel {
                assert_selected_path_counts(&driver.metrics, usize::from(force_generic));
                assert_eq!(
                    driver.metrics.output_compact_matches.value(),
                    usize::from(!force_generic)
                );
                assert_eq!(driver.accumulator.take_matches_total(), 1);
                driver.flush_output(ROWS, true, None).unwrap();
                assert_eq!(driver.concat_output(), expected);
            }
        }
    }
}

fn compact_outputs() -> [(RowsPerMatch, bool); 3] {
    [
        (RowsPerMatch::OneRow, false),
        (RowsPerMatch::OneRow, true),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Omit), false),
    ]
}

fn compact_selected_driver(
    mode: RowsPerMatch,
    counts_with_input: bool,
) -> CollectionTestDriver {
    let rows = crate::execution::common::progress::COARSE_WORK_BATCH_SIZE + 1;
    let batch = make_batch(
        &(0..rows as u32).collect::<Vec<_>>(),
        &[("A", vec![true; rows])],
    );
    let pattern = rep(sym("A"), RepetitionQuantifier::OneOrMore);
    let compiled = compile_test_pattern(pattern.clone(), &["A"]);
    let symbol_programs = compact_symbol_programs(compiled.as_ref());
    let output = RowOutputHarness::new(
        MatchRecognizeOutputSpec::new(
            vec![],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        mode.clone(),
    );
    let mut config = deterministic_test_config();
    config.diagnostics.disable_pattern_optimizer = true;
    config.diagnostics.disable_compact_paths = false;
    config.limits.cancellation_poll_interval = 1;
    let mut driver = CollectionTestDriver::try_new(
        batch,
        NormalizedPattern::Ast(pattern),
        compiled,
        &config,
        31,
        output,
        move |input| {
            input.symbols.symbol_programs = symbol_programs;
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(mode);
        },
    )
    .unwrap();
    if counts_with_input {
        let compiled = driver.matcher.automaton_arc();
        let schema = driver.collection.schema();
        let output = ExecutableOutputPlan::try_direct_counts(
            schema.as_ref(),
            MatchRecognizeOutputSpec::new(
                vec![0],
                vec![MatchMetadataColumn::MatchNumber],
                vec![],
            ),
            Arc::from([]),
            vec![ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    0,
                    Arc::new(Field::new("count", DataType::Int64, false)),
                ),
                None,
            )],
            &compiled,
        )
        .unwrap();
        driver.accumulator =
            MatchAccumulator::try_new_unbounded(Arc::clone(schema), compiled, 1, output)
                .unwrap();
    }
    driver.enable_matcher_metrics();
    driver
}

#[test]
fn compact_selected_output_resumes_without_early_publication() {
    for (mode, counts_with_input) in compact_outputs() {
        let mut baseline = compact_selected_driver(mode.clone(), counts_with_input);
        baseline.matcher.force_generic_scan_for_test(true);
        assert_eq!(
            baseline
                .step(crate::config::YieldPolicy::Disabled, None)
                .unwrap(),
            MrComputeStep::Complete
        );
        baseline.flush_output(baseline.end_row, true, None).unwrap();
        let expected = baseline.concat_output();
        if matches!(mode, RowsPerMatch::AllRows(_)) {
            assert_eq!(expected.num_rows(), baseline.end_row);
        }

        for cancel in [false, true] {
            let mut driver = compact_selected_driver(mode.clone(), counts_with_input);
            let transcript =
                drive_selected_output(&mut driver, cancel, |driver, transcript| {
                    // Atomic flushing moves the private row into a complete
                    // staged batch before the selected transaction can commit.
                    let staged = !driver.accumulator.is_empty()
                        || driver
                            .scratch
                            .as_ref()
                            .unwrap()
                            .selected_output
                            .as_ref()
                            .is_some_and(|output| output.has_staged_batches());
                    if staged && transcript.is_empty() {
                        transcript.push("output prepared privately");
                    }
                    staged
                });
            assert_eq!(
                transcript,
                [
                    "output prepared privately",
                    if cancel { "cancelled" } else { "complete" },
                ]
            );
            assert_eq!(driver.metrics.output_materializations.value(), 0);
            if !cancel {
                assert_eq!(driver.metrics.output_compact_matches.value(), 1);
                assert_eq!(driver.accumulator.take_matches_total(), 1);
                driver.flush_output(driver.end_row, true, None).unwrap();
                assert_eq!(driver.concat_output(), expected);
            }
        }
    }
}

#[test]
fn compact_selected_failures_publish_neither_match_nor_cursor() {
    for (mode, counts_with_input) in compact_outputs() {
        {
            let mut driver = compact_selected_driver(mode.clone(), counts_with_input);
            driver.accumulator.fail_next_match_preparation();
            let error = driver
                .step(crate::config::YieldPolicy::Disabled, None)
                .expect_err("failed compact preparation must remain private");
            assert!(
                error
                    .to_string()
                    .contains("output failure before selected-match mutation"),
                "{error}"
            );
            assert_eq!(driver.accumulator.take_matches_total(), 0);
            assert_eq!(driver.metrics.output_compact_matches.value(), 0);
            assert_eq!(driver.metrics.output_materializations.value(), 0);
            assert_failed_selected_commit_state(&driver, 0, 1);
        }
    }
}

#[test]
fn symbol_skip_validation_fails_before_output_commit() {
    for (batch, pattern, skip, skip_target, expected_error) in [
        (
            make_batch(
                &[1, 2],
                &[("A", vec![true, false]), ("B", vec![false, true])],
            ),
            concat(vec![sym("A"), sym("B")]),
            AfterMatchSkip::ToFirst("A".into()),
            SymbolId::try_new(1, 3).unwrap(),
            "does not advance",
        ),
        (
            make_batch(&[1], &[("A", vec![true]), ("B", vec![false])]),
            alt(vec![sym("A"), sym("B")]),
            AfterMatchSkip::ToFirst("B".into()),
            SymbolId::try_new(2, 3).unwrap(),
            "symbol not found",
        ),
    ] {
        let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
        let compiled = compile_test_pattern(pattern, &["A", "B"]);
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;
        let output_spec = test_output_program(
            &batch,
            compiled.as_ref(),
            MatchMetadataColumn::public_output().to_vec(),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        );
        let matcher = test_matcher_with_skip_target(
            &batch,
            normalized_pattern,
            Arc::clone(&compiled),
            &skip,
            Some(skip_target),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &config,
        );
        let mut driver =
            CollectionTestDriver::try_new_with_matcher(batch, 1, output_spec, matcher)
                .unwrap();
        let cursor = driver.scratch.as_ref().unwrap().cursor;
        let initial_cursor = cursor.row_idx;

        let error = driver
            .step(crate::config::YieldPolicy::Disabled, None)
            .expect_err("an invalid selected-symbol cursor must fail");

        assert!(error.to_string().contains(expected_error), "{error}");
        assert!(driver.accumulator.is_empty());
        assert_eq!(driver.accumulator.take_matches_total(), 0);
        assert_selected_path_counts(&driver.metrics, 1);
        assert_failed_selected_commit_state(&driver, initial_cursor, 1);
    }
}

fn selected_commit_failure_driver(
    flush_threshold: usize,
    force_generic: bool,
) -> CollectionTestDriver {
    selected_commit_failure_driver_with(flush_threshold, force_generic, true, |_, _| {})
}

fn selected_commit_failure_driver_with(
    flush_threshold: usize,
    force_generic: bool,
    disable_compact_paths: bool,
    configure: impl FnOnce(&CompiledAutomaton, &mut ExecutableMatchProgramInput),
) -> CollectionTestDriver {
    let batch = make_batch(&[1], &[("A", vec![true])]);
    let compiled = compile_test_pattern(sym("A"), &["A"]);
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    config.diagnostics.disable_compact_paths = disable_compact_paths;
    config.limits.cancellation_poll_interval = 1;
    let output_spec = test_output_program(
        &batch,
        compiled.as_ref(),
        MatchMetadataColumn::public_output().to_vec(),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
    );
    let symbol_programs = compact_symbol_programs(compiled.as_ref());
    let configure_compiled = Arc::clone(&compiled);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        single_a_normalized_pattern(),
        compiled,
        &config,
        flush_threshold,
        output_spec,
        move |input| {
            input.symbols.symbol_programs = symbol_programs;
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(RowsPerMatch::AllRows(EmptyMatchesMode::Show));
            configure(&configure_compiled, input);
        },
    )
    .unwrap();
    driver.enable_matcher_metrics();
    driver.matcher.force_generic_scan_for_test(force_generic);
    driver
}

fn assert_selected_failure_route(driver: &CollectionTestDriver, generic: bool) {
    assert_eq!(driver.metrics.route_scan_specialized.value() > 0, !generic);
    assert_eq!(driver.metrics.route_scan_generic.value() > 0, generic);
}

#[test]
fn no_match_advances_once_without_publishing_or_rerunning_the_predicate() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let mut driver =
        selected_commit_failure_driver_with(16, true, true, move |compiled, input| {
            let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
            let predicate = Arc::new(CountingBoolExpr::returning(observed, false))
                as Arc<dyn PhysicalExpr>;
            input.symbols.symbol_programs =
                test_symbol_programs_for_automaton(compiled, &[(symbol, predicate)], 0);
        });
    finish_local_collection(&mut driver, 1, 100);
    let scan = driver.scratch.as_ref().unwrap();
    assert_eq!(scan.cursor.row_idx, 1);
    assert_eq!(scan.partition.next_match_number, 1);
    assert!(driver.accumulator.is_empty());
    assert!(driver.pending_output.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn lane_checkpoint_cancellation_releases_owned_resources_without_fallback() {
    let mut driver = selected_commit_failure_driver(16, false);
    let lane_bytes = driver
        .matcher
        .program
        .base_variant()
        .lane_scan_program()
        .unwrap()
        .capacity
        .scan_resource_bytes;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let state_memory =
        Arc::new(MemoryConsumer::new("lane-checkpoint-drop").register(&pool));
    let logical = driver
        .scratch
        .as_ref()
        .unwrap()
        .partition
        .logical()
        .unwrap()
        .clone();
    driver.scratch = Some(ScanContext::new_with_state_memory(
        driver.matcher.automaton().nfa().state_count(),
        driver.matcher.automaton().num_symbols(),
        1,
        state_memory,
    ));
    let scan = driver.scratch.as_mut().unwrap();
    scan.partition.execution = Some(driver.matcher.execution_binding());
    scan.partition.logical = Some(logical);
    let stable_bytes = pool.reserved();
    let aborted = Arc::new(AtomicBool::new(false));
    driver.matcher.services.abort_signal = Some(Arc::clone(&aborted));
    let cursor = driver.scratch.as_ref().unwrap().cursor;
    let initial_cursor = cursor.row_idx;

    assert_eq!(
        driver
            .step(crate::config::YieldPolicy::from_test_budget(1), None,)
            .unwrap(),
        MrComputeStep::Yield
    );
    assert!(driver.scratch.as_ref().unwrap().lane_continuation_is_live());
    assert!(
        driver
            .scratch
            .as_ref()
            .unwrap()
            .lane_scan_state()
            .unwrap()
            .is_at_row_boundary()
    );
    assert_eq!(pool.reserved(), stable_bytes + lane_bytes);
    assert!(driver.accumulator.is_empty());
    aborted.store(true, Ordering::SeqCst);
    driver.assert_bound_head();
    let error = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .expect_err("a live lane must fail rather than switch routes");
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert!(driver.metrics.route_scan_specialized.value() > 0);
    assert_eq!(driver.metrics.route_scan_generic.value(), 0);
    assert_failed_selected_commit_state(&driver, initial_cursor, 1);
    drop(driver);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn lane_direct_predicate_failure_matches_generic_without_publication() {
    use datafusion::logical_expr::{Operator, lit};
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};
    let runtime_a = SymbolId::try_new(1, 3).unwrap();
    let runtime_b = SymbolId::try_new(2, 3).unwrap();
    let max_duration =
        datafusion::scalar::ScalarValue::DurationNanosecond(Some(i64::MAX));
    let one_duration = datafusion::scalar::ScalarValue::DurationNanosecond(Some(1));
    let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Literal::new(max_duration.clone())),
            Operator::Plus,
            Arc::new(Literal::new(one_duration.clone())),
        )),
        Operator::Eq,
        Arc::new(Literal::new(one_duration.clone())),
    ));
    let programs = SymbolProgramTable::try_new(
        vec![
            test_user_symbol_program(
                runtime_a,
                SymbolEvalMode::Static,
                None,
                None,
                Vec::new(),
                None,
            ),
            UserSymbolProgram::try_new(
                runtime_b,
                SymbolEvalMode::Incremental,
                Some(predicate),
                None,
                Vec::new(),
                Some(predicate_test_helper::compile(
                    (lit(max_duration) + lit(one_duration.clone())).eq(lit(one_duration)),
                    &[],
                    vec![],
                )),
            )
            .unwrap(),
        ],
        RegisterLayout::empty_compact(0),
    )
    .unwrap();
    let run = |accept_a, force_generic, complete_prefix| {
        let batch = make_batch(&[1], &[("A", vec![accept_a]), ("B", vec![true])]);
        // A remains incomplete, so the fallible B sibling is still reached.
        let preferred = if complete_prefix {
            sym("A")
        } else {
            concat(vec![sym("A"), sym("A")])
        };
        let pattern = alt(vec![preferred, sym("B")]);
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;
        config.limits.cancellation_poll_interval = 1;
        let output_spec = test_output_program(
            &batch,
            compiled.as_ref(),
            MatchMetadataColumn::public_output().to_vec(),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        );
        let programs = programs.clone();
        let mut driver = CollectionTestDriver::try_new(
            batch,
            NormalizedPattern::Ast(pattern),
            compiled,
            &config,
            16,
            output_spec,
            move |input| {
                input.symbols.symbol_programs = programs;
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(RowsPerMatch::AllRows(EmptyMatchesMode::Show));
            },
        )
        .unwrap();
        driver.enable_matcher_metrics();
        driver.matcher.force_generic_scan_for_test(force_generic);
        let cursor = driver.scratch.as_ref().unwrap().cursor;
        if accept_a && complete_prefix {
            assert_eq!(
                driver
                    .step(crate::config::YieldPolicy::Disabled, None)
                    .expect("an accepting A must cut off the fallible B sibling"),
                MrComputeStep::Complete
            );
            assert!(!driver.accumulator.is_empty());
            assert_eq!(driver.metrics.accepted_edges.value(), 1);
            return None;
        }
        let error = driver
            .step(crate::config::YieldPolicy::Disabled, None)
            .expect_err("division by zero must fail before successor publication");
        assert_selected_failure_route(&driver, force_generic);
        assert!(driver.accumulator.is_empty());
        assert_failed_selected_commit_state(&driver, cursor.row_idx, 1);
        assert_eq!(
            driver.metrics.accepted_edges.value(),
            usize::from(accept_a),
            "completed transitions before error: accept_a={accept_a}, generic={force_generic}"
        );
        Some(error)
    };

    for (accept_a, complete_prefix) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        for force_generic in [true, false] {
            let Some(error) = run(accept_a, force_generic, complete_prefix) else {
                assert!(accept_a && complete_prefix);
                continue;
            };
            assert!(
                matches!(error, datafusion::common::DataFusionError::Context(_, _)),
                "{error}"
            );
            assert!(
                error.to_string().contains("MATCH_RECOGNIZE DEFINE \"B\"")
                    && error.to_string().contains("Overflow happened on"),
                "{error}"
            );
        }
    }
}

#[test]
fn preparation_failure_preserves_primary_error_and_rejects_poisoned_retries() {
    let mut driver = selected_commit_failure_driver(16, true);
    driver.accumulator.fail_next_match_preparation();
    let cursor = driver.scratch.as_ref().unwrap().cursor;
    let initial_cursor = cursor.row_idx;

    let error = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .expect_err("pre-mutation output failure must abort the selected commit");

    assert!(
        error
            .to_string()
            .contains("output failure before selected-match mutation"),
        "{error}"
    );
    driver
        .accumulator
        .validate_no_pending_builder_tail()
        .unwrap();
    assert_eq!(driver.accumulator.take_matches_total(), 0);
    assert_failed_selected_commit_state(&driver, initial_cursor, 1);
    assert_selected_path_counts(&driver.metrics, 1);
    assert_selected_failure_route(&driver, true);
    assert!(driver.metrics.route_path_ordinary.value() > 0);
    assert_eq!(driver.metrics.route_path_compact.value(), 0);
    assert_selected_commit_retry_is_rejected(&mut driver);
}

#[test]
fn history_flush_failure_preserves_private_output() {
    let mut driver = selected_commit_failure_driver(1, true);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let reservation = MemoryConsumer::new("post-output-error-test").register(&pool);
    let mut history =
        SharedHistoryBuffer::new(Arc::clone(driver.collection.schema()), reservation);
    let history_ids = (0..101).collect::<Vec<u32>>();
    history
        .append(make_batch(
            &history_ids,
            &[("A", vec![true; history_ids.len()])],
        ))
        .unwrap();
    history.prune(history_ids.len());
    let initial_cursor = {
        let cursor = driver.scratch.as_ref().unwrap().cursor;
        cursor.row_idx
    };
    driver.global_offset = 100;

    let error = driver
        .step(crate::config::YieldPolicy::Disabled, Some(&history))
        .expect_err("output flush must reject history that was already pruned");

    assert!(error.to_string().contains("already pruned"), "{error}");
    assert!(
        !driver.accumulator.is_empty(),
        "post-output errors are terminal; candidate cleanup must not claim builder rollback"
    );
    assert_eq!(driver.accumulator.take_matches_total(), 0);
    assert_failed_selected_commit_state(&driver, initial_cursor, 1);
    assert_eq!(driver.metrics.output_materializations.value(), 1);
    assert_selected_failure_route(&driver, true);
}

#[test]
fn cancellation_after_output_preparation_preserves_privacy_for_lane_and_general() {
    for (force_generic, compact_lane) in [(false, true), (false, false), (true, false)] {
        let mut driver = selected_commit_failure_driver_with(
            16,
            force_generic,
            !compact_lane,
            |_, _| {},
        );
        driver.accumulator.cancel_next_match_publication();
        let initial_cursor = {
            let cursor = driver.scratch.as_ref().unwrap().cursor;
            cursor.row_idx
        };

        let error = driver
            .step(crate::config::YieldPolicy::Disabled, None)
            .expect_err("post-preparation failure must abort prepared output");

        assert!(error.to_string().contains("cancelled"), "{error}");
        if compact_lane {
            assert!(
                driver.accumulator.is_empty(),
                "direct classified publication checks cancellation before mutating the builder"
            );
        } else {
            assert!(
                !driver.accumulator.is_empty(),
                "successful preparation should leave only a private poisoned builder tail"
            );
        }
        assert_eq!(driver.accumulator.take_matches_total(), 0);
        assert_failed_selected_commit_state(&driver, initial_cursor, 1);
        if compact_lane {
            assert_eq!(driver.metrics.route_scan_generic.value(), 0);
        } else {
            assert_selected_failure_route(&driver, force_generic);
        }
    }
}

#[test]
fn selected_match_number_boundaries_are_transactional() {
    let maximum = i64::MAX as u64;
    for (number, valid) in [(maximum, true), (maximum + 1, false)] {
        let mut driver = selected_commit_failure_driver(16, true);
        driver.scratch.as_mut().unwrap().partition.next_match_number = number;
        let initial_cursor = driver.scratch.as_ref().unwrap().cursor.row_idx;
        let result = driver.step(crate::config::YieldPolicy::Disabled, None);
        if valid {
            assert_eq!(result.unwrap(), MrComputeStep::Complete);
            assert_eq!(
                driver.scratch.as_ref().unwrap().partition.next_match_number,
                maximum + 1
            );
            assert_eq!(driver.accumulator.take_matches_total(), 1);
            driver.flush_output(1, true, None).unwrap();
            assert_eq!(
                i64_values(
                    &driver.concat_output(),
                    MatchMetadataColumn::MatchNumber.as_ref()
                ),
                [i64::MAX]
            );
        } else {
            let error =
                result.expect_err("SQL BIGINT overflow must fail before publication");
            assert!(
                error
                    .to_string()
                    .contains("match number cannot be represented as SQL BIGINT"),
                "{error}"
            );
            assert!(driver.accumulator.is_empty());
            assert_eq!(driver.accumulator.take_matches_total(), 0);
            assert_selected_path_counts(&driver.metrics, 1);
            assert_failed_selected_commit_state(&driver, initial_cursor, number);
        }
    }
}
