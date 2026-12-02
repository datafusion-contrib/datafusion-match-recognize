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

//! Collection resumption, cooperative progress, and cancellation ownership.

mod continuous;
mod selected_commit;
use super::*;
use crate::execution::identity::CollectionHeadGeneration;
use crate::execution::matching::owned_partition_key;
use crate::execution::storage::collection::BatchCollection;

fn assert_failed_selected_commit_state(
    driver: &CollectionTestDriver,
    initial_cursor: usize,
    match_number: u64,
) {
    assert!(driver.pending_output.is_empty());
    let scan_ctx = driver.scratch.as_ref().unwrap();
    assert!(scan_ctx.collection.is_poisoned());
    assert_eq!(scan_ctx.partition.next_match_number, match_number);
    assert_eq!(scan_ctx.cursor.row_idx, initial_cursor);
    assert!(!scan_ctx.has_live_continuation());
    assert!(scan_ctx.scan_state.incumbent.is_none());
    assert!(scan_ctx.thread_store.node_arena.is_empty());
    assert!(!scan_ctx.has_active_states());
}

#[test]
fn hybrid_first_leaf_cancellation_suppresses_later_leaf_and_cleans_state() {
    let batch = make_batch(&[1], &[("A", vec![true])]);
    let normalized_pattern = single_a_normalized_pattern();
    let compiled = compile_test_pattern(sym("A"), &["A"]);
    let abort = Arc::new(AtomicBool::new(false));
    let first_calls = Arc::new(AtomicUsize::new(0));
    let second_calls = Arc::new(AtomicUsize::new(0));
    let first: Arc<dyn PhysicalExpr> = Arc::new(
        CountingBoolExpr::returning(Arc::clone(&first_calls), true)
            .abort_on_evaluate(Arc::clone(&abort)),
    );
    let second: Arc<dyn PhysicalExpr> =
        Arc::new(CountingBoolExpr::returning(Arc::clone(&second_calls), true));
    let guard = PhysicalHybridGuardExpr::And(
        Box::new(PhysicalHybridGuardExpr::Local(Arc::clone(&first))),
        Box::new(PhysicalHybridGuardExpr::And(
            Box::new(PhysicalHybridGuardExpr::Local(second)),
            Box::new(PhysicalHybridGuardExpr::Unknown),
        )),
    );
    let symbol_programs = SymbolProgramTable::try_new(
        vec![test_user_symbol_program(
            SymbolId::try_new(1, compiled.num_symbols()).unwrap(),
            SymbolEvalMode::Hybrid,
            Some(Arc::clone(&first)),
            Some(guard),
            vec![],
            None,
        )],
        RegisterLayout::default(),
    )
    .unwrap();
    let mut config = deterministic_test_config();
    config.limits.cancellation_poll_interval = 1;
    let output_spec =
        test_output_program(&batch, compiled.as_ref(), vec![], RowsPerMatch::OneRow);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        normalized_pattern,
        compiled,
        &config,
        2,
        output_spec,
        move |input| {
            input.symbols.symbol_programs = symbol_programs;
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(RowsPerMatch::OneRow);
        },
    )
    .unwrap();
    driver.enable_matcher_metrics();
    driver.matcher.services.abort_signal = Some(abort);

    let error = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .unwrap_err();

    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_calls.load(Ordering::SeqCst), 0);
    assert!(driver.pending_output.is_empty());
    assert!(driver.accumulator.is_empty());
    let scan = driver.scratch.as_ref().unwrap();
    let scratch = &scan.aggregation.scratch;
    assert!(scratch.scratch_agg_columns.is_empty());
    assert_eq!(scratch.array_arena.reserved_bytes(), 0);
    assert_eq!(scan.thread_store.navigation_frame_count(), 0);
    assert!(driver.metrics.route_evaluator_fallback.value() > 0);
}

fn run_resumed_collections_to_batch(
    matcher: &mut PatternMatcher,
    batches: &[RecordBatch],
    output: RowOutputHarness,
) -> RecordBatch {
    let mut driver = CollectionTestDriver::try_new_with_matcher(
        batches[0].clone(),
        batches.len() + 1,
        output,
        matcher,
    )
    .unwrap();
    driver.enable_matcher_metrics();
    let partition_key = owned_partition_key(vec![
        datafusion::scalar::ScalarValue::Utf8(Some("wide-partition-key".repeat(8))),
        datafusion::scalar::ScalarValue::Decimal128(Some(12_345), 20, 4),
    ]);
    driver
        .configure_initial_partition_key(Some(partition_key.clone()))
        .unwrap();

    for (i, batch) in batches.iter().enumerate() {
        driver
            .replace_collection(
                BatchCollection::try_new(batches[..=i].to_vec(), batch.schema()).unwrap(),
            )
            .unwrap();
        driver.end_row = driver.collection.num_rows();
        driver.final_flush = i + 1 == batches.len();
        let progress = driver
            .step(crate::config::YieldPolicy::Disabled, None)
            .unwrap();
        assert!(matches!(progress, MrComputeStep::Complete));
        let scan = driver.scratch.as_ref().unwrap();
        assert!(Arc::ptr_eq(
            scan.partition.logical().unwrap().key.canonical().unwrap(),
            &partition_key
        ));
        if i + 1 < batches.len() {
            assert!(!scan.has_live_continuation());
            assert_eq!(
                scan.cursor.row_idx, 0,
                "incomplete A/B/C start stays pending"
            );
            assert_eq!(scan.min_retained_input_row(0).unwrap(), 0);
            driver.assert_bound_head();
            let next_generation = driver
                .head_generation
                .get()
                .checked_add(1)
                .expect("test collection head generation must not overflow");
            driver.head_generation = CollectionHeadGeneration::new(next_generation);
        }
    }
    driver
        .flush_output(driver.collection.num_rows(), true, None)
        .unwrap();

    assert!(
        !driver.pending_output.is_empty(),
        "expected at least one output batch from resumed collection processing"
    );
    let generic = driver.matcher.generic_scan_forced_by_control();
    assert_eq!(driver.metrics.route_scan_specialized.value() > 0, !generic);
    assert_eq!(driver.metrics.route_scan_generic.value() > 0, generic);
    driver.concat_output()
}

#[test]
fn minimal_governor_yield_preserves_complete_output_and_progress_epoch() {
    let ids = (1..=4).collect::<Vec<_>>();
    let batch = make_batch(&ids, &[("A", vec![true; ids.len()])]);
    let compiled = compile_single_a_pattern();
    let run = |budget| {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;
        let mut matcher = build_test_matcher(
            Arc::clone(&batch.schema()),
            single_a_normalized_pattern(),
            Arc::clone(&compiled),
            &config,
            |input| {
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(RowsPerMatch::OneRow);
            },
        )
        .unwrap();
        let (output, metrics, yielded, progress_epoch, saw_continuation) =
            run_partitioned_matcher_to_batch(&mut matcher, &batch, budget);
        if budget != 0 {
            assert!(
                saw_continuation,
                "finite generic budget {budget} never retained the canonical key in a continuation"
            );
        }
        (
            budget,
            output,
            progress_epoch,
            yielded,
            metrics.accepted_edges.value(),
        )
    };
    let observations = [0, 1].map(run);
    let (_, baseline, baseline_epoch, _, _) = &observations[0];

    for (budget, output, progress_epoch, yielded, transitions) in &observations {
        assert_eq!(output, baseline, "budget {budget} changed logical output");
        assert_match_rows(output, &[1, 2, 3, 4], &[1, 2, 3, 4], &[1; 4], Some("A"));
        assert_eq!(
            *transitions, 4,
            "yielding must not replay semantic transitions"
        );
        assert!(
            progress_epoch >= baseline_epoch,
            "budget {budget} lost completed work: {progress_epoch} < {baseline_epoch}"
        );
        assert_eq!(
            *yielded,
            *budget != 0,
            "budget {budget} did not exercise its declared yield policy"
        );
    }
}

#[test]
fn process_rows_collection_resumes_match_across_boundary() {
    let batches = vec![
        make_batch(
            &[1],
            &[("A", vec![true]), ("B", vec![false]), ("C", vec![false])],
        ),
        make_batch(
            &[2],
            &[("A", vec![false]), ("B", vec![true]), ("C", vec![false])],
        ),
        make_batch(
            &[3],
            &[("A", vec![false]), ("B", vec![false]), ("C", vec![true])],
        ),
    ];

    let pattern = concat(vec![sym("A"), sym("B"), sym("C")]);
    let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
    let compiled = compile_test_pattern(pattern, &["A", "B", "C"]);
    let build = || {
        let symbol_programs = compact_symbol_programs(compiled.as_ref());
        build_test_matcher(
            batches[0].schema(),
            normalized_pattern.clone(),
            Arc::clone(&compiled),
            &MatchRecognizeConfig::default(),
            move |input| {
                input.symbols.symbol_programs = symbol_programs;
                input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
                input.set_rows_per_match(RowsPerMatch::OneRow);
            },
        )
        .unwrap()
    };
    let output = RowOutputHarness::new(
        MatchRecognizeOutputSpec::new(
            vec![],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        RowsPerMatch::OneRow,
    );
    let out = run_resumed_collections_to_batch(&mut build(), &batches, output);

    assert_eq!(
        i64_values(&out, MatchMetadataColumn::MatchNumber.as_ref()),
        vec![1, 1, 1]
    );
}

#[test]
fn cancellation_discards_private_state_before_any_transition() {
    let batch = make_batch(&[1], &[("A", vec![true])]);
    let compiled = compile_single_a_pattern();
    let config = MatchRecognizeConfig::default();
    let output_spec =
        test_output_program(&batch, compiled.as_ref(), vec![], RowsPerMatch::OneRow);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        single_a_normalized_pattern(),
        Arc::clone(&compiled),
        &config,
        1,
        output_spec,
        |input| {
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(RowsPerMatch::OneRow);
        },
    )
    .unwrap();
    driver.enable_matcher_metrics();
    driver.matcher.services.abort_signal = Some(Arc::new(AtomicBool::new(true)));
    let cursor = driver.scratch.as_ref().unwrap().cursor;
    let initial_cursor = cursor.row_idx;

    assert_eq!(driver.metrics.accepted_edges.value(), 0);
    let error = driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .expect_err("pre-cancelled matcher must stop at the collection boundary");

    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(driver.metrics.accepted_edges.value(), 0);
    assert!(driver.accumulator.is_empty());
    assert_eq!(driver.accumulator.take_matches_total(), 0);
    assert_selected_path_counts(&driver.metrics, 0);
    assert_failed_selected_commit_state(&driver, initial_cursor, 1);
}
