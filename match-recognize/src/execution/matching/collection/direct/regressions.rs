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

//! Regressions for suffix flush scheduling and capture ownership.

use super::*;
use crate::config::{CancellationPolicy, MatchRecognizeConfig, YieldPolicy};
use crate::core::vm::RegisterLayout;
use crate::core::{
    MatchRecognizeOutputSpec, MatchSummaryField, NormalizedPattern, Pattern,
    RepetitionQuantifier, RowsPerMatch, Symbol, SymbolEvalMode, SymbolId,
};
use crate::execution::matching::program::contracts::SymbolProgramTable;
use crate::execution::matching::{
    CollectionTestDriver, ExecutableDirectCountSummary, ExecutableOutputPlan,
    ResolvedAfterMatchSkip, RowOutputHarness, test_user_symbol_program,
};
use datafusion::arrow::array::{ArrayRef, BooleanArray, StringArray, UInt64Array};
use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

pub(in super::super) fn fixture(
    rows: usize,
    flush: usize,
) -> Result<CollectionTestDriver> {
    let batch = RecordBatch::try_from_iter([
        (
            "label",
            Arc::new(StringArray::from(vec!["label"; rows])) as ArrayRef,
        ),
        (
            "__mr_symbol_a",
            Arc::new(BooleanArray::from(vec![true; rows])) as ArrayRef,
        ),
        (
            "packed",
            Arc::new(UInt64Array::from(vec![2; rows])) as ArrayRef,
        ),
    ])?;
    let pattern = NormalizedPattern::Ast(Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::OneOrMore,
    ));
    let compiled = Arc::new(crate::nfa::CompiledAutomaton::compile(
        &pattern,
        &["A".into()],
    )?);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![]);
    let output = ExecutableOutputPlan::try_direct_counts(
        &batch.schema(),
        spec.clone(),
        Arc::from([]),
        vec![ExecutableDirectCountSummary::new_edge(
            MatchSummaryField::new(
                0,
                Arc::new(Field::new("first_label", DataType::Utf8, true)),
            ),
            Some(a),
            0,
            false,
        )],
        &compiled,
    )?;
    let programs = SymbolProgramTable::try_new(
        vec![test_user_symbol_program(
            a,
            SymbolEvalMode::Static,
            None,
            None,
            vec![],
            None,
        )],
        RegisterLayout::empty_compact(0),
    )?;
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    let matcher_output = Arc::clone(&output);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        pattern,
        Arc::clone(&compiled),
        &config,
        flush,
        RowOutputHarness::new(spec, Arc::from([]), RowsPerMatch::OneRow),
        move |input| {
            input.symbols.symbol_programs = programs;
            input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
            input.output = matcher_output;
        },
    )?;
    driver.accumulator = MatchAccumulator::try_new_unbounded(
        Arc::clone(driver.collection.schema()),
        compiled,
        flush,
        output,
    )?;
    let slots = driver.matcher.bound_input_slots();
    let memory = crate::execution::common::memory::new_unbounded_state_memory();
    while !driver
        .collection
        .bind_input_chunk(0, &slots, &memory, &mut |_| Ok(()))?
    {}
    Ok(driver)
}

pub(in super::super) fn candidates(
    driver: &mut CollectionTestDriver,
) -> MatchAwareCandidates<'_, '_> {
    let rows = driver.end_row;
    MatchAwareCandidates {
        matcher: &mut driver.matcher,
        setup: CollectionSetup {
            provider_origin: 0,
            absolute_read_end: rows,
            provider: MultiBatchBoolColumns::from_backing(Arc::clone(
                &driver.bool_columns,
            )),
            total_rows: rows + 1,
            variant: ActiveVariant::Base { min_match_rows: 1 },
            input_buffer: &driver.collection,
            final_flush: true,
            history_buffer: None,
        },
        anchor_head: None,
        lane: lane_scan::LaneCollection::new(),
        starts: Default::default(),
        end_row: rows,
        read_end_row: rows,
        out: &mut driver.accumulator,
        pending_output: &mut driver.pending_output,
        pending_output_at_start: 0,
        stop_on_output: false,
        metrics: &driver.metrics,
        yield_policy: YieldPolicy::Disabled,
        row_idx: 0,
        min_match_rows: 1,
        max_match_rows: None,
        anchored_at_end: false,
        candidate_cleanup_finalized: false,
        inline_only: true,
        skip_direct: SkipDirect::None,
        batched_base_routes: None,
        scan_ctx: driver.scratch.as_mut().unwrap(),
    }
}

#[test]
fn suffix_utf8_flush_obeys_yield_policy() -> Result<()> {
    for (parked, budgeted) in [(false, false), (true, false), (true, true)] {
        let mut driver = fixture(8200, 8193)?;
        let mut candidates = candidates(&mut driver);
        if parked {
            park_at_flush(&mut candidates)?;
        }
        if budgeted {
            // Exercise the parked-suffix entry path without mixing in scan yields.
            candidates.yield_policy = YieldPolicy::from_test_budget(1);
        }
        // A single Utf8 output batch is atomic, with one yield to deliver it.
        assert!(matches!(
            candidates.drive_direct_window()?,
            DirectStop::Yield
        ));
        assert_eq!(candidates.pending_output.len(), 1);
        assert!(candidates.scan_ctx.direct_suffix.is_some());
        assert!(
            candidates.out.is_empty(),
            "the batch is fully flushed before yielding"
        );
        assert_eq!(
            candidates.pending_output.iter().next().unwrap().num_rows(),
            8192
        );
        if !budgeted {
            assert!(candidates.flush_buffered_for_direct_suffix()?.is_none());
        }
    }
    Ok(())
}

// Return the uncharged tail to let cancellation tests target precisely the
// final owner charge after drive_span returns Flush, without a timing race.
fn park_at_flush(candidates: &mut MatchAwareCandidates<'_, '_>) -> Result<usize> {
    let mut driver = ClosedDirectDriver::try_new(
        candidates.matcher,
        candidates.setup.input_buffer,
        0,
        candidates.out,
        YieldPolicy::Disabled,
    )
    .expect("fixture supports direct suffix execution");
    let mut work = 0;
    let resources = candidates.scan_ctx.resources_mut();
    let mut match_number = 1;
    let outcome = driver.drive_span(
        DirectSpan {
            partition_start: 0,
            start_row: candidates.row_idx,
            end_row: candidates.end_row,
            read_end_row: candidates.read_end_row,
            final_flush: true,
            max_next_offset: 0,
            yield_mid_as_handoff: true,
        },
        &mut match_number,
        candidates.out,
        &mut resources.lane_scan,
        &resources.lane_state_memory,
        &mut resources.scan_state.governor,
        &mut work,
    )?;
    assert!(matches!(outcome, ClosedSegmentOutcome::Flush(_)));
    resources.direct_suffix = driver.into_suffix_cursor();
    assert!(resources.direct_suffix.is_some());
    Ok(work)
}

#[test]
fn suffix_final_charge_error_releases_captures_after_candidate_cleanup() -> Result<()> {
    // Probe the deterministic direct work boundary, keeping the uncharged tail
    // separate from work reported inside the closed driver.
    let mut reference = fixture(67, 8)?;
    let mut scan = candidates(&mut reference);
    scan.row_idx = 1;
    let tail = park_at_flush(&mut scan)?;
    assert!(tail > 0);
    let charge_boundary = scan
        .scan_ctx
        .scan_state
        .governor
        .progress_epoch_for_observation() as usize
        + tail;

    let mut driver = fixture(67, 8)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let mut scan = candidates(&mut driver);
    scan.scan_ctx.lane_state_memory =
        Arc::new(MemoryConsumer::new("suffix captures").register(&pool));
    scan.scan_ctx.scan_state.governor.bind_cancellation_policy(
        CancellationPolicy::try_from_configured(charge_boundary, 0)?,
    )?;
    scan.scan_ctx
        .scan_state
        .governor
        .set_execution_deadline_for_test(std::time::Instant::now());
    // Finalize ordinary cleanup before the next direct candidate's final charge.
    scan.finish_candidate_and_advance(1)?;
    let error = scan.run().unwrap_err();
    assert!(error.to_string().contains("deadline exceeded"), "{error}");
    assert_eq!(
        driver.accumulator.len(),
        7,
        "must reach Flush before cancellation"
    );
    assert_eq!(
        driver.scratch.as_ref().unwrap().candidate_discard_count,
        1,
        "ordinary cleanup must finalize before the direct failure"
    );
    assert!(driver.scratch.as_ref().unwrap().direct_suffix.is_none());
    assert_eq!(
        pool.reserved(),
        0,
        "captures must be freed before context drop"
    );
    Ok(())
}

#[test]
fn suffix_flush_errors_release_captures_before_context_drop() -> Result<()> {
    for reserve_failure in [false, true] {
        let mut driver = fixture(130, 100)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let mut scan = candidates(&mut driver);
        scan.scan_ctx.lane_state_memory =
            Arc::new(MemoryConsumer::new("suffix captures").register(&pool));
        scan.scan_ctx
            .scan_state
            .governor
            .bind_cancellation_policy(CancellationPolicy::try_from_configured(1, 0)?)?;
        park_at_flush(&mut scan)?;
        assert!(pool.reserved() > 0);
        if reserve_failure {
            let output_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
            *scan.pending_output =
                PendingOutput::new(MemoryConsumer::new("output").register(&output_pool));
        } else {
            scan.matcher.services.abort_signal =
                Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
        }
        assert!(scan.flush_buffered_for_direct_suffix().is_err());
        assert!(scan.scan_ctx.direct_suffix.is_none());
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn suffix_owner_failure_cleans_up_after_finalized_candidate() -> Result<()> {
    let mut driver = fixture(130, 100)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let mut scan = candidates(&mut driver);
    scan.scan_ctx.lane_state_memory =
        Arc::new(MemoryConsumer::new("suffix captures").register(&pool));
    park_at_flush(&mut scan)?;
    assert!(scan.flush_buffered_for_direct_suffix()?.is_some());
    assert!(scan.out.is_empty());
    assert!(pool.reserved() > 0);
    scan.candidate_cleanup_finalized = true;
    scan.matcher.services.abort_signal =
        Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
    assert!(scan.run().unwrap_err().to_string().contains("cancelled"));
    assert_eq!(driver.scratch.as_ref().unwrap().candidate_discard_count, 0);
    assert!(driver.scratch.as_ref().unwrap().direct_suffix.is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn packed_a_plus_completes_under_single_row_and_closed_partition_budgets() -> Result<()> {
    for (rows, budget) in [(1, 1), (256, 256)] {
        let mut driver = fixture(rows, 1024)?;
        driver.matcher.program.packed_lane_column = Some(2);
        let mut complete = false;
        for _ in 0..(rows + 1) * 32 {
            if driver.step(YieldPolicy::from_test_budget(budget), None)?
                == ComputeStep::Complete
            {
                complete = true;
                break;
            }
        }
        assert!(complete, "A+ livelock: rows={rows}, budget={budget}");
        assert_eq!(driver.accumulator.len(), rows);
        assert_eq!(
            driver.scratch.as_ref().unwrap().partition.next_match_number,
            rows as u64 + 1
        );
    }
    Ok(())
}
