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

//! Continuous candidate suspension and compact summary publication.

use super::*;
use crate::config::YieldPolicy;
use crate::core::MatchSummaryField;
use crate::execution::matching::{
    ExecutableDirectCountSummary, ExecutableOutputPlan, ExecutableReduction,
    SelectedReductionOp,
};
use crate::execution::storage::accumulator::MatchAccumulator;
use datafusion::common::Result;

#[derive(Clone, Copy)]
enum GroupMeasure {
    AllRows,
    SymbolRows,
    SymbolSlice,
    Register,
}

fn counted_groups() -> Result<CollectionTestDriver> {
    group_driver(
        GroupMeasure::Register,
        ResolvedAfterMatchSkip::PastLastRow,
        false,
    )
}

fn group_driver(
    measure: GroupMeasure,
    skip: ResolvedAfterMatchSkip,
    passthrough: bool,
) -> Result<CollectionTestDriver> {
    let a = [
        true, true, true, false, true, true, false, true, true, true, true, false,
    ];
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(1..=a.len() as i64)) as ArrayRef,
        ),
        ("__mr_symbol_a", Arc::new(BooleanArray::from(a.to_vec()))),
        (
            "__mr_symbol_b",
            Arc::new(BooleanArray::from_iter(a.map(|v| Some(!v)))),
        ),
    ])?;
    let pattern = concat(vec![
        rep(sym("A"), RepetitionQuantifier::OneOrMore),
        sym("B"),
    ]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
    let symbol = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let (batch, count, _) = add_count_register(batch, symbol);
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
    let programs = test_symbol_programs_with_vm_for_automaton(
        &compiled,
        &[],
        &[],
        vec![
            vec![RegisterWriter::Count {
                aggregate: 0,
                input: None,
            }],
            vec![],
        ],
        layout,
    );
    let inputs = if passthrough { vec![0] } else { vec![] };
    let spec = MatchRecognizeOutputSpec::new(inputs, vec![], vec![]);
    let schema = batch.schema();
    let field = MatchSummaryField::new(
        0,
        Arc::new(Field::new("a_count", DataType::Int64, false)),
    );
    let summary = match measure {
        GroupMeasure::AllRows => ExecutableDirectCountSummary::new(field, None),
        GroupMeasure::SymbolRows => {
            ExecutableDirectCountSummary::new(field, Some(symbol))
        }
        GroupMeasure::Register | GroupMeasure::SymbolSlice => {
            ExecutableDirectCountSummary::new_reduction(
                field,
                Some(symbol),
                ExecutableReduction {
                    op: SelectedReductionOp::Count,
                    input_column: 0,
                    input_type: DataType::Int64,
                    output_type: DataType::Int64,
                    managed_aggregate: matches!(measure, GroupMeasure::Register)
                        .then_some(0),
                },
            )
        }
    };
    let output = ExecutableOutputPlan::try_direct_counts(
        &schema,
        spec.clone(),
        Arc::from([]),
        vec![summary],
        &compiled,
    )?;
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    config.limits.cancellation_poll_interval = 1;
    let matcher_output = output.clone();
    let mut driver = CollectionTestDriver::try_new(
        batch,
        NormalizedPattern::Ast(pattern),
        Arc::clone(&compiled),
        &config,
        8,
        RowOutputHarness::new(spec, Arc::from([]), RowsPerMatch::OneRow),
        move |input| {
            input.symbols.symbol_programs = programs;
            input.aggregate_programs = vec![count];
            input.after_match_skip = skip;
            input.output = matcher_output;
        },
    )?;
    driver.accumulator =
        MatchAccumulator::try_new_unbounded(schema, compiled, 8, output)?;
    assert!(driver.accumulator.can_append_direct_winner());
    let variant = driver.matcher.program.base_variant();
    assert!(
        variant
            .lane_scan_program()
            .is_some_and(|lane| lane.supports_direct_loop()),
        "counted register groups must admit the continuous scan: {:?}",
        variant.lane_outcome().rejection(),
    );
    driver.enable_matcher_metrics();
    Ok(driver)
}

#[test]
fn lane_direct_cursor_resumes_with_registers_and_match_numbers_across_budgets()
-> Result<()> {
    let mut generic = counted_groups()?;
    generic.matcher.force_generic_scan_for_test(true);
    assert_eq!(
        generic.step(YieldPolicy::Disabled, None)?,
        MrComputeStep::Complete
    );
    generic.flush_output(generic.end_row, true, None)?;
    let expected = generic.concat_output();
    assert_eq!(i64_values(&expected, "__mr_count_summary_0"), [3, 2, 4]);
    assert_eq!(
        generic
            .scratch
            .as_ref()
            .unwrap()
            .partition
            .next_match_number,
        4
    );
    assert_eq!(generic.metrics.route_scan_continuous.value(), 0);
    for budget in [None, Some(1), Some(2), Some(3), Some(7)] {
        let mut driver = counted_groups()?;
        let policy = budget.map_or(YieldPolicy::Disabled, YieldPolicy::from_test_budget);
        let mut parked = 0;
        let mut completed = false;
        for _ in 0..1000 {
            if driver.step(policy, None)? == MrComputeStep::Complete {
                completed = true;
                break;
            }
            parked +=
                usize::from(driver.scratch.as_ref().unwrap().lane_candidate_is_live());
        }
        assert!(
            completed,
            "continuous cursor did not finish under budget {budget:?}"
        );
        assert_eq!(parked > 0, budget.is_some(), "budget {budget:?}");
        assert_eq!(
            driver.scratch.as_ref().unwrap().partition.next_match_number,
            4
        );
        assert_eq!(
            driver.metrics.route_scan_direct_linear.value(),
            3,
            "budget {budget:?}"
        );
        driver.flush_output(driver.end_row, true, None)?;
        assert_eq!(driver.metrics.output_compact_matches.value(), 3);
        assert_eq!(driver.concat_output(), expected, "budget {budget:?}");
    }
    Ok(())
}

#[test]
fn lane_direct_extent_and_classifier_winners_match_general_under_both_skips() -> Result<()>
{
    for (skip, matches) in [
        (ResolvedAfterMatchSkip::PastLastRow, 3),
        (ResolvedAfterMatchSkip::ToNextRow, 9),
    ] {
        for (measure, passthrough) in [
            (GroupMeasure::AllRows, false),
            (GroupMeasure::AllRows, true),
            (GroupMeasure::SymbolRows, false),
            (GroupMeasure::SymbolRows, true),
            (GroupMeasure::SymbolSlice, false),
            (GroupMeasure::Register, false),
        ] {
            let mut reference = group_driver(measure, skip.clone(), passthrough)?;
            reference.matcher.force_generic_scan_for_test(true);
            assert_eq!(
                reference.step(YieldPolicy::Disabled, None)?,
                MrComputeStep::Complete
            );
            reference.flush_output(reference.end_row, true, None)?;
            let expected = reference.concat_output();
            assert_eq!(expected.num_rows(), matches);
            for budget in [1, 2, 3, 7] {
                let mut direct = group_driver(measure, skip.clone(), passthrough)?;
                let mut steps = 0;
                while direct.step(YieldPolicy::from_test_budget(budget), None)?
                    != MrComputeStep::Complete
                {
                    steps += 1;
                    assert!(steps < 1000);
                }
                assert!(steps > 0);
                assert!(direct.metrics.route_scan_direct_linear.value() > 0);
                direct.flush_output(direct.end_row, true, None)?;
                assert_eq!(direct.metrics.output_compact_matches.value(), matches);
                assert_eq!(direct.concat_output(), expected);
            }
        }
    }
    Ok(())
}

fn counted_groups_with_pool(
    capacity: usize,
) -> Result<(CollectionTestDriver, Arc<dyn MemoryPool>)> {
    let mut driver = counted_groups()?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(capacity));
    let memory = Arc::new(MemoryConsumer::new("continuous cursor").register(&pool));
    let scan = driver.scratch.as_mut().unwrap();
    let logical = scan.partition.logical.clone();
    *scan = ScanContext::try_new_with_state_memory(
        driver.matcher.automaton().nfa().state_count(),
        driver.matcher.automaton().num_symbols(),
        1,
        memory,
    )?;
    scan.partition.logical = logical;
    scan.partition.execution = Some(driver.matcher.execution_binding());
    Ok((driver, pool))
}

fn park_first_cursor(driver: &mut CollectionTestDriver) -> Result<()> {
    for _ in 0..100 {
        assert_eq!(
            driver.step(YieldPolicy::from_test_budget(1), None)?,
            MrComputeStep::Yield
        );
        if driver.scratch.as_ref().unwrap().lane_candidate_is_live() {
            return Ok(());
        }
    }
    panic!("the first continuous candidate never suspended");
}

#[test]
fn dropping_or_cancelling_a_parked_continuous_cursor_releases_its_reservation()
-> Result<()> {
    for cancel in [false, true] {
        let (mut driver, pool) = counted_groups_with_pool(1024 * 1024)?;
        let initial_bytes = pool.reserved();
        let aborted = Arc::new(AtomicBool::new(false));
        driver.matcher.services.abort_signal = Some(Arc::clone(&aborted));
        park_first_cursor(&mut driver)?;
        assert!(pool.reserved() > initial_bytes);
        assert!(driver.accumulator.is_empty());
        if cancel {
            aborted.store(true, Ordering::SeqCst);
            let err = driver.step(YieldPolicy::Disabled, None).unwrap_err();
            assert!(err.to_string().contains("cancelled"), "{err}");
            assert!(!driver.scratch.as_ref().unwrap().lane_candidate_is_live());
            assert_eq!(
                driver.scratch.as_ref().unwrap().partition.next_match_number,
                1
            );
            assert!(driver.accumulator.is_empty());
        }
        drop(driver);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn denied_cursor_reservation_leaves_the_candidate_unpublished() -> Result<()> {
    let (mut control, pool) = counted_groups_with_pool(1024 * 1024)?;
    park_first_cursor(&mut control)?;
    let one_byte_short = pool.reserved() - 1;
    drop(control);
    assert_eq!(pool.reserved(), 0);

    let (mut driver, pool) = counted_groups_with_pool(one_byte_short)?;
    let error = park_first_cursor(&mut driver).unwrap_err();
    assert!(
        matches!(
            error,
            datafusion::common::DataFusionError::ResourcesExhausted(_)
        ),
        "{error}"
    );
    let scan = driver.scratch.as_ref().unwrap();
    assert!(!scan.lane_candidate_is_live());
    assert_eq!(scan.partition.next_match_number, 1);
    assert!(driver.accumulator.is_empty());
    assert!(driver.pending_output.is_empty());
    drop(driver);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn closed_continuous_summaries_keep_direct_admission_and_match_general() -> Result<()> {
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::collection::{
        ClosedDirectDriver, ClosedSegmentOutcome,
    };
    use crate::execution::matching::row_loop::lane_scan::direct_payload::DirectRouteCounters;
    use crate::execution::matching::row_loop::state::WorkGovernor;

    for measure in [
        GroupMeasure::AllRows,
        GroupMeasure::SymbolRows,
        GroupMeasure::SymbolSlice,
        GroupMeasure::Register,
    ] {
        let mut reference =
            group_driver(measure, ResolvedAfterMatchSkip::PastLastRow, false)?;
        reference.matcher.force_generic_scan_for_test(true);
        assert_eq!(
            reference.step(YieldPolicy::Disabled, None)?,
            MrComputeStep::Complete
        );
        reference.flush_output(reference.end_row, true, None)?;
        let expected = reference.concat_output();

        for budget in [None, Some(256)] {
            let mut fixture =
                group_driver(measure, ResolvedAfterMatchSkip::PastLastRow, false)?;
            let memory = new_unbounded_state_memory();
            let columns = fixture.matcher.bound_input_slots();
            while !fixture.collection.bind_input_chunk(
                0,
                &columns,
                &memory,
                &mut |_| Ok(()),
            )? {}
            let policy =
                budget.map_or(YieldPolicy::Disabled, YieldPolicy::from_test_budget);
            let mut driver = ClosedDirectDriver::try_new(
                &fixture.matcher,
                &fixture.collection,
                0,
                &fixture.accumulator,
                policy,
            )
            .expect(
                "closed register and reduction summaries must retain direct admission",
            );
            let mut match_number = 1;
            let mut work = 0;
            let mut lane_scan = None;
            let mut governor = WorkGovernor::default();
            assert!(matches!(
                driver.drive_segment(
                    &(0..fixture.end_row),
                    &mut match_number,
                    &mut fixture.accumulator,
                    &mut lane_scan,
                    &memory,
                    &mut governor,
                    &mut work
                )?,
                ClosedSegmentOutcome::Complete(_)
            ));
            assert_eq!(match_number, 4);
            let mut routes = DirectRouteCounters::default();
            driver.merge_routes_into(&mut routes);
            routes
                .record_routes(&fixture.matcher, fixture.matcher.program.base_variant());
            assert_eq!(fixture.metrics.route_scan_continuous.value(), 3);
            assert_eq!(fixture.metrics.route_scan_direct_linear.value(), 3);
            assert_eq!(fixture.metrics.output_compact_matches.value(), 3);
            drop(driver);
            fixture.flush_output(fixture.end_row, true, None)?;
            assert_eq!(fixture.concat_output(), expected);
        }
    }
    Ok(())
}

fn suffix_driver(
    rows: usize,
    overlap: bool,
    flush: usize,
) -> Result<CollectionTestDriver> {
    suffix_driver_with_skip(rows, overlap, flush, ResolvedAfterMatchSkip::ToNextRow)
}

fn suffix_driver_with_skip(
    rows: usize,
    overlap: bool,
    flush: usize,
    skip: ResolvedAfterMatchSkip,
) -> Result<CollectionTestDriver> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    config.limits.cancellation_poll_interval = 1;
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef,
        ),
        (
            "__mr_symbol_a",
            Arc::new(BooleanArray::from(
                (0..rows)
                    .map(|r| r < 3 || r + 2 == rows)
                    .collect::<Vec<_>>(),
            )),
        ),
        (
            "__mr_symbol_b",
            Arc::new(BooleanArray::from(
                (0..rows)
                    .map(|r| r + 1 < rows && (overlap || r >= 3 && r + 2 != rows))
                    .collect::<Vec<_>>(),
            )),
        ),
    ])?;
    let pattern = rep(
        alt(vec![sym("A"), sym("B")]),
        RepetitionQuantifier::OneOrMore,
    );
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B"]);
    let programs = compact_symbol_programs(&compiled);
    let schema = batch.schema();
    let spec = MatchRecognizeOutputSpec::new(vec![], vec![], vec![]);
    let summaries = [None, Some(1), Some(2)]
        .into_iter()
        .enumerate()
        .map(|(i, sym)| {
            ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    i,
                    Arc::new(Field::new(format!("n{i}"), DataType::Int64, false)),
                ),
                sym.map(|s| SymbolId::try_new(s, compiled.num_symbols()).unwrap()),
            )
        })
        .collect();
    let output = ExecutableOutputPlan::try_direct_counts(
        &schema,
        spec.clone(),
        Arc::from([]),
        summaries,
        &compiled,
    )?;
    let matcher_output = Arc::clone(&output);
    let mut driver = CollectionTestDriver::try_new(
        batch,
        NormalizedPattern::Ast(pattern),
        Arc::clone(&compiled),
        &config,
        flush,
        RowOutputHarness::new(spec, Arc::from([]), RowsPerMatch::OneRow),
        move |input| {
            input.symbols.symbol_programs = programs;
            input.after_match_skip = skip;
            input.output = matcher_output;
        },
    )?;
    driver.accumulator =
        MatchAccumulator::try_new_unbounded(schema, compiled, flush, output)?;
    assert!(
        driver
            .matcher
            .program
            .base_variant()
            .lane_scan_program()
            .unwrap()
            .suffix_reuse
            .is_some()
    );
    driver.enable_matcher_metrics();
    Ok(driver)
}

#[test]
fn suffix_reuse_matches_general_across_yields_flushes_and_open_batches() -> Result<()> {
    use crate::execution::identity::CollectionHeadGeneration;
    use crate::execution::storage::collection::BatchCollection;
    for overlap in [false, true] {
        let rows = 67;
        let mut reference = suffix_driver(rows, overlap, 1024)?;
        reference.matcher.force_generic_scan_for_test(true);
        finish_local_collection(&mut reference, 0, 10000);
        reference.flush_output(rows, true, None)?;
        let expected = reference.concat_output();
        for (budget, flush, chunked) in [
            (0, 1024, false),
            (1, 1024, false),
            (256, 1024, false),
            (256, 7, false),
            (1, 7, true),
            (0, 7, true),
        ] {
            let mut driver = suffix_driver(rows, overlap, flush)?;
            let full = driver.collection.batch(0).clone();
            let ends = if chunked {
                vec![7, rows - 1, rows]
            } else {
                vec![rows]
            };
            let mut batches = Vec::new();
            let mut previous = 0;
            let mut retained = false;
            for end in ends {
                batches.push(full.slice(previous, end - previous));
                previous = end;
                driver.replace_collection(BatchCollection::try_new(
                    batches.clone(),
                    full.schema(),
                )?)?;
                driver.end_row = end;
                driver.final_flush = end == rows;
                for steps in 0..10000 {
                    let step =
                        driver.step(YieldPolicy::from_test_budget(budget), None)?;
                    retained |= driver.scratch.as_ref().unwrap().direct_suffix.is_some();
                    if step == MrComputeStep::Complete {
                        break;
                    }
                    assert!(steps < 9999, "suffix execution must make progress");
                }
                if end != rows {
                    assert_eq!(driver.accumulator.len(), 0, "open run cannot publish");
                    driver.head_generation =
                        CollectionHeadGeneration::new(driver.head_generation.get() + 1);
                }
            }
            driver.flush_output(rows, true, None)?;
            assert_eq!(
                driver.concat_output(),
                expected,
                "overlap={overlap}, budget={budget}, flush={flush}, chunked={chunked}"
            );
            if budget == 256 && !chunked {
                assert!(retained, "must suspend Phase 2");
            }
        }
    }
    Ok(())
}

#[test]
fn suffix_reuse_named_skips_commit_only_before_the_skip_error() -> Result<()> {
    for last in [false, true] {
        for budget in [0, 1, 256] {
            let b = SymbolId::try_new(2, 3).unwrap();
            let skip = if last {
                ResolvedAfterMatchSkip::ToLast {
                    symbol_id: b,
                    name: "B".into(),
                }
            } else {
                ResolvedAfterMatchSkip::ToFirst {
                    symbol_id: b,
                    name: "B".into(),
                }
            };
            let mut driver = suffix_driver_with_skip(67, true, 1024, skip)?;
            let mut error = None;
            for _ in 0..10000 {
                match driver.step(YieldPolicy::from_test_budget(budget), None) {
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                    Ok(MrComputeStep::Yield) => {}
                    Ok(MrComputeStep::Complete) => {
                        panic!("named skip must reject its non-advancing suffix")
                    }
                }
            }
            assert!(error.unwrap().to_string().contains("does not advance"));
            assert_eq!(
                driver.scratch.as_ref().unwrap().partition.next_match_number,
                2
            );
            assert_eq!(driver.accumulator.len(), 1);
            assert!(driver.scratch.as_ref().unwrap().direct_suffix.is_none());
        }
    }
    Ok(())
}

#[test]
fn suffix_reuse_cancellation_releases_parked_captures() -> Result<()> {
    for cancel in [false, true] {
        let mut driver = suffix_driver(67, true, 1024)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = Arc::new(MemoryConsumer::new("suffix retention").register(&pool));
        let scan = driver.scratch.as_mut().unwrap();
        let logical = scan.partition.logical.clone();
        *scan = ScanContext::try_new_with_state_memory(
            driver.matcher.automaton().nfa().state_count(),
            3,
            1,
            memory,
        )?;
        scan.partition.logical = logical;
        scan.partition.execution = Some(driver.matcher.execution_binding());
        let aborted = Arc::new(AtomicBool::new(false));
        driver.matcher.services.abort_signal = Some(Arc::clone(&aborted));
        let mut parked = false;
        for _ in 0..1000 {
            assert_eq!(
                driver.step(YieldPolicy::from_test_budget(256), None)?,
                MrComputeStep::Yield
            );
            if driver.scratch.as_ref().unwrap().direct_suffix.is_some() {
                parked = true;
                break;
            }
        }
        assert!(parked);
        if cancel {
            aborted.store(true, Ordering::SeqCst);
            assert!(
                driver
                    .step(YieldPolicy::Disabled, None)
                    .unwrap_err()
                    .to_string()
                    .contains("cancelled")
            );
            assert!(driver.scratch.as_ref().unwrap().direct_suffix.is_none());
        }
        drop(driver);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}
