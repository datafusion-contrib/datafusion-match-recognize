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

#[test]
fn direct_winners_share_a_batch_with_a_resumable_boundary_winner() -> Result<()> {
    check_direct_winners_across_flush(false)?;
    check_direct_winners_across_flush(true)
}

fn check_direct_winners_across_flush(passthrough: bool) -> Result<()> {
    use crate::config::YieldPolicy;
    use crate::execution::common::work::WorkGovernor;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };

    let (mut test_case, first) = compact_cycle_harness(4, 0);
    let (_, second) = compact_cycle_harness(4, 2);
    (test_case.schema, test_case.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(vec![
            None,
            None,
            Some(10),
            Some(20),
            None,
            Some(30),
        ])),
    );
    let b = SymbolId::try_new(2, 3).unwrap();
    let field = |id, name, nullable| {
        MatchSummaryField::new(id, Arc::new(Field::new(name, DataType::Int64, nullable)))
    };
    let inputs = if passthrough { vec![0] } else { vec![] };
    let plan = ExecutableOutputPlan::try_direct_counts(
        &test_case.schema,
        MatchRecognizeOutputSpec::new(inputs, vec![], vec![]),
        Arc::from([]),
        vec![
            ExecutableDirectCountSummary::new(field(0, "n", false), Some(b)),
            ExecutableDirectCountSummary::new_edge(
                field(1, "first", true),
                Some(b),
                0,
                false,
            ),
            ExecutableDirectCountSummary::new_edge(
                field(2, "last", true),
                Some(b),
                0,
                true,
            ),
        ],
        &test_case.compiled,
    )?;
    const LIMIT: usize = 65536;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
    let memory = MemoryConsumer::new("direct-winner").register(&pool);
    let mut acc = MatchAccumulator::try_new(
        Arc::clone(&test_case.compiled),
        2,
        plan,
        memory.new_empty(),
        memory.new_empty(),
    )?;
    let mut governor = WorkGovernor::default();
    let mut capture_memory =
        crate::execution::common::memory::new_unbounded_state_memory().new_empty();
    let mut captures =
        crate::execution::matching::row_loop::lane_scan::SymbolCaptures::try_new(
            b.packed_membership_bit().unwrap(),
            &mut capture_memory,
        )?;
    for row in [1, 3] {
        captures.observe(
            b.packed_membership_bit().unwrap(),
            AbsoluteRow::new(row),
            AbsoluteRow::new(row),
            1,
            false,
            true,
        );
    }
    let selected = first.selected_runs()?.unwrap().with_captures(&captures);
    let append = |acc: &mut MatchAccumulator, governor: &mut WorkGovernor| {
        acc.try_publish_direct_winner(
            1,
            &selected,
            0..6,
            0,
            &test_case.batches,
            governor,
            || false,
            |_, _| None,
        )
    };
    // Deny the second column. The first column can grow but receives no row.
    memory.try_grow(LIMIT - pool.reserved() - size_of::<u64>())?;
    assert!(matches!(
        append(&mut acc, &mut governor),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    memory.free();
    acc.cancel_next_match_publication();
    assert!(
        append(&mut acc, &mut governor)
            .unwrap_err()
            .to_string()
            .contains("cancelled")
    );
    assert_eq!((acc.matches_emitted, acc.output.len()), (0, 0));
    assert_eq!(governor.progress_epoch_for_observation(), 0);
    assert!(append(&mut acc, &mut governor)?);
    let selected = second.selected_runs()?.unwrap();
    assert!(!acc.try_publish_direct_winner(
        2,
        &selected,
        0..6,
        0,
        &test_case.batches,
        &mut governor,
        || false,
        |_, _| None,
    )?);

    let mut staged = PendingOutput::default();
    let mut pending = PendingOutput::default();
    let mut progress = acc.begin_compact_match(
        2,
        &selected,
        &test_case.emission_context(0..6, 0, &mut staged),
        &mut |_| Ok(()),
    )?;
    loop {
        let prepared = progress.advance(
            &mut acc,
            &selected,
            test_case.emission_context(0..6, 0, &mut staged),
            &mut governor,
            YieldPolicy::from_test_budget(1),
            || false,
        )?;
        assert_eq!(acc.matches_emitted, 1);
        assert!(pending.is_empty());
        if let Some(prepared) = prepared {
            acc.prepare_match_publication(&staged, &mut pending)?;
            acc.publish_prepared_match(prepared, &mut staged, &mut pending);
            break;
        }
    }
    assert_eq!(acc.matches_emitted, 2);
    assert_eq!(pending.len(), 1);
    let batch = pending.pop_front().unwrap();
    if passthrough {
        assert_eq!(
            batch.column(0).as_ref(),
            &Int64Array::from(vec![None, Some(10)])
        );
    }
    for (col, expected) in [[Some(2), Some(2)], [None, Some(20)], [Some(20), Some(30)]]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            batch.column(col + usize::from(passthrough)).as_ref(),
            &Int64Array::from(expected.to_vec())
        );
    }
    drop(acc);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn classified_rows_preserve_metadata_across_flush_thresholds() {
    use datafusion::arrow::array::StringArray;

    let (mut test_case, first) = compact_cycle_harness(4, 0);
    let (_, second) = compact_cycle_harness(4, 2);
    (test_case.schema, test_case.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(vec![
            Some(10),
            Some(20),
            Some(30),
            Some(40),
            Some(50),
            Some(60),
        ])),
    );
    let sym_b = SymbolId::try_new(2, test_case.compiled.num_symbols()).unwrap();
    let plan = ExecutableOutputPlan::try_rows(
        &test_case.schema,
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![
                MatchMetadataColumn::Classifier,
                MatchMetadataColumn::MatchNumber,
                MatchMetadataColumn::MatchSequenceNumber,
            ],
            vec!["B".into()],
        ),
        Arc::from([sym_b]),
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        &test_case.compiled,
    )
    .unwrap();

    // Exercise no flush, a boundary inside the second match, and repeated flushes.
    let mut collected = Vec::new();
    for threshold in [9usize, 7usize, 2usize] {
        let mut acc = MatchAccumulator::try_new_unbounded(
            Arc::clone(&test_case.compiled),
            threshold,
            Arc::clone(&plan),
        )
        .unwrap();
        let mut staged = PendingOutput::default();
        let mut pending = PendingOutput::default();
        for (i, scan) in [&first, &second].into_iter().enumerate() {
            let id = i as u64 + 1;
            let selected = scan.selected_runs().unwrap().unwrap();
            let prepared = prepare_compact_test(
                &mut acc,
                id,
                &selected,
                test_case.emission_context(0..6, 0, &mut staged),
                &mut |_, _| None,
            )
            .unwrap();
            acc.prepare_match_publication(&staged, &mut pending)
                .unwrap();
            acc.publish_prepared_match(prepared, &mut staged, &mut pending);
        }
        if let Some(batch) = acc
            .flush_collection(&test_case.batches, 0, None, false)
            .unwrap()
        {
            pending.push_back(batch).unwrap();
        }
        let mut rows = Vec::new();
        while let Some(batch) = pending.pop_front() {
            let vals = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let cls = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let mnum = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let seq = batch
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let b_bit = batch
                .column(4)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap();
            for r in 0..batch.num_rows() {
                rows.push((
                    vals.value(r),
                    cls.value(r).to_owned(),
                    mnum.value(r),
                    seq.value(r),
                    b_bit.value(r),
                ));
            }
        }
        collected.push(rows);
    }
    assert_eq!(collected[0], collected[1]);
    assert_eq!(collected[0], collected[2]);
    assert_eq!(
        collected[0],
        vec![
            (10, "A".into(), 1, 1, false),
            (20, "B".into(), 1, 2, true),
            (30, "A".into(), 1, 3, false),
            (40, "B".into(), 1, 4, true),
            (30, "A".into(), 2, 1, false),
            (40, "B".into(), 2, 2, true),
            (50, "A".into(), 2, 3, false),
            (60, "B".into(), 2, 4, true),
        ]
    );
}

#[test]
fn wide_classified_rows_account_for_columns_and_poll_cancellation() -> Result<()> {
    use crate::config::{CancellationPolicy, YieldPolicy};
    use crate::execution::common::work::WorkGovernor;
    use crate::execution::matching::{
        ResolvedAfterMatchSkip, ResolvedBoolColumn, SymbolColumn, scan_test_lane,
        static_test_program,
    };
    use std::cell::Cell;

    const WIDTH: usize = 32;
    const POPULATED_COLUMNS: usize = 1 + 4 + WIDTH;
    for rows in [4usize, 64] {
        let mut test_case = NamedAccumulatorHarness::new(
            "v",
            Arc::new(Int64Array::from_iter_values(0..rows as i64)),
            BooleanArray::from(vec![true; rows]),
            EmptyMatchesMode::Omit,
        );
        let names = std::iter::once("A".to_owned())
            .chain((1..WIDTH).map(|i| format!("S{i}")))
            .collect::<Vec<_>>();
        let pattern = NormalizedPattern::Ast(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            RepetitionQuantifier::OneOrMore,
        ));
        test_case.compiled = Arc::new(CompiledAutomaton::compile(&pattern, &names)?);
        let ids = (1..=WIDTH)
            .map(|i| SymbolId::try_new(i, test_case.compiled.num_symbols()).unwrap())
            .collect::<Vec<_>>();
        let plan = ExecutableOutputPlan::try_rows(
            &test_case.schema,
            MatchRecognizeOutputSpec::new(
                vec![0],
                vec![
                    MatchMetadataColumn::Classifier,
                    MatchMetadataColumn::MatchNumber,
                    MatchMetadataColumn::MatchSequenceNumber,
                    MatchMetadataColumn::Excluded,
                ],
                names,
            ),
            Arc::from(ids.clone()),
            RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            &test_case.compiled,
        )?;
        let program = static_test_program(
            Arc::clone(&test_case.schema),
            pattern,
            Arc::clone(&test_case.compiled),
            ids.into_iter()
                .map(|id| SymbolColumn {
                    id,
                    column: ResolvedBoolColumn::new_validated(1),
                })
                .collect(),
            ResolvedAfterMatchSkip::PastLastRow,
            Arc::clone(&plan),
            crate::planning::SymbolRelationships::default(),
        )?;
        let scan = scan_test_lane(&program, &test_case.batches, 0);
        let selected = scan.selected_runs()?.unwrap();
        let history = selected.history()?;
        // `A+` encodes its entry edge separately from its period-1 self-loop.
        assert_eq!(history.runs.len(), 2);
        assert_eq!(history.edge_and_period(0, 0)?.1, 1);
        assert_eq!(history.edge_and_period(1, 0)?.1, 1);
        let make_acc = || {
            MatchAccumulator::try_new_unbounded(
                Arc::clone(&test_case.compiled),
                rows + 1,
                Arc::clone(&plan),
            )
        };
        let expected_direct_work = rows * POPULATED_COLUMNS + 1;
        let expected_resumable_work = rows * POPULATED_COLUMNS + history.runs.len();
        let mut results = Vec::new();
        for try_direct in [true, false] {
            let mut acc = make_acc()?;
            let mut governor = WorkGovernor::default();
            let direct = try_direct
                && acc.try_publish_direct_winner(
                    1,
                    &selected,
                    0..rows,
                    0,
                    &test_case.batches,
                    &mut governor,
                    || false,
                    |_, _| None,
                )?;
            assert_eq!(direct, try_direct && rows == 4);
            if !direct {
                assert_eq!(governor.progress_epoch_for_observation(), 0);
                let mut staged = PendingOutput::default();
                let mut progress = acc.begin_compact_match(
                    1,
                    &selected,
                    &test_case.emission_context(0..rows, 0, &mut staged),
                    &mut |units| governor.record_completed(units, || false),
                )?;
                let done = progress
                    .advance(
                        &mut acc,
                        &selected,
                        test_case.emission_context(0..rows, 0, &mut staged),
                        &mut governor,
                        YieldPolicy::Disabled,
                        || false,
                    )?
                    .expect("two runs fit without flushing");
                acc.commit_prepared_match(done);
                assert!(staged.is_empty());
            }
            assert_eq!(
                governor.progress_epoch_for_observation(),
                if direct {
                    expected_direct_work
                } else {
                    expected_resumable_work
                } as u64
            );
            results.push(
                acc.flush_collection(&test_case.batches, 0, None, false)?
                    .unwrap(),
            );
        }
        assert_eq!(results[0], results[1]);

        let mut acc = make_acc()?;
        let mut governor = WorkGovernor::default();
        governor
            .bind_cancellation_policy(CancellationPolicy::try_from_configured(256, 0)?)?;
        if rows == 4 {
            // Make the exact direct charge reach the poll at its pre-mutation gate.
            governor.record_completed(256 - expected_direct_work, || false)?;
        }
        let aborted = Cell::new(false);
        let is_aborted = || {
            aborted.set(true);
            true
        };
        let result = acc.try_publish_direct_winner(
            1,
            &selected,
            0..rows,
            0,
            &test_case.batches,
            &mut governor,
            is_aborted,
            |_, _| None,
        );
        let error = if rows == 4 {
            assert_eq!(acc.output.len(), 0);
            result.unwrap_err()
        } else {
            assert!(!result?);
            assert!(!aborted.get());
            let mut staged = PendingOutput::default();
            let mut progress = acc.begin_compact_match(
                1,
                &selected,
                &test_case.emission_context(0..rows, 0, &mut staged),
                &mut |units| governor.record_completed(units, is_aborted),
            )?;
            let error = progress
                .advance(
                    &mut acc,
                    &selected,
                    test_case.emission_context(0..rows, 0, &mut staged),
                    &mut governor,
                    YieldPolicy::Disabled,
                    is_aborted,
                )
                .err()
                .expect("wide output must poll cancellation");
            assert!(staged.is_empty());
            error
        };
        assert!(aborted.get());
        assert!(error.to_string().contains("cancelled"));
        assert_eq!(acc.matches_emitted, 0);
    }
    Ok(())
}

#[test]
fn non_classifier_compact_rows_poll_cancellation_before_mutation() -> Result<()> {
    use crate::config::{CancellationPolicy, YieldPolicy};
    use crate::execution::matching::row_loop::state::WorkGovernor;
    use crate::execution::matching::{
        ResolvedAfterMatchSkip, ResolvedBoolColumn, SymbolColumn, scan_test_lane,
        static_test_program,
    };

    const POPULATED_COLUMNS: usize = 2; // input gather + match number
    let rows = 4usize;
    let mut test_case = NamedAccumulatorHarness::new(
        "v",
        Arc::new(Int64Array::from_iter_values(0..rows as i64)),
        BooleanArray::from(vec![true; rows]),
        EmptyMatchesMode::Omit,
    );
    let names = vec!["A".to_owned()];
    let pattern = NormalizedPattern::Ast(Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::OneOrMore,
    ));
    test_case.compiled = Arc::new(CompiledAutomaton::compile(&pattern, &names)?);
    let ids = vec![SymbolId::try_new(1, test_case.compiled.num_symbols()).unwrap()];
    let plan = ExecutableOutputPlan::try_rows(
        &test_case.schema,
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from(Vec::new()),
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        &test_case.compiled,
    )?;
    let program = static_test_program(
        Arc::clone(&test_case.schema),
        pattern,
        Arc::clone(&test_case.compiled),
        ids.into_iter()
            .map(|id| SymbolColumn {
                id,
                column: ResolvedBoolColumn::new_validated(1),
            })
            .collect(),
        ResolvedAfterMatchSkip::PastLastRow,
        Arc::clone(&plan),
        crate::planning::SymbolRelationships::default(),
    )?;
    let scan = scan_test_lane(&program, &test_case.batches, 0);
    let selected = scan.selected_runs()?.unwrap();

    // Direct fast path: pre-mutation cancellation leaves output empty and floor unset.
    let mut acc = MatchAccumulator::try_new_unbounded(
        Arc::clone(&test_case.compiled),
        rows + 1,
        Arc::clone(&plan),
    )?;
    assert!(!acc.output.needs_compact_classifier());
    let mut governor = WorkGovernor::default();
    governor
        .bind_cancellation_policy(CancellationPolicy::try_from_configured(256, 0)?)?;
    let expected_work = rows * POPULATED_COLUMNS + 1;
    governor.record_completed(256 - expected_work, || false)?;
    let error = acc
        .try_publish_direct_winner(
            1,
            &selected,
            0..rows,
            0,
            &test_case.batches,
            &mut governor,
            || true,
            |_, _| None,
        )
        .unwrap_err();
    assert!(error.to_string().contains("cancelled"));
    assert_eq!(acc.output.len(), 0);
    assert_eq!(acc.min_buffered_row(), None);
    assert_eq!(acc.matches_emitted, 0);

    // Resumable compact path: pre-mutation cancellation leaves output empty and progress untouched.
    let mut acc = MatchAccumulator::try_new_unbounded(
        Arc::clone(&test_case.compiled),
        rows + 1,
        Arc::clone(&plan),
    )?;
    let mut governor = WorkGovernor::default();
    governor
        .bind_cancellation_policy(CancellationPolicy::try_from_configured(256, 0)?)?;
    let mut staged = PendingOutput::default();
    let mut progress = acc.begin_compact_match(
        1,
        &selected,
        &test_case.emission_context(0..rows, 0, &mut staged),
        &mut |units| governor.record_completed(units, || false),
    )?;
    // First run of `A+` has 1 row; reach the poll right at its pre-mutation gate.
    let first_run_work = POPULATED_COLUMNS + 1;
    governor.record_completed(256 - first_run_work, || false)?;
    let error = progress
        .advance(
            &mut acc,
            &selected,
            test_case.emission_context(0..rows, 0, &mut staged),
            &mut governor,
            YieldPolicy::Disabled,
            || true,
        )
        .err()
        .expect("resumable compact append must poll cancellation");
    assert!(error.to_string().contains("cancelled"));
    assert_eq!(acc.output.len(), 0);
    assert_eq!(acc.min_buffered_row(), None);
    assert_eq!(acc.matches_emitted, 0);
    assert!(staged.is_empty());
    Ok(())
}

#[test]
fn compact_overlapping_winners_preserve_rows_on_both_sides_of_flush() {
    let (mut test_case, first) = compact_cycle_harness(4, 0);
    let (_, second) = compact_cycle_harness(4, 2);
    (test_case.schema, test_case.batches) = single_column_input(
        Field::new("v", DataType::Int64, true),
        Arc::new(Int64Array::from(vec![
            Some(4),
            Some(1),
            None,
            None,
            Some(9),
            None,
        ])),
    );
    let sequence = MatchMetadataColumn::MatchSequenceNumber;
    let plan = ExecutableOutputPlan::try_rows(
        &test_case.schema,
        MatchRecognizeOutputSpec::new(vec![0], vec![sequence], vec![]),
        Arc::from([]),
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        &test_case.compiled,
    )
    .unwrap();

    for threshold in [7, 8, 9] {
        let mut acc = MatchAccumulator::try_new_unbounded(
            Arc::clone(&test_case.compiled),
            threshold,
            Arc::clone(&plan),
        )
        .unwrap();
        let mut staged = PendingOutput::default();
        let mut pending = PendingOutput::default();
        for (i, scan) in [&first, &second].into_iter().enumerate() {
            let id = i as u64 + 1;
            let mut selected = scan.selected_runs().unwrap().unwrap();
            selected.runs = None;
            let prepared = prepare_compact_test(
                &mut acc,
                id,
                &selected,
                test_case.emission_context(0..6, 0, &mut staged),
                &mut |_, _| None,
            )
            .unwrap();
            acc.cancel_next_match_publication();
            assert!(
                acc.prepare_match_publication(&staged, &mut pending)
                    .is_err()
            );
            assert!(pending.is_empty());
            assert_eq!(acc.matches_emitted, i);
            acc.prepare_match_publication(&staged, &mut pending)
                .unwrap();
            acc.publish_prepared_match(prepared, &mut staged, &mut pending);
        }
        if let Some(tail) = acc
            .flush_collection(&test_case.batches, 0, None, false)
            .unwrap()
        {
            pending.push_back(tail).unwrap();
        }
        let column = |name: &str| {
            pending
                .iter()
                .flat_map(|batch| output_column::<Int64Array>(batch, name).iter())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            column("v"),
            [Some(4), Some(1), None, None, None, None, Some(9), None]
        );
        assert_eq!(
            column(sequence.as_ref()),
            [1, 2, 3, 4, 1, 2, 3, 4].map(Some)
        );
        assert_eq!(acc.take_matches_total(), 2);
    }
}

#[test]
fn compact_publication_cancellation_and_pool_denial_keep_output_private() {
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };
    let (test_case, scan) = compact_cycle_harness(20, 0);
    let output = ExecutableOutputPlan::try_rows(
        test_case.schema.as_ref(),
        MatchRecognizeOutputSpec::new(
            vec![],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        test_case.rows_per_match.clone(),
        &test_case.compiled,
    )
    .unwrap();
    let counts_with_input =
        direct_count_output(&test_case.schema, &test_case.compiled, vec![0], vec![None]);
    let rows_with_input = ExecutableOutputPlan::try_rows(
        test_case.schema.as_ref(),
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        test_case.rows_per_match.clone(),
        &test_case.compiled,
    )
    .unwrap();
    const POOL_LIMIT: usize = 1 << 20;
    let direct =
        direct_count_output(&test_case.schema, &test_case.compiled, vec![], vec![None]);
    for (output, threshold) in [
        (direct, 21),
        (output, 2),
        (counts_with_input, 1),
        (rows_with_input, 2),
    ] {
        let fits_in_batch = threshold > 20;
        for deny in [false, true] {
            let pool: Arc<dyn MemoryPool> = if deny {
                Arc::new(GreedyMemoryPool::new(POOL_LIMIT))
            } else {
                Arc::new(UnboundedMemoryPool::default())
            };
            let memory = MemoryConsumer::new("compact-publication-test").register(&pool);
            let mut accumulator = MatchAccumulator::try_new(
                Arc::clone(&test_case.compiled),
                threshold,
                Arc::clone(&output),
                memory.new_empty(),
                memory.new_empty(),
            )
            .unwrap();
            let mut selected = scan.selected_runs().unwrap().unwrap();
            if accumulator.compact_demand() == ClassifierDemand::Symbols(0) {
                selected.runs = None;
            }
            let blocker = memory.new_empty();
            if deny {
                blocker.try_grow(POOL_LIMIT - pool.reserved()).unwrap();
            }
            let mut staged = PendingOutput::new(memory.new_empty());
            let mut pending = PendingOutput::new(memory.new_empty());
            let context = test_case.emission_context(0..20, 0, &mut staged);
            let result = accumulator
                .begin_compact_match(1, &selected, &context, &mut |_| Ok(()))
                .and_then(|mut progress| {
                    progress.advance(
                        &mut accumulator,
                        &selected,
                        context,
                        &mut crate::execution::common::work::WorkGovernor::default(),
                        crate::config::YieldPolicy::Disabled,
                        || false,
                    )
                });
            if deny {
                if fits_in_batch {
                    assert!(
                        matches!(&result, Err(DataFusionError::ResourcesExhausted(message))
                        if message.contains("count-summary values"))
                    );
                }

                assert!(matches!(
                    result,
                    Err(DataFusionError::ResourcesExhausted(_))
                ));
            } else {
                assert!(result.unwrap().is_some());
                if fits_in_batch {
                    assert!(staged.is_empty());
                } else {
                    assert!(staged.len() >= if threshold == 1 { 1 } else { 2 });
                }
                assert!(pool.reserved() > 0);
                accumulator.cancel_next_match_publication();
                assert!(
                    accumulator
                        .prepare_match_publication(&staged, &mut pending)
                        .is_err()
                );
            }
            assert!(pending.is_empty());
            assert_eq!(accumulator.take_matches_total(), 0);
            drop((accumulator, staged, pending, blocker, memory));
            assert_eq!(pool.reserved(), 0);
        }
    }
}

#[test]
fn direct_summary_rows_distinguish_qualified_counts_projection_and_empty_sources() {
    enum Case {
        Selected,
        NoSummaries,
        PhysicalEmpty,
        PrunedPhysicalEmpty,
    }
    for case in [
        Case::Selected,
        Case::NoSummaries,
        Case::PhysicalEmpty,
        Case::PrunedPhysicalEmpty,
    ] {
        let (schema, input) = single_column_input(
            Field::new("id", DataType::Int32, false),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        );
        let empty = !matches!(case, Case::Selected | Case::NoSummaries);
        let pattern = if empty {
            Pattern::Concat(vec![])
        } else {
            Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Exclude(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::Named("B".into())),
            ])
        };
        let names = if empty {
            vec![]
        } else {
            vec!["A".into(), "B".into()]
        };
        let compiled = Arc::new(
            CompiledAutomaton::compile(&NormalizedPattern::Ast(pattern), &names).unwrap(),
        );
        let (counts, expected_counts) = match case {
            Case::Selected => (
                vec![
                    None,
                    Some(SymbolId::try_new(1, compiled.num_symbols()).unwrap()),
                ],
                vec![3, 2],
            ),
            Case::NoSummaries | Case::PrunedPhysicalEmpty => (vec![], vec![]),
            Case::PhysicalEmpty => (vec![None], vec![0]),
        };
        let output = direct_count_output(&schema, &compiled, vec![0], counts);
        let mut accumulator =
            MatchAccumulator::try_new_unbounded(compiled, 1024, output).unwrap();
        let batches = input;
        let path = if empty {
            vec![path_step(0, Sym::Empty)]
        } else {
            vec![
                path_step(0, Sym::from_index(1)),
                PathStep {
                    excluded: true,
                    ..path_step(1, Sym::from_index(1))
                },
                path_step(2, Sym::from_index(2)),
            ]
        };
        accumulator
            .record_test_match(
                1,
                &path,
                MatchEmissionContext {
                    partition: 0..batches.num_rows(),
                    global_offset: 0,
                    batches: &batches,
                    pending_output: &mut PendingOutput::default(),
                    history: None,
                },
            )
            .unwrap();
        let output = accumulator
            .flush_collection(&batches, 0, None, false)
            .unwrap()
            .unwrap();
        assert_eq!(
            (output.num_rows(), output.num_columns()),
            (1, 1 + expected_counts.len())
        );
        assert_eq!(output.column(0).as_ref(), &Int32Array::from(vec![Some(10)]));
        for (column, count) in expected_counts.into_iter().enumerate() {
            assert_eq!(
                output.column(column + 1).as_ref(),
                &Int64Array::from(vec![count])
            );
        }
    }
}

#[test]
fn matched_presence_is_exact_around_the_millionth_row() {
    let origin = MILLION_ROW_NEIGHBORS[0] - 1;
    let end = MILLION_ROW_NEIGHBORS[2] + 2;
    let test_case = NamedAccumulatorHarness::new(
        "id",
        Arc::new(UInt32Array::from_iter_values(origin as u32..end as u32)),
        BooleanArray::from(vec![false; 5]),
        EmptyMatchesMode::WithUnmatched,
    );
    let mut accumulator = test_case.accumulator(
        6,
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        &[],
    );
    accumulator
        .row_presence
        .trim_prefix(AbsoluteRow::new(origin as u64));
    let steps =
        MILLION_ROW_NEIGHBORS.map(|row| path_step(row as u64, Sym::from_index(1)));
    let mut pending = PendingOutput::default();
    accumulator
        .record_test_match(
            1,
            &steps,
            test_case.emission_context(origin..end, origin, &mut pending),
        )
        .unwrap();
    assert!(pending.is_empty());
    assert_eq!(
        accumulator.min_unfinalized_presence_row().unwrap(),
        Some(origin)
    );
    accumulator.max_processed_row = end;
    let output = accumulator
        .flush_collection(&test_case.batches, origin, None, true)
        .unwrap()
        .expect("three matched and two unmatched rows must be emitted");
    let ids = output_column::<UInt32Array>(&output, "id");
    let numbers =
        output_column::<Int64Array>(&output, MatchMetadataColumn::MatchNumber.as_ref());
    let mut rows = ids
        .iter()
        .zip(numbers.iter())
        .map(|(id, number)| (id.unwrap(), number))
        .collect::<Vec<_>>();
    rows.sort_unstable_by_key(|row| row.0);
    assert_eq!(
        rows,
        [
            (999_998, None),
            (999_999, Some(1)),
            (1_000_000, Some(1)),
            (1_000_001, Some(1)),
            (1_000_002, None)
        ]
    );
    let retained = accumulator.row_presence.reserved_bytes();
    assert!(retained > 0);
    assert_eq!(
        accumulator.min_unfinalized_presence_row().unwrap(),
        Some(end)
    );
    assert!(
        accumulator
            .flush_collection(&test_case.batches, origin, None, true)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        accumulator.row_presence.reserved_bytes(),
        retained,
        "finalized presence capacity remains charged while reusable"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn u32_max_is_a_valid_input_row() {
    let u32_max_row = u32::MAX as usize;
    let test_case = NamedAccumulatorHarness::new(
        "value",
        Arc::new(Int32Array::from(vec![42])),
        BooleanArray::from(vec![true]),
        EmptyMatchesMode::Show,
    );
    let output_spec = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![
            MatchMetadataColumn::Classifier,
            MatchMetadataColumn::MatchNumber,
        ],
        vec![],
    );
    let mut accumulator = test_case.accumulator(1024, output_spec, &[]);
    let path = [path_step(u32_max_row as u64, Sym::from_index(1))];
    let mut pending_output = PendingOutput::default();

    accumulator
        .record_test_match(
            1,
            &path,
            test_case.emission_context(
                u32_max_row..u32_max_row + 1,
                u32_max_row,
                &mut pending_output,
            ),
        )
        .unwrap();
    let output = accumulator
        .flush_collection(&test_case.batches, u32_max_row, None, false)
        .unwrap()
        .expect("the physical row must be emitted");

    let values = output_column::<Int32Array>(&output, "value");
    assert_eq!(values.iter().collect::<Vec<_>>(), vec![Some(42)]);
    let classifiers = output_column::<datafusion::arrow::array::StringArray>(
        &output,
        MatchMetadataColumn::Classifier.as_ref(),
    );
    assert_eq!(classifiers.iter().collect::<Vec<_>>(), vec![Some("A")]);
}

#[test]
fn invalid_gather_does_not_consume_pending_output() {
    use datafusion::execution::memory_pool::{
        MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };

    let test_case = NamedAccumulatorHarness::new(
        "value",
        Arc::new(Int32Array::from(vec![42])),
        BooleanArray::from(vec![true]),
        EmptyMatchesMode::Show,
    );
    let output_spec = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![MatchMetadataColumn::MatchNumber],
        vec![],
    );
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let memory = MemoryConsumer::new("invalid-gather-drop").register(&pool);
    let plan = ExecutableOutputPlan::try_rows(
        &test_case.schema,
        output_spec,
        Arc::from([]),
        test_case.rows_per_match.clone(),
        &test_case.compiled,
    )
    .unwrap();
    let mut accumulator = MatchAccumulator::try_new(
        Arc::clone(&test_case.compiled),
        1024,
        plan,
        memory.new_empty(),
        memory.new_empty(),
    )
    .unwrap();
    accumulator.inject_pending_input(AbsoluteRow::new(99), 99, 1);
    let error = accumulator
        .flush_collection(&test_case.batches, 100, None, false)
        .expect_err("row before the source origin must fail");

    assert!(matches!(error, DataFusionError::Internal(_)));
    assert_eq!(accumulator.len(), 1);
    accumulator.validate_pending_metadata_len(1).unwrap();
    assert_eq!(accumulator.min_buffered_row(), Some(99));
    assert!(pool.reserved() > 0);
    drop(accumulator);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn multi_threshold_staging_stays_private_until_publication() {
    const ROWS: usize = 5;
    const FLUSH_THRESHOLD: usize = 2;
    const PREPARED_BATCHES: usize = ROWS / FLUSH_THRESHOLD;

    let test_case = NamedAccumulatorHarness::new(
        "id",
        Arc::new(UInt32Array::from_iter_values(0..ROWS as u32)),
        BooleanArray::from(vec![true; ROWS]),
        EmptyMatchesMode::Show,
    );
    let output_spec = MatchRecognizeOutputSpec::new(
        vec![0],
        vec![MatchMetadataColumn::MatchNumber],
        vec![],
    );
    let path = (0..ROWS)
        .map(|row| path_step(row as u64, Sym::from_index(1)))
        .collect::<Vec<_>>();
    let mut cancelled = test_case.accumulator(FLUSH_THRESHOLD, output_spec.clone(), &[]);
    cancelled.cancel_next_match_publication();
    let mut pending_output = PendingOutput::default();
    let result = cancelled.record_test_match(
        1,
        &path,
        test_case.emission_context(0..ROWS, 0, &mut pending_output),
    );
    let error = result.expect_err("prepared output publication must cancel");
    assert!(
        error
            .to_string()
            .contains("cancelled during selected-match publication")
    );
    assert!(pending_output.is_empty(), "no staged prefix was published");
    assert_eq!(cancelled.take_matches_total(), 0);
    assert_eq!(
        cancelled.len(),
        ROWS % FLUSH_THRESHOLD,
        "terminal poison may retain only the unflushed encoder tail"
    );

    let mut control = test_case.accumulator(FLUSH_THRESHOLD, output_spec, &[]);
    let mut control_output = PendingOutput::default();
    control
        .record_test_match(
            1,
            &path,
            test_case.emission_context(0..ROWS, 0, &mut control_output),
        )
        .unwrap();
    assert_eq!(control_output.len(), PREPARED_BATCHES);
    assert_eq!(control.take_matches_total(), 1);
    let tail = control
        .flush_collection(&test_case.batches, 0, None, false)
        .unwrap()
        .expect("the non-threshold tail must flush");
    let output_ids = control_output
        .iter()
        .chain(std::iter::once(&tail))
        .flat_map(|batch| output_column::<UInt32Array>(batch, "id").values().to_vec())
        .collect::<Vec<_>>();
    assert_eq!(
        output_ids,
        [0, 1, 2, 3, 4],
        "publication preserves every staged row and its order"
    );
}

#[test]
fn contract_categories_are_allocation_free() {
    let reversed = validate_emission_extent(&Range { start: 2, end: 1 }, 0, 2)
        .expect_err("reversed persisted bounds are an internal contract error");
    assert!(matches!(reversed, DataFusionError::Internal(_)));

    let overflow = validate_emission_extent(&(0..0), usize::MAX, 1)
        .expect_err("source extent arithmetic must report resource exhaustion");
    assert!(matches!(overflow, DataFusionError::ResourcesExhausted(_)));

    let max_match = u64::try_from(i64::MAX).unwrap();
    assert_eq!(checked_match_number(max_match).unwrap(), i64::MAX);
    let too_large = checked_match_number(max_match + 1)
        .expect_err("MATCH_NUMBER must not narrow into Int64");
    assert!(matches!(too_large, DataFusionError::ResourcesExhausted(_)));
}
