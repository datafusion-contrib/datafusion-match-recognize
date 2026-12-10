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

fn seal_checked_path(
    accumulator: &MatchAccumulator,
    rows: usize,
    steps: Vec<PathStep>,
) -> CheckedSelectedPath {
    let mut validator = accumulator
        .selected_path_validator(&(0..rows), 0, rows, SelectedPathFillOrder::Forward)
        .unwrap();
    for &step in &steps {
        validator.observe(step).unwrap();
    }
    let start = steps.first().unwrap().row;
    let end = steps.last().unwrap().row;
    validator.finish(steps, start, end, end).unwrap()
}

fn publish_and_flush(
    accumulator: &mut MatchAccumulator,
    prepared: PreparedMatchEmission,
    staged: &mut PendingOutput,
    pending: &mut PendingOutput,
    batches: &BatchCollection,
) {
    accumulator
        .prepare_match_publication(staged, pending)
        .unwrap();
    accumulator.publish_prepared_match(prepared, staged, pending);
    if let Some(tail) = accumulator
        .flush_collection(batches, 0, None, false)
        .unwrap()
    {
        pending.push_back(tail).unwrap();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckedChunkRoute {
    Rows,
    DirectCounts,
}

struct CheckedChunkCase {
    input: NamedAccumulatorHarness,
    output_plan: Arc<ExecutableOutputPlan>,
    route: CheckedChunkRoute,
    rows: usize,
    fields: usize,
}

impl CheckedChunkCase {
    const THRESHOLD: usize = 17;

    fn new(route: CheckedChunkRoute, rows: usize, fields: usize) -> Self {
        let mut input = NamedAccumulatorHarness::new(
            "id",
            Arc::new(Int64Array::from_iter_values(0..rows as i64)),
            BooleanArray::from(vec![true; rows]),
            EmptyMatchesMode::Show,
        );
        let symbols = std::iter::once("A".to_owned())
            .chain((1..fields).map(|index| format!("S{index}")))
            .collect::<Vec<_>>();
        input.compiled = Arc::new(
            CompiledAutomaton::compile(
                &NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into()))),
                &symbols,
            )
            .unwrap(),
        );
        let output_plan = match route {
            CheckedChunkRoute::DirectCounts => {
                let mut counts = vec![None; fields];
                // The unmatched final symbol detects a wide fill that
                // incorrectly broadcasts the first slot's count.
                counts[fields - 1] =
                    Some(SymbolId::try_new(2, input.compiled.num_symbols()).unwrap());
                direct_count_output(&input.schema, &input.compiled, vec![0], counts)
            }
            CheckedChunkRoute::Rows => {
                let classifier_ids = (1..=fields)
                    .map(|index| {
                        SymbolId::try_new(index, input.compiled.num_symbols()).unwrap()
                    })
                    .collect::<Vec<_>>();
                ExecutableOutputPlan::try_rows(
                    input.schema.as_ref(),
                    MatchRecognizeOutputSpec::new(
                        vec![0],
                        MatchMetadataColumn::public_output().to_vec(),
                        symbols,
                    ),
                    Arc::from(classifier_ids),
                    input.rows_per_match.clone(),
                    input.compiled.as_ref(),
                )
                .unwrap()
            }
        };
        Self {
            input,
            output_plan,
            route,
            rows,
            fields,
        }
    }

    fn accumulator(&self, memory: &MemoryReservation) -> MatchAccumulator {
        MatchAccumulator::try_new(
            Arc::clone(&self.input.compiled),
            Self::THRESHOLD,
            Arc::clone(&self.output_plan),
            memory.new_empty(),
            memory.new_empty(),
        )
        .unwrap()
    }

    fn checked_path(&self, accumulator: &MatchAccumulator) -> CheckedSelectedPath {
        let steps = (0..self.rows)
            .map(|row| PathStep {
                row: AbsoluteRow::new(row as u64),
                sym: Sym::from_index(1),
                excluded: row % 2 == 0,
            })
            .collect();
        seal_checked_path(accumulator, self.rows, steps)
    }

    fn assert_private_preparation_then_publication(
        &self,
    ) -> (CheckedSelectedPath, usize) {
        let memory = crate::execution::common::memory::new_unbounded_state_memory();
        let mut accumulator = self.accumulator(&memory);
        let path = self.checked_path(&accumulator);
        let mut staged = PendingOutput::default();
        let mut pending = PendingOutput::default();
        accumulator.matches_emitted = 7;
        let mut progress = accumulator
            .begin_checked_match(
                1,
                &path,
                &self.input.emission_context(0..self.rows, 0, &mut staged),
            )
            .unwrap();
        assert_eq!(accumulator.take_matches_total(), 7);
        let mut chunks = 0;
        let mut first_work_chunk = None;
        let prepared = loop {
            chunks += 1;
            let batches_before = staged.len();
            let mut reported_work = false;
            let prepared = accumulator
                .prepare_match_chunk(
                    &mut progress,
                    &path,
                    self.input.emission_context(0..self.rows, 0, &mut staged),
                    &mut |units| {
                        reported_work |= units != 0;
                        Ok(())
                    },
                )
                .unwrap();
            if reported_work {
                first_work_chunk.get_or_insert(chunks - 1);
            }
            if self.route == CheckedChunkRoute::Rows {
                assert!(staged.len() - batches_before <= 1);
            }
            assert_eq!(accumulator.matches_emitted, 0);
            assert!(pending.is_empty());
            if let Some(prepared) = prepared {
                break prepared;
            }
        };
        if self.route == CheckedChunkRoute::Rows {
            assert!(chunks >= self.rows.div_ceil(Self::THRESHOLD));
            assert_eq!(staged.len(), self.rows / Self::THRESHOLD);
            assert!(
                staged
                    .iter()
                    .all(|batch| batch.num_rows() == Self::THRESHOLD)
            );
        }
        publish_and_flush(
            &mut accumulator,
            prepared,
            &mut staged,
            &mut pending,
            &self.input.batches,
        );
        assert_eq!(accumulator.take_matches_total(), 1);
        self.assert_published_output(&accumulator, &mut pending);
        assert_eq!(accumulator.path_validation_observation(), (1, self.rows));
        accumulator.validate_no_pending_builder_tail().unwrap();
        (
            path,
            first_work_chunk.expect("preparation must report work"),
        )
    }

    fn assert_published_output(
        &self,
        accumulator: &MatchAccumulator,
        pending: &mut PendingOutput,
    ) {
        match self.route {
            CheckedChunkRoute::Rows => {
                let values = pending
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    values,
                    (0..self.rows as i64).collect::<Vec<_>>(),
                    "{:?}, rows={}, fields={}",
                    self.route,
                    self.rows,
                    self.fields
                );
                for batch in pending.iter() {
                    for (index, column) in batch.columns()
                        [batch.num_columns() - self.fields..]
                        .iter()
                        .enumerate()
                    {
                        let bits =
                            column.as_any().downcast_ref::<BooleanArray>().unwrap();
                        assert!(bits.iter().all(|value| value == Some(index == 0)));
                    }
                }
            }
            CheckedChunkRoute::DirectCounts => {
                assert_eq!(pending.len(), 1);
                let batch = pending.pop_front().unwrap();
                assert_eq!(batch.num_rows(), 1);
                let value =
                    |column: &str| output_column::<Int64Array>(&batch, column).value(0);
                assert_eq!(
                    value("id"),
                    0,
                    "the first representative survives every chunk"
                );
                assert_eq!(value("__mr_count_summary_0"), self.rows as i64);
                for index in 1..self.fields {
                    assert_eq!(
                        value(&format!("__mr_count_summary_{index}")),
                        if index == self.fields - 1 {
                            0
                        } else {
                            self.rows as i64
                        }
                    );
                }
                let OutputFinalizerRuntime::DirectCounts { scratch, .. } =
                    &accumulator.finalizer
                else {
                    unreachable!("the direct route owns count scratch")
                };
                assert!(scratch.iter().all(|count| *count == 0));
            }
        }
    }

    fn assert_cancelled_preparation_releases_owned_resources(
        &self,
        path: &CheckedSelectedPath,
        cancel_after: usize,
    ) {
        use datafusion::execution::memory_pool::{
            MemoryConsumer, MemoryPool, UnboundedMemoryPool,
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let memory = MemoryConsumer::new("summary-resumption-test").register(&pool);
        let mut cancelled = self.accumulator(&memory);
        let mut staged = PendingOutput::default();
        let mut progress = cancelled
            .begin_checked_match(
                1,
                path,
                &self.input.emission_context(0..self.rows, 0, &mut staged),
            )
            .unwrap();
        for _ in 0..cancel_after {
            assert!(
                cancelled
                    .prepare_match_chunk(
                        &mut progress,
                        path,
                        self.input.emission_context(0..self.rows, 0, &mut staged),
                        &mut |_| Ok(()),
                    )
                    .unwrap()
                    .is_none()
            );
        }
        let error = cancelled
            .prepare_match_chunk(
                &mut progress,
                path,
                self.input.emission_context(0..self.rows, 0, &mut staged),
                &mut |_| internal_err!("cancelled output work"),
            )
            .err()
            .expect("native work must check cancellation before publishing");
        assert!(error.to_string().contains("cancelled output work"));
        assert!(staged.is_empty());
        assert_eq!(cancelled.take_matches_total(), 0);
        if let OutputFinalizerRuntime::DirectCounts { scratch, .. } = &cancelled.finalizer
        {
            assert!(scratch.iter().any(|count| *count != 0));
        }
        drop(cancelled);
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn checked_chunks_preserve_row_width_and_summary_boundaries() {
    // Row count, column width and native summary state cross different
    // checkpoints. Exercise those axes independently, including real tails.
    for (route, rows, fields) in [
        (CheckedChunkRoute::Rows, 18, 1),
        (CheckedChunkRoute::Rows, 1, 257),
        (CheckedChunkRoute::DirectCounts, 1, 257),
    ] {
        let test_case = CheckedChunkCase::new(route, rows, fields);
        let (path, cancel_after) =
            test_case.assert_private_preparation_then_publication();
        test_case
            .assert_cancelled_preparation_releases_owned_resources(&path, cancel_after);
    }
}

#[test]
fn checked_selected_path_seals_extent_and_is_validated_once() {
    let test_case = NamedAccumulatorHarness::new(
        "value",
        Arc::new(Int32Array::from(vec![10, 20])),
        BooleanArray::from(vec![true, true]),
        EmptyMatchesMode::Show,
    );
    let output_spec = MatchRecognizeOutputSpec::new(
        vec![0],
        MatchMetadataColumn::public_output().to_vec(),
        vec!["A".into()],
    );
    let a = SymbolId::try_new(1, test_case.compiled.num_symbols()).unwrap();
    let mut accumulator = test_case.accumulator(16, output_spec, &[a]);
    let checked = seal_checked_path(
        &accumulator,
        test_case.batches.num_rows(),
        vec![
            PathStep {
                row: AbsoluteRow::ZERO,
                sym: Sym::from_index(1),
                excluded: true,
            },
            PathStep {
                row: AbsoluteRow::new(1),
                sym: Sym::from_index(1),
                excluded: false,
            },
        ],
    );
    assert_eq!(accumulator.path_validation_observation(), (1, 2));

    let mut rejected_output = PendingOutput::default();
    let error = match accumulator.prepare_checked_match_with_work(
        1,
        &checked,
        test_case.emission_context(0..1, 0, &mut rejected_output),
        &mut |_| Ok(()),
    ) {
        Ok(_) => panic!("a checked path cannot be rebound to another extent"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("emission extent changed"));
    assert!(rejected_output.is_empty());
    assert_eq!(accumulator.len(), 0);

    let mut staged_output = PendingOutput::default();
    let prepared = accumulator
        .prepare_checked_match_with_work(
            1,
            &checked,
            test_case.emission_context(0..2, 0, &mut staged_output),
            &mut |_| Ok(()),
        )
        .unwrap();
    let mut pending_output = PendingOutput::default();
    publish_and_flush(
        &mut accumulator,
        prepared,
        &mut staged_output,
        &mut pending_output,
        &test_case.batches,
    );
    assert_eq!(
        accumulator.path_validation_observation(),
        (1, 2),
        "checked preparation must not validate its already sealed path again"
    );
    assert_eq!(accumulator.take_matches_total(), 1);
    assert_eq!(pending_output.len(), 1);
    let output = pending_output
        .pop_front()
        .expect("the checked excluded path must emit both ALL rows");
    let excluded =
        output_column::<BooleanArray>(&output, MatchMetadataColumn::Excluded.as_ref());
    assert_eq!(
        excluded.iter().collect::<Vec<_>>(),
        vec![Some(true), Some(false)]
    );
}

#[test]
fn selected_path_validation_rejects_unknown_symbols_and_partition_crossings() {
    let test_case = NamedAccumulatorHarness::new(
        "value",
        Arc::new(Int32Array::from(vec![10, 20])),
        BooleanArray::from(vec![true, true]),
        EmptyMatchesMode::Show,
    );
    let accumulator = test_case.accumulator(
        16,
        MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]),
        &[],
    );
    for (partition, steps, diagnostic) in [
        (
            0..2,
            vec![
                path_step(0, Sym::from_index(1)),
                path_step(1, Sym::from_index(2)),
            ],
            "unknown classifier symbol ID 2",
        ),
        (0..1, vec![path_step(1, Sym::from_index(1))], "outside 0..1"),
    ] {
        let mut validator = accumulator
            .selected_path_validator(
                &partition,
                0,
                test_case.batches.num_rows(),
                SelectedPathFillOrder::Forward,
            )
            .unwrap();
        let error = steps
            .into_iter()
            .try_for_each(|step| validator.observe(step))
            .unwrap_err();
        assert!(matches!(error, DataFusionError::Internal(_)));
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
}

#[test]
fn omitted_empty_match_with_navigation_offsets_emits_no_halo_rows() {
    use crate::core::NavigationOffsets;

    let mut test_case = NamedAccumulatorHarness::new(
        "value",
        Arc::new(Int32Array::from(vec![10, 20, 30])),
        BooleanArray::from(vec![false, false, false]),
        EmptyMatchesMode::Omit,
    );
    let pattern = NormalizedPattern::Ast(Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::ZeroOrMore,
    ));
    test_case.compiled =
        Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()]).unwrap());
    let mut accumulator = test_case.accumulator(
        16,
        MatchRecognizeOutputSpec::with_validated_navigation_offsets(
            vec![0],
            vec![
                MatchMetadataColumn::Classifier,
                MatchMetadataColumn::MatchNumber,
                MatchMetadataColumn::MatchSequenceNumber,
            ],
            vec![],
            NavigationOffsets::try_from_raw(1, 1).unwrap(),
        ),
        &[],
    );

    let checked = seal_checked_path(
        &accumulator,
        test_case.batches.num_rows(),
        vec![path_step(1, Sym::Empty)],
    );

    let mut staged_output = PendingOutput::default();
    let prepared = accumulator
        .prepare_checked_match_with_work(
            1,
            &checked,
            test_case.emission_context(0..3, 0, &mut staged_output),
            &mut |_| Ok(()),
        )
        .unwrap();
    assert!(!prepared.emitted);
    assert!(staged_output.is_empty());
    assert_eq!(accumulator.len(), 0);
    assert_eq!(accumulator.min_buffered_row(), None);
    assert_eq!(accumulator.take_matches_total(), 0);
    assert!(
        accumulator
            .flush_collection(&test_case.batches, 0, None, false)
            .unwrap()
            .is_none()
    );
}

#[test]
fn halo_phases_flush_incrementally_at_flush_threshold() {
    use crate::core::NavigationOffsets;
    use datafusion::arrow::array::StringArray;

    const PREV_OFFSET: usize = 20;
    const MATCH_ROWS: usize = 3;
    const NEXT_OFFSET: usize = 20;
    const TOTAL_ROWS: usize = PREV_OFFSET + MATCH_ROWS + NEXT_OFFSET;
    const FLUSH_THRESHOLD: usize = 8;

    let test_case = NamedAccumulatorHarness::new(
        "value",
        Arc::new(Int64Array::from_iter_values(0..TOTAL_ROWS as i64)),
        BooleanArray::from(vec![true; TOTAL_ROWS]),
        EmptyMatchesMode::Show,
    );
    let output_spec = MatchRecognizeOutputSpec::with_validated_navigation_offsets(
        vec![0],
        MatchMetadataColumn::public_output().to_vec(),
        vec![],
        NavigationOffsets::try_from_raw(PREV_OFFSET, NEXT_OFFSET).unwrap(),
    );
    let mut accumulator = test_case.accumulator(FLUSH_THRESHOLD, output_spec, &[]);

    let steps = (PREV_OFFSET..PREV_OFFSET + MATCH_ROWS)
        .map(|row| PathStep {
            row: AbsoluteRow::new(row as u64),
            sym: Sym::from_index(1),
            excluded: row == PREV_OFFSET + 1,
        })
        .collect();
    let checked = seal_checked_path(&accumulator, TOTAL_ROWS, steps);

    let mut staged = PendingOutput::default();
    let mut progress = accumulator
        .begin_checked_match(
            7,
            &checked,
            &test_case.emission_context(0..TOTAL_ROWS, 0, &mut staged),
        )
        .unwrap();
    let mut flushed_during_previous = false;
    let mut flushed_during_next = false;
    let prepared = loop {
        let phase_before = match &progress.state {
            MatchEmissionState::Physical { rows, .. } => Some(rows.phase()),
            _ => None,
        };
        let staged_before = staged.len();
        let step = accumulator
            .prepare_match_chunk(
                &mut progress,
                &checked,
                test_case.emission_context(0..TOTAL_ROWS, 0, &mut staged),
                &mut |_| Ok(()),
            )
            .unwrap();
        assert!(
            accumulator.len() <= FLUSH_THRESHOLD,
            "buffered rows must never exceed flush_threshold during halo encoding"
        );
        assert!(staged.len() - staged_before <= 1);
        if staged.len() > staged_before {
            match phase_before {
                Some(MatchRowPhase::Previous) => flushed_during_previous = true,
                Some(MatchRowPhase::Next) => flushed_during_next = true,
                _ => {}
            }
        }
        if let Some(prepared) = step {
            break prepared;
        }
    };
    assert!(flushed_during_previous);
    assert!(flushed_during_next);
    assert_eq!(staged.len(), TOTAL_ROWS / FLUSH_THRESHOLD);
    assert!(
        staged
            .iter()
            .all(|batch| batch.num_rows() == FLUSH_THRESHOLD)
    );
    assert_eq!(accumulator.len(), TOTAL_ROWS % FLUSH_THRESHOLD);

    let mut pending = PendingOutput::default();
    publish_and_flush(
        &mut accumulator,
        prepared,
        &mut staged,
        &mut pending,
        &test_case.batches,
    );
    assert_eq!(accumulator.take_matches_total(), 1);
    accumulator.validate_no_pending_builder_tail().unwrap();

    let i64_col = |name| {
        pending
            .iter()
            .flat_map(|batch| output_column::<Int64Array>(batch, name).iter())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        i64_col("value"),
        (0..TOTAL_ROWS as i64).map(Some).collect::<Vec<_>>()
    );

    let classifiers = pending
        .iter()
        .flat_map(|batch| {
            output_column::<StringArray>(batch, MatchMetadataColumn::Classifier.as_ref())
                .iter()
        })
        .collect::<Vec<_>>();
    let expected_classifiers = (0..TOTAL_ROWS)
        .map(|row| {
            (PREV_OFFSET..PREV_OFFSET + MATCH_ROWS)
                .contains(&row)
                .then_some("A")
        })
        .collect::<Vec<_>>();
    assert_eq!(classifiers, expected_classifiers);

    assert_eq!(
        i64_col(MatchMetadataColumn::MatchNumber.as_ref()),
        vec![Some(7); TOTAL_ROWS]
    );

    let expected_sequences = (0..PREV_OFFSET)
        .map(|row| Some(-((PREV_OFFSET - row) as i64)))
        .chain((1..=MATCH_ROWS as i64).map(Some))
        .chain((0..NEXT_OFFSET).map(|rel| {
            Some(crate::core::MAX_VALID_MATCH_SEQUENCE_NUMBER + 1 + rel as i64)
        }))
        .collect::<Vec<_>>();
    assert_eq!(
        i64_col(MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        expected_sequences
    );

    let excluded = pending
        .iter()
        .flat_map(|batch| {
            output_column::<BooleanArray>(batch, MatchMetadataColumn::Excluded.as_ref())
                .iter()
        })
        .collect::<Vec<_>>();
    let expected_excluded = (0..TOTAL_ROWS)
        .map(|row| Some(row == PREV_OFFSET + 1))
        .collect::<Vec<_>>();
    assert_eq!(excluded, expected_excluded);
}

#[test]
fn wide_non_reduction_direct_counts_scales_chunk_limit_by_summary_width() {
    const ROWS: usize = 10;
    const SUMMARIES: usize = COARSE_WORK_BATCH_SIZE + 1;

    let test_case =
        CheckedChunkCase::new(CheckedChunkRoute::DirectCounts, ROWS, SUMMARIES);
    let memory = crate::execution::common::memory::new_unbounded_state_memory();
    let mut accumulator = test_case.accumulator(&memory);
    let path = test_case.checked_path(&accumulator);
    let mut staged = PendingOutput::default();
    let mut progress = accumulator
        .begin_checked_match(
            1,
            &path,
            &test_case.input.emission_context(0..ROWS, 0, &mut staged),
        )
        .unwrap();
    let mut chunks = 0;
    let prepared = loop {
        chunks += 1;
        let mut chunk_work = 0;
        let step = accumulator
            .prepare_match_chunk(
                &mut progress,
                &path,
                test_case.input.emission_context(0..ROWS, 0, &mut staged),
                &mut |units| {
                    chunk_work += units;
                    Ok(())
                },
            )
            .unwrap();
        if step.is_none() {
            assert!(
                chunk_work <= SUMMARIES + 1,
                "wide DirectCounts chunk {chunks} reported {chunk_work} work units"
            );
        }
        if let Some(prepared) = step {
            break prepared;
        }
    };
    assert_eq!(chunks, ROWS);
    let mut pending = PendingOutput::default();
    publish_and_flush(
        &mut accumulator,
        prepared,
        &mut staged,
        &mut pending,
        &test_case.input.batches,
    );
    test_case.assert_published_output(&accumulator, &mut pending);
    accumulator.validate_no_pending_builder_tail().unwrap();
}
