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
use crate::config::MatchRecognizeConfig;
use crate::core::vm::{
    AggregateLayout, AggregateValueSource, RegisterLayout, RegisterWriter, SlotInfo,
    VmTier,
};
use crate::core::{
    MatchRecognizeOutputSpec, MatchSummaryField, NormalizedPattern, Pattern, Symbol,
    SymbolEvalMode, SymbolId,
};
use crate::execution::common::memory::new_unbounded_state_memory;
use crate::execution::matching::program::contracts::{
    AggregateProgram, ExecutableMatchProgramInput, SymbolProgramTable, UserSymbolProgram,
};
use crate::execution::matching::row_loop::lane_scan::DirectLinearStep;
use crate::execution::matching::{
    ExecutableDirectCountSummary, ExecutableMatchProgram, ExecutableOutputPlan,
    add_count_register, build_test_executable, predicate_test_helper,
    test_symbol_programs_with_vm_for_automaton, test_user_symbol_program,
};
use crate::nfa::CompiledAutomaton;
use crate::planning::predicate::{
    DirectPredicatePlan, VmPredicateInputColumn, VmPredicateInputRole, VmScalarType,
    VmType,
};
use datafusion::arrow::array::AsArray;
use datafusion::arrow::array::{ArrayRef, BooleanArray, Int64Array, UInt64Array};
use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::logical_expr::{Operator, col, lit};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr as PhysicalBinaryExpr, Column as PhysicalColumn,
    Literal as PhysicalLiteral,
};

#[test]
fn packed_windows_preserve_skip_past_a_match_crossing_candidate_end() -> Result<()> {
    use crate::core::{RepetitionQuantifier, RowsPerMatch};
    use crate::execution::classification::PackedAnchors;
    use crate::execution::matching::{CollectionTestDriver, RowOutputHarness};
    use crate::nfa::RequiredAnchor;

    let rows = 512;
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("B".into()))),
            RepetitionQuantifier::OneOrMore,
        ),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into()],
    )?);
    let b_flags = (0..rows)
        .map(|row| (100..104).contains(&row) || (300..303).contains(&row))
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_from_iter([
        (
            "__mr_symbol_a",
            Arc::new(BooleanArray::from(vec![true; rows])) as ArrayRef,
        ),
        (
            "__mr_symbol_b",
            Arc::new(BooleanArray::from(b_flags.clone())),
        ),
        (
            "packed",
            Arc::new(UInt64Array::from_iter_values(
                b_flags.iter().map(|&b| 2 | (u64::from(b) << 2)),
            )),
        ),
    ])?;
    let output =
        direct_counts_output(batch.schema().as_ref(), &compiled, &[("n", None)])?;
    for pruning in [false, true] {
        for policy in [
            YieldPolicy::Disabled,
            YieldPolicy::from_test_budget(1),
            YieldPolicy::from_test_budget(7),
        ] {
            let executable = build_test_executable(
                batch.schema(),
                pattern.clone(),
                Arc::clone(&compiled),
                |input| {
                    input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                    // Lane admission requires a compact layout for these
                    // static symbols; the generic test helper uses Standard.
                    input.symbols.symbol_programs =
                        test_symbol_programs_with_vm_for_automaton(
                            &compiled,
                            &[],
                            &[],
                            vec![vec![], vec![]],
                            RegisterLayout::empty_compact(0),
                        );
                    input.output = Arc::clone(&output);
                },
            )?;
            let mut config = MatchRecognizeConfig::default();
            config.diagnostics.disable_pattern_optimizer = true;
            let mut matcher = PatternMatcher::from_executable(&executable, &config);
            matcher.program.packed_lane_column = Some(2);
            if pruning {
                matcher.program.packed_anchors = Some(Arc::new(PackedAnchors {
                    column: 2,
                    clauses: compiled
                        .required_anchors()
                        .iter()
                        .map(|clause| RequiredAnchor {
                            mask: clause.mask << 1,
                            ..*clause
                        })
                        .collect(),
                    start_mask: 2,
                    bounded_jump: true,
                }));
            }
            let harness = RowOutputHarness::new(
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                Arc::from([]),
                RowsPerMatch::OneRow,
            );
            let mut driver = CollectionTestDriver::try_new_with_matcher(
                batch.clone(),
                rows,
                harness,
                matcher,
            )?;
            driver.accumulator = MatchAccumulator::try_new_unbounded(
                batch.schema(),
                Arc::clone(&compiled),
                rows,
                Arc::clone(&output),
            )?;
            assert!(
                ClosedDirectDriver::try_new(
                    &driver.matcher,
                    &driver.collection,
                    0,
                    &driver.accumulator,
                    policy
                )
                .is_some()
            );
            driver.enable_matcher_metrics();
            let mut steps = 0;
            while driver.step(policy, None)? != ComputeStep::Complete {
                steps += 1;
                assert!(steps < 10_000, "packed windows must make progress");
            }
            driver.flush_output(rows, true, None)?;
            let out = driver.concat_output();
            // Each sparse B run belongs to exactly one match, even though
            // its first anchor admits only the preceding A start.
            assert_eq!(i64_values(&out, 0), &[5, 4]);
            assert_eq!(
                driver.scratch.as_ref().unwrap().partition.next_match_number,
                3
            );
            assert!(driver.metrics.route_scan_specialized.value() > 0);
            if matches!(policy, YieldPolicy::Disabled) {
                assert!(driver.metrics.route_scan_direct_linear.value() > 0);
            }
        }
    }
    Ok(())
}

#[test]
fn suffix_reuse_bounds_probe_work_and_resumes_inside_capture_search() -> Result<()> {
    use crate::core::RepetitionQuantifier;
    use std::cell::Cell;
    let pattern = NormalizedPattern::Ast(Pattern::Repetition(
        Box::new(Pattern::Alternation(vec![
            Pattern::Symbol(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::Named("B".into())),
        ])),
        RepetitionQuantifier::OneOrMore,
    ));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into()],
    )?);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let base = RecordBatch::try_from_iter([
        ("id", Arc::new(Int64Array::from(vec![0])) as ArrayRef),
        ("__mr_symbol_a", Arc::new(BooleanArray::from(vec![true]))),
        ("__mr_symbol_b", Arc::new(BooleanArray::from(vec![true]))),
    ])?;
    let (batch, agg, _) = add_count_register(base, a);
    let output = direct_counts_output(
        batch.schema().as_ref(),
        &compiled,
        &[("a", Some(a)), ("b", Some(b))],
    )?;
    let matcher = build_direct_matcher(
        DirectMatcherSpec {
            schema: batch.schema(),
            pattern,
            compiled: Arc::clone(&compiled),
            programs: vec![static_symbol(a), static_symbol(b)],
            agg,
            output: Arc::clone(&output),
            packed_lane_col: None,
        },
        |input| input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow,
        |_| {},
    )?;
    let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
    let mut runner = DirectDriverRunner::new(
        &matcher,
        &collection,
        &compiled,
        &output,
        1024,
        YieldPolicy::Disabled,
    )?;
    runner
        .driver
        .cursor
        .configure_history(ClassifierDemand::Symbols(3), &memory)?;
    let probes = Cell::new(0);
    let length = 1024;
    let symbol = |r| {
        probes.set(probes.get() + 1);
        if r == length {
            0
        } else if r == 0 || r + 1 == length {
            1
        } else {
            2
        }
    };
    let words: Vec<_> = (0..length).map(|row| symbol(row) << 1).collect();
    assert_eq!(
        runner.driver.cursor.step_static_packed::<true>(
            runner.driver.program,
            &words,
            0,
            true,
            words.len(),
            &mut runner.work,
            |_, _, _| unreachable!("no navigation stores"),
        )?,
        Some(DirectLinearStep::Advanced)
    );
    runner.driver.cursor.retain_suffix();
    probes.set(0);
    runner.work = 0;
    runner.driver.quantum = 1;
    runner.driver.yield_policy = YieldPolicy::from_test_budget(1);
    let mut yields = 0;
    for start in 1..length {
        loop {
            // Prior work can already consume this poll's entire quantum.
            runner.work = runner.driver.quantum;
            let before = runner.driver.cursor.suffix_run.unwrap();
            match runner.driver.drive_suffix_reuse_run(
                start,
                &mut runner.governor,
                &mut runner.work,
                symbol,
            )? {
                None => break,
                Some(ClosedSegmentOutcome::Yield(next)) => {
                    assert_eq!(next, start);
                    assert_ne!(runner.driver.cursor.suffix_run.unwrap(), before);
                    yields += 1;
                    assert!(yields < 4 * length, "suffix probe must terminate");
                }
                _ => panic!("a closed suffix must never rescan or hand off"),
            }
        }
        let captures = runner.driver.cursor.captures_mut().unwrap();
        assert_eq!(captures.at_winner(a).unwrap().count, 1);
        assert_eq!(
            captures.at_winner(b).unwrap().count,
            (length - start - 1) as u64
        );
    }
    assert!(yields > 100);
    assert!(
        probes.get() < 4 * length,
        "probes={} must stay linear",
        probes.get()
    );
    assert!(runner.accumulator.is_empty());
    Ok(())
}

#[test]
fn packed_single_symbol_budget_exhaustion_makes_progress() -> Result<()> {
    use crate::core::RepetitionQuantifier;
    for (rows, budget, matching_rows, prior_work) in
        [(1, 1, 1, 0), (256, 256, 1, 0), (256, 256, 256, 255)]
    {
        let pattern = NormalizedPattern::Ast(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            RepetitionQuantifier::OneOrMore,
        ));
        let compiled = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef,
            ),
            (
                "__mr_symbol_a",
                Arc::new(BooleanArray::from(
                    (0..rows).map(|r| r < matching_rows).collect::<Vec<_>>(),
                )),
            ),
            (
                "packed",
                Arc::new(UInt64Array::from(
                    (0..rows)
                        .map(|r| if r < matching_rows { 2 } else { 0 })
                        .collect::<Vec<_>>(),
                )),
            ),
        ])?;
        let output =
            direct_counts_output(batch.schema().as_ref(), &compiled, &[("n", None)])?;
        let programs = SymbolProgramTable::try_new(
            vec![static_symbol(a)],
            RegisterLayout::empty_compact(0),
        )?;
        let executable =
            build_test_executable(batch.schema(), pattern, compiled.clone(), |input| {
                input.symbols.symbol_programs = programs;
                input.output = output.clone();
            })?;
        let mut matcher = PatternMatcher::from_executable(
            &executable,
            &MatchRecognizeConfig::default(),
        );
        matcher.program.packed_lane_column = Some(2);
        let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
        let mut runner = DirectDriverRunner::new(
            &matcher,
            &collection,
            &compiled,
            &output,
            1024,
            YieldPolicy::from_test_budget(budget),
        )?;
        assert_ne!(runner.driver.required_packed_mask, 0);
        // Include work carried over from the previous batch. A successful
        // backwards proof must not yield at the unchanged candidate start.
        runner.work = prior_work;
        let outcome = runner.driver.drive_span(
            DirectSpan {
                partition_start: 0,
                start_row: 0,
                end_row: rows,
                read_end_row: rows,
                final_flush: true,
                max_next_offset: 0,
                yield_mid_as_handoff: true,
            },
            &mut runner.match_number,
            &mut runner.accumulator,
            &mut None,
            &memory,
            &mut runner.governor,
            &mut runner.work,
        )?;
        match outcome {
            ClosedSegmentOutcome::Complete(_) | ClosedSegmentOutcome::Yield(1..) => {
                assert_eq!(runner.match_number, 2);
                assert_eq!(
                    i64_values(&runner.flush_batch()?, 0),
                    &[matching_rows as i64]
                );
            }
            ClosedSegmentOutcome::Handoff {
                row_idx: 0,
                skip_direct: SkipDirect::AtRow(0),
            } => {
                assert!(
                    runner.driver.cursor.next_row() > 0,
                    "candidate must advance before handoff"
                );
            }
            _ => panic!("zero-progress yield or unexpected flush"),
        }
    }
    Ok(())
}

fn single_count_register_layout() -> RegisterLayout {
    RegisterLayout::builder(
        1,
        vec![AggregateLayout {
            slot: Some(SlotInfo::int64(0)),
            value_source: AggregateValueSource::Register { slot: 0 },
            ..Default::default()
        }],
    )
    .vm_tier(VmTier::Compact)
    .try_build()
    .unwrap()
}

fn count_ge_one_direct_plan() -> DirectPredicatePlan {
    predicate_test_helper::compile(
        col("__mr_managed_agg_0").gt_eq(lit(1_i64)),
        &[VmScalarType::Int64],
        vec![],
    )
}

fn count_ge_one_physical_expr(
    schema: &Schema,
    col_name: &str,
) -> Result<Arc<dyn PhysicalExpr>> {
    Ok(Arc::new(PhysicalBinaryExpr::new(
        Arc::new(PhysicalColumn::new(col_name, schema.index_of(col_name)?)),
        Operator::GtEq,
        Arc::new(PhysicalLiteral::new(ScalarValue::Int64(Some(1)))),
    )))
}

fn static_symbol(id: SymbolId) -> UserSymbolProgram {
    test_user_symbol_program(id, SymbolEvalMode::Static, None, None, vec![], None)
}

fn incremental_count_symbol(
    id: SymbolId,
    local: Arc<dyn PhysicalExpr>,
    direct: DirectPredicatePlan,
    writes_count: bool,
) -> UserSymbolProgram {
    let writers = if writes_count {
        vec![RegisterWriter::Count {
            aggregate: 0,
            input: None,
        }]
    } else {
        vec![]
    };
    test_user_symbol_program(
        id,
        SymbolEvalMode::Incremental,
        Some(local),
        None,
        writers,
        Some(direct),
    )
}

fn direct_counts_output(
    schema: &Schema,
    compiled: &CompiledAutomaton,
    cols: &[(&str, Option<SymbolId>)],
) -> Result<Arc<ExecutableOutputPlan>> {
    let summaries = cols
        .iter()
        .enumerate()
        .map(|(i, &(name, sym))| {
            ExecutableDirectCountSummary::new(
                MatchSummaryField::new(
                    i,
                    Arc::new(Field::new(name, DataType::Int64, false)),
                ),
                sym,
            )
        })
        .collect();
    ExecutableOutputPlan::try_direct_counts(
        schema,
        MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        Arc::from([]),
        summaries,
        compiled,
    )
}

struct DirectMatcherSpec {
    schema: SchemaRef,
    pattern: NormalizedPattern,
    compiled: Arc<CompiledAutomaton>,
    programs: Vec<UserSymbolProgram>,
    agg: AggregateProgram,
    output: Arc<ExecutableOutputPlan>,
    packed_lane_col: Option<&'static str>,
}

fn build_direct_matcher(
    spec: DirectMatcherSpec,
    configure_input: impl FnOnce(&mut ExecutableMatchProgramInput),
    configure_executable: impl FnOnce(&mut ExecutableMatchProgram),
) -> Result<PatternMatcher> {
    let DirectMatcherSpec {
        schema,
        pattern,
        compiled,
        programs,
        agg,
        output,
        packed_lane_col,
    } = spec;
    let lane_col_idx = packed_lane_col
        .map(|name| schema.index_of(name))
        .transpose()?;
    let programs = SymbolProgramTable::try_new(programs, single_count_register_layout())?;
    let mut executable =
        build_test_executable(schema, pattern, compiled, move |input| {
            input.symbols.symbol_programs = programs;
            input.aggregate_programs = vec![agg];
            input.output = output;
            configure_input(input);
        })?;
    configure_executable(&mut executable);
    let mut matcher =
        PatternMatcher::from_executable(&executable, &MatchRecognizeConfig::default());
    if let Some(idx) = lane_col_idx {
        matcher.program.packed_lane_column = Some(idx);
    }
    Ok(matcher)
}

fn bind_single_batch_collection(
    batch: RecordBatch,
    matcher: &PatternMatcher,
) -> Result<(BatchCollection, Arc<MemoryReservation>)> {
    let schema = batch.schema();
    let mut collection = BatchCollection::try_new(vec![batch], schema)?;
    let slots = matcher.bound_input_slots();
    let memory = new_unbounded_state_memory();
    while !collection.bind_input_chunk(0, &slots, &memory, &mut |_| Ok(()))? {}
    Ok((collection, memory))
}

struct DirectDriverRunner<'a> {
    driver: ClosedDirectDriver<'a>,
    accumulator: MatchAccumulator,
    collection: &'a BatchCollection,
    match_number: u64,
    governor: WorkGovernor,
    work: usize,
}

impl<'a> DirectDriverRunner<'a> {
    fn new(
        matcher: &'a PatternMatcher,
        collection: &'a BatchCollection,
        compiled: &Arc<CompiledAutomaton>,
        output: &Arc<ExecutableOutputPlan>,
        flush_threshold: usize,
        yield_policy: YieldPolicy,
    ) -> Result<Self> {
        let accumulator = MatchAccumulator::try_new_unbounded(
            collection.batch(0).schema(),
            Arc::clone(compiled),
            flush_threshold,
            Arc::clone(output),
        )?;
        let driver = ClosedDirectDriver::try_new(
            matcher,
            collection,
            0,
            &accumulator,
            yield_policy,
        )
        .expect("test fixture must admit ClosedDirectDriver");
        Ok(Self {
            driver,
            accumulator,
            collection,
            match_number: 1,
            governor: WorkGovernor::default(),
            work: 0,
        })
    }

    fn drive(
        &mut self,
        range: Range<usize>,
        lane_mem: &MemoryReservation,
    ) -> Result<ClosedSegmentOutcome> {
        let mut lane_scan = None;
        self.driver.drive_segment(
            &range,
            &mut self.match_number,
            &mut self.accumulator,
            &mut lane_scan,
            lane_mem,
            &mut self.governor,
            &mut self.work,
        )
    }

    fn flush_batch(&mut self) -> Result<RecordBatch> {
        Ok(self
            .accumulator
            .flush_collection(self.collection, 0, None, false)?
            .expect("flushed batch"))
    }
}

fn i64_values(batch: &RecordBatch, col: usize) -> &[i64] {
    batch
        .column(col)
        .as_primitive::<Int64Type>()
        .values()
        .as_ref()
}

#[test]
fn closed_direct_driver_hands_off_short_and_trailing_tails_when_skip_disallowed()
-> Result<()> {
    use datafusion::common::config::ConfigOptions;
    use datafusion::physical_expr::ScalarFunctionExpr;

    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into()],
    )?);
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

    for (label, values, b_flags, expected_handoff, expected_match_number) in [
        (
            "one-row partition (errors)",
            vec![i64::MIN],
            vec![false],
            Some(0usize),
            1u64,
        ),
        (
            "one-row partition (no error)",
            vec![5_i64],
            vec![false],
            None,
            1u64,
        ),
        (
            "trailing row after failed start (errors)",
            vec![1, i64::MIN],
            vec![false, false],
            Some(1),
            1,
        ),
        (
            "trailing row after failed start (no error)",
            vec![1, 5],
            vec![false, false],
            None,
            1,
        ),
        (
            "trailing row after match (errors)",
            vec![1, 200, i64::MIN],
            vec![false, true, false],
            Some(2),
            2,
        ),
        (
            "trailing row after match (no error)",
            vec![1, 200, 5],
            vec![false, true, false],
            None,
            2,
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
        )?;
        let (batch, count_agg, agg_col_name) = add_count_register(base_batch, sym_a);
        let schema = batch.schema();
        let v_col: Arc<dyn PhysicalExpr> =
            Arc::new(PhysicalColumn::new("v", schema.index_of("v")?));
        let abs_v: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "abs",
            datafusion::functions::math::abs(),
            vec![v_col],
            Arc::new(Field::new("abs", DataType::Int64, false)),
            Arc::new(ConfigOptions::new()),
        ));
        let local_predicate: Arc<dyn PhysicalExpr> = Arc::new(PhysicalBinaryExpr::new(
            count_ge_one_physical_expr(schema.as_ref(), &agg_col_name)?,
            Operator::And,
            Arc::new(PhysicalBinaryExpr::new(
                abs_v,
                Operator::GtEq,
                Arc::new(PhysicalLiteral::new(ScalarValue::Int64(Some(0)))),
            )),
        ));
        let output =
            direct_counts_output(schema.as_ref(), compiled.as_ref(), &[("n", None)])?;

        for allow_skip in [false, true] {
            let matcher = build_direct_matcher(
                DirectMatcherSpec {
                    schema: Arc::clone(&schema),
                    pattern: pattern.clone(),
                    compiled: Arc::clone(&compiled),
                    programs: vec![
                        incremental_count_symbol(
                            sym_a,
                            Arc::clone(&local_predicate),
                            direct_plan.clone(),
                            true,
                        ),
                        static_symbol(sym_b),
                    ],
                    agg: count_agg.clone(),
                    output: Arc::clone(&output),
                    packed_lane_col: Some("__mr_lane_mask"),
                },
                |_| {},
                |executable| {
                    assert!(!executable.can_skip_candidate_evaluation);
                    executable.can_skip_candidate_evaluation = allow_skip;
                },
            )?;
            let (collection, memory) =
                bind_single_batch_collection(batch.clone(), &matcher)?;
            let mut runner = DirectDriverRunner::new(
                &matcher,
                &collection,
                &compiled,
                &output,
                16,
                YieldPolicy::Disabled,
            )?;
            let outcome = runner.drive(0..rows, &memory)?;
            assert_eq!(runner.match_number, expected_match_number, "{label}");
            if allow_skip {
                assert!(
                    matches!(outcome, ClosedSegmentOutcome::Complete(_)),
                    "{label}: expected Complete when skipping is allowed"
                );
            } else if let Some(handoff_row) = expected_handoff {
                assert!(
                    matches!(
                        outcome,
                        ClosedSegmentOutcome::Handoff {
                            row_idx,
                            skip_direct: SkipDirect::AtRow(skip_row),
                        } if row_idx == handoff_row && skip_row == handoff_row
                    ),
                    "{label}: expected Handoff({handoff_row}) on erroring tail"
                );
            } else {
                assert!(
                    matches!(outcome, ClosedSegmentOutcome::Complete(_)),
                    "{label}: expected Complete on non-erroring short/trailing tail"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn closed_direct_driver_rows_output_with_physical_bools_flushes_at_multi_row_boundary()
-> Result<()> {
    use crate::core::{EmptyMatchesMode, MatchMetadataColumn, RowsPerMatch};

    // Two matches of length 2 (`A B`) with a physical BooleanArray symbol `A`
    // (no packed lane mask), a direct payload symbol `B` (like R31/R10),
    // and `RowsPerMatch::AllRows` (`OutputFinalizerRuntime::Rows`).
    // With `flush_threshold = 4`, the first 2-row match fits (len = 2,
    // `rows_until_flush = 2 > 1`, so `can_append_direct_winner()` stays true),
    // and the second 2-row match exceeds `room = 1`, exercising
    // `direct_winner_needs_flush` -> resumable output handoff at row 3.
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into()],
    )?);
    let sym_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let sym_b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let base_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("__mr_symbol_a", DataType::Boolean, true),
    ]));
    // Rows: 0=A, 1=B (match 1), 2=neither (NULL), 3=A, 4=B (match 2)
    let base_batch = RecordBatch::try_new(
        base_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(false),
            ])),
        ],
    )?;
    let (batch, count_agg, agg_col_name) = add_count_register(base_batch, sym_b);
    let schema = batch.schema();
    let local_b = count_ge_one_physical_expr(schema.as_ref(), &agg_col_name)?;
    let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
    let output = ExecutableOutputPlan::try_rows(
        schema.as_ref(),
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        rows_per_match.clone(),
        compiled.as_ref(),
    )?;
    let matcher = build_direct_matcher(
        DirectMatcherSpec {
            schema,
            pattern,
            compiled: Arc::clone(&compiled),
            programs: vec![
                static_symbol(sym_a),
                incremental_count_symbol(
                    sym_b,
                    local_b,
                    count_ge_one_direct_plan(),
                    true,
                ),
            ],
            agg: count_agg,
            output: Arc::clone(&output),
            packed_lane_col: None,
        },
        move |input| {
            input.set_rows_per_match(rows_per_match);
        },
        |_| {},
    )?;
    assert!(matcher.program.packed_lane_column.is_none());

    let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
    let mut runner = DirectDriverRunner::new(
        &matcher,
        &collection,
        &compiled,
        &output,
        4,
        YieldPolicy::Disabled,
    )?;

    let first = runner.drive(0..5, &memory)?;
    assert!(
        matches!(first, ClosedSegmentOutcome::Handoff { row_idx: 3, .. }),
        "expected resumable output handoff at second match start row 3"
    );
    assert_eq!(runner.match_number, 2);
    assert_eq!(runner.accumulator.len(), 2);
    assert!(runner.accumulator.can_append_direct_winner());

    let flushed1 = runner.flush_batch()?;
    assert_eq!(flushed1.num_rows(), 2);
    assert_eq!(i64_values(&flushed1, 0), &[10, 20]);
    assert_eq!(i64_values(&flushed1, 1), &[1, 1]);

    let second = runner.drive(3..5, &memory)?;
    assert!(matches!(second, ClosedSegmentOutcome::Complete(_)));
    assert_eq!(runner.match_number, 3);
    let flushed2 = runner.flush_batch()?;
    assert_eq!(flushed2.num_rows(), 2);
    assert_eq!(i64_values(&flushed2, 0), &[40, 50]);
    assert_eq!(i64_values(&flushed2, 1), &[2, 2]);
    Ok(())
}

#[test]
fn coalesced_self_loop_prefix_seeds_inline_lane_without_capacity_miss() -> Result<()> {
    use crate::core::RepetitionQuantifier;
    let symbol = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        symbol("A"),
        Pattern::Repetition(Box::new(symbol("B")), RepetitionQuantifier::OneOrMore),
        Pattern::Repetition(Box::new(symbol("C")), RepetitionQuantifier::OneOrMore),
        symbol("D"),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into(), "C".into(), "D".into()],
    )?);
    let masks = [2, 4, 4, 4, 4, 4 | 8, 8, 16];
    let mut columns = vec![(
        "packed".to_string(),
        Arc::new(UInt64Array::from(masks.to_vec())) as ArrayRef,
    )];
    for (index, name) in ["a", "b", "c", "d"].into_iter().enumerate() {
        columns.push((
            format!("__mr_symbol_{name}"),
            Arc::new(BooleanArray::from(
                masks
                    .iter()
                    .map(|word| word & (2 << index) != 0)
                    .collect::<Vec<_>>(),
            )),
        ));
    }
    let batch = RecordBatch::try_from_iter(columns)?;
    let output =
        direct_counts_output(batch.schema().as_ref(), &compiled, &[("n", None)])?;
    let programs = SymbolProgramTable::try_new(
        (1..=4)
            .map(|i| static_symbol(SymbolId::try_new(i, compiled.num_symbols()).unwrap()))
            .collect(),
        RegisterLayout::empty_compact(0),
    )?;
    let executable =
        build_test_executable(batch.schema(), pattern, Arc::clone(&compiled), |input| {
            input.symbols.symbol_programs = programs;
            input.output = Arc::clone(&output);
        })?;
    let mut matcher =
        PatternMatcher::from_executable(&executable, &MatchRecognizeConfig::default());
    matcher.program.packed_lane_column = Some(0);
    let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
    let mut runner = DirectDriverRunner::new(
        &matcher,
        &collection,
        &compiled,
        &output,
        16,
        YieldPolicy::Disabled,
    )?;
    let program = runner.driver.program;
    runner
        .driver
        .cursor
        .configure_history(ClassifierDemand::All, &memory)?;
    assert!(matches!(
        runner.driver.cursor.step_static_packed::<true>(
            program,
            &masks[..5],
            0,
            false,
            256,
            &mut runner.work,
            |_, _, _| unreachable!("static prefix"),
        )?,
        Some(DirectLinearStep::Advanced)
    ));
    assert_eq!(runner.driver.cursor.next_row(), 5);
    let mut lane = LaneScanState::try_new(
        Arc::clone(matcher.program.base_variant().lane_scan_program().unwrap()),
        &memory,
    )?;
    assert_eq!(
        runner
            .driver
            .cursor
            .seed_lane::<true>(&mut lane, &mut runner.work),
        Some(5)
    );
    let prefix = lane.active(0).unwrap().history;
    assert!(
        prefix.last().unwrap().steps().as_u64() > 1,
        "prefix must be coalesced"
    );
    let outcome = runner.driver.run_ambiguous_lane::<true, true>(
        &mut lane,
        collection.batch(0),
        0,
        masks.len(),
        true,
        0,
        None,
        None,
        Some(&masks),
        &[],
        1,
        &mut runner.governor,
        &mut runner.work,
    )?;
    assert!(
        matches!(outcome, InlineLaneOutcome::Resolved),
        "no capacity handoff"
    );
    assert_eq!(lane.active_len(), 0);
    assert_eq!(lane.incumbent().unwrap().end_row, AbsoluteRow::new(7));
    let selected = lane.selected_runs()?;
    let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    assert_eq!(
        selected
            .skip_target_row(&ResolvedAfterMatchSkip::ToLast {
                symbol_id: b,
                name: "B".into()
            })?
            .0,
        Some(AbsoluteRow::new(5))
    );
    Ok(())
}

#[test]
fn closed_direct_driver_resolves_ambiguous_candidate_inline() -> Result<()> {
    use crate::core::RepetitionQuantifier;

    // Pattern `A B+ C+ D`: row 2 matches both `B` and `C`, hitting
    // `DirectLinearStep::Ambiguous` after `A` (row 0) and `B` (row 1).
    // Greedy lexical order prefers `A B B C D` (b_cnt=2, c_cnt=1) over `A B C C D`.
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("B".into()))),
            RepetitionQuantifier::OneOrMore,
        ),
        Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("C".into()))),
            RepetitionQuantifier::OneOrMore,
        ),
        Pattern::Symbol(Symbol::Named("D".into())),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into(), "C".into(), "D".into()],
    )?);
    let sym_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let sym_b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let sym_c = SymbolId::try_new(3, compiled.num_symbols()).unwrap();
    let sym_d = SymbolId::try_new(4, compiled.num_symbols()).unwrap();
    let mask_a = 1u64 << sym_a.index();
    let mask_b = 1u64 << sym_b.index();
    let mask_c = 1u64 << sym_c.index();
    let mask_d = 1u64 << sym_d.index();

    let base_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
        Field::new("__mr_symbol_d", DataType::Boolean, false),
        Field::new("__mr_packed_lane", DataType::UInt64, false),
    ]));
    let base_batch = RecordBatch::try_new(
        base_schema,
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![true, false, false, false, false])),
            Arc::new(BooleanArray::from(vec![false, false, false, false, true])),
            Arc::new(UInt64Array::from(vec![
                mask_a,
                mask_b,
                mask_b | mask_c,
                mask_c,
                mask_d,
            ])),
        ],
    )?;
    let (batch, agg_b, col_b) = add_count_register(base_batch, sym_b);
    let schema = batch.schema();
    let local_b = count_ge_one_physical_expr(schema.as_ref(), &col_b)?;
    let output = direct_counts_output(
        schema.as_ref(),
        compiled.as_ref(),
        &[("b_cnt", Some(sym_b)), ("c_cnt", Some(sym_c))],
    )?;
    let mut matcher = build_direct_matcher(
        DirectMatcherSpec {
            schema,
            pattern,
            compiled: Arc::clone(&compiled),
            programs: vec![
                static_symbol(sym_a),
                incremental_count_symbol(
                    sym_b,
                    Arc::clone(&local_b),
                    count_ge_one_direct_plan(),
                    true,
                ),
                incremental_count_symbol(
                    sym_c,
                    local_b,
                    count_ge_one_direct_plan(),
                    false,
                ),
                static_symbol(sym_d),
            ],
            agg: agg_b,
            output: Arc::clone(&output),
            packed_lane_col: Some("__mr_packed_lane"),
        },
        |_| {},
        |_| {},
    )?;
    let (collection, bind_mem) = bind_single_batch_collection(batch, &matcher)?;

    let mut runner = DirectDriverRunner::new(
        &matcher,
        &collection,
        &compiled,
        &output,
        16,
        YieldPolicy::Disabled,
    )?;
    let outcome = runner.drive(0..5, &bind_mem)?;
    assert!(matches!(outcome, ClosedSegmentOutcome::Complete(_)));
    assert_eq!(runner.match_number, 2);
    let flushed = runner.flush_batch()?;
    assert_eq!(flushed.num_rows(), 1);
    assert_eq!(i64_values(&flushed, 0), &[2]);
    assert_eq!(i64_values(&flushed, 1), &[1]);
    for budget in 1..=7 {
        let mut runner = DirectDriverRunner::new(
            &matcher,
            &collection,
            &compiled,
            &output,
            16,
            YieldPolicy::from_test_budget(budget),
        )?;
        let outcome = runner.drive(0..5, &bind_mem)?;
        assert!(matches!(
            outcome,
            ClosedSegmentOutcome::Complete(_)
                | ClosedSegmentOutcome::Yield(0)
                | ClosedSegmentOutcome::Handoff {
                    row_idx: 0,
                    skip_direct: SkipDirect::AtRow(0),
                }
        ));
    }
    drop(runner);
    for generic in [true, false] {
        for budget in [None, Some(1), Some(7)] {
            matcher.force_generic_scan_for_test(generic);
            let policy =
                budget.map_or(YieldPolicy::Disabled, YieldPolicy::from_test_budget);
            let harness = crate::execution::matching::RowOutputHarness::new(
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                Arc::from([]),
                crate::core::RowsPerMatch::OneRow,
            );
            let mut driver =
                crate::execution::matching::CollectionTestDriver::try_new_with_matcher(
                    collection.batch(0).clone(),
                    16,
                    harness,
                    &mut matcher,
                )?;
            driver.accumulator = MatchAccumulator::try_new_unbounded(
                collection.batch(0).schema(),
                Arc::clone(&compiled),
                16,
                Arc::clone(&output),
            )?;
            driver.enable_matcher_metrics();
            let mut steps = 0;
            while driver.step(policy, None)? != ComputeStep::Complete {
                steps += 1;
                assert!(steps < 1000, "forked candidate must make progress");
            }
            driver.flush_output(5, true, None)?;
            let batch = driver.concat_output();
            assert_eq!(batch.num_rows(), 1);
            assert_eq!(i64_values(&batch, 0), &[2]);
            assert_eq!(i64_values(&batch, 1), &[1]);
            assert_eq!(driver.metrics.route_scan_specialized.value() > 0, !generic);
            assert_eq!(
                driver.metrics.output_compact_matches.value(),
                usize::from(!generic)
            );
        }
    }
    Ok(())
}

#[test]
fn closed_direct_driver_supports_skip_to_first_and_last_with_exact_error_timing()
-> Result<()> {
    use crate::core::RepetitionQuantifier;

    // 1. `A B+ C` with `AFTER MATCH SKIP TO LAST C` where row 2 is both C and A:
    //    Match 1 covers rows 0..=2 (A, B, C), skips to LAST C = row 2.
    //    Match 2 covers rows 2..=4 (A, B, C), skips to LAST C = row 4 (no match).
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("B".into()))),
            RepetitionQuantifier::OneOrMore,
        ),
        Pattern::Symbol(Symbol::Named("C".into())),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into(), "C".into()],
    )?);
    let sym_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let sym_b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let sym_c = SymbolId::try_new(3, compiled.num_symbols()).unwrap();
    let mask_a = 1u64 << sym_a.index();
    let mask_b = 1u64 << sym_b.index();
    let mask_c = 1u64 << sym_c.index();

    let base_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
        Field::new("__mr_symbol_c", DataType::Boolean, false),
        Field::new("__mr_packed_lane", DataType::UInt64, false),
    ]));
    let base_batch = RecordBatch::try_new(
        base_schema,
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![true, false, true, false, false])),
            Arc::new(BooleanArray::from(vec![false, false, true, false, true])),
            Arc::new(UInt64Array::from(vec![
                mask_a,
                mask_b,
                mask_a | mask_c,
                mask_b,
                mask_c,
            ])),
        ],
    )?;
    let (batch, agg_b, col_b) = add_count_register(base_batch, sym_b);
    let schema = batch.schema();
    let local_b = count_ge_one_physical_expr(schema.as_ref(), &col_b)?;
    let output =
        direct_counts_output(schema.as_ref(), compiled.as_ref(), &[("n", None)])?;
    let make_matcher = |skip: ResolvedAfterMatchSkip| -> Result<PatternMatcher> {
        build_direct_matcher(
            DirectMatcherSpec {
                schema: Arc::clone(&schema),
                pattern: pattern.clone(),
                compiled: Arc::clone(&compiled),
                programs: vec![
                    static_symbol(sym_a),
                    incremental_count_symbol(
                        sym_b,
                        Arc::clone(&local_b),
                        count_ge_one_direct_plan(),
                        true,
                    ),
                    static_symbol(sym_c),
                ],
                agg: agg_b.clone(),
                output: Arc::clone(&output),
                packed_lane_col: Some("__mr_packed_lane"),
            },
            move |input| {
                input.after_match_skip = skip;
            },
            |_| {},
        )
    };

    let ok_matcher = make_matcher(ResolvedAfterMatchSkip::ToLast {
        symbol_id: sym_c,
        name: "C".into(),
    })?;
    let (collection, memory) = bind_single_batch_collection(batch, &ok_matcher)?;
    let mut runner = DirectDriverRunner::new(
        &ok_matcher,
        &collection,
        &compiled,
        &output,
        16,
        YieldPolicy::Disabled,
    )?;
    let outcome = runner.drive(0..5, &memory)?;
    // After match 2 (rows 2..=4) skips to LAST C (row 4), the 1-row tail
    // (< min_match_rows = 3) is evaluated directly in ClosedDirectDriver:
    // row 4 cannot start `A` and triggers no error, so no handoff occurs.
    assert!(matches!(outcome, ClosedSegmentOutcome::Complete(_)));
    assert_eq!(
        runner.match_number, 3,
        "two overlapping matches via SKIP TO LAST C"
    );
    let flushed = runner.flush_batch()?;
    assert_eq!(i64_values(&flushed, 0), &[3, 3]);

    // 2. `AFTER MATCH SKIP TO FIRST A` must error without publishing the match.
    let err_matcher = make_matcher(ResolvedAfterMatchSkip::ToFirst {
        symbol_id: sym_a,
        name: "A".into(),
    })?;
    let mut err_runner = DirectDriverRunner::new(
        &err_matcher,
        &collection,
        &compiled,
        &output,
        16,
        YieldPolicy::Disabled,
    )?;
    let err = err_runner
        .drive(0..5, &memory)
        .err()
        .expect("non-advancing SKIP TO FIRST A must error");
    assert!(
        err.to_string().contains("does not advance"),
        "unexpected error: {err}"
    );
    assert_eq!(
        err_runner.accumulator.len(),
        0,
        "errored match must not be published"
    );
    assert_eq!(
        err_runner.match_number, 1,
        "match number must not advance on skip error"
    );
    Ok(())
}

#[test]
fn closed_direct_driver_enforces_start_anchor_at_partition_start_only() -> Result<()> {
    // Pattern `^ A B`: must match ONLY when partition row 0 starts `A B`,
    // ignoring interior `A B` occurrences later in the same partition.
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Start),
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into()],
    )?);
    let sym_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let sym_b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let mask_a = 1u64 << sym_a.index();
    let mask_b = 1u64 << sym_b.index();
    // Partition 1 (0..4): A B A B -> must emit ONLY 1 match (at row 0).
    // Partition 2 (4..8): B B A B -> row 4 fails start mask -> 0 matches.
    let base_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
        Field::new("__mr_packed_lane", DataType::UInt64, false),
    ]));
    let base_batch = RecordBatch::try_new(
        base_schema,
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![
                true, false, true, false, false, false, true, false,
            ])),
            Arc::new(UInt64Array::from(vec![
                mask_a, mask_b, mask_a, mask_b, mask_b, mask_b, mask_a, mask_b,
            ])),
        ],
    )?;
    let (batch, agg_b, col_b) = add_count_register(base_batch, sym_b);
    let schema = batch.schema();
    let local_b = count_ge_one_physical_expr(schema.as_ref(), &col_b)?;
    let output =
        direct_counts_output(schema.as_ref(), compiled.as_ref(), &[("n", None)])?;
    let matcher = build_direct_matcher(
        DirectMatcherSpec {
            schema,
            pattern,
            compiled: Arc::clone(&compiled),
            programs: vec![
                static_symbol(sym_a),
                incremental_count_symbol(
                    sym_b,
                    local_b,
                    count_ge_one_direct_plan(),
                    true,
                ),
            ],
            agg: agg_b,
            output: Arc::clone(&output),
            packed_lane_col: Some("__mr_packed_lane"),
        },
        |_| {},
        |_| {},
    )?;
    let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
    let mut runner = DirectDriverRunner::new(
        &matcher,
        &collection,
        &compiled,
        &output,
        16,
        YieldPolicy::Disabled,
    )?;

    let o1 = runner.drive(0..4, &memory)?;
    assert!(matches!(o1, ClosedSegmentOutcome::Complete(_)));
    assert_eq!(
        runner.match_number, 2,
        "must emit exactly one match at partition 1 start"
    );

    runner.match_number = 1;
    let o2 = runner.drive(4..8, &memory)?;
    assert!(matches!(o2, ClosedSegmentOutcome::Complete(_)));
    assert_eq!(
        runner.match_number, 1,
        "must emit zero matches when partition 2 start fails ^"
    );
    assert_eq!(runner.accumulator.len(), 1);
    Ok(())
}

#[test]
fn static_rejection_and_required_tail_do_not_allocate_lane_state() -> Result<()> {
    use crate::core::RepetitionQuantifier;
    let sym = |s: &str| Pattern::Symbol(Symbol::Named(s.into()));
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Repetition(
            Box::new(Pattern::Alternation(vec![sym("A"), sym("B")])),
            RepetitionQuantifier::OneOrMore,
        ),
        sym("C"),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into(), "C".into()],
    )?);
    let ids: Vec<_> = (1..=3)
        .map(|i| SymbolId::try_new(i, compiled.num_symbols()).unwrap())
        .collect();
    for (packed, words, handoff, started) in [
        (true, vec![6u64; 8], false, false), // Missing required C: zero candidate starts.
        (true, vec![8, 6, 6, 6, 6, 6, 6, 6], false, false), // C is before every possible start.
        (false, vec![6; 8], false, true), // Reachability rejects without a Lane frontier.
        (false, vec![6; 256], true, false), // Long static failure preserves shared start search.
    ] {
        let rows = words.len();
        let base = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef,
            ),
            (
                "__mr_symbol_a",
                Arc::new(BooleanArray::from(
                    words.iter().map(|w| w & 2 != 0).collect::<Vec<_>>(),
                )),
            ),
            (
                "__mr_symbol_b",
                Arc::new(BooleanArray::from(
                    words.iter().map(|w| w & 4 != 0).collect::<Vec<_>>(),
                )),
            ),
            (
                "__mr_symbol_c",
                Arc::new(BooleanArray::from(
                    words.iter().map(|w| w & 8 != 0).collect::<Vec<_>>(),
                )),
            ),
            ("packed", Arc::new(UInt64Array::from(words))),
        ])?;
        let batch = base;
        let output =
            direct_counts_output(batch.schema().as_ref(), &compiled, &[("n", None)])?;
        let programs = SymbolProgramTable::try_new(
            ids.iter().copied().map(static_symbol).collect(),
            RegisterLayout::empty_compact(0),
        )?;
        let executable = build_test_executable(
            batch.schema(),
            pattern.clone(),
            Arc::clone(&compiled),
            |input| {
                input.symbols.symbol_programs = programs;
                input.output = Arc::clone(&output);
            },
        )?;
        assert!(executable.can_skip_candidate_evaluation);
        let mut matcher = PatternMatcher::from_executable(
            &executable,
            &MatchRecognizeConfig::default(),
        );
        if packed {
            matcher.program.packed_lane_column = Some(batch.schema().index_of("packed")?);
        }
        let metrics = crate::execution::metrics::PatternMetrics::new_stateful(
            &datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new(),
            0,
        );
        matcher.services.metrics = Some(Box::new(metrics.clone()));
        let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
        let mut runner = DirectDriverRunner::new(
            &matcher,
            &collection,
            &compiled,
            &output,
            32,
            YieldPolicy::Disabled,
        )?;
        let mut lane = None;
        let result = runner.driver.drive_segment(
            &(0..rows),
            &mut runner.match_number,
            &mut runner.accumulator,
            &mut lane,
            &memory,
            &mut runner.governor,
            &mut runner.work,
        )?;
        assert!(lane.is_none(), "reject proof must not allocate Lane state");
        if handoff {
            assert!(matches!(
                result,
                ClosedSegmentOutcome::Handoff {
                    row_idx: 0,
                    skip_direct: SkipDirect::StaticFailure(0)
                }
            ));
        } else {
            assert!(matches!(result, ClosedSegmentOutcome::Complete(_)));
        }
        assert_eq!(
            runner.driver.routes.direct, 0,
            "packed={packed}, rows={rows}"
        );
        assert_eq!(runner.match_number, 1);
        // Rejected probes are counted as inline starts; tail proofs have none.
        let mut counters = DirectRouteCounters::default();
        runner.driver.merge_routes_into(&mut counters);
        counters.record_routes(&matcher, matcher.program.base_variant());
        assert_eq!(
            metrics.route_scan_specialized.value() > 0,
            started,
            "packed={packed}, rows={rows}, required={}",
            runner.driver.required_packed_mask
        );
    }
    Ok(())
}

#[test]
fn required_tail_does_not_skip_dynamic_and_guarded_symbols() -> Result<()> {
    use crate::core::RepetitionQuantifier;
    use crate::core::StaticPredicateKind;
    use crate::execution::matching::ResolvedBoolColumn;
    use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
    let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            RepetitionQuantifier::OneOrMore,
        ),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]));
    let compiled = Arc::new(CompiledAutomaton::compile(
        &pattern,
        &["A".into(), "B".into()],
    )?);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
    let base = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef,
        ),
        (
            "guard",
            Arc::new(BooleanArray::from(vec![true, true, false, true, true])),
        ),
        (
            "__mr_symbol_b",
            Arc::new(BooleanArray::from(vec![false, false, true, false, false])),
        ),
        ("packed", Arc::new(UInt64Array::from(vec![2, 2, 4, 2, 2]))),
    ])?;
    let (batch, agg, name) = add_count_register(base, a);
    let output =
        direct_counts_output(batch.schema().as_ref(), &compiled, &[("n", None)])?;
    let local = count_ge_one_physical_expr(batch.schema().as_ref(), &name)?;
    let mut matcher = build_direct_matcher(
        DirectMatcherSpec {
            schema: batch.schema(),
            pattern,
            compiled: Arc::clone(&compiled),
            programs: vec![
                incremental_count_symbol(a, local, count_ge_one_direct_plan(), true),
                static_symbol(b),
            ],
            agg,
            output: Arc::clone(&output),
            packed_lane_col: Some("packed"),
        },
        |input| {
            input.symbols.static_extractions = vec![ResolvedStaticExtraction {
                symbol_id: a,
                column: ResolvedBoolColumn::new_validated(1),
                kind: StaticPredicateKind::BooleanAnd,
                expr_display: "necessary guard".into(),
            }];
        },
        |_| {},
    )?;
    let metrics = crate::execution::metrics::PatternMetrics::new_stateful(
        &datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new(),
        0,
    );
    matcher.services.metrics = Some(Box::new(metrics.clone()));
    let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
    let mut runner = DirectDriverRunner::new(
        &matcher,
        &collection,
        &compiled,
        &output,
        32,
        YieldPolicy::Disabled,
    )?;
    assert_eq!(
        runner.driver.required_packed_mask,
        (1 << a.index()) | (1 << b.index())
    );
    assert!(!matcher.program.can_skip_candidate_evaluation());
    assert!(matches!(
        runner.drive(0..5, &memory)?,
        ClosedSegmentOutcome::Complete(_)
    ));
    assert_eq!(runner.match_number, 2);
    runner
        .driver
        .routes
        .record_routes(&matcher, matcher.program.base_variant());
    assert_eq!(metrics.route_scan_specialized.value(), 3);
    assert_eq!(i64_values(&runner.flush_batch()?, 0), &[3]);
    Ok(())
}

#[test]
fn packed_start_skip_yields_across_multi_batch_boundaries() -> Result<()> {
    use crate::core::RepetitionQuantifier;

    let pattern = NormalizedPattern::Ast(Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::OneOrMore,
    ));
    let compiled = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
    let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();

    let cases: &[(usize, usize, usize, &[usize])] = &[
        (64, 8, 64, &[64, 128, 192, 256, 320, 384, 448]),
        (16, 32, 64, &[64, 128, 192, 256, 320, 384, 448]),
        (64, 8, 128, &[128, 256, 384]),
        (128, 2, 64, &[64, 128, 192]),
    ];

    for &(batch_rows, num_batches, budget, expected_yields) in cases {
        let total_rows = batch_rows * num_batches;
        let batches = (0..num_batches)
            .map(|batch_idx| {
                let start = (batch_idx * batch_rows) as i64;
                Ok(RecordBatch::try_from_iter([
                    (
                        "id",
                        Arc::new(Int64Array::from_iter_values(
                            start..start + batch_rows as i64,
                        )) as ArrayRef,
                    ),
                    (
                        "__mr_symbol_a",
                        Arc::new(BooleanArray::from(vec![false; batch_rows])),
                    ),
                    (
                        "packed",
                        Arc::new(UInt64Array::from(vec![0u64; batch_rows])),
                    ),
                ])?)
            })
            .collect::<Result<Vec<_>>>()?;
        let schema = batches[0].schema();
        let output = direct_counts_output(schema.as_ref(), &compiled, &[("n", None)])?;
        let programs = SymbolProgramTable::try_new(
            vec![static_symbol(a)],
            RegisterLayout::empty_compact(0),
        )?;
        let executable = build_test_executable(
            Arc::clone(&schema),
            pattern.clone(),
            Arc::clone(&compiled),
            |input| {
                input.symbols.symbol_programs = programs;
                input.output = Arc::clone(&output);
            },
        )?;
        let mut matcher = PatternMatcher::from_executable(
            &executable,
            &MatchRecognizeConfig::default(),
        );
        matcher.program.packed_lane_column = Some(2);
        let mut collection = BatchCollection::try_new(batches, schema)?;
        let slots = matcher.bound_input_slots();
        let memory = new_unbounded_state_memory();
        for batch_idx in 0..collection.num_batches() {
            while !collection
                .bind_input_chunk(batch_idx, &slots, &memory, &mut |_| Ok(()))?
            {
            }
        }
        let mut runner = DirectDriverRunner::new(
            &matcher,
            &collection,
            &compiled,
            &output,
            1024,
            YieldPolicy::from_test_budget(budget),
        )?;
        let mut start_row = 0;
        let mut yielded_rows = Vec::new();
        loop {
            let outcome = runner.driver.drive_span(
                DirectSpan {
                    partition_start: 0,
                    start_row,
                    end_row: total_rows,
                    read_end_row: total_rows,
                    final_flush: true,
                    max_next_offset: 0,
                    yield_mid_as_handoff: false,
                },
                &mut runner.match_number,
                &mut runner.accumulator,
                &mut None,
                &memory,
                &mut runner.governor,
                &mut runner.work,
            )?;
            match outcome {
                ClosedSegmentOutcome::Yield(next_row) => {
                    assert!(next_row > start_row && next_row < total_rows);
                    yielded_rows.push(next_row);
                    start_row = next_row;
                    assert!(
                        yielded_rows.len() <= total_rows,
                        "multi-batch packed skip must make progress"
                    );
                }
                ClosedSegmentOutcome::Complete(_) => break,
                _ => {
                    panic!("unexpected handoff or flush while skipping non-starting rows")
                }
            }
        }
        assert_eq!(
            yielded_rows.as_slice(),
            expected_yields,
            "batch_rows={batch_rows}, num_batches={num_batches}, budget={budget}"
        );
        assert_eq!(runner.match_number, 1);
        assert!(runner.accumulator.is_empty());
    }
    Ok(())
}

#[test]
fn post_candidate_yield_completes_finished_partition_immediately() -> Result<()> {
    use crate::core::{EmptyMatchesMode, RepetitionQuantifier, RowsPerMatch};

    #[derive(Clone, Copy)]
    enum Kind {
        Plain,
        Anchored,
        Optional,
    }
    let cases: &[(Kind, &[u64], usize)] = &[
        (Kind::Plain, &[2, 0, 0, 0, 0, 0], 10), // narrowed EOF start_limit (1 < 6)
        (Kind::Anchored, &[2, 2, 2, 2, 2, 2], 7), // ^-anchored start with interior tail
        (Kind::Optional, &[0, 0], 1),           // empty winner on final closed row
    ];
    for &(kind, words, budget) in cases {
        let a_pat = Pattern::Symbol(Symbol::Named("A".into()));
        let pattern = NormalizedPattern::Ast(match kind {
            Kind::Plain => a_pat,
            Kind::Anchored => {
                Pattern::Concat(vec![Pattern::Symbol(Symbol::Start), a_pat])
            }
            Kind::Optional => {
                Pattern::Repetition(Box::new(a_pat), RepetitionQuantifier::AtMostOne)
            }
        });
        let compiled = Arc::new(CompiledAutomaton::compile(&pattern, &["A".into()])?);
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let flags: Vec<bool> = words.iter().map(|&w| w & 2 != 0).collect();
        let batch = RecordBatch::try_from_iter([
            (
                "__mr_symbol_a",
                Arc::new(BooleanArray::from(flags)) as ArrayRef,
            ),
            ("packed", Arc::new(UInt64Array::from(words.to_vec()))),
        ])?;
        let output = match kind {
            Kind::Optional => ExecutableOutputPlan::try_rows(
                batch.schema().as_ref(),
                MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                Arc::from([]),
                RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                compiled.as_ref(),
            )?,
            Kind::Plain | Kind::Anchored => {
                direct_counts_output(batch.schema().as_ref(), &compiled, &[("n", None)])?
            }
        };
        let programs = SymbolProgramTable::try_new(
            vec![static_symbol(a)],
            RegisterLayout::empty_compact(0),
        )?;
        let exec =
            build_test_executable(batch.schema(), pattern, compiled.clone(), |input| {
                input.symbols.symbol_programs = programs;
                input.output = output.clone();
            })?;
        let mut matcher =
            PatternMatcher::from_executable(&exec, &MatchRecognizeConfig::default());
        matcher.program.packed_lane_column = Some(1);
        let (collection, memory) = bind_single_batch_collection(batch, &matcher)?;
        let mut runner = DirectDriverRunner::new(
            &matcher,
            &collection,
            &compiled,
            &output,
            16,
            YieldPolicy::from_test_budget(budget),
        )?;
        if matches!(kind, Kind::Optional) {
            assert_eq!(runner.driver.min_match_rows, 0);
            assert!(matches!(
                runner.drive(0..2, &memory)?,
                ClosedSegmentOutcome::Yield(1)
            ));
            assert_eq!(runner.governor.work_since_yield_for_test(), 0);
            assert!(matches!(
                runner.drive(1..2, &memory)?,
                ClosedSegmentOutcome::Complete(2)
            ));
            assert_eq!((runner.match_number, runner.work), (3, 0));
        } else {
            assert_ne!(runner.driver.required_packed_mask, 0);
            assert_eq!(
                runner.driver.program.requires_partition_start(),
                matches!(kind, Kind::Anchored)
            );
            assert!(matches!(
                runner.drive(0..words.len(), &memory)?,
                ClosedSegmentOutcome::Complete(1)
            ));
            assert_eq!(runner.match_number, 2);
            assert_eq!(i64_values(&runner.flush_batch()?, 0), &[1]);
        }
        assert!(runner.governor.work_since_yield_for_test() >= budget);
    }
    Ok(())
}
