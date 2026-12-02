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

//! TestCases for comparing matching results across physical batch splits.
//!
//! The public stream uses threshold heads for eligible patterns. These tests
//! construct the same production `PartitionDriver` with explicit threshold
//! schedules so every physical split remains directly reproducible. No test
//! calls the row loop directly.

use crate::execution::common::scheduling::SliceControl;
use crate::execution::stream::matcher_stream;
use datafusion::physical_plan::{
    SendableRecordBatchStream, stream::RecordBatchStreamAdapter,
};
use futures::StreamExt;
use futures::channel::mpsc::{UnboundedSender, unbounded};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};

use crate::core::vm::RegisterLayout;
use crate::core::{
    AfterMatchSkip, EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec,
    NavigationOffset, NavigationOffsets, NormalizedPattern, Pattern,
    RepetitionQuantifier, RowsPerMatch, Symbol, SymbolEvalMode, SymbolId,
    symbol_col_name,
};
use datafusion::arrow::array::{ArrayRef, AsArray, BooleanArray, UInt32Array};
use datafusion::arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, Schema, SchemaRef,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{Result, internal_err};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::scalar::ScalarValue;

use super::engine_lifecycle::Observer;
use crate::config::MatchRecognizeConfig;
use crate::execution::deferred::{
    DeferredEvaluatorFactory, DeferredMetadataColumnOwner, DeferredPredicateProgram,
    DeferredSchemaColumnPlan, HistorySource,
};
use crate::execution::matching::path::PathRepresentation;
use crate::execution::matching::program::contracts::{
    AggregateProgram, SymbolProgramTable,
};
use crate::execution::matching::{
    ExecutableMatchProgram, OutputPartitionBindings, PatternMatcher,
    ResolvedAfterMatchSkip, RowOutputHarness, build_test_task_context,
    seal_test_executable, test_executable_input,
    test_symbol_programs_with_vm_for_automaton,
};
use crate::execution::metrics::PatternMetrics;
use crate::execution::storage::buffer::PartitionedBuffer;
use crate::execution::stream::stateful_stream::AwareEngine;
use crate::nfa::CompiledAutomaton;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadFlushPolicy {
    /// Matching waits for end-of-input, even when input arrives in several batches.
    FinalOnly,
    /// Every scheduled non-final head takes the buffer's threshold `EmitAll` route.
    ThresholdEmitAll,
}

/// Input batch boundaries and buffer flushing policy for a test run.
/// Each range between split points is submitted as one batch.
/// Repeated points, including 0 and the end, submit empty batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PhysicalHeadSchedule {
    /// Absolute row positions before which a new physical head begins.
    pub(super) split_points: Vec<usize>,
    pub(super) flush_policy: HeadFlushPolicy,
}

impl PhysicalHeadSchedule {
    pub(super) fn unsplit_oracle() -> Self {
        Self {
            split_points: Vec::new(),
            flush_policy: HeadFlushPolicy::FinalOnly,
        }
    }

    pub(super) fn threshold_emit_all(split_points: Vec<usize>) -> Self {
        Self {
            split_points,
            flush_policy: HeadFlushPolicy::ThresholdEmitAll,
        }
    }

    pub(super) fn final_only_batches(split_points: Vec<usize>) -> Self {
        Self {
            split_points,
            flush_policy: HeadFlushPolicy::FinalOnly,
        }
    }

    /// Enumerate every legal segmentation of `num_rows`, including the
    /// all-single-row schedule. There are `2^(num_rows - 1)` such schedules.
    pub(super) fn every_split_schedule(num_rows: usize) -> Vec<Self> {
        assert!(
            num_rows > 0,
            "the segmentation oracle needs at least one row"
        );
        let boundaries = num_rows - 1;
        (0..(1usize << boundaries))
            .map(|mask| {
                let split_points = (1..num_rows)
                    .filter(|point| mask & (1usize << (point - 1)) != 0)
                    .collect();
                Self::threshold_emit_all(split_points)
            })
            .collect()
    }

    pub(super) fn ranges(&self, num_rows: usize) -> Result<Vec<std::ops::Range<usize>>> {
        let mut previous = 0;
        let mut ranges = Vec::with_capacity(self.split_points.len() + 1);
        for &split in &self.split_points {
            if split < previous || split > num_rows {
                return internal_err!(
                    "invalid physical split point {split} after {previous} for {num_rows} rows"
                );
            }
            ranges.push(previous..split);
            previous = split;
        }
        ranges.push(previous..num_rows);
        Ok(ranges)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PathStorageRoute {
    Compact,
    ArenaForced,
    ArenaRequired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PredicateRoute {
    StaticBooleanColumns,
    Incremental,
    Deferred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RecordedRoute {
    pub(super) flush: HeadFlushPolicy,
    pub(super) path_storage: PathStorageRoute,
    pub(super) predicate: PredicateRoute,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PollFacts {
    pub(super) saw_resumable_pending: bool,
}

impl PollFacts {
    fn merge(&mut self, other: Self) {
        self.saw_resumable_pending |= other.saw_resumable_pending;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PatternMetricSnapshot {
    pub(super) route_path_compact: usize,
    pub(super) route_path_ordinary: usize,
    pub(super) route_scan_generic: usize,
    pub(super) route_scan_specialized: usize,
    pub(super) route_evaluator_accumulator: usize,
    pub(super) route_evaluator_fallback: usize,
    pub(super) input_batches: usize,
    pub(super) matches_emitted: usize,
    pub(super) deferred_requests: usize,
    pub(super) accepted_edges: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ScheduleOutcome {
    pub(super) schedule: PhysicalHeadSchedule,
    pub(super) route: RecordedRoute,
    /// Every output column is retained; only record-batch boundaries disappear.
    pub(super) rows: Vec<Vec<ScalarValue>>,
    pub(super) metrics: PatternMetricSnapshot,
    pub(super) poll_facts: PollFacts,
}

impl ScheduleOutcome {
    pub(super) fn row_ids(&self) -> Vec<u32> {
        self.rows
            .iter()
            .map(|row| match &row[0] {
                ScalarValue::UInt32(Some(value)) => *value,
                other => panic!("expected non-null UInt32 row id, got {other:?}"),
            })
            .collect()
    }

    pub(super) fn match_numbers(&self) -> Vec<i64> {
        self.rows
            .iter()
            .map(|row| match &row[2] {
                ScalarValue::Int64(Some(value)) => *value,
                other => panic!("expected non-null Int64 match number, got {other:?}"),
            })
            .collect()
    }
}

pub(super) fn classified_row(
    row_id: u32,
    classifier: &str,
    match_number: i64,
    sequence_number: i64,
    symbols: &[&str],
) -> Vec<ScalarValue> {
    let mut row = vec![
        ScalarValue::UInt32(Some(row_id)),
        ScalarValue::Utf8(Some(classifier.to_owned())),
        ScalarValue::Int64(Some(match_number)),
        ScalarValue::Int64(Some(sequence_number)),
        ScalarValue::Boolean(Some(false)),
    ];
    row.extend(
        symbols
            .iter()
            .map(|symbol| ScalarValue::Boolean(Some(*symbol == classifier))),
    );
    row
}

pub(super) fn repeated(name: &str, quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Repetition(Box::new(named(name)), quantifier)
}

pub(super) fn named(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.to_owned()))
}

pub(super) fn symbol_schema(prefix: &[&str], symbols: &[impl AsRef<str>]) -> SchemaRef {
    let fields = prefix
        .iter()
        .map(|name| Field::new(*name, DataType::UInt32, false))
        .chain(symbols.iter().map(|name| {
            Field::new(symbol_col_name(name.as_ref()), DataType::Boolean, false)
        }));
    Arc::new(Schema::new(fields.collect::<Vec<_>>()))
}

pub(super) fn symbol_batch(
    schema: &SchemaRef,
    ids: impl IntoIterator<Item = UInt32Array>,
    symbols: impl IntoIterator<Item = BooleanArray>,
) -> RecordBatch {
    let columns = ids
        .into_iter()
        .map(|a| Arc::new(a) as ArrayRef)
        .chain(symbols.into_iter().map(|a| Arc::new(a) as ArrayRef))
        .collect();
    RecordBatch::try_new(schema.clone(), columns).unwrap()
}

pub(super) fn primitive_values<T: ArrowPrimitiveType>(
    batches: &[RecordBatch],
    column: usize,
) -> Vec<Option<T::Native>> {
    batches
        .iter()
        .flat_map(|batch| batch.column(column).as_primitive::<T>().iter())
        .collect()
}

/// Transpose row-wise one-letter symbol sets into test columns.
pub(super) fn static_columns(symbols: &[&str], rows: &[&str]) -> Vec<Vec<bool>> {
    assert!(symbols.iter().all(|symbol| symbol.len() == 1));
    symbols
        .iter()
        .map(|symbol| rows.iter().map(|row| row.contains(symbol)).collect())
        .collect()
}

pub(super) struct PhysicalSegmentationHarness {
    pub(super) schema: SchemaRef,
    pub(super) input: RecordBatch,
    pub(super) normalized_pattern: NormalizedPattern,
    pub(super) automaton: Arc<CompiledAutomaton>,
    pub(super) output: RowOutputHarness,
    pub(super) skip: ResolvedAfterMatchSkip,
    pub(super) match_aware_symbols: Vec<SymbolId>,
    pub(super) config: MatchRecognizeConfig,
    pub(super) yield_policy: crate::config::YieldPolicy,
    pub(super) aggregate_programs: Vec<AggregateProgram>,
    pub(super) symbol_programs: Option<SymbolProgramTable>,
    pub(super) deferred_results: Vec<(SymbolId, Arc<dyn PhysicalExpr>)>,
    pub(super) output_flush_threshold: usize,
    pub(super) force_generic_scan: bool,
}

impl PhysicalSegmentationHarness {
    pub(super) fn new(
        pattern: Pattern,
        symbol_names: &[&str],
        symbol_values: &[Vec<bool>],
    ) -> Self {
        Self::new_with_skip(
            pattern,
            symbol_names,
            symbol_values,
            (AfterMatchSkip::PastLastRow, None),
        )
    }

    pub(super) fn new_with_skip(
        pattern: Pattern,
        symbol_names: &[&str],
        symbol_values: &[Vec<bool>],
        after_match_skip: (AfterMatchSkip, Option<SymbolId>),
    ) -> Self {
        Self::new_with_options(
            pattern,
            symbol_names,
            symbol_values,
            after_match_skip,
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &[],
        )
    }

    pub(super) fn new_with_options(
        pattern: Pattern,
        symbol_names: &[&str],
        symbol_values: &[Vec<bool>],
        after_match_skip: (AfterMatchSkip, Option<SymbolId>),
        rows_per_match: RowsPerMatch,
        deferred_symbols: &[SymbolId],
    ) -> Self {
        let (after_match_skip, skip_target) = after_match_skip;
        assert_eq!(symbol_names.len(), symbol_values.len());
        let num_rows = symbol_values.first().map_or(0, Vec::len);
        assert!(num_rows > 0);
        assert!(symbol_values.iter().all(|values| values.len() == num_rows));

        let schema = symbol_schema(&["partition", "row_id"], symbol_names);
        let input = symbol_batch(
            &schema,
            [
                UInt32Array::from(vec![1; num_rows]),
                UInt32Array::from_iter_values(1..=u32::try_from(num_rows).unwrap()),
            ],
            symbol_values.iter().cloned().map(BooleanArray::from),
        );

        let resolved_skip =
            ResolvedAfterMatchSkip::try_new(&after_match_skip, skip_target).unwrap();
        let normalized_pattern = NormalizedPattern::Ast(pattern);
        let symbol_names = symbol_names
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>();
        let automaton = Arc::new(
            CompiledAutomaton::compile(&normalized_pattern, &symbol_names).unwrap(),
        );
        let output = RowOutputHarness::new(
            MatchRecognizeOutputSpec::new(
                vec![1],
                MatchMetadataColumn::public_output().to_vec(),
                symbol_names,
            ),
            automaton.symbols_iter().map(|(id, _)| id).collect(),
            rows_per_match,
        );
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;

        Self {
            schema,
            input,
            normalized_pattern,
            automaton,
            output,
            skip: resolved_skip,
            match_aware_symbols: deferred_symbols.to_vec(),
            config,
            yield_policy: crate::config::YieldPolicy::from_test_budget(8192),
            aggregate_programs: Vec::new(),
            symbol_programs: None,
            deferred_results: Vec::new(),
            output_flush_threshold: 1,
            force_generic_scan: false,
        }
    }

    pub(super) fn with_forced_generic_scan(mut self) -> Self {
        self.force_generic_scan = true;
        self
    }

    pub(super) fn with_deferred(mut self, symbol_id: SymbolId, accepted: bool) -> Self {
        assert!(self.match_aware_symbols.contains(&symbol_id));
        self.deferred_results.push((
            symbol_id,
            Arc::new(Literal::new(ScalarValue::Boolean(Some(accepted)))),
        ));
        self
    }

    pub(super) fn with_partition_values(mut self, values: Vec<u32>) -> Self {
        assert_eq!(values.len(), self.input.num_rows());
        let mut columns = self.input.columns().to_vec();
        columns[0] = Arc::new(UInt32Array::from(values));
        self.input = RecordBatch::try_new(Arc::clone(&self.schema), columns).unwrap();
        self
    }

    fn prepare(
        &self,
        schedule: &PhysicalHeadSchedule,
    ) -> Result<PreparedPhysicalSchedule> {
        let metrics = PatternMetrics::new_stateful(&ExecutionPlanMetricsSet::new(), 0);
        let symbol_programs = self.symbol_programs.clone().unwrap_or_else(|| {
            test_symbol_programs_with_vm_for_automaton(
                self.automaton.as_ref(),
                &[],
                &self.match_aware_symbols,
                vec![Vec::new(); self.automaton.num_symbols().saturating_sub(1)],
                RegisterLayout::default(),
            )
        });
        let deferred_evaluator_factory = if self.match_aware_symbols.is_empty() {
            None
        } else {
            let mut expressions: Vec<Option<Arc<dyn PhysicalExpr>>> =
                vec![None; self.automaton.num_symbols()];
            for (symbol_id, predicate) in &self.deferred_results {
                expressions[symbol_id.index()] = Some(Arc::clone(predicate));
            }
            let mut history_fields = self
                .schema
                .fields()
                .iter()
                .map(|field| field.as_ref().clone())
                .collect::<Vec<_>>();
            let path_id_index = history_fields.len();
            history_fields
                .push(MatchMetadataColumn::PathId.arrow_field().as_ref().clone());
            let history_schema = Arc::new(Schema::new(history_fields));
            let mut sources = (0..path_id_index)
                .map(HistorySource::Input)
                .collect::<Vec<_>>();
            sources.push(HistorySource::Encoded(
                DeferredMetadataColumnOwner::Metadata(MatchMetadataColumn::PathId),
            ));
            let predicate_schema = Arc::new(Schema::new(vec![Field::new(
                "partition",
                DataType::UInt32,
                false,
            )]));
            Some(Arc::new(DeferredEvaluatorFactory::try_new(
                DeferredSchemaColumnPlan::try_new_history(history_schema, sources)?,
                Vec::new(),
                DeferredPredicateProgram {
                    expressions,
                    schema: predicate_schema,
                    extra_columns: vec![0],
                },
                self.automaton.id_to_symbol(),
            )?))
        };
        let mut executable = test_executable_input(
            Arc::clone(&self.schema),
            self.normalized_pattern.clone(),
            Arc::clone(&self.automaton),
            Vec::new(),
            self.skip.clone(),
        );
        executable.symbols.symbol_programs = symbol_programs;
        executable.aggregate_programs = self.aggregate_programs.clone();
        executable.output = self
            .output
            .clone()
            .try_build(self.schema.as_ref(), self.automaton.as_ref())?;
        executable.deferred_evaluator_factory = deferred_evaluator_factory;
        let program = Arc::new(seal_test_executable(executable)?);
        let symbol_modes = program.symbol_eval_modes();
        let predicate = if symbol_modes.iter().any(|mode| mode.requires_deferred()) {
            PredicateRoute::Deferred
        } else if symbol_modes.iter().any(|mode| mode.uses_incremental()) {
            PredicateRoute::Incremental
        } else if symbol_modes
            .iter()
            .all(|mode| *mode == SymbolEvalMode::Static)
        {
            PredicateRoute::StaticBooleanColumns
        } else {
            return internal_err!(
                "physical segmentation test_case selected an unsupported predicate route"
            );
        };
        let mut matcher = PatternMatcher::from_executable(program.as_ref(), &self.config)
            .with_metrics(&metrics);
        matcher.force_generic_scan_for_test(self.force_generic_scan);
        let task_context = create_task_context();
        let path_representation = matcher.program.base_variant().path_representation();
        let path_storage = match path_representation {
            PathRepresentation::CompactSingle(_)
            | PathRepresentation::CompactPrefixSuffix(_) => PathStorageRoute::Compact,
            PathRepresentation::ArenaForced => PathStorageRoute::ArenaForced,
            PathRepresentation::ArenaRequired => PathStorageRoute::ArenaRequired,
        };
        let partition_keys = vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "partition",
            0,
        )))];
        let buffer = match schedule.flush_policy {
            HeadFlushPolicy::FinalOnly => {
                PartitionedBuffer::new_at_logical_partition_boundaries(
                    Arc::clone(&self.schema),
                    partition_keys.clone(),
                )
            }
            HeadFlushPolicy::ThresholdEmitAll => PartitionedBuffer::new(
                Arc::clone(&self.schema),
                partition_keys.clone(),
                1,
            ),
        };
        let slice = match self.yield_policy {
            crate::config::YieldPolicy::TestBudget(budget) => {
                SliceControl::for_test_budget(budget)
            }
            _ => SliceControl::default(),
        };
        let (source, waits, stream) = gated_test_stream(
            buffer,
            &partition_keys,
            matcher,
            &program,
            task_context,
            &metrics,
            self.output_flush_threshold,
            slice,
            None,
        )?;
        let ranges = schedule.ranges(self.input.num_rows())?;
        let heads = ranges
            .iter()
            .map(|range| self.input.slice(range.start, range.len()))
            .collect();
        Ok(PreparedPhysicalSchedule {
            schedule: schedule.clone(),
            route: RecordedRoute {
                flush: schedule.flush_policy,
                path_storage,
                predicate,
            },
            heads,
            next_head: 0,
            metrics,
            source,
            waits,
            stream,
            output_batches: Vec::new(),
            poll_facts: PollFacts::default(),
        })
    }

    pub(super) fn with_compact_paths(mut self) -> Self {
        self.config.diagnostics.disable_compact_paths = false;
        self
    }

    pub(super) fn with_yield_budget(mut self, yield_budget: usize) -> Self {
        self.yield_policy = crate::config::YieldPolicy::from_test_budget(yield_budget);
        self
    }

    pub(super) fn with_max_prev_offset(mut self, max_prev_offset: usize) -> Self {
        let offsets = self.output.spec.navigation_offsets();
        self.output.spec =
            self.output
                .spec
                .clone()
                .with_navigation_offsets(NavigationOffsets::new(
                    NavigationOffset::try_new(max_prev_offset)
                        .expect("test PREV offset must fit the navigation domain"),
                    offsets.next(),
                ));
        self
    }

    pub(super) fn run_oracle(&self) -> Result<ScheduleOutcome> {
        self.run(&PhysicalHeadSchedule::unsplit_oracle())
    }

    pub(super) fn run(&self, schedule: &PhysicalHeadSchedule) -> Result<ScheduleOutcome> {
        self.run_with_close_timing(schedule, true)
    }

    /// Observe each upstream input wait before the next scheduled batch arrives.
    pub(super) fn run_observing_input_waits(
        &self,
        schedule: &PhysicalHeadSchedule,
        observe: &mut dyn FnMut(usize, &[RecordBatch]) -> Result<()>,
    ) -> Result<ScheduleOutcome> {
        let mut prepared = self.prepare(schedule)?;
        while prepared.next_head < prepared.heads.len() {
            prepared.process_next_head(false)?;
            observe(prepared.next_head, &prepared.output_batches)?;
        }
        prepared.close_and_drain()?;
        prepared.into_outcome()
    }

    pub(super) fn run_until_error(
        &self,
    ) -> Result<(
        datafusion::common::DataFusionError,
        SendableRecordBatchStream,
    )> {
        let mut prepared = self.prepare(&PhysicalHeadSchedule::unsplit_oracle())?;
        let error = prepared
            .execute(true)
            .expect_err("the physical schedule should fail");
        Ok((error, prepared.stream))
    }

    pub(super) fn run_with_empty_final_head(
        &self,
        schedule: &PhysicalHeadSchedule,
    ) -> Result<ScheduleOutcome> {
        self.run_with_close_timing(schedule, false)
    }

    fn run_with_close_timing(
        &self,
        schedule: &PhysicalHeadSchedule,
        close_before_final_head: bool,
    ) -> Result<ScheduleOutcome> {
        let mut prepared = self.prepare(schedule)?;
        prepared.execute(close_before_final_head)?;
        prepared.into_outcome()
    }
}

struct PreparedPhysicalSchedule {
    schedule: PhysicalHeadSchedule,
    route: RecordedRoute,
    heads: Vec<RecordBatch>,
    next_head: usize,
    metrics: PatternMetrics,
    source: UnboundedSender<Result<RecordBatch>>,
    waits: Arc<AtomicUsize>,
    stream: SendableRecordBatchStream,
    output_batches: Vec<RecordBatch>,
    poll_facts: PollFacts,
}

impl PreparedPhysicalSchedule {
    fn execute(&mut self, close_before_final_head: bool) -> Result<()> {
        while self.next_head < self.heads.len() {
            let close_before_head =
                close_before_final_head && self.next_head + 1 == self.heads.len();
            self.process_next_head(close_before_head)?;
        }
        if !close_before_final_head {
            self.close_and_drain()?;
        }
        Ok(())
    }

    fn process_next_head(&mut self, close_before_head: bool) -> Result<()> {
        if self.next_head == 0 {
            self.poll_facts.merge(drain_until_input_or_end(
                &mut self.stream,
                &self.waits,
                false,
                &mut self.output_batches,
            )?);
        }
        let batch = self.heads.get(self.next_head).cloned().ok_or_else(|| {
            datafusion::common::DataFusionError::Internal(
                "physical schedule has no remaining head".to_string(),
            )
        })?;
        if close_before_head && self.next_head + 1 != self.heads.len() {
            return internal_err!(
                "physical schedule can close only before its final head"
            );
        }
        self.source.unbounded_send(Ok(batch)).expect("live input");
        if close_before_head {
            self.source.close_channel();
        }
        self.poll_facts.merge(drain_until_input_or_end(
            &mut self.stream,
            &self.waits,
            close_before_head,
            &mut self.output_batches,
        )?);
        self.next_head += 1;
        Ok(())
    }

    fn close_and_drain(&mut self) -> Result<()> {
        self.source.close_channel();
        self.poll_facts.merge(drain_until_input_or_end(
            &mut self.stream,
            &self.waits,
            true,
            &mut self.output_batches,
        )?);
        Ok(())
    }

    fn into_outcome(self) -> Result<ScheduleOutcome> {
        if self.next_head != self.heads.len() {
            return internal_err!(
                "physical schedule finished before every head was submitted"
            );
        }
        Ok(ScheduleOutcome {
            schedule: self.schedule,
            route: self.route,
            rows: normalize_rows(&self.output_batches)?,
            metrics: PatternMetricSnapshot {
                route_path_compact: self.metrics.route_path_compact.value(),
                route_path_ordinary: self.metrics.route_path_ordinary.value(),
                route_scan_generic: self.metrics.route_scan_generic.value(),
                route_scan_specialized: self.metrics.route_scan_specialized.value(),
                route_evaluator_accumulator: self
                    .metrics
                    .route_evaluator_accumulator
                    .value(),
                route_evaluator_fallback: self.metrics.route_evaluator_fallback.value(),
                input_batches: self.metrics.input_batches.value(),
                matches_emitted: self.metrics.matches_emitted.value(),
                deferred_requests: self.metrics.deferred_requests.value(),
                accepted_edges: self.metrics.accepted_edges.value(),
            },
            poll_facts: self.poll_facts,
        })
    }
}

fn create_task_context() -> Arc<TaskContext> {
    build_test_task_context(
        "physical-segmentation-test",
        "physical-segmentation-session",
    )
}

type GatedStream = (
    UnboundedSender<Result<RecordBatch>>,
    Arc<AtomicUsize>,
    SendableRecordBatchStream,
);

#[expect(
    clippy::too_many_arguments,
    reason = "the fixtures supply their engine configuration and optional lifecycle observer"
)]
pub(super) fn gated_test_stream(
    buffer: PartitionedBuffer,
    keys: &[PhysicalSortExpr],
    matcher: PatternMatcher,
    program: &ExecutableMatchProgram,
    task_context: Arc<TaskContext>,
    metrics: &PatternMetrics,
    flush_threshold: usize,
    slice: SliceControl,
    observer: Option<Observer>,
) -> Result<GatedStream> {
    let schema = buffer.schema();
    let input_batch_size = task_context.session_config().batch_size();
    let bindings = OutputPartitionBindings::try_new(
        &schema,
        program.output_plan(),
        keys.iter().map(|key| key.expr.clone()),
    )?;
    let memory = datafusion::execution::memory_pool::MemoryConsumer::new("test matcher")
        .register(&task_context.runtime_env().memory_pool);
    let mut engine = AwareEngine::try_new(
        buffer,
        matcher,
        program,
        task_context,
        0,
        metrics.clone(),
        bindings,
        flush_threshold,
        slice.clone(),
        1,
        None,
        Arc::new(memory),
    )?;
    engine.observe = observer;
    let (source, waits, input) = gated_input(&schema);
    let stream = matcher_stream(
        engine,
        None,
        slice,
        program.output_schema().clone(),
        metrics.clone(),
        crate::execution::stream::MatchInput::Ordered(input),
        input_batch_size,
    );
    Ok((source, waits, Box::pin(stream)))
}

/// Observe an actual upstream Pending separately from a voluntary matcher yield.
fn gated_input(schema: &SchemaRef) -> GatedStream {
    let (tx, mut rx) = unbounded();
    let waits = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&waits);
    let source = futures::stream::poll_fn(move |cx| {
        let next = rx.poll_next_unpin(cx);
        if next.is_pending() {
            observed.fetch_add(1, Ordering::Relaxed);
        }
        next
    });
    (
        tx,
        waits,
        Box::pin(RecordBatchStreamAdapter::new(Arc::clone(schema), source)),
    )
}

pub(super) fn drain_until_input_or_end(
    stream: &mut SendableRecordBatchStream,
    waits: &AtomicUsize,
    input_closed: bool,
    output: &mut Vec<RecordBatch>,
) -> Result<PollFacts> {
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    let mut facts = PollFacts::default();
    for _ in 0..10_000 {
        let before = waits.load(Ordering::Relaxed);
        match stream.as_mut().poll_next(&mut cx) {
            Poll::Ready(Some(batch)) => output.push(batch?),
            Poll::Ready(None) if input_closed => return Ok(facts),
            Poll::Ready(None) => {
                return internal_err!(
                    "physical stream finished before its scheduled input"
                );
            }
            Poll::Pending if waits.load(Ordering::Relaxed) != before => {
                if input_closed {
                    return internal_err!("closed input returned Pending");
                }
                return Ok(facts);
            }
            Poll::Pending => facts.saw_resumable_pending = true,
        }
    }
    internal_err!("physical schedule exceeded the 10,000-poll progress bound")
}

fn normalize_rows(batches: &[RecordBatch]) -> Result<Vec<Vec<ScalarValue>>> {
    let mut rows = Vec::new();
    for batch in batches {
        for row_idx in 0..batch.num_rows() {
            let row = batch
                .columns()
                .iter()
                .map(|column| ScalarValue::try_from_array(column, row_idx))
                .collect::<Result<Vec<_>>>()?;
            rows.push(row);
        }
    }
    Ok(rows)
}
