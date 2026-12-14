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

use super::physical_segmentation_helper::{
    drain_until_input_or_end, gated_test_stream, named, primitive_values, repeated,
    symbol_batch, symbol_schema,
};
use crate::config::MatchRecognizeConfig;
use crate::execution::common::scheduling::SliceControl;
use crate::execution::matching::PatternMatcher;
use crate::execution::matching::build_test_executable;
use crate::execution::matching::partition_scan::PartitionScan;
use crate::execution::metrics::PatternMetrics;
use crate::execution::storage::PendingOutput;
use crate::execution::stream::PhysicalInput;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_plan::SendableRecordBatchStream;
use futures::channel::mpsc::UnboundedSender;
use parking_lot::Mutex;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicUsize;
use std::task::Poll;

use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, NormalizedPattern,
    Pattern, RepetitionQuantifier, RowsPerMatch, SymbolId,
};
use crate::execution::matching::{ExecutableOutputPlan, ResolvedAfterMatchSkip};
use crate::execution::storage::buffer::{PartitionedBuffer, PhysicalHeadEnd};
use crate::nfa::CompiledAutomaton;
use datafusion::arrow::array::{BooleanArray, Int32Array, UInt32Array};
use datafusion::arrow::datatypes::{Int64Type, SchemaRef, UInt32Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::task::Context;

fn make_schema() -> SchemaRef {
    symbol_schema(&["id"], &["A"])
}

fn make_batch(schema: &SchemaRef, ids: Vec<u32>) -> RecordBatch {
    let rows = ids.len();
    let symbols = schema
        .fields()
        .iter()
        .skip(1)
        .map(|field| BooleanArray::from(vec![field.name() == "__mr_symbol_a"; rows]));
    symbol_batch(schema, [UInt32Array::from(ids)], symbols)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::execution) enum Phase {
    RawRetirement,
    Replay,
    ReplayKeys,
    Preparing,
    Scan,
    Retirement,
    Prune,
}

#[derive(Clone, Copy, Debug)]
struct Observation {
    phase: Phase,
    extent: (usize, usize, usize, PhysicalHeadEnd),
    selected: usize,
    history: (usize, usize),
    staged: usize,
    variants: usize,
    presence: usize,
    reserved: usize,
}
#[derive(Clone)]
pub(in crate::execution) struct Observer {
    last: Arc<Mutex<Option<Observation>>>,
    head_events: Arc<Mutex<Vec<String>>>,
    pool: Arc<dyn MemoryPool>,
    until_scan: Arc<Mutex<Option<MemoryReservation>>>,
}

impl Observer {
    pub(in crate::execution) fn record(
        &self,
        phase: Phase,
        extent: (usize, usize, usize, PhysicalHeadEnd),
        scan: &PartitionScan,
        matcher: &PatternMatcher,
        input: &PhysicalInput,
        output: &PendingOutput,
    ) {
        if phase == Phase::Scan {
            // A head-preparation ceiling ends before allocating matcher scratch.
            self.until_scan.lock().take();
        }
        if matches!(phase, Phase::Preparing | Phase::Replay) {
            let (start, origin, end, kind) = extent;
            let verb = if phase == Phase::Replay {
                "replay"
            } else {
                "prepare"
            };
            let from = if origin != start {
                format!(" from {origin}")
            } else {
                String::new()
            };
            let tail = match kind {
                PhysicalHeadEnd::OpenTail => "",
                PhysicalHeadEnd::PartitionBoundary => " (boundary)",
                PhysicalHeadEnd::InputEnd => " (end)",
            };
            self.head_events
                .lock()
                .push(format!("{verb} {start}..{end}{from}{tail}"));
        }
        *self.last.lock() = Some(Observation {
            phase,
            extent,
            selected: input.selected_end,
            history: (
                input.ordered.history.head_index(),
                input.ordered.history.end_index(),
            ),
            staged: output.iter().map(RecordBatch::num_rows).sum(),
            variants: matcher.services.absent_symbol_cache.len(),
            presence: scan.row_presence_reserved_bytes(),
            reserved: self.pool.reserved(),
        });
    }
}

struct TestHarness {
    source: UnboundedSender<Result<RecordBatch>>,
    waits: Arc<AtomicUsize>,
    stream: SendableRecordBatchStream,
    observer: Observer,
    abort: Arc<AtomicBool>,
    pool: Arc<dyn MemoryPool>,
    metrics: PatternMetrics,
}
impl TestHarness {
    fn new(
        pattern: Pattern,
        rows_per_match: RowsPerMatch,
        threshold: usize,
        limit: usize,
    ) -> Self {
        Self::new_with_deferred_history(pattern, rows_per_match, threshold, limit, false)
    }

    fn new_with_deferred_history(
        pattern: Pattern,
        rows_per_match: RowsPerMatch,
        threshold: usize,
        limit: usize,
        has_deferred_history_operations: bool,
    ) -> Self {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let runtime = Arc::new(
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&pool))
                .build()
                .unwrap(),
        );
        let task_context = Arc::new(TaskContext::default().with_runtime(runtime));
        let abort = Arc::new(AtomicBool::new(false));
        let names = pattern.symbol_names().into_iter().collect::<Vec<_>>();
        let schema = symbol_schema(&["id"], &names);
        let sort_keys = vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "id", 0,
        )))];
        let buffer = PartitionedBuffer::new(schema.clone(), sort_keys.clone(), threshold);
        let normalized_pattern = NormalizedPattern::Ast(pattern);
        let automaton =
            Arc::new(CompiledAutomaton::compile(&normalized_pattern, &names).unwrap());
        let metrics_set =
            datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
        let metrics = PatternMetrics::new_stateful(&metrics_set, 0);
        let output_spec = MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec!["A".into()],
        );
        let classifier_id = SymbolId::try_new(1, automaton.num_symbols()).unwrap();
        let executable = Arc::new(
            build_test_executable(
                Arc::clone(&schema),
                normalized_pattern,
                Arc::clone(&automaton),
                |input| {
                    input.replace_output(output_spec, Arc::from([classifier_id]));
                    input.set_rows_per_match(rows_per_match);
                    input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                    input.max_define_lookahead_rows = crate::core::NavigationOffset::ZERO;
                    input.has_deferred_history_operations =
                        has_deferred_history_operations;
                    if matches!(input.output.rows_per_match(), RowsPerMatch::OneRow) {
                        input.output = ExecutableOutputPlan::try_direct_counts(
                            &schema,
                            input.output.spec().clone(),
                            Arc::from([classifier_id]),
                            vec![],
                            &automaton,
                        )
                        .unwrap();
                    }
                },
            )
            .expect("executable should build"),
        );
        let mut config = MatchRecognizeConfig::default();
        config.limits.cancellation_poll_interval = 1;
        let matcher = PatternMatcher::from_executable(executable.as_ref(), &config)
            .with_abort_signal(Arc::clone(&abort));
        let observer = Observer {
            last: Default::default(),
            head_events: Default::default(),
            pool: Arc::clone(&pool),
            until_scan: Default::default(),
        };
        let slice = SliceControl::for_test_budget(NonZeroUsize::new(1).unwrap());
        let (source, waits, stream) = gated_test_stream(
            buffer,
            &sort_keys,
            matcher,
            &executable,
            task_context,
            &metrics,
            100,
            slice,
            Some(observer.clone()),
        )
        .unwrap();
        Self {
            source,
            waits,
            stream,
            observer,
            abort,
            pool,
            metrics,
        }
    }
    fn pop(&mut self) -> Poll<Option<Result<RecordBatch>>> {
        self.stream
            .as_mut()
            .poll_next(&mut Context::from_waker(futures::task::noop_waker_ref()))
    }
    fn send(&self, batch: RecordBatch) {
        self.source.unbounded_send(Ok(batch)).unwrap();
    }
    fn wait(&mut self, mut reached: impl FnMut(Option<Observation>) -> bool) {
        for _ in 0..65_536 {
            match self.pop() {
                Poll::Pending if reached(*self.observer.last.lock()) => return,
                Poll::Pending => {}
                Poll::Ready(other) => {
                    panic!("expected private pending work, got {other:?}")
                }
            }
        }
        panic!(
            "no progress to requested suspension: {:?}",
            self.observer.last.lock()
        );
    }
    fn drain(&mut self, closed: bool) -> Result<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        drain_until_input_or_end(&mut self.stream, &self.waits, closed, &mut batches)?;
        Ok(batches)
    }
    fn phase(&mut self, phase: Phase) {
        self.wait(|o| o.is_some_and(|o| o.phase == phase));
    }
    fn assert_fused(&mut self) {
        for _ in 0..2 {
            assert!(matches!(self.pop(), Poll::Ready(None)));
        }
        assert_eq!(self.pool.reserved(), 0);
        assert!(self.source.is_closed());
    }
}
fn names_pattern() -> Pattern {
    Pattern::Alternation(vec![named("A"), named("B")])
}
fn two_symbol_input(n: u32) -> RecordBatch {
    make_batch(&symbol_schema(&["id"], &["A", "B"]), (0..n).collect())
}
fn ids(batches: &[RecordBatch]) -> Vec<u32> {
    primitive_values::<UInt32Type>(batches, 0)
        .into_iter()
        .map(Option::unwrap)
        .collect()
}
fn numbers(batches: &[RecordBatch]) -> Vec<i64> {
    primitive_values::<Int64Type>(batches, 1)
        .into_iter()
        .map(Option::unwrap)
        .collect()
}

#[test]
fn outward_yields_retain_the_exact_planned_head_until_completion() {
    let mut f = TestHarness::new(
        names_pattern(),
        RowsPerMatch::OneRow,
        usize::MAX,
        usize::MAX,
    );
    // Many closed keys can be published on this head before EOF is observed.
    let b = two_symbol_input(512);
    let weak = Arc::downgrade(b.column(0));
    f.send(b);
    f.source.close_channel();
    f.phase(Phase::Preparing);
    let first = f.observer.last.lock().unwrap();
    assert!(first.selected > 0 && first.selected <= 512);
    assert_eq!(first.extent.0, 0);
    assert_eq!(first.extent.1, 0);
    assert_eq!(first.staged, 0);
    assert!(f.pool.reserved() > 0 && weak.upgrade().is_some());
    f.phase(Phase::Scan);
    let second = f.observer.last.lock().unwrap();
    assert_eq!(second.extent, first.extent);
    assert_eq!(second.history, (0, 512));
    let rows = f.drain(true).unwrap();
    assert_eq!(ids(&rows), (0..512).collect::<Vec<_>>());
    assert_eq!(f.metrics.matches_emitted.value(), 512);
    assert!(f.observer.last.lock().unwrap().variants > 0);
    drop(rows);
    f.assert_fused();
    assert!(weak.upgrade().is_none());
}

#[test]
fn selected_path_storage_is_reused_across_partitions_until_head_retirement() {
    let mut f = TestHarness::new(
        named("A"),
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        usize::MAX,
        usize::MAX,
    );
    let expected = (0..8).flat_map(|id| [id; 4]).collect::<Vec<_>>();
    let before = PatternMatcher::selected_path_allocations_for_test();
    f.send(make_batch(&make_schema(), expected.clone()));
    // The seven closed partitions share a head. The open eighth partition
    // stays buffered below the flush threshold until EOF.
    let mut output = f.drain(false).unwrap();
    assert_eq!(ids(&output), expected[..28]);
    assert_eq!(
        PatternMatcher::selected_path_allocations_for_test(),
        before + 1
    );
    f.source.close_channel();
    output.extend(f.drain(true).unwrap());
    assert_eq!(ids(&output), expected);
    drop(output);
    f.assert_fused();
}

#[test]
fn cancellation_or_drop_at_a_suspended_head_releases_input_and_pool() {
    for phase in [Phase::Preparing, Phase::Scan] {
        for abort in [true, false] {
            let mut f =
                TestHarness::new(names_pattern(), RowsPerMatch::OneRow, 1, usize::MAX);
            let b = two_symbol_input(512);
            let weak = Arc::downgrade(b.column(0));
            let pool = Arc::clone(&f.pool);
            f.send(b);
            f.phase(phase);
            assert!(pool.reserved() > 0 && weak.upgrade().is_some());
            if abort {
                f.abort.store(true, Ordering::Release);
                let error = f.drain(true).unwrap_err();
                assert!(error.to_string().contains("cancelled"), "{error}");
                f.assert_fused();
            } else {
                drop(f);
            }
            assert!(weak.upgrade().is_none());
            assert_eq!(pool.reserved(), 0);
        }
    }
}

fn replay_case(
    phase: Phase,
) -> (
    TestHarness,
    std::sync::Weak<dyn datafusion::arrow::array::Array>,
) {
    let pattern = repeated("A", RepetitionQuantifier::Range(1, 513));
    let mut f = TestHarness::new_with_deferred_history(
        pattern,
        RowsPerMatch::OneRow,
        100,
        usize::MAX,
        true,
    );
    let mut first = None;
    for i in 0..300 {
        let b = make_batch(&make_schema(), vec![1]);
        if i == 0 {
            first = Some(Arc::downgrade(b.column(0)));
        }
        f.send(b);
        if i < 299 {
            assert!(f.drain(false).unwrap().is_empty());
        }
    }
    f.wait(|o| o.is_some_and(|o| o.phase == phase && o.extent.1 == 200));
    let o = f.observer.last.lock().unwrap();
    assert_eq!(o.extent, (0, 200, 300, PhysicalHeadEnd::OpenTail));
    assert_eq!(o.history, (0, 300));
    assert_eq!(o.staged, 0);
    assert_eq!(f.metrics.input_batches.value(), 300);
    (f, first.unwrap())
}

#[test]
fn closing_during_replay_preserves_extent_and_replays_the_empty_final_head() {
    let (mut f, weak) = replay_case(Phase::Replay);
    f.source.close_channel();
    let mut final_replay = false;
    let mut output = Vec::new();
    loop {
        match f.pop() {
            Poll::Ready(Some(batch)) => output.push(batch.unwrap()),
            Poll::Ready(None) => break,
            Poll::Pending => {
                final_replay |= f.observer.last.lock().is_some_and(|o| {
                    o.phase == Phase::Replay
                        && o.extent == (0, 300, 300, PhysicalHeadEnd::InputEnd)
                });
            }
        }
    }
    assert!(final_replay);
    assert_eq!(numbers(&output), [1]);
    drop(output);
    f.assert_fused();
    assert!(weak.upgrade().is_none());
}

#[test]
fn cancelling_key_replay_or_dropping_raw_retirement_keeps_output_private() {
    for phase in [Phase::ReplayKeys, Phase::RawRetirement] {
        let (mut f, weak) = replay_case(phase);
        let pool = Arc::clone(&f.pool);
        assert!(weak.upgrade().is_some() && pool.reserved() > 0);
        if phase == Phase::ReplayKeys {
            f.abort.store(true, Ordering::Release);
            assert!(f.drain(true).unwrap_err().to_string().contains("cancelled"));
            f.assert_fused();
        } else {
            drop(f);
        }
        assert!(weak.upgrade().is_none());
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn input_cleanup_preserves_closing_cancellation_and_output_ownership() {
    for target in [Phase::Retirement, Phase::Prune] {
        let mut f = TestHarness::new(
            Pattern::Concat(vec![
                named("A"),
                Pattern::Repetition(
                    Box::new(named("B")),
                    RepetitionQuantifier::AtMostOne,
                ),
            ]),
            RowsPerMatch::OneRow,
            513,
            usize::MAX,
        );
        let mut weak = None;
        for i in 0..513 {
            let b = make_batch(&symbol_schema(&["id"], &["A", "B"]), vec![1]);
            weak = Some(Arc::downgrade(b.column(0)));
            f.send(b);
            if i < 512 {
                assert!(f.drain(false).unwrap().is_empty());
            }
        }
        let mut published = Vec::new();
        loop {
            match f.pop() {
                Poll::Ready(Some(Ok(batch))) => published.push(batch),
                Poll::Pending
                    if f.observer.last.lock().is_some_and(|o| o.phase == target) =>
                {
                    break;
                }
                Poll::Pending => {}
                other => panic!("head retirement did not suspend: {other:?}"),
            }
        }
        let at = f.observer.last.lock().unwrap();
        assert_eq!(at.extent.2, 513);
        assert_eq!(at.staged, 0);
        assert_eq!(numbers(&published), (1..=512).collect::<Vec<_>>());
        assert!(weak.as_ref().unwrap().upgrade().is_some());
        if target == Phase::Prune {
            f.abort.store(true, Ordering::Release);
            assert!(f.drain(true).unwrap_err().to_string().contains("cancelled"));
        } else {
            f.source.close_channel();
            published.extend(f.drain(true).unwrap());
            assert_eq!(numbers(&published), (1..=513).collect::<Vec<_>>());
        }
        drop(published);
        f.assert_fused();
        assert!(weak.unwrap().upgrade().is_none());
    }
}

#[test]
fn retained_head_metadata_denial_is_failure_atomic_and_releases_memory() {
    let limit = 64 * 1024;
    let mut f = TestHarness::new(named("A"), RowsPerMatch::OneRow, 100, limit);
    let schema = make_schema();
    let b = make_batch(&schema, vec![1; 32]);
    let weak = Arc::downgrade(b.column(0));
    f.send(b);
    assert!(f.drain(false).unwrap().is_empty());
    let blocker = MemoryConsumer::new("head-metadata-limit").register(&f.pool);
    blocker.try_grow(limit - f.pool.reserved()).unwrap();
    f.source.close_channel();
    assert!(matches!(
        f.drain(true),
        Err(DataFusionError::ResourcesExhausted(_))
    ));
    assert!(f.observer.last.lock().is_none());
    assert!(weak.upgrade().is_none());
    assert_eq!(f.pool.reserved(), blocker.size());
    drop(blocker);
    f.assert_fused();
}

#[test]
fn schema_error_releases_presence_and_prevents_retry() {
    let mut f = TestHarness::new(
        named("A"),
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
        100,
        usize::MAX,
    );
    let b = make_batch(&make_schema(), vec![1, 2]);
    let weak = Arc::downgrade(b.column(0));
    f.send(b);
    let rows = f.drain(false).unwrap();
    assert_eq!(ids(&rows), [1]);
    drop(rows);
    assert!(weak.upgrade().is_some());
    assert!(f.observer.last.lock().unwrap().presence > 0);
    let b = RecordBatch::try_from_iter([(
        "wrong",
        Arc::new(Int32Array::from(vec![1])) as datafusion::arrow::array::ArrayRef,
    )])
    .unwrap();
    f.send(b);
    let e = f.drain(true).unwrap_err();
    assert!(matches!(e, DataFusionError::Internal(_)), "{e}");
    assert_eq!(f.metrics.input_batches.value(), 2);
    assert_eq!(f.metrics.input_rows.value(), 3);
    assert!(weak.upgrade().is_none());
    f.assert_fused();
}

#[test]
fn head_discovery_releases_concatenated_keys_before_boolean_preparation() {
    const LIMIT: usize = 1024 * 1024;
    const ROWS: usize = 256;
    let mut f = TestHarness::new(names_pattern(), RowsPerMatch::OneRow, 3 * ROWS, LIMIT);
    let schema = symbol_schema(&["id"], &["A", "B"]);
    for _ in 0..2 {
        f.send(make_batch(&schema, vec![7; ROWS]));
        assert!(f.drain(false).unwrap().is_empty());
    }
    f.source.close_channel();
    let mut selection_peak = f.pool.reserved();
    let prepared = loop {
        assert!(matches!(f.pop(), Poll::Pending));
        selection_peak = selection_peak.max(f.pool.reserved());
        if let Some(o) = *f.observer.last.lock()
            && o.phase == Phase::Preparing
        {
            break o;
        }
    };
    // Per-view head discovery inspects key slices in place without
    // concatenating all buffered partition keys before boolean preparation.
    assert!(
        selection_peak >= prepared.reserved
            && selection_peak < prepared.reserved + 2 * ROWS * size_of::<u32>(),
        "selection_peak={selection_peak}, prepared={}",
        prepared.reserved
    );
    let blocker = MemoryConsumer::new("discovery-limit").register(&f.pool);
    blocker
        .try_grow(LIMIT - (prepared.reserved + 2 * ROWS * size_of::<u32>()))
        .unwrap();
    *f.observer.until_scan.lock() = Some(blocker);
    f.phase(Phase::Scan);
    assert!(f.observer.until_scan.lock().is_none());
    let rows = f.drain(true).unwrap();
    assert_eq!(ids(&rows), vec![7; 2 * ROWS]);
    drop(rows);
    f.assert_fused();
}

#[test]
fn queued_head_cannot_replace_a_suspended_physical_head() {
    let mut f = TestHarness::new(names_pattern(), RowsPerMatch::OneRow, 1, usize::MAX);
    let first = two_symbol_input(256);
    f.send(first);
    f.phase(Phase::Scan);
    let anchor = f.observer.last.lock().unwrap().extent;
    let next = make_batch(&symbol_schema(&["id"], &["A", "B"]), (256..768).collect());
    f.send(next);
    f.source.close_channel();
    // The first result belongs solely to the in-flight head, even though another
    // input with the same schema is already ready throughout its final flush.
    let first = loop {
        match f.pop() {
            Poll::Pending => {
                assert_eq!(f.metrics.input_batches.value(), 1);
                assert_eq!(f.observer.last.lock().unwrap().extent, anchor);
            }
            Poll::Ready(Some(batch)) => break batch.unwrap(),
            Poll::Ready(None) => panic!("closed output missing"),
        }
    };
    assert_eq!(f.metrics.input_batches.value(), 1);
    let mut rows = vec![first];
    rows.extend(f.drain(true).unwrap());
    assert_eq!(ids(&rows), (0..768).collect::<Vec<_>>());
    drop(rows);
    f.assert_fused();
}

#[test]
fn forward_only_open_heads_defer_replay_until_emission_and_release_on_cancel_or_oom() {
    let schema = make_schema();
    let false_a = || {
        symbol_batch(
            &schema,
            [UInt32Array::from(vec![1])],
            [BooleanArray::from(vec![false])],
        )
    };
    let mut transcript = Vec::new();
    for mode in ["complete", "cancel", "oom"] {
        let limit = if mode == "oom" {
            256 * 1024
        } else {
            usize::MAX
        };
        let mut f = TestHarness::new(
            repeated("A", RepetitionQuantifier::Range(1, 513)),
            RowsPerMatch::OneRow,
            100,
            limit,
        );
        let mut first = None;
        for _ in 0..300 {
            let b = make_batch(&schema, vec![1]);
            first.get_or_insert_with(|| Arc::downgrade(b.column(0)));
            f.send(b);
            assert!(f.drain(false).unwrap().is_empty());
        }
        assert_eq!(f.observer.last.lock().unwrap().history, (0, 300));
        assert_eq!(
            (
                f.metrics.replay_batches.value(),
                f.metrics.replay_key_descriptors.value()
            ),
            (0, 0)
        );

        for i in 0..100 {
            f.send(if i == 0 {
                false_a()
            } else {
                make_batch(&schema, vec![1])
            });
        }
        let outcome = if mode == "oom" {
            let reserve = MemoryConsumer::new("forward-replay-limit").register(&f.pool);
            f.wait(|o| o.is_some_and(|o| o.phase == Phase::Scan && o.extent.1 == 300));
            reserve.try_grow(limit - f.pool.reserved()).unwrap();
            f.source.close_channel();
            assert!(matches!(
                f.drain(true),
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(f.pool.reserved(), reserve.size());
            drop(reserve);
            "oom".into()
        } else {
            f.wait(|o| {
                o.is_some_and(|o| {
                    o.phase == Phase::Replay
                        && o.extent == (0, 300, 400, PhysicalHeadEnd::OpenTail)
                })
            });
            assert!(first.as_ref().unwrap().upgrade().is_some());
            if mode == "cancel" {
                f.abort.store(true, Ordering::Release);
                assert!(f.drain(true).unwrap_err().to_string().contains("cancelled"));
                "cancelled".into()
            } else {
                f.source.close_channel();
                let out = f.drain(true).unwrap();
                let nums = numbers(&out);
                drop(out);
                format!("matches={nums:?}")
            }
        };
        let events = f.observer.head_events.lock().clone();
        assert_eq!(
            &events[..4],
            [
                "prepare 0..100",
                "prepare 100..200",
                "prepare 200..300",
                "prepare 300..400"
            ]
        );
        let released = first.unwrap().upgrade().is_none();
        f.assert_fused();
        transcript.push(format!(
            "{mode}: {} => {outcome} (replays={}, released={released})",
            events[4..].join(" -> "),
            f.metrics.replay_batches.value(),
        ));
    }
    assert_eq!(
        transcript.join("\n"),
        "\
complete: replay 0..400 from 300 -> prepare 0..400 from 300 -> replay 301..400 from 400 (end) -> prepare 301..400 from 400 (end) => matches=[1, 2] (replays=2, released=true)
cancel: replay 0..400 from 300 => cancelled (replays=1, released=true)
oom: replay 0..400 from 300 => oom (replays=1, released=true)"
    );
}
