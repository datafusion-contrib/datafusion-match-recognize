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

use super::AggregateEngine;
use crate::execution::common::progress::CoarseWorkCounter;
use crate::execution::matching::ResolvedInputColumn;
use crate::execution::matching::program::contracts::PhysicalHybridGuardExpr;
use crate::execution::matching::row_loop::arena::SingleRowArrayArena;
use crate::execution::matching::row_loop::direct_predicate::checked_match_number;
use datafusion::arrow::array::Array;
use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::array::BooleanArray;
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::DataFusionError;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_plan::ColumnarValue;
use datafusion::physical_plan::PhysicalExpr;
use datafusion::scalar::ScalarValue;
use std::sync::Arc;

/// Own the materialized columns' charge through evaluation, including arrays
/// evicted from the arena while the batch still references them.
#[derive(Debug)]
pub(crate) struct PhysicalExprBatch {
    // Field order drops arrays before releasing their reservation.
    batch: RecordBatch,
    memory: MemoryReservation,
}

impl std::ops::Deref for PhysicalExprBatch {
    type Target = RecordBatch;

    fn deref(&self) -> &Self::Target {
        &self.batch
    }
}

impl<'a, 'state> AggregateEngine<'a, 'state> {
    pub(super) fn evaluate_physical_expr<Report>(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        partition_len: usize,
        report_completed_work: &mut Report,
    ) -> Result<Option<bool>>
    where
        Report: FnMut(usize) -> Result<()>,
    {
        let batch =
            self.prepare_physical_expr_batch(partition_len, report_completed_work)?;
        let result = evaluate_prepared_expr(expr, &batch, report_completed_work);
        self.recycle_physical_expr_batch(batch);
        result
    }

    pub(super) fn evaluate_physical_guard(
        &mut self,
        guard: &PhysicalHybridGuardExpr,
        partition_len: usize,
        report_completed_work: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<Option<bool>> {
        // Guard leaves read the same candidate values. Prepare the row only
        // when the guard reaches its first local leaf.
        let mut batch = None;
        let result = guard.evaluate_local(&mut |expr| {
            let batch =
                match batch {
                    Some(ref batch) => batch,
                    None => batch.insert(self.prepare_physical_expr_batch(
                        partition_len,
                        report_completed_work,
                    )?),
                };
            evaluate_prepared_expr(expr, batch, report_completed_work)
        });
        if let Some(batch) = batch {
            self.recycle_physical_expr_batch(batch);
        }
        result
    }

    fn prepare_physical_expr_batch(
        &mut self,
        partition_len: usize,
        report_completed_work: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<PhysicalExprBatch> {
        let bindings = &self.matcher.row_bindings();
        let metadata = CandidateRowValues {
            virtual_input: self.matcher.program.virtual_input.as_deref(),
            match_number_column: bindings.match_number_column,
            match_sequence_column: bindings.match_sequence_column,
            excluded_column: bindings.excluded_column,
            next_match_number: checked_match_number(self.next_match_number)?,
            current_match_sequence_number: self
                .state
                .evaluation
                .current_match_sequence_number,
            current_excluded: self.state.evaluation.current_excluded,
        };

        let collection_row_idx = self.current_collection_row_idx(partition_len)?;
        self.ensure_single_row_batch(collection_row_idx, report_completed_work)?;
        let single_row_batch = self.cached_batch.as_ref().ok_or_else(|| {
            DataFusionError::Internal(
                "MATCH_RECOGNIZE physical predicate has no cached physical row"
                    .to_string(),
            )
        })?;
        build_extended_batch(
            single_row_batch,
            &mut self.state.scratch.scratch_agg_columns,
            &mut self.state.scratch.array_arena,
            &self.state.scratch.scratch_agg_results,
            self.managed_agg_indices,
            metadata,
            report_completed_work,
        )
    }

    fn recycle_physical_expr_batch(&mut self, batch: PhysicalExprBatch) {
        let PhysicalExprBatch { memory, batch } = batch;
        if batch.num_columns() > 0 {
            let (_, mut columns, _) = batch.into_parts();
            columns.clear();
            self.state.scratch.scratch_agg_columns = columns;
        } else {
            drop(batch);
        }
        drop(memory);
    }
}

fn evaluate_prepared_expr(
    expr: &Arc<dyn PhysicalExpr>,
    batch: &RecordBatch,
    report_completed_work: &mut impl FnMut(usize) -> Result<()>,
) -> Result<Option<bool>> {
    let result = expr.evaluate(batch).and_then(normalize_columnar_bool);
    match (result, report_completed_work(1)) {
        (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        (Ok(value), Ok(())) => Ok(value),
    }
}

#[cfg(test)]
mod fallback_tests {
    use super::{AggregateEngine, PhysicalHybridGuardExpr};
    use crate::config::{CancellationPolicy, MatchRecognizeConfig};
    use crate::core::{NormalizedPattern, Pattern, Symbol, SymbolId};
    use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
    use crate::execution::matching::row_loop::aggregate_engine::AggregateEngineState;
    use crate::execution::matching::row_loop::arena::SingleRowArrayArena;
    use crate::execution::matching::row_loop::state::WorkGovernor;
    use crate::execution::matching::static_test_support::CountingBoolExpr;
    use crate::execution::matching::{
        PatternMatcher, add_count_accumulator, build_test_matcher,
        test_symbol_programs_for_automaton,
    };
    use crate::execution::storage::collection::BatchCollection;
    use crate::nfa::CompiledAutomaton;
    use datafusion::arrow::array::{ArrayRef, BooleanArray, Int64Array, UInt32Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::DataFusionError;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use datafusion::physical_plan::PhysicalExpr;
    use datafusion::scalar::ScalarValue;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    fn test_governor(interval: usize, deadline_millis: usize) -> WorkGovernor {
        let mut governor = WorkGovernor::default();
        let policy =
            CancellationPolicy::try_from_configured(interval, deadline_millis).unwrap();
        governor.bind_cancellation_policy(policy).unwrap();
        governor
    }

    fn fallback_case() -> (PatternMatcher, BatchCollection) {
        fallback_case_with_extra_columns(0, vec![1])
    }

    fn fallback_case_with_extra_columns(
        extra_columns: usize,
        ids: Vec<u32>,
    ) -> (PatternMatcher, BatchCollection) {
        let rows = ids.len();
        let mut fields = vec![Field::new("id", DataType::UInt32, false)];
        let mut columns = vec![Arc::new(UInt32Array::from(ids)) as ArrayRef];
        for index in 0..extra_columns {
            fields.push(Field::new(
                format!("padding_{index}"),
                DataType::Int64,
                false,
            ));
            columns.push(Arc::new(Int64Array::from(vec![
                i64::try_from(index).unwrap();
                rows
            ])) as ArrayRef);
        }
        fields.push(Field::new("__mr_symbol_a", DataType::Boolean, false));
        columns.push(Arc::new(BooleanArray::from(vec![true; rows])) as ArrayRef);
        let base = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let normalized_pattern =
            NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".into())));
        let compiled = Arc::new(
            CompiledAutomaton::compile(&normalized_pattern, &["A".into()]).unwrap(),
        );
        let symbol_id = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let (batch, aggregate_program, _) = add_count_accumulator(base, symbol_id);
        let matcher = build_test_matcher(
            batch.schema(),
            normalized_pattern,
            compiled,
            &MatchRecognizeConfig::default(),
            |input| {
                input.aggregate_programs = vec![aggregate_program];
                input.symbols.symbol_programs = test_symbol_programs_for_automaton(
                    input.symbols.automaton.as_ref(),
                    &[],
                    1,
                );
            },
        )
        .unwrap();
        let collection =
            BatchCollection::try_new(vec![batch.clone()], batch.schema()).unwrap();
        (matcher, collection)
    }

    fn fallback_engine<'a, 'state>(
        matcher: &'a PatternMatcher,
        collection: &'a BatchCollection,
        state: &'state mut AggregateEngineState,
    ) -> AggregateEngine<'a, 'state> {
        AggregateEngine::new(
            matcher,
            matcher.program.base_variant(),
            collection,
            &matcher.program.aggregate_hot_tables().columns,
            state,
            0,
            0,
            0,
            1,
        )
    }

    fn prepare_state() -> AggregateEngineState {
        let mut state = AggregateEngineState::default();
        state.scratch.scratch_agg_results = vec![ScalarValue::Int64(Some(1))];
        state
    }

    #[test]
    fn physical_define_rejects_match_number_overflow_before_evaluation() {
        let (matcher, collection) = fallback_case();
        let mut state = prepare_state();
        let mut engine = fallback_engine(&matcher, &collection, &mut state);
        engine.resume_row(0, 0).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let expr: Arc<dyn PhysicalExpr> =
            Arc::new(CountingBoolExpr::returning(Arc::clone(&calls), false));
        engine.next_match_number = i64::MAX as u64;
        assert_eq!(
            engine
                .evaluate_physical_expr(&expr, 1, &mut |_| Ok(()))
                .unwrap(),
            Some(false)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        engine.next_match_number += 1;
        let error = engine
            .evaluate_physical_expr(&expr, 1, &mut |_| Ok(()))
            .unwrap_err();
        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(error.to_string().contains("SQL BIGINT"));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "a rejecting DEFINE must not hide overflow"
        );
    }

    #[test]
    fn wide_fallback_stops_at_slice_or_clone_before_patching_and_evaluation() {
        let (matcher, collection) =
            fallback_case_with_extra_columns(COARSE_WORK_BATCH_SIZE, vec![1]);
        let mut state = prepare_state();
        let mut engine = fallback_engine(&matcher, &collection, &mut state);
        engine.resume_row(0, 0).unwrap();
        let base_columns = collection.batch(0).num_columns();
        assert!(base_columns > COARSE_WORK_BATCH_SIZE);

        let calls = Arc::new(AtomicUsize::new(0));
        let expr: Arc<dyn PhysicalExpr> =
            Arc::new(CountingBoolExpr::returning(Arc::clone(&calls), true));
        let mut governor = test_governor(COARSE_WORK_BATCH_SIZE, 0);

        for (warm_cache, expected_work) in
            [(false, base_columns), (true, COARSE_WORK_BATCH_SIZE)]
        {
            if warm_cache {
                engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
                assert!(engine.cached_batch.is_none());
                engine
                    .ensure_single_row_batch(0, &mut |units| {
                        assert_eq!(units, base_columns);
                        Ok(())
                    })
                    .unwrap();
            }
            let mut cancelled_reports = Vec::new();
            let error = engine
                .evaluate_physical_expr(&expr, 1, &mut |units| {
                    cancelled_reports.push(units);
                    governor.record_completed(units, || true)
                })
                .unwrap_err();

            assert!(error.to_string().contains("cancelled"), "{error}");
            assert_eq!(cancelled_reports, [expected_work]);
            assert_eq!(engine.cached_batch.is_some(), warm_cache);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(engine.state.scratch.scratch_agg_columns.is_empty());
            assert_eq!(engine.state.scratch.array_arena.reserved_bytes(), 0);
        }

        let mut retry_reports = Vec::new();
        assert_eq!(
            engine
                .evaluate_physical_expr(&expr, 1, &mut |units| {
                    retry_reports.push(units);
                    governor.record_completed(units, || false)
                })
                .unwrap(),
            Some(true)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let expected_reports = [
            COARSE_WORK_BATCH_SIZE,
            base_columns - COARSE_WORK_BATCH_SIZE,
            1,
            3 * base_columns,
            1,
        ];
        assert_eq!(retry_reports, expected_reports);
        assert!(engine.state.scratch.scratch_agg_columns.is_empty());
        assert!(engine.state.scratch.scratch_agg_columns.capacity() > 0);

        // The final report polls cancellation after the native expression runs.
        for (fails, expected_error) in
            [(false, "cancelled"), (true, "expression failure")]
        {
            let calls = Arc::new(AtomicUsize::new(0));
            let expr: Arc<dyn PhysicalExpr> = if fails {
                Arc::new(CountingBoolExpr::failing(Arc::clone(&calls)))
            } else {
                Arc::new(CountingBoolExpr::returning(Arc::clone(&calls), true))
            };
            let mut governor = test_governor(expected_reports.iter().sum(), 0);
            let mut reports = Vec::new();
            let error = engine
                .evaluate_physical_expr(&expr, 1, &mut |units| {
                    reports.push(units);
                    governor.record_completed(units, || true)
                })
                .unwrap_err();

            assert!(error.to_string().contains(expected_error), "{error}");
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(reports, expected_reports);
            assert!(engine.state.scratch.scratch_agg_columns.is_empty());
            assert!(engine.state.scratch.scratch_agg_columns.capacity() > 0);
        }
    }

    #[test]
    fn hybrid_guard_prepares_one_batch_for_visited_leaves() {
        use PhysicalHybridGuardExpr as Guard;

        let (matcher, collection) =
            fallback_case_with_extra_columns(COARSE_WORK_BATCH_SIZE, vec![1]);
        let mut state = prepare_state();
        let mut engine = fallback_engine(&matcher, &collection, &mut state);
        engine.resume_row(0, 0).unwrap();
        let base_columns = collection.batch(0).num_columns();
        let calls = Arc::new(AtomicUsize::new(0));
        let skipped_calls = Arc::new(AtomicUsize::new(0));
        let first = Guard::Local(Arc::new(CountingBoolExpr::returning(
            Arc::clone(&calls),
            true,
        )));
        let second = Guard::Local(Arc::new(CountingBoolExpr::returning(
            Arc::clone(&calls),
            false,
        )));
        let skipped = Guard::Local(Arc::new(CountingBoolExpr::failing(Arc::clone(
            &skipped_calls,
        ))));
        let guard = Guard::And(
            Box::new(Guard::And(Box::new(Guard::Unknown), Box::new(first))),
            Box::new(Guard::And(Box::new(second), Box::new(skipped))),
        );
        let mut reports = Vec::new();
        let mut report = |units| {
            reports.push(units);
            Ok(())
        };
        assert_eq!(
            engine
                .evaluate_physical_guard(&Guard::Unknown, 1, &mut report)
                .unwrap(),
            None,
        );
        assert!(engine.cached_batch.is_none());
        assert_eq!(
            engine
                .evaluate_physical_guard(&guard, 1, &mut report)
                .unwrap(),
            Some(false),
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(skipped_calls.load(Ordering::SeqCst), 0);
        assert_eq!(reports.len(), 7);
        assert_eq!(
            reports[..3],
            [
                base_columns,
                COARSE_WORK_BATCH_SIZE,
                base_columns - COARSE_WORK_BATCH_SIZE
            ],
        );
        assert_eq!(reports[3], 1);
        assert_eq!(reports[4..], [3 * base_columns, 1, 1]);
        assert!(engine.state.scratch.scratch_agg_columns.is_empty());
        assert!(engine.state.scratch.scratch_agg_columns.capacity() > 0);
    }

    #[test]
    fn fallback_stop_phases_suppress_expression_and_allow_retry() {
        for deadline in [false, true] {
            let (matcher, collection) = fallback_case();
            let mut state = prepare_state();
            let mut engine = fallback_engine(&matcher, &collection, &mut state);
            engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
            assert!(engine.cached_batch.is_none());
            let base_columns = collection.batch(0).num_columns();
            let validation_work = 3 * base_columns;
            let mut governor = test_governor(
                2 * base_columns + 1 + if deadline { 0 } else { validation_work },
                usize::from(deadline),
            );
            if deadline {
                governor.set_execution_deadline_for_test(
                    Instant::now()
                        .checked_sub(Duration::from_millis(1))
                        .unwrap(),
                );
            }
            let calls = Arc::new(AtomicUsize::new(0));
            let failing_expr: Arc<dyn PhysicalExpr> =
                Arc::new(CountingBoolExpr::failing(Arc::clone(&calls)));
            let mut reports = Vec::new();
            let error = engine
                .evaluate_physical_expr(&failing_expr, 1, &mut |units| {
                    reports.push(units);
                    governor.record_completed(units, || !deadline)
                })
                .unwrap_err();
            assert!(
                error.to_string().contains(if deadline {
                    "deadline exceeded"
                } else {
                    "cancelled"
                }),
                "{error}"
            );
            assert_eq!(
                reports,
                if deadline {
                    vec![base_columns, base_columns, 1]
                } else {
                    vec![base_columns, base_columns, 1, validation_work]
                }
            );
            assert!(engine.cached_batch.is_some());
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(engine.state.scratch.scratch_agg_columns.is_empty());

            // A new governor models a new evaluation after either stop trigger.
            let expr: Arc<dyn PhysicalExpr> =
                Arc::new(CountingBoolExpr::returning(Arc::clone(&calls), true));
            let mut governor = WorkGovernor::default();
            for expected_calls in 1..=2 {
                let mut reports = Vec::new();
                assert_eq!(
                    engine
                        .evaluate_physical_expr(&expr, 1, &mut |units| {
                            reports.push(units);
                            governor.record_completed(units, || false)
                        })
                        .unwrap(),
                    Some(true)
                );
                assert_eq!(reports, vec![base_columns, 1, validation_work, 1]);
                assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
                assert!(engine.state.scratch.scratch_agg_columns.is_empty());
                assert!(engine.state.scratch.scratch_agg_columns.capacity() > 0);
            }
            engine.state.scratch.array_arena.clear();
            assert_eq!(engine.state.scratch.array_arena.reserved_bytes(), 0);
        }
    }

    #[test]
    fn lookup_error_wins_over_due_cancellation_and_clears_scratch() {
        let (matcher, collection) = fallback_case();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
        let reservation =
            MemoryConsumer::new("fallback-owner-pool-error").register(&pool);
        let mut state = AggregateEngineState::default();
        state.scratch.array_arena =
            SingleRowArrayArena::with_reservation(reservation, Default::default());
        state.scratch.scratch_agg_results = vec![ScalarValue::Int64(Some(42))];
        let mut engine = fallback_engine(&matcher, &collection, &mut state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
        assert!(engine.cached_batch.is_none());
        let base_columns = collection.batch(0).num_columns();
        let calls = Arc::new(AtomicUsize::new(0));
        let failing_expr: Arc<dyn PhysicalExpr> =
            Arc::new(CountingBoolExpr::failing(Arc::clone(&calls)));
        let mut governor = test_governor(2 * base_columns + 1, 0);

        let error = engine
            .evaluate_physical_expr(&failing_expr, 1, &mut |units| {
                governor.record_completed(units, || true)
            })
            .unwrap_err();

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(!error.to_string().contains("cancelled"), "{error}");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(engine.state.scratch.scratch_agg_columns.is_empty());
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            governor.progress_epoch_for_observation(),
            u64::try_from(2 * base_columns + 1).unwrap()
        );
    }

    #[test]
    fn recycling_releases_uncached_aggregate_arrays() {
        use crate::execution::matching::row_loop::arena::SingleRowArrayArenaPolicy;

        let (matcher, collection) = fallback_case();
        let managed = &matcher.program.aggregate_hot_tables().columns;
        let index = managed[0].index();
        let mut state = prepare_state();
        state
            .scratch
            .array_arena
            .configure(SingleRowArrayArenaPolicy::try_from_configured(1, 1).unwrap())
            .unwrap();
        state.scratch.scratch_agg_results[0] = ScalarValue::Int64(Some(42));
        let mut engine = fallback_engine(&matcher, &collection, &mut state);
        engine.update_row(0, 1, 0, &mut |_| Ok(())).unwrap();
        {
            let batch = engine
                .prepare_physical_expr_batch(1, &mut |_| Ok(()))
                .unwrap();
            let array = Arc::clone(batch.column(index));
            assert_eq!(
                ScalarValue::try_from_array(&array, 0).unwrap(),
                ScalarValue::Int64(Some(42))
            );
            assert_eq!(Arc::strong_count(&array), 2);
            let weak = Arc::downgrade(&array);
            drop(array);
            engine.recycle_physical_expr_batch(batch);
            assert!(engine.state.scratch.scratch_agg_columns.is_empty());
            assert!(engine.state.scratch.scratch_agg_columns.capacity() > 0);
            assert!(weak.upgrade().is_none());
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CandidateRowValues<'a> {
    pub(crate) virtual_input:
        Option<&'a crate::execution::physical::virtual_input::VirtualInputMapping>,
    pub(crate) match_number_column: Option<ResolvedInputColumn>,
    pub(crate) match_sequence_column: Option<ResolvedInputColumn>,
    pub(crate) excluded_column: Option<ResolvedInputColumn>,
    pub(crate) next_match_number: i64,
    pub(crate) current_match_sequence_number: i64,
    pub(crate) current_excluded: bool,
}

pub(super) fn try_record_batch_validation_work_units(
    column_count: usize,
) -> Result<usize> {
    // Successful Arrow construction makes three top-level visits per column.
    // Malformed input may short-circuit, so the same value is its conservative
    // maximum; work inside Array and DataType methods remains opaque.
    column_count.checked_mul(3).ok_or_else(|| {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE fallback RecordBatch validation work overflowed for {column_count} columns"
        ))
    })
}

/// Build the single-row extended batch used by physical-expression fallback.
pub(crate) fn build_extended_batch(
    single_row_batch: &RecordBatch,
    scratch_agg_columns: &mut Vec<ArrayRef>,
    array_arena: &mut SingleRowArrayArena,
    scratch_agg_results: &[ScalarValue],
    managed_agg_columns: &[ResolvedInputColumn],
    metadata: CandidateRowValues<'_>,
    report_completed_work: &mut impl FnMut(usize) -> Result<()>,
) -> Result<PhysicalExprBatch> {
    let schema = metadata.virtual_input.map_or_else(
        || single_row_batch.schema(),
        |slots| Arc::clone(&slots.fallback_schema),
    );

    // Arena lookups charge actual array sizes after materialization. Keep that
    // charge until the batch is dropped, or scratch is cleared on error.
    let transient = array_arena.memory().new_empty();
    let result = (|| {
        scratch_agg_columns.clear();
        if scratch_agg_columns.capacity() < schema.fields().len() {
            scratch_agg_columns
                .try_reserve_exact(schema.fields().len())
                .map_err(|error| {
                    DataFusionError::ResourcesExhausted(format!(
                        "MATCH_RECOGNIZE could not reserve fallback batch columns: {error}"
                    ))
                })?;
        }

        // Cloning an ArrayRef is cheap but schema width is runtime-sized. Use
        // the shared coarse-work quantum so cancellation can be observed with
        // at most one batch of completed, unreported column clones.
        let mut clone_work = CoarseWorkCounter::new();
        for column in single_row_batch.columns() {
            scratch_agg_columns.push(Arc::clone(column));
            clone_work.complete_one(report_completed_work)?;
        }
        clone_work.finish(report_completed_work)?;
        if let Some(slots) = metadata.virtual_input {
            for literal in &slots.fallback_literals {
                scratch_agg_columns.push(array_arena.get_single_row_array_governed(
                    literal,
                    &transient,
                    report_completed_work,
                )?);
            }
        }

        for (i, val) in scratch_agg_results.iter().enumerate() {
            let column = *managed_agg_columns.get(i).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE managed aggregate binding {i} is missing from the validated program"
                ))
            })?;
            let column = scratch_agg_columns.get_mut(column.index()).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE managed aggregate binding {} is outside the extended batch schema",
                    column.index()
                ))
            })?;
            *column = array_arena.get_single_row_array_governed(
                val,
                &transient,
                report_completed_work,
            )?;
        }

        if let Some(column) = metadata.match_number_column {
            scratch_agg_columns[column.index()] = array_arena
                .get_single_row_array_governed(
                    &ScalarValue::Int64(Some(metadata.next_match_number)),
                    &transient,
                    report_completed_work,
                )?;
        }
        if let Some(column) = metadata.match_sequence_column {
            scratch_agg_columns[column.index()] = array_arena
                .get_single_row_array_governed(
                    &ScalarValue::Int64(Some(metadata.current_match_sequence_number)),
                    &transient,
                    report_completed_work,
                )?;
        }
        if let Some(column) = metadata.excluded_column {
            scratch_agg_columns[column.index()] = array_arena
                .get_single_row_array_governed(
                    &ScalarValue::Boolean(Some(metadata.current_excluded)),
                    &transient,
                    report_completed_work,
                )?;
        }

        let column_count = scratch_agg_columns.len();
        let validation_work = try_record_batch_validation_work_units(column_count);
        let batch_result = RecordBatch::try_new_with_options(
            schema,
            std::mem::take(scratch_agg_columns),
            &RecordBatchOptions::new().with_row_count(Some(single_row_batch.num_rows())),
        );
        let accounting_result = validation_work.and_then(report_completed_work);

        match (batch_result, accounting_result) {
            (Err(error), _) => Err(error.into()),
            (Ok(_), Err(error)) => Err(error),
            (Ok(batch), Ok(())) => Ok(batch),
        }
    })();

    if result.is_err() {
        scratch_agg_columns.clear();
    }
    result.map(|batch| PhysicalExprBatch {
        batch,
        memory: transient,
    })
}

#[cfg(test)]
mod extended_batch_tests {
    use super::{CandidateRowValues, build_extended_batch};
    use crate::config::CancellationPolicy;
    use crate::execution::matching::ResolvedInputColumn;
    use crate::execution::matching::row_loop::arena::SingleRowArrayArena;
    use crate::execution::matching::row_loop::state::WorkGovernor;
    use datafusion::arrow::array::{Array, BooleanArray, Int64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
    use datafusion::common::DataFusionError;
    use datafusion::scalar::ScalarValue;
    use std::sync::Arc;

    fn metadata_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int64, true),
            Field::new("__mr_match_number", DataType::Int64, true),
            Field::new("__mr_match_sequence_number", DataType::Int64, true),
            Field::new("__mr_excluded", DataType::Boolean, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(7)])),
                Arc::new(Int64Array::from(vec![None])),
                Arc::new(Int64Array::from(vec![None])),
                Arc::new(BooleanArray::from(vec![None])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn live_batch_keeps_evicted_and_uncached_columns_charged() {
        use crate::execution::matching::row_loop::arena::SingleRowArrayArenaPolicy;
        use datafusion::execution::memory_pool::{
            GreedyMemoryPool, MemoryConsumer, MemoryPool,
        };

        let base = metadata_batch();
        let values = [ScalarValue::Int64(Some(42)), ScalarValue::Int64(Some(43))];
        let bindings = [
            ResolvedInputColumn::new_validated(1),
            ResolvedInputColumn::new_validated(2),
        ];
        for entries in [0, 1] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(65536));
            let memory = MemoryConsumer::new("live-fallback-columns").register(&pool);
            let policy =
                SingleRowArrayArenaPolicy::try_from_configured(entries, 65536).unwrap();
            let mut arena = SingleRowArrayArena::with_reservation(memory, policy);
            let mut scratch = Vec::new();
            for _ in 0..2 {
                // The second iteration also exercises a hit followed by eviction.
                let batch = build_extended_batch(
                    &base,
                    &mut scratch,
                    &mut arena,
                    &values,
                    &bindings,
                    CandidateRowValues::default(),
                    &mut |_| Ok(()),
                )
                .unwrap();
                let live_bytes = batch.column(1).get_array_memory_size()
                    + batch.column(2).get_array_memory_size();
                assert_eq!(batch.memory.size(), live_bytes);
                assert_eq!(pool.reserved(), arena.reserved_bytes() + live_bytes);
                if entries == 1 {
                    assert!(!arena.contains(&values[0]));
                    assert!(arena.contains(&values[1]));
                }
                drop(batch);
                assert_eq!(pool.reserved(), arena.reserved_bytes());
                // Warm the first column so the next batch hits it before eviction.
                let transient = arena.memory().new_empty();
                let array = arena
                    .get_single_row_array_governed(
                        &values[0],
                        &transient,
                        &mut |_| Ok(()),
                    )
                    .unwrap();
                drop(array);
            }
            arena.clear();
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn build_extended_batch_injects_metadata_columns() {
        let base = metadata_batch();

        let mut scratch_columns = Vec::new();
        let mut arena = SingleRowArrayArena::default();
        let mut reports = Vec::new();
        let extended = build_extended_batch(
            &base,
            &mut scratch_columns,
            &mut arena,
            &[],
            &[],
            CandidateRowValues {
                virtual_input: None,
                match_number_column: Some(ResolvedInputColumn::new_validated(1)),
                match_sequence_column: Some(ResolvedInputColumn::new_validated(2)),
                excluded_column: Some(ResolvedInputColumn::new_validated(3)),
                next_match_number: 11,
                current_match_sequence_number: 3,
                current_excluded: true,
            },
            &mut |units| {
                reports.push(units);
                Ok(())
            },
        )
        .unwrap();

        let match_number = extended
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let match_sequence = extended
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let excluded = extended
            .column(3)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(match_number.is_valid(0));
        assert!(match_sequence.is_valid(0));
        assert!(excluded.is_valid(0));
        assert_eq!(match_number.value(0), 11);
        assert_eq!(match_sequence.value(0), 3);
        assert!(excluded.value(0));
        assert_eq!(reports, vec![4, 1, 1, 1, 12]);
    }

    #[test]
    fn base_columns_are_reported_without_any_patch() {
        let base = metadata_batch();
        let mut scratch_columns = Vec::new();
        let mut arena = SingleRowArrayArena::default();
        let mut reports = Vec::new();

        let extended = build_extended_batch(
            &base,
            &mut scratch_columns,
            &mut arena,
            &[],
            &[],
            CandidateRowValues::default(),
            &mut |units| {
                reports.push(units);
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(reports, vec![base.num_columns(), 3 * base.num_columns()]);
        assert_eq!(*extended, base);
        assert!(scratch_columns.is_empty());
        assert_eq!(arena.reserved_bytes(), 0);
    }

    #[test]
    fn interval_one_cancellation_between_common_patches_stops_the_next_lookup() {
        let base = metadata_batch();
        let mut scratch_columns = Vec::new();
        let mut arena = SingleRowArrayArena::default();
        let mut governor = WorkGovernor::default();
        governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(1, 0).unwrap(),
            )
            .unwrap();
        let mut reports = Vec::new();
        let mut polls = 0;

        let error = build_extended_batch(
            &base,
            &mut scratch_columns,
            &mut arena,
            &[],
            &[],
            CandidateRowValues {
                match_number_column: Some(ResolvedInputColumn::new_validated(1)),
                match_sequence_column: Some(ResolvedInputColumn::new_validated(2)),
                next_match_number: 11,
                current_match_sequence_number: 3,
                ..CandidateRowValues::default()
            },
            &mut |units| {
                reports.push(units);
                governor.record_completed(units, || {
                    polls += 1;
                    polls == 2
                })
            },
        )
        .unwrap_err();

        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(reports, vec![base.num_columns(), 1]);
        assert_eq!(polls, 2);
        assert!(arena.contains(&ScalarValue::Int64(Some(11))));
        assert!(!arena.contains(&ScalarValue::Int64(Some(3))));
        assert!(scratch_columns.is_empty());
    }

    #[test]
    fn malformed_patch_reports_conservative_validation_work_but_arrow_error_wins() {
        let base = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("value", DataType::Int64, true),
                Field::new("patched", DataType::Boolean, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![Some(7)])),
                Arc::new(BooleanArray::from(vec![Some(true)])),
            ],
        )
        .unwrap();
        let column_count = base.num_columns();
        let validation_work = 3 * column_count;
        let mut scratch_columns = Vec::new();
        let mut arena = SingleRowArrayArena::default();
        let mut governor = WorkGovernor::default();
        governor
            .bind_cancellation_policy(
                CancellationPolicy::try_from_configured(
                    column_count + 1 + validation_work,
                    0,
                )
                .unwrap(),
            )
            .unwrap();
        let mut reports = Vec::new();

        let error = build_extended_batch(
            &base,
            &mut scratch_columns,
            &mut arena,
            &[ScalarValue::Boolean(Some(true))],
            &[ResolvedInputColumn::new_validated(0)],
            CandidateRowValues::default(),
            &mut |units| {
                reports.push(units);
                governor.record_completed(units, || true)
            },
        )
        .unwrap_err();

        assert!(matches!(error, DataFusionError::ArrowError(_, _)));
        assert!(
            error
                .to_string()
                .contains("column types must match schema types"),
            "{error}"
        );
        assert!(!error.to_string().contains("cancelled"), "{error}");
        assert_eq!(reports, vec![column_count, 1, validation_work]);
        assert_eq!(
            governor.progress_epoch_for_observation(),
            u64::try_from(column_count + 1 + validation_work).unwrap()
        );
        assert!(scratch_columns.is_empty());
    }

    #[test]
    fn build_extended_batch_injects_managed_scalar_columns() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("row_col", DataType::Int64, true),
            Field::new("__mr_managed_agg_0", DataType::Int64, true),
        ]));
        let base = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(2)])),
                Arc::new(Int64Array::from(vec![None])),
            ],
        )
        .unwrap();

        let mut scratch_columns = Vec::new();
        let mut arena = SingleRowArrayArena::default();
        let extended = build_extended_batch(
            &base,
            &mut scratch_columns,
            &mut arena,
            &[ScalarValue::Int64(Some(42))],
            &[ResolvedInputColumn::new_validated(1)],
            CandidateRowValues::default(),
            &mut |_| Ok(()),
        )
        .unwrap();

        let managed = extended
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert!(managed.is_valid(0));
        assert_eq!(managed.value(0), 42);
        assert!(arena.contains(&ScalarValue::Int64(Some(42))));
    }

    #[test]
    fn build_extended_batch_handles_zero_column_single_row() {
        let schema = Arc::new(Schema::empty());
        let opts = RecordBatchOptions::new().with_row_count(Some(1));
        let base = RecordBatch::try_new_with_options(schema, vec![], &opts).unwrap();
        let (mut cols, mut arena) = (Vec::new(), SingleRowArrayArena::default());
        let (meta, mut nop) = (CandidateRowValues::default(), |_| Ok(()));
        let batch =
            build_extended_batch(&base, &mut cols, &mut arena, &[], &[], meta, &mut nop)
                .unwrap();
        assert_eq!((batch.num_columns(), batch.num_rows()), (0, 1));
    }

    #[cfg(feature = "sql")]
    #[tokio::test]
    async fn zero_column_physical_define_sql() -> datafusion::common::Result<()> {
        let ctx = crate::new_match_recognize_context(
            datafusion::execution::SessionStateBuilder::new().with_default_features(),
        )?;
        let sql = "WITH t(x) AS (VALUES (1), (2), (3))
            SELECT c FROM t MATCH_RECOGNIZE (
                MEASURES COUNT(*) AS c PATTERN (A)
                DEFINE A AS random() >= 0.0
            )";
        let mut counts = Vec::new();
        for b in ctx.sql(sql).await?.collect().await? {
            let col = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            counts.extend(col.iter());
        }
        assert_eq!(counts, [Some(1_i64); 3]);
        Ok(())
    }
}

fn normalize_columnar_bool(result: ColumnarValue) -> Result<Option<bool>> {
    match result {
        ColumnarValue::Scalar(ScalarValue::Boolean(value)) => Ok(value),
        ColumnarValue::Scalar(value) => datafusion::common::internal_err!(
            "MATCH_RECOGNIZE DEFINE expression returned scalar type {:?}, expected Boolean",
            value.data_type()
        ),
        ColumnarValue::Array(a) => {
            let bool_arr = a.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "MATCH_RECOGNIZE DEFINE expression returned array type {:?}, expected Boolean",
                    a.data_type()
                ))
            })?;
            Ok((!bool_arr.is_empty() && bool_arr.is_valid(0)).then(|| bool_arr.value(0)))
        }
    }
}

#[cfg(test)]
mod boolean_tests {
    use super::normalize_columnar_bool;
    use datafusion::arrow::array::{ArrayRef, BooleanArray, Int64Array};
    use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};
    use datafusion::physical_plan::ColumnarValue;
    use datafusion::scalar::ScalarValue;
    use std::sync::Arc;

    #[test]
    fn boolean_normalization_respects_shape_validity_and_output_type() {
        let hidden_true: ArrayRef = Arc::new(BooleanArray::new(
            BooleanBuffer::from(vec![true]),
            Some(NullBuffer::from(vec![false])),
        ));
        for (value, expected) in [
            (
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))),
                Ok(Some(true)),
            ),
            (
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(false))),
                Ok(Some(false)),
            ),
            (ColumnarValue::Scalar(ScalarValue::Boolean(None)), Ok(None)),
            (
                ColumnarValue::Array(Arc::new(BooleanArray::from(vec![Some(true)]))),
                Ok(Some(true)),
            ),
            (
                ColumnarValue::Array(Arc::new(BooleanArray::from(vec![Some(false)]))),
                Ok(Some(false)),
            ),
            (
                ColumnarValue::Array(Arc::new(BooleanArray::from(vec![None]))),
                Ok(None),
            ),
            (ColumnarValue::Array(hidden_true), Ok(None)),
            (
                ColumnarValue::Array(Arc::new(BooleanArray::from(Vec::<bool>::new()))),
                Ok(None),
            ),
            (
                ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
                Err("scalar type"),
            ),
            (
                ColumnarValue::Array(Arc::new(Int64Array::from(vec![1]))),
                Err("array type"),
            ),
        ] {
            let result = normalize_columnar_bool(value);
            match expected {
                Ok(expected) => assert_eq!(result.unwrap(), expected),
                Err(shape) => {
                    let error = result.unwrap_err().to_string();
                    assert!(
                        error.contains(shape) && error.contains("expected Boolean"),
                        "{error}"
                    );
                }
            }
        }
    }
}
