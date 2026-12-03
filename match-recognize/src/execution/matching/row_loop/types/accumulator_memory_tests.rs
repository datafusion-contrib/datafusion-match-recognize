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

use super::ActiveNFAState;
use super::{AccumulatorSet, ActiveThread, PrimitiveValueSet, SharedAccumulatorSet};
use crate::core::AbsoluteRow;
use crate::core::AggregateValue;
use crate::execution::test_support::test_automaton_state_id;
use datafusion::arrow::array::{ArrayRef, Int64Array};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
};
use datafusion::logical_expr::Accumulator;
use datafusion::logical_expr::{Volatility, create_udaf};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, AggregateFunctionExpr};
use datafusion::physical_expr::expressions::Literal;
use datafusion::scalar::ScalarValue;
use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct SizedAccumulator {
    reported_size: Arc<AtomicUsize>,
    value: i64,
}

impl Accumulator for SizedAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let values = values[0].as_any().downcast_ref::<Int64Array>().unwrap();
        self.value += values.iter().flatten().sum::<i64>();
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.value)))
    }

    fn size(&self) -> usize {
        self.reported_size.load(Ordering::SeqCst)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let value = std::mem::take(&mut self.value);
        Ok(vec![ScalarValue::Int64(Some(value))])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.update_batch(states)
    }
}

fn reservation(pool: &Arc<dyn MemoryPool>) -> MemoryReservation {
    MemoryConsumer::new("accumulator-memory-test").register(pool)
}

fn sized_set(
    memory: &MemoryReservation,
    reported_size: Arc<AtomicUsize>,
) -> AccumulatorSet {
    AccumulatorSet::try_new(
        vec![Some(Box::new(SizedAccumulator {
            reported_size,
            value: 1,
        }))],
        memory,
    )
    .unwrap()
}

fn sized_factory(reported_size: Arc<AtomicUsize>) -> Arc<AggregateFunctionExpr> {
    let udaf = Arc::new(create_udaf(
        "sized_test",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(move |_| {
            Ok(Box::new(SizedAccumulator {
                reported_size: Arc::clone(&reported_size),
                value: 0,
            }) as _)
        }),
        Arc::new(vec![DataType::Int64]),
    ));
    Arc::new(
        AggregateExprBuilder::new(
            udaf,
            vec![Arc::new(Literal::new(ScalarValue::Int64(Some(1))))
                as Arc<dyn PhysicalExpr>],
        )
        .alias("sized_test")
        .build()
        .unwrap(),
    )
}

#[test]
fn owned_shared_and_unique_accumulators_transfer_values_and_exact_pool_charges() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = reservation(&pool);
    let reported_size = Arc::new(AtomicUsize::new(64));
    let factory = [sized_factory(Arc::clone(&reported_size))];
    let initial = sized_set(&memory, reported_size);
    let charged = pool.reserved();
    assert!(charged > 0);
    let transferred = SharedAccumulatorSet::Owned(initial)
        .into_owned(&factory, &mut |_| Ok(()))
        .unwrap();
    assert_eq!(pool.reserved(), charged);
    let (shared, fork) = SharedAccumulatorSet::Owned(transferred).fork();
    assert_eq!(pool.reserved(), charged);
    let mut detached = fork.into_owned(&factory, &mut |_| Ok(())).unwrap();
    assert_eq!(pool.reserved(), 2 * charged);
    detached[0]
        .as_mut()
        .unwrap()
        .update_batch(&[Arc::new(Int64Array::from(vec![5]))])
        .unwrap();
    assert_eq!(
        detached[0].as_mut().unwrap().evaluate().unwrap(),
        ScalarValue::Int64(Some(6))
    );
    let mut unique = shared.into_owned(&factory, &mut |_| Ok(())).unwrap();
    assert_eq!(pool.reserved(), 2 * charged);
    assert_eq!(
        unique[0].as_mut().unwrap().evaluate().unwrap(),
        ScalarValue::Int64(Some(1))
    );
    drop(detached);
    assert_eq!(pool.reserved(), charged);
    drop(unique);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn failed_exclusive_detach_restores_shared_accumulators() {
    let memory =
        reservation(&(Arc::new(GreedyMemoryPool::new(4096)) as Arc<dyn MemoryPool>));
    let reported_size = Arc::new(AtomicUsize::new(1));

    let mut source = ActiveThread::new(
        ActiveNFAState {
            state_id: test_automaton_state_id(0),
            path: None,
            match_start_row: AbsoluteRow::ZERO,

            registers: [0; 16],
            deferred_history_fingerprint: 0,
        },
        Some(sized_set(&memory, Arc::clone(&reported_size))),
        None,
        None,
        None,
    );
    let factories = [sized_factory(reported_size)];
    let mut fork = source.clone_fork();
    assert!(
        fork.take_accumulators_exclusive(&factories, &mut |_| Err(
            DataFusionError::Execution("stop".into())
        ))
        .is_err()
    );
    let mut retried = fork
        .take_accumulators_exclusive(&factories, &mut |_| Ok(()))
        .unwrap()
        .unwrap();
    assert_eq!(
        retried[0].as_mut().unwrap().evaluate().unwrap(),
        ScalarValue::Int64(Some(1))
    );
    retried[0]
        .as_mut()
        .unwrap()
        .update_batch(&[Arc::new(Int64Array::from(vec![5]))])
        .unwrap();
    let mut retained = source
        .take_accumulators_exclusive(&factories, &mut |_| Ok(()))
        .unwrap()
        .unwrap();
    assert_eq!(
        retained[0].as_mut().unwrap().evaluate().unwrap(),
        ScalarValue::Int64(Some(1))
    );
}

#[test]
fn denied_reconciliation_drops_unpublished_candidate_without_pool_debt() {
    const CAPACITY: usize = 4096;
    const GROWTH: usize = 512;

    let concrete = Arc::new(GreedyMemoryPool::new(CAPACITY));
    let pool: Arc<dyn MemoryPool> = concrete.clone();
    let memory = reservation(&pool);
    let live = SharedAccumulatorSet::Owned(
        AccumulatorSet::try_new(vec![None], &memory).unwrap(),
    );
    let live_charge = pool.reserved();
    let reported_size = Arc::new(AtomicUsize::new(1));
    let candidate = sized_set(&memory, Arc::clone(&reported_size));
    let candidate_charge = pool.reserved() - live_charge;
    let blocker = reservation(&pool);
    blocker
        .try_grow(CAPACITY - live_charge - candidate_charge - (GROWTH - 1))
        .unwrap();

    reported_size.fetch_add(GROWTH, Ordering::SeqCst);
    let error = candidate
        .try_reconcile_memory()
        .expect_err("the post-update charge must be rejected before publication");
    assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
    assert_eq!(
        pool.reserved(),
        live_charge + candidate_charge + blocker.size()
    );

    drop(candidate);
    assert_eq!(pool.reserved(), live_charge + blocker.size());
    drop(blocker);
    assert_eq!(pool.reserved(), live_charge);
    drop(live);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn primitive_snapshot_admission_and_cow_preserve_values_and_pool_charges() {
    let bytes = 2 * size_of::<AggregateValue>();
    let old_values = [AggregateValue::Int64(1), AggregateValue::Int64(2)];
    let new_values = [AggregateValue::Int64(3), AggregateValue::Int64(4)];
    for capacity in [0, 2 * bytes - 1, 2 * bytes] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(capacity));
        let memory = reservation(&pool);
        let initial = PrimitiveValueSet::try_from_slice(&old_values, &memory);
        if capacity == 0 {
            assert!(matches!(
                initial.unwrap_err(),
                DataFusionError::ResourcesExhausted(_)
            ));
            assert_eq!(pool.reserved(), 0);
            continue;
        }
        let original = initial.unwrap();
        let mut fork = original.clone();
        assert_eq!(pool.reserved(), bytes);
        let updated = fork.try_update_from(&new_values);
        if capacity < 2 * bytes {
            assert!(matches!(
                updated.unwrap_err(),
                DataFusionError::ResourcesExhausted(_)
            ));
            assert_eq!(fork.as_slice(), old_values);
            assert_eq!(pool.reserved(), bytes);
        } else {
            updated.unwrap();
            assert_eq!(fork.as_slice(), new_values);
            assert_eq!(pool.reserved(), 2 * bytes);
        }
        assert_eq!(original.as_slice(), old_values);
        drop(fork);
        assert_eq!(pool.reserved(), bytes);
        drop(original);
        assert_eq!(pool.reserved(), 0);
    }
}
