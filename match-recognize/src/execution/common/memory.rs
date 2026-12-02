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

//! Transactional memory-pool accounting for retained state containers.

use datafusion::common::utils::proxy::VecAllocExt;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryPool, UnboundedMemoryPool,
};
use std::mem::size_of;
use std::sync::Arc;

/// Create the unbounded reservation template used by direct/test row-loop callers.
pub(crate) fn new_unbounded_state_memory() -> Arc<MemoryReservation> {
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    Arc::new(MemoryConsumer::new("MatchRowLoopState[direct]").register(&pool))
}

fn resource_error(label: &str, detail: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!(
        "MATCH_RECOGNIZE {label} state storage could not grow: {detail}"
    ))
}

/// Allocate an empty vector and charge its actual capacity to the reservation.
pub(crate) fn reserved_vec<T>(
    capacity: usize,
    memory: &MemoryReservation,
    context: &str,
) -> Result<Vec<T>> {
    let overflow = || {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE {context} size exceeds usize"
        ))
    };
    let before = memory.size();
    let requested = capacity.checked_mul(size_of::<T>()).ok_or_else(overflow)?;
    before.checked_add(requested).ok_or_else(overflow)?;
    memory.try_grow(requested)?;
    let mut result = Vec::new();
    if let Err(error) = result.try_reserve_exact(capacity) {
        drop(result);
        memory.shrink(requested);
        return Err(DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE {context} could not reserve {capacity} slots: {error}"
        )));
    }
    let Some(target) = result
        .capacity()
        .checked_mul(size_of::<T>())
        .and_then(|bytes| before.checked_add(bytes))
    else {
        drop(result);
        memory.shrink(requested);
        return Err(overflow());
    };
    if let Err(error) = memory.try_resize(target) {
        drop(result);
        memory.shrink(requested);
        return Err(error);
    }
    Ok(result)
}

fn next_vec_capacity(
    current_capacity: usize,
    required_len: usize,
    label: &str,
) -> Result<usize> {
    if current_capacity == 0 {
        Ok(required_len)
    } else {
        Ok(current_capacity
            .checked_mul(2)
            .ok_or_else(|| resource_error(label, "capacity growth overflow"))?
            .max(required_len))
    }
}

/// Grow a retained vector in place, charging its capacity to `reservation`.
///
/// Enforces the memory-pool limit before growing the vector. On pool or
/// allocator failure, the vector and reservation are left unchanged.
pub(crate) fn try_reserve_accounted<T>(
    values: &mut Vec<T>,
    reservation: &MemoryReservation,
    additional: usize,
    label: &str,
) -> Result<()> {
    let required_len = values.len().checked_add(additional).ok_or_else(|| {
        resource_error(label, "requested length cannot be represented as usize")
    })?;
    if required_len <= values.capacity() {
        return Ok(());
    }

    let target_capacity = next_vec_capacity(values.capacity(), required_len, label)?;
    let target_bytes = target_capacity.checked_mul(size_of::<T>()).ok_or_else(|| {
        resource_error(label, "capacity byte size cannot be represented as usize")
    })?;
    let previous_bytes = values.allocated_size();
    let delta = target_bytes.saturating_sub(previous_bytes);

    reservation
        .try_grow(delta)
        .map_err(|error| resource_error(label, error))?;

    let reserve_additional = target_capacity.saturating_sub(values.len());
    if let Err(error) = values.try_reserve_exact(reserve_additional) {
        reservation.shrink(delta);
        return Err(resource_error(label, error));
    }

    let actual_delta = values.allocated_size().saturating_sub(previous_bytes);
    if actual_delta > delta {
        reservation.grow(actual_delta - delta);
    } else if delta > actual_delta {
        reservation.shrink(delta - actual_delta);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::GreedyMemoryPool;

    fn reservation(pool: &Arc<dyn MemoryPool>) -> MemoryReservation {
        MemoryConsumer::new("state-growth-test").register(pool)
    }

    #[test]
    fn accounted_growth_preserves_values_or_leaves_denied_state_unchanged() {
        for limit in [0, 4096] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let reservation = reservation(&pool);
            let mut values = Vec::<u64>::new();
            let first = try_reserve_accounted(&mut values, &reservation, 5, "test");
            if limit == 0 {
                assert!(matches!(first, Err(DataFusionError::ResourcesExhausted(_))));
                assert!(values.is_empty());
                assert_eq!(
                    (values.capacity(), reservation.size(), pool.reserved()),
                    (0, 0, 0)
                );
            } else {
                first.unwrap();
                values.extend(0..5);
                let capacity = values.capacity();
                try_reserve_accounted(&mut values, &reservation, 1, "test").unwrap();
                assert!(values.capacity() > capacity);
                assert_eq!(values, [0, 1, 2, 3, 4]);
                assert_eq!(reservation.size(), values.allocated_size());
                assert_eq!(pool.reserved(), reservation.size());
            }
            drop(values);
            drop(reservation);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn allocator_failure_releases_pending_pool_bytes() {
        let concrete = Arc::new(UnboundedMemoryPool::default());
        let pool: Arc<dyn MemoryPool> = concrete.clone();
        let reservation = reservation(&pool);
        let mut values = Vec::<u8>::new();

        let error = try_reserve_accounted(&mut values, &reservation, usize::MAX, "test")
            .expect_err("an impossible Vec capacity must fail");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert!(values.is_empty());
        assert_eq!(values.capacity(), 0);
        assert_eq!(reservation.size(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn accounted_growth_denial_preserves_existing_values_and_reservation() {
        let initial_bytes = 4 * size_of::<u64>();
        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(2 * initial_bytes - 1));
        let reservation = reservation(&pool);
        let mut values = Vec::<u64>::new();
        try_reserve_accounted(&mut values, &reservation, 4, "test").unwrap();
        values.extend([1, 2, 3, 4]);
        let before_capacity = values.capacity();
        assert_eq!(reservation.size(), initial_bytes);

        let error = try_reserve_accounted(&mut values, &reservation, 1, "test")
            .expect_err("the pool cannot admit the doubled capacity");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(values, [1, 2, 3, 4]);
        assert_eq!(values.capacity(), before_capacity);
        assert_eq!(reservation.size(), initial_bytes);
        assert_eq!(pool.reserved(), initial_bytes);
        drop(values);
        drop(reservation);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn reserved_vec_releases_reservation_on_allocator_failure() {
        let concrete = Arc::new(UnboundedMemoryPool::default());
        let pool: Arc<dyn MemoryPool> = concrete.clone();
        let memory = reservation(&pool);
        let before = 64;
        memory.try_grow(before).unwrap();

        let error = reserved_vec::<u8>(usize::MAX - before, &memory, "test")
            .expect_err("an impossible Vec capacity must fail");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(memory.size(), before);
        assert_eq!(pool.reserved(), before);
        drop(memory);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn reserved_vec_rejects_total_overflow_before_growing_reservation() {
        let concrete = Arc::new(UnboundedMemoryPool::default());
        let pool: Arc<dyn MemoryPool> = concrete.clone();
        let memory = reservation(&pool);
        let before = 64;
        memory.try_grow(before).unwrap();

        let error = reserved_vec::<u8>(usize::MAX, &memory, "test")
            .expect_err("before + requested overflow must fail");

        assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(memory.size(), before);
        assert_eq!(pool.reserved(), before);
        drop(memory);
        assert_eq!(pool.reserved(), 0);
    }
}
