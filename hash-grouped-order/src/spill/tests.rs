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
use crate::filter::BooleanColumnsMaskFilter;
use crate::metrics::HashGroupedOrderMetrics;
use datafusion::arrow::array::{
    Array, AsArray, BinaryArray, BooleanArray, DictionaryArray, Int32Array, StringArray,
    StructArray,
};
use datafusion::arrow::buffer::Buffer;
use datafusion::arrow::datatypes::{
    BinaryType, DataType, Field, Int32Type, Schema, Utf8Type,
};
use datafusion::execution::memory_pool::{
    FairSpillPool, GreedyMemoryPool, MemoryConsumer, MemoryPool,
};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

// Observe the actual key/value allocations, not just reservation counters.
// Independent equal dictionaries trigger IPC's retention of an older batch.
fn dictionary_batch(nested: bool, keep: bool) -> Result<(RecordBatch, [Buffer; 2])> {
    let payload = "d".repeat(256 * 1024);
    let dictionary = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0; 4]),
        Arc::new(StringArray::from(vec![payload.as_str()])),
    )?;
    let data = dictionary.to_data();
    let watched = [
        data.buffers()[0].clone(),
        data.child_data()[0].buffers()[1].clone(),
    ];
    let mut column: ArrayRef = Arc::new(dictionary);
    if nested {
        let field = Arc::new(Field::new("dict", column.data_type().clone(), false));
        column = Arc::new(StructArray::from(vec![(field, column)]));
    }
    let batch = RecordBatch::try_from_iter([
        (
            "p",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
        ),
        ("payload", column),
        (
            "keep",
            Arc::new(BooleanArray::from(vec![keep; 4])) as ArrayRef,
        ),
    ])?;
    Ok((batch, watched))
}

#[tokio::test]
async fn dictionary_flush_releases_buffers_before_yield_and_cancel() -> Result<()> {
    for nested in [false, true] {
        for finish in [false, true] {
            let (batch, watched) = dictionary_batch(nested, true)?;
            let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(2 * 1024 * 1024));
            let owner = MemoryConsumer::new("dictionary flush")
                .with_can_spill(true)
                .register(&pool);
            let spill = SpillManager::new(
                TaskContext::default().runtime_env(),
                HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
                batch.schema(),
            );
            let mut writer = SequentialSpillWriter::new(spill.clone(), 8);
            writer.append_batch(batch, &owner)?;
            assert!(owner.size() >= 256 * 1024);
            assert!(watched.iter().all(|buffer| buffer.strong_count() > 1));
            writer.flush_with(None, &owner)?;
            assert!(writer.in_progress.is_none());
            assert!(watched.iter().all(|buffer| buffer.strong_count() == 1));
            assert_eq!(owner.size(), writer.file_bytes);

            // Only file-handle headroom remains: staging another wide
            // dictionary must fail admission and flush it synchronously.
            // Use a separate unspillable consumer so FairSpillPool reduces
            // `owner`'s spillable budget directly.
            let blocker = MemoryConsumer::new("dictionary flush blocker").register(&pool);
            blocker.try_grow(2 * 1024 * 1024 - owner.size() - 64)?;
            let (equal, other) = dictionary_batch(nested, true)?;
            writer.append_batch(equal, &owner)?;
            assert!(pool.reserved() <= 2 * 1024 * 1024);
            drop(blocker);
            tokio::task::yield_now().await;
            assert!(watched.iter().chain(&other).all(|b| b.strong_count() == 1));
            assert_eq!(writer.files.len(), 2);
            if finish {
                let run = writer.finish(&owner)?.unwrap();
                let mut stream = open_spill_file_stream(spill.clone(), run);
                let mut rows = 0;
                while let Some(batch) = stream.next().await {
                    rows += batch?.num_rows();
                }
                drop(stream);
                assert_eq!(rows, 8);
                assert_eq!(owner.size(), 0);
            }
            // Cancellation also releases a staged dictionary, before its
            // reservation is freed by the driver's enclosing scope.
            let (pending, pending_buffers) = dictionary_batch(nested, true)?;
            writer.append_batch(pending, &owner)?;
            assert!(pending_buffers.iter().all(|b| b.strong_count() > 1));
            drop(writer);
            assert!(pending_buffers.iter().all(|b| b.strong_count() == 1));
            owner.free();
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn radix_dictionary_flush_releases_every_bucket_and_cancellation() -> Result<()> {
    for finish in [false, true] {
        let (batch, watched) = dictionary_batch(false, true)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(2 * 1024 * 1024));
        let owner = MemoryConsumer::new("dictionary buckets")
            .with_can_spill(true)
            .register(&pool);
        let spill = SpillManager::new(
            TaskContext::default().runtime_env(),
            HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
            batch.schema(),
        );
        let mut radix = RadixSpillPartitioner::try_new(
            spill.clone(),
            vec![Arc::new(Column::new("p", 0))],
            SpillConfig {
                radix_buckets: 2,
                spill_buffer_rows: 8,
                ..Default::default()
            },
            0,
            &owner,
        )?;
        let candidates: ArrayRef = Arc::new(Int32Array::from_iter_values(0..64));
        let mut hashes = vec![0; 64];
        create_hashes(&[candidates], &radix.random_state, &mut hashes)?;
        let mut keys = [None; 2];
        for (key, hash) in hashes.into_iter().enumerate() {
            keys[((hash >> radix.shift) as usize) & radix.bucket_mask]
                .get_or_insert(key as i32);
        }
        let keys = keys.map(Option::unwrap);
        let mut columns = batch.columns().to_vec();
        columns[0] = Arc::new(Int32Array::from(vec![keys[0], keys[1], keys[0], keys[1]]));
        let schema = batch.schema();
        drop(batch);
        let batch = RecordBatch::try_new(schema, columns)?;
        assert_eq!(radix.append_batch(&batch)?, Some(()));
        assert!(radix.bucket_counts.iter().all(|&rows| rows != 0));
        drop(batch);
        for bucket in &mut radix.buckets {
            bucket.flush_with(None, &owner)?;
            assert!(bucket.in_progress.is_none());
        }
        assert!(watched.iter().all(|buffer| buffer.strong_count() == 1));
        tokio::task::yield_now().await;
        if finish {
            let buckets = radix
                .finish(&owner, CooperativeBudget::default(), &mut Instant::now())
                .await?;
            let mut rows = 0;
            for bucket in buckets {
                let mut stream = open_spill_file_stream(spill.clone(), bucket.file);
                while let Some(batch) = stream.next().await {
                    rows += batch?.num_rows();
                }
            }
            assert_eq!(rows, 4);
        } else {
            drop(radix);
        }
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn deferred_dictionary_filter_releases_old_allocations_at_yield() -> Result<()> {
    for cancel in [false, true] {
        let mut batches = Vec::with_capacity(4);
        let mut watched = Vec::with_capacity(4);
        for i in 0..4 {
            let (batch, buffers) = dictionary_batch(false, i == 3)?;
            // One group spans all four chunks. Each chunk owns a distinct
            // but equal dictionary allocation.
            let mut columns = batch.columns().to_vec();
            columns[0] = Arc::new(Int32Array::from(vec![0; 4]));
            batches.push(RecordBatch::try_new(batch.schema(), columns)?);
            watched.push(buffers);
        }
        let schema = batches[0].schema();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let spill = SpillManager::new(
            TaskContext::default().runtime_env(),
            HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
            Arc::clone(&schema),
        );
        let input = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches.into_iter().map(Ok)),
        ));
        let mut adapter = ExternalSortAdapter::new(
            input,
            vec![Arc::new(Column::new("p", 0))],
            Some(Arc::new(BooleanColumnsMaskFilter::try_new([2])?)),
            4,
            CooperativeBudget {
                rows_per_quantum: 4,
                poll_time_slice: None,
                yield_every_quantum: true,
            },
            spill,
            MemoryConsumer::new("dictionary filter").register(&pool),
        );
        let mut next = Box::pin(adapter.next_grouped_batch());
        assert!(futures::poll!(next.as_mut()).is_pending());
        assert!(futures::poll!(next.as_mut()).is_pending());
        // The first chunk is no longer current/lookahead. IPC must not
        // retain it merely because the second dictionary has equal values.
        assert!(watched[0].iter().all(|buffer| buffer.strong_count() == 1));
        if cancel {
            drop(next);
        } else {
            let mut rows = next.await?.unwrap().batch.num_rows();
            while let Some(batch) = adapter.next_grouped_batch().await? {
                rows += batch.batch.num_rows();
            }
            assert_eq!(rows, 16);
        }
        drop(adapter);
        assert!(watched.iter().flatten().all(|b| b.strong_count() == 1));
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn wide_radix_gathers_flush_when_pool_is_full() -> Result<()> {
    let payload = "x".repeat(256 * 1024);
    let strings = Arc::new(StringArray::from(vec![payload.as_str(); 16]));
    let binary = Arc::new(BinaryArray::from(vec![payload.as_bytes(); 16]));
    let batch = RecordBatch::try_from_iter([
        (
            "p",
            Arc::new(Int32Array::from_iter_values(0..16)) as ArrayRef,
        ),
        ("string", strings as ArrayRef),
        ("binary", binary as ArrayRef),
    ])?;
    let limit = 32 * 1024 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
    let owner = MemoryConsumer::new("wide gather admission")
        .with_can_spill(true)
        .register(&pool);
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
        batch.schema(),
    );
    let mut radix = RadixSpillPartitioner::try_new(
        spill.clone(),
        vec![Arc::new(Column::new("p", 0))],
        SpillConfig {
            radix_buckets: 2,
            spill_buffer_rows: 32,
            ..Default::default()
        },
        0,
        &owner,
    )?;
    assert!(radix.reserve_chunk_scratch(16)?);
    let blocked = limit - owner.size();
    owner.try_grow(blocked)?;
    assert_eq!(radix.append_batch(&batch)?, Some(()));
    assert!(radix.bucket_counts.iter().all(|&rows| rows > 0));
    assert_eq!(pool.reserved(), limit);
    owner.shrink(blocked);
    // Once headroom returns, gathered batches can be staged again.
    assert_eq!(radix.append_batch(&batch)?, Some(()));
    let buckets = radix
        .finish(&owner, CooperativeBudget::default(), &mut Instant::now())
        .await?;
    let mut ids = Vec::new();
    for bucket in buckets {
        let mut stream = open_spill_file_stream(spill.clone(), bucket.file);
        while let Some(batch) = stream.next().await {
            let batch = batch?;
            ids.extend_from_slice(batch.column(0).as_primitive::<Int32Type>().values());
            assert!(
                batch
                    .column(1)
                    .as_bytes::<Utf8Type>()
                    .iter()
                    .all(|value| value == Some(payload.as_str()))
            );
            assert!(
                batch
                    .column(2)
                    .as_bytes::<BinaryType>()
                    .iter()
                    .all(|value| value == Some(payload.as_bytes()))
            );
        }
    }
    ids.sort_unstable();
    let expected: Vec<_> = (0..16).flat_map(|id| [id, id]).collect();
    assert_eq!(ids, expected);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn radix_batch_row_count_fits_u32() -> Result<()> {
    let limit = u32::MAX as usize;
    validate_batch_row_count(limit)?;
    if let Some(oversized) = limit.checked_add(1) {
        assert!(matches!(
            validate_batch_row_count(oversized),
            Err(datafusion::common::DataFusionError::Internal(_))
        ));
    }
    Ok(())
}

#[test]
fn radix_bucket_storage_requires_pool_admission() {
    let num_buckets = 4096;
    let limit = num_buckets * size_of::<Vec<u32>>();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let owner = MemoryConsumer::new("radix construction test").register(&pool);
    let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        metrics.spill,
        Arc::new(Schema::empty()),
    );
    let result = RadixSpillPartitioner::try_new(
        spill,
        vec![],
        SpillConfig {
            radix_buckets: num_buckets,
            ..Default::default()
        },
        0,
        &owner,
    );
    assert!(matches!(
        result,
        Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
    ));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn radix_split_reuses_indices_without_extra_headroom() -> Result<()> {
    let batch = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int32Array::from_iter_values(0..32)) as ArrayRef,
    )])?;
    let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        metrics.spill,
        batch.schema(),
    );
    let limit = 16 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let owner = MemoryConsumer::new("radix split test").register(&pool);
    let new_partitioner = || {
        RadixSpillPartitioner::try_new(
            spill.clone(),
            vec![Arc::new(Column::new("id", 0))],
            SpillConfig {
                radix_buckets: 2,
                spill_buffer_rows: 32,
                ..Default::default()
            },
            0,
            &owner,
        )
    };

    let mut radix = new_partitioner()?;
    assert!(radix.reserve_chunk_scratch(32)?);
    let retained = radix.scratch_bytes;
    let input_bytes = limit - pool.reserved();
    owner.try_grow(input_bytes)?;
    assert_eq!(pool.reserved(), limit);
    assert_eq!(radix.append_batch(&batch)?, Some(()));
    assert!(radix.bucket_counts.iter().all(|&count| count > 0));
    assert!(radix.buckets.iter().all(|b| b.staged.is_empty()));
    let indices_ptr = radix.row_indices.as_ptr();
    let expected: Vec<Vec<u32>> = (0..radix.buckets.len())
        .map(|b| {
            let start = radix.bucket_offsets[b] as usize;
            let end = radix.bucket_offsets[b + 1] as usize;
            radix.row_indices[start..end].to_vec()
        })
        .collect();
    assert_eq!(radix.append_batch(&batch)?, Some(()));
    assert_eq!(radix.row_indices.as_ptr(), indices_ptr);
    assert_eq!(radix.scratch_bytes, retained);
    assert_eq!(pool.reserved(), limit);
    let buckets = radix
        .finish(&owner, CooperativeBudget::default(), &mut Instant::now())
        .await?;
    assert_eq!(pool.reserved(), input_bytes);
    assert_eq!(buckets.len(), expected.len());
    for (bucket, expected) in buckets.into_iter().zip(expected) {
        let mut stream = open_spill_file_stream(spill.clone(), bucket.file);
        let mut rows = Vec::new();
        while let Some(part) = stream.next().await {
            let part = part?;
            let ids = part
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            rows.extend(ids.values().iter().map(|&id| id as u32));
        }
        assert_eq!(rows, expected.repeat(2));
    }
    owner.free();

    // Less than one row of scratch must return an admission denial before
    // any bucket writes, allowing the caller to use sequential spilling.
    let mut radix = new_partitioner()?;
    let fixed = radix.scratch_bytes;
    let headroom = size_of::<u64>() + size_of::<u32>() - 1;
    owner.try_grow(limit - fixed - headroom)?;
    assert_eq!(radix.append_batch(&batch)?, None);
    assert_eq!(radix.scratch_bytes, fixed);
    assert!(
        radix
            .buckets
            .iter()
            .all(|b| b.staged.is_empty() && b.in_progress.is_none())
    );
    drop(radix);
    assert_eq!(pool.reserved(), limit - fixed - headroom);
    owner.free();
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn radix_flush_recovers_fair_pool_headroom() -> Result<()> {
    let batch = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int32Array::from_iter_values(0..32)) as ArrayRef,
    )])?;
    let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        metrics.spill,
        batch.schema(),
    );
    let limit = 64 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
    let owner = MemoryConsumer::new("staged radix split")
        .with_can_spill(true)
        .register(&pool);
    let mut radix = RadixSpillPartitioner::try_new(
        spill,
        vec![Arc::new(Column::new("id", 0))],
        SpillConfig {
            radix_buckets: 2,
            spill_buffer_rows: 64,
            ..Default::default()
        },
        0,
        &owner,
    )?;
    assert_eq!(radix.append_batch(&batch)?, Some(()));
    assert!(radix.buckets.iter().all(|b| b.staged.len() == 1));
    let staged: usize = radix.buckets.iter().map(|b| b.staged_bytes).sum();
    let scratch = radix.scratch_bytes;
    let input_bytes = limit - pool.reserved();
    owner.try_grow(input_bytes)?;
    assert_eq!(pool.reserved(), limit);

    // The first admission fails. Flushing the buckets shrinks this same
    // reservation, so the second admission recovers the full requested chunk.
    assert!(radix.reserve_chunk_scratch(64)?);
    assert!(
        radix
            .buckets
            .iter()
            .all(|b| b.staged.is_empty() && b.staged_bytes == 0)
    );
    assert!(radix.buckets.iter().all(|b| b.in_progress.is_some()));
    assert_eq!(
        pool.reserved(),
        limit - staged + radix.scratch_bytes - scratch
    );
    assert!(pool.reserved() <= limit);
    drop(radix);
    assert_eq!(pool.reserved(), input_bytes);
    owner.free();
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn radix_wide_buckets_share_one_fair_pool_reservation() -> Result<()> {
    let num_buckets = 32;
    let limit = 64 * 1024;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        metrics.spill,
        Arc::clone(&schema),
    );
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
    let owner = MemoryConsumer::new("wide radix buckets")
        .with_can_spill(true)
        .register(&pool);
    // Exercise both finishing and cancellation with staged buckets present.
    for finish in [false, true] {
        let input_bytes = 8 * 1024;
        owner.try_grow(input_bytes)?;
        let mut radix = RadixSpillPartitioner::try_new(
            spill.clone(),
            vec![Arc::new(Column::new("id", 0))],
            SpillConfig {
                radix_buckets: num_buckets,
                spill_buffer_rows: 64,
                ..Default::default()
            },
            0,
            &owner,
        )?;
        // Select one distinct key per bucket so every bucket retains a wide
        // row under the old sibling-reservation implementation.
        let candidates: ArrayRef = Arc::new(Int32Array::from_iter_values(0..4096));
        let mut hashes = vec![0; 4096];
        create_hashes(&[candidates], &radix.random_state, &mut hashes)?;
        let mut keys = vec![None; num_buckets];
        for (key, hash) in hashes.into_iter().enumerate() {
            let bucket = ((hash >> radix.shift) as usize) & radix.bucket_mask;
            keys[bucket].get_or_insert(key as i32);
        }
        let keys: Vec<i32> = keys.into_iter().map(Option::unwrap).collect();
        let payload = "x".repeat(8 * 1024);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(keys.clone())),
                Arc::new(StringArray::from(vec![payload.as_str(); num_buckets])),
            ],
        )?;
        for _ in 0..3 {
            assert_eq!(radix.append_batch(&batch)?, Some(()));
            let staged: usize = radix.buckets.iter().map(|b| b.staged_bytes).sum();
            assert_eq!(pool.reserved(), input_bytes + radix.scratch_bytes + staged);
            assert!(pool.reserved() <= limit);
        }
        assert!(radix.buckets.iter().any(|b| !b.staged.is_empty()));
        assert!(radix.buckets.iter().any(|b| b.in_progress.is_some()));
        if finish {
            let buckets = radix
                .finish(&owner, CooperativeBudget::default(), &mut Instant::now())
                .await?;
            assert_eq!(buckets.len(), num_buckets);
            for (bucket, key) in buckets.into_iter().zip(keys) {
                let mut stream = open_spill_file_stream(spill.clone(), bucket.file);
                let mut rows = 0;
                while let Some(batch) = stream.next().await {
                    let batch = batch?;
                    let ids = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap();
                    let payloads = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap();
                    for row in 0..batch.num_rows() {
                        assert_eq!(ids.value(row), key);
                        assert_eq!(payloads.value(row), payload);
                    }
                    rows += batch.num_rows();
                }
                assert_eq!(rows, 3);
            }
        } else {
            drop(radix);
        }
        assert_eq!(pool.reserved(), input_bytes);
        owner.free();
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn radix_spill_creation_failure_preserves_staged_rows_and_is_fatal() -> Result<()> {
    use datafusion::execution::disk_manager::{DiskManager, DiskManagerMode};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;

    let batch = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int32Array::from_iter_values(0..32)) as ArrayRef,
    )])?;
    let runtime = RuntimeEnvBuilder::new()
        .with_disk_manager_builder(
            DiskManager::builder().with_mode(DiskManagerMode::Disabled),
        )
        .build_arc()?;
    let spill = SpillManager::new(
        runtime,
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
        batch.schema(),
    );
    let limit = 64 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
    let owner = MemoryConsumer::new("failed radix flush")
        .with_can_spill(true)
        .register(&pool);
    let mut radix = RadixSpillPartitioner::try_new(
        spill,
        vec![Arc::new(Column::new("id", 0))],
        SpillConfig {
            radix_buckets: 2,
            spill_buffer_rows: 64,
            ..Default::default()
        },
        0,
        &owner,
    )?;
    assert_eq!(radix.append_batch(&batch)?, Some(()));
    let staged: Vec<_> = radix.buckets.iter().map(|b| b.staged.clone()).collect();
    assert!(staged.iter().all(|b| !b.is_empty()));
    let input_bytes = limit - pool.reserved();
    owner.try_grow(input_bytes)?;
    // Admission failure triggers flushing. A ResourcesExhausted from file
    // creation must escape as an error, never become a smaller-chunk retry.
    let error = radix.reserve_chunk_scratch(64).unwrap_err();
    assert!(crate::engine::is_resources_exhausted(&error));
    assert_eq!(pool.reserved(), limit);
    for (bucket, expected) in radix.buckets.iter().zip(staged) {
        assert_eq!(bucket.staged, expected);
        assert_eq!(
            bucket.staged_rows,
            expected.iter().map(RecordBatch::num_rows).sum::<usize>()
        );
        assert!(bucket.staged_bytes > 0);
        assert!(bucket.in_progress.is_none());
    }
    drop(radix);
    assert_eq!(pool.reserved(), input_bytes);
    owner.free();
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn spill_staging_charges_shared_input_and_flushes_forward_under_denial()
-> Result<()> {
    use crate::config::{GroupEmitOrder, InputOrderHint};
    use crate::engine::{InMemoryGroupedEngine, IngestOutcome};
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from_iter_values(0..100))],
    )?;
    let limit = 256 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let owner = MemoryConsumer::new("spill handoff").register(&pool);
    let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        metrics.spill.clone(),
        Arc::clone(&schema),
    );
    let mut engine = InMemoryGroupedEngine::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Column::new("id", 0))],
        vec![SortOptions::default()],
        vec![],
        GroupEmitOrder::Unordered,
        InputOrderHint::Unsorted,
        None,
        None,
        metrics,
        owner.new_empty(),
    )?;
    assert!(matches!(
        engine.ingest_batch(batch)?,
        IngestOutcome::Accepted
    ));
    let buffered = engine.take_spill_input()?;
    let buffered_bytes = buffered.memory.size();
    drop(engine);
    assert_eq!(pool.reserved(), buffered.memory.size());
    assert!(buffered.memory.size() >= 100 * size_of::<i32>());
    let mut writer = SequentialSpillWriter::new(spill.clone(), 1000);
    writer.append_batch(buffered.batches[0].slice(0, 50), &buffered.memory)?;
    let admitted = writer.staged_bytes;
    assert!(admitted >= 100 * size_of::<i32>());
    let pending = buffered.batches[0].slice(50, 50);
    drop(buffered.batches);
    buffered.memory.shrink(buffered_bytes);
    assert_eq!(pool.reserved(), admitted);
    let blocker = owner.new_empty();
    blocker.try_grow(limit - admitted)?;
    assert_eq!(pool.reserved(), limit);
    assert_eq!(writer.staged.len(), 1);
    assert_eq!(writer.staged.len(), writer.staged.capacity());
    writer.append_batch(pending, &buffered.memory)?;
    assert!(writer.staged.is_empty());
    assert_eq!(pool.reserved(), blocker.size());
    // No free pool entry is needed to persist an individual slice either.
    blocker.try_resize(limit)?;
    let last = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![100]))],
    )?;
    writer.append_batch(last, &buffered.memory)?;
    assert_eq!(writer.staged_bytes, 0);
    let file = writer.finish(&buffered.memory)?.unwrap();
    drop(blocker);
    let mut stream = open_spill_file_stream(spill, file);
    let mut values = Vec::new();
    while let Some(item) = stream.next().await {
        values.extend_from_slice(
            item?
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values(),
        );
    }
    assert_eq!(values, (0..=100).collect::<Vec<_>>());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn filtered_external_group_replays_in_order_in_bounded_fragments_or_refunds_on_denial()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("seq", DataType::Int32, false),
        Field::new("keep", DataType::Boolean, false),
    ]));
    for deny in [true, false] {
        let batches = (0..32)
            .map(|i| {
                let seq = (i * 8..i * 8 + 8).collect::<Vec<_>>();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int32Array::from(vec![i / 16; 8])),
                        Arc::new(Int32Array::from(seq)),
                        Arc::new(BooleanArray::from(
                            (0..8).map(|j| i == 31 && j == 7).collect::<Vec<_>>(),
                        )),
                    ],
                )
                .map_err(datafusion::common::DataFusionError::from)
            })
            .collect::<Result<Vec<_>>>()?;
        let limit = 12 * 1024;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let spill = SpillManager::new(
            TaskContext::default().runtime_env(),
            metrics.spill,
            Arc::clone(&schema),
        );
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            futures::stream::iter(batches.into_iter().map(Ok)),
        ));
        let mut adapter = ExternalSortAdapter::new(
            stream,
            vec![Arc::new(Column::new("p", 0))],
            Some(Arc::new(BooleanColumnsMaskFilter::try_new([2])?)),
            8,
            CooperativeBudget {
                rows_per_quantum: 8,
                poll_time_slice: None,
                yield_every_quantum: true,
            },
            spill,
            MemoryConsumer::new("filter staging test").register(&pool),
        );
        if deny {
            let mut next = Box::pin(adapter.next_grouped_batch());
            // The first quantum admits current/lookahead chunks and stages
            // a fragment before yielding. Deny a later read, not setup.
            assert!(futures::poll!(next.as_mut()).is_pending());
            let retained = pool.reserved();
            assert!(retained > 0);
            let blocker = MemoryConsumer::new("filter staging blocker").register(&pool);
            blocker.try_grow(limit - retained)?;
            assert_eq!(pool.reserved(), limit);
            assert!(matches!(
                next.await,
                Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
            ));
            drop(blocker);
            assert!(pool.reserved() > 0);
        } else {
            for expected in (128..256).step_by(8) {
                let mut next = Box::pin(adapter.next_grouped_batch());
                if expected == 128 {
                    assert!(futures::poll!(next.as_mut()).is_pending());
                }
                let group = next.await?.unwrap();
                assert_eq!(group.batch.num_rows(), 8);
                assert_eq!(group.partition_ranges[0].is_complete, expected == 248);
                assert_eq!(
                    group
                        .batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap()
                        .values(),
                    &(expected..expected + 8).collect::<Vec<_>>()
                );
            }
            assert!(adapter.next_grouped_batch().await?.is_none());
        }
        drop(adapter);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn radix_computed_partition_by_flushes_chunks_or_returns_none() -> Result<()> {
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let payload = "x".repeat(4 * 1024);
    let make_batch = |start: i32, rows: i32| -> Result<RecordBatch> {
        Ok(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values(start..start + rows)),
                Arc::new(StringArray::from(vec![payload.as_str(); rows as usize])),
            ],
        )?)
    };
    let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("p", 0)),
        Operator::Plus,
        Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
    ));
    let small = make_batch(0, 16)?;

    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
        Arc::clone(&schema),
    );
    let limit = 512 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let owner = MemoryConsumer::new("computed partition_by radix").register(&pool);
    let new_radix = |spill_buffer_rows| {
        RadixSpillPartitioner::try_new(
            spill.clone(),
            vec![Arc::clone(&expr)],
            SpillConfig {
                radix_buckets: 2,
                spill_buffer_rows,
                ..Default::default()
            },
            0,
            &owner,
        )
    };

    // (1) Tight pool with staged buckets: computed `partition_by` flushes staged
    // buckets to make room and preserves all rows.
    let mut radix = new_radix(64)?;
    assert_eq!(radix.append_batch(&small)?, Some(()));
    assert!(radix.buckets.iter().any(|b| b.staged_bytes > 0));
    let blocker = owner.new_empty();
    blocker.try_grow(limit - pool.reserved())?;
    assert_eq!(pool.reserved(), limit);
    let second = make_batch(16, 16)?;
    assert_eq!(radix.append_batch(&second)?, Some(()));
    drop(blocker);
    let buckets = radix
        .finish(&owner, CooperativeBudget::default(), &mut Instant::now())
        .await?;
    let mut seen = Vec::new();
    for bucket in buckets {
        let mut stream = open_spill_file_stream(spill.clone(), bucket.file);
        while let Some(part) = stream.next().await {
            seen.extend_from_slice(part?.column(0).as_primitive::<Int32Type>().values());
        }
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..32).collect::<Vec<_>>());
    assert_eq!(pool.reserved(), 0);

    // (2) No staged buckets and zero headroom past fixed + chunk scratch:
    // computed `partition_by` admission fails and returns `Ok(None)` cleanly
    // without writing buckets or leaking scratch.
    let mut radix = new_radix(64)?;
    let fixed = radix.scratch_bytes;
    let chunk_scratch = small.num_rows() * (size_of::<u64>() + size_of::<u32>());
    let blocker = owner.new_empty();
    blocker.try_grow(limit - fixed - chunk_scratch)?;
    assert_eq!(radix.append_batch(&small)?, None);
    assert_eq!(radix.scratch_bytes, fixed);
    assert!(
        radix
            .buckets
            .iter()
            .all(|b| b.staged.is_empty() && b.in_progress.is_none())
    );
    drop(radix);
    drop(blocker);
    assert_eq!(pool.reserved(), 0);

    // (3) Non-memory SQL evaluation errors remain fatal.
    let div_zero: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        Operator::Divide,
        Arc::new(Column::new("p", 0)),
    ));
    let mut radix = RadixSpillPartitioner::try_new(
        spill,
        vec![div_zero],
        SpillConfig {
            radix_buckets: 2,
            spill_buffer_rows: 16,
            ..Default::default()
        },
        0,
        &owner,
    )?;
    let err = radix.append_batch(&small).unwrap_err();
    assert!(!crate::engine::is_resources_exhausted(&err));
    drop(radix);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn dictionary_spill_file_handle_admission_and_peer_bucket_flush() -> Result<()> {
    let (sample, _) = dictionary_batch(false, true)?;
    let schema = sample.schema();
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
        Arc::clone(&schema),
    );
    let limit = 2 * 1024 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let owner = MemoryConsumer::new("dict file admission").register(&pool);

    // (1) RadixSpillPartitioner flushes sibling buckets' staged batches when a
    // bucket cannot admit its completed dictionary file handle, and returns
    // `Ok(None)` when no staged memory remains to reclaim.
    let mut radix = RadixSpillPartitioner::try_new(
        spill.clone(),
        vec![Arc::new(Column::new("p", 0))],
        SpillConfig {
            radix_buckets: 2,
            spill_buffer_rows: 8,
            ..Default::default()
        },
        0,
        &owner,
    )?;
    let candidates: ArrayRef = Arc::new(Int32Array::from_iter_values(0..64));
    let mut hashes = vec![0; 64];
    create_hashes(&[candidates], &radix.random_state, &mut hashes)?;
    let mut keys = [None; 2];
    for (key, hash) in hashes.into_iter().enumerate() {
        keys[((hash >> radix.shift) as usize) & radix.bucket_mask]
            .get_or_insert(key as i32);
    }
    let keys = keys.map(Option::unwrap);
    let make_keyed_dict = |key: i32| -> Result<RecordBatch> {
        let (batch, _) = dictionary_batch(false, true)?;
        let mut columns = batch.columns().to_vec();
        columns[0] = Arc::new(Int32Array::from(vec![key; 4]));
        Ok(RecordBatch::try_new(batch.schema(), columns)?)
    };

    // Stage 4 rows in bucket 1 only; bucket 0 stays empty.
    let b1 = make_keyed_dict(keys[1])?;
    assert_eq!(radix.append_batch(&b1)?, Some(()));
    assert!(radix.buckets[0].staged.is_empty());
    assert!(radix.buckets[1].staged_bytes >= 256 * 1024);

    // Saturate the pool to 0 bytes free, then append 4 rows to bucket 0.
    // Bucket 0 flushes with 0 reclaimed bytes, hits file-handle denial, flushes
    // sibling bucket 1 to reclaim its 256 KiB, and admits both file handles.
    let blocker = owner.new_empty();
    blocker.try_grow(limit - pool.reserved())?;
    assert_eq!(pool.reserved(), limit);
    let b0 = make_keyed_dict(keys[0])?;
    assert_eq!(radix.append_batch(&b0)?, Some(()));
    assert_eq!(radix.buckets[0].files.len(), 1);
    assert_eq!(radix.buckets[1].files.len(), 1);
    assert!(radix.buckets.iter().all(|b| b.staged.is_empty()));

    // Refill pool to 0 bytes free with NO staged buckets left: a new flush
    // cannot admit its file handle and must return `Ok(None)` so the caller
    // can fall back to external sort.
    assert_eq!(
        radix.buckets[0].files.len(),
        radix.buckets[0].files.capacity()
    );
    blocker.try_grow(limit - pool.reserved())?;
    assert_eq!(pool.reserved(), limit);
    let b0_more = make_keyed_dict(keys[0])?;
    assert_eq!(radix.append_batch(&b0_more)?, None);
    drop(radix);
    drop(blocker);
    assert_eq!(pool.reserved(), 0);

    // (2) `RadixSpillPartitioner::finish` flushes all staged buckets before
    // admitting completed dictionary file handles, even when flushing only
    // bucket 0 would still exceed a FairSpillPool fair share.
    let fair_limit = 1024 * 1024;
    let fair_pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(fair_limit));
    let fair_owner = MemoryConsumer::new("fair dict finish")
        .with_can_spill(true)
        .register(&fair_pool);
    let mut radix = RadixSpillPartitioner::try_new(
        spill.clone(),
        vec![Arc::new(Column::new("p", 0))],
        SpillConfig {
            radix_buckets: 2,
            spill_buffer_rows: 16,
            ..Default::default()
        },
        0,
        &fair_owner,
    )?;
    assert_eq!(radix.append_batch(&make_keyed_dict(keys[0])?)?, Some(()));
    assert_eq!(radix.append_batch(&make_keyed_dict(keys[1])?)?, Some(()));
    assert_eq!(radix.append_batch(&make_keyed_dict(keys[1])?)?, Some(()));
    let peer = MemoryConsumer::new("fair dict peer")
        .with_can_spill(true)
        .register(&fair_pool);
    assert!(fair_owner.size() - radix.buckets[0].staged_bytes > fair_limit / 2);
    let buckets = radix
        .finish(
            &fair_owner,
            CooperativeBudget::default(),
            &mut Instant::now(),
        )
        .await?;
    drop(peer);
    let mut rows = 0;
    for bucket in buckets {
        let mut stream = open_spill_file_stream(spill.clone(), bucket.file);
        while let Some(part) = stream.next().await {
            rows += part?.num_rows();
        }
    }
    assert_eq!(rows, 12);
    assert_eq!(fair_pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn dictionary_external_sort_fallback_releases_buffered_batches_incrementally()
-> Result<()> {
    use crate::config::{GroupEmitOrder, HashGroupedOrderConfig, InputOrderHint};
    use crate::engine::{InMemoryGroupedEngine, IngestOutcome};
    use crate::stream::HashGroupedOrderStream;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::prelude::SessionConfig;

    let make_dict_batch = |payload_bytes: usize| -> Result<RecordBatch> {
        let payload = "d".repeat(payload_bytes);
        let dictionary = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0; 4]),
            Arc::new(StringArray::from(vec![payload.as_str()])),
        )?;
        Ok(RecordBatch::try_from_iter([
            (
                "p",
                Arc::new(Int32Array::from(vec![3, 1, 2, 0])) as ArrayRef,
            ),
            ("payload", Arc::new(dictionary) as ArrayRef),
        ])?)
    };

    let num_buffered = 4;
    let payload_bytes = 32 * 1024;
    let mut batches = Vec::with_capacity(num_buffered + 1);
    for _ in 0..=num_buffered {
        batches.push(make_dict_batch(payload_bytes)?);
    }
    let schema = batches[0].schema();
    let partition_by: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("p", 0))];

    // Probe exact peak reservation after ingesting `num_buffered` batches so the
    // final batch triggers `NeedsSpill` while all earlier batches stay buffered.
    let probe_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let mut probe_engine = InMemoryGroupedEngine::try_new(
        Arc::clone(&schema),
        partition_by.clone(),
        vec![SortOptions::default()],
        vec![],
        GroupEmitOrder::PartitionKeyOrder,
        InputOrderHint::Unsorted,
        None,
        None,
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        MemoryConsumer::new("probe dict engine")
            .with_can_spill(true)
            .register(&probe_pool),
    )?;
    for batch in batches.iter().take(num_buffered) {
        assert!(matches!(
            probe_engine.ingest_batch(batch.clone())?,
            IngestOutcome::Accepted
        ));
    }
    let ingest_peak = probe_pool.reserved();
    let probe_buffered = probe_engine.take_spill_input()?;
    let buffered_bytes = probe_buffered.memory.size();
    drop(probe_buffered);
    drop(probe_engine);
    assert_eq!(probe_pool.reserved(), 0);

    // Reserve `sort_headroom` while ingesting and draining so the operator sees
    // an effective limit of `ingest_peak + 1024`, then release it before the
    // final `ExternalSorter` + lookahead verification runs.
    let sort_headroom = 4 * 1024 * 1024;
    let pool_size = ingest_peak + 1024 + sort_headroom;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_size));
    let drain_cap = MemoryConsumer::new("sort headroom cap").register(&pool);
    drain_cap.try_grow(sort_headroom)?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()?;
    let session = SessionConfig::new().with_sort_spill_reservation_bytes(8 * 1024);
    let task = Arc::new(
        TaskContext::default()
            .with_session_config(session)
            .with_runtime(runtime),
    );
    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = HashGroupedOrderMetrics::new(&metrics_set, 0);
    let upstream = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        futures::stream::iter(batches.into_iter().map(Ok)),
    ));
    let mut stream = HashGroupedOrderStream::new(
        upstream,
        partition_by,
        vec![SortOptions::default()],
        vec![],
        HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            target_batch_size: Some(4),
            cooperative: CooperativeBudget {
                rows_per_quantum: 4,
                poll_time_slice: None,
                yield_every_quantum: true,
            },
            spill: SpillConfig {
                spill_buffer_rows: 4,
                ..Default::default()
            },
            ..Default::default()
        },
        None,
        None,
        metrics,
        task,
        0,
    );

    // Polls 1..=num_buffered ingest the buffered batches (yielding once per batch).
    // Poll num_buffered + 1 hits NeedsSpill on the final batch, enters
    // `spill_to_external_sort`, drains batch 0, shrinks its buffered bytes,
    // admits its dictionary file handle, and yields.
    let mut first = Box::pin(stream.next());
    for _ in 0..=num_buffered {
        assert!(futures::poll!(first.as_mut()).is_pending());
    }
    assert!(
        pool.reserved() - sort_headroom < buffered_bytes - payload_bytes / 2,
        "draining batch 0 must release its buffered bytes before draining later batches (reserved={}, buffered={buffered_bytes})",
        pool.reserved() - sort_headroom
    );

    // Fill the pool to 0 bytes free before draining batch 1: releasing batch 1's
    // buffered bytes after flushing must provide headroom for its file handle.
    let blocker = MemoryConsumer::new("dict drain blocker").register(&pool);
    blocker.try_grow(pool_size - pool.reserved())?;
    assert_eq!(pool.reserved(), pool_size);
    assert!(futures::poll!(first.as_mut()).is_pending());
    assert!(pool.reserved() < pool_size - payload_bytes / 2);
    drop(blocker);
    drop(drain_cap);

    let mut actual_keys = Vec::new();
    if let Some(gb) = first.await.transpose()? {
        actual_keys
            .extend_from_slice(gb.batch.column(0).as_primitive::<Int32Type>().values());
    }
    while let Some(item) = stream.next().await {
        let gb = item?;
        actual_keys
            .extend_from_slice(gb.batch.column(0).as_primitive::<Int32Type>().values());
    }
    drop(stream);
    assert_eq!(pool.reserved(), 0);
    let expected_keys: Vec<i32> = (0..4)
        .flat_map(|k| std::iter::repeat_n(k, num_buffered + 1))
        .collect();
    assert_eq!(actual_keys, expected_keys);
    let fallbacks = metrics_set
        .clone_inner()
        .aggregate_by_name()
        .sum_by_name("hash_group_external_sort_fallbacks")
        .unwrap()
        .as_usize();
    assert_eq!(fallbacks, 1);
    Ok(())
}

fn test_hgo_stream(
    items: Vec<Result<RecordBatch>>,
    order_by: Vec<datafusion::physical_expr_common::sort_expr::PhysicalSortExpr>,
    emit_order: crate::config::GroupEmitOrder,
    (batch_rows, quantum_rows, yield_every): (usize, usize, bool),
    pool: &Arc<dyn MemoryPool>,
) -> Result<(
    crate::stream::HashGroupedOrderStream,
    HashGroupedOrderMetrics,
)> {
    let schema = items[0].as_ref().unwrap().schema();
    let rt = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(pool))
        .build_arc()?;
    let task = Arc::new(
        TaskContext::default()
            .with_session_config(
                datafusion::prelude::SessionConfig::new()
                    .with_sort_spill_reservation_bytes(8 * 1024),
            )
            .with_runtime(rt),
    );
    let metrics = HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let config = crate::config::HashGroupedOrderConfig {
        emit_order,
        target_batch_size: Some(batch_rows),
        cooperative: CooperativeBudget {
            rows_per_quantum: quantum_rows,
            poll_time_slice: None,
            yield_every_quantum: yield_every,
        },
        spill: SpillConfig {
            radix_buckets: 4,
            spill_buffer_rows: batch_rows,
            ..Default::default()
        },
        ..Default::default()
    };
    let stream = crate::stream::HashGroupedOrderStream::new(
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(items),
        )),
        vec![Arc::new(Column::new("p", 0))],
        vec![SortOptions::default()],
        order_by,
        config,
        None,
        None,
        metrics.clone(),
        task,
        0,
    );
    Ok((stream, metrics))
}

fn probe_first_batch_with(
    batch: &RecordBatch,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: &[datafusion::physical_expr_common::sort_expr::PhysicalSortExpr],
) -> Result<usize> {
    let sort_options = vec![SortOptions::default(); partition_by.len()];
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let mut engine = crate::engine::InMemoryGroupedEngine::try_new(
        batch.schema(),
        partition_by,
        sort_options,
        order_by.to_vec(),
        crate::config::GroupEmitOrder::Unordered,
        crate::config::InputOrderHint::Unsorted,
        None,
        None,
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
        MemoryConsumer::new("probe")
            .with_can_spill(true)
            .register(&pool),
    )?;
    assert!(matches!(
        engine.ingest_batch(batch.clone())?,
        crate::engine::IngestOutcome::Accepted
    ));
    Ok(pool.reserved())
}

fn probe_first_batch(
    batch: &RecordBatch,
    order_by: &[datafusion::physical_expr_common::sort_expr::PhysicalSortExpr],
) -> Result<usize> {
    probe_first_batch_with(batch, vec![Arc::new(Column::new("p", 0))], order_by)
}

#[tokio::test]
async fn dictionary_spill_run_uses_unspillable_memory_in_fair_pool() -> Result<()> {
    use crate::config::GroupEmitOrder;

    let make_dict = |keys: [i32; 4], bytes: usize| -> Result<RecordBatch> {
        let payload = "d".repeat(bytes);
        let dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0; 4]),
            Arc::new(StringArray::from(vec![payload.as_str()])),
        )?;
        Ok(RecordBatch::try_from_iter([
            ("p", Arc::new(Int32Array::from(keys.to_vec())) as ArrayRef),
            ("payload", Arc::new(dict) as ArrayRef),
        ])?)
    };

    // (1) Direct transfer: completed dictionary `SpillRun` charges an unspillable
    // reservation so a new spillable consumer keeps the full fair share.
    let limit = 1024 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(limit));
    let spillable = MemoryConsumer::new("spillable dict")
        .with_can_spill(true)
        .register(&pool);
    let unspillable = MemoryConsumer::new("unspillable dict files").register(&pool);
    let sample = make_dict([0, 1, 2, 3], 64 * 1024)?;
    let spill = SpillManager::new(
        TaskContext::default().runtime_env(),
        HashGroupedOrderMetrics::new(&ExecutionPlanMetricsSet::new(), 0).spill,
        sample.schema(),
    );
    let mut writer = SequentialSpillWriter::new(spill, 4);
    writer.append_batch(sample, &spillable)?;
    let run = writer.finish_into(&spillable, &unspillable)?.unwrap();
    drop(writer);
    drop(spillable);
    assert!(pool.reserved() > 0);
    let probe = MemoryConsumer::new("fair probe")
        .with_can_spill(true)
        .register(&pool);
    probe.try_grow(limit - pool.reserved())?;
    drop(probe);
    drop(run);
    drop(unspillable);
    assert_eq!(pool.reserved(), 0);

    // (2) Radix replay under FairSpillPool: 4 single-bucket 256 KiB batches spill
    // at depth 0; depth-1 dictionary gather (~772 KiB peak) fits in 880 KiB but
    // fails if halved to 440 KiB.
    let mut hashes = vec![0; 64];
    create_hashes(
        &[Arc::new(Int32Array::from_iter_values(0..64)) as ArrayRef],
        &RandomState::with_seed(0x9e37_79b9_7f4a_7c15_u64),
        &mut hashes,
    )?;
    let mut bkeys = [None; 4];
    for (k, h) in hashes.into_iter().enumerate() {
        bkeys[((h >> 32) as usize) & 3].get_or_insert(k as i32);
    }
    let keys = bkeys.map(Option::unwrap);
    let rpool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(880 * 1024));
    let (mut rstream, rmetrics) = test_hgo_stream(
        vec![
            Ok(make_dict([keys[0]; 4], 256 * 1024)?),
            Ok(make_dict([keys[1]; 4], 256 * 1024)?),
            Ok(make_dict([keys[2]; 4], 256 * 1024)?),
            Ok(make_dict([keys[3]; 4], 256 * 1024)?),
        ],
        vec![],
        GroupEmitOrder::Unordered,
        (4, 4, false),
        &rpool,
    )?;
    let mut seen = Vec::new();
    while let Some(gb) = rstream.next().await.transpose()? {
        seen.extend_from_slice(gb.batch.column(0).as_primitive::<Int32Type>().values());
    }
    drop(rstream);
    seen.sort_unstable();
    let mut expected: Vec<i32> = keys.iter().flat_map(|&k| [k; 4]).collect();
    expected.sort_unstable();
    assert_eq!(seen, expected);
    assert_eq!(rmetrics.external_sort_fallbacks.value(), 0);
    assert_eq!(rpool.reserved(), 0);

    // (3) External-sort fallback under FairSpillPool: ExternalSorter needs ~1024 KiB,
    // fitting in 1280 KiB unhalved but failing if halved to ~640 KiB.
    let (b0, b1) = (
        make_dict([0, 0, 1, 1], 256 * 1024)?,
        make_dict([2, 2, 3, 3], 16 * 1024)?,
    );
    let ingest_peak = probe_first_batch(&b0, &[])?;
    let ext_limit = 1280 * 1024;
    let epool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(ext_limit));
    let drain_cap = MemoryConsumer::new("fair drain cap").register(&epool);
    drain_cap.try_grow(ext_limit - (ingest_peak + 1024))?;
    let (mut estream, emetrics) = test_hgo_stream(
        vec![Ok(b0), Ok(b1)],
        vec![],
        GroupEmitOrder::PartitionKeyOrder,
        (4, 4, true),
        &epool,
    )?;
    let mut first = Box::pin(estream.next());
    assert!(futures::poll!(first.as_mut()).is_pending());
    assert!(futures::poll!(first.as_mut()).is_pending());
    drop(drain_cap);
    let mut ext_keys = Vec::new();
    if let Some(gb) = first.await.transpose()? {
        ext_keys
            .extend_from_slice(gb.batch.column(0).as_primitive::<Int32Type>().values());
    }
    while let Some(gb) = estream.next().await.transpose()? {
        ext_keys
            .extend_from_slice(gb.batch.column(0).as_primitive::<Int32Type>().values());
    }
    drop(estream);
    assert_eq!(ext_keys, vec![0, 0, 1, 1, 2, 2, 3, 3]);
    assert_eq!(emetrics.external_sort_fallbacks.value(), 1);
    assert_eq!(epool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn overflow_order_by_validation_runs_post_spill_and_preserves_errors() -> Result<()>
{
    use crate::config::GroupEmitOrder;
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::common::{DataFusionError, ScalarValue};
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, Literal};
    use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;

    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("o", DataType::Int64, false),
        Field::new("pad", DataType::Utf8, false),
    ]));
    let make_batch =
        |rows: usize, pad_len: usize, zero_first: bool| -> Result<RecordBatch> {
            let pad = "x".repeat(pad_len);
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        (0..rows).map(|i| (i % 4) as i32),
                    )),
                    Arc::new(Int64Array::from_iter_values((0..rows).map(|i| {
                        if zero_first && i == 0 {
                            0
                        } else {
                            (rows - i) as i64
                        }
                    }))),
                    Arc::new(StringArray::from(vec![pad.as_str(); rows])),
                ],
            )?)
        };
    let o_plus_1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("o", 1)),
        Operator::Plus,
        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
    ));
    let div_by_o: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int64(Some(100)))),
        Operator::Divide,
        Arc::new(Column::new("o", 1)),
    ));
    let (b0, b1, b2) = (
        make_batch(256, 512, false)?,
        make_batch(4096, 0, false)?,
        make_batch(20_480, 0, false)?,
    );

    // (1) Post-spill rejected_batch validation + oversized remaining_stream chunking.
    let order_single = vec![PhysicalSortExpr::new_default(Arc::clone(&o_plus_1))];
    let limit = probe_first_batch(&b0, &order_single)? + 24 * 1024;
    for emit_order in [GroupEmitOrder::Unordered, GroupEmitOrder::PartitionKeyOrder] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let (mut stream, metrics) = test_hgo_stream(
            vec![Ok(b0.clone()), Ok(b1.clone()), Ok(b2.clone())],
            order_single.clone(),
            emit_order,
            (32, 20_480, false),
            &pool,
        )?;
        let (mut total, mut open) = (0usize, None::<(i32, i64)>);
        while let Some(gb) = stream.next().await.transpose()? {
            let ps = gb.batch.column(0).as_primitive::<Int32Type>().values();
            let os = gb.batch.column(1).as_primitive::<Int64Type>().values();
            for r in &gb.partition_ranges {
                let pk = ps[r.start];
                if let Some((opk, prev)) = open.take() {
                    assert!(pk == opk && prev <= os[r.start]);
                }
                assert!(
                    (r.start..r.end).all(|i| ps[i] == pk)
                        && os[r.start..r.end].is_sorted()
                );
                open = (!r.is_complete).then_some((pk, os[r.end - 1]));
                total += r.end - r.start;
            }
        }
        drop(stream);
        assert!(open.is_none() && total == 256 + 4096 + 20_480 && pool.reserved() == 0);
        assert!(metrics.spill.spill_file_count.value() > 0);
        if emit_order == GroupEmitOrder::PartitionKeyOrder {
            assert_eq!(metrics.external_sort_fallbacks.value(), 1);
        }
    }

    // (2) SQL error timing: `o + 1` rejects `b1_div0` into overflow before `100 / o`
    // runs in ingest; both paths surface divide-by-zero ahead of later upstream errors.
    let order_err = vec![
        PhysicalSortExpr::new_default(Arc::clone(&o_plus_1)),
        PhysicalSortExpr::new_default(Arc::clone(&div_by_o)),
    ];
    let err_limit = probe_first_batch(&b0, &order_err)? + 24 * 1024;
    let b1_div0 = make_batch(4096, 0, true)?;
    for emit_order in [GroupEmitOrder::Unordered, GroupEmitOrder::PartitionKeyOrder] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(err_limit));
        let (mut stream, metrics) = test_hgo_stream(
            vec![
                Ok(b0.clone()),
                Ok(b1_div0.clone()),
                Err(DataFusionError::Execution("sentinel upstream error".into())),
            ],
            order_err.clone(),
            emit_order,
            (32, 20_480, false),
            &pool,
        )?;
        let err = stream.next().await.expect("must yield error").unwrap_err();
        drop(stream);
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "{err}"
        );
        assert!(metrics.spill.spill_file_count.value() > 0);
        assert_eq!(
            metrics.external_sort_fallbacks.value(),
            usize::from(emit_order == GroupEmitOrder::PartitionKeyOrder),
        );
        assert_eq!(pool.reserved(), 0);
    }

    // (3) External-sort overflow also validates fallible PARTITION BY keys on both
    // `rejected_batch` and `remaining_stream` ahead of later upstream errors.
    let part_err = vec![Arc::clone(&o_plus_1), Arc::clone(&div_by_o)];
    let part_err_limit = probe_first_batch_with(&b0, part_err.clone(), &[])? + 24 * 1024;
    for items in [
        vec![
            Ok(b0.clone()),
            Ok(b1_div0.clone()),
            Err(DataFusionError::Execution("sentinel upstream error".into())),
        ],
        vec![
            Ok(b0.clone()),
            Ok(b1.clone()),
            Ok(b1_div0.clone()),
            Err(DataFusionError::Execution("sentinel upstream error".into())),
        ],
    ] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(part_err_limit));
        let rt = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()?;
        let task = Arc::new(
            TaskContext::default()
                .with_session_config(
                    datafusion::prelude::SessionConfig::new().with_batch_size(20_480),
                )
                .with_runtime(rt),
        );
        let config = crate::config::HashGroupedOrderConfig {
            emit_order: GroupEmitOrder::PartitionKeyOrder,
            target_batch_size: Some(20_480),
            spill: SpillConfig {
                spill_buffer_rows: 20_480,
                ..Default::default()
            },
            ..Default::default()
        };
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = HashGroupedOrderMetrics::new(&metrics_set, 0);
        let mut stream = crate::stream::HashGroupedOrderStream::new(
            Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&schema),
                futures::stream::iter(items),
            )),
            part_err.clone(),
            vec![SortOptions::default(); 2],
            vec![],
            config,
            None,
            None,
            metrics.clone(),
            task,
            0,
        );
        let err = stream.next().await.expect("must yield error").unwrap_err();
        drop(stream);
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "{err}"
        );
        assert_eq!(metrics.external_sort_fallbacks.value(), 1);
        assert!(metrics.spill.spill_file_count.value() > 0);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}
