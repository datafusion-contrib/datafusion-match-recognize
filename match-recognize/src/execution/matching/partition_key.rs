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

use crate::execution::storage::buffer::GroupedRanges;
use std::sync::{Arc, OnceLock};

use datafusion::arrow::array::make_comparator;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;

/// Shared partition-key schema metadata and its admitted allocation.
#[derive(Debug)]
pub(crate) struct PartitionKeySchema {
    pub(crate) schema: SchemaRef,
    _memory: MemoryReservation,
}

impl PartitionKeySchema {
    pub(crate) fn new(schema: SchemaRef, memory: MemoryReservation) -> Arc<Self> {
        Arc::new(Self {
            schema,
            _memory: memory,
        })
    }
}

/// The partition expressions evaluated once for one accepted input batch.
/// Its lease includes every shared input buffer reachable from these columns.
#[derive(Debug)]
pub(crate) struct PartitionKeyBatch {
    pub(crate) values: RecordBatch,
    pub(crate) grouped: Option<Box<GroupedRanges>>,
    schema_owner: Option<Arc<PartitionKeySchema>>,
    _memory: MemoryReservation,
    // Replay keys can outlive history and may alias a sliced input column.
    _shared_backing: Option<Arc<MemoryReservation>>,
}

impl PartitionKeyBatch {
    #[cfg(test)]
    pub(crate) fn new(values: RecordBatch, memory: MemoryReservation) -> Arc<Self> {
        Arc::new(Self {
            values,
            grouped: None,
            schema_owner: None,
            _memory: memory,
            _shared_backing: None,
        })
    }

    pub(crate) fn closed_grouped(
        grouped: Box<GroupedRanges>,
        memory: MemoryReservation,
    ) -> Arc<Self> {
        static EMPTY_SCHEMA: OnceLock<SchemaRef> = OnceLock::new();
        let schema = Arc::clone(
            EMPTY_SCHEMA
                .get_or_init(|| Arc::new(datafusion::arrow::datatypes::Schema::empty())),
        );
        Arc::new(Self {
            values: RecordBatch::new_empty(schema),
            grouped: Some(grouped),
            schema_owner: None,
            _memory: memory,
            _shared_backing: None,
        })
    }

    /// Keep the admitted schema alive until the native batch releases it.
    pub(crate) fn new_with_schema(
        values: RecordBatch,
        memory: MemoryReservation,
        schema_owner: Arc<PartitionKeySchema>,
        grouped: Option<Box<GroupedRanges>>,
        shared_backing: Option<Arc<MemoryReservation>>,
    ) -> Arc<Self> {
        debug_assert!(Arc::ptr_eq(&values.schema(), &schema_owner.schema));
        Arc::new(Self {
            values,
            grouped,
            schema_owner: Some(schema_owner),
            _memory: memory,
            _shared_backing: shared_backing,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.grouped
            .as_ref()
            .map_or_else(|| self.values.num_rows(), |groups| groups.rows())
    }
}

/// An exact input view keeps its original key batch as the canonical owner.
#[derive(Debug, Clone)]
pub(crate) struct PartitionKeyRows {
    pub(crate) batch: Arc<PartitionKeyBatch>,
    pub(crate) offset: usize,
    pub(crate) rows: usize,
}

impl PartitionKeyRows {
    pub(crate) fn full(batch: Arc<PartitionKeyBatch>) -> Self {
        Self {
            rows: batch.rows(),
            batch,
            offset: 0,
        }
    }

    pub(crate) fn slice(&self, offset: usize, rows: usize) -> Result<Self> {
        if offset.checked_add(rows).is_none_or(|end| end > self.rows) {
            return internal_err!(
                "MATCH_RECOGNIZE cached partition keys do not cover their input view"
            );
        }
        Ok(Self {
            batch: Arc::clone(&self.batch),
            offset: self.offset + offset,
            rows,
        })
    }

    pub(crate) fn column(&self, index: usize) -> datafusion::arrow::array::ArrayRef {
        let column = self.batch.values.column(index);
        if self.offset == 0 && self.rows == column.len() {
            Arc::clone(column)
        } else {
            column.slice(self.offset, self.rows)
        }
    }

    pub(crate) fn key(&self, row: usize) -> Result<PartitionKey> {
        if row >= self.rows {
            return internal_err!(
                "MATCH_RECOGNIZE partition representative is outside its input view"
            );
        }
        OwnedPartitionKey::try_new(Arc::clone(&self.batch), self.offset + row)
    }
}

/// One canonical logical key retains only its originating key batch.
pub(crate) struct OwnedPartitionKey {
    batch: Option<Arc<PartitionKeyBatch>>,
    row: usize,
    /// Preserved group-start ID when compacted from a `GroupedRanges` batch so
    /// `continues_open_tail` still matches grouped continuations after the
    /// original batch and its `GroupedRanges` are dropped.
    compacted_group_start: Option<usize>,
}

impl std::fmt::Debug for OwnedPartitionKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PartitionKey")
            .field("source", &self.batch.as_ref().map(Arc::as_ptr))
            .field("row", &self.row)
            .field("columns", &self.len())
            .finish()
    }
}

pub(crate) type PartitionKey = Arc<OwnedPartitionKey>;

pub(crate) fn shared_empty_partition_key() -> PartitionKey {
    static EMPTY: OnceLock<PartitionKey> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| {
        Arc::new(OwnedPartitionKey {
            batch: None,
            row: 0,
            compacted_group_start: None,
        })
    }))
}

impl OwnedPartitionKey {
    pub(crate) fn try_new(
        batch: Arc<PartitionKeyBatch>,
        row: usize,
    ) -> Result<PartitionKey> {
        if batch.values.num_columns() == 0 && batch.grouped.is_none() {
            return Ok(shared_empty_partition_key());
        }
        if row >= batch.rows()
            || batch
                .grouped
                .as_ref()
                .is_some_and(|g| !g.has_representative(row))
        {
            return internal_err!(
                "MATCH_RECOGNIZE canonical key row is outside its input batch"
            );
        }
        Ok(Arc::new(Self {
            batch: Some(batch),
            row,
            compacted_group_start: None,
        }))
    }

    /// Return the single source row and column arrays for compaction, or `None`
    /// when this key carries no value columns.
    pub(crate) fn compaction_source(
        &self,
    ) -> Option<(usize, &[datafusion::arrow::array::ArrayRef])> {
        let batch = self.batch.as_ref()?;
        if batch.values.num_columns() == 0 {
            return None;
        }
        let source_row = if batch.grouped.is_some() { 0 } else { self.row };
        Some((source_row, batch.values.columns()))
    }

    /// Compact into an owned 1-row `PartitionKeyBatch` with its own persistent
    /// `MemoryReservation` (`_shared_backing: None`), detaching flat byte views.
    pub(crate) fn compact_single_row(
        &self,
        state_memory: &MemoryReservation,
    ) -> Result<PartitionKey> {
        let Some(batch) = self.batch.as_ref() else {
            return Ok(shared_empty_partition_key());
        };
        let compacted_group_start = self.group_start();
        let Some((source_row, src_columns)) = self.compaction_source() else {
            return Ok(match compacted_group_start {
                None => shared_empty_partition_key(),
                Some(_) => Arc::new(Self {
                    batch: None,
                    row: 0,
                    compacted_group_start,
                }),
            });
        };
        let memory = state_memory.new_empty();
        let planning_bytes =
            crate::execution::common::compaction::plan_storage_bytes(src_columns.len())?;
        memory.try_grow(planning_bytes)?;
        let extra_peak = open_key_peak_bytes(src_columns.len())?;
        let mut job = crate::execution::common::compaction::FlatCompactionJob::new(
            src_columns.len(),
        );
        let indices = [(0, source_row)];
        while !job.advance_chunk(
            &indices,
            |col, _| Ok(Arc::clone(&src_columns[col])),
            &memory,
            extra_peak,
            &mut |_| Ok(()),
        )? {}
        finish_compacted_key(batch, compacted_group_start, job.finish()?, memory)
    }

    pub(crate) fn group_start(&self) -> Option<usize> {
        if self.compacted_group_start.is_some() {
            return self.compacted_group_start;
        }
        self.batch
            .as_ref()?
            .grouped
            .as_ref()
            .map(|groups| groups.start_at(self.row))
    }

    pub(crate) fn len(&self) -> usize {
        self.batch
            .as_ref()
            .map_or(0, |batch| batch.values.num_columns())
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.batch.is_none()
    }

    pub(crate) fn column(&self, index: usize) -> datafusion::arrow::array::ArrayRef {
        let batch = self.batch.as_ref().expect("a nonempty key has a batch");
        batch
            .values
            .column(index)
            .slice(if batch.grouped.is_some() { 0 } else { self.row }, 1)
    }

    pub(crate) fn same_values(&self, other: &Self) -> Result<bool> {
        if std::ptr::eq(self, other) {
            return Ok(true);
        }
        if self.len() != other.len() {
            return Ok(false);
        }
        for index in 0..self.len() {
            let left = self.column(index);
            let right = other.column(index);
            if !make_comparator(left.as_ref(), right.as_ref(), Default::default())?(0, 0)
                .is_eq()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn scalar_values(&self) -> Result<Vec<datafusion::common::ScalarValue>> {
        (0..self.len())
            .map(|index| {
                datafusion::common::ScalarValue::try_from_array(
                    self.column(index).as_ref(),
                    0,
                )
            })
            .collect()
    }
}

#[cfg(test)]
impl PartialEq for OwnedPartitionKey {
    fn eq(&self, other: &Self) -> bool {
        self.same_values(other)
            .expect("test_case keys have comparable native values")
    }
}

#[cfg(test)]
impl Eq for OwnedPartitionKey {}

#[cfg(test)]
pub(crate) fn owned_partition_key(
    values: Vec<datafusion::common::ScalarValue>,
) -> PartitionKey {
    use datafusion::execution::memory_pool::{
        MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };
    if values.is_empty() {
        return shared_empty_partition_key();
    }
    let batch = RecordBatch::try_from_iter(
        values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                value.to_array().map(|array| (format!("key{index}"), array))
            })
            .collect::<Result<Vec<_>>>()
            .unwrap(),
    )
    .unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let memory = MemoryConsumer::new("partition-key-test_case").register(&pool);
    memory.try_grow(batch.get_array_memory_size()).unwrap();
    OwnedPartitionKey::try_new(PartitionKeyBatch::new(batch, memory), 0).unwrap()
}

pub(crate) fn key_memory_overflow() -> DataFusionError {
    DataFusionError::ResourcesExhausted(
        "MATCH_RECOGNIZE partition-key memory exceeds usize".into(),
    )
}

fn open_key_peak_bytes(num_cols: usize) -> Result<usize> {
    num_cols
        .checked_mul(size_of::<datafusion::arrow::array::ArrayRef>())
        .and_then(|b| b.checked_add(size_of::<PartitionKeyBatch>()))
        .ok_or_else(key_memory_overflow)
}

fn finish_compacted_key(
    batch: &PartitionKeyBatch,
    compacted_group_start: Option<usize>,
    columns: Vec<datafusion::arrow::array::ArrayRef>,
    memory: MemoryReservation,
) -> Result<PartitionKey> {
    let vec_bytes = columns
        .capacity()
        .checked_mul(size_of::<datafusion::arrow::array::ArrayRef>())
        .ok_or_else(key_memory_overflow)?;
    let opts = datafusion::arrow::record_batch::RecordBatchOptions::new()
        .with_row_count(Some(1));
    let values =
        RecordBatch::try_new_with_options(batch.values.schema(), columns, &opts)?;
    let retained =
        crate::execution::common::compaction::flat_batch_memory_bytes(&values)?
            .checked_add(vec_bytes)
            .and_then(|b| b.checked_add(size_of::<PartitionKeyBatch>()))
            .ok_or_else(key_memory_overflow)?;
    memory.try_resize(retained)?;
    Ok(Arc::new(OwnedPartitionKey {
        batch: Some(Arc::new(PartitionKeyBatch {
            values,
            grouped: None,
            schema_owner: batch.schema_owner.clone(),
            _memory: memory,
            _shared_backing: None,
        })),
        row: 0,
        compacted_group_start,
    }))
}

/// Resumable 3-stage (`Plan -> Pre-admit -> Chunked Fill`) open partition-key
/// compaction state kept private and charged across cooperative yields.
pub(crate) struct OpenKeyCompaction {
    key: PartitionKey,
    source_row: usize,
    job: crate::execution::common::compaction::FlatCompactionJob,
    // Declared last so partial output buffers in `job` drop before releasing the lease.
    memory: MemoryReservation,
}

impl OpenKeyCompaction {
    pub(crate) fn new(
        key: PartitionKey,
        state_memory: &MemoryReservation,
    ) -> Result<Self> {
        let (source_row, cols) = key.compaction_source().ok_or_else(|| {
            DataFusionError::Internal(
                "MATCH_RECOGNIZE OpenKeyCompaction started on empty partition key".into(),
            )
        })?;
        let memory = state_memory.new_empty();
        let planning_bytes =
            crate::execution::common::compaction::plan_storage_bytes(cols.len())?;
        memory.try_grow(planning_bytes)?;
        Ok(Self {
            source_row,
            job: crate::execution::common::compaction::FlatCompactionJob::new(cols.len()),
            key,
            memory,
        })
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_copying(&self) -> bool {
        self.job.is_filling()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_mid_value(&self) -> bool {
        self.job.is_mid_value()
    }

    /// Advance open-key compaction by at most one cooperative chunk across
    /// `Plan`, `Pre-admit`, and `Chunked Fill`.
    pub(crate) fn advance_chunk(
        &mut self,
        completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        let (_, src_cols) = self
            .key
            .compaction_source()
            .expect("OpenKeyCompaction holds non-empty key");
        let indices = [(0, self.source_row)];
        let extra_peak = open_key_peak_bytes(src_cols.len())?;
        self.job.advance_chunk(
            &indices,
            |col, _| Ok(Arc::clone(&src_cols[col])),
            &self.memory,
            extra_peak,
            completed,
        )
    }

    /// Assemble the compacted 1-row `PartitionKey` and reconcile the reservation.
    pub(crate) fn finish(self) -> Result<PartitionKey> {
        // Bind `memory` first so locals drop before releasing the lease on error.
        let Self {
            memory, key, job, ..
        } = self;
        let batch = key
            .batch
            .as_ref()
            .expect("OpenKeyCompaction holds non-empty key");
        finish_compacted_key(batch, key.group_start(), job.finish()?, memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::storage::buffer::GroupedRanges;
    use datafusion::arrow::array::*;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use datafusion_hash_grouped_order::PartitionRange;

    #[test]
    fn compact_single_row_detaches_flat_views_preserves_group_start_and_accounts_memory()
    -> Result<()> {
        let (mut sv, mut bv) = (StringViewBuilder::new(), BinaryViewBuilder::new());
        sv.append_value("compact-string-key-29-bytes!!");
        sv.append_value("X".repeat(1 << 20));
        bv.append_value(b"tiny-binary-val-29-bytes!!!!!");
        bv.append_value(vec![0xABu8; 256 * 1024]);
        let (sv_a, bv_a) = (Arc::new(sv.finish()), Arc::new(bv.finish()));
        let src_ptr = sv_a.data_buffers()[0].as_ptr();
        let bv_ptr = bv_a.data_buffers()[0].as_ptr();
        assert!(sv_a.get_array_memory_size() >= (1 << 20));
        let u8_a: ArrayRef = Arc::new(StringArray::from(vec!["small-utf8", "ignored"]));
        let i64_a: ArrayRef = Arc::new(Int64Array::from(vec![Some(77), None]));
        let dec_a: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(123_456), None])
                .with_precision_and_scale(18, 2)?,
        );
        let fsb_a: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(
            [&b"abcd"[..], &b"efgh"[..]].into_iter(),
        )?);
        let bool_a: ArrayRef = Arc::new(BooleanArray::from(vec![Some(true), None]));
        let null_a: ArrayRef = Arc::new(NullArray::new(2));
        let cols: [(&str, ArrayRef); 8] = [
            ("sv", Arc::clone(&sv_a) as ArrayRef),
            ("bv", bv_a as ArrayRef),
            ("u8", u8_a),
            ("i64", i64_a),
            ("dec", dec_a),
            ("fsb", fsb_a),
            ("b", bool_a),
            ("n", null_a),
        ];
        let batch = RecordBatch::try_from_iter(cols)?;
        let mk_p = |n| Arc::new(GreedyMemoryPool::new(n)) as Arc<dyn MemoryPool>;
        let reg = |p: &Arc<dyn MemoryPool>, n| MemoryConsumer::new(n).register(p);
        let (src_p, oom_p, pool) = (mk_p(16 << 20), mk_p(16), mk_p(64 * 1024));
        let src_m = reg(&src_p, "src");
        src_m.try_grow(batch.get_array_memory_size())?;
        let kb = PartitionKeyBatch::new(batch.slice(0, 1), src_m);
        let orig = OwnedPartitionKey::try_new(kb, 0)?;
        let oom = orig.compact_single_row(&reg(&oom_p, "oom"));
        assert!(matches!(oom, Err(DataFusionError::ResourcesExhausted(_))));
        assert_eq!(oom_p.reserved(), 0);
        let state_m = reg(&pool, "state");
        let comp = orig.compact_single_row(&state_m)?;
        assert!(orig.same_values(&comp)?);
        drop((orig, sv_a));
        assert_eq!(src_p.reserved(), 0);
        let (c0, c1) = (comp.column(0), comp.column(1));
        let sv_v = c0.as_string_view();
        let bv_v = c1.as_binary_view();
        assert_eq!(sv_v.value(0), "compact-string-key-29-bytes!!");
        assert!(sv_v.get_array_memory_size() < 4096);
        assert_ne!(sv_v.data_buffers()[0].as_ptr(), src_ptr);
        assert_ne!(bv_v.data_buffers()[0].as_ptr(), bv_ptr);
        assert!(pool.reserved() > 0 && pool.reserved() < 16384);
        drop((c0, c1, comp));
        assert_eq!(pool.reserved(), 0);
        let gm = reg(&pool, "g");
        let r = PartitionRange {
            start: 0,
            end: 3,
            is_complete: false,
        };
        let grp = GroupedRanges::admit(vec![r], 0, None, &gm, None)?;
        let gcol: ArrayRef = Arc::new(Int64Array::from(vec![42]));
        let gb = RecordBatch::try_from_iter([("k", gcol)])?;
        let own = PartitionKeySchema::new(gb.schema(), reg(&pool, "s"));
        let gkb = PartitionKeyBatch::new_with_schema(gb, gm, own, Some(grp), None);
        let gk = OwnedPartitionKey::try_new(gkb, 0)?;
        let gc = gk.compact_single_row(&state_m)?;
        assert_eq!((gk.group_start(), gc.group_start()), (Some(0), Some(0)));
        assert!(gk.same_values(&gc)?);
        drop((gk, gc));
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn compact_single_row_tight_pool_small_slice_and_null_keys() -> Result<()> {
        let mk_p = |n| Arc::new(GreedyMemoryPool::new(n)) as Arc<dyn MemoryPool>;
        let reg = |p: &Arc<dyn MemoryPool>, n| MemoryConsumer::new(n).register(p);
        let big = "Z".repeat(2 << 20);
        let s: ArrayRef =
            Arc::new(StringArray::from(vec![Some("tiny"), Some(&big), None]));
        let n: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), Some(2), None]));
        let mut sv = StringViewBuilder::new();
        sv.append_value("small-view-key-value-29-bytes");
        sv.append_value(&big);
        sv.append_null();
        let sv_a: ArrayRef = Arc::new(sv.finish());
        let batch = RecordBatch::try_from_iter([("s", s), ("n", n), ("sv", sv_a)])?;
        let src_p = mk_p(16 << 20);
        let src_m = reg(&src_p, "src");
        src_m.try_grow(batch.get_array_memory_size())?;
        let kb = PartitionKeyBatch::new(batch, src_m);

        // Small row 0 sliced from a >4 MiB batch succeeds under a tight 16 KiB pool.
        let tight = mk_p(16 * 1024);
        let small_key = OwnedPartitionKey::try_new(Arc::clone(&kb), 0)?;
        let small_comp = small_key.compact_single_row(&reg(&tight, "tight"))?;
        assert!(small_key.same_values(&small_comp)?);
        assert!(tight.reserved() > 0 && tight.reserved() < 16 * 1024);

        // NULL row 2 preserves NULL equality and accounts memory cleanly.
        let null_key = OwnedPartitionKey::try_new(Arc::clone(&kb), 2)?;
        let null_comp = null_key.compact_single_row(&reg(&tight, "nulls"))?;
        assert!(null_key.same_values(&null_comp)?);
        assert!(null_comp.column(0).is_null(0));
        assert!(null_comp.column(1).is_null(0));
        assert!(null_comp.column(2).is_null(0));

        // Large row 1 (~4 MiB) is rejected under a 1 MiB pool with zero leaked bytes.
        let denied = mk_p(1 << 20);
        let big_key = OwnedPartitionKey::try_new(kb, 1)?;
        let err = big_key.compact_single_row(&reg(&denied, "denied"));
        assert!(matches!(err, Err(DataFusionError::ResourcesExhausted(_))));
        assert_eq!(denied.reserved(), 0);

        drop((small_key, small_comp, null_key, null_comp, big_key));
        assert_eq!(tight.reserved(), 0);
        assert_eq!(src_p.reserved(), 0);
        Ok(())
    }
}
