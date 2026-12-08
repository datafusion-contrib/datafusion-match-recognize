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

//! Ordered input is committed to the partition buffer and retained history
//! together. Selection is a separate operation so lookahead can admit data
//! without advancing the physical head being matched.

use crate::execution::common::scheduling::SliceControl;
use crate::execution::matching::PartitionKey;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Poll;

use super::InputBatch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion_hash_grouped_order::GroupedBatch;

use crate::execution::common::work::WorkGovernor;
use crate::execution::metrics::PatternMetrics;
use crate::execution::storage::buffer::{
    GroupedRanges, PartitionedBuffer, RawPhysicalHead,
};
use crate::execution::storage::collection::BatchCollection;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;

pub(crate) struct OrderedInput {
    pub(crate) buffer: PartitionedBuffer,
    pub(crate) history: SharedHistoryBuffer,
}

/// One source of physical coordinates for the unified matcher. Admitting lookahead
/// advances history without changing the selected frontier.
pub(crate) struct PhysicalInput {
    pub(crate) classification:
        Option<Arc<crate::execution::classification::MatchAwareClassification>>,
    /// Declared transport schema validated on raw admission before widening.
    pub(crate) input_schema: SchemaRef,
    /// Working schema for compact layouts whose retained history stays at the raw
    /// transport width (for example, replay-free one-row pruning, complete-partition
    /// retention, or neighbor/offset classification) and attaches derived arrays to
    /// the selected head after lookahead and replay. `None` when retained history
    /// already stores the post-order working schema.
    pub(crate) working_schema: Option<SchemaRef>,
    pub(crate) ordered: OrderedInput,
    pub(crate) governor: WorkGovernor,
    pub(crate) slice: SliceControl,
    pub(crate) memory: MemoryReservation,
    pub(crate) selected_end: usize,
    pub(crate) eof: bool,
    abort: Option<Arc<AtomicBool>>,
    selectable: bool,
    consecutive_batches: usize,
    open_group_start: Option<usize>,
}

pub(crate) struct SelectedHead {
    pub(crate) raw: RawPhysicalHead,
    pub(crate) origin: usize,
    pub(crate) end: usize,
    pub(crate) memory: MemoryReservation,
}

impl PhysicalInput {
    pub(crate) fn new(
        ordered: OrderedInput,
        governor: WorkGovernor,
        slice: SliceControl,
        memory: MemoryReservation,
        abort: Option<Arc<AtomicBool>>,
    ) -> Self {
        let input_schema = Arc::clone(ordered.history.schema());
        Self {
            classification: None,
            input_schema,
            working_schema: None,
            ordered,
            governor,
            slice,
            memory,
            abort,
            selected_end: 0,
            eof: false,
            selectable: false,
            consecutive_batches: 0,
            open_group_start: None,
        }
    }

    pub(super) async fn admit(
        &mut self,
        batch: Option<InputBatch>,
        metrics: &PatternMetrics,
    ) -> Result<()> {
        let Some(batch) = batch else {
            if self.open_group_start.is_some() {
                return datafusion::common::internal_err!(
                    "MATCH_RECOGNIZE grouped input ended inside an incomplete partition"
                );
            }
            self.eof = true;
            return Ok(());
        };
        // Bind leases first so early errors and cancellation drop their data first.
        let (shared_backing, range_memory, batch, ranges) = match batch {
            InputBatch::Ordered(batch, backing) => (backing, None, batch, None),
            InputBatch::Grouped(
                GroupedBatch {
                    batch,
                    partition_ranges,
                },
                backing,
                range_memory,
            ) => (backing, range_memory, batch, Some(partition_ranges)),
        };
        if batch.num_rows() == 0
            && ranges.as_ref().is_some_and(|ranges| !ranges.is_empty())
        {
            return datafusion::common::internal_err!(
                "MATCH_RECOGNIZE empty grouped batch contains partition ranges"
            );
        }
        if batch.num_rows() != 0 {
            metrics.input_batches.add(1);
            metrics.input_rows.add(batch.num_rows());
            // Charge slice Array objects before classification or grouped validation
            // can suspend; shared_backing covers only the original arrays/buffers.
            let memory = self.ordered.history.admit_input_with_schema(
                &batch,
                &self.input_schema,
                shared_backing.is_some(),
            )?;
            // Move the batch into this scope so it drops before its admission lease.
            let batch = batch;
            // Retain the raw view across classification so final accounting can
            // distinguish shared input buffers from newly allocated arrays.
            let shared_source = if shared_backing.is_some() {
                memory.try_grow(
                    batch.num_columns() * size_of::<datafusion::arrow::array::ArrayRef>(),
                )?;
                Some(batch.clone())
            } else {
                None
            };
            let batch = if let Some(classifier) = self
                .classification
                .clone()
                .filter(|c| self.working_schema.is_none() && !c.needs_neighbors())
            {
                let mut replacements =
                    classifier.prepare(&batch, self, &memory, None).await?;
                let target_schema = if self.ordered.history.schema().fields().len()
                    > batch.num_columns()
                {
                    Arc::clone(self.ordered.history.schema())
                } else {
                    batch.schema()
                };
                let batch = BatchCollection::replace_input_columns(
                    batch,
                    &target_schema,
                    &mut replacements,
                    &memory,
                )?;
                if shared_backing.is_none() {
                    SharedHistoryBuffer::resize_input_admission(&batch, &memory, false)?;
                }
                batch
            } else {
                batch
            };
            let grouped = ranges
                .map(|ranges| {
                    GroupedRanges::admit(
                        ranges,
                        self.ordered.history.end_index(),
                        self.open_group_start,
                        &memory,
                        range_memory,
                    )
                })
                .transpose()?;
            let aborted = || {
                self.abort
                    .as_ref()
                    .is_some_and(|signal| signal.load(Ordering::Acquire))
            };
            let (same_key, open_group_start) = self
                .ordered
                .buffer
                .admit_ordered_input(
                    batch,
                    memory,
                    shared_backing,
                    shared_source,
                    grouped,
                    &mut self.ordered.history,
                    &mut self.governor,
                    &self.slice,
                    aborted,
                )
                .await?;
            self.open_group_start = open_group_start;
            let buffer = &self.ordered.buffer;
            self.selectable |=
                buffer.is_full() || (!same_key && buffer.has_partition_by());
        } else {
            self.governor.record_completed(1, || {
                self.abort
                    .as_ref()
                    .is_some_and(|signal| signal.load(Ordering::Acquire))
            })?;
        }
        self.consecutive_batches += 1;
        let policy = self.slice.current_policy();
        if self.consecutive_batches == super::READY_INPUT_BATCHES_PER_YIELD
            || self.governor.take_yield_if_due(policy)
        {
            self.consecutive_batches = 0;
            self.slice.yield_once().await;
        }
        Ok(())
    }

    pub(super) async fn select(
        &mut self,
        open_tail: Option<&PartitionKey>,
    ) -> Result<Poll<Option<SelectedHead>>> {
        if self.selectable || self.eof {
            let aborted = || {
                self.abort
                    .as_ref()
                    .is_some_and(|signal| signal.load(Ordering::Acquire))
            };
            let (raw, memory) = self
                .ordered
                .buffer
                .select_head(
                    self.eof,
                    open_tail,
                    self.memory.new_empty(),
                    &mut self.governor,
                    &self.slice,
                    aborted,
                )
                .await?;
            if let Some(raw) = raw {
                let origin = self.selected_end;
                self.selected_end =
                    origin.checked_add(raw.num_rows()).ok_or_else(|| {
                        datafusion::common::DataFusionError::ResourcesExhausted(
                            "MATCH_RECOGNIZE physical head end exceeds usize".into(),
                        )
                    })?;
                self.selectable = self.ordered.buffer.buffered_rows() != 0;
                return Ok(Poll::Ready(Some(SelectedHead {
                    raw,
                    origin,
                    end: self.selected_end,
                    memory,
                })));
            }
            self.selectable = false;
        }
        Ok(if self.eof {
            Poll::Ready(None)
        } else {
            Poll::Pending
        })
    }

    pub(crate) async fn chunks<T>(
        &mut self,
        mut advance: impl FnMut(
            &mut OrderedInput,
            &mut dyn FnMut(usize) -> Result<()>,
        ) -> Result<Option<T>>,
    ) -> Result<T> {
        let aborted = || {
            self.abort
                .as_ref()
                .is_some_and(|signal| signal.load(Ordering::Acquire))
        };
        let mut policy = self.slice.current_policy();
        loop {
            if let Some(value) = advance(&mut self.ordered, &mut |units| {
                self.governor.record_completed(units, aborted)
            })? {
                return Ok(value);
            }
            if self.governor.take_yield_if_due(policy) {
                self.slice.yield_once().await;
                policy = self.slice.current_policy();
            }
        }
    }

    pub(crate) async fn record_work(&mut self, units: usize) -> Result<()> {
        self.governor.record_completed(units, || {
            self.abort
                .as_ref()
                .is_some_and(|signal| signal.load(Ordering::Acquire))
        })?;
        if self.governor.take_yield_if_due(self.slice.current_policy()) {
            self.slice.yield_once().await;
        }
        Ok(())
    }

    pub(crate) async fn prune(&mut self, floor: usize) -> Result<()> {
        let floor = floor.min(self.selected_end);
        self.chunks(|ordered, work| {
            Ok(ordered.history.prune_chunk(floor, work)?.then_some(()))
        })
        .await
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod admission_drop_tests {
    use super::*;
    use crate::execution::classification::{
        MatchAwareClassification, StaticClassification, StaticRule,
    };
    use datafusion::arrow::array::{Array, ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::{DataFusionError, ScalarValue};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool,
    };
    use datafusion::logical_expr::Operator;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion_hash_grouped_order::PartitionRange;
    use std::fmt::{Display, Formatter};
    use std::num::NonZeroUsize;
    use std::sync::Weak;
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug)]
    struct ObservedPool {
        inner: GreedyMemoryPool,
        source: Weak<dyn Array>,
        armed: AtomicBool,
        fail_at: AtomicUsize,
        grows: AtomicUsize,
        releases: AtomicUsize,
        premature_release: AtomicBool,
    }

    impl Display for ObservedPool {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&self.inner, formatter)
        }
    }

    impl MemoryPool for ObservedPool {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
        }
        fn shrink(&self, reservation: &MemoryReservation, bytes: usize) {
            if self.armed.load(Ordering::Relaxed) {
                self.releases.fetch_add(1, Ordering::Relaxed);
                if self.source.strong_count() != 0 {
                    self.premature_release.store(true, Ordering::Relaxed);
                }
            }
            self.inner.shrink(reservation, bytes);
        }
        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> Result<()> {
            let attempt = self.grows.fetch_add(1, Ordering::Relaxed) + 1;
            if attempt == self.fail_at.load(Ordering::Relaxed) {
                return Err(DataFusionError::ResourcesExhausted(
                    "injected admission denial".into(),
                ));
            }
            self.inner.try_grow(reservation, additional)
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> MemoryLimit {
            self.inner.memory_limit()
        }
    }

    #[tokio::test]
    async fn admission_error_and_cancellation_drop_arrays_before_leases() -> Result<()> {
        use crate::execution::classification::{ClassifiedPredicate, PredicateValidity};
        use datafusion::arrow::array::{BooleanArray, UInt64Array};
        use datafusion::arrow::datatypes::{DataType, Field, Schema};

        // Deny input admission, shared-source clone, or each finished predicate/lane/handle
        // reservation (same-width 1..=3, widening 1..=6); MAX=mid-classify, 0=after 6th grow.
        let cases = [1, 2, 3, usize::MAX].into_iter().map(|f| (false, f)).chain(
            [1, 2, 3, 4, 5, 6, usize::MAX, 0]
                .into_iter()
                .map(|f| (true, f)),
        );
        for (widen, fail_at) in cases {
            let col1: (&str, ArrayRef) = if widen {
                ("alias", Arc::new(BooleanArray::from(vec![None; 1024])))
            } else {
                ("lane", Arc::new(UInt64Array::from(vec![0; 1024])))
            };
            let batch = RecordBatch::try_from_iter([
                (
                    "value",
                    Arc::new(Int32Array::from(vec![7; 1024])) as ArrayRef,
                ),
                col1,
            ])?;
            let raw_schema = batch.schema();
            let schema = if widen {
                let mut fs = raw_schema.fields().to_vec();
                fs.push(Arc::new(Field::new("pred", DataType::Boolean, true)));
                fs.push(Arc::new(Field::new("lane", DataType::UInt64, false)));
                Arc::new(Schema::new(fs))
            } else {
                Arc::clone(&raw_schema)
            };
            let source = Arc::downgrade(batch.column(0));
            let pool = Arc::new(ObservedPool {
                inner: GreedyMemoryPool::new(1 << 20),
                source: source.clone(),
                armed: AtomicBool::new(false),
                fail_at: AtomicUsize::new(usize::MAX),
                grows: AtomicUsize::new(0),
                releases: AtomicUsize::new(0),
                premature_release: AtomicBool::new(false),
            });
            let native_pool: Arc<dyn MemoryPool> = pool.clone();
            let memory =
                MemoryConsumer::new("ordered-input-drop-test").register(&native_pool);
            let mut input = PhysicalInput::new(
                OrderedInput {
                    buffer: PartitionedBuffer::new(Arc::clone(&schema), vec![], 1),
                    history: SharedHistoryBuffer::new(schema, memory.new_empty()),
                },
                WorkGovernor::default(),
                SliceControl::for_test_budget(NonZeroUsize::MIN),
                memory,
                None,
            );
            input.input_schema = raw_schema;
            let p = |bit, output, symbols, validity| ClassifiedPredicate {
                bit,
                output,
                symbols,
                validity,
                ..Default::default()
            };
            let mut rules = vec![StaticRule::Literal(
                0,
                Operator::Eq,
                ScalarValue::Int32(Some(7)),
            )];
            let predicates = if widen {
                rules.push(StaticRule::Literal(
                    0,
                    Operator::Gt,
                    ScalarValue::Int32(Some(0)),
                ));
                vec![
                    p(1, 1, 2, PredicateValidity::NonNull),
                    p(2, 2, 4, PredicateValidity::Column(0)),
                ]
            } else {
                vec![]
            };
            input.classification = Some(Arc::new(MatchAwareClassification {
                demanded: vec![],
                offsets_only_demanded: false,
                classifier: Arc::new(
                    StaticClassification::for_predicates(rules).unwrap(),
                ),
                predicates,
                eager: 0,
                lane_column: Some(if widen { 3 } else { 1 }),
                required: 0,
            }));
            let baseline = pool.reserved();
            let backing = input.memory.new_empty();
            backing.try_grow(batch.get_array_memory_size())?;
            let ranges = vec![PartitionRange {
                start: 0,
                end: 1024,
                is_complete: true,
            }];
            let range_memory = input.memory.new_empty();
            range_memory.try_grow(ranges.capacity() * size_of::<PartitionRange>())?;
            let batch = InputBatch::Grouped(
                GroupedBatch {
                    batch,
                    partition_ranges: ranges,
                },
                Some(Arc::new(backing)),
                Some(range_memory),
            );
            pool.grows.store(0, Ordering::Relaxed);
            pool.fail_at.store(
                if fail_at == 0 { usize::MAX } else { fail_at },
                Ordering::Relaxed,
            );
            pool.armed.store(fail_at != 0, Ordering::Relaxed);
            let metrics = PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
            let mut admitting = Box::pin(input.admit(Some(batch), &metrics));
            if fail_at == usize::MAX {
                assert!(futures::poll!(admitting.as_mut()).is_pending());
                assert!(source.strong_count() > 0);
                assert_eq!(pool.releases.load(Ordering::Relaxed), 0);
            } else if fail_at == 0 {
                while pool.grows.load(Ordering::Relaxed) < 6 {
                    assert!(futures::poll!(admitting.as_mut()).is_pending());
                }
                assert!(source.strong_count() > 0 && pool.reserved() > baseline);
                pool.armed.store(true, Ordering::Relaxed);
            } else {
                assert!(matches!(
                    admitting.as_mut().await,
                    Err(DataFusionError::ResourcesExhausted(_))
                ));
                assert_eq!(pool.grows.load(Ordering::Relaxed), fail_at);
            }
            drop(admitting);
            pool.armed.store(false, Ordering::Relaxed);
            assert!(pool.releases.load(Ordering::Relaxed) > 0);
            assert!(
                !pool.premature_release.load(Ordering::Relaxed),
                "widen={widen} fail_at={fail_at}"
            );
            assert!(source.upgrade().is_none());
            assert_eq!(pool.reserved(), baseline);
            assert_eq!(input.ordered.history.end_index(), 0);
            assert_eq!(input.ordered.buffer.buffered_rows(), 0);
        }
        Ok(())
    }
}
