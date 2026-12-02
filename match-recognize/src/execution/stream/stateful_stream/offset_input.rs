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

//! Bind matcher-private row sources from ordered history. Only leaf values
//! move here. Checked arithmetic and short circuiting stay in the predicate.
use super::{AwareEngine, PhysicalInput, SelectedHead};
use crate::execution::classification::{
    NavigationInput, Neighbor, OffsetColumns, fill_offset_default,
};
use crate::execution::common::memory::try_reserve_accounted;
use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
use crate::execution::storage::buffer::HeadPartitions;
use crate::execution::storage::collection::BatchCollection;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use datafusion::arrow::array::{ArrayRef, BooleanArray, BooleanBufferBuilder};
use datafusion::arrow::buffer::BooleanBuffer;
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::utils::proxy::VecAllocExt;
use datafusion::common::{Result, ScalarValue};
use datafusion::execution::memory_pool::MemoryReservation;
use std::ops::Range;

/// Clip lookbehind to the anchor's partition within retained history.
fn partition_start(
    history: &SharedHistoryBuffer,
    keyed: bool,
    anchor: usize,
    mut start: usize,
) -> Result<usize> {
    if !keyed || start == anchor {
        return Ok(start);
    }
    let (batch, row) = history.locate(anchor)?;
    if let Some((first, _)) = history.group_bounds(batch, row) {
        return Ok(start.max(first));
    }
    let key = history.key_rows(batch).key(row)?;
    let equal = |at| -> Result<bool> {
        let (b, i) = history.locate(at)?;
        key.same_values(history.key_rows(b).key(i)?.as_ref())
    };
    if !equal(start)? {
        let mut hi = anchor;
        while start < hi {
            let mid = start + (hi - start) / 2;
            if equal(mid)? {
                hi = mid;
            } else {
                start = mid + 1;
            }
        }
    }
    Ok(start)
}

impl AwareEngine {
    pub(super) fn offset_retention_floor(
        &self,
        retained_floor: usize,
        end: usize,
        closed: bool,
    ) -> Result<usize> {
        let previous = self.offsets.as_ref().map_or(0, |n| n.previous);
        if previous == 0 {
            return Ok(retained_floor);
        }
        let history = &self.input.ordered.history;
        let keyed = self.input.ordered.buffer.has_partition_by();
        let mut floor = retained_floor;
        // Replayed heads start at `retained_floor` and still need `PREV`
        // neighbors inside that retained row's own partition.
        if retained_floor < end && retained_floor >= history.head_index() {
            let replay_floor = partition_start(
                history,
                keyed,
                retained_floor,
                retained_floor
                    .saturating_sub(previous)
                    .max(history.head_index()),
            )?;
            floor = floor.min(replay_floor);
        }
        // Future offsets need only the trailing open partition. Closed keys
        // must not remain pinned by a large PREV distance for a later key.
        if !closed && end > history.head_index() {
            let tail_floor = partition_start(
                history,
                keyed,
                end - 1,
                end.saturating_sub(previous).max(history.head_index()),
            )?;
            floor = floor.min(tail_floor);
        }
        Ok(floor)
    }

    pub(super) fn offsets_ready(&self, head: &SelectedHead) -> Result<bool> {
        let following = self.offsets.as_ref().map_or(0, |n| n.following);
        if following == 0
            || head.raw.end().ends_partition()
            || self.input.eof
            || head.end == head.origin
        {
            return Ok(true);
        }
        let target = head.end.saturating_add(following);
        let history = &self.input.ordered.history;
        let available = history.end_index();
        if available >= target {
            return Ok(true);
        }
        Ok(history
            .partition_end(
                head.end - 1,
                head.end..available,
                self.input.ordered.buffer.has_partition_by(),
            )?
            .is_some())
    }
}

pub(super) async fn prepare(
    input: &mut PhysicalInput,
    offsets: &OffsetColumns,
    collection: BatchCollection,
    head: &HeadPartitions,
    origin: usize,
    memory: MemoryReservation,
) -> Result<(BatchCollection, MemoryReservation)> {
    // Drop `memory` last, after `collection` releases its buffers on early exit.
    let memory = memory;
    let collection = collection;
    let working_schema = input
        .working_schema
        .clone()
        .unwrap_or_else(|| collection.schema().clone());
    let rows = collection.num_rows();
    if rows == 0 {
        return Ok((BatchCollection::empty(working_schema), memory));
    }
    let history = &input.ordered.history;
    let keyed = input.ordered.buffer.has_partition_by();
    let end = origin + rows;
    let first = partition_start(
        history,
        keyed,
        origin,
        origin
            .saturating_sub(offsets.previous)
            .max(history.head_index()),
    )?;
    let available = end
        .saturating_add(offsets.following)
        .min(history.end_index());
    let last = if keyed && end < available {
        history
            .partition_end(end - 1, end..available, keyed)?
            .unwrap_or(available)
            .min(available)
    } else {
        available
    };
    let classifier = input
        .classification
        .clone()
        .filter(|c| input.working_schema.is_some() || c.needs_neighbors());

    let mut views = Vec::new();
    let mut replacements = Vec::new();
    try_reserve_accounted(&mut views, &memory, offsets.columns.len(), "offset views")?;
    let mut result = BatchCollection::empty(working_schema.clone());
    let mut batch_start = 0;
    let partition_extent = first..last;
    let source_schema = collection.schema().clone();
    // Fixed-width/boolean defaulted offsets fill interior partition boundaries
    // in place via `zip` so thousands of short partitions still share one view.
    // Variable-width/nested defaulted offsets split at key boundaries so repeated
    // large defaults stay bounded per partition.
    let split_on_partition = offsets.columns.iter().any(|(_, n)| {
        n.shift != 0
            && n.default.as_deref().is_some_and(|d| {
                !d.is_null()
                    && !((d.data_type().is_primitive()
                        || matches!(d.data_type(), DataType::Boolean))
                        && &d.data_type() == source_schema.field(n.column).data_type())
            })
    });
    for batch in collection.into_batches() {
        let len = batch.num_rows();
        let range = batch_start..batch_start + len;
        let classified = if let Some(classifier) = &classifier {
            let context = NavigationInput {
                origin,
                ranges: &head.ranges,
                first_start: first,
                last_end: last,
            };
            classifier
                .prepare(&batch, input, &memory, Some((batch_start, context)))
                .await?
        } else {
            Vec::new()
        };
        try_reserve_accounted(
            &mut replacements,
            &memory,
            offsets.columns.len().saturating_add(classified.len()),
            "offset replacements",
        )?;
        let skip_offsets = classifier.as_ref().is_some_and(|c| {
            c.offsets_only_demanded
                && c.demanded.iter().all(|p| {
                    classified
                        .iter()
                        .any(|(slot, array)| *slot == p.output && array.null_count() == 0)
                })
        });
        let mut source = Some(batch);
        let mut at = range.start;
        while at < range.end {
            let native = source.as_ref().expect("remaining native input");
            let coordinate = origin + at;
            let max_len = range.end - at;
            // A native batch may need several views when an offset crosses an
            // Arrow buffer boundary. Interior partition boundaries only mask
            // validity or fill fixed-width defaults; thousands of short
            // partitions still share one view.
            let mut run = max_len;
            let local_extent = if split_on_partition && head.ranges.len() > 1 {
                // Non-primitive defaulted offsets split at a key boundary so a
                // valid NULL stays a slice of the source and only missing
                // targets are filled.
                let index = head.ranges.partition_point(|r| r.end <= at);
                let group = &head.ranges[index];
                run = run.min(group.end - at);
                let lower = if index == 0 {
                    first
                } else {
                    origin + group.start
                };
                let upper = if index + 1 == head.ranges.len() {
                    last
                } else {
                    origin + group.end
                };
                lower..upper
            } else {
                partition_extent.clone()
            };
            for (slot, neighbor) in offsets.columns.iter().filter(|_| !skip_offsets) {
                let (array, available) = offset_span(
                    &input.ordered.history,
                    native,
                    origin + range.start,
                    &local_extent,
                    coordinate,
                    neighbor,
                    run,
                )?;
                run = run.min(available);
                views.push((*slot, neighbor, array.map(|(a, row)| (a.clone(), row))));
            }
            for (slot, neighbor, source) in views.drain(..) {
                let value = if let Some((array, start)) = source {
                    let sliced = array.slice(start, run);
                    if split_on_partition {
                        sliced
                    } else {
                        apply_partition_validity(
                            input,
                            sliced,
                            neighbor.shift,
                            neighbor.default.as_deref(),
                            at..at + run,
                            head,
                            origin,
                            &partition_extent,
                            &memory,
                        )
                        .await?
                    }
                } else if let Some(default) = &neighbor.default {
                    let array = fill_offset_default(default, run, &memory)?;
                    input.record_work(run).await?;
                    array
                } else {
                    // Missing neighbors need only a validity mask. Retain the
                    // current row's payload even for binary, nested or decimal arrays.
                    let array =
                        native.column(neighbor.column).slice(at - range.start, run);
                    if array.data_type() == &DataType::Null {
                        array
                    } else {
                        let mask = BooleanArray::new(BooleanBuffer::new_set(run), None);
                        mask_missing(&array, &mask, &memory)?
                    }
                };
                replacements.push((slot, value));
            }
            for (slot, array) in &classified {
                replacements.push((*slot, array.slice(at - range.start, run)));
            }
            let raw = if run == len {
                source.take().expect("whole native input")
            } else {
                memory.try_grow(size_of_val(native.columns()))?;
                native.slice(at - range.start, run)
            };
            let batch = BatchCollection::replace_input_columns(
                raw,
                &working_schema,
                &mut replacements,
                &memory,
            )?;
            result.push_input_view(batch, &memory)?;
            at += run;
            input.record_work(1).await?;
        }
        batch_start = range.end;
    }
    let scratch_bytes = views.allocated_size() + replacements.allocated_size();
    drop(views);
    drop(replacements);
    memory.shrink(scratch_bytes);
    Ok((result, memory))
}

/// Resolve the shifted index directly against this native batch. Only the
/// cross-batch pieces need to locate a retained history batch.
fn offset_span<'a>(
    history: &'a SharedHistoryBuffer,
    native: &'a RecordBatch,
    native_start: usize,
    extent: &Range<usize>,
    row: usize,
    neighbor: &Neighbor,
    count: usize,
) -> Result<(Option<(&'a ArrayRef, usize)>, usize)> {
    if let Ok(shift) = isize::try_from(neighbor.shift)
        && let Some(target) = row.checked_add_signed(shift)
        && extent.contains(&target)
        && let Some(local) = target
            .checked_sub(native_start)
            .filter(|&i| i < native.num_rows())
    {
        return Ok((
            Some((native.column(neighbor.column), local)),
            count
                .min(native.num_rows() - local)
                .min(extent.end - target),
        ));
    }
    neighbor.span(history, extent, row, count)
}

fn mask_missing(
    array: &ArrayRef,
    mask: &BooleanArray,
    memory: &MemoryReservation,
) -> Result<ArrayRef> {
    let masked = Neighbor::mask_array_with_nulls(array, mask)?;
    memory.try_grow(masked.get_array_memory_size())?;
    Ok(masked)
}

fn fill_missing(
    array: &ArrayRef,
    mask: &BooleanArray,
    default: &ScalarValue,
    memory: &MemoryReservation,
) -> Result<ArrayRef> {
    let scalar = default.to_scalar()?;
    let filled = zip(mask, &scalar, array)?;
    memory.try_grow(filled.get_array_memory_size())?;
    Ok(filled)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the selected head and its two absolute edge bounds delimit partition-safe offset reads"
)]
async fn apply_partition_validity(
    input: &mut PhysicalInput,
    array: ArrayRef,
    shift: i64,
    default: Option<&ScalarValue>,
    rows: Range<usize>,
    head: &HeadPartitions,
    origin: usize,
    extent: &Range<usize>,
    memory: &MemoryReservation,
) -> Result<ArrayRef> {
    if head.ranges.len() <= 1 || shift == 0 || array.data_type() == &DataType::Null {
        return Ok(array);
    }
    let distance = shift.unsigned_abs() as usize;
    let mut index = head.ranges.partition_point(|r| r.end <= rows.start);
    let mut at = rows.start;
    let mut missing = None;

    input
        .chunks(|_, work| {
            if at == rows.end {
                return Ok(Some(()));
            }
            for _ in 0..COARSE_WORK_BATCH_SIZE {
                let span = &head.ranges[index];
                let stop = rows.end.min(span.end);
                let begin = origin + at;
                let end = origin + stop;
                let lower = if index == 0 {
                    extent.start
                } else {
                    origin + span.start
                };
                let upper = if index + 1 == head.ranges.len() {
                    extent.end
                } else {
                    origin + span.end
                };
                let valid = if shift < 0 {
                    begin.max(lower.saturating_add(distance)).min(end)..end
                } else {
                    begin..end.min(upper.saturating_sub(distance)).max(begin)
                };
                let before = valid.start - begin;
                let after = end - valid.end;
                if before + after != 0 && missing.is_none() {
                    let mut mask = BooleanBufferBuilder::new(rows.len());
                    mask.append_n(at - rows.start, false);
                    missing = Some(mask);
                }
                if let Some(mask) = &mut missing {
                    mask.append_n(before, true);
                    mask.append_n(valid.len(), false);
                    mask.append_n(after, true);
                }
                at = stop;
                index += 1;
                work(1)?;
                if at == rows.end {
                    break;
                }
            }
            Ok(None)
        })
        .await?;
    let Some(mut missing) = missing else {
        return Ok(array);
    };
    let mask = BooleanArray::new(missing.finish(), None);
    let masked = match default {
        Some(value) if !value.is_null() => fill_missing(&array, &mask, value, memory),
        _ => mask_missing(&array, &mask, memory),
    };
    drop(mask);
    if default.is_some_and(|v| !v.is_null()) && masked.is_ok() {
        input.record_work(rows.len()).await?;
    }
    masked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::common::scheduling::SliceControl;
    use crate::execution::storage::buffer::{PartitionedBuffer, PhysicalHeadEnd};
    use crate::execution::stream::ordered_input::OrderedInput;
    use datafusion::arrow::array::{AsArray, Int32Array};
    use datafusion::arrow::datatypes::{Field, Int32Type, Schema};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::{num::NonZeroUsize, sync::Arc};

    #[test]
    fn view_masks_share_buffers_and_account_retained_arrays() -> Result<()> {
        use datafusion::arrow::array::{Array, StringViewArray};
        use datafusion::arrow::buffer::Buffer;

        let text = "an out-of-line string";
        let source = StringViewArray::from(vec![
            Some(text),
            Some(text),
            None,
            Some(text),
            Some(text),
            Some(text),
        ]);
        let source = source.slice(1, 4);
        let (_, table, _) = source.clone().into_parts();
        let views = source.views().clone();
        let binary = source.clone().to_binary_view();
        // The last NULL mask has a true value bit: it must still pass through.
        let mask = BooleanArray::new(
            BooleanBuffer::new(Buffer::from_slice_ref([0b11010_u8]), 0, 5),
            Some(vec![true, true, true, true, false].into()),
        )
        .slice(1, 4);
        for array in [Arc::new(source) as ArrayRef, Arc::new(binary)] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
            let memory = MemoryConsumer::new("view mask").register(&pool);
            let output = mask_missing(&array, &mask, &memory)?;
            let (actual_views, actual_buffers) = match output.data_type() {
                DataType::Utf8View => {
                    let view = output.as_string_view();
                    let (_, buffers, _) = view.clone().into_parts();
                    (view.views(), buffers)
                }
                _ => {
                    let view = output.as_binary_view();
                    let (_, buffers, _) = view.clone().into_parts();
                    (view.views(), buffers)
                }
            };
            assert!(Arc::ptr_eq(&table, &actual_buffers));
            assert_eq!(views.as_ptr(), actual_views.as_ptr());
            assert_eq!(
                (0..4).map(|i| output.is_null(i)).collect::<Vec<_>>(),
                [true, true, true, false]
            );
            assert_eq!(memory.size(), output.get_array_memory_size());
            drop(output);
            drop(memory);
            assert_eq!(pool.reserved(), 0);
        }
        Ok(())
    }

    fn first_i32(batch: &RecordBatch, slot: usize) -> Option<i32> {
        batch
            .column(slot)
            .as_primitive::<Int32Type>()
            .iter()
            .next()
            .expect("offset test batch has a row")
    }

    #[tokio::test]
    async fn offset_batches_release_memory_on_denial_and_yield() -> Result<()> {
        const WIDTH: usize = 512;
        let schema = Arc::new(Schema::new(
            (0..WIDTH)
                .map(|i| Field::new(format!("c{i}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        ));
        let inputs = [7, 9].map(|v| {
            let columns = (0..WIDTH)
                .map(|_| Arc::new(Int32Array::from(vec![v])) as ArrayRef)
                .collect();
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        });
        let state = new_unbounded_state_memory();
        let mut history = SharedHistoryBuffer::new(schema.clone(), state.new_empty());
        for batch in &inputs {
            history.append(batch.clone())?;
        }
        let mut input = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(schema.clone(), vec![], 1),
                history,
            },
            Default::default(),
            SliceControl::for_test_budget(NonZeroUsize::MIN),
            state.new_empty(),
            None,
        );
        let offsets = OffsetColumns {
            columns: vec![
                (
                    1,
                    Neighbor {
                        column: 0,
                        shift: -1,
                        default: None,
                    },
                ),
                (
                    2,
                    Neighbor {
                        column: 0,
                        shift: 1,
                        default: Some(Arc::new((-9_i32).into())),
                    },
                ),
            ],
            previous: 1,
            following: 1,
        };
        let head = HeadPartitions {
            ranges: std::iter::once(0..2).collect(),
            end: PhysicalHeadEnd::InputEnd,
            continues_tail: false,
            open_key: None,
        };

        let prepare_offsets =
            async |input: &mut PhysicalInput,
                   offsets: &OffsetColumns,
                   memory: &MemoryReservation| {
                let collection =
                    BatchCollection::try_new(inputs.to_vec(), schema.clone())?;
                prepare(input, offsets, collection, &head, 0, memory.new_empty()).await
            };

        let limit = 4096;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let memory = MemoryConsumer::new("offset-test").register(&pool);
        let blocker = memory.new_empty();
        blocker.try_grow(limit)?;
        assert!(matches!(
            prepare_offsets(&mut input, &offsets, &memory).await,
            Err(datafusion::common::DataFusionError::ResourcesExhausted(message)) if message.contains("offset views")
        ));
        drop(blocker);
        assert_eq!(pool.reserved(), 0);

        let mut pending = Box::pin(prepare_offsets(&mut input, &offsets, &memory));
        assert!(futures::poll!(&mut pending).is_pending());
        assert!(pool.reserved() > 0);
        drop(pending);
        assert_eq!(pool.reserved(), 0);

        let (result, retained) = prepare_offsets(&mut input, &offsets, &memory).await?;
        for (batch, (before, after)) in [(None, Some(9)), (Some(7), Some(-9))]
            .into_iter()
            .enumerate()
        {
            for (slot, expected) in [(1, before), (2, after)] {
                assert_eq!(first_i32(result.batch(batch), slot), expected);
            }
        }
        assert!(retained.size() > 0);
        assert_eq!(pool.reserved(), retained.size());
        drop(result);
        drop(retained);
        assert_eq!(pool.reserved(), 0);

        // Interleave an offset and a classifier in the working suffix. History
        // and the raw prefix keep their original width and array identities.
        use crate::execution::classification::{
            ClassifiedPredicate, MatchAwareClassification, PredicateValidity,
        };
        use crate::execution::classification::{StaticClassification, StaticRule};
        let mut fields = schema.fields().to_vec();
        fields.push(Arc::new(Field::new("previous", DataType::Int32, true)));
        fields.push(Arc::new(Field::new("guard", DataType::Boolean, true)));
        let working = Arc::new(Schema::new(fields));
        input.working_schema = Some(working.clone());
        input.classification = Some(Arc::new(MatchAwareClassification {
            demanded: Vec::new(),
            offsets_only_demanded: false,
            classifier: Arc::new(
                StaticClassification::for_predicates(vec![StaticRule::Literal(
                    0,
                    datafusion::logical_expr::Operator::Gt,
                    7_i32.into(),
                )])
                .unwrap(),
            ),
            predicates: vec![ClassifiedPredicate {
                output: WIDTH + 1,
                bit: 1,
                validity: PredicateValidity::Column(0),
                ..Default::default()
            }],
            eager: 0,
            lane_column: None,
            required: 0,
        }));
        let shifted = OffsetColumns {
            columns: vec![(
                WIDTH,
                Neighbor {
                    column: 0,
                    shift: -1,
                    default: None,
                },
            )],
            previous: 1,
            following: 0,
        };
        let denied = prepare_offsets(&mut input, &shifted, &memory).await;
        assert!(matches!(
            denied,
            Err(datafusion::common::DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(pool.reserved(), 0);
        let (adapted, _lease) = prepare_offsets(&mut input, &shifted, &state).await?;
        assert_eq!(adapted.schema(), &working);
        for (i, prev) in [None, Some(7)].into_iter().enumerate() {
            let batch = adapted.batch(i);
            assert!(Arc::ptr_eq(batch.column(0), inputs[i].column(0)));
            assert_eq!(first_i32(batch, WIDTH), prev);
            assert_eq!(
                batch.column(WIDTH + 1).as_boolean().iter().next(),
                Some(Some(i == 1))
            );
            assert_eq!(input.ordered.history.batch(i).num_columns(), WIDTH);
        }
        Ok(())
    }
    #[test]
    fn offset_default_payload_is_admitted_before_materializing() -> Result<()> {
        use datafusion::common::{DataFusionError, ScalarValue};
        let long = "δ".repeat(16_384);
        let rows = COARSE_WORK_BATCH_SIZE;
        let defaults = [
            ScalarValue::Utf8(Some(long.clone())),
            ScalarValue::LargeUtf8(Some(long.clone())),
            ScalarValue::Binary(Some(long.as_bytes().to_vec())),
            ScalarValue::LargeBinary(Some(long.as_bytes().to_vec())),
            ScalarValue::Utf8View(Some(long.clone())),
            ScalarValue::BinaryView(Some(long.into_bytes())),
            ScalarValue::Utf8View(Some("out-of-line default".to_owned())),
        ];
        for default in defaults {
            for limit in [1, 8192] {
                let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
                let memory = MemoryConsumer::new("offset default").register(&pool);
                assert!(matches!(
                    fill_offset_default(&default, rows, &memory),
                    Err(DataFusionError::ResourcesExhausted(_))
                ));
                assert_eq!(pool.reserved(), 0);
            }
            let memory = new_unbounded_state_memory();
            let array = fill_offset_default(&default, rows, &memory)?;
            assert_eq!(ScalarValue::try_from_array(&array, rows - 1)?, default);
            assert!(memory.size() >= array.get_buffer_memory_size());
        }
        Ok(())
    }

    #[tokio::test]
    async fn utf8_offsets_mask_missing_neighbors_and_preserve_source_nulls() -> Result<()>
    {
        use datafusion::arrow::array::StringArray;

        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)]));
        let strings = StringArray::from(vec![
            Some("α"),
            None,
            Some("partition end"),
            Some("東京"),
            Some("last"),
        ]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)])?;
        let state = new_unbounded_state_memory();
        let mut history = SharedHistoryBuffer::new(schema.clone(), state.new_empty());
        history.append(batch.clone())?;
        let mut input = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(schema.clone(), vec![], 5),
                history,
            },
            Default::default(),
            SliceControl::for_test_budget(NonZeroUsize::MIN),
            state.new_empty(),
            None,
        );
        let offsets = OffsetColumns {
            columns: vec![(
                0,
                Neighbor {
                    column: 0,
                    shift: -1,
                    default: None,
                },
            )],
            previous: 1,
            following: 0,
        };
        let head = HeadPartitions {
            ranges: vec![0..3, 3..5],
            continues_tail: false,
            end: PhysicalHeadEnd::InputEnd,
            open_key: None,
        };
        let (views, _retained) = prepare(
            &mut input,
            &offsets,
            BatchCollection::try_new(vec![batch], schema)?,
            &head,
            0,
            state.new_empty(),
        )
        .await?;
        let actual: Vec<_> = (0..views.num_batches())
            .flat_map(|i| views.batch(i).column(0).as_string::<i32>().iter())
            .collect();
        assert_eq!(actual, [None, Some("α"), None, None, Some("東京")]);
        Ok(())
    }

    #[tokio::test]
    async fn offsets_share_sliced_payloads_across_heads_batches_and_partitions()
    -> Result<()> {
        use datafusion::arrow::array::{DictionaryArray, Int8Array, StringArray};
        use datafusion::arrow::datatypes::Int8Type;
        use datafusion::common::ScalarValue;

        // The selected head starts and ends inside retained history. Mixed
        // group lengths exercise both sides of every offset, including groups
        // shorter than the shift and interior keys that share a native batch.
        let origin = 4;
        let end = 36;
        let lengths = [3, 2, 6, 1, 2, 7, 2, 9];
        let mut pos = 0;
        let ranges: Vec<_> = lengths
            .into_iter()
            .map(|len| {
                let start = pos;
                pos += len;
                start..pos
            })
            .collect();
        let head = HeadPartitions {
            ranges,
            continues_tail: true,
            end: PhysicalHeadEnd::InputEnd,
            open_key: None,
        };
        assert_eq!(pos, end - origin);
        let dictionaries: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
            Int8Array::from_iter((0..45).map(|i| (i % 9 != 0).then_some((i % 3) as i8))),
            Arc::new(StringArray::from(vec![Some("west"), None, Some("east")])),
        )?);
        let nums: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..45).map(|i| (i % 7 != 0).then_some(i)),
        ));
        let flags: ArrayRef = Arc::new(BooleanArray::from_iter(
            (0..45).map(|i| (i % 5 != 0).then_some(i % 3 == 0)),
        ));
        let text: ArrayRef = Arc::new(StringArray::from_iter(
            (0..45).map(|i| (i % 4 != 0).then(|| format!("p{i}"))),
        ));
        let times: ArrayRef = Arc::new(
            datafusion::arrow::array::TimestampMicrosecondArray::from_iter(
                (0..45).map(|i| (i % 7 != 0).then_some(i * 1_000_000)),
            ),
        );
        let mut source = vec![
            nums,
            flags,
            text,
            dictionaries,
            times,
            Arc::new(datafusion::arrow::array::NullArray::new(45)),
        ];
        for ty in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::Decimal128(18, 3),
            DataType::Date32,
        ] {
            source.push(datafusion::arrow::compute::cast(&source[0], &ty)?);
        }
        let source: Vec<_> = source.into_iter().map(|a| a.slice(2, 41)).collect();
        let schema = Arc::new(Schema::new(
            source
                .iter()
                .enumerate()
                .map(|(i, a)| Field::new(format!("c{i}"), a.data_type().clone(), true))
                .collect::<Vec<_>>(),
        ));
        let all = RecordBatch::try_new(schema.clone(), source.to_vec())?;
        let mut working = schema.fields().to_vec();
        let mut offsets = OffsetColumns::default();
        for (i, array) in source.iter().enumerate() {
            for shift in [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5] {
                offsets.columns.push((
                    working.len(),
                    Neighbor {
                        column: i,
                        shift,
                        default: None,
                    },
                ));
                working.push(Arc::new(Field::new(
                    format!("offset_{i}_{shift}"),
                    array.data_type().clone(),
                    true,
                )));
            }
        }
        offsets.previous = 5;
        offsets.following = 5;
        let working = Arc::new(Schema::new(working));
        let sizes = [(1, 1), (2, 2), (3, 3), (7, 7), (8192, 1)];
        for (defaults, size, budget) in [false, true]
            .into_iter()
            .flat_map(|d| sizes.map(|(size, budget)| (d, size, budget)))
        {
            for (_, n) in &mut offsets.columns {
                if defaults
                    && !matches!(
                        source[n.column].data_type(),
                        DataType::Dictionary(..) | DataType::Null
                    )
                {
                    let value = ScalarValue::try_from_array(&source[n.column], 0)?;
                    assert!(!value.is_null());
                    n.default = Some(Arc::new(value));
                }
            }
            let state = new_unbounded_state_memory();
            let mut history = SharedHistoryBuffer::new(schema.clone(), state.new_empty());
            let mut selected = Vec::new();
            for i in (0..all.num_rows()).step_by(size) {
                let stop = (i + size).min(all.num_rows());
                history.append(all.slice(i, stop - i))?;
                let from = i.max(origin);
                let to = stop.min(end);
                if from < to {
                    selected.push(all.slice(from, to - from));
                }
            }
            let mut input = PhysicalInput::new(
                OrderedInput {
                    buffer: PartitionedBuffer::new(schema.clone(), vec![], size),
                    history,
                },
                Default::default(),
                SliceControl::for_test_budget(NonZeroUsize::new(budget).unwrap()),
                state.new_empty(),
                None,
            );
            input.working_schema = Some(working.clone());
            let (views, _retained) = prepare(
                &mut input,
                &offsets,
                BatchCollection::try_new(selected, schema.clone())?,
                &head,
                origin,
                state.new_empty(),
            )
            .await?;
            // For a large native batch only shifts at the retained history
            // ends can split it. The eight partitions add no physical batches.
            if size == 8192 && !defaults {
                assert!(
                    views.num_batches() <= offsets.previous + offsets.following + 1,
                    "views {}",
                    views.num_batches()
                );
            }
            for r in 0..pos {
                let group = head.ranges.partition_point(|p| p.end <= r);
                let low = if group == 0 {
                    0
                } else {
                    origin + head.ranges[group].start
                };
                let high = if group + 1 == head.ranges.len() {
                    all.num_rows()
                } else {
                    origin + head.ranges[group].end
                };
                let (batch, local) = views.locate(r);
                for (slot, n) in &offsets.columns {
                    let col = views.batch(batch).column(*slot);
                    let got = ScalarValue::try_from_array(col, local)?;
                    let target = (origin + r)
                        .checked_add_signed(n.shift as isize)
                        .filter(|t| (low..high).contains(t));
                    if let Some(t) = target {
                        assert_eq!(
                            got,
                            ScalarValue::try_from_array(&source[n.column], t)?,
                            "size={size} row={r} col={} shift={}",
                            n.column,
                            n.shift
                        );
                        if n.column == 0 {
                            assert_eq!(
                                col.as_primitive::<Int32Type>()
                                    .values()
                                    .as_ptr()
                                    .wrapping_add(local),
                                source[0]
                                    .as_primitive::<Int32Type>()
                                    .values()
                                    .as_ptr()
                                    .wrapping_add(t)
                            );
                        }
                    } else if let Some(default) = &n.default {
                        assert_eq!(
                            &got,
                            default.as_ref(),
                            "size={size} row={r} col={} shift={}",
                            n.column,
                            n.shift
                        );
                    } else {
                        assert!(
                            got.is_null(),
                            "size={size} row={r} col={} shift={}",
                            n.column,
                            n.shift
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn primitive_defaulted_offsets_share_single_view_across_partitions()
    -> Result<()> {
        use datafusion::arrow::array::Float64Array;
        use datafusion::common::{DataFusionError, ScalarValue};

        let lengths = [1usize, 3, 2, 5, 1, 4, 2, 6];
        let mut pos = 0;
        let ranges: Vec<_> = lengths
            .into_iter()
            .map(|len| {
                let start = pos;
                pos += len;
                start..pos
            })
            .collect();
        let total = pos;
        let head = HeadPartitions {
            ranges: ranges.clone(),
            continues_tail: false,
            end: PhysicalHeadEnd::InputEnd,
            open_key: None,
        };
        let vals: ArrayRef = Arc::new(Float64Array::from_iter(
            (0..total).map(|i| (i % 4 != 1).then_some(i as f64 * 10.0)),
        ));
        let flags: ArrayRef = Arc::new(BooleanArray::from_iter(
            (0..total).map(|i| (i % 5 != 2).then_some(i % 2 == 0)),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Float64, true),
            Field::new("f", DataType::Boolean, true),
        ]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![vals.clone(), flags.clone()])?;
        let mut working = schema.fields().to_vec();
        working.push(Arc::new(Field::new("prev_p", DataType::Float64, true)));
        working.push(Arc::new(Field::new("next_p", DataType::Float64, true)));
        working.push(Arc::new(Field::new("prev_f", DataType::Boolean, true)));
        let working = Arc::new(Schema::new(working));
        let offsets = OffsetColumns {
            columns: vec![
                (
                    2,
                    Neighbor {
                        column: 0,
                        shift: -1,
                        default: Some(Arc::new(ScalarValue::Float64(Some(-1.0)))),
                    },
                ),
                (
                    3,
                    Neighbor {
                        column: 0,
                        shift: 1,
                        default: Some(Arc::new(ScalarValue::Float64(Some(999.0)))),
                    },
                ),
                (
                    4,
                    Neighbor {
                        column: 1,
                        shift: -2,
                        default: Some(Arc::new(ScalarValue::Boolean(Some(true)))),
                    },
                ),
            ],
            previous: 2,
            following: 1,
        };
        let state = new_unbounded_state_memory();
        let mut history = SharedHistoryBuffer::new(schema.clone(), state.new_empty());
        history.append(batch.clone())?;
        let mut input = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(schema.clone(), vec![], 8192),
                history,
            },
            Default::default(),
            SliceControl::for_test_budget(NonZeroUsize::new(1).unwrap()),
            state.new_empty(),
            None,
        );
        input.working_schema = Some(working.clone());
        // Tight pool must deny cleanly without leaking reserved memory.
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128));
        let tiny_mem = MemoryConsumer::new("tiny").register(&tiny_pool);
        assert!(matches!(
            prepare(
                &mut input,
                &offsets,
                BatchCollection::try_new(vec![batch.clone()], schema.clone())?,
                &head,
                0,
                tiny_mem.new_empty(),
            )
            .await,
            Err(DataFusionError::ResourcesExhausted(_))
        ));
        assert_eq!(tiny_pool.reserved(), 0);

        let collection = BatchCollection::try_new(vec![batch], schema.clone())?;
        let (views, retained) = prepare(
            &mut input,
            &offsets,
            collection,
            &head,
            0,
            state.new_empty(),
        )
        .await?;
        assert!(
            views.num_batches() <= offsets.previous + offsets.following + 1,
            "primitive defaulted offsets must not split per partition: got {} views",
            views.num_batches()
        );
        for r in 0..total {
            let group = ranges.partition_point(|p| p.end <= r);
            let span = &ranges[group];
            let (b, local) = views.locate(r);
            for (slot, n) in &offsets.columns {
                let got =
                    ScalarValue::try_from_array(views.batch(b).column(*slot), local)?;
                let target = r
                    .checked_add_signed(n.shift as isize)
                    .filter(|t| span.contains(t));
                let expected = if let Some(t) = target {
                    ScalarValue::try_from_array(
                        if n.column == 0 { &vals } else { &flags },
                        t,
                    )?
                } else {
                    n.default.as_deref().unwrap().clone()
                };
                assert_eq!(got, expected, "row={r} slot={slot}");
            }
        }
        drop(views);
        drop(retained);
        Ok(())
    }
}
