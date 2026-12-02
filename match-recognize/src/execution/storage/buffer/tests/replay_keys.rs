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

//! Replay ownership and allocation tests.

use super::*;

use datafusion::arrow::array::{
    DictionaryArray, Int16Array, RunArray, StringViewArray, UInt8Array,
};
use datafusion::arrow::datatypes::{Int16Type, UInt8Type};
use datafusion::common::ScalarValue;
use datafusion::physical_expr::expressions::Literal;

#[tokio::test]
async fn replay_keys_retain_admitted_payload_and_release_on_pool_denial() -> Result<()> {
    const LIMIT: usize = 64 * 1024;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(LIMIT));
    let source_memory = MemoryConsumer::new("replay-keys-test").register(&pool);
    let (schema, mut sort_keys) = setup();
    sort_keys.pop();
    sort_keys.insert(
        0,
        PhysicalSortExpr::new_default(Arc::new(Literal::new(ScalarValue::Int32(Some(
            7,
        ))))),
    );
    let mut buffer = PartitionedBuffer::new(Arc::clone(&schema), sort_keys, 2);
    let source = make_batch(&schema, 11, 22, 2);
    let source_owner = Arc::downgrade(source.column(0));
    let payload_owner = Arc::downgrade(source.column(1));
    let mut history = crate::execution::storage::history_buffer::SharedHistoryBuffer::new(
        Arc::clone(&schema),
        source_memory.new_empty(),
    );
    let mut governor = WorkGovernor::default();
    let input_memory = history.admit_input(&source, false)?;
    buffer
        .admit_ordered_input(
            source.clone(),
            input_memory,
            None,
            None,
            None,
            &mut history,
            &mut governor,
            &SliceControl::default(),
            || false,
        )
        .await?;
    let source_bytes = pool.reserved();

    let slice = SliceControl::for_test_budget(NonZeroUsize::MIN);
    for deny_payload in [false, true] {
        let collection = BatchCollection::try_new(
            vec![source.slice(0, 1), source.slice(1, 1)],
            Arc::clone(&schema),
        )?;
        let slice_owner = Arc::downgrade(collection.batch(0).column(0));
        let memory = source_memory.new_empty();
        let key_rows = vec![
            buffer.partition_columns[0].slice(0, 1)?,
            buffer.partition_columns[0].slice(1, 1)?,
        ];
        memory.try_grow(key_rows.capacity() * size_of::<PartitionKeyRows>())?;
        let before = pool.reserved();
        let mut replay_governor = WorkGovernor::default();
        let mut preparing = Box::pin(PartitionedBuffer::prepare_replay_keys(
            collection,
            key_rows,
            None,
            PhysicalHeadEnd::InputEnd,
            memory,
            &mut replay_governor,
            &slice,
            || false,
        ));
        assert!(futures::poll!(preparing.as_mut()).is_pending());
        assert!(slice_owner.upgrade().is_some());
        assert!(pool.reserved() > before);

        if deny_payload {
            let blocker = source_memory.new_empty();
            blocker.try_grow(LIMIT - pool.reserved())?;
            let error = loop {
                match futures::poll!(preparing.as_mut()) {
                    Poll::Ready(Err(error)) => break error,
                    Poll::Pending => {}
                    Poll::Ready(Ok(_)) => {
                        panic!("next native key preparation requires admission")
                    }
                }
            };
            assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
            drop(preparing);
            assert!(slice_owner.upgrade().is_none());
            assert_eq!(pool.reserved(), source_bytes + blocker.size());
            drop(blocker);
        } else {
            let (head, memory) = preparing.await?;
            assert_eq!(head.num_rows(), 2);
            assert_eq!(head.end(), PhysicalHeadEnd::InputEnd);
            assert_eq!(head.partitions.ranges, vec![0..2]);
            // All ranges close in this head; discovery drops its scratch
            // ranges and input key views before returning the lease.
            assert!(head.partitions.open_key.is_none());
            assert!(memory.size() > 0);
            assert_eq!(pool.reserved(), source_bytes + memory.size());
            drop(head);
            assert!(slice_owner.upgrade().is_none());
            assert_eq!(pool.reserved(), source_bytes + memory.size());
            drop(memory);
        }
        assert!(source_owner.upgrade().is_some());
        assert_eq!(source.num_rows(), 2);
        assert_eq!(pool.reserved(), source_bytes);
    }
    let key = buffer.partition_columns[0].key(0)?;
    drop(source);
    drop(buffer);
    drop(history);
    drop(source_memory);
    assert!(source_owner.upgrade().is_some());
    assert!(payload_owner.upgrade().is_none());
    assert!(pool.reserved() > 0);
    assert_eq!(
        key.scalar_values()?,
        vec![ScalarValue::Int32(Some(7)), ScalarValue::Int32(Some(11))]
    );
    drop(key);
    assert!(source_owner.upgrade().is_none());
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

fn check_encoded_boundaries(
    columns: [ArrayRef; 2],
    expected: Vec<Range<usize>>,
) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "key",
        columns[0].data_type().clone(),
        false,
    )]));
    let rows = columns.iter().map(|column| column.len()).sum::<usize>();
    for final_input in [true, false] {
        let sort = vec![PhysicalSortExpr::new_default(Arc::new(Column::new(
            "key", 0,
        )))];
        let mut buffer = PartitionedBuffer::new(schema.clone(), sort, rows);
        for column in &columns {
            buffer.try_append(RecordBatch::try_new(
                schema.clone(),
                vec![column.clone()],
            )?)?;
        }
        let head = buffer.take_processable_plan(final_input)?.unwrap();
        if final_input || expected.len() == 1 {
            assert_eq!(head.partitions.ranges, expected);
        } else {
            assert_eq!(head.partitions.ranges, expected[..expected.len() - 1]);
            let tail = buffer.take_processable_plan(true)?.unwrap();
            assert_eq!(
                tail.partitions.ranges,
                vec![0..expected.last().unwrap().len()]
            );
        }
    }
    Ok(())
}

#[test]
fn dictionary_views_do_not_need_a_combined_key_domain() -> Result<()> {
    for same in [false, true] {
        let columns = [0, if same { 199 } else { 200 }].map(|start| {
            let values = StringViewArray::from_iter_values(
                (start..start + 200).map(|i| format!("{i:03}")),
            );
            let key = if same && start == 0 { 199 } else { 0 };
            Arc::new(
                DictionaryArray::<UInt8Type>::try_new(
                    UInt8Array::from(vec![key; 4]),
                    Arc::new(values),
                )
                .unwrap(),
            ) as ArrayRef
        });
        check_encoded_boundaries(
            columns,
            if same {
                std::iter::once(0..8).collect()
            } else {
                vec![0..4, 4..8]
            },
        )?;
    }
    Ok(())
}

#[test]
fn run_encoded_views_can_exceed_the_run_end_type_in_total() -> Result<()> {
    let columns = [0, 1].map(|start| {
        Arc::new(
            RunArray::<Int16Type>::try_new(
                &Int16Array::from(vec![10_000, 20_000]),
                &Int32Array::from(vec![start, start + 1]),
            )
            .unwrap(),
        ) as ArrayRef
    });
    check_encoded_boundaries(columns, vec![0..10_000, 10_000..30_000, 30_000..40_000])
}
