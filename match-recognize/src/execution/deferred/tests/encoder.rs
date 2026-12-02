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
use crate::core::{AbsoluteRow, classifier_bits_col_name};
use crate::execution::deferred::{DeferredMetadataColumnOwner, HistorySource};
use crate::execution::matching::row_loop::state::WorkGovernor;
use datafusion::arrow::array::StringArray;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::utils::memory::get_record_batch_memory_size;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

fn test_path_step(row: usize) -> PathStep {
    PathStep {
        row: AbsoluteRow::new(u64::try_from(row).unwrap()),
        sym: Sym::from_index(1),
        excluded: false,
    }
}

#[test]
fn metadata_lifecycle_cancels_retries_and_transfers_admitted_storage() -> Result<()> {
    const ROWS: usize = COARSE_WORK_BATCH_SIZE * 128 + 3;
    for column in [MatchMetadataColumn::PathId, MatchMetadataColumn::Classifier] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = MemoryConsumer::new("history-metadata-test").register(&pool);
        let encoder = MetadataEncoder::try_new(
            &DeferredSchemaColumnPlan::try_new(Arc::new(Schema::new(vec![
                column.arrow_field(),
            ])))?,
            &[None, Some("A".into())],
        )?;
        let expected: ArrayRef = match column {
            MatchMetadataColumn::PathId => Arc::new(Int64Array::from(vec![7; ROWS])),
            MatchMetadataColumn::Classifier => Arc::new(StringArray::from(
                (0..ROWS)
                    .map(|row| {
                        if row == COARSE_WORK_BATCH_SIZE - 1 {
                            None
                        } else {
                            Some("A")
                        }
                    })
                    .collect::<Vec<_>>(),
            )),
            _ => unreachable!(),
        };
        let mut steps = (0..ROWS).map(test_path_step).collect::<Vec<_>>();
        steps[COARSE_WORK_BATCH_SIZE - 1].sym = Sym::Empty;
        let mut governor = WorkGovernor::default();

        let retained = memory.new_empty();
        let error = encoder
            .encode_metadata(&steps, 1, 7, ROWS, 1, &retained, &mut |units| {
                governor.record_completed(units, || true)
            })
            .unwrap_err();
        assert!(error.to_string().contains("cancelled"), "{error}");
        drop(retained);
        assert_eq!(pool.reserved(), 0);

        let retained = memory.new_empty();
        let mut work = 0;
        let columns =
            encoder.encode_metadata(&steps, 1, 7, ROWS, 1, &retained, &mut |units| {
                work += units;
                governor.record_completed(units, || false)
            })?;
        assert!(work > 0);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![column.arrow_field()])),
            columns,
        )?;
        assert_eq!(batch.column(0).as_ref(), expected.as_ref());
        assert!(retained.size() >= get_record_batch_memory_size(&batch));
        assert_eq!(pool.reserved(), retained.size());
        drop(batch);
        drop(retained);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn constant_metadata_rejects_capacity_overflow_before_native_allocation() {
    let schema = Arc::new(Schema::new(vec![MatchMetadataColumn::PathId.arrow_field()]));
    let encoder = MetadataEncoder::try_new(
        &DeferredSchemaColumnPlan::try_new(schema).unwrap(),
        &[None, Some("A".into())],
    )
    .unwrap();
    let error = encoder
        .encode_metadata_with_work(&[], 1, 7, usize::MAX, 1, &mut ignore_history_work)
        .unwrap_err();
    assert!(matches!(error, DataFusionError::ResourcesExhausted(_)));
}

#[test]
fn metadata_encoder_emits_values_in_validated_plan_order() {
    let core = [
        MatchMetadataColumn::Classifier,
        MatchMetadataColumn::MatchNumber,
        MatchMetadataColumn::PathId,
        MatchMetadataColumn::Excluded,
    ];
    let mut fields = core
        .iter()
        .map(|column| column.arrow_field())
        .collect::<Vec<_>>();
    fields.push(Arc::new(Field::new(
        classifier_bits_col_name("A"),
        DataType::Boolean,
        true,
    )));
    fields.push(Arc::new(Field::new("payload", DataType::Int64, false)));
    let symbol = crate::core::SymbolId::try_new(1, 2).unwrap();
    let mut sources = core
        .into_iter()
        .map(|column| {
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(column))
        })
        .collect::<Vec<_>>();
    sources.push(HistorySource::Encoded(
        DeferredMetadataColumnOwner::Classifier(symbol),
    ));
    sources.push(HistorySource::Input(0));
    let plan = DeferredSchemaColumnPlan::bind(
        Arc::new(Schema::new(fields)),
        sources.into_iter(),
    )
    .unwrap();
    let encoder = MetadataEncoder::try_new(&plan, &[None, Some("A".into())]).unwrap();
    let mut excluded = test_path_step(0);
    excluded.excluded = true;
    let included = test_path_step(1);
    let columns = encoder
        .encode_metadata_with_work(
            &[excluded, included],
            11,
            7,
            3,
            1,
            &mut ignore_history_work,
        )
        .unwrap();
    let expected: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec![Some("A"), Some("A"), None])),
        Arc::new(Int64Array::from(vec![11, 11, 11])),
        Arc::new(Int64Array::from(vec![7, 7, 7])),
        Arc::new(BooleanArray::from(vec![true, false, false])),
        Arc::new(BooleanArray::from(vec![true, true, false])),
    ];
    assert_eq!(columns.len(), expected.len());
    for (actual, expected) in columns.into_iter().zip(expected) {
        assert_eq!(actual.as_ref(), expected.as_ref());
    }
}

#[test]
fn metadata_encoder_rejects_out_of_range_classifier_symbol_at_construction() {
    let unknown = classifier_bits_col_name("missing");
    let schema = Schema::new(vec![Field::new(&unknown, DataType::Boolean, true)]);

    let unknown_symbol = crate::core::SymbolId::try_new(2, 3).unwrap();
    let column_plan = DeferredSchemaColumnPlan::bind(
        Arc::new(schema),
        [HistorySource::Encoded(
            DeferredMetadataColumnOwner::Classifier(unknown_symbol),
        )]
        .into_iter(),
    )
    .unwrap();
    let error = MetadataEncoder::try_new(&column_plan, &[None, Some("A".into())])
        .unwrap_err()
        .to_string();
    assert!(error.contains("references symbol slot 2 outside compiled table"));
}
