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

//! Virtual empty rows retain partition values and NULL-pad other passthroughs.

use super::{TestPlanSpec, build_test_exec, test_input_schema};
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, Pattern,
    RepetitionQuantifier, RowsPerMatch, Symbol,
};
use datafusion::arrow::array::{BooleanArray, Int32Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::stats::Precision::{Absent, Exact};
use datafusion::common::{Constraint, Constraints, Result, ScalarValue};
use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::{
    PhysicalExpr, RangePartitioning, SplitPoint,
    expressions::{BinaryExpr, Column, Literal},
};
use datafusion::physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::{
    ColumnStatistics, ExecutionPlan, ExecutionPlanProperties, Partitioning, collect,
    empty::EmptyExec, execution_plan::Statistics, filter::FilterExec,
    projection::ProjectionExec, repartition::RepartitionExec, sorts::sort::SortExec,
    statistics::StatisticsArgs,
};
use std::sync::Arc;

fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new(name, index))
}

fn sort(name: &str, index: usize) -> PhysicalSortExpr {
    PhysicalSortExpr::new_default(column(name, index)).nulls_first()
}

fn repetition(nullable: bool) -> Pattern {
    Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
        if nullable {
            RepetitionQuantifier::ZeroOrMore
        } else {
            RepetitionQuantifier::OneOrMore
        },
    )
}

fn values(batches: Vec<RecordBatch>, index: usize) -> Vec<Option<i32>> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(index)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        })
        .collect()
}

#[tokio::test]
async fn terminal_empty_row_requires_a_real_output_sort() -> Result<()> {
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 1])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
        MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
    );
    // Cover inherited ordering, the explicit MR ORDER BY suffix, and an OMIT
    // control where no virtual row can invalidate either proof.
    for (empty_mode, declared_order) in [
        (EmptyMatchesMode::Show, false),
        (EmptyMatchesMode::Show, true),
        (EmptyMatchesMode::Omit, true),
    ] {
        let requested = vec![sort("x", 0)];
        let ordered: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(
                LexOrdering::new(requested.clone()).unwrap(),
                Arc::clone(&source),
            )
            .with_preserve_partitioning(true),
        );
        let mut spec = TestPlanSpec::new(ordered);
        spec.pattern = repetition(true);
        spec.rows_per_match = RowsPerMatch::AllRows(empty_mode.clone());
        spec.output_spec = MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        );
        spec.order_by =
            declared_order.then(|| LexOrdering::new(requested.clone()).unwrap());
        let exec: Arc<dyn ExecutionPlan> = Arc::new(build_test_exec(spec)?);
        let omits_empty = matches!(empty_mode, EmptyMatchesMode::Omit);
        assert_eq!(
            exec.equivalence_properties()
                .ordering_satisfy(requested.iter().cloned())?,
            omits_empty,
            "{empty_mode:?}, declared_order={declared_order}"
        );
        let within_match = [
            sort("__mr_match_number", 1).nulls_last(),
            requested[0].clone(),
        ];
        assert_eq!(
            exec.equivalence_properties()
                .ordering_satisfy(within_match)?,
            declared_order,
            "rows within a match, {empty_mode:?}, declared_order={declared_order}"
        );

        let raw = values(
            collect(Arc::clone(&exec), Arc::new(TaskContext::default())).await?,
            0,
        );
        let sorted: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(LexOrdering::new(requested).unwrap(), exec));
        let ordered = values(collect(sorted, Arc::new(TaskContext::default())).await?, 0);
        if omits_empty {
            assert_eq!(raw, vec![Some(1), Some(2)]);
            assert_eq!(ordered, raw);
        } else {
            assert_eq!(raw, vec![Some(1), Some(2), None]);
            assert_eq!(ordered, vec![None, Some(1), Some(2)]);
        }
    }
    Ok(())
}

#[test]
fn statistics_account_for_virtual_empty_rows() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("nullable_key", DataType::Int32, true),
        Field::new("payload", DataType::Int32, false),
        Field::new("key", DataType::Int32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), None])),
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let source = DataSourceExec::from_data_source(MemorySourceConfig::try_new(
        &[vec![batch]],
        schema,
        None,
    )?);
    let ordered: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
        LexOrdering::new([sort("nullable_key", 0), sort("key", 2)]).unwrap(),
        source,
    ));
    let non_null = ColumnStatistics::new_unknown()
        .with_null_count(Exact(0))
        .with_min_value(Exact(ScalarValue::Int32(Some(1))))
        .with_max_value(Exact(ScalarValue::Int32(Some(2))))
        .with_sum_value(Exact(ScalarValue::Int64(Some(3))))
        .with_distinct_count(Exact(2))
        .with_byte_size(Exact(8));
    let nullable_key = non_null
        .clone()
        .with_null_count(Exact(1))
        .with_max_value(Exact(ScalarValue::Int32(Some(1))))
        .with_sum_value(Exact(ScalarValue::Int64(Some(1))))
        .with_distinct_count(Exact(1));
    let input = Arc::new(Statistics {
        num_rows: Exact(2),
        total_byte_size: Exact(26),
        column_statistics: vec![
            nullable_key.clone(),
            non_null.clone(),
            non_null.clone(),
            ColumnStatistics::new_unknown(),
        ],
    });
    for (mode, emits_virtual_rows) in [
        (RowsPerMatch::AllRows(EmptyMatchesMode::Show), true),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Omit), false),
        (RowsPerMatch::OneRow, true),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&ordered));
        spec.pattern = repetition(true);
        spec.partition_by = vec![column("nullable_key", 0), column("key", 2)];
        spec.rows_per_match = mode.clone();
        spec.output_spec = MatchRecognizeOutputSpec::new(vec![1, 2, 0], vec![], vec![]);
        let exec = build_test_exec(spec)?;
        let actual = exec.statistics_from_inputs(
            std::slice::from_ref(&input),
            &StatisticsArgs::new(),
        )?;
        let mut columns = [non_null.clone(), non_null.clone(), nullable_key.clone()];
        let mut expected = input.as_ref().clone();
        if emits_virtual_rows {
            expected.num_rows = Absent;
            expected.total_byte_size = Absent;
            let [payload, key, nullable_key] = &mut columns;
            payload.null_count = Absent;
            key.sum_value = Absent;
            nullable_key.null_count = Absent;
            nullable_key.sum_value = Absent;
            for column in &mut columns {
                column.byte_size = Absent;
            }
        }
        expected.column_statistics = columns.into();
        assert_eq!(actual.as_ref(), &expected.to_inexact(), "{mode:?}");
    }
    Ok(())
}

fn equivalent_partition_input(with_facts: bool) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let source: Arc<dyn ExecutionPlan> = if with_facts {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(BooleanArray::from(vec![true, true])),
            ],
        )?;
        let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)?;
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(DataSourceExec::new(Arc::new(source)).with_constraints(
                Constraints::new_unverified(vec![Constraint::PrimaryKey(vec![0])]),
            ));
        Arc::new(FilterExec::try_new(
            Arc::new(BinaryExpr::new(
                column("k", 0),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
            )),
            source,
        )?)
    } else {
        Arc::new(EmptyExec::new(schema))
    };
    Ok(Arc::new(ProjectionExec::try_new(
        vec![
            (column("k", 0), "k".to_string()),
            (column("k", 0), "copy".to_string()),
            (
                Arc::new(Literal::new(ScalarValue::Int32(Some(7)))),
                "payload".to_string(),
            ),
            (column("__mr_symbol_a", 1), "__mr_symbol_a".to_string()),
        ],
        source,
    )?))
}

#[test]
fn virtual_rows_keep_facts_only_for_actual_partition_passthrough_slots() -> Result<()> {
    let input = equivalent_partition_input(true)?;

    for (rows_per_match, pads_values) in [
        (RowsPerMatch::AllRows(EmptyMatchesMode::Show), true),
        (RowsPerMatch::OneRow, true),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Omit), false),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&input));
        spec.pattern = repetition(true);
        spec.partition_by = vec![column("k", 0)];
        spec.rows_per_match = rows_per_match.clone();
        // Two copies of input k really retain the partition value. The
        // distinct input slot `copy`, though equivalent to k, is NULL-padded.
        spec.output_spec =
            MatchRecognizeOutputSpec::new(vec![1, 2, 0, 0], vec![], vec![]);
        let exec = build_test_exec(spec)?;
        let properties = exec.properties().equivalence_properties();
        let copy = column("copy", 0);
        let payload = column("payload", 1);
        let key = column("k", 2);
        let duplicate_key = column("k", 3);
        assert!(
            properties.is_expr_constant(&key).is_some(),
            "{rows_per_match:?}"
        );
        assert!(
            properties.eq_group().exprs_equal(&key, &duplicate_key),
            "{rows_per_match:?}"
        );
        assert_eq!(
            properties.is_expr_constant(&copy).is_some(),
            !pads_values,
            "{rows_per_match:?}"
        );
        assert_eq!(
            properties.is_expr_constant(&payload).is_some(),
            !pads_values,
            "{rows_per_match:?}"
        );
        assert_eq!(
            properties.eq_group().exprs_equal(&copy, &key),
            !pads_values,
            "{rows_per_match:?}"
        );
        assert_eq!(
            properties.constraints().is_empty(),
            pads_values,
            "{rows_per_match:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn unmatched_rows_preserve_sort_options_only_for_consuming_nonoverlapping_matches()
-> Result<()> {
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(2), None, Some(3), Some(1)])),
            Arc::new(BooleanArray::from(vec![true, false, false, true])),
        ],
    )?;
    let source = DataSourceExec::from_data_source(MemorySourceConfig::try_new(
        &[vec![batch]],
        schema,
        None,
    )?);
    let order = sort("x", 0).desc().nulls_first();
    let ordered: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
        LexOrdering::new([order.clone()]).unwrap(),
        source,
    ));
    for (nullable, skip, preserves) in [
        (false, super::ResolvedAfterMatchSkip::PastLastRow, true),
        (true, super::ResolvedAfterMatchSkip::PastLastRow, false),
        (false, super::ResolvedAfterMatchSkip::ToNextRow, false),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&ordered));
        spec.pattern = repetition(nullable);
        spec.order_by = LexOrdering::new([order.clone()]);
        spec.after_match_skip = skip;
        spec.rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched);
        spec.output_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![]);
        let exec: Arc<dyn ExecutionPlan> = Arc::new(build_test_exec(spec)?);
        let properties = exec.equivalence_properties();
        assert_eq!(properties.ordering_satisfy([order.clone()])?, preserves);
        assert!(!properties.ordering_satisfy([order.clone().nulls_last()])?);
        if preserves {
            assert_eq!(
                values(collect(exec, Arc::new(TaskContext::default())).await?, 0),
                vec![None, Some(3), Some(2), Some(1)]
            );
        }
    }
    Ok(())
}

#[test]
fn input_keys_survive_projection_independently_of_output_order() -> Result<()> {
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let source = MemorySourceConfig::try_new(&[vec![batch]], schema, None)?;
    let input: Arc<dyn ExecutionPlan> =
        Arc::new(DataSourceExec::new(Arc::new(source)).with_constraints(
            Constraints::new_unverified(vec![Constraint::PrimaryKey(vec![0])]),
        ));
    assert!(!input.equivalence_properties().constraints().is_empty());
    for (mode, passthrough, key_index) in [
        (EmptyMatchesMode::Show, vec![0], Some(0)),
        (EmptyMatchesMode::WithUnmatched, vec![0], Some(0)),
        (EmptyMatchesMode::Show, vec![1], None),
        (EmptyMatchesMode::Show, vec![1, 0], Some(1)),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&input));
        spec.partition_by = vec![column("x", 0)];
        spec.rows_per_match = RowsPerMatch::AllRows(mode.clone());
        spec.output_spec = MatchRecognizeOutputSpec::new(passthrough, vec![], vec![]);
        let exec = build_test_exec(spec)?;
        let expected = key_index.map_or_else(Constraints::default, |index| {
            Constraints::new_unverified(vec![Constraint::PrimaryKey(vec![index])])
        });
        assert_eq!(
            exec.properties().equivalence_properties().constraints(),
            &expected,
            "{mode:?}"
        );
        if mode == EmptyMatchesMode::WithUnmatched {
            assert_eq!(exec.maintains_input_order(), vec![true]);
        }
    }
    Ok(())
}

#[test]
fn virtual_rows_do_not_inherit_partitioning_on_null_padded_equivalent_columns()
-> Result<()> {
    let projected = equivalent_partition_input(false)?;
    let ordered: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
        LexOrdering::new([sort("k", 0)]).unwrap(),
        projected,
    ));
    for (is_range, computed) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        for (key_name, key_index, mode, retains_partitioning) in [
            ("k", 0, RowsPerMatch::AllRows(EmptyMatchesMode::Show), true),
            (
                "copy",
                1,
                RowsPerMatch::AllRows(EmptyMatchesMode::Show),
                false,
            ),
            ("copy", 1, RowsPerMatch::OneRow, false),
            (
                "copy",
                1,
                RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
                true,
            ),
        ] {
            let partitioning = |index| -> Result<Partitioning> {
                let key = column(key_name, index);
                let key: Arc<dyn PhysicalExpr> = if computed {
                    Arc::new(BinaryExpr::new(
                        key,
                        Operator::Plus,
                        Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
                    ))
                } else {
                    key
                };
                Ok(if is_range {
                    Partitioning::Range(RangePartitioning::try_new(
                        LexOrdering::new([
                            PhysicalSortExpr::new_default(key).nulls_first()
                        ])
                        .unwrap(),
                        vec![SplitPoint::new(vec![ScalarValue::Int32(Some(2))])],
                    )?)
                } else {
                    Partitioning::Hash(vec![key], 2)
                })
            };
            let input: Arc<dyn ExecutionPlan> = Arc::new(
                RepartitionExec::try_new(Arc::clone(&ordered), partitioning(key_index)?)?
                    .with_preserve_order(),
            );
            let mut spec = TestPlanSpec::new(input);
            spec.pattern = repetition(true);
            spec.partition_by = vec![column("k", 0)];
            spec.rows_per_match = mode.clone();
            spec.output_spec = MatchRecognizeOutputSpec::new(vec![1, 0], vec![], vec![]);
            let exec = build_test_exec(spec)?;
            let output = exec.properties().output_partitioning();
            if retains_partitioning {
                assert_eq!(
                    output,
                    &partitioning(1 - key_index)?,
                    "{key_name}, {mode:?}"
                );
            } else {
                assert!(
                    matches!(output, Partitioning::UnknownPartitioning(2)),
                    "{key_name}, {mode:?}: {output:?}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn virtual_row_properties_follow_partition_expression_output_bindings() -> Result<()>
{
    let schema = test_input_schema();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 1])),
            Arc::new(BooleanArray::from(vec![true, true])),
        ],
    )?;
    let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
        MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
    );
    let partition: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        column("x", 0),
        Operator::Plus,
        Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
    ));
    let requested = PhysicalSortExpr::new_default(Arc::clone(&partition));
    let ordered: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
        LexOrdering::new([requested.clone()]).unwrap(),
        source,
    ));
    for (rows, retain_expression_inputs, retains_value) in [
        (RowsPerMatch::OneRow, false, true),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Show), false, false),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Show), true, true),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&ordered));
        spec.pattern = repetition(true);
        spec.partition_by = vec![Arc::clone(&partition)];
        spec.rows_per_match = rows.clone();
        spec.output_spec = MatchRecognizeOutputSpec::new(vec![0], vec![], vec![])
            .with_partition_expr_inputs(retain_expression_inputs);
        let exec: Arc<dyn ExecutionPlan> = Arc::new(build_test_exec(spec)?);
        assert_eq!(
            exec.equivalence_properties()
                .ordering_satisfy([requested.clone()])?,
            retains_value,
            "{rows:?}, retain_expression_inputs={retain_expression_inputs}"
        );
        let actual = values(collect(exec, Arc::new(TaskContext::default())).await?, 0);
        let expected = if retains_value {
            vec![Some(1), Some(1), Some(2), Some(2)]
        } else {
            vec![Some(1), None, Some(2), None]
        };
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[tokio::test]
async fn virtual_rows_retain_partition_and_match_metadata_ordering() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("x", DataType::Int32, true),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 1, 2, 1])),
            Arc::new(Int32Array::from(vec![2, 2, 1, 1])),
            Arc::new(BooleanArray::from(vec![true; 4])),
        ],
    )?;
    let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
        MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
    );
    for nullable in [false, true] {
        let ordinary = vec![sort("k", 0), sort("x", 1)];
        let input: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(
                LexOrdering::new(ordinary.clone()).unwrap(),
                Arc::clone(&source),
            )
            .with_preserve_partitioning(true),
        );
        let mut spec = TestPlanSpec::new(input);
        spec.pattern = repetition(nullable);
        spec.partition_by = vec![column("k", 0)];
        spec.order_by = LexOrdering::new([sort("x", 1)]);
        spec.rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        spec.output_spec = MatchRecognizeOutputSpec::new(
            vec![0, 1],
            vec![
                MatchMetadataColumn::MatchNumber,
                MatchMetadataColumn::MatchSequenceNumber,
            ],
            vec![],
        );
        let exec: Arc<dyn ExecutionPlan> = Arc::new(build_test_exec(spec)?);
        let metadata_order = [
            sort("k", 0),
            sort(MatchMetadataColumn::MatchNumber.as_ref(), 2).nulls_last(),
            sort(MatchMetadataColumn::MatchSequenceNumber.as_ref(), 3).nulls_last(),
        ];
        assert!(
            exec.equivalence_properties()
                .ordering_satisfy(metadata_order)?
        );
        assert_eq!(
            exec.equivalence_properties().ordering_satisfy(ordinary)?,
            !nullable
        );
        let batches = collect(exec, Arc::new(TaskContext::default())).await?;
        let mut actual = Vec::new();
        for batch in batches {
            let keys = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let numbers = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let sequences = batch
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let payload = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            actual.extend(
                keys.iter()
                    .zip(payload.iter())
                    .zip(numbers.iter().zip(sequences.iter()))
                    .map(|((key, value), (number, sequence))| {
                        (key, value, number, sequence)
                    }),
            );
        }
        let mut expected = vec![
            (Some(1), Some(1), Some(1), Some(1)),
            (Some(1), Some(2), Some(1), Some(2)),
        ];
        if nullable {
            expected.push((Some(1), None, Some(2), Some(1)));
        }
        expected.extend([
            (Some(2), Some(1), Some(1), Some(1)),
            (Some(2), Some(2), Some(1), Some(2)),
        ]);
        if nullable {
            expected.push((Some(2), None, Some(2), Some(1)));
        }
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[test]
fn virtual_rows_retain_declared_partitioning_before_input_sorting() -> Result<()> {
    // During `EnforceDistribution` (before `EnforceSorting` runs), the matcher
    // receives an unsorted hash/range-repartitioned input. Declared partition
    // keys must still project into output partitioning on nullable patterns,
    // while equivalent non-partition columns (`copy`) remain excluded.
    let unsorted = equivalent_partition_input(false)?;
    for is_range in [false, true] {
        for (key_name, key_index, mode, retains_partitioning) in [
            ("k", 0, RowsPerMatch::AllRows(EmptyMatchesMode::Show), true),
            ("k", 0, RowsPerMatch::OneRow, true),
            (
                "copy",
                1,
                RowsPerMatch::AllRows(EmptyMatchesMode::Show),
                false,
            ),
            ("copy", 1, RowsPerMatch::OneRow, false),
        ] {
            let partitioning = |index| -> Result<Partitioning> {
                let key = column(key_name, index);
                Ok(if is_range {
                    Partitioning::Range(RangePartitioning::try_new(
                        LexOrdering::new([
                            PhysicalSortExpr::new_default(key).nulls_first()
                        ])
                        .unwrap(),
                        vec![SplitPoint::new(vec![ScalarValue::Int32(Some(2))])],
                    )?)
                } else {
                    Partitioning::Hash(vec![key], 4)
                })
            };
            let input: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                Arc::clone(&unsorted),
                partitioning(key_index)?,
            )?);
            let mut spec = TestPlanSpec::new(input);
            spec.pattern = repetition(true);
            spec.partition_by = vec![column("k", 0)];
            spec.rows_per_match = mode.clone();
            spec.output_spec = MatchRecognizeOutputSpec::new(vec![1, 0], vec![], vec![]);
            let exec = build_test_exec(spec)?;
            let output = exec.properties().output_partitioning();
            if retains_partitioning {
                assert_eq!(
                    output,
                    &partitioning(1 - key_index)?,
                    "is_range={is_range}, {key_name}, {mode:?}"
                );
            } else {
                assert!(
                    matches!(output, Partitioning::UnknownPartitioning(2 | 4)),
                    "is_range={is_range}, {key_name}, {mode:?}: {output:?}"
                );
            }
            assert!(
                !exec
                    .properties()
                    .equivalence_properties()
                    .ordering_satisfy([sort("k", 1)])?,
                "unsorted input must not fabricate key ordering"
            );
        }
    }

    // Unsorted computed partition expression (`k + 1`): preserves hash
    // partitioning only when expression inputs are retained on virtual rows
    // (`OneRow` or `retain_expression_inputs = true`), never on public `Show`,
    // and never fabricates ordering on unsorted input.
    let computed_expr = |index| -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            column("k", index),
            Operator::Plus,
            Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
        ))
    };
    let computed_input: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
        Arc::clone(&unsorted),
        Partitioning::Hash(vec![computed_expr(0)], 4),
    )?);
    for (mode, retain_expression_inputs, retains_partitioning) in [
        (RowsPerMatch::OneRow, false, true),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Show), false, false),
        (RowsPerMatch::AllRows(EmptyMatchesMode::Show), true, true),
    ] {
        let mut spec = TestPlanSpec::new(Arc::clone(&computed_input));
        spec.pattern = repetition(true);
        spec.partition_by = vec![computed_expr(0)];
        spec.rows_per_match = mode.clone();
        spec.output_spec = MatchRecognizeOutputSpec::new(vec![1, 0], vec![], vec![])
            .with_partition_expr_inputs(retain_expression_inputs);
        let exec = build_test_exec(spec)?;
        let output = exec.properties().output_partitioning();
        if retains_partitioning {
            assert_eq!(
                output,
                &Partitioning::Hash(vec![computed_expr(1)], 4),
                "{mode:?}, retain={retain_expression_inputs}"
            );
        } else {
            assert!(
                matches!(output, Partitioning::UnknownPartitioning(4)),
                "{mode:?}, retain={retain_expression_inputs}: {output:?}"
            );
        }
        assert!(
            !exec
                .properties()
                .equivalence_properties()
                .ordering_satisfy([PhysicalSortExpr::new_default(computed_expr(1))])?,
            "unsorted computed key must not advertise ordering"
        );
    }

    // Partially ordered multi-key (`PARTITION BY k, x`, input ordered only by `k`
    // and hash-partitioned by `(k, x)`): preserves `Hash([k, x], 4)` while
    // withholding both `(k, x)` and `(k, mn, seq)` orderings until `x` is ordered.
    let multi_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("x", DataType::Int32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let multi_source: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(multi_schema));
    let multi_sorted_k: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
        LexOrdering::new([sort("k", 0)]).unwrap(),
        multi_source,
    ));
    let multi_input: Arc<dyn ExecutionPlan> = Arc::new(
        RepartitionExec::try_new(
            multi_sorted_k,
            Partitioning::Hash(vec![column("k", 0), column("x", 1)], 4),
        )?
        .with_preserve_order(),
    );
    let mut multi_spec = TestPlanSpec::new(multi_input);
    multi_spec.pattern = repetition(true);
    multi_spec.partition_by = vec![column("k", 0), column("x", 1)];
    multi_spec.rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
    multi_spec.output_spec = MatchRecognizeOutputSpec::new(
        vec![0, 1],
        vec![
            MatchMetadataColumn::MatchNumber,
            MatchMetadataColumn::MatchSequenceNumber,
        ],
        vec![],
    );
    let multi_exec = build_test_exec(multi_spec)?;
    assert_eq!(
        multi_exec.properties().output_partitioning(),
        &Partitioning::Hash(vec![column("k", 0), column("x", 1)], 4)
    );
    let multi_eq = multi_exec.properties().equivalence_properties();
    assert!(multi_eq.ordering_satisfy([sort("k", 0)])?);
    assert!(!multi_eq.ordering_satisfy([sort("k", 0), sort("x", 1)])?);
    assert!(!multi_eq.ordering_satisfy([
        sort("k", 0),
        sort(MatchMetadataColumn::MatchNumber.as_ref(), 2).nulls_last(),
        sort(MatchMetadataColumn::MatchSequenceNumber.as_ref(), 3).nulls_last(),
    ])?);
    Ok(())
}

#[tokio::test]
async fn computed_partition_keys_preserve_every_partition_without_resorting() -> Result<()>
{
    use datafusion::arrow::compute::SortOptions;
    use datafusion::physical_expr::expressions::CastExpr;
    use datafusion::physical_expr_common::sort_expr::OrderingRequirements;

    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("ts", DataType::Int32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 1])),
            Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
            Arc::new(Int32Array::from(vec![1, 2, 1, 2])),
            Arc::new(BooleanArray::from(vec![true; 4])),
        ],
    )?;
    let source: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(
        MemorySourceConfig::try_new(&[vec![batch]], schema, None)?,
    );
    let partition_by: Vec<Arc<dyn PhysicalExpr>> = vec![
        Arc::new(CastExpr::new(column("a", 0), DataType::Int64, None)),
        column("b", 1),
    ];
    for options in [
        SortOptions::new(false, true),
        SortOptions::new(false, false),
        SortOptions::new(true, true),
        SortOptions::new(true, false),
    ] {
        let input: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(
            LexOrdering::new([
                PhysicalSortExpr::new(column("a", 0), options),
                PhysicalSortExpr::new(column("b", 1), options),
                sort("ts", 2),
            ])
            .unwrap(),
            Arc::clone(&source),
        ));
        let mut spec = TestPlanSpec::new(Arc::clone(&input));
        spec.pattern = repetition(false);
        spec.rows_per_match = RowsPerMatch::OneRow;
        spec.selected_match_summary = Some(vec![]);
        spec.partition_by = partition_by.clone();
        spec.order_by = LexOrdering::new([sort("ts", 2)]);
        spec.output_spec = MatchRecognizeOutputSpec::new(vec![1], vec![], vec![]);
        let exec = build_test_exec(spec)?;
        let keys = exec.partition_by_sort_keys()?;
        assert_eq!(keys.len(), 2);
        for (key, expected) in keys.iter().zip(&partition_by) {
            assert!(key.expr.eq(expected));
            assert_eq!(key.options, options);
        }
        assert!(input.equivalence_properties().ordering_satisfy(keys)?);
        let requirements = exec.required_input_ordering();
        let Some(OrderingRequirements::Hard(alternatives)) = &requirements[0] else {
            panic!("matcher must require ordered partitions");
        };
        assert_eq!(alternatives.len(), 1);
        assert_eq!(alternatives[0].len(), 3);
        assert!(
            input
                .equivalence_properties()
                .ordering_satisfy_requirement(alternatives[0].iter().cloned())?
        );
        // Building/executing directly over the existing [a, b, ts] ordering
        // must produce one A+ match per b, not merge the two partitions.
        let batches = collect(Arc::new(exec), Arc::new(TaskContext::default())).await?;
        assert_eq!(
            values(batches, 0),
            if options.descending {
                vec![Some(2), Some(1)]
            } else {
                vec![Some(1), Some(2)]
            }
        );
    }
    Ok(())
}

#[test]
fn unsorted_child_cannot_silently_drop_partition_keys() -> Result<()> {
    let mut spec = TestPlanSpec::new(Arc::new(EmptyExec::new(test_input_schema())));
    spec.partition_by = vec![column("x", 0)];
    let exec = build_test_exec(spec)?;
    let error = exec.partition_by_sort_keys().unwrap_err();
    assert!(matches!(
        error,
        datafusion::common::DataFusionError::Execution(_)
    ));
    assert!(error.to_string().contains("every PARTITION BY key"));
    let error = exec
        .execute(0, Arc::new(TaskContext::default()))
        .err()
        .unwrap();
    assert!(matches!(
        error,
        datafusion::common::DataFusionError::Execution(_)
    ));
    Ok(())
}
