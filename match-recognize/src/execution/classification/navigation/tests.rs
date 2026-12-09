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

use super::{
    NavigationInput, Neighbor, OffsetExpression, StaticAtom, StaticFormula,
    StaticNavigation, StaticRule, apply, int64_compare,
};
use crate::execution::common::memory::new_unbounded_state_memory;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, DictionaryArray, Int8Array, Int64Array, NullArray,
    RunArray, UnionArray,
};
use datafusion::arrow::datatypes::{
    DataType, Field, Int8Type, Int64Type, Schema, UnionFields,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, IsNullExpr, Literal};
use std::sync::Arc;

#[test]
fn encoded_null_checks_visit_only_selected_rows() -> datafusion::common::Result<()> {
    // Two physical values describe a billion rows. Expanding this child's
    // logical nulls would allocate 125 MB even for a one-row dictionary.
    let huge: ArrayRef = Arc::new(RunArray::<Int64Type>::try_new(
        &Int64Array::from(vec![1, 1_000_000_000]),
        &Int64Array::from(vec![Some(7), None]),
    )?);
    let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
        Int8Array::from_iter((0..1027).map(|i| match i % 3 {
            0 => Some(0),
            1 => Some(1),
            _ => None,
        })),
        Arc::clone(&huge),
    )?);
    let fields: UnionFields = [
        (2, Arc::new(Field::new("selected", DataType::Int64, true))),
        (
            5,
            Arc::new(Field::new("unused", huge.data_type().clone(), true)),
        ),
    ]
    .into_iter()
    .collect();
    let union: ArrayRef = Arc::new(UnionArray::try_new(
        fields,
        vec![2_i8; 4].into(),
        Some(vec![0_i32, 1, 0, 1].into()),
        vec![Arc::new(Int64Array::from(vec![Some(7), None])), huge],
    )?);
    let runs = RunArray::<Int64Type>::try_new(
        &Int64Array::from_iter_values((1..=4096).chain([1_000_000_000])),
        &Int64Array::from_iter((0..4097).map(|i| (i % 2 == 0).then_some(7))),
    )?;
    let cases = [
        (dictionary.slice(1, 1), vec![true]),
        (dictionary, (0..1027).map(|i| i % 3 != 0).collect()),
        (union.slice(1, 3), vec![true, false, true]),
        (
            Arc::new(runs.slice(4000, 1027)) as ArrayRef,
            (0..1027).map(|i| i < 96 && i % 2 != 0).collect(),
        ),
    ];
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let memory = MemoryConsumer::new("encoded null checks").register(&pool);
    let state = new_unbounded_state_memory();
    for (array, nulls) in cases {
        let batch = RecordBatch::try_from_iter([("v", array)])?;
        let mut history = SharedHistoryBuffer::new(batch.schema(), state.new_empty());
        history.append(batch.clone())?;
        let len = batch.num_rows();
        let partition = 0..len;
        let input = NavigationInput {
            origin: 0,
            ranges: std::slice::from_ref(&partition),
            first_start: 0,
            last_end: len,
        };
        for shift in [-1, 0, 1] {
            let neighbor = Neighbor {
                column: 0,
                shift,
                default: None,
            };
            let mut nav = StaticNavigation::default();
            for (is_null, bit) in [(true, 1), (false, 2)] {
                nav.add(StaticRule::IsNull(neighbor.clone(), is_null), bit)
                    .unwrap();
                nav.add(
                    StaticRule::Formula(StaticFormula::Atom(StaticAtom::IsNull(
                        neighbor.clone(),
                        is_null,
                    ))),
                    bit << 2,
                )
                .unwrap();
            }
            nav.finalize(Default::default()).unwrap();
            // Nonzero starts and both packed chunk boundaries must retain
            // the sliced RunArray's logical offset when looking up a row.
            for chunk_rows in [1, 64, 512] {
                for start in (0..len).step_by(chunk_rows) {
                    let count = chunk_rows.min(len - start);
                    let expected: Vec<_> = (start..start + count)
                        .map(|row| {
                            let null = row
                                .checked_add_signed(shift as isize)
                                .filter(|&r| r < len)
                                .is_none_or(|r| nulls[r]);
                            if null { 5 } else { 10 }
                        })
                        .collect();
                    let mut out = vec![0; count];
                    nav.classify(&history, input, (0, &batch), start, &mut out, &memory)?;
                    assert_eq!(out, expected);
                    if shift == 0 {
                        out.fill(0);
                        nav.classify_current(&batch, start, &mut out)?;
                        assert_eq!(out, expected);
                        out.fill(0);
                        nav.classify_formula_banks(&batch, start, &mut out, 12)?;
                        assert_eq!(
                            out,
                            expected.iter().map(|v| v & 12).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn int64_literal_offset_comparison_replays_overflow() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("left", DataType::Int64, true),
        Field::new("right", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(12),
                None,
                Some(0),
                None,
                Some(22),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(8),
                Some(i64::MAX),
                Some(i64::MAX),
                None,
            ])),
        ],
    )
    .unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("packed arithmetic").register(&pool);
    let constrained: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let no_scratch = MemoryConsumer::new("no scratch").register(&constrained);
    let history = SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
    let input = NavigationInput {
        origin: 0,
        ranges: std::slice::from_ref(&(0..5)),
        first_start: 0,
        last_end: 5,
    };
    let bit = 0b0100;
    for checked in [false, true] {
        let sum = BinaryExpr::new(
            Arc::new(Column::new("right", 1)),
            Operator::Plus,
            Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
        )
        .with_fail_on_overflow(checked);
        let cmp = BinaryExpr::new(
            Arc::new(Column::new("left", 0)),
            Operator::Gt,
            Arc::new(sum),
        );
        let expr = OffsetExpression::try_new(
            Arc::new(cmp),
            (0..2)
                .map(|column| Neighbor {
                    column,
                    shift: 0,
                    default: None,
                })
                .collect(),
            Arc::clone(&schema),
        )
        .unwrap();
        assert!(expr.int64_compare.is_some());
        let mut nav = StaticNavigation::default();
        nav.add(StaticRule::Expr(expr), bit).unwrap();
        let mut safe = [16; 2];
        nav.classify(&history, input, (0, &batch), 0, &mut safe, &no_scratch)
            .unwrap();
        assert_eq!(safe, [16 | bit, 16]);
        safe.fill(16);
        nav.classify_current(&batch, 0, &mut safe).unwrap();
        assert_eq!(safe, [16 | bit, 16]);

        let mut masks = [16; 5];
        if checked {
            assert!(
                nav.classify(&history, input, (0, &batch), 0, &mut masks, &memory)
                    .is_err()
            );
            assert_eq!(masks, [16; 5]);
        } else {
            nav.classify(&history, input, (0, &batch), 0, &mut masks, &memory)
                .unwrap();
            assert_eq!(masks, [16 | bit, 16, 16 | bit, 16, 16]);
        }
        masks.fill(16);
        let result = nav.classify_current(&batch, 0, &mut masks);
        assert_eq!(result.is_err(), checked);
        assert_eq!(
            masks,
            if checked {
                [16; 5]
            } else {
                [16 | bit, 16, 16 | bit, 16, 16]
            }
        );
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn current_expression_fallback_preserves_chunk_error_boundaries() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("left", DataType::Int64, false),
        Field::new("right", DataType::Int64, false),
    ]));
    for chunk_rows in [64, 512] {
        let offset = chunk_rows == 64;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![4; chunk_rows + 1])),
                Arc::new(Int64Array::from_iter_values((0..=chunk_rows).map(|i| {
                    if i < chunk_rows {
                        1
                    } else if offset {
                        i64::MAX
                    } else {
                        0
                    }
                }))),
            ],
        )
        .unwrap();
        let left: Arc<dyn PhysicalExpr> = Arc::new(Column::new("left", 0));
        let right: Arc<dyn PhysicalExpr> = Arc::new(Column::new("right", 1));
        let predicate = if offset {
            BinaryExpr::new(
                left,
                Operator::Gt,
                Arc::new(
                    BinaryExpr::new(
                        right,
                        Operator::Plus,
                        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
                    )
                    .with_fail_on_overflow(true),
                ),
            )
        } else {
            BinaryExpr::new(
                Arc::new(BinaryExpr::new(left, Operator::Divide, right)),
                Operator::Gt,
                Arc::new(Literal::new(ScalarValue::Int64(Some(0)))),
            )
        };
        let expr = OffsetExpression::try_new(
            Arc::new(predicate),
            (0..2)
                .map(|column| Neighbor {
                    column,
                    shift: 0,
                    default: None,
                })
                .collect(),
            Arc::clone(&schema),
        )
        .unwrap();
        assert_eq!(expr.int64_compare.is_some(), offset);
        let mut nav = StaticNavigation::default();
        nav.add(StaticRule::Expr(expr), 1).unwrap();
        let mut out = vec![16; chunk_rows + 1];
        let error = nav.classify_current(&batch, 0, &mut out).unwrap_err();
        assert!(!matches!(
            error,
            datafusion::common::DataFusionError::ResourcesExhausted(_)
        ));
        assert!(out[..chunk_rows].iter().all(|&mask| mask == 17));
        assert_eq!(out[chunk_rows], 16);
    }
}

#[test]
fn apply_treats_arrow_null_array_as_all_null() {
    let null_col: ArrayRef = Arc::new(NullArray::new(3));

    // IS NULL sets masks[3] on every row.
    let mut is_null_out = [0_u64; 3];
    apply(None, 0, &null_col, 0, &[0, 0, 0, 0b10], &mut is_null_out).unwrap();
    assert_eq!(is_null_out, [0b10, 0b10, 0b10]);

    // IS NOT NULL uses masks[1] and must not match any row of a NullArray.
    let mut is_not_null_out = [0_u64; 3];
    apply(
        None,
        0,
        &null_col,
        0,
        &[0, 0b01, 0, 0],
        &mut is_not_null_out,
    )
    .unwrap();
    assert_eq!(is_not_null_out, [0, 0, 0]);
}

#[test]
fn zero_shift_offset_expression_crosses_partitions_and_preserves_errors() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let memory = MemoryConsumer::new("zero-shift-test").register(&pool);
    let schema = Arc::new(Schema::new(vec![
        Field::new("num", DataType::Int64, true),
        Field::new("den", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(20),
                Some(30),
                Some(40),
                Some(50),
            ])) as ArrayRef,
            Arc::new(Int64Array::from(vec![
                Some(2),
                Some(0), // divide-by-zero row in partition 1
                Some(5),
                Some(10),
                Some(0), // divide-by-zero row in partition 2
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    let mut history = SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
    history.append(batch.clone()).unwrap();

    // (num / den) > 4 as a demanded zero-shift OffsetExpression
    let div: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("num", 0)),
        Operator::Divide,
        Arc::new(Column::new("den", 1)),
    ));
    let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        div,
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::Int64(Some(4)))),
    ));
    let expr = OffsetExpression::try_new(
        pred,
        vec![
            Neighbor {
                column: 0,
                shift: 0,
                default: None,
            },
            Neighbor {
                column: 1,
                shift: 0,
                default: None,
            },
        ],
        Arc::clone(&schema),
    )
    .unwrap();
    let mut nav = StaticNavigation::default();
    nav.add(StaticRule::Expr(expr), 0b10).unwrap();

    let ranges = [0..2, 2..5];
    let input = NavigationInput {
        origin: 0,
        ranges: &ranges,
        first_start: 0,
        last_end: 5,
    };
    let mut masks = [0_u64; 5];
    let error = nav
        .classify(&history, input, (0, &batch), 0, &mut masks, &memory)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .to_ascii_lowercase()
            .contains("divide by zero")
    );
    for (i, mask) in masks.iter_mut().enumerate() {
        let result = nav.classify(
            &history,
            input,
            (0, &batch),
            i,
            std::slice::from_mut(mask),
            &memory,
        );
        assert_eq!(result.is_err(), i == 1 || i == 4);
    }
    assert_eq!(masks, [0b10, 0, 0b10, 0, 0]);
}

#[test]
fn same_batch_and_cross_batch_navigation_groups_preserve_defaults_and_nulls() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let memory = MemoryConsumer::new("same-batch-nav-test").register(&pool);
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
    // Retain the NULL boundary case, then require cross-batch NEXT at
    // row 2 and PREV at row 3 to set their bits for the 18 -> 20 boundary.
    for (boundary, expected0, expected1) in [
        (None, [0b11, 0b01, 0b00], [0b00, 0b10, 0b11]),
        (Some(18), [0b11, 0b11, 0b11], [0b01, 0b10, 0b11]),
    ] {
        // Split 6 rows across two 3-row batches to exercise both same-batch and
        // cross-batch PREV(1) and NEXT(1) with in-range NULL and explicit default.
        let b0 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![Some(10), Some(15), boundary]))
                    as ArrayRef,
            ],
        )
        .unwrap();
        let b1 =
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(vec![Some(20), Some(5), Some(8)]))
                    as ArrayRef],
            )
            .unwrap();
        let mut history =
            SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
        history.append(b0.clone()).unwrap();
        history.append(b1.clone()).unwrap();

        let mut nav = StaticNavigation::default();
        // Bit 0b01: v > PREV(v, 1, 0)
        nav.add(
            StaticRule::Compare(
                0,
                Operator::Gt,
                Neighbor {
                    column: 0,
                    shift: -1,
                    default: Some(Arc::new(ScalarValue::Int64(Some(0)))),
                },
            ),
            0b01,
        )
        .unwrap();
        // Bit 0b10: v < NEXT(v, 1, 100)
        nav.add(
            StaticRule::Compare(
                0,
                Operator::Lt,
                Neighbor {
                    column: 0,
                    shift: 1,
                    default: Some(Arc::new(ScalarValue::Int64(Some(100)))),
                },
            ),
            0b10,
        )
        .unwrap();

        // Single partition spanning both batches: 0..6
        let partition_range = 0..6;
        let input = NavigationInput {
            origin: 0,
            ranges: std::slice::from_ref(&partition_range),
            first_start: 0,
            last_end: 6,
        };
        let mut m0 = [0_u64; 3];
        nav.classify(&history, input, (0, &b0), 0, &mut m0, &memory)
            .unwrap();
        let mut m1 = [0_u64; 3];
        nav.classify(&history, input, (3, &b1), 0, &mut m1, &memory)
            .unwrap();

        assert_eq!(m0, expected0);
        assert_eq!(m1, expected1);
    }
}

#[test]
fn offset_expression_requires_boolean_root_and_matching_arity() {
    let schema = |ty| Arc::new(Schema::new(vec![Field::new("v", ty, true)]));
    let neighbor = Neighbor {
        column: 0,
        shift: 0,
        default: None,
    };
    let col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("v", 0));
    let is_null: Arc<dyn PhysicalExpr> = Arc::new(IsNullExpr::new(Arc::clone(&col)));
    let null_batch = RecordBatch::try_new(
        schema(DataType::Null),
        vec![Arc::new(NullArray::new(2)) as ArrayRef],
    )
    .unwrap();
    for (field_ty, predicate, input_count, expected) in [
        (DataType::Null, Arc::clone(&col), 1, false),
        (DataType::Int64, Arc::clone(&col), 1, false),
        (DataType::Boolean, Arc::clone(&col), 0, false),
        (DataType::Boolean, Arc::clone(&col), 2, false),
        (DataType::Null, is_null, 1, true),
    ] {
        let inputs = vec![neighbor.clone(); input_count];
        let expr = OffsetExpression::try_new(predicate, inputs, schema(field_ty.clone()));
        assert_eq!(
            expr.is_some(),
            expected,
            "{field_ty:?} inputs={input_count}"
        );
        if let Some(expr) = expr {
            let mut out = [0_u64; 2];
            expr.apply(&null_batch, &mut out, 0b01).unwrap();
            assert_eq!(out, [0b01, 0b01]);
        }
    }
    let bool_expr =
        OffsetExpression::try_new(col, vec![neighbor], schema(DataType::Boolean))
            .unwrap();
    let mut out = [0_u64; 2];
    let err = bool_expr.apply(&null_batch, &mut out, 0b01).unwrap_err();
    assert!(matches!(
        err,
        datafusion::common::DataFusionError::Internal(msg) if msg.contains("non-boolean")
    ));
    assert_eq!(out, [0, 0]);
}

fn eval_expr_bits(
    predicate: &Arc<dyn PhysicalExpr>,
    batch: &RecordBatch,
    bit: u64,
) -> datafusion::common::Result<Vec<u64>> {
    let array = predicate.evaluate(batch)?.into_array(batch.num_rows())?;
    let booleans = array.as_boolean();
    Ok((0..batch.num_rows())
        .map(|row| {
            if booleans.is_valid(row) && booleans.value(row) {
                bit
            } else {
                0
            }
        })
        .collect())
}

fn int64_arithmetic_predicate(
    arith_op: Operator,
    cmp_op: Operator,
    rhs: i64,
    fail_on_overflow: bool,
) -> Arc<dyn PhysicalExpr> {
    Arc::new(BinaryExpr::new(
        Arc::new(
            BinaryExpr::new(
                Arc::new(Column::new("a", 0)),
                arith_op,
                Arc::new(Column::new("b", 1)),
            )
            .with_fail_on_overflow(fail_on_overflow),
        ),
        cmp_op,
        Arc::new(Literal::new(ScalarValue::Int64(Some(rhs)))),
    ))
}

#[test]
fn int64_arithmetic_zero_shift_executes_fast_path_on_wide_chunks()
-> datafusion::common::Result<()> {
    const ROWS: usize = 150;
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
    ]));
    let a: Vec<Option<i64>> = (0..ROWS)
        .map(|i| match i {
            2 | 70 => None,
            17 => Some(i64::MAX),
            135 => Some(i64::MIN),
            _ if i % 11 == 0 => None,
            _ => Some((i as i64) * 3 - 40),
        })
        .collect();
    let b: Vec<Option<i64>> = (0..ROWS)
        .map(|i| match i {
            2 => Some(i64::MIN),
            17 | 70 | 135 => None,
            _ if i % 13 == 0 => None,
            _ => Some((i as i64) * 2 - 45),
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(a)) as ArrayRef,
            Arc::new(Int64Array::from(b)) as ArrayRef,
        ],
    )?;
    let predicate = int64_arithmetic_predicate(Operator::Minus, Operator::Gt, 10, true);
    let bit = 0b0100;
    let expected = eval_expr_bits(&predicate, &batch, bit)?;
    let expr = OffsetExpression::try_new(
        predicate,
        (0..2)
            .map(|column| Neighbor {
                column,
                shift: 0,
                default: None,
            })
            .collect(),
        Arc::clone(&schema),
    )
    .unwrap();
    assert!(expr.int64_compare.is_some());
    let mut nav = StaticNavigation::default();
    nav.add(StaticRule::Expr(expr), bit).unwrap();

    let mut masks = vec![0_u64; ROWS];
    int64_compare::take_applied_rows();
    nav.classify_current(&batch, 0, &mut masks)?;
    assert_eq!(int64_compare::take_applied_rows(), ROWS);
    assert_eq!(masks, expected);

    // Empty history + zero-byte pool verifies zero-shift Arithmetic reads `batch`
    // directly without history/partition lookup or scratch allocations.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let no_scratch = MemoryConsumer::new("no scratch").register(&pool);
    let empty_history =
        SharedHistoryBuffer::new(Arc::clone(&schema), no_scratch.new_empty());
    let ranges = [0..37, 37..101, 101..ROWS];
    let input = NavigationInput {
        origin: 0,
        ranges: &ranges,
        first_start: 0,
        last_end: ROWS,
    };
    masks.fill(0);
    int64_compare::take_applied_rows();
    nav.classify(
        &empty_history,
        input,
        (0, &batch),
        0,
        &mut masks,
        &no_scratch,
    )?;
    assert_eq!(int64_compare::take_applied_rows(), ROWS);
    assert_eq!(masks, expected);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn int64_arithmetic_shifted_executes_fast_path_across_partitions()
-> datafusion::common::Result<()> {
    const TOTAL: usize = 170;
    const ORIGIN: usize = 10;
    const ROWS: usize = 150;
    let raw_schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
    let expr_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
    ]));
    let raw_a: Vec<Option<i64>> = (0..TOTAL)
        .map(|i| match i % 7 {
            0 => None,
            1 => Some(100),
            2 => Some(190),
            3 => Some(279),
            4 => Some(370),
            5 => Some(50),
            _ => Some(140),
        })
        .collect();
    let raw_batch = RecordBatch::try_new(
        Arc::clone(&raw_schema),
        vec![Arc::new(Int64Array::from(raw_a.clone())) as ArrayRef],
    )?;
    let state = new_unbounded_state_memory();
    let mut history =
        SharedHistoryBuffer::new(Arc::clone(&raw_schema), state.new_empty());
    for at in (0..TOTAL).step_by(40) {
        history.append(raw_batch.slice(at, (TOTAL - at).min(40)))?;
    }
    let batch = raw_batch.slice(ORIGIN, ROWS);
    let partitions = [3..45, 45..46, 46..110, 110..165];
    let ranges = [0..35, 35..36, 36..100, 100..ROWS];
    let input = NavigationInput {
        origin: ORIGIN,
        ranges: &ranges,
        first_start: 3,
        last_end: 165,
    };
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let no_scratch = MemoryConsumer::new("no scratch").register(&pool);
    let bit = 0b1000;

    for default in [None, Some(189_i64)] {
        let predicate =
            int64_arithmetic_predicate(Operator::Minus, Operator::GtEq, 90, true);
        let cur: Vec<Option<i64>> = (0..ROWS).map(|i| raw_a[ORIGIN + i]).collect();
        let prev: Vec<Option<i64>> = (0..ROWS)
            .map(|i| {
                let row = ORIGIN + i;
                let part = &partitions[partitions.partition_point(|p| p.end <= row)];
                if row > part.start {
                    raw_a[row - 1]
                } else {
                    default
                }
            })
            .collect();
        let ref_batch = RecordBatch::try_new(
            Arc::clone(&expr_schema),
            vec![
                Arc::new(Int64Array::from(cur)) as ArrayRef,
                Arc::new(Int64Array::from(prev)) as ArrayRef,
            ],
        )?;
        let expected = eval_expr_bits(&predicate, &ref_batch, bit)?;
        let expr = OffsetExpression::try_new(
            predicate,
            vec![
                Neighbor {
                    column: 0,
                    shift: 0,
                    default: None,
                },
                Neighbor {
                    column: 0,
                    shift: -1,
                    default: default.map(|v| Arc::new(ScalarValue::Int64(Some(v)))),
                },
            ],
            Arc::clone(&expr_schema),
        )
        .unwrap();
        assert!(expr.int64_compare.is_some());
        let mut nav = StaticNavigation::default();
        nav.add(StaticRule::Expr(expr), bit).unwrap();

        let mut masks = vec![0_u64; ROWS];
        int64_compare::take_applied_rows();
        nav.classify(&history, input, (0, &batch), 0, &mut masks, &no_scratch)?;
        assert_eq!(int64_compare::take_applied_rows(), ROWS);
        assert_eq!(masks, expected, "default={default:?}");
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn int64_arithmetic_wide_chunk_overflow_wrapping_and_nulls()
-> datafusion::common::Result<()> {
    const ROWS: usize = 150;
    const SENTINEL: u64 = 16;
    let bit = 0b0100;
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
    ]));
    // Chunk 0 (0..64) has NULL-guarded extremes; chunk 1 (64..128) overflows at 70..=71;
    // chunk 2 (128..150) has no overflow.
    let a: Vec<Option<i64>> = (0..ROWS)
        .map(|i| match i {
            3 => None,
            4 | 70 => Some(i64::MAX),
            71 => Some(i64::MIN),
            _ => Some((i as i64) * 3 - 40),
        })
        .collect();
    let b: Vec<Option<i64>> = (0..ROWS)
        .map(|i| match i {
            3 => Some(i64::MIN),
            4 => None,
            70 => Some(-1),
            71 => Some(1),
            _ => Some((i as i64) * 2 - 45),
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(a)) as ArrayRef,
            Arc::new(Int64Array::from(b)) as ArrayRef,
        ],
    )?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = MemoryConsumer::new("arith overflow").register(&pool);
    let empty_history = SharedHistoryBuffer::new(Arc::clone(&schema), memory.new_empty());
    let input = NavigationInput {
        origin: 0,
        ranges: std::slice::from_ref(&(0..ROWS)),
        first_start: 0,
        last_end: ROWS,
    };

    for checked in [false, true] {
        let predicate =
            int64_arithmetic_predicate(Operator::Minus, Operator::Gt, 10, checked);
        let prefix_expected: Vec<u64> =
            eval_expr_bits(&predicate, &batch.slice(0, 64), bit)?
                .into_iter()
                .map(|m| SENTINEL | m)
                .collect();
        let full_expected = (!checked).then(|| {
            eval_expr_bits(&predicate, &batch, bit)
                .unwrap()
                .into_iter()
                .map(|m| SENTINEL | m)
                .collect::<Vec<_>>()
        });
        let expr = OffsetExpression::try_new(
            predicate,
            (0..2)
                .map(|column| Neighbor {
                    column,
                    shift: 0,
                    default: None,
                })
                .collect(),
            Arc::clone(&schema),
        )
        .unwrap();
        let mut nav = StaticNavigation::default();
        nav.add(StaticRule::Expr(expr), bit).unwrap();

        for use_classify in [false, true] {
            let mut masks = vec![SENTINEL; ROWS];
            int64_compare::take_applied_rows();
            let result = if use_classify {
                nav.classify(&empty_history, input, (0, &batch), 0, &mut masks, &memory)
            } else {
                nav.classify_current(&batch, 0, &mut masks)
            };
            if checked {
                assert!(result.is_err());
                assert_eq!(int64_compare::take_applied_rows(), 64);
                assert_eq!(&masks[..64], prefix_expected.as_slice());
                assert!(masks[64..].iter().all(|&m| m == SENTINEL));
            } else {
                result?;
                assert_eq!(int64_compare::take_applied_rows(), 64 + (ROWS - 128));
                assert_eq!(masks, full_expected.as_ref().unwrap().as_slice());
            }
        }
    }

    // Shifted `(a - PREV(a, 1, -1)) >= 90` overflows at partition boundary row 70,
    // exercising the segmented fallback after chunk 0 succeeds on the fast path.
    let single_schema =
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
    let shifted_a: Vec<Option<i64>> = (0..ROWS)
        .map(|i| match i {
            0 => Some(100),
            10 | 12 => None,
            11 | 70 => Some(i64::MAX),
            71 => Some(-2),
            72 => Some(90),
            _ => Some(((i % 5) as i64) * 50),
        })
        .collect();
    let shifted_batch = RecordBatch::try_new(
        Arc::clone(&single_schema),
        vec![Arc::new(Int64Array::from(shifted_a.clone())) as ArrayRef],
    )?;
    let state = new_unbounded_state_memory();
    let mut history =
        SharedHistoryBuffer::new(Arc::clone(&single_schema), state.new_empty());
    history.append(shifted_batch.clone())?;
    let ranges = [0..70, 70..ROWS];
    let shifted_input = NavigationInput {
        origin: 0,
        ranges: &ranges,
        first_start: 0,
        last_end: ROWS,
    };
    let prev_vals: Vec<Option<i64>> = (0..ROWS)
        .map(|i| {
            if i == 0 || i == 70 {
                Some(-1)
            } else {
                shifted_a[i - 1]
            }
        })
        .collect();
    let ref_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(shifted_a)) as ArrayRef,
            Arc::new(Int64Array::from(prev_vals)) as ArrayRef,
        ],
    )?;
    for checked in [false, true] {
        let predicate =
            int64_arithmetic_predicate(Operator::Minus, Operator::GtEq, 90, checked);
        let expr = OffsetExpression::try_new(
            Arc::clone(&predicate),
            vec![
                Neighbor {
                    column: 0,
                    shift: 0,
                    default: None,
                },
                Neighbor {
                    column: 0,
                    shift: -1,
                    default: Some(Arc::new(ScalarValue::Int64(Some(-1)))),
                },
            ],
            Arc::clone(&schema),
        )
        .unwrap();
        let mut nav = StaticNavigation::default();
        nav.add(StaticRule::Expr(expr), bit).unwrap();

        let mut masks = vec![SENTINEL; ROWS];
        int64_compare::take_applied_rows();
        let result = nav.classify(
            &history,
            shifted_input,
            (0, &shifted_batch),
            0,
            &mut masks,
            &memory,
        );
        assert_eq!(int64_compare::take_applied_rows(), 64);
        if checked {
            assert!(result.is_err());
        } else {
            result?;
            let expected: Vec<u64> = eval_expr_bits(&predicate, &ref_batch, bit)?
                .into_iter()
                .map(|m| SENTINEL | m)
                .collect();
            assert_eq!(masks, expected);
        }
    }
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
