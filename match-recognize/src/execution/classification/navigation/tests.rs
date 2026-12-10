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
        let check =
            |start: usize,
             expected: &[u64],
             expect_err: bool,
             applied: usize,
             resv: &datafusion::execution::memory_pool::MemoryReservation| {
                for current in [false, true] {
                    let mut masks = vec![16; expected.len()];
                    int64_compare::take_applied_rows();
                    let result = if current {
                        nav.classify_current(&batch, start, &mut masks)
                    } else {
                        nav.classify(
                            &history,
                            input,
                            (0, &batch),
                            start,
                            &mut masks,
                            resv,
                        )
                    };
                    if expect_err {
                        let err = result.unwrap_err();
                        assert!(
                            !matches!(
                                err,
                                datafusion::common::DataFusionError::ResourcesExhausted(
                                    _
                                )
                            ),
                            "{err}"
                        );
                    } else {
                        result.unwrap();
                    }
                    assert_eq!(int64_compare::take_applied_rows(), applied);
                    assert_eq!(masks.as_slice(), expected);
                }
            };
        check(0, &[16 | bit, 16], false, 2, &no_scratch);
        let full_expected = if checked {
            [16; 5]
        } else {
            [16 | bit, 16, 16 | bit, 16, 16]
        };
        check(0, &full_expected, checked, 0, &memory);
        // Isolate NULL-LHS overflow row 3 (`None > i64::MAX + 5`) from non-null row 2.
        check(3, &[16; 2], checked, 0, &memory);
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

fn check_arith(
    a: &[Option<i64>],
    b: &[Option<i64>],
    parts: &[std::ops::Range<usize>],
    shifted: Option<(usize, usize, Option<i64>)>,
    resv: &datafusion::execution::memory_pool::MemoryReservation,
    (checked, base, bit, exp_rows, err): (bool, u64, u64, usize, bool),
) -> datafusion::common::Result<()> {
    const ROWS: usize = 150;
    let origin = shifted.map_or(0, |s| s.0);
    let ranges: Vec<_> = parts
        .iter()
        .map(|p| p.start.saturating_sub(origin)..(p.end - origin).min(ROWS))
        .collect();
    let input = NavigationInput {
        origin,
        ranges: &ranges,
        first_start: parts[0].start,
        last_end: parts.last().unwrap().end,
    };
    let col = |v: &[Option<i64>]| Arc::new(Int64Array::from(v.to_vec())) as ArrayRef;
    let nb = |column, shift, d: Option<i64>| Neighbor {
        column,
        shift,
        default: d.map(|v| Arc::new(ScalarValue::Int64(Some(v)))),
    };
    let (batch, hist, ref_b, cmp, rhs, second) = match shifted {
        None => {
            let batch = RecordBatch::try_from_iter_with_nullable([
                ("a", col(a), true),
                ("b", col(b), true),
            ])?;
            let hist = SharedHistoryBuffer::new(batch.schema(), resv.new_empty());
            (batch.clone(), hist, batch, Operator::Gt, 10, nb(1, 0, None))
        }
        Some((_, chunk, def)) => {
            let raw = RecordBatch::try_from_iter_with_nullable([("a", col(a), true)])?;
            let state = new_unbounded_state_memory();
            let mut hist = SharedHistoryBuffer::new(raw.schema(), state.new_empty());
            for at in (0..a.len()).step_by(chunk) {
                hist.append(raw.slice(at, (a.len() - at).min(chunk)))?;
            }
            let prev: Vec<_> = (0..ROWS)
                .map(|i| {
                    let r = origin + i;
                    let start = parts[parts.partition_point(|p| p.end <= r)].start;
                    if r > start { a[r - 1] } else { def }
                })
                .collect();
            let ref_b = RecordBatch::try_from_iter_with_nullable([
                ("a", col(&a[origin..origin + ROWS]), true),
                ("b", col(&prev), true),
            ])?;
            (
                raw.slice(origin, ROWS),
                hist,
                ref_b,
                Operator::GtEq,
                90,
                nb(0, -1, def),
            )
        }
    };
    let diff = BinaryExpr::new(
        Arc::new(Column::new("a", 0)),
        Operator::Minus,
        Arc::new(Column::new("b", 1)),
    )
    .with_fail_on_overflow(checked);
    let lit = Arc::new(Literal::new(ScalarValue::Int64(Some(rhs))));
    let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(Arc::new(diff), cmp, lit));
    let inputs = vec![nb(0, 0, None), second];
    let expr = OffsetExpression::try_new(pred.clone(), inputs, ref_b.schema()).unwrap();
    assert!(expr.int64_compare.is_some());
    let mut nav = StaticNavigation::default();
    nav.add(StaticRule::Expr(expr), bit).unwrap();
    let eval = |rb: &RecordBatch| -> Vec<u64> {
        let arr = pred
            .evaluate(rb)
            .unwrap()
            .into_array(rb.num_rows())
            .unwrap();
        let v = arr.as_boolean();
        let at = |r| base | if v.is_valid(r) && v.value(r) { bit } else { 0 };
        (0..rb.num_rows()).map(at).collect()
    };
    let modes: &[bool] = if shifted.is_some() {
        &[true]
    } else {
        &[false, true]
    };
    for &use_cls in modes {
        let mut masks = vec![base; ROWS];
        int64_compare::take_applied_rows();
        let r = if use_cls {
            nav.classify(&hist, input, (0, &batch), 0, &mut masks, resv)
        } else {
            nav.classify_current(&batch, 0, &mut masks)
        };
        assert_eq!(r.is_err(), err);
        assert_eq!(int64_compare::take_applied_rows(), exp_rows);
        if err && shifted.is_none() {
            assert_eq!(&masks[..64], eval(&ref_b.slice(0, 64)).as_slice());
            assert!(masks[64..].iter().all(|&m| m == base));
        } else if !err {
            assert_eq!(masks, eval(&ref_b));
        }
    }
    Ok(())
}

#[test]
fn int64_arithmetic_wide_chunks() -> datafusion::common::Result<()> {
    const ROWS: usize = 150;
    let zero_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let no_scratch = MemoryConsumer::new("no scratch").register(&zero_pool);
    let mem_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mem = MemoryConsumer::new("arith overflow").register(&mem_pool);

    // 1. Zero-shift fast path (NULL-guarded extremes, 0-byte pool, empty history).
    let (mut a, mut b): (Vec<_>, Vec<_>) = (0..ROWS)
        .map(|i| {
            (
                (i % 11 != 0).then_some(i as i64 * 3 - 40),
                (i % 13 != 0).then_some(i as i64 * 2 - 45),
            )
        })
        .unzip();
    (a[2], b[2], a[17], b[17]) = (None, Some(i64::MIN), Some(i64::MAX), None);
    (a[70], b[70], a[135], b[135]) = (None, None, Some(i64::MIN), None);
    let p = [0..37, 37..101, 101..ROWS];
    check_arith(
        &a,
        &b,
        &p,
        None,
        &no_scratch,
        (true, 0, 0b0100, ROWS, false),
    )?;

    // 2. Shifted cross-partition fast path (`None` and explicit default, 0-byte pool).
    let pat = [-1, 100, 190, 279, 370, 50, 140];
    let raw_a: Vec<_> = (0..170)
        .map(|i| (pat[i % 7] >= 0).then_some(pat[i % 7]))
        .collect();
    let parts = [3..45, 45..46, 46..110, 110..165];
    for def in [None, Some(189)] {
        let c = (true, 0, 0b1000, ROWS, false);
        check_arith(&raw_a, &[], &parts, Some((10, 40, def)), &no_scratch, c)?;
    }
    assert_eq!(zero_pool.reserved(), 0);

    // 3. Zero-shift wrapping vs checked overflow (chunk 0 NULL-guarded, chunk 1 overflows at 70..=71, chunk 2 clean).
    let (mut oa, mut ob): (Vec<_>, Vec<_>) = (0..ROWS)
        .map(|i| (Some(i as i64 * 3 - 40), Some(i as i64 * 2 - 45)))
        .unzip();
    (oa[3], ob[3], oa[4], ob[4]) = (None, Some(i64::MIN), Some(i64::MAX), None);
    (oa[70], ob[70], oa[71], ob[71]) =
        (Some(i64::MAX), Some(-1), Some(i64::MIN), Some(1));
    let all_rows = 0..ROWS;
    for (chk, exp) in [(false, 64 + (ROWS - 128)), (true, 64)] {
        check_arith(
            &oa,
            &ob,
            std::slice::from_ref(&all_rows),
            None,
            &mem,
            (chk, 16, 0b0100, exp, chk),
        )?;
    }

    // 4. Shifted wrapping vs checked overflow at partition boundary row 70.
    let mut sa: Vec<_> = (0..ROWS).map(|i| Some((i % 5) as i64 * 50)).collect();
    (sa[0], sa[10], sa[11], sa[12]) = (Some(100), None, Some(i64::MAX), None);
    (sa[70], sa[71], sa[72]) = (Some(i64::MAX), Some(-2), Some(90));
    for chk in [false, true] {
        let c = (chk, 16, 0b0100, 64, chk);
        check_arith(
            &sa,
            &[],
            &[0..70, 70..ROWS],
            Some((0, ROWS, Some(-1))),
            &mem,
            c,
        )?;
    }
    assert_eq!(mem_pool.reserved(), 0);
    Ok(())
}
