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

//! Optional flat/precheck column binding tests.

use super::*;
use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};

fn nullable_true_bit(values: Vec<bool>, validity: Vec<bool>) -> BooleanArray {
    BooleanArray::new(
        BooleanBuffer::from(values),
        Some(NullBuffer::from(validity)),
    )
}

#[test]
fn nullable_boolean_rows_prechecks_and_clipped_presence_follow_sql_is_true() {
    let symbol = SymbolId::try_new(1, 2).unwrap();
    let precheck = ResolvedBoolColumn::new_validated(3);
    for (validity, expected, present) in [
        (
            [false, true, false, true],
            [false, true, false, false],
            true,
        ),
        ([false; 4], [false; 4], false),
    ] {
        let first = nullable_true_bit(vec![true, true], validity[..2].to_vec());
        let second = nullable_true_bit(vec![true, false], validity[2..].to_vec());
        assert!(first.value(0) && !first.is_valid(0));
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![vec![first.clone(), second.clone()]; 2],
            vec![vec![first, second]],
            vec![None, None, None, Some(0)],
            vec![2, 4],
            vec![0, 0],
        );
        for (start, end, expected_presence) in
            [(0, 4, present), (1, 4, present), (2, 4, false)]
        {
            let view =
                MultiBatchBoolColumns::for_range(provider.backing(), start, end).unwrap();
            for (relative, &expected) in expected[start..end].iter().enumerate() {
                let location = view.locate(relative).unwrap();
                assert_eq!(location.local_row, start + relative);
                assert_eq!(view.get_bool_with_loc(symbol, location), expected);
                assert_eq!(
                    view.get_bool_from_col_with_loc(precheck, location),
                    expected
                );
            }
            assert_eq!(view.locate(end - start), None);
            let mut work = 0;
            assert_eq!(
                view.symbol_is_present(symbol, &mut |units| {
                    work += units;
                    Ok(())
                })
                .unwrap(),
                expected_presence
            );
            assert_eq!(work, end - start);

            for first in 0..=view.num_rows() {
                for last in first..=view.num_rows() {
                    let mut work = None;
                    let present = view
                        .symbol_is_present_in_range(symbol, first..last, &mut |units| {
                            assert_eq!(work.replace(units), None);
                            Ok(())
                        })
                        .unwrap();
                    assert_eq!(
                        present,
                        expected[start + first..start + last].contains(&true)
                    );
                    assert_eq!(work, Some(last - first));
                }
            }
        }
    }
}

#[test]
fn range_views_preserve_physical_offsets_values_and_presence_cancellation() {
    let array = BooleanArray::from(vec![false, true, false, true, false]);
    let backing = Arc::new(MultiBatchBoolColumnsBacking {
        columns: vec![None, Some(array.clone())],
        pre_check_columns: vec![array],
        pre_check_slots: Arc::from([Some(0)]),
        total_rows: 5,
        _memory: crate::execution::common::memory::new_unbounded_state_memory()
            .new_empty(),
    });
    let symbol = SymbolId::try_new(1, 2).unwrap();
    for (start, end, expected) in [
        (1, 4, Ok(vec![true, false, true])),
        (5, 5, Ok(vec![])),
        (4, 2, Err("range start 4 exceeds end 2")),
        (0, 6, Err("range end 6 exceeds backing row count 5")),
    ] {
        let view = MultiBatchBoolColumns::for_range(Arc::clone(&backing), start, end);
        match expected {
            Err(fragment) => assert!(view.unwrap_err().to_string().contains(fragment)),
            Ok(expected) => {
                let view = view.unwrap();
                assert_eq!(view.num_rows(), expected.len());
                for (relative, expected) in expected.into_iter().enumerate() {
                    let location = view.locate(relative).unwrap();
                    assert_eq!(location.local_row, start + relative);
                    assert_eq!(view.get_bool_with_loc(symbol, location), expected);
                    assert_eq!(
                        view.get_bool_from_col_with_loc(
                            ResolvedBoolColumn::new_validated(0),
                            location
                        ),
                        expected
                    );
                }
                assert_eq!(view.locate(end - start), None);
            }
        }
    }
    let view = MultiBatchBoolColumns::for_range(backing, 0, 1).unwrap();
    for (start, end) in [(1, 0), (0, 2)] {
        let error = view
            .symbol_is_present_in_range(symbol, start..end, &mut |_| {
                panic!("invalid range reported presence work")
            })
            .unwrap_err();
        assert!(error.to_string().contains("outside its Boolean provider"));
    }
    let mut callbacks = 0;
    let error = view
        .symbol_is_present(symbol, &mut |units| {
            assert_eq!(units, 1);
            callbacks += 1;
            Err(DataFusionError::Execution("cancelled".into()))
        })
        .unwrap_err();
    assert!(error.to_string().contains("cancelled"));
    assert_eq!(callbacks, 1);
}

#[test]
fn bitmap_guards_preserve_nulls_nonbyte_offsets_and_word_boundaries() {
    let symbol = SymbolId::try_new(1, 2).unwrap();
    let column = ResolvedBoolColumn::new_validated(0);
    let values: Vec<_> = (0..160).map(|row| row % 13 < 4).collect();
    let valid: Vec<_> = (0..160).map(|row| row % 7 != 1).collect();
    let symbol_array = nullable_true_bit(values, valid).slice(3, 147);
    let precheck_values: Vec<_> = (0..160).map(|row| row % 11 < 3).collect();
    let precheck_valid: Vec<_> = (0..160).map(|row| row % 5 != 2).collect();
    let precheck_array = nullable_true_bit(precheck_values, precheck_valid).slice(3, 147);
    let backing = Arc::new(MultiBatchBoolColumnsBacking {
        columns: vec![None, Some(symbol_array)],
        pre_check_columns: vec![precheck_array],
        pre_check_slots: Arc::from([Some(0)]),
        total_rows: 147,
        _memory: crate::execution::common::memory::new_unbounded_state_memory()
            .new_empty(),
    });
    let view = MultiBatchBoolColumns::for_range(backing, 5, 144).unwrap();
    let necessary = [StartCondition::NecessaryAnd(
        vec![column].into_boxed_slice(),
    )];
    let either = [StartCondition::StaticSymbol(symbol), necessary[0].clone()];
    // Witness both exclusive OR branches and a row rejected by both.
    for (row, static_pass, necessary_pass) in
        [(6, true, false), (3, false, true), (0, false, false)]
    {
        let loc = view.locate(row).unwrap();
        assert_eq!(view.get_bool_with_loc(symbol, loc), static_pass);
        assert_eq!(!view.precheck_is_false(column, loc), necessary_pass);
    }
    for row in 0..=view.num_rows() {
        for len in [0, 1, 7, 8, 16, 63, 64] {
            if row + len > view.num_rows() {
                continue;
            }
            for input in [
                BooleanInput::Symbol(symbol),
                BooleanInput::GuardTrue(column),
                BooleanInput::GuardFalse(column),
            ] {
                let scalar = (0..len).fold(0, |bits, i| {
                    let loc = view.locate(row + i).unwrap();
                    let set = match input {
                        BooleanInput::Symbol(id) => view.get_bool_with_loc(id, loc),
                        BooleanInput::GuardTrue(col) => {
                            view.get_bool_from_col_with_loc(col, loc)
                        }
                        BooleanInput::GuardFalse(col) => view.precheck_is_false(col, loc),
                    };
                    bits | (u64::from(set) << i)
                });
                assert_eq!(
                    view.boolean_bits(input, row, len, &mut |_| Ok(())).unwrap(),
                    scalar
                );
            }
            for conditions in [&necessary[..], &either[..]] {
                let expected = (0..len).fold(0, |bits, i| {
                    let loc = view.locate(row + i).unwrap();
                    let pass = conditions.iter().any(|condition| match condition {
                        StartCondition::StaticSymbol(id) => {
                            view.get_bool_with_loc(*id, loc)
                        }
                        StartCondition::NecessaryAnd(columns) => {
                            columns.iter().all(|col| !view.precheck_is_false(*col, loc))
                        }
                    });
                    bits | (u64::from(pass) << i)
                });
                assert_eq!(
                    view.condition_bits(conditions, row, len, &mut |_| Ok(()))
                        .unwrap(),
                    expected
                );
            }
        }
    }
}
