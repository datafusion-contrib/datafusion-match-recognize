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

use std::collections::{HashMap, HashSet};
use std::mem::size_of_val;
use std::sync::{Arc, Weak};

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, DictionaryArray, Int8Array, Int16Array,
    Int32Array, Int64Array, ListArray, RunArray, StringArray, StringViewArray,
    StructArray, UInt8Array, UInt64Array, UnionArray, new_null_array,
};
use datafusion::arrow::buffer::{OffsetBuffer, ScalarBuffer};
use datafusion::arrow::compute::{SortOptions, concat};
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Int8Type, Int16Type, Int32Type, Schema, TimeUnit,
    UInt8Type,
};
use datafusion::common::{DataFusionError, ScalarValue};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::groups_accumulator::EmitTo;
use datafusion::logical_expr::type_coercion::functions::fields_with_udf;
use datafusion::logical_expr::{Accumulator, AggregateUDFImpl, GroupsAccumulator};
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr_common::physical_expr::PhysicalExpr;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;

use super::NavigationAgg;
use super::accumulator::NavigationAccumulator;
use super::groups_accumulator::NavigationGroupsAccumulator;
use super::helpers::{
    NavigationOrdering, NavigationOrderingSpec, normalize_state_history_array,
    state_history_data_type,
};
use crate::functions::navigation_common::NavigationKind;
use crate::functions::navigation_common::test_support::custom_run_array;

fn single_state_arrays(accumulator: &mut dyn Accumulator) -> Vec<ArrayRef> {
    accumulator
        .state()
        .unwrap()
        .iter()
        .map(|value| value.to_array().unwrap())
        .collect()
}

fn accumulator_args<'a>(
    name: &'a str,
    schema: &'a Schema,
    exprs: &'a [Arc<dyn PhysicalExpr>],
    return_field: FieldRef,
    order_bys: &'a [PhysicalSortExpr],
) -> AccumulatorArgs<'a> {
    AccumulatorArgs {
        return_field,
        schema,
        ignore_nulls: false,
        order_bys,
        is_reversed: false,
        name,
        is_distinct: false,
        exprs,
        expr_fields: &schema.fields()[..exprs.len()],
    }
}

fn assert_ordered_merge(
    udf: &NavigationAgg,
    args: AccumulatorArgs<'_>,
    parts: [&[ArrayRef]; 2],
    expected: Option<i32>,
) {
    let mut single = udf.accumulator(args.clone()).unwrap();
    let mut grouped = udf.create_groups_accumulator(args.clone()).unwrap();
    let states = parts.map(|input| {
        let mut partial = udf.accumulator(args.clone()).unwrap();
        partial.update_batch(input).unwrap();
        single
            .merge_batch(&single_state_arrays(partial.as_mut()))
            .unwrap();
        let mut partial = udf.create_groups_accumulator(args.clone()).unwrap();
        partial
            .update_batch(input, &vec![0; input[0].len()], None, 1)
            .unwrap();
        partial.state(EmitTo::All).unwrap()
    });
    // Both groups receive the same parts in opposite arrival orders.
    grouped.merge_batch(&states[0], &[0], 2).unwrap();
    grouped.merge_batch(&states[1], &[1], 2).unwrap();
    grouped.merge_batch(&states[1], &[0], 2).unwrap();
    grouped.merge_batch(&states[0], &[1], 2).unwrap();
    assert_eq!(
        single.evaluate().unwrap(),
        ScalarValue::Int32(expected),
        "{udf:?}"
    );
    for emit in [EmitTo::First(1), EmitTo::All] {
        let result = grouped.evaluate(emit).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![expected]),
            "{udf:?}"
        );
    }
}

fn shift_fields(val: Field, def: DataType, compound: bool) -> Vec<FieldRef> {
    let mut fields: Vec<FieldRef> = vec![
        Arc::new(val),
        Arc::new(Field::new("offset", DataType::UInt64, false)),
        Arc::new(Field::new("default", def, true)),
        Arc::new(Field::new("is_matched", DataType::Boolean, false)),
        Arc::new(Field::new("symbol_mask", DataType::Boolean, false)),
    ];
    if compound {
        fields.push(Arc::new(Field::new("is_first", DataType::Boolean, false)));
        fields.push(Arc::new(Field::new("lo", DataType::UInt64, false)));
    }
    fields
}

fn null_shift_args(
    value_type: DataType,
    default: ScalarValue,
    is_first: bool,
) -> (Schema, Vec<Arc<dyn PhysicalExpr>>) {
    let schema = Schema::new(shift_fields(
        Field::new("val", value_type, true),
        default.data_type(),
        true,
    ));
    let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
        Arc::new(Column::new("val", 0)),
        Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
        Arc::new(Literal::new(default)),
        Arc::new(Column::new("is_matched", 3)),
        Arc::new(Column::new("symbol_mask", 4)),
        Arc::new(Literal::new(ScalarValue::Boolean(Some(is_first)))),
        Arc::new(Literal::new(ScalarValue::UInt64(Some(0)))),
    ];
    (schema, exprs)
}

fn null_shift_batch(
    value_type: &DataType,
    default: ScalarValue,
    is_first: bool,
    mask: Vec<bool>,
) -> Vec<ArrayRef> {
    let len = mask.len();
    vec![
        new_null_array(value_type, len),
        Arc::new(UInt64Array::from(vec![1; len])),
        default.to_array_of_size(len).unwrap(),
        bool_values(vec![true; len]),
        bool_values(mask),
        bool_values(vec![is_first; len]),
        Arc::new(UInt64Array::from(vec![0; len])),
    ]
}

fn int_values(values: Vec<i32>) -> ArrayRef {
    Arc::new(Int32Array::from(values))
}

fn dictionary_history_values(start: usize) -> ArrayRef {
    let strings: Vec<String> = (start..start + 200)
        .map(|index| format!("history_value_{index:04}"))
        .collect();
    Arc::new(
        DictionaryArray::<UInt8Type>::try_new(
            UInt8Array::from_iter_values(0..200),
            Arc::new(StringViewArray::from_iter_values(strings.iter())),
        )
        .unwrap(),
    )
}

fn dictionary_history_shapes(values: ArrayRef) -> Vec<ArrayRef> {
    let field = Arc::new(
        Field::new("value", values.data_type().clone(), true).with_metadata(
            HashMap::from([("history".to_string(), "dictionary".to_string())]),
        ),
    );
    vec![
        Arc::clone(&values),
        Arc::new(StructArray::new(
            vec![Arc::clone(&field)].into(),
            vec![Arc::clone(&values)],
            None,
        )),
        Arc::new(ListArray::new(
            field,
            OffsetBuffer::from_lengths(std::iter::repeat_n(1, values.len())),
            values,
            None,
        )),
    ]
}

fn dictionary_history_batch(values: ArrayRef) -> Vec<ArrayRef> {
    let len = values.len();
    let mut input = batch(vec![0; len], vec![true; len], 1, -1);
    input[0] = values;
    input
}

fn assert_dictionary_history_schema(state: &[ArrayRef], value_type: &DataType) {
    let fields = NavigationAgg::new(NavigationKind::Prev)
        .state_fields(StateFieldsArgs {
            name: "navigation",
            input_fields: &[],
            return_field: Arc::new(Field::new("value", value_type.clone(), true)),
            ordering_fields: &[],
            is_distinct: false,
        })
        .unwrap();
    assert_eq!(state.len(), fields.len());
    for (array, field) in state.iter().zip(fields) {
        assert_eq!(array.data_type(), field.data_type());
    }
    assert_eq!(
        state[0].as_list::<i32>().values().data_type(),
        &state_history_data_type(value_type)
    );
}

#[test]
fn grouped_evaluate_normalizes_nested_dictionary_struct() -> datafusion::common::Result<()>
{
    let x = Arc::new(Field::new("x", DataType::Int32, false));
    let values: ArrayRef = Arc::new(StructArray::from(vec![(x, int_values(vec![7, 9]))]));
    let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![0, 1]),
        values,
    )?);
    let inner = Arc::new(Field::new("inner", dictionary.data_type().clone(), false));
    let data: ArrayRef = Arc::new(StructArray::from(vec![(inner, dictionary)]));
    let expected = ScalarValue::try_from_array(&data, 0)?;
    let mut grouped = NavigationGroupsAccumulator::new(
        NavigationKind::Prev,
        data.data_type().clone(),
        1,
        ScalarValue::Null,
    );
    grouped.update_batch(&dictionary_history_batch(data), &[0, 0], None, 1)?;
    let result = grouped.evaluate(EmitTo::All)?;
    assert_eq!(ScalarValue::try_from_array(&result, 0)?, expected);
    Ok(())
}

#[test]
fn grouped_prefix_state_uses_only_referenced_batches() -> datafusion::common::Result<()> {
    let input = dictionary_history_batch(custom_run_array(false));
    let mut acc = NavigationGroupsAccumulator::new(
        NavigationKind::Prev,
        input[0].data_type().clone(),
        1,
        ScalarValue::Null,
    );
    let mut baseline = None;
    for _ in 0..2 {
        acc.update_batch(&input, &[1, 1], None, 2)?;
        acc.update_batch(&input, &[0, 0], None, 2)?;
        assert!(acc.size() > baseline.unwrap_or(0));
        let state = acc.state(EmitTo::First(1))?;
        assert_eq!(state.len(), 2);
        for (column, index) in state.iter().zip([0, 4]) {
            let dt = state_history_data_type(input[index].data_type());
            let expected = normalize_state_history_array(&input[index], &dt)?;
            assert_eq!(column.as_list::<i32>().value(0).as_ref(), expected.as_ref());
        }
        acc.state(EmitTo::First(1))?;
        acc.merge_batch(&state, &[0], 1)?;
        assert_eq!(acc.state(EmitTo::First(1))?, state);
        assert_eq!(acc.size(), baseline.unwrap_or(acc.size()));
        baseline = Some(acc.size()); // First pass warms the retained vector capacities.
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 / Arrow 59 ListArray construction normalizes RunEndEncoded child field names to run_ends (fixed in Arrow 60 / DataFusion 56).
/*
#[test]
fn grouped_custom_run_history_roundtrips() {
    for data in dictionary_history_shapes(custom_run_array(false)) {
        let data_type = data.data_type().clone();
        let make = || {
            NavigationGroupsAccumulator::new(
                NavigationKind::Prev,
                data_type.clone(),
                1,
                ScalarValue::Null,
            )
        };
        let expected = ScalarValue::try_from_array(&data, 0).unwrap();
        let values = dictionary_history_batch(data);
        let mut grouped = make();
        grouped.update_batch(&values, &[0, 0], None, 1).unwrap();
        let state = grouped.state(EmitTo::All).unwrap();
        let converted = grouped.convert_to_state(&values, None).unwrap();
        for state in [state, converted] {
            assert_dictionary_history_schema(&state, &data_type);
            let mut merged = make();
            merged
                .merge_batch(&state, &vec![0; state[0].len()], 1)
                .unwrap();
            let result = merged.evaluate(EmitTo::All).unwrap();
            assert_eq!(result.data_type(), &data_type);
            assert_eq!(ScalarValue::try_from_array(&result, 0).unwrap(), expected);
        }
    }
}
*/

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 / Arrow 59 drops field metadata across dictionary concat/accumulator roundtrip (fixed in DataFusion 56).
/*
#[test]
fn single_history_decodes_disjoint_narrow_dictionaries_before_concat() {
    for (first, second) in dictionary_history_shapes(dictionary_history_values(0))
        .into_iter()
        .zip(dictionary_history_shapes(dictionary_history_values(200)))
    {
        let data_type = first.data_type().clone();
        let expected = ScalarValue::try_from_array(&second, 198).unwrap();
        let make = || {
            NavigationAccumulator::new(
                NavigationKind::Prev,
                data_type.clone(),
                1,
                ScalarValue::Null,
            )
        };
        let first = dictionary_history_batch(first);
        let second = dictionary_history_batch(second);
        let mut single = make();
        single.update_batch(&first).unwrap();
        single.update_batch(&second).unwrap();
        assert_eq!(single.evaluate().unwrap(), expected);
        let state = single_state_arrays(&mut single);
        assert_dictionary_history_schema(&state, &data_type);
        assert_eq!(state[0].as_list::<i32>().values().len(), 400);

        let mut merged = make();
        merged.merge_batch(&state).unwrap();
        assert_eq!(merged.evaluate().unwrap(), expected);
        // A raw update after a merge must serialize with the same state schema.
        merged.update_batch(&second).unwrap();
        let state = single_state_arrays(&mut merged);
        let mut roundtrip = make();
        roundtrip.merge_batch(&state).unwrap();
        assert_eq!(roundtrip.evaluate().unwrap(), expected);
        assert_eq!(roundtrip.evaluate().unwrap().data_type(), data_type);
    }
}
*/

#[test]
fn narrow_dictionary_restoration_deduplicates_boolean_values() {
    for (key, len) in [(DataType::UInt8, 257), (DataType::Int8, 129)] {
        let target = DataType::Dictionary(Box::new(key), Box::new(DataType::Boolean));
        let values = bool_values(vec![true; len]);
        let restored = normalize_state_history_array(&values, &target).unwrap();
        assert_eq!(restored.data_type(), &target);
        assert_eq!(restored.len(), len);
        assert_eq!(restored.to_data().child_data()[0].len(), 1);
        let decoded =
            normalize_state_history_array(&restored, &DataType::Boolean).unwrap();
        assert_eq!(decoded.as_ref(), values.as_ref());
    }
}

#[test]
fn union_history_decodes_dictionary_children_before_concat() {
    let histories = [0, 200].map(|start| {
        let values = dictionary_history_values(start);
        let field = Arc::new(Field::new("value", values.data_type().clone(), true));
        let union: ArrayRef = Arc::new(
            UnionArray::try_new(
                [(0, field)].into_iter().collect(),
                vec![0_i8; 200].into(),
                Some((0..200_i32).collect::<Vec<_>>().into()),
                vec![values],
            )
            .unwrap(),
        );
        normalize_state_history_array(&union, &state_history_data_type(union.data_type()))
            .unwrap()
    });
    let state = concat(&[histories[0].as_ref(), histories[1].as_ref()]).unwrap();
    assert_eq!(state.len(), 400);
    assert_eq!(
        state.to_data().child_data()[0].data_type(),
        &DataType::Utf8View
    );
}

#[test]
fn history_widens_narrow_run_ends_before_concat() {
    let values: ArrayRef = Arc::new(
        RunArray::<Int16Type>::try_new(
            &Int16Array::from(vec![20_000]),
            &Int32Array::from(vec![7]),
        )
        .unwrap(),
    );
    let data_type = values.data_type().clone();
    let make = || {
        NavigationAccumulator::new(
            NavigationKind::Prev,
            data_type.clone(),
            1,
            ScalarValue::Null,
        )
    };
    let mut accumulator = make();
    for _ in 0..2 {
        accumulator
            .update_batch(&dictionary_history_batch(Arc::clone(&values)))
            .unwrap();
    }
    let state = single_state_arrays(&mut accumulator);
    assert_dictionary_history_schema(&state, &data_type);
    assert_eq!(state[0].as_list::<i32>().values().len(), 40_000);
    let mut restored = make();
    restored.merge_batch(&state).unwrap();
    assert_eq!(
        restored.evaluate().unwrap(),
        ScalarValue::try_from_array(&values, 0).unwrap()
    );
}

// Disabled on branch-55 (DataFusion 55.3): Arrow 59 does not support dictionary packing for Boolean values (added in Arrow 60 / DataFusion 56).
/*
#[test]
fn dictionary_history_restores_values_arrow_cannot_pack() {
    let boolean: ArrayRef = bool_values(vec![true, false]);
    let list: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Boolean, true)),
        OffsetBuffer::from_lengths([1, 1]),
        Arc::clone(&boolean),
        None,
    ));
    for values in [boolean, list] {
        let dictionary: ArrayRef = Arc::new(
            DictionaryArray::<UInt8Type>::try_new(UInt8Array::from(vec![0, 1]), values)
                .unwrap(),
        );
        for values in dictionary_history_shapes(dictionary) {
            let data_type = values.data_type().clone();
            let expected = ScalarValue::try_from_array(&values, 0).unwrap();
            let mut single = NavigationAccumulator::new(
                NavigationKind::Prev,
                data_type.clone(),
                1,
                ScalarValue::Null,
            );
            single
                .update_batch(&dictionary_history_batch(values))
                .unwrap();
            let state = single_state_arrays(&mut single);
            let mut grouped = NavigationGroupsAccumulator::new(
                NavigationKind::Prev,
                data_type.clone(),
                1,
                ScalarValue::Null,
            );
            grouped.merge_batch(&state, &[0], 1).unwrap();
            let result = grouped.evaluate(EmitTo::All).unwrap();
            assert_eq!(result.data_type(), &data_type);
            assert_eq!(ScalarValue::try_from_array(&result, 0).unwrap(), expected);
        }
    }
}
*/

#[test]
fn grouped_history_decodes_disjoint_narrow_dictionaries_before_interleave() {
    for (first, second) in dictionary_history_shapes(dictionary_history_values(0))
        .into_iter()
        .zip(dictionary_history_shapes(dictionary_history_values(200)))
    {
        let data_type = first.data_type().clone();
        let expected = ScalarValue::try_from_array(&second, 197).unwrap();
        let make = || {
            NavigationGroupsAccumulator::new(
                NavigationKind::Prev,
                data_type.clone(),
                1,
                ScalarValue::Null,
            )
        };
        let first = dictionary_history_batch(first);
        let second = dictionary_history_batch(second);
        let mut groups = vec![0; 200];
        groups[199] = 1;
        for emit_to in [EmitTo::All, EmitTo::First(1)] {
            let mut grouped = make();
            grouped.update_batch(&first, &groups, None, 2).unwrap();
            grouped.update_batch(&second, &groups, None, 2).unwrap();
            let state = grouped.state(emit_to).unwrap();
            assert_dictionary_history_schema(&state, &data_type);
            let num_groups = state[0].len();
            let mut merged = make();
            merged
                .merge_batch(&state, &(0..num_groups).collect::<Vec<_>>(), num_groups)
                .unwrap();
            let result = merged.evaluate(EmitTo::All).unwrap();
            assert_eq!(result.data_type(), &data_type);
            assert_eq!(ScalarValue::try_from_array(&result, 0).unwrap(), expected);
            if matches!(emit_to, EmitTo::First(_)) {
                let surviving = grouped.state(EmitTo::All).unwrap();
                let mut remaining = make();
                remaining.merge_batch(&surviving, &[0], 1).unwrap();
                let result = remaining.evaluate(EmitTo::All).unwrap();
                assert_eq!(
                    ScalarValue::try_from_array(&result, 0).unwrap(),
                    ScalarValue::try_from_array(&first[0], 199).unwrap()
                );
            }
        }

        // convert_to_state and raw updates also mix decoded and original values.
        let mut grouped = make();
        let converted = grouped.convert_to_state(&first, None).unwrap();
        assert_dictionary_history_schema(&converted, &data_type);
        grouped.merge_batch(&converted, &groups, 2).unwrap();
        grouped.update_batch(&second, &groups, None, 2).unwrap();
        let result = grouped.evaluate(EmitTo::All).unwrap();
        assert_eq!(result.data_type(), &data_type);
        assert_eq!(ScalarValue::try_from_array(&result, 0).unwrap(), expected);
    }
}

#[test]
fn ordered_history_decodes_narrow_dictionary_keys_for_state_and_mixed_merges() {
    let key_type = dictionary_history_values(0).data_type().clone();
    let ordering = || {
        NavigationOrdering::try_new(vec![NavigationOrderingSpec {
            data_type: key_type.clone(),
            options: SortOptions::default(),
        }])
        .unwrap()
    };
    let make_single = || {
        NavigationAccumulator::try_new_with_ordering(
            NavigationKind::Prev,
            DataType::Int32,
            1,
            ScalarValue::Null,
            Some(ordering()),
        )
        .unwrap()
    };
    let make_grouped = || {
        NavigationGroupsAccumulator::try_new_with_ordering(
            NavigationKind::Prev,
            DataType::Int32,
            1,
            ScalarValue::Null,
            Some(ordering()),
        )
        .unwrap()
    };
    let input = |start: usize| {
        let mut values = batch(
            (start as i32..start as i32 + 200).collect(),
            vec![true; 200],
            1,
            -1,
        );
        values.push(dictionary_history_values(start));
        values
    };
    // Reverse arrival order forces comparisons across both dictionary batches.
    let mut single = make_single();
    single.update_batch(&input(200)).unwrap();
    single.update_batch(&input(0)).unwrap();
    let state = single_state_arrays(&mut single);
    let fields = NavigationAgg::new(NavigationKind::Prev)
        .state_fields(StateFieldsArgs {
            name: "ordered_navigation",
            input_fields: &[],
            return_field: Arc::new(Field::new("value", DataType::Int32, true)),
            ordering_fields: &[Arc::new(Field::new("key", key_type.clone(), true))],
            is_distinct: false,
        })
        .unwrap();
    assert_eq!(state[2].data_type(), fields[2].data_type());
    assert_eq!(
        state[2].as_list::<i32>().values().data_type(),
        &DataType::Utf8View
    );
    let mut merged = make_single();
    merged.update_batch(&input(0)).unwrap();
    merged.merge_batch(&state).unwrap();
    assert_eq!(merged.evaluate().unwrap(), ScalarValue::Int32(Some(398)));
    merged.update_batch(&input(400)).unwrap();
    assert_eq!(merged.evaluate().unwrap(), ScalarValue::Int32(Some(598)));
    merged.state().unwrap();

    for emit_to in [EmitTo::All, EmitTo::First(1)] {
        let mut grouped = make_grouped();
        grouped
            .update_batch(&input(200), &[0; 200], None, 1)
            .unwrap();
        grouped.update_batch(&input(0), &[0; 200], None, 1).unwrap();
        let state = grouped.state(emit_to).unwrap();
        assert_eq!(state[2].data_type(), fields[2].data_type());
        let mut merged = make_grouped();
        merged.update_batch(&input(0), &[0; 200], None, 1).unwrap();
        merged.merge_batch(&state, &[0], 1).unwrap();
        merged
            .update_batch(&input(400), &[0; 200], None, 1)
            .unwrap();
        let state = merged.state(EmitTo::All).unwrap();
        let mut roundtrip = make_grouped();
        roundtrip.merge_batch(&state, &[0], 1).unwrap();
        assert_grouped_result(roundtrip.evaluate(EmitTo::All).unwrap(), &[598]);
    }
}

fn nullable_int_values(values: Vec<Option<i32>>) -> ArrayRef {
    Arc::new(Int32Array::from(values))
}

fn offset_values(len: usize, offset: i64) -> ArrayRef {
    Arc::new(Int64Array::from(vec![offset; len]))
}

fn bool_values(values: Vec<bool>) -> ArrayRef {
    Arc::new(BooleanArray::from(values))
}

fn edge_batch(values: ArrayRef, offset: u64) -> Vec<ArrayRef> {
    let offsets = Arc::new(UInt64Array::from(vec![offset; values.len()]));
    vec![values, offsets]
}

fn batch(
    values: Vec<i32>,
    matched: Vec<bool>,
    offset: i64,
    default: i32,
) -> Vec<ArrayRef> {
    let len = values.len();
    let matched = bool_values(matched);
    vec![
        int_values(values),
        offset_values(len, offset),
        int_values(vec![default; len]),
        Arc::clone(&matched),
        matched,
    ]
}

fn qualified_batch(
    values: Vec<i32>,
    matched: Vec<bool>,
    symbol: Vec<bool>,
    offset: i64,
) -> Vec<ArrayRef> {
    let len = values.len();
    vec![
        int_values(values),
        offset_values(len, offset),
        nullable_int_values(vec![None; len]),
        bool_values(matched),
        bool_values(symbol),
    ]
}

fn new_single(
    kind: NavigationKind,
    offset: usize,
    default: ScalarValue,
) -> NavigationAccumulator {
    NavigationAccumulator::new(kind, DataType::Int32, offset, default)
}

fn new_grouped(
    kind: NavigationKind,
    offset: usize,
    default: ScalarValue,
) -> NavigationGroupsAccumulator {
    NavigationGroupsAccumulator::new(kind, DataType::Int32, offset, default)
}

fn assert_grouped_result(result: ArrayRef, expected: &[i32]) {
    let values = result
        .as_any()
        .downcast_ref::<Int32Array>()
        .expect("navigation result must preserve Int32 type");
    assert_eq!(values, &Int32Array::from(expected.to_vec()));
}

fn grouped_input_weak_refs(values: &[ArrayRef]) -> Vec<Weak<dyn Array>> {
    // The value and classifier mask (plus any ordering columns) are retained;
    // offset, default, and legacy is_matched arrays are not stored.
    values[..1]
        .iter()
        .chain(&values[4..])
        .map(Arc::downgrade)
        .collect()
}

fn assert_grouped_prefix_result(
    accumulator: &mut NavigationGroupsAccumulator,
    kind: NavigationKind,
    emit_state: bool,
    expected: i32,
) {
    let result = if emit_state {
        let state = accumulator.state(EmitTo::First(1)).unwrap();
        let mut merged = new_grouped(kind, 1, ScalarValue::Int32(Some(-1)));
        merged.merge_batch(&state, &[0], 1).unwrap();
        merged.evaluate(EmitTo::All).unwrap()
    } else {
        accumulator.evaluate(EmitTo::First(1)).unwrap()
    };
    assert_grouped_result(result, &[expected]);
}

#[test]
fn single_state_preserves_symbol_mask_for_grouped_merge() {
    let input = qualified_batch(
        vec![10, 20, 30],
        vec![false, true, true],
        vec![false, true, false],
        1,
    );
    let mut single = new_single(NavigationKind::Next, 1, ScalarValue::Null);
    single.update_batch(&input).unwrap();
    let state = single_state_arrays(&mut single);
    assert_eq!(state.len(), 2);
    assert_eq!(
        state[1].as_list::<i32>().value(0).as_boolean(),
        input[4].as_boolean()
    );
    let mut grouped = new_grouped(NavigationKind::Next, 1, ScalarValue::Null);
    grouped.merge_batch(&state, &[0], 1).unwrap();
    assert_grouped_result(grouped.evaluate(EmitTo::All).unwrap(), &[30]);
}

#[test]
fn single_merges_multiple_state_rows_after_update() {
    let mut grouped = new_grouped(NavigationKind::Prev, 1, ScalarValue::Null);
    grouped
        .update_batch(
            &qualified_batch(
                vec![20, 30, 40],
                vec![true; 3],
                vec![false, true, false],
                1,
            ),
            &[0, 1, 2],
            None,
            3,
        )
        .unwrap();
    let state = grouped.state(EmitTo::All).unwrap();
    let mut single = new_single(NavigationKind::Prev, 1, ScalarValue::Null);
    single
        .update_batch(&batch(vec![10], vec![true], 1, 0))
        .unwrap();
    single.merge_batch(&state).unwrap();
    assert_eq!(single.evaluate().unwrap(), ScalarValue::Int32(Some(20)));
    let merged = single.state().unwrap();
    assert_grouped_result(
        merged[0].to_array().unwrap().as_list::<i32>().value(0),
        &[10, 20, 30, 40],
    );
}

#[test]
fn single_group_shifts_can_land_on_buffer_rows() {
    let cases = [
        (
            NavigationKind::Prev,
            vec![100, 10, 20],
            vec![false, true, true],
            100,
        ),
        (
            NavigationKind::Next,
            vec![10, 20, 100, 200],
            vec![true, true, false, false],
            200,
        ),
    ];

    for (kind, values, matched, expected) in cases {
        let mut accumulator = new_single(kind, 2, ScalarValue::Int32(None));
        accumulator
            .update_batch(&batch(values, matched, 2, 0))
            .unwrap();
        assert_eq!(
            accumulator.evaluate().unwrap(),
            ScalarValue::Int32(Some(expected)),
            "{kind:?}"
        );
    }
}

#[test]
fn shift_fallback_preserves_the_typed_default() {
    for (kind, len, offset, default) in [
        (NavigationKind::Prev, 0, 1, Some(999)),
        (NavigationKind::Next, 0, 1, None),
        (NavigationKind::Prev, 3, 5, Some(-1)),
        (NavigationKind::Next, 3, 5, None),
    ] {
        let mut accumulator = new_single(
            kind,
            offset,
            default.map_or(ScalarValue::Null, |value| ScalarValue::Int32(Some(value))),
        );
        accumulator
            .update_batch(&batch(
                vec![10; len],
                vec![true; len],
                offset as i64,
                default.unwrap_or_default(),
            ))
            .unwrap();
        assert_eq!(
            accumulator.evaluate().unwrap(),
            ScalarValue::Int32(default),
            "{kind:?}"
        );
    }
}

#[test]
fn symbol_masks_choose_the_anchor_before_physical_navigation() {
    let cases = [
        (NavigationKind::Prev, vec![true, false, true, false, true]),
        (NavigationKind::Next, vec![true, false, true, false, false]),
    ];

    for (kind, symbol_mask) in cases {
        let mut accumulator = new_single(kind, 1, ScalarValue::Int32(None));
        accumulator
            .update_batch(&qualified_batch(
                vec![10, 20, 30, 40, 50],
                vec![true; 5],
                symbol_mask,
                1,
            ))
            .unwrap();
        assert_eq!(
            accumulator.evaluate().unwrap(),
            ScalarValue::Int32(Some(40)),
            "{kind:?}"
        );
    }
}

#[test]
fn single_group_shifts_preserve_row_order_across_batches() {
    for (kind, second_mask) in [
        (NavigationKind::Prev, [true, true]),
        (NavigationKind::Next, [false, false]),
    ] {
        let mut accumulator = new_single(kind, 1, ScalarValue::Int32(None));
        accumulator
            .update_batch(&batch(vec![10, 20], vec![true, true], 1, 0))
            .unwrap();
        accumulator
            .update_batch(&batch(vec![30, 40], second_mask.to_vec(), 1, 0))
            .unwrap();
        assert_eq!(
            accumulator.evaluate().unwrap(),
            ScalarValue::Int32(Some(30)),
            "{kind:?}"
        );
    }
}

#[test]
fn single_group_prev_finds_a_match_before_trailing_buffer_rows() {
    let mut accumulator = new_single(NavigationKind::Prev, 1, ScalarValue::Int32(None));
    accumulator
        .update_batch(&batch(vec![10, 20], vec![true, true], 1, 0))
        .unwrap();
    accumulator
        .update_batch(&batch(vec![30, 40, 50], vec![true, false, false], 1, 0))
        .unwrap();
    assert_eq!(
        accumulator.evaluate().unwrap(),
        ScalarValue::Int32(Some(20))
    );
}

#[test]
fn accumulator_factories_validate_and_cast_defaults() {
    let invalid = ScalarValue::Utf8(Some("not-an-int".into()));
    let single = NavigationAccumulator::try_new(
        NavigationKind::Prev,
        DataType::Int32,
        1,
        invalid.clone(),
    )
    .unwrap_err();
    let grouped = NavigationGroupsAccumulator::try_new(
        NavigationKind::Prev,
        DataType::Int32,
        1,
        invalid,
    )
    .unwrap_err();
    for error in [single, grouped] {
        assert!(
            error
                .to_string()
                .contains("failed to cast MATCH_RECOGNIZE navigation default")
        );
    }
    let mut single = NavigationAccumulator::try_new(
        NavigationKind::Prev,
        DataType::Int32,
        1,
        ScalarValue::Utf8(Some("7".into())),
    )
    .unwrap();
    assert_eq!(single.evaluate().unwrap(), ScalarValue::Int32(Some(7)));
    let mut grouped = NavigationGroupsAccumulator::try_new(
        NavigationKind::Prev,
        DataType::Int32,
        1,
        ScalarValue::Null,
    )
    .unwrap();
    grouped
        .update_batch(&batch(vec![10], vec![true], 1, 0), &[0], None, 1)
        .unwrap();
    let result = grouped.evaluate(EmitTo::All).unwrap();
    assert_eq!(
        result.as_any().downcast_ref::<Int32Array>().unwrap(),
        &Int32Array::from(vec![None])
    );
}

#[test]
fn both_accumulators_forward_classifier_mask_errors() {
    let values = batch(vec![10, 20], vec![true, true], 1, 0);
    let missing_classifier = &values[..4];
    let mut single = new_single(NavigationKind::Prev, 1, ScalarValue::Int32(None));
    let mut grouped = new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(None));
    let empty = batch(vec![], vec![], 1, 0);
    single.update_batch(&empty).unwrap();
    grouped.update_batch(&empty, &[], None, 0).unwrap();
    let errors = [
        single.update_batch(missing_classifier).unwrap_err(),
        grouped
            .update_batch(missing_classifier, &[0, 0], None, 1)
            .unwrap_err(),
    ];
    for error in errors {
        assert!(error.to_string().contains("expects argument 4"));
    }
}

#[test]
fn grouped_shifts_follow_each_groups_anchor_and_buffer_rows() {
    for (kind, offset, values, matched, groups, expected) in [
        (
            NavigationKind::Prev,
            1,
            vec![10, 100, 20, 200, 30, 300],
            vec![true; 6],
            vec![0, 1, 0, 1, 0, 1],
            vec![20, 200],
        ),
        (
            NavigationKind::Next,
            1,
            vec![10, 100, 20, 200, 30, 300],
            vec![true, true, true, true, false, false],
            vec![0, 1, 0, 1, 0, 1],
            vec![30, 300],
        ),
        (
            NavigationKind::Prev,
            2,
            vec![100, 10, 20],
            vec![false, true, true],
            vec![0, 0, 0],
            vec![100],
        ),
    ] {
        let mut accumulator = new_grouped(kind, offset, ScalarValue::Int32(Some(-1)));
        accumulator
            .update_batch(
                &batch(values, matched, offset as i64, -1),
                &groups,
                None,
                expected.len(),
            )
            .unwrap();
        assert_grouped_result(accumulator.evaluate(EmitTo::All).unwrap(), &expected);
    }
}

#[test]
fn grouped_shift_state_merge_preserves_sequence_and_buffers() {
    for kind in [NavigationKind::Prev, NavigationKind::Next] {
        let (first_values, first_groups, second_values, second_groups, expected) =
            match kind {
                NavigationKind::Prev => (
                    batch(vec![10, 100], vec![true, true], 1, 0),
                    vec![0, 1],
                    batch(vec![20, 200], vec![true, true], 1, 0),
                    vec![0, 1],
                    [10, 100],
                ),
                NavigationKind::Next => (
                    batch(vec![10, 100, 20, 200], vec![true, true, true, true], 1, -1),
                    vec![0, 1, 0, 1],
                    batch(vec![30, 300], vec![false, false], 1, -1),
                    vec![0, 1],
                    [30, 300],
                ),
                NavigationKind::First | NavigationKind::Last => unreachable!(),
            };

        let default = if kind == NavigationKind::Next {
            ScalarValue::Int32(Some(-1))
        } else {
            ScalarValue::Int32(None)
        };
        let mut first_partial = new_grouped(kind, 1, default.clone());
        first_partial
            .update_batch(&first_values, &first_groups, None, 2)
            .unwrap();
        let first_state = first_partial.state(EmitTo::All).unwrap();

        let mut second_partial = new_grouped(kind, 1, default.clone());
        second_partial
            .update_batch(&second_values, &second_groups, None, 2)
            .unwrap();
        let second_state = second_partial.state(EmitTo::All).unwrap();

        let mut merged = new_grouped(kind, 1, default);
        merged.merge_batch(&first_state, &[0, 1], 2).unwrap();
        merged.merge_batch(&second_state, &[0, 1], 2).unwrap();
        assert_grouped_result(merged.evaluate(EmitTo::All).unwrap(), &expected);
    }
}

#[test]
fn grouped_shift_merge_counts_shared_state_buffers_once() {
    const GROUPS: usize = 1_024;
    const MEMORY_BOUND: usize = 1024 * 1024;

    let groups = (0..GROUPS).flat_map(|group| [group; 2]).collect::<Vec<_>>();
    let state_groups = (0..GROUPS).collect::<Vec<_>>();
    for kind in [NavigationKind::Prev, NavigationKind::Next] {
        for separate_masks in [false, true] {
            let matched = (0..2 * GROUPS)
                .map(|row| kind == NavigationKind::Prev || row % 2 == 0)
                .collect::<Vec<_>>();
            let mut values = batch(
                (0..2 * GROUPS).map(|row| row as i32).collect(),
                matched.clone(),
                1,
                -1,
            );
            if separate_masks {
                values[4] = bool_values(matched);
            }
            let make_accumulator = || new_grouped(kind, 1, ScalarValue::Int32(Some(-1)));
            let mut partial = make_accumulator();
            partial
                .update_batch(&values, &groups, None, GROUPS)
                .unwrap();
            let state = partial.state(EmitTo::All).unwrap();
            let shared_value_bytes =
                state[0].as_list::<i32>().values().get_buffer_memory_size();
            let mut merged = make_accumulator();
            merged.merge_batch(&state, &state_groups, GROUPS).unwrap();
            drop(state);

            // Allow ample space for group references and slice wrappers around
            // this small state batch. Counting its shared child per group would
            // exceed this bound by several times.
            assert!(
                merged.size() < MEMORY_BOUND,
                "{kind:?}, separate_masks={separate_masks}: retained {} bytes",
                merged.size()
            );
            let expected = (0..GROUPS)
                .map(|group| {
                    (2 * group + usize::from(kind == NavigationKind::Next)) as i32
                })
                .collect::<Vec<_>>();
            let (last, prefix) = expected.split_last().unwrap();
            assert_grouped_result(
                merged.evaluate(EmitTo::First(prefix.len())).unwrap(),
                prefix,
            );

            // The remaining slice still holds the full shared buffer.
            let last_size = merged.size();
            assert_grouped_result(merged.evaluate(EmitTo::All).unwrap(), &[*last]);
            assert!(last_size >= merged.size() + shared_value_bytes);
        }
    }
}

#[test]
fn grouped_prefix_emission_releases_retired_batches_with_one_live_group() {
    for kind in [NavigationKind::Prev, NavigationKind::Next] {
        for separate_masks in [false, true] {
            for emit_state in [false, true] {
                let masks = if kind == NavigationKind::Prev {
                    vec![true, true]
                } else {
                    vec![true, false]
                };
                let input = |values| {
                    let mut values = batch(values, masks.clone(), 1, -1);
                    if separate_masks {
                        values[4] = bool_values(masks.clone());
                    }
                    values
                };
                let mut accumulator = new_grouped(kind, 1, ScalarValue::Int32(Some(-1)));
                let values = input(vec![10, 20]);
                let mut live = grouped_input_weak_refs(&values);
                accumulator.update_batch(&values, &[0, 0], None, 1).unwrap();
                drop(values);
                let mut expected = if kind == NavigationKind::Prev { 10 } else { 20 };

                for round in 0..32 {
                    let (values, next_expected) = match (round % 2, kind) {
                        (0, NavigationKind::Prev) => (vec![100, 200], 100),
                        (0, NavigationKind::Next) => (vec![100, 200], 200),
                        (_, NavigationKind::Prev) => (vec![10, 20], 10),
                        (_, NavigationKind::Next) => (vec![10, 20], 20),
                        _ => unreachable!(),
                    };
                    let values = input(values);
                    let next = grouped_input_weak_refs(&values);
                    accumulator.update_batch(&values, &[1, 1], None, 2).unwrap();
                    drop(values);
                    assert_grouped_prefix_result(
                        &mut accumulator,
                        kind,
                        emit_state,
                        expected,
                    );
                    assert!(
                        live.iter().all(|array| array.upgrade().is_none()),
                        "{kind:?}, separate_masks={separate_masks}, state={emit_state}, round={round}: retired batch retained"
                    );
                    assert!(next.iter().all(|array| array.upgrade().is_some()));
                    assert!(accumulator.size() < 64 * 1024);
                    live = next;
                    expected = next_expected;
                }
                assert_grouped_prefix_result(
                    &mut accumulator,
                    kind,
                    emit_state,
                    expected,
                );
                assert!(live.iter().all(|array| array.upgrade().is_none()));
            }
        }
    }
}

#[test]
fn grouped_merge_after_prefix_preserves_rebased_groups_and_releases_state() {
    for (kind, emit_state, expected) in [
        (NavigationKind::Prev, false, [10, 1000, 3000, 5000]),
        (NavigationKind::Next, true, [20, 2000, 4000, 6000]),
    ] {
        let make_accumulator = || new_grouped(kind, 1, ScalarValue::Int32(Some(-1)));
        let state_for = |values: Vec<i32>| {
            let rows = values.len();
            let groups = (0..rows).map(|row| row / 2).collect::<Vec<_>>();
            let symbols = (0..rows)
                .map(|row| kind == NavigationKind::Prev || row % 2 == 0)
                .collect();
            let values = qualified_batch(values, vec![true; rows], symbols, 1);
            let mut partial = make_accumulator();
            partial
                .update_batch(&values, &groups, None, rows / 2)
                .unwrap();
            partial.state(EmitTo::All).unwrap()
        };
        let mut merged = make_accumulator();
        let first = state_for(vec![10, 20, 100, 200]);
        // Track the shared Int32 child buffer, since merge creates new array
        // slices rather than retaining the original ListArray object.
        let first_buffer = first[0].to_data().child_data()[0].buffers()[0].clone();
        merged.merge_batch(&first, &[0, 1], 2).unwrap();
        drop(first);
        assert_grouped_prefix_result(&mut merged, kind, emit_state, expected[0]);
        assert!(first_buffer.strong_count() > 1);

        // Group 1 became group 0. Extend it and create another group; released
        // storage may be reused without changing the surviving row references.
        let second = state_for(vec![1000, 2000, 3000, 4000]);
        let second_buffer = second[0].to_data().child_data()[0].buffers()[0].clone();
        merged.merge_batch(&second, &[0, 1], 2).unwrap();
        drop(second);
        assert_grouped_prefix_result(&mut merged, kind, emit_state, expected[1]);
        assert_eq!(first_buffer.strong_count(), 1);
        assert!(second_buffer.strong_count() > 1);

        merged
            .merge_batch(&state_for(vec![5000, 6000]), &[1], 2)
            .unwrap();
        assert_grouped_prefix_result(&mut merged, kind, emit_state, expected[2]);
        assert_eq!(second_buffer.strong_count(), 1);
        assert_grouped_prefix_result(&mut merged, kind, emit_state, expected[3]);
    }
}

#[test]
fn grouped_prefix_emission_keeps_shared_batches_until_the_last_live_group() {
    for kind in [NavigationKind::Prev, NavigationKind::Next] {
        for separate_masks in [false, true] {
            for emit_state in [false, true] {
                let masks = if kind == NavigationKind::Prev {
                    vec![true; 5]
                } else {
                    vec![true, false, true, false, true]
                };
                let mut values = batch(vec![10, 20, 100, 200, 999], masks.clone(), 1, -1);
                if separate_masks {
                    values[4] = bool_values(masks);
                }
                let shared = grouped_input_weak_refs(&values);
                let ignored_matched = Arc::downgrade(&values[3]);
                let mut accumulator = new_grouped(kind, 1, ScalarValue::Int32(Some(-1)));
                let filter = BooleanArray::from(vec![true, true, true, true, false]);
                accumulator
                    .update_batch(&values, &[0, 0, 1, 1, 1], Some(&filter), 2)
                    .unwrap();
                drop(values);
                if separate_masks {
                    assert!(ignored_matched.upgrade().is_none());
                }
                let shared_size = accumulator.size();

                let mut filtered = batch(vec![777, 888], vec![true; 2], 1, -1);
                if separate_masks {
                    filtered[4] = bool_values(vec![true; 2]);
                }
                let filtered_refs = grouped_input_weak_refs(&filtered);
                accumulator
                    .update_batch(
                        &filtered,
                        &[0, 1],
                        Some(&BooleanArray::from(vec![false; 2])),
                        2,
                    )
                    .unwrap();
                drop(filtered);
                assert!(filtered_refs.iter().all(|array| array.upgrade().is_none()));
                assert_eq!(accumulator.size(), shared_size);

                let (first, last) = if kind == NavigationKind::Prev {
                    (10, 100)
                } else {
                    (20, 200)
                };
                assert_grouped_prefix_result(&mut accumulator, kind, emit_state, first);
                assert!(shared.iter().all(|array| array.upgrade().is_some()));
                assert!(accumulator.size() < shared_size);
                assert_grouped_prefix_result(&mut accumulator, kind, emit_state, last);
                assert!(shared.iter().all(|array| array.upgrade().is_none()));
            }
        }
    }
}

#[test]
fn grouped_shift_serializes_empty_state_with_the_declared_types() {
    let mut accumulator = new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(None));
    let state = accumulator.state(EmitTo::All).unwrap();
    let bypass = accumulator
        .convert_to_state(&batch(vec![], vec![], 1, 0), None)
        .unwrap();
    let expected_types = [
        DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
        DataType::List(Arc::new(Field::new("item", DataType::Boolean, true))),
    ];

    assert_eq!(state.len(), 2);
    assert_eq!(bypass.len(), 2);
    for state in [state, bypass] {
        assert!(state.iter().all(|column| column.is_empty()));
        for (column, expected) in state.iter().zip(&expected_types) {
            assert_eq!(column.data_type(), expected);
        }
    }
}

#[test]
fn grouped_shift_convert_to_state_omits_filtered_rows() {
    let converter = new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    let filter = BooleanArray::from(vec![true, false, true]);
    let state = converter
        .convert_to_state(
            &batch(vec![10, 20, 30], vec![true, true, true], 1, -1),
            Some(&filter),
        )
        .unwrap();

    let mut merged = new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    merged.merge_batch(&state, &[0, 0, 0], 1).unwrap();

    // The merged row sequence is [10, 30], so PREV(1) from 30 is 10.
    assert_grouped_result(merged.evaluate(EmitTo::All).unwrap(), &[10]);
}

#[test]
fn grouped_shift_size_counts_retained_vector_capacity() {
    const GROUPS: usize = 1_000;
    for separate_masks in [false, true] {
        let mut values = batch(vec![10; GROUPS], vec![true; GROUPS], 1, 0);
        if separate_masks {
            values[4] = bool_values(vec![true; GROUPS]);
        }
        let mut accumulator =
            new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(None));
        let empty_size = accumulator.size();
        let groups = (0..GROUPS).collect::<Vec<_>>();
        let filter =
            BooleanArray::from((0..GROUPS).map(|group| group == 0).collect::<Vec<_>>());
        accumulator
            .update_batch(&values, &groups, Some(&filter), GROUPS)
            .unwrap();

        let retained_size = accumulator.size();
        assert!(retained_size > empty_size + GROUPS);
        accumulator.evaluate(EmitTo::First(1)).unwrap();
        let released_size = accumulator.size();
        assert!(released_size < retained_size);
        accumulator.evaluate(EmitTo::All).unwrap();
        assert!(accumulator.size() <= released_size);
        // Empty group headers still occupy backing storage after emission.
        assert!(accumulator.size() > empty_size + GROUPS);
    }

    // Empty accumulators still own their default and type descriptor payload.
    const DEFAULT_BYTES: usize = 8 * 1024;
    for (data_type, default_value) in [
        (
            DataType::Utf8,
            ScalarValue::Utf8(Some("x".repeat(DEFAULT_BYTES))),
        ),
        (
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            ScalarValue::TimestampNanosecond(None, Some("UTC".into())),
        ),
    ] {
        let single = NavigationAccumulator::new(
            NavigationKind::Prev,
            data_type.clone(),
            1,
            default_value.clone(),
        );
        assert!(single.size() > size_of_val(&single));
        let accumulator = NavigationGroupsAccumulator::new(
            NavigationKind::Prev,
            data_type,
            1,
            default_value,
        );
        assert!(accumulator.size() > size_of_val(&accumulator));
    }
}

#[test]
fn single_shift_size_counts_shared_slice_buffers_once() {
    const ROWS: usize = 1_024;
    const MEMORY_BOUND: usize = 1024 * 1024;
    for (kind, last_matched, first_expected, distinct_matched, expected) in [
        (NavigationKind::Prev, 1023, 1022, 1, 10_000),
        (NavigationKind::Next, 1022, 1023, 0, 10_001),
    ] {
        let source_batch = |base: i32, len: usize, last_matched: usize| {
            let mask = (0..len).map(|row| row <= last_matched).collect::<Vec<_>>();
            [
                int_values((0..len).map(|row| base + row as i32).collect()),
                bool_values(mask),
            ]
        };
        let offset = offset_values(1, 1);
        let default = int_values(vec![-1]);
        let update_rows = |accumulator: &mut NavigationAccumulator,
                           source: &[ArrayRef; 2],
                           rows: usize| {
            for row in 0..rows {
                let mask = source[1].slice(row, 1);
                let values = [
                    source[0].slice(row, 1),
                    Arc::clone(&offset),
                    Arc::clone(&default),
                    Arc::clone(&mask),
                    Arc::clone(&mask),
                ];
                accumulator.update_batch(&values).unwrap();
            }
        };
        let mut accumulator = new_single(kind, 1, ScalarValue::Int32(Some(-1)));
        let source = source_batch(0, ROWS, last_matched);
        update_rows(&mut accumulator, &source, ROWS);
        assert_eq!(
            accumulator.evaluate().unwrap(),
            ScalarValue::Int32(Some(first_expected))
        );
        let shared_size = accumulator.size();
        // Row slices retain one value buffer, plus their own array wrappers
        // and vector entries. Charging the full buffer per row exceeds this
        // generous bound by several times.
        assert!(
            shared_size < MEMORY_BOUND,
            "{kind:?}: retained {shared_size} bytes"
        );

        // A distinct large buffer must still be charged in full. It is
        // larger than any descriptor/vector growth from these two updates.
        let distinct = source_batch(10_000, 256 * 1024, distinct_matched);
        let distinct_bytes = distinct[0].get_buffer_memory_size();
        update_rows(&mut accumulator, &distinct, 2);
        assert!(accumulator.size() >= shared_size + distinct_bytes);
        let expected = ScalarValue::Int32(Some(expected));
        assert_eq!(accumulator.evaluate().unwrap(), expected);

        let state = single_state_arrays(&mut accumulator);
        let merged_array_bytes: usize = state[..2]
            .iter()
            .map(|column| column.as_list::<i32>().value(0).get_array_memory_size())
            .sum();
        let mut merged = new_single(kind, 1, ScalarValue::Int32(Some(-1)));
        let empty_size = merged.size();
        merged.merge_batch(&state).unwrap();
        assert!(merged.size() >= empty_size + merged_array_bytes);
        assert_eq!(merged.evaluate().unwrap(), expected);
    }
}

#[test]
fn single_shift_size_counts_retained_batch_descriptors() {
    const BATCHES: usize = 1_025;
    let values = batch(vec![10], vec![true], 1, 0);
    let mut accumulator =
        new_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(0)));
    accumulator.update_batch(&values).unwrap();
    let first_size = accumulator.size();
    for _ in 1..BATCHES {
        accumulator.update_batch(&values).unwrap();
    }

    // Repeated handles to shared arrays still consume descriptor storage.
    assert!(accumulator.size() > first_size + BATCHES);
    assert!(accumulator.size() < 1024 * 1024);
    assert_eq!(
        accumulator.evaluate().unwrap(),
        ScalarValue::Int32(Some(10))
    );
}

#[test]
fn merge_batch_ignores_null_state_rows_without_clobbering_offset_or_default() {
    let int_item = Arc::new(Field::new("item", DataType::Int32, true));
    let bool_item = Arc::new(Field::new("item", DataType::Boolean, true));
    let null_state: Vec<ArrayRef> = vec![
        Arc::new(ListArray::new_null(int_item, 1)),
        Arc::new(ListArray::new_null(bool_item, 1)),
    ];

    // Single accumulator: fallback keeps configured default (-7) and offset (1).
    let mut single_default =
        new_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-7)));
    single_default
        .update_batch(&batch(vec![10], vec![true], 1, -7))
        .unwrap();
    single_default.merge_batch(&null_state).unwrap();
    assert_eq!(
        single_default.evaluate().unwrap(),
        ScalarValue::Int32(Some(-7))
    );

    let mut single_offset =
        new_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-7)));
    single_offset
        .update_batch(&batch(vec![10, 20], vec![true, true], 1, -7))
        .unwrap();
    single_offset.merge_batch(&null_state).unwrap();
    assert_eq!(
        single_offset.evaluate().unwrap(),
        ScalarValue::Int32(Some(10))
    );

    // Grouped accumulator: group 0 falls back to -7, group 1 uses offset 1 -> 10.
    let mut grouped = new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-7)));
    grouped
        .update_batch(
            &batch(vec![10, 10, 20], vec![true, true, true], 1, -7),
            &[0, 1, 1],
            None,
            2,
        )
        .unwrap();
    grouped.merge_batch(&null_state, &[0], 2).unwrap();
    assert_grouped_result(grouped.evaluate(EmitTo::All).unwrap(), &[-7, 10]);
}

#[test]
fn merge_batch_rejects_null_mask_lists_when_values_are_present() {
    let mut producer = new_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-7)));
    producer
        .update_batch(&batch(vec![10, 20], vec![true, true], 1, -7))
        .unwrap();
    let valid_state = single_state_arrays(&mut producer);
    let bool_item = Arc::new(Field::new("item", DataType::Boolean, true));

    let mut corrupt = valid_state;
    corrupt[1] = Arc::new(ListArray::new_null(bool_item, 1));

    let mut single = new_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-7)));
    let single_err = single
        .merge_batch(&corrupt)
        .expect_err("null mask list with valid values must fail");
    assert!(
        single_err.to_string().contains("masks cannot be null"),
        "{single_err}"
    );

    let mut grouped = new_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-7)));
    let grouped_err = grouped
        .merge_batch(&corrupt, &[0], 1)
        .expect_err("null mask list with valid values must fail");
    assert!(
        grouped_err.to_string().contains("masks cannot be null"),
        "{grouped_err}"
    );
}

fn seq_ordering() -> NavigationOrdering {
    NavigationOrdering::try_new(vec![NavigationOrderingSpec {
        data_type: DataType::Int64,
        options: SortOptions::new(false, false),
    }])
    .unwrap()
}

fn ordered_qualified_batch(
    values: Vec<i32>,
    matched: Vec<bool>,
    symbol: Vec<bool>,
    offset: i64,
    seq: Vec<i64>,
) -> Vec<ArrayRef> {
    let mut arrays = qualified_batch(values, matched, symbol, offset);
    arrays.push(Arc::new(Int64Array::from(seq)));
    arrays
}

fn new_ordered_single(
    kind: NavigationKind,
    offset: usize,
    default: ScalarValue,
) -> NavigationAccumulator {
    NavigationAccumulator::try_new_with_ordering(
        kind,
        DataType::Int32,
        offset,
        default,
        Some(seq_ordering()),
    )
    .unwrap()
}

fn new_ordered_grouped(
    kind: NavigationKind,
    offset: usize,
    default: ScalarValue,
) -> NavigationGroupsAccumulator {
    NavigationGroupsAccumulator::try_new_with_ordering(
        kind,
        DataType::Int32,
        offset,
        default,
        Some(seq_ordering()),
    )
    .unwrap()
}

#[test]
fn udf_state_fields_key_on_aggregate_name_and_include_ordering_fields() {
    let ordering_fields: Vec<FieldRef> = vec![
        Arc::new(Field::new(
            "__mr_match_sequence_number",
            DataType::Int64,
            true,
        )),
        Arc::new(Field::new("tie_breaker", DataType::Utf8, true)),
    ];

    for kind in [NavigationKind::Prev, NavigationKind::Next] {
        let udf = NavigationAgg::new(kind);
        let first_return: FieldRef =
            Arc::new(Field::new("prev_price", DataType::Int32, true));
        let second_return: FieldRef =
            Arc::new(Field::new("prev_tag", DataType::Utf8, true));

        let first_fields = udf
            .state_fields(StateFieldsArgs {
                name: "prev_price",
                input_fields: &[],
                return_field: first_return,
                ordering_fields: &ordering_fields[..1],
                is_distinct: false,
            })
            .unwrap();
        let second_fields = udf
            .state_fields(StateFieldsArgs {
                name: "prev_tag",
                input_fields: &[],
                return_field: second_return,
                ordering_fields: &ordering_fields,
                is_distinct: false,
            })
            .unwrap();

        assert_eq!(first_fields.len(), 3);
        assert_eq!(second_fields.len(), 4);
        assert_eq!(first_fields[0].name(), "prev_price[values]");
        assert_eq!(first_fields[1].name(), "prev_price[symbol_matched]");
        assert_eq!(first_fields[2].name(), "prev_price[ordering_0]");
        assert_eq!(
            first_fields[2].data_type(),
            &DataType::List(Arc::new(Field::new("item", DataType::Int64, true)))
        );
        assert_eq!(second_fields[0].name(), "prev_tag[values]");
        assert_eq!(second_fields[1].name(), "prev_tag[symbol_matched]");
        assert_eq!(second_fields[2].name(), "prev_tag[ordering_0]");
        assert_eq!(second_fields[3].name(), "prev_tag[ordering_1]");
        assert_eq!(
            second_fields[3].data_type(),
            &DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
        );

        let all_names: Vec<&str> = first_fields
            .iter()
            .chain(&second_fields)
            .map(|field| field.name().as_str())
            .collect();
        let unique_names: HashSet<&str> = all_names.iter().copied().collect();
        assert_eq!(unique_names.len(), all_names.len());

        let unordered_fields = udf
            .state_fields(StateFieldsArgs {
                name: "unordered_nav",
                input_fields: &[],
                return_field: Arc::new(Field::new(
                    "unordered_nav",
                    DataType::Int32,
                    true,
                )),
                ordering_fields: &[],
                is_distinct: false,
            })
            .unwrap();
        assert_eq!(unordered_fields.len(), 2);
        assert_eq!(unordered_fields[0].name(), "unordered_nav[values]");
        assert_eq!(unordered_fields[1].name(), "unordered_nav[symbol_matched]");
    }
}

#[test]
fn udf_accumulator_and_groups_accumulator_respect_order_bys() {
    let schema = Schema::new(vec![
        Field::new("val", DataType::Int32, true),
        Field::new("offset", DataType::Int64, false),
        Field::new("default", DataType::Int32, true),
        Field::new("is_matched", DataType::Boolean, false),
        Field::new("symbol_mask", DataType::Boolean, false),
        Field::new("seq", DataType::Int64, false),
    ]);
    let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
        Arc::new(Column::new("val", 0)),
        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        Arc::new(Literal::new(ScalarValue::Int32(Some(-1)))),
        Arc::new(Column::new("is_matched", 3)),
        Arc::new(Column::new("symbol_mask", 4)),
    ];
    let order_bys = [PhysicalSortExpr::new(
        Arc::new(Column::new("seq", 5)),
        SortOptions::new(false, false),
    )];

    for (kind, expected) in [(NavigationKind::Prev, 20), (NavigationKind::Next, 40)] {
        let udf = NavigationAgg::new(kind);
        let args = accumulator_args(
            "nav",
            &schema,
            &exprs,
            Arc::new(Field::new("nav", DataType::Int32, true)),
            &order_bys,
        );

        let late_batch = ordered_qualified_batch(
            vec![30, 40],
            vec![true, false],
            vec![true, false],
            1,
            vec![3, 4],
        );
        let early_batch = ordered_qualified_batch(
            vec![10, 20],
            vec![true, true],
            vec![true, false],
            1,
            vec![1, 2],
        );

        assert_ordered_merge(&udf, args, [&late_batch, &early_batch], Some(expected));
    }
}

#[test]
fn ordered_single_and_grouped_merge_in_order_by_order_not_arrival_order() {
    // Logical sequence ordered by seq ASC:
    //   pos 0: seq=-1,  val=100, matched=false, symbol=false (leading halo)
    //   pos 1: seq=1,   val=10,  matched=true,  symbol=true
    //   pos 2: seq=2,   val=20,  matched=true,  symbol=false
    //   pos 3: seq=3,   val=30,  matched=true,  symbol=true  (last symbol anchor)
    //   pos 4: seq=4,   val=40,  matched=true,  symbol=false
    //   pos 5: seq=100, val=900, matched=false, symbol=false (trailing halo)
    let slice_a = ordered_qualified_batch(
        vec![100, 30],
        vec![false, true],
        vec![false, true],
        1,
        vec![-1, 3],
    );
    let slice_b = ordered_qualified_batch(
        vec![10, 40],
        vec![true, true],
        vec![true, false],
        1,
        vec![1, 4],
    );
    let slice_c = ordered_qualified_batch(
        vec![20, 900],
        vec![true, false],
        vec![false, false],
        1,
        vec![2, 100],
    );

    let cases = [
        (NavigationKind::Prev, 1, 20),
        (NavigationKind::Prev, 3, 100),
        (NavigationKind::Next, 1, 40),
        (NavigationKind::Next, 2, 900),
    ];

    for (kind, offset, expected) in cases {
        let default = ScalarValue::Int32(Some(-999));

        // Build 3 partial states (simulating RoundRobinBatch across 3 partitions).
        let make_single_partial = |input: &[ArrayRef]| {
            let mut acc = new_ordered_single(kind, offset, default.clone());
            acc.update_batch(input).unwrap();
            single_state_arrays(&mut acc)
        };
        let s_a = make_single_partial(&slice_a);
        let s_b = make_single_partial(&slice_b);
        let s_c = make_single_partial(&slice_c);

        // Merge in scrambled arrival order [C, A, B], then re-serialize through
        // a PartialReduce-style hop before final evaluation.
        let mut mid_single = new_ordered_single(kind, offset, default.clone());
        mid_single.merge_batch(&s_c).unwrap();
        mid_single.merge_batch(&s_a).unwrap();
        let mid_state = mid_single.state().unwrap();
        // Serialized intermediate state must already be canonically sorted.
        assert_grouped_result(
            mid_state[0].to_array().unwrap().as_list::<i32>().value(0),
            &[100, 20, 30, 900],
        );
        let mid_arrays: Vec<ArrayRef> =
            mid_state.iter().map(|s| s.to_array().unwrap()).collect();

        let mut final_single = new_ordered_single(kind, offset, default.clone());
        final_single.merge_batch(&s_b).unwrap();
        final_single.merge_batch(&mid_arrays).unwrap();
        assert_eq!(
            final_single.evaluate().unwrap(),
            ScalarValue::Int32(Some(expected)),
            "single {kind:?} offset={offset}"
        );

        // Same scenario for NavigationGroupsAccumulator across two groups whose
        // partial states arrive in opposite orders.
        let make_grouped_partial = |input: &[ArrayRef]| {
            let mut acc = new_ordered_grouped(kind, offset, default.clone());
            acc.update_batch(input, &[0, 0], None, 1).unwrap();
            acc.state(EmitTo::All).unwrap()
        };
        let g_a = make_grouped_partial(&slice_a);
        let g_b = make_grouped_partial(&slice_b);
        let g_c = make_grouped_partial(&slice_c);

        let mut mid_grouped = new_ordered_grouped(kind, offset, default.clone());
        mid_grouped.merge_batch(&g_c, &[0], 2).unwrap();
        mid_grouped.merge_batch(&g_b, &[1], 2).unwrap();
        mid_grouped.merge_batch(&g_a, &[0], 2).unwrap();
        let mid_grouped_state = mid_grouped.state(EmitTo::All).unwrap();

        let mut final_grouped = new_ordered_grouped(kind, offset, default);
        final_grouped
            .merge_batch(&mid_grouped_state, &[0, 1], 2)
            .unwrap();
        final_grouped.merge_batch(&g_b, &[0], 2).unwrap();
        final_grouped.merge_batch(&g_c, &[1], 2).unwrap();
        final_grouped.merge_batch(&g_a, &[1], 2).unwrap();
        assert_grouped_result(
            final_grouped.evaluate(EmitTo::All).unwrap(),
            &[expected, expected],
        );
    }
}

#[test]
fn ordered_accumulators_support_desc_nulls_first_and_multi_key_order_by() {
    // ORDER BY k1 DESC NULLS FIRST, k2 ASC NULLS LAST
    let make_ordering = || {
        NavigationOrdering::try_new(vec![
            NavigationOrderingSpec {
                data_type: DataType::Int64,
                options: SortOptions::new(true, true),
            },
            NavigationOrderingSpec {
                data_type: DataType::Utf8,
                options: SortOptions::new(false, false),
            },
        ])
        .unwrap()
    };

    // Intended sorted order:
    //   0: (NULL, "a") -> val=100 (symbol=false)
    //   1: (10,   "a") -> val=200 (symbol=true)
    //   2: (10,   "b") -> val=300 (symbol=false)
    //   3: (10,   "b") -> val=301 (symbol=true, tie preserves arrival order: 300 before 301)
    //   4: (5,    NULL)-> val=400 (symbol=false)
    let mut part1 =
        qualified_batch(vec![400, 300], vec![true, true], vec![false, false], 1);
    part1.push(Arc::new(Int64Array::from(vec![Some(5), Some(10)])));
    part1.push(Arc::new(StringArray::from(vec![None, Some("b")])));

    let mut part2 = qualified_batch(
        vec![301, 100, 200],
        vec![true, false, true],
        vec![true, false, true],
        1,
    );
    part2.push(Arc::new(Int64Array::from(vec![Some(10), None, Some(10)])));
    part2.push(Arc::new(StringArray::from(vec![
        Some("b"),
        Some("a"),
        Some("a"),
    ])));

    // Last anchor is pos 3 (val=301):
    //   PREV(1) -> pos 2 (300), PREV(2) -> pos 1 (200), PREV(3) -> pos 0 (100)
    //   NEXT(1) -> pos 4 (400)
    for (kind, offset, expected) in [
        (NavigationKind::Prev, 1, 300),
        (NavigationKind::Prev, 2, 200),
        (NavigationKind::Prev, 3, 100),
        (NavigationKind::Next, 1, 400),
    ] {
        let mut single = NavigationAccumulator::try_new_with_ordering(
            kind,
            DataType::Int32,
            offset,
            ScalarValue::Int32(Some(-1)),
            Some(make_ordering()),
        )
        .unwrap();
        single.update_batch(&part1).unwrap();
        single.update_batch(&part2).unwrap();
        assert_eq!(
            single.evaluate().unwrap(),
            ScalarValue::Int32(Some(expected)),
            "single {kind:?} offset={offset}"
        );

        let mut grouped = NavigationGroupsAccumulator::try_new_with_ordering(
            kind,
            DataType::Int32,
            offset,
            ScalarValue::Int32(Some(-1)),
            Some(make_ordering()),
        )
        .unwrap();
        grouped.update_batch(&part1, &[0, 0], None, 1).unwrap();
        grouped.update_batch(&part2, &[0, 0, 0], None, 1).unwrap();
        assert_grouped_result(grouped.evaluate(EmitTo::All).unwrap(), &[expected]);
    }
}

#[test]
fn ordered_grouped_convert_to_state_prefix_release_and_validation() {
    // 1. convert_to_state serializes ordering keys and omits filtered rows.
    let converter =
        new_ordered_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    let filter = BooleanArray::from(vec![true, false, true]);
    let converted = converter
        .convert_to_state(
            &ordered_qualified_batch(
                vec![30, 20, 10],
                vec![true, true, true],
                vec![true, true, true],
                1,
                vec![300, 200, 100],
            ),
            Some(&filter),
        )
        .unwrap();
    assert_eq!(converted.len(), 3);
    assert_eq!(
        converted[2].data_type(),
        &DataType::List(Arc::new(Field::new("item", DataType::Int64, true)))
    );

    // Rows arrive in reverse order (30@seq=300, filtered 20@seq=200, 10@seq=100).
    // Sorted order is [10@100, 30@300], so PREV(1) from 30 is 10.
    let mut merged =
        new_ordered_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    merged.merge_batch(&converted, &[0, 0, 0], 1).unwrap();
    assert_grouped_result(merged.evaluate(EmitTo::All).unwrap(), &[10]);

    // 2. Prefix EmitTo::First releases retired ordering arrays and Rows memory.
    let mut acc =
        new_ordered_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    let first_input = ordered_qualified_batch(
        vec![20, 10],
        vec![true, true],
        vec![true, true],
        1,
        vec![2, 1],
    );
    let first_ord_weak = Arc::downgrade(&first_input[5]);
    acc.update_batch(&first_input, &[0, 0], None, 1).unwrap();
    drop(first_input);

    let second_input = ordered_qualified_batch(
        vec![200, 100],
        vec![true, true],
        vec![true, true],
        1,
        vec![20, 10],
    );
    let second_ord_weak = Arc::downgrade(&second_input[5]);
    acc.update_batch(&second_input, &[1, 1], None, 2).unwrap();
    drop(second_input);
    let two_group_size = acc.size();

    assert_grouped_result(acc.evaluate(EmitTo::First(1)).unwrap(), &[10]);
    assert!(first_ord_weak.upgrade().is_none());
    assert!(second_ord_weak.upgrade().is_some());
    assert!(acc.size() < two_group_size);
    assert_grouped_result(acc.evaluate(EmitTo::All).unwrap(), &[100]);
    assert!(second_ord_weak.upgrade().is_none());

    // 3. Differing list offsets (fallback merge path) still sort by ordering key.
    let mut producer =
        new_ordered_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    producer
        .update_batch(&ordered_qualified_batch(
            vec![20, 10],
            vec![true, true],
            vec![true, true],
            1,
            vec![2, 1],
        ))
        .unwrap();
    let valid_state = single_state_arrays(&mut producer);
    let mut shifted_offsets_state = valid_state.clone();
    // Replace ordering column with an identical logical row [1, 2] stored at offset [1, 3].
    shifted_offsets_state[2] = Arc::new(
        ListArray::try_new(
            Arc::new(Field::new("item", DataType::Int64, true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![1_i32, 3])),
            Arc::new(Int64Array::from(vec![999, 2, 1])),
            None,
        )
        .unwrap(),
    );
    let mut fallback =
        new_ordered_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
    fallback
        .merge_batch(&shifted_offsets_state, &[0], 1)
        .unwrap();
    // Values in valid_state were sorted [10, 20]; shifted ordering assigns [2, 1],
    // reversing them to [20@1, 10@2], so PREV(1) from 10 is 20.
    assert_grouped_result(fallback.evaluate(EmitTo::All).unwrap(), &[20]);

    // 4. Corrupt ordering state (missing column, null ordering list, wrong element type).
    let mut null_ordering = valid_state.clone();
    null_ordering[2] = Arc::new(ListArray::new_null(
        Arc::new(Field::new("item", DataType::Int64, true)),
        1,
    ));
    let mut wrong_type_ordering = valid_state.clone();
    wrong_type_ordering[2] = Arc::new(
        ListArray::try_new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2])),
            Arc::new(Int32Array::from(vec![1, 2])),
            None,
        )
        .unwrap(),
    );
    let mut wrong_len_ordering = valid_state.clone();
    wrong_len_ordering[2] = Arc::new(
        ListArray::try_new(
            Arc::new(Field::new("item", DataType::Int64, true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 1])),
            Arc::new(Int64Array::from(vec![1])),
            None,
        )
        .unwrap(),
    );
    for (bad_state, needle) in [
        (&valid_state[..2], "3"),
        (&null_ordering[..], "orderings cannot be null"),
        (&wrong_type_ordering[..], "ordering state element type"),
        (&wrong_len_ordering[..], "ordering state lengths differ"),
    ] {
        let mut s =
            new_ordered_single(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
        let s_err = s.merge_batch(bad_state).unwrap_err().to_string();
        assert!(s_err.contains(needle), "single: {s_err}");

        let mut g =
            new_ordered_grouped(NavigationKind::Prev, 1, ScalarValue::Int32(Some(-1)));
        let g_err = g.merge_batch(bad_state, &[0], 1).unwrap_err().to_string();
        assert!(g_err.contains(needle), "grouped: {g_err}");
    }
}

#[test]
fn edge_offset_accumulators_first_and_last_basic_metadata_and_merge() {
    let metadata = HashMap::from([("logical_tag".to_string(), "kept".to_string())]);
    let val_field = Arc::new(
        Field::new("val", DataType::Int32, true).with_metadata(metadata.clone()),
    );
    let schema = Schema::new(vec![
        val_field.as_ref().clone(),
        Field::new("logical_offset", DataType::UInt64, false),
    ]);
    let expr_fields: Vec<FieldRef> = schema.fields().iter().cloned().collect();

    for (kind, lo, expected) in [
        (NavigationKind::First, 0_u64, Some(10)),
        (NavigationKind::First, 1_u64, None), // RESPECT NULLS at index 1
        (NavigationKind::First, 2_u64, Some(30)),
        (NavigationKind::First, 3_u64, None), // out of bounds
        (NavigationKind::Last, 0_u64, Some(30)),
        (NavigationKind::Last, 1_u64, None), // RESPECT NULLS at index 1
        (NavigationKind::Last, 2_u64, Some(10)),
        (NavigationKind::Last, 3_u64, None), // out of bounds
    ] {
        let udf = NavigationAgg::new(kind);
        let ret_field = udf.return_field(&expr_fields).unwrap();
        assert_eq!(ret_field.data_type(), &DataType::Int32);
        assert!(ret_field.is_nullable());
        assert_eq!(ret_field.metadata(), &metadata);
        assert_eq!(
            udf.state_fields(StateFieldsArgs {
                name: "edge",
                input_fields: &expr_fields,
                return_field: Arc::clone(&ret_field),
                ordering_fields: &[],
                is_distinct: false,
            })
            .unwrap()
            .len(),
            1
        );

        let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Column::new("val", 0)),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(lo)))),
        ];
        let args = accumulator_args("edge", &schema, &exprs, Arc::clone(&ret_field), &[]);

        let b1 = edge_batch(nullable_int_values(vec![Some(10), None]), lo);
        let b2 = edge_batch(nullable_int_values(vec![Some(30)]), lo);

        // Single accumulator across batches + state roundtrip.
        let mut single = udf.accumulator(args.clone()).unwrap();
        single.update_batch(&b1).unwrap();
        let s1 = single_state_arrays(single.as_mut());
        let mut p2 = udf.accumulator(args.clone()).unwrap();
        p2.update_batch(&b2).unwrap();
        let s2 = single_state_arrays(p2.as_mut());
        let mut merged_single = udf.accumulator(args.clone()).unwrap();
        merged_single.merge_batch(&s1).unwrap();
        merged_single.merge_batch(&s2).unwrap();
        assert_eq!(
            merged_single.evaluate().unwrap(),
            ScalarValue::Int32(expected),
            "single {kind:?} lo={lo}"
        );

        // Groups accumulator across 2 groups with EmitTo::First and convert_to_state.
        let mut grouped = udf.create_groups_accumulator(args.clone()).unwrap();
        let all_vals = edge_batch(
            nullable_int_values(vec![Some(10), Some(100), None, Some(200), Some(30)]),
            lo,
        );
        let filter = BooleanArray::from(vec![true, true, true, false, true]);
        grouped
            .update_batch(&all_vals, &[0, 1, 0, 1, 0], Some(&filter), 2)
            .unwrap();
        let g0 = grouped.evaluate(EmitTo::First(1)).unwrap();
        assert_eq!(
            g0.as_any().downcast_ref::<Int32Array>().unwrap(),
            &Int32Array::from(vec![expected]),
            "grouped g0 {kind:?} lo={lo}"
        );
        let g1_expected = if lo == 0 { Some(100) } else { None };
        let g1 = grouped.evaluate(EmitTo::All).unwrap();
        assert_eq!(
            g1.as_any().downcast_ref::<Int32Array>().unwrap(),
            &Int32Array::from(vec![g1_expected]),
            "grouped g1 {kind:?} lo={lo}"
        );

        let converter = udf.create_groups_accumulator(args.clone()).unwrap();
        let converted = converter.convert_to_state(&b1, None).unwrap();
        assert_eq!(converted.len(), 1);
        let mut merged_grouped = udf.create_groups_accumulator(args.clone()).unwrap();
        merged_grouped.merge_batch(&converted, &[0, 0], 1).unwrap();
        let b2_state = converter.convert_to_state(&b2, None).unwrap();
        merged_grouped.merge_batch(&b2_state, &[0], 1).unwrap();
        assert_eq!(
            merged_grouped
                .evaluate(EmitTo::All)
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap(),
            &Int32Array::from(vec![expected]),
            "grouped convert+merge {kind:?} lo={lo}"
        );
    }
}

#[test]
fn edge_offset_accumulators_ordered_merge_and_first_early_stop() {
    // 1. Ordered out-of-order merge for both First and Last with lo = 1.
    // Sorted order by seq ASC: [(seq=1, 10), (seq=2, 20), (seq=3, 30), (seq=4, 40)]
    let schema = Schema::new(vec![
        Field::new("val", DataType::Int32, true),
        Field::new("lo", DataType::UInt64, false),
        Field::new("seq", DataType::Int64, false),
    ]);
    let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
        Arc::new(Column::new("val", 0)),
        Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
    ];
    let order_bys = [PhysicalSortExpr::new(
        Arc::new(Column::new("seq", 2)),
        SortOptions::new(false, false),
    )];

    let part_late: Vec<ArrayRef> = vec![
        int_values(vec![40, 20]),
        Arc::new(UInt64Array::from(vec![1_u64; 2])),
        Arc::new(Int64Array::from(vec![4, 2])),
    ];
    let part_early: Vec<ArrayRef> = vec![
        int_values(vec![30, 10]),
        Arc::new(UInt64Array::from(vec![1_u64; 2])),
        Arc::new(Int64Array::from(vec![3, 1])),
    ];

    for (kind, expected) in [(NavigationKind::First, 20), (NavigationKind::Last, 30)] {
        let udf = NavigationAgg::new(kind);
        let args = accumulator_args(
            "edge",
            &schema,
            &exprs,
            Arc::new(Field::new("edge", DataType::Int32, true)),
            &order_bys,
        );

        assert_ordered_merge(&udf, args, [&part_late, &part_early], Some(expected));
    }

    // 2. Unordered First early-stop does not retain batches after total_rows > lo.
    let udf = NavigationAgg::new(NavigationKind::First);
    let mut acc = udf
        .accumulator(accumulator_args(
            "edge",
            &schema,
            &exprs,
            Arc::new(Field::new("edge", DataType::Int32, true)),
            &[],
        ))
        .unwrap();
    let first_batch = edge_batch(int_values(vec![11, 22]), 1);
    acc.update_batch(&first_batch).unwrap();
    let size_after_first = acc.size();
    for round in 0..64 {
        let extra = edge_batch(int_values(vec![round; 256]), 1);
        acc.update_batch(&extra).unwrap();
    }
    assert_eq!(acc.size(), size_after_first);
    assert_eq!(acc.evaluate().unwrap(), ScalarValue::Int32(Some(22)));
}

#[test]
fn edge_offset_accumulators_support_boolean_dictionary_and_string_view() {
    let dict: DictionaryArray<Int32Type> =
        vec![Some("alpha"), Some("beta"), Some("gamma")]
            .into_iter()
            .collect();
    let cases: Vec<(DataType, ArrayRef, ScalarValue, ScalarValue)> = vec![
        (
            DataType::Boolean,
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                Some(true),
            ])),
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(false)),
        ),
        (
            dict.data_type().clone(),
            Arc::new(dict),
            ScalarValue::Dictionary(
                Box::new(DataType::Int32),
                Box::new(ScalarValue::Utf8(Some("beta".into()))),
            ),
            ScalarValue::Dictionary(
                Box::new(DataType::Int32),
                Box::new(ScalarValue::Utf8(Some("beta".into()))),
            ),
        ),
        (
            DataType::Utf8View,
            Arc::new(StringViewArray::from(vec![Some("x"), Some("y"), Some("z")])),
            ScalarValue::Utf8View(Some("y".into())),
            ScalarValue::Utf8View(Some("y".into())),
        ),
    ];

    for (dt, values, expected_first, expected_last) in cases {
        let schema = Schema::new(vec![
            Field::new("val", dt.clone(), true),
            Field::new("lo", DataType::UInt64, false),
        ]);
        let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Column::new("val", 0)),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
        ];
        let batch = edge_batch(values, 1);

        for (kind, expected) in [
            (NavigationKind::First, expected_first),
            (NavigationKind::Last, expected_last),
        ] {
            let udf = NavigationAgg::new(kind);
            let args = accumulator_args(
                "edge",
                &schema,
                &exprs,
                Arc::new(Field::new("edge", dt.clone(), true)),
                &[],
            );
            let mut single = udf.accumulator(args.clone()).unwrap();
            single.update_batch(&batch).unwrap();
            assert_eq!(single.evaluate().unwrap(), expected, "{kind:?} {dt:?}");

            let mut grouped = udf.create_groups_accumulator(args.clone()).unwrap();
            grouped.update_batch(&batch, &[0, 0, 0], None, 1).unwrap();
            let result = grouped.evaluate(EmitTo::All).unwrap();
            assert_eq!(
                ScalarValue::try_from_array(&result, 0).unwrap(),
                expected,
                "grouped {kind:?} {dt:?}"
            );
        }
    }
}

#[test]
fn compound_shift_accumulators_prev_and_next_over_first_and_last() {
    // Logical sequence ordered by seq ASC:
    //   pos 0: seq=-1,  val=100, matched=false, A=false (leading halo)
    //   pos 1: seq=1,   val=10,  matched=true,  A=true  (1st A)
    //   pos 2: seq=2,   val=20,  matched=true,  A=false
    //   pos 3: seq=3,   val=NULL,matched=true,  A=true  (2nd A, SQL NULL)
    //   pos 4: seq=4,   val=40,  matched=true,  A=false
    //   pos 5: seq=5,   val=50,  matched=true,  A=true  (3rd/last A)
    //   pos 6: seq=100, val=900, matched=false, A=false (trailing halo)
    let schema = Schema::new(vec![
        Field::new("val", DataType::Int32, true),
        Field::new("po", DataType::UInt64, false),
        Field::new("def", DataType::Int32, true),
        Field::new("is_matched", DataType::Boolean, false),
        Field::new("mask", DataType::Boolean, false),
        Field::new("is_first", DataType::Boolean, false),
        Field::new("lo", DataType::UInt64, false),
        Field::new("seq", DataType::Int64, false),
    ]);
    let order_bys = [PhysicalSortExpr::new(
        Arc::new(Column::new("seq", 7)),
        SortOptions::new(false, false),
    )];

    let make_batch = |vals: Vec<Option<i32>>,
                      matched: Vec<bool>,
                      mask: Vec<bool>,
                      seqs: Vec<i64>,
                      po: u64,
                      is_first: bool,
                      lo: u64|
     -> Vec<ArrayRef> {
        let n = vals.len();
        vec![
            nullable_int_values(vals),
            Arc::new(UInt64Array::from(vec![po; n])),
            int_values(vec![-1; n]),
            bool_values(matched),
            bool_values(mask),
            bool_values(vec![is_first; n]),
            Arc::new(UInt64Array::from(vec![lo; n])),
            Arc::new(Int64Array::from(seqs)),
        ]
    };

    let cases = [
        // (kind, is_first, lo, po, expected)
        (NavigationKind::Prev, true, 0, 1, Some(100)), // PREV(FIRST(A, 0), 1) -> pos 0 (halo)
        (NavigationKind::Prev, true, 1, 1, Some(20)),  // PREV(FIRST(A, 1), 1) -> pos 2
        (NavigationKind::Prev, false, 1, 1, Some(20)), // PREV(LAST(A, 1), 1) -> pos 2
        (NavigationKind::Next, true, 0, 1, Some(20)),  // NEXT(FIRST(A, 0), 1) -> pos 2
        (NavigationKind::Next, false, 0, 1, Some(900)), // NEXT(LAST(A, 0), 1) -> pos 6 (halo)
        (NavigationKind::Next, false, 2, 1, Some(20)),  // NEXT(LAST(A, 2), 1) -> pos 2
        (NavigationKind::Prev, true, 5, 1, Some(-1)),   // missing anchor -> default -1
        (NavigationKind::Prev, true, 0, 2, Some(-1)), // shift before pos 0 -> default -1
        (NavigationKind::Prev, true, 1, 0, None), // anchor at pos 3 (SQL NULL), po=0 -> NULL (not -1!)
        (NavigationKind::Prev, true, 9, 0, Some(-1)), // missing anchor, po=0 -> default -1
    ];

    for (kind, is_first, lo, po, expected) in cases {
        let udf = NavigationAgg::new(kind);
        let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Column::new("val", 0)),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(po)))),
            Arc::new(Literal::new(ScalarValue::Int32(Some(-1)))),
            Arc::new(Column::new("is_matched", 3)),
            Arc::new(Column::new("mask", 4)),
            Arc::new(Literal::new(ScalarValue::Boolean(Some(is_first)))),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(lo)))),
        ];
        let args = accumulator_args(
            "nav",
            &schema,
            &exprs,
            Arc::new(Field::new("nav", DataType::Int32, true)),
            &order_bys,
        );

        // Split rows out of order across 2 partial states.
        let part_late = make_batch(
            vec![Some(900), None, Some(50)],
            vec![false, true, true],
            vec![false, true, true],
            vec![100, 3, 5],
            po,
            is_first,
            lo,
        );
        let part_early = make_batch(
            vec![Some(40), Some(100), Some(20), Some(10)],
            vec![true, false, true, true],
            vec![false, false, false, true],
            vec![4, -1, 2, 1],
            po,
            is_first,
            lo,
        );

        assert_ordered_merge(&udf, args, [&part_late, &part_early], expected);
    }
}

#[test]
fn grouped_empty_filtered_batches_preserve_total_num_groups_for_emit_first_and_all() {
    let schema = Schema::new(vec![
        Field::new("val", DataType::Int32, true),
        Field::new("lo", DataType::UInt64, false),
        Field::new("seq", DataType::Int64, false),
    ]);
    let exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
        Arc::new(Column::new("val", 0)),
        Arc::new(Literal::new(ScalarValue::UInt64(Some(1)))),
    ];
    let order_bys = vec![PhysicalSortExpr::new(
        Arc::new(Column::new("seq", 2)),
        SortOptions::default(),
    )];
    let udf = NavigationAgg::new(NavigationKind::First);
    let args = accumulator_args(
        "first_off",
        &schema,
        &exprs,
        Arc::new(Field::new("first_off", DataType::Int32, true)),
        &order_bys,
    );

    let empty_batch: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(Vec::<Option<i32>>::new())),
        Arc::new(UInt64Array::from(Vec::<u64>::new())),
        Arc::new(Int64Array::from(Vec::<i64>::new())),
    ];
    let populated_batch: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![Some(10), Some(20)])),
        Arc::new(UInt64Array::from(vec![1, 1])),
        Arc::new(Int64Array::from(vec![1, 2])),
    ];

    // Group 0 receives only a compacted 0-row batch (e.g. SQL FILTER matched 0 rows);
    // Group 1 receives two rows. Partial state(EmitTo::First(1)) then state(EmitTo::All)
    // must keep exact group lengths without panicking.
    let mut partial = udf.create_groups_accumulator(args.clone()).unwrap();
    partial.update_batch(&empty_batch, &[], None, 1).unwrap();
    let state_g0 = partial.state(EmitTo::First(1)).unwrap();
    assert_eq!(state_g0[0].len(), 1);

    partial
        .update_batch(&populated_batch, &[0, 0], None, 1)
        .unwrap();
    // Add a trailing empty group 1 via a compacted 0-row batch.
    partial.update_batch(&empty_batch, &[], None, 2).unwrap();
    let state_rest = partial.state(EmitTo::All).unwrap();
    assert_eq!(state_rest[0].len(), 2);

    let mut final_acc = udf.create_groups_accumulator(args.clone()).unwrap();
    final_acc.merge_batch(&state_g0, &[0], 1).unwrap();
    final_acc.merge_batch(&state_rest, &[1, 2], 3).unwrap();
    let first = final_acc.evaluate(EmitTo::First(1)).unwrap();
    let rest = final_acc.evaluate(EmitTo::All).unwrap();
    assert_eq!(
        first.as_any().downcast_ref::<Int32Array>().unwrap(),
        &Int32Array::from(vec![None])
    );
    assert_eq!(
        rest.as_any().downcast_ref::<Int32Array>().unwrap(),
        &Int32Array::from(vec![Some(20), None])
    );
}

#[test]
fn shift_udaf_coerces_null_value_to_default_type_and_preserves_non_null_types() {
    for (kind, udf) in [
        (NavigationKind::Prev, crate::functions::udaf::mr_prev_udaf()),
        (NavigationKind::Next, crate::functions::udaf::mr_next_udaf()),
    ] {
        for compound in [false, true] {
            // Untyped NULL value with concrete default refines arg 0 and return field.
            let null_val_fields = shift_fields(
                Field::new("val", DataType::Null, true),
                DataType::Int64,
                compound,
            );
            let null_val_types: Vec<DataType> = null_val_fields
                .iter()
                .map(|field| field.data_type().clone())
                .collect();
            let mut expected_coerced = null_val_types.clone();
            expected_coerced[0] = DataType::Int64;
            assert_eq!(
                udf.coerce_types(&null_val_types).unwrap(),
                expected_coerced,
                "{kind:?} compound={compound}"
            );
            let coerced_fields = fields_with_udf(&null_val_fields, udf.as_ref()).unwrap();
            assert_eq!(coerced_fields[0].data_type(), &DataType::Int64);
            assert_eq!(coerced_fields[2].data_type(), &DataType::Int64);
            assert_eq!(udf.return_type(&null_val_types).unwrap(), DataType::Int64);
            let return_field = udf.return_field(&null_val_fields).unwrap();
            assert_eq!(return_field.name(), kind.aggregate_name());
            assert_eq!(return_field.data_type(), &DataType::Int64);
            assert!(return_field.is_nullable());

            // Both value and default NULL remain DataType::Null cleanly.
            let all_null_fields = shift_fields(
                Field::new("val", DataType::Null, true),
                DataType::Null,
                compound,
            );
            let all_null_types: Vec<DataType> = all_null_fields
                .iter()
                .map(|field| field.data_type().clone())
                .collect();
            assert_eq!(udf.coerce_types(&all_null_types).unwrap(), all_null_types);
            let coerced_all_null =
                fields_with_udf(&all_null_fields, udf.as_ref()).unwrap();
            assert_eq!(coerced_all_null[0].data_type(), &DataType::Null);
            assert_eq!(udf.return_type(&all_null_types).unwrap(), DataType::Null);
            assert_eq!(
                udf.return_field(&all_null_fields).unwrap().data_type(),
                &DataType::Null
            );

            // Non-Null value keeps exact type (no widening) and preserves Arrow metadata.
            let metadata = HashMap::from([
                ("unit".to_string(), "usd".to_string()),
                ("source".to_string(), "tape".to_string()),
            ]);
            let non_null_fields = shift_fields(
                Field::new("price", DataType::Int32, false)
                    .with_metadata(metadata.clone()),
                DataType::Int64,
                compound,
            );
            let non_null_types: Vec<DataType> = non_null_fields
                .iter()
                .map(|field| field.data_type().clone())
                .collect();
            assert_eq!(udf.coerce_types(&non_null_types).unwrap(), non_null_types);
            let coerced_non_null =
                fields_with_udf(&non_null_fields, udf.as_ref()).unwrap();
            assert_eq!(coerced_non_null[0].data_type(), &DataType::Int32);
            assert_eq!(coerced_non_null[2].data_type(), &DataType::Int64);
            let ret = udf.return_field(&non_null_fields).unwrap();
            assert_eq!(ret.name(), kind.aggregate_name());
            assert_eq!(ret.data_type(), &DataType::Int32);
            assert!(ret.is_nullable());
            assert_eq!(ret.metadata(), &metadata);

            let decimal_fields = shift_fields(
                Field::new("discount", DataType::Decimal128(15, 2), true),
                DataType::Int64,
                compound,
            );
            let coerced_decimal = fields_with_udf(&decimal_fields, udf.as_ref()).unwrap();
            assert_eq!(coerced_decimal[0].data_type(), &DataType::Decimal128(15, 2));
            assert_eq!(coerced_decimal[2].data_type(), &DataType::Int64);
        }

        // Invalid arity returns a Plan error from coerce_types.
        let bad_fields = shift_fields(
            Field::new("val", DataType::Null, true),
            DataType::Int64,
            false,
        );
        let bad_types: Vec<DataType> = bad_fields[..4]
            .iter()
            .map(|field| field.data_type().clone())
            .collect();
        assert!(matches!(
            udf.coerce_types(&bad_types),
            Err(DataFusionError::Plan(_))
        ));
        assert!(fields_with_udf(&bad_fields[..4], udf.as_ref()).is_err());
        assert!(udf.return_field(&bad_fields[..4]).is_err());
    }

    // Edge-offset UDAFs (FIRST/LAST) have no default and leave Null values unchanged.
    for udf in [
        crate::functions::udaf::mr_first_offset_udaf(),
        crate::functions::udaf::mr_last_offset_udaf(),
    ] {
        let edge_fields: Vec<FieldRef> = vec![
            Arc::new(Field::new("val", DataType::Null, true)),
            Arc::new(Field::new("lo", DataType::UInt64, false)),
        ];
        let coerced = fields_with_udf(&edge_fields, udf.as_ref()).unwrap();
        assert_eq!(coerced[0].data_type(), &DataType::Null);
        assert_eq!(
            udf.return_field(&edge_fields).unwrap().data_type(),
            &DataType::Null
        );
    }
}

#[test]
fn shift_udaf_evaluates_coerced_null_with_default_and_all_null() {
    // 1. PREV(NULL, 1, 42) and compound PREV(FIRST(NULL, 0), 1, 42) after Null->Int64 coercion.
    let default = ScalarValue::Int64(Some(42));
    let (schema, all_exprs) = null_shift_args(DataType::Int64, default.clone(), true);
    let all_batch = null_shift_batch(&DataType::Int64, default, true, vec![true, false]);

    let udf = NavigationAgg::new(NavigationKind::Prev);
    for arg_count in [5usize, 7] {
        let args = accumulator_args(
            "nav",
            &schema,
            &all_exprs[..arg_count],
            Arc::new(Field::new("nav", DataType::Int64, true)),
            &[],
        );
        let mut single = udf.accumulator(args.clone()).unwrap();
        single.update_batch(&all_batch[..arg_count]).unwrap();
        assert_eq!(
            single.evaluate().unwrap(),
            ScalarValue::Int64(Some(42)),
            "single arg_count={arg_count}"
        );

        let mut grouped = udf.create_groups_accumulator(args.clone()).unwrap();
        grouped
            .update_batch(&all_batch[..arg_count], &[0, 0], None, 1)
            .unwrap();
        let result = grouped.evaluate(EmitTo::All).unwrap();
        assert_eq!(
            result.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(vec![Some(42)]),
            "grouped arg_count={arg_count}"
        );
    }

    // 2. PREV(NULL, 1, NULL) where both value and default are DataType::Null.
    let (null_schema, null_exprs) =
        null_shift_args(DataType::Null, ScalarValue::Null, true);
    let null_batch =
        null_shift_batch(&DataType::Null, ScalarValue::Null, true, vec![true, false]);
    let null_args = accumulator_args(
        "nav",
        &null_schema,
        &null_exprs[..5],
        Arc::new(Field::new("nav", DataType::Null, true)),
        &[],
    );
    let mut single_null = udf.accumulator(null_args.clone()).unwrap();
    single_null.update_batch(&null_batch[..5]).unwrap();
    assert_eq!(single_null.evaluate().unwrap(), ScalarValue::Null);

    let mut grouped_null = udf.create_groups_accumulator(null_args.clone()).unwrap();
    grouped_null
        .update_batch(&null_batch[..5], &[0, 0], None, 1)
        .unwrap();
    let null_result = grouped_null.evaluate(EmitTo::All).unwrap();
    assert_eq!(null_result.data_type(), &DataType::Null);
    assert_eq!(null_result.len(), 1);
    assert_eq!(null_result.logical_null_count(), 1);
}

#[test]
fn shift_udaf_normalizes_uncoerced_null_array_to_concrete_return_type() {
    // Simulate match-aware execution invoking NavigationAgg without DataFusion's
    // logical coerce_types pass: expr_fields[0] is DataType::Null, expr_fields[2]
    // is DataType::Int64, return_field is Int64, and values[0] arrives as NullArray.
    let default = ScalarValue::Int64(Some(42));
    let (schema, all_exprs) = null_shift_args(DataType::Null, default.clone(), false);
    let expected_list_type =
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));

    let make_uncoerced_batch =
        |mask| null_shift_batch(&DataType::Null, default.clone(), false, mask);

    for kind in [NavigationKind::Prev, NavigationKind::Next] {
        let udf = NavigationAgg::new(kind);
        let (in_bounds_mask, out_of_bounds_mask) = match kind {
            NavigationKind::Prev => (vec![false, true], vec![true, false]),
            NavigationKind::Next => (vec![true, false], vec![false, true]),
            NavigationKind::First | NavigationKind::Last => unreachable!(),
        };
        let in_bounds_batch = make_uncoerced_batch(in_bounds_mask.clone());
        let out_of_bounds_batch = make_uncoerced_batch(out_of_bounds_mask.clone());
        let mut combined_mask = in_bounds_mask;
        combined_mask.extend(out_of_bounds_mask);
        let grouped_batch = make_uncoerced_batch(combined_mask);

        for arg_count in [5usize, 7] {
            let return_field = udf.return_field(&schema.fields()[..arg_count]).unwrap();
            assert_eq!(return_field.data_type(), &DataType::Int64);

            let args = accumulator_args(
                "nav",
                &schema,
                &all_exprs[..arg_count],
                Arc::clone(&return_field),
                &[],
            );

            // 1. Single-group NavigationAccumulator: update_batch, evaluate, state, merge_batch.
            let mut single_in = udf.accumulator(args.clone()).unwrap();
            let empty_single_size = single_in.size();
            single_in
                .update_batch(&in_bounds_batch[..arg_count])
                .unwrap();
            assert!(single_in.size() > empty_single_size);
            assert_eq!(
                single_in.evaluate().unwrap(),
                ScalarValue::Int64(None),
                "single in-bounds {kind:?} arg_count={arg_count}"
            );

            let single_state = single_state_arrays(single_in.as_mut());
            assert_eq!(single_state[0].data_type(), &expected_list_type);
            let mut merged_single = udf.accumulator(args.clone()).unwrap();
            merged_single.merge_batch(&single_state).unwrap();
            assert_eq!(
                merged_single.evaluate().unwrap(),
                ScalarValue::Int64(None),
                "merged single in-bounds {kind:?} arg_count={arg_count}"
            );

            let mut single_oob = udf.accumulator(args.clone()).unwrap();
            single_oob
                .update_batch(&out_of_bounds_batch[..arg_count])
                .unwrap();
            assert_eq!(
                single_oob.evaluate().unwrap(),
                ScalarValue::Int64(Some(42)),
                "single out-of-bounds {kind:?} arg_count={arg_count}"
            );

            // 2. Grouped NavigationGroupsAccumulator: update_batch, evaluate, state,
            //    merge_batch, and convert_to_state.
            let mut grouped = udf.create_groups_accumulator(args.clone()).unwrap();
            let empty_grouped_size = grouped.size();
            grouped
                .update_batch(&grouped_batch[..arg_count], &[0, 0, 1, 1], None, 2)
                .unwrap();
            assert!(grouped.size() > empty_grouped_size);

            let first_group = grouped.evaluate(EmitTo::First(1)).unwrap();
            assert_eq!(
                first_group.as_any().downcast_ref::<Int64Array>().unwrap(),
                &Int64Array::from(vec![None]),
                "grouped EmitTo::First {kind:?} arg_count={arg_count}"
            );
            let second_group = grouped.evaluate(EmitTo::All).unwrap();
            assert_eq!(
                second_group.as_any().downcast_ref::<Int64Array>().unwrap(),
                &Int64Array::from(vec![Some(42)]),
                "grouped EmitTo::All {kind:?} arg_count={arg_count}"
            );

            grouped
                .update_batch(&grouped_batch[..arg_count], &[0, 0, 1, 1], None, 2)
                .unwrap();
            let grouped_state = grouped.state(EmitTo::All).unwrap();
            assert_eq!(grouped_state[0].data_type(), &expected_list_type);

            let mut merged_grouped = udf.create_groups_accumulator(args.clone()).unwrap();
            merged_grouped
                .merge_batch(&grouped_state, &[0, 1], 2)
                .unwrap();
            let merged_result = merged_grouped.evaluate(EmitTo::All).unwrap();
            assert_eq!(
                merged_result.as_any().downcast_ref::<Int64Array>().unwrap(),
                &Int64Array::from(vec![None, Some(42)]),
                "merged grouped {kind:?} arg_count={arg_count}"
            );

            // convert_to_state without filter and with a partial filter.
            for filter in [
                None,
                Some(BooleanArray::from(vec![true, true, true, false])),
            ] {
                let converted = grouped
                    .convert_to_state(&grouped_batch[..arg_count], filter.as_ref())
                    .unwrap();
                assert_eq!(converted[0].data_type(), &expected_list_type);
                let mut merged_converted =
                    udf.create_groups_accumulator(args.clone()).unwrap();
                merged_converted
                    .merge_batch(&converted, &[0, 0, 1, 1], 2)
                    .unwrap();
                let converted_result = merged_converted.evaluate(EmitTo::All).unwrap();
                assert_eq!(
                    converted_result
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap(),
                    &Int64Array::from(vec![None, Some(42)]),
                    "convert_to_state {kind:?} arg_count={arg_count} filtered={}",
                    filter.is_some()
                );
            }
        }
    }
}
