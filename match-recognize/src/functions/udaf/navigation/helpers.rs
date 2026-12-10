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

//! Shared helpers for PREV/NEXT aggregate arguments and default handling.

use std::collections::HashMap;
use std::mem::{discriminant, size_of, size_of_val};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, DictionaryArray, ListArray, PrimitiveArray,
    downcast_integer, make_array, new_empty_array, new_null_array,
};
use datafusion::arrow::compute::{SortOptions, cast, take};
use datafusion::arrow::datatypes::{
    ArrowDictionaryKeyType, ArrowNativeType, DataType, FieldRef, Schema,
};
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::row::{RowConverter, Rows, SortField};
use datafusion::common::cast::{as_boolean_array, as_list_array};
use datafusion::common::{DataFusionError, Result, ScalarValue, internal_err};
use datafusion::physical_expr_common::physical_expr::PhysicalExpr;
use datafusion::physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion_hash_grouped_order::gather::interleave_compact;

use crate::execution::storage::{canonical_interleave_type, retype_gather_data};
use crate::functions::navigation_common::{
    LogicalAnchor, NavigationKind, extract_bool_from_exprs,
    extract_logical_offset_from_exprs, nullable_navigation_data_type,
};
pub(crate) use crate::functions::navigation_common::{
    extract_default_from_exprs, extract_offset_from_exprs,
};

impl LogicalAnchor {
    /// Resolve a zero-based offset among matching rows to its index in the full row sequence.
    #[inline]
    pub(super) fn resolve_masked(
        &self,
        len: usize,
        mut is_matched: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        match *self {
            Self::First(offset) => (0..len).filter(|&i| is_matched(i)).nth(offset),
            Self::Last(offset) => (0..len).rev().filter(|&i| is_matched(i)).nth(offset),
        }
    }
}

/// Whether `field` can physically store a null introduced by Arrow's `take`.
///
/// `Union` and `RunEndEncoded` have no top-level validity bitmap, so a
/// nullable field can store a taken null only when a nested `Union` or
/// `RunEndEncoded` value can also store one.
fn field_can_represent_take_null(field: &FieldRef) -> bool {
    if !field.is_nullable() {
        return false;
    }
    match field.data_type() {
        DataType::RunEndEncoded(_, values) => field_can_represent_take_null(values),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, child)| field_can_represent_take_null(child)),
        _ => true,
    }
}

/// Histories span batches, so their dictionaries must not retain batch-local key
/// capacity. Decode dictionaries and widen run ends recursively, preserving
/// nested field metadata and nullability except where stripping a dictionary
/// exposes a `Union` or `RunEndEncoded` to null keys during `take`.
/// The selected result is cast back to the aggregate's declared return type.
pub(crate) fn state_history_data_type(data_type: &DataType) -> DataType {
    state_history_data_type_inner(data_type, false)
}

fn state_history_data_type_inner(data_type: &DataType, allow_nulls: bool) -> DataType {
    let field =
        |field: &FieldRef, allow_nulls: bool| {
            Arc::new(field.as_ref().clone().with_data_type(
                state_history_data_type_inner(field.data_type(), allow_nulls),
            ))
        };
    match data_type {
        DataType::Dictionary(_, value) => state_history_data_type_inner(value, true),
        DataType::Struct(fields) => {
            DataType::Struct(fields.iter().map(|item| field(item, allow_nulls)).collect())
        }
        DataType::List(item) => DataType::List(field(item, false)),
        DataType::LargeList(item) => DataType::LargeList(field(item, false)),
        DataType::ListView(item) => DataType::ListView(field(item, false)),
        DataType::LargeListView(item) => DataType::LargeListView(field(item, false)),
        DataType::FixedSizeList(item, size) => {
            DataType::FixedSizeList(field(item, allow_nulls && *size > 0), *size)
        }
        DataType::Map(entries, sorted) => DataType::Map(field(entries, false), *sorted),
        DataType::Union(fields, mode) => {
            let mut mapped: Vec<(i8, FieldRef)> = fields
                .iter()
                .map(|(id, item)| (id, field(item, false)))
                .collect();
            if allow_nulls {
                if let Some(idx) = mapped
                    .iter()
                    .position(|(_, item)| field_can_represent_take_null(item))
                {
                    let (_, orig) = fields
                        .iter()
                        .nth(idx)
                        .expect("mapped union field index must exist");
                    mapped[idx].1 = field(orig, true);
                } else {
                    for (slot, (_, orig)) in mapped.iter_mut().zip(fields.iter()) {
                        let candidate = Arc::new(
                            orig.as_ref()
                                .clone()
                                .with_data_type(state_history_data_type_inner(
                                    orig.data_type(),
                                    true,
                                ))
                                .with_nullable(true),
                        );
                        if field_can_represent_take_null(&candidate) {
                            slot.1 = candidate;
                            break;
                        }
                    }
                }
            }
            DataType::Union(mapped.into_iter().collect(), *mode)
        }
        DataType::RunEndEncoded(ends, values) => DataType::RunEndEncoded(
            Arc::new(ends.as_ref().clone().with_data_type(DataType::Int64)),
            Arc::new(
                values
                    .as_ref()
                    .clone()
                    .with_data_type(state_history_data_type_inner(
                        values.data_type(),
                        allow_nulls,
                    ))
                    .with_nullable(values.is_nullable() || allow_nulls),
            ),
        ),
        _ => data_type.clone(),
    }
}

fn pack_dictionary<K: ArrowDictionaryKeyType>(
    keys: &[Option<usize>],
    values: ArrayRef,
) -> Result<ArrayRef> {
    let keys = keys
        .iter()
        .map(|&key| {
            key.map(|key| {
                K::Native::from_usize(key).ok_or(ArrowError::DictionaryKeyOverflowError)
            })
            .transpose()
        })
        .collect::<std::result::Result<PrimitiveArray<K>, ArrowError>>()?;
    Ok(Arc::new(DictionaryArray::<K>::try_new(keys, values)?))
}

pub(crate) fn normalize_state_history_array(
    array: &ArrayRef,
    target: &DataType,
) -> Result<ArrayRef> {
    normalize_state_history_array_inner(array, target, false)
}

fn normalize_state_history_array_inner(
    array: &ArrayRef,
    target: &DataType,
    allow_null_widening: bool,
) -> Result<ArrayRef> {
    if array.data_type() == target {
        return Ok(Arc::clone(array));
    }
    // Arrow's cast rebuilds REE children with canonical field names and
    // metadata, so container casts (such as Struct<REE>) must cast to the
    // canonical REE target before restoring declared child fields.
    let canonical_target = canonical_interleave_type(target)?;
    let error = match cast(array, &canonical_target) {
        Ok(array) => {
            return Ok(make_array(retype_gather_data(
                array.to_data(),
                target,
                false,
            )?));
        }
        Err(error) => error,
    };
    let source_history =
        state_history_data_type_inner(array.data_type(), allow_null_widening);
    let target_history = state_history_data_type_inner(target, allow_null_widening);
    if source_history != target_history
        && state_history_data_type_inner(
            &nullable_navigation_data_type(array.data_type()),
            allow_null_widening,
        ) != target_history
    {
        return Err(error.into());
    }
    if array.is_empty() {
        return Ok(new_empty_array(target));
    }

    // Arrow cannot pack Boolean or arbitrary nested values into dictionaries.
    // Deduplicate only non-null rows before normalizing into the target value
    // type so non-nullable Union/REE dictionary values never receive null rows.
    if let DataType::Dictionary(key, value) = target {
        let mut distinct = HashMap::new();
        let mut unique_rows = Vec::new();
        let keys = (0..array.len())
            .map(|index| {
                let scalar = ScalarValue::try_from_array(array, index)?;
                if scalar.is_null() {
                    return Ok(None);
                }
                let next = unique_rows.len();
                let key = *distinct.entry(scalar).or_insert_with(|| {
                    unique_rows.push((0, index));
                    next
                });
                Ok(Some(key))
            })
            .collect::<Result<Vec<_>>>()?;
        if unique_rows.is_empty() {
            return Ok(new_null_array(target, array.len()));
        }
        // Only distinct non-null values consume the dictionary's key capacity.
        let unique = interleave_compact(&[array.as_ref()], &unique_rows)?;
        let values = normalize_state_history_array_inner(&unique, value, true)?;
        macro_rules! pack_dict {
            ($key:ty, $keys:expr, $values:expr) => {
                pack_dictionary::<$key>(&$keys, $values)
            };
        }
        return downcast_integer! {
            key.as_ref() => (pack_dict, keys, values),
            _ => Err(error.into()),
        };
    }
    // Arrow's cast cannot unpack dictionaries into targets it does not cast to
    // (such as Union or containers holding Union); normalize values and take.
    if let DataType::Dictionary(key, _) = array.data_type() {
        macro_rules! unpack_dictionary {
            ($key:ty, $array:expr, $target:expr) => {{
                let dict = $array.as_dictionary::<$key>();
                let values =
                    normalize_state_history_array_inner(dict.values(), $target, true)?;
                Ok(take(values.as_ref(), dict.keys(), None)?)
            }};
        }
        return downcast_integer! {
            key.as_ref() => (unpack_dictionary, array, target),
            _ => Err(error.into()),
        };
    }
    let target_data = new_empty_array(target).to_data();
    if discriminant(array.data_type()) != discriminant(target)
        || target_data.child_data().is_empty()
        || array.to_data().child_data().len() != target_data.child_data().len()
    {
        return Err(error.into());
    }
    // Compact sliced containers before rebuilding their children, so unused
    // history rows cannot exhaust a selected result's dictionary key capacity.
    let indices: Vec<_> = (0..array.len()).map(|index| (0, index)).collect();
    let selected = interleave_compact(&[array.as_ref()], &indices)?.to_data();
    let children = selected
        .child_data()
        .iter()
        .zip(target_data.child_data())
        .map(|(child, target)| {
            normalize_state_history_array_inner(
                &make_array(child.clone()),
                target.data_type(),
                allow_null_widening,
            )
            .map(|array| array.to_data())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(make_array(
        selected
            .into_builder()
            .data_type(target.clone())
            .child_data(children)
            .build()?,
    ))
}

#[derive(Debug)]
pub(crate) struct NavigationArgs {
    pub(crate) anchor: LogicalAnchor,
    pub(crate) offset: usize,
    pub(crate) default_value: ScalarValue,
    pub(crate) fixed_arg_count: usize,
}

pub(crate) const EDGE_OFFSET_UDAF_ARG_COUNT: usize = 2;
pub(crate) const NAVIGATION_UDAF_ARG_COUNT: usize = 5;
pub(crate) const COMPOUND_NAVIGATION_UDAF_ARG_COUNT: usize = 7;

pub(crate) const fn base_state_fields(kind: NavigationKind) -> usize {
    if kind.is_shift() { 2 } else { 1 }
}

#[derive(Debug, Clone)]
pub(crate) struct NavigationOrderingSpec {
    pub(crate) data_type: DataType,
    pub(crate) options: SortOptions,
}

/// Ordering specification and Arrow row encoder for `ORDER BY`-sensitive navigation state.
#[derive(Debug)]
pub(crate) struct NavigationOrdering {
    data_types: Vec<DataType>,
    converter: RowConverter,
}

impl NavigationOrdering {
    pub(crate) fn from_sort_exprs(
        order_bys: &[PhysicalSortExpr],
        schema: &Schema,
    ) -> Result<Option<Self>> {
        if order_bys.is_empty() {
            return Ok(None);
        }
        let specs = order_bys
            .iter()
            .map(|sort_expr| {
                Ok(NavigationOrderingSpec {
                    data_type: sort_expr.expr.data_type(schema)?,
                    options: sort_expr.options,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::try_new(specs).map(Some)
    }

    pub(crate) fn try_new(specs: Vec<NavigationOrderingSpec>) -> Result<Self> {
        debug_assert!(!specs.is_empty());
        let mut data_types = Vec::with_capacity(specs.len());
        let mut sort_fields = Vec::with_capacity(specs.len());
        for spec in specs {
            sort_fields.push(SortField::new_with_options(
                state_history_data_type(&spec.data_type),
                spec.options,
            ));
            data_types.push(spec.data_type);
        }
        let converter = RowConverter::new(sort_fields)?;
        Ok(Self {
            data_types,
            converter,
        })
    }

    pub(crate) fn num_columns(&self) -> usize {
        self.data_types.len()
    }

    pub(crate) fn data_types(&self) -> &[DataType] {
        &self.data_types
    }

    pub(crate) fn validate_columns(
        &self,
        columns: &[ArrayRef],
        expected_len: usize,
        fixed_arg_count: usize,
        context: &str,
    ) -> Result<()> {
        if columns.len() != self.data_types.len() {
            return internal_err!(
                "{context} expects {} ordering argument(s), got {}",
                self.data_types.len(),
                columns.len()
            );
        }
        for (idx, (column, expected_type)) in
            columns.iter().zip(&self.data_types).enumerate()
        {
            require_same_len(column, fixed_arg_count + idx, expected_len, context)?;
            if column.data_type() != expected_type {
                return internal_err!(
                    "{context} ordering argument {idx} has type {}, expected {expected_type}",
                    column.data_type()
                );
            }
        }
        Ok(())
    }

    pub(crate) fn empty_rows(&self) -> Rows {
        self.converter.empty_rows(0, 0)
    }

    pub(crate) fn convert_columns(&self, columns: &[ArrayRef]) -> Result<Rows> {
        let columns = self.normalize_columns(columns)?;
        Ok(self.converter.convert_columns(&columns)?)
    }

    pub(crate) fn append_rows(
        &self,
        rows: &mut Rows,
        columns: &[ArrayRef],
    ) -> Result<()> {
        let columns = self.normalize_columns(columns)?;
        Ok(self.converter.append(rows, &columns)?)
    }

    fn normalize_columns(&self, columns: &[ArrayRef]) -> Result<Vec<ArrayRef>> {
        columns
            .iter()
            .zip(&self.data_types)
            .map(|(array, data_type)| {
                normalize_state_history_array(array, &state_history_data_type(data_type))
            })
            .collect()
    }

    /// Heap bytes owned beyond `size_of::<NavigationOrdering>()`.
    pub(crate) fn heap_size(&self) -> usize {
        let data_types_heap = self.data_types.capacity() * size_of::<DataType>()
            + self
                .data_types
                .iter()
                .map(|dt| dt.size() - size_of_val(dt))
                .sum::<usize>();
        data_types_heap + (self.converter.size() - size_of_val(&self.converter))
    }
}

#[derive(Debug)]
pub(crate) struct NavigationBatchArgs<'a> {
    pub(crate) value_array: ArrayRef,
    pub(crate) batch_len: usize,
    pub(crate) symbol_mask: Option<ArrayRef>,
    pub(crate) ordering_arrays: &'a [ArrayRef],
}

pub(crate) fn validate_navigation_arg_count(
    kind: NavigationKind,
    actual: usize,
) -> Result<()> {
    match kind {
        NavigationKind::First | NavigationKind::Last => {
            if actual != EDGE_OFFSET_UDAF_ARG_COUNT {
                return Err(DataFusionError::Plan(format!(
                    "MATCH_RECOGNIZE logical navigation aggregate expects exactly {EDGE_OFFSET_UDAF_ARG_COUNT} internal arguments, got {actual}"
                )));
            }
        }
        NavigationKind::Prev | NavigationKind::Next => {
            if actual != NAVIGATION_UDAF_ARG_COUNT
                && actual != COMPOUND_NAVIGATION_UDAF_ARG_COUNT
            {
                return Err(DataFusionError::Plan(format!(
                    "MATCH_RECOGNIZE navigation aggregate expects {NAVIGATION_UDAF_ARG_COUNT} or {COMPOUND_NAVIGATION_UDAF_ARG_COUNT} internal arguments, got {actual}"
                )));
            }
        }
    }

    Ok(())
}

pub(crate) fn parse_navigation_args(
    kind: NavigationKind,
    exprs: &[Arc<dyn PhysicalExpr>],
) -> Result<NavigationArgs> {
    validate_navigation_arg_count(kind, exprs.len())?;

    match kind {
        NavigationKind::First => Ok(NavigationArgs {
            anchor: LogicalAnchor::First(extract_logical_offset_from_exprs(exprs, 1)?),
            offset: 0,
            default_value: ScalarValue::Null,
            fixed_arg_count: EDGE_OFFSET_UDAF_ARG_COUNT,
        }),
        NavigationKind::Last => Ok(NavigationArgs {
            anchor: LogicalAnchor::Last(extract_logical_offset_from_exprs(exprs, 1)?),
            offset: 0,
            default_value: ScalarValue::Null,
            fixed_arg_count: EDGE_OFFSET_UDAF_ARG_COUNT,
        }),
        NavigationKind::Prev | NavigationKind::Next => {
            let anchor = if exprs.len() == COMPOUND_NAVIGATION_UDAF_ARG_COUNT {
                let is_first = extract_bool_from_exprs(exprs, 5)?;
                let logical_offset = extract_logical_offset_from_exprs(exprs, 6)?;
                if is_first {
                    LogicalAnchor::First(logical_offset)
                } else {
                    LogicalAnchor::Last(logical_offset)
                }
            } else {
                LogicalAnchor::Last(0)
            };
            Ok(NavigationArgs {
                anchor,
                offset: extract_offset_from_exprs(exprs, 1)?,
                default_value: extract_default_from_exprs(exprs, 2)?,
                fixed_arg_count: exprs.len(),
            })
        }
    }
}

/// Decode the Arrow batch arguments common to package-owned navigation accumulators.
///
/// For `FIRST`/`LAST` offset aggregates, planning supplies two fixed arguments
/// (`expr`, `logical_offset`) and uses SQL `FILTER` for row selection.
/// For `PREV`/`NEXT`, planning supplies five fixed arguments (`expr`, `offset`,
/// `default`, `is_matched`, `classifier_mask`) or seven fixed arguments for
/// compound `PREV`/`NEXT(FIRST/LAST(...))` (`..., logical_is_first, logical_offset`).
/// Any `ORDER BY` expressions follow the fixed arguments.
///
/// When `values[0]` arrives as an uncoerced `NullArray` (`DataType::Null`) while
/// `target_data_type` is concrete (for example, `PREV(NULL, 1, 42)` invoked without
/// DataFusion's logical `coerce_types` pass), `value_array` is normalized to a typed
/// null array of `target_data_type`.
pub(crate) fn decode_navigation_batch_args<'a>(
    kind: NavigationKind,
    fixed_arg_count: usize,
    target_data_type: &DataType,
    values: &'a [ArrayRef],
    ordering: Option<&NavigationOrdering>,
    context: &str,
) -> Result<NavigationBatchArgs<'a>> {
    let raw_value_array = require_navigation_value(values, 0, context)?;
    let batch_len = raw_value_array.len();

    let symbol_mask = if kind.is_shift() {
        let classifier = require_navigation_value(values, 4, context)?;
        let expand = classifier.len() == 1 && batch_len != 1;
        if !expand {
            require_same_len(classifier, 4, batch_len, context)?;
        }
        let mask = require_boolean_mask(classifier, 4, context)?;
        let symbol_mask = if expand {
            let scalar = mask.is_valid(0).then(|| mask.value(0));
            ScalarValue::Boolean(scalar).to_array_of_size(batch_len)?
        } else {
            Arc::clone(classifier)
        };
        Some(symbol_mask)
    } else {
        None
    };

    if values.len() < fixed_arg_count {
        return internal_err!(
            "{context} expects at least {fixed_arg_count} arguments, got {}",
            values.len()
        );
    }

    let ordering_arrays = &values[fixed_arg_count..];
    if let Some(ordering) = ordering {
        ordering.validate_columns(
            ordering_arrays,
            batch_len,
            fixed_arg_count,
            context,
        )?;
    } else if !ordering_arrays.is_empty() {
        return internal_err!(
            "{context} expects {fixed_arg_count} arguments without ORDER BY, got {}",
            values.len()
        );
    }

    let value_array =
        if raw_value_array.data_type().is_null() && !target_data_type.is_null() {
            new_null_array(target_data_type, batch_len)
        } else {
            Arc::clone(raw_value_array)
        };

    Ok(NavigationBatchArgs {
        value_array,
        batch_len,
        symbol_mask,
        ordering_arrays,
    })
}

/// Decoded and validated state `ListArray`s for `merge_batch` in both
/// single-group and grouped navigation accumulators.
#[derive(Debug)]
pub(crate) struct NavigationStateLists<'a> {
    pub(crate) values: &'a ListArray,
    pub(crate) symbols: Option<&'a ListArray>,
    pub(crate) orderings: Vec<&'a ListArray>,
}

impl<'a> NavigationStateLists<'a> {
    /// Decode and validate navigation state arrays for `merge_batch`.
    ///
    /// When `expected_len` is `Some(n)`, every state array must have length `n`;
    /// otherwise all state arrays must match `states[0].len()`.
    pub(crate) fn decode(
        states: &'a [ArrayRef],
        kind: NavigationKind,
        data_type: &DataType,
        ordering: Option<&NavigationOrdering>,
        expected_len: Option<usize>,
    ) -> Result<Self> {
        let base_fields = base_state_fields(kind);
        let ordering_count = ordering.map_or(0, NavigationOrdering::num_columns);
        let expected_columns = base_fields + ordering_count;
        if states.len() != expected_columns {
            return internal_err!(
                "navigation aggregate state expects {expected_columns} array(s), got {}",
                states.len()
            );
        }
        let expected_rows = expected_len.unwrap_or_else(|| states[0].len());
        if states.iter().any(|array| array.len() != expected_rows) {
            return internal_err!(
                "navigation aggregate state arrays have different row counts"
            );
        }

        let values = as_list_array(states[0].as_ref())?;
        let symbols = if kind.is_shift() {
            Some(as_list_array(states[1].as_ref())?)
        } else {
            None
        };
        let orderings = states[base_fields..]
            .iter()
            .map(|array| as_list_array(array.as_ref()))
            .collect::<Result<Vec<_>>>()?;

        if values.values().data_type() != &state_history_data_type(data_type)
            || symbols.is_some_and(|s| s.values().data_type() != &DataType::Boolean)
        {
            return internal_err!(
                "unexpected navigation aggregate state list element type"
            );
        }
        if let Some(ordering) = ordering {
            for (list, expected_type) in orderings.iter().zip(ordering.data_types()) {
                if list.values().data_type() != &state_history_data_type(expected_type) {
                    return internal_err!(
                        "unexpected navigation aggregate ordering state element type: expected {expected_type}, got {}",
                        list.values().data_type()
                    );
                }
            }
        }

        Ok(Self {
            values,
            symbols,
            orderings,
        })
    }

    /// Return `Ok(false)` when `row` has a null value list, `Ok(true)` when
    /// values, optional masks, and all ordering lists are non-null, or an
    /// internal error if values are present while masks or orderings are null.
    pub(crate) fn row_is_present(&self, row: usize) -> Result<bool> {
        if self.values.is_null(row) {
            return Ok(false);
        }
        if self.symbols.is_some_and(|s| s.is_null(row)) {
            return internal_err!(
                "navigation aggregate state masks cannot be null when values are present"
            );
        }
        if self.orderings.iter().any(|list| list.is_null(row)) {
            return internal_err!(
                "navigation aggregate state orderings cannot be null when values are present"
            );
        }
        Ok(true)
    }

    /// Extract and validate matching row-slice lengths for a non-null `row`.
    pub(crate) fn row_slices(
        &self,
        row: usize,
    ) -> Result<(ArrayRef, Option<ArrayRef>, Vec<ArrayRef>)> {
        let values = self.values.value(row);
        let symbols = self.symbols.map(|s| s.value(row));
        if let Some(ref symbols) = symbols
            && values.len() != symbols.len()
        {
            return internal_err!("navigation values and mask state lengths differ");
        }
        let orderings: Vec<ArrayRef> =
            self.orderings.iter().map(|list| list.value(row)).collect();
        if orderings.iter().any(|col| col.len() != values.len()) {
            return internal_err!("navigation values and ordering state lengths differ");
        }
        Ok((values, symbols, orderings))
    }
}

fn require_navigation_value<'a>(
    values: &'a [ArrayRef],
    index: usize,
    context: &str,
) -> Result<&'a ArrayRef> {
    values.get(index).ok_or_else(|| {
        DataFusionError::Internal(format!(
            "{context} expects argument {index}, got {} argument(s)",
            values.len()
        ))
    })
}

fn require_same_len(
    array: &ArrayRef,
    index: usize,
    expected_len: usize,
    context: &str,
) -> Result<()> {
    if array.len() != expected_len {
        return Err(DataFusionError::Internal(format!(
            "{context} argument {index} has length {}, expected {expected_len}",
            array.len()
        )));
    }

    Ok(())
}

fn require_boolean_mask<'a>(
    array: &'a ArrayRef,
    index: usize,
    context: &str,
) -> Result<&'a BooleanArray> {
    as_boolean_array(array.as_ref()).map_err(|err| {
        err.context(format!("{context} argument {index} must be a BooleanArray"))
    })
}

pub(crate) fn last_true_index(mask: &BooleanArray) -> Option<usize> {
    (0..mask.len())
        .rev()
        .find(|&idx| mask.is_valid(idx) && mask.value(idx))
}

pub(crate) fn evaluate_navigation_target(
    kind: NavigationKind,
    last_idx: Option<usize>,
    offset: usize,
    total_rows: usize,
    default_value: &ScalarValue,
    get_value: impl FnOnce(usize) -> Result<ScalarValue>,
) -> Result<ScalarValue> {
    match last_idx.and_then(|idx| kind.checked_target(idx, offset, total_rows)) {
        Some(target) => get_value(target),
        None => Ok(default_value.clone()),
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Int32Array, Int64Array};
    use datafusion::physical_expr::expressions::Literal;

    use super::*;

    fn qualified_values(symbol: ArrayRef) -> Vec<ArrayRef> {
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![1, 1])),
            Arc::new(Int32Array::from(vec![None, None])),
            Arc::new(BooleanArray::from(vec![true, true])),
            symbol,
        ]
    }

    #[test]
    fn navigation_construction_requires_the_internal_mask() {
        let mut exprs: Vec<Arc<dyn PhysicalExpr>> = [
            ScalarValue::Int32(Some(1)),
            ScalarValue::UInt64(Some(2)),
            ScalarValue::Int32(Some(9)),
            ScalarValue::Boolean(Some(true)),
        ]
        .into_iter()
        .map(|value| Arc::new(Literal::new(value)) as Arc<dyn PhysicalExpr>)
        .collect();
        assert!(
            parse_navigation_args(NavigationKind::Prev, &exprs)
                .unwrap_err()
                .to_string()
                .contains("expects 5 or 7 internal arguments")
        );
        exprs.push(Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))));
        let args = parse_navigation_args(NavigationKind::Prev, &exprs).unwrap();
        assert_eq!(args.offset, 2);
        assert_eq!(args.default_value, ScalarValue::Int32(Some(9)));
        assert_eq!(args.anchor, LogicalAnchor::Last(0));
        assert_eq!(args.fixed_arg_count, 5);

        exprs.push(Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))));
        exprs.push(Arc::new(Literal::new(ScalarValue::UInt64(Some(3)))));
        let compound = parse_navigation_args(NavigationKind::Prev, &exprs).unwrap();
        assert_eq!(compound.anchor, LogicalAnchor::First(3));
        assert_eq!(compound.fixed_arg_count, 7);

        let edge_exprs: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
            Arc::new(Literal::new(ScalarValue::UInt64(Some(2)))),
        ];
        let edge = parse_navigation_args(NavigationKind::First, &edge_exprs).unwrap();
        assert_eq!(edge.anchor, LogicalAnchor::First(2));
        assert_eq!(edge.fixed_arg_count, 2);
    }

    #[test]
    fn navigation_decoder_reuses_classifier_mask_and_expands_scalar_masks() {
        let values = qualified_values(Arc::new(BooleanArray::from(vec![true, false])));
        let args = decode_navigation_batch_args(
            NavigationKind::Prev,
            NAVIGATION_UDAF_ARG_COUNT,
            &DataType::Int32,
            &values,
            None,
            "__mr_prev_agg",
        )
        .unwrap();
        assert_eq!(args.batch_len, 2);
        assert!(Arc::ptr_eq(&args.value_array, &values[0]));
        assert!(Arc::ptr_eq(args.symbol_mask.as_ref().unwrap(), &values[4]));
        assert!(args.ordering_arrays.is_empty());

        for scalar in [Some(true), Some(false), None] {
            let values = qualified_values(Arc::new(BooleanArray::from(vec![scalar])));
            let args = decode_navigation_batch_args(
                NavigationKind::Prev,
                NAVIGATION_UDAF_ARG_COUNT,
                &DataType::Int32,
                &values,
                None,
                "__mr_prev_agg",
            )
            .unwrap();
            assert_eq!(args.batch_len, 2);
            assert_eq!(
                as_boolean_array(args.symbol_mask.as_ref().unwrap().as_ref()).unwrap(),
                &BooleanArray::from(vec![scalar, scalar])
            );
            assert!(args.ordering_arrays.is_empty());
        }
    }

    #[test]
    fn navigation_decoder_normalizes_uncoerced_null_array_to_target_type() {
        use datafusion::arrow::array::NullArray;

        let values: Vec<ArrayRef> = vec![
            Arc::new(NullArray::new(3)),
            Arc::new(Int64Array::from(vec![1, 1, 1])),
            Arc::new(Int64Array::from(vec![42, 42, 42])),
            Arc::new(BooleanArray::from(vec![true, true, true])),
            Arc::new(BooleanArray::from(vec![false, true, true])),
        ];

        let normalized = decode_navigation_batch_args(
            NavigationKind::Prev,
            NAVIGATION_UDAF_ARG_COUNT,
            &DataType::Int64,
            &values,
            None,
            "__mr_prev_agg",
        )
        .unwrap();
        assert_eq!(normalized.batch_len, 3);
        assert_eq!(
            normalized
                .value_array
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap(),
            &Int64Array::from(vec![None, None, None])
        );

        let preserved_null = decode_navigation_batch_args(
            NavigationKind::Prev,
            NAVIGATION_UDAF_ARG_COUNT,
            &DataType::Null,
            &values,
            None,
            "__mr_prev_agg",
        )
        .unwrap();
        assert!(Arc::ptr_eq(&preserved_null.value_array, &values[0]));
    }

    #[test]
    fn navigation_decoder_reports_argument_shape_type_and_length() {
        let ordinary = qualified_values(Arc::new(BooleanArray::from(vec![true, false])));
        let mut wrong_symbol_type = ordinary.clone();
        wrong_symbol_type[4] = ordinary[0].clone();
        let mut unexpected_extra = ordinary.clone();
        unexpected_extra.push(Arc::new(Int64Array::from(vec![1, 2])));
        for (values, diagnostic) in [
            (ordinary[..1].to_vec(), "expects argument 4"),
            (ordinary[..4].to_vec(), "expects argument 4"),
            (wrong_symbol_type, "argument 4 must be a BooleanArray"),
            (
                qualified_values(Arc::new(BooleanArray::from(vec![true, false, true]))),
                "argument 4 has length 3, expected 2",
            ),
            (
                unexpected_extra,
                "expects 5 arguments without ORDER BY, got 6",
            ),
        ] {
            let error = decode_navigation_batch_args(
                NavigationKind::Prev,
                NAVIGATION_UDAF_ARG_COUNT,
                &DataType::Int32,
                &values,
                None,
                "__mr_prev_agg",
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("__mr_prev_agg") && error.contains(diagnostic),
                "{error}"
            );
        }
    }

    #[test]
    fn navigation_decoder_validates_ordering_arguments() {
        let ordering = NavigationOrdering::try_new(vec![NavigationOrderingSpec {
            data_type: DataType::Int64,
            options: SortOptions::new(false, false),
        }])
        .unwrap();
        let base = qualified_values(Arc::new(BooleanArray::from(vec![true, false])));

        let mut valid = base.clone();
        valid.push(Arc::new(Int64Array::from(vec![10, 20])));
        let decoded = decode_navigation_batch_args(
            NavigationKind::Prev,
            NAVIGATION_UDAF_ARG_COUNT,
            &DataType::Int32,
            &valid,
            Some(&ordering),
            "__mr_prev_agg",
        )
        .unwrap();
        assert_eq!(decoded.ordering_arrays.len(), 1);
        assert!(Arc::ptr_eq(&decoded.ordering_arrays[0], &valid[5]));

        let mut wrong_len = base.clone();
        wrong_len.push(Arc::new(Int64Array::from(vec![10])));
        let mut wrong_type = base.clone();
        wrong_type.push(Arc::new(Int32Array::from(vec![10, 20])));
        for (values, diagnostic) in [
            (base, "expects 1 ordering argument(s), got 0"),
            (wrong_len, "argument 5 has length 1, expected 2"),
            (
                wrong_type,
                "ordering argument 0 has type Int32, expected Int64",
            ),
        ] {
            let error = decode_navigation_batch_args(
                NavigationKind::Prev,
                NAVIGATION_UDAF_ARG_COUNT,
                &DataType::Int32,
                &values,
                Some(&ordering),
                "__mr_prev_agg",
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("__mr_prev_agg") && error.contains(diagnostic),
                "{error}"
            );
        }
    }

    #[test]
    fn normalize_state_history_widens_non_nullable_ree_in_nested_dict_and_union() {
        use datafusion::arrow::array::{
            DictionaryArray, Int8Array, Int16Array, Int32Array, RunArray, UnionArray,
        };
        use datafusion::arrow::datatypes::{
            Field, Int8Type, Int16Type, Int32Type, UnionFields,
        };

        // 1. Dictionary(Int8, Dictionary(Int16, REE(Int32, Int32 non-null))) -> widened nullable REE.
        let run_ends = Int32Array::from(vec![1, 2]);
        let run_vals = Int32Array::from(vec![10, 20]);
        let ree: ArrayRef = Arc::new(
            RunArray::<Int32Type>::try_new(&run_ends, &run_vals).expect("valid REE"),
        );
        let inner_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int16Type>::try_new(
                Int16Array::from(vec![0, 1]),
                Arc::clone(&ree),
            )
            .expect("valid inner dict"),
        );
        let outer_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(vec![0, 1]),
                Arc::clone(&inner_dict),
            )
            .expect("valid outer dict"),
        );
        let target_dict = nullable_navigation_data_type(outer_dict.data_type());
        let normalized = normalize_state_history_array(&outer_dict, &target_dict)
            .expect("nested dict with non-nullable REE should widen");
        assert_eq!(normalized.data_type(), &target_dict);
        assert_eq!(normalized.len(), 2);

        // 2. Union<0: REE(Int32, Int32 non-null)> -> state_history(nullable_navigation_data_type).
        let union_fields = UnionFields::try_new(
            vec![0_i8],
            vec![Field::new("r", ree.data_type().clone(), true)],
        )
        .expect("valid union fields");
        let union_arr: ArrayRef = Arc::new(
            UnionArray::try_new(
                union_fields,
                vec![0_i8, 0_i8].into(),
                None,
                vec![Arc::clone(&ree)],
            )
            .expect("valid union"),
        );
        let target_union = state_history_data_type(&nullable_navigation_data_type(
            union_arr.data_type(),
        ));
        let normalized = normalize_state_history_array(&union_arr, &target_union)
            .expect("union with non-nullable REE should widen");
        assert_eq!(normalized.data_type(), &target_union);
        assert_eq!(normalized.len(), 2);
    }

    #[test]
    fn normalize_state_history_unpacks_source_dictionary_of_union() {
        use datafusion::arrow::array::{DictionaryArray, StringArray, UnionArray};
        use datafusion::arrow::datatypes::{Field, Int8Type, UnionFields};

        let i = Field::new("i", DataType::Int32, true);
        let s = Field::new("s", DataType::Utf8, true);
        let cases = [
            // 1-field sparse Union: keys [0, 0] must both decode to 10, not [10, 20].
            (
                UnionFields::try_new([0], [i.clone()]).unwrap(),
                vec![0_i8, 0],
                vec![Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef],
                vec![0_i8, 0],
            ),
            // Multi-field sparse Union wrapped in a source dictionary.
            (
                UnionFields::try_new([0, 1], [i, s]).unwrap(),
                vec![0_i8, 1],
                vec![
                    Arc::new(Int32Array::from(vec![10, 0])) as ArrayRef,
                    Arc::new(StringArray::from(vec!["", "hi"])) as ArrayRef,
                ],
                vec![1_i8, 0, 1],
            ),
        ];
        for (fields, tags, children, keys) in cases {
            let union: ArrayRef = Arc::new(
                UnionArray::try_new(fields, tags.into(), None, children).unwrap(),
            );
            let dict: ArrayRef = Arc::new(
                DictionaryArray::<Int8Type>::try_new(
                    keys.clone().into(),
                    Arc::clone(&union),
                )
                .unwrap(),
            );
            let got = normalize_state_history_array(&dict, union.data_type()).unwrap();
            assert_eq!(got.data_type(), union.data_type());
            assert_eq!(got.len(), keys.len());
            for (row, key) in keys.into_iter().enumerate() {
                assert_eq!(
                    ScalarValue::try_from_array(&got, row).unwrap(),
                    ScalarValue::try_from_array(&union, key as usize).unwrap()
                );
            }
        }
    }

    #[test]
    fn normalize_state_history_roundtrips_dictionary_with_non_null_union_and_ree() {
        use datafusion::arrow::array::{
            Int8Array, StringArray, StructArray, UInt64Array, UnionArray,
        };
        use datafusion::arrow::datatypes::{Field, Int8Type, UnionFields};
        use datafusion::logical_expr::GroupsAccumulator;
        use datafusion::logical_expr::groups_accumulator::EmitTo;

        use super::super::groups_accumulator::NavigationGroupsAccumulator;
        use crate::functions::navigation_common::test_support::custom_run_array;

        let fields = UnionFields::try_new(
            [0, 1],
            [
                Field::new("i", DataType::Int32, false),
                Field::new("s", DataType::Utf8, false),
            ],
        )
        .unwrap();
        let make_union = |fields,
                          tags: Vec<i8>,
                          offsets: Option<Vec<i32>>,
                          children: Vec<ArrayRef>| {
            Arc::new(
                UnionArray::try_new(
                    fields,
                    tags.into(),
                    offsets.map(Into::into),
                    children,
                )
                .unwrap(),
            ) as ArrayRef
        };
        let sparse = make_union(
            fields.clone(),
            vec![0, 1],
            None,
            vec![
                Arc::new(Int32Array::from(vec![10, 0])) as ArrayRef,
                Arc::new(StringArray::from(vec!["", "hi"])) as ArrayRef,
            ],
        );
        let dense = make_union(
            fields,
            vec![0, 1],
            Some(vec![0, 0]),
            vec![
                Arc::new(Int32Array::from(vec![10])) as ArrayRef,
                Arc::new(StringArray::from(vec!["hi"])) as ArrayRef,
            ],
        );
        let inner = make_union(
            UnionFields::try_new([0], [Field::new("i", DataType::Int32, false)]).unwrap(),
            vec![0, 0],
            None,
            vec![Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef],
        );
        let struct_union: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("u", inner.data_type().clone(), false)),
            inner,
        )]));

        let keys = Int8Array::from(vec![Some(1), None, Some(0)]);
        for values in [
            Arc::clone(&sparse),
            dense,
            struct_union,
            custom_run_array(false),
        ] {
            let dict: ArrayRef = Arc::new(
                DictionaryArray::<Int8Type>::try_new(keys.clone(), values).unwrap(),
            );
            let history_type = state_history_data_type(dict.data_type());
            let unpacked = normalize_state_history_array(&dict, &history_type).unwrap();
            assert_eq!(unpacked.data_type(), &history_type);
            let repacked =
                normalize_state_history_array(&unpacked, dict.data_type()).unwrap();
            assert_eq!(repacked.data_type(), dict.data_type());
            assert_eq!(repacked.len(), dict.len());
            for row in 0..dict.len() {
                assert_eq!(repacked.is_null(row), dict.is_null(row));
                assert_eq!(
                    ScalarValue::try_from_array(&repacked, row).unwrap(),
                    ScalarValue::try_from_array(&dict, row).unwrap()
                );
            }
        }

        // Grouped evaluate must handle an out-of-bounds NULL default even on
        // zero-null dictionary inputs.
        let non_null_dict: ArrayRef = Arc::new(
            DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![1, 0, 1]), sparse)
                .unwrap(),
        );
        let mut grouped = NavigationGroupsAccumulator::new(
            NavigationKind::Prev,
            non_null_dict.data_type().clone(),
            1,
            ScalarValue::Null,
        );
        let batch: [ArrayRef; 5] = [
            Arc::clone(&non_null_dict),
            Arc::new(UInt64Array::from(vec![1_u64; 3])),
            new_null_array(&DataType::Null, 3),
            Arc::new(BooleanArray::from(vec![true; 3])),
            Arc::new(BooleanArray::from(vec![true; 3])),
        ];
        grouped.update_batch(&batch, &[0, 0, 1], None, 2).unwrap();
        let evaluated = grouped.evaluate(EmitTo::All).unwrap();
        assert_eq!(evaluated.data_type(), non_null_dict.data_type());
        assert_eq!(evaluated.len(), 2);
        assert_eq!(
            ScalarValue::try_from_array(&evaluated, 0).unwrap(),
            ScalarValue::try_from_array(&non_null_dict, 0).unwrap()
        );
        assert!(evaluated.is_null(1));
    }
}
