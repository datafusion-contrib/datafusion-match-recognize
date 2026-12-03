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

//! Variable-width byte sorting, retained gather/RowConverter memory, and RowFormat fallback.

use std::cmp::Ordering;

use super::fixed_keys::order_column;
use super::{RowRef, SortOutcome};

use datafusion::arrow::array::{Array, ArrayRef};
use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::row::{RowConverter, Rows};
use datafusion::common::{Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;

pub(super) fn sort_bytes<'a, F>(
    rows: &mut [RowRef],
    order_columns: &'a [Vec<ArrayRef>],
    options: SortOptions,
    extract: F,
) -> Result<SortOutcome>
where
    F: Fn(&'a dyn Array, usize) -> Option<Option<&'a [u8]>>,
{
    let mut scratch: Vec<(Option<&'a [u8]>, RowRef)> = Vec::with_capacity(rows.len());
    let mut already_sorted = true;
    for (i, &r) in rows.iter().enumerate() {
        let col = order_column(&order_columns[r.batch_idx as usize], 0)?.as_ref();
        let Some(val) = extract(col, r.row_idx as usize) else {
            return internal_err!(
                "HashGroupedOrder sorter downcast failed for byte/string ORDER BY"
            );
        };
        if already_sorted
            && i > 0
            && cmp_opt_bytes(scratch[i - 1].0, val, options)
                .then_with(|| scratch[i - 1].1.cmp(&r))
                == Ordering::Greater
        {
            already_sorted = false;
        }
        scratch.push((val, r));
    }
    if already_sorted {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }
    scratch.sort_unstable_by(|a, b| {
        cmp_opt_bytes(a.0, b.0, options).then_with(|| a.1.cmp(&b.1))
    });
    for (dst, &(_, r)) in rows.iter_mut().zip(scratch.iter()) {
        *dst = r;
    }
    Ok(SortOutcome::Sorted)
}

#[inline]
fn cmp_opt_bytes(a: Option<&[u8]>, b: Option<&[u8]>, options: SortOptions) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => {
            if options.nulls_first {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
        (Some(_), None) => {
            if options.nulls_first {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        }
        (Some(lhs), Some(rhs)) => {
            let ord = lhs.cmp(rhs);
            if options.descending {
                ord.reverse()
            } else {
                ord
            }
        }
    }
}

/// Memory retained by the gathered sort columns.
pub(super) fn selected_gather_bytes(columns: &[ArrayRef]) -> usize {
    columns
        .iter()
        .map(|array| array.get_array_memory_size())
        .sum()
}

/// Pass only touched sources to Arrow, including when rows outnumber batches.
/// This avoids retaining unrelated dictionary values and list-view children.
pub(super) fn gather_selected_columns(
    order: &[Vec<ArrayRef>],
    indices: &mut [(usize, usize)],
) -> Result<Vec<ArrayRef>> {
    if indices.is_empty() {
        return crate::gather::columns(order.len(), order[0].len(), indices, |b, c| {
            order[b][c].as_ref()
        });
    }
    let mut sources = Vec::with_capacity(indices.len());
    for &(batch, _) in indices.iter() {
        sources.push(batch);
    }
    sources.sort_unstable();
    sources.dedup();
    for (batch, _) in indices.iter_mut() {
        *batch = sources.binary_search(batch).expect("selected source batch");
    }
    crate::gather::columns(sources.len(), order[0].len(), indices, |batch, col| {
        order[sources[batch]][col].as_ref()
    })
}

/// Source-local column groups keep dictionary key spaces separate until encoding.
pub(crate) struct SortColumns(pub(super) Vec<Vec<ArrayRef>>);

impl From<Vec<ArrayRef>> for SortColumns {
    fn from(columns: Vec<ArrayRef>) -> Self {
        Self(vec![columns])
    }
}

impl SortColumns {
    pub(super) fn size(&self) -> usize {
        self.0.iter().map(|cols| selected_gather_bytes(cols)).sum()
    }

    pub(super) fn convert(&self, converter: &RowConverter) -> Result<Rows> {
        let count = self.0.iter().map(|cols| cols[0].len()).sum();
        let mut rows = converter.empty_rows(count, 0);
        for columns in &self.0 {
            converter.append(&mut rows, columns)?;
        }
        Ok(rows)
    }
}

pub(super) fn gather_sort_columns(
    order: &[Vec<ArrayRef>],
    indices: &mut [(usize, usize)],
) -> Result<SortColumns> {
    if order.first().is_none_or(|cols| {
        !cols
            .iter()
            .any(|a| crate::gather::contains_dictionary(a.data_type()))
    }) {
        return Ok(gather_selected_columns(order, indices)?.into());
    }
    // RowConverter encodes dictionary values, including nested dictionaries,
    // with the original sort options. Never merge source dictionaries first:
    // their combined distinct values may exceed the original key type.
    let groups = indices
        .chunk_by_mut(|a, b| a.0 == b.0)
        .map(|group| gather_selected_columns(order, group))
        .collect::<Result<_>>()?;
    Ok(SortColumns(groups))
}

/// Actual retained row storage. Keep the historical helper name for module callers.
pub(super) fn estimated_row_encoded_bytes(rows: &Rows) -> usize {
    rows.size()
}

pub(super) fn sort_with_row_converter(
    rows: &mut [RowRef],
    order_columns: &[Vec<ArrayRef>],
    converter: &RowConverter,
    indices_scratch: &mut Vec<(usize, usize)>,
    perm_scratch: &mut Vec<(usize, RowRef)>,
    memory: Option<&MemoryReservation>,
) -> Result<SortOutcome> {
    indices_scratch.clear();
    indices_scratch.reserve(rows.len());
    for &r in rows.iter() {
        indices_scratch.push((r.batch_idx as usize, r.row_idx as usize));
    }

    let mut scratch = memory.map(crate::gather::ScratchReservation::new);
    let gathered_cols = gather_sort_columns(order_columns, indices_scratch)?;
    if let Some(scratch) = &mut scratch {
        scratch.try_grow(gathered_cols.size())?;
    }
    let encoded = gathered_cols.convert(converter)?;
    if let Some(scratch) = &mut scratch {
        scratch.try_grow(estimated_row_encoded_bytes(&encoded))?;
    }
    let mut already_sorted = true;
    for i in 1..rows.len() {
        if encoded
            .row(i - 1)
            .cmp(&encoded.row(i))
            .then_with(|| rows[i - 1].cmp(&rows[i]))
            == Ordering::Greater
        {
            already_sorted = false;
            break;
        }
    }
    if already_sorted {
        return Ok(SortOutcome::SkippedAlreadyOrdered);
    }

    perm_scratch.clear();
    perm_scratch.reserve(rows.len());
    for (local_idx, &r) in rows.iter().enumerate() {
        perm_scratch.push((local_idx, r));
    }
    perm_scratch.sort_unstable_by(|a, b| {
        encoded
            .row(a.0)
            .cmp(&encoded.row(b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    for (dst, &(_, r)) in rows.iter_mut().zip(perm_scratch.iter()) {
        *dst = r;
    }
    Ok(SortOutcome::Sorted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        BinaryArray, BinaryViewArray, BooleanArray, DictionaryArray, Int32Array,
        LargeBinaryArray, LargeStringArray, ListArray, NullArray, StringArray,
        StringViewArray, StructArray, UInt32Array,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Int32Type};
    use datafusion::arrow::row::SortField;
    use datafusion::common::DataFusionError;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use std::sync::Arc;

    #[test]
    fn sparse_gather_remaps_only_selected_sources_and_keeps_requested_row_order()
    -> Result<()> {
        let columns: Vec<_> = (0..300)
            .map(|i| {
                let array: ArrayRef = Arc::new(UInt32Array::from(vec![
                    Some(i * 2),
                    (i % 2 == 0).then_some(i * 2 + 1),
                ]));
                vec![Arc::clone(&array), array]
            })
            .collect();
        let mut indices = [(291, 1), (4, 1), (291, 0), (4, 0)];
        let gathered = gather_selected_columns(&columns, &mut indices)?;
        assert_eq!(indices, [(1, 1), (0, 1), (1, 0), (0, 0)]);
        for array in gathered {
            assert_eq!(
                array.as_any().downcast_ref::<UInt32Array>().unwrap(),
                &UInt32Array::from(vec![None, Some(9), Some(582), Some(8)])
            );
        }
        Ok(())
    }

    #[test]
    fn row_conversion_charges_retained_flat_nested_and_dictionary_keys() -> Result<()> {
        let count = 1024;
        let booleans: ArrayRef = Arc::new(BooleanArray::from(
            (0..count)
                .map(|i| (i % 7 != 0).then_some(i % 2 == 0))
                .collect::<Vec<_>>(),
        ));
        let nulls: ArrayRef = Arc::new(NullArray::new(count));
        let lists: ArrayRef =
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
                (0..count).map(|i| (i % 5 != 0).then_some(vec![Some(i as i32), None])),
            ));
        let nested: ArrayRef = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("flags", DataType::Boolean, true)),
                Arc::clone(&booleans),
            ),
            (
                Arc::new(Field::new("items", lists.data_type().clone(), true)),
                lists,
            ),
            (
                Arc::new(Field::new("nulls", DataType::Null, true)),
                Arc::clone(&nulls),
            ),
        ]));
        let long = "z".repeat(4096);
        let strings: ArrayRef = Arc::new(StringArray::from(
            (0..count)
                .map(|i| {
                    if i == 0 {
                        Some(long.as_str())
                    } else {
                        Some("a")
                    }
                })
                .collect::<Vec<_>>(),
        ));
        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0; count]),
            Arc::new(StringArray::from(vec![long.as_str(), "a"])),
        )?);
        let nested_with_dictionary: ArrayRef = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("flags", DataType::Boolean, true)),
                Arc::clone(&booleans),
            ),
            (
                Arc::new(Field::new("labels", dictionary.data_type().clone(), true)),
                Arc::clone(&dictionary),
            ),
            (
                Arc::new(Field::new("nulls", DataType::Null, true)),
                Arc::clone(&nulls),
            ),
        ]));
        // Large sparse dictionary exercises Arrow's selected-value materialization.
        let sparse_dictionary: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0; count]),
                Arc::new(StringArray::from(vec!["wide dictionary value"; 32 * 1024])),
            )?);
        for column in [
            booleans,
            nulls,
            nested,
            strings,
            dictionary,
            nested_with_dictionary,
            sparse_dictionary,
        ] {
            let columns = vec![vec![Arc::clone(&column)]];
            let template: Vec<_> = (0..count).map(|r| RowRef::new(0, r as u32)).collect();
            let mut indices: Vec<_> = (0..count).map(|r| (0, r)).collect();
            let gathered =
                crate::gather::columns(1, 1, &mut indices, |_, _| column.as_ref())?;
            let converter =
                RowConverter::new(vec![SortField::new(column.data_type().clone())])?;
            let encoded = converter.convert_columns(&gathered)?;
            let gathered_bytes = gathered[0].get_array_memory_size();
            let final_bytes = gathered_bytes + encoded.size();
            let mut expected = template.clone();
            expected.sort_unstable_by(|a, b| {
                encoded
                    .row(a.row_idx as usize)
                    .cmp(&encoded.row(b.row_idx as usize))
                    .then_with(|| a.cmp(b))
            });

            // The gathered arrays and encoded rows must fit together.
            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(final_bytes + 7 - 1));
            let memory =
                MemoryConsumer::new("row conversion storage denial").register(&pool);
            memory.try_grow(7)?;
            let mut rows = template.clone();
            let mut permutation = Vec::new();
            assert!(
                matches!(
                    sort_with_row_converter(
                        &mut rows,
                        &columns,
                        &converter,
                        &mut indices,
                        &mut permutation,
                        Some(&memory),
                    ),
                    Err(DataFusionError::ResourcesExhausted(_))
                ),
                "{}",
                column.data_type()
            );
            assert_eq!(rows, template);
            assert_eq!(memory.size(), 7);
            assert_eq!(pool.reserved(), 7);

            let pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(final_bytes + 7));
            let memory =
                MemoryConsumer::new("row conversion storage success").register(&pool);
            memory.try_grow(7)?;
            sort_with_row_converter(
                &mut rows,
                &columns,
                &converter,
                &mut indices,
                &mut permutation,
                Some(&memory),
            )?;
            assert_eq!(rows, expected);
            assert_eq!(pool.reserved(), 7);
        }
        Ok(())
    }

    #[test]
    fn variable_width_sort_accounts_for_sliced_arrays_and_rows() -> Result<()> {
        // Exercise mini-block and full-block boundaries as well as long values
        // whose continuation bytes exceed the original array's framing overhead.
        let strings: Vec<_> = [0, 1, 8, 9, 32, 33, 4096, 65_537]
            .into_iter()
            .map(|len| "x".repeat(len))
            .collect();
        let values: Vec<_> = std::iter::once(None)
            .chain(strings.iter().map(|s| Some(s.as_str())))
            .collect();
        let bytes: Vec<_> = values.iter().map(|v| v.map(str::as_bytes)).collect();
        let arrays: [ArrayRef; 6] = [
            Arc::new(StringArray::from(values.clone())),
            Arc::new(LargeStringArray::from(values.clone())),
            Arc::new(StringViewArray::from(values)),
            Arc::new(BinaryArray::from(bytes.clone())),
            Arc::new(LargeBinaryArray::from(bytes.clone())),
            Arc::new(BinaryViewArray::from(bytes)),
        ];
        for array in arrays {
            // Single NULL/empty rows also check row-storage overhead and the
            // minimum payload allocation; the tail checks sliced array offsets.
            for (offset, len) in [(0, array.len()), (0, 1), (1, 1), (7, 2)] {
                let array = array.slice(offset, len);
                let columns = vec![vec![Arc::clone(&array)]];
                let mut indices: Vec<_> = (0..len).map(|row| (0, row)).collect();
                let gathered = gather_selected_columns(&columns, &mut indices)?;
                let converter =
                    RowConverter::new(vec![SortField::new(array.data_type().clone())])?;
                let encoded = converter.convert_columns(&gathered)?;
                let bytes = selected_gather_bytes(&gathered) + encoded.size();
                let mut rows: Vec<_> =
                    (0..len).map(|row| RowRef::new(0, row as u32)).collect();
                let mut expected = rows.clone();
                expected.sort_by(|a, b| {
                    encoded
                        .row(a.row_idx as usize)
                        .cmp(&encoded.row(b.row_idx as usize))
                });
                let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(bytes));
                let memory = MemoryConsumer::new("sliced row format").register(&pool);
                sort_with_row_converter(
                    &mut rows,
                    &columns,
                    &converter,
                    &mut indices,
                    &mut Vec::new(),
                    Some(&memory),
                )?;
                assert_eq!(rows, expected);
                assert_eq!(pool.reserved(), 0);
            }
        }
        Ok(())
    }
}
