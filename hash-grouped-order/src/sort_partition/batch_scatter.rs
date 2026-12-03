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

//! Pass 2 CSR key scattering and cooperative large fixed-width partition sorting.

use std::time::Instant;

use super::bounded;
use super::fixed_keys::{
    BatchFixedCol, FixedValues, MultiPackMode, build_packed_nullable_spec,
    build_packed_u64_spec, build_word_enc_specs, encode_word, extract_packed,
    extract_packed_u64, extract_packed_u128_non_null, extract_packed_u128_nullable,
    extract_per_word_u64, extract_single, f32_to_sortable_u32, f64_to_sortable_u64,
    i64_to_sortable_u64, i128_to_sortable_u128, load_batch_cols, order_column,
    packed_field_value, packed_key, prepared_null_mask, select_multi_pack_mode,
};
use super::{PartitionSorter, RowRef, SingleColumnKind, SortOutcome, SortStrategy};
use crate::config::CooperativeBudget;

use datafusion::arrow::array::{Array, ArrayRef, Decimal128Array};
use datafusion::common::{Result, internal_err};
use datafusion::execution::memory_pool::MemoryReservation;

struct ScatterTarget<'a, K> {
    batch_idx: u32,
    row_start: usize,
    gids: &'a [u32],
    group_counts: &'a [u32],
    write_cursors: &'a mut [usize],
    out: &'a mut [(K, RowRef)],
}

impl<K> ScatterTarget<'_, K> {
    #[inline(always)]
    fn scatter(&mut self, mut key: impl FnMut(usize) -> K) {
        for (offset, &gid) in self.gids.iter().enumerate() {
            let gid = gid as usize;
            if self.group_counts[gid] != 0 {
                let row = self.row_start + offset;
                let dst = &mut self.write_cursors[gid];
                self.out[*dst] = (key(row), RowRef::new(self.batch_idx, row as u32));
                *dst += 1;
            }
        }
    }
}

impl PartitionSorter {
    /// Extract 64-bit sortable keys sequentially for a contiguous slice of one
    /// batch and scatter `(key, RowRef)` directly into CSR buckets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_batch_u64(
        &self,
        ord_arrays: &[ArrayRef],
        batch_idx: u32,
        row_start: usize,
        gids: &[u32],
        group_counts: &[u32],
        write_cursors: &mut [usize],
        out: &mut [(u64, RowRef)],
        order_col_null_mask: u8,
    ) -> Result<()> {
        let mut target = ScatterTarget {
            batch_idx,
            row_start,
            gids,
            group_counts,
            write_cursors,
            out,
        };
        match &self.strategy {
            SortStrategy::SingleColumn { kind, options } => {
                let (width, mask) = kind.fixed_width().expect("fixed width single");
                let flip = if options.descending { mask } else { 0_u64 };
                let col =
                    BatchFixedCol::try_from_array(*kind, order_column(ord_arrays, 0)?)?;
                if (order_col_null_mask & 1) == 0 {
                    macro_rules! scatter_prim {
                        ($s:expr, $enc:expr) => {
                            target.scatter(|row| ($enc)($s[row]) ^ flip)
                        };
                    }
                    match col.values {
                        FixedValues::U8(s) => scatter_prim!(s, u64::from),
                        FixedValues::U16(s) => scatter_prim!(s, u64::from),
                        FixedValues::U32(s) => scatter_prim!(s, u64::from),
                        FixedValues::U64(s) => scatter_prim!(s, |v: u64| v),
                        FixedValues::I8(s) => {
                            scatter_prim!(s, |v: i8| u64::from((v as u8) ^ 0x80))
                        }
                        FixedValues::I16(s) => {
                            scatter_prim!(s, |v: i16| u64::from((v as u16) ^ 0x8000))
                        }
                        FixedValues::I32(s) => {
                            scatter_prim!(s, |v: i32| u64::from((v as u32) ^ 0x8000_0000))
                        }
                        FixedValues::I64(s) => scatter_prim!(s, i64_to_sortable_u64),
                        FixedValues::F32(s) => {
                            scatter_prim!(s, |v: f32| u64::from(f32_to_sortable_u32(v)))
                        }
                        FixedValues::F64(s) => scatter_prim!(s, f64_to_sortable_u64),
                    }
                } else {
                    let null_rank = u8::from(!options.nulls_first);
                    let valid_hi = u64::from(1 - null_rank) << width;
                    let null_hi = u64::from(null_rank) << width;
                    target.scatter(|row| {
                        if col.is_valid(row) {
                            valid_hi | col.sortable_key(row, flip)
                        } else {
                            null_hi
                        }
                    });
                }
                Ok(())
            }
            SortStrategy::FixedMultiColumn { cols } => {
                let batch_cols = load_batch_cols(cols, ord_arrays)?;
                let enc = build_packed_u64_spec(cols, order_col_null_mask);
                target.scatter(|row| {
                    let mut key = 0_u64;
                    for (col, (spec, shift)) in batch_cols.iter().zip(&enc[..cols.len()])
                    {
                        key |= encode_word(col, row, spec) << shift;
                    }
                    key
                });
                Ok(())
            }
            _ => internal_err!("scatter_batch_u64 called for unsupported strategy"),
        }
    }

    /// Extract 128-bit sortable keys sequentially for a contiguous slice of one
    /// batch and scatter `([hi, lo], RowRef)` directly into CSR buckets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_batch_u128(
        &self,
        ord_arrays: &[ArrayRef],
        batch_idx: u32,
        row_start: usize,
        gids: &[u32],
        group_counts: &[u32],
        write_cursors: &mut [usize],
        out: &mut [([u64; 2], RowRef)],
        order_col_null_mask: u8,
    ) -> Result<()> {
        if matches!(
            self.strategy,
            SortStrategy::SingleColumn {
                kind: SingleColumnKind::Decimal128,
                ..
            }
        ) {
            return self.scatter_batch_packed(
                ord_arrays,
                batch_idx,
                row_start,
                gids,
                group_counts,
                write_cursors,
                out,
                order_col_null_mask,
            );
        }
        let mut target = ScatterTarget {
            batch_idx,
            row_start,
            gids,
            group_counts,
            write_cursors,
            out,
        };
        match &self.strategy {
            SortStrategy::SingleColumn { kind, options } => {
                let (_, mask) = kind.fixed_width().expect("fixed width single");
                let flip = if options.descending { mask } else { 0_u64 };
                let null_rank = u64::from(!options.nulls_first);
                let valid_rank = 1 - null_rank;
                let col =
                    BatchFixedCol::try_from_array(*kind, order_column(ord_arrays, 0)?)?;
                target.scatter(|row| {
                    if col.is_valid(row) {
                        [valid_rank, col.sortable_key(row, flip)]
                    } else {
                        [null_rank, 0]
                    }
                });
                Ok(())
            }
            SortStrategy::FixedMultiColumn { cols } => {
                let batch_cols = load_batch_cols(cols, ord_arrays)?;
                let mut total_bits = 0u32;
                let mut any_col_nulls = false;
                for (i, spec) in cols.iter().enumerate() {
                    let col_nullable = (order_col_null_mask & (1u8 << i)) != 0;
                    any_col_nulls |= col_nullable;
                    total_bits += spec.width + u32::from(col_nullable);
                }
                if total_bits <= 128 && !any_col_nulls {
                    match cols.len() {
                        2 => {
                            let (c0, c1) = (&batch_cols[0], &batch_cols[1]);
                            let (f0, s0, f1) =
                                (cols[0].flip, cols[0].u128_shift, cols[1].flip);
                            target.scatter(|row| {
                                let raw = (u128::from(c0.sortable_key(row, f0)) << s0)
                                    | u128::from(c1.sortable_key(row, f1));
                                [(raw >> 64) as u64, raw as u64]
                            });
                        }
                        3 => {
                            let (c0, c1, c2) =
                                (&batch_cols[0], &batch_cols[1], &batch_cols[2]);
                            let (f0, s0) = (cols[0].flip, cols[0].u128_shift);
                            let (f1, s1) = (cols[1].flip, cols[1].u128_shift);
                            let f2 = cols[2].flip;
                            target.scatter(|row| {
                                let raw = (u128::from(c0.sortable_key(row, f0)) << s0)
                                    | (u128::from(c1.sortable_key(row, f1)) << s1)
                                    | u128::from(c2.sortable_key(row, f2));
                                [(raw >> 64) as u64, raw as u64]
                            });
                        }
                        _ => target.scatter(|row| {
                            let mut raw = 0_u128;
                            for (col, spec) in batch_cols.iter().zip(cols.iter()) {
                                raw |= u128::from(col.sortable_key(row, spec.flip))
                                    << spec.u128_shift;
                            }
                            [(raw >> 64) as u64, raw as u64]
                        }),
                    }
                } else {
                    debug_assert!(total_bits <= 128);
                    let enc = build_packed_nullable_spec(cols, order_col_null_mask);
                    target.scatter(|row| {
                        let mut raw = 0_u128;
                        for (col, spec) in batch_cols.iter().zip(&enc[..cols.len()]) {
                            raw |= packed_field_value(col, spec, row) << spec.lsb_shift;
                        }
                        [(raw >> 64) as u64, raw as u64]
                    });
                }
                Ok(())
            }
            _ => internal_err!("scatter_batch_u128 called for unsupported strategy"),
        }
    }

    /// Sequential extraction shares the exact packed representation used by Pass 3.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_batch_packed<const W: usize>(
        &self,
        ord_arrays: &[ArrayRef],
        batch_idx: u32,
        row_start: usize,
        gids: &[u32],
        group_counts: &[u32],
        write_cursors: &mut [usize],
        out: &mut [([u64; W], RowRef)],
        order_col_null_mask: u8,
    ) -> Result<()> {
        if let SortStrategy::SingleColumn {
            kind: SingleColumnKind::Decimal128,
            options,
        } = &self.strategy
        {
            let array = order_column(ord_arrays, 0)?
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .ok_or_else(|| {
                    datafusion::common::DataFusionError::Internal(
                        "expected Decimal128 array".into(),
                    )
                })?;
            let nullable = order_col_null_mask & 1 != 0;
            debug_assert_eq!(W, if nullable { 3 } else { 2 });
            let null_rank = u64::from(!options.nulls_first);
            let flip = if options.descending { u128::MAX } else { 0 };
            ScatterTarget {
                batch_idx,
                row_start,
                gids,
                group_counts,
                write_cursors,
                out,
            }
            .scatter(|row| {
                let mut key = [0; W];
                if nullable && array.is_null(row) {
                    key[W - 3] = null_rank;
                } else {
                    let raw = i128_to_sortable_u128(array.value(row)) ^ flip;
                    key[W - 2] = (raw >> 64) as u64;
                    key[W - 1] = raw as u64;
                    if nullable {
                        key[W - 3] = 1 - null_rank;
                    }
                }
                key
            });
            return Ok(());
        }
        let SortStrategy::FixedMultiColumn { cols } = &self.strategy else {
            return internal_err!("packed scatter requires fixed multi-column keys");
        };
        let batch_cols = load_batch_cols(cols, ord_arrays)?;
        let enc = build_packed_nullable_spec(cols, order_col_null_mask);
        ScatterTarget {
            batch_idx,
            row_start,
            gids,
            group_counts,
            write_cursors,
            out,
        }
        .scatter(|row| packed_key(&batch_cols, &enc[..cols.len()], row));
        Ok(())
    }

    /// Cooperatively sort a large partition (`rows.len() > quantum`) using
    /// pre-downcasted fixed-width packed keys, avoiding Arrow `interleave` and
    /// `RowConverter`. Returns `Ok(None)` when this sorter uses variable-width,
    /// `FullNullable`, or `RowFormat` keys so the caller falls back to
    /// [`bounded::sort`].
    pub(crate) async fn try_sort_large_fixed(
        &mut self,
        rows: &mut [RowRef],
        order_columns: &[Vec<ArrayRef>],
        any_order_nulls: bool,
        budget: CooperativeBudget,
        clock: &mut Instant,
        memory: &MemoryReservation,
    ) -> Result<Option<SortOutcome>> {
        if rows.len() <= 1 {
            return Ok(Some(SortOutcome::SkippedAlreadyOrdered));
        }
        self.prepare_columns(order_columns, Some(memory), Some((budget, clock)))
            .await?;
        match &self.strategy {
            SortStrategy::None => Ok(Some(SortOutcome::SkippedAlreadyOrdered)),
            SortStrategy::RowFormat { .. } => Ok(None),
            SortStrategy::SingleColumn { kind, options } => {
                let Some((width, mask)) = kind.fixed_width() else {
                    return Ok(None);
                };
                let flip = if options.descending { mask } else { 0_u64 };
                let col = &self.prepared_cols[0];
                let null_rank = u8::from(!options.nulls_first);
                let outcome = if !(any_order_nulls && col.has_nulls) {
                    bounded::sort_keyed(
                        rows,
                        extract_single(|r| col.single_key(r, flip)),
                        budget,
                        clock,
                        memory,
                    )
                    .await?
                } else if width < 64 {
                    bounded::sort_keyed(
                        rows,
                        extract_single(|r| {
                            col.packed_nullable_key(r, flip, null_rank, width)
                        }),
                        budget,
                        clock,
                        memory,
                    )
                    .await?
                } else {
                    bounded::sort_keyed(
                        rows,
                        extract_single(|r| col.nullable_key(r, flip, null_rank)),
                        budget,
                        clock,
                        memory,
                    )
                    .await?
                };
                Ok(Some(outcome))
            }
            SortStrategy::FixedMultiColumn { cols } => {
                let n_cols = cols.len();
                let null_mask = prepared_null_mask(&self.prepared_cols, any_order_nulls);
                let mode = select_multi_pack_mode(cols, null_mask);
                macro_rules! sort_keyed {
                    ($extract:expr) => {
                        Ok(Some(
                            bounded::sort_keyed(rows, $extract, budget, clock, memory)
                                .await?,
                        ))
                    };
                }
                macro_rules! sort_packed {
                    ($w:literal) => {{
                        let enc = build_packed_nullable_spec(cols, null_mask);
                        sort_keyed!(|chunk, out| {
                            extract_packed::<$w>(
                                &self.prepared_cols,
                                &enc[..n_cols],
                                chunk,
                                out,
                            )
                        })
                    }};
                }
                match mode {
                    MultiPackMode::PackedU64 => {
                        let enc = build_packed_u64_spec(cols, null_mask);
                        sort_keyed!(|chunk, out| {
                            extract_packed_u64(
                                &self.prepared_cols,
                                &enc[..n_cols],
                                chunk,
                                out,
                            );
                        })
                    }
                    MultiPackMode::PackedU128 => {
                        if null_mask == 0 {
                            sort_keyed!(|chunk, out| {
                                extract_packed_u128_non_null(
                                    &self.prepared_cols,
                                    cols,
                                    chunk,
                                    out,
                                );
                            })
                        } else {
                            let enc = build_packed_nullable_spec(cols, null_mask);
                            sort_keyed!(|chunk, out| {
                                extract_packed_u128_nullable(
                                    &self.prepared_cols,
                                    &enc[..n_cols],
                                    chunk,
                                    out,
                                );
                            })
                        }
                    }
                    MultiPackMode::PerWordU192 => {
                        let specs = build_word_enc_specs(cols, null_mask);
                        sort_keyed!(|chunk, out| {
                            extract_per_word_u64::<3>(
                                &self.prepared_cols,
                                &specs,
                                chunk,
                                out,
                            )
                        })
                    }
                    MultiPackMode::PerWordU256 => {
                        let specs = build_word_enc_specs(cols, null_mask);
                        sort_keyed!(|chunk, out| {
                            extract_per_word_u64::<4>(
                                &self.prepared_cols,
                                &specs,
                                chunk,
                                out,
                            )
                        })
                    }
                    MultiPackMode::PackedU192 => sort_packed!(3),
                    MultiPackMode::PackedU256 => sort_packed!(4),
                    MultiPackMode::PackedU320 => sort_packed!(5),
                    MultiPackMode::PackedU384 => sort_packed!(6),
                    MultiPackMode::PackedU448 => sort_packed!(7),
                    MultiPackMode::PackedU512 => sort_packed!(8),
                    MultiPackMode::FullNullable => Ok(None),
                }
            }
        }
    }
}
