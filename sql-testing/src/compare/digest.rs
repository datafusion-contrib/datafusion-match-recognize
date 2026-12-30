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

//! Order-independent O(1)-memory streaming multiset digest for verifying
//! multi-million-row Arrow outputs without sorting or buffering full results.

use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::float_semantics::normalize_floats;
use datafusion::common::{Result, exec_err};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Order-independent exact per-row multiset fingerprint:
/// `(rows, cols, row_hash_sum, row_hash_xor)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResultDigest {
    /// Total row count folded into the digest.
    pub rows: usize,
    /// Schema column count.
    pub cols: usize,
    /// Wrapping 128-bit sum of per-row fingerprints (order-independent, preserves duplicates).
    pub row_hash_sum: u128,
    /// XOR of low 64-bit per-row fingerprints.
    pub row_hash_xor: u64,
}

impl ResultDigest {
    /// Create an empty digest for `cols` columns.
    pub const fn new(cols: usize) -> Self {
        Self {
            rows: 0,
            cols,
            row_hash_sum: 0,
            row_hash_xor: 0,
        }
    }

    #[inline]
    fn fold_row(&mut self, bytes: &[u8]) {
        let lo = mix64(fnv1a_bytes(FNV_OFFSET_BASIS, bytes));
        let hi = mix64(lo);
        let fp = (u128::from(hi) << 64) | u128::from(lo);
        self.row_hash_sum = self.row_hash_sum.wrapping_add(fp);
        self.row_hash_xor ^= lo;
    }
}

#[inline]
fn fnv1a_bytes(mut state: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        state ^= u64::from(b);
        state = state.wrapping_mul(FNV_PRIME);
    }
    state
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute an order-independent [`ResultDigest`] over `batches`.
pub fn digest_batches(
    batches: &[RecordBatch],
    schema_cols: usize,
) -> Result<ResultDigest> {
    let mut digest = ResultDigest::new(schema_cols);
    let mut converter: Option<(Vec<DataType>, RowConverter)> = None;
    for batch in batches {
        if batch.num_columns() != schema_cols {
            return exec_err!(
                "digest_batches: batch column count mismatch (got {}, expected {schema_cols})",
                batch.num_columns()
            );
        }
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        digest.rows += n;
        if schema_cols == 0 {
            for _ in 0..n {
                digest.fold_row(&[]);
            }
            continue;
        }
        let normalized: Vec<_> = batch.columns().iter().map(normalize_floats).collect();
        let conv = match converter {
            Some((ref types, ref conv))
                if types
                    .iter()
                    .zip(&normalized)
                    .all(|(t, c)| c.data_type().equals_datatype(t)) =>
            {
                conv
            }
            _ => {
                let types: Vec<DataType> =
                    normalized.iter().map(|c| c.data_type().clone()).collect();
                let fields = types.iter().cloned().map(SortField::new).collect();
                &converter.insert((types, RowConverter::new(fields)?)).1
            }
        };
        let encoded = conv.convert_columns(&normalized)?;
        for r in 0..n {
            digest.fold_row(encoded.row(r).as_ref());
        }
    }
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_independent_and_duplicate_sensitive() -> Result<()> {
        let a = datafusion::arrow::array::record_batch!(
            ("k", Int64, [1, 2, 2]),
            ("v", Float64, [0.0, 1.5, 1.5])
        )?;
        let b = datafusion::arrow::array::record_batch!(
            ("k", Int64, [2, 1, 2]),
            ("v", Float64, [1.5, -0.0, 1.5])
        )?;
        let c = datafusion::arrow::array::record_batch!(
            ("k", Int64, [1, 2]),
            ("v", Float64, [0.0, 1.5])
        )?;
        assert_eq!(
            digest_batches(std::slice::from_ref(&a), 2)?,
            digest_batches(&[b], 2)?
        );
        assert_ne!(digest_batches(&[a], 2)?, digest_batches(&[c], 2)?);
        Ok(())
    }
}
