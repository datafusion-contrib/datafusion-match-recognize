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

//! Packed membership for infallible comparisons over ordered Arrow values.

mod partition_filter;
#[cfg(feature = "proto")]
pub(crate) use partition_filter::ClassifiedPartitionFilter;

use super::navigation::{
    StaticAtom, StaticFormula, StaticNavigation, StaticRule, is_strict_comparison,
};
use datafusion::arrow::array::{
    Array, ArrayAccessor, ArrayRef, AsArray, BooleanArray, PrimitiveArray,
    make_comparator,
};
use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};
use datafusion::arrow::datatypes::{ArrowPrimitiveType, DataType, Decimal128Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::float_semantics::normalize_float;
use datafusion::common::{Result, ScalarValue};
use datafusion::logical_expr::Operator;
use std::{cmp::Ordering, collections::BTreeMap};

#[cfg(test)]
thread_local! {
    static CLASSIFIED_ROWS_PROBE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Scoped test-only probe counting row positions passed to `StaticClassification::classify`.
#[cfg(test)]
pub(crate) struct ClassifiedRowsProbe(Option<usize>);

#[cfg(test)]
impl ClassifiedRowsProbe {
    pub(crate) fn start() -> Self {
        Self(CLASSIFIED_ROWS_PROBE.with(|p| p.replace(Some(0))))
    }
    pub(crate) fn count(&self) -> usize {
        CLASSIFIED_ROWS_PROBE.with(|p| p.get().unwrap_or(0))
    }
}

#[cfg(test)]
impl Drop for ClassifiedRowsProbe {
    fn drop(&mut self) {
        CLASSIFIED_ROWS_PROBE.with(|p| p.set(self.0));
    }
}

#[derive(Debug)]
pub(crate) struct StaticClassification {
    columns: Vec<ColumnThresholds>,
    literal_bits: u64,
    /// Bound once so preparing packed chunks need not recount formula nodes.
    pub(crate) work_per_row: usize,
    pub(crate) navigation: Option<StaticNavigation>,
    #[cfg(feature = "proto")]
    source_rules: Vec<(u64, StaticRule)>,
}

/// Each input has a mask below its first threshold, and two masks per
/// distinct threshold (exactly equal, and between this and the next).
#[derive(Debug)]
pub(super) struct ColumnThresholds {
    input: usize,
    search: ThresholdSearch,
}

impl ColumnThresholds {
    pub(super) const fn input_column(&self) -> usize {
        self.input
    }
}

impl StaticClassification {
    pub(crate) fn mark_referenced_input_columns(&self, needed: &mut [bool]) {
        for col in &self.columns {
            if let Some(slot) = needed.get_mut(col.input) {
                *slot = true;
            }
        }
        if let Some(nav) = &self.navigation {
            nav.mark_referenced_input_columns(needed);
        }
    }

    /// If every bit in `required` is satisfied exclusively when a plain
    /// `Boolean` column evaluates to `TRUE` (never `FALSE` or `NULL`, and
    /// without formulas), return those column indices.
    pub(super) fn boolean_true_columns(&self, required: u64) -> Option<Vec<usize>> {
        if required == 0 || (required & !self.literal_bits) != 0 {
            return None;
        }
        let mut covered = 0_u64;
        let mut cols = Vec::new();
        for col in &self.columns {
            if let ThresholdSearch::Boolean {
                false_mask,
                true_mask,
            } = col.search
            {
                if (false_mask & required) != 0 {
                    return None;
                }
                let bits = true_mask & required;
                if bits != 0 {
                    covered |= bits;
                    cols.push(col.input);
                }
            }
        }
        (covered == required).then_some(cols)
    }
}

#[derive(Debug)]
enum ThresholdSearch {
    // The first key is i64::MIN, so every key indexes an interval.
    Primitive(Vec<(i64, u64)>),
    // The first key is i128::MIN, so every key indexes an interval.
    Decimal128(Vec<(i128, u64)>),
    // Plain Arrow Boolean columns have only two non-null values.
    Boolean {
        false_mask: u64,
        true_mask: u64,
    },
    Arrow {
        literals: ArrayRef,
        ordered: OrderedMasks,
    },
}

#[inline]
pub(super) fn uint64_key(value: u64) -> i64 {
    (value ^ (1_u64 << 63)) as i64
}

// Map DataFusion's normalized IEEE total order monotonically to signed
// integers. Negative floats reverse the magnitude bits, just as f64::total_cmp
// does. NaN sign and payload are preserved.
#[inline]
pub(super) fn float_key(value: f64) -> i64 {
    let bits = normalize_float(value).to_bits() as i64;
    if bits < 0 { bits ^ i64::MAX } else { bits }
}

#[inline]
pub(super) fn float32_key(value: f32) -> i64 {
    let bits = normalize_float(value).to_bits() as i32;
    i64::from(if bits < 0 { bits ^ i32::MAX } else { bits })
}

/// Each sorted literal has a mask for equality and one for the open interval above it.
#[derive(Debug)]
struct OrderedMasks {
    entries: Vec<(usize, u64, u64)>,
    below: u64,
}

impl OrderedMasks {
    fn lookup(&self, mut compare_input_to_literal: impl FnMut(usize) -> Ordering) -> u64 {
        let mut entries = self.entries.as_slice();
        let mut below = self.below;
        while !entries.is_empty() {
            let mid = entries.len() / 2;
            let (literal, equal, above) = entries[mid];
            match compare_input_to_literal(literal) {
                Ordering::Equal => return equal,
                Ordering::Less => entries = &entries[..mid],
                Ordering::Greater => {
                    below = above;
                    entries = &entries[mid + 1..];
                }
            }
        }
        below
    }

    fn primitive_intervals<K: Copy + Ord>(
        &self,
        minimum: K,
        successor: impl Fn(K) -> Option<K>,
        key: impl Fn(usize) -> K,
    ) -> Vec<(K, u64)> {
        let mut starts = BTreeMap::from([(minimum, self.below)]);
        for &(literal, equal, above) in &self.entries {
            let key = key(literal);
            starts.insert(key, equal);
            if let Some(next) = successor(key) {
                starts.insert(next, above);
            }
        }
        let mut intervals = Vec::with_capacity(starts.len());
        for (key, mask) in starts {
            if intervals.last().is_none_or(|&(_, prev)| prev != mask) {
                intervals.push((key, mask));
            }
        }
        intervals
    }
}

#[inline(always)]
fn or_each<T: ArrowPrimitiveType>(
    values: &PrimitiveArray<T>,
    start: usize,
    out: &mut [u64],
    bits: impl Fn(T::Native) -> u64,
) {
    let source = &values.values()[start..start + out.len()];
    if let Some(valid) = values.nulls() {
        for (i, (&v, mask)) in source.iter().zip(out).enumerate() {
            if valid.is_valid(start + i) {
                *mask |= bits(v);
            }
        }
    } else {
        for (&v, mask) in source.iter().zip(out) {
            *mask |= bits(v);
        }
    }
}

fn classify_primitive<T: ArrowPrimitiveType, K: Copy + Ord>(
    values: &PrimitiveArray<T>,
    start: usize,
    out: &mut [u64],
    intervals: &[(K, u64)],
    key: impl Fn(T::Native) -> K,
) {
    match intervals {
        [(_, b0)] => {
            if *b0 != 0 {
                let b0 = *b0;
                or_each(values, start, out, |_| b0);
            }
            return;
        }
        [(_, b0), (c1, b1)] => {
            let (b0, c1, b1) = (*b0, *c1, *b1);
            or_each(values, start, out, |v| if key(v) >= c1 { b1 } else { b0 });
            return;
        }
        [(_, b0), (c1, b1), (c2, b2)] => {
            let (b0, c1, b1, c2, b2) = (*b0, *c1, *b1, *c2, *b2);
            or_each(values, start, out, |v| {
                let k = key(v);
                if k < c1 {
                    b0
                } else if k < c2 {
                    b1
                } else {
                    b2
                }
            });
            return;
        }
        [(_, b0), (c1, b1), (c2, b2), (c3, b3)] => {
            let (b0, c1, b1, c2, b2, c3, b3) = (*b0, *c1, *b1, *c2, *b2, *c3, *b3);
            or_each(values, start, out, |v| {
                let k = key(v);
                let lo = if k < c1 { b0 } else { b1 };
                let hi = if k < c3 { b2 } else { b3 };
                if k < c2 { lo } else { hi }
            });
            return;
        }
        _ => {}
    }
    let source = &values.values()[start..start + out.len()];
    // The first interval starts at the minimum key. Each later cutoff reached by
    // this key advances its interval index by exactly one.
    let changes = &intervals[1..];
    let index_for = |value| {
        let key = key(value);
        changes.partition_point(|&(cut, _)| cut <= key)
    };
    let mut row = 0;
    let mut previous_short = false;
    // Within a stable interval every valid input contributes the same bits,
    // even when the actual values differ. Give diverse slices back to the
    // scalar lookup after two short runs. One isolated outlier can separate
    // two long runs. No per-row cache check remains on the scalar tail.
    while source.len() - row >= 8 {
        let index = index_for(source[row]);
        let (lower, bits) = intervals[index];
        let upper = intervals.get(index + 1).map(|&(next, _)| next);
        let count = 1 + source[row + 1..]
            .iter()
            .take_while(|&&value| {
                let k = key(value);
                lower <= k && upper.is_none_or(|end| k < end)
            })
            .count();
        or_each(values, start + row, &mut out[row..row + count], |_| bits);
        row += count;
        let short = count < 4;
        if previous_short && short {
            break;
        }
        previous_short = short;
    }
    or_each(values, start + row, &mut out[row..], |v| {
        intervals[index_for(v)].1
    });
}

/// String and string-view arrays expose the same lexicographic SQL ordering.
/// A run of equal labels in this work slice needs only one threshold lookup.
fn classify_strings<'a, A: ArrayAccessor<Item = &'a str>>(
    values: A,
    literals: A,
    start: usize,
    out: &mut [u64],
    ordered: &OrderedMasks,
) {
    let mut previous = None;
    for (row, mask) in out.iter_mut().enumerate() {
        let i = start + row;
        if values.is_null(i) {
            continue;
        }
        let value = values.value(i);
        let bits = match previous {
            Some((last, bits)) if last == value => bits,
            _ => {
                let bits = ordered.lookup(|pivot| value.cmp(literals.value(pivot)));
                previous = Some((value, bits));
                bits
            }
        };
        *mask |= bits;
    }
}

/// Plain Arrow Boolean arrays have only two non-null values (`false` and `true`).
/// Scan bitmasks word-at-a-time via `set_indices()` instead of Arrow's dynamic
/// row comparator, respecting independent value and validity slice offsets.
fn classify_boolean(
    values: &BooleanArray,
    start: usize,
    out: &mut [u64],
    false_mask: u64,
    true_mask: u64,
) {
    if (false_mask | true_mask) == 0 || out.is_empty() {
        return;
    }
    let slice = values.slice(start, out.len());
    let nulls = slice.nulls().map(NullBuffer::inner);
    let apply = |buf: &BooleanBuffer, mask: u64, out: &mut [u64]| match nulls {
        Some(valid) => {
            for idx in (buf & valid).set_indices() {
                out[idx] |= mask;
            }
        }
        None => {
            for idx in buf.set_indices() {
                out[idx] |= mask;
            }
        }
    };
    if true_mask != 0 && true_mask == false_mask {
        match nulls {
            Some(valid) => {
                for idx in valid.set_indices() {
                    out[idx] |= true_mask;
                }
            }
            None => out.iter_mut().for_each(|m| *m |= true_mask),
        }
        return;
    }
    if true_mask != 0 && slice.has_true() {
        apply(slice.values(), true_mask, out);
    }
    if false_mask != 0 && slice.has_false() {
        apply(&!slice.values(), false_mask, out);
    }
}

// Both interval construction and lookup must use the same ordered key for each type.
macro_rules! dispatch_primitive {
    ($data_type:expr, $apply:ident, $($other:pat => $fallback:expr),+ $(,)?) => {{
        use datafusion::arrow::datatypes::{
            DataType, Date32Type, Date64Type, DurationMicrosecondType,
            DurationMillisecondType, DurationNanosecondType, DurationSecondType,
            Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
            Time32MillisecondType, Time32SecondType, Time64MicrosecondType,
            Time64NanosecondType, TimeUnit, TimestampMicrosecondType,
            TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
            UInt8Type, UInt16Type, UInt32Type, UInt64Type,
        };
        use $crate::execution::classification::packed::{
            float_key, float32_key, uint64_key,
        };
        match $data_type {
            DataType::Int8 => $apply!(Int8Type, i64::from),
            DataType::Int16 => $apply!(Int16Type, i64::from),
            DataType::Int32 => $apply!(Int32Type, i64::from),
            DataType::Int64 => $apply!(Int64Type, |v| v),
            DataType::UInt8 => $apply!(UInt8Type, i64::from),
            DataType::UInt16 => $apply!(UInt16Type, i64::from),
            DataType::UInt32 => $apply!(UInt32Type, i64::from),
            DataType::UInt64 => $apply!(UInt64Type, uint64_key),
            DataType::Float32 => $apply!(Float32Type, float32_key),
            DataType::Float64 => $apply!(Float64Type, float_key),
            DataType::Date32 => $apply!(Date32Type, i64::from),
            DataType::Date64 => $apply!(Date64Type, |v| v),
            DataType::Time32(TimeUnit::Second) => $apply!(Time32SecondType, i64::from),
            DataType::Time32(TimeUnit::Millisecond) => {
                $apply!(Time32MillisecondType, i64::from)
            }
            DataType::Time64(TimeUnit::Microsecond) => {
                $apply!(Time64MicrosecondType, |v| v)
            }
            DataType::Time64(TimeUnit::Nanosecond) => {
                $apply!(Time64NanosecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Second, _) => {
                $apply!(TimestampSecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                $apply!(TimestampMillisecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                $apply!(TimestampMicrosecondType, |v| v)
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                $apply!(TimestampNanosecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Second) => {
                $apply!(DurationSecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Millisecond) => {
                $apply!(DurationMillisecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                $apply!(DurationMicrosecondType, |v| v)
            }
            DataType::Duration(TimeUnit::Nanosecond) => {
                $apply!(DurationNanosecondType, |v| v)
            }
            $($other => $fallback,)+
        }
    }};
}
pub(super) use dispatch_primitive;

/// Positive Boolean formula (`AND`/`OR`) over strict non-NULL literal
/// comparisons targeting a single input column.
///
/// Every leaf is a strict comparison against a non-NULL literal of the same
/// column, so a SQL NULL input makes every leaf NULL (UNKNOWN) and the whole
/// formula NULL (membership bit `0`), matching `ColumnThresholds`'s NULL path.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "proto", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum ColumnPredicate {
    Compare(
        #[cfg_attr(feature = "proto", serde(with = "crate::proto::serde_proto::cmp_op"))]
        Operator,
        #[cfg_attr(feature = "proto", serde(with = "crate::proto::serde_proto"))]
        ScalarValue,
    ),
    And(Box<ColumnPredicate>, Box<ColumnPredicate>),
    Or(Box<ColumnPredicate>, Box<ColumnPredicate>),
}

#[derive(Clone, Copy)]
enum ThresholdRegion {
    Below,
    Equal(usize),
    Above(usize),
}

impl ColumnPredicate {
    pub(super) fn is_supported(&self) -> bool {
        match self {
            Self::Compare(op, lit) => StaticClassification::supports_comparison(*op, lit),
            Self::And(l, r) | Self::Or(l, r) => l.is_supported() && r.is_supported(),
        }
    }

    pub(super) fn leaf_count(&self) -> usize {
        match self {
            Self::Compare(..) => 1,
            Self::And(l, r) | Self::Or(l, r) => l.leaf_count() + r.leaf_count(),
        }
    }

    pub(super) fn is_homogeneous(&self) -> bool {
        fn check(pred: &ColumnPredicate, disjunction: bool) -> bool {
            match (pred, disjunction) {
                (ColumnPredicate::Compare(..), _) => true,
                (ColumnPredicate::And(l, r), false)
                | (ColumnPredicate::Or(l, r), true) => {
                    check(l, disjunction) && check(r, disjunction)
                }
                _ => false,
            }
        }
        check(self, matches!(self, Self::Or(..)))
    }

    pub(super) fn into_static_formula(self, input: usize) -> StaticFormula {
        match self {
            Self::Compare(op, lit) => {
                StaticFormula::Atom(StaticAtom::Literal(input, op, lit))
            }
            Self::And(l, r) => StaticFormula::And(
                Box::new(l.into_static_formula(input)),
                Box::new(r.into_static_formula(input)),
            ),
            Self::Or(l, r) => StaticFormula::Or(
                Box::new(l.into_static_formula(input)),
                Box::new(r.into_static_formula(input)),
            ),
        }
    }

    fn collect_literals(&self, out: &mut Vec<ScalarValue>) {
        match self {
            Self::Compare(_, lit) => out.push(lit.clone().normalize()),
            Self::And(l, r) | Self::Or(l, r) => {
                l.collect_literals(out);
                r.collect_literals(out);
            }
        }
    }

    fn eval_at(
        &self,
        leaf_pivots: &[usize],
        leaf_idx: &mut usize,
        region: ThresholdRegion,
    ) -> bool {
        match self {
            Self::Compare(op, _) => {
                let pivot = leaf_pivots[*leaf_idx];
                *leaf_idx += 1;
                let ord = match region {
                    ThresholdRegion::Below => Ordering::Less,
                    ThresholdRegion::Equal(p) => p.cmp(&pivot),
                    ThresholdRegion::Above(p) => {
                        if p < pivot {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        }
                    }
                };
                match op {
                    Operator::Lt => ord.is_lt(),
                    Operator::LtEq => ord.is_le(),
                    Operator::Eq => ord.is_eq(),
                    Operator::NotEq => ord.is_ne(),
                    Operator::Gt => ord.is_gt(),
                    Operator::GtEq => ord.is_ge(),
                    _ => false,
                }
            }
            Self::And(l, r) => {
                // Always traverse both children so `leaf_idx` advances in lockstep.
                let lhs = l.eval_at(leaf_pivots, leaf_idx, region);
                let rhs = r.eval_at(leaf_pivots, leaf_idx, region);
                lhs && rhs
            }
            Self::Or(l, r) => {
                let lhs = l.eval_at(leaf_pivots, leaf_idx, region);
                let rhs = r.eval_at(leaf_pivots, leaf_idx, region);
                lhs || rhs
            }
        }
    }
}

impl ColumnThresholds {
    pub(super) fn new(
        input: usize,
        rules: Vec<(ScalarValue, Operator, u64)>,
    ) -> Option<Self> {
        let predicates = rules
            .into_iter()
            .map(|(lit, op, bit)| (ColumnPredicate::Compare(op, lit), bit))
            .collect();
        Self::from_predicates(input, predicates)
    }

    pub(super) fn from_predicates(
        input: usize,
        rules: Vec<(ColumnPredicate, u64)>,
    ) -> Option<Self> {
        let mut all_literals = Vec::new();
        for (pred, _) in &rules {
            pred.collect_literals(&mut all_literals);
        }
        if all_literals.is_empty() {
            return None;
        }
        // Deduplicate identical normalized literals before building the Arrow
        // array so narrow dictionary-keyed types (e.g. Dictionary(Int8, Utf8))
        // do not exceed their key range on repeated conjunct thresholds.
        let mut unique_literals = Vec::with_capacity(all_literals.len());
        let mut unique_index =
            std::collections::HashMap::with_capacity(all_literals.len());
        let mut leaf_unique = Vec::with_capacity(all_literals.len());
        for lit in all_literals {
            let idx = *unique_index.entry(lit.clone()).or_insert_with(|| {
                let next = unique_literals.len();
                unique_literals.push(lit);
                next
            });
            leaf_unique.push(idx);
        }
        let literals = ScalarValue::iter_to_array(unique_literals).ok()?;
        let cmp =
            make_comparator(literals.as_ref(), literals.as_ref(), Default::default())
                .ok()?;
        let mut sorted: Vec<_> = (0..literals.len()).collect();
        sorted.sort_unstable_by(|&a, &b| cmp(a, b));
        sorted.dedup_by(|a, b| cmp(*a, *b).is_eq());
        let unique_pivots: Vec<usize> = (0..literals.len())
            .map(|i| sorted.binary_search_by(|&pivot| cmp(pivot, i)).ok())
            .collect::<Option<Vec<_>>>()?;
        let leaf_pivots: Vec<usize> =
            leaf_unique.into_iter().map(|u| unique_pivots[u]).collect();

        let eval_region = |region: ThresholdRegion| -> u64 {
            let mut mask = 0_u64;
            let mut leaf_idx = 0;
            for (pred, bit) in &rules {
                if pred.eval_at(&leaf_pivots, &mut leaf_idx, region) {
                    mask |= bit;
                }
            }
            debug_assert_eq!(leaf_idx, leaf_pivots.len());
            mask
        };

        let below = eval_region(ThresholdRegion::Below);
        let mut entries = Vec::with_capacity(sorted.len());
        for (p, &pivot) in sorted.iter().enumerate() {
            let equal = eval_region(ThresholdRegion::Equal(p));
            let above = eval_region(ThresholdRegion::Above(p));
            entries.push((pivot, equal, above));
        }
        let ordered = OrderedMasks { entries, below };
        macro_rules! prim_i64 {
            ($ty:ty, $to_key:expr) => {{
                let values = literals.as_primitive::<$ty>();
                ThresholdSearch::Primitive(ordered.primitive_intervals(
                    i64::MIN,
                    |key| key.checked_add(1),
                    |i| $to_key(values.value(i)),
                ))
            }};
        }
        let search = dispatch_primitive!(
            literals.data_type(),
            prim_i64,
            DataType::Decimal128(_, _) => {
                let values = literals.as_primitive::<Decimal128Type>();
                ThresholdSearch::Decimal128(ordered.primitive_intervals(
                    i128::MIN,
                    |key| key.checked_add(1),
                    |i| values.value(i),
                ))
            },
            DataType::Boolean => {
                let values = literals.as_boolean();
                let false_mask = ordered.lookup(|pivot| false.cmp(&values.value(pivot)));
                let true_mask = ordered.lookup(|pivot| true.cmp(&values.value(pivot)));
                ThresholdSearch::Boolean {
                    false_mask,
                    true_mask,
                }
            },
            _ => ThresholdSearch::Arrow { literals, ordered },
        );
        Some(Self { input, search })
    }

    pub(super) fn classify(
        &self,
        batch: &RecordBatch,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        self.classify_array(batch.column(self.input), start, out)
    }

    pub(super) fn classify_array(
        &self,
        input: &ArrayRef,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        let (literals, ordered) = match &self.search {
            ThresholdSearch::Primitive(intervals) => {
                macro_rules! classify {
                    ($ty:ty, $key:expr) => {
                        classify_primitive(
                            input.as_primitive::<$ty>(),
                            start,
                            out,
                            intervals,
                            $key,
                        )
                    };
                }
                dispatch_primitive!(
                    input.data_type(),
                    classify,
                    _ => unreachable!("unsupported primitive threshold type"),
                );
                return Ok(());
            }
            ThresholdSearch::Decimal128(intervals) => {
                classify_primitive(
                    input.as_primitive::<Decimal128Type>(),
                    start,
                    out,
                    intervals,
                    |x| x,
                );
                return Ok(());
            }
            ThresholdSearch::Boolean {
                false_mask,
                true_mask,
            } => {
                classify_boolean(input.as_boolean(), start, out, *false_mask, *true_mask);
                return Ok(());
            }
            ThresholdSearch::Arrow { literals, ordered } => (literals, ordered),
        };
        match (input.data_type(), literals.data_type()) {
            (DataType::Utf8, DataType::Utf8) => {
                classify_strings(
                    input.as_string::<i32>(),
                    literals.as_string::<i32>(),
                    start,
                    out,
                    ordered,
                );
                return Ok(());
            }
            (DataType::Utf8View, DataType::Utf8View) => {
                classify_strings(
                    input.as_string_view(),
                    literals.as_string_view(),
                    start,
                    out,
                    ordered,
                );
                return Ok(());
            }
            _ => {}
        }
        // Slicing before inspecting logical validity bounds even nullable
        // dictionary-key work to this governor slice.
        let values = input.slice(start, out.len());
        let valid = values.logical_nulls();
        let cmp =
            make_comparator(values.as_ref(), literals.as_ref(), Default::default())?;
        for (row, mask) in out.iter_mut().enumerate() {
            if valid.as_ref().is_some_and(|v| v.is_null(row)) {
                continue;
            }
            *mask |= ordered.lookup(|pivot| cmp(row, pivot));
        }
        Ok(())
    }

    /// Evaluate the compiled thresholds once against a single scalar value
    /// (used at compile time to precompute the out-of-partition default mask).
    pub(super) fn eval_scalar(&self, value: &ScalarValue) -> Result<u64> {
        if value.is_null() {
            return Ok(0);
        }
        let array = value.to_array_of_size(1)?;
        let mut mask = [0_u64];
        self.classify_array(&array, 0, &mut mask)?;
        Ok(mask[0])
    }
}

impl StaticClassification {
    #[cfg(feature = "proto")]
    pub(crate) fn source_rules(&self) -> &[(u64, StaticRule)] {
        &self.source_rules
    }

    #[cfg(feature = "proto")]
    pub(crate) fn from_indexed_rules(rules: Vec<(u64, StaticRule)>) -> Option<Self> {
        Self::indexed_rules(rules.into_iter())
    }

    fn indexed_rules(rules: impl Iterator<Item = (u64, StaticRule)>) -> Option<Self> {
        let mut groups = BTreeMap::new();
        let mut navigation = StaticNavigation::default();
        #[cfg(feature = "proto")]
        let mut source_rules = Vec::new();
        for (bit, rule) in rules {
            #[cfg(feature = "proto")]
            source_rules.push((bit, rule.clone()));
            match rule {
                StaticRule::Literal(input, op, lit) => {
                    Self::supports_comparison(op, &lit).then_some(())?;
                    groups
                        .entry(input)
                        .or_insert_with(Vec::new)
                        .push((ColumnPredicate::Compare(op, lit), bit));
                }
                StaticRule::ColumnFormula(input, pred) => {
                    pred.is_supported().then_some(())?;
                    groups
                        .entry(input)
                        .or_insert_with(Vec::new)
                        .push((pred, bit));
                }
                rule => navigation.add(rule, bit)?,
            }
        }
        let (columns, literal_bits) = navigation.finalize(groups)?;
        let work_per_row =
            (columns.len() + navigation.group_count() + navigation.formula_work()).max(1);
        Some(Self {
            columns,
            literal_bits,
            work_per_row,
            navigation: (!navigation.is_empty()).then_some(navigation),
            #[cfg(feature = "proto")]
            source_rules,
        })
    }

    pub(in crate::execution) fn supports_comparison(
        op: Operator,
        lit: &ScalarValue,
    ) -> bool {
        !lit.is_null() && is_strict_comparison(op)
    }

    /// One independent bit per checked predicate. A match-aware symbol may own
    /// multiple conjuncts or share a conjunct with another symbol.
    pub(crate) fn for_predicates(rules: Vec<StaticRule>) -> Option<Self> {
        if !(1..=64).contains(&rules.len()) {
            return None;
        }
        Self::indexed_rules(
            rules
                .into_iter()
                .enumerate()
                .map(|(i, rule)| (1 << i, rule)),
        )
    }

    pub(crate) fn classify(
        &self,
        batch: &RecordBatch,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        #[cfg(test)]
        CLASSIFIED_ROWS_PROBE.with(|probe| {
            if let Some(count) = probe.get() {
                probe.set(Some(count + out.len()));
            }
        });
        for column in &self.columns {
            column.classify(batch, start, out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::navigation::{
        NavigationInput, Neighbor, StaticAtom, StaticFormula,
    };
    use super::*;
    use crate::execution::storage::history_buffer::SharedHistoryBuffer;
    use crate::nfa::RequiredAnchor;
    use datafusion::arrow::array::{Decimal128Array, Float64Array, Int64Array};
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool,
    };
    use datafusion_hash_grouped_order::PartitionMaskExtractor;
    use std::cell::Cell;
    use std::ops::Range;
    use std::sync::Arc;

    impl ColumnPredicate {
        fn and(self, rhs: Self) -> Self {
            Self::And(Box::new(self), Box::new(rhs))
        }
        fn or(self, rhs: Self) -> Self {
            Self::Or(Box::new(self), Box::new(rhs))
        }
    }

    fn column_count(cls: &StaticClassification) -> usize {
        (cls.columns.len() + cls.navigation.as_ref().map_or(0, |n| n.group_count()))
            .max(1)
    }

    fn classify_masks(
        cls: &StaticClassification,
        batch: &RecordBatch,
        range: Range<usize>,
    ) -> Result<Vec<u64>> {
        let always = cls.navigation.as_ref().map_or(0, |nav| nav.always);
        let mut masks = vec![always; range.len()];
        cls.classify(batch, range.start, &mut masks)?;
        Ok(masks)
    }

    fn filter_groups(
        filter: &Arc<dyn PartitionMaskExtractor>,
        batch: &RecordBatch,
        group_ids: &[usize],
    ) -> Result<Vec<u64>> {
        let mut groups = vec![0_u64; group_ids.iter().max().map_or(0, |m| m + 1)];
        filter.accumulate_batch(batch, group_ids, &mut groups)?;
        Ok(groups)
    }

    fn with_null<T: Copy>(before: &[T], after: &[T]) -> Vec<Option<T>> {
        let mut out: Vec<_> = before.iter().copied().map(Some).collect();
        out.push(None);
        out.extend(after.iter().copied().map(Some));
        out
    }

    fn neighbor(column: usize, shift: i64) -> Neighbor {
        Neighbor {
            column,
            shift,
            default: None,
        }
    }

    fn anchor(mask: u64, max_before: Option<usize>) -> [RequiredAnchor; 1] {
        [RequiredAnchor {
            mask,
            min_before: 0,
            max_before,
        }]
    }

    fn i64_val(v: i64) -> ScalarValue {
        ScalarValue::Int64(Some(v))
    }

    fn f_lit(col: usize, op: Operator, val: ScalarValue) -> StaticFormula {
        StaticFormula::Atom(StaticAtom::Literal(col, op, val))
    }

    fn f_cmp(col: usize, op: Operator, shift: i64) -> StaticFormula {
        StaticFormula::Atom(StaticAtom::Compare(col, op, neighbor(col, shift)))
    }

    fn f_and(l: StaticFormula, r: StaticFormula) -> StaticFormula {
        StaticFormula::And(Box::new(l), Box::new(r))
    }

    fn f_or(l: StaticFormula, r: StaticFormula) -> StaticFormula {
        StaticFormula::Or(Box::new(l), Box::new(r))
    }

    fn classifier<const N: usize>(rules: [StaticRule; N]) -> Arc<StaticClassification> {
        Arc::new(StaticClassification::for_predicates(Vec::from(rules)).unwrap())
    }

    fn batch_of<const N: usize>(cols: [ArrayRef; N]) -> Result<RecordBatch> {
        Ok(RecordBatch::try_from_iter(
            cols.into_iter()
                .enumerate()
                .map(|(i, c)| (format!("c{i}"), c)),
        )?)
    }

    fn i64_col(vals: impl Into<Int64Array>) -> ArrayRef {
        Arc::new(vals.into())
    }

    fn dec_col(vals: Vec<Option<i128>>, p: u8, s: i8) -> Result<ArrayRef> {
        Ok(Arc::new(
            Decimal128Array::from(vals).with_precision_and_scale(p, s)?,
        ))
    }

    fn check_small_intervals<T: ArrowPrimitiveType>(
        samples: &[Option<T::Native>],
        cases: &[&[(T::Native, u64)]],
        base: u64,
    ) where
        T::Native: Ord + std::fmt::Debug,
    {
        let arr = PrimitiveArray::<T>::from_iter(samples.iter().copied());
        for &intervals in cases {
            let mut out = vec![base; samples.len()];
            classify_primitive(&arr, 0, &mut out, intervals, |x| x);
            for (sample, &mask) in samples.iter().zip(&out) {
                let expected = sample.map_or(0, |v| {
                    intervals[intervals[1..].partition_point(|&(cut, _)| cut <= v)].1
                });
                assert_eq!(
                    mask,
                    base | expected,
                    "sample={sample:?} intervals={intervals:?}"
                );
            }
        }
    }

    #[test]
    fn shifted_formulas_share_literal_columns_across_batches_and_partition_edges()
    -> Result<()> {
        let qty = |n| ScalarValue::Decimal128(Some(n), 5, 0);
        let cls = classifier([
            StaticRule::Literal(0, Operator::LtEq, qty(20)),
            StaticRule::Formula(f_and(
                f_lit(0, Operator::GtEq, qty(42)),
                f_cmp(1, Operator::Gt, -1),
            )),
            StaticRule::Constant(true),
            StaticRule::Literal(0, Operator::GtEq, qty(42)),
        ]);
        assert!(cls.columns.is_empty());
        assert_eq!(column_count(&cls), 2);

        let batch = batch_of([
            dec_col(with_null(&[20, 21, 41, 42, 43], &[19, 42, 42]), 5, 0)?,
            i64_col(with_null(&[115, 125, 105, 109, 500, 530], &[100, 105])),
        ])?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = MemoryConsumer::new("shared-thresholds").register(&pool);
        let mut history = SharedHistoryBuffer::new(batch.schema(), memory.new_empty());
        let batches = [batch.slice(0, 3), batch.slice(3, 6)];
        for b in &batches {
            history.append(b.clone())?;
        }
        let input = NavigationInput {
            origin: 0,
            ranges: &[0..4, 4..9],
            first_start: 0,
            last_end: 9,
        };
        let mut masks = Vec::new();
        let nav = cls.navigation.as_ref().unwrap();
        for b in &batches {
            let mut chunk = classify_masks(&cls, b, 0..b.num_rows())?;
            nav.classify(&history, input, (masks.len(), b), 0, &mut chunk, &memory)?;
            masks.extend(chunk);
        }
        // The first 42 sees its predecessor across batches. The 43 starts a new partition.
        assert_eq!(masks, [5, 4, 4, 14, 12, 4, 5, 12, 14]);
        Ok(())
    }

    #[test]
    fn row_local_and_full_formula_banks_keep_standalone_thresholds() -> Result<()> {
        let batch = batch_of([i64_col(vec![20, 21])])?;
        for (shift, literals) in [(0, 1), (-1, 63)] {
            let formula = (0..literals).fold(f_cmp(1, Operator::Gt, shift), |acc, n| {
                f_or(acc, f_lit(0, Operator::Eq, i64_val(n)))
            });
            let cls = classifier([
                StaticRule::Literal(0, Operator::LtEq, i64_val(20)),
                StaticRule::Formula(formula),
            ]);
            assert_eq!(cls.columns.len(), 1);
            assert_eq!(column_count(&cls), 3);
            assert_eq!(cls.literal_bits, 1);
            let filter = cls.partition_filter(1, &[]);
            if shift == 0 {
                assert_eq!(filter_groups(&filter.unwrap(), &batch, &[0, 1])?, [1, 0]);
            } else {
                assert!(filter.is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn pre_sort_filter_keeps_thresholds_when_row_only_rules_share_the_classifier()
    -> Result<()> {
        let indexed = |rules: [(u64, StaticRule); 3]| {
            Arc::new(StaticClassification::indexed_rules(rules.into_iter()).unwrap())
        };
        let build = |shift| {
            indexed([
                (1, StaticRule::Literal(0, Operator::Gt, i64_val(2))),
                (2, StaticRule::Constant(true)),
                (4, StaticRule::IsNull(neighbor(0, shift), true)),
            ])
        };
        let local = build(0);
        let filter = local.partition_filter(7, &[]).unwrap();
        assert_eq!(filter.required_mask(), 1);
        let batch = batch_of([i64_col(vec![1, 3, 2])])?;
        assert_eq!(filter_groups(&filter, &batch, &[0, 0, 1])?, [1, 0]);

        // Both literal alternatives may satisfy one group bit. An unknown
        // (nonliteral) alternative prevents this early presence proof.
        let literals = indexed([
            (1, StaticRule::Literal(0, Operator::Lt, i64_val(2))),
            (8, StaticRule::Literal(0, Operator::Gt, i64_val(2))),
            (2, StaticRule::Literal(0, Operator::Gt, i64_val(0))),
        ]);
        let filter = literals.partition_filter(2, &anchor(1 | 8, None)).unwrap();
        let req = filter.required_mask();
        assert_eq!(filter_groups(&filter, &batch, &[0, 1, 2])?, [req, req, 2]);
        assert!(local.partition_filter(0, &anchor(1 | 8, None)).is_none());
        assert!(local.partition_filter(0, &anchor(1 | 2, None)).is_none());
        assert!(local.partition_filter(6, &[]).is_none());
        assert!(build(1).partition_filter(7, &[]).is_none());
        Ok(())
    }

    #[test]
    fn pre_sort_filter_evaluates_row_local_formula_banks() -> Result<()> {
        let buy = f_and(
            f_lit(0, Operator::Eq, i64_val(0)),
            f_lit(1, Operator::Gt, ScalarValue::Float64(Some(100.0))),
        );
        let cls = classifier([
            StaticRule::Formula(buy),
            StaticRule::Literal(0, Operator::Eq, i64_val(1)),
        ]);
        // Bit 1 is BUY (formula bank), bit 2 is RET (standalone literal).
        let filter = cls.partition_filter(0b11, &[]).unwrap();
        assert_eq!(filter.required_mask(), 0b11);
        assert_eq!(filter.referenced_columns(), vec![0, 1]);
        let batch = batch_of([
            i64_col(vec![0, 1, 0, 1]),
            Arc::new(Float64Array::from(vec![150.0, 20.0, 50.0, 200.0])),
        ])?;
        // Group 0 has BUY (150.0) + RET -> 0b11; group 1 has small sale (50.0) + RET -> 0b10.
        assert_eq!(filter_groups(&filter, &batch, &[0, 0, 1, 1])?, [0b11, 0b10]);
        Ok(())
    }

    #[test]
    fn stable_numeric_intervals_preserve_sliced_nulls_and_existing_masks() {
        let (lo, hi, hi_m1) = (i64::MIN, i64::MAX, i64::MAX - 1);
        let intervals = [(lo, 1), (-5, 2), (2, 4), (hi, 8)];
        let raw = [
            lo, hi, -6, -17, -99, lo, -6, -14, -8, -5, 7, 190, 2, hi_m1, 7, hi,
        ];
        let values = Int64Array::from_iter(
            raw.into_iter()
                .cycle()
                .take(67)
                .enumerate()
                .map(|(i, value)| (i % 11 != 5).then_some(value)),
        );
        let mut masks = [16; 64];
        classify_primitive(&values, 2, &mut masks, &intervals, |x| x);
        for (row, mask) in masks.into_iter().enumerate() {
            let i = row + 2;
            let bits = if values.is_null(i) {
                0
            } else {
                match values.value(i) {
                    i64::MIN..=-6 => 1,
                    -5..=1 => 2,
                    i64::MAX => 8,
                    _ => 4,
                }
            };
            assert_eq!(mask, 16 | bits);
        }
    }

    #[test]
    fn alternating_numeric_intervals_return_to_scalar_search() {
        let values = Int64Array::from_iter_values(
            (0..64).map(|i| if i % 2 == 0 { -12 } else { 18 }),
        );
        // 2-interval direct path uses zero probes; >=5 intervals use run detection and
        // return to scalar search after two failed interval probes.
        let cases = [
            (&[(i64::MIN, 1_u64), (0, 2)][..], 2_u64, 0_usize),
            (
                &[(i64::MIN, 1), (-10, 2), (0, 4), (10, 8), (20, 16)][..],
                8,
                2,
            ),
        ];
        for (intervals, odd_bits, extra_probes) in cases {
            let keys = Cell::new(0);
            let mut masks = [0; 64];
            classify_primitive(&values, 0, &mut masks, intervals, |x| {
                keys.set(keys.get() + 1);
                x
            });
            for (i, bits) in masks.into_iter().enumerate() {
                assert_eq!(bits, if i % 2 == 0 { 1 } else { odd_bits });
            }
            assert_eq!(keys.get(), values.len() + extra_probes);
        }
    }

    #[test]
    fn small_interval_fast_paths_match_binary_search_across_int64_and_decimal128() {
        check_small_intervals::<Int64Type>(
            &with_null(&[i64::MIN, -11, -10, -9], &[-1, 0, 1, 9, 10, 11, i64::MAX]),
            &[
                &[(i64::MIN, 1)],
                &[(i64::MIN, 1), (0, 2)],
                &[(i64::MIN, 1), (-10, 2), (10, 4)],
                &[(i64::MIN, 1), (-10, 2), (0, 4), (10, 8)],
                &[(i64::MIN, 1), (-10, 2), (0, 4), (10, 8), (11, 16)],
            ],
            32,
        );
        check_small_intervals::<Decimal128Type>(
            &with_null(
                &[i128::MIN, -101, -100, -99],
                &[-1, 0, 1, 99, 100, 101, i128::MAX],
            ),
            &[
                &[(i128::MIN, 1)],
                &[(i128::MIN, 1), (0, 2)],
                &[(i128::MIN, 1), (-100, 2), (100, 4)],
                &[(i128::MIN, 1), (-100, 2), (0, 4), (100, 8)],
                &[(i128::MIN, 1), (-100, 2), (0, 4), (100, 8), (101, 16)],
            ],
            64,
        );
    }

    #[test]
    fn floating_runs_use_normalized_order_at_every_crossing() {
        let cut = f64::from_bits(0x7ff8_0000_0000_0002);
        // Five intervals bypass the specialized scalar branches and exercise
        // run scanning across finite, infinite, and normalized NaN boundaries.
        let intervals = [
            (i64::MIN, 1),
            (float_key(-1.0), 2),
            (float_key(0.0), 4),
            (float_key(f64::INFINITY), 8),
            (float_key(cut), 16),
        ];
        let raw = [
            -0.0,
            0.0,
            1.0,
            f64::INFINITY,
            -2.0,
            -1.0,
            f64::NEG_INFINITY,
            f64::from_bits(0xfff8_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0001),
            cut,
            f64::from_bits(0x7ff8_0000_0000_0010),
        ];
        let values = Float64Array::from_iter(
            raw.iter()
                .flat_map(|&v| std::iter::repeat_n(Some(v), 8))
                .enumerate()
                // Keep NULL payloads in the initial zero run so they do not
                // trigger the short-run fallback before later crossings.
                .map(|(i, v)| if i < 2 { None } else { v })
                .chain([None]),
        );
        let mut masks = vec![32; values.len()];
        classify_primitive(&values, 0, &mut masks, &intervals, float_key);
        for (value, bits) in values.iter().zip(masks) {
            let expected = value.map_or(0, |v| {
                let value = normalize_float(v);
                if value.total_cmp(&-1.0).is_lt() {
                    1
                } else if value.total_cmp(&0.0).is_lt() {
                    2
                } else if value.total_cmp(&f64::INFINITY).is_lt() {
                    4
                } else if value.total_cmp(&cut).is_lt() {
                    8
                } else {
                    16
                }
            });
            assert_eq!(bits, 32 | expected);
        }
    }

    #[test]
    fn mixed_formula_and_offset_expression_includes_formula_node_work() {
        use super::super::navigation::OffsetExpression;
        use datafusion::arrow::datatypes::{Field, Schema};
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};

        let lit = |op, v| f_lit(0, op, i64_val(v));
        // (v >= 0 AND v = 1) OR v < 0 lowers to a 5-node formula tree.
        let formula = f_or(
            f_and(lit(Operator::GtEq, 0), lit(Operator::Eq, 1)),
            lit(Operator::Lt, 0),
        );
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("v", 0)),
            Operator::Gt,
            Arc::new(Literal::new(i64_val(5))),
        ));
        let expr = || {
            OffsetExpression::try_new(
                Arc::clone(&predicate),
                vec![neighbor(0, 0)],
                Arc::clone(&schema),
            )
            .unwrap()
        };
        let cls = classifier([StaticRule::Formula(formula), StaticRule::Expr(expr())]);
        let formula_work = cls.navigation.as_ref().unwrap().formula_work();
        assert_eq!(formula_work, 5);
        assert_eq!(cls.work_per_row, column_count(&cls) + formula_work);
        assert!(cls.work_per_row > column_count(&cls));

        // Without formula banks, work_per_row matches column_count().
        let offset_only = classifier([StaticRule::Expr(expr())]);
        assert_eq!(offset_only.navigation.as_ref().unwrap().formula_work(), 0);
        assert_eq!(offset_only.work_per_row, column_count(&offset_only));
    }

    #[test]
    fn column_formula_ranges_and_disjunctions_match_direct_evaluation() -> Result<()> {
        let i64_cmp = |op, v| ColumnPredicate::Compare(op, i64_val(v));
        let col0 = |p| StaticRule::ColumnFormula(0, p);
        let cls = classifier([
            col0(i64_cmp(Operator::GtEq, 16).and(i64_cmp(Operator::LtEq, 42))),
            StaticRule::Literal(0, Operator::GtEq, i64_val(25)),
            StaticRule::Literal(0, Operator::LtEq, i64_val(24)),
            col0(i64_cmp(Operator::Lt, 0).or(i64_cmp(Operator::Gt, 100))),
            col0(i64_cmp(Operator::Gt, 20).and(i64_cmp(Operator::Lt, 10))),
            col0(i64_cmp(Operator::Eq, 5).or(i64_cmp(Operator::NotEq, 5))),
        ]);
        assert_eq!(cls.columns.len(), 1);
        assert!(cls.navigation.is_none());
        assert_eq!(cls.literal_bits, 0b11_1111);

        let (lo, hi) = (i64::MIN, i64::MAX);
        let samples =
            with_null(&[lo, -1, 0, 5, 15, 16, 24, 25, 42, 43, 100, 101, hi], &[]);
        let batch = batch_of([i64_col(samples.clone())])?;
        let masks = classify_masks(&cls, &batch, 0..samples.len())?;
        for (sample, mask) in samples.iter().zip(masks) {
            let expected = sample.map_or(0, |v| {
                u64::from((16..=42).contains(&v))
                    | (u64::from(v >= 25) << 1)
                    | (u64::from(v <= 24) << 2)
                    | (u64::from(!(0..=100).contains(&v)) << 3)
                    | (1 << 5)
            });
            assert_eq!(mask, expected, "sample={sample:?}");
        }

        // Pre-sort partition filter sees ColumnFormula bits identically to atomic literals.
        let filter = cls.partition_filter(0b111, &[]).unwrap();
        assert_eq!(filter.required_mask(), 0b111);
        let groups = batch_of([i64_col(vec![Some(10), Some(30), Some(50), None])])?;
        // Group 0 has 10 (bit 2) and 30 (bits 0, 1) -> 0b111; group 1 has 50 (bit 1) and NULL -> 0b010.
        assert_eq!(
            filter_groups(&filter, &groups, &[0, 0, 1, 1])?,
            [0b111, 0b010]
        );

        // Decimal128 range conjunction (C47 shape) compiles into one 3-interval search.
        let dec = |v| ScalarValue::Decimal128(Some(v), 15, 2);
        let dec_cmp = |op, v| ColumnPredicate::Compare(op, dec(v));
        let dec_cls = classifier([
            StaticRule::Literal(0, Operator::Lt, dec(10_000_000)),
            col0(
                dec_cmp(Operator::GtEq, 10_000_000)
                    .and(dec_cmp(Operator::Lt, 25_000_000)),
            ),
            StaticRule::Literal(0, Operator::GtEq, dec(25_000_000)),
        ]);
        assert_eq!(dec_cls.columns.len(), 1);
        assert!(dec_cls.navigation.is_none());
        let dec_raw = [9_999_999, 10_000_000, 24_999_999, 25_000_000];
        let dec_batch = batch_of([dec_col(with_null(&dec_raw, &[]), 15, 2)?])?;
        assert_eq!(
            classify_masks(&dec_cls, &dec_batch, 0..5)?,
            [0b001, 0b010, 0b010, 0b100, 0]
        );

        // Float64 range preserves normalized -0.0 and total-order NaN/Inf/NULL.
        let flt_cmp = |op, v| ColumnPredicate::Compare(op, ScalarValue::Float64(Some(v)));
        let f_cls = classifier([
            col0(flt_cmp(Operator::GtEq, 0.0).and(flt_cmp(Operator::LtEq, 1.0))),
            StaticRule::Literal(0, Operator::Gt, ScalarValue::Float64(Some(1.0))),
        ]);
        let (neg_inf, inf, nan) = (f64::NEG_INFINITY, f64::INFINITY, f64::NAN);
        let f_raw = [neg_inf, -0.0, 0.0, 0.5, 1.0, inf, nan];
        let f_batch = batch_of([Arc::new(Float64Array::from(with_null(&f_raw, &[])))])?;
        assert_eq!(
            classify_masks(&f_cls, &f_batch, 0..8)?,
            [0, 1, 1, 1, 1, 2, 2, 0]
        );

        // Shifted FormulaBank + large (>32 leaf) non-homogeneous ColumnFormula must
        // keep standalone ColumnThresholds instead of failing classification.
        let big_or = (2..=32).fold(i64_cmp(Operator::Eq, 1), |acc, v| {
            acc.or(i64_cmp(Operator::Eq, v))
        });
        let big_mixed = big_or.and(i64_cmp(Operator::Lt, 100));
        assert_eq!(big_mixed.leaf_count(), 33);
        assert!(!big_mixed.is_homogeneous());
        let shifted = StaticRule::Formula(f_and(
            f_lit(0, Operator::Gt, i64_val(0)),
            f_cmp(1, Operator::Gt, -1),
        ));
        let mixed_cls = StaticClassification::for_predicates(vec![
            shifted,
            col0(big_mixed),
        ])
        .expect(
            "large non-homogeneous ColumnFormula should fall back to ColumnThresholds",
        );
        assert_eq!(mixed_cls.columns.len(), 1);
        let check = batch_of([
            i64_col(vec![Some(1), Some(32), Some(33), None]),
            i64_col(vec![Some(1), Some(2), Some(3), Some(4)]),
        ])?;
        assert_eq!(classify_masks(&mixed_cls, &check, 0..4)?, [2, 2, 0, 0]);
        Ok(())
    }

    #[test]
    fn boolean_threshold_search_and_all_of_vs_any_of_partition_filters() -> Result<()> {
        // Independent value (bit offset 3) and validity (bit offset 5) slices with set bits under NULLs.
        let batch = batch_of([
            Arc::new(BooleanArray::new(
                BooleanBuffer::from(vec![
                    false, true, false, true, false, true, false, true, true, false,
                    true, false,
                ])
                .slice(3, 9),
                Some(NullBuffer::new(
                    BooleanBuffer::from(vec![
                        true, false, true, true, false, true, true, false, true, false,
                        true, false, true, true,
                    ])
                    .slice(5, 9),
                )),
            )),
            Arc::new(BooleanArray::from(with_null(
                &[false, true, false],
                &[true, false, false, true, false],
            ))),
        ])?;

        let bool_eq = |col, v| {
            StaticRule::Literal(col, Operator::Eq, ScalarValue::Boolean(Some(v)))
        };
        let cls = classifier([bool_eq(0, true), bool_eq(0, false), bool_eq(1, true)]);
        assert_eq!(
            classify_masks(&cls, &batch, 1..8)?,
            [0b110, 0, 0b010, 0b100, 0b001, 0, 0b101]
        );

        let all_of = cls.partition_filter(0b101, &[]).expect("all-of");
        assert!(all_of.display_summary().starts_with("required_bool_cols=["));
        assert_eq!(all_of.referenced_columns(), vec![0, 1]);

        // Requiring `b0 == false` or disjunctive `any_of` stays on ClassifiedPartitionFilter.
        let false_f = cls.partition_filter(0b010, &[]).expect("false filter");
        assert!(false_f.display_summary().starts_with("packed_comparisons="));

        let any_of = cls
            .partition_filter(0, &anchor(0b101, Some(0)))
            .expect("any-of");
        assert!(any_of.display_summary().contains("any_of=0x5"));
        let b0_only = batch_of([
            Arc::new(BooleanArray::from(vec![true])),
            Arc::new(BooleanArray::from(vec![false])),
        ])?;
        let groups = filter_groups(&any_of, &b0_only, &[0])?;
        assert_eq!(groups[0] & any_of.required_mask(), any_of.required_mask());
        Ok(())
    }
}
