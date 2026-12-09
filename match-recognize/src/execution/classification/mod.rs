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

//! Post-sort comparison results shared by residual predicates and Lane membership.

use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;
mod navigation;
mod packed;
pub(crate) use navigation::{
    NavigationInput, Neighbor, OffsetColumns, OffsetExpression, StaticAtom,
    StaticFormula, StaticRule, fill_offset_default, is_strict_comparison,
};
#[cfg(feature = "proto")]
pub(crate) use packed::ClassifiedPartitionFilter;
#[cfg(test)]
pub(crate) use packed::ClassifiedRowsProbe;
pub(crate) use packed::{ColumnPredicate, StaticClassification};
/// Maximum rows per packed classification pass.
pub(crate) const PACKED_CLASSIFY_CHUNK_ROWS: usize = 512;
const PACKED_CLASSIFY_WORK_BUDGET: usize = 2048;
use crate::execution::storage::history_buffer::SharedHistoryBuffer;
use crate::execution::stream::ordered_input::PhysicalInput;
use crate::nfa::{CompiledAutomaton, MAX_REQUIRED_ANCHORS, RequiredAnchor};
use arrayvec::ArrayVec;
use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, BooleanBufferBuilder, UInt64Array,
};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::MemoryReservation;
use std::sync::Arc;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "proto", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum PredicateValidity {
    #[default]
    NonNull,
    /// The comparison inherits the raw operand's validity buffer.
    Column(usize),
    /// A compound predicate's NULL result has its own classifier bit.
    NullBit(u64),
}

#[derive(Debug, Default, Clone)]
#[cfg_attr(
    feature = "proto",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub(crate) struct ClassifiedPredicate {
    pub(crate) bit: u64,
    pub(crate) passthrough: bool,
    pub(crate) output: usize,
    pub(crate) validity: PredicateValidity,
    pub(crate) symbols: u64,
    pub(crate) and_guards: u64,
}

#[derive(Debug)]
pub(crate) struct DemandedPredicate {
    pub(crate) classifier: Arc<StaticClassification>,
    pub(crate) symbol: crate::core::SymbolId,
    pub(crate) output: usize,
}

#[derive(Debug)]
pub(crate) struct MatchAwareClassification {
    pub(crate) demanded: Vec<DemandedPredicate>,
    pub(crate) offsets_only_demanded: bool,
    pub(crate) classifier: Arc<StaticClassification>,
    pub(crate) predicates: Vec<ClassifiedPredicate>,
    pub(crate) eager: u64,
    pub(crate) lane_column: Option<usize>,
    pub(crate) required: u64,
}

/// Necessary eligibility predicates, expressed in the post-sort Lane word layout.
#[derive(Debug)]
pub(crate) struct PackedAnchors {
    pub(crate) column: usize,
    pub(crate) clauses: ArrayVec<RequiredAnchor, MAX_REQUIRED_ANCHORS>,
    pub(crate) start_mask: u64,
    pub(crate) bounded_jump: bool,
}

impl PackedAnchors {
    pub(crate) fn bind(
        classification: &MatchAwareClassification,
        automaton: &CompiledAutomaton,
    ) -> Option<Self> {
        let column = classification.lane_column?;
        if automaton.min_match_rows() == 0
            || automaton.has_mandatory_start_anchor_prefix()
        {
            return None;
        }
        let guards = classification
            .predicates
            .iter()
            .fold(0, |bits, pred| bits | pred.symbols | pred.and_guards);
        let clauses = Self::translate(automaton.required_anchors(), guards);
        if clauses.is_empty() {
            return None;
        }
        // Stateful starts can remain eager in every word. That is still a
        // useful density estimate; only the selected anchor disproves starts.
        let start_mask = automaton
            .required_anchors()
            .iter()
            .find(|c| c.max_before == Some(0) && c.mask >> 63 == 0)
            .map_or(0, |c| c.mask << 1);
        let bounded_jump = start_mask != 0
            && clauses
                .iter()
                .any(|c| c.max_before.is_some() && c.mask != start_mask);
        Some(Self {
            column,
            clauses,
            start_mask,
            bounded_jump,
        })
    }

    fn translate(
        clauses: &[RequiredAnchor],
        guards: u64,
    ) -> ArrayVec<RequiredAnchor, MAX_REQUIRED_ANCHORS> {
        // NFA symbol 1 occupies bit 0. Lane reserves bit 0, leaving only
        // 63 representable symbols. Every arm of a disjunction must be guarded.
        clauses
            .iter()
            .filter_map(|c| {
                let mask = c.mask << 1;
                (mask >> 1 == c.mask && mask & !guards == 0)
                    .then_some(RequiredAnchor { mask, ..*c })
            })
            .collect()
    }
}

fn classify_chunk(
    classifier: &StaticClassification,
    history: &SharedHistoryBuffer,
    batch: &RecordBatch,
    start: usize,
    masks: &mut [u64],
    admission: &MemoryReservation,
    navigation: Option<(usize, NavigationInput<'_>)>,
) -> Result<()> {
    classifier.classify(batch, start, masks)?;
    if let Some(nav) = &classifier.navigation {
        masks.iter_mut().for_each(|word| *word |= nav.always);
        if let Some((base, context)) = navigation.filter(|_| nav.needs_neighbors()) {
            nav.classify(history, context, (base, batch), start, masks, admission)?;
        } else {
            nav.classify_current(batch, start, masks)?;
        }
    }
    Ok(())
}

fn symbol_bit(symbol: crate::core::SymbolId) -> Option<u64> {
    u32::try_from(symbol.index())
        .ok()
        .and_then(|s| 1u64.checked_shl(s))
}

impl MatchAwareClassification {
    pub(crate) fn partition_filter(
        &self,
        anchors: &[RequiredAnchor],
    ) -> Option<Arc<dyn datafusion_hash_grouped_order::PartitionMaskExtractor>> {
        let translated: Vec<_> = anchors
            .iter()
            .filter_map(|anchor| {
                let mut symbols = anchor.mask;
                let mut mask = 0;
                while symbols != 0 {
                    let id = symbols.trailing_zeros() + 1;
                    let bit = 1u64.checked_shl(id)?;
                    // Any necessary precheck suffices for an arm; every arm of the
                    // disjunction must have a guard before the clause can prune.
                    let predicate = self
                        .predicates
                        .iter()
                        .find(|p| (p.symbols | p.and_guards) & bit != 0)?;
                    mask |= predicate.bit;
                    symbols &= symbols - 1;
                }
                Some(RequiredAnchor { mask, ..*anchor })
            })
            .collect();
        self.classifier.partition_filter(self.required, &translated)
    }

    pub(crate) fn cached_demand(
        &self,
        batch: &RecordBatch,
        row: usize,
        symbol: crate::core::SymbolId,
    ) -> Option<bool> {
        let column = self.demanded.iter().find(|p| p.symbol == symbol)?.output;
        let array = batch.column(column).as_boolean();
        array.is_valid(row).then(|| array.value(row))
    }

    pub(crate) fn clean_demanded_symbols(&self, batch: &RecordBatch) -> u64 {
        self.demanded
            .iter()
            .filter(|p| batch.column(p.output).null_count() == 0)
            .filter_map(|p| symbol_bit(p.symbol))
            .fold(0, |mask, bit| mask | bit)
    }

    pub(crate) fn needs_neighbors(&self) -> bool {
        std::iter::once(&self.classifier)
            .chain(self.demanded.iter().map(|p| &p.classifier))
            .any(|c| c.navigation.as_ref().is_some_and(|n| n.needs_neighbors()))
    }

    /// Prepare private fields at admission for raw comparisons, or after the
    /// complete neighboring window is readable when the classifier needs it.
    pub(crate) async fn prepare(
        &self,
        batch: &RecordBatch,
        input: &mut PhysicalInput,
        admission: &MemoryReservation,
        navigation: Option<(usize, NavigationInput<'_>)>,
    ) -> Result<Vec<(usize, ArrayRef)>> {
        let rows = batch.num_rows();
        let mut buffers = self
            .predicates
            .iter()
            .map(|p| {
                (!p.passthrough).then(|| {
                    (
                        BooleanBufferBuilder::new(rows),
                        matches!(p.validity, PredicateValidity::NullBit(_))
                            .then(|| BooleanBufferBuilder::new(rows)),
                    )
                })
            })
            .collect::<Vec<_>>();
        let has_lane = self.lane_column.is_some();
        let mut lanes = Vec::<u64>::new();
        if has_lane {
            lanes
                .try_reserve_exact(rows)
                .map_err(|e| DataFusionError::ResourcesExhausted(e.to_string()))?;
        }
        if !self.predicates.is_empty() || has_lane {
            let mut start = 0;
            let units = self
                .classifier
                .work_per_row
                .max(self.predicates.len())
                .max(1);
            let chunk_rows = (PACKED_CLASSIFY_WORK_BUDGET / units)
                .clamp(1, PACKED_CLASSIFY_CHUNK_ROWS);
            let mut words = [0u64; PACKED_CLASSIFY_CHUNK_ROWS];
            input
                .chunks(|ordered, work| {
                    let len = (rows - start).min(chunk_rows);
                    let masks = &mut words[..len];
                    if !self.predicates.is_empty() {
                        masks.fill(0);
                        classify_chunk(
                            &self.classifier,
                            &ordered.history,
                            batch,
                            start,
                            masks,
                            admission,
                            navigation,
                        )?;
                    }
                    if has_lane {
                        lanes.resize(start + len, self.eager);
                    }
                    for (predicate, buffer) in self.predicates.iter().zip(&mut buffers) {
                        if buffer.is_none() && predicate.and_guards == 0 {
                            if has_lane {
                                let bit = predicate.bit;
                                let symbols = predicate.symbols;
                                for (lane, &mask) in
                                    lanes[start..start + len].iter_mut().zip(masks.iter())
                                {
                                    let hit = ((mask & bit) != 0) as u64;
                                    *lane |= symbols & hit.wrapping_neg();
                                }
                            }
                            continue;
                        }
                        for (word_idx, mask_word) in masks.chunks(64).enumerate() {
                            let sub_start = start + word_idx * 64;
                            let sub_len = mask_word.len();
                            let valid = match predicate.validity {
                                PredicateValidity::NonNull => u64::MAX,
                                PredicateValidity::Column(column) => batch
                                    .column(column)
                                    .nulls()
                                    .map_or(u64::MAX, |nulls| {
                                        // Each sub-slice is at most one word. Arrow handles its bit offset.
                                        nulls
                                            .buffer()
                                            .bit_chunks(
                                                nulls.offset() + sub_start,
                                                sub_len,
                                            )
                                            .iter_padded()
                                            .next()
                                            .unwrap_or_default()
                                    }),
                                PredicateValidity::NullBit(bit) => mask_word
                                    .iter()
                                    .enumerate()
                                    .fold(0, |word, (i, mask)| {
                                        word | (u64::from(mask & bit == 0) << i)
                                    }),
                            };
                            let mut values = 0;
                            for (i, &mask) in mask_word.iter().enumerate() {
                                let matches = mask & predicate.bit != 0;
                                values |= u64::from(matches) << i;
                                if has_lane {
                                    let lane = &mut lanes[sub_start + i];
                                    if matches {
                                        *lane |= predicate.symbols;
                                    } else if valid & (1 << i) != 0 {
                                        // UNKNOWN AND <fallible candidate> still reaches the candidate.
                                        *lane &= !predicate.and_guards;
                                    }
                                }
                            }
                            if let Some((bits, validity)) = buffer {
                                bits.append_word(values, sub_len);
                                if let Some(validity) = validity {
                                    validity.append_word(valid, sub_len);
                                }
                            }
                        }
                    }
                    start += len;
                    work(len * units)?;
                    Ok((start == rows).then_some(()))
                })
                .await?;
        }
        let mut replacements = Vec::new();
        for (predicate, buffer) in self.predicates.iter().zip(buffers) {
            let Some((mut values, validity)) = buffer else {
                continue;
            };
            let nulls = match predicate.validity {
                PredicateValidity::Column(index) => batch.column(index).nulls().cloned(),
                _ => validity
                    .map(|mut valid| NullBuffer::new(valid.finish()))
                    .filter(|n| n.null_count() != 0),
            };
            let array = Arc::new(BooleanArray::new(values.finish(), nulls)) as ArrayRef;
            replacements.push((predicate.output, array));
        }
        for predicate in &self.demanded {
            let lane_bit = has_lane.then(|| symbol_bit(predicate.symbol)).flatten();
            let mut values = BooleanBufferBuilder::new(rows);
            let mut valid = BooleanBufferBuilder::new(rows);
            let mut at = 0;
            input
                .chunks(|ordered, work| {
                    let len = (rows - at).min(COARSE_WORK_BATCH_SIZE);
                    let mut words = [0; COARSE_WORK_BATCH_SIZE];
                    let masks = &mut words[..len];
                    let result = classify_chunk(
                        &predicate.classifier,
                        &ordered.history,
                        batch,
                        at,
                        masks,
                        admission,
                        navigation,
                    );
                    // A failed private chunk is unavailable, not FALSE. The original
                    // predicate remains authoritative when a candidate reaches it.
                    let clean = match result {
                        Ok(()) => true,
                        Err(error @ DataFusionError::ResourcesExhausted(_)) => {
                            return Err(error);
                        }
                        Err(_) => false,
                    };
                    for (i, &mask) in masks.iter().enumerate() {
                        let accepted = mask & 1 != 0;
                        values.append(accepted);
                        valid.append(clean);
                        if clean && let Some(bit) = lane_bit {
                            if accepted {
                                lanes[at + i] |= bit;
                            } else {
                                lanes[at + i] &= !bit;
                            }
                        }
                    }
                    at += len;
                    work(len * predicate.classifier.work_per_row.max(1))?;
                    Ok((at == rows).then_some(()))
                })
                .await?;
            let nulls =
                Some(NullBuffer::new(valid.finish())).filter(|n| n.null_count() != 0);
            replacements.push((
                predicate.output,
                Arc::new(BooleanArray::new(values.finish(), nulls)),
            ));
        }
        if let Some(index) = self.lane_column {
            replacements.push((index, Arc::new(UInt64Array::from(lanes))));
        }
        // Admit the finished arrays before publishing them under the input lease.
        for (_, array) in &replacements {
            admission.try_grow(array.get_array_memory_size())?;
        }
        Ok(replacements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_anchor_requires_every_disjunct_in_the_lane_word() {
        let clause = |mask| RequiredAnchor {
            mask,
            min_before: 1,
            max_before: Some(4),
        };
        let retained = PackedAnchors::translate(
            &[clause(1), clause(3), clause(5), clause(1 << 63)],
            0b110,
        );
        assert_eq!(retained.as_slice(), &[clause(2), clause(6)]);
    }
    #[test]
    fn partition_anchors_translate_shared_and_reordered_predicate_bits() -> Result<()> {
        use datafusion::arrow::array::Int32Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::common::ScalarValue;
        use datafusion::logical_expr::Operator;
        let class = MatchAwareClassification {
            demanded: Vec::new(),
            offsets_only_demanded: false,
            classifier: Arc::new(
                StaticClassification::for_predicates(vec![
                    StaticRule::Literal(0, Operator::Eq, ScalarValue::Int32(Some(2))),
                    StaticRule::Constant(false), // A separate NULL bit shifts the next predicate.
                    StaticRule::Literal(0, Operator::Eq, ScalarValue::Int32(Some(1))),
                ])
                .unwrap(),
            ),
            predicates: vec![
                ClassifiedPredicate {
                    bit: 1,
                    symbols: 4,
                    ..Default::default()
                },
                ClassifiedPredicate {
                    bit: 4,
                    symbols: 2,
                    ..Default::default()
                },
            ],
            eager: 0,
            lane_column: None,
            required: 0,
        };
        let anchor = RequiredAnchor {
            mask: 3,
            min_before: 0,
            max_before: Some(0),
        };
        let filter = class.partition_filter(&[anchor]).unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 0, 2]))],
        )?;
        let mut presence = [0; 3];
        filter.accumulate_batch(&batch, &[0, 1, 2], &mut presence)?;
        assert_eq!(filter.required_mask(), 5);
        assert_eq!(presence, [5, 0, 5]);
        assert!(
            class
                .partition_filter(&[RequiredAnchor { mask: 5, ..anchor }])
                .is_none(),
            "an unclassified alternative cannot prove absence"
        );
        Ok(())
    }

    #[tokio::test]
    async fn prepare_packs_multi_word_chunks_across_nulls_and_and_guards() -> Result<()> {
        use crate::execution::common::memory::new_unbounded_state_memory;
        use crate::execution::common::scheduling::SliceControl;
        use crate::execution::storage::buffer::PartitionedBuffer;
        use crate::execution::stream::ordered_input::OrderedInput;
        use datafusion::arrow::array::Int32Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::common::ScalarValue;
        use datafusion::logical_expr::Operator;
        use std::num::NonZeroUsize;

        // 200 rows > 64 exercises multi-word packing inside a single 512-row chunk,
        // including a non-zero sliced null-buffer offset.
        let raw_values: Vec<Option<i32>> = (0..213)
            .map(|i| match i % 5 {
                0 => None,
                1 => Some(10),
                2 => Some(20),
                3 => Some(30),
                _ => Some(40),
            })
            .collect();
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, true)]));
        let full = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(raw_values)) as ArrayRef],
        )?;
        let batch = full.slice(13, 200);

        let class = MatchAwareClassification {
            demanded: Vec::new(),
            offsets_only_demanded: false,
            classifier: Arc::new(
                StaticClassification::for_predicates(vec![
                    // bit 1: v >= 30 (passthrough lane-only fast path)
                    StaticRule::Literal(0, Operator::GtEq, ScalarValue::Int32(Some(30))),
                    // bit 2: v == 20 (buffered with Column(0) nulls + and_guards)
                    StaticRule::Literal(0, Operator::Eq, ScalarValue::Int32(Some(20))),
                    // bit 4: v == 10 (buffered with NullBit(8))
                    StaticRule::Literal(0, Operator::Eq, ScalarValue::Int32(Some(10))),
                    // bit 8: synthetic NULL bit when v == 40
                    StaticRule::Literal(0, Operator::Eq, ScalarValue::Int32(Some(40))),
                ])
                .unwrap(),
            ),
            predicates: vec![
                ClassifiedPredicate {
                    bit: 1,
                    passthrough: true,
                    output: 1,
                    validity: PredicateValidity::NonNull,
                    symbols: 0b0010,
                    and_guards: 0,
                },
                ClassifiedPredicate {
                    bit: 2,
                    passthrough: false,
                    output: 2,
                    validity: PredicateValidity::Column(0),
                    symbols: 0b0100,
                    and_guards: 0b1000,
                },
                ClassifiedPredicate {
                    bit: 4,
                    passthrough: false,
                    output: 3,
                    validity: PredicateValidity::NullBit(8),
                    symbols: 0b1_0000,
                    and_guards: 0,
                },
            ],
            eager: 0b1000,
            lane_column: Some(4),
            required: 0,
        };

        let state = new_unbounded_state_memory();
        let history = SharedHistoryBuffer::new(Arc::clone(&schema), state.new_empty());
        let mut input = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(Arc::clone(&schema), vec![], 1),
                history,
            },
            Default::default(),
            SliceControl::for_test_budget(NonZeroUsize::MAX),
            state.new_empty(),
            None,
        );
        let admission = state.new_empty();
        let replacements = class.prepare(&batch, &mut input, &admission, None).await?;
        let col2 = replacements
            .iter()
            .find(|(idx, _)| *idx == 2)
            .unwrap()
            .1
            .as_boolean();
        let col3 = replacements
            .iter()
            .find(|(idx, _)| *idx == 3)
            .unwrap()
            .1
            .as_boolean();
        let lanes = replacements
            .iter()
            .find(|(idx, _)| *idx == 4)
            .unwrap()
            .1
            .as_primitive::<datafusion::arrow::datatypes::UInt64Type>();

        let vals = batch
            .column(0)
            .as_primitive::<datafusion::arrow::datatypes::Int32Type>();
        for row in 0..200 {
            let v = vals.is_valid(row).then(|| vals.value(row));
            assert_eq!(
                col2.is_valid(row).then(|| col2.value(row)),
                v.map(|x| x == 20),
                "col2 row {row}"
            );
            assert_eq!(
                col3.is_valid(row).then(|| col3.value(row)),
                if v == Some(40) {
                    None
                } else {
                    Some(v == Some(10))
                },
                "col3 row {row}"
            );
            let mut expected_lane = 0b1000u64;
            if v.is_some_and(|x| x >= 30) {
                expected_lane |= 0b0010;
            }
            if v == Some(20) {
                expected_lane |= 0b0100;
            } else if v.is_some() {
                // Non-NULL FALSE clears the AND guard; NULL preserves it.
                expected_lane &= !0b1000;
            }
            if v == Some(10) {
                expected_lane |= 0b1_0000;
            }
            assert_eq!(lanes.value(row), expected_lane, "lane row {row} (v={v:?})");
        }
        Ok(())
    }

    #[tokio::test]
    async fn prepare_demanded_only_skips_empty_predicates_and_elides_clean_nulls()
    -> Result<()> {
        use crate::execution::{
            common::{memory::new_unbounded_state_memory, scheduling::SliceControl},
            storage::buffer::PartitionedBuffer,
            stream::ordered_input::OrderedInput,
        };
        use datafusion::arrow::array::Int64Array;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
        use datafusion::{common::ScalarValue, logical_expr::Operator};

        // 70 rows span two 64-row demanded chunks; chunk 1 hits divide-by-zero at row 66.
        const ROWS: usize = 70;
        let arr = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
        let den = (0..ROWS).map(|i| if i == 66 { 0 } else { 2 }).collect();
        let batch = RecordBatch::try_from_iter_with_nullable([
            ("num", arr((0..ROWS as i64).collect()), false),
            ("den", arr(den), false),
        ])?;
        let schema = batch.schema();
        let classify =
            |r| Arc::new(StaticClassification::for_predicates(vec![r]).unwrap());
        let c0 = Arc::new(Column::new("num", 0));
        let c1 = Arc::new(Column::new("den", 1));
        let l10 = Arc::new(Literal::new(ScalarValue::Int64(Some(10))));
        let leaves = [0, 1].map(|column| Neighbor {
            column,
            shift: 0,
            default: None,
        });
        let demanded = [(Operator::Minus, 1, 2), (Operator::Divide, 2, 3)]
            .map(|(op, sym, output)| {
                let lhs = Arc::new(BinaryExpr::new(c0.clone(), op, c1.clone()));
                let pred = Arc::new(BinaryExpr::new(lhs, Operator::Gt, l10.clone()));
                let expr =
                    OffsetExpression::try_new(pred, leaves.to_vec(), schema.clone());
                DemandedPredicate {
                    classifier: classify(StaticRule::Expr(expr.unwrap())),
                    symbol: crate::core::SymbolId::try_new(sym, 3).unwrap(),
                    output,
                }
            })
            .into();
        let class = MatchAwareClassification {
            demanded,
            offsets_only_demanded: false,
            classifier: classify(StaticRule::Constant(false)),
            predicates: Vec::new(),
            eager: 0b1101,
            lane_column: Some(4),
            required: 0,
        };
        assert!(!class.needs_neighbors());

        let state = new_unbounded_state_memory();
        let mut input = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(schema.clone(), vec![], 1),
                history: SharedHistoryBuffer::new(schema, state.new_empty()),
            },
            Default::default(),
            SliceControl::for_test_budget(std::num::NonZeroUsize::MAX),
            state.new_empty(),
            None,
        );
        // Empty history with navigation context verifies row-local demanded paths stay on `classify_current`.
        let all_rows = 0..ROWS;
        let nav = NavigationInput {
            origin: 0,
            ranges: std::slice::from_ref(&all_rows),
            first_start: 0,
            last_end: ROWS,
        };
        let out = class
            .prepare(&batch, &mut input, &state.new_empty(), Some((0, nav)))
            .await?;
        let [(2, c), (3, f), (4, l)] = out.as_slice() else {
            panic!()
        };
        let (clean, fallible) = (c.as_boolean(), f.as_boolean());
        let lanes = l.as_any().downcast_ref::<UInt64Array>().unwrap();

        assert!(clean.nulls().is_none() && fallible.nulls().is_some());
        assert_eq!(fallible.null_count(), ROWS - COARSE_WORK_BATCH_SIZE);
        for r in 0..ROWS {
            let ok = (r as i64 - if r == 66 { 0 } else { 2 }) > 10;
            let div = (r < COARSE_WORK_BATCH_SIZE).then_some((r as i64 / 2) > 10);
            let lane =
                (0b1101 | u64::from(ok) << 1) & !(u64::from(div == Some(false)) << 2);
            let f_val = fallible.is_valid(r).then(|| fallible.value(r));
            assert_eq!(
                (clean.value(r), f_val, lanes.value(r)),
                (ok, div, lane),
                "{r}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn prepare_and_clean_demanded_symbols_skip_bitmask_shift_for_symbol_64()
    -> Result<()> {
        use crate::execution::{
            common::{memory::new_unbounded_state_memory, scheduling::SliceControl},
            storage::buffer::PartitionedBuffer,
            stream::ordered_input::OrderedInput,
        };
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::UInt64Type;
        use datafusion::{common::ScalarValue, logical_expr::Operator};

        let batch = RecordBatch::try_from_iter_with_nullable([
            (
                "v",
                Arc::new(Int64Array::from(vec![5, 20])) as ArrayRef,
                false,
            ),
            (
                "d64",
                Arc::new(BooleanArray::from(vec![None::<bool>; 2])),
                true,
            ),
            ("lane", Arc::new(UInt64Array::from(vec![0u64; 2])), false),
        ])?;
        let schema = batch.schema();
        let sym64 = crate::core::SymbolId::try_new(64, 65).unwrap();
        let classify =
            |r| Arc::new(StaticClassification::for_predicates(vec![r]).unwrap());
        let class = MatchAwareClassification {
            demanded: vec![DemandedPredicate {
                classifier: classify(StaticRule::Literal(
                    0,
                    Operator::Gt,
                    ScalarValue::Int64(Some(10)),
                )),
                symbol: sym64,
                output: 1,
            }],
            offsets_only_demanded: false,
            classifier: classify(StaticRule::Constant(false)),
            predicates: Vec::new(),
            eager: 0b10,
            lane_column: Some(2),
            required: 0,
        };
        let state = new_unbounded_state_memory();
        let mut input = PhysicalInput::new(
            OrderedInput {
                buffer: PartitionedBuffer::new(schema.clone(), vec![], 1),
                history: SharedHistoryBuffer::new(schema.clone(), state.new_empty()),
            },
            Default::default(),
            SliceControl::for_test_budget(std::num::NonZeroUsize::MAX),
            state.new_empty(),
            None,
        );
        let out = class
            .prepare(&batch, &mut input, &state.new_empty(), None)
            .await?;
        let [(1, d64), (2, lane)] = out.as_slice() else {
            panic!("unexpected replacements: {out:?}");
        };
        let prepared = RecordBatch::try_new(
            schema,
            vec![batch.column(0).clone(), d64.clone(), lane.clone()],
        )?;
        assert_eq!(class.cached_demand(&prepared, 0, sym64), Some(false));
        assert_eq!(class.cached_demand(&prepared, 1, sym64), Some(true));
        assert_eq!(class.clean_demanded_symbols(&prepared), 0);
        assert_eq!(
            &lane.as_primitive::<UInt64Type>().values()[..],
            &[0b10, 0b10][..]
        );
        Ok(())
    }
}
