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

//! Ordered instructions charge each reached source, operator, guard and final result.
use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) enum Unary {
    Operator(VmUnaryOp, VmScalarType),
    Cast(VmScalarType),
    NullTest(bool),
}
#[derive(Debug, Clone, Copy)]
pub(super) enum Op {
    Read(u32),
    Unary(Unary),
    Binary(VmBinaryOp, VmScalarType),
    Guard { decisive: bool, resume: u32 },
    GuardNotNull { resume: u32 },
    Pop,
}

const _: () = assert!(size_of::<Op>() <= 8);

#[inline(always)]
fn load_primitive<const NO_NULLS: bool>(
    source: &Source,
    row: DirectRow<'_>,
    registers: &[u64],
    nav: NavigationReadView<'_>,
) -> Option<PrimitiveValue> {
    match source {
        Source::Const(v) => Some(*v),
        Source::MatchNumber => Some(PrimitiveValue::I64(
            checked_match_number(row.match_number).ok()?,
        )),
        Source::MatchSequenceNumber => Some(PrimitiveValue::I64(row.sequence)),
        Source::Column(col, ty) => {
            let w = if NO_NULLS {
                row.current?.read_word_non_null(*col, false)?
            } else {
                match row.current?.read_word_checked(*col, false)? {
                    Some(w) => w,
                    None => return Some(PrimitiveValue::Null),
                }
            };
            PrimitiveValue::word(w, *ty).ok()
        }
        Source::ColumnAsF64(col) => {
            let bits = if NO_NULLS {
                row.current?.read_word_non_null(*col, true)?
            } else {
                match row.current?.read_word_checked(*col, true)? {
                    Some(w) => w,
                    None => return Some(PrimitiveValue::Null),
                }
            };
            Some(PrimitiveValue::F64(f64::from_bits(bits)))
        }
        Source::Managed(_, cell, ty) => {
            if cell.has_no_nonnull_rows(registers) {
                return Some(PrimitiveValue::Null);
            }
            match cell.source() {
                BoundStateSource::Register { slot } => {
                    PrimitiveValue::word(registers[slot.index()], *ty).ok()
                }
                BoundStateSource::Avg {
                    sum_slot,
                    count_slot,
                } => Some(
                    register_average(
                        registers[sum_slot.index()],
                        registers[count_slot.index()],
                    )
                    .map_or(PrimitiveValue::Null, PrimitiveValue::F64),
                ),
                BoundStateSource::CandidateStart { column } => {
                    // `NO_NULLS` applies only to the current batch, never to an
                    // earlier candidate-start batch that may contain nulls.
                    match row
                        .candidate_start?
                        .read_word_checked(column.index(), false)?
                    {
                        Some(w) => PrimitiveValue::word(w, *ty).ok(),
                        None => Some(PrimitiveValue::Null),
                    }
                }
                BoundStateSource::Navigation(read) => {
                    match nav.resolved::<1>(read.location) {
                        NavigationDatum::Value([word]) => {
                            PrimitiveValue::word(word, *ty).ok()
                        }
                        NavigationDatum::Null => Some(PrimitiveValue::Null),
                        NavigationDatum::Missing => read.default_value.as_ref().map_or(
                            Some(PrimitiveValue::Null),
                            PrimitiveValue::from_scalar,
                        ),
                    }
                }
                _ => None,
            }
        }
        Source::ManagedAsF64(_, cell, VmScalarType::Decimal128 { scale, .. }) => {
            if cell.has_no_nonnull_rows(registers) {
                return Some(PrimitiveValue::Null);
            }
            let bits = match cell.source() {
                BoundStateSource::RegisterD128 { slot } => {
                    let raw = i128_from_words(
                        registers[slot.index()],
                        registers[slot.index() + 1],
                    );
                    decode_decimal128_to_f64_bits(raw, *scale)
                }
                BoundStateSource::CandidateStart { column } => {
                    match row
                        .candidate_start?
                        .read_word_checked(column.index(), true)?
                    {
                        Some(w) => w,
                        None => return Some(PrimitiveValue::Null),
                    }
                }
                BoundStateSource::Navigation(read) => {
                    match nav.resolved::<2>(read.location) {
                        NavigationDatum::Value([lo, hi]) => {
                            decode_decimal128_to_f64_bits(i128_from_words(lo, hi), *scale)
                        }
                        NavigationDatum::Null => return Some(PrimitiveValue::Null),
                        NavigationDatum::Missing => match read.default_value.as_ref() {
                            None => return Some(PrimitiveValue::Null),
                            Some(v) if v.is_null() => return Some(PrimitiveValue::Null),
                            Some(ScalarValue::Decimal128(Some(raw), _, s)) => {
                                decode_decimal128_to_f64_bits(*raw, *s)
                            }
                            _ => return None,
                        },
                    }
                }
                _ => return None,
            };
            Some(PrimitiveValue::F64(f64::from_bits(bits)))
        }
        Source::ManagedAsF64(..) | Source::Literal(_) => None,
    }
}

macro_rules! eval_ops {
    ($self:expr, $val:ident, $stack:expr, $track:expr, $stats:expr, $load:expr, $invalid:expr) => {{
        let mut stack = $stack;
        let mut sp = 0usize;
        let mut pc = 0usize;
        let ops: &[Op] = &$self.ops;
        let sources: &[Source] = &$self.sources;
        while pc < ops.len() {
            if $track {
                $stats.visit_op();
            }
            let op = ops[pc];
            pc += 1;
            match op {
                Op::Read(idx) => {
                    stack[sp] = ($load)(&sources[idx as usize])?;
                    sp += 1;
                }
                Op::Unary(op) => {
                    sp -= 1;
                    let v = stack[sp];
                    stack[sp] = match op {
                        Unary::NullTest(null) => {
                            $val::Bool(matches!(v, $val::Null) == null)
                        }
                        Unary::Cast(target) => v.cast(target)?,
                        Unary::Operator(VmUnaryOp::Not, _) => {
                            $val::truth(v.boolean()?.not())
                        }
                        Unary::Operator(op, ty) => v.unary(op, ty)?,
                    };
                    sp += 1;
                }
                Op::Binary(op, ty) => {
                    sp -= 2;
                    stack[sp] = stack[sp].binary(op, ty, stack[sp + 1])?;
                    sp += 1;
                }
                Op::Guard { decisive, resume } => {
                    let target = if decisive {
                        VmTriBool::True
                    } else {
                        VmTriBool::False
                    };
                    if stack[sp - 1].boolean()? == target {
                        pc = resume as usize;
                        #[cfg(test)]
                        if $track {
                            if decisive {
                                $stats.or_short_circuits += 1;
                            } else {
                                $stats.and_short_circuits += 1;
                            }
                        }
                    }
                }
                Op::GuardNotNull { resume } => {
                    if !matches!(stack[sp - 1], $val::Null) {
                        pc = resume as usize;
                    }
                }
                Op::Pop => sp -= 1,
            }
        }
        if $track {
            $stats.visit_op();
        }
        if sp == 0 {
            return Err($invalid);
        }
        stack[sp - 1].boolean()
    }};
}

impl BoundPredicate {
    pub(super) fn evaluate<'a>(
        &'a self,
        load: impl FnMut(&'a Source) -> Result<Value<'a>, VmError>,
        stats: &mut VmIrEvalStats,
    ) -> Result<VmTriBool, VmError> {
        self.evaluate_value::<true, 64>(load, stats)
    }

    #[inline]
    fn evaluate_value<'a, const TRACK_STATS: bool, const STACK: usize>(
        &'a self,
        mut load: impl FnMut(&'a Source) -> Result<Value<'a>, VmError>,
        stats: &mut VmIrEvalStats,
    ) -> Result<VmTriBool, VmError> {
        eval_ops!(
            self,
            Value,
            [Value::Null; STACK],
            TRACK_STATS,
            stats,
            load,
            VmError::InvalidSource
        )
    }

    #[inline]
    fn evaluate_primitive<const NO_NULLS: bool>(
        &self,
        row: DirectRow<'_>,
        registers: &[u64],
        nav: NavigationReadView<'_>,
    ) -> Result<VmTriBool, PrimitiveError> {
        let mut stats = VmIrEvalStats::default();
        eval_ops!(
            self,
            PrimitiveValue,
            [PrimitiveValue::Null; 8],
            false,
            stats,
            |s| load_primitive::<NO_NULLS>(s, row, registers, nav)
                .ok_or(PrimitiveError::TypeMismatch),
            PrimitiveError::TypeMismatch
        )
    }

    #[inline]
    pub(crate) fn evaluate_direct_row<const NO_NULLS: bool>(
        &self,
        row: DirectRow<'_>,
        registers: &[u64],
        nav: NavigationReadView<'_>,
    ) -> Option<bool> {
        if !self.has_direct_readers() {
            return None;
        }
        if self.primitive_direct {
            return self
                .evaluate_primitive::<NO_NULLS>(row, registers, nav)
                .ok()
                .map(|v| v == VmTriBool::True);
        }
        self.evaluate_direct_row_value(row, registers, nav)
    }

    #[inline(never)]
    fn evaluate_direct_row_value(
        &self,
        row: DirectRow<'_>,
        registers: &[u64],
        nav: NavigationReadView<'_>,
    ) -> Option<bool> {
        let inputs = Inputs {
            row,
            registers,
            nav,
            candidate: None,
            batch: None,
            aggregates: &[],
            symbols: &[],
        };
        let mut stats = VmIrEvalStats::default();
        let result = if self.max_stack <= 8 {
            self.evaluate_value::<false, 8>(|s| inputs.load(s), &mut stats)
        } else {
            self.evaluate_value::<false, 64>(|s| inputs.load(s), &mut stats)
        };
        result.ok().map(|v| v == VmTriBool::True)
    }
}
pub(crate) fn evaluate_bound_predicate(
    engine: &AggregateEngine<'_, '_>,
    registers: &[u64],
    nav: NavigationReadView<'_>,
    predicate: &BoundPredicate,
) -> VmIrEvalOutcome {
    let inputs = Inputs {
        row: DirectRow {
            current: engine.bound_row,
            candidate_start: engine.bound_candidate_start(),
            sequence: engine.state.evaluation.current_match_sequence_number,
            match_number: engine.next_match_number,
        },
        registers,
        nav,
        candidate: Some(engine.candidate_input()),
        batch: engine
            .cached_batch_location
            .map(|(batch, row)| (engine.input_buffer.batch(batch), row)),
        aggregates: &engine.state.scratch.scratch_agg_results,
        symbols: engine.matcher.automaton().id_to_symbol(),
    };
    let mut stats = VmIrEvalStats::default();
    let result = predicate.evaluate(|s| inputs.load(s), &mut stats);
    VmIrEvalOutcome::new(result, stats)
}
