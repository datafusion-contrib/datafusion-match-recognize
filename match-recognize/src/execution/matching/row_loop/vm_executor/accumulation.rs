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

//! Executes a validated VM accumulation program.

use super::super::statistical_state::VarianceState;
use super::*;
use crate::core::AbsoluteRow;
use crate::core::vm::{i128_from_words, i128_to_words};
use crate::execution::common::progress::CoarseWorkCounter;
use crate::execution::matching::program::validated_vm::{
    BoundRegisterWriter, DecimalUpdate, ExecutableAccumulationProgram, NonNullTracker,
    RegisterUpdate, RetainedRowUpdate, WordUpdate,
};
use datafusion::arrow::array::{
    Array, BinaryArray, BinaryViewArray, FixedSizeBinaryArray, LargeBinaryArray,
    LargeStringArray, StringArray, StringViewArray,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::Result;

#[inline(always)]
fn read_register(reg_slice: &[u64], slot: RegisterId, offset: usize) -> u64 {
    reg_slice[slot.index() + offset]
}

#[inline(always)]
fn write_register(reg_slice: &mut [u64], slot: RegisterId, offset: usize, value: u64) {
    reg_slice[slot.index() + offset] = value;
}

#[inline(always)]
fn apply_variance_update(reg_slice: &mut [u64], state_slot: RegisterId, value: f64) {
    let mut state = VarianceState::from_registers(reg_slice, state_slot.index());
    state.update(value);
    write_register(reg_slice, state_slot, 0, state.mean.to_bits());
    write_register(reg_slice, state_slot, 1, state.m2.to_bits());
    write_register(reg_slice, state_slot, 2, state.count);
}

#[inline(always)]
fn select_float32_min_max_bits<const IS_MIN: bool>(
    current_raw: u64,
    value_raw: u64,
) -> u64 {
    let current_bits = current_raw as u32;
    let value_bits = value_raw as u32;
    let current = f32::from_bits(current_bits);
    let value = f32::from_bits(value_bits);
    let ordering = value.total_cmp(&current);
    let should_replace = if IS_MIN {
        ordering.is_lt()
    } else {
        ordering.is_gt()
    };
    u64::from(if should_replace {
        value_bits
    } else {
        current_bits
    })
}

#[inline(always)]
fn select_float64_min_max_bits<const IS_MIN: bool>(current: u64, value: u64) -> u64 {
    let ordering = f64::from_bits(value).total_cmp(&f64::from_bits(current));
    let replace = if IS_MIN {
        ordering.is_lt()
    } else {
        ordering.is_gt()
    };
    if replace { value } else { current }
}

#[inline(always)]
fn apply_word(kernel: WordUpdate, registers: &mut [u64], slot: RegisterId, value: u64) {
    let current = read_register(registers, slot, 0);
    let updated = match kernel {
        WordUpdate::Add => current.wrapping_add(value),
        WordUpdate::AddF64 => (f64::from_bits(current) + f64::from_bits(value)).to_bits(),
        WordUpdate::Min => (current as i64).min(value as i64) as u64,
        WordUpdate::Max => (current as i64).max(value as i64) as u64,
        WordUpdate::MinU64 => current.min(value),
        WordUpdate::MaxU64 => current.max(value),
        WordUpdate::MinF32 => select_float32_min_max_bits::<true>(current, value),
        WordUpdate::MaxF32 => select_float32_min_max_bits::<false>(current, value),
        WordUpdate::MinF64 => select_float64_min_max_bits::<true>(current, value),
        WordUpdate::MaxF64 => select_float64_min_max_bits::<false>(current, value),
        WordUpdate::BoolAnd => current & value,
        WordUpdate::BoolOr => current | value,
        WordUpdate::UpdateVariance => {
            apply_variance_update(registers, slot, f64::from_bits(value));
            return;
        }
    };
    write_register(registers, slot, 0, updated);
}

#[inline(always)]
fn increment_register(registers: &mut [u64], slot: RegisterId) {
    let count = read_register(registers, slot, 0).wrapping_add(1);
    write_register(registers, slot, 0, count);
}

#[inline(always)]
fn update_nonnull_tracker(registers: &mut [u64], tracker: NonNullTracker) {
    match tracker {
        NonNullTracker::Presence(slot) => write_register(registers, slot, 0, 1),
        NonNullTracker::Count(slot) => increment_register(registers, slot),
    }
}

#[inline(always)]
fn apply_decimal(
    kernel: DecimalUpdate,
    registers: &mut [u64],
    slot: RegisterId,
    (low, high): (u64, u64),
) {
    let current = i128_from_words(
        read_register(registers, slot, 0),
        read_register(registers, slot, 1),
    );
    let value = i128_from_words(low, high);
    let updated = match kernel {
        DecimalUpdate::Add => current.wrapping_add(value),
        DecimalUpdate::Min => current.min(value),
        DecimalUpdate::Max => current.max(value),
    };
    let (low, high) = i128_to_words(updated);
    write_register(registers, slot, 0, low);
    write_register(registers, slot, 1, high);
}

#[inline]
fn retained_row_bytes(array: &dyn Array, row: usize) -> Result<&[u8]> {
    macro_rules! bytes {
        ($ty:ty) => {
            Ok(array
                .as_any()
                .downcast_ref::<$ty>()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!(concat!(
                        "expected ",
                        stringify!($ty)
                    ))
                })?
                .value(row)
                .as_ref())
        };
    }
    match array.data_type() {
        DataType::Utf8 => bytes!(StringArray),
        DataType::LargeUtf8 => bytes!(LargeStringArray),
        DataType::Utf8View => bytes!(StringViewArray),
        DataType::Binary => bytes!(BinaryArray),
        DataType::LargeBinary => bytes!(LargeBinaryArray),
        DataType::BinaryView => bytes!(BinaryViewArray),
        DataType::FixedSizeBinary(_) => bytes!(FixedSizeBinaryArray),
        other => datafusion::common::internal_err!(
            "MATCH_RECOGNIZE retained-row MIN/MAX does not support Arrow type {other}"
        ),
    }
}

fn apply_retained_row_extrema(
    kernel: RetainedRowUpdate,
    registers: &mut [u64],
    slot: RegisterId,
    nonnull_count: Option<NonNullTracker>,
    column_idx: usize,
    agg_engine: &AggregateEngine<'_, '_>,
) -> Result<()> {
    let count_slot = nonnull_count
        .ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "MATCH_RECOGNIZE retained-row MIN/MAX writer missing non-null count tracker"
            )
        })?
        .slot();
    let cur_rel = agg_engine
        .partition_start_row
        .checked_add(agg_engine.current_row)
        .filter(|&row| row < agg_engine.input_buffer.num_rows())
        .ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "MATCH_RECOGNIZE retained-row MIN/MAX current row is outside retained input"
            )
        })?;
    let current_abs = agg_engine
        .global_row_offset
        .checked_add(cur_rel)
        .and_then(|row| u64::try_from(row).ok())
        .map(AbsoluteRow::new)
        .ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "MATCH_RECOGNIZE retained-row MIN/MAX current row overflows u64"
            )
        })?;
    if read_register(registers, count_slot, 0) == 0 {
        write_register(registers, slot, 0, current_abs.as_u64());
        return Ok(());
    }
    let prev_raw = read_register(registers, slot, 0);
    if prev_raw == current_abs.as_u64() {
        return Ok(());
    }
    let prev_rel = usize::try_from(prev_raw)
        .ok()
        .and_then(|row| row.checked_sub(agg_engine.global_row_offset))
        .filter(|&row| row < agg_engine.input_buffer.num_rows())
        .ok_or_else(|| {
            datafusion::common::internal_datafusion_err!(
                "MATCH_RECOGNIZE retained-row MIN/MAX row is outside retained input"
            )
        })?;
    let (prev_batch_idx, prev_local) = agg_engine.input_buffer.locate(prev_rel);
    let (cur_batch_idx, cur_local) = agg_engine
        .cached_batch_location
        .unwrap_or_else(|| agg_engine.input_buffer.locate(cur_rel));
    let cur_array = agg_engine
        .input_buffer
        .batch(cur_batch_idx)
        .column(column_idx)
        .as_ref();
    let prev_array = if prev_batch_idx == cur_batch_idx {
        cur_array
    } else {
        agg_engine
            .input_buffer
            .batch(prev_batch_idx)
            .column(column_idx)
            .as_ref()
    };
    let cur = retained_row_bytes(cur_array, cur_local)?;
    let prev = retained_row_bytes(prev_array, prev_local)?;
    // Strict comparison retains the earliest winning row on ties.
    let replace = match kernel {
        RetainedRowUpdate::Min => cur < prev,
        RetainedRowUpdate::Max => cur > prev,
    };
    if replace {
        write_register(registers, slot, 0, current_abs.as_u64());
    }
    Ok(())
}

/// Apply a tentative edge's typed writers. A missing input leaves the caller's
/// unpublished scratch disposable. The normal Lane route reports completed
/// work in bounded chunks; the continuous loop charges its sealed edge bound.
pub(in crate::execution::matching::row_loop) fn apply_direct_updates<
    const NO_NULLS: bool,
>(
    row: Option<crate::execution::storage::bound_columns::BoundBatchRow<'_>>,
    reg_slice: &mut [u64],
    writers: &[BoundRegisterWriter],
) -> Option<usize> {
    let mut completed = 0;
    for writer in writers {
        let column = writer.column;
        completed += usize::from(writer.nullable);
        match writer.update {
            RegisterUpdate::Inc => {
                if !NO_NULLS && writer.nullable && row?.is_null(column)? {
                    continue;
                }
                increment_register(reg_slice, writer.slot);
            }
            RegisterUpdate::Word(kernel) => {
                let row = row?;
                let value = if NO_NULLS {
                    row.read_word_non_null(column, writer.force_float)?
                } else if writer.nullable {
                    let Some(value) =
                        row.read_word_checked(column, writer.force_float)?
                    else {
                        continue;
                    };
                    value
                } else {
                    row.word(column, writer.force_float)?
                };
                apply_word(kernel, reg_slice, writer.slot, value);
            }
            RegisterUpdate::Decimal(kernel) => {
                let row = row?;
                let raw = if NO_NULLS {
                    row.read_decimal_non_null(column)?
                } else if writer.nullable {
                    let Some(value) = row.read_decimal_checked(column)? else {
                        continue;
                    };
                    value
                } else {
                    row.decimal(column)?
                };
                apply_decimal(kernel, reg_slice, writer.slot, i128_to_words(raw));
            }
            RegisterUpdate::RetainedRow(..) => return None,
        }
        completed += 1;
        if let Some(tracker) = writer.nonnull_count {
            update_nonnull_tracker(reg_slice, tracker);
            completed += 1;
        }
    }
    Some(completed)
}

pub(in crate::execution::matching::row_loop) fn execute_vm_accumulation<Report>(
    agg_engine: &mut AggregateEngine<'_, '_>,
    reg_slice: &mut [u64],
    program: &ExecutableAccumulationProgram,
    work: &mut CoarseWorkCounter,
    report_completed_work: &mut Report,
) -> Result<()>
where
    Report: FnMut(usize) -> Result<()>,
{
    let writers = program.ops();
    if writers.is_empty() {
        return Ok(());
    }

    for writer in writers {
        if writer.nullable {
            let skip = agg_engine.input_is_null(writer.column)?;
            work.complete_one(report_completed_work)?;
            if skip {
                continue;
            }
        }
        match writer.update {
            RegisterUpdate::Inc => increment_register(reg_slice, writer.slot),
            RegisterUpdate::Word(kernel) => {
                let value = agg_engine.input_word(writer.column, writer.force_float)?;
                apply_word(kernel, reg_slice, writer.slot, value);
            }
            RegisterUpdate::Decimal(kernel) => {
                let value = agg_engine.input_decimal(writer.column)?;
                apply_decimal(kernel, reg_slice, writer.slot, value);
            }
            RegisterUpdate::RetainedRow(kernel) => {
                apply_retained_row_extrema(
                    kernel,
                    reg_slice,
                    writer.slot,
                    writer.nonnull_count,
                    writer.column,
                    agg_engine,
                )?;
            }
        }
        work.complete_one(report_completed_work)?;
        if let Some(tracker) = writer.nonnull_count {
            update_nonnull_tracker(reg_slice, tracker);
            work.complete_one(report_completed_work)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        DecimalUpdate, RegisterId, WordUpdate, apply_decimal, apply_variance_update,
        apply_word, i128_from_words, i128_to_words, select_float32_min_max_bits,
        select_float64_min_max_bits,
    };

    fn assert_f64_register(actual: u64, expected: f64) {
        assert_eq!(actual, expected.to_bits());
    }

    #[test]
    fn float_min_max_uses_datafusion_total_order_for_nan_and_signed_zero() {
        let nan = 0x7ff8_0000_0000_0042;
        let neg_zero = (-0.0_f64).to_bits();
        for (current, value, min, max) in [
            (0, nan, 0, nan),
            (0, neg_zero, neg_zero, 0),
            (neg_zero, 0, neg_zero, 0),
            (0x7fff_ffff_ffff_ffff, nan, nan, 0x7fff_ffff_ffff_ffff),
            (0xffff_ffff_ffff_ffff, nan, 0xffff_ffff_ffff_ffff, nan),
        ] {
            assert_eq!(select_float64_min_max_bits::<true>(current, value), min);
            assert_eq!(select_float64_min_max_bits::<false>(current, value), max);
        }
    }

    #[test]
    fn float32_min_max_uses_total_order_and_preserves_raw_low_bits() {
        // Raw f32 words make signed-zero/NaN payloads explicit. The last row
        // verifies normalization of unused upper register bits.
        for (minimum, current, value, expected) in [
            (false, 0, 0x7fc0_0042, 0x7fc0_0042),
            (true, 0, 0xffc0_0042, 0xffc0_0042),
            (true, 0, 0x8000_0000, 0x8000_0000),
            (false, 0x8000_0000, 0, 0),
            (
                false,
                0xffff_ffff_bf80_0000,
                0xffff_ffff_3f80_0000,
                0x3f80_0000,
            ),
        ] {
            let actual = if minimum {
                select_float32_min_max_bits::<true>(current, value)
            } else {
                select_float32_min_max_bits::<false>(current, value)
            };
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn uint64_min_max_compares_above_the_signed_boundary_without_narrowing() {
        let unsigned = 1_u64 << 63;
        for (minimum, current, value, expected) in [
            (true, u64::MAX, unsigned, unsigned),
            (true, unsigned, unsigned - 1, unsigned - 1),
            (false, unsigned - 1, unsigned, unsigned),
            (false, unsigned, u64::MAX, u64::MAX),
            (true, u64::MAX, u64::MAX, u64::MAX),
            (false, u64::MAX, 0, u64::MAX),
        ] {
            let kernel = if minimum {
                WordUpdate::MinU64
            } else {
                WordUpdate::MaxU64
            };
            let slot = RegisterId::try_bind(0, 1, 1, "min/max destination").unwrap();
            let mut registers = [current];
            apply_word(kernel, &mut registers, slot, value);
            assert_eq!(registers[0], expected);
        }
    }

    #[test]
    fn decimal_updates_wrap_addition_and_compare_signed_128_bit_values() {
        let slot = RegisterId::try_bind(0, 2, 2, "decimal destination").unwrap();
        for (kernel, current, value, expected) in [
            (DecimalUpdate::Add, i128::MAX, 1, i128::MIN),
            (DecimalUpdate::Add, i128::MIN, -1, i128::MAX),
            (DecimalUpdate::Min, 1_i128 << 64, -1, -1),
            (
                DecimalUpdate::Min,
                -(1_i128 << 64),
                -(1_i128 << 64) + 1,
                -(1_i128 << 64),
            ),
            (DecimalUpdate::Max, -1, 1_i128 << 64, 1_i128 << 64),
            (
                DecimalUpdate::Max,
                i128::from(u64::MAX) - 1,
                i128::from(u64::MAX),
                i128::from(u64::MAX),
            ),
        ] {
            let (cur_low, cur_high) = i128_to_words(current);
            let mut registers = [cur_low, cur_high];
            apply_decimal(kernel, &mut registers, slot, i128_to_words(value));
            assert_eq!(i128_from_words(registers[0], registers[1]), expected);
        }
    }

    #[test]
    fn bound_writers_skip_both_value_and_tracker_on_null_inputs()
    -> datafusion::common::Result<()> {
        use super::{
            BoundRegisterWriter, NonNullTracker, RegisterUpdate, apply_direct_updates,
        };
        use crate::execution::common::memory::new_unbounded_state_memory;
        use crate::execution::storage::collection::BatchCollection;
        use datafusion::arrow::array::{ArrayRef, Decimal128Array, Int64Array};
        use datafusion::arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let reg = |slot| RegisterId::try_bind(slot, 1, 5, "test register").unwrap();
        let exact = (1_i128 << 105) + 3;
        let writers = [
            BoundRegisterWriter {
                column: 1,
                input: 1,
                force_float: true,
                nullable: true,
                slot: reg(0),
                nonnull_count: Some(NonNullTracker::Count(reg(1))),
                update: RegisterUpdate::Word(WordUpdate::AddF64),
            },
            BoundRegisterWriter {
                column: 0,
                input: 0,
                force_float: false,
                nullable: true,
                slot: reg(2),
                nonnull_count: Some(NonNullTracker::Count(reg(4))),
                update: RegisterUpdate::Decimal(DecimalUpdate::Add),
            },
        ];
        let extrema = [BoundRegisterWriter {
            column: 1,
            input: 1,
            force_float: false,
            nullable: true,
            slot: reg(0),
            nonnull_count: Some(NonNullTracker::Presence(reg(1))),
            update: RegisterUpdate::Word(WordUpdate::Max),
        }];
        let mut transcript = Vec::new();
        for nullable in [false, true] {
            let second = (!nullable).then_some(2);
            let batch = RecordBatch::try_from_iter([
                (
                    "d",
                    Arc::new(Decimal128Array::from(vec![
                        Some(exact),
                        second.map(i128::from),
                    ])) as ArrayRef,
                ),
                (
                    "i",
                    Arc::new(Int64Array::from(vec![Some(-7), second.map(i64::from)]))
                        as ArrayRef,
                ),
            ])?;
            let schema = batch.schema();
            let mut source = BatchCollection::try_new(vec![batch], schema)?;
            let memory = new_unbounded_state_memory();
            assert!(source.bind_input_chunk(0, &[0, 1], &memory, &mut |_| Ok(()))?);
            let mut regs = [0; 5];
            let w0 = apply_direct_updates::<false>(
                source.bound_row(0, 0),
                &mut regs,
                &writers,
            );
            assert_eq!(
                regs,
                [
                    (-7.0f64).to_bits(),
                    1,
                    exact as u64,
                    (exact >> 64) as u64,
                    1
                ]
            );
            if !nullable {
                let mut nonnull = [0; 5];
                assert_eq!(
                    apply_direct_updates::<true>(
                        source.bound_row(0, 0),
                        &mut nonnull,
                        &writers
                    ),
                    w0
                );
                assert_eq!(regs, nonnull);
            }
            let before_row1 = regs;
            let w1 = apply_direct_updates::<false>(
                source.bound_row(0, 1),
                &mut regs,
                &writers,
            );
            if nullable {
                assert_eq!(regs, before_row1);
            }
            let input_label = if nullable { "[-7, NULL]" } else { "[-7, 2]" };
            let dec_delta = i128_from_words(regs[2], regs[3]) - exact;
            transcript.push(format!(
                "SUM {input_label} -> work=({},{}) f64={} dec=exact+{dec_delta} counts=({},{})",
                w0.unwrap(),
                w1.unwrap(),
                f64::from_bits(regs[0]),
                regs[1],
                regs[4],
            ));
            let mut ext_regs = [i64::MIN as u64, 0];
            let ew0 = apply_direct_updates::<false>(
                source.bound_row(0, 0),
                &mut ext_regs,
                &extrema,
            );
            let ext_before_row1 = ext_regs;
            let ew1 = apply_direct_updates::<false>(
                source.bound_row(0, 1),
                &mut ext_regs,
                &extrema,
            );
            if nullable {
                assert_eq!(ext_regs, ext_before_row1);
            }
            transcript.push(format!(
                "MAX {input_label} -> work=({},{}) max={} presence={}",
                ew0.unwrap(),
                ew1.unwrap(),
                ext_regs[0] as i64,
                ext_regs[1],
            ));
        }
        assert_eq!(
            transcript.join("\n"),
            [
                "SUM [-7, 2] -> work=(6,6) f64=-5 dec=exact+2 counts=(2,2)",
                "MAX [-7, 2] -> work=(3,3) max=2 presence=1",
                "SUM [-7, NULL] -> work=(6,2) f64=-7 dec=exact+0 counts=(1,1)",
                "MAX [-7, NULL] -> work=(3,1) max=-7 presence=1",
            ]
            .join("\n")
        );
        Ok(())
    }

    #[test]
    fn bound_statistical_update_preserves_its_register_span_and_matches_datafusion_state()
    {
        use crate::core::vm::{
            AggregateKind, AggregateLayout, AggregateValueSource, RegisterLayout,
            RegisterWriter, SlotInfo, SlotValueType, StatisticalPopulation,
            VarianceProjection,
        };
        use crate::execution::matching::program::validated_vm::{
            BoundRegisterWriter, RegisterUpdate, bind_test_update_program,
        };
        use crate::execution::matching::row_loop::statistical_state::datafusion_statistical_accumulator;
        use datafusion::arrow::array::Float64Array;
        use datafusion::functions_aggregate::variance::var_pop_udaf;
        use datafusion::scalar::ScalarValue;
        use std::sync::Arc;
        let layout = RegisterLayout::builder(
            5,
            vec![AggregateLayout {
                slot: Some(SlotInfo::with_kind(
                    2,
                    SlotValueType::Float64,
                    0,
                    AggregateKind::Variance,
                )),
                value_source: AggregateValueSource::Variance {
                    state_slot: 2,
                    projection: VarianceProjection::Variance(
                        StatisticalPopulation::Population,
                    ),
                },
                ..Default::default()
            }],
        )
        .row_inputs(vec!["value".into()], vec![true])
        .try_build()
        .unwrap();
        let program = bind_test_update_program(
            &[RegisterWriter::Accumulate {
                aggregate: 0,
                input: 0,
                nullable: false,
            }],
            &layout,
        )
        .unwrap();
        let [
            BoundRegisterWriter {
                nullable: false,
                slot: state_slot,
                column: 0,
                update: RegisterUpdate::Word(WordUpdate::UpdateVariance),
                nonnull_count: None,
                ..
            },
        ] = program.accumulation.ops()
        else {
            panic!("expected bound statistical update");
        };
        assert_eq!(state_slot.index(), 2);
        const GUARD: u64 = 0xdead_beef;
        let mut registers = [GUARD; 16];
        registers[2..5].fill(0);
        let mut expected = datafusion_statistical_accumulator(&var_pop_udaf());
        for value in [10_000_000_000_000_000.0, 10_000_000_000_000_004.0] {
            expected
                .update_batch(&[Arc::new(Float64Array::from(vec![value]))])
                .unwrap();
            apply_variance_update(&mut registers, *state_slot, value);
            let state = expected.state().unwrap();
            let [
                ScalarValue::UInt64(Some(count)),
                ScalarValue::Float64(Some(mean)),
                ScalarValue::Float64(Some(m2)),
            ] = state.as_slice()
            else {
                panic!("unexpected DataFusion variance state");
            };
            assert_f64_register(registers[2], *mean);
            assert_f64_register(registers[3], *m2);
            assert_eq!(registers[4], *count);
            assert!(
                registers[..2]
                    .iter()
                    .chain(&registers[5..])
                    .all(|&word| word == GUARD)
            );
        }
    }
}
