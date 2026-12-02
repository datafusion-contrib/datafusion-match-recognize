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

//! Construction-time column resolution and domain validation for VM row inputs.

use crate::core::vm::{
    RegisterLayout, is_retained_row_extrema_type, is_temporal_word_type,
};
use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::{DataFusionError, Result};

use crate::execution::matching::program::contracts::{
    ResolvedVmStaticInputs, ScalarColumnBinding,
};
use crate::execution::matching::{ResolvedBoolColumn, ResolvedInputColumn};

/// Representation of a row input loaded into the VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum RowInputType {
    #[default]
    Int64, // 1 slot, integer arithmetic
    Boolean,       // 1 slot, SQL Boolean encoded as 0/1
    UInt64,        // 1 slot, full-width unsigned integer arithmetic
    SmallUnsigned, // zero-extended UInt8/16/32, exact in both signed and unsigned words
    Float32,       // 1 slot, raw f32 bit pattern in the low word
    Float64,       // 1 slot, f64 bit pattern
    Decimal128,    // 2 slots, i128 as (low, high)
    /// Signed temporal coefficient used only by MIN/MAX and null checks.
    Temporal,
    /// String or binary column compared directly in retained input batches for MIN/MAX.
    RetainedRow,

    /// Count-only / null-check-only input; Column::bind handles logical NULLs.
    NullOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowInputBinding {
    pub(crate) column: ResolvedInputColumn,
    pub(crate) column_type: RowInputType,
    pub(crate) force_float: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ResolvedRowBindings {
    pub(crate) row_inputs: Vec<RowInputBinding>,
    pub(crate) static_predicate_columns: Vec<ResolvedBoolColumn>,
    pub(crate) static_scalar_columns: Vec<Option<ScalarColumnBinding>>,
    pub(crate) nav_columns: Vec<ResolvedInputColumn>,
    pub(crate) nav_d128_columns: Vec<ResolvedInputColumn>,
    pub(crate) match_number_column: Option<ResolvedInputColumn>,
    pub(crate) match_sequence_column: Option<ResolvedInputColumn>,
    pub(crate) excluded_column: Option<ResolvedInputColumn>,
}

impl ResolvedRowBindings {
    pub(crate) fn try_new_with_static_inputs(
        schema: &Schema,
        register_layout: &RegisterLayout,
        static_inputs: ResolvedVmStaticInputs,
    ) -> Result<Self> {
        let row_inputs = bind_row_inputs(schema, register_layout)?;
        let (static_predicate_columns, static_scalar_columns) =
            static_inputs.into_parts();

        Ok(Self {
            row_inputs,
            static_predicate_columns,
            static_scalar_columns,
            nav_columns: resolve_primitive_columns(
                schema,
                register_layout.nav_column_names(),
                "VM navigation",
            )?,
            nav_d128_columns: resolve_decimal_columns(
                schema,
                register_layout.nav_d128_column_names(),
                "VM Decimal128 navigation",
            )?,
            match_number_column: resolve_optional_metadata_column(
                schema,
                "__mr_match_number",
                &DataType::Int64,
            )?,
            match_sequence_column: resolve_optional_metadata_column(
                schema,
                "__mr_match_sequence_number",
                &DataType::Int64,
            )?,
            excluded_column: None,
        })
    }

    pub(crate) fn resolve_local_excluded(&mut self, schema: &Schema) -> Result<()> {
        self.excluded_column = resolve_optional_metadata_column(
            schema,
            "__mr_excluded",
            &DataType::Boolean,
        )?;
        Ok(())
    }
}

fn bind_row_inputs(
    schema: &Schema,
    layout: &RegisterLayout,
) -> Result<Vec<RowInputBinding>> {
    layout
        .row_input_names()
        .iter()
        .enumerate()
        .map(|(value_idx, name)| {
            let (column, data_type) =
                resolve_required_column(schema, name, "VM row input")?;
            let force_float = layout
                .row_input_as_float()
                .get(value_idx)
                .copied()
                .unwrap_or(false);
            if force_float
                && !(data_type.is_integer()
                    || matches!(
                        data_type,
                        DataType::Float32 | DataType::Float64 | DataType::Decimal128(..)
                    ))
            {
                return Err(wrong_domain(
                    "VM floating-point input",
                    name,
                    data_type,
                    "a numeric column",
                ));
            }
            let column_type = match data_type {
                DataType::Boolean => RowInputType::Boolean,
                DataType::Float32 if force_float => RowInputType::Float64,
                DataType::Float32 => RowInputType::Float32,
                DataType::Float64 => RowInputType::Float64,
                DataType::Decimal128(_, _) => RowInputType::Decimal128,
                DataType::UInt64 => RowInputType::UInt64,
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 => {
                    RowInputType::SmallUnsigned
                }
                data_type if is_temporal_word_type(data_type) => RowInputType::Temporal,
                data_type if is_retained_row_extrema_type(data_type) => {
                    RowInputType::RetainedRow
                }
                data_type if is_native_scalar_domain(data_type) => RowInputType::Int64,
                _ => RowInputType::NullOnly,
            };
            Ok(RowInputBinding {
                column,
                column_type,
                force_float,
            })
        })
        .collect()
}

pub(crate) fn resolve_required_column<'a>(
    schema: &'a Schema,
    name: &str,
    context: &str,
) -> Result<(ResolvedInputColumn, &'a DataType)> {
    let index = resolve_optional_column(schema, name).ok_or_else(|| {
        DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE {context} column '{name}' is missing from the input schema"
        ))
    })?;
    Ok((index, schema.field(index.index()).data_type()))
}

/// Resolve a raw VM-state column by exact spelling, then by the first
/// ASCII-case-insensitive match.
///
/// Valid raw programs reach this path only after planning has rejected
/// case-insensitive name collisions, so the fallback is unambiguous.
pub(crate) fn resolve_optional_column(
    schema: &Schema,
    name: &str,
) -> Option<ResolvedInputColumn> {
    schema
        .index_of(name)
        .ok()
        .or_else(|| {
            schema
                .fields()
                .iter()
                .position(|field| field.name().eq_ignore_ascii_case(name))
        })
        .map(ResolvedInputColumn::new_validated)
}

fn resolve_optional_metadata_column(
    schema: &Schema,
    name: &str,
    expected: &DataType,
) -> Result<Option<ResolvedInputColumn>> {
    let Some(index) = resolve_optional_column(schema, name) else {
        return Ok(None);
    };
    let data_type = schema.field(index.index()).data_type();
    if data_type != expected {
        return Err(DataFusionError::Internal(format!(
            "MATCH_RECOGNIZE runtime metadata column '{name}' has type {data_type}, expected {expected}"
        )));
    }
    Ok(Some(index))
}

fn resolve_primitive_columns(
    schema: &Schema,
    names: &[String],
    context: &str,
) -> Result<Vec<ResolvedInputColumn>> {
    names
        .iter()
        .map(|name| {
            let (index, data_type) = resolve_required_column(schema, name, context)?;
            if !is_native_scalar_domain(data_type)
                && !is_temporal_word_type(data_type)
                && !matches!(data_type, DataType::Float32 | DataType::Float64)
            {
                return Err(wrong_domain(
                    context,
                    name,
                    data_type,
                    "a Boolean, numeric, or temporal column",
                ));
            }
            Ok(index)
        })
        .collect()
}

fn resolve_decimal_columns(
    schema: &Schema,
    names: &[String],
    context: &str,
) -> Result<Vec<ResolvedInputColumn>> {
    names
        .iter()
        .map(|name| {
            let (index, data_type) = resolve_required_column(schema, name, context)?;
            let valid = matches!(data_type, DataType::Decimal128(_, _));
            if !valid {
                return Err(wrong_domain(context, name, data_type, "Decimal128 column"));
            }
            Ok(index)
        })
        .collect()
}

fn is_native_scalar_domain(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Boolean) || data_type.is_integer()
}

fn wrong_domain(
    context: &str,
    name: &str,
    actual: &DataType,
    expected: &str,
) -> DataFusionError {
    DataFusionError::Internal(format!(
        "MATCH_RECOGNIZE {context} column '{name}' has type {actual}, expected {expected}"
    ))
}

#[cfg(test)]
impl ResolvedRowBindings {
    fn try_new(
        schema: &Schema,
        writers: &[Vec<
            crate::execution::matching::program::validated_vm::RegisterUpdate,
        >],
        layout: &RegisterLayout,
    ) -> Result<Self> {
        let bindings = Self::try_new_with_static_inputs(
            schema,
            layout,
            ResolvedVmStaticInputs::default(),
        )?;
        for writer in writers.iter().flatten() {
            // Domain checks below all target the first logical row input.
            writer.bind_input(0, &bindings, layout)?;
        }
        Ok(bindings)
    }
}

#[cfg(test)]
mod tests {
    use super::ResolvedRowBindings;
    use crate::core::vm::RegisterLayout;
    use crate::execution::matching::ResolvedInputColumn;
    use crate::execution::matching::program::validated_vm::{RegisterUpdate, WordUpdate};
    use crate::execution::storage::bound_columns::unbound_word;
    use datafusion::arrow::array::{ArrayRef, Float32Array, Int64Array, UInt64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    fn checked_layout(
        row: (&[&str], Vec<bool>),
        nav: (&[&str], &[&str]),
    ) -> RegisterLayout {
        let names = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect();
        RegisterLayout::builder(0, vec![])
            .row_inputs(names(row.0), row.1)
            .navigation_inputs(names(nav.0), names(nav.1), None)
            .try_build()
            .unwrap()
    }

    #[test]
    fn temporal_words_bind_only_to_native_extrema_and_navigation() {
        use crate::core::vm::temporal_scalar_from_bits;
        use datafusion::arrow::datatypes::TimeUnit;
        // One metadata instance per physical representation; unit/tag coverage belongs
        // to the core temporal scalar conversion suite.
        for (data_type, minimum, maximum) in [
            (DataType::Date32, i64::from(i32::MIN), i64::from(i32::MAX)),
            (DataType::Date64, i64::MIN, i64::MAX),
            (
                DataType::Time32(TimeUnit::Millisecond),
                i64::from(i32::MIN),
                i64::from(i32::MAX),
            ),
            (DataType::Time64(TimeUnit::Nanosecond), i64::MIN, i64::MAX),
            (DataType::Duration(TimeUnit::Second), i64::MIN, i64::MAX),
            (
                DataType::Timestamp(TimeUnit::Microsecond, Some("Europe/Berlin".into())),
                i64::MIN,
                i64::MAX,
            ),
        ] {
            let schema = Schema::new(vec![Field::new("value", data_type.clone(), true)]);
            let layout = checked_layout((&["value"], vec![]), (&["value"], &[]));
            let plan = ResolvedRowBindings::try_new(
                &schema,
                &[vec![
                    RegisterUpdate::Word(WordUpdate::Min),
                    RegisterUpdate::Word(WordUpdate::Max),
                ]],
                &layout,
            )
            .unwrap();
            assert_eq!(
                plan.row_inputs[0].column_type,
                super::RowInputType::Temporal
            );
            assert_eq!(plan.nav_columns[0].index(), 0);
            for op in [
                RegisterUpdate::Word(WordUpdate::Add),
                RegisterUpdate::Word(WordUpdate::BoolAnd),
                RegisterUpdate::Word(WordUpdate::AddF64),
            ] {
                assert!(
                    ResolvedRowBindings::try_new(&schema, &[vec![op]], &layout).is_err(),
                    "{data_type}"
                );
            }
            let float_layout = checked_layout((&["value"], vec![true]), (&[], &[]));
            assert!(ResolvedRowBindings::try_new(&schema, &[], &float_layout).is_err());
            for raw in [minimum, -1, maximum] {
                let array = temporal_scalar_from_bits(raw as u64, &data_type)
                    .unwrap()
                    .to_array_of_size(1)
                    .unwrap();
                assert_eq!(unbound_word(&array, 0, false), raw as u64, "{data_type}");
            }
        }
    }

    #[test]
    fn unbound_word_preserves_the_full_uint64_domain() {
        let array: ArrayRef = Arc::new(UInt64Array::from(vec![
            i64::MAX as u64,
            i64::MAX as u64 + 1,
            u64::MAX,
        ]));

        for (index, expected) in [i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX]
            .into_iter()
            .enumerate()
        {
            assert_eq!(unbound_word(&array, index, false), expected);
        }
    }

    #[test]
    fn row_decoders_distinguish_raw_float32_and_widened_numeric_values() {
        use datafusion::arrow::array::Decimal128Array;
        for (array, as_f64, expected) in [
            (
                Arc::new(Int64Array::from(vec![42])) as ArrayRef,
                true,
                42.0_f64,
            ),
            (
                Arc::new(Float32Array::from(vec![-13.25_f32])) as ArrayRef,
                true,
                -13.25_f64,
            ),
            (
                Arc::new(
                    Decimal128Array::from(vec![1234])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ) as ArrayRef,
                false,
                12.34_f64,
            ),
        ] {
            let bits = unbound_word(&array, 0, as_f64);
            assert_eq!(f64::from_bits(bits), expected);
        }
        let payload = 0x7fa1_2345_u32;
        let array: ArrayRef = Arc::new(Float32Array::from(vec![f32::from_bits(payload)]));
        assert_eq!(unbound_word(&array, 0, false), u64::from(payload));
        assert!(f64::from_bits(unbound_word(&array, 0, true)).is_nan());
    }

    // Disabled on branch-55 (DataFusion 55.3): Arrow 59 Decimal128-to-Float64 cast double-rounds by 1 ULP (single-rounding fixed in Arrow 60 / DataFusion 56).
    /*
    #[test]
    fn decimal128_to_f64_bits_matches_arrow_cast() {
        use datafusion::arrow::array::{AsArray, Decimal128Array};
        use datafusion::arrow::compute::cast;
        use datafusion::arrow::datatypes::Float64Type;
        let values = [
            0,
            1,
            -1,
            42,
            -12_345,
            1_i128 << 53,
            -(1_i128 << 53),
            (1_i128 << 53) + 1,
            12_345_678_901_234_567_890_i128,
            -12_345_678_901_234_567_890_i128,
            123_456_789_012_345_678_901_i128,
            i128::MIN,
            i128::MAX,
        ];
        for scale in [-5_i8, 0, 2, 20, 22, 25] {
            let array = Decimal128Array::from_iter_values(values)
                .with_precision_and_scale(38, scale)
                .unwrap();
            let expected = cast(&array, &DataType::Float64).unwrap();
            let expected = expected.as_primitive::<Float64Type>();
            let array: ArrayRef = Arc::new(array);
            for (index, &raw) in values.iter().enumerate() {
                assert_eq!(
                    unbound_word(&array, index, false),
                    expected.value(index).to_bits(),
                    "raw={raw}, scale={scale}",
                );
            }
        }
    }
    */

    #[test]
    fn nullable_count_can_bind_any_arrow_domain_as_null_only() {
        let utf8_schema = Schema::new(vec![Field::new("label", DataType::Utf8, true)]);
        let struct_schema = Schema::new(vec![Field::new(
            "label",
            DataType::Struct(datafusion::arrow::datatypes::Fields::empty()),
            true,
        )]);
        let layout = checked_layout((&["label"], vec![]), (&[], &[]));
        let ops = vec![vec![RegisterUpdate::Inc]];

        for (schema, expected_type) in [
            (&utf8_schema, super::RowInputType::RetainedRow),
            (&struct_schema, super::RowInputType::NullOnly),
        ] {
            let plan = ResolvedRowBindings::try_new(schema, &ops, &layout).unwrap();
            assert_eq!(plan.row_inputs[0].column_type, expected_type);

            let error = ResolvedRowBindings::try_new(
                schema,
                &[vec![RegisterUpdate::Word(WordUpdate::Add)]],
                &layout,
            )
            .unwrap_err();
            assert!(error.to_string().contains("primitive addition"));
        }
    }

    #[test]
    fn numeric_updates_require_their_declared_row_domains() {
        use super::RowInputType::{Float32, Float64, Int64, UInt64};
        for (data_type, force_float, ops, expected) in [
            (
                DataType::Float32,
                true,
                vec![RegisterUpdate::Word(WordUpdate::AddF64)],
                Ok(Float64),
            ),
            (
                DataType::Float64,
                false,
                vec![RegisterUpdate::Word(WordUpdate::AddF64)],
                Ok(Float64),
            ),
            (
                DataType::Int64,
                true,
                vec![RegisterUpdate::Word(WordUpdate::Add)],
                Err("primitive addition"),
            ),
            (
                DataType::Float64,
                false,
                vec![RegisterUpdate::Word(WordUpdate::Add)],
                Err("primitive addition"),
            ),
            (
                DataType::Int64,
                false,
                vec![RegisterUpdate::Word(WordUpdate::UpdateVariance)],
                Err("Float64 statistical accumulation"),
            ),
            (
                DataType::Int64,
                true,
                vec![RegisterUpdate::Word(WordUpdate::UpdateVariance)],
                Ok(Int64),
            ),
            (
                DataType::Float32,
                false,
                vec![
                    RegisterUpdate::Word(WordUpdate::MinF32),
                    RegisterUpdate::Word(WordUpdate::MaxF32),
                ],
                Ok(Float32),
            ),
            (
                DataType::Float32,
                false,
                vec![RegisterUpdate::Word(WordUpdate::Min)],
                Err("signed minimum/maximum"),
            ),
            (
                DataType::Float32,
                true,
                vec![
                    RegisterUpdate::Word(WordUpdate::MinF32),
                    RegisterUpdate::Word(WordUpdate::MaxF32),
                ],
                Err("Float32 accumulation"),
            ),
            (
                DataType::Float32,
                true,
                vec![RegisterUpdate::Word(WordUpdate::MinF64)],
                Ok(Float64),
            ),
            (
                DataType::UInt64,
                false,
                vec![
                    RegisterUpdate::Word(WordUpdate::Add),
                    RegisterUpdate::Word(WordUpdate::MinU64),
                    RegisterUpdate::Word(WordUpdate::MaxU64),
                ],
                Ok(UInt64),
            ),
            (
                DataType::UInt64,
                false,
                vec![RegisterUpdate::Word(WordUpdate::BoolAnd)],
                Err("Boolean accumulation"),
            ),
            (
                DataType::UInt64,
                false,
                vec![
                    RegisterUpdate::Word(WordUpdate::Min),
                    RegisterUpdate::Word(WordUpdate::Max),
                ],
                Err("signed minimum/maximum"),
            ),
            (
                DataType::Int64,
                false,
                vec![RegisterUpdate::Word(WordUpdate::MinU64)],
                Err("UInt64 accumulation"),
            ),
            (
                DataType::Float64,
                false,
                vec![RegisterUpdate::Word(WordUpdate::BoolOr)],
                Err("Boolean accumulation"),
            ),
        ] {
            let schema = Schema::new(vec![Field::new("value", data_type.clone(), true)]);
            let layout = checked_layout((&["value"], vec![force_float]), (&[], &[]));
            for op in ops {
                let plan = ResolvedRowBindings::try_new(&schema, &[vec![op]], &layout);
                match expected {
                    Ok(domain) => {
                        let plan = plan.unwrap();
                        assert_eq!(
                            plan.row_inputs[0].column_type, domain,
                            "{data_type}, force_float={force_float}"
                        );
                        assert_eq!(plan.row_inputs[0].force_float, force_float);
                    }
                    Err(fragment) => {
                        let error = plan.unwrap_err();
                        assert!(
                            error.to_string().contains(fragment),
                            "{data_type}, force_float={force_float}: {error}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn binding_matches_columns_case_insensitively_and_seals_types() {
        let schema = Schema::new(vec![
            Field::new("Price", DataType::Int64, true),
            Field::new("TaxRate", DataType::Float64, false),
            Field::new("Amount", DataType::Decimal128(18, 2), false),
        ]);
        let layout =
            checked_layout((&["price", "amount"], vec![]), (&["taxrate"], &["amount"]));
        let bindings = ResolvedRowBindings::try_new(&schema, &[], &layout).unwrap();
        assert_eq!(bindings.row_inputs[0].column.index(), 0);
        assert_eq!(bindings.row_inputs[1].column.index(), 2);
        assert_eq!(bindings.nav_columns[0].index(), 1);
        assert_eq!(
            bindings.nav_d128_columns,
            vec![ResolvedInputColumn::new_validated(2)]
        );
        let wrong_decimal = checked_layout((&[], vec![]), (&[], &["taxrate"]));
        let error =
            ResolvedRowBindings::try_new(&schema, &[], &wrong_decimal).unwrap_err();
        assert!(error.to_string().contains("VM Decimal128 navigation column 'taxrate' has type Float64, expected Decimal128"));
    }
}
