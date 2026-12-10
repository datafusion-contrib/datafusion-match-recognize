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

//! Metadata placeholder scalar UDFs for `MATCH_RECOGNIZE`.
//!
//! DataFusion registers `match_number`, `match_sequence_number`, `classifier`,
//! and `excluded` so it can check their arguments and types. Planning replaces
//! these calls with internal metadata-column references before execution.

use std::sync::{Arc, LazyLock};

use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Result, plan_err};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

use crate::core::metadata::MatchMetadataColumn;

#[derive(Debug, PartialEq, Eq, Hash)]
struct MetadataPlaceholderUdf {
    column: MatchMetadataColumn,
    signature: Signature,
}

impl MetadataPlaceholderUdf {
    fn new(column: MatchMetadataColumn) -> Self {
        Self {
            column,
            signature: Signature::nullary(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for MetadataPlaceholderUdf {
    fn name(&self) -> &str {
        self.column.measure_function_name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.column.data_type())
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let name = self.name();
        if !args.args.is_empty() {
            return plan_err!("{name}() does not take arguments");
        }
        plan_err!(
            "{name}() must be normalized to a metadata column during MATCH_RECOGNIZE planning and cannot be executed directly"
        )
    }
}

static FUNCTIONS: LazyLock<[Arc<ScalarUDF>; 4]> = LazyLock::new(|| {
    [
        MatchMetadataColumn::MatchNumber,
        MatchMetadataColumn::MatchSequenceNumber,
        MatchMetadataColumn::Classifier,
        MatchMetadataColumn::Excluded,
    ]
    .map(|column| {
        Arc::new(ScalarUDF::new_from_impl(MetadataPlaceholderUdf::new(
            column,
        )))
    })
});

/// Returns the metadata column represented by a built-in placeholder UDF, if any.
pub(crate) fn metadata_placeholder_column(
    udf: &ScalarUDF,
) -> Option<MatchMetadataColumn> {
    udf.inner()
        .downcast_ref::<MetadataPlaceholderUdf>()
        .map(|placeholder| placeholder.column)
}

/// Returns all metadata scalar UDF registrations in registration order.
pub(crate) fn functions() -> Vec<Arc<ScalarUDF>> {
    FUNCTIONS.iter().map(Arc::clone).collect()
}

#[cfg(test)]
mod tests {
    use datafusion::logical_expr::ReturnFieldArgs;

    use super::*;

    #[test]
    fn metadata_udfs_match_metadata_column_types_and_nullability() {
        let expected = [
            (
                MatchMetadataColumn::MatchNumber,
                "match_number",
                DataType::Int64,
            ),
            (
                MatchMetadataColumn::MatchSequenceNumber,
                "match_sequence_number",
                DataType::Int64,
            ),
            (
                MatchMetadataColumn::Classifier,
                "classifier",
                DataType::Utf8,
            ),
            (MatchMetadataColumn::Excluded, "excluded", DataType::Boolean),
        ];

        let registered = functions();
        assert_eq!(registered.len(), expected.len());
        for (udf, (expected_column, expected_name, expected_type)) in
            registered.iter().zip(expected)
        {
            assert_eq!(metadata_placeholder_column(udf), Some(expected_column));
            let field = udf
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[],
                    scalar_arguments: &[],
                })
                .unwrap();
            assert_eq!(field.name(), expected_name);
            assert_eq!(field.data_type(), &expected_type);
            assert!(field.is_nullable(), "{expected_name} must be nullable");
            assert_eq!(udf.return_type(&[]).unwrap(), expected_type);
        }
    }
}
