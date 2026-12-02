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

//! Checked conversions for input coordinates and SQL match numbers.

use crate::core::AbsoluteRow;
use datafusion::common::{DataFusionError, Result};

/// Narrow a match number without allowing SQL BIGINT to wrap negative.
pub(crate) fn checked_match_number(match_number: u64) -> Result<i64> {
    i64::try_from(match_number).map_err(|_| {
        DataFusionError::ResourcesExhausted(
            "MATCH_RECOGNIZE match number cannot be represented as SQL BIGINT".into(),
        )
    })
}

/// Widen a platform row without allowing a platform-specific wrap.
pub(crate) fn absolute_row_from_usize(row: usize, context: &str) -> Result<AbsoluteRow> {
    u64::try_from(row).map(AbsoluteRow::new).map_err(|_| {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE {context} {row} cannot be represented as an absolute u64 row"
        ))
    })
}

/// Narrow an absolute row only at a checked platform boundary.
pub(crate) fn absolute_row_to_usize(row: AbsoluteRow, context: &str) -> Result<usize> {
    usize::try_from(row.as_u64()).map_err(|_| {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE {context} {row} cannot be represented as a usize row on this platform"
        ))
    })
}
