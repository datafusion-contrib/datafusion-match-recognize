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

//! Symbol evidence and internal helpers used during pattern normalization.

use crate::core::{NormalizedPattern, Pattern};

/// Known truth of a symbol over the input considered for optimization.
///
/// Callers may establish facts from predicates, statistics, or complete input data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(not(any(test, feature = "internal-bench")), allow(dead_code))]
pub enum SymbolStatus {
    /// Proven not to match any row.
    False,
    /// Proven to match every row.
    True,
    /// Neither uniform result is known; also covers mixed results.
    Unknown,
}

/// Return the AST to display for this normalized outcome.
///
/// `Never` and `Epsilon` keep the caller-provided fallback pattern, while
/// `Ast` returns the optimized pattern directly.
pub fn display_pattern_or_clone(
    normalized: &NormalizedPattern,
    fallback: &Pattern,
) -> Pattern {
    match normalized {
        NormalizedPattern::Ast(pattern) => pattern.clone(),
        NormalizedPattern::Never | NormalizedPattern::Epsilon => fallback.clone(),
    }
}

/// Whether a concatenation prefix must have consumed at least one row.
///
/// Anchor analysis only needs this semantic distinction. Keeping numeric row
/// counts here would make the result vulnerable to arithmetic overflow without
/// providing any additional information to the analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowsConsumed {
    Zero,
    Positive,
}

impl RowsConsumed {
    /// Whether the prefix can still be empty.
    pub(super) const fn could_be_zero(self) -> bool {
        matches!(self, Self::Zero)
    }

    /// Include a child whose minimum match length is `minimum_rows`.
    pub(super) const fn after(self, minimum_rows: usize) -> Self {
        if matches!(self, Self::Positive) || minimum_rows > 0 {
            Self::Positive
        } else {
            Self::Zero
        }
    }
}
