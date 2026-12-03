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

//! Input types shared by SQL, Substrait, and any other importer.
//!
//! An importer represents expressions with [`MatchExpr`], then binds input
//! expression leaves, column references, and cast types. The result is
//! [`BoundMatchSpec`]. Structured scalar and aggregate calls retain their names;
//! lowering resolves them through the planning context. Planning canonicalizes
//! the request with its input and capabilities before the rest of lowering can use it.

mod bind;
mod capabilities;
mod expr;
mod spec;
mod validate;

pub(crate) use bind::canonicalize_bound_match_spec;
pub use capabilities::MatchRecognizePlanningCapabilities;
pub use expr::{
    BoundMatchAggregateCall, BoundMatchExpr, BoundMatchExprSort, BoundMatchNavigation,
    MatchAggregateCall, MatchExpr, MatchExprSort, MatchMetadataFunction, MatchNavigation,
    MatchPatternFieldRef, MatchPredicateKind, MatchUnaryOperator,
};
pub use spec::{BoundMatchSpec, CanonicalBoundMatchSpec};
#[allow(deprecated)]
pub use validate::validate_pattern_qualifiers;
#[cfg(any(test, feature = "internal-bench"))]
pub(crate) use validate::validate_source_pattern_quantifiers;

#[cfg(test)]
mod tests;
