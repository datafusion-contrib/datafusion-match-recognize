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

//! Normalize patterns before NFA compilation without changing match preference.
//!
//! [`PatternOptimizer`] combines structural rules with caller-provided
//! [`SymbolStatus`] and relationship facts. Its checked example shows how to
//! enable absence pruning for a complete input scope.
//! [`PatternOptimizer::optimize`] returns
//! [`NormalizedPattern`](crate::core::NormalizedPattern):
//! an optimized tree, `Epsilon` for empty acceptance, or `Never`.

mod optimizer;
mod types;

mod alternation_opts;
mod concat_opts;
mod quantifier_opts;
mod symbol_opts;
mod symbol_runs;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_simplifications;
#[cfg(test)]
mod tests_symbol_runs;

pub use optimizer::PatternOptimizer;
pub use types::{SymbolStatus, display_pattern_or_clone};
