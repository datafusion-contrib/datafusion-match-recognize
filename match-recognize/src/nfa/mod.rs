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

//! Ordered NFA compilation for `MATCH_RECOGNIZE` row patterns.
//!
//! [`PatternOptimizer`] simplifies a shared `Pattern` using optional symbol
//! truth and relationship facts. [`CompiledAutomaton`] then compiles the
//! resulting `NormalizedPattern` over the complete declared symbol domain.
//! The result owns an immutable graph with dense checked IDs, ordered epsilon
//! transitions, anchor closures, compile-time row bounds, and structural facts.
//!
//! Mutable candidates, match paths, aggregate state, and navigation state are
//! deliberately outside this module.
//!
//! # Compile a normalized pattern
//!
//! ```text
//! use crate::core::{NormalizedPattern, Pattern, RepetitionQuantifier, Symbol};
//! use crate::nfa::{CompiledAutomaton, PatternCompileLimits};
//!
//! let pattern = NormalizedPattern::Ast(Pattern::Repetition(
//!     Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
//!     RepetitionQuantifier::OneOrMore,
//! ));
//!
//! let compiled = CompiledAutomaton::compile_with_limits(
//!     &pattern,
//!     &["A".to_string()],
//!     PatternCompileLimits::default(),
//! )?;
//! ```
//!
//! [`CompiledAutomaton::compile_with_limits`] accepts explicit [`PatternCompileLimits`].
//! [Pattern compilation] explains the ordered graph, precedence, optimization,
//! and compilation limits.
//!
//! [Pattern compilation]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/planning/patterns.md

mod compilation;
mod compiler;
mod pattern_optimizer;
mod types;

pub use compilation::{
    AnchorEnvironment, CompactPathShape, CompactPrefixSuffixInfo, CompiledAutomaton,
    MAX_REQUIRED_ANCHORS, PatternCompileLimits, RequiredAnchor,
};
pub use pattern_optimizer::{PatternOptimizer, SymbolStatus};
pub use types::{AutomatonStateId, CompiledStateRef};

#[cfg(test)]
mod reference_tests;
