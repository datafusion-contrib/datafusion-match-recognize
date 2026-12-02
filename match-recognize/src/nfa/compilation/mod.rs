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

//! Compiles `MATCH_RECOGNIZE` patterns into compact NFAs.
//!
//! Each construct-specific submodule builds a Thompson NFA fragment in a
//! private mutable draft. The private `compiled` module consumes that draft,
//! resolves symbol names, builds compact transition tables, analyzes the sealed
//! graph, and returns the public `CompiledAutomaton`.

mod compiled;

pub(crate) mod concat_alt;
pub(crate) mod cost;
pub(crate) mod permute;
pub(crate) mod quantifier;

pub use compiled::{
    AnchorEnvironment, CompactPathShape, CompactPrefixSuffixInfo, CompiledAutomaton,
    MAX_REQUIRED_ANCHORS, RequiredAnchor,
};
pub use cost::PatternCompileLimits;
