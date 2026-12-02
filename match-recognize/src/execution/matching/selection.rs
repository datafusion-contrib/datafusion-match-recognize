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

//! Shared retained selection receipts for graph strategies.

use super::path::PathNodeIndex;
use crate::core::AbsoluteRow;
use crate::nfa::AutomatonStateId;

/// Best complete candidate retained without rebuilding its path.
///
/// The path remains an arena index until selected output needs its steps.
#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub(crate) struct BestMatch {
    /// Path index in the arena, or the compact-path sentinel.
    pub(crate) path_end: PathNodeIndex,
    pub(crate) state_id: AutomatonStateId,
    /// Absolute position at which this candidate was accepted.
    pub(crate) row: AbsoluteRow,
    /// Absolute start position of this candidate match.
    pub(crate) match_start_row: AbsoluteRow,
}

/// An accepting path retained for precedence selection and its physical end row.
///
/// The incumbent survives provider heads and policy suspensions while
/// higher-priority paths remain live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AcceptingCandidate {
    pub(crate) best_match: BestMatch,
    pub(crate) end_row: AbsoluteRow,
}
