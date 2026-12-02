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

//! Resumable state for row and collection loops.
//!
//! These types capture nested-loop indices and scratch buffers so that matching can yield
//! cooperatively without losing progress. `ScanState` tracks the per-start-row NFA simulation;
//! [`ScanContext`] owns the separate outer next-start cursor.

use crate::core::{AbsoluteRow, SymbolId};
pub(crate) use crate::execution::identity::MatchProgramId;
pub(crate) use crate::execution::identity::{
    ActiveProgramGeneration, CollectionHeadGeneration, ExecutionPartitionId,
    MatchPartitionId,
};

mod contexts;
mod progress;
mod scan_context;

pub(crate) use contexts::{
    ExecutionBinding, LogicalPartitionBinding, PartitionContext, SymbolEvaluationContext,
    try_advance_generation,
};
pub(crate) use progress::{
    AcceptingCandidate, ActiveContainerGeneration, ActiveResumeIdentity, BestMatch,
    EpsilonSource, ResumeFrame, ScanState, TransitionLoopState, WorkGovernor,
};
pub(crate) use scan_context::{
    ActiveTier, CollectionIdentity, CollectionWindow, PendingCollectionSetup, ScanContext,
};

#[cfg(test)]
mod tests;
