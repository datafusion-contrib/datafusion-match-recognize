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

pub(crate) mod logical_node;
mod output;
mod program;
pub(crate) mod utils;

pub use crate::planning::static_extraction::ExtractionKind;
pub use logical_node::{BoundMatchSource, MatchRecognize};
pub(crate) use output::is_internal_sequence_ordering;
pub use output::{
    LogicalMatchOutput, LogicalSelectedMatchSummary, MAX_DIRECT_EDGE_OFFSET,
    MetadataEndpoint, SelectedReductionOp,
};
pub(crate) use output::{
    assigned_classifier, is_matched_expr, selected_row_filter_expr, sequence_sort_expr,
    valid_match_row_expr,
};
pub use program::LogicalSymbolId;
pub(crate) use program::LoweredMatchSpec;
pub use program::{
    ExecutableMatchProgramInput, LogicalManagedAggregate, LogicalMatchProgram,
    LogicalMatchProgramInput, LogicalSymbol, LogicalSymbolInput, LogicalSymbolPredicate,
    ManagedAggregateInput, StaticExtractionInput,
};
pub use program::{InternalSlotOwner, InternalSlotRequirement};
