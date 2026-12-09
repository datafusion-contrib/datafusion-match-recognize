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

//! Aggregate result values and candidate-relative position histories.
//!
//! VM and fallback evaluators exchange typed aggregate results through these values.
//! Canonical row histories record which rows contributed, allowing equivalent
//! aggregate states to share work.

mod positions;
mod values;

pub use positions::{
    AggregationPositions, LabeledAggregationPositions, PositionHistory,
    PositionHistoryEntry, PositionHistoryError,
};
pub use values::AggregateValue;
