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

//! Runtime components used after [`crate::nfa_executor::execute_pattern`] starts
//! a partition.
//!
//! `stream` polls upstream input and drives resumable partition scans.
//! `matching` owns shared traversal and the static and stateful scans.
//! `storage` retains rows and builds output batches, and `deferred` evaluates
//! predicates over candidate history.

pub(crate) mod classification;
pub mod common;
pub(crate) mod deferred;
pub(crate) mod identity;
pub mod storage;
pub mod stream;

pub mod matching;
pub mod metrics;
pub(crate) mod physical;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests {
    pub(super) mod engine_lifecycle;
    mod min_match_rows_streaming;
    mod physical_segmentation_helper;
    mod physical_segmentation_tests;
    mod stream_scheduling;
}
