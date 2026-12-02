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

//! Evaluator-specific facts behind the neutral shared stream requirements.

use crate::execution::matching::ExecutableMatchProgram;
use crate::execution::matching::program::StreamRequirements;

impl ExecutableMatchProgram {
    pub(crate) fn stream_requirements(&self) -> StreamRequirements {
        StreamRequirements {
            independent_candidate_starts: self.match_aware_symbols().is_empty()
                && !self.has_global_match_number_predicate(),
            needs_complete_partition: self.has_deferred_history_operations(),
            interleaves_logical_partitions: self.has_deferred_evaluator_factory(),
        }
    }
}
