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

//! Output-plan test_case for optional low-level execution tests.

use crate::core::{MatchRecognizeOutputSpec, RowsPerMatch, SymbolId};
use crate::execution::matching::ExecutableOutputPlan;
use crate::nfa::CompiledAutomaton;
use datafusion::arrow::datatypes::Schema;
use datafusion::common::Result;
use std::sync::Arc;

/// Compact ordinary-row test_case input used by execution tests and benchmarks.
#[derive(Clone)]
pub(crate) struct RowOutputHarness {
    pub(crate) spec: MatchRecognizeOutputSpec,
    pub(crate) classifier_bitset_symbol_ids: Arc<[SymbolId]>,
    pub(crate) rows_per_match: RowsPerMatch,
}

impl RowOutputHarness {
    pub(crate) fn new(
        spec: MatchRecognizeOutputSpec,
        classifier_bitset_symbol_ids: Arc<[SymbolId]>,
        rows_per_match: RowsPerMatch,
    ) -> Self {
        Self {
            spec,
            classifier_bitset_symbol_ids,
            rows_per_match,
        }
    }

    pub(crate) fn try_build(
        self,
        input_schema: &Schema,
        automaton: &CompiledAutomaton,
    ) -> Result<Arc<ExecutableOutputPlan>> {
        ExecutableOutputPlan::try_rows(
            input_schema,
            self.spec,
            self.classifier_bitset_symbol_ids,
            self.rows_per_match,
            automaton,
        )
    }
}
