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

use crate::core::{MatchRecognizeOutputContract, MatchRecognizeSpec};

use super::BoundMatchExpr;

/// A `MATCH_RECOGNIZE` request whose expressions are bound to DataFusion
/// columns, functions, and Arrow types.
pub type BoundMatchSpec = MatchRecognizeSpec<BoundMatchExpr>;

/// A bound request canonicalized against one specific input and capability set.
///
/// Instances are created only as part of `BoundMatchSource`.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalBoundMatchSpec(BoundMatchSpec);

impl CanonicalBoundMatchSpec {
    pub(super) fn new(spec: BoundMatchSpec) -> Self {
        Self(spec)
    }

    pub(super) fn as_spec_mut(&mut self) -> &mut BoundMatchSpec {
        &mut self.0
    }

    /// Return the canonical source request for export or inspection.
    pub fn as_spec(&self) -> &BoundMatchSpec {
        &self.0
    }
}

// Retained successful requests and early canonicalization errors own the same
// potentially deep expression trees. Neither may use recursive destruction.
impl Drop for CanonicalBoundMatchSpec {
    fn drop(&mut self) {
        for expr in self.0.partition_by.drain(..) {
            expr.drop_binary_tree();
        }
        for sort in self.0.order_by.drain(..) {
            sort.expr.drop_binary_tree();
        }
        for definition in self.0.definitions.drain(..) {
            definition.predicate.drop_binary_tree();
        }
        for measure in self.0.measures.drain(..) {
            measure.expression.drop_binary_tree();
        }
        if let MatchRecognizeOutputContract::ExplicitNamedExpressions(expressions) =
            &mut self.0.output
        {
            for expr in expressions.drain(..) {
                expr.expression.drop_binary_tree();
            }
        }
    }
}
