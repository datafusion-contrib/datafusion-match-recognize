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

use crate::core::MatchRecognizeOutputContract;
use crate::functions::udf::metadata::{ExcludedUdf, MatchSequenceNumberUdf};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, plan_err};
use datafusion::logical_expr::Expr;

use super::{BoundMatchExpr, BoundMatchSpec, MatchMetadataFunction};

/// Optional features an importer can represent without changing their meaning.
///
/// The planner rejects a request that uses a disabled feature. This type records
/// individual planning features, not a named database or file-format profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatchRecognizePlanningCapabilities {
    match_sequence_number: bool,
    excluded: bool,
}

impl Default for MatchRecognizePlanningCapabilities {
    fn default() -> Self {
        Self {
            match_sequence_number: true,
            excluded: true,
        }
    }
}

impl MatchRecognizePlanningCapabilities {
    /// Enable or disable each optional feature explicitly.
    pub const fn restricted(match_sequence_number: bool, excluded: bool) -> Self {
        Self {
            match_sequence_number,
            excluded,
        }
    }

    /// Return whether `MATCH_SEQUENCE_NUMBER` expressions are enabled.
    pub const fn match_sequence_number(self) -> bool {
        self.match_sequence_number
    }

    /// Return whether `EXCLUDED` expressions are enabled.
    pub const fn excluded(self) -> bool {
        self.excluded
    }

    /// Return the optional features that `spec` actually uses.
    pub fn required_for_spec(spec: &BoundMatchSpec) -> Result<Self> {
        let required = metadata_requirements_for_spec(spec)?;
        Ok(Self::restricted(
            required.match_sequence_number,
            required.excluded,
        ))
    }

    /// Check that every optional feature used by `spec` is enabled.
    ///
    /// # Errors
    ///
    /// Returns a planning error for a `MATCH_SEQUENCE_NUMBER` or `EXCLUDED`
    /// expression when its corresponding capability is disabled.
    pub fn validate_for_spec(self, spec: &BoundMatchSpec) -> Result<()> {
        let required = metadata_requirements_for_spec(spec)?;
        if required.match_sequence_number && !self.match_sequence_number {
            return plan_err!(
                "MATCH_RECOGNIZE source adapter does not enable metadata function MATCH_SEQUENCE_NUMBER"
            );
        }
        if required.excluded && !self.excluded {
            return plan_err!(
                "MATCH_RECOGNIZE source adapter does not enable metadata function EXCLUDED"
            );
        }
        Ok(())
    }
}
#[derive(Default)]
struct MetadataRequirements {
    match_sequence_number: bool,
    excluded: bool,
}

fn metadata_requirements_for_spec(spec: &BoundMatchSpec) -> Result<MetadataRequirements> {
    let mut required = MetadataRequirements::default();
    for expr in &spec.partition_by {
        collect_metadata_requirements(expr, &mut required)?;
    }
    for sort in &spec.order_by {
        collect_metadata_requirements(&sort.expr, &mut required)?;
    }
    for definition in &spec.definitions {
        collect_metadata_requirements(&definition.predicate, &mut required)?;
    }
    for measure in &spec.measures {
        collect_metadata_requirements(&measure.expression, &mut required)?;
    }
    match &spec.output {
        MatchRecognizeOutputContract::Derived => {}
        MatchRecognizeOutputContract::ExplicitNamedExpressions(expressions) => {
            for expr in expressions {
                collect_metadata_requirements(&expr.expression, &mut required)?;
            }
        }
    }
    Ok(required)
}
fn collect_metadata_requirements(
    expr: &BoundMatchExpr,
    requirements: &mut MetadataRequirements,
) -> Result<()> {
    let mut pending = vec![expr];
    while let Some(expr) = pending.pop() {
        match expr {
            BoundMatchExpr::InputExpr(expr) => {
                expr.apply(|node| {
                    if let Expr::ScalarFunction(function) = node {
                        // Representation capabilities describe built-in metadata,
                        // never a same-named ordinary scalar implementation.
                        if function.func.inner().is::<MatchSequenceNumberUdf>() {
                            requirements.match_sequence_number = true;
                        } else if function.func.inner().is::<ExcludedUdf>() {
                            requirements.excluded = true;
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
            }
            BoundMatchExpr::Metadata(metadata) => match metadata {
                MatchMetadataFunction::MatchSequenceNumber => {
                    requirements.match_sequence_number = true;
                }
                MatchMetadataFunction::Excluded => {
                    requirements.excluded = true;
                }
                MatchMetadataFunction::Classifier
                | MatchMetadataFunction::MatchNumber => {}
            },
            _ => {}
        }
        let child_start = pending.len();
        expr.try_for_each_child(|child| {
            pending.push(child);
            Ok(())
        })?;
        pending[child_start..].reverse();
    }
    Ok(())
}
