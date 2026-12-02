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

//! Shared Criterion setup and executed-plan inspection for workspace benchmarks.

use std::collections::BTreeSet;

use datafusion::physical_plan::ExecutionPlan;

pub fn criterion() -> criterion::Criterion {
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("devtools crate must live directly under the workspace root");
    let target = std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into());
    // Cargo runs benchmarks from the crate directory. Resolve relative target
    // paths from the workspace root so baselines stay consistent.
    let output = workspace_root.join(target).join("criterion");
    criterion::Criterion::default().output_directory(&output)
}

/// Stable route facts read from an executed physical plan.
#[allow(dead_code)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BenchmarkPlanObservation {
    pub match_operator_count: usize,
    pub routes: BTreeSet<String>,
}

/// Inspect every executed `MATCH_RECOGNIZE` operator while the plan and its
/// completed metric sets are still alive.
#[allow(dead_code)]
pub fn observe_executed_match_plan(plan: &dyn ExecutionPlan) -> BenchmarkPlanObservation {
    fn visit(plan: &dyn ExecutionPlan, observation: &mut BenchmarkPlanObservation) {
        if plan.name() == "MatchRecognizePatternExec" {
            observation.match_operator_count += 1;
            if let Some(metrics) = plan.metrics() {
                for metric in metrics.iter() {
                    if metric.value().as_usize() > 0
                        && let Some(route) = metric.value().name().strip_prefix("route.")
                    {
                        observation.routes.insert(route.to_string());
                    }
                }
            }
        }
        for child in plan.children() {
            visit(child.as_ref(), observation);
        }
    }

    let mut observation = BenchmarkPlanObservation::default();
    visit(plan, &mut observation);
    observation
}
