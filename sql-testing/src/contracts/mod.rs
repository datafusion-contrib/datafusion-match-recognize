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

//! Execution-plan inspection, spill metrics, and bounded multi-case failure
//! collection helpers for integration tests.

use std::collections::BTreeMap;
use std::fmt::{Debug, Display};
use std::sync::Arc;

use datafusion::physical_plan::ExecutionPlan;

/// Sum `(spill_count, spilled_bytes)` across all operators in `plan`.
pub fn extract_spill_metrics(plan: &dyn ExecutionPlan) -> (usize, usize) {
    let mut spill_count = 0usize;
    let mut spilled_bytes = 0usize;
    fn walk(plan: &dyn ExecutionPlan, sc: &mut usize, sb: &mut usize) {
        if let Some(metrics) = plan.metrics() {
            *sc += metrics.spill_count().unwrap_or(0);
            *sb += metrics.spilled_bytes().unwrap_or(0);
        }
        for child in plan.children() {
            walk(child.as_ref(), sc, sb);
        }
    }
    walk(plan, &mut spill_count, &mut spilled_bytes);
    (spill_count, spilled_bytes)
}

/// Find the first operator in `plan` (pre-order) whose `name()` equals `op_name`.
pub fn find_operator<'a>(
    plan: &'a dyn ExecutionPlan,
    op_name: &str,
) -> Option<&'a dyn ExecutionPlan> {
    if plan.name() == op_name {
        return Some(plan);
    }
    for child in plan.children() {
        if let Some(found) = find_operator(child.as_ref(), op_name) {
            return Some(found);
        }
    }
    None
}

/// Find the first operator [`Arc`] in `plan` (pre-order) whose `name()` equals `op_name`.
pub fn find_operator_arc<'a>(
    plan: &'a Arc<dyn ExecutionPlan>,
    op_name: &str,
) -> Option<&'a Arc<dyn ExecutionPlan>> {
    if plan.name() == op_name {
        return Some(plan);
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_operator_arc(child, op_name))
}

/// Sum named `Count` metrics across all operators in `plan`.
pub fn plan_metric_counts(
    plan: &dyn ExecutionPlan,
    names: &[&str],
) -> BTreeMap<String, usize> {
    let mut totals: BTreeMap<String, usize> =
        names.iter().map(|&n| (n.to_string(), 0)).collect();
    fn walk(plan: &dyn ExecutionPlan, totals: &mut BTreeMap<String, usize>) {
        if let Some(metrics) = plan.metrics() {
            for (name, acc) in totals.iter_mut() {
                if let Some(val) = metrics.sum_by_name(name) {
                    *acc += val.as_usize();
                }
            }
        }
        for child in plan.children() {
            walk(child.as_ref(), totals);
        }
    }
    walk(plan, &mut totals);
    totals
}

/// Collects independent failures across a bounded test matrix so every case
/// runs before reporting all failures together.
pub struct BoundedFailureCollector {
    scope: String,
    failures: Vec<CollectedFailure>,
}

struct CollectedFailure {
    context: String,
    detail: String,
}

impl BoundedFailureCollector {
    /// Start collecting failures under a named `scope`.
    pub fn new(scope: impl Into<String>) -> Self {
        Self {
            scope: scope.into(),
            failures: Vec::new(),
        }
    }

    /// Capture a fallible value, recording any error with `context`.
    pub fn capture<T, E>(
        &mut self,
        context: impl Into<String>,
        result: Result<T, E>,
    ) -> Option<T>
    where
        E: Display,
    {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.record(context, error);
                None
            }
        }
    }

    /// Record a validation result while allowing subsequent cases to run.
    pub fn check<E>(&mut self, context: impl Into<String>, result: Result<(), E>) -> bool
    where
        E: Display,
    {
        self.capture(context, result).is_some()
    }

    /// Compare `actual` and `expected` without panicking on mismatch.
    pub fn check_eq<T>(
        &mut self,
        context: impl Into<String>,
        actual: &T,
        expected: &T,
    ) -> bool
    where
        T: Debug + PartialEq + ?Sized,
    {
        if actual == expected {
            true
        } else {
            self.record(
                context,
                format!("values differed\nactual: {actual:?}\nexpected: {expected:?}"),
            );
            false
        }
    }

    /// Append one failure entry.
    pub fn record(&mut self, context: impl Into<String>, detail: impl Display) {
        self.failures.push(CollectedFailure {
            context: context.into(),
            detail: detail.to_string(),
        });
    }

    /// Return `Ok(())` when empty, or one aggregated error listing every failure.
    pub fn finish(self) -> Result<(), String> {
        if self.failures.is_empty() {
            Ok(())
        } else {
            Err(self.render())
        }
    }

    fn render(&self) -> String {
        let mut output = format!(
            "bounded test run `{}` recorded {} failure(s):",
            self.scope,
            self.failures.len()
        );
        for (index, failure) in self.failures.iter().enumerate() {
            let mut lines = failure.detail.lines();
            let first = lines.next().unwrap_or("<no detail>");
            output.push_str(&format!(
                "\n  {}. [{}] {}",
                index + 1,
                failure.context,
                first
            ));
            for line in lines {
                output.push_str(&format!("\n     {line}"));
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_failure_collector_aggregates_all_failures() {
        let mut c = BoundedFailureCollector::new("matrix");
        assert!(c.check_eq("ok", &1, &1));
        assert!(!c.check_eq("bad1", &1, &2));
        c.record("bad2", "line1\nline2");
        let err = c.finish().unwrap_err();
        assert!(err.contains("2 failure(s)"), "{err}");
        assert!(err.contains("[bad1]"), "{err}");
        assert!(err.contains("[bad2]"), "{err}");
    }
}
