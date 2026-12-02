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

#![allow(dead_code, unused_imports)]

use std::path::Path;
use std::sync::Arc;

use datafusion::physical_plan::{ExecutionPlan, aggregates::AggregateExec};
use datafusion_match_recognize::MatchRecognizeConfig;
use match_recognize_test_utils::engines::test_cases::{
    SqlTestCommandHeader, parse_test_case_file,
};

use crate::support::confidence;

use confidence::{
    ConfidenceContextBuilder, TestResult, run_query_with_plan, run_statement,
};

const TEST_CASE: &str = "test_files/execution/synthetic/support/regression_reproducers/regression_reproducers__ordered_count.slt";

fn has_native_aggregate(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<AggregateExec>().is_some()
        || plan
            .children()
            .iter()
            .any(|child| has_native_aggregate(child))
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 ordered COUNT panics in Count::update_batch (single argument assertion, fixed in DataFusion 56).
/*
#[tokio::test]
async fn ordered_count_preserves_all_arguments_above_the_matcher() -> TestResult<()> {
    let test_case =
        parse_test_case_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join(TEST_CASE))?;
    let cases = [
        ("EXS-COUNT-ORDER-001", vec!["1 3", "2 0"]),
        ("EXS-COUNT-ORDER-002", vec!["3"]),
        ("EXS-COUNT-ORDER-003", vec!["1 2", "2 0"]),
        ("EXS-COUNT-ORDER-004", vec!["2"]),
        ("EXS-COUNT-ORDER-005", vec!["1 3", "2 0"]),
        ("EXS-COUNT-ORDER-006", vec!["1 2", "2 0"]),
    ];
    for batch_size in [1, 1024] {
        let context =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        for command in &test_case.unowned_commands {
            assert!(matches!(
                command.header,
                SqlTestCommandHeader::Statement { ok: true, .. }
            ));
            run_statement(&context, &command.sql, "ordered COUNT test_case setup")
                .await?;
        }
        for (id, expected) in &cases {
            let sql = test_case.case_query(id)?;
            let label = format!("{id}, batch_size={batch_size}");
            let (rows, plan) = run_query_with_plan(&context, sql, &label).await?;
            assert!(
                has_native_aggregate(&plan),
                "{label}: expected DataFusion to evaluate the ordered COUNT arguments"
            );
            assert_eq!(rows, *expected, "{label}");
        }
    }
    Ok(())
}
*/
