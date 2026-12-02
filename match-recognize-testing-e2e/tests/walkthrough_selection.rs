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

use std::path::Path;
use std::sync::Arc;

use datafusion::physical_plan::{
    collect, displayable, execution_plan::reset_plan_states,
};
use datafusion_match_recognize::MatchRecognizeConfig;
use datafusion_sqllogictest::convert_batches;
use match_recognize_test_utils::engines::test_cases::{
    SqlTestCaseFile, parse_test_case_file,
};
use tokio::time::timeout;

#[path = "support/confidence.rs"]
mod confidence;

use confidence::{
    ConfidenceContextBuilder, QUERY_TIMEOUT, TestResult, match_recognize_line,
    matcher_metric, run_query_with_plan,
};

const FIRST_STATIC_CASE: &str = "EXS-SMK-WALK-STATIC-001";

fn test_cases(file: &str) -> TestResult<SqlTestCaseFile> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("test_files/execution/synthetic/smoke")
        .join(file);
    Ok(parse_test_case_file(&path)?)
}

#[tokio::test]
async fn static_walkthrough_queries_use_lane_eligible_specialized_scans() -> TestResult<()>
{
    let context = ConfidenceContextBuilder::new(8192, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    let selection = test_cases("walkthrough_selection.slt")?;
    let tutorial = test_cases("tutorial_walkthroughs.slt")?;
    assert_eq!(selection.cases.len(), 5);
    let cases = selection
        .cases
        .iter()
        .map(|case| (&selection, case.case_id.as_str()))
        .chain(std::iter::once((&tutorial, FIRST_STATIC_CASE)));
    for (file, id) in cases {
        let query = file.case_query(id)?;
        let (_, plan) = run_query_with_plan(&context, query, id).await?;
        let explain = displayable(plan.as_ref()).indent(true).to_string();
        let matcher = match_recognize_line(&explain);
        assert!(
            matcher.contains("COLD: Static, WARM: Static"),
            "{id}: {explain}"
        );
        assert_eq!(
            matcher_metric(plan.as_ref(), "route.scan.generic"),
            0,
            "{id}: {explain}"
        );
        let count = matcher_metric(plan.as_ref(), "route.scan.specialized");
        assert!(count > 0, "{id}: {explain}");
    }
    Ok(())
}

#[tokio::test]
async fn reexecuting_one_static_plan_starts_with_fresh_match_state() -> TestResult<()> {
    let tutorial = test_cases("tutorial_walkthroughs.slt")?;
    let query = tutorial.case_query(FIRST_STATIC_CASE)?;
    let context = ConfidenceContextBuilder::new(2, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    let mut plan = context.sql(query).await?.create_physical_plan().await?;
    for reset in [false, true] {
        if reset {
            plan = reset_plan_states(plan)?;
        }
        let batches = timeout(
            QUERY_TIMEOUT,
            collect(Arc::clone(&plan), context.task_ctx()),
        )
        .await??;
        let rows = convert_batches(plan.schema().as_ref(), batches, false)?;
        let rows = rows
            .into_iter()
            .map(|row| row.join(" "))
            .collect::<Vec<_>>();
        assert_eq!(rows, ["2 19", "3 22", "5 18", "6 23"], "reset={reset}");
    }
    Ok(())
}
