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

use datafusion_match_recognize::MatchRecognizeConfig;
use match_recognize_test_utils::engines::test_cases::parse_test_case_file;

use super::confidence::{
    ConfidenceContextBuilder, TestResult, assert_plan_fragments, explain_text,
    run_query_lines,
};

#[tokio::test]
async fn reluctant_candidates_resume_across_batches_and_evaluator_routes()
-> TestResult<()> {
    let test_cases = parse_test_case_file(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("test_files/execution/synthetic/clause/pattern/pattern__reluctant__match_aware.slt"),
    )?;
    let expected = ["1 1 A", "2 1 A", "3 1 B", "4 2 A", "5 2 A", "6 2 B"];
    for (batch_size, workers, fallback) in
        [(8192, 1, false), (1, 1, false), (2, 2, false), (1, 2, true)]
    {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_managed_aggregates = fallback;
        config.diagnostics.disable_compact_paths = fallback;
        config.diagnostics.disable_pattern_optimizer = fallback;
        config.diagnostics.disable_statistics_absence_pruning = fallback;
        let ctx = ConfidenceContextBuilder::new(batch_size, workers, config)
            .build()
            .await?;
        for (id, route) in [
            ("EXS-PAT-REL-017", "B: Incremental{vm:direct-expr}"),
            ("EXS-PAT-REL-018", "B: Incremental{vm:fallback:function}"),
            ("EXS-PAT-REL-019", "A: Deferred"),
            ("EXS-PAT-REL-022", "B: Hybrid"),
        ] {
            let query = test_cases.case_query(id)?;
            let label = format!(
                "{id}: batch={batch_size}, workers={workers}, fallback={fallback}"
            );
            assert_eq!(
                run_query_lines(&ctx, query, &label).await?,
                expected,
                "{label}"
            );
            if batch_size == 8192 || fallback {
                let plan = explain_text(&ctx, query, &label).await?;
                let route = if fallback
                    && matches!(
                        id,
                        "EXS-PAT-REL-017" | "EXS-PAT-REL-018" | "EXS-PAT-REL-022"
                    ) {
                    "B: Deferred"
                } else {
                    route
                };
                assert_plan_fragments(&label, &plan, &["pattern=[A+? B]", route]);
            }
        }
    }
    Ok(())
}
