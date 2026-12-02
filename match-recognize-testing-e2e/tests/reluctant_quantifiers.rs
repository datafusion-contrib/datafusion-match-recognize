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

#[path = "support/confidence.rs"]
mod confidence;

#[path = "reluctant_quantifiers/stateful.rs"]
mod stateful;

use confidence::{
    ConfidenceContextBuilder, ConfidenceTableSetup, TestResult, assert_plan_fragments,
    explain_text, run_query_lines,
};

#[tokio::test]
async fn reluctant_static_candidates_resume_across_batches() -> TestResult<()> {
    let test_cases = parse_test_case_file(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("test_files/execution/synthetic/clause/pattern/pattern__reluctant.slt"),
    )?;
    let id = "EXS-PAT-REL-005";
    let query = test_cases.case_query(id)?;
    let expected = ["1 1 A", "2 1 A", "3 1 B", "4 2 A", "5 2 A", "6 2 B"];
    for (batch_size, workers, fallback) in
        [(8192, 1, false), (1, 1, false), (2, 2, false), (1, 2, true)]
    {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_compact_paths = fallback;
        config.diagnostics.disable_pattern_optimizer = fallback;
        config.diagnostics.disable_statistics_absence_pruning = fallback;
        let ctx = ConfidenceContextBuilder::new(batch_size, workers, config)
            .build()
            .await?;
        let label =
            format!("{id}: batch={batch_size}, workers={workers}, fallback={fallback}");
        assert_eq!(
            run_query_lines(&ctx, query, &label).await?,
            expected,
            "{label}"
        );
        if batch_size == 8192 || fallback {
            let plan = explain_text(&ctx, query, &label).await?;
            assert_plan_fragments(&label, &plan, &["pattern=[A+? B]", "B: Static"]);
        }
    }
    Ok(())
}

#[tokio::test]
async fn bounded_reluctant_matches_preserve_halo_boundary_selection() -> TestResult<()> {
    const QUERY: &str = "
SELECT mn, start_id, end_id FROM reluctant_halo MATCH_RECOGNIZE (
    ORDER BY id
    MEASURES MATCH_NUMBER() AS mn, FIRST(id) AS start_id, LAST(id) AS end_id
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A{1,4}? B)
    DEFINE A AS TRUE, B AS id % 3 = 0
) ORDER BY mn";
    let values = (1..=33)
        .map(|id| format!("({id})"))
        .collect::<Vec<_>>()
        .join(",");
    let expected = (1..33)
        .map(|start| format!("{start} {start} {}", start + 3 - start % 3))
        .collect::<Vec<_>>();
    for disable_halo in [false, true] {
        let mut config = MatchRecognizeConfig::default();
        config.scheduler.parallel_no_partition_min_rows_per_task = 4;
        config.diagnostics.disable_parallel_no_partition = disable_halo;
        let ctx = ConfidenceContextBuilder::new(4, 4, config)
            .with_table(ConfidenceTableSetup::new(
                "reluctant Halo boundaries",
                "CREATE TABLE reluctant_halo (id BIGINT)",
                format!("INSERT INTO reluctant_halo VALUES {values}"),
            ))
            .build()
            .await?;
        let label = format!("bounded reluctant, disable_halo={disable_halo}");
        let plan = explain_text(&ctx, QUERY, &label).await?;
        assert_eq!(
            plan.contains("HaloChunkExec:"),
            !disable_halo,
            "{label}\n{plan}"
        );
        // From start 5, the earlier B at row 6 must beat the B at row 9
        // in the Halo lookahead. Other starts need that lookahead to match.
        assert_eq!(
            run_query_lines(&ctx, QUERY, &label).await?,
            expected,
            "{label}"
        );
    }
    Ok(())
}
