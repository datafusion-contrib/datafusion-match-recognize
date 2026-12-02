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

use super::support::*;

#[tokio::test(flavor = "multi_thread")]
async fn managed_define_source_survives_optimization_and_substrait() -> TestResult<()> {
    let case = RoundTripCase {
        name: "managed_define_projection_source_export",
        query: "
SELECT part, match_no, start_ord, end_ord, b_qty
FROM optimizer_source_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        CAST(COALESCE(SUM(B.qty), 0) AS BIGINT) AS b_qty
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C' AND SUM(B.qty) >= 5
)
ORDER BY part, match_no",
        expected_rows: &["1 1 1 4 5", "1 2 5 7 5", "2 1 1 3 5"],
        match_number_check: MatchNumberCheck::Dense(DenseCheck {
            key_columns: 1,
            match_number_column: 1,
        }),
        expected_plan_fragments: &[
            "MatchRecognizePatternExec",
            "C: Incremental",
            "managed_aggregates=[",
        ],
    };
    for configuration in [
        RoundTripConfig::Default,
        RoundTripConfig::RuntimeAbsentSymbolPruningDisabled,
    ] {
        let context = setup_context(configuration).await?;
        let rows = run_query_lines_sorted(&context, case.query, case.name).await?;
        assert_eq!(rows, sorted_rows(case.expected_rows));
        assert_match_numbers(&rows, case.name, case.match_number_check);
        assert_plan_fragments(
            case.name,
            &explain_text(&context, case.query, case.name).await?,
            case.expected_plan_fragments,
        );
        for optimized in [false, true] {
            assert_substrait_roundtrip_matches(&context, &case, &rows, optimized).await?;
        }
    }
    Ok(())
}
