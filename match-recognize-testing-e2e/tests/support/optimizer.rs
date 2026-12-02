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

#![allow(dead_code)]
pub(crate) use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
pub(crate) use datafusion::logical_expr::LogicalPlan;
pub(crate) use datafusion::prelude::SessionContext;
pub(crate) use datafusion_match_recognize::test_support::MatchRecognize;
pub(crate) use datafusion_match_recognize::{
    MatchRecognizeConfig,
    substrait::{
        MATCH_RECOGNIZE_TYPE_URL, from_substrait_plan_with_match_recognize,
        to_substrait_plan_with_match_recognize,
    },
};
pub(crate) use datafusion_sqllogictest::convert_batches;
pub(crate) use std::collections::{BTreeMap, BTreeSet};
pub(crate) use tokio::time::timeout;

#[path = "confidence.rs"]
pub(crate) mod confidence;

pub(crate) use confidence::{
    ConfidenceContextBuilder, ConfidenceTableSetup, QUERY_TIMEOUT, TestResult,
    assert_plan_fragments, collect_match_numbers, explain_text, run_query_lines_sorted,
    sorted_rows, test_error, validate_dense_match_numbers,
};

pub(crate) const CREATE_ROUNDTRIP_EVENTS_TABLE: &str = "
CREATE TABLE optimizer_source_events (
    part INT,
    ord INT,
    phase VARCHAR,
    qty INT,
    price INT
)";

pub(crate) const INSERT_ROUNDTRIP_EVENTS: &str = "
INSERT INTO optimizer_source_events VALUES
    (1, 1, 'A', 1, 100),
    (1, 2, 'B', 2, 104),
    (1, 3, 'B', 3, 107),
    (1, 4, 'C', 1, 110),
    (1, 5, 'A', 1, 120),
    (1, 6, 'B', 5, 125),
    (1, 7, 'C', 1, 130),
    (1, 8, 'D', 1, 140),
    (2, 1, 'A', 1, 200),
    (2, 2, 'B', 5, 205),
    (2, 3, 'C', 1, 210),
    (2, 4, 'D', 1, 215)
";

pub(crate) const CREATE_ROUNDTRIP_PATTERN_TABLE: &str = "
CREATE TABLE optimizer_source_pattern_events (
    part INT,
    ord INT,
    tag VARCHAR,
    score INT
)";

pub(crate) const INSERT_ROUNDTRIP_PATTERN_EVENTS: &str = "
INSERT INTO optimizer_source_pattern_events VALUES
    (1, 1, 'S', 5),
    (1, 2, 'A', 10),
    (1, 3, 'X', 11),
    (1, 4, 'B', 20),
    (1, 5, 'C', 30),
    (1, 6, 'A', 12),
    (1, 7, 'B', 22),
    (1, 8, 'C', 32),
    (2, 1, 'A', 13),
    (2, 2, 'X', 14),
    (2, 3, 'B', 24),
    (2, 4, 'C', 34),
    (2, 5, 'E', 40)
";

pub(crate) const DISTINCT_SOURCE_TOPK_QUERY: &str = "
WITH source AS (
    SELECT column1 AS x FROM (VALUES (1), (2), (3)) GROUP BY column1
)
SELECT x
FROM source
MATCH_RECOGNIZE (
    ORDER BY x
    ALL ROWS PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A)
    DEFINE A AS x > 1
)
ORDER BY x
LIMIT 1
";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RoundTripConfig {
    Default,
    RuntimeAbsentSymbolPruningDisabled,
}

#[derive(Clone, Copy)]
pub(crate) struct RoundTripCase {
    pub(crate) name: &'static str,
    pub(crate) query: &'static str,
    pub(crate) expected_rows: &'static [&'static str],
    pub(crate) match_number_check: MatchNumberCheck,
    pub(crate) expected_plan_fragments: &'static [&'static str],
}

#[derive(Clone, Copy)]
pub(crate) enum MatchNumberCheck {
    Dense(DenseCheck),
    Exact(ExactMatchNumbers),
}

#[derive(Clone, Copy)]
pub(crate) struct DenseCheck {
    pub(crate) key_columns: usize,
    pub(crate) match_number_column: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ExactMatchNumbers {
    pub(crate) key_columns: usize,
    pub(crate) match_number_column: usize,
    pub(crate) expected_by_key: &'static [(&'static str, &'static [i64])],
}

pub(crate) fn roundtrip_cases() -> &'static [RoundTripCase] {
    &[
        RoundTripCase {
            name: "classifier_filter_preserves_empty_match_numbers",
            query: "SELECT part, ord, n FROM optimizer_source_events MATCH_RECOGNIZE (
                PARTITION BY part ORDER BY ord MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS n
                ALL ROWS PER MATCH SHOW EMPTY MATCHES PATTERN (B*) DEFINE B AS phase = 'B')
                WHERE cls IS NOT NULL ORDER BY part, ord",
            expected_rows: &["1 2 2", "1 3 2", "1 6 5", "2 2 2"],
            match_number_check: MatchNumberCheck::Exact(ExactMatchNumbers {
                key_columns: 1,
                match_number_column: 2,
                expected_by_key: &[("1", &[2, 5]), ("2", &[2])],
            }),
            expected_plan_fragments: &["MatchRecognizePatternExec"],
        },
        RoundTripCase {
            name: "all_rows_omit_empty_metadata_source_export",
            query: "
SELECT part, ord, phase, cls, match_no, seq_no
FROM optimizer_source_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH OMIT EMPTY MATCHES
    PATTERN (B*)
    DEFINE
        B AS phase = 'B'
)
ORDER BY part, match_no, seq_no, ord",
            expected_rows: &["1 2 B B 2 1", "1 3 B B 2 2", "1 6 B B 5 1", "2 2 B B 2 1"],
            match_number_check: MatchNumberCheck::Exact(ExactMatchNumbers {
                key_columns: 1,
                match_number_column: 4,
                expected_by_key: &[("1", &[2, 5]), ("2", &[2])],
            }),
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "rows_per_match=[ALL ROWS PER MATCH OMIT EMPTY MATCHES]",
                "metadata=[__mr_classifier,__mr_match_number,__mr_match_sequence_number]",
            ],
        },
        RoundTripCase {
            name: "exclusion_skip_source_export",
            query: "
SELECT part, ord, tag, cls, match_no, seq_no
FROM optimizer_source_pattern_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A ({- X -}*) B C)
    DEFINE
        A AS tag = 'A',
        X AS tag = 'X',
        B AS tag = 'B',
        C AS tag = 'C'
)
ORDER BY part, match_no, seq_no, ord",
            expected_rows: &[
                "1 2 A A 1 1",
                "1 4 B B 1 3",
                "1 5 C C 1 4",
                "1 6 A A 2 1",
                "1 7 B B 2 2",
                "1 8 C C 2 3",
                "2 1 A A 1 1",
                "2 3 B B 1 3",
                "2 4 C C 1 4",
            ],
            match_number_check: MatchNumberCheck::Dense(DenseCheck {
                key_columns: 1,
                match_number_column: 4,
            }),
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "after_skip=[TO NEXT ROW]",
                "pattern=[A ({- X -}*+) B C]",
            ],
        },
    ]
}

pub(crate) async fn assert_substrait_roundtrip_matches(
    ctx: &SessionContext,
    case: &RoundTripCase,
    baseline_rows: &[String],
    optimized: bool,
) -> TestResult<()> {
    let df = timeout(QUERY_TIMEOUT, ctx.sql(case.query))
        .await
        .map_err(|_| {
            test_error(format!(
                "case {} substrait planning timed out after {QUERY_TIMEOUT:?}",
                case.name
            ))
        })??;
    let state = ctx.state();
    let logical_plan = if optimized {
        state.optimize(df.logical_plan())?
    } else {
        df.logical_plan().clone()
    };
    assert!(
        plan_contains_match_recognize(&logical_plan),
        "case {} logical plan did not contain MatchRecognize\n{}",
        case.name,
        logical_plan.display_indent()
    );

    let substrait_plan = to_substrait_plan_with_match_recognize(&logical_plan, &state)?;
    assert!(
        substrait_plan
            .expected_type_urls
            .iter()
            .any(|url| url == MATCH_RECOGNIZE_TYPE_URL),
        "case {} did not export a MATCH_RECOGNIZE Substrait extension",
        case.name
    );

    let imported_plan =
        from_substrait_plan_with_match_recognize(&state, &substrait_plan).await?;
    assert!(
        plan_contains_match_recognize(&imported_plan),
        "case {} imported Substrait plan did not contain MatchRecognize\n{}",
        case.name,
        imported_plan.display_indent()
    );

    let reexported_plan = to_substrait_plan_with_match_recognize(&imported_plan, &state)?;
    assert!(
        reexported_plan
            .expected_type_urls
            .iter()
            .any(|url| url == MATCH_RECOGNIZE_TYPE_URL),
        "case {} imported plan did not re-export a MATCH_RECOGNIZE Substrait extension",
        case.name
    );

    let imported_df = timeout(QUERY_TIMEOUT, ctx.execute_logical_plan(imported_plan))
        .await
        .map_err(|_| {
            test_error(format!(
                "case {} imported execution planning timed out after {QUERY_TIMEOUT:?}",
                case.name
            ))
        })??;
    let schema = imported_df.schema().as_arrow().clone();
    let batches = timeout(QUERY_TIMEOUT, imported_df.collect())
        .await
        .map_err(|_| {
            test_error(format!(
                "case {} imported execution timed out after {QUERY_TIMEOUT:?}",
                case.name
            ))
        })??;
    let mut imported_rows = convert_batches(schema.as_ref(), batches, false)?
        .into_iter()
        .map(|row| row.join(" "))
        .collect::<Vec<_>>();
    imported_rows.sort();
    assert_eq!(
        imported_rows, baseline_rows,
        "Substrait imported execution changed rows for {}",
        case.name
    );
    assert_match_numbers(&imported_rows, case.name, case.match_number_check);

    Ok(())
}

pub(crate) async fn setup_context(
    roundtrip_config: RoundTripConfig,
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(2, 4, roundtrip_config.match_recognize_config())
        .with_table(ConfidenceTableSetup::new(
            "optimizer source events",
            CREATE_ROUNDTRIP_EVENTS_TABLE,
            INSERT_ROUNDTRIP_EVENTS,
        ))
        .with_table(ConfidenceTableSetup::new(
            "optimizer source pattern events",
            CREATE_ROUNDTRIP_PATTERN_TABLE,
            INSERT_ROUNDTRIP_PATTERN_EVENTS,
        ))
        .build()
        .await
}

impl RoundTripConfig {
    fn match_recognize_config(self) -> MatchRecognizeConfig {
        let mut config = MatchRecognizeConfig::default();
        match self {
            Self::Default => {}
            Self::RuntimeAbsentSymbolPruningDisabled => {
                config.diagnostics.disable_pattern_optimizer = true;
            }
        }
        config
    }
}

pub(crate) fn assert_match_numbers(
    rows: &[String],
    case_name: &str,
    check: MatchNumberCheck,
) {
    match check {
        MatchNumberCheck::Dense(check) => {
            assert_dense_match_numbers(rows, case_name, check)
        }
        MatchNumberCheck::Exact(check) => {
            assert_exact_match_numbers(rows, case_name, check)
        }
    }
}

pub(crate) fn assert_dense_match_numbers(
    rows: &[String],
    case_name: &str,
    check: DenseCheck,
) {
    validate_dense_match_numbers(
        rows,
        case_name,
        check.key_columns,
        check.match_number_column,
    )
    .unwrap_or_else(|message| panic!("{message}"));
}

pub(crate) fn assert_exact_match_numbers(
    rows: &[String],
    case_name: &str,
    check: ExactMatchNumbers,
) {
    let (by_key, failures) = collect_match_numbers(
        rows,
        case_name,
        check.key_columns,
        check.match_number_column,
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let expected = check
        .expected_by_key
        .iter()
        .map(|(key, match_numbers)| {
            (
                (*key).to_string(),
                match_numbers.iter().copied().collect::<BTreeSet<_>>(),
            )
        })
        .collect::<BTreeMap<_, _>>();

    assert_eq!(
        by_key, expected,
        "case {case_name} emitted unexpected match numbers"
    );
}

pub(crate) fn plan_contains_match_recognize(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply(|node| {
        if let LogicalPlan::Extension(extension) = node
            && extension.node.as_any().is::<MatchRecognize>()
        {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}
