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
pub(crate) use datafusion_match_recognize::MatchRecognizeConfig;

#[path = "confidence.rs"]
pub(crate) mod confidence;

pub(crate) use confidence::{
    ConfidenceContextBuilder, ConfidenceTableSetup, TestResult, run_query_lines,
};

pub(crate) const CREATE_OUTPUT_VALUES_TABLE: &str = "
CREATE TABLE output_confidence_values (
    part INT,
    ord INT,
    band VARCHAR,
    metric INT
)";

pub(crate) const INSERT_OUTPUT_VALUES: &str = "
INSERT INTO output_confidence_values VALUES
    (1, 1, 'L', 6),
    (1, 2, 'L', 8),
    (1, 3, 'M', 12),
    (1, 4, 'H', 15),
    (1, 5, 'L', 7),
    (1, 6, 'H', 18),
    (1, 7, 'L', 5),
    (1, 8, 'H', 14),
    (1, 9, 'H', 16),
    (2, 1, 'L', 4),
    (2, 2, 'M', 11),
    (2, 3, 'L', 6),
    (2, 4, 'M', 13),
    (2, 5, 'H', 17),
    (2, 6, 'L', 5),
    (2, 7, 'H', 19)
";

pub(crate) const CREATE_OUTPUT_SKIP_TABLE: &str = "
CREATE TABLE output_confidence_skip (
    part INT,
    ord INT,
    phase VARCHAR,
    price INT
)";

pub(crate) const INSERT_OUTPUT_SKIP_EVENTS: &str = "
INSERT INTO output_confidence_skip VALUES
    (1, 1, 'A', 10),
    (1, 2, 'A', 11),
    (1, 3, 'B', 10),
    (1, 4, 'B', 9),
    (1, 5, 'A', 12),
    (1, 6, 'A', 13),
    (1, 7, 'B', 12),
    (1, 8, 'B', 11),
    (1, 9, 'A', 14),
    (2, 1, 'A', 200),
    (2, 2, 'B', 199),
    (2, 3, 'B', 198),
    (2, 4, 'A', 205),
    (2, 5, 'B', 204),
    (2, 6, 'B', 203),
    (2, 7, 'B', 202),
    (2, 8, 'A', 210),
    (2, 9, 'B', 209)
";

pub(crate) const CREATE_OUTPUT_PATTERN_TABLE: &str = "
CREATE TABLE output_confidence_pattern (
    part INT,
    ord INT,
    tag VARCHAR,
    score INT
)";

pub(crate) const INSERT_OUTPUT_PATTERN_EVENTS: &str = "
INSERT INTO output_confidence_pattern VALUES
    (1, 1, 'S', 5),
    (1, 2, 'A', 10),
    (1, 3, 'B', 20),
    (1, 4, 'B', 22),
    (1, 5, 'C', 32),
    (1, 6, 'A', 11),
    (1, 7, 'X', 40),
    (1, 8, 'B', 21),
    (1, 9, 'C', 34),
    (1, 10, 'A', 12),
    (1, 11, 'B', 23),
    (1, 12, 'E', 50),
    (2, 1, 'S', 6),
    (2, 2, 'A', 13),
    (2, 3, 'B', 24),
    (2, 4, 'C', 33),
    (2, 5, 'A', 14),
    (2, 6, 'X', 41),
    (2, 7, 'B', 25),
    (2, 8, 'C', 35),
    (2, 9, 'E', 51)
";

macro_rules! skip_one_row_query {
    ($skip:literal, $pattern:literal) => {
        concat!(
            "
SELECT part, start_ord, first_b_ord, last_b_ord, b_rows, match_no
FROM output_confidence_skip
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(A.ord) AS start_ord,
        FIRST(B.ord) AS first_b_ord,
        LAST(B.ord) AS last_b_ord,
        COUNT(B.*) AS b_rows,
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    AFTER MATCH SKIP ",
            $skip,
            "
    PATTERN (",
            $pattern,
            ")
    DEFINE
        A AS phase IN ('A', 'B'),
        B AS phase = 'B' AND (
            PREV(B.price) IS NULL OR price <= PREV(B.price)
        )
)
WHERE part = 2
ORDER BY match_no"
        )
    };
}

#[derive(Clone, Copy)]
pub(crate) struct OutputCase {
    pub(crate) name: &'static str,
    pub(crate) query: &'static str,
    pub(crate) expected_rows: &'static [&'static str],
}

#[derive(Clone, Copy)]
pub(crate) struct ExecutionVariant {
    pub(crate) name: &'static str,
    pub(crate) batch_size: usize,
    pub(crate) target_partitions: usize,
    pub(crate) disable_compact_paths: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum OutputFixture {
    Skip,
    Pattern,
}

pub(crate) async fn run_output_cases(
    cases: &[OutputCase],
    extra_fixture: Option<OutputFixture>,
) -> TestResult<()> {
    assert!(!cases.is_empty(), "output case slice is empty");
    for variant in execution_variants() {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_compact_paths = variant.disable_compact_paths;
        let builder =
            output_context_builder(variant.batch_size, variant.target_partitions, config);
        let builder = match extra_fixture {
            Some(OutputFixture::Skip) => builder.with_table(ConfidenceTableSetup::new(
                "output skip",
                CREATE_OUTPUT_SKIP_TABLE,
                INSERT_OUTPUT_SKIP_EVENTS,
            )),
            Some(OutputFixture::Pattern) => {
                builder.with_table(ConfidenceTableSetup::new(
                    "output pattern",
                    CREATE_OUTPUT_PATTERN_TABLE,
                    INSERT_OUTPUT_PATTERN_EVENTS,
                ))
            }
            None => builder,
        };
        let ctx = builder.build().await?;
        for case in cases {
            let label = format!("{} {}", case.name, variant.name);
            let rows = run_query_lines(&ctx, case.query, &label).await?;
            assert_eq!(
                rows, case.expected_rows,
                "output semantics changed for {} under {}",
                case.name, variant.name
            );
        }
    }

    Ok(())
}

pub(crate) const ONE_ROW_LOW_STAR_HIGH_PLUS: OutputCase = OutputCase {
    name: "one_row_low_star_high_plus",
    query: "
SELECT part, start_ord, first_high_ord, last_high_ord, high_rows, match_no
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(LOW.ord) AS start_ord,
        FIRST(HIGH.ord) AS first_high_ord,
        LAST(HIGH.ord) AS last_high_ord,
        COUNT(HIGH.*) AS high_rows,
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (LOW* HIGH+)
    DEFINE
        LOW AS metric < 10,
        HIGH AS metric >= 14
)
ORDER BY part, match_no",
    expected_rows: &[
        "1 NULL 4 4 1 1",
        "1 5 6 6 1 2",
        "1 7 8 9 2 3",
        "2 NULL 5 5 1 1",
        "2 6 7 7 1 2",
    ],
};

pub(crate) const ROWS_PER_MATCH_CASES: &[OutputCase] = &[
    ONE_ROW_LOW_STAR_HIGH_PLUS,
    OutputCase {
        name: "all_rows_show_empty_high_star",
        query: "
SELECT part, ord, band, cls, match_no, seq_no
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH SHOW EMPTY MATCHES
    PATTERN (HIGH*)
    DEFINE
        HIGH AS metric >= 14
)
ORDER BY part, match_no, seq_no, ord",
        expected_rows: &[
            "1 1 L NULL 1 1",
            "1 2 L NULL 2 1",
            "1 3 M NULL 3 1",
            "1 4 H HIGH 4 1",
            "1 5 L NULL 5 1",
            "1 6 H HIGH 6 1",
            "1 7 L NULL 7 1",
            "1 8 H HIGH 8 1",
            "1 9 H HIGH 8 2",
            "1 NULL NULL NULL 9 1",
            "2 1 L NULL 1 1",
            "2 2 M NULL 2 1",
            "2 3 L NULL 3 1",
            "2 4 M NULL 4 1",
            "2 5 H HIGH 5 1",
            "2 6 L NULL 6 1",
            "2 7 H HIGH 7 1",
            "2 NULL NULL NULL 8 1",
        ],
    },
    OutputCase {
        name: "all_rows_omit_empty_high_star",
        query: "
SELECT part, ord, band, cls, match_no, seq_no
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH OMIT EMPTY MATCHES
    PATTERN (HIGH*)
    DEFINE
        HIGH AS metric >= 14
)
ORDER BY part, match_no, seq_no, ord",
        expected_rows: &[
            "1 4 H HIGH 4 1",
            "1 6 H HIGH 6 1",
            "1 8 H HIGH 8 1",
            "1 9 H HIGH 8 2",
            "2 5 H HIGH 5 1",
            "2 7 H HIGH 7 1",
        ],
    },
    OutputCase {
        name: "all_rows_with_unmatched_high_plus",
        query: "
SELECT part, ord, band, cls, match_no, seq_no
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH WITH UNMATCHED ROWS
    PATTERN (HIGH+)
    DEFINE
        HIGH AS metric >= 14
)
ORDER BY part, ord",
        expected_rows: &[
            "1 1 L NULL NULL NULL",
            "1 2 L NULL NULL NULL",
            "1 3 M NULL NULL NULL",
            "1 4 H HIGH 1 1",
            "1 5 L NULL NULL NULL",
            "1 6 H HIGH 2 1",
            "1 7 L NULL NULL NULL",
            "1 8 H HIGH 3 1",
            "1 9 H HIGH 3 2",
            "2 1 L NULL NULL NULL",
            "2 2 M NULL NULL NULL",
            "2 3 L NULL NULL NULL",
            "2 4 M NULL NULL NULL",
            "2 5 H HIGH 1 1",
            "2 6 L NULL NULL NULL",
            "2 7 H HIGH 2 1",
        ],
    },
    OutputCase {
        name: "all_rows_high_plus_prev_next",
        query: "
SELECT part, ord, metric, cls, match_no, seq_no, prev_metric, next_metric
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no,
        PREV(metric, 1, -1) AS prev_metric,
        NEXT(metric, 1, -1) AS next_metric
    ALL ROWS PER MATCH
    PATTERN (HIGH+)
    DEFINE
        HIGH AS metric >= 14
)
ORDER BY part, match_no, seq_no",
        expected_rows: &[
            "1 4 15 HIGH 1 1 12 7",
            "1 6 18 HIGH 2 1 7 5",
            "1 8 14 HIGH 3 1 5 16",
            "1 9 16 HIGH 3 2 14 -1",
            "2 5 17 HIGH 1 1 13 5",
            "2 7 19 HIGH 2 1 5 -1",
        ],
    },
];

pub(crate) const SKIP_CASES: &[OutputCase] = &[
    OutputCase {
        name: "skip_to_next_virtual_end_empty_match_once",
        query: "
SELECT part, match_no, a_rows
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        COUNT(A.*) AS a_rows
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A* $)
    DEFINE A AS false
)
ORDER BY part, match_no",
        expected_rows: &["1 1 0", "2 1 0"],
    },
    OutputCase {
        name: "skip_past_last_one_row",
        query: skip_one_row_query!("PAST LAST ROW", "A B+"),
        expected_rows: &["2 1 2 3 2 1", "2 4 5 7 3 2", "2 8 9 9 1 3"],
    },
    OutputCase {
        name: "skip_to_next_one_row",
        query: skip_one_row_query!("TO NEXT ROW", "A B+"),
        expected_rows: &[
            "2 1 2 3 2 1",
            "2 2 3 3 1 2",
            "2 4 5 7 3 3",
            "2 5 6 7 2 4",
            "2 6 7 7 1 5",
            "2 8 9 9 1 6",
        ],
    },
    // Two A rows put the first B beyond the next-row restart.
    OutputCase {
        name: "skip_to_first_b_one_row",
        query: skip_one_row_query!("TO FIRST B", "A{2} B+"),
        expected_rows: &["2 1 3 3 1 1", "2 3 5 7 3 2", "2 5 7 7 1 3", "2 7 9 9 1 4"],
    },
    // The bounded B run leaves a B available after restarting at the last B.
    OutputCase {
        name: "skip_to_last_b_one_row",
        query: skip_one_row_query!("TO LAST B", "A B{1,2}"),
        expected_rows: &["2 1 2 3 2 1", "2 4 5 6 2 2", "2 6 7 7 1 3", "2 8 9 9 1 4"],
    },
    OutputCase {
        name: "skip_to_next_all_rows_spanning_matches",
        query: "
SELECT part, ord, phase, cls, match_no, seq_no, first_b_ord, last_b_ord
FROM output_confidence_skip
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no,
        FIRST(B.ord) AS first_b_ord,
        LAST(B.ord) AS last_b_ord
    ALL ROWS PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A+ B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND (
            PREV(B.price) IS NULL OR price <= PREV(B.price)
        ),
        C AS phase = 'A'
)
WHERE part = 1
ORDER BY match_no, seq_no, ord",
        expected_rows: &[
            "1 1 A A 1 1 NULL NULL",
            "1 2 A A 1 2 NULL NULL",
            "1 3 B B 1 3 3 3",
            "1 4 B B 1 4 3 4",
            "1 5 A C 1 5 3 4",
            "1 2 A A 2 1 NULL NULL",
            "1 3 B B 2 2 3 3",
            "1 4 B B 2 3 3 4",
            "1 5 A C 2 4 3 4",
            "1 5 A A 3 1 NULL NULL",
            "1 6 A A 3 2 NULL NULL",
            "1 7 B B 3 3 7 7",
            "1 8 B B 3 4 7 8",
            "1 9 A C 3 5 7 8",
            "1 6 A A 4 1 NULL NULL",
            "1 7 B B 4 2 7 7",
            "1 8 B B 4 3 7 8",
            "1 9 A C 4 4 7 8",
        ],
    },
];

pub(crate) const EXCLUSION_CASES: &[OutputCase] = &[
    OutputCase {
        name: "with_unmatched_exclusion_preserves_visible_gaps",
        query: "
SELECT part, ord, metric, cls, match_no, seq_no
FROM output_confidence_values
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH WITH UNMATCHED ROWS
    PATTERN (LOW ({- MID -}*) HIGH)
    DEFINE
        LOW AS metric < 10,
        MID AS metric >= 10 AND metric < 14,
        HIGH AS metric >= 14
)
ORDER BY part, ord",
        expected_rows: &[
            "1 1 6 NULL NULL NULL",
            "1 2 8 LOW 1 1",
            "1 4 15 HIGH 1 3",
            "1 5 7 LOW 2 1",
            "1 6 18 HIGH 2 2",
            "1 7 5 LOW 3 1",
            "1 8 14 HIGH 3 2",
            "1 9 16 NULL NULL NULL",
            "2 1 4 NULL NULL NULL",
            "2 2 11 NULL NULL NULL",
            "2 3 6 LOW 1 1",
            "2 5 17 HIGH 1 3",
            "2 6 5 LOW 2 1",
            "2 7 19 HIGH 2 2",
        ],
    },
    OutputCase {
        name: "exclusion_all_rows_filters_x_and_keeps_sequence_positions",
        query: "
SELECT part, ord, tag, cls, match_no, seq_no
FROM output_confidence_pattern
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH
    PATTERN (A ({- X -}*) B C)
    DEFINE
        A AS tag = 'A',
        X AS tag = 'X',
        B AS tag = 'B',
        C AS tag = 'C'
)
ORDER BY part, match_no, ord",
        expected_rows: &[
            "1 6 A A 1 1",
            "1 8 B B 1 3",
            "1 9 C C 1 4",
            "2 2 A A 1 1",
            "2 3 B B 1 2",
            "2 4 C C 1 3",
            "2 5 A A 2 1",
            "2 7 B B 2 3",
            "2 8 C C 2 4",
        ],
    },
    OutputCase {
        name: "exclusion_one_row_metadata_counts",
        query: "
SELECT part, match_no, excluded_rows_by_metadata, visible_rows_by_metadata, x_rows
FROM output_confidence_pattern
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        SUM(CASE WHEN EXCLUDED() THEN 1 ELSE 0 END) AS excluded_rows_by_metadata,
        SUM(CASE WHEN EXCLUDED() THEN 0 ELSE 1 END) AS visible_rows_by_metadata,
        COUNT(X.*) AS x_rows
    ONE ROW PER MATCH
    PATTERN (A ({- X -}*) B C)
    DEFINE
        A AS tag = 'A',
        X AS tag = 'X',
        B AS tag = 'B',
        C AS tag = 'C'
)
ORDER BY part, match_no",
        expected_rows: &["1 1 1 3 1", "2 1 0 3 0", "2 2 1 3 1"],
    },
];

pub(crate) fn execution_variants() -> &'static [ExecutionVariant] {
    &[
        ExecutionVariant {
            name: "batch_8192_partitions_4_default",
            batch_size: 8192,
            target_partitions: 4,
            disable_compact_paths: false,
        },
        ExecutionVariant {
            name: "batch_1_partitions_1_default",
            batch_size: 1,
            target_partitions: 1,
            disable_compact_paths: false,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_default",
            batch_size: 2,
            target_partitions: 4,
            disable_compact_paths: false,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_no_compact",
            batch_size: 2,
            target_partitions: 4,
            disable_compact_paths: true,
        },
    ]
}

pub(crate) fn output_context_builder(
    batch_size: usize,
    target_partitions: usize,
    config: MatchRecognizeConfig,
) -> ConfidenceContextBuilder {
    ConfidenceContextBuilder::new(batch_size, target_partitions, config).with_table(
        ConfidenceTableSetup::new(
            "output values",
            CREATE_OUTPUT_VALUES_TABLE,
            INSERT_OUTPUT_VALUES,
        ),
    )
}
