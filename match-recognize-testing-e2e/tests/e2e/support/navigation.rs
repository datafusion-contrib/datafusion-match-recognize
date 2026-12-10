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
pub(crate) use datafusion::prelude::SessionContext;
pub(crate) use datafusion_match_recognize::MatchRecognizeConfig;

pub(crate) use super::confidence;

pub(crate) use confidence::{
    ConfidenceContextBuilder, ConfidenceTableSetup, TestResult, explain_text,
    run_query_lines,
};

pub(crate) const CREATE_NAV_TABLE: &str = "
CREATE TABLE navigation_confidence_events (
    part INT,
    ord INT,
    phase VARCHAR,
    price INT
)";

pub(crate) const INSERT_NAV_EVENTS: &str = "
INSERT INTO navigation_confidence_events VALUES
    (1, 1, 'A', 100),
    (1, 2, 'B', 104),
    (1, 3, 'B', 107),
    (1, 4, 'C', 108),
    (1, 5, 'A', 95),
    (1, 6, 'B', 96),
    (1, 7, 'B', 94),
    (1, 8, 'C', 97),
    (1, 9, 'A', 120),
    (1, 10, 'B', 124),
    (1, 11, 'C', 122),
    (1, 12, 'X', 126),
    (2, 1, 'A', 80),
    (2, 2, 'B', 83),
    (2, 3, 'C', 85),
    (2, 4, 'A', 90),
    (2, 5, 'B', 93),
    (2, 6, 'B', 94),
    (2, 7, 'C', 95),
    (2, 8, 'X', 88)
";

#[derive(Clone, Copy)]
pub(crate) struct NavCase {
    pub(crate) name: &'static str,
    pub(crate) query: &'static str,
    pub(crate) expected_rows: &'static [&'static str],
}

#[derive(Clone, Copy)]
pub(crate) struct ExecutionVariant {
    pub(crate) name: &'static str,
    pub(crate) batch_size: usize,
    pub(crate) target_partitions: usize,
}

pub(crate) fn nav_cases() -> &'static [NavCase] {
    &[
        NavCase {
            name: "all_rows_classifier_match_sequence_first_last",
            query: "
SELECT part, ord, phase, cls, match_no, seq_no, start_ord, last_b_ord, anchor_price
FROM navigation_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no,
        FIRST(A.ord) AS start_ord,
        LAST(B.ord) AS last_b_ord,
        FIRST(A.price) AS anchor_price
    ALL ROWS PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B',
        C AS phase = 'C'
)
ORDER BY part, match_no, seq_no, ord",
            expected_rows: &[
                "1 1 A A 1 1 1 NULL 100",
                "1 2 B B 1 2 1 2 100",
                "1 3 B B 1 3 1 3 100",
                "1 4 C C 1 4 1 3 100",
                "1 5 A A 2 1 5 NULL 95",
                "1 6 B B 2 2 5 6 95",
                "1 7 B B 2 3 5 7 95",
                "1 8 C C 2 4 5 7 95",
                "1 9 A A 3 1 9 NULL 120",
                "1 10 B B 3 2 9 10 120",
                "1 11 C C 3 3 9 10 120",
                "2 1 A A 1 1 1 NULL 80",
                "2 2 B B 1 2 1 2 80",
                "2 3 C C 1 3 1 2 80",
                "2 4 A A 2 1 4 NULL 90",
                "2 5 B B 2 2 4 5 90",
                "2 6 B B 2 3 4 6 90",
                "2 7 C C 2 4 4 6 90",
            ],
        },
        NavCase {
            name: "prev_define_monotonic_b",
            query: "
SELECT part, start_ord, end_ord, b_rows, first_b_price, last_b_price, match_no
FROM navigation_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        COUNT(B.*) AS b_rows,
        FIRST(B.price) AS first_b_price,
        LAST(B.price) AS last_b_price,
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND (
            PREV(B.price) IS NULL OR price >= PREV(B.price)
        ),
        C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &[
                "1 1 4 2 104 107 1",
                "1 9 11 1 124 124 2",
                "2 1 3 1 83 83 1",
                "2 4 7 2 93 94 2",
            ],
        },
        NavCase {
            name: "prev_next_overlap_offsets",
            query: "
WITH src AS (
    SELECT *
    FROM navigation_confidence_events
    WHERE part = 1
)
SELECT match_no, seq_no, ord, cls, prev_price, next_price
FROM src
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no,
        CLASSIFIER() AS cls,
        PREV(price, 1, -1) AS prev_price,
        NEXT(price, 1, -1) AS next_price
    ALL ROWS PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A B)
    DEFINE
        A AS TRUE,
        B AS TRUE
)
ORDER BY match_no, seq_no
LIMIT 8",
            expected_rows: &[
                "1 1 1 A -1 104",
                "1 2 2 B 100 107",
                "2 1 2 A 100 107",
                "2 2 3 B 104 108",
                "3 1 3 A 104 108",
                "3 2 4 B 107 95",
                "4 1 4 A 107 95",
                "4 2 5 B 108 96",
            ],
        },
        NavCase {
            name: "first_last_respect_qualifying_nulls",
            query: "
WITH edge_nulls(part, ord, phase, value) AS (
    VALUES
        (1, 1, 'X', CAST(TRUE AS BOOLEAN)),
        (1, 2, 'A', CAST(NULL AS BOOLEAN)),
        (1, 3, 'A', CAST(FALSE AS BOOLEAN)),
        (1, 4, 'B', CAST(TRUE AS BOOLEAN)),
        (1, 5, 'B', CAST(NULL AS BOOLEAN)),
        (1, 6, 'X', CAST(FALSE AS BOOLEAN))
)
SELECT first_a, last_b, last_a, first_b, first_a_ord, last_b_ord
FROM edge_nulls
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(A.value) AS first_a,
        LAST(B.value) AS last_b,
        LAST(A.value) AS last_a,
        FIRST(B.value) AS first_b,
        FIRST(A.ord) AS first_a_ord,
        LAST(B.ord) AS last_b_ord
    ONE ROW PER MATCH
    PATTERN (X A{2} B{2} X)
    DEFINE
        X AS phase = 'X',
        A AS phase = 'A',
        B AS phase = 'B'
)",
            expected_rows: &["NULL NULL false true 2 5"],
        },
        NavCase {
            name: "downstream_first_last_respect_qualifying_nulls",
            query: "
WITH edge_nulls(part, ord, phase, value) AS (
    VALUES
        (1, 1, 'X', CAST(TRUE AS BOOLEAN)),
        (1, 2, 'A', CAST(NULL AS BOOLEAN)),
        (1, 3, 'A', CAST(FALSE AS BOOLEAN)),
        (1, 4, 'B', CAST(TRUE AS BOOLEAN)),
        (1, 5, 'B', CAST(NULL AS BOOLEAN)),
        (1, 6, 'X', CAST(FALSE AS BOOLEAN))
)
SELECT first_a, last_b, last_a, first_b, first_a_ord, last_b_ord, d_ord
FROM edge_nulls
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        FIRST(A.value) AS first_a,
        LAST(B.value) AS last_b,
        LAST(A.value) AS last_a,
        FIRST(B.value) AS first_b,
        FIRST(A.ord) AS first_a_ord,
        LAST(B.ord) AS last_b_ord,
        COUNT(DISTINCT ord) AS d_ord
    ONE ROW PER MATCH
    PATTERN (X A+ B+ X)
    DEFINE
        X AS phase = 'X',
        A AS phase = 'A',
        B AS phase = 'B'
)",
            expected_rows: &["NULL NULL false true 2 5 6"],
        },
        NavCase {
            name: "dictionary_first_last_restore_type_and_nulls",
            query: "
WITH input(part, ord, phase, value) AS (
    VALUES
        (1, 1, 'A', CAST(NULL AS VARCHAR)),
        (1, 2, 'A', 'alpha'),
        (1, 3, 'B', 'beta'),
        (1, 4, 'B', CAST(NULL AS VARCHAR))
),
encoded AS (
    SELECT part, ord, phase,
           arrow_cast(value, 'Dictionary(Int32, Utf8)') AS dict_value
    FROM input
),
matches AS (
    SELECT first_a, last_a, first_b, last_b
    FROM encoded
    MATCH_RECOGNIZE (
        PARTITION BY part
        ORDER BY ord
        MEASURES
            FIRST(A.dict_value) AS first_a,
            LAST(A.dict_value) AS last_a,
            FIRST(B.dict_value) AS first_b,
            LAST(B.dict_value) AS last_b
        ONE ROW PER MATCH
        PATTERN (A{2} B{2})
        DEFINE A AS phase = 'A', B AS phase = 'B'
    )
)
SELECT
    arrow_typeof(first_a),
    arrow_typeof(last_a),
    arrow_typeof(first_b),
    arrow_typeof(last_b),
    first_a, last_a, first_b, last_b
FROM matches",
            expected_rows: &[
                "Dictionary(Int32, Utf8) Dictionary(Int32, Utf8) Dictionary(Int32, Utf8) Dictionary(Int32, Utf8) NULL alpha beta NULL",
            ],
        },
    ]
}

pub(crate) fn execution_variants() -> &'static [ExecutionVariant] {
    &[
        ExecutionVariant {
            name: "batch_8192_partitions_4_default",
            batch_size: 8192,
            target_partitions: 4,
        },
        ExecutionVariant {
            name: "batch_1_partitions_4_default",
            batch_size: 1,
            target_partitions: 4,
        },
        ExecutionVariant {
            name: "batch_1_partitions_1_default",
            batch_size: 1,
            target_partitions: 1,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_default",
            batch_size: 2,
            target_partitions: 4,
        },
        ExecutionVariant {
            name: "batch_3_partitions_2_default",
            batch_size: 3,
            target_partitions: 2,
        },
    ]
}

pub(crate) async fn setup_context(
    batch_size: usize,
    target_partitions: usize,
) -> TestResult<SessionContext> {
    setup_with_config(
        batch_size,
        target_partitions,
        MatchRecognizeConfig::default(),
    )
    .await
}

pub(crate) async fn setup_with_config(
    batch_size: usize,
    target_partitions: usize,
    config: MatchRecognizeConfig,
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(batch_size, target_partitions, config)
        .with_table(ConfidenceTableSetup::new(
            "navigation confidence",
            CREATE_NAV_TABLE,
            INSERT_NAV_EVENTS,
        ))
        .build()
        .await
}
