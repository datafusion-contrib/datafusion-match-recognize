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

use crate::support::confidence;

use confidence::{
    AGGREGATE_NONEMPTY_ROWS, AGGREGATE_ONE_TWO_B_ROWS, AGGREGATE_PAIR_ROWS,
    AGGREGATE_SINGLE_B_ROWS, AggregateMatrixFamily, ConfidenceContextBuilder,
    DefineClause, MatrixSkipMode, TestResult, assert_plan_fragments, explain_text,
    match_recognize_line, run_aggregate_matrix, run_query_with_plan,
};
use datafusion::arrow::array::{
    Array, DictionaryArray, Int8Array, Int32Array, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Int8Type, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion_match_recognize::MatchRecognizeConfig;
use std::sync::Arc;

// The B-price sequences [104, 109] and [72, NULL, 77] exceed all three limits.
const VARIANCE_AND_STDDEV_ROWS: &[&str] = &[
    "1 1 5 7 3",
    "1 2 8 11 4",
    "2 1 1 3 3",
    "2 2 4 7 4",
    "3 1 6 8 3",
];

// Every family retains candidate evaluation. COUNT also pins rejection of the
// first B and empty-match output through ordinary aggregate evaluation, without
// algebraic count-bound proofs. Terminal and weighted cases cover NULL/empty state
// and rejecting transitions rather than replaying all pairs.
#[tokio::test(flavor = "multi_thread")]
async fn aggregate_tiers_cover_family_shape_outputs_and_routes() -> TestResult<()> {
    use DefineClause::{B, BStep, C, CStep};
    let family = AggregateMatrixFamily::new;
    let families = [
        family(
            "counted_price",
            BStep(|step| format!("COUNT(B.price) >= {}", step + 1)),
            &[
                (0, AGGREGATE_NONEMPTY_ROWS),
                (1, &[]),
                (2, &[]),
                (3, &["2 1 8 9 2"]),
                (4, &["2 1 8 9 2"]),
            ],
            "B: Incremental",
            "@B:Registers",
        ),
        family(
            "weighted_sum",
            BStep(|step| format!("SUM(B.price * B.qty) <= {}", 500 + 125 * step)),
            &[
                (0, &["1 1 5 7 3", "2 1 1 3 3", "3 1 1 5 5", "3 2 6 8 3"]),
                (2, AGGREGATE_PAIR_ROWS),
            ],
            "B: Incremental",
            "@B:Registers",
        ),
        family(
            "decimal_average_terminal",
            CStep(|step| {
                format!(
                    "(AVG(B.dec_amount) IS NULL OR AVG(B.dec_amount) >= {}.00)",
                    85 + 5 * step
                )
            }),
            &[
                (0, AGGREGATE_ONE_TWO_B_ROWS),
                (3, &["1 1 5 7 3", "2 1 8 9 2"]),
                (
                    4,
                    &[
                        "1 1 1 4 4",
                        "1 2 5 7 3",
                        "1 3 8 11 4",
                        "2 1 4 7 4",
                        "2 2 8 9 2",
                    ],
                ),
            ],
            "C: Incremental",
            "@B:Registers",
        ),
        family(
            "decimal_minimum_terminal",
            CStep(|step| {
                format!(
                    "(MIN(B.dec_amount) IS NULL OR MIN(B.dec_amount) >= {}.00)",
                    90 + 5 * step
                )
            }),
            &[
                (
                    0,
                    &[
                        "1 1 1 4 4",
                        "1 2 5 7 3",
                        "1 3 8 11 4",
                        "2 1 1 3 3",
                        "2 2 4 7 4",
                    ],
                ),
                (4, &["1 1 5 7 3", "1 2 8 11 4", "2 1 4 7 4", "2 2 8 9 2"]),
            ],
            "C: Incremental",
            "@B:Registers",
        ),
        family(
            "population_variance",
            B("(VAR_POP(B.price) IS NULL OR VAR_POP(B.price) <= 5)"),
            &[(0, VARIANCE_AND_STDDEV_ROWS)],
            "B: Incremental",
            "@B:Registers",
        ),
        family(
            "sample_variance",
            B("(VAR_SAMP(B.price) IS NULL OR VAR_SAMP(B.price) <= 10)"),
            &[(0, VARIANCE_AND_STDDEV_ROWS)],
            "B: Incremental",
            "@B:Registers",
        ),
        family(
            "sample_stddev_terminal",
            C("(STDDEV_SAMP(B.price) IS NULL OR STDDEV_SAMP(B.price) <= 3)"),
            &[(0, VARIANCE_AND_STDDEV_ROWS)],
            "C: Incremental",
            "@B:Registers",
        ),
        family(
            "boolean_and_terminal",
            C("BOOL_AND(B.flag) = TRUE"),
            &[(0, AGGREGATE_SINGLE_B_ROWS), (2, &[])],
            "C: Incremental",
            "@B:Registers",
        ),
        // The zero-B run in partition 2 must fail because BOOL_OR returns NULL.
        family(
            "boolean_or_terminal",
            C("BOOL_OR(B.flag) = TRUE"),
            &[(4, AGGREGATE_NONEMPTY_ROWS)],
            "C: Incremental",
            "@B:Registers",
        ),
        family(
            "bit_and",
            B("BIT_AND(B.mask) > 0"),
            &[(
                0,
                &[
                    "1 1 1 4 4",
                    "1 2 5 7 3",
                    "2 1 1 3 3",
                    "2 2 4 7 4",
                    "3 1 6 8 3",
                ],
            )],
            "B: Incremental",
            "@B:Accumulator",
        ),
        family(
            "bit_xor_terminal",
            C("BIT_XOR(B.mask) = 1"),
            &[(0, &["1 1 1 4 4"]), (4, &["1 1 1 4 4"])],
            "C: Incremental",
            "@B:Accumulator",
        ),
        // The false-flag NULL price is selected by the filter but must not
        // count. Other segments supply true and false terminal outcomes.
        family(
            "filtered_count_terminal",
            C("COUNT(B.price) FILTER (WHERE NOT B.flag) >= 1"),
            &[(0, &["1 1 1 4 4", "1 2 8 11 4", "2 1 4 7 4"])],
            "C: Incremental",
            "@B:Registers",
        ),
    ];
    run_aggregate_matrix("aggregate tier matrix", MatrixSkipMode::Shape, &families).await
}

#[tokio::test]
async fn explain_preserves_distinct_quoted_aggregate_owners() -> TestResult<()> {
    let context = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let query = r#"
        WITH t AS (SELECT 1 AS id, 5 AS v UNION ALL SELECT 2, 8)
        SELECT * FROM t MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES MATCH_NUMBER() AS m
            PATTERN ("ß" "ss")
            DEFINE "ß" AS SUM("ß".v) > 0, "ss" AS MAX("ss".v) > 0
        )"#;
    let case = "quoted aggregate owners";
    let explain = explain_text(&context, query, case).await?;
    assert_plan_fragments(
        case,
        match_recognize_line(&explain),
        &["sum(t.v)@ß:", "max(t.v)@SS:"],
    );
    Ok(())
}

#[tokio::test]
async fn count_define_skips_logical_dictionary_nulls() -> TestResult<()> {
    let query = "
        SELECT ord FROM dictionary_events
        MATCH_RECOGNIZE (
            ORDER BY ord ALL ROWS PER MATCH PATTERN (A)
            DEFINE A AS COUNT(A.value) = 0
        )
        ORDER BY ord";

    for (nullable, last_key, expected) in
        [(true, None, &["1", "3"][..]), (false, Some(0), &["1"][..])]
    {
        // Row 1 has a valid key pointing at NULL in both schema variants.
        let values = DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![Some(1), Some(0), last_key]),
            Arc::new(StringArray::from(vec![Some("present"), None])),
        )?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("ord", DataType::Int32, false),
            Field::new("value", values.data_type().clone(), nullable),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(values)],
        )?;
        for (disable_registers, backend) in
            [(false, "@A:Registers"), (true, "@A:Accumulator")]
        {
            let mut config = MatchRecognizeConfig::default();
            config.diagnostics.disable_register_aggregate_backend = disable_registers;
            let context = ConfidenceContextBuilder::new(8, 1, config).build().await?;
            context.register_batch("dictionary_events", batch.clone())?;

            let label = format!("{backend}, nullable={nullable}");
            let (rows, plan) = run_query_with_plan(&context, query, &label).await?;
            let explain = datafusion::physical_plan::displayable(plan.as_ref())
                .indent(true)
                .to_string();
            assert!(
                match_recognize_line(&explain).contains(backend),
                "{label}: {explain}"
            );
            assert_eq!(rows, expected, "{label}");
        }
    }
    Ok(())
}
