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

//! Anchor preparation and retained exact fallback routes on complete results.

use super::*;
#[allow(unused_imports)]
use datafusion::arrow::array::{DictionaryArray, Int8Array, TimestampNanosecondArray};
use datafusion::arrow::datatypes::Int8Type;
use datafusion::datasource::MemTable;

async fn context_with_rows(
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
    partitions: usize,
    route: RouteConfig,
) -> TestResult<SessionContext> {
    let ctx =
        ConfidenceContextBuilder::new(1, partitions, route.match_recognize_config())
            .build()
            .await?;
    ctx.register_table(
        "anchor_events",
        Arc::new(MemTable::try_new(schema, vec![batches])?),
    )?;
    Ok(ctx)
}

fn anchor_query(predicate: &str) -> String {
    format!(
        "SELECT part, first_ord, last_ord, b_ord, n FROM anchor_events
        MATCH_RECOGNIZE (PARTITION BY part ORDER BY ord
          MEASURES FIRST(A.ord) AS first_ord, LAST(A.ord) AS last_ord,
            FIRST(B.ord) AS b_ord, COUNT(A.*) AS n
          ONE ROW PER MATCH PATTERN (A* B)
          DEFINE A AS phase = 0, B AS phase = 1 AND ({predicate}))"
    )
}

/// Select the physical input subtree of this query's single matcher. Output
/// MEASURES can independently use __mr_expr_* aliases above that boundary.
fn matcher_input_plan(explain: &str) -> String {
    let lines = explain.lines().collect::<Vec<_>>();
    let matcher = lines
        .iter()
        .position(|line| line.contains("MatchRecognizePatternExec:"))
        .expect("the query must retain a physical matcher");
    let depth = |line: &str| {
        line.split_once(')').map(|(_, body)| {
            body.chars()
                .take_while(|character| *character == '-')
                .count()
        })
    };
    let matcher_depth = depth(lines[matcher]).expect("numbered matcher plan line");
    lines[matcher + 1..]
        .iter()
        .copied()
        .take_while(|line| depth(line).is_some_and(|depth| depth > matcher_depth))
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_no_prepared_anchor_input(explain: &str, label: &str) {
    let input = matcher_input_plan(explain);
    assert!(
        !input.is_empty(),
        "{label}: physical matcher input is missing\n{explain}"
    );
    assert!(
        !input.contains("__mr_expr_"),
        "{label}: a declined anchor value was prepared below the matcher\n{input}"
    );
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE/IN expressions differently from DataFusion 56 (PR #25187), altering route expectations.
/*
#[tokio::test(flavor = "multi_thread")]
async fn safe_anchor_bounds_prepare_once_and_preserve_complete_results() -> TestResult<()>
{
    for (data_type, arithmetic) in [
        (DataType::Float64, "{nav} * CAST(1.05 AS DOUBLE)"),
        (DataType::Float32, "{nav} * CAST(1.05 AS REAL)"),
        (
            DataType::Decimal128(15, 2),
            "{nav} + CAST(1.00 AS DECIMAL(15,2))",
        ),
        (
            DataType::Decimal128(15, 2),
            "CAST(1.00 AS DECIMAL(15,2)) - {nav}",
        ),
    ] {
        let floating = matches!(data_type, DataType::Float32 | DataType::Float64);
        let reverse = arithmetic.starts_with("CAST");
        let mut values = vec![
            Some(10.0),
            Some(11.0),
            Some(0.0),
            Some(0.0),
            None,
            Some(0.0),
            Some(-10.0),
            Some(0.0),
            Some(-0.0),
            Some(0.0),
            Some(if floating { f64::NAN } else { 100.0 }),
            Some(0.0),
            Some(20.0),
            Some(0.0),
        ];
        // Index 8 is partition 5's A row; index 9 is its B row.
        // NaN and signed zero remain values, rather than becoming absent anchors.
        if !floating {
            values[8] = Some(0.0);
        }
        let mut probes = if floating {
            vec![
                0.0,
                0.0,
                11.0,
                1.0,
                0.0,
                1.0,
                0.0,
                -10.5,
                0.0,
                -0.0,
                0.0,
                f64::NAN,
                0.0,
                99.0,
            ]
        } else if reverse {
            vec![
                0.0, 0.0, -9.5, 1.0, 0.0, 1.0, 0.0, 11.0, 0.0, 1.0, 0.0, -99.0, 0.0, 99.0,
            ]
        } else {
            vec![
                0.0, 0.0, 11.5, 1.0, 0.0, 1.0, 0.0, -9.0, 0.0, 1.0, 0.0, 101.0, 0.0, 99.0,
            ]
        };
        if data_type == DataType::Float32 {
            // At Float32 width, 100 * 1.05 is 104.99999237060547. A
            // calculation widened to Float64 would instead accept probe 105.
            values[12] = Some(100.0);
            probes[13] = 105.0;
        }
        let numeric = |values: Vec<Option<f64>>| -> TestResult<ArrayRef> {
            Ok(match data_type {
                DataType::Float64 => Arc::new(Float64Array::from(values)) as ArrayRef,
                DataType::Float32 => Arc::new(Float32Array::from_iter(
                    values
                        .into_iter()
                        .map(|value| value.map(|value| value as f32)),
                )),
                DataType::Decimal128(precision, scale) => Arc::new(
                    Decimal128Array::from_iter(
                        values
                            .into_iter()
                            .map(|value| value.map(|value| (value * 100.0) as i128)),
                    )
                    .with_precision_and_scale(precision, scale)?,
                ),
                _ => unreachable!(),
            })
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("part", DataType::Int32, false),
            Field::new("ord", DataType::Int32, false),
            Field::new("phase", DataType::Int32, false),
            Field::new("value", data_type.clone(), true),
            Field::new("probe", data_type.clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![
                    1, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
                ])),
                Arc::new(Int32Array::from(vec![
                    1, 2, 3, 1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
                ])),
                Arc::new(Int32Array::from(vec![
                    0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                ])),
                numeric(values)?,
                numeric(probes.into_iter().map(Some).collect())?,
            ],
        )?;
        let first = arithmetic.replace("{nav}", "FIRST(A.value)");
        let last = arithmetic.replace("{nav}", "LAST(A.value)");
        let query = anchor_query(&format!(
            "(probe <= {first} AND probe <= {last})
             OR (part IN (2,3) AND ({first}) IS NULL AND ({last}) IS NULL)"
        ));
        // Partition 1's probe is strictly between the prepared bounds:
        // 10.5 < 11 < 11.55, 11 < 11.5 < 12, or -10 < -9.5 < -9.
        // Reversing the arithmetic reverses FIRST/LAST's ordering.
        let asymmetric = anchor_query(&if reverse {
            format!("part = 1 AND {last} < probe AND probe < {first}")
        } else {
            format!("part = 1 AND {first} < probe AND probe < {last}")
        });
        for partitions in [1, 2] {
            let label = format!("{data_type:?}/{arithmetic}/{partitions}");
            let batches = || {
                (0..batch.num_rows())
                    .map(|row| batch.slice(row, 1))
                    .collect()
            };
            let prepared = context_with_rows(
                Arc::clone(&schema),
                batches(),
                partitions,
                RouteConfig::Default,
            )
            .await?;
            let original = context_with_rows(
                Arc::clone(&schema),
                batches(),
                partitions,
                RouteConfig::NoManagedAggregates,
            )
            .await?;
            let actual = run_query_lines_sorted(&prepared, &query, &label).await?;
            let mut expected = sorted_rows(&[
                "2 NULL NULL 1 0",
                "3 1 1 2 1",
                "4 1 1 2 1",
                "5 1 1 2 1",
                "6 1 1 2 1",
            ]);
            if !reverse {
                // Both upper bounds accept only after restarting at the second A.
                expected.push("1 2 2 3 1".to_string());
                expected.sort();
            }
            assert_eq!(actual, expected, "{label}");
            assert_eq!(
                actual,
                run_query_lines_sorted(&original, &query, &label).await?,
                "{label}: original-expression Deferred reference differs"
            );
            let plan = explain_text(&prepared, &query, &label).await?;
            assert_plan_fragments(
                &label,
                &plan,
                &[
                    "B: Incremental{vm:fallback:",
                    "first_value(__mr_expr_0)@A:Registers",
                    "last_value(__mr_expr_0)@A:Registers",
                ],
            );
            assert!(
                !match_recognize_line(&plan).contains("@A:Accumulator"),
                "{plan}"
            );
            let prepared_input = matcher_input_plan(&plan);
            assert!(
                prepared_input.contains(" as __mr_expr_0"),
                "{label}: the shared anchor expression must be calculated below the matcher\n{prepared_input}"
            );
            let reference_plan = explain_text(&original, &query, &label).await?;
            assert_plan_fragments(&label, &reference_plan, &["B: Deferred"]);
            assert_no_prepared_anchor_input(&reference_plan, &label);

            let asymmetric_rows =
                run_query_lines_sorted(&prepared, &asymmetric, &label).await?;
            assert_eq!(asymmetric_rows, sorted_rows(&["1 1 2 3 2"]), "{label}");
            assert_eq!(
                asymmetric_rows,
                run_query_lines_sorted(&original, &asymmetric, &label).await?,
                "{label}: asymmetric Deferred reference differs"
            );
            let asymmetric_plan = explain_text(&prepared, &asymmetric, &label).await?;
            assert_plan_fragments(
                &label,
                &asymmetric_plan,
                &[
                    "first_value(__mr_expr_0)@A:Registers",
                    "last_value(__mr_expr_0)@A:Registers",
                ],
            );
        }
    }
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn declined_anchor_shapes_retain_original_evaluation_scope() -> TestResult<()> {
    for (label, input, value, probe, predicate, backend, evaluator) in [
        (
            "integer addition",
            "(1,1,0,'10','11'),(1,2,1,'11','11'),(1,3,9,'9223372036854775807','0')",
            "CAST(raw_value AS BIGINT)",
            "CAST(raw_probe AS BIGINT)",
            "probe <= FIRST(A.value) + CAST(1 AS BIGINT)",
            "@A:Registers",
            "vm:direct-expr",
        ),
        (
            "Decimal128 multiplication",
            "(1,1,0,'10','10.50'),(1,2,1,'11','10.50'),(1,3,9,'100','0')",
            "CAST(raw_value AS DECIMAL(20,2))",
            "CAST(raw_probe AS DECIMAL(20,2))",
            "probe <= FIRST(A.value) * CAST(1.05 AS DECIMAL(19,2))",
            "@A:Registers",
            "vm:direct-expr",
        ),
        (
            "unsafe text cast",
            "(1,1,0,'10','11'),(1,2,1,'11','11'),(1,3,9,'not an integer','0')",
            "raw_value",
            "CAST(raw_probe AS BIGINT)",
            "probe <= CAST(FIRST(A.value) AS BIGINT) + 1",
            "@A:Accumulator",
            "vm:fallback:",
        ),
    ] {
        let query = format!("WITH raw(part,ord,phase,raw_value,raw_probe) AS (VALUES {input}),
            anchor_events AS (SELECT part,ord,phase,{value} AS value,{probe} AS probe FROM raw)
            {}", anchor_query(predicate));
        for partitions in [1, 2] {
            let prepared = ConfidenceContextBuilder::new(
                1,
                partitions,
                RouteConfig::Default.match_recognize_config(),
            )
            .build()
            .await?;
            let original = ConfidenceContextBuilder::new(
                1,
                partitions,
                RouteConfig::NoManagedAggregates.match_recognize_config(),
            )
            .build()
            .await?;
            let actual = run_query_lines_sorted(&prepared, &query, label).await?;
            assert_eq!(actual, sorted_rows(&["1 1 1 2 1"]), "{label}");
            assert_eq!(
                actual,
                run_query_lines_sorted(&original, &query, label).await?,
                "{label}"
            );
            let plan = explain_text(&prepared, &query, label).await?;
            assert_plan_fragments(label, &plan, &[backend, evaluator]);
            assert_plan_fragments(label, &plan, &["first_value(anchor_events.value)@A:"]);
            assert_no_prepared_anchor_input(&plan, label);
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn unsupported_anchor_null_treatment_remains_an_explicit_planning_error()
-> TestResult<()> {
    let query = format!(
        "WITH anchor_events(part,ord,phase,value,probe) AS (
        VALUES (1,1,0,CAST(NULL AS DOUBLE),0.0), (1,2,0,10.0,0.0), (1,3,1,11.0,10.5))
        {}",
        anchor_query("probe <= (FIRST(A.value) IGNORE NULLS) * CAST(1.05 AS DOUBLE)")
    );
    for route in [RouteConfig::Default, RouteConfig::NoManagedAggregates] {
        let ctx = ConfidenceContextBuilder::new(1, 1, route.match_recognize_config())
            .build()
            .await?;
        let error = ctx
            .sql(&query)
            .await
            .expect_err("explicit NULL treatment is unsupported");
        assert!(
            error
                .to_string()
                .contains("does not support null treatment"),
            "{error}"
        );
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE/IN expressions differently from DataFusion 56 (PR #25187), altering route expectations.
/*
#[tokio::test(flavor = "multi_thread")]
async fn temporal_bounds_remain_lazy_for_unmatched_overflow_rows() -> TestResult<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("phase", DataType::Int32, false),
        Field::new(
            "ts",
            DataType::Timestamp(datafusion::arrow::datatypes::TimeUnit::Nanosecond, None),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 3, 3])),
            Arc::new(Int32Array::from(vec![1, 2, 3, 1, 1, 2])),
            Arc::new(Int32Array::from(vec![0, 1, 9, 1, 0, 1])),
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(0),
                Some(1_000_000_000),
                Some(i64::MAX),
                Some(1_000_000_000),
                None,
                Some(1_000_000_000),
            ])),
        ],
    )?;
    let query = anchor_query(
        "ts <= FIRST(A.ts) + INTERVAL '1' HOUR
        OR (part IN (2,3) AND FIRST(A.ts) IS NULL)",
    );
    for partitions in [1, 2] {
        let batches = || {
            (0..batch.num_rows())
                .map(|row| batch.slice(row, 1))
                .collect()
        };
        let prepared = context_with_rows(
            Arc::clone(&schema),
            batches(),
            partitions,
            RouteConfig::Default,
        )
        .await?;
        let original = context_with_rows(
            Arc::clone(&schema),
            batches(),
            partitions,
            RouteConfig::NoManagedAggregates,
        )
        .await?;
        let actual =
            run_query_lines_sorted(&prepared, &query, "lazy temporal bound").await?;
        assert_eq!(
            actual,
            sorted_rows(&["1 1 1 2 1", "2 NULL NULL 1 0", "3 1 1 2 1"])
        );
        assert_eq!(
            actual,
            run_query_lines_sorted(&original, &query, "temporal reference").await?
        );
        let plan = explain_text(&prepared, &query, "lazy temporal route").await?;
        assert_plan_fragments(
            "lazy temporal route",
            &plan,
            &["B: Incremental{vm:fallback:", "@A:Registers"],
        );
        assert_plan_fragments(
            "lazy temporal operands",
            &plan,
            &[
                "first_value(anchor_events.ts)@A:Registers",
                " + IntervalMonthDayNano",
            ],
        );
        assert_no_prepared_anchor_input(&plan, "lazy temporal bound");
    }
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn string_correlation_compares_values_across_dictionaries_batches_and_partitions()
-> TestResult<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new(
            "product",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        ),
    ]));
    let rows = [
        (1, 1, "view", Some("x")),
        (1, 2, "noise", Some("y")),
        (1, 3, "cart", Some("x")),
        (1, 4, "view", Some("")),
        (1, 5, "cart", Some("")),
        (1, 6, "view", None),
        (1, 7, "cart", None),
        (1, 8, "view", Some("x")),
        (1, 9, "cart", Some("y")),
        (2, 1, "view", Some("x")),
        (2, 2, "cart", Some("x")),
    ];
    let mut batches = Vec::new();
    for (row, (part, ord, tag, product)) in rows.into_iter().enumerate() {
        // Equal strings deliberately have different keys in different batches;
        // the empty string is a valid value and NULL has no dictionary key.
        let dictionary = if row % 2 == 0 {
            vec!["x", "y", ""]
        } else {
            vec!["", "y", "x"]
        };
        let key = product.map(|value| {
            dictionary.iter().position(|known| *known == value).unwrap() as i8
        });
        let product = DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![key]),
            Arc::new(StringArray::from(dictionary)),
        )?;
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![part])),
                Arc::new(Int32Array::from(vec![ord])),
                Arc::new(StringArray::from(vec![tag])),
                Arc::new(product),
            ],
        )?);
    }
    const QUERY: &str = "SELECT part, start_ord, cart_ord FROM anchor_events
        MATCH_RECOGNIZE (PARTITION BY part ORDER BY ord
          MEASURES FIRST(V.ord) AS start_ord, FIRST(C.ord) AS cart_ord
          ONE ROW PER MATCH PATTERN (V G*? C)
          DEFINE V AS tag = 'view', G AS tag = 'noise',
            C AS tag = 'cart' AND product = FIRST(V.product))";
    for partitions in [1, 2] {
        let exact = context_with_rows(
            Arc::clone(&schema),
            batches.clone(),
            partitions,
            RouteConfig::Default,
        )
        .await?;
        let original = context_with_rows(
            Arc::clone(&schema),
            batches.clone(),
            partitions,
            RouteConfig::NoManagedAggregates,
        )
        .await?;
        let actual =
            run_query_lines_sorted(&exact, QUERY, "dictionary correlation").await?;
        assert_eq!(actual, sorted_rows(&["1 1 3", "1 4 5", "2 1 2"]));
        assert_eq!(
            actual,
            run_query_lines_sorted(&original, QUERY, "dictionary reference").await?
        );
        let plan = explain_text(&exact, QUERY, "dictionary route").await?;
        assert_plan_fragments(
            "dictionary route",
            &plan,
            &["C: Incremental{vm:fallback:", "@V:Accumulator"],
        );
    }
    Ok(())
}
