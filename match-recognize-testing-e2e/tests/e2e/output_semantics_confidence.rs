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

mod synthetic_row_filters;

use crate::support::output as support;

mod stateful;
use support::confidence::explain_text;
use support::*;

// Disabled on branch-55 (DataFusion 55.3): Arrow 59 Decimal display strips trailing scale zeros (fixed in Arrow 60 / DataFusion 56).
/*
#[tokio::test]
async fn selected_summaries_simplify_with_statement_context() -> TestResult<()> {
    use match_recognize_test_utils::engines::test_cases::parse_test_case_file;
    use std::path::Path;

    let test_cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files");
    let setup =
        parse_test_case_file(&test_cases.join("shared/setup/sql_adapter.slt.part"))?;
    let measures = parse_test_case_file(
        &test_cases
            .join("execution/synthetic/clause/measures/measures__core_variants.slt"),
    )?;
    let defines = parse_test_case_file(&test_cases.join(
        "execution/synthetic/clause/define/define__core_predicates_and_validation.slt",
    ))?;
    for batch_size in [1, 1024] {
        let context =
            ConfidenceContextBuilder::new(batch_size, 1, MatchRecognizeConfig::default())
                .build()
                .await?;
        confidence::run_statement(
            &context,
            "SET datafusion.execution.time_zone = 'America/New_York'",
            "summary session timezone",
        )
        .await?;
        for command in &setup.unowned_commands {
            confidence::run_statement(&context, &command.sql, "summary test_case setup")
                .await?;
        }
        for (id, expected) in [
            ("EXS-MEA-027", "3.50 Decimal128(32, 2)"),
            ("EXS-MEA-028", "2"),
            ("EXS-MEA-029", "5 5"),
            ("EXS-MEA-030", "true"),
            ("EXS-MEA-031", "true"),
            ("EXS-MEA-032", "1970-01-01T00:00:01 1970-01-01T00:00:02"),
        ] {
            let case = measures
                .cases
                .iter()
                .find(|case| case.case_id == id)
                .unwrap();
            let sql = &case.commands[0].sql;
            let label = format!("{id}, batch_size={batch_size}");
            if id == "EXS-MEA-027" {
                let plan = explain_text(&context, sql, &label).await?;
                assert!(plan.contains("AggregateExec"), "{label}: {plan}");
            }
            assert_eq!(
                confidence::run_query_lines(&context, sql, &label).await?,
                [expected],
                "{label}"
            );
        }
        let aggregate_order = measures
            .cases
            .iter()
            .find(|case| case.case_id == "EXS-MEA-033")
            .unwrap();
        for (setting, expected) in
            [("nulls_max", "[20, 10, 30]"), ("nulls_min", "[10, 30, 20]")]
        {
            confidence::run_statement(
                &context,
                &format!("SET datafusion.sql_parser.default_null_ordering = '{setting}'"),
                setting,
            )
            .await?;
            assert_eq!(
                confidence::run_query_lines(
                    &context,
                    &aggregate_order.commands[0].sql,
                    setting
                )
                .await?,
                [expected]
            );
        }
        let static_like = defines
            .cases
            .iter()
            .find(|case| case.case_id == "EXS-DEF-146")
            .unwrap();
        let plan =
            explain_text(&context, &static_like.commands[0].sql, "static LIKE").await?;
        assert!(plan.contains("B: Static"), "{plan}");
    }
    Ok(())
}
*/

#[tokio::test]
async fn pruned_one_row_measures_count_selected_matches() -> TestResult<()> {
    let context = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let query = |rows: &str, pattern: &str, predicate: &str| {
        format!(
            "WITH t(p,ord) AS (VALUES {rows}) SELECT COUNT(*) FROM t MATCH_RECOGNIZE (
         PARTITION BY p ORDER BY ord MEASURES FIRST(A.ord) AS unused
         ONE ROW PER MATCH PATTERN ({pattern}) DEFINE A AS {predicate})"
        )
    };
    let integers = "(CAST(NULL AS INTEGER),1),(CAST(NULL AS INTEGER),2),(2,3)";
    for (pattern, predicate, expected) in [
        ("A+", "TRUE", "2"),
        ("A*", "FALSE", "3"), // One empty match per physical row.
        ("A+", "FALSE", "0"),
    ] {
        let sql = query(integers, pattern, predicate);
        let plan = explain_text(&context, &sql, "pruned one-row count").await?;
        assert!(plan.contains("MatchRecognizePatternExec:"), "{plan}");
        assert!(!plan.contains("aggr=[], group_clustering_mode="), "{plan}");
        assert_eq!(
            confidence::run_query_lines(&context, &sql, pattern).await?,
            [expected]
        );
    }

    let sql = format!(
        "WITH t(p,ord) AS (VALUES {integers})
         SELECT p FROM t MATCH_RECOGNIZE (
             PARTITION BY p ORDER BY ord MEASURES SUM(ord) AS unused
             ONE ROW PER MATCH PATTERN (A*) DEFINE A AS FALSE)
         ORDER BY p NULLS FIRST"
    );
    let plan = explain_text(&context, &sql, "partition-only projection").await?;
    assert!(plan.contains("native_one_row=[summaries=[]]"), "{plan}");
    assert!(!plan.contains("AggregateExec:"), "{plan}");
    assert_eq!(
        confidence::run_query_lines(&context, &sql, "partition-only projection").await?,
        ["NULL", "NULL", "2"]
    );

    // The normalized key puts both signed zeros in one matcher partition.
    let floats = "(CAST('-0' AS DOUBLE),1),(CAST('0' AS DOUBLE),2)";
    let sql = query(floats, "A+", "TRUE");
    let plan = explain_text(&context, &sql, "floating-point partitions").await?;
    assert!(plan.contains("__mr_partition_float_key("), "{plan}");
    assert!(plan.contains("native_one_row=[summaries=[]]"), "{plan}");
    assert!(!plan.contains("aggr=[], group_clustering_mode="), "{plan}");
    assert_eq!(
        confidence::run_query_lines(&context, &sql, "signed zero").await?,
        ["1"]
    );
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 aggregate/coalesce return fields drop Arrow field metadata (fixed in DataFusion 56).
/*
#[tokio::test]
async fn summary_simplification_preserves_field_metadata() -> TestResult<()> {
    use datafusion::arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };
    use std::{collections::HashMap, sync::Arc};

    let context = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let metadata = HashMap::from([("origin".into(), "value".into())]);
    context.register_batch(
        "summary_metadata",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Int64, false).with_metadata(metadata.clone()),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![2, 3])),
            ],
        )?,
    )?;
    let sql = "SELECT raw, cooked FROM summary_metadata MATCH_RECOGNIZE (
        ORDER BY id MEASURES LAST(A.v) AS raw, LAST(COALESCE(A.v)) AS cooked
        ONE ROW PER MATCH PATTERN (A{2}) DEFINE A AS true)";
    let plan = explain_text(&context, sql, "bounded summary metadata").await?;
    assert!(plan.contains("AggregateExec"), "{plan}");
    let frame = context.sql(sql).await?;
    // LAST and COALESCE both preserve their argument field's metadata.
    for field in frame.schema().as_arrow().fields() {
        assert_eq!(field.metadata(), &metadata, "{}", field.name());
    }
    assert_eq!(
        confidence::run_query_lines(&context, sql, "summary metadata").await?,
        ["3 3"]
    );
    Ok(())
}
*/

#[tokio::test]
async fn one_row_counts_share_required_column_counts_and_skip_null_values()
-> TestResult<()> {
    use datafusion::arrow::{
        array::{Int32Array, StringArray},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use std::sync::Arc;

    let context = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    context.register_batch(
        "count_args",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ord", DataType::Int32, false),
                Field::new("payload", DataType::Utf8, false),
                Field::new("opt", DataType::Int32, true),
            ])),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["first", "second"])),
                Arc::new(Int32Array::from(vec![Some(7), None])),
            ],
        )?,
    )?;
    let sql =
        "SELECT mn, counted, rows_a, optional, absent FROM count_args MATCH_RECOGNIZE (
        ORDER BY ord MEASURES MATCH_NUMBER() AS mn, COUNT(A.payload) AS counted,
        COUNT(A.*) AS rows_a, COUNT(A.opt) AS optional, COUNT(B.payload) AS absent
        ONE ROW PER MATCH PATTERN (A* B?) DEFINE A AS ord > 0, B AS ord < 0) ORDER BY mn";
    let (rows, plan) = confidence::run_query_with_plan(
        &context,
        sql,
        "required and optional non-key counts",
    )
    .await?;
    assert_eq!(rows, ["1 2 2 1 0"]);
    let rendered = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(
        rendered.matches("COUNT(A.*):DirectCount").count(),
        1,
        "{rendered}"
    );
    assert!(
        rendered.contains("COUNT(A.opt):DirectSliceAgg"),
        "{rendered}"
    );
    assert!(rendered.contains("COUNT(B.*):DirectCount"), "{rendered}");
    plan.apply(|node| {
        if node.name() == "MatchRecognizePatternExec" {
            assert!(node.children()[0].schema().index_of("payload").is_err());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;

    let derived = "WITH d AS (SELECT ord, 99 / ord AS quotient FROM count_args)
        SELECT c FROM d MATCH_RECOGNIZE (ORDER BY ord MEASURES COUNT(A.quotient) AS c
        ONE ROW PER MATCH PATTERN (A+) DEFINE A AS ord > 0)";
    let (rows, plan) =
        confidence::run_query_with_plan(&context, derived, "derived required input")
            .await?;
    assert_eq!(rows, ["2"]);
    let rendered = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(rendered.contains("COUNT(A.*):DirectCount"), "{rendered}");
    plan.apply(|node| {
        if node.name() == "MatchRecognizePatternExec" {
            assert!(
                node.children()[0].schema().index_of("quotient").is_ok(),
                "{rendered}"
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

#[tokio::test]
async fn count_preserves_errors_in_required_computed_columns() -> TestResult<()> {
    let context = ConfidenceContextBuilder::new(1, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (name, derived, error) in [
        (
            "bad_cast",
            "SELECT ord, CAST(s AS BIGINT) AS payload FROM (VALUES (1,'oops'), (2,'8')) AS raw(ord,s)",
            "oops",
        ),
        (
            "bad_div",
            "SELECT ord, 99 / s AS payload FROM (VALUES (1,0), (2,2)) AS raw(ord,s)",
            "divide by zero",
        ),
    ] {
        context
            .sql(&format!("CREATE VIEW {name} AS {derived}"))
            .await?
            .collect()
            .await?;
        for (prefix, source) in [
            (format!("WITH src AS ({derived})"), "src"),
            (String::new(), name),
        ] {
            let sql = format!(
                "{prefix} SELECT n FROM {source} MATCH_RECOGNIZE (
                ORDER BY ord MEASURES COUNT(A.payload) AS n
                ONE ROW PER MATCH PATTERN (A+) DEFINE A AS ord > 0)"
            );
            let failure = confidence::run_query_lines(&context, &sql, name)
                .await
                .expect_err("COUNT must evaluate the projected input");
            assert!(
                failure.to_string().to_lowercase().contains(error),
                "{source}: {failure}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn partition_key_count_skips_logical_dictionary_nulls() -> TestResult<()> {
    use datafusion::arrow::{
        array::{Array, DictionaryArray, Int8Array, Int32Array, StringArray},
        datatypes::{DataType, Field, Int8Type, Schema},
        record_batch::RecordBatch,
    };
    use std::sync::Arc;

    let context = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    // Both keys are present, but the first references a NULL dictionary value.
    let values = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![1, 0]),
        Arc::new(StringArray::from(vec![Some("present"), None])),
    )?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ord", DataType::Int32, false),
        Field::new("value", values.data_type().clone(), false),
    ]));
    context.register_batch(
        "dictionary_events",
        RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(values)],
        )?,
    )?;
    let sql = "SELECT row_count, value_count FROM dictionary_events
        MATCH_RECOGNIZE (
            PARTITION BY value ORDER BY ord
            MEASURES COUNT(*) AS row_count, COUNT(A.value) AS value_count
            ONE ROW PER MATCH PATTERN (A) DEFINE A AS TRUE
        ) ORDER BY value_count";
    let (rows, plan) = confidence::run_query_with_plan(
        &context,
        sql,
        "required dictionary partition key",
    )
    .await?;
    assert_eq!(rows, ["1 0", "1 1"]);
    let plan = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(plan.contains("IS NULL THEN 0"), "{plan}");
    assert!(plan.contains("COUNT(A.*):DirectCount"), "{plan}");
    let non_key = sql.replace("PARTITION BY value ORDER BY ord", "ORDER BY ord");
    assert_eq!(
        confidence::run_query_lines(&context, &non_key, "required non-key dictionary")
            .await?,
        ["1 0", "1 1"]
    );
    Ok(())
}

#[tokio::test]
async fn one_row_carrier_restores_unmatched_non_null_values_as_nulls() -> TestResult<()> {
    use datafusion::arrow::{
        array::{Array, BooleanArray, DictionaryArray, Int32Array, StringArray},
        datatypes::{DataType, Field, Int32Type, Schema},
        record_batch::RecordBatch,
    };
    use std::sync::Arc;

    let context = ConfidenceContextBuilder::new(8, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let labels: DictionaryArray<Int32Type> = vec!["x", "y", "z"].into_iter().collect();
    // Boolean and Dictionary FIRST values travel through native carrier
    // casts. Their NOT NULL inputs must not make the restored outputs
    // non-nullable, because FIRST of an unmatched symbol is NULL.
    let schema = Arc::new(Schema::new(vec![
        Field::new("ord", DataType::Int32, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("flag", DataType::Boolean, false),
        Field::new("label", labels.data_type().clone(), false),
    ]));
    context.register_batch(
        "non_null_carriers",
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "a"])),
                Arc::new(BooleanArray::from(vec![true, false, true])),
                Arc::new(labels),
            ],
        )?,
    )?;
    let sql = "SELECT mn, raw, flag, label, positive FROM non_null_carriers
        MATCH_RECOGNIZE (
            ORDER BY ord
            MEASURES MATCH_NUMBER() AS mn, FIRST(B.flag) AS raw,
                COALESCE(FIRST(B.flag), FIRST(C.flag)) AS flag,
                COALESCE(FIRST(B.label), FIRST(C.label)) AS label,
                FIRST(B.ord > 0) AS positive
            ONE ROW PER MATCH PATTERN (A B? C?)
            DEFINE A AS kind = 'a', B AS kind = 'b', C AS kind = 'c'
        ) ORDER BY mn";
    let frame = context.sql(sql).await?;
    for field in frame.schema().as_arrow().fields().iter().skip(1) {
        assert!(field.is_nullable(), "{field:?}");
    }
    let (rows, plan) =
        confidence::run_query_with_plan(&context, sql, "non-null carrier restores")
            .await?;
    let plan = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(plan.contains("AggregateExec:"), "{plan}");
    assert_eq!(rows, ["1 false false y true", "2 NULL NULL NULL NULL"]);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn output_rows_per_match_modes_are_differentially_covered() -> TestResult<()> {
    run_output_cases(ROWS_PER_MATCH_CASES, None).await
}

#[tokio::test(flavor = "multi_thread")]
async fn output_skip_semantics_are_differentially_covered() -> TestResult<()> {
    run_output_cases(SKIP_CASES, Some(OutputFixture::Skip)).await
}

#[tokio::test(flavor = "multi_thread")]
async fn output_exclusions_are_differentially_covered() -> TestResult<()> {
    run_output_cases(EXCLUSION_CASES, Some(OutputFixture::Pattern)).await
}

// Disabled on branch-55 (DataFusion 55.3): Arrow 59 Decimal display strips trailing scale zeros (fixed in Arrow 60 / DataFusion 56).
/*
#[tokio::test(flavor = "multi_thread")]
async fn post_pruning_one_row_summaries_and_column_formula_packed_comparisons()
-> TestResult<()> {
    let context = ConfidenceContextBuilder::new(4, 2, MatchRecognizeConfig::default())
        .build()
        .await?;

    // 1. COUNT(DISTINCT) forces the general ONE ROW aggregate finalizer.
    //    Pruning it lets fold_one_row_aggregate recover direct summaries;
    //    AVG widening is checked separately because it is already direct.
    let base = "
        WITH orders(cust, dt, ok, price) AS (
            VALUES
                (1, 1, 10, CAST(50.00 AS DECIMAL(10, 2))),
                (1, 2, 11, CAST(100.00 AS DECIMAL(10, 2))),
                (1, 3, 12, CAST(249.99 AS DECIMAL(10, 2))),
                (1, 4, 13, CAST(250.00 AS DECIMAL(10, 2))),
                (2, 1, 20, CAST(99.99 AS DECIMAL(10, 2))),
                (2, 2, 21, NULL),
                (2, 3, 22, CAST(150.00 AS DECIMAL(10, 2))),
                (2, 4, 23, CAST(300.00 AS DECIMAL(10, 2))),
                (3, 1, 30, CAST(10.00 AS DECIMAL(10, 2))),
                (3, 2, 31, CAST(120.00 AS DECIMAL(10, 2))),
                (3, 3, 32, CAST(250.00 AS DECIMAL(10, 2)))
        ), matched AS (
            SELECT cust, m_start, m_end, m_cnt, m_sum, m_min, m_max, m_avg, m_distinct
            FROM orders MATCH_RECOGNIZE (
                PARTITION BY cust
                ORDER BY dt, ok
                MEASURES
                    FIRST(A.ok) AS m_start,
                    LAST(C.ok) AS m_end,
                    COUNT(B.ok) AS m_cnt,
                    SUM(B.price) AS m_sum,
                    MIN(B.price) AS m_min,
                    MAX(B.price) AS m_max,
                    AVG(CAST(B.price AS DOUBLE)) AS m_avg,
                    COUNT(DISTINCT B.ok) AS m_distinct
                ONE ROW PER MATCH
                PATTERN (A B+ C)
                DEFINE
                    A AS price < CAST(100.00 AS DECIMAL(10, 2)),
                    B AS price >= CAST(100.00 AS DECIMAL(10, 2))
                         AND price < CAST(250.00 AS DECIMAL(10, 2)),
                    C AS price >= CAST(250.00 AS DECIMAL(10, 2))
            )
        )";
    let retained_sql = format!(
        "{base} SELECT cust, m_start, m_end, m_cnt, m_sum, m_min, m_max, m_distinct
         FROM matched ORDER BY cust"
    );
    let retained_plan =
        explain_text(&context, &retained_sql, "retained DISTINCT measure").await?;
    assert!(retained_plan.contains("AggregateExec:"), "{retained_plan}");
    assert_eq!(
        confidence::run_query_lines(&context, &retained_sql, "retained DISTINCT measure")
            .await?,
        [
            "1 10 13 2 349.99 100.00 249.99 2",
            "3 30 32 1 120.00 120.00 120.00 1",
        ]
    );

    let pruned_sql = format!(
        "{base} SELECT cust, m_start, m_end, m_cnt, m_sum, m_min, m_max
         FROM matched ORDER BY cust"
    );
    let pruned_plan =
        explain_text(&context, &pruned_sql, "post-pruning summaries").await?;
    assert!(
        pruned_plan.contains("selected_summaries=["),
        "{pruned_plan}"
    );
    assert!(
        pruned_plan.contains("static_input=PackedComparisons"),
        "{pruned_plan}"
    );
    assert!(
        !pruned_plan.contains("AggregateExec:"),
        "folded ONE ROW summaries must not retain AggregateExec:\n{pruned_plan}"
    );
    assert!(
        !pruned_plan.contains("SortExec:"),
        "ORDER BY cust reuses HashGroupedOrderExec partition_key_order without SortExec:\n{pruned_plan}"
    );
    let pruned_rows =
        confidence::run_query_lines(&context, &pruned_sql, "post-pruning summaries")
            .await?;
    assert_eq!(
        pruned_rows,
        [
            "1 10 13 2 349.99 100.00 249.99",
            "3 30 32 1 120.00 120.00 120.00",
        ]
    );

    // Without ORDER BY cust (C47 GROUP BY shape), folding AggregateExec also
    // frees HashGroupedOrderExec from emit=partition_key_order to emit=unordered.
    let grouped_sql = format!(
        "{base} SELECT cust % 2 AS bucket, COUNT(*) AS matches, SUM(m_sum) AS total
         FROM matched GROUP BY cust % 2 ORDER BY bucket"
    );
    let grouped_plan =
        explain_text(&context, &grouped_sql, "C47 grouped post-pruning").await?;
    assert!(
        grouped_plan.contains("selected_summaries=["),
        "{grouped_plan}"
    );
    assert!(
        grouped_plan.contains("emit=unordered"),
        "folding match AggregateExec frees HashGroupedOrderExec to emit=unordered:\n{grouped_plan}"
    );
    assert_eq!(
        confidence::run_query_lines(&context, &grouped_sql, "C47 grouped").await?,
        ["1 2 469.99"]
    );

    // The retained AVG uses the original Decimal128 column for a direct slice reduction.
    let avg_sql = format!(
        "{base} SELECT cust, m_cnt, m_sum, ROUND(m_avg, 2) FROM matched ORDER BY cust"
    );
    let avg_plan = explain_text(&context, &avg_sql, "retained AVG widening").await?;
    assert!(!avg_plan.contains("AggregateExec:"), "{avg_plan}");
    assert!(
        avg_plan.contains("=AVG(B.price):DirectSliceAgg"),
        "{avg_plan}"
    );
    assert!(
        avg_plan.contains("static_input=PackedComparisons"),
        "{avg_plan}"
    );
    assert_eq!(
        confidence::run_query_lines(&context, &avg_sql, "retained AVG widening").await?,
        ["1 2 349.99 175", "3 1 120.00 120"]
    );

    // 2. C45 shape: single-column BETWEEN + <= / >= compiles into PackedComparisons
    //    with NULLs and boundary values matching ordinary evaluation.
    let range_sql = "
        WITH rows(p, seq, qty) AS (
            VALUES
                (1, 1, 15), (1, 2, 16), (1, 3, 24), (1, 4, 25), (1, 5, 42), (1, 6, 43),
                (2, 1, 20), (2, 2, NULL), (2, 3, 30), (2, 4, 40)
        )
        SELECT p, seq, role, running_qty
        FROM rows MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq
            MEASURES CLASSIFIER() AS role, SUM(BODY_ROW.qty) AS running_qty
            ALL ROWS PER MATCH
            PATTERN (OPEN_ROW BODY_ROW{1,6} CLOSE_ROW)
            DEFINE
                OPEN_ROW AS qty <= 24,
                BODY_ROW AS qty BETWEEN 16 AND 42,
                CLOSE_ROW AS qty >= 25
        )
        ORDER BY p, seq";
    let range_plan = explain_text(&context, range_sql, "C45 packed range").await?;
    assert!(
        range_plan.contains("static_input=PackedComparisons"),
        "{range_plan}"
    );
    assert_eq!(
        confidence::run_query_lines(&context, range_sql, "C45 packed range").await?,
        [
            "1 1 OPEN_ROW NULL",
            "1 2 BODY_ROW 16",
            "1 3 BODY_ROW 40",
            "1 4 BODY_ROW 65",
            "1 5 BODY_ROW 107",
            "1 6 CLOSE_ROW 107",
        ]
    );

    // 3. Single-column IN list (4+ literals stays InListExpr) and OR disjunction
    //    compile into PackedComparisons and preserve SQL 3VL semantics.
    let in_or_sql = "
        WITH ev(p, seq, tag) AS (
            VALUES
                (1, 1, 'A'), (1, 2, 'C'), (1, 3, 'B'), (1, 4, 'D'),
                (1, 5, NULL), (1, 6, 'Z')
        )
        SELECT p, seq, cls
        FROM ev MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq
            MEASURES CLASSIFIER() AS cls
            ALL ROWS PER MATCH
            PATTERN (X Y)
            DEFINE
                X AS tag IN ('A', 'B', 'E', 'F'),
                Y AS tag = 'C' OR tag = 'D'
        )
        ORDER BY p, seq";
    let in_or_plan = explain_text(&context, in_or_sql, "packed IN and OR").await?;
    assert!(
        in_or_plan.contains("static_input=PackedComparisons"),
        "{in_or_plan}"
    );
    assert_eq!(
        confidence::run_query_lines(&context, in_or_sql, "packed IN and OR").await?,
        ["1 1 X", "1 2 Y", "1 3 X", "1 4 Y"]
    );

    // IN list with a NULL member (DataFusion keeps InListExpr for >=4 items)
    // preserves SQL 3VL semantics on PackedComparisons as well.
    let in_null_sql = in_or_sql.replace(
        "tag IN ('A', 'B', 'E', 'F')",
        "tag IN ('A', 'B', 'E', 'F', NULL)",
    );
    assert_eq!(
        confidence::run_query_lines(&context, &in_null_sql, "IN with NULL member")
            .await?,
        ["1 1 X", "1 2 Y", "1 3 X", "1 4 Y"]
    );

    // 4. NOT IN and IN (NULL) preserve SQL 3VL semantics safely via fallback.
    let not_in_sql = "
        WITH ev(p, seq, tag) AS (
            VALUES (1, 1, 'A'), (1, 2, 'B'), (1, 3, NULL), (1, 4, 'C')
        )
        SELECT seq, cls FROM ev MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq
            MEASURES CLASSIFIER() AS cls
            ALL ROWS PER MATCH
            PATTERN (X | Y)
            DEFINE X AS tag NOT IN ('A', 'B'), Y AS tag IN (NULL)
        ) ORDER BY seq";
    assert_eq!(
        confidence::run_query_lines(&context, not_in_sql, "NOT IN and IN NULL").await?,
        ["4 X"]
    );

    // 5. Post-pruning folding handles zero surviving aggregates, MATCH_NUMBER(),
    //    and empty matches (PATTERN (A*)) identically to unpruned execution.
    let zero_aggr_sql = format!("{base} SELECT cust FROM matched ORDER BY cust");
    let zero_aggr_plan =
        explain_text(&context, &zero_aggr_sql, "zero surviving aggregates").await?;
    assert!(
        !zero_aggr_plan.contains("AggregateExec:"),
        "{zero_aggr_plan}"
    );
    assert_eq!(
        confidence::run_query_lines(&context, &zero_aggr_sql, "zero aggr").await?,
        ["1", "3"]
    );

    let mn_empty_sql = "
        WITH ev(p, seq, v) AS (VALUES (1, 1, 10), (1, 2, 20), (1, 3, -5)),
        matched AS (
            SELECT p, mn, cnt, total, distinct_count FROM ev MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq
                MEASURES
                    MATCH_NUMBER() AS mn,
                    COUNT(A.v) AS cnt,
                    SUM(A.v) AS total,
                    COUNT(DISTINCT A.v) AS distinct_count
                ONE ROW PER MATCH
                PATTERN (A*)
                DEFINE A AS v > 0
            )
        )
        SELECT p, mn, cnt, total FROM matched ORDER BY mn";
    let mn_empty_retained_sql = mn_empty_sql.replace(
        "SELECT p, mn, cnt, total FROM matched",
        "SELECT p, mn, cnt, total, distinct_count FROM matched",
    );
    let mn_empty_retained_plan = explain_text(
        &context,
        &mn_empty_retained_sql,
        "empty match + MATCH_NUMBER retained DISTINCT",
    )
    .await?;
    assert!(
        mn_empty_retained_plan.contains("AggregateExec:"),
        "{mn_empty_retained_plan}"
    );
    assert_eq!(
        confidence::run_query_lines(
            &context,
            &mn_empty_retained_sql,
            "empty match + mn retained DISTINCT",
        )
        .await?,
        ["1 1 2 30 2", "1 2 0 NULL 0"]
    );
    let mn_empty_plan =
        explain_text(&context, mn_empty_sql, "empty match + MATCH_NUMBER folding")
            .await?;
    assert!(
        mn_empty_plan.contains("selected_summaries=["),
        "{mn_empty_plan}"
    );
    assert!(!mn_empty_plan.contains("AggregateExec:"), "{mn_empty_plan}");
    assert_eq!(
        confidence::run_query_lines(&context, mn_empty_sql, "empty match + mn").await?,
        ["1 1 2 30", "1 2 0 NULL"]
    );

    // 6. Overlapping PackedComparisons symbols across many partitions hand
    //    direct-loop ambiguity to Lane without restarting the candidate.
    let single_part =
        ConfidenceContextBuilder::new(8192, 1, MatchRecognizeConfig::default())
            .build()
            .await?;
    let values = (1..=12)
        .flat_map(|p| [(p, 1, 15), (p, 2, 20), (p, 3, 30), (p, 4, 35), (p, 5, 45)])
        .map(|(p, s, q)| format!("({p}, {s}, {q})"))
        .collect::<Vec<_>>()
        .join(", ");
    let overlap_sql = format!(
        "WITH rows(p, seq, qty) AS (VALUES {values})
         SELECT COUNT(*) FROM rows MATCH_RECOGNIZE (
             PARTITION BY p ORDER BY seq
             MEASURES COUNT(*) AS n
             ONE ROW PER MATCH
             PATTERN (OPEN_ROW BODY_ROW{{1,6}} CLOSE_ROW)
             DEFINE
                 OPEN_ROW AS qty <= 24,
                 BODY_ROW AS qty BETWEEN 16 AND 42,
                 CLOSE_ROW AS qty >= 25
         )"
    );
    let (overlap_rows, overlap_plan) = confidence::run_query_with_plan(
        &single_part,
        &overlap_sql,
        "direct fork demotion",
    )
    .await?;
    assert_eq!(overlap_rows, ["12"]);
    let specialized =
        confidence::matcher_metric(overlap_plan.as_ref(), "route.scan.specialized");
    // Unified route counters count candidate starts, not scanner allocations:
    // exactly one Lane start per key, with no General retries or arena paths.
    assert_eq!(specialized, 12);
    assert_eq!(
        confidence::matcher_metric(overlap_plan.as_ref(), "route.scan.generic"),
        0
    );
    assert_eq!(
        confidence::matcher_metric(overlap_plan.as_ref(), "route.path.ordinary"),
        0
    );
    assert_eq!(
        confidence::matcher_metric(overlap_plan.as_ref(), "route.path.compact"),
        12
    );

    // 7. ALL ROWS PER MATCH WITH UNMATCHED ROWS with multiple running measures
    //    must flush unmatched rows across cooperative yield steps at a partition
    //    boundary, preserving NULL running measures through native windows.
    let unmatched_rows_sql = "
        WITH ev AS (
            SELECT 1 AS p, value AS seq,
                   CAST(CASE WHEN value <= 3 THEN 200 ELSE 10 END AS DOUBLE) AS amt
            FROM generate_series(1, 80)
        )
        SELECT COUNT(*) AS total,
               COUNT(mn) AS matched,
               COUNT(run_sum) AS with_sum,
               COUNT(run_avg) AS with_avg,
               MAX(run_sum) AS max_sum
        FROM ev MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq
            MEASURES
                MATCH_NUMBER() AS mn,
                CLASSIFIER() AS cls,
                SUM(amt) AS run_sum,
                AVG(amt) AS run_avg
            ALL ROWS PER MATCH WITH UNMATCHED ROWS
            PATTERN (SEED GROW{2,5})
            DEFINE
                SEED AS amt > 150,
                GROW AS amt > 150 AND SUM(GROW.amt) <= FIRST(SEED.amt) * 3
        )";
    assert_eq!(
        confidence::run_query_lines(
            &single_part,
            unmatched_rows_sql,
            "unmatched multi-chunk running measure flush",
        )
        .await?,
        ["80 3 3 3 600"]
    );

    Ok(())
}
*/

mod running_window;
