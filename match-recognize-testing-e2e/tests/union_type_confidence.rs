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

//! Arrow Union values are deliberately unsupported pending upstream ordering fixes.
//! SQL UNION and ordinary nested Arrow types remain supported.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema, UnionFields, UnionMode};
use datafusion::common::{DFSchema, DataFusionError};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{EmptyRelation, LogicalPlan};
use datafusion_match_recognize::planning::{
    AfterMatchSkip, BoundMatchSpec, DefaultMatchRecognizePlanningContext,
    EmptyMatchesMode, MatchRecognizeOutputContract, Pattern, RowsPerMatch, Symbol,
    plan_match_recognize_from_source,
};
use match_recognize_test_utils::context::setup_datafusion_context;
use tokio::time::timeout;

#[path = "support/confidence.rs"]
mod confidence;

use confidence::{QUERY_TIMEOUT, TestResult, run_query_lines};

fn wrapped_types(value: DataType) -> Vec<(&'static str, DataType)> {
    vec![
        ("direct", value.clone()),
        (
            "struct",
            DataType::Struct(vec![Field::new("value", value.clone(), true)].into()),
        ),
        (
            "list",
            DataType::List(Arc::new(Field::new("item", value.clone(), true))),
        ),
        (
            "dictionary",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(value.clone())),
        ),
        (
            "run-end-encoded",
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", value, true)),
            ),
        ),
    ]
}

fn union_type(mode: UnionMode) -> TestResult<DataType> {
    Ok(DataType::Union(
        UnionFields::try_new(
            [0, 1],
            [
                Field::new("integer", DataType::Int32, true),
                Field::new("text", DataType::Utf8, true),
            ],
        )?,
        mode,
    ))
}

fn input_schema(payload_type: DataType) -> Schema {
    Schema::new(vec![
        Field::new("ord", DataType::Int32, false),
        Field::new("payload", payload_type, true),
    ])
}

fn source_request() -> BoundMatchSpec {
    BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![],
        source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        after_match_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Symbol(Symbol::Named("A".to_string())),
        symbols: vec!["A".to_string()],
        definitions: vec![],
        measures: vec![],
        output: MatchRecognizeOutputContract::Derived,
    }
}

fn assert_union_rejected(error: DataFusionError, label: &str) {
    let message = error.to_string();
    assert!(
        message.contains("MATCH_RECOGNIZE does not support Arrow Union types")
            && message.contains("https://github.com/apache/arrow-rs/issues/11598"),
        "{label}: {message}"
    );
}

#[tokio::test]
async fn sql_rejects_direct_and_nested_union_input() -> TestResult<()> {
    for mode in [UnionMode::Dense, UnionMode::Sparse] {
        for (shape, data_type) in wrapped_types(union_type(mode)?) {
            let context = setup_datafusion_context(None).await?;
            let schema = Arc::new(input_schema(data_type));
            let table = MemTable::try_new(schema, vec![vec![]])?;
            context.register_table("events", Arc::new(table))?;
            // Reject the input even if the Union column is not selected or used
            // as a partition key: DEFINEs and output expressions also see it.
            let result = timeout(
                QUERY_TIMEOUT,
                context.sql(
                    "SELECT ord FROM events MATCH_RECOGNIZE (
                        ORDER BY ord ALL ROWS PER MATCH
                        PATTERN (A) DEFINE A AS TRUE
                    )",
                ),
            )
            .await?;
            assert_union_rejected(
                result.expect_err("Union input must fail during SQL planning"),
                &format!("{mode:?}, {shape}"),
            );
        }
    }
    Ok(())
}

#[test]
fn programmatic_source_rejects_union_but_accepts_ordinary_nested_types() -> TestResult<()>
{
    let mut context = DefaultMatchRecognizePlanningContext::new();
    for mode in [UnionMode::Dense, UnionMode::Sparse] {
        for (shape, data_type) in wrapped_types(union_type(mode)?) {
            let input = LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: false,
                schema: Arc::new(DFSchema::try_from(input_schema(data_type))?),
            });
            assert_union_rejected(
                plan_match_recognize_from_source(&mut context, input, source_request())
                    .expect_err("Union input must fail without going through SQL"),
                &format!("{mode:?}, {shape}"),
            );
        }
    }
    for (shape, data_type) in wrapped_types(DataType::Int32) {
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(DFSchema::try_from(input_schema(data_type))?),
        });
        plan_match_recognize_from_source(&mut context, input, source_request())
            .unwrap_or_else(|error| panic!("ordinary {shape} input: {error}"));
    }
    Ok(())
}

#[tokio::test]
async fn sql_union_and_ordinary_nested_input_still_execute() -> TestResult<()> {
    let context = setup_datafusion_context(None).await?;
    let rows = run_query_lines(
        &context,
        "WITH order_events AS (
            SELECT 1 AS customer, 1 AS ord, 10 AS amount
            UNION ALL SELECT 1, 2, 15
            UNION ALL SELECT 2, 1, 20
        ), events AS (
            SELECT *, make_array('web', CAST(amount AS VARCHAR)) AS tags,
                   named_struct('ord', ord) AS details
            FROM order_events
        )
        SELECT customer, first_ord, last_ord, n,
               first_tags[2] AS first_tag, first_details['ord'] AS detail_ord
        FROM events MATCH_RECOGNIZE (
            PARTITION BY customer ORDER BY ord
            MEASURES FIRST(A.ord) AS first_ord, LAST(A.ord) AS last_ord,
                     COUNT(*) AS n, FIRST(A.tags) AS first_tags,
                     FIRST(A.details) AS first_details
            ONE ROW PER MATCH
            PATTERN (A+) DEFINE A AS amount > 0
        ) ORDER BY customer",
        "SQL UNION with ordinary List and Struct input",
    )
    .await?;
    assert_eq!(rows, ["1 1 2 2 10 1", "2 1 1 1 20 1"]);
    Ok(())
}
