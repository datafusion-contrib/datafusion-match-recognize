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

//! DEFINE decoding, admission, and round trips.

use super::*;
use datafusion::logical_expr::{Volatility, create_udf};

fn candidate_payload() -> payload::MatchRecognizeRel {
    let mut payload = base_payload();
    payload.definitions[1].predicate = Some(payload::SourceExpression {
        kind: Some(payload::source_expression::Kind::Binary(Box::new(
            payload::BinaryExpr {
                left: Some(Box::new(pattern_field("B", 2))),
                op: payload::BinaryOperator::Gt as i32,
                right: Some(Box::new(pattern_field("A", 2))),
            },
        ))),
    });
    payload
}

#[tokio::test]
async fn inspection_decodes_match_aware_definitions() -> Result<()> {
    let state = test_state();
    let extensions = Extensions::default();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let decoded = decode_match_recognize_detail(
        &consumer,
        &encode_detail(candidate_payload()),
        &test_schema(),
    )
    .await?;
    assert_eq!(decoded.spec.definitions.len(), 2);
    assert_eq!(decoded.spec.definitions[1].symbol, "B");
    assert_eq!(
        decoded.spec.definitions[1].predicate,
        BoundMatchExpr::Binary {
            left: Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
                symbol: "B".to_string(),
                column: Column::from_name("price"),
            })),
            op: Operator::Gt,
            right: Box::new(BoundMatchExpr::PatternField(MatchPatternFieldRef {
                symbol: "A".to_string(),
                column: Column::from_name("price"),
            })),
        }
    );

    Ok(())
}

#[tokio::test]
async fn output_aggregates_and_navigation_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    let source = ctx.sql("SELECT n, first_price FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES COUNT(A.*) AS n, FIRST(A.price) AS first_price PATTERN (A+) DEFINE A AS price > 0)").await?.logical_plan().clone();

    roundtrip::assert_roundtrip_output(
        &ctx,
        source,
        &[
            ("n", DataType::Int64, false),
            ("first_price", DataType::Int64, true),
        ],
        &[vec![3_i64.into(), 10_i64.into()]],
    )
    .await?;
    Ok(())
}

#[tokio::test]
async fn normalized_static_and_custom_function_defines_roundtrip() -> Result<()> {
    let ctx = context_with_input().await?;
    ctx.register_udf(create_udf(
        "source_identity",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Immutable,
        Arc::new(|args| Ok(args[0].clone())),
    ));
    for predicate in [
        "LAST(A.price, 0) > 0",
        "source_identity(price) > 0",
        "COUNT(A.*) > 0",
    ] {
        let source = ctx
            .sql(&format!(
                "SELECT n FROM t MATCH_RECOGNIZE (ORDER BY ts \
                 MEASURES COUNT(*) AS n PATTERN (A+) DEFINE A AS {predicate})"
            ))
            .await?
            .logical_plan()
            .clone();
        roundtrip::assert_roundtrip_output(
            &ctx,
            source,
            &[("n", DataType::Int64, false)],
            &[vec![3_i64.into()]],
        )
        .await?;
    }
    Ok(())
}

mod stateful;
