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

use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion_match_recognize::planning::{Pattern, RepetitionQuantifier, Symbol};
use match_recognize_test_utils::engines::{DataFusionEngineFlag, DataFusionEngineFlags};
use match_recognize_test_utils::fuzzer::PrecedenceCase;
#[path = "support/confidence.rs"]
mod confidence;
use confidence::{
    ConfidenceContextBuilder, TestResult, match_recognize_line, matcher_metric,
    run_query_with_plan,
};
#[path = "support/precedence_oracle.rs"]
mod precedence_oracle;
use precedence_oracle::expected_rows;
const VARIANTS: [Option<DataFusionEngineFlag>; 3] = [
    None,
    Some(DataFusionEngineFlag::NoMagg),
    Some(DataFusionEngineFlag::NoVmAgg),
];
#[tokio::test(flavor = "multi_thread")]
async fn precedence_reference_exercises_aggregate_routes() -> TestResult<()> {
    // Every weight is positive, including the current A row. SUM stays stateful
    // while the predicate has the same truth values as the raw Boolean input.
    let pattern = Pattern::Repetition(
        Box::new(Pattern::Group(Box::new(Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
            RepetitionQuantifier::OneOrMore,
        )))),
        RepetitionQuantifier::AtMostOne,
    );
    let case = PrecedenceCase {
        pattern,
        partitions: vec![vec![[true, false, false], [true, false, false], [false; 3]]],
    };
    let sql = format!(
        "WITH input(k, seq, a, weight) AS (VALUES (1, 1, true, 1), (1, 2, true, 2), (1, 3, false, 3))
SELECT k, seq, m_match, m_class FROM input MATCH_RECOGNIZE (
PARTITION BY k ORDER BY seq MEASURES MATCH_NUMBER() AS m_match, CLASSIFIER() AS m_class
ALL ROWS PER MATCH SHOW EMPTY MATCHES AFTER MATCH SKIP PAST LAST ROW
PATTERN ({}) DEFINE A AS a AND SUM(A.weight) >= 0)
ORDER BY k, seq NULLS LAST, m_match, m_class NULLS LAST",
        case.pattern
    );
    for flag in VARIANTS {
        let variant = flag.map(DataFusionEngineFlag::name).unwrap_or("default");
        let ctx = ConfidenceContextBuilder::new(
            1,
            2,
            DataFusionEngineFlags::from_flags(flag).to_mr_config(),
        )
        .build()
        .await?;
        let (rows, plan) = run_query_with_plan(&ctx, &sql, variant).await?;
        assert_eq!(rows, expected_rows(&case), "{variant}");
        let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        let matcher = match_recognize_line(&analyze);
        let (route, backend, metric) = if flag == Some(DataFusionEngineFlag::NoMagg) {
            (
                "A: Deferred",
                "deferred_evaluator=[stateful]",
                "route.evaluator.deferred",
            )
        } else {
            (
                "A: Incremental{vm:direct-expr}",
                if flag == Some(DataFusionEngineFlag::NoVmAgg) {
                    "@A:Accumulator"
                } else {
                    "@A:Registers"
                },
                "route.evaluator.direct_expr",
            )
        };
        assert!(
            matcher.contains(route) && matcher.contains(backend),
            "{variant}\n{matcher}"
        );
        let count = matcher_metric(plan.as_ref(), metric);
        assert!(count > 0, "{variant}: {metric}\n{matcher}");
    }
    Ok(())
}
