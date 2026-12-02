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

//! Bounded input minimization for stable non-pass outcomes.

use std::ops::Range;
use std::time::Duration;

use super::FuzzArgs;
use super::outcome::{
    TimeoutConfidenceBucket, successful_engine_names, timeout_confidence_bucket,
};
use crate::cli::comparison::{
    MultiEngineComparisonResult, MultiEngineResults, SchemaMismatchKind,
    analyze_multi_engine_results, execute_multi_engine,
};
use crate::cli::engines::Engine;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CorpusOutcomeKind {
    Timeout {
        bucket: TimeoutConfidenceBucket,
        timed_out: Vec<String>,
    },
    Inconclusive {
        bucket: Option<TimeoutConfidenceBucket>,
        timed_out: Vec<String>,
        successful: Vec<String>,
    },
    Failure {
        disagreeing: Vec<String>,
        schema_mismatches: Vec<(String, String, SchemaMismatchKind)>,
        successful: Vec<String>,
    },
}

impl CorpusOutcomeKind {
    pub(super) fn from_comparison(
        result: &MultiEngineComparisonResult,
        engine_results: &MultiEngineResults,
    ) -> Option<Self> {
        let bucket = |timed_out: &[String], successful: &[String]| {
            timeout_confidence_bucket(
                timed_out,
                successful,
                &engine_results.baseline_name,
                engine_results.results.len(),
            )
        };
        Some(match result {
            MultiEngineComparisonResult::Pass => return None,
            MultiEngineComparisonResult::Timeout { timed_out } => Self::Timeout {
                bucket: bucket(timed_out, &successful_engine_names(engine_results)),
                timed_out: sorted_strings(timed_out),
            },
            MultiEngineComparisonResult::Inconclusive {
                timed_out,
                successful,
                ..
            } => Self::Inconclusive {
                bucket: (!timed_out.is_empty()).then(|| bucket(timed_out, successful)),
                timed_out: sorted_strings(timed_out),
                successful: sorted_strings(successful),
            },
            MultiEngineComparisonResult::Fail { details, .. } => {
                let mut disagreeing = details
                    .disagreements
                    .iter()
                    .map(|(engine, _)| engine.clone())
                    .collect::<Vec<_>>();
                disagreeing.sort_unstable();
                let mut schema_mismatches: Vec<_> = engine_results
                    .schema_mismatches
                    .iter()
                    .map(|mismatch| {
                        (
                            mismatch.native_engine.clone(),
                            mismatch.roundtrip_engine.clone(),
                            mismatch.kind,
                        )
                    })
                    .collect();
                schema_mismatches.sort_unstable();
                Self::Failure {
                    disagreeing,
                    schema_mismatches,
                    successful: successful_engine_names(engine_results),
                }
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CorpusMinimization {
    pub(super) original_input_limit: u32,
    pub(super) minimized_input_limit: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CorpusQuery {
    pub(super) sql: String,
    pub(super) minimization: Option<CorpusMinimization>,
}

pub(super) async fn minimize_failure_query(
    args: &FuzzArgs,
    engines: &[(String, Engine)],
    timeout: Duration,
    query: &str,
    expected_outcome: &CorpusOutcomeKind,
) -> anyhow::Result<CorpusQuery> {
    if args.no_failure_corpus || args.no_minimize_failure_corpus {
        return Ok(CorpusQuery {
            sql: query.to_string(),
            minimization: None,
        });
    }

    let Some((limit_range, original_limit)) = input_limit_range(query) else {
        return Ok(CorpusQuery {
            sql: query.to_string(),
            minimization: None,
        });
    };

    for candidate in minimization_input_limits(original_limit) {
        let candidate_query =
            replace_range(query, limit_range.clone(), &candidate.to_string());
        let candidate_results =
            execute_multi_engine(engines, &candidate_query, timeout).await?;
        let candidate_outcome = analyze_multi_engine_results(&candidate_results, true);
        if CorpusOutcomeKind::from_comparison(&candidate_outcome, &candidate_results)
            .as_ref()
            == Some(expected_outcome)
        {
            return Ok(CorpusQuery {
                sql: candidate_query,
                minimization: Some(CorpusMinimization {
                    original_input_limit: original_limit,
                    minimized_input_limit: candidate,
                }),
            });
        }
    }

    Ok(CorpusQuery {
        sql: query.to_string(),
        minimization: None,
    })
}

pub(super) fn input_limit_range(query: &str) -> Option<(Range<usize>, u32)> {
    let input_start = query.find("WITH input AS (")?;
    let input_end = input_start + query[input_start..].find(")\nSELECT ")?;
    let input = &query[input_start..input_end];
    let limit_marker = "LIMIT ";
    let limit_start = input.rfind(limit_marker)? + input_start + limit_marker.len();
    let limit_end = query[limit_start..]
        .find(|ch: char| !ch.is_ascii_digit())
        .map(|offset| limit_start + offset)
        .unwrap_or(query.len());
    if limit_start == limit_end {
        return None;
    }
    let limit = query[limit_start..limit_end].parse().ok()?;
    Some((limit_start..limit_end, limit))
}

pub(super) fn replace_range(
    input: &str,
    range: Range<usize>,
    replacement: &str,
) -> String {
    let mut out = String::with_capacity(input.len() + replacement.len());
    out.push_str(&input[..range.start]);
    out.push_str(replacement);
    out.push_str(&input[range.end..]);
    out
}

pub(super) fn minimization_input_limits(original: u32) -> Vec<u32> {
    let mut candidates = vec![
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1_024,
        2_048,
        4_096,
        8_192,
        16_384,
        32_768,
        original / 4,
        original / 2,
    ];
    candidates.retain(|candidate| *candidate > 0 && *candidate < original);
    candidates.sort_unstable();
    candidates.dedup();
    candidates
}

fn sorted_strings(values: &[String]) -> Vec<String> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::comparison::SchemaMismatch;
    use crate::cli::results::{CellKind, QueryResult};

    #[test]
    fn schema_mismatch_fingerprint_requires_the_same_kind_and_engine_pair() {
        let captured = || {
            QueryResult::new(Duration::ZERO)
                .with_rows(vec![])
                .with_row_count(0)
                .with_columns(vec!["value".into()])
                .with_column_kinds(vec![CellKind::Number])
                .with_cell_kinds(vec![])
        };
        let mut results = MultiEngineResults {
            baseline_name: "DataFusion".into(),
            results: [
                ("DataFusion".into(), captured()),
                ("DataFusion peer".into(), captured()),
                ("Substrait".into(), captured()),
            ]
            .into(),
            schema_mismatches: vec![SchemaMismatch {
                native_engine: "DataFusion".into(),
                roundtrip_engine: "Substrait".into(),
                kind: SchemaMismatchKind::ColumnTypes,
                difference: "Int32 vs Int64".into(),
            }],
        };
        let fingerprint = |results: &MultiEngineResults| {
            let comparison = analyze_multi_engine_results(results, true);
            assert!(matches!(
                comparison,
                MultiEngineComparisonResult::Fail { .. }
            ));
            CorpusOutcomeKind::from_comparison(&comparison, results).unwrap()
        };

        let expected = fingerprint(&results);
        results.schema_mismatches[0].difference = "Int32 vs Int16".into();
        assert_eq!(fingerprint(&results), expected);
        results.schema_mismatches[0].kind = SchemaMismatchKind::ColumnNames;
        assert_ne!(fingerprint(&results), expected);
        results.schema_mismatches[0].kind = SchemaMismatchKind::ColumnTypes;
        results.schema_mismatches[0].native_engine = "DataFusion peer".into();
        assert_ne!(fingerprint(&results), expected);

        results.schema_mismatches.clear();
        results.results.insert(
            "Substrait".into(),
            QueryResult::new(Duration::ZERO).with_error("execution failed"),
        );
        assert_ne!(fingerprint(&results), expected);
    }
}
