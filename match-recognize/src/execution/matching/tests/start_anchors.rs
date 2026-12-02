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

//! Mandatory and optional start anchors during partition scanning.

use super::*;

#[test]
fn full_anchors_require_both_partition_boundaries() {
    for (values, matches) in [
        (vec![true, true, true], true),
        (vec![false, true, true], false),
        (vec![true, true, false], false),
    ] {
        let batch = make_batch(&[1, 2, 3], &[("A", values)]);
        let pattern = concat(vec![
            Pattern::Symbol(Symbol::Start),
            rep(sym("A"), RepetitionQuantifier::OneOrMore),
            Pattern::Symbol(Symbol::End),
        ]);
        let mut matcher = matcher_for_pattern(
            &batch,
            pattern,
            &["A"],
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::OneRow,
        );
        let output = run_matcher_to_batches(&mut matcher, &batch);
        if matches {
            let out =
                datafusion::arrow::compute::concat_batches(&output[0].schema(), &output)
                    .unwrap();
            assert_match_rows(&out, &[1, 2, 3], &[1; 3], &[1, 2, 3], Some("A"));
        } else {
            assert!(output.is_empty());
        }
    }
}

#[test]
fn start_anchor_stops_after_partition_start_attempt() {
    let pattern = concat(vec![Pattern::Symbol(Symbol::Start), sym("A")]);
    let compiled = compile_test_pattern(pattern.clone(), &["A"]);
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    for (matches, expected_ids) in [(vec![true; 4], vec![1]), (vec![false, true], vec![])]
    {
        let ids = (1..=matches.len() as u32).collect::<Vec<_>>();
        let batch = make_batch(&ids, &[("A", matches)]);
        let build = || {
            build_test_matcher(
                batch.schema(),
                NormalizedPattern::Ast(pattern.clone()),
                Arc::clone(&compiled),
                &config,
                |input| {
                    input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
                    input.set_rows_per_match(RowsPerMatch::OneRow);
                },
            )
            .unwrap()
        };
        let admitted = !expected_ids.is_empty();
        for budget in [0, 1] {
            let mut fast = build();
            let (actual, metrics, yielded, _, _) =
                run_partitioned_matcher_to_batches(&mut fast, &batch, budget);
            assert_eq!(yielded, budget != 0);
            // A failed first-row guard rejects admission before tier selection.
            assert_eq!(
                metrics.route_tier_compact.value()
                    + metrics.route_tier_standard.value()
                    + metrics.route_tier_accumulator.value(),
                usize::from(admitted),
                "budget {budget}",
            );
            assert_eq!(metrics.route_scan_specialized.value(), 0);
            assert_eq!(metrics.route_scan_generic.value() > 0, admitted);
            if admitted {
                assert_eq!(
                    u32_values(
                        &datafusion::arrow::compute::concat_batches(
                            &actual[0].schema(),
                            &actual
                        )
                        .unwrap(),
                        "id"
                    ),
                    expected_ids
                );
            } else {
                assert!(actual.is_empty());
            }
        }
    }
}

#[test]
fn bounded_end_anchor_cannot_move_past_mandatory_start() {
    let batch = make_batch(&[1, 2], &[("A", vec![true, true])]);
    let pattern = concat(vec![
        Pattern::Symbol(Symbol::Start),
        sym("A"),
        Pattern::Symbol(Symbol::End),
    ]);
    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A"],
        &AfterMatchSkip::PastLastRow,
        RowsPerMatch::OneRow,
    );
    let (output, metrics, _, _, _) =
        run_partitioned_matcher_to_batches(&mut matcher, &batch, 0);

    assert!(output.is_empty());
    assert_eq!(metrics.route_scan_generic.value(), 0);
}

#[test]
fn optional_start_anchor_does_not_stop_later_starts() {
    let batch = make_batch(&[1, 2, 3, 4], &[("A", vec![true, true, true, true])]);
    let pattern = Pattern::Concat(vec![
        rep(
            Pattern::Symbol(Symbol::Start),
            RepetitionQuantifier::AtMostOne,
        ),
        sym("A"),
    ]);
    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A"],
        &AfterMatchSkip::ToNextRow,
        RowsPerMatch::OneRow,
    );
    let start_plan = matcher.program.base_variant().start_symbol_plan();
    assert!(start_plan.enabled_conditions().is_some());
    assert!(start_plan.enabled_successor_conditions().is_none());

    let (out, _metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);

    assert_eq!(out.num_rows(), 4);
}

#[test]
fn start_anchor_empty_fallback_survives_partial_alternative() {
    for ids in [vec![1], vec![1, 2]] {
        let batch = make_batch(
            &ids,
            &[
                ("A", ids.iter().map(|&id| id == 1).collect()),
                ("B", ids.iter().map(|&id| id == 2).collect()),
            ],
        );
        let pattern = Pattern::Alternation(vec![
            Pattern::Concat(vec![sym("A"), sym("B")]),
            Pattern::Symbol(Symbol::Start),
        ]);
        let out = run_pattern_to_batch(
            &batch,
            pattern,
            &["A", "B"],
            AfterMatchSkip::PastLastRow,
            None,
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        );
        assert_eq!(u32_values(&out, "id"), ids);
        let classifiers =
            output_array::<StringArray>(&out, MatchMetadataColumn::Classifier.as_ref());
        if ids.len() == 1 {
            assert_match_rows(&out, &[1], &[1], &[1], None);
            assert!(classifiers.is_null(0));
        } else {
            assert_eq!(
                classifiers.iter().collect::<Vec<_>>(),
                [Some("A"), Some("B")]
            );
        }
    }
}
