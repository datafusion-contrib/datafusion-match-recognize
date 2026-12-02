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

//! Selected rows, skip policies, unmatched rows, and empty-match metadata.

use super::*;

#[test]
fn compact_to_next_row_emits_overlapping_suffix_matches() {
    let batch = make_batch(&[1, 2, 3, 4], &[("A", vec![true, true, true, false])]);
    let pattern = rep(sym("A"), RepetitionQuantifier::OneOrMore);
    let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
    let compiled = compile_test_pattern(pattern, &["A"]);
    assert!(matches!(
        compiled.compact_path_shape(),
        Some(CompactPathShape::Single(_))
    ));

    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    let mut matcher = build_test_matcher(
        Arc::clone(&batch.schema()),
        normalized_pattern,
        Arc::clone(&compiled),
        &config,
        |input| {
            input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
            input.set_rows_per_match(RowsPerMatch::OneRow);
        },
    )
    .unwrap();
    matcher.force_generic_scan_for_test(true);

    let (out, metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);

    assert_match_rows(
        &out,
        &[1, 2, 3, 2, 3, 3],
        &[1, 1, 1, 2, 2, 3],
        &[1, 2, 3, 1, 2, 1],
        Some("A"),
    );
    assert!(metrics.route_path_compact.value() > 0);
    assert_eq!(metrics.route_path_ordinary.value(), 0);
    assert!(metrics.accepted_edges.value() > 0);
    assert_selected_path_counts(&metrics, 3);
}

#[test]
fn symbol_target_skips_use_ordinary_paths_and_distinguish_repeated_targets() {
    let batch = make_batch(
        &[1, 2, 3, 4],
        &[
            ("A", vec![true, true, false, false]),
            ("B", vec![false, true, true, false]),
            ("C", vec![false, false, false, true]),
        ],
    );
    let pattern = concat(vec![
        sym("A"),
        rep(sym("B"), RepetitionQuantifier::ZeroOrMore),
        sym("C"),
    ]);
    let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C"]);
    assert!(matches!(
        compiled.compact_path_shape(),
        Some(CompactPathShape::PrefixSuffix(_))
    ));
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_pattern_optimizer = true;
    for (skip, ids, numbers, sequences, classifiers) in [
        (
            AfterMatchSkip::ToFirst("B".into()),
            vec![1, 2, 3, 4, 2, 3, 4],
            vec![1, 1, 1, 1, 2, 2, 2],
            vec![1, 2, 3, 4, 1, 2, 3],
            vec!["A", "B", "B", "C", "A", "B", "C"],
        ),
        (
            AfterMatchSkip::ToLast("B".into()),
            vec![1, 2, 3, 4],
            vec![1; 4],
            vec![1, 2, 3, 4],
            vec!["A", "B", "B", "C"],
        ),
    ] {
        let mut matcher = test_matcher_with_skip_target(
            &batch,
            NormalizedPattern::Ast(pattern.clone()),
            Arc::clone(&compiled),
            &skip,
            SymbolId::try_new(2, compiled.num_symbols()),
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            &config,
        );
        let (out, metrics, _, _, _) =
            run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);
        assert_match_rows(&out, &ids, &numbers, &sequences, None);
        assert_eq!(
            output_array::<StringArray>(&out, MatchMetadataColumn::Classifier.as_ref()),
            &StringArray::from(classifiers)
        );
        assert!(metrics.route_path_ordinary.value() > 0);
        assert_eq!(metrics.route_path_compact.value(), 0);
    }
}

/// Verify that `AFTER MATCH SKIP TO NEXT ROW` allows overlapping matches
/// whereas the default `PAST LAST ROW` does not.
#[test]
fn after_match_skip_to_next_row_allows_overlap() {
    let batch = make_batch(&[1, 2, 3], &[("A", vec![true, true, true])]);
    let pattern = concat(vec![sym("A"), sym("A")]);
    for (skip, ids, matches, sequences) in [
        (
            AfterMatchSkip::PastLastRow,
            &[1, 2][..],
            &[1, 1][..],
            &[1, 2][..],
        ),
        (
            AfterMatchSkip::ToNextRow,
            &[1, 2, 2, 3][..],
            &[1, 1, 2, 2][..],
            &[1, 2, 1, 2][..],
        ),
    ] {
        let mut matcher = matcher_for_pattern(
            &batch,
            pattern.clone(),
            &["A"],
            &skip,
            RowsPerMatch::OneRow,
        );
        let output = run_matcher_to_batch(&mut matcher, &batch);
        assert_match_rows(&output, ids, matches, sequences, Some("A"));
    }
}

#[test]
fn after_match_skip_to_next_row_uses_unanchored_match_start() {
    let batch = make_batch(
        &[1, 2, 3, 4, 5, 6, 7],
        &[
            ("A", vec![false, false, true, true, false, false, false]),
            ("B", vec![true; 7]),
        ],
    );

    let pattern = Pattern::Concat(vec![sym("A"), sym("B"), sym("B"), sym("B")]);

    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A", "B"],
        &AfterMatchSkip::ToNextRow,
        RowsPerMatch::OneRow,
    );

    let out = run_matcher_to_batch(&mut matcher, &batch);
    assert_match_rows(
        &out,
        &[3, 4, 5, 6, 4, 5, 6, 7],
        &[1, 1, 1, 1, 2, 2, 2, 2],
        &[1, 2, 3, 4, 1, 2, 3, 4],
        None,
    );
}

#[test]
fn omit_empty_matches_preserves_match_number_gaps() {
    let batch = make_batch(&[1, 2, 3, 4], &[("A", vec![false, false, true, true])]);
    let pattern = rep(sym("A"), RepetitionQuantifier::ZeroOrMore);
    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A"],
        &AfterMatchSkip::PastLastRow,
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
    );

    let (out, metrics, _, _, _) =
        run_partitioned_matcher_to_batch(&mut matcher, &batch, 0);
    assert_eq!(out.num_rows(), 2);
    assert_selected_path_counts(&metrics, 4);

    assert_match_rows(&out, &[3, 4], &[3, 3], &[1, 2], Some("A"));
}

/// `WITH UNMATCHED ROWS` emits every input row when the pattern matches none.
#[test]
fn with_unmatched_rows_emits_every_input_row() {
    for (matches, ids, classifiers, match_numbers) in [
        (
            vec![false, false, false],
            vec![1, 2, 3],
            vec![None, None, None],
            vec![None, None, None],
        ),
        (
            vec![true, false, true],
            vec![1, 2, 3],
            vec![Some("A"), None, Some("A")],
            vec![Some(1), None, Some(2)],
        ),
    ] {
        let batch = make_batch(&[1, 2, 3], &[("A", matches)]);
        let mut matcher = matcher_for_pattern(
            &batch,
            sym("A"),
            &["A"],
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
        );
        let out = run_matcher_to_batch(&mut matcher, &batch);
        // Consuming PAST LAST ROW matches publish unmatched prefixes in input order.
        assert_eq!(u32_values(&out, "id"), ids);
        assert_eq!(
            output_array::<StringArray>(&out, MatchMetadataColumn::Classifier.as_ref()),
            &StringArray::from(classifiers)
        );
        assert_eq!(
            output_array::<Int64Array>(&out, MatchMetadataColumn::MatchNumber.as_ref()),
            &Int64Array::from(match_numbers)
        );
    }
}

#[test]
fn optional_symbols_emit_matched_rows_and_a_terminal_empty_match() {
    // WithUnmatched retains each matched B row and the terminal empty match;
    // this nullable pattern does not produce an unmatched physical row.
    let batch = make_batch(
        &[1, 2, 3],
        &[
            ("A", vec![false, false, false]),
            ("B", vec![true, true, true]),
        ],
    );

    let pattern = Pattern::Concat(vec![
        rep(sym("B"), RepetitionQuantifier::AtMostOne),
        rep(sym("A"), RepetitionQuantifier::AtMostOne),
    ]);

    let mut matcher = matcher_for_pattern(
        &batch,
        pattern,
        &["A", "B"],
        &AfterMatchSkip::ToNextRow,
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
    );

    let out = run_matcher_to_batch(&mut matcher, &batch);

    // Every physical row matches B, followed by one terminal empty match.
    assert_eq!(out.num_rows(), 4);
    assert_eq!(
        array_at::<UInt32Array>(&out, 0).iter().collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3), None]
    );

    let base = batch.num_columns();
    let classifier = array_at::<StringArray>(&out, base);
    let match_num = array_at::<Int64Array>(&out, base + 1);

    assert_eq!(
        classifier,
        &StringArray::from(vec![Some("B"), Some("B"), Some("B"), None])
    );
    assert_eq!(match_num, &Int64Array::from(vec![1, 2, 3, 4]));
}

fn run_empty_match_pattern(
    rows_per_match: RowsPerMatch,
    anchored_at_end: bool,
    after_match_skip: AfterMatchSkip,
) -> RecordBatch {
    let batch = make_batch(&[1, 2, 3], &[("A", vec![false, false, false])]);
    let repeated = rep(sym("A"), RepetitionQuantifier::ZeroOrMore);
    let pattern = if anchored_at_end {
        Pattern::Concat(vec![repeated, Pattern::Symbol(Symbol::End)])
    } else {
        repeated
    };
    let skip_target = matches!(
        &after_match_skip,
        AfterMatchSkip::ToFirst(_) | AfterMatchSkip::ToLast(_)
    )
    .then(|| SymbolId::try_new(1, 2).unwrap());
    let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
    let compiled = compile_test_pattern(pattern, &["A"]);
    let mut matcher = test_matcher_with_skip_target(
        &batch,
        normalized_pattern,
        compiled,
        &after_match_skip,
        skip_target,
        rows_per_match,
        &MatchRecognizeConfig::default(),
    );

    let (batches, metrics, _, _, _) =
        run_partitioned_matcher_to_batches(&mut matcher, &batch, 0);
    let schema = metadata_output(
        &batch,
        matcher.automaton(),
        matcher.program.rows_per_match().clone(),
    )
    .spec
    .build_arrow_schema(batch.schema().as_ref());
    let out = datafusion::arrow::compute::concat_batches(&schema, &batches).unwrap();
    assert_selected_path_counts(&metrics, if anchored_at_end { 1 } else { 4 });
    out
}

#[test]
fn terminal_empty_output_policies_preserve_virtual_and_unmatched_metadata() {
    for (mode, skip, ids, numbers) in [
        (
            RowsPerMatch::OneRow,
            AfterMatchSkip::PastLastRow,
            vec![None],
            vec![Some(1)],
        ),
        (
            RowsPerMatch::OneRow,
            AfterMatchSkip::ToNextRow,
            vec![None],
            vec![Some(1)],
        ),
        (
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
            AfterMatchSkip::PastLastRow,
            vec![None],
            vec![Some(1)],
        ),
        (
            RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            AfterMatchSkip::PastLastRow,
            vec![],
            vec![],
        ),
        (
            RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
            AfterMatchSkip::PastLastRow,
            vec![None, Some(1), Some(2), Some(3)],
            vec![Some(1), None, None, None],
        ),
    ] {
        let out = run_empty_match_pattern(mode, true, skip);
        assert_eq!(
            output_array::<UInt32Array>(&out, "id")
                .iter()
                .collect::<Vec<_>>(),
            ids
        );
        for column in [
            MatchMetadataColumn::MatchNumber,
            MatchMetadataColumn::MatchSequenceNumber,
        ] {
            assert_eq!(
                output_array::<Int64Array>(&out, column.as_ref())
                    .iter()
                    .collect::<Vec<_>>(),
                numbers
            );
        }
        assert_eq!(
            output_array::<StringArray>(&out, MatchMetadataColumn::Classifier.as_ref())
                .null_count(),
            out.num_rows()
        );
    }
    let batch = make_batch(&[1, 2, 3], &[("B", vec![false, false, false])]);
    let pattern = Pattern::Alternation(vec![sym("B"), Pattern::Symbol(Symbol::End)]);
    let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
    let compiled = compile_test_pattern(pattern, &["B"]);

    let mut matcher = test_matcher_with_skip_target(
        &batch,
        normalized_pattern,
        compiled,
        &AfterMatchSkip::PastLastRow,
        None,
        RowsPerMatch::OneRow,
        &MatchRecognizeConfig::default(),
    );

    let out = run_matcher_to_batch(&mut matcher, &batch);
    assert_single_empty_match_metadata(&out);
}

#[test]
fn virtual_end_empty_match_advances_for_symbol_target_skips() {
    for (anchored, expected_ids) in [
        (true, vec![None]),
        (false, vec![Some(1), Some(2), Some(3), None]),
    ] {
        let out = run_empty_match_pattern(
            RowsPerMatch::OneRow,
            anchored,
            AfterMatchSkip::ToFirst("A".into()),
        );
        assert_eq!(
            output_array::<UInt32Array>(&out, "id")
                .iter()
                .collect::<Vec<_>>(),
            expected_ids,
        );
        assert_eq!(
            i64_values(&out, MatchMetadataColumn::MatchNumber.as_ref()),
            (1..=out.num_rows() as i64).collect::<Vec<_>>(),
        );
    }
}

#[test]
fn unanchored_empty_pattern_includes_partition_end() {
    let out = run_empty_match_pattern(
        RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        false,
        AfterMatchSkip::PastLastRow,
    );
    let ids = output_array::<UInt32Array>(&out, "id");
    assert_eq!(
        ids.iter().collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3), None]
    );
    assert_eq!(
        i64_values(&out, MatchMetadataColumn::MatchNumber.as_ref()),
        vec![1, 2, 3, 4]
    );
}
