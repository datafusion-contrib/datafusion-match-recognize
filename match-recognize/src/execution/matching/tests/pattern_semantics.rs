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

//! Alternation, permutation, quantifier, and restart precedence on truth-row test_cases.

use super::*;
use crate::core::RepetitionQuantifier::{AtMostOne, OneOrMore, Range, ZeroOrMore};

struct CaseOptions {
    input_symbols: Option<&'static [&'static str]>,
    after_skip: AfterMatchSkip,
    after_skip_target: Option<SymbolId>,
    all_rows: bool,
    id_start: u32,
    ids: Option<&'static [u32]>,
    classifiers: Option<&'static [&'static str]>,
    null_classifiers: bool,
    match_numbers: Option<&'static [i64]>,
    terminal_empty: bool,
}

impl Default for CaseOptions {
    fn default() -> Self {
        Self {
            input_symbols: None,
            after_skip: AfterMatchSkip::PastLastRow,
            after_skip_target: None,
            all_rows: false,
            id_start: 1,
            ids: None,
            classifiers: None,
            null_classifiers: false,
            match_numbers: None,
            terminal_empty: false,
        }
    }
}

fn expected_values<T: Copy>(values: &[T], terminal_empty: bool) -> Vec<Option<T>> {
    values
        .iter()
        .copied()
        .map(Some)
        .chain(terminal_empty.then_some(None))
        .collect()
}

fn run_pattern_semantics_case(
    label: &str,
    input: &[&str],
    symbols: &[&str],
    pattern: Pattern,
    expected_rows: usize,
    case: CaseOptions,
) {
    let ids = (0..input.len())
        .map(|index| case.id_start + u32::try_from(index).unwrap())
        .collect::<Vec<_>>();
    let input_symbols = case.input_symbols.unwrap_or(symbols);
    assert!(
        input_symbols.iter().all(|symbol| symbol.len() == 1),
        "{label} uses a compact truth-row test_case with a non-single-letter symbol"
    );
    let predicates = input_symbols
        .iter()
        .map(|symbol| {
            (
                *symbol,
                input
                    .iter()
                    .map(|row| row.contains(symbol))
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let batch = make_batch(&ids, &predicates);
    let output = run_pattern_to_batch(
        &batch,
        pattern,
        symbols,
        case.after_skip,
        case.after_skip_target,
        if case.all_rows {
            RowsPerMatch::AllRows(EmptyMatchesMode::Show)
        } else {
            RowsPerMatch::OneRow
        },
    );

    assert_eq!(
        output.num_rows(),
        expected_rows + usize::from(case.terminal_empty),
        "{label}"
    );
    let classifiers =
        || output_array::<StringArray>(&output, MatchMetadataColumn::Classifier.as_ref());
    if case.terminal_empty {
        let last = output.num_rows() - 1;
        assert!(output_array::<UInt32Array>(&output, "id").is_null(last));
        assert!(classifiers().is_null(last));
    }
    if let Some(expected) = case.ids {
        assert_eq!(
            output_array::<UInt32Array>(&output, "id")
                .iter()
                .collect::<Vec<_>>(),
            expected_values(expected, case.terminal_empty),
            "{label}"
        );
    }
    if let Some(expected) = case.classifiers {
        let classifiers = classifiers();
        assert_eq!(
            classifiers.iter().collect::<Vec<_>>(),
            expected_values(expected, case.terminal_empty),
            "{label}"
        );
    }
    if case.null_classifiers {
        let classifiers = classifiers();
        assert_eq!(classifiers.null_count(), classifiers.len(), "{label}");
    }
    if let Some(expected) = case.match_numbers {
        assert_eq!(
            i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref()),
            expected,
            "{label}"
        );
    }
}

/// A gap is omitted while each selected input row gets its own match metadata.
#[test]
fn single_symbol_match() {
    let batch = make_batch(&[1, 2, 3, 4], &[("A", vec![true, false, true, true])]);
    let mut matcher = matcher_for_pattern(
        &batch,
        sym("A"),
        &["A"],
        &AfterMatchSkip::PastLastRow,
        RowsPerMatch::OneRow,
    );
    let out = run_matcher_to_batch(&mut matcher, &batch);
    assert_match_rows(&out, &[1, 3, 4], &[1, 2, 3], &[1; 3], Some("A"));
}

#[test]
fn possessive_quantifier_prevents_backtracking() {
    for padding in [0, 63] {
        let mut names = (0..padding)
            .map(|index| format!("P{index:02}"))
            .collect::<Vec<_>>();
        names.push("A".to_owned());
        let symbols = names.iter().map(String::as_str).collect::<Vec<_>>();
        let columns = symbols
            .iter()
            .map(|&name| (name, vec![name == "A"; 2]))
            .collect::<Vec<_>>();
        let batch = make_batch(&[1, 2], &columns);

        // Greedy A+ A can backtrack and should match.
        let greedy_pattern = Pattern::Concat(vec![rep(sym("A"), OneOrMore), sym("A")]);
        let mut greedy_matcher = matcher_for_pattern(
            &batch,
            greedy_pattern,
            &symbols,
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::OneRow,
        );
        let greedy_out = run_matcher_to_batch(&mut greedy_matcher, &batch);
        assert!(greedy_out.num_rows() > 0, "padding={padding}");

        // Possessive A++ A should fail on the same input (no backtracking allowed).
        let possessive_pattern = Pattern::Concat(vec![
            rep(sym("A"), RepetitionQuantifier::OneOrMorePossessive),
            sym("A"),
        ]);
        let mut possessive_matcher = matcher_for_pattern(
            &batch,
            possessive_pattern,
            &symbols,
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::OneRow,
        );
        let possessive_batches = run_matcher_to_batches(&mut possessive_matcher, &batch);
        assert!(
            possessive_batches.is_empty(),
            "A++ A should not backtrack into a successful match, padding={padding}"
        );
    }
}

#[test]
fn alternation_defers_value_dedup_until_precedence_is_compared() {
    let batch = make_batch(&[1], &[("A", vec![true]), ("B", vec![true])]);
    for (pattern, winner) in [(sym("A"), "A"), (alt(vec![sym("B"), sym("A")]), "B")] {
        let mut matcher = matcher_for_pattern(
            &batch,
            pattern,
            &["A", "B"],
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::OneRow,
        );
        matcher.force_generic_scan_for_test(true);
        matcher.force_generic_scan_for_test(true);
        let out = run_matcher_to_batch(&mut matcher, &batch);
        assert_match_rows(&out, &[1], &[1], &[1], Some(winner));
    }
}

#[test]
fn possessive_exit_after_optional_suffix_is_pruned_in_general_row_loop() {
    // B is present in the partition but cannot consume the second row.
    let batch = make_batch(
        &[1, 2],
        &[("A", vec![true, true]), ("B", vec![true, false])],
    );
    for (quantifier, expected_rows) in [
        (OneOrMore, 2),
        (RepetitionQuantifier::OneOrMorePossessive, 0),
    ] {
        let body = concat(vec![sym("A"), rep(sym("B"), AtMostOne)]);
        let mut matcher = matcher_for_pattern(
            &batch,
            concat(vec![rep(body, quantifier), sym("A")]),
            &["A", "B"],
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::AllRows(EmptyMatchesMode::Show),
        );
        matcher.force_generic_scan_for_test(true);
        matcher.force_generic_scan_for_test(true);
        let rows = run_matcher_to_batches(&mut matcher, &batch)
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>();
        assert_eq!(rows, expected_rows);
    }
}

#[test]
fn possessive_prefix_preserves_nullable_loop_exit_in_general_row_loop() {
    use RepetitionQuantifier::{
        AtMostOneReluctant, OneOrMorePossessive, ZeroOrMorePossessive,
    };

    let cases = [
        (
            concat(vec![
                rep(sym("X"), ZeroOrMorePossessive),
                rep(
                    alt(vec![sym("A"), rep(sym("B"), AtMostOneReluctant)]),
                    OneOrMore,
                ),
            ]),
            vec!["X", "A", "B"],
            vec!["X", "A"],
        ),
        (
            alt(vec![
                concat(vec![
                    rep(sym("A"), OneOrMorePossessive),
                    rep(rep(sym("B"), AtMostOneReluctant), OneOrMore),
                    sym("C"),
                ]),
                rep(sym("E"), AtMostOneReluctant),
            ]),
            vec!["A", "B", "BC", "C"],
            vec!["A", "B", "C"],
        ),
    ];
    for (pattern, rows, expected) in cases {
        let symbols = ["X", "A", "B", "C", "E"];
        let columns = symbols
            .iter()
            .map(|&name| (name, rows.iter().map(|row| row.contains(name)).collect()))
            .collect::<Vec<_>>();
        let ids = (1..=rows.len() as u32).collect::<Vec<_>>();
        let batch = make_batch(&ids, &columns);
        let mut matcher = matcher_for_pattern(
            &batch,
            pattern,
            &symbols,
            &AfterMatchSkip::PastLastRow,
            RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        );
        matcher.force_generic_scan_for_test(true);
        let output = run_matcher_to_batch(&mut matcher, &batch);
        assert_eq!(
            output_array::<StringArray>(
                &output,
                MatchMetadataColumn::Classifier.as_ref()
            )
            .iter()
            .collect::<Vec<_>>(),
            expected.iter().copied().map(Some).collect::<Vec<_>>(),
        );
        assert_eq!(
            output_array::<UInt32Array>(&output, "id")
                .iter()
                .collect::<Vec<_>>(),
            ids[..expected.len()]
                .iter()
                .copied()
                .map(Some)
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            i64_values(&output, MatchMetadataColumn::MatchNumber.as_ref()),
            vec![1; expected.len()],
        );
    }
}

macro_rules! pattern_semantics_tests {
    ($($(#[$attr:meta])* $name:ident {
        $input:expr, $symbols:expr, $rows:expr;
        $pattern:expr;
        $($field:ident: $value:expr),* $(,)?
    })+) => {
        $(
            $(#[$attr])*
            #[test]
            fn $name() {
                run_pattern_semantics_case(
                    stringify!($name), $input, $symbols, $pattern, $rows,
                    CaseOptions { $($field: $value,)* ..Default::default() },
                );
            }
        )+
    };
}

#[test]
fn permute_recognition_and_argument_order_precedence() {
    struct Case {
        label: &'static str,
        rows: &'static [&'static str],
        order: &'static [&'static str],
        classifiers: &'static [&'static str],
    }
    for Case {
        label,
        rows,
        order,
        classifiers,
    } in [
        Case {
            label: "AB-only",
            rows: &["A", "B"],
            order: &["A", "B"],
            classifiers: &["A", "B"],
        },
        Case {
            label: "BA-only",
            rows: &["B", "A"],
            order: &["A", "B"],
            classifiers: &["B", "A"],
        },
        Case {
            label: "ambiguous-AB",
            rows: &["AB", "AB"],
            order: &["A", "B"],
            classifiers: &["A", "B"],
        },
        Case {
            label: "ambiguous-BA",
            rows: &["AB", "AB"],
            order: &["B", "A"],
            classifiers: &["B", "A"],
        },
    ] {
        run_pattern_semantics_case(
            label,
            rows,
            order,
            permute_pattern(order),
            2,
            CaseOptions {
                input_symbols: Some(&["A", "B"]),
                match_numbers: Some(&[1, 1]),
                classifiers: Some(classifiers),
                ..Default::default()
            },
        );
    }
}

pattern_semantics_tests! {
    /// Leftmost precedence: with ambiguous A|B the engine must pick A.
    alternation_leftmost_single_row {
        &["AB", "B", "A"], &["A", "B"], 3;
        alt(vec![sym("A"), sym("B")]);
        classifiers: Some(&["A", "B", "A"]),
    }

    /// End-anchor acceptance must still preserve leftmost branch precedence when
    /// equivalent threads converge before the anchor.
    alternation_leftmost_survives_end_anchor_equivalent_dedup {
        &["ACD"; 3], &["A", "C", "D"], 2;
        concat(vec![
            alt(vec![sym("C"), sym("D")]),
            sym("A"),
            Pattern::Symbol(Symbol::End),
        ]);
        after_skip: AfterMatchSkip::ToNextRow,
        all_rows: true,
        ids: Some(&[2, 3]),
        classifiers: Some(&["C", "A"]),
    }

    /// Leftmost precedence beats greedy length: (A | AA) on input AA must choose the single A first.
    alternation_leftmost_beats_greedy {
        &["A", "A"], &["A"], 2;
        alt(vec![sym("A"), concat(vec![sym("A"), sym("A")])]);
        classifiers: Some(&["A", "A"]),
        match_numbers: Some(&[1, 2]),
    }

    /// `(A A) | A` chooses the earlier two-row branch.
    precedence_leftmost_longer_branch_first {
        &["A", "A"], &["A"], 2;
        alt(vec![concat(vec![sym("A"), sym("A")]), sym("A")]);
        match_numbers: Some(&[1, 1]),
    }

    /// `(A | B)+` applies branch order within every iteration.
    precedence_quantified_alternation_leftmost_per_iteration {
        &["A", "B", "AB"], &["A", "B"], 3;
        rep(alt(vec![sym("A"), sym("B")]), OneOrMore);
        classifiers: Some(&["A", "B", "A"]),
        match_numbers: Some(&[1, 1, 1]),
    }

    /// A common prefix does not erase the branch order.
    precedence_alternation_sequences_common_prefix {
        &["A", "BC"], &["A", "B", "C"], 2;
        alt(vec![
            concat(vec![sym("A"), sym("B")]),
            concat(vec![sym("A"), sym("C")]),
        ]);
        classifiers: Some(&["A", "B"]),
    }

    /// A quantified alternation spans several unequal subsequences.
    precedence_complex_quantifier_with_alternation_subsequences {
        &["A", "B", "C", "D", "E", "A", "B", "C"], &["A", "B", "C", "D", "E"], 8;
        rep(
            alt(vec![
                concat(vec![sym("A"), sym("B"), sym("C")]),
                concat(vec![sym("D"), sym("E")]),
            ]),
            OneOrMore,
        );
        match_numbers: Some(&[1; 8]),
    }

    /// A bounded repetition greedily takes its available maximum.
    precedence_bounded_quantifier_with_alternation {
        &["A", "B", "A"], &["A", "B"], 3;
        rep(alt(vec![sym("A"), sym("B")]), Range(2, 3));
        match_numbers: Some(&[1, 1, 1]),
        classifiers: Some(&["A", "B", "A"]),
    }

    /// Consecutive alternatives resolve branch order independently.
    precedence_consecutive_alternations {
        &["AB", "CD"], &["A", "B", "C", "D"], 2;
        concat(vec![
            alt(vec![sym("A"), sym("B")]),
            alt(vec![sym("C"), sym("D")]),
        ]);
        classifiers: Some(&["A", "C"]),
        match_numbers: Some(&[1; 2]),
    }

    /// Check nested alternatives in `A | (B | (C | D))`.
    ///
    /// Earlier branches fail progressively, exposing B/C/D nested preference.
    precedence_deeply_nested_alternations {
        &["BCD", "CD", "D"], &["A", "B", "C", "D"], 3;
        alt(vec![
            sym("A"),
            alt(vec![sym("B"), alt(vec![sym("C"), sym("D")])]),
        ]);
        classifiers: Some(&["B", "C", "D"]),
        match_numbers: Some(&[1, 2, 3]),
    }

    /// A quantified nested alternative preserves per-iteration branch order.
    precedence_nested_alternation_in_quantifier {
        &["ABC", "BC"], &["A", "B", "C"], 2;
        rep(
            alt(vec![sym("A"), alt(vec![sym("B"), sym("C")])]),
            OneOrMore,
        );
        classifiers: Some(&["A", "B"]),
        match_numbers: Some(&[1, 1]),
    }

    /// Equal-length nested sequences retain the outer branch order.
    precedence_alternation_with_nested_sequence_branches {
        &["ACD", "BE"], &["A", "B", "C", "D", "E"], 2;
        alt(vec![
            concat(vec![sym("A"), sym("B")]),
            concat(vec![alt(vec![sym("C"), sym("D")]), sym("E")]),
        ]);
        classifiers: Some(&["A", "B"]),
    }

    /// Mixed nesting applies outer and inner branch order consistently.
    precedence_mixed_nesting_alternation_and_sequence {
        &["ABD", "CE"], &["A", "B", "C", "D", "E"], 2;
        alt(vec![
            concat(vec![alt(vec![sym("A"), sym("B")]), sym("C")]),
            concat(vec![sym("D"), sym("E")]),
        ]);
        classifiers: Some(&["A", "C"]),
        match_numbers: Some(&[1; 2]),
    }
}

#[test]
fn symbol_target_first_and_last_choose_different_restart_rows() {
    for (label, skip, ids, classifiers, groups) in [
        (
            "first target",
            AfterMatchSkip::ToFirst("B".into()),
            &[0, 1, 2, 3, 1, 2, 3, 2, 3][..],
            &["A", "B", "B", "B", "A", "B", "B", "A", "B"][..],
            &[1, 1, 1, 1, 2, 2, 2, 3, 3][..],
        ),
        (
            "last target",
            AfterMatchSkip::ToLast("B".into()),
            &[0, 1, 2, 3][..],
            &["A", "B", "B", "B"][..],
            &[1, 1, 1, 1][..],
        ),
    ] {
        run_pattern_semantics_case(
            label,
            &["A", "AB", "AB", "B"],
            &["A", "B"],
            concat(vec![sym("A"), rep(sym("B"), OneOrMore)]),
            ids.len(),
            CaseOptions {
                all_rows: true,
                id_start: 0,
                after_skip: skip,
                after_skip_target: SymbolId::try_new(2, 3),
                ids: Some(ids),
                classifiers: Some(classifiers),
                match_numbers: Some(groups),
                ..Default::default()
            },
        );
    }
}

pattern_semantics_tests! {
    alternation_optional_prefix_with_quantified_alternation {
        &["ABC"; 6], &["A", "B", "C"], 5;
        concat(vec![
            rep(sym("A"), AtMostOne),
            sym("B"),
            sym("B"),
            rep(
                alt(vec![
                    concat(vec![sym("B"), sym("C")]),
                    concat(vec![sym("C"), sym("B")]),
                ]),
                OneOrMore,
            ),
        ]);
        all_rows: true,
        ids: Some(&[1, 2, 3, 4, 5]),
        classifiers: Some(&["A", "B", "B", "B", "C"]),
        match_numbers: Some(&[1; 5]),
    }

    quantifier_optional_ambiguous_greedy {
        &["A", "A"], &["A"], 2;
        concat(vec![rep(sym("A"), AtMostOne), sym("A")]);
        match_numbers: Some(&[1, 1]),
    }

    optional_prefix_and_repeat_consume_required_suffix {
        &["A", "B", "C", "C", "D"], &["A", "B", "C", "D"], 5;
        concat(vec![
            rep(sym("A"), AtMostOne),
            rep(sym("B"), AtMostOne),
            rep(sym("C"), ZeroOrMore),
            sym("D"),
        ]);
        classifiers: Some(&["A", "B", "C", "C", "D"]),
        match_numbers: Some(&[1; 5]),
    }

    quantifier_nullable_greedy_still_consumes {
        &["A"], &["A"], 1;
        rep(sym("A"), ZeroOrMore);
        all_rows: true,
        classifiers: Some(&["A"]),
        terminal_empty: true,
    }

    quantifier_bounded_range_greedy_precedence {
        &["AB"; 10], &["A", "B"], 9;
        concat(vec![rep(sym("A"), Range(3, 8)), rep(sym("B"), AtMostOne)]);
        all_rows: true,
        ids: Some(&[1, 2, 3, 4, 5, 6, 7, 8, 9]),
        classifiers: Some(&["A", "A", "A", "A", "A", "A", "A", "A", "B"]),
        match_numbers: Some(&[1; 9]),
    }

    greedy_star_precedence {
        &["ABC"; 6], &["A", "B", "C"], 6;
        concat(vec![
            rep(sym("B"), ZeroOrMore),
            rep(sym("C"), AtMostOne),
            rep(sym("A"), OneOrMore),
        ]);
        all_rows: true,
        classifiers: Some(&["B", "B", "B", "B", "B", "A"]),
        match_numbers: Some(&[1; 6]),
    }

    quantifier_empty_leftmost_beats_non_empty {
        &["B"], &["A", "B"], 1;
        alt(vec![rep(sym("A"), ZeroOrMore), rep(sym("B"), OneOrMore)]);
        all_rows: true,
        ids: Some(&[1]),
        null_classifiers: true,
        match_numbers: Some(&[1, 2]),
        terminal_empty: true,
    }

    quantifier_empty_fallback_survives_partial_alternative {
        &["B"], &["A", "B", "C"], 1;
        alt(vec![
            rep(sym("A"), ZeroOrMore),
            concat(vec![sym("B"), sym("C")]),
        ]);
        all_rows: true,
        ids: Some(&[1]),
        null_classifiers: true,
        match_numbers: Some(&[1, 2]),
        terminal_empty: true,
    }

    ambiguous_bounded_and_unbounded_quantifiers_preserve_priority {
        &["AB"; 6], &["A", "B"], 5;
        concat(vec![
            rep(sym("A"), Range(1, 3)),
            rep(concat(vec![sym("A"), sym("A")]), ZeroOrMore),
            sym("A"),
            sym("B"),
        ]);
        all_rows: true,
        ids: Some(&[1, 2, 3, 4, 5]),
        classifiers: Some(&["A", "A", "A", "A", "B"]),
        match_numbers: Some(&[1; 5]),
    }

    quantifier_bounded_zero_leftmost_beats_non_empty {
        &["B"], &["A", "B"], 1;
        alt(vec![rep(sym("A"), Range(0, 2)), rep(sym("B"), OneOrMore)]);
        all_rows: true,
        ids: Some(&[1]),
        null_classifiers: true,
        match_numbers: Some(&[1, 2]),
        terminal_empty: true,
    }

    quantifier_no_fallback_when_left_fails_minimum {
        &["B"], &["A", "B"], 1;
        alt(vec![rep(sym("A"), OneOrMore), rep(sym("B"), OneOrMore)]);
        ids: Some(&[1]),
        classifiers: Some(&["B"]),
        match_numbers: Some(&[1]),
    }

    quantifier_optional_empty_in_alternation_with_continuation {
        &["BC", ""], &["A", "B", "C"], 1;
        concat(vec![
            alt(vec![rep(sym("A"), AtMostOne), sym("B")]),
            sym("C"),
        ]);
        ids: Some(&[1]),
        classifiers: Some(&["C"]),
        match_numbers: Some(&[1]),
    }

    optional_with_nested_alternation {
        &["AB"; 6], &["A", "B"], 6;
        concat(vec![
            rep(sym("A"), AtMostOne),
            rep(
                alt(vec![
                    concat(vec![sym("B"), sym("A")]),
                    concat(vec![sym("A"), sym("B")]),
                ]),
                AtMostOne,
            ),
        ]);
        all_rows: true,
        ids: Some(&[1, 2, 3, 4, 5, 6]),
        classifiers: Some(&["A", "B", "A", "A", "B", "A"]),
        terminal_empty: true,
    }
}
