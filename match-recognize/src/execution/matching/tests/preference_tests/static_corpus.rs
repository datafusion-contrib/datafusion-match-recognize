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

//! Preference corpora retained from the removed static scanners, run through
//! unified Lane/General continuations and the independent model.
use super::*;

fn check(pattern: &Pattern, rows: &[&str]) {
    let expected = all_matches_with_policy(pattern, rows, EndPolicy::PartitionEnd);
    for route in [Route::General, Route::Automatic] {
        for cuts in [vec![rows.len()], (1..=rows.len()).collect()] {
            if cuts.is_empty() {
                continue;
            }
            for budget in [0, 1] {
                let actual = run(pattern, rows, route, &cuts, budget, 100);
                assert_eq!(
                    actual.rows, expected,
                    "route={route:?}, cuts={cuts:?}, budget={budget}, pattern={pattern:?}, rows={rows:?}"
                );
            }
        }
    }
}

#[test]
fn shared_start_preference_corpus() {
    let mut seed = 0x92d1_f8a7_043b_c615;
    for case in 0..160 {
        let inner = generated_pattern(&mut seed, 3);
        let pattern = match case % 4 {
            0 => inner,
            1 => Pattern::Concat(vec![inner, Pattern::Symbol(Symbol::End)]),
            2 => Pattern::Concat(vec![Pattern::Symbol(Symbol::Start), inner]),
            _ => Pattern::Alternation(vec![inner, Pattern::Symbol(Symbol::End)]),
        };
        let len = (next(&mut seed, 7) + 1) as usize;
        let rows = (0..len)
            .map(|_| {
                ["", "A", "B", "AB", "C", "AC", "BC", "ABC"][next(&mut seed, 8) as usize]
            })
            .collect::<Vec<_>>();
        check(&pattern, &rows);
    }
}

#[test]
fn general_preference_corpus() {
    let mut seed = 0x43de_e7a2_5173_c009;
    for _case in 0..256 {
        let pattern = generated_pattern(&mut seed, 3);
        let len = next(&mut seed, 6) as usize;
        let rows = (0..len)
            .map(|_| {
                ["", "A", "B", "AB", "C", "AC", "BC", "ABC"][next(&mut seed, 8) as usize]
            })
            .collect::<Vec<_>>();
        check(&pattern, &rows);
    }
}

#[test]
fn anchored_preference_corpus() {
    let mut seed = 0x0e53_19ab_4443_4eef;
    let generated = (0..96).map(|case| {
        let inner = generated_pattern(&mut seed, 2);
        let pattern = match case % 4 {
            0 => Pattern::Concat(vec![inner, Pattern::Symbol(Symbol::End)]),
            1 => Pattern::Concat(vec![Pattern::Symbol(Symbol::Start), inner]),
            2 => Pattern::Alternation(vec![
                inner.clone(),
                Pattern::Concat(vec![inner, Pattern::Symbol(Symbol::End)]),
            ]),
            _ => Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Start),
                inner,
                Pattern::Symbol(Symbol::End),
            ]),
        };
        let len = (next(&mut seed, 4) + 1) as usize;
        let rows = (0..len)
            .map(|_| {
                ["", "A", "B", "AB", "C", "AC", "BC", "ABC"][next(&mut seed, 8) as usize]
            })
            .collect::<Vec<_>>();
        (pattern, rows)
    });
    // The first scan reads A, suspends, then needs the newly arrived B to win.
    let across_heads = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Named("B".into())),
        Pattern::Symbol(Symbol::End),
    ]);
    for (pattern, rows) in
        std::iter::once((across_heads, vec!["A", "B"])).chain(generated)
    {
        check(&pattern, &rows);
    }
}

#[test]
fn lane_overlap_reluctance_and_exclusion_corpus() {
    let excl = |name: &str| Pattern::Exclude(Symbol::Named(name.into()));

    let cases: Vec<(&str, Pattern, Vec<&str>)> = vec![
        (
            "overlapping_alt_bounded_tail",
            concat(vec![
                repeat(
                    choice(vec![symbol("A"), symbol("B"), symbol("C")]),
                    RepetitionQuantifier::Range(2, 5),
                ),
                symbol("C"),
            ]),
            vec!["ABC", "BC", "AB", "ABC", "C", "ABC"],
        ),
        (
            "reluctant_overlapping_alt",
            concat(vec![
                repeat(
                    choice(vec![symbol("A"), symbol("B")]),
                    RepetitionQuantifier::RangeReluctant(1, 4),
                ),
                repeat(
                    choice(vec![symbol("B"), symbol("C")]),
                    RepetitionQuantifier::Range(1, 2),
                ),
            ]),
            vec!["AB", "ABC", "ABC", "BC", "C"],
        ),
        (
            "nested_reluctant_branches",
            concat(vec![
                choice(vec![
                    repeat(
                        choice(vec![symbol("A"), symbol("B")]),
                        RepetitionQuantifier::OneOrMoreReluctant,
                    ),
                    repeat(
                        choice(vec![symbol("B"), symbol("C")]),
                        RepetitionQuantifier::OneOrMoreReluctant,
                    ),
                ]),
                symbol("C"),
            ]),
            vec!["ABC", "BC", "ABC", "C"],
        ),
        (
            "excluded_overlapping_alt",
            concat(vec![
                repeat(
                    choice(vec![excl("A"), symbol("B")]),
                    RepetitionQuantifier::Range(1, 3),
                ),
                symbol("C"),
            ]),
            vec!["AB", "AB", "ABC", "C"],
        ),
        (
            "same_row_multi_accept",
            choice(vec![
                repeat(
                    choice(vec![symbol("A"), symbol("B")]),
                    RepetitionQuantifier::Range(1, 3),
                ),
                repeat(
                    choice(vec![symbol("B"), symbol("A")]),
                    RepetitionQuantifier::Range(2, 4),
                ),
            ]),
            vec!["AB", "AB", "AB", "AB"],
        ),
    ];

    for (name, pattern, rows) in cases {
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let (driver, _) =
            preference_driver(&normalized, &["A", "B", "C"], &rows, Route::Automatic);
        assert!(
            driver
                .matcher
                .program
                .base_variant()
                .lane_scan_program()
                .is_some(),
            "{name}"
        );
        for start in 0..rows.len() {
            // The reference grammar excludes excluded symbols. Preserve the
            // old scanner test's Lane-versus-General oracle for these cases.
            let input = &rows[start..];
            let expected = run(&pattern, input, Route::General, &[input.len()], 0, 100);
            if name == "excluded_overlapping_alt" && start == 0 {
                assert!(expected.excluded.contains(&true));
                assert!(expected.excluded.contains(&false));
            }
            for cuts in [vec![input.len()], (1..=input.len()).collect()] {
                let actual = run(&pattern, input, Route::Automatic, &cuts, 1, 100);
                assert_eq!(
                    actual.rows, expected.rows,
                    "{name}, start={start}, cuts={cuts:?}"
                );
                assert_eq!(
                    actual.excluded, expected.excluded,
                    "{name}, start={start}, cuts={cuts:?}"
                );
            }
        }
    }
    let large = concat(vec![
        repeat(
            choice(vec![symbol("A"), symbol("B")]),
            RepetitionQuantifier::Exactly(140),
        ),
        symbol("C"),
    ]);
    let mut rows = vec!["AB"; 140];
    rows.push("C");
    let normalized = NormalizedPattern::Ast(large.clone());
    let (driver, _) =
        preference_driver(&normalized, &["A", "B", "C"], &rows, Route::Automatic);
    let variant = driver.matcher.program.base_variant();
    assert!(variant.automaton().nfa().state_count() > 256);
    assert!(variant.lane_scan_program().is_some());
    let expected = run(&large, &rows, Route::General, &[rows.len()], 0, 100);
    for cuts in [vec![rows.len()], (1..=rows.len()).collect()] {
        let actual = run(&large, &rows, Route::Automatic, &cuts, 7, 100);
        assert_eq!(actual.rows, expected.rows);
        assert_eq!(actual.excluded, expected.excluded);
        assert_eq!(actual.general_starts, 0);
        assert!(actual.lane_starts > 0);
    }
}
