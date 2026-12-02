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

use super::*;

#[test]
fn normalized_pattern_display_preserves_precedence_and_exclusions() {
    let named = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
    let alternative = Pattern::Alternation(vec![named("B"), named("C")]);
    for suffix in [alternative.clone(), Pattern::Group(Box::new(alternative))] {
        assert_eq!(
            Pattern::Concat(vec![named("A"), suffix]).to_string(),
            "A (B|C)"
        );
    }
    let excluded = Pattern::Exclude(Symbol::Named("B".into()));
    assert_eq!(
        Pattern::Concat(vec![named("A"), excluded.clone(), named("C")]).to_string(),
        "A ({- B -}) C"
    );
    assert_eq!(
        Pattern::Concat(vec![
            named("A"),
            Pattern::Repetition(Box::new(excluded), RepetitionQuantifier::OneOrMore),
            named("C"),
        ])
        .to_string(),
        "A ({- B -}+) C"
    );
}

#[test]
fn test_pattern_min_max_rows() {
    let p_sym = Pattern::Symbol(Symbol::Named("A".to_string()));
    assert_eq!(p_sym.min_match_rows(), 1);
    assert_eq!(p_sym.max_match_rows(), Some(1));

    let p_start = Pattern::Symbol(Symbol::Start);
    assert_eq!(p_start.min_match_rows(), 0);
    assert_eq!(p_start.max_match_rows(), Some(0));

    let p_concat = Pattern::Concat(vec![p_sym.clone(), p_sym.clone()]);
    assert_eq!(p_concat.min_match_rows(), 2);
    assert_eq!(p_concat.max_match_rows(), Some(2));

    let p_alt = Pattern::Alternation(vec![p_sym.clone(), p_start.clone()]);
    assert_eq!(p_alt.min_match_rows(), 0);
    assert_eq!(p_alt.max_match_rows(), Some(1));

    let p_star =
        Pattern::Repetition(Box::new(p_sym.clone()), RepetitionQuantifier::ZeroOrMore);
    assert_eq!(p_star.min_match_rows(), 0);
    assert_eq!(p_star.max_match_rows(), None);

    let p_plus =
        Pattern::Repetition(Box::new(p_sym.clone()), RepetitionQuantifier::OneOrMore);
    assert_eq!(p_plus.min_match_rows(), 1);
    assert_eq!(p_plus.max_match_rows(), None);

    let p_range =
        Pattern::Repetition(Box::new(p_sym.clone()), RepetitionQuantifier::Range(2, 5));
    assert_eq!(p_range.min_match_rows(), 2);
    assert_eq!(p_range.max_match_rows(), Some(5));

    let p_nested =
        Pattern::Repetition(Box::new(p_alt.clone()), RepetitionQuantifier::OneOrMore);
    assert_eq!(p_nested.min_match_rows(), 0);
    assert_eq!(p_nested.max_match_rows(), None);
}

#[test]
fn repetition_preferences_preserve_bounds_and_normalization() {
    use RepetitionQuantifier::*;
    for (greedy, spelling, normalized) in [
        (ZeroOrMore, "*", ZeroOrMore),
        (OneOrMore, "+", OneOrMore),
        (AtMostOne, "?", AtMostOne),
        (Exactly(0), "{0}", Exactly(0)),
        (Exactly(2), "{2}", Exactly(2)),
        (AtLeast(0), "{0,}", ZeroOrMore),
        (AtLeast(1), "{1,}", OneOrMore),
        (AtLeast(2), "{2,}", AtLeast(2)),
        (AtMost(1), "{,1}", AtMostOne),
        (AtMost(3), "{,3}", AtMost(3)),
        (Range(0, 1), "{0,1}", AtMostOne),
        (Range(2, 2), "{2,2}", Exactly(2)),
        (Range(1, 3), "{1,3}", Range(1, 3)),
    ] {
        for (quantifier, suffix, expected) in [
            (greedy.clone(), "", normalized.clone()),
            (
                greedy.reluctant_variant().unwrap(),
                "?",
                normalized.reluctant_variant().unwrap(),
            ),
            (
                greedy.possessive_variant().unwrap(),
                "+",
                normalized.possessive_variant().unwrap(),
            ),
        ] {
            assert_eq!(quantifier.to_string(), format!("{spelling}{suffix}"));
            assert_eq!(quantifier.normalized(), expected);
            assert_eq!(
                (quantifier.min_repetitions(), quantifier.max_repetitions()),
                (greedy.min_repetitions(), greedy.max_repetitions())
            );
            assert_eq!(quantifier.is_reluctant(), suffix == "?");
            assert_eq!(quantifier.is_possessive(), suffix == "+");
            if !suffix.is_empty() {
                assert_eq!(quantifier.possessive_variant(), None);
                assert_eq!(quantifier.reluctant_variant(), None);
            }
        }
    }
}

#[test]
fn repeated_bodies_keep_their_grouping_in_display() {
    use RepetitionQuantifier::*;
    let a = Pattern::Symbol(Symbol::Named("A".into()));
    let b = Pattern::Symbol(Symbol::Named("B".into()));
    for (body, quantifier, expected) in [
        (
            Pattern::Repetition(Box::new(a.clone()), OneOrMore),
            AtMostOne,
            "(A+)?",
        ),
        (
            Pattern::Repetition(Box::new(a.clone()), OneOrMoreReluctant),
            OneOrMore,
            "(A+?)+",
        ),
        (
            Pattern::Concat(vec![a.clone(), b.clone()]),
            OneOrMore,
            "(A B)+",
        ),
        (
            Pattern::Alternation(vec![a.clone(), b]),
            OneOrMoreReluctant,
            "(A|B)+?",
        ),
        (Pattern::Group(Box::new(a)), AtMostOneReluctant, "(A)??"),
    ] {
        assert_eq!(
            Pattern::Repetition(Box::new(body), quantifier).to_string(),
            expected
        );
    }
}

#[test]
fn compact_paths_require_greedy_endpoint_selection() {
    use RepetitionQuantifier::*;
    let a = Pattern::Symbol(Symbol::Named("A".into()));
    let b = Pattern::Symbol(Symbol::Named("B".into()));
    for (quantifier, single, prefix_suffix_shape) in [
        (OneOrMore, true, true),
        (OneOrMoreReluctant, false, false),
        (ExactlyReluctant(2), true, false),
    ] {
        let repetition = Pattern::Repetition(Box::new(a.clone()), quantifier);
        assert_eq!(repetition.single_symbol_name().is_some(), single);
        let prefix_suffix = Pattern::Concat(vec![b.clone(), repetition]);
        // Fixed-only forms have no variable middle, so neither has this shape.
        assert_eq!(
            prefix_suffix
                .analysis_summary()
                .fixed_prefix_suffix_structure()
                .is_some(),
            prefix_suffix_shape
        );
    }
    for (inner, expected) in [
        (AtMostOneReluctant, None),
        (Range(2, 3), None),
        (Exactly(2), Some("A")),
        (ExactlyReluctant(2), Some("A")),
    ] {
        let body =
            Pattern::Group(Box::new(Pattern::Repetition(Box::new(a.clone()), inner)));
        let nested = Pattern::Repetition(Box::new(body), OneOrMore);
        assert_eq!(nested.single_symbol_name(), expected, "{nested}");
    }
}

#[test]
fn test_anchor_position_analysis() {
    let sym_a = Pattern::Symbol(Symbol::Named("A".to_string()));
    let start = Pattern::Symbol(Symbol::Start);
    let end = Pattern::Symbol(Symbol::End);

    let p1 = Pattern::Concat(vec![
        start.clone(),
        Pattern::Repetition(Box::new(sym_a.clone()), RepetitionQuantifier::OneOrMore),
    ]);
    let meta1 = p1.structural_info();
    assert!(!meta1.anchored_at_end());

    let p2 = Pattern::Concat(vec![
        Pattern::Repetition(Box::new(sym_a.clone()), RepetitionQuantifier::OneOrMore),
        end.clone(),
    ]);
    let meta2 = p2.structural_info();
    assert!(meta2.anchored_at_end());

    let p3 = Pattern::Concat(vec![
        start.clone(),
        Pattern::Repetition(Box::new(sym_a.clone()), RepetitionQuantifier::OneOrMore),
        end.clone(),
    ]);
    let meta3 = p3.structural_info();
    assert!(meta3.anchored_at_end());
    assert_eq!(p3.analysis_summary().structural_info(), meta3);

    let sym_b = Pattern::Symbol(Symbol::Named("B".to_string()));
    let p4 = Pattern::Alternation(vec![
        Pattern::Concat(vec![start.clone(), sym_a.clone()]),
        Pattern::Concat(vec![start.clone(), sym_b.clone()]),
    ]);
    let meta4 = p4.structural_info();
    assert!(!meta4.anchored_at_end());

    let p5 = Pattern::Alternation(vec![
        Pattern::Concat(vec![start.clone(), sym_a.clone()]),
        sym_b.clone(),
    ]);
    let meta5 = p5.structural_info();
    assert!(!meta5.anchored_at_end());

    let p6 = Pattern::Concat(vec![
        Pattern::Repetition(Box::new(sym_a.clone()), RepetitionQuantifier::AtMostOne),
        start.clone(),
        sym_b.clone(),
    ]);
    let meta6 = p6.structural_info();
    assert!(!meta6.anchored_at_end());

    let mixed_end = Pattern::Alternation(vec![end, sym_a]);
    assert!(mixed_end.has_end_anchor());
    assert!(!mixed_end.structural_info().anchored_at_end());
    assert!(!start.has_end_anchor());

    for quantifier in [
        RepetitionQuantifier::AtMostOne,
        RepetitionQuantifier::AtMostOneReluctant,
        RepetitionQuantifier::Range(0, 1),
    ] {
        let optional_end = Pattern::Concat(vec![
            sym_b.clone(),
            Pattern::Repetition(Box::new(p3.clone()), quantifier),
        ]);
        assert!(!optional_end.structural_info().anchored_at_end());
    }

    let pattern = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Start),
        Pattern::Exclude(Symbol::Named("A".to_string())),
        Pattern::Repetition(
            Box::new(Pattern::Symbol(Symbol::Named("B".to_string()))),
            RepetitionQuantifier::Range(2, 4),
        ),
    ]);

    let info = pattern.structural_info();
    assert_eq!(info.min_match_rows(), 3);
    assert_eq!(info.max_match_rows(), Some(5));
    assert!(info.has_anchors());
    assert!(info.has_exclusions());
    assert!(!info.anchored_at_end());
    assert!(!info.can_match_empty());
}

#[test]
fn empty_alternation_and_zero_row_repetitions_preserve_structural_bounds() {
    use RepetitionQuantifier::*;

    let sym_a = Pattern::Symbol(Symbol::Named("A".into()));
    let start = Pattern::Symbol(Symbol::Start);
    let end = Pattern::Symbol(Symbol::End);

    // Empty alternation must not vacuously report anchored_at_end == true.
    let empty_alt = Pattern::Alternation(vec![]);
    let empty_alt_info = empty_alt.structural_info();
    assert_eq!(
        empty_alt_info,
        PatternStructuralInfo::from_alternation_children(&[])
    );
    assert!(!empty_alt_info.anchored_at_end());
    assert!(!empty_alt_info.has_anchors());
    assert!(!empty_alt_info.has_exclusions());
    assert_eq!(empty_alt_info.min_match_rows(), 0);
    assert_eq!(empty_alt_info.max_match_rows(), Some(0));

    // Non-empty alternation where every branch is end-anchored remains true.
    let all_end_alt = Pattern::Alternation(vec![
        Pattern::Concat(vec![sym_a.clone(), end.clone()]),
        end.clone(),
    ]);
    assert!(all_end_alt.structural_info().anchored_at_end());

    // Unbounded repetitions of zero-row bodies stay bounded at 0 rows.
    for (pattern, expected_anchored_at_end) in [
        (
            Pattern::Repetition(Box::new(start.clone()), OneOrMore),
            false,
        ),
        (
            Pattern::Repetition(Box::new(end.clone()), ZeroOrMore),
            false,
        ),
        (
            Pattern::Repetition(Box::new(end.clone()), AtLeast(2)),
            false,
        ),
        (
            Pattern::Repetition(Box::new(end.clone()), Range(1, 1)),
            true,
        ),
    ] {
        let info = pattern.structural_info();
        assert_eq!(info.min_match_rows(), 0, "{pattern}");
        assert_eq!(info.max_match_rows(), Some(0), "{pattern}");
        assert!(info.has_anchors(), "{pattern}");
        assert_eq!(
            info.anchored_at_end(),
            expected_anchored_at_end,
            "{pattern}"
        );
    }

    // Zero-repetition quantifiers over an unbounded inner body stay bounded at 0 rows.
    let a_plus = Pattern::Repetition(Box::new(sym_a.clone()), OneOrMore);
    for zero_quantifier in [Exactly(0), Range(0, 0), AtMost(0)] {
        let repeated_zero =
            Pattern::Repetition(Box::new(a_plus.clone()), zero_quantifier);
        let info = repeated_zero.structural_info();
        assert_eq!(info.min_match_rows(), 0, "{repeated_zero}");
        assert_eq!(info.max_match_rows(), Some(0), "{repeated_zero}");
        assert!(info.can_match_empty(), "{repeated_zero}");
    }
    let repeated_positive = Pattern::Repetition(Box::new(a_plus), Exactly(2));
    assert_eq!(repeated_positive.min_match_rows(), 2);
    assert_eq!(repeated_positive.max_match_rows(), None);

    // Zero-row anchor repetitions inside a concat preserve boundedness and end-anchoring.
    let a_end_star_end = Pattern::Concat(vec![
        sym_a.clone(),
        Pattern::Repetition(Box::new(end.clone()), ZeroOrMore),
        end,
    ]);
    let info = a_end_star_end.structural_info();
    assert_eq!(info.min_match_rows(), 1);
    assert_eq!(info.max_match_rows(), Some(1));
    assert!(info.has_anchors());
    assert!(info.anchored_at_end());
    assert!(!info.can_match_empty());

    let start_plus_a =
        Pattern::Concat(vec![Pattern::Repetition(Box::new(start), OneOrMore), sym_a]);
    let start_info = start_plus_a.structural_info();
    assert_eq!(start_info.min_match_rows(), 1);
    assert_eq!(start_info.max_match_rows(), Some(1));
    assert!(start_info.has_anchors());
    assert!(!start_info.anchored_at_end());
}

#[test]
fn compact_shape_contracts_keep_complete_segments_and_single_symbol_eligibility() {
    use RepetitionQuantifier::*;
    let named = |name: &str| Pattern::Symbol(Symbol::Named(name.into()));
    let repeat =
        |name, quantifier| Pattern::Repetition(Box::new(named(name)), quantifier);
    let middle = |name: &str, min| FixedPrefixSuffixInfo {
        prefix: vec![],
        middle: name.into(),
        suffix: vec![],
        prefix_rows: 0,
        suffix_rows: 0,
        middle_min_rows: min,
    };
    let a_plus = repeat("A", OneOrMore);
    for (pattern, expected, single) in [
        (a_plus.clone(), Some(middle("A", 1)), Some("A")),
        (
            Pattern::Group(Box::new(a_plus.clone())),
            Some(middle("A", 1)),
            Some("A"),
        ),
        (repeat("A", ZeroOrMore), Some(middle("A", 0)), Some("A")),
        (
            Pattern::Concat(vec![named("START"), a_plus.clone()]),
            Some(FixedPrefixSuffixInfo {
                prefix: vec![("START".into(), 1)],
                prefix_rows: 1,
                ..middle("A", 1)
            }),
            None,
        ),
        (
            Pattern::Concat(vec![named("A"), repeat("B", OneOrMore), named("C")]),
            Some(FixedPrefixSuffixInfo {
                prefix: vec![("A".into(), 1)],
                suffix: vec![("C".into(), 1)],
                prefix_rows: 1,
                suffix_rows: 1,
                ..middle("B", 1)
            }),
            None,
        ),
        (
            Pattern::Concat(vec![
                repeat("A", Exactly(2)),
                repeat("B", OneOrMore),
                repeat("C", Exactly(3)),
            ]),
            Some(FixedPrefixSuffixInfo {
                prefix: vec![("A".into(), 2)],
                suffix: vec![("C".into(), 3)],
                prefix_rows: 2,
                suffix_rows: 3,
                ..middle("B", 1)
            }),
            None,
        ),
        (
            Pattern::Concat(vec![named("A"), repeat("B", ZeroOrMore)]),
            Some(FixedPrefixSuffixInfo {
                prefix: vec![("A".into(), 1)],
                prefix_rows: 1,
                ..middle("B", 0)
            }),
            None,
        ),
        (
            Pattern::Concat(vec![named("A"), repeat("B", AtLeast(3)), named("C")]),
            Some(FixedPrefixSuffixInfo {
                prefix: vec![("A".into(), 1)],
                suffix: vec![("C".into(), 1)],
                prefix_rows: 1,
                suffix_rows: 1,
                ..middle("B", 3)
            }),
            None,
        ),
        (
            Pattern::Concat(vec![a_plus.clone(), repeat("B", OneOrMore)]),
            None,
            None,
        ),
        (
            Pattern::Alternation(vec![named("A"), named("B")]),
            None,
            None,
        ),
        (
            Pattern::Concat(vec![Pattern::Symbol(Symbol::Start), a_plus]),
            None,
            None,
        ),
        (Pattern::Concat(vec![named("A"), named("B")]), None, None),
        (named("A"), None, None),
        (Pattern::Symbol(Symbol::Start), None, None),
        (Pattern::Exclude(Symbol::Named("A".into())), None, None),
        (
            Pattern::Permute(vec![Symbol::Named("A".into()), Symbol::Named("B".into())]),
            None,
            None,
        ),
    ] {
        let summary = pattern.analysis_summary();
        assert_eq!(
            summary.fixed_prefix_suffix_structure(),
            expected.as_ref(),
            "{pattern}"
        );
        assert_eq!(summary.compact_single_symbol_name(), single, "{pattern}");
    }
}
