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

use crate::core::{NormalizedPattern, Pattern, RepetitionQuantifier, Symbol};
use crate::nfa::pattern_optimizer::PatternOptimizer;
use std::collections::HashMap;

fn sym(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.to_string()))
}

fn rep(pattern: Pattern, quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Repetition(Box::new(pattern), quantifier)
}

fn optimize(pattern: &Pattern) -> NormalizedPattern {
    PatternOptimizer::new(&HashMap::new()).optimize(pattern)
}

#[test]
fn primitive_simplification_matrix() {
    use RepetitionQuantifier::{
        AtLeast, AtLeastPossessive, AtMost, AtMostOne, Exactly, OneOrMore,
        OneOrMorePossessive, Range, ZeroOrMore,
    };
    let ab = Pattern::Concat(vec![sym("A"), sym("B")]);
    let cases = vec![
        (
            "singleton permutation",
            Pattern::Permute(vec![Symbol::Named("A".into())]),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            "multiple permutation symbols",
            Pattern::Permute(vec![Symbol::Named("A".into()), Symbol::Named("B".into())]),
            NormalizedPattern::Ast(Pattern::Permute(vec![
                Symbol::Named("A".into()),
                Symbol::Named("B".into()),
            ])),
        ),
        (
            "exactly zero",
            rep(sym("A"), Exactly(0)),
            NormalizedPattern::Epsilon,
        ),
        (
            "exactly one",
            rep(sym("A"), Exactly(1)),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            "exactly two",
            rep(sym("A"), Exactly(2)),
            NormalizedPattern::Ast(rep(sym("A"), Exactly(2))),
        ),
        (
            "range zero zero",
            rep(sym("A"), Range(0, 0)),
            NormalizedPattern::Epsilon,
        ),
        (
            "range one one",
            rep(sym("A"), Range(1, 1)),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            "at most zero",
            rep(sym("A"), AtMost(0)),
            NormalizedPattern::Epsilon,
        ),
        (
            "equal range",
            rep(sym("A"), Range(3, 3)),
            NormalizedPattern::Ast(rep(sym("A"), Exactly(3))),
        ),
        (
            "at least zero",
            rep(sym("A"), AtLeast(0)),
            NormalizedPattern::Ast(rep(sym("A"), ZeroOrMore)),
        ),
        (
            "at least one",
            rep(sym("A"), AtLeast(1)),
            NormalizedPattern::Ast(rep(sym("A"), OneOrMore)),
        ),
        (
            "at most one",
            rep(sym("A"), AtMost(1)),
            NormalizedPattern::Ast(rep(sym("A"), AtMostOne)),
        ),
        (
            "possessive at least one",
            rep(sym("A"), AtLeastPossessive(1)),
            NormalizedPattern::Ast(rep(sym("A"), OneOrMorePossessive)),
        ),
        (
            "empty concat",
            Pattern::Concat(vec![]),
            NormalizedPattern::Epsilon,
        ),
        (
            "singleton concat",
            Pattern::Concat(vec![sym("A")]),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            "singleton alternation",
            Pattern::Alternation(vec![sym("A")]),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            "duplicate branches",
            Pattern::Alternation(vec![sym("A"), sym("A")]),
            NormalizedPattern::Ast(sym("A")),
        ),
        (
            "duplicate branches preserve order",
            Pattern::Alternation(vec![sym("A"), sym("B"), sym("A")]),
            NormalizedPattern::Ast(Pattern::Alternation(vec![sym("A"), sym("B")])),
        ),
        (
            "duplicate complex branches",
            Pattern::Alternation(vec![ab.clone(), ab.clone()]),
            NormalizedPattern::Ast(ab.clone()),
        ),
        (
            "different branches retained",
            Pattern::Alternation(vec![sym("A"), sym("B")]),
            NormalizedPattern::Ast(Pattern::Alternation(vec![sym("A"), sym("B")])),
        ),
    ];

    for (label, pattern, expected) in cases {
        assert_eq!(optimize(&pattern), expected, "{label}");
    }
}

#[test]
fn nested_quantifier_matrix() {
    use RepetitionQuantifier::{AtMostOne, OneOrMore, ZeroOrMore};
    for (label, inner, outer, expected) in [
        ("star star", ZeroOrMore, ZeroOrMore, ZeroOrMore),
        ("plus plus", OneOrMore, OneOrMore, OneOrMore),
        ("question question", AtMostOne, AtMostOne, AtMostOne),
        ("question star", AtMostOne, ZeroOrMore, ZeroOrMore),
        ("star question", ZeroOrMore, AtMostOne, ZeroOrMore),
        ("question plus", AtMostOne, OneOrMore, ZeroOrMore),
        ("plus question", OneOrMore, AtMostOne, ZeroOrMore),
    ] {
        assert_eq!(
            optimize(&rep(rep(sym("A"), inner), outer)),
            NormalizedPattern::Ast(rep(sym("A"), expected)),
            "{label}"
        );
    }

    let triple = rep(rep(rep(sym("A"), ZeroOrMore), ZeroOrMore), ZeroOrMore);
    assert_eq!(
        optimize(&triple),
        NormalizedPattern::Ast(rep(sym("A"), ZeroOrMore)),
        "triple nested star"
    );
}

#[test]
fn reluctant_normalization_preserves_choices_and_simplifies_fixed_results() {
    use RepetitionQuantifier::*;
    let statuses = HashMap::new();
    let optimizer = PatternOptimizer::new(&statuses)
        .with_disjoint_symbols(&[("A".into(), "B".into())]);
    for pattern in [
        rep(rep(sym("A"), ZeroOrMoreReluctant), ZeroOrMore),
        rep(rep(sym("A"), OneOrMore), AtMostOneReluctant),
        rep(
            Pattern::Alternation(vec![sym("A"), sym("B")]),
            OneOrMoreReluctant,
        ),
        rep(
            Pattern::Alternation(vec![rep(sym("A"), AtMostOneReluctant), sym("B")]),
            OneOrMore,
        ),
        rep(rep(rep(sym("A"), AtMostOneReluctant), OneOrMore), OneOrMore),
        Pattern::Concat(vec![rep(sym("A"), OneOrMoreReluctant), sym("B")]),
    ] {
        assert_eq!(
            optimizer.optimize(&pattern),
            NormalizedPattern::Ast(pattern.clone()),
            "{pattern}"
        );
    }
    assert_eq!(
        optimizer.optimize(&rep(rep(sym("A"), AtMostOneReluctant), OneOrMoreReluctant)),
        NormalizedPattern::Ast(rep(sym("A"), ZeroOrMoreReluctant))
    );
    for (quantifier, expected) in [
        (ExactlyReluctant(0), NormalizedPattern::Epsilon),
        (AtMostReluctant(0), NormalizedPattern::Epsilon),
        (ExactlyReluctant(1), NormalizedPattern::Ast(sym("A"))),
        (RangeReluctant(1, 1), NormalizedPattern::Ast(sym("A"))),
    ] {
        assert_eq!(optimizer.optimize(&rep(sym("A"), quantifier)), expected);
    }
}
