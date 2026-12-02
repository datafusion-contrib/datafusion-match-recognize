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

use super::{AnchorEnvironment, CompactPathShape, CompiledAutomaton};
use crate::core::{NormalizedPattern, Pattern, RepetitionQuantifier, Symbol};
use crate::nfa::types::AnchorPredicate;
use datafusion::common::{DataFusionError, Result};

fn compile(pattern: Pattern, symbols: &[&str]) -> Result<CompiledAutomaton> {
    let symbols = symbols
        .iter()
        .map(|symbol| (*symbol).to_owned())
        .collect::<Vec<_>>();
    CompiledAutomaton::compile(&NormalizedPattern::Ast(pattern), &symbols)
}

fn rep(pattern: Pattern, quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Repetition(Box::new(pattern), quantifier)
}

#[test]
fn reachable_symbols_follow_forward_edges_and_cycle_back_edges() -> Result<()> {
    let chain = Pattern::Concat(vec![named("A"), named("B")]);
    for cyclic in [false, true] {
        let pattern = if cyclic {
            rep(chain.clone(), RepetitionQuantifier::OneOrMore)
        } else {
            chain.clone()
        };
        let compiled = compile(pattern, &["A", "B", "unused"])?;
        let symbols = compiled
            .symbols_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>();
        let a = 1 << symbols[0].index();
        let b = 1 << symbols[1].index();
        let start = compiled.nfa().start_state();
        assert!(compiled.has_reachable_symbols(start, a));
        assert!(compiled.has_reachable_symbols(start, b));
        let b_state = compiled
            .nfa()
            .states()
            .position(|state| !state.transitions(symbols[1]).is_empty())
            .and_then(|index| compiled.nfa().state_id(index))
            .expect("B has a consuming state");
        assert!(compiled.has_reachable_symbols(b_state, b));
        assert_eq!(compiled.has_reachable_symbols(b_state, a), cyclic);
        assert!(!compiled.has_reachable_symbols(start, 1 << symbols[2].index()));
    }
    Ok(())
}

#[test]
fn only_possessive_loops_emit_transition_controls() {
    for (quantifier, expected) in [
        (RepetitionQuantifier::OneOrMore, false),
        (RepetitionQuantifier::OneOrMorePossessive, true),
    ] {
        let compiled = compile(
            rep(
                Pattern::Alternation(vec![named("A"), named("B")]),
                quantifier,
            ),
            &["A", "B"],
        )
        .unwrap();
        assert_eq!(
            compiled
                .nfa()
                .states()
                .any(|state| !state.possessive_transition_controls().is_empty()),
            expected,
        );
    }
}

#[test]
fn pattern_symbols_resolve_case_insensitively() {
    let compiled = compile(named("a"), &["A"]).unwrap();

    let symbol_id = compiled.symbols_iter().next().unwrap().0;
    assert!(
        compiled
            .nfa()
            .states()
            .any(|state| !state.transitions(symbol_id).is_empty())
    );

    let compact =
        compile(rep(named("a"), RepetitionQuantifier::OneOrMore), &["A"]).unwrap();

    assert!(matches!(
        compact.compact_path_shape(),
        Some(CompactPathShape::Single(id)) if id.index() == 1
    ));
}

#[test]
fn structural_facts_replace_source_tree_reads() {
    let named = || named("A");
    let cases = [
        (
            Pattern::Concat(vec![Pattern::Symbol(Symbol::Start), named()]),
            true,
        ),
        (
            rep(
                Pattern::Symbol(Symbol::Start),
                RepetitionQuantifier::Exactly(1),
            ),
            true,
        ),
        (
            rep(
                Pattern::Symbol(Symbol::Start),
                RepetitionQuantifier::AtMostOne,
            ),
            false,
        ),
        (
            Pattern::Alternation(vec![
                Pattern::Symbol(Symbol::Start),
                Pattern::Symbol(Symbol::Start),
            ]),
            false,
        ),
    ];

    for (pattern, expected) in cases {
        let compiled = compile(pattern, &["A"]).unwrap();
        assert_eq!(compiled.has_mandatory_start_anchor_prefix(), expected);
    }

    let compiled = compile(
        Pattern::Concat(vec![
            Pattern::Exclude(Symbol::Named("A".into())),
            Pattern::Symbol(Symbol::End),
        ]),
        &["A"],
    )
    .unwrap();
    assert!(compiled.nfa().states().any(|state| state.is_excluded()));
    assert!(compiled.anchored_at_end());
}

#[test]
fn compact_shape_resolves_prefix_middle_and_suffix_names() {
    let compiled = compile(
        Pattern::Concat(vec![
            named("A"),
            rep(named("B"), RepetitionQuantifier::OneOrMore),
            named("C"),
        ]),
        &["A", "B", "C"],
    )
    .unwrap();
    let Some(CompactPathShape::PrefixSuffix(shape)) = compiled.compact_path_shape()
    else {
        panic!("expected fixed-prefix/suffix compact shape");
    };
    let indexed = |segments: &[(crate::core::SymbolId, usize)]| {
        segments
            .iter()
            .map(|(id, count)| (id.index(), *count))
            .collect::<Vec<_>>()
    };
    assert_eq!(indexed(shape.prefix()), [(1, 1)]);
    assert_eq!(shape.middle_symbol().index(), 2);
    assert_eq!(shape.middle_min_rows(), 1);
    assert_eq!(indexed(shape.suffix()), [(3, 1)]);
}

#[test]
fn compact_shape_omits_zero_width_segments_without_renumbering_symbols() {
    let repeat = |name: &str, quantifier| {
        rep(Pattern::Symbol(Symbol::Named(name.into())), quantifier)
    };
    let compiled = compile(
        Pattern::Concat(vec![
            repeat("A", RepetitionQuantifier::Exactly(0)),
            repeat("B", RepetitionQuantifier::OneOrMore),
            repeat("C", RepetitionQuantifier::Exactly(0)),
        ]),
        &["A", "B", "C"],
    )
    .unwrap();
    let Some(CompactPathShape::PrefixSuffix(shape)) = compiled.compact_path_shape()
    else {
        panic!("expected fixed-prefix/suffix compact shape");
    };
    assert!(shape.prefix().is_empty());
    assert!(shape.suffix().is_empty());
    assert_eq!(shape.prefix_rows(), 0);
    assert_eq!(shape.suffix_rows(), 0);
    assert_eq!(shape.middle_symbol().index(), 2);
    assert_eq!(shape.middle_min_rows(), 1);
}

#[test]
fn unknown_pattern_symbol_returns_plan_error() {
    let error = compile(named("B"), &["A"]).unwrap_err();
    assert!(matches!(error, DataFusionError::Plan(message)
        if message.contains("symbol 'B'") && message.contains("not declared")));
}

#[test]
fn anchor_tables_match_ordered_dfs_for_every_state_and_environment() {
    use AnchorEnvironment::*;

    let compiled = compile(
        Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Start),
            Pattern::Alternation(vec![named("A"), Pattern::Concat(vec![])]),
            Pattern::Symbol(Symbol::End),
        ]),
        &["A"],
    )
    .unwrap();
    let nfa = compiled.nfa();
    for (env, at_start, at_end) in [
        (PhysicalInterior, false, false),
        (PhysicalStart, true, false),
        (VirtualEnd, false, true),
        (VirtualStartEndEmpty, true, true),
    ] {
        for start_index in 0..nfa.states().len() {
            let start = nfa
                .state_id(start_index)
                .expect("the index comes from the sealed state slice");
            let mut seen = vec![false; nfa.states().len()];
            let mut stack = vec![start];
            let mut expected = (Vec::new(), 0u64, None, None);
            while let Some(state_id) = stack.pop() {
                if std::mem::replace(&mut seen[state_id.index()], true) {
                    continue;
                }
                let state = nfa.state(state_id);
                if state.is_accepting() && expected.2.is_none() {
                    expected.2 = Some(state_id);
                    expected.3 = Some(expected.0.len());
                }
                if state
                    .transition_rows()
                    .any(|(_, targets)| !targets.is_empty())
                {
                    expected.0.push(state_id);
                    expected.1 |= state.transition_bitmap();
                }
                for transition in state.epsilon_transitions().iter().rev() {
                    let predicate = transition.predicate();
                    let matched = match predicate {
                        None => true,
                        Some(AnchorPredicate::StartOfInput) => at_start,
                        Some(AnchorPredicate::EndOfInput) => at_end,
                    };
                    if matched {
                        stack.push(transition.target());
                    }
                }
            }
            let actual = (
                compiled.anchor_dispatch_closure(env, start).to_vec(),
                compiled.closure_transition_bitmap(Some(env), start),
                compiled.anchor_first_accepting_state(env, start),
                compiled.accepting_preference_rank(start, Some(env)),
            );
            assert_eq!(actual, expected);
        }
    }
}

fn named(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.into()))
}

#[test]
fn precedence_choice_metadata_preserves_routing_for_constructed_patterns() -> Result<()> {
    let alt = || Pattern::Alternation(vec![named("A"), named("B")]);
    let repeated = |inner, quantifier| rep(inner, quantifier);
    for (pattern, has_choices) in [
        (Pattern::Concat(vec![]), false),
        (Pattern::Symbol(Symbol::Start), false),
        (Pattern::Concat(vec![named("A"), named("B")]), false),
        (Pattern::Alternation(vec![named("A")]), true),
        (alt(), true),
        (repeated(alt(), RepetitionQuantifier::Exactly(0)), false),
        (repeated(alt(), RepetitionQuantifier::Exactly(1)), true),
        (
            repeated(Pattern::Concat(vec![]), RepetitionQuantifier::ZeroOrMore),
            true,
        ),
        (
            Pattern::Permute(vec![Symbol::Named("A".into()), Symbol::Named("A".into())]),
            false,
        ),
        (
            Pattern::Permute(vec![Symbol::Named("A".into()), Symbol::Named("B".into())]),
            true,
        ),
    ] {
        let display = pattern.to_string();
        let compiled = compile(pattern, &["A", "B"])?;
        assert_eq!(compiled.has_alternations(), has_choices, "{display}");
    }
    Ok(())
}

fn ordered_outcomes(
    compiled: &CompiledAutomaton,
    parent: crate::nfa::types::AutomatonStateId,
    environment: Option<AnchorEnvironment>,
) -> Vec<String> {
    let dispatch = match environment {
        Some(environment) => compiled.anchor_dispatch_closure(environment, parent),
        None => compiled.nfa().state(parent).unconditional_dispatch(),
    };
    let mut outcomes = Vec::new();
    for (offset, &source) in dispatch.iter().enumerate() {
        let rank = compiled.dispatch_preference_rank(parent, environment, offset);
        let name = compiled
            .nfa()
            .state(source)
            .transition_rows()
            .find_map(|(symbol, targets)| {
                (!targets.is_empty()).then(|| {
                    compiled.id_to_symbol()[symbol.index()]
                        .as_ref()
                        .unwrap()
                        .clone()
                })
            })
            .unwrap();
        outcomes.push((rank, name));
    }
    if let Some(rank) = compiled.accepting_preference_rank(parent, environment) {
        outcomes.push((rank, "accept".into()));
    }
    outcomes.sort_by_key(|(rank, _)| *rank);
    outcomes.into_iter().map(|(_, name)| name).collect()
}

#[test]
fn acceptance_can_precede_follow_or_separate_consuming_outcomes() -> Result<()> {
    let optional = || rep(named("B"), RepetitionQuantifier::AtMostOne);
    for (tail, expected) in [
        (
            Pattern::Alternation(vec![Pattern::Concat(vec![]), named("B")]),
            vec!["accept", "B"],
        ),
        (optional(), vec!["B", "accept"]),
        (
            Pattern::Alternation(vec![optional(), named("C")]),
            vec!["B", "accept", "C"],
        ),
    ] {
        let compiled =
            compile(Pattern::Concat(vec![named("A"), tail]), &["A", "B", "C"])?;
        let start = compiled.nfa().start_state();
        let a_source = compiled.nfa().state(start).unconditional_dispatch()[0];
        let a_target = compiled
            .nfa()
            .state(a_source)
            .transition_rows()
            .find_map(|(_, targets)| targets.first().copied())
            .unwrap();
        assert_eq!(ordered_outcomes(&compiled, a_target, None), expected);
    }
    Ok(())
}

#[test]
fn repetition_bounds_and_preference_order_every_exit() -> Result<()> {
    use RepetitionQuantifier::*;
    for greedy in [
        ZeroOrMore,
        OneOrMore,
        AtMostOne,
        Exactly(0),
        Exactly(2),
        AtLeast(2),
        AtMost(3),
        Range(1, 3),
    ] {
        for quantifier in [greedy.clone(), greedy.reluctant_variant().unwrap()] {
            let bounds = quantifier.bounds();
            let display = quantifier.to_string();
            let compiled = compile(rep(named("A"), quantifier), &["A"])?;
            let steps = bounds.max.unwrap_or(bounds.min + 3);
            let mut parent = compiled.nfa().start_state();
            for consumed in 0..=steps {
                let mut expected = Vec::new();
                if bounds.max.is_none_or(|max| consumed < max) {
                    expected.push("A");
                }
                if consumed >= bounds.min {
                    if bounds.is_reluctant() {
                        expected.insert(0, "accept");
                    } else {
                        expected.push("accept");
                    }
                }
                assert_eq!(
                    ordered_outcomes(&compiled, parent, None),
                    expected,
                    "{display}, after {consumed} rows"
                );
                if consumed < steps {
                    let source = compiled.nfa().state(parent).unconditional_dispatch()[0];
                    parent = compiled
                        .nfa()
                        .state(source)
                        .transition_rows()
                        .find_map(|(_, targets)| targets.first().copied())
                        .unwrap();
                }
            }
            assert_eq!(
                compiled.has_alternations(),
                bounds.max != Some(bounds.min),
                "{display}"
            );
        }
    }
    Ok(())
}

#[test]
fn nullable_cycle_and_anchor_truth_have_contextual_outcome_ranks() -> Result<()> {
    let nullable = rep(
        Pattern::Alternation(vec![Pattern::Concat(vec![]), named("A")]),
        RepetitionQuantifier::ZeroOrMore,
    );
    let compiled = compile(nullable, &["A"])?;
    assert_eq!(
        ordered_outcomes(&compiled, compiled.nfa().start_state(), None),
        vec!["accept", "A"]
    );
    let compiled = compile(
        Pattern::Alternation(vec![
            Pattern::Symbol(Symbol::Start),
            named("A"),
            Pattern::Symbol(Symbol::End),
            named("B"),
        ]),
        &["A", "B"],
    )?;
    use AnchorEnvironment::*;
    for (environment, expected) in [
        (PhysicalInterior, vec!["A", "B"]),
        (PhysicalStart, vec!["accept", "A", "B"]),
        (VirtualEnd, vec!["A", "accept", "B"]),
        (VirtualStartEndEmpty, vec!["accept", "A", "B"]),
    ] {
        assert_eq!(
            ordered_outcomes(&compiled, compiled.nfa().start_state(), Some(environment)),
            expected
        );
    }
    Ok(())
}

#[test]
fn seal_rejects_ambiguous_consumed_target_sources() {
    use super::super::cost::PatternCompileLimits;
    use crate::nfa::compiler::NfaBuilder;
    let mut draft = NfaBuilder::build(
        &Pattern::Alternation(vec![named("A"), named("B")]),
        PatternCompileLimits::default(),
    )
    .unwrap();
    let mut transitions = draft
        .states
        .iter_mut()
        .filter_map(|state| state.symbol_transition.as_mut());
    let first_target = transitions.next().unwrap().target;
    transitions.next().unwrap().target = first_target;
    let error = super::validate_draft_targets(&draft).unwrap_err();
    assert!(
        matches!(error, DataFusionError::Internal(message) if message.contains("different symbol sources"))
    );
}

#[test]
fn unconditional_dispatch_filters_states_and_handles_wide_symbols() {
    let symbols = (0..65).map(|idx| format!("S{idx}")).collect::<Vec<_>>();
    let compiled = CompiledAutomaton::compile(
        &NormalizedPattern::Ast(Pattern::Concat(vec![
            Pattern::Group(Box::new(Pattern::Concat(vec![]))),
            Pattern::Group(Box::new(Pattern::Concat(vec![]))),
            named("S64"),
            named("S62"),
        ])),
        &symbols,
    )
    .unwrap();

    let nfa = compiled.nfa();
    let dispatch = nfa.state(nfa.start_state()).unconditional_dispatch();
    let wide_symbol = compiled
        .symbols_iter()
        .find_map(|(id, name)| (name == "S64").then_some(id))
        .unwrap();
    assert!(!dispatch.is_empty());
    assert!(dispatch.iter().all(|state_id| {
        nfa.state(*state_id)
            .transition_rows()
            .any(|(_, targets)| !targets.is_empty())
    }));
    assert!(
        dispatch.iter().any(|state_id| {
            !nfa.state(*state_id).transitions(wide_symbol).is_empty()
        })
    );
    let low_symbol = compiled
        .symbols_iter()
        .find_map(|(id, name)| (name == "S62").then_some(id))
        .unwrap();
    assert_eq!(low_symbol.index(), 63);
    let low_state = nfa
        .states()
        .position(|state| !state.transitions(low_symbol).is_empty())
        .and_then(|index| nfa.state_id(index))
        .unwrap();
    assert!(compiled.has_reachable_symbols(low_state, 1 << 63));
    assert!(compiled.has_reachable_symbols(nfa.start_state(), u64::MAX));
    assert!(compiled.has_reachable_symbols(nfa.start_state(), 0));

    let narrow =
        CompiledAutomaton::compile(&NormalizedPattern::Ast(named("S62")), &symbols[..63])
            .unwrap();
    assert!(narrow.has_reachable_symbols(narrow.nfa().start_state(), 1 << 63));
    assert!(!narrow.has_reachable_symbols(narrow.nfa().start_state(), 1));
}

fn target_after_symbol(
    compiled: &CompiledAutomaton,
    symbol_name: &str,
) -> crate::nfa::types::AutomatonStateId {
    let symbol_id = compiled
        .symbols_iter()
        .find_map(|(id, name)| (name == symbol_name).then_some(id))
        .unwrap();
    compiled
        .nfa()
        .states()
        .find_map(|state| state.transitions(symbol_id).first().copied())
        .unwrap()
}

#[test]
fn greedy_loops_over_nullable_bodies_preserve_zero_row_exit_precedence() -> Result<()> {
    use crate::core::test_support::{OutputRow, all_matches};
    use crate::execution::common::memory::new_unbounded_state_memory;
    use crate::execution::matching::epsilon::EpsilonClosureScratch;
    use crate::execution::matching::epsilon::closure_order_tests::{
        assert_unpruned_closures_match, runtime_outcomes,
    };
    use RepetitionQuantifier::*;

    let a_reluctant_opt = rep(named("A"), AtMostOneReluctant);
    let a_reluctant_star = rep(named("A"), ZeroOrMoreReluctant);
    let b_reluctant_opt = rep(named("B"), AtMostOneReluctant);
    let d_reluctant_opt = rep(named("D"), AtMostOneReluctant);

    // (A??)+ B, (A*?)+ B, (A??)* B, and nested ((A??)+)+ B must rank B ahead of A
    // after consuming A, so ["A", "AB", "B"] matches [A, B] rather than [A, A, B].
    let expected_ab_b = vec![
        OutputRow {
            row: 0,
            match_number: 1,
            sequence: 1,
            classifier: Some("A".into()),
        },
        OutputRow {
            row: 1,
            match_number: 1,
            sequence: 2,
            classifier: Some("B".into()),
        },
        OutputRow {
            row: 2,
            match_number: 2,
            sequence: 1,
            classifier: Some("B".into()),
        },
    ];
    for pattern in [
        Pattern::Concat(vec![rep(a_reluctant_opt.clone(), OneOrMore), named("B")]),
        Pattern::Concat(vec![rep(a_reluctant_star, OneOrMore), named("B")]),
        Pattern::Concat(vec![rep(a_reluctant_opt.clone(), ZeroOrMore), named("B")]),
        Pattern::Concat(vec![
            rep(rep(a_reluctant_opt.clone(), OneOrMore), OneOrMore),
            named("B"),
        ]),
    ] {
        let display = pattern.to_string();
        let compiled = compile(pattern.clone(), &["A", "B"])?;
        assert_eq!(
            ordered_outcomes(&compiled, compiled.nfa().start_state(), None),
            vec!["B", "A"],
            "start outcomes for {display}"
        );
        assert_eq!(
            ordered_outcomes(&compiled, target_after_symbol(&compiled, "A"), None),
            vec!["B", "A"],
            "post-A outcomes for {display}"
        );
        assert_eq!(
            all_matches(&pattern, &["A", "AB", "B"]),
            expected_ab_b,
            "reference matches for {display}"
        );
    }

    // (A | B??)+ must rank ACCEPT ahead of B after consuming A or B,
    // matching [A] (followed by empty matches) on ["A", "B", "B"].
    let alt_nullable = rep(
        Pattern::Alternation(vec![named("A"), b_reluctant_opt.clone()]),
        OneOrMore,
    );
    let compiled = compile(alt_nullable.clone(), &["A", "B"])?;
    for state in [
        compiled.nfa().start_state(),
        target_after_symbol(&compiled, "A"),
        target_after_symbol(&compiled, "B"),
    ] {
        assert_eq!(
            ordered_outcomes(&compiled, state, None),
            vec!["A", "accept", "B"]
        );
    }
    assert_eq!(
        all_matches(&alt_nullable, &["A", "B", "B"]),
        vec![
            OutputRow {
                row: 0,
                match_number: 1,
                sequence: 1,
                classifier: Some("A".into()),
            },
            OutputRow {
                row: 1,
                match_number: 2,
                sequence: 1,
                classifier: None,
            },
            OutputRow {
                row: 2,
                match_number: 3,
                sequence: 1,
                classifier: None,
            },
        ]
    );

    // (A | B??)+ C must also rank C ahead of B from post-B (where exitB is
    // an intermediate epsilon state before the loop end state).
    let alt_nullable_c = Pattern::Concat(vec![alt_nullable, named("C")]);
    let compiled = compile(alt_nullable_c.clone(), &["A", "B", "C"])?;
    for state in [
        compiled.nfa().start_state(),
        target_after_symbol(&compiled, "A"),
        target_after_symbol(&compiled, "B"),
    ] {
        assert_eq!(
            ordered_outcomes(&compiled, state, None),
            vec!["A", "C", "B"]
        );
    }
    assert_eq!(
        all_matches(&alt_nullable_c, &["B", "BC", "C"]),
        vec![
            OutputRow {
                row: 0,
                match_number: 1,
                sequence: 1,
                classifier: Some("B".into()),
            },
            OutputRow {
                row: 1,
                match_number: 1,
                sequence: 2,
                classifier: Some("C".into()),
            },
            OutputRow {
                row: 2,
                match_number: 2,
                sequence: 1,
                classifier: Some("C".into()),
            },
        ]
    );

    // Nested loop inside alternation: ((A??)+ | C)+ B must rank B, then A, then C.
    let nested_alt = Pattern::Concat(vec![
        rep(
            Pattern::Alternation(vec![
                rep(a_reluctant_opt.clone(), OneOrMore),
                named("C"),
            ]),
            OneOrMore,
        ),
        named("B"),
    ]);
    let compiled = compile(nested_alt, &["A", "B", "C"])?;
    for state in [
        compiled.nfa().start_state(),
        target_after_symbol(&compiled, "A"),
        target_after_symbol(&compiled, "C"),
    ] {
        assert_eq!(
            ordered_outcomes(&compiled, state, None),
            vec!["B", "A", "C"]
        );
    }

    // Concatenated nullable bodies: (A?? D??)+ B and (A?? D??)+? B rank B, D, A after A.
    for outer in [OneOrMore, OneOrMoreReluctant] {
        let pattern = Pattern::Concat(vec![
            rep(
                Pattern::Concat(vec![a_reluctant_opt.clone(), d_reluctant_opt.clone()]),
                outer,
            ),
            named("B"),
        ]);
        let compiled = compile(pattern, &["A", "B", "D"])?;
        assert_eq!(
            ordered_outcomes(&compiled, target_after_symbol(&compiled, "A"), None),
            vec!["B", "D", "A"]
        );
    }

    // Anchor closure tables must apply the same loop exit precedence.
    let start_anchored = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Start),
        rep(a_reluctant_opt.clone(), OneOrMore),
        named("B"),
    ]);
    let compiled = compile(start_anchored, &["A", "B"])?;
    assert_eq!(
        ordered_outcomes(
            &compiled,
            target_after_symbol(&compiled, "A"),
            Some(AnchorEnvironment::PhysicalInterior),
        ),
        vec!["B", "A"]
    );

    let end_anchored = Pattern::Concat(vec![
        rep(
            Pattern::Concat(vec![a_reluctant_opt.clone(), Pattern::Symbol(Symbol::End)]),
            OneOrMore,
        ),
        named("B"),
    ]);
    let compiled = compile(end_anchored, &["A", "B"])?;
    assert_eq!(
        ordered_outcomes(
            &compiled,
            target_after_symbol(&compiled, "A"),
            Some(AnchorEnvironment::VirtualEnd),
        ),
        vec!["B", "A"]
    );
    assert!(
        ordered_outcomes(
            &compiled,
            target_after_symbol(&compiled, "A"),
            Some(AnchorEnvironment::PhysicalInterior),
        )
        .is_empty()
    );

    let end_anchored_alt = rep(
        Pattern::Alternation(vec![
            named("A"),
            Pattern::Concat(vec![b_reluctant_opt, Pattern::Symbol(Symbol::End)]),
        ]),
        OneOrMore,
    );
    let compiled = compile(end_anchored_alt, &["A", "B"])?;
    assert_eq!(
        ordered_outcomes(
            &compiled,
            target_after_symbol(&compiled, "A"),
            Some(AnchorEnvironment::VirtualEnd),
        ),
        vec!["A", "accept", "B"]
    );

    // Possessive loops do not jump early to exit while continuation branches remain,
    // and empty possessive loops still terminate cleanly.
    let possessive =
        Pattern::Concat(vec![rep(a_reluctant_opt, OneOrMorePossessive), named("B")]);
    let compiled = compile(possessive, &["A", "B"])?;

    assert_eq!(
        compiled.loop_back_edges().len(),
        compiled.nfa().state_count()
    );
    assert!(
        compiled
            .loop_back_edges()
            .iter()
            .any(|edge| edge.is_possessive())
    );
    assert_unpruned_closures_match(&compiled);
    let mut scratch = EpsilonClosureScratch::new(&new_unbounded_state_memory());
    for index in 0..compiled.nfa().state_count() {
        let root = compiled.nfa().state_id(index).unwrap();
        scratch.compute(&compiled, root, 0, &[], &mut |_| Ok(()))?;
        assert_eq!(
            runtime_outcomes(&compiled, &scratch),
            ordered_outcomes(&compiled, root, None)
        );
    }
    assert_eq!(
        ordered_outcomes(&compiled, target_after_symbol(&compiled, "A"), None),
        vec!["A", "B"]
    );

    let empty_possessive = rep(Pattern::Concat(vec![]), OneOrMorePossessive);
    let compiled = compile(empty_possessive, &["A"])?;
    assert_unpruned_closures_match(&compiled);
    assert_eq!(
        ordered_outcomes(&compiled, compiled.nfa().start_state(), None),
        vec!["accept"]
    );

    Ok(())
}
