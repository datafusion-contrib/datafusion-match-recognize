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
use crate::core::RepetitionQuantifier;
#[test]
fn repeated_symbol_permute_lowers_to_a_fixed_run() {
    const ROWS: usize = 4096;
    let pattern =
        NormalizedPattern::Ast(Pattern::Permute(vec![Symbol::Named("A".into()); ROWS]));
    let symbols = vec!["A".into()];
    let compiled = CompiledAutomaton::compile(&pattern, &symbols).unwrap();
    assert_eq!(compiled.min_match_rows(), ROWS);
    assert_eq!(compiled.max_match_rows(), Some(ROWS));
    assert_eq!(compiled.nfa().states().len(), 2 * ROWS + 1);
    assert!(!compiled.has_alternations());
}

#[test]
fn end_anchor_presence_is_distinct_from_a_required_terminal_anchor() {
    for (pattern, has_end, required_end) in [
        (Pattern::Symbol(Symbol::Start), false, false),
        (Pattern::Symbol(Symbol::End), true, true),
        (
            Pattern::Alternation(vec![
                Pattern::Symbol(Symbol::End),
                Pattern::Symbol(Symbol::Start),
            ]),
            true,
            false,
        ),
    ] {
        let compiled =
            CompiledAutomaton::compile(&NormalizedPattern::Ast(pattern), &[]).unwrap();
        assert!(compiled.has_anchors());
        assert_eq!(compiled.has_end_anchor(), has_end);
        assert_eq!(compiled.anchored_at_end(), required_end);
    }
}

#[test]
fn compile_normalized_terminal_outcomes_share_symbol_domain_and_empty_semantics() {
    let symbols = vec!["A".to_string(), "B".to_string()];

    for (normalized_pattern, bounds, accepts) in [
        (NormalizedPattern::Never, (1, Some(0)), false),
        (NormalizedPattern::Epsilon, (0, Some(0)), true),
    ] {
        let compiled = CompiledAutomaton::compile(&normalized_pattern, &symbols)
            .expect("terminal normalized pattern should compile");

        let symbol_domain = compiled.symbols_iter().collect::<Vec<_>>();
        assert_eq!(
            symbol_domain
                .iter()
                .map(|(id, name)| (id.index(), *name))
                .collect::<Vec<_>>(),
            vec![(1, "A"), (2, "B")]
        );

        let start = compiled.nfa().start_state();
        let accepts_empty =
            compiled.unconditional_first_accepting_state()[start.index()].is_some();
        assert_eq!(accepts_empty, accepts);
        assert_eq!(
            (compiled.min_match_rows(), compiled.max_match_rows()),
            bounds
        );
        assert!(!compiled.has_alternations());
        assert!(!compiled.has_anchors());
        assert!(!compiled.has_end_anchor());
    }

    let error = CompiledAutomaton::compile_with_limits(
        &NormalizedPattern::Never,
        &[],
        PatternCompileLimits {
            max_dense_transition_cells: 0,
            ..PatternCompileLimits::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("dense transition cells"), "{error}");
    assert!(error.ends_with("for pattern never"), "{error}");
    assert!(!error.contains("__MR_NEVER__"), "{error}");
}

#[test]
fn compile_normalized_never_has_no_symbol_transition_even_on_name_collision() {
    let symbols = vec!["__MR_NEVER__".to_string()];
    let compiled = CompiledAutomaton::compile(&NormalizedPattern::Never, &symbols)
        .expect("never pattern should compile with colliding user symbol");

    let (never_symbol, never_name) = compiled.symbols_iter().next().unwrap();
    assert_eq!(never_symbol.index(), 1);
    assert_eq!(never_name, "__MR_NEVER__");
    assert!(compiled.nfa().states().all(|state| !state.is_accepting()));
    assert!(
        compiled
            .nfa()
            .states()
            .all(|state| state.transitions(never_symbol).is_empty())
    );
    assert_eq!(compiled.compact_path_shape(), None);
    assert_eq!(compiled.min_match_rows(), 1);
    assert_eq!(compiled.max_match_rows(), Some(0));
}

fn named_symbols(names: &[&str]) -> Vec<Symbol> {
    names
        .iter()
        .map(|name| Symbol::Named((*name).to_string()))
        .collect()
}

fn symbol_names(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_string()).collect()
}

fn compile_ast(pattern: Pattern, symbols: Vec<String>) -> Result<CompiledAutomaton> {
    CompiledAutomaton::compile(&NormalizedPattern::Ast(pattern), &symbols)
}

fn compile_ast_with_limits(
    pattern: Pattern,
    symbols: Vec<String>,
    limits: PatternCompileLimits,
) -> Result<CompiledAutomaton> {
    CompiledAutomaton::compile_with_limits(
        &NormalizedPattern::Ast(pattern),
        &symbols,
        limits,
    )
}

#[test]
fn default_limits_accept_seven_symbol_permute() {
    let symbols = named_symbols(&["A", "B", "C", "D", "E", "F", "G"]);
    let pattern = Pattern::Permute(symbols);
    let compiled =
        compile_ast(pattern, symbol_names(&["A", "B", "C", "D", "E", "F", "G"]))
            .expect("PERMUTE(7) should fit the default compile budget");
    assert_eq!(compiled.nfa().states().len(), 34_639);
}

#[test]
fn default_limits_reject_eight_symbol_permute_by_branch_count() {
    let symbols = named_symbols(&["A", "B", "C", "D", "E", "F", "G", "H"]);
    let pattern = Pattern::Permute(symbols);
    let err = compile_ast(
        pattern,
        symbol_names(&["A", "B", "C", "D", "E", "F", "G", "H"]),
    )
    .unwrap_err();
    assert!(err.to_string().contains("permute branches 40320 > 5040"));
}

#[test]
fn permute_obeys_exact_public_state_and_dense_transition_budgets() {
    for (order, names, states) in [
        (&["A", "B", "C", "D"][..], &["A", "B", "C", "D"][..], 163),
        (&["A", "B", "A", "B"][..], &["A", "B"][..], 47),
        (&["A"; 8][..], &["A"][..], 17),
    ] {
        let compile = |max_nfa_states, max_dense_transition_cells| {
            compile_ast_with_limits(
                Pattern::Permute(named_symbols(order)),
                symbol_names(names),
                PatternCompileLimits {
                    max_nfa_states,
                    max_dense_transition_cells,
                    ..PatternCompileLimits::default()
                },
            )
        };
        let cells = states * (names.len() + 1);
        let compiled = compile(states, cells).unwrap();
        assert_eq!(compiled.nfa().states().len(), states, "{order:?}");

        let error = compile(states - 1, cells).unwrap_err();
        assert!(matches!(error, DataFusionError::Plan(message)
            if message.contains(&format!("NFA states {states} > {}", states - 1))));
        let error = compile(states, cells - 1).unwrap_err();
        assert!(matches!(error, DataFusionError::Plan(message)
            if message.contains(&format!("dense transition cells {cells} > {}", cells - 1))));
    }
}

#[test]
fn bounded_quantifier_obeys_the_exact_public_state_budget() {
    let compile = |max_nfa_states| {
        compile_ast_with_limits(
            Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
                RepetitionQuantifier::AtMost(3),
            ),
            vec!["A".into()],
            PatternCompileLimits {
                max_nfa_states,
                ..PatternCompileLimits::default()
            },
        )
    };
    let compiled = compile(9).unwrap();
    assert_eq!(compiled.nfa().states().len(), 9);
    assert_eq!(
        (compiled.min_match_rows(), compiled.max_match_rows()),
        (0, Some(3))
    );
    let error = compile(8).unwrap_err();
    assert!(matches!(error, DataFusionError::Plan(message)
        if message.contains("NFA states 9 > 8")));
}

#[test]
fn malformed_patterns_are_plan_errors_at_public_compilation() {
    for (pattern, context) in [
        (Pattern::Alternation(vec![]), "alternation"),
        (Pattern::Permute(vec![]), "PERMUTE"),
        (
            Pattern::Repetition(
                Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
                RepetitionQuantifier::Range(3, 2),
            ),
            "lower bound 3 exceeds upper bound 2",
        ),
    ] {
        assert!(
            matches!(compile_ast(pattern, vec!["A".into()]).unwrap_err(),
            DataFusionError::Plan(message) if message.contains(context))
        );
    }
}

#[test]
fn repeated_permute_obeys_the_exact_public_state_budget() {
    let compile = |max_nfa_states| {
        compile_ast_with_limits(
            Pattern::Repetition(
                Box::new(Pattern::Permute(named_symbols(&["A", "B"]))),
                RepetitionQuantifier::AtMost(2),
            ),
            symbol_names(&["A", "B"]),
            PatternCompileLimits {
                max_nfa_states,
                ..PatternCompileLimits::default()
            },
        )
    };
    // Each AB|BA copy has ten states; two optional copies add three states.
    let compiled = compile(23).unwrap();
    assert_eq!(compiled.nfa().states().len(), 23);
    assert_eq!(
        (compiled.min_match_rows(), compiled.max_match_rows()),
        (0, Some(4))
    );
    assert!(compiled.has_alternations());
    assert!(
        compile(22)
            .unwrap_err()
            .to_string()
            .contains("NFA states 23 > 22")
    );
}

#[test]
fn low_dense_transition_limit_rejects_before_materialization() {
    let pattern = Pattern::Symbol(Symbol::Named("A".into()));
    let limits = PatternCompileLimits {
        max_dense_transition_cells: 1,
        ..PatternCompileLimits::default()
    };
    let err = compile_ast_with_limits(pattern, vec!["A".into()], limits).unwrap_err();
    assert!(err.to_string().contains("dense transition cells 6 > 1"));
}

#[test]
fn transient_closure_work_keeps_its_compile_limit_charge() {
    let compile = |max_epsilon_closure_entries| {
        compile_ast_with_limits(
            Pattern::Symbol(Symbol::Named("A".into())),
            vec!["A".into()],
            PatternCompileLimits {
                max_epsilon_closure_entries,
                ..PatternCompileLimits::default()
            },
        )
    };

    // The three-state `A` automaton charges its unconditional closure visits
    // while sealing: 1 + 2 + 1, plus the three retained entries for accepting
    // ranks. Symbol-source validation uses temporary scratch bounded by the
    // NFA state limit.
    compile(7).expect("the exact closure-work budget should compile");
    let err = compile(6).unwrap_err();
    assert!(err.to_string().contains("epsilon closure entries 7 > 6"));
}

#[test]
fn anchor_dispatch_work_keeps_its_compile_limit_charge() {
    let compile = |max_epsilon_closure_entries| {
        compile_ast_with_limits(
            Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Start),
                Pattern::Symbol(Symbol::Named("A".into())),
            ]),
            vec!["A".into()],
            PatternCompileLimits {
                max_epsilon_closure_entries,
                ..PatternCompileLimits::default()
            },
        )
    };

    // Unconditional closure visits (7) and the four anchor tables (66) account
    // for 73 entries; accepting ranks add one entry for each of the five states.
    compile(78).expect("the exact anchor-dispatch budget should compile");
    let err = compile(77).unwrap_err();
    assert!(err.to_string().contains("epsilon closure entries 78 > 77"));
}

#[test]
fn symbol_count_above_dense_symbol_id_domain_is_rejected() {
    let symbols = (0..=MAX_COMPILED_USER_SYMBOLS)
        .map(|idx| format!("S{idx}"))
        .collect::<Vec<_>>();
    let pattern = Pattern::Symbol(Symbol::Named("S0".into()));

    let err = compile_ast(pattern, symbols).unwrap_err();
    let err = err.to_string();
    assert!(err.contains("MATCH_RECOGNIZE pattern declares 65536 user symbols"));
    assert!(err.contains("supports at most 65535"));
}

#[test]
fn required_membership_is_common_to_all_accepting_paths() {
    let named = |s: &str| Symbol::Named(s.to_owned());
    let a = Pattern::Symbol(named("A"));
    let b = Pattern::Symbol(named("B"));
    let c = Pattern::Exclude(named("C"));
    let symbols = ["A", "B", "C"].map(String::from);
    let concat = |parts| Pattern::Concat(parts);
    let either = |parts| Pattern::Alternation(parts);
    let optional = |p| Pattern::Repetition(Box::new(p), RepetitionQuantifier::AtMostOne);
    for (pattern, expected) in [
        (
            either(vec![
                concat(vec![a.clone(), b.clone()]),
                concat(vec![c.clone(), a.clone()]),
            ]),
            0b001,
        ),
        (
            concat(vec![
                optional(either(vec![a.clone(), b.clone()])),
                c.clone(),
            ]),
            0b100,
        ),
        (
            Pattern::Repetition(
                Box::new(either(vec![a.clone(), b.clone()])),
                RepetitionQuantifier::OneOrMore,
            ),
            0,
        ),
        (
            concat(vec![
                Pattern::Symbol(Symbol::Start),
                Pattern::Permute(vec![named("a"), named("C")]),
                Pattern::Symbol(Symbol::End),
            ]),
            0b101,
        ),
        (optional(Pattern::Group(Box::new(c))), 0),
    ] {
        let compiled =
            CompiledAutomaton::compile(&NormalizedPattern::Ast(pattern), &symbols)
                .unwrap();
        assert_eq!(compiled.required_symbols_mask(), expected);
    }
    for pattern in [NormalizedPattern::Epsilon, NormalizedPattern::Never] {
        assert_eq!(
            CompiledAutomaton::compile(&pattern, &symbols)
                .unwrap()
                .required_symbols_mask(),
            0
        );
    }
    let symbols = (1..=65).map(|i| format!("S{i}")).collect::<Vec<_>>();
    let last = NormalizedPattern::Ast(Pattern::Symbol(named("S64")));
    assert_eq!(
        CompiledAutomaton::compile(&last, &symbols[..64])
            .unwrap()
            .required_symbols_mask(),
        1 << 63
    );
    assert_eq!(
        CompiledAutomaton::compile(&last, &symbols)
            .unwrap()
            .required_symbols_mask(),
        0
    );
}

#[test]
fn required_anchors_bound_real_occurrences_on_each_path() {
    use RepetitionQuantifier::{
        AtLeast, AtMostOne, Exactly, Range, ZeroOrMore, ZeroOrMoreReluctant,
    };
    let names = ["A", "B", "C", "D", "E"].map(String::from);
    let symbol = |name: &str| Symbol::Named(name.into());
    let named = |name: &str| Pattern::Symbol(symbol(name));
    let repeat = |p, q| Pattern::Repetition(Box::new(p), q);
    let concat = Pattern::Concat;
    let either = Pattern::Alternation;
    let check = |pattern, expected: &[(u64, usize, Option<usize>)]| {
        let ast = NormalizedPattern::Ast(pattern);
        let graph = CompiledAutomaton::compile(&ast, &names).unwrap();
        let mut actual = graph
            .required_anchors()
            .iter()
            .map(|a| (a.mask, a.min_before, a.max_before))
            .collect::<Vec<_>>();
        actual.sort_unstable();
        assert_eq!(actual, expected, "{ast:?}");
    };
    check(
        concat(vec![named("A"), repeat(named("B"), Exactly(2))]),
        &[(1, 0, Some(0)), (2, 1, Some(1)), (2, 2, Some(2))],
    );
    check(
        concat(vec![repeat(named("A"), Range(1, 5)), named("C")]),
        &[(1, 0, Some(0)), (4, 1, Some(5))],
    );
    check(
        either(vec![
            concat(vec![named("A"), named("B")]),
            concat(vec![named("C"), named("D")]),
        ]),
        &[(5, 0, Some(0))],
    );
    check(either(vec![named("A"), repeat(named("B"), AtMostOne)]), &[]);
    check(
        Pattern::Permute(vec![symbol("A"), symbol("B"), symbol("C")]),
        &[(1, 0, Some(2)), (2, 0, Some(2)), (4, 0, Some(2))],
    );
    check(
        concat(vec![
            Pattern::Symbol(Symbol::Start),
            named("A"),
            Pattern::Exclude(symbol("B")),
            Pattern::Symbol(Symbol::End),
        ]),
        &[(1, 0, Some(0)), (2, 1, Some(1))],
    );
    check(
        concat(vec![repeat(named("A"), ZeroOrMore), named("B")]),
        &[(2, 0, None)],
    );
    // SPIKE (OK*? DEGRADED){2,} OK*? (OUTAGE | PAGE)
    let ok = || repeat(named("B"), ZeroOrMoreReluctant);
    check(
        concat(vec![
            named("A"),
            repeat(concat(vec![ok(), named("C")]), AtLeast(2)),
            ok(),
            either(vec![named("D"), named("E")]),
        ]),
        &[(1, 0, Some(0)), (4, 1, None), (4, 2, None), (24, 3, None)],
    );

    let symbols = (1..=65).map(|i| format!("S{i}")).collect::<Vec<_>>();
    let seq = concat(symbols[..12].iter().map(|s| named(s)).collect());
    let graph =
        CompiledAutomaton::compile(&NormalizedPattern::Ast(seq), &symbols[..12]).unwrap();
    assert_eq!(graph.required_anchors().len(), MAX_REQUIRED_ANCHORS);
    assert_eq!(graph.required_symbols_mask(), 0xfff);
    let wide = concat(vec![either(vec![named("S1"), named("S65")]), named("S64")]);
    let graph =
        CompiledAutomaton::compile(&NormalizedPattern::Ast(wide), &symbols).unwrap();
    assert_eq!(
        graph.required_anchors(),
        &[RequiredAnchor {
            mask: 1 << 63,
            min_before: 1,
            max_before: Some(1)
        }]
    );
    assert_eq!(graph.required_symbols_mask(), 0);
}
