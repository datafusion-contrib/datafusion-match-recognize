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

use std::sync::Arc;

use super::*;
use crate::config::MatchRecognizeConfig;
use crate::core::{
    AbsoluteRow, NormalizedPattern, Pattern, RepetitionQuantifier, Symbol, SymbolId,
};
use crate::execution::matching::row_loop::compiled_program::{
    StartCondition, StaticStartWindow,
};
use crate::execution::matching::row_loop::continuation::ActiveVariant;
use crate::execution::matching::row_loop::lane_scan::LaneScanState;
use crate::execution::matching::row_loop::state::ScanContext;
use crate::execution::matching::symbols::{BoolColumnProvider, RowLocation};
use crate::execution::matching::{
    ResolvedBoolColumn, SymbolTable, build_test_matcher,
    test_symbol_programs_for_automaton,
};
use datafusion::arrow::array::{Array, BooleanArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::DataFusionError;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryPool, UnboundedMemoryPool,
};
use std::cell::Cell;

fn expect_error<T>(result: Result<T>, message: &str) -> DataFusionError {
    match result {
        Ok(_) => panic!("{message}"),
        Err(error) => error,
    }
}

fn static_condition_symbols(
    conditions: Option<&[StartCondition]>,
) -> Option<Vec<SymbolId>> {
    conditions?
        .iter()
        .map(|condition| match condition {
            StartCondition::StaticSymbol(id) => Some(*id),
            StartCondition::NecessaryAnd(_) => None,
        })
        .collect()
}

fn static_start_symbols(plan: &StaticStartWindow) -> Option<Vec<SymbolId>> {
    static_condition_symbols(plan.enabled_conditions())
}

fn static_successor_symbols(plan: &StaticStartWindow) -> Option<Vec<SymbolId>> {
    static_condition_symbols(plan.enabled_successor_conditions())
}

fn matcher_for_pattern(
    pattern: Pattern,
    symbols: &[&str],
    config: &MatchRecognizeConfig,
) -> PatternMatcher {
    matcher_for_normalized(NormalizedPattern::Ast(pattern), symbols, config)
}

fn matcher_for_normalized(
    normalized_pattern: NormalizedPattern,
    symbols: &[&str],
    config: &MatchRecognizeConfig,
) -> PatternMatcher {
    let symbols = symbols
        .iter()
        .map(|symbol| (*symbol).to_string())
        .collect::<Vec<_>>();
    let automaton = Arc::new(
        CompiledAutomaton::compile(&normalized_pattern, &symbols)
            .expect("compiled automaton should build"),
    );
    let mut fields = vec![Field::new("id", DataType::UInt32, false)];
    fields.extend(symbols.iter().map(|symbol| {
        Field::new(
            crate::core::symbol_col_name(symbol),
            DataType::Boolean,
            false,
        )
    }));
    let schema = Arc::new(Schema::new(fields));
    build_test_matcher(schema, normalized_pattern, automaton, config, |_| {})
        .expect("matcher should build")
}

fn single_symbol_matcher(config: &MatchRecognizeConfig) -> PatternMatcher {
    matcher_for_pattern(named("A"), &["A"], config)
}

struct PresenceProvider<'a>(&'a [bool]);

impl BoolColumnProvider for PresenceProvider<'_> {
    fn locate_with_work(
        &self,
        _row: usize,
        _completed: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Option<RowLocation>> {
        Ok(None)
    }

    fn get_bool_with_loc(&self, _symbol_id: SymbolId, _loc: RowLocation) -> bool {
        false
    }

    fn get_bool_from_col_with_loc(
        &self,
        _column: ResolvedBoolColumn,
        _loc: RowLocation,
    ) -> bool {
        false
    }

    fn symbol_is_present(
        &self,
        symbol_id: SymbolId,
        _completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        Ok(self.0[symbol_id.index() - 1])
    }

    fn num_rows(&self) -> usize {
        1
    }
}

fn named(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.to_string()))
}

fn absent_symbol_pruning_case() -> PatternMatcher {
    matcher_for_pattern(
        Pattern::Concat(vec![
            named("A"),
            Pattern::Repetition(Box::new(named("B")), RepetitionQuantifier::ZeroOrMore),
            named("C"),
        ]),
        &["A", "B", "C"],
        &MatchRecognizeConfig::default(),
    )
}

fn generic_start_symbols(compiled: &CompiledAutomaton) -> Vec<SymbolId> {
    let mut symbols = Vec::new();
    let start = compiled.nfa().state(compiled.nfa().start_state());
    for &state_id in start.unconditional_dispatch() {
        for (symbol_id, next_states) in compiled.nfa().state(state_id).transition_rows() {
            if next_states.is_empty() {
                continue;
            }
            if !symbols.contains(&symbol_id) {
                symbols.push(symbol_id);
            }
        }
    }
    symbols
}

fn declared_symbol_id(automaton: &CompiledAutomaton, name: &str) -> SymbolId {
    automaton
        .symbols_iter()
        .find_map(|(symbol_id, symbol_name)| (symbol_name == name).then_some(symbol_id))
        .expect("declared symbol must remain in the stable dense domain")
}

fn graph_uses_symbol(automaton: &CompiledAutomaton, name: &str) -> bool {
    let symbol_id = declared_symbol_id(automaton, name);
    automaton
        .nfa()
        .states()
        .any(|state| !state.transitions(symbol_id).is_empty())
}

#[test]
fn absent_symbol_pruning_requires_a_complete_final_window() {
    let default_matcher = single_symbol_matcher(&MatchRecognizeConfig::default());
    assert!(default_matcher.should_prune_absent_symbols(true, 0, 4, 4));
    assert!(default_matcher.should_prune_absent_symbols(true, 0, 0, 0));
    assert!(!default_matcher.should_prune_absent_symbols(false, 0, 4, 4));
    assert!(!default_matcher.should_prune_absent_symbols(true, 1, 4, 4));
    assert!(!default_matcher.should_prune_absent_symbols(true, 0, 3, 4));

    for terminal in [NormalizedPattern::Never, NormalizedPattern::Epsilon] {
        let matcher =
            matcher_for_normalized(terminal, &["A"], &MatchRecognizeConfig::default());
        assert!(!matcher.should_prune_absent_symbols(true, 0, 4, 4));
    }

    let mut disabled = MatchRecognizeConfig::default();
    disabled.diagnostics.disable_pattern_optimizer = true;
    let disabled_matcher = single_symbol_matcher(&disabled);
    assert!(!disabled_matcher.should_prune_absent_symbols(true, 0, 4, 4));

    let no_skip_matcher = {
        let pattern = NormalizedPattern::Ast(named("A"));
        let symbols = vec!["A".to_string()];
        let automaton = Arc::new(
            CompiledAutomaton::compile(&pattern, &symbols)
                .expect("compiled automaton should build"),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new(crate::core::symbol_col_name("A"), DataType::Boolean, false),
        ]));
        build_test_matcher(
            schema,
            pattern,
            automaton,
            &MatchRecognizeConfig::default(),
            |input| input.has_deferred_history_operations = true,
        )
        .expect("matcher should build")
    };
    assert!(!no_skip_matcher.program.can_skip_candidate_evaluation());
    assert!(!no_skip_matcher.should_prune_absent_symbols(true, 0, 4, 4));
}

#[test]
fn absent_pruning_preserves_terminal_domains_and_live_columns() {
    let config = MatchRecognizeConfig::default();
    for (label, mut matcher, present, bounds, live_names, unchanged) in [
        (
            "never",
            single_symbol_matcher(&config),
            &[false][..],
            (1, Some(0)),
            &[][..],
            false,
        ),
        (
            "epsilon",
            matcher_for_pattern(
                Pattern::Repetition(
                    Box::new(named("A")),
                    RepetitionQuantifier::ZeroOrMore,
                ),
                &["A"],
                &config,
            ),
            &[false][..],
            (0, Some(0)),
            &[][..],
            false,
        ),
        (
            "unchanged with dead declaration",
            matcher_for_pattern(named("A"), &["A", "B"], &config),
            &[true, true][..],
            (1, Some(1)),
            &["A"][..],
            true,
        ),
        (
            "changed",
            absent_symbol_pruning_case(),
            &[true, false, true][..],
            (2, Some(2)),
            &["A", "C"][..],
            false,
        ),
    ] {
        let domain = matcher.automaton().id_to_symbol().to_vec();
        let variant = matcher
            .prune_absent_symbols(&PresenceProvider(present), &mut |_| Ok(()))
            .unwrap();
        assert_eq!(
            (
                variant.automaton().min_match_rows(),
                variant.automaton().max_match_rows()
            ),
            bounds,
            "{label}"
        );
        assert_eq!(variant.automaton().id_to_symbol(), domain, "{label}");
        assert_eq!(variant.symbol_programs().len(), domain.len(), "{label}");
        assert_eq!(
            Arc::ptr_eq(&variant, matcher.program.base_variant()),
            unchanged,
            "{label}"
        );
        let active = variant
            .active_symbol_columns()
            .columns()
            .iter()
            .map(|column| {
                variant.automaton().id_to_symbol()[column.id.index()]
                    .as_deref()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(active, live_names, "{label}");
        for name in domain.iter().flatten() {
            assert_eq!(
                graph_uses_symbol(variant.automaton(), name),
                live_names.contains(&name.as_str()),
                "{label}: {name}"
            );
        }
        if label == "never" {
            assert!(
                variant
                    .automaton()
                    .nfa()
                    .states()
                    .all(|state| !state.is_accepting())
            );
        }
    }
}

#[test]
fn runtime_compilation_admits_its_frame_and_releases_partial_work() {
    let matcher = single_symbol_matcher(&MatchRecognizeConfig::default());
    let pattern = NormalizedPattern::Ast(Pattern::Repetition(
        Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
        RepetitionQuantifier::Range(1, 8_192),
    ));
    for limit in [0, 4 * 1024 * 1024] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let memory = MemoryConsumer::new("compilation-test").register(&pool);
        if limit == 0 {
            let prepared =
                matcher.compile_pruned_variant(&pattern, &memory, &mut |_| Ok(()));
            assert!(matches!(
                prepared,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
        } else {
            for cancel_at in [1, 2] {
                let mut callbacks = 0;
                let error = matcher
                    .compile_pruned_variant(&pattern, &memory, &mut |_| {
                        callbacks += 1;
                        if callbacks == 2 {
                            // The variant has been admitted before this callback.
                            assert!(pool.reserved() > 0);
                        }
                        if callbacks == cancel_at {
                            Err(DataFusionError::Execution("cancel compilation".into()))
                        } else {
                            Ok(())
                        }
                    })
                    .unwrap_err();
                assert_eq!(callbacks, cancel_at);
                assert!(error.to_string().contains("cancel compilation"));
                assert_eq!(pool.reserved(), 0);
            }

            let variant = matcher
                .compile_pruned_variant(&pattern, &memory, &mut |_| Ok(()))
                .unwrap();
            assert!(pool.reserved() > 0);
            drop(variant);
        }
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn start_symbol_plan_seals_all_mandatory_second_row_symbols() {
    let matcher = matcher_for_pattern(
        Pattern::Alternation(vec![
            Pattern::Concat(vec![named("A"), named("B")]),
            Pattern::Concat(vec![named("C"), named("D")]),
        ]),
        &["A", "B", "C", "D"],
        &MatchRecognizeConfig::default(),
    );
    let plan = matcher.program.base_variant().start_symbol_plan();
    let symbol_id = |name| declared_symbol_id(matcher.automaton(), name);

    assert_eq!(
        static_start_symbols(plan),
        Some(vec![symbol_id("A"), symbol_id("C")])
    );
    assert_eq!(
        static_successor_symbols(plan),
        Some(vec![symbol_id("B"), symbol_id("D")])
    );
}

#[test]
fn start_symbol_plan_collects_successors_through_epsilon_closure() {
    let matcher = matcher_for_pattern(
        Pattern::Concat(vec![
            named("A"),
            Pattern::Repetition(Box::new(named("B")), RepetitionQuantifier::AtMostOne),
            named("C"),
        ]),
        &["A", "B", "C"],
        &MatchRecognizeConfig::default(),
    );
    let plan = matcher.program.base_variant().start_symbol_plan();
    let symbol_id = |name| declared_symbol_id(matcher.automaton(), name);

    assert_eq!(
        static_successor_symbols(plan),
        Some(vec![symbol_id("B"), symbol_id("C")])
    );
}

#[test]
fn anchored_start_window_unions_physical_start_and_interior_when_non_nullable() {
    let symbol_id = |m: &PatternMatcher, name| declared_symbol_id(m.automaton(), name);
    let config = MatchRecognizeConfig::default();

    // (^ A+ B*) | (C+ D+ $): non-nullable; physical start can begin with A or C,
    // interior rows can begin with C. Depth-1 guard must union {A, C} and cap depth at 1.
    let alternating = matcher_for_pattern(
        Pattern::Alternation(vec![
            Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Start),
                Pattern::Repetition(
                    Box::new(named("A")),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Repetition(
                    Box::new(named("B")),
                    RepetitionQuantifier::ZeroOrMore,
                ),
            ]),
            Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(named("C")),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Repetition(
                    Box::new(named("D")),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Symbol(Symbol::End),
            ]),
        ]),
        &["A", "B", "C", "D"],
        &config,
    );
    let mut starts =
        static_start_symbols(alternating.program.base_variant().start_symbol_plan())
            .expect("non-nullable anchored alternation keeps depth-1 start guard");
    starts.sort_unstable();
    let mut expected = vec![symbol_id(&alternating, "A"), symbol_id(&alternating, "C")];
    expected.sort_unstable();
    assert_eq!(starts, expected);
    assert!(
        static_successor_symbols(alternating.program.base_variant().start_symbol_plan())
            .is_none(),
        "anchored start guard must stay depth-1"
    );

    // A+ $: interior-startable, non-nullable -> depth-1 guard on A.
    let end_anchored = matcher_for_pattern(
        Pattern::Concat(vec![
            Pattern::Repetition(Box::new(named("A")), RepetitionQuantifier::OneOrMore),
            Pattern::Symbol(Symbol::End),
        ]),
        &["A"],
        &config,
    );
    assert_eq!(
        static_start_symbols(end_anchored.program.base_variant().start_symbol_plan()),
        Some(vec![symbol_id(&end_anchored, "A")])
    );
    assert!(
        static_successor_symbols(end_anchored.program.base_variant().start_symbol_plan())
            .is_none()
    );

    // (^ A*) | (B+ $): nullable at physical start -> guard must stay disabled.
    let nullable_anchored = matcher_for_pattern(
        Pattern::Alternation(vec![
            Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Start),
                Pattern::Repetition(
                    Box::new(named("A")),
                    RepetitionQuantifier::ZeroOrMore,
                ),
            ]),
            Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(named("B")),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Symbol(Symbol::End),
            ]),
        ]),
        &["A", "B"],
        &config,
    );
    assert!(
        static_start_symbols(
            nullable_anchored.program.base_variant().start_symbol_plan()
        )
        .is_none()
    );
}

#[test]
fn incomplete_static_facts_disable_only_unsupported_start_guards() {
    let matcher = matcher_for_pattern(
        Pattern::Concat(vec![named("A"), named("B")]),
        &["A", "B"],
        &MatchRecognizeConfig::default(),
    );
    let base = matcher.program.base_variant();
    let a = declared_symbol_id(matcher.automaton(), "A");
    let a_column = base
        .active_symbol_columns()
        .columns()
        .iter()
        .find(|column| column.id == a)
        .expect("the test_case has a physical A column")
        .clone();
    // This production constructor permits absent facts and must conservatively
    // disable each guard whose required static columns are unavailable.
    for keep_start_fact in [false, true] {
        let columns = if keep_start_fact {
            vec![a_column.clone()]
        } else {
            vec![]
        };
        let variant = matcher
            .seal_variant(matcher.automaton_arc(), Arc::new(SymbolTable { columns }))
            .unwrap();
        assert_eq!(
            static_start_symbols(variant.start_symbol_plan()),
            keep_start_fact.then_some(vec![a]),
        );
        assert!(
            variant
                .start_symbol_plan()
                .enabled_successor_conditions()
                .is_none()
        );
    }
}

#[test]
fn cached_pruning_reuses_variants_and_their_correct_start_plans() {
    let mut matcher = matcher_for_pattern(
        Pattern::Alternation(vec![named("A"), named("B")]),
        &["A", "B"],
        &MatchRecognizeConfig::default(),
    );
    let base = Arc::clone(matcher.program.base_variant());
    assert_eq!(
        static_start_symbols(base.start_symbol_plan()),
        Some(generic_start_symbols(matcher.automaton()))
    );
    let unchanged = matcher
        .prune_absent_symbols(&PresenceProvider(&[true, true]), &mut |_| Ok(()))
        .unwrap();
    assert!(Arc::ptr_eq(&base, &unchanged));
    let key = vec![SymbolId::try_new(1, 3).unwrap()];
    assert!(matcher.services.absent_symbol_cache.get(&key).is_none());
    let provider = PresenceProvider(&[false, true]);
    let first = matcher
        .prune_absent_symbols(&provider, &mut |_| Ok(()))
        .unwrap();
    let cached = matcher.services.absent_symbol_cache.get(&key).unwrap();
    let second = matcher
        .prune_absent_symbols(&provider, &mut |_| Ok(()))
        .unwrap();
    assert!(Arc::ptr_eq(&first, &cached));
    assert!(Arc::ptr_eq(&first, &second));
    assert!(!Arc::ptr_eq(&base, &first));
    assert_eq!(
        static_start_symbols(first.start_symbol_plan()),
        Some(generic_start_symbols(first.automaton()))
    );
}

#[test]
fn pruning_scans_only_static_symbols_and_preserves_evaluator_facts() {
    let normalized_pattern = NormalizedPattern::Ast(named("A"));
    let compiled = Arc::new(
        CompiledAutomaton::compile(&normalized_pattern, &["A".into()])
            .expect("compiled automaton should build"),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let runtime_a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let predicate = Arc::new(datafusion::physical_expr::expressions::Literal::new(
        datafusion::scalar::ScalarValue::Boolean(Some(true)),
    )) as Arc<dyn datafusion::physical_plan::PhysicalExpr>;
    let programs = test_symbol_programs_for_automaton(
        &compiled,
        &[(runtime_a, Arc::clone(&predicate))],
        0,
    );
    let matcher = build_test_matcher(
        schema,
        normalized_pattern,
        Arc::clone(&compiled),
        &MatchRecognizeConfig::default(),
        move |input| {
            input.symbols.symbol_programs = programs;
            input.max_define_lookahead_rows = crate::core::NavigationOffset::ONE;
            input.has_deferred_history_operations = true;
        },
    )
    .expect("matcher should build");
    let absent = matcher
        .absent_static_symbols(&PresenceProvider(&[false]), &mut |_| Ok(()))
        .unwrap();
    assert!(absent.is_empty());

    let recompiled = matcher
        .compile_variant_for_test(NormalizedPattern::Ast(named("A")))
        .expect("pruned pattern recompilation should succeed");

    assert!(matcher.program.has_lookahead_defines());
    assert!(!matcher.program.has_symbol_qualified_aggregates());
    assert_eq!(
        recompiled.automaton().id_to_symbol(),
        compiled.id_to_symbol()
    );
    let a_id = SymbolId::try_new(1, recompiled.automaton().num_symbols()).unwrap();
    let a_program = recompiled
        .symbol_programs()
        .get(a_id.index())
        .expect("sealed symbol ID must address its executable program")
        .user()
        .expect("base symbol must keep its executable program");
    assert_eq!(a_program.id(), a_id);
    assert_eq!(a_program.mode(), crate::core::SymbolEvalMode::Incremental);
    assert!(Arc::ptr_eq(
        a_program.evaluator().source_expr().unwrap(),
        &predicate
    ));
}

#[test]
fn executable_variants_reject_extra_ambiguous_and_reordered_identities() {
    for (base, runtime, fragment) in [
        (
            &["A"][..],
            &["A", "MISSING"][..],
            "expected exactly the 2 stable base slots",
        ),
        (
            &["A", "B"][..],
            &["A", "a"][..],
            "runtime symbol slot 2 is 'a', expected stable base symbol 'B'",
        ),
        (
            &["A", "B"][..],
            &["B", "A"][..],
            "runtime symbol slot 1 is 'B', expected stable base symbol 'A'",
        ),
    ] {
        let matcher =
            matcher_for_pattern(named("A"), base, &MatchRecognizeConfig::default());
        let source = NormalizedPattern::Ast(named("A"));
        let names = runtime
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>();
        let compiled = Arc::new(CompiledAutomaton::compile(&source, &names).unwrap());
        let error = expect_error(
            matcher.seal_variant(compiled, Arc::new(SymbolTable { columns: vec![] })),
            "invalid runtime symbol identity must fail before binding",
        );
        assert!(error.to_string().contains(fragment), "{error}");
    }
}

#[test]
fn pruned_recompile_uses_matcher_compile_limits() {
    let mut config = MatchRecognizeConfig::default();
    config.limits.pattern_max_nfa_states = 2;
    let matcher = single_symbol_matcher(&config);
    let err = matcher
        .compile_variant_for_test(NormalizedPattern::Ast(named("A")))
        .unwrap_err();

    assert!(err.to_string().contains("NFA states 3 > 2"));
}

#[test]
fn runtime_absence_variant_lease_survives_cache_and_configured_aliases() {
    use crate::core::vm::{RegisterLayout, VmTier};
    use crate::execution::matching::test_symbol_programs_with_vm_for_automaton;

    for (inline_lane, replace_variant) in [(false, false), (true, false), (true, true)] {
        let pattern = NormalizedPattern::Ast(Pattern::Concat(vec![
            Pattern::Repetition(Box::new(named("A")), RepetitionQuantifier::OneOrMore),
            Pattern::Repetition(Box::new(named("B")), RepetitionQuantifier::ZeroOrMore),
            named("C"),
        ]));
        let symbols = ["A", "B", "C"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let automaton = Arc::new(
            CompiledAutomaton::compile(&pattern, &symbols)
                .expect("compiled automaton should build"),
        );
        let mut fields = vec![Field::new("id", DataType::UInt32, false)];
        fields.extend(symbols.iter().map(|symbol| {
            Field::new(
                crate::core::symbol_col_name(symbol),
                DataType::Boolean,
                false,
            )
        }));
        let schema = Arc::new(Schema::new(fields));
        let symbol_programs = test_symbol_programs_with_vm_for_automaton(
            automaton.as_ref(),
            &[],
            &[],
            vec![Vec::new(); symbols.len()],
            RegisterLayout::builder(0, vec![])
                .vm_tier(VmTier::Compact)
                .try_build()
                .unwrap(),
        );
        let mut matcher = build_test_matcher(
            schema,
            pattern,
            automaton,
            &MatchRecognizeConfig::default(),
            |input| {
                input.symbols.symbol_programs = symbol_programs;
            },
        )
        .expect("matcher should build");
        matcher.services.absent_symbol_cache = AbsentSymbolCache::with_capacity(1);
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let memory = MemoryConsumer::new("full-absence-variant-test").register(&pool);
        let provider = PresenceProvider(&[true, false, true]);
        let mut preparation =
            matcher.prepare_absent_symbol_pruning(provider.num_rows(), &memory);
        let variant = loop {
            preparation = preparation
                .advance(&mut matcher, &provider, &mut |_, _| Ok(()))
                .unwrap();
            if let PrunedPatternPreparation::Ready(variant) = preparation {
                break variant;
            }
        };
        let mut config = matcher.program.config().clone();
        config.compact_paths_disabled = true;
        let configured = variant.configured(&config);
        assert!(
            !Arc::ptr_eq(&configured, &variant),
            "force a configured view rather than an ordinary Arc alias"
        );
        let variant_bytes = variant.runtime_memory().unwrap().size();
        let program = variant
            .lane_scan_program()
            .expect("pruned pattern uses Lane");
        let scan_bytes = program.capacity.scan_resource_bytes;
        let encoded_bytes = program.capacity.encoded_program_bytes;
        assert!(variant_bytes >= encoded_bytes);
        // Use the production lane preparation path, then clear active_variant at a
        // collection boundary while the idle lane still owns its encoded tables.
        let mut context = ScanContext::new(variant.automaton().nfa().state_count(), 4, 1);
        context.lane_state_memory = Arc::new(memory.new_empty());
        context
            .install_active_variant(ActiveVariant::Pruned(Arc::clone(&variant)))
            .unwrap();
        if inline_lane {
            // Mirror the direct window driver's construction without prepare_lane_scan.
            let mut lane = LaneScanState::try_new(Arc::clone(program), &memory).unwrap();
            lane.start_candidate(AbsoluteRow::ZERO);
            context.lane_scan = Some(lane);
        } else {
            context
                .prepare_lane_scan(program, AbsoluteRow::ZERO)
                .unwrap();
        }
        assert!(context.lane_scan.as_ref().unwrap().candidate_is_live());
        if replace_variant {
            context.discard_candidate_scan();
            context
                .install_active_variant(ActiveVariant::base(
                    matcher.program.base_variant(),
                ))
                .unwrap();
        }
        context.prepare_collection_start(0);
        assert!(context.active_variant.is_none());
        let lane = context
            .lane_scan
            .take()
            .expect("idle lane survives collection reset");
        assert!(!lane.candidate_is_live());
        drop(context);

        // Evict the runtime variant while the configured alias and idle lane live.
        matcher
            .services
            .absent_symbol_cache
            .insert(vec![id(1)], Arc::clone(matcher.program.base_variant()));
        assert!(matcher.services.absent_symbol_cache.get(&[id(2)]).is_none());
        assert!(pool.reserved() >= scan_bytes + variant_bytes);
        drop(variant);
        drop(matcher);
        assert!(pool.reserved() > configured.automaton().retained_size_bytes().unwrap());
        drop(configured);
        drop(memory);
        assert_eq!(pool.reserved(), scan_bytes + variant_bytes);
        assert!(pool.reserved() >= scan_bytes + encoded_bytes);
        drop(lane);
        assert_eq!(pool.reserved(), 0);
    }
}

struct Provider {
    values: [BooleanArray; 2],
    reads: Cell<usize>,
}
impl BoolColumnProvider for Provider {
    fn locate_with_work(
        &self,
        row: usize,
        _: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Option<RowLocation>> {
        Ok((row < self.num_rows()).then_some(RowLocation { local_row: row }))
    }
    fn get_bool_with_loc(&self, symbol: SymbolId, row: RowLocation) -> bool {
        self.get_bool_from_col_with_loc(
            ResolvedBoolColumn::new_validated(symbol.index() - 1),
            row,
        )
    }
    fn get_bool_from_col_with_loc(
        &self,
        column: ResolvedBoolColumn,
        row: RowLocation,
    ) -> bool {
        self.reads.set(self.reads.get() + 1);
        let values = &self.values[column.index()];
        values.is_valid(row.local_row) && values.value(row.local_row)
    }
    fn num_rows(&self) -> usize {
        self.values[0].len()
    }
}
fn id(index: usize) -> SymbolId {
    SymbolId::try_new(index, 3).unwrap()
}
fn columns() -> Vec<SymbolColumn> {
    (1..=2)
        .map(|index| SymbolColumn {
            id: id(index),
            column: ResolvedBoolColumn::new_validated(index - 1),
        })
        .collect()
}
fn reservation(pool: &Arc<dyn MemoryPool>) -> MemoryReservation {
    MemoryConsumer::new("absence-test").register(pool)
}
#[test]
fn long_presence_scan_is_bounded_resumable_and_validity_aware() {
    let columns = columns();
    let rows = PRESENCE_WORK_CHUNK * 2 + 1;
    let mut present = vec![Some(false); rows];
    present[rows - 1] = Some(true);
    let provider = Provider {
        values: [
            BooleanArray::from(vec![None; rows]),
            BooleanArray::from(present),
        ],
        reads: Cell::new(0),
    };
    let mut scan = AbsentSymbolScan::new(&columns, rows);
    let mut calls = 0;
    let mut finished = false;
    for _ in 0..8 {
        let before = provider.reads.get();
        let done = scan.advance(&provider, &columns, &mut |_| Ok(())).unwrap();
        assert!(provider.reads.get() - before <= PRESENCE_WORK_CHUNK);
        calls += 1;
        if done {
            finished = true;
            break;
        }
    }
    assert!(finished && calls >= 5);
    let absent = scan.finish().unwrap();
    assert_eq!(absent, [id(1)]);
    provider.reads.set(0);
    let mut cancelled = AbsentSymbolScan::new(&columns, rows);
    let mut work = 0;
    let error = cancelled
        .advance(&provider, &columns, &mut |units| {
            work += units;
            if work == 17 {
                return datafusion::common::exec_err!("cancelled absence scan");
            }
            Ok(())
        })
        .unwrap_err();
    assert!(error.to_string().contains("cancelled absence scan"));
    assert_eq!(provider.reads.get(), 17);
}
#[test]
fn cache_eviction_preserves_a_live_graph_lease() {
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let memory = reservation(&pool);
    let mut cache = AbsentSymbolCache::with_capacity(1);
    let matcher = single_symbol_matcher(&MatchRecognizeConfig::default());
    let graph = matcher
        .compile_pruned_variant(&NormalizedPattern::Never, &memory, &mut |_| Ok(()))
        .unwrap();
    let graph_bytes = pool.reserved();
    assert!(graph_bytes > 0);
    cache.insert(vec![id(1)], Arc::clone(&graph));
    let live_partition = cache.get(&[id(1)]).unwrap();
    drop(graph);
    let replacement = matcher
        .compile_pruned_variant(&NormalizedPattern::Epsilon, &memory, &mut |_| Ok(()))
        .unwrap();
    cache.insert(vec![id(2)], replacement);
    assert!(cache.get(&[id(1)]).is_none());
    assert!(cache.get(&[id(2)]).is_some());
    drop(cache);
    assert_eq!(pool.reserved(), graph_bytes);
    drop(live_partition);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn runtime_specialization_omits_optional_probe_remap_on_finite_pool() {
    use crate::core::vm::{RegisterLayout, VmTier};
    use crate::execution::matching::test_symbol_programs_with_vm_for_automaton;

    let perm4 =
        Pattern::Permute(["A", "B", "C", "D"].map(|n| Symbol::Named(n.into())).into());
    let pattern = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Start),
        Pattern::Alternation(vec![
            perm4.clone(),
            Pattern::Concat(vec![named("Z"), named("Q")]),
        ]),
    ]);
    let pruned = NormalizedPattern::Ast(Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Start),
        perm4,
    ]));
    let symbols: Vec<String> = ["A", "B", "C", "D", "Z", "Q"].map(String::from).into();
    let build_matcher = |infinite_pool: bool| {
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let automaton =
            Arc::new(CompiledAutomaton::compile(&normalized, &symbols).unwrap());
        let mut fields = vec![Field::new("id", DataType::UInt32, false)];
        fields.extend(symbols.iter().map(|s| {
            Field::new(crate::core::symbol_col_name(s), DataType::Boolean, false)
        }));
        let symbol_programs = test_symbol_programs_with_vm_for_automaton(
            automaton.as_ref(),
            &[],
            &[],
            vec![Vec::new(); symbols.len()],
            RegisterLayout::builder(0, vec![])
                .vm_tier(VmTier::Compact)
                .try_build()
                .unwrap(),
        );
        build_test_matcher(
            Arc::new(Schema::new(fields)),
            normalized,
            automaton,
            &MatchRecognizeConfig::default(),
            |input| input.symbols.symbol_programs = symbol_programs,
        )
        .unwrap()
        .with_infinite_memory_pool(infinite_pool)
    };
    let measure = |matcher: &PatternMatcher, pool: &Arc<dyn MemoryPool>| {
        let mem = reservation(pool);
        let variant = matcher
            .compile_pruned_variant(&pruned, &mem, &mut |_| Ok(()))
            .unwrap();
        let lane = variant.lane_scan_program().unwrap();
        let stats = (
            lane.supports_direct_loop(),
            lane.supports_static_bitset_probe(),
            lane.static_probe_continuing_count(),
            pool.reserved(),
        );
        drop(variant);
        assert_eq!(pool.reserved(), 0);
        stats
    };

    let finite = build_matcher(false);
    let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let base = measure(&finite, &unbounded);
    let exact_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(base.3));
    let exact = measure(&finite, &exact_pool);
    let inf = measure(&build_matcher(true), &unbounded);

    let transcript = [
        format!(
            "finite-pool baseline: direct={} probe={} remap={:?} exact_fit={}",
            base.0,
            base.1,
            base.2,
            exact == base
        ),
        format!(
            "infinite-pool remap: direct={} probe={} remap={:?} grew={}",
            inf.0,
            inf.1,
            inf.2,
            inf.3 > base.3
        ),
    ]
    .join("\n");
    assert_eq!(
        transcript,
        "\
finite-pool baseline: direct=true probe=false remap=None exact_fit=true
infinite-pool remap: direct=true probe=true remap=Some(41) grew=true"
    );
}
