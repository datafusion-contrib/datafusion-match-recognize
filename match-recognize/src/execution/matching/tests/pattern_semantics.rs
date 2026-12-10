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
        }
    }
}

fn expected_values<T: Copy>(values: &[T]) -> Vec<Option<T>> {
    values.iter().copied().map(Some).collect()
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

    assert_eq!(output.num_rows(), expected_rows, "{label}");
    let classifiers =
        || output_array::<StringArray>(&output, MatchMetadataColumn::Classifier.as_ref());
    if let Some(expected) = case.ids {
        assert_eq!(
            output_array::<UInt32Array>(&output, "id")
                .iter()
                .collect::<Vec<_>>(),
            expected_values(expected),
            "{label}"
        );
    }
    if let Some(expected) = case.classifiers {
        let classifiers = classifiers();
        assert_eq!(
            classifiers.iter().collect::<Vec<_>>(),
            expected_values(expected),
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
    use datafusion::logical_expr::{Operator, col, lit};
    use datafusion::physical_expr::expressions::{Column, Literal};
    use datafusion::physical_plan::expressions::BinaryExpr;
    use datafusion::scalar::ScalarValue;

    let symbols = ["A", "B", "E", "C", "D"];
    let base = make_batch(
        &[1, 2, 3],
        &[
            ("A", vec![true, false, false]),
            ("B", vec![true, false, false]),
            ("E", vec![true, false, false]),
            ("C", vec![false, true, false]),
        ],
    );
    let cases = [
        // Distinct COUNT(A.*) register values at the shared post-C state stay
        // live in precedence order; B wins when both pass D, while A survives
        // and wins when only COUNT(A.*) = 1 qualifies.
        (["B", "A", "E"], Operator::LtEq, 1_i64, vec![0_u64, 1], "B"),
        (["B", "A", "E"], Operator::Eq, 1_i64, vec![0_u64, 1], "A"),
        // Equal COUNT(A.*) = 0 peers in overflow collapse to the higher-precedence branch.
        (["A", "B", "E"], Operator::Eq, 0_i64, vec![1_u64, 0], "B"),
        (["A", "E", "B"], Operator::Eq, 0_i64, vec![1_u64, 0], "E"),
    ];
    for (branches, op, rhs, expected_regs, winner) in cases {
        let pattern = concat(vec![
            alt(branches.into_iter().map(sym).collect()),
            sym("C"),
            sym("D"),
        ]);
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let compiled = compile_test_pattern(pattern, &symbols);
        let sid = |index| SymbolId::try_new(index, compiled.num_symbols()).unwrap();
        let (a, b, e, c, d) = (sid(1), sid(2), sid(3), sid(4), sid(5));
        let shared_c_end = compiled
            .nfa()
            .states()
            .flat_map(|state| state.transitions(c).iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(
            shared_c_end.len(),
            1,
            "C must converge all branches to one state"
        );
        let shared_c_end = shared_c_end[0];
        assert!(!compiled.nfa().state(shared_c_end).is_accepting());

        let (batch, aggregate_a, managed_a) = add_count_register(base.clone(), a);
        let physical = Arc::new(BinaryExpr::new(
            Arc::new(Column::new(&managed_a, batch.num_columns() - 1)),
            op,
            Arc::new(Literal::new(ScalarValue::Int64(Some(rhs)))),
        )) as Arc<dyn PhysicalExpr>;
        let direct_expr = match op {
            Operator::LtEq => col("__mr_managed_agg_0").lt_eq(lit(rhs)),
            Operator::Eq => col("__mr_managed_agg_0").eq(lit(rhs)),
            _ => unreachable!(),
        };
        let direct =
            predicate_test_helper::compile(direct_expr, &[VmScalarType::Int64], vec![]);
        let register_layout = RegisterLayout::builder(
            1,
            vec![AggregateLayout {
                slot: Some(SlotInfo::int64(0)),
                value_source: AggregateValueSource::Register { slot: 0 },
                ..Default::default()
            }],
        )
        .vm_tier(VmTier::Compact)
        .try_build()
        .unwrap();
        let static_sym = |id, writers| {
            test_user_symbol_program(
                id,
                SymbolEvalMode::Static,
                None,
                None,
                writers,
                None,
            )
        };
        let programs = SymbolProgramTable::try_new(
            vec![
                static_sym(
                    a,
                    vec![RegisterWriter::Count {
                        aggregate: 0,
                        input: None,
                    }],
                ),
                static_sym(b, vec![]),
                static_sym(e, vec![]),
                static_sym(c, vec![]),
                test_user_symbol_program(
                    d,
                    SymbolEvalMode::Incremental,
                    Some(physical),
                    None,
                    vec![],
                    Some(direct),
                ),
            ],
            register_layout,
        )
        .unwrap();

        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
        let mut driver = CollectionTestDriver::try_new(
            batch,
            normalized,
            Arc::clone(&compiled),
            &deterministic_test_config(),
            8,
            output,
            move |input| {
                input.symbols.symbol_programs = programs;
                input.aggregate_programs = vec![aggregate_a];
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        assert!(driver.matcher.program.supports_value_equivalence());
        assert!(compiled.has_reachable_symbols(
            shared_c_end,
            driver.matcher.program.aggregate_symbols_bitmap(),
        ));
        driver.matcher.force_generic_scan_for_test(true);
        driver.enable_matcher_metrics();

        let mut saw_overflow = false;
        let mut converged_regs = None;
        let mut complete = false;
        for _ in 0..1024 {
            match driver
                .step(crate::config::YieldPolicy::from_test_budget(1), None)
                .unwrap()
            {
                MrComputeStep::Complete => {
                    complete = true;
                    break;
                }
                MrComputeStep::Yield => {
                    let scan = driver.scratch.as_ref().unwrap();
                    if let Some(buffers) = scan.thread_store.buffers.as_ref() {
                        if !buffers.overflow_index.is_empty() {
                            saw_overflow = true;
                        }
                        if scan.scan_state.current_row == 2
                            && !scan.scan_state.resume.is_row_in_progress()
                            && converged_regs.is_none()
                        {
                            assert!(
                                buffers
                                    .active
                                    .iter()
                                    .all(|thread| thread.state_id() == shared_c_end)
                            );
                            converged_regs = Some(
                                buffers
                                    .active
                                    .iter()
                                    .map(|thread| thread.registers()[0])
                                    .collect::<Vec<_>>(),
                            );
                        }
                    }
                    driver.assert_bound_head();
                }
            }
        }
        assert!(complete);
        assert!(
            saw_overflow,
            "branches={branches:?} must hit overflow dedup"
        );
        assert_eq!(converged_regs, Some(expected_regs), "branches={branches:?}");
        assert!(driver.metrics.route_scan_generic.value() > 0);
        assert_eq!(driver.metrics.route_scan_specialized.value(), 0);
        driver.flush_output(3, true, None).unwrap();
        let out = driver.concat_output();
        assert_match_rows(&out, &[1, 2, 3], &[1, 1, 1], &[1, 2, 3], None);
        assert_eq!(
            output_array::<StringArray>(&out, MatchMetadataColumn::Classifier.as_ref()),
            &StringArray::from(vec![winner, "C", "D"])
        );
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
        match_numbers: Some(&[1]),
    }

    quantifier_empty_fallback_survives_partial_alternative {
        &["B"], &["A", "B", "C"], 1;
        alt(vec![
            concat(vec![sym("B"), sym("C")]),
            rep(sym("A"), ZeroOrMore),
        ]);
        all_rows: true,
        ids: Some(&[1]),
        null_classifiers: true,
        match_numbers: Some(&[1]),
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
        match_numbers: Some(&[1]),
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
    }
}
