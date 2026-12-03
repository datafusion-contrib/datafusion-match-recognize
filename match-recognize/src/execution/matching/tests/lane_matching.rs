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

//! Lane execution, pruning, and continuation equivalence with generic matching.

use super::*;

fn run_compact_mode_absent_symbol_pruning_case(
    force_lane_yield: bool,
    force_generic_scan: bool,
) -> (RecordBatch, bool, (usize, usize)) {
    let batch = make_batch(
        &[1, 2],
        &[
            ("A", vec![true, false]),
            ("B", vec![false, false]),
            ("C", vec![false, true]),
        ],
    );
    let base_pattern = concat(vec![
        sym("A"),
        rep(sym("B"), RepetitionQuantifier::ZeroOrMore),
        sym("C"),
    ]);
    let normalized_pattern = NormalizedPattern::Ast(base_pattern.clone());
    let compiled = compile_test_pattern(base_pattern, &["A", "B", "C"]);
    assert!(
        matches!(
            compiled.compact_path_shape(),
            Some(CompactPathShape::PrefixSuffix(_))
        ),
        "the regression test_case must start with a compact prefix/middle/suffix pattern"
    );

    let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
    let output_spec = metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
    let symbol_programs = compact_symbol_programs(compiled.as_ref());
    let row_count = batch.num_rows();
    let mut driver = CollectionTestDriver::try_new(
        batch,
        normalized_pattern,
        Arc::clone(&compiled),
        &MatchRecognizeConfig::default(),
        row_count + 1,
        output_spec,
        move |input| {
            input.symbols.symbol_programs = symbol_programs;
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(rows_per_match);
        },
    )
    .unwrap();
    driver.enable_matcher_metrics();
    driver
        .matcher
        .force_generic_scan_for_test(force_generic_scan);
    let budget = if force_lane_yield { 1 } else { 0 };

    let mut saw_lane_yield = false;
    let mut complete = false;
    for _ in 0..64 {
        let progress = driver
            .step(crate::config::YieldPolicy::from_test_budget(budget), None)
            .unwrap();

        let scan_ctx = driver.scratch.as_ref().unwrap();
        assert_eq!(
            scan_ctx.traversal.reserved_bytes(),
            0,
            "precomputed epsilon dispatch needs no traversal scratch"
        );
        if scan_ctx.collection.is_preparing() {
            assert_eq!(progress, MrComputeStep::Yield);
            assert!(scan_ctx.active_variant.is_none());
            driver.assert_bound_head();
            continue;
        }
        let active = scan_ctx
            .active_variant
            .as_ref()
            .expect("final collection must retain its active executable variant")
            .resolve(driver.matcher.program.base_variant());
        let removed_b = SymbolId::try_new(2, active.automaton().num_symbols()).unwrap();
        assert_eq!(active.automaton().min_match_rows(), 2);
        assert_eq!(active.automaton().max_match_rows(), Some(2));
        assert!(
            active
                .automaton()
                .nfa()
                .states()
                .all(|state| state.transitions(removed_b).is_empty()),
            "runtime pruning must remove the absent B* branch"
        );
        assert!(
            active.automaton().compact_path_shape().is_none(),
            "pruning the absent B* middle must produce non-compact A C"
        );
        assert!(
            !active.path_representation().uses_compact_paths(),
            "path storage must follow the active executable variant"
        );

        match progress {
            MrComputeStep::Complete => {
                complete = true;
                break;
            }
            MrComputeStep::Yield => {
                saw_lane_yield |= scan_ctx.lane_continuation_is_live();
                driver.assert_bound_head();
            }
        }
    }
    assert!(
        complete,
        "runtime-pruned collection must complete after resumes"
    );

    driver.flush_output(row_count, true, None).unwrap();
    (
        driver.concat_output(),
        saw_lane_yield,
        (
            driver.metrics.route_scan_specialized.value(),
            driver.metrics.route_scan_generic.value(),
        ),
    )
}

#[test]
fn absent_symbol_pruning_keeps_active_compact_mode_across_yield_resume() {
    let (resumed, saw_lane_yield, routes) =
        run_compact_mode_absent_symbol_pruning_case(true, false);
    let (oracle, _, oracle_routes) =
        run_compact_mode_absent_symbol_pruning_case(false, true);

    assert!(
        saw_lane_yield,
        "test_case must resume a live Lane candidate"
    );
    assert_eq!(resumed, oracle);
    assert_eq!(u32_values(&resumed, "id"), vec![1, 2]);
    assert!(
        routes.0 > 0 && routes.1 == 0,
        "expected only the lane route"
    );
    assert!(
        oracle_routes.0 == 0 && oracle_routes.1 > 0,
        "expected only the generic oracle route"
    );
}

#[test]
fn possessive_scratch_epsilon_source_survives_one_shot_resume() {
    for padding in [0, 62] {
        let mut names = vec!["A".to_owned()];
        names.extend((0..padding).map(|index| format!("P{index:02}")));
        names.extend(["B".to_owned(), "C".to_owned()]);
        let symbols = names.iter().map(String::as_str).collect::<Vec<_>>();
        let columns = symbols
            .iter()
            .map(|&name| {
                (
                    name,
                    match name {
                        "A" => vec![true, true],
                        "B" | "C" => vec![false, true],
                        _ => vec![false, false],
                    },
                )
            })
            .collect::<Vec<_>>();
        let batch = make_batch(&[1, 2], &columns);
        let pattern = concat(vec![
            rep(sym("A"), RepetitionQuantifier::OneOrMorePossessive),
            alt(vec![sym("B"), sym("C")]),
        ]);
        let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
        let compiled = compile_test_pattern(pattern, &symbols);

        let run = |inject_yield: bool| {
            let symbol_programs = test_symbol_programs_with_vm_for_automaton(
                compiled.as_ref(),
                &[],
                &[],
                vec![vec![]; compiled.num_symbols().saturating_sub(1)],
                RegisterLayout::builder(0, vec![])
                    .vm_tier(VmTier::Standard)
                    .try_build()
                    .unwrap(),
            );
            let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
            let output =
                metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
            let mut driver = CollectionTestDriver::try_new(
                batch.clone(),
                normalized_pattern.clone(),
                Arc::clone(&compiled),
                &deterministic_test_config(),
                batch.num_rows() + 1,
                output,
                move |input| {
                    input.symbols.symbol_programs = symbol_programs;
                    input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                    input.set_rows_per_match(rows_per_match);
                },
            )
            .unwrap();
            let policy = if inject_yield {
                crate::config::YieldPolicy::from_test_budget(1)
            } else {
                crate::config::YieldPolicy::Disabled
            };
            let mut saw_scratch_resume = false;
            let mut complete = false;
            for _ in 0..1024 {
                match driver.step(policy, None).unwrap() {
                    MrComputeStep::Complete => {
                        complete = true;
                        break;
                    }
                    MrComputeStep::Yield => {
                        let scan_ctx = driver.scratch.as_ref().unwrap();
                        if let Some(transition) = scan_ctx.scan_state.resume.transition()
                            && matches!(
                                transition.loops().epsilon_source(),
                                crate::execution::matching::row_loop::state::EpsilonSource::Scratch { .. }
                            )
                        {
                            assert!(scan_ctx.traversal.reserved_bytes() > 0);
                            saw_scratch_resume = true;
                        }
                        driver.assert_bound_head();
                    }
                }
            }
            assert!(
                complete,
                "possessive test_case did not complete after resume"
            );
            driver.flush_output(batch.num_rows(), true, None).unwrap();
            (driver.concat_output(), saw_scratch_resume)
        };

        let baseline = run(false);
        let resumed = run(true);
        assert_match_rows(&baseline.0, &[1, 2], &[1, 1], &[1, 2], None);
        assert_eq!(
            output_array::<StringArray>(
                &baseline.0,
                MatchMetadataColumn::Classifier.as_ref()
            ),
            &StringArray::from(vec!["A", "B"])
        );
        assert_eq!(resumed.0, baseline.0);
        assert!(resumed.1);
    }
}

#[test]
fn lane_candidate_nonzero_origin_matches_generic_across_yields() {
    let run = |global_offset, force_generic| {
        let ids = (1..=4).collect::<Vec<_>>();
        let batch = make_batch(&ids, &[("A", vec![true; ids.len()])]);
        let compiled = compile_single_a_pattern();
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;
        let output_spec =
            metadata_output(&batch, compiled.as_ref(), RowsPerMatch::OneRow);
        let symbol_programs = compact_symbol_programs(compiled.as_ref());
        let mut driver = CollectionTestDriver::try_new(
            batch,
            single_a_normalized_pattern(),
            compiled,
            &config,
            16,
            output_spec,
            move |input| {
                input.symbols.symbol_programs = symbol_programs;
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(RowsPerMatch::OneRow);
            },
        )
        .unwrap();
        driver.enable_matcher_metrics();
        driver.matcher.force_generic_scan_for_test(force_generic);
        driver.global_offset = global_offset;

        let mut saw_yield = false;
        let mut checked_boundary_binding = false;
        let mut complete = false;
        for _ in 0..2048 {
            match driver
                .step(crate::config::YieldPolicy::from_test_budget(1), None)
                .unwrap()
            {
                MrComputeStep::Complete => {
                    complete = true;
                    break;
                }
                MrComputeStep::Yield => {
                    saw_yield = true;
                    let scan = driver.scratch.as_mut().unwrap();
                    if !force_generic && scan.lane_continuation_is_live() {
                        assert!(
                            scan.lane_scan_state()
                                .is_some_and(|lane| lane.is_at_row_boundary()),
                            "live lane yield must be at row boundary"
                        );
                        if !checked_boundary_binding {
                            let row = scan.scan_state.current_row;
                            let end = global_offset + ids.len();
                            assert_eq!(
                                scan.bind_continuation_head(global_offset, end, true)
                                    .unwrap(),
                                row
                            );
                            checked_boundary_binding = true;
                        }
                    }
                    driver.assert_bound_head();
                }
            }
        }
        assert!(complete, "generic offset test_case did not complete");
        assert!(force_generic || checked_boundary_binding);
        driver.flush_output(ids.len(), true, None).unwrap();
        (
            driver.concat_output(),
            saw_yield,
            driver.metrics.accepted_edges.value(),
            (
                driver.metrics.route_scan_specialized.value(),
                driver.metrics.route_scan_generic.value(),
            ),
        )
    };

    let offset = if usize::BITS > 32 {
        u32::MAX as usize + 100
    } else {
        100
    };
    let shifted = run(offset, false);
    let oracle = run(offset, true);
    assert_match_rows(&shifted.0, &[1, 2, 3, 4], &[1, 2, 3, 4], &[1; 4], Some("A"));
    assert_eq!(shifted.0, oracle.0);
    assert!(shifted.1, "the lane schedule must yield outward");
    assert!(
        shifted.2 > 0 && oracle.2 > 0,
        "both routes must exercise NFA transition semantics"
    );
    assert!(shifted.3.0 > 0 && shifted.3.1 == 0);
    assert!(oracle.3.0 == 0 && oracle.3.1 > 0);
}

#[test]
fn disjoint_possessive_lane_matches_generic_across_yields() {
    let run = |force_generic, budget| {
        let rows = b"ABBCABXABCABB";
        let ids = (0..rows.len() as u32).collect::<Vec<_>>();
        let batch = make_batch(
            &ids,
            &[
                ("A", rows.iter().map(|&v| v == b'A').collect()),
                ("B", rows.iter().map(|&v| v == b'B').collect()),
                ("C", rows.iter().map(|&v| v == b'C').collect()),
            ],
        );
        let pattern = concat(vec![
            sym("A"),
            rep(sym("B"), RepetitionQuantifier::OneOrMorePossessive),
            sym("C"),
        ]);
        let compiled = compile_test_pattern(pattern.clone(), &["A", "B", "C"]);
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, &compiled, rows_per_match.clone());
        let programs = compact_symbol_programs(&compiled);
        let mut config = deterministic_test_config();
        config.diagnostics.disable_pattern_optimizer = true;
        let mut driver = CollectionTestDriver::try_new(
            batch,
            NormalizedPattern::Ast(pattern),
            compiled,
            &config,
            64,
            output,
            move |input| {
                input.symbols.symbol_programs = programs;
                input.symbols.relationships.disjoint = vec![("B".into(), "C".into())];
                input.after_match_skip = ResolvedAfterMatchSkip::ToNextRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        assert!(
            driver
                .matcher
                .program
                .base_variant()
                .lane_scan_program()
                .is_some()
        );
        driver.matcher.force_generic_scan_for_test(force_generic);
        driver.enable_matcher_metrics();
        let yields = finish_local_collection(&mut driver, budget, 4096);
        assert_eq!(
            driver.metrics.route_scan_specialized.value() > 0,
            !force_generic
        );
        assert_eq!(driver.metrics.route_scan_generic.value() > 0, force_generic);
        driver.flush_output(rows.len(), true, None).unwrap();
        (driver.concat_output(), yields)
    };
    let (expected, _) = run(true, 0);
    assert_match_rows(
        &expected,
        &[0, 1, 2, 3, 7, 8, 9],
        &[1, 1, 1, 1, 2, 2, 2],
        &[1, 2, 3, 4, 1, 2, 3],
        None,
    );
    assert_eq!(
        output_array::<StringArray>(&expected, MatchMetadataColumn::Classifier.as_ref()),
        &StringArray::from(vec!["A", "B", "B", "C", "A", "B", "C"])
    );
    for budget in [0, 1] {
        let (actual, yields) = run(false, budget);
        assert_eq!(actual, expected);
        assert_eq!(yields > 0, budget != 0);
    }
}

#[test]
fn lane_overlap_exclusion_and_scc_match_generic_precedence() {
    let run = |force_generic, policy| {
        let batch = make_batch(
            &[1, 2, 3, 4, 5],
            &[
                ("A", vec![true, false, false, true, false]),
                ("B", vec![true, false, false, false, false]),
                ("C", vec![false, true, true, false, true]),
            ],
        );
        let pattern = concat(vec![
            alt(vec![Pattern::Exclude(Symbol::Named("B".into())), sym("A")]),
            rep(sym("C"), RepetitionQuantifier::OneOrMore),
        ]);
        let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
        let compiled = compile_test_pattern(pattern, &["A", "B", "C"]);
        let mut metadata = TEST_OUTPUT_METADATA.to_vec();
        metadata.push(MatchMetadataColumn::Excluded);
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output_spec = test_output_program(
            &batch,
            compiled.as_ref(),
            metadata,
            rows_per_match.clone(),
        );
        let programs = compact_symbol_programs(compiled.as_ref());
        // Keep this scheduling invariant on Lane; direct execution has its own
        // work counters and can hand off before a budget-one row.
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_compact_paths = true;
        let mut driver = CollectionTestDriver::try_new(
            batch,
            normalized_pattern,
            compiled,
            &config,
            6,
            output_spec,
            move |input| {
                input.symbols.symbol_programs = programs;
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        driver.enable_matcher_metrics();
        driver.matcher.force_generic_scan_for_test(force_generic);
        let mut outward_yields = 0;
        let mut complete = false;
        for _ in 0..2048 {
            match driver.step(policy, None).unwrap() {
                MrComputeStep::Complete => {
                    complete = true;
                    break;
                }
                MrComputeStep::Yield => {
                    outward_yields += 1;
                    if let Some(lane) = driver.scratch.as_ref().unwrap().lane_scan_state()
                    {
                        assert!(
                            lane.is_at_row_boundary(),
                            "lane yields must satisfy the row-boundary bank invariant"
                        );
                    }
                    driver.assert_bound_head();
                }
            }
        }
        assert!(complete);
        let row_preparations = driver
            .scratch
            .as_ref()
            .unwrap()
            .aggregation
            .debug_counters
            .row_preparations;
        driver.flush_output(5, true, None).unwrap();
        (
            driver.concat_output(),
            (
                driver.metrics.route_scan_specialized.value(),
                driver.metrics.route_scan_generic.value(),
            ),
            outward_yields,
            row_preparations,
            driver.metrics.accepted_edges.value(),
        )
    };

    let lane = run(false, crate::config::YieldPolicy::Disabled);
    let generic = run(true, crate::config::YieldPolicy::Disabled);
    assert_eq!(lane.0, generic.0);
    assert_match_rows(
        &lane.0,
        &[1, 2, 3, 4, 5],
        &[1, 1, 1, 2, 2],
        &[1, 2, 3, 1, 2],
        None,
    );
    assert_eq!(
        output_array::<StringArray>(&lane.0, "__mr_classifier"),
        &StringArray::from(vec!["B", "C", "C", "A", "C"])
    );
    assert_eq!(
        output_array::<BooleanArray>(&lane.0, "__mr_excluded"),
        &BooleanArray::from(vec![true, false, false, false, false])
    );
    assert!(lane.1.0 > 0 && lane.1.1 == 0);
    assert!(generic.1.0 == 0 && generic.1.1 > 0);
    {
        let resumed = run(false, crate::config::YieldPolicy::from_test_budget(1));
        assert_eq!(resumed.0, lane.0);
        assert_eq!(resumed.1, lane.1, "comparisons must not replay");
        assert!(resumed.1.0 > 0 && resumed.1.1 == 0);
        assert!(resumed.2 > 0, "the lane schedule must yield outward");
        assert_eq!(resumed.3, lane.3, "row preparation must not replay");
        assert_eq!(resumed.4, lane.4, "transitions must not replay");
    }
}

#[test]
fn lane_optional_acceptance_matches_generic_at_end_of_input() {
    let run = |force_generic| {
        let batch = make_batch(
            &[1, 2, 3],
            &[
                ("A", vec![true, false, true]),
                ("B", vec![false, true, false]),
            ],
        );
        let pattern = concat(vec![
            sym("A"),
            rep(sym("B"), RepetitionQuantifier::AtMostOne),
        ]);
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let compiled = compile_test_pattern(pattern, &["A", "B"]);
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
        let programs = compact_symbol_programs(compiled.as_ref());
        let mut config = deterministic_test_config();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;
        let mut driver = CollectionTestDriver::try_new(
            batch,
            normalized,
            compiled,
            &config,
            16,
            output,
            move |input| {
                input.symbols.symbol_programs = programs;
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        assert!(
            driver
                .matcher
                .program
                .base_variant()
                .lane_scan_program()
                .is_some()
        );
        driver.matcher.force_generic_scan_for_test(force_generic);
        driver.enable_matcher_metrics();
        finish_local_collection(&mut driver, 1, 256);
        driver.flush_output(3, true, None).unwrap();
        (
            driver.concat_output(),
            driver.metrics.route_scan_specialized.value(),
            driver.metrics.route_scan_generic.value(),
        )
    };

    let lane = run(false);
    let generic = run(true);
    assert_eq!(lane.0, generic.0);
    assert!(lane.1 > 0 && lane.2 == 0);
    assert!(generic.1 == 0 && generic.2 > 0);
    assert_match_rows(&lane.0, &[1, 2, 3], &[1, 1, 2], &[1, 2, 1], None);
    assert_eq!(
        output_array::<StringArray>(&lane.0, "__mr_classifier"),
        &StringArray::from(vec!["A", "B", "A"])
    );
}

#[test]
fn lane_possessive_nullable_suffix_matches_generic() {
    use crate::core::RepetitionQuantifier::{AtMostOne, OneOrMorePossessive};

    let run = |force_generic| {
        let batch = make_batch(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[
                (
                    "BUY",
                    vec![true, true, false, true, false, true, false, true, true],
                ),
                (
                    "RET",
                    vec![false, false, true, false, true, false, true, false, false],
                ),
            ],
        );
        let pattern = concat(vec![
            rep(sym("BUY"), OneOrMorePossessive),
            sym("RET"),
            rep(sym("BUY"), OneOrMorePossessive),
            rep(sym("RET"), AtMostOne),
        ]);
        let normalized = NormalizedPattern::Ast(pattern.clone());
        let compiled = compile_test_pattern(pattern, &["BUY", "RET"]);
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
        let programs = compact_symbol_programs(compiled.as_ref());
        let mut config = deterministic_test_config();
        config.diagnostics.disable_pattern_optimizer = true;
        config.diagnostics.disable_compact_paths = true;
        let mut driver = CollectionTestDriver::try_new(
            batch,
            normalized,
            compiled,
            &config,
            32,
            output,
            move |input| {
                input.symbols.symbol_programs = programs;
                input.symbols.relationships = SymbolRelationships {
                    disjoint: vec![("BUY".to_string(), "RET".to_string())],
                    ..Default::default()
                };
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();
        assert!(
            driver
                .matcher
                .program
                .base_variant()
                .lane_scan_program()
                .is_some()
        );
        driver.matcher.force_generic_scan_for_test(force_generic);
        driver.enable_matcher_metrics();
        finish_local_collection(&mut driver, 1, 256);
        driver.flush_output(9, true, None).unwrap();
        (
            driver.concat_output(),
            driver.metrics.route_scan_specialized.value(),
            driver.metrics.route_scan_generic.value(),
        )
    };

    let lane = run(false);
    let generic = run(true);
    assert_eq!(lane.0, generic.0);
    assert!(lane.1 > 0 && lane.2 == 0);
    assert!(generic.1 == 0 && generic.2 > 0);
    assert_match_rows(
        &lane.0,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9],
        &[1, 1, 1, 1, 1, 2, 2, 2, 2],
        &[1, 2, 3, 4, 5, 1, 2, 3, 4],
        None,
    );
}

#[test]
fn lane_match_number_predicate_matches_generic() {
    use datafusion::logical_expr::{col, lit};

    for skip in [
        ResolvedAfterMatchSkip::PastLastRow,
        ResolvedAfterMatchSkip::ToNextRow,
    ] {
        let run = |force_generic| {
            let batch = make_batch(
                &[1, 2, 3, 4, 5, 6],
                &[("A", vec![true; 6]), ("B", vec![true; 6])],
            );
            let pattern = concat(vec![sym("A"), sym("B")]);
            let normalized = NormalizedPattern::Ast(pattern.clone());
            let compiled = compile_test_pattern(pattern, &["A", "B"]);
            let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
            let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
            let (batch, count, _) = add_count_register(batch, b);
            let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
            let output =
                metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
            let direct_b = predicate_test_helper::compile(
                col("__mr_match_number").lt_eq(lit(2_i64)),
                &[VmScalarType::Int64],
                vec![],
            );
            let local_b: Arc<dyn PhysicalExpr> =
                Arc::new(datafusion::physical_expr::expressions::Literal::new(
                    datafusion::scalar::ScalarValue::Boolean(Some(true)),
                ));
            let programs = SymbolProgramTable::try_new(
                vec![
                    test_user_symbol_program(
                        a,
                        SymbolEvalMode::Static,
                        None,
                        None,
                        vec![],
                        None,
                    ),
                    test_user_symbol_program(
                        b,
                        SymbolEvalMode::Incremental,
                        Some(local_b),
                        None,
                        vec![RegisterWriter::Count {
                            aggregate: 0,
                            input: None,
                        }],
                        Some(direct_b),
                    ),
                ],
                RegisterLayout::builder(
                    1,
                    vec![AggregateLayout {
                        slot: Some(SlotInfo::int64(0)),
                        value_source: AggregateValueSource::Register { slot: 0 },
                        ..Default::default()
                    }],
                )
                .vm_tier(VmTier::Compact)
                .try_build()
                .unwrap(),
            )
            .unwrap();
            let skip_mode = skip.clone();
            let mut driver = CollectionTestDriver::try_new(
                batch,
                normalized,
                compiled,
                &deterministic_test_config(),
                32,
                output,
                move |input| {
                    input.symbols.symbol_programs = programs;
                    input.aggregate_programs = vec![count];
                    input.after_match_skip = skip_mode;
                    input.set_rows_per_match(rows_per_match);
                },
            )
            .unwrap();
            assert!(
                driver
                    .matcher
                    .program
                    .base_variant()
                    .lane_scan_program()
                    .is_some(),
                "MATCH_NUMBER() DEFINE must admit lane scan"
            );
            driver.matcher.force_generic_scan_for_test(force_generic);
            driver.enable_matcher_metrics();
            finish_local_collection(&mut driver, 1, 256);
            driver.flush_output(6, true, None).unwrap();
            (
                driver.concat_output(),
                driver.metrics.route_scan_specialized.value(),
                driver.metrics.route_scan_generic.value(),
            )
        };

        let lane = run(false);
        let generic = run(true);
        assert_eq!(lane.0, generic.0, "skip={skip:?}");
        assert!(lane.1 > 0 && lane.2 == 0, "skip={skip:?}");
        assert!(generic.1 == 0 && generic.2 > 0, "skip={skip:?}");
        assert_eq!(
            lane.0.num_rows(),
            4,
            "only matches 1 and 2 qualify ({skip:?})"
        );
    }
}

#[test]
fn permutation_range_lane_matches_general_precedence_and_output() {
    let run = |force_generic: bool| {
        let base = make_batch(
            &[1, 2, 3, 4, 5, 6, 7],
            &[
                ("A", vec![true; 7]),
                ("B", vec![true; 7]),
                ("C", vec![true; 7]),
            ],
        );
        let permute = Pattern::Permute(
            ["A", "B", "C"]
                .into_iter()
                .map(|name| Symbol::Named(name.into()))
                .collect(),
        );
        let normalized_pattern = NormalizedPattern::Ast(concat(vec![
            rep(permute, RepetitionQuantifier::Range(1, 2)),
            sym("D"),
        ]));
        let compiled = Arc::new(
            CompiledAutomaton::compile(
                &normalized_pattern,
                &["A".into(), "B".into(), "C".into(), "D".into()],
            )
            .unwrap(),
        );
        let symbol_id = |index| SymbolId::try_new(index, compiled.num_symbols()).unwrap();
        let (batch, aggregate_a, managed_a) = add_count_register(base, symbol_id(1));
        let register_layout = RegisterLayout::builder(
            1,
            vec![AggregateLayout {
                slot: Some(SlotInfo::int64(0)),
                value_source: AggregateValueSource::Register { slot: 0 },
                ..AggregateLayout::default()
            }],
        )
        .vm_tier(VmTier::Compact)
        .try_build()
        .unwrap();
        let physical = Arc::new(datafusion::physical_plan::expressions::BinaryExpr::new(
            Arc::new(datafusion::physical_expr::expressions::Column::new(
                &managed_a,
                batch.num_columns() - 1,
            )),
            datafusion::logical_expr::Operator::GtEq,
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                datafusion::scalar::ScalarValue::Int64(Some(2)),
            )),
        )) as Arc<dyn PhysicalExpr>;
        let predicate = predicate_test_helper::compile(
            datafusion::logical_expr::col("__mr_managed_agg_0")
                .gt_eq(datafusion::logical_expr::lit(2_i64)),
            &[VmScalarType::Int64],
            vec![],
        );
        let mut programs = (0..3)
            .map(|index| {
                test_user_symbol_program(
                    symbol_id(index + 1),
                    SymbolEvalMode::Static,
                    None,
                    None,
                    if index == 0 {
                        vec![RegisterWriter::Count {
                            aggregate: 0,
                            input: None,
                        }]
                    } else {
                        vec![]
                    },
                    None,
                )
            })
            .collect::<Vec<_>>();
        programs.push(test_user_symbol_program(
            symbol_id(4),
            SymbolEvalMode::Incremental,
            Some(physical),
            None,
            vec![],
            Some(predicate),
        ));
        let symbol_programs =
            SymbolProgramTable::try_new(programs, register_layout).unwrap();
        let mut config = deterministic_test_config();
        config.diagnostics.disable_pattern_optimizer = true;
        let rows_per_match = RowsPerMatch::AllRows(EmptyMatchesMode::Show);
        let output = metadata_output(&batch, compiled.as_ref(), rows_per_match.clone());
        let row_count = batch.num_rows();
        let mut driver = CollectionTestDriver::try_new(
            batch,
            normalized_pattern,
            compiled,
            &config,
            row_count + 1,
            output,
            move |input| {
                input.symbols.symbol_programs = symbol_programs;
                input.aggregate_programs = vec![aggregate_a];
                input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
                input.set_rows_per_match(rows_per_match);
            },
        )
        .unwrap();

        driver.enable_matcher_metrics();
        driver.matcher.force_generic_scan_for_test(force_generic);
        assert_eq!(
            driver
                .step(crate::config::YieldPolicy::Disabled, None)
                .unwrap(),
            MrComputeStep::Complete
        );
        let register_bindings = driver
            .scratch
            .as_ref()
            .unwrap()
            .aggregation
            .debug_counters
            .row_preparations;
        driver.flush_output(row_count, true, None).unwrap();
        (
            driver.concat_output(),
            register_bindings,
            (
                driver.metrics.route_scan_specialized.value(),
                driver.metrics.route_scan_generic.value(),
            ),
        )
    };

    let local = run(false);
    let generic = run(true);
    assert_eq!(local.0, generic.0);
    assert!(local.1 > 0);
    // Lane can finish before General examines its virtual end row. The retired
    // comparison between two General loops required identical preparation work.
    assert!(generic.1 > 0);
    assert!(local.2.0 > 0 && local.2.1 == 0);
    assert!(generic.2.0 == 0 && generic.2.1 > 0);
    assert_eq!(
        output_array::<StringArray>(&local.0, MatchMetadataColumn::Classifier.as_ref()),
        &StringArray::from(vec!["A", "B", "C", "A", "B", "C", "D"]),
    );
    assert_eq!(
        i64_values(&local.0, MatchMetadataColumn::MatchNumber.as_ref()),
        vec![1; 7]
    );
    assert_eq!(
        i64_values(&local.0, MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        (1..=7).collect::<Vec<_>>()
    );
}
