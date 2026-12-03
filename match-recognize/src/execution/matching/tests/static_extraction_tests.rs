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

//! Static extraction short circuits and their exact cancellation boundary.

use super::super::row_loop::state::{SymbolEvaluationContext, WorkGovernor};
use super::*;
use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
use crate::execution::matching::row_loop::compiled_program::SymbolExecutionPlan;
use crate::execution::matching::row_loop::symbol_evaluator::SymbolEvaluator;
use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
use crate::execution::matching::symbols::{BoolColumnProvider, RowLocation};
use crate::execution::matching::{ResolvedBoolColumn, SymbolColumn};
use std::cell::Cell;

/// One-row provider with a probe counter for cancellation's exact boundary.
struct PrecheckReadProvider {
    symbol_values: Vec<bool>,
    pre_check_values: Vec<Vec<bool>>,
    column_to_precheck: datafusion::common::HashMap<ResolvedBoolColumn, usize>,
    pre_check_reads: Cell<usize>,
}

impl BoolColumnProvider for PrecheckReadProvider {
    fn num_rows(&self) -> usize {
        1
    }

    fn locate_with_work(
        &self,
        row_idx: usize,
        _completed: &mut dyn FnMut(usize) -> datafusion::common::Result<()>,
    ) -> datafusion::common::Result<Option<RowLocation>> {
        Ok((row_idx == 0).then_some(RowLocation { local_row: 0 }))
    }

    fn get_bool_with_loc(&self, symbol_id: SymbolId, _loc: RowLocation) -> bool {
        self.symbol_values[symbol_id.index()]
    }

    fn get_bool_from_col_with_loc(
        &self,
        column: ResolvedBoolColumn,
        loc: RowLocation,
    ) -> bool {
        self.pre_check_reads.set(self.pre_check_reads.get() + 1);
        let precheck_idx = self.column_to_precheck[&column];
        self.pre_check_values[precheck_idx][loc.local_row]
    }

    fn precheck_is_false(&self, column: ResolvedBoolColumn, loc: RowLocation) -> bool {
        !self.get_bool_from_col_with_loc(column, loc)
    }

    fn symbol_is_present(
        &self,
        _symbol_id: SymbolId,
        _completed: &mut impl FnMut(usize) -> datafusion::common::Result<()>,
    ) -> datafusion::common::Result<bool> {
        unreachable!("the cancellation spy supports only row-level evaluation")
    }
}

fn make_test_automaton(symbols: Vec<&str>) -> Arc<CompiledAutomaton> {
    use crate::core::Pattern;

    let pattern = if symbols.len() == 1 {
        Pattern::Symbol(Symbol::Named(symbols[0].into()))
    } else {
        Pattern::Concat(
            symbols
                .iter()
                .map(|s| Pattern::Symbol(Symbol::Named((*s).into())))
                .collect(),
        )
    };

    compile_test_pattern(pattern, &symbols)
}

fn symbol_id(compiled: &CompiledAutomaton, dense_index: usize) -> SymbolId {
    SymbolId::try_new(dense_index, compiled.num_symbols()).unwrap()
}

fn evaluate_static_case(
    symbols: &[&str],
    symbol_values: &[bool],
    precheck_values: &[(usize, bool)],
    and_bindings: &[(usize, usize)],
    or_bindings: &[(usize, usize)],
) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    let compiled = make_test_automaton(symbols.to_vec());
    let binding = |kind, &(symbol, column): &(usize, usize)| ResolvedStaticExtraction {
        symbol_id: symbol_id(&compiled, symbol),
        column: ResolvedBoolColumn::new_validated(column),
        kind,
        expr_display: String::new(),
    };
    let bindings = and_bindings
        .iter()
        .map(|value| binding(StaticPredicateKind::BooleanAnd, value))
        .chain(
            or_bindings
                .iter()
                .map(|value| binding(StaticPredicateKind::BooleanOr, value)),
        )
        .collect::<Vec<_>>();
    let symbol_programs =
        test_executable_symbol_programs_for_static(&compiled, &bindings, false);
    let provider = PrecheckReadProvider {
        symbol_values: std::iter::once(false)
            .chain(symbol_values.iter().copied())
            .collect(),
        pre_check_values: precheck_values
            .iter()
            .map(|(_, value)| vec![*value])
            .collect(),
        column_to_precheck: precheck_values
            .iter()
            .enumerate()
            .map(|(index, (column, _))| {
                (ResolvedBoolColumn::new_validated(*column), index)
            })
            .collect(),
        pre_check_reads: Cell::new(0),
    };
    // Reverse physical enumeration to keep the symbol-ID/index wiring
    // observable independently of the shortcut truth table.
    let symbol_columns = (1..compiled.num_symbols())
        .rev()
        .map(|index| SymbolColumn {
            id: symbol_id(&compiled, index),
            column: ResolvedBoolColumn::new_validated(index - 1),
        })
        .collect::<Vec<_>>();
    let execution_plan =
        SymbolExecutionPlan::try_new(&compiled, &symbol_columns, &symbol_programs)
            .unwrap();
    let evaluator = SymbolEvaluator {
        symbol_programs: &symbol_programs,
    };
    let mut evaluation = SymbolEvaluationContext::new(
        compiled.num_symbols(),
        crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
    )
    .unwrap();
    evaluator
        .evaluate_row(
            &execution_plan,
            &provider,
            0,
            1,
            false,
            &mut evaluation,
            &mut |_| Ok(()),
        )
        .unwrap();
    let mut out = vec![false; compiled.num_symbols()];
    for &id in &evaluation.matched_ids {
        out[id.index()] = true;
    }
    (out, evaluation.pre_checks, evaluation.or_passes)
}

#[test]
fn row_symbol_prechecks_poll_cancellation_before_scratch_write() {
    const PROBES: usize = 256;
    let compiled = make_test_automaton(vec!["A"]);
    let symbol = symbol_id(&compiled, 1);
    let columns = (0..PROBES)
        .map(ResolvedBoolColumn::new_validated)
        .collect::<Vec<_>>();
    let static_predicate_and_columns = columns
        .iter()
        .copied()
        .map(|column| ResolvedStaticExtraction {
            symbol_id: symbol,
            column,
            kind: StaticPredicateKind::BooleanAnd,
            expr_display: String::new(),
        })
        .collect::<Vec<_>>();
    let symbol_programs = test_executable_symbol_programs_for_static(
        &compiled,
        &static_predicate_and_columns,
        false,
    );
    let execution_plan =
        SymbolExecutionPlan::try_new(&compiled, &[], &symbol_programs).unwrap();
    let evaluator = SymbolEvaluator {
        symbol_programs: &symbol_programs,
    };
    // The sealed plan charges only columns it actually probes. The false
    // 256th provider probe reaches the cancellation boundary before its
    // scratch result can publish.
    let pre_check_values = (0..PROBES)
        .map(|index| vec![index != 255])
        .collect::<Vec<_>>();
    let column_to_precheck = columns
        .iter()
        .copied()
        .enumerate()
        .map(|(index, column)| (column, index))
        .collect();
    let provider = PrecheckReadProvider {
        symbol_values: vec![false; compiled.num_symbols()],
        pre_check_values,
        column_to_precheck,
        pre_check_reads: Cell::new(0),
    };
    let mut evaluation = SymbolEvaluationContext::new(
        compiled.num_symbols(),
        crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
    )
    .unwrap();
    let mut governor = WorkGovernor::default();

    let error = evaluator
        .evaluate_row(
            &execution_plan,
            &provider,
            0,
            1,
            false,
            &mut evaluation,
            &mut |units| governor.record_completed(units, || true),
        )
        .expect_err("row-level precheck scan must observe cancellation");

    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(governor.work_since_yield_for_test(), 256);
    assert_eq!(provider.pre_check_reads.get(), 256);
    assert!(
        evaluation.pre_checks[symbol.index()],
        "the cancelling false precheck must not be written"
    );
}

/// Only FALSE can reject an AND and only TRUE can accept an OR.
/// Null validity takes priority over the underlying Arrow data bit.
#[test]
fn null_static_extraction_keeps_residual_evaluation() {
    use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};

    let compiled = make_test_automaton(vec!["A", "B"]);
    let symbol_programs = test_executable_symbol_programs_for_static(
        &compiled,
        &[
            ResolvedStaticExtraction {
                symbol_id: symbol_id(&compiled, 1),
                column: ResolvedBoolColumn::new_validated(10),
                kind: StaticPredicateKind::BooleanAnd,
                expr_display: String::new(),
            },
            ResolvedStaticExtraction {
                symbol_id: symbol_id(&compiled, 2),
                column: ResolvedBoolColumn::new_validated(20),
                kind: StaticPredicateKind::BooleanOr,
                expr_display: String::new(),
            },
        ],
        false,
    );

    let empty = BooleanArray::from(vec![false]);
    let symbol_a = BooleanArray::from(vec![true]);
    let symbol_b = BooleanArray::from(vec![false]);
    let nullable_true = BooleanArray::new(
        BooleanBuffer::from(vec![true]),
        Some(NullBuffer::from(vec![false])),
    );
    let nullable_false = BooleanArray::new(
        BooleanBuffer::from(vec![false]),
        Some(NullBuffer::from(vec![false])),
    );
    assert!(
        nullable_true.value(0),
        "test_case must retain a true data bit beneath null"
    );
    assert!(!nullable_true.is_valid(0), "test_case must be null");

    let provider = MultiBatchBoolColumns::with_offsets(
        vec![vec![empty], vec![symbol_a], vec![symbol_b]],
        vec![vec![nullable_false], vec![nullable_true]],
        {
            let mut slots = vec![None; 21];
            slots[10] = Some(0);
            slots[20] = Some(1);
            slots
        },
        vec![1],
        vec![0],
    );
    let symbol_columns = vec![
        SymbolColumn {
            id: symbol_id(&compiled, 1),
            column: ResolvedBoolColumn::new_validated(0),
        },
        SymbolColumn {
            id: symbol_id(&compiled, 2),
            column: ResolvedBoolColumn::new_validated(1),
        },
    ];
    let execution_plan =
        SymbolExecutionPlan::try_new(&compiled, &symbol_columns, &symbol_programs)
            .unwrap();
    let evaluator = SymbolEvaluator {
        symbol_programs: &symbol_programs,
    };
    let mut evaluation = SymbolEvaluationContext::new(
        compiled.num_symbols(),
        crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
    )
    .unwrap();

    evaluator
        .evaluate_row(
            &execution_plan,
            &provider,
            0,
            1,
            false,
            &mut evaluation,
            &mut |_| Ok(()),
        )
        .unwrap();

    assert!(
        evaluation.matched_ids.contains(&symbol_id(&compiled, 1)),
        "a null AND precheck keeps the projected symbol eligible"
    );
    assert!(
        evaluation.pre_checks[1],
        "null must keep the AND candidate eligible for evaluation"
    );
    assert!(
        !evaluation.or_passes[2],
        "null must not trigger the OR AcceptFinal shortcut"
    );
}

/// Check that provider setup returns each static-predicate input column once.
#[test]
fn test_static_extraction_column_indices_helper() {
    let mut fields = vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ];
    let mut columns = vec![
        Arc::new(UInt32Array::from(vec![1])) as ArrayRef,
        Arc::new(BooleanArray::from(vec![true])) as ArrayRef,
    ];
    for idx in 2..=5 {
        fields.push(Field::new(
            format!("__mr_static_{idx}"),
            DataType::Boolean,
            false,
        ));
        columns.push(Arc::new(BooleanArray::from(vec![true])) as ArrayRef);
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();

    let compiled = compile_single_a_pattern();
    let symbol_id = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
    let extraction = |column, kind, expr_display: &str| ResolvedStaticExtraction {
        symbol_id,
        column: ResolvedBoolColumn::new_validated(column),
        kind,
        expr_display: expr_display.into(),
    };

    let matcher = build_test_matcher(
        batch.schema(),
        single_a_normalized_pattern(),
        Arc::clone(&compiled),
        &MatchRecognizeConfig::default(),
        |input| {
            input.symbols.static_extractions = vec![
                extraction(3, StaticPredicateKind::BooleanAnd, "and-3"),
                extraction(5, StaticPredicateKind::BooleanAnd, "and-5"),
                extraction(3, StaticPredicateKind::BooleanOr, "or-3"),
                extraction(4, StaticPredicateKind::BooleanOr, "or-4"),
            ];
            input.after_match_skip = ResolvedAfterMatchSkip::PastLastRow;
            input.set_rows_per_match(RowsPerMatch::OneRow);
        },
    )
    .unwrap();

    let layout = matcher.program.base_variant().symbol_execution_plan();
    let slots = layout.static_precheck_slots();
    let dense = [slots[3], slots[5], slots[4]];

    assert_eq!(
        layout.static_precheck_columns(),
        [3, 5, 4].map(ResolvedBoolColumn::new_validated)
    );
    assert_eq!(slots.len(), 6);
    assert_eq!(dense, [Some(0), Some(1), Some(2)]);
}

#[test]
fn static_shortcuts_filter_failed_prechecks_within_symbol_scope() {
    for (projections, checks, and_passes, or_passes) in [
        ([true, false, true], [false, true, true, false], false, true),
        ([true, false, true], [true, false, false, true], false, true),
        (
            [false, true, false],
            [true, true, false, false],
            true,
            false,
        ),
        (
            [false, true, false],
            [false, false, false, false],
            false,
            false,
        ),
    ] {
        let (matched, prechecks, shortcuts) = evaluate_static_case(
            &["A", "B", "C"],
            &projections,
            &[
                (2, checks[0]),
                (3, checks[1]),
                (4, checks[2]),
                (5, checks[3]),
            ],
            &[(1, 2), (1, 3)],
            &[(2, 4), (2, 5)],
        );
        assert_eq!(
            &matched[1..],
            [projections[0] && and_passes, projections[1], projections[2]]
        );
        assert_eq!(&prechecks[1..], [and_passes, true, true]);
        assert_eq!(&shortcuts[1..], [false, or_passes, false]);
    }
}
