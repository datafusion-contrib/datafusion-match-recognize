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

//! Loads row-level pattern-variable and static-check Boolean columns.

use crate::core::SymbolId;
use crate::execution::matching::ExecutableSymbolProgram;
use crate::execution::matching::row_loop::compiled_program::SymbolExecutionPlan;
use crate::execution::matching::row_loop::state::SymbolEvaluationContext;
use crate::execution::matching::symbol_columns::{BooleanInput, MultiBatchBoolColumns};
use crate::execution::matching::symbols::{BoolColumnProvider, RowLocation};
use datafusion::common::Result;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneRow {
    pub(crate) eligible: u64,
    pub(crate) or_passes: u64,
}

const CACHED_ROWS: usize = 16;

/// One collection loop owns one exact executable variant and one provider
/// view. Decode a small tile of immutable Boolean columns once for every
/// candidate visiting those rows. Dynamic predicates still run on demand.
#[derive(Default)]
pub(crate) struct LaneRowMasks {
    block: Option<usize>,
    // Collection-relative coordinates for this drive. Candidate starts often
    // revisit the same head, including after a longer losing branch.
    head: std::ops::Range<usize>,
    batch_index: usize,
    rows: [LaneRow; CACHED_ROWS],
}

impl LaneRowMasks {
    pub(crate) fn locate_input(
        &mut self,
        input: &crate::execution::storage::collection::BatchCollection,
        row: usize,
    ) -> Option<(usize, usize)> {
        if !self.head.contains(&row) {
            if row >= input.num_rows() {
                return None;
            }
            let (batch, local) = input.locate(row);
            let start = row - local;
            self.head = start..start + input.batch(batch).num_rows();
            self.batch_index = batch;
        }
        Some((self.batch_index, row - self.head.start))
    }

    pub(crate) fn evaluate(
        &mut self,
        row: usize,
        plan: &SymbolExecutionPlan,
        programs: &[ExecutableSymbolProgram],
        provider: &MultiBatchBoolColumns,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<LaneRow> {
        debug_assert!(programs.len() <= u64::BITS as usize);
        if plan.physical_symbols().is_empty() && plan.static_precheck_ids().is_empty() {
            completed(1)?;
            return Ok(LaneRow {
                eligible: plan.eager_bitmap,
                or_passes: 0,
            });
        }
        let block = row / CACHED_ROWS;
        let index = row % CACHED_ROWS;
        if self.block != Some(block) {
            let start = block * CACHED_ROWS;
            let len = (provider.num_rows() - start).min(CACHED_ROWS);
            self.block = None;
            self.rows.fill(LaneRow {
                eligible: plan.eager_bitmap,
                or_passes: 0,
            });
            for symbol in plan.physical_symbols() {
                let bit = 1u64 << symbol.id.index();
                if symbol.publishes_match && plan.eager_bitmap & bit == 0 {
                    let bits = provider.boolean_bits(
                        BooleanInput::Symbol(symbol.id),
                        start,
                        len,
                        completed,
                    )?;
                    for (index, row) in self.rows.iter_mut().enumerate() {
                        row.eligible |= ((bits >> index) & 1) * bit;
                    }
                    completed(CACHED_ROWS)?;
                } else {
                    completed(1)?;
                }
            }
            for &id in plan.static_precheck_ids() {
                let bit = 1u64 << id.index();
                let program = programs[id.index()]
                    .user()
                    .expect("sealed Lane user symbol");
                let mut rejects = 0;
                let mut passes = 0;
                for &column in program.static_predicate_and_columns() {
                    rejects |= provider.boolean_bits(
                        BooleanInput::GuardFalse(column),
                        start,
                        len,
                        completed,
                    )?;
                }
                for &column in program.static_predicate_or_columns() {
                    passes |= provider.boolean_bits(
                        BooleanInput::GuardTrue(column),
                        start,
                        len,
                        completed,
                    )?;
                }
                for (index, row) in self.rows.iter_mut().enumerate() {
                    row.eligible &= !(((rejects >> index) & 1) * bit);
                    row.or_passes |= ((passes >> index) & 1) * bit;
                }
                completed(CACHED_ROWS)?;
            }
            self.block = Some(block);
        }
        completed(1)?;
        Ok(self.rows[index])
    }
}

pub(crate) struct SymbolEvaluator<'a> {
    pub(crate) symbol_programs: &'a [ExecutableSymbolProgram],
}

impl<'a> SymbolEvaluator<'a> {
    /// General consumes the ordered ID worklist and the symbol bitmap.
    #[allow(clippy::too_many_arguments, reason = "shared row-symbol boundary")]
    pub(crate) fn evaluate_row<P: BoolColumnProvider>(
        &self,
        execution_plan: &SymbolExecutionPlan,
        provider: &P,
        row: usize,
        total_rows: usize,
        has_virtual_row: bool,
        symbols: &mut SymbolEvaluationContext,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<u64> {
        let is_virtual = has_virtual_row && row >= total_rows.saturating_sub(1);
        symbols.matched_ids.clear();
        if is_virtual {
            let _ = symbols.next_seen_generation(completed)?;
            return Ok(0);
        }
        if row >= total_rows {
            return Ok(0);
        }
        let loc = provider
            .locate_with_work(row, completed)?
            .expect("row bound was checked against the provider length");
        self.evaluate_static_prechecks(
            execution_plan,
            provider,
            loc,
            &mut symbols.pre_checks,
            &mut symbols.or_passes,
            completed,
        )?;
        let seen = symbols.next_seen_generation(completed)?;
        self.collect_matched_symbol_ids(
            execution_plan,
            provider,
            loc,
            &symbols.pre_checks,
            &mut symbols.matched_ids,
            &mut symbols.matched_seen,
            seen,
            &mut symbols.memory,
            completed,
        )
    }

    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "collector writes caller-owned ID and generation scratch while reporting bounded work"
    )]
    fn collect_matched_symbol_ids<P: BoolColumnProvider>(
        &self,
        execution_plan: &SymbolExecutionPlan,
        provider: &P,
        loc: RowLocation,
        pre_checks: &[bool],
        matched: &mut Vec<SymbolId>,
        matched_seen: &mut [u32],
        seen_gen: u32,
        memory: &mut datafusion::execution::memory_pool::MemoryReservation,
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<u64> {
        let mut matched_bitmap = 0u64;
        // Both representations omit symbols that fail necessary static checks.
        let mut publish = |id: SymbolId, matched_seen: &mut [u32]| -> Result<()> {
            let index = id.index();
            matched_seen[index] = seen_gen;
            if pre_checks[index] {
                crate::execution::common::memory::try_reserve_accounted(
                    matched,
                    memory,
                    1,
                    "matched symbol IDs",
                )?;
                matched.push(id);
                if index < 64 {
                    matched_bitmap |= 1u64 << index;
                }
            }
            Ok(())
        };
        for symbol in execution_plan.physical_symbols() {
            let matched_physical = provider.get_bool_with_loc(symbol.id, loc);
            completed(1)?;
            if matched_physical && symbol.publishes_match {
                publish(symbol.id, matched_seen)?;
            }
        }

        for &id in execution_plan.eager_incremental_ids() {
            // Keep a physical/eager duplicate at its first encounter.
            let should_publish = matched_seen[id.index()] != seen_gen;
            completed(1)?;
            if should_publish {
                publish(id, matched_seen)?;
            }
        }

        Ok(matched_bitmap)
    }

    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "vectorized evaluator writes two caller-reused scratch slices in the row hot path"
    )]
    fn evaluate_static_prechecks<P: BoolColumnProvider>(
        &self,
        execution_plan: &SymbolExecutionPlan,
        provider: &P,
        loc: RowLocation,
        pre_checks_out: &mut [bool],
        or_passes_out: &mut [bool],
        completed: &mut impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        for &id in execution_plan.static_precheck_ids() {
            let program = self.symbol_programs[id.index()]
                .user()
                .expect("sealed precheck plan references one user symbol");
            pre_checks_out[id.index()] = true;
            or_passes_out[id.index()] = false;
            for &column in program.static_predicate_and_columns() {
                let rejects = provider.precheck_is_false(column, loc);
                completed(1)?;
                if rejects {
                    pre_checks_out[program.id().index()] = false;
                }
            }
            for &column in program.static_predicate_or_columns() {
                let passes = provider.get_bool_from_col_with_loc(column, loc);
                completed(1)?;
                if passes {
                    or_passes_out[program.id().index()] = true;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{LaneRow, LaneRowMasks, SymbolEvaluator};
    use crate::core::{
        NormalizedPattern, Pattern, StaticPredicateKind, Symbol, SymbolId,
    };
    use crate::execution::matching::program::contracts::ResolvedStaticExtraction;
    use crate::execution::matching::row_loop::compiled_program::SymbolExecutionPlan;
    use crate::execution::matching::row_loop::state::{
        SymbolEvaluationContext, WorkGovernor,
    };
    use crate::execution::matching::symbol_columns::MultiBatchBoolColumns;
    use crate::execution::matching::{
        ResolvedBoolColumn, SymbolColumn, build_test_executable,
        test_executable_symbol_programs_for_static, test_symbol_programs_for_automaton,
    };
    use crate::nfa::CompiledAutomaton;
    use datafusion::arrow::array::BooleanArray;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_expr::expressions::Literal;
    use datafusion::scalar::ScalarValue;
    use std::sync::Arc;

    #[test]
    fn reused_symbol_scratch_overwrites_owned_slots_and_reports_exact_work() {
        let pattern =
            NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named("A".to_string())));
        let compiled = Arc::new(
            CompiledAutomaton::compile(&pattern, &["A".to_string(), "B".to_string()])
                .unwrap(),
        );
        let a = SymbolId::try_new(1, compiled.num_symbols()).unwrap();
        let b = SymbolId::try_new(2, compiled.num_symbols()).unwrap();
        let extraction = |symbol_id, column, kind| ResolvedStaticExtraction {
            symbol_id,
            column: ResolvedBoolColumn::new_validated(column),
            kind,
            expr_display: String::new(),
        };
        let executable = build_test_executable(
            Arc::new(Schema::new(vec![
                Field::new("__mr_symbol_a", DataType::Boolean, false),
                Field::new("__mr_symbol_b", DataType::Boolean, false),
            ])),
            pattern,
            Arc::clone(&compiled),
            |input| {
                // A is encountered in both the physical and eager worklists.
                input.symbols.symbol_programs = test_symbol_programs_for_automaton(
                    &compiled,
                    &[(a, Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))))],
                    0,
                );
                input.symbols.static_extractions = vec![
                    extraction(a, 0, StaticPredicateKind::BooleanAnd),
                    extraction(b, 1, StaticPredicateKind::BooleanOr),
                ];
            },
        )
        .unwrap();
        let symbol_programs = executable.prepared.vm_program.symbol_programs();
        let execution_plan = SymbolExecutionPlan::try_new(
            &compiled,
            &[
                SymbolColumn {
                    id: a,
                    column: ResolvedBoolColumn::new_validated(0),
                },
                SymbolColumn {
                    id: b,
                    column: ResolvedBoolColumn::new_validated(1),
                },
            ],
            symbol_programs,
        )
        .unwrap();
        assert!(execution_plan.eager_incremental_ids().contains(&a));
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![
                vec![BooleanArray::from(vec![false, false])],
                vec![BooleanArray::from(vec![true, false])],
                vec![BooleanArray::from(vec![false, true])],
            ],
            vec![
                vec![BooleanArray::from(vec![false, true])],
                vec![BooleanArray::from(vec![true, false])],
            ],
            vec![Some(0), Some(1)],
            vec![2],
            vec![0],
        );
        let evaluator = SymbolEvaluator { symbol_programs };

        // Slot zero is outside the sealed execution plan and deliberately
        // retains stale sentinels. Every owned A/B precheck slot is rewritten
        // without a whole-prefix reset. Failed prechecks are omitted from both
        // the worklist and bitmap, including in match-aware execution.
        let mut symbols = SymbolEvaluationContext::new(
            compiled.num_symbols(),
            crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
        )
        .unwrap();
        symbols.pre_checks.copy_from_slice(&[false, true, false]);
        symbols.or_passes.copy_from_slice(&[true, false, true]);

        for (
            row,
            total_rows,
            has_virtual_row,
            expected_prechecks,
            expected_or,
            ids,
            bitmap,
        ) in [
            (
                0,
                2,
                false,
                [false, false, true],
                [true, false, true],
                vec![],
                0,
            ),
            (
                1,
                2,
                false,
                [false, true, true],
                [true, false, false],
                vec![b, a],
                (1_u64 << a.index()) | (1_u64 << b.index()),
            ),
            // Virtual and out-of-range rows leave scratch untouched.
            (
                2,
                3,
                true,
                [false, true, true],
                [true, false, false],
                vec![],
                0,
            ),
            (
                2,
                2,
                false,
                [false, true, true],
                [true, false, false],
                vec![],
                0,
            ),
        ] {
            let mut completed = 0;
            let observed_bitmap = evaluator
                .evaluate_row(
                    &execution_plan,
                    &provider,
                    row,
                    total_rows,
                    has_virtual_row,
                    &mut symbols,
                    &mut |units| {
                        completed += units;
                        Ok(())
                    },
                )
                .unwrap();

            assert_eq!(symbols.pre_checks, expected_prechecks);
            assert_eq!(symbols.or_passes, expected_or);
            assert_eq!(symbols.matched_ids, ids);
            assert_eq!(observed_bitmap, bitmap);
            assert_eq!(completed, if row < 2 { 5 } else { 0 });
        }

        // A is eager with a necessary AND guard. B has physical membership
        // and a leading OR shortcut. Give the view a nonzero physical origin.
        let rows = 20;
        let mut and = vec![Some(false); rows];
        and[1] = None;
        let mut or = vec![Some(true); rows];
        or[1] = None;
        let mut membership = vec![Some(true); rows];
        membership[17] = None;
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![
                vec![],
                vec![BooleanArray::from(vec![false; rows])],
                vec![BooleanArray::from(membership)],
            ],
            vec![vec![BooleanArray::from(and)], vec![BooleanArray::from(or)]],
            vec![Some(0), Some(1)],
            vec![rows],
            vec![0],
        );
        let view = MultiBatchBoolColumns::for_range(provider.backing(), 1, rows).unwrap();
        let mut cache = LaneRowMasks::default();
        let a_bit = 1 << a.index();
        let b_bit = 1 << b.index();
        for (row, eligible, or_passes, hit) in [
            (0, a_bit | b_bit, 0, false),
            (1, b_bit, b_bit, true),
            (0, a_bit | b_bit, 0, true),
            (16, 0, b_bit, false),
            (0, a_bit | b_bit, 0, false),
        ] {
            let mut work = 0;
            let masks = cache
                .evaluate(row, &execution_plan, symbol_programs, &view, &mut |n| {
                    work += n;
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                masks,
                LaneRow {
                    eligible,
                    or_passes
                }
            );
            assert_eq!(work == 1, hit, "row {row}, charged work {work}");
        }
    }

    #[test]
    fn prechecked_worklist_filters_wide_symbol_ids() {
        let symbol_names = (1..=65)
            .map(|index| format!("S{index}"))
            .collect::<Vec<_>>();
        let compiled = CompiledAutomaton::compile(
            &NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named(
                symbol_names[64].clone(),
            ))),
            &symbol_names,
        )
        .unwrap();
        let high_id = SymbolId::try_new(65, compiled.num_symbols()).unwrap();
        let precheck_column = ResolvedBoolColumn::new_validated(0);
        let symbol_programs = test_executable_symbol_programs_for_static(
            &compiled,
            &[ResolvedStaticExtraction {
                symbol_id: high_id,
                column: precheck_column,
                kind: StaticPredicateKind::BooleanAnd,
                expr_display: String::new(),
            }],
            false,
        );
        let execution_plan = SymbolExecutionPlan::try_new(
            &compiled,
            &[SymbolColumn {
                id: high_id,
                column: ResolvedBoolColumn::new_validated(0),
            }],
            &symbol_programs,
        )
        .unwrap();
        let mut physical_columns =
            vec![vec![BooleanArray::from(vec![false])]; compiled.num_symbols()];
        physical_columns[high_id.index()] = vec![BooleanArray::from(vec![true])];
        let provider = MultiBatchBoolColumns::with_offsets(
            physical_columns,
            vec![vec![BooleanArray::from(vec![false])]],
            vec![Some(0)],
            vec![1],
            vec![0],
        );
        let evaluator = SymbolEvaluator {
            symbol_programs: &symbol_programs,
        };
        let mut symbols = SymbolEvaluationContext::new(
            compiled.num_symbols(),
            crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
        )
        .unwrap();

        let bitmap = evaluator
            .evaluate_row(
                &execution_plan,
                &provider,
                0,
                1,
                false,
                &mut symbols,
                &mut |_| Ok(()),
            )
            .unwrap();

        assert!(symbols.matched_ids.is_empty());
        assert_eq!(bitmap, 0);
    }

    #[test]
    fn matched_symbol_collection_cancellation_stops_before_current_publication() {
        let symbol_names = (1..=256)
            .map(|index| format!("S{index}"))
            .collect::<Vec<_>>();
        let normalized_pattern = NormalizedPattern::Ast(Pattern::Symbol(Symbol::Named(
            symbol_names[0].clone(),
        )));
        let compiled = CompiledAutomaton::compile(&normalized_pattern, &symbol_names)
            .expect("wide symbol table should compile");
        let symbol_programs =
            test_executable_symbol_programs_for_static(&compiled, &[], false);
        let symbol_columns = (1..compiled.num_symbols())
            .map(|dense_index| SymbolColumn {
                id: SymbolId::try_new(dense_index, compiled.num_symbols()).unwrap(),
                column: ResolvedBoolColumn::new_validated(dense_index - 1),
            })
            .collect::<Vec<_>>();
        let execution_plan =
            SymbolExecutionPlan::try_new(&compiled, &symbol_columns, &symbol_programs)
                .unwrap();
        let evaluator = SymbolEvaluator {
            symbol_programs: &symbol_programs,
        };
        let num_symbols = compiled.num_symbols();
        let provider = MultiBatchBoolColumns::with_offsets(
            vec![vec![BooleanArray::from(vec![true])]; num_symbols],
            vec![],
            vec![],
            vec![1],
            vec![0],
        );
        let mut symbols = SymbolEvaluationContext::new(
            num_symbols,
            crate::execution::common::memory::new_unbounded_state_memory().new_empty(),
        )
        .unwrap();
        let initial_memory = symbols.memory.size();
        let mut governor = WorkGovernor::default();

        let error = evaluator
            .evaluate_row(
                &execution_plan,
                &provider,
                0,
                1,
                false,
                &mut symbols,
                &mut |units| governor.record_completed(units, || true),
            )
            .expect_err("matched-symbol scan must observe cancellation");

        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(governor.work_since_yield_for_test(), 256);
        assert_eq!(symbols.matched_ids.len(), 255);
        assert!(
            symbols.memory.size() > initial_memory,
            "worklist growth must stay charged"
        );
        assert!(
            symbols
                .matched_ids
                .iter()
                .enumerate()
                .all(|(offset, id)| id.index() == offset + 1)
        );
        assert_eq!(symbols.matched_seen[256], 0);

        let mut completed = 0;
        evaluator
            .evaluate_row(
                &execution_plan,
                &provider,
                0,
                1,
                false,
                &mut symbols,
                &mut |units| {
                    completed += units;
                    Ok(())
                },
            )
            .expect("retry must republish every physical match");
        assert_eq!(symbols.matched_ids.len(), num_symbols - 1);
        assert_eq!(completed, num_symbols - 1);
    }
}
