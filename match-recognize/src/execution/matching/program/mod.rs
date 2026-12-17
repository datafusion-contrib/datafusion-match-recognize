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

//! Sealed stateful matching program and its checked predicate bindings.

pub(crate) mod contracts;
pub(crate) mod validated_vm;

use std::sync::Arc;

use crate::core::{
    MatchRecognizeOutputSpec, NavigationOffset, NormalizedPattern, RowsPerMatch,
    SymbolEvalMode, SymbolId,
};
use crate::nfa::CompiledAutomaton;
use crate::planning::SymbolRelationships;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::physical_plan::PhysicalExpr;

pub(super) mod build;
use super::row_loop::lane_scan::LaneRejection;
use super::{
    AggregateHotTables, ExecutableOutputPlan, ExecutablePatternVariant,
    ExecutableSymbolProgram, ExecutableUserSymbolProgram, ResolvedAfterMatchSkip,
    SymbolTable,
};
use crate::execution::classification::OffsetColumns;
use crate::execution::classification::{MatchAwareClassification, PackedAnchors};
use crate::execution::deferred::DeferredEvaluatorFactory;
use crate::execution::deferred::DeferredHistoryProjection;
use crate::execution::identity::MatchProgramId;
use crate::execution::physical::virtual_input::VirtualInputMapping;
use build::ProgramBuilder;
#[cfg(feature = "proto")]
use contracts::SymbolProgramTable;
use contracts::{
    AggregateProgram, ExecutableMatchProgramInput, ResolvedStaticExtraction,
};
use validated_vm::{RuntimeVmLayout, ValidatedVmProgram};

/// Immutable, validated program shared by the physical node and every stream.
///
/// Physical planning seals the base [`ExecutablePatternVariant`] once. Each
/// stream applies its execution-time configuration to the shared graph tables
/// and creates mutable matcher services.
#[derive(Clone)]
pub(crate) struct ExecutableMatchProgram {
    pub(crate) virtual_input: Option<Arc<VirtualInputMapping>>,
    pub(crate) offset_columns: Option<Arc<OffsetColumns>>,
    pub(crate) pre_sort_filter:
        Option<Arc<dyn datafusion_hash_grouped_order::PartitionMaskExtractor>>,
    pub(crate) classification: Option<Arc<MatchAwareClassification>>,
    pub(crate) packed_anchors: Option<Arc<PackedAnchors>>,
    pub(crate) can_skip_candidate_evaluation: bool,
    pub(crate) non_overlapping_starts: bool,
    program_id: MatchProgramId,
    pub(crate) input_schema: SchemaRef,
    pub(super) aggregate_programs: Arc<[AggregateProgram]>,
    pub(super) deferred_evaluator_factory: Option<Arc<DeferredEvaluatorFactory>>,
    pub(super) base_variant: Arc<ExecutablePatternVariant>,
    pub(super) prepared: Arc<PreparedMatcherProgram>,
    #[cfg(feature = "proto")]
    symbol_programs: Arc<SymbolProgramTable>,
}

impl std::fmt::Debug for ExecutableMatchProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecutableMatchProgram")
            .field("symbols", &self.prepared.vm_program.symbol_programs().len())
            .field("aggregates", &self.aggregate_programs.len())
            .field("output_schema", self.output_plan().schema())
            .finish()
    }
}

impl ExecutableMatchProgram {
    pub(crate) fn rows_per_match(&self) -> &RowsPerMatch {
        self.output_plan().rows_per_match()
    }

    pub(crate) fn with_synthetic_row_filter(&self, rows: RowsPerMatch) -> Result<Self> {
        self.with_filtered_output(
            Arc::clone(self.output_plan()).with_synthetic_row_filter(rows)?,
        )
    }

    pub(crate) fn with_extended_input_schema(&self, schema: &SchemaRef) -> Result<Self> {
        let mut cloned = self.clone_with_fresh_identity()?;
        cloned.input_schema = Arc::clone(schema);
        Ok(cloned)
    }

    /// True when every user symbol is a purely static, infallible, non-volatile
    /// row predicate with no candidate state, aggregates, or deferred history.
    /// Guards against `bind.rs` setting `can_skip_candidate_evaluation` for
    /// infallible stateful `MatchAware` queries (e.g., `COUNT(A.*) <= 2`).
    pub(crate) fn is_purely_static_skippable(&self) -> bool {
        self.can_skip_candidate_evaluation
            && self.aggregate_programs.is_empty()
            && self.deferred_evaluator_factory.is_none()
            && !self.prepared.has_deferred_history_operations
            && self
                .user_symbol_programs()
                .all(|p| p.evaluator().mode() == SymbolEvalMode::Static)
    }

    /// True when a mandatory-`^` single-start pattern without `$` can advance
    /// its floor past its sole start without re-reading earlier input rows.
    pub(crate) fn is_mandatory_start_anchor_prunable(&self) -> bool {
        self.is_purely_static_skippable()
            && self
                .compiled_automaton()
                .has_mandatory_start_anchor_prefix()
            && !self.compiled_automaton().has_end_anchor()
    }

    pub(crate) fn is_infallible_never(&self) -> bool {
        matches!(self.normalized_pattern(), NormalizedPattern::Never)
            && self.can_skip_candidate_evaluation
            && self.offset_columns.is_none()
            && self
                .classification
                .as_ref()
                .is_none_or(|c| !c.needs_neighbors())
    }

    pub(crate) fn emits_ordered_unmatched(&self) -> bool {
        matches!(
            self.rows_per_match(),
            RowsPerMatch::AllRows(crate::core::EmptyMatchesMode::WithUnmatched)
        ) && matches!(self.after_match_skip(), ResolvedAfterMatchSkip::PastLastRow)
            && !self.output_plan().stream().emits_navigation_buffer_rows()
    }

    pub(crate) fn stream_requirements(&self) -> StreamRequirements {
        StreamRequirements {
            independent_candidate_starts: self.match_aware_symbols().is_empty()
                && !self.has_global_match_number_predicate(),
            needs_complete_partition: self.has_deferred_history_operations(),
        }
    }

    /// Grouped input can avoid gathering unused columns (such as `ORDER BY`
    /// columns not referenced by classification, predicates, aggregates,
    /// offsets, or measures). Derived fields are supplied after ordering; their
    /// raw operands must remain available.
    pub(crate) fn referenced_input_columns(&self, width: usize) -> Vec<bool> {
        if self.deferred_evaluator_factory.is_some()
            || self.prepared.has_deferred_history_operations
        {
            return vec![true; width];
        }
        let mut needed = vec![false; width];
        self.output_plan()
            .mark_referenced_input_columns(&mut needed);
        if self.is_infallible_never() {
            return needed;
        }
        let mut derived = std::collections::HashSet::new();
        if let Some(c) = &self.classification {
            c.classifier.mark_referenced_input_columns(&mut needed);
            for d in &c.demanded {
                d.classifier.mark_referenced_input_columns(&mut needed);
                derived.insert(d.output);
            }
            for p in &c.predicates {
                if let crate::execution::classification::PredicateValidity::Column(col) =
                    p.validity
                    && let Some(slot) = needed.get_mut(col)
                {
                    *slot = true;
                }
                if !p.passthrough {
                    derived.insert(p.output);
                }
            }
            if let Some(lane) = c.lane_column {
                derived.insert(lane);
            }
        }
        let mut mark = |idx: usize| {
            if let Some(slot) = needed.get_mut(idx) {
                *slot = true;
            }
        };
        if let Some(offsets) = &self.offset_columns {
            for &(out_col, ref neighbor) in &offsets.columns {
                mark(neighbor.column);
                derived.insert(out_col);
            }
        }
        for symbol in self.base_variant().active_symbol_columns().columns() {
            if !derived.contains(&symbol.column.index()) {
                mark(symbol.column.index());
            }
        }
        self.vm_program().visit_bound_input_columns(|col| {
            if !derived.contains(&col) {
                mark(col);
            }
        });
        for col in &self.vm_program().row_bindings().static_predicate_columns {
            if !derived.contains(&col.index()) {
                mark(col.index());
            }
        }
        let managed_outputs: std::collections::HashSet<_> = self
            .aggregate_programs
            .iter()
            .map(|a| a.column().index())
            .collect();
        let mark_expr = |expr: &Arc<dyn PhysicalExpr>, mark: &mut dyn FnMut(usize)| {
            for col in datafusion::physical_expr::utils::collect_columns(expr) {
                let idx = col.index();
                if !derived.contains(&idx) && !managed_outputs.contains(&idx) {
                    mark(idx);
                }
            }
        };
        for agg in self.aggregate_programs.iter() {
            for expr in agg.input_expressions() {
                mark_expr(expr, &mut mark);
            }
        }
        for user in self.user_symbol_programs() {
            if let Some(expr) = user.evaluator().source_expr() {
                mark_expr(expr, &mut mark);
            }
        }
        needed
    }

    /// Validate every input and schema reference, then build the immutable
    /// program used by matcher execution.
    pub(crate) fn try_new(input: ExecutableMatchProgramInput) -> Result<Self> {
        let ExecutableMatchProgramInput {
            input_schema,
            normalized_pattern,
            max_define_lookahead_rows,
            has_deferred_history_operations,
            symbols,
            aggregate_programs,
            output,
            after_match_skip,
            deferred_evaluator_factory,
        } = input;
        let aggregate_programs: Arc<[AggregateProgram]> = aggregate_programs.into();
        #[cfg(feature = "proto")]
        let symbol_programs = Arc::new(symbols.symbol_programs.clone());

        let prepared = ProgramBuilder::build(
            input_schema.as_ref(),
            aggregate_programs.as_ref(),
            normalized_pattern,
            max_define_lookahead_rows,
            has_deferred_history_operations,
            Arc::clone(&output),
            symbols,
            after_match_skip,
        )?;
        let base_variant = ExecutablePatternVariant::try_new(
            &prepared,
            prepared.normalized_pattern(),
            Arc::clone(&prepared.automaton),
            Arc::clone(&prepared.symbol_table),
            false,
            true,
        )?;

        let can_skip_candidate_evaluation = aggregate_programs.is_empty()
            && deferred_evaluator_factory.is_none()
            && !prepared.has_deferred_history_operations
            && prepared
                .vm_program
                .symbol_programs()
                .iter()
                .filter_map(ExecutableSymbolProgram::user)
                .all(|program| program.evaluator().mode() == SymbolEvalMode::Static);

        let non_overlapping_starts = can_skip_candidate_evaluation
            && matches!(
                prepared.after_match_skip(),
                ResolvedAfterMatchSkip::PastLastRow
            )
            && prepared
                .automaton
                .max_match_rows()
                .is_some_and(|rows| rows > 1)
            && super::graph::non_overlap::proves_non_overlapping_starts(
                &prepared.automaton,
                &prepared.relationships,
            )?;
        Ok(Self {
            non_overlapping_starts,
            virtual_input: None,
            offset_columns: None,
            pre_sort_filter: None,
            classification: None,
            packed_anchors: None,
            can_skip_candidate_evaluation,
            program_id: MatchProgramId::try_allocate()?,
            input_schema,
            aggregate_programs,
            deferred_evaluator_factory,
            base_variant,
            prepared: Arc::new(prepared),
            #[cfg(feature = "proto")]
            symbol_programs,
        })
    }

    pub(crate) fn compiled_automaton(&self) -> &Arc<CompiledAutomaton> {
        &self.prepared.automaton
    }

    pub(crate) fn normalized_pattern(&self) -> &NormalizedPattern {
        self.prepared.normalized_pattern()
    }

    pub(crate) fn after_match_skip(&self) -> &ResolvedAfterMatchSkip {
        self.prepared.after_match_skip()
    }

    pub(crate) fn match_aware_symbols(&self) -> &[SymbolId] {
        self.prepared.match_aware_symbols()
    }

    #[cfg(test)]
    pub(crate) fn has_lookahead_defines(&self) -> bool {
        self.prepared.has_lookahead_defines()
    }

    #[cfg(test)]
    pub(crate) fn max_define_lookahead_rows(&self) -> NavigationOffset {
        self.prepared.max_define_lookahead_rows
    }

    pub(crate) fn has_deferred_history_operations(&self) -> bool {
        self.prepared.has_deferred_history_operations
    }

    pub(crate) fn has_global_match_number_predicate(&self) -> bool {
        self.prepared.has_global_match_number_predicate
    }

    pub(crate) const fn program_id(&self) -> MatchProgramId {
        self.program_id
    }

    pub(crate) fn output_schema(&self) -> &SchemaRef {
        self.output_plan().schema()
    }

    pub(crate) fn output_spec(&self) -> &MatchRecognizeOutputSpec {
        self.output_plan().spec()
    }

    pub(crate) fn output_plan(&self) -> &Arc<ExecutableOutputPlan> {
        self.prepared.output_plan()
    }

    /// Give a physical input owner its own identity while sharing sealed bindings.
    pub(crate) fn clone_with_fresh_identity(&self) -> Result<Self> {
        let mut cloned = self.clone();
        cloned.program_id = MatchProgramId::try_allocate()?;
        Ok(cloned)
    }

    pub(crate) fn with_filtered_output(
        &self,
        output: Arc<ExecutableOutputPlan>,
    ) -> Result<Self> {
        let mut cloned = self.clone_with_fresh_identity()?;
        Arc::make_mut(&mut cloned.prepared).output = output;
        Ok(cloned)
    }

    /// Clone this sealed program with additional planner-owned input columns
    /// carried through the match output (e.g., hidden `PARTITION BY` keys and
    /// `HALO_CHUNK_ID` for parallel keyed Halo finalization).
    pub(crate) fn with_appended_passthroughs(
        &self,
        input_schema: &SchemaRef,
        input_indices: &[usize],
    ) -> Result<Self> {
        let output = self.output_plan().with_appended_passthroughs(
            input_schema.as_ref(),
            input_indices,
            self.compiled_automaton().as_ref(),
        )?;

        let mut cloned = self.with_filtered_output(output)?;
        cloned.input_schema = Arc::clone(input_schema);
        Ok(cloned)
    }

    pub(crate) fn aggregate_programs(&self) -> &[AggregateProgram] {
        &self.aggregate_programs
    }

    pub(crate) fn base_variant(&self) -> &Arc<ExecutablePatternVariant> {
        &self.base_variant
    }

    pub(crate) fn static_extractions(&self) -> &[ResolvedStaticExtraction] {
        &self.prepared.static_extractions
    }

    pub(crate) fn history_input_ordinals(&self) -> &[usize] {
        self.deferred_evaluator_factory
            .as_ref()
            .map_or(&[], |f| f.input_ordinals())
    }

    pub(crate) fn has_deferred_evaluator_factory(&self) -> bool {
        self.deferred_evaluator_factory.is_some()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn deferred_evaluator_factory(
        &self,
    ) -> Option<&Arc<DeferredEvaluatorFactory>> {
        self.deferred_evaluator_factory.as_ref()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn symbol_programs(&self) -> &SymbolProgramTable {
        self.symbol_programs.as_ref()
    }

    #[cfg(feature = "proto")]
    pub(crate) fn prepared(&self) -> &PreparedMatcherProgram {
        self.prepared.as_ref()
    }

    /// Return every physical-expression root evaluated by the matcher runtime.
    ///
    /// Runtime partition-key expressions belong to the physical-plan layout
    /// and are appended by `MatchRecognizePatternExec`.
    pub(crate) fn physical_expr_roots(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        let mut roots = Vec::new();
        for program in self.user_symbol_programs() {
            program.evaluator().append_physical_expr_roots(&mut roots);
        }
        for aggregate in self.aggregate_programs() {
            roots.extend_from_slice(aggregate.input_expressions());
        }
        if let Some(factory) = &self.deferred_evaluator_factory {
            roots.extend(factory.physical_expr_roots());
        }
        roots
    }

    #[cfg(test)]
    pub(crate) fn symbol_eval_modes(&self) -> Vec<SymbolEvalMode> {
        self.prepared
            .vm_program
            .symbol_programs()
            .iter()
            .map(|program| {
                program
                    .user()
                    .map_or(SymbolEvalMode::Static, |user| user.evaluator().mode())
            })
            .collect()
    }

    pub(crate) fn user_symbol_programs(
        &self,
    ) -> impl Iterator<Item = &ExecutableUserSymbolProgram> {
        self.prepared
            .vm_program
            .symbol_programs()
            .iter()
            .filter_map(ExecutableSymbolProgram::user)
    }

    pub(crate) fn runtime_vm_layout(&self) -> &RuntimeVmLayout {
        self.prepared.vm_program.runtime_layout()
    }

    pub(crate) fn vm_program(&self) -> &ValidatedVmProgram {
        &self.prepared.vm_program
    }

    pub(crate) fn explain_lane_rejection(&self) -> Option<LaneRejection> {
        self.base_variant.lane_outcome().rejection()
    }
}

/// Stable, validated inputs for sealing base and runtime-pruned executable variants.
#[derive(Clone)]
pub(crate) struct PreparedMatcherProgram {
    pub(crate) automaton: Arc<CompiledAutomaton>,
    pub(crate) normalized_pattern: Arc<NormalizedPattern>,
    pub(crate) output: Arc<ExecutableOutputPlan>,
    pub(crate) after_match_skip: ResolvedAfterMatchSkip,
    pub(crate) match_aware_symbols: Arc<[SymbolId]>,
    pub(crate) match_aware_bitmap: u64,
    pub(crate) max_define_lookahead_rows: NavigationOffset,
    pub(crate) has_deferred_history_operations: bool,
    pub(crate) has_symbol_qualified_aggregates: bool,
    pub(crate) has_classifier_aggregates: bool,
    pub(crate) has_unqualified_aggregates: bool,
    pub(crate) has_volatile_managed_accumulators: bool,
    pub(crate) symbol_table: Arc<SymbolTable>,
    pub(crate) symbol_name_arrays: Arc<[Option<datafusion::arrow::array::ArrayRef>]>,
    pub(crate) vm_program: ValidatedVmProgram,
    pub(crate) has_global_match_number_predicate: bool,
    pub(crate) aggregate_symbols_bitmap: u64,
    // None means no Deferred evaluator reads path labels or exclusions. Wide
    // symbol domains retain conservative reachability for IDs outside the bitmap.
    pub(crate) path_sensitive_deferred_symbols: Option<u64>,
    pub(crate) deferred_history: DeferredHistoryProjection,
    pub(crate) aggregate_hot_tables: AggregateHotTables,
    pub(crate) relationships: SymbolRelationships,
    pub(crate) static_extractions: Vec<ResolvedStaticExtraction>,
}

impl PreparedMatcherProgram {
    #[inline]
    pub(crate) fn normalized_pattern(&self) -> &NormalizedPattern {
        self.normalized_pattern.as_ref()
    }

    #[inline]
    pub(crate) fn output_plan(&self) -> &Arc<ExecutableOutputPlan> {
        &self.output
    }

    #[inline]
    pub(crate) fn rows_per_match(&self) -> &RowsPerMatch {
        self.output.rows_per_match()
    }

    #[inline]
    pub(crate) fn after_match_skip(&self) -> &ResolvedAfterMatchSkip {
        &self.after_match_skip
    }

    #[inline]
    pub(crate) fn match_aware_symbols(&self) -> &[SymbolId] {
        &self.match_aware_symbols
    }

    #[inline]
    pub(crate) const fn has_lookahead_defines(&self) -> bool {
        !self.max_define_lookahead_rows.is_zero()
    }

    #[inline]
    pub(crate) const fn has_path_dependent_aggregates(&self) -> bool {
        self.has_symbol_qualified_aggregates || self.has_classifier_aggregates
    }

    /// True when output and skip rules only need match extent (no per-row symbol history).
    pub(crate) fn is_extent_only_output(&self) -> bool {
        use crate::execution::matching::{
            ExecutableOutputFinalizer::DirectCounts, ResolvedAfterMatchSkip as Skip,
        };
        use crate::planning::logical::MetadataEndpoint::Classifier;
        let s = self.output.stream();
        matches!(self.after_match_skip, Skip::PastLastRow | Skip::ToNextRow)
            && matches!(self.output.rows_per_match(), RowsPerMatch::OneRow)
            && !s.emits_navigation_buffer_rows()
            && s.navigation_offsets().is_zero()
            && !(s.has_classifier() || s.has_sequence_number() || s.has_excluded())
            && s.classifier_bitset_symbol_ids().is_empty()
            && matches!(
                self.output.finalizer(),
                DirectCounts { summaries } if summaries.iter().all(|x| {
                    x.symbol_id().is_none() && !matches!(x.metadata(), Some(Classifier { .. }))
                })
            )
    }
}

/// Execution facts consumed by buffering, ordering, and Halo policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamRequirements {
    pub(crate) independent_candidate_starts: bool,
    pub(crate) needs_complete_partition: bool,
}
