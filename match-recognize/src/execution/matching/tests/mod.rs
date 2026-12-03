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

//! Shared matcher test_cases and assertions; each child owns one execution contract.

mod collection_lifecycle;
mod end_anchor;
pub(crate) mod harness;
mod lane_matching;
mod lane_navigation;
mod lane_scan;
mod output_modes;
pub(crate) mod output_test_helper;
mod pattern_semantics;
pub(crate) mod predicate_test_helper;
mod preference_tests;
mod program_contracts;
mod scan_starts;
mod start_anchors;
mod static_extraction_tests;
pub(crate) mod static_test_support;
pub(crate) mod test_helper;
mod tests_navigation;

use crate::config::MatchRecognizeConfig;
use crate::core::MatchMetadataColumn;
use crate::core::vm::{
    AggregateLayout, AggregateValueSource, RegisterLayout, RegisterWriter, SlotInfo,
    VmTier,
};
use crate::core::{
    AfterMatchSkip, EmptyMatchesMode, MatchRecognizeOutputSpec, NormalizedPattern,
    Pattern, RepetitionQuantifier, RowsPerMatch, StaticPredicateKind, Symbol,
    SymbolEvalMode, SymbolId,
};
use crate::execution::common::progress::ComputeStep as MrComputeStep;
use crate::execution::matching::PatternMatcher;
use crate::execution::matching::program::contracts::{
    ExecutableMatchProgramInput, PhysicalHybridGuardExpr, ResolvedStaticExtraction,
    SymbolProgramTable, UserSymbolProgram,
};
use crate::execution::matching::static_test_support::{
    CountingBoolExpr, TEST_OUTPUT_METADATA,
};
use crate::execution::matching::{
    CollectionTestDriver, ExecutableMatchProgram, ExecutableSymbolProgram,
    ResolvedAfterMatchSkip, ResolvedBoolColumn, RowOutputHarness, ScanContext,
    add_count_register, add_count_register_at, build_test_matcher,
    deterministic_test_config, test_executable_input,
    test_executable_symbol_programs_for_static, test_output_program, test_symbol_columns,
    test_symbol_programs_for_automaton, test_symbol_programs_with_vm_for_automaton,
    test_user_symbol_program,
};
use crate::nfa::{CompactPathShape, CompiledAutomaton};
use crate::planning::SymbolRelationships;
use crate::planning::predicate::VmScalarType;
use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray, UInt32Array,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::PhysicalExpr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn compact_symbol_programs(compiled: &CompiledAutomaton) -> SymbolProgramTable {
    test_symbol_programs_with_vm_for_automaton(
        compiled,
        &[],
        &[],
        vec![Vec::new(); compiled.num_symbols().saturating_sub(1)],
        RegisterLayout::empty_compact(0),
    )
}

fn sym(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.into()))
}

fn rep(pattern: Pattern, quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Repetition(Box::new(pattern), quantifier)
}

fn concat(parts: Vec<Pattern>) -> Pattern {
    Pattern::Concat(parts)
}

fn alt(parts: Vec<Pattern>) -> Pattern {
    Pattern::Alternation(parts)
}

fn metadata_output(
    batch: &RecordBatch,
    compiled: &CompiledAutomaton,
    rows_per_match: RowsPerMatch,
) -> RowOutputHarness {
    test_output_program(
        batch,
        compiled,
        TEST_OUTPUT_METADATA.to_vec(),
        rows_per_match,
    )
}

fn compile_test_pattern(pattern: Pattern, symbols: &[&str]) -> Arc<CompiledAutomaton> {
    let pattern = NormalizedPattern::Ast(pattern);
    let symbols = symbols
        .iter()
        .map(|symbol| (*symbol).into())
        .collect::<Vec<_>>();
    Arc::new(CompiledAutomaton::compile(&pattern, &symbols).unwrap())
}

fn single_a_normalized_pattern() -> NormalizedPattern {
    NormalizedPattern::Ast(sym("A"))
}

fn compile_single_a_pattern() -> Arc<CompiledAutomaton> {
    compile_test_pattern(sym("A"), &["A"])
}

fn test_matcher_with_skip_target(
    batch: &RecordBatch,
    normalized_pattern: NormalizedPattern,
    compiled: Arc<CompiledAutomaton>,
    after_match_skip: &AfterMatchSkip,
    target: Option<SymbolId>,
    rows_per_match: RowsPerMatch,
    config: &MatchRecognizeConfig,
) -> PatternMatcher {
    let skip = ResolvedAfterMatchSkip::try_new(after_match_skip, target).unwrap();
    build_test_matcher(
        batch.schema(),
        normalized_pattern,
        compiled,
        config,
        |input| {
            input.after_match_skip = skip;
            input.set_rows_per_match(rows_per_match);
        },
    )
    .unwrap()
}

fn run_pattern_to_batch(
    batch: &RecordBatch,
    pattern: Pattern,
    symbols: &[&str],
    after_skip: AfterMatchSkip,
    after_skip_target: Option<SymbolId>,
    rows_per_match: RowsPerMatch,
) -> RecordBatch {
    let normalized_pattern = NormalizedPattern::Ast(pattern.clone());
    let compiled = compile_test_pattern(pattern, symbols);
    let mut matcher = test_matcher_with_skip_target(
        batch,
        normalized_pattern,
        compiled,
        &after_skip,
        after_skip_target,
        rows_per_match,
        &MatchRecognizeConfig::default(),
    );
    run_matcher_to_batch(&mut matcher, batch)
}

fn assert_selected_path_counts(
    metrics: &crate::execution::metrics::PatternMetrics,
    expected: usize,
) {
    assert_eq!(metrics.output_materializations.value(), expected);
}

fn column_index(batch: &RecordBatch, name: &str) -> usize {
    batch
        .schema()
        .index_of(name)
        .unwrap_or_else(|_| panic!("expected column {name} in {:?}", batch.schema()))
}

#[track_caller]
fn array_at<T: Array + 'static>(batch: &RecordBatch, index: usize) -> &T {
    batch.column(index).as_any().downcast_ref::<T>().unwrap()
}

#[track_caller]
fn output_array<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
    array_at(batch, column_index(batch, name))
}

fn u32_values(batch: &RecordBatch, column_name: &str) -> Vec<u32> {
    let values = output_array::<UInt32Array>(batch, column_name);
    assert_eq!(
        values.null_count(),
        0,
        "unexpected NULL in output {column_name}"
    );
    (0..values.len()).map(|row| values.value(row)).collect()
}

pub(super) fn i64_values(batch: &RecordBatch, column_name: &str) -> Vec<i64> {
    let values = output_array::<Int64Array>(batch, column_name);
    assert_eq!(
        values.null_count(),
        0,
        "unexpected NULL in output {column_name}"
    );
    (0..values.len()).map(|row| values.value(row)).collect()
}

fn assert_match_rows(
    batch: &RecordBatch,
    ids: &[u32],
    match_numbers: &[i64],
    sequence_numbers: &[i64],
    classifier: Option<&str>,
) {
    assert_eq!(u32_values(batch, "id"), ids);
    assert_eq!(
        i64_values(batch, MatchMetadataColumn::MatchNumber.as_ref()),
        match_numbers
    );
    assert_eq!(
        i64_values(batch, MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        sequence_numbers
    );
    if let Some(expected) = classifier {
        let values =
            output_array::<StringArray>(batch, MatchMetadataColumn::Classifier.as_ref());
        assert!(
            (0..values.len())
                .all(|row| !values.is_null(row) && values.value(row) == expected)
        );
    }
}

fn assert_single_empty_match_metadata(out: &RecordBatch) {
    assert_eq!(out.num_rows(), 1);

    let ids = output_array::<UInt32Array>(out, "id");
    assert!(ids.is_null(0));

    let classifiers =
        output_array::<StringArray>(out, MatchMetadataColumn::Classifier.as_ref());
    assert!(classifiers.is_null(0));
    assert_eq!(
        i64_values(out, MatchMetadataColumn::MatchNumber.as_ref()),
        vec![1]
    );
    assert_eq!(
        i64_values(out, MatchMetadataColumn::MatchSequenceNumber.as_ref()),
        vec![1]
    );
}

fn matcher_for_pattern(
    batch: &RecordBatch,
    pattern: Pattern,
    symbols: &[&str],
    skip: &AfterMatchSkip,
    rows_per_match: RowsPerMatch,
) -> PatternMatcher {
    let compiled = compile_test_pattern(pattern.clone(), symbols);
    test_matcher_with_skip_target(
        batch,
        NormalizedPattern::Ast(pattern),
        compiled,
        skip,
        None,
        rows_per_match,
        &MatchRecognizeConfig::default(),
    )
}

/// Helper that executes the matcher over the entire `batch` and returns the
/// materialised output `RecordBatch` using the streaming API.
fn run_matcher_to_batches(
    matcher: &mut PatternMatcher,
    batch: &RecordBatch,
) -> Vec<RecordBatch> {
    let metadata: Vec<MatchMetadataColumn> = MatchMetadataColumn::all()
        .iter()
        .filter(|&&c| c != MatchMetadataColumn::PathId)
        .cloned()
        .collect();
    let output = test_output_program(
        batch,
        matcher.automaton(),
        metadata,
        matcher.program.rows_per_match().clone(),
    );
    let mut driver = CollectionTestDriver::try_new_with_matcher(
        batch.clone(),
        batch.num_rows() + 1,
        output,
        matcher,
    )
    .unwrap();
    driver
        .step(crate::config::YieldPolicy::Disabled, None)
        .unwrap();
    driver.flush_output(batch.num_rows(), true, None).unwrap();
    driver.pending_output.into()
}

fn run_matcher_to_batch(
    matcher: &mut PatternMatcher,
    batch: &RecordBatch,
) -> RecordBatch {
    let batches = run_matcher_to_batches(matcher, batch);
    assert!(!batches.is_empty(), "matcher produced no output");
    datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
}

/// Helper to build a `RecordBatch` containing a mandatory `id` column and
/// any number of Boolean symbol columns. Symbol columns are created with
/// the required `__mr_symbol_` prefix so the `PatternMatcher` can resolve
/// them automatically.
fn make_batch(id_values: &[u32], symbols: &[(&str, Vec<bool>)]) -> RecordBatch {
    let mut fields = vec![Field::new("id", DataType::UInt32, false)];
    let mut columns: Vec<ArrayRef> =
        vec![Arc::new(UInt32Array::from(id_values.to_vec())) as ArrayRef];

    for (name, values) in symbols {
        let field_name = format!("__mr_symbol_{}", name.to_ascii_lowercase());
        fields.push(Field::new(&field_name, DataType::Boolean, false));
        columns.push(Arc::new(BooleanArray::from(values.clone())) as ArrayRef);
    }

    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, columns).expect("failed to build batch")
}

#[track_caller]
fn finish_local_collection(
    driver: &mut CollectionTestDriver,
    budget: usize,
    max_steps: usize,
) -> usize {
    let policy = crate::config::YieldPolicy::from_test_budget(budget);
    let mut yields = 0;
    for _ in 0..max_steps {
        match driver.step(policy, None).unwrap() {
            MrComputeStep::Complete => return yields,
            MrComputeStep::Yield => {
                yields += 1;
                driver.assert_bound_head();
            }
        }
    }
    panic!(
        "local collection did not complete within {max_steps} steps at budget {budget}"
    );
}

fn run_partitioned_matcher_to_batches(
    matcher: &mut PatternMatcher,
    batch: &RecordBatch,
    budget: usize,
) -> (
    Vec<RecordBatch>,
    crate::execution::metrics::PatternMetrics,
    bool,
    u64,
    bool,
) {
    let output = metadata_output(
        batch,
        matcher.automaton(),
        matcher.program.rows_per_match().clone(),
    );
    let mut driver = CollectionTestDriver::try_new_with_matcher(
        batch.clone(),
        batch.num_rows().saturating_mul(batch.num_rows()).max(1),
        output,
        matcher,
    )
    .unwrap();
    driver.enable_matcher_metrics();
    let partition_key = super::owned_partition_key(vec![
        datafusion::scalar::ScalarValue::Utf8(Some("wide-partition-key".repeat(8))),
        datafusion::scalar::ScalarValue::Decimal128(Some(12_345), 20, 4),
    ]);
    driver
        .configure_initial_partition_key(Some(partition_key.clone()))
        .unwrap();
    let mut saw_yield = false;
    let mut saw_continuation = false;
    let mut complete = false;
    let yield_policy = crate::config::YieldPolicy::from_test_budget(budget);

    for _ in 0..10_000 {
        let progress = driver.step(yield_policy, None).unwrap();
        let scan = driver
            .scratch
            .as_ref()
            .expect("partitioned matcher must retain its scan context");
        assert!(Arc::ptr_eq(
            scan.partition.logical().unwrap().key.canonical().unwrap(),
            &partition_key
        ));
        if let Some(continuation_key) = scan.continuation_partition_key_for_test() {
            saw_continuation = true;
            assert!(Arc::ptr_eq(continuation_key, &partition_key));
        }

        match progress {
            crate::execution::common::progress::ComputeStep::Complete => {
                complete = true;
                break;
            }
            crate::execution::common::progress::ComputeStep::Yield => {
                saw_yield = true;
                driver.assert_bound_head();
            }
        }
    }
    assert!(
        complete,
        "partitioned matcher did not complete within the resume limit for budget {budget}"
    );
    let progress_epoch = driver
        .scratch
        .as_ref()
        .expect("completed partitioned matcher must retain its scan context")
        .scan_state
        .governor
        .progress_epoch_for_observation();

    driver.flush_output(batch.num_rows(), true, None).unwrap();
    (
        driver.pending_output.into(),
        driver.metrics,
        saw_yield,
        progress_epoch,
        saw_continuation,
    )
}

fn run_partitioned_matcher_to_batch(
    matcher: &mut PatternMatcher,
    batch: &RecordBatch,
    budget: usize,
) -> (
    RecordBatch,
    crate::execution::metrics::PatternMetrics,
    bool,
    u64,
    bool,
) {
    let (batches, metrics, saw_yield, progress_epoch, saw_continuation) =
        run_partitioned_matcher_to_batches(matcher, batch, budget);
    assert!(!batches.is_empty(), "matcher produced no output");
    let output =
        datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches)
            .unwrap();
    (output, metrics, saw_yield, progress_epoch, saw_continuation)
}

fn permute_pattern(symbols: &[&str]) -> Pattern {
    Pattern::Permute(
        symbols
            .iter()
            .map(|symbol| Symbol::Named((*symbol).into()))
            .collect(),
    )
}
