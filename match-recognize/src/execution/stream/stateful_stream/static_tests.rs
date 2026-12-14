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
use crate::config::MatchRecognizeConfig;
use crate::core::NormalizedPattern;
use crate::core::{
    EmptyMatchesMode, MatchMetadataColumn, MatchRecognizeOutputSpec, Pattern,
    RowsPerMatch, Symbol, SymbolId,
};
use crate::execution::matching::{
    ExecutableMatchProgram, ExecutableOutputPlan, ResolvedAfterMatchSkip,
    ResolvedBoolColumn, SymbolColumn, static_test_program, test_executable_input,
    test_symbol_programs_for_automaton,
};
use crate::execution::physical::PartitionRetention;
use crate::execution::stream::MatchInput;
use crate::nfa::CompiledAutomaton;
use crate::planning::SymbolRelationships;
use datafusion::arrow::array::{ArrayRef, BooleanArray, Int32Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_plan::PhysicalExpr;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::TryStreamExt;

fn build_static_tail_program(
    predicate: Arc<dyn PhysicalExpr>,
) -> Result<(Arc<Schema>, ExecutableMatchProgram)> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("v", DataType::Int32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
        Field::new("__mr_symbol_b", DataType::Boolean, false),
    ]));
    let pattern = Pattern::Concat(vec![
        Pattern::Symbol(Symbol::Named("A".into())),
        Pattern::Symbol(Symbol::Named("B".into())),
    ]);
    let normalized = NormalizedPattern::Ast(pattern);
    let automaton = Arc::new(CompiledAutomaton::compile(
        &normalized,
        &["A".into(), "B".into()],
    )?);
    assert_eq!(automaton.min_match_rows(), 2);
    let sym_a = SymbolId::try_new(1, automaton.num_symbols()).unwrap();
    let sym_b = SymbolId::try_new(2, automaton.num_symbols()).unwrap();
    let output = ExecutableOutputPlan::try_rows(
        schema.as_ref(),
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![MatchMetadataColumn::MatchNumber],
            vec![],
        ),
        Arc::from([]),
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        automaton.as_ref(),
    )?;
    let mut input = test_executable_input(
        Arc::clone(&schema),
        normalized,
        Arc::clone(&automaton),
        vec![],
        ResolvedAfterMatchSkip::PastLastRow,
    );
    input.output = output;
    let predicate_b = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("v", 0)),
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::Int32(Some(100)))),
    )) as Arc<dyn PhysicalExpr>;
    input.symbols.symbol_programs = test_symbol_programs_for_automaton(
        &automaton,
        &[(sym_a, predicate), (sym_b, predicate_b)],
        0,
    );
    let program = ExecutableMatchProgram::try_new(input)?;
    assert!(!program.can_skip_candidate_evaluation);
    Ok((schema, program))
}

async fn run_static_tail_case(
    schema: &Arc<Schema>,
    program: &ExecutableMatchProgram,
    values: Vec<i32>,
    disable_compact_paths: bool,
) -> Result<Vec<RecordBatch>> {
    let rows = values.len();
    let batch = RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int32Array::from(values)) as ArrayRef,
            Arc::new(BooleanArray::from(vec![false; rows])),
            Arc::new(BooleanArray::from(vec![false; rows])),
        ],
    )?;
    let input = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(schema),
        futures::stream::iter(vec![Ok(batch)]),
    ));
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_compact_paths = disable_compact_paths;
    let stream = match_aware_stream(
        ExecutePatternInput {
            input: MatchInput::Ordered(input),
            program: Arc::new(program.clone()),
            partition_by_sort_keys: vec![],
            retention: PartitionRetention::ThresholdSafe,
            replay_free_pruning: false,
            candidate_start_core_rows: None,
            output_batch_size: None,
            flush_threshold: 1024,
            fetch: None,
            config,
            metrics_set: ExecutionPlanMetricsSet::new(),
            task_context: Arc::new(TaskContext::default()),
            partition: 0,
        },
        SliceControl::default(),
    )?;
    stream.try_collect().await
}

#[tokio::test]
async fn unified_stream_preserves_fallible_define_on_short_and_trailing_min_match_rows_tails()
-> Result<()> {
    let ratio = BinaryExpr::new(
        Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        Operator::Divide,
        Arc::new(Column::new("v", 0)),
    );
    let predicate = BinaryExpr::new(
        Arc::new(ratio),
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::Int32(Some(0)))),
    );
    let (schema, program) = build_static_tail_program(Arc::new(predicate))?;

    for (label, values) in [
        ("one-row partition", vec![0_i32]),
        ("trailing row after failed start", vec![1, 0]),
        ("trailing row after match", vec![1, 200, 0]),
    ] {
        for disable_compact_paths in [false, true] {
            let Err(err) = run_static_tail_case(
                &schema,
                &program,
                values.clone(),
                disable_compact_paths,
            )
            .await
            else {
                panic!(
                    "{label} (disable_compact_paths={disable_compact_paths}) must raise divide by zero"
                );
            };
            assert!(
                err.to_string()
                    .to_ascii_lowercase()
                    .contains("divide by zero"),
                "{label} (disable_compact_paths={disable_compact_paths}) unexpected error: {err}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn unified_stream_finishes_closed_lazy_define_on_short_tails_without_error()
-> Result<()> {
    let predicate = BinaryExpr::new(
        Arc::new(Column::new("v", 0)),
        Operator::Gt,
        Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
    );
    let (schema, program) = build_static_tail_program(Arc::new(predicate))?;
    assert!(!program.can_skip_candidate_evaluation);

    for values in [vec![1_i32], vec![1, 2]] {
        let batches = run_static_tail_case(&schema, &program, values, false).await?;
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 0);
    }
    Ok(())
}

fn build_static_unmatched_program(
    pattern: Pattern,
) -> Result<(Arc<Schema>, ExecutableMatchProgram)> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("v", DataType::Int32, false),
        Field::new("__mr_symbol_a", DataType::Boolean, false),
    ]));
    let normalized = NormalizedPattern::Ast(pattern);
    let automaton = Arc::new(CompiledAutomaton::compile(&normalized, &["A".into()])?);
    let sym_a = SymbolId::try_new(1, automaton.num_symbols()).unwrap();
    let symbols = vec![SymbolColumn {
        id: sym_a,
        column: ResolvedBoolColumn::new_validated(1),
    }];
    let output = ExecutableOutputPlan::try_rows(
        schema.as_ref(),
        MatchRecognizeOutputSpec::new(
            vec![0],
            vec![
                MatchMetadataColumn::MatchNumber,
                MatchMetadataColumn::Classifier,
            ],
            vec![],
        ),
        Arc::from([]),
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched),
        automaton.as_ref(),
    )?;
    let program = static_test_program(
        Arc::clone(&schema),
        normalized,
        automaton,
        symbols,
        ResolvedAfterMatchSkip::PastLastRow,
        output,
        SymbolRelationships::default(),
    )?;
    Ok((schema, program))
}

#[tokio::test]
async fn unified_stream_bounds_unmatched_batches_and_memory_on_closed_and_extended_partitions()
-> Result<()> {
    use crate::core::RepetitionQuantifier;
    use datafusion::arrow::array::{Array, Int64Array, StringArray};
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;

    // 1. Closed sole partition (`LogicalPartitionBoundaryOnly` with `$`-anchored
    //    `A $`, `!next_closed`), 2. Multi-head open-then-closed partition
    //    (`ThresholdSafe` exercising `Extend` + `FinishClosed`), and 3. Nullable
    //    `$`-anchored `A* $` without a virtual EOF match (`LogicalPartitionBoundaryOnly`).
    let cases = [
        (
            "closed sole partition",
            Pattern::Concat(vec![
                Pattern::Symbol(Symbol::Named("A".into())),
                Pattern::Symbol(Symbol::End),
            ]),
            PartitionRetention::LogicalPartitionBoundaryOnly,
            256usize,
            128usize,
            64usize,
            1024 * 1024,
        ),
        (
            "extended open partition",
            Pattern::Symbol(Symbol::Named("A".into())),
            PartitionRetention::ThresholdSafe,
            2usize,
            8_192usize,
            64usize,
            384 * 1024,
        ),
        (
            "nullable end anchor without virtual eof match",
            Pattern::Concat(vec![
                Pattern::Repetition(
                    Box::new(Pattern::Symbol(Symbol::Named("A".into()))),
                    RepetitionQuantifier::ZeroOrMore,
                ),
                Pattern::Symbol(Symbol::End),
            ]),
            PartitionRetention::LogicalPartitionBoundaryOnly,
            1usize,
            130usize,
            32usize,
            1024 * 1024,
        ),
    ];

    for (
        label,
        pattern,
        retention,
        num_batches,
        batch_rows,
        flush_threshold,
        pool_limit,
    ) in cases
    {
        let total_rows = num_batches * batch_rows;
        let (schema, program) = build_static_unmatched_program(pattern)?;
        let mut input_batches = Vec::with_capacity(num_batches);
        for b in 0..num_batches {
            let start = (b * batch_rows) as i32;
            let end = start + batch_rows as i32;
            input_batches.push(Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(start..end)) as ArrayRef,
                    Arc::new(BooleanArray::from(vec![false; batch_rows])),
                ],
            )?));
        }
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_limit));
        let runtime = Arc::new(
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&pool))
                .build()?,
        );
        let task_context = Arc::new(TaskContext::default().with_runtime(runtime));
        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            futures::stream::iter(input_batches),
        ));
        let mut stream = match_aware_stream(
            ExecutePatternInput {
                input: MatchInput::Ordered(input),
                program: Arc::new(program),
                partition_by_sort_keys: vec![],
                retention,
                replay_free_pruning: false,
                candidate_start_core_rows: None,
                output_batch_size: None,
                flush_threshold,
                fetch: None,
                config: MatchRecognizeConfig::default(),
                metrics_set: ExecutionPlanMetricsSet::new(),
                task_context,
                partition: 0,
            },
            SliceControl::default(),
        )?;

        let mut emitted_batches = 0usize;
        let mut next_expected = 0i32;
        while let Some(batch) = stream.try_next().await? {
            emitted_batches += 1;
            assert!(
                batch.num_rows() <= flush_threshold,
                "{label}: emitted batch had {} rows, exceeding flush_threshold {flush_threshold}",
                batch.num_rows()
            );
            let values = batch
                .column_by_name("v")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let match_nums = batch
                .column_by_name(MatchMetadataColumn::MatchNumber.as_ref())
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let classifiers = batch
                .column_by_name(MatchMetadataColumn::Classifier.as_ref())
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for row in 0..batch.num_rows() {
                assert_eq!(
                    values.is_valid(row).then(|| values.value(row)),
                    Some(next_expected)
                );
                assert!(match_nums.is_null(row));
                assert!(classifiers.is_null(row));
                next_expected += 1;
            }
        }
        assert_eq!(next_expected as usize, total_rows, "{label}");
        assert_eq!(
            emitted_batches,
            total_rows.div_ceil(flush_threshold),
            "{label}"
        );
        drop(stream);
        assert_eq!(pool.reserved(), 0, "{label}: leaked pool bytes");
    }
    Ok(())
}

#[cfg(feature = "sql")]
mod replay_free_coop_tests {
    use super::*;
    use crate::execution::physical::MatchRecognizePatternExec;
    use datafusion::arrow::array::{
        AsArray, BinaryArray, Int64Array, StringArray, StringViewArray,
    };
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::datasource::MemTable;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::{ExecutionPlan, collect};
    use datafusion::prelude::{SessionConfig, SessionContext, col};
    use futures::StreamExt;
    use std::num::NonZeroUsize;
    use std::task::Poll;

    fn i64a(it: impl IntoIterator<Item = i64>) -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(it))
    }

    fn first_i64_row(b: &RecordBatch) -> Vec<i64> {
        (0..b.num_columns())
            .map(|c| b.column(c).as_primitive::<Int64Type>().value(0))
            .collect()
    }

    fn find_exec(p: &Arc<dyn ExecutionPlan>) -> &MatchRecognizePatternExec {
        p.downcast_ref::<MatchRecognizePatternExec>()
            .unwrap_or_else(|| find_exec(p.children()[0]))
    }

    fn split_batches(b: &RecordBatch, n: usize) -> Vec<RecordBatch> {
        (0..b.num_rows())
            .step_by(n)
            .map(|s| b.slice(s, (b.num_rows() - s).min(n)))
            .collect()
    }

    fn sql_ctx_sorted(
        off: bool,
        schema: Arc<Schema>,
        batches: Vec<RecordBatch>,
        rows: usize,
        sort_cols: &[&str],
    ) -> Result<SessionContext> {
        let mut cfg = SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(rows);
        if off {
            let mut mr = MatchRecognizeConfig::default();
            mr.diagnostics.disable_replay_free_advance = true;
            cfg.options_mut().extensions.insert(mr);
        }
        let ctx = crate::new_match_recognize_context(
            SessionStateBuilder::new()
                .with_default_features()
                .with_config(cfg),
        )?;
        let sort = sort_cols
            .iter()
            .map(|c| col(*c).sort(true, false))
            .collect();
        let tbl = MemTable::try_new(schema, vec![batches])?.with_sort_order(vec![sort]);
        ctx.register_table("t", Arc::new(tbl))?;
        Ok(ctx)
    }

    fn sql_ctx(
        off: bool,
        schema: Arc<Schema>,
        batches: Vec<RecordBatch>,
        rows: usize,
    ) -> Result<SessionContext> {
        sql_ctx_sorted(off, schema, batches, rows, &["ts"])
    }

    async fn budget_stream(
        sql: &str,
        schema: Arc<Schema>,
        batches: Vec<RecordBatch>,
        rows: usize,
        pool_bytes: usize,
    ) -> Result<(
        MatchRecognizeStream<impl futures::Stream<Item = Result<RecordBatch>> + Send>,
        Arc<dyn MemoryPool>,
        PatternMetrics,
    )> {
        let ctx = sql_ctx(false, schema, batches, rows)?;
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let mut found = None;
        let _ = plan.apply(|n| {
            if let Some(mr) = n.downcast_ref::<MatchRecognizePatternExec>() {
                found = Some((Arc::clone(mr.program()), Arc::clone(mr.children()[0])));
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        });
        let (prog, child_plan) = found.expect("MatchRecognizePatternExec");
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_bytes));
        let rt = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()?;
        let tctx = Arc::new(
            TaskContext::default().with_runtime(rt).with_session_config(
                SessionConfig::new()
                    .with_target_partitions(1)
                    .with_batch_size(rows),
            ),
        );
        let child = child_plan.execute(0, Arc::clone(&tctx))?;
        let metrics = PatternMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let probe = metrics.clone();
        let state_mem = Arc::new(MemoryConsumer::new("eviction-coop").register(&pool));
        let matcher = PatternMatcher::from_executable(
            prog.as_ref(),
            &MatchRecognizeConfig::default(),
        )
        .with_metrics(&metrics)
        .with_execution_partition_id(ExecutionPartitionId::new(0))
        .with_replay_free_pruning(true);
        let slice = SliceControl::for_test_budget(NonZeroUsize::new(1).unwrap());
        let buf = PartitionedBuffer::new(child.schema(), vec![], rows);
        let mut drv = AwareEngine::try_new(
            buf,
            matcher,
            prog.as_ref(),
            tctx,
            0,
            metrics.clone(),
            rows,
            slice.clone(),
            1,
            None,
            state_mem,
        )?;
        drv.enable_replay_free_pruning();
        let st = matcher_stream(
            drv,
            None,
            slice,
            Arc::clone(prog.output_schema()),
            metrics,
            MatchInput::Ordered(child),
            rows,
        );
        Ok((st, pool, probe))
    }

    async fn drain_counting(
        mut stream: MatchRecognizeStream<
            impl futures::Stream<Item = Result<RecordBatch>> + Send,
        >,
        pool: Arc<dyn MemoryPool>,
        probe: PatternMetrics,
        counter: impl Fn(&PatternMetrics) -> usize,
    ) -> Result<(Vec<RecordBatch>, usize, usize, (usize, usize, usize), usize)> {
        let (mut yields, mut prev, mut out) = (0, 0, Vec::new());
        while let Some(batch) = futures::future::poll_fn(|cx| {
            let poll = stream.poll_next_unpin(cx);
            if poll.is_pending() {
                let now = counter(&probe);
                if now > prev {
                    yields += 1;
                    prev = now;
                }
            }
            poll
        })
        .await
        .transpose()?
        {
            out.push(batch);
        }
        drop(stream);
        let rep = (
            probe.replay_batches.value(),
            probe.replay_prepared_rows.value(),
            probe.replay_floor_advances.value(),
        );
        Ok((out, yields, counter(&probe), rep, pool.reserved()))
    }

    async fn cancel_mid_phase(
        mut stream: MatchRecognizeStream<
            impl futures::Stream<Item = Result<RecordBatch>> + Send,
        >,
        pool: Arc<dyn MemoryPool>,
        probe: PatternMetrics,
        counter: impl Fn(&PatternMetrics) -> usize,
        mut stop: impl FnMut(usize, usize, &PatternMetrics) -> bool,
    ) -> Result<(usize, usize)> {
        let mut live = None;
        for _ in 0..200_000 {
            let before = counter(&probe);
            let poll =
                futures::future::poll_fn(|cx| Poll::Ready(stream.poll_next_unpin(cx)))
                    .await;
            let after = counter(&probe);
            if matches!(poll, Poll::Pending) && stop(before, after, &probe) {
                live = Some(pool.reserved());
                break;
            }
            assert!(
                !matches!(poll, Poll::Ready(None)),
                "stream ended before cancel point"
            );
        }
        drop(stream);
        Ok((live.expect("expected mid-phase yield"), pool.reserved()))
    }

    #[tokio::test]
    async fn strided_fold_and_missing_symbol_pin_lookup_yield_and_cancel() -> Result<()> {
        let mut tr = Vec::new();

        // 1. Strided fold on 8x512 `^ (A B)+ C`: >= 20 yields + parity + mid-fold drop.
        let s1 = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let b1: Vec<_> = (0..8usize)
            .map(|b| {
                let r = b * 512..(b + 1) * 512;
                Ok(RecordBatch::try_new(
                    Arc::clone(&s1),
                    vec![
                        i64a(r.clone().map(|i| i as i64)),
                        i64a(
                            r.clone()
                                .map(|i| if i == 4094 { 3 } else { 1 + (i as i64 % 2) }),
                        ),
                        i64a(r.map(|i| (i as i64) + 1)),
                    ],
                )?)
            })
            .collect::<Result<_>>()?;
        let q1 = "SELECT sa, sb, mna, mxa, mnb, mxb, ca, cb FROM t MATCH_RECOGNIZE (\
                  ORDER BY ts MEASURES SUM(A.n) AS sa, SUM(B.n) AS sb, \
                  MIN(A.n) AS mna, MAX(A.n) AS mxa, MIN(B.n) AS mnb, MAX(B.n) AS mxb, \
                  COUNT(A.n) AS ca, COUNT(B.n) AS cb \
                  ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
                  PATTERN (^ (A B)+ C) DEFINE A AS v = 1, B AS v = 2, C AS v = 3)";
        let ref_ctx = sql_ctx(true, Arc::clone(&s1), b1.clone(), 512)?;
        let expected = first_i64_row(
            &collect(
                ref_ctx.sql(q1).await?.create_physical_plan().await?,
                ref_ctx.task_ctx(),
            )
            .await?[0],
        );

        let (st, pool, probe) =
            budget_stream(q1, Arc::clone(&s1), b1.clone(), 512, 512 * 1024).await?;
        let (out, yields, _, rep, post) =
            drain_counting(st, pool, probe, |p| p.eviction_fold_chunks.value()).await?;
        tr.push(format!(
            "strided_fold/full => yields>=20={} replay={}/{} floor>0={} parity={} post_drop={post}",
            yields >= 20, rep.0, rep.1, rep.2 > 0, first_i64_row(&out[0]) == expected
        ));
        let (st, pool, probe) = budget_stream(q1, s1, b1, 512, 512 * 1024).await?;
        let (live, post) = cancel_mid_phase(
            st,
            pool,
            probe,
            |p| p.eviction_fold_chunks.value(),
            |a, b, _| b >= 3 && b > a,
        )
        .await?;
        tr.push(format!(
            "strided_fold/drop => live>0={} post_drop={post}",
            live > 0
        ));

        // 2. Missing-Z pin lookup on `^ (A B){2048} A+ Z` (5,120 rows / 2,049-row batches).
        let s2 = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let (mut b2, mut off) = (Vec::new(), 0usize);
        while off < 5120 {
            let end = (off + 2049).min(5120);
            b2.push(RecordBatch::try_new(
                Arc::clone(&s2),
                vec![
                    i64a((off..end).map(|i| i as i64)),
                    i64a((off..end).map(|i| {
                        if i == 5119 {
                            3
                        } else if i < 4096 {
                            1 + (i as i64 % 2)
                        } else {
                            1
                        }
                    })),
                ],
            )?);
            off = end;
        }
        let q2 = "SELECT fz, fa, cnt FROM t MATCH_RECOGNIZE (\
                  ORDER BY ts MEASURES FIRST(Z.ts) AS fz, FIRST(A.ts) AS fa, COUNT(*) AS cnt \
                  ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
                  PATTERN (^ (A B){2048} A+ Z) DEFINE A AS v = 1, B AS v = 2, Z AS v = 3)";
        let (st, pool, probe) =
            budget_stream(q2, Arc::clone(&s2), b2.clone(), 2049, 8 << 20).await?;
        let (out, yields, _, rep, post) =
            drain_counting(st, pool, probe, |p| p.eviction_pin_lookup_chunks.value())
                .await?;
        tr.push(format!(
            "missing_z/full => yields>=20={} replay={}/{} floor>0={} batches={} row={:?} post_drop={post}",
            yields >= 20, rep.0, rep.1, rep.2 > 0, out.len(), first_i64_row(&out[0])
        ));
        let (st, pool, probe) = budget_stream(q2, s2, b2, 2049, 8 << 20).await?;
        let (live, post) = cancel_mid_phase(
            st,
            pool,
            probe,
            |p| p.eviction_pin_lookup_chunks.value(),
            |a, b, _| b >= 3 && b > a,
        )
        .await?;
        tr.push(format!(
            "missing_z/drop => live>0={} post_drop={post}",
            live > 0
        ));

        assert_eq!(
            tr.join("\n"),
            "\
strided_fold/full => yields>=20=true replay=0/0 floor>0=true parity=true post_drop=0
strided_fold/drop => live>0=true post_drop=0
missing_z/full => yields>=20=true replay=0/0 floor>0=true batches=1 row=[5119, 0, 5120] post_drop=0
missing_z/drop => live>0=true post_drop=0"
        );
        Ok(())
    }

    #[tokio::test]
    async fn eviction_pin_compaction_yield_cancel_and_multi_batch_parity() -> Result<()> {
        let total_b = 2usize << 20;
        let big_str = "P".repeat(total_b);
        let first_sql = "SELECT fs, cnt FROM t MATCH_RECOGNIZE (\
                         ORDER BY ts MEASURES FIRST(A.s) AS fs, COUNT(*) AS cnt \
                         ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
                         PATTERN (^ A+ C) DEFINE A AS v = 1, C AS v = 2)";
        let replace_sql = "SELECT fs, ls, cnt FROM t MATCH_RECOGNIZE (\
                           ORDER BY ts MEASURES FIRST(A.s) AS fs, LAST(A.s) AS ls, COUNT(*) AS cnt \
                           ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
                           PATTERN (^ A+ B+ C) DEFINE A AS v = 1, B AS v = 3, C AS v = 2)";

        let mk_pair = |big_idx: Option<usize>| -> ArrayRef {
            Arc::new(StringViewArray::from_iter_values((0..2).map(|i| {
                if big_idx == Some(i) {
                    big_str.as_str()
                } else {
                    "tiny"
                }
            })))
        };
        let mut tr = Vec::new();
        let sc = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("s", DataType::Utf8View, false),
        ]));
        let exp = mk_pair(Some(0)).slice(0, 1);
        let mk_bs = |replace: bool| -> Result<Vec<RecordBatch>> {
            (0..5usize)
                .map(|b| {
                    let r = b * 2..(b + 1) * 2;
                    let vs = i64a(r.clone().map(|i| {
                        if i == 9 {
                            2
                        } else if !replace || i < 4 {
                            1
                        } else {
                            3
                        }
                    }));
                    let bi = if replace {
                        (b == 1).then_some(1)
                    } else {
                        (b == 0).then_some(0)
                    };
                    Ok(RecordBatch::try_new(
                        Arc::clone(&sc),
                        vec![i64a(r.map(|i| i as i64)), vs, mk_pair(bi)],
                    )?)
                })
                .collect()
        };
        let (st, pool, probe) =
            budget_stream(first_sql, Arc::clone(&sc), mk_bs(false)?, 2, 32 << 20).await?;
        let (out, _, chunks, rep, post) =
            drain_counting(st, pool, probe, |p| p.eviction_pin_copy_chunks.value())
                .await?;
        let cnt = out[0].column(1).as_primitive::<Int64Type>().value(0);
        tr.push(format!(
            "utf8view_2mib/complete => chunks>=1={} replay={}/{} batches={} eq={} cnt={cnt} post_drop={post}",
            chunks >= 1,
            rep.0,
            rep.1,
            out.len(),
            out[0].column(0).as_ref() == exp.as_ref()
        ));

        // Cancel during pin replacement right after pre-admitting >= 2 MiB while old pins remain charged.
        let (st, pool, probe) =
            budget_stream(replace_sql, Arc::clone(&sc), mk_bs(true)?, 2, 32 << 20)
                .await?;
        let (live, post) = cancel_mid_phase(
            st,
            pool,
            probe,
            |p| p.eviction_pin_sizing_chunks.value(),
            |a, b, _| b >= 2 && b > a,
        )
        .await?;
        tr.push(format!(
            "utf8view_2mib/replace_cancel => live>=size={} post_drop={post}",
            live >= total_b
        ));

        // Multi-column Utf8View pinned compaction yields across COARSE_WORK_BATCH_SIZE chunks
        // and cancels cleanly mid-compaction.
        let wide_cols =
            crate::execution::common::progress::COARSE_WORK_BATCH_SIZE * 2 + 2;
        let mut wide_fields = vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ];
        for i in 0..wide_cols {
            wide_fields.push(Field::new(format!("s{i}"), DataType::Utf8View, false));
        }
        let wide_sc = Arc::new(Schema::new(wide_fields));
        let wide_bs: Vec<_> = (0..3usize)
            .map(|b| {
                let r = b * 2..(b + 1) * 2;
                let mut cols = vec![
                    i64a(r.clone().map(|i| i as i64)),
                    i64a(r.map(|i| if i == 5 { 2 } else { 1 })),
                ];
                for c in 0..wide_cols {
                    let v0 = format!("wide-pin-col-{c:04}-batch-{b:02}");
                    cols.push(Arc::new(StringViewArray::from(vec![v0.as_str(), "tail"])));
                }
                Ok(RecordBatch::try_new(Arc::clone(&wide_sc), cols)?)
            })
            .collect::<Result<_>>()?;
        let sel_cols = (0..wide_cols)
            .map(|i| format!("f{i}"))
            .chain(std::iter::once("cnt".to_string()))
            .collect::<Vec<_>>()
            .join(", ");
        let msr_cols = (0..wide_cols)
            .map(|i| format!("FIRST(A.s{i}) AS f{i}"))
            .chain(std::iter::once("COUNT(*) AS cnt".to_string()))
            .collect::<Vec<_>>()
            .join(", ");
        let wide_sql = format!(
            "SELECT {sel_cols} FROM t MATCH_RECOGNIZE (\
             ORDER BY ts MEASURES {msr_cols} \
             ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
             PATTERN (^ A+ C) DEFINE A AS v = 1, C AS v = 2)"
        );
        let (st, pool, probe) =
            budget_stream(&wide_sql, Arc::clone(&wide_sc), wide_bs.clone(), 2, 4 << 20)
                .await?;
        let (out, yields, chunks, rep, post) =
            drain_counting(st, pool, probe, |p| p.eviction_pin_copy_chunks.value())
                .await?;
        let wide_ok = out.len() == 1
            && out[0]
                .column(wide_cols)
                .as_primitive::<Int64Type>()
                .value(0)
                == 6
            && out[0].column(0).as_string_view().value(0) == "wide-pin-col-0000-batch-00"
            && out[0].column(wide_cols - 1).as_string_view().value(0)
                == format!("wide-pin-col-{:04}-batch-00", wide_cols - 1);
        tr.push(format!(
            "wide_cols/complete => chunks>=3={} yields>=2={} replay={}/{} ok={wide_ok} post_drop={post}",
            chunks >= 3,
            yields >= 2,
            rep.0,
            rep.1
        ));
        let (st, pool, probe) =
            budget_stream(&wide_sql, wide_sc, wide_bs, 2, 4 << 20).await?;
        let (live, post) = cancel_mid_phase(
            st,
            pool,
            probe,
            |p| p.eviction_pin_copy_chunks.value(),
            |a, b, _| b >= 2 && b > a,
        )
        .await?;
        tr.push(format!(
            "wide_cols/drop_copy => live>0={} post_drop={post}",
            live > 0
        ));

        // Multi-batch pinned Binary and Utf8 (including NULL) match replay-off parity.
        let pin_sql = "SELECT f, l, n \
                       FROM t MATCH_RECOGNIZE (\
                       ORDER BY ts MEASURES FIRST(A.s) AS f, LAST(A.s) AS l, COUNT(*) AS n \
                       ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW \
                       PATTERN (^ A+ C) DEFINE A AS v = 1, C AS v = 2)";
        for (lbl, is_bin) in [("multi_batch_bin", true), ("multi_batch_utf8", false)] {
            let dt = if is_bin {
                DataType::Binary
            } else {
                DataType::Utf8
            };
            let s_sc = Arc::new(Schema::new(vec![
                Field::new("ts", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
                Field::new("s", dt, true),
            ]));
            let payloads: [Option<&[u8]>; 5] = [
                Some(b"first-payload".as_slice()),
                None,
                Some(b"mid-payload".as_slice()),
                Some(b"last-a-payload".as_slice()),
                Some(b"end-c".as_slice()),
            ];
            let s_bs: Vec<_> = payloads
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let col: ArrayRef = if is_bin {
                        Arc::new(BinaryArray::from_opt_vec(vec![*p]))
                    } else {
                        let s = p.map(|b| std::str::from_utf8(b).unwrap());
                        Arc::new(StringArray::from(vec![s]))
                    };
                    Ok(RecordBatch::try_new(
                        Arc::clone(&s_sc),
                        vec![i64a([i as i64]), i64a([if i == 4 { 2 } else { 1 }]), col],
                    )?)
                })
                .collect::<Result<_>>()?;
            let ref_ctx = sql_ctx(true, Arc::clone(&s_sc), s_bs.clone(), 1)?;
            let exp_out = collect(
                ref_ctx.sql(pin_sql).await?.create_physical_plan().await?,
                ref_ctx.task_ctx(),
            )
            .await?;
            let (st, pool, probe) =
                budget_stream(pin_sql, s_sc, s_bs, 1, 4 << 20).await?;
            let (out, _, _, rep, post) =
                drain_counting(st, pool, probe, |p| p.eviction_pin_copy_chunks.value())
                    .await?;
            assert_eq!(out[0].columns(), exp_out[0].columns());
            tr.push(format!(
                "{lbl} => parity=true replay={}/{} floor>0={} post_drop={post}",
                rep.0,
                rep.1,
                rep.2 > 0
            ));
        }

        assert_eq!(
            tr.join("\n"),
            "\
utf8view_2mib/complete => chunks>=1=true replay=0/0 batches=1 eq=true cnt=10 post_drop=0
utf8view_2mib/replace_cancel => live>=size=true post_drop=0
wide_cols/complete => chunks>=3=true yields>=2=true replay=0/0 ok=true post_drop=0
wide_cols/drop_copy => live>0=true post_drop=0
multi_batch_bin => parity=true replay=0/0 floor>0=true post_drop=0
multi_batch_utf8 => parity=true replay=0/0 floor>0=true post_drop=0"
        );
        Ok(())
    }

    #[tokio::test]
    async fn retained_static_memberships_sql_transcript() -> Result<()> {
        use crate::execution::classification::ClassifiedRowsProbe;
        use datafusion::arrow::compute::concat_batches;

        let gate_tag = |e: &MatchRecognizePatternExec| {
            let (sc, p, pol) = (e.children()[0].schema(), e.program(), e.policy());
            let r =
                retained_input_schema(&sc, p, pol.retention(), pol.replay_free_pruning());
            let (cw, rw) = (sc.fields().len(), r.fields().len());
            let m = match &p.virtual_input {
                Some(v) if rw == v.working_schema.fields().len() && rw > cw => "wide",
                _ if rw == cw => "narrow",
                _ => "bad",
            };
            format!("{m}({cw}->{rw})")
        };
        let chunks = split_batches;
        let nrows =
            |b: &[RecordBatch]| b.iter().map(RecordBatch::num_rows).sum::<usize>();
        let run = |bs: Vec<RecordBatch>, sz: usize, sql: String| async move {
            let ctx = sql_ctx(false, bs[0].schema(), bs, sz)?;
            let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
            let e = find_exec(&plan);
            let gate = gate_tag(e);
            let probe = ClassifiedRowsProbe::start();
            let out = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let rep = e.metrics().unwrap().sum_by_name("replay_prepared_rows");
            Ok::<_, datafusion::error::DataFusionError>((
                gate,
                probe.count(),
                rep.unwrap().as_usize() > 0,
                out,
            ))
        };

        let mut tr = Vec::new();
        let full = RecordBatch::try_from_iter([
            ("ts", i64a(0..256)),
            (
                "flag",
                Arc::new(Int32Array::from_iter_values(
                    (0..256).map(|i| i32::from(i == 255)),
                )) as ArrayRef,
            ),
            (
                "val",
                Arc::new(Int64Array::from_iter(
                    (0..256).map(|i| (i > 0).then_some(1)),
                )),
            ),
        ])?;
        let eof_bs = chunks(&full.slice(0, 255), 64);
        let mut bs = eof_bs.clone();
        bs.push(full.slice(255, 1));

        // 1. Eligible 4-head ALL ROWS: classifies once per input row across replay.
        let all_sql = "SELECT s, ct, ts, c, m FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES SUM(A.val) AS s, COUNT(A.val) AS ct, CLASSIFIER() AS c, MATCH_NUMBER() AS m ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS flag = 0, B AS flag = 1)";
        let (g, cls, rep, out) = run(bs.clone(), 64, all_sql.into()).await?;
        let got = concat_batches(&out[0].schema(), &out)?;
        let es: ArrayRef = Arc::new(Int64Array::from_iter(
            [None]
                .into_iter()
                .chain((1..=254).map(Some))
                .chain([Some(254)]),
        ));
        let ce: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..256).map(|i| if i < 255 { "A" } else { "B" }),
        ));
        let ec = i64a((0..=254).chain([254]));
        assert_eq!(
            got.columns(),
            &[es, ec, i64a(0..256), ce, i64a(vec![1; 256])]
        );
        tr.push(format!(
            "all_rows => {g} cls={cls} rep>0={rep} n={}",
            got.num_rows()
        ));

        // 2. Eligible buffered ONE ROW + EOF without terminator.
        let one_sql = "SELECT f1, s, ct FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES FIRST(A.val, 1) AS f1, SUM(A.val) AS s, COUNT(A.val) AS ct ONE ROW PER MATCH PATTERN (A+ B) DEFINE A AS flag = 0, B AS flag = 1)";
        let (g, cls, rep, out) = run(bs.clone(), 64, one_sql.into()).await?;
        assert_eq!(nrows(&out), 1);
        let eq = first_i64_row(out.iter().find(|b| b.num_rows() > 0).unwrap())
            == [1, 254, 254];
        tr.push(format!("one_row => {g} cls={cls} rep>0={rep} eq={eq}"));

        let (g, cls, rep, out) = run(eof_bs, 64, all_sql.into()).await?;
        let (w, n) = (g.starts_with("wide"), nrows(&out));
        tr.push(format!("eof => wide={w} cls={cls} rep>0={rep} n={n}"));

        // 3. Five negative gate controls stay narrow.
        for (lbl, sql) in [
            (
                "ctrl_replay_free",
                "SELECT s, ct FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES SUM(A.val) AS s, COUNT(A.val) AS ct ONE ROW PER MATCH PATTERN (A+ B) DEFINE A AS flag = 0, B AS flag = 1)",
            ),
            (
                "ctrl_end_anchor",
                "SELECT ts, c FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES CLASSIFIER() AS c ALL ROWS PER MATCH PATTERN (A+ B $) DEFINE A AS flag = 0, B AS flag = 1)",
            ),
            (
                "ctrl_neighbor",
                "SELECT ts, c FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES CLASSIFIER() AS c ALL ROWS PER MATCH PATTERN (A+ B) DEFINE A AS flag = 0 AND PREV(flag) = 0, B AS flag = 1)",
            ),
            (
                "ctrl_demanded",
                "SELECT ts, c FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES CLASSIFIER() AS c ALL ROWS PER MATCH PATTERN (A+ B) DEFINE A AS flag = 0, B AS 1 / flag = 1)",
            ),
            (
                "ctrl_scratch",
                "SELECT ts, m FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES MATCH_NUMBER() AS m ALL ROWS PER MATCH PATTERN (A+ B) DEFINE A AS SUM(A.val) IS NULL OR SUM(A.val) > -1000000, B AS COUNT(A.ts) = 255)",
            ),
        ] {
            let ctx = sql_ctx(false, bs[0].schema(), bs.clone(), 64)?;
            let plan = ctx.sql(sql).await?.create_physical_plan().await?;
            let e = find_exec(&plan);
            let extra = match lbl {
                "ctrl_replay_free" => format!(" rf={}", e.policy().replay_free_pruning()),
                "ctrl_end_anchor" => format!(" ret={:?}", e.policy().retention()),
                "ctrl_scratch" => {
                    let cw = e.children()[0].schema().fields().len();
                    let v = e.program().virtual_input.as_ref().unwrap();
                    let ok = v.working_schema.fields().len() == cw
                        && v.fallback_schema.fields().len() > cw;
                    format!(" scratch={ok}")
                }
                _ => String::new(),
            };
            tr.push(format!("{lbl} => {}{extra}", gate_tag(e)));
        }

        assert_eq!(
            tr.join("\n"),
            "all_rows => wide(3->6) cls=256 rep>0=true n=256\n\
             one_row => wide(3->6) cls=256 rep>0=true eq=true\n\
             eof => wide=true cls=255 rep>0=true n=0\n\
             ctrl_replay_free => narrow(3->3) rf=true\n\
             ctrl_end_anchor => narrow(2->2) ret=LogicalPartitionBoundaryOnly\n\
             ctrl_neighbor => narrow(2->2)\n\
             ctrl_demanded => narrow(5->5)\n\
             ctrl_scratch => narrow(2->2) scratch=true"
        );
        Ok(())
    }

    async fn run_probe(
        sql: &str,
        batches: Vec<RecordBatch>,
        batch_size: usize,
        sort_cols: &[&str],
        yield_budget: Option<usize>,
    ) -> Result<(RecordBatch, PatternMetrics, usize)> {
        use datafusion::arrow::compute::concat_batches;
        let expected_batches = batches.len();
        let ctx =
            sql_ctx_sorted(false, batches[0].schema(), batches, batch_size, sort_cols)?;
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let exec = find_exec(&plan);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let rt = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()?;
        let tctx = Arc::new(
            TaskContext::default().with_runtime(rt).with_session_config(
                SessionConfig::new()
                    .with_target_partitions(1)
                    .with_batch_size(batch_size),
            ),
        );
        let child = exec.children()[0].execute(0, Arc::clone(&tctx))?;
        let slice = yield_budget
            .map(|b| SliceControl::for_test_budget(NonZeroUsize::new(b).unwrap()))
            .unwrap_or_default();
        let stream = match_aware_stream(
            ExecutePatternInput {
                input: MatchInput::Ordered(child),
                program: Arc::clone(exec.program()),
                partition_by_sort_keys: exec.partition_by_sort_keys()?,
                retention: exec.policy().retention(),
                replay_free_pruning: exec.policy().replay_free_pruning(),
                candidate_start_core_rows: None,
                output_batch_size: None,
                flush_threshold: batch_size,
                fetch: None,
                config: MatchRecognizeConfig::default(),
                metrics_set: ExecutionPlanMetricsSet::new(),
                task_context: tctx,
                partition: 0,
            },
            slice,
        )?;
        let probe = stream.metrics_for_test().clone();
        let (out, yields, _, _, post) =
            drain_counting(stream, pool, probe.clone(), |m| m.accepted_edges.value())
                .await?;
        assert_eq!(post, 0, "memory leaked for {sql}");
        assert_eq!(probe.input_batches.value(), expected_batches, "for {sql}");
        Ok((concat_batches(&exec.schema(), &out)?, probe, yields))
    }

    fn make_r1_batch(
        rows: usize,
        mut row_fn: impl FnMut(usize) -> (i64, i64, i32, i32),
    ) -> Result<RecordBatch> {
        let data: Vec<_> = (0..rows).map(&mut row_fn).collect();
        Ok(RecordBatch::try_from_iter([
            ("p", i64a(data.iter().map(|r| r.0))),
            ("ts", i64a(data.iter().map(|r| r.1))),
            (
                "y",
                Arc::new(Int32Array::from_iter_values(data.iter().map(|r| r.2)))
                    as ArrayRef,
            ),
            (
                "flag",
                Arc::new(Int32Array::from_iter_values(data.iter().map(|r| r.3)))
                    as ArrayRef,
            ),
        ])?)
    }

    fn i64_pairs(b: &RecordBatch) -> Vec<(i64, i64)> {
        let lo = b.column(0).as_primitive::<Int64Type>();
        let hi = b.column(1).as_primitive::<Int64Type>();
        (0..b.num_rows())
            .map(|r| (lo.value(r), hi.value(r)))
            .collect()
    }

    fn mr_lo_hi(tail: &str) -> String {
        format!(
            "SELECT lo, hi FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES FIRST(ts) AS lo, LAST(ts) AS hi ONE ROW PER MATCH {tail})"
        )
    }

    #[tokio::test]
    async fn extrema_presence_general_linear_edges() -> Result<()> {
        // G4: ^(A|B)+ C with overlapping A/B and MAX(A.y) keeps General accepted_edges
        // linear (O(N) vs O(N^2) under count-tracked extrema) and matches exact threshold.
        let mut edges = Vec::new();
        for (rows, cmp, expected_rows) in
            [(64usize, "< 0", 0usize), (128, "< 0", 0), (16, "= 100", 1)]
        {
            let sql = format!(
                "SELECT n FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES COUNT(*) AS n ONE ROW PER MATCH PATTERN (^ (A | B)+ C) DEFINE A AS flag = 0, B AS y = 100, C AS MAX(A.y) {cmp})"
            );
            let batch = make_r1_batch(rows, |i| (0, i as i64, 100, 0))?;
            let (out, m, _) = run_probe(&sql, vec![batch], rows, &["ts"], None).await?;
            assert_eq!(m.route_scan_generic.value(), 1, "rows={rows} cmp={cmp}");
            assert_eq!(out.num_rows(), expected_rows, "rows={rows} cmp={cmp}");
            if expected_rows == 1 {
                assert_eq!(first_i64_row(&out), [rows as i64]);
            } else {
                edges.push(m.accepted_edges.value());
            }
        }
        let [e64, e128] = edges[..] else {
            unreachable!()
        };
        assert!(
            e64 >= 64 && e128 <= e64 * 2 + e64 / 4,
            "expected linear General accepted_edges: e64={e64}, e128={e128}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn monotone_general_failure_floor_after_lane_capacity_miss() -> Result<()> {
        let routes = |m: &PatternMetrics| {
            (
                m.route_scan_specialized.value(),
                m.route_scan_generic.value(),
                m.replay_floor_advances.value() > 0,
            )
        };
        let gap = make_r1_batch(416, |i| {
            let f = if matches!(i, 127 | 255) {
                9
            } else {
                (i % 2) as i32
            };
            (0, i as i64, 0, f)
        })?;
        let alt = make_r1_batch(256, |i| (0, i as i64, 0, (i % 2) as i32))?;
        let nonmono =
            make_r1_batch(160, |i| (0, i as i64, 0, if i == 159 { 2 } else { 0 }))?;

        // Two failed General runs + gaps + winner under forced cooperative yields.
        let (out, m, yields) = run_probe(
            "SELECT lo, hi FROM t MATCH_RECOGNIZE (ORDER BY ts \
             MEASURES FIRST(A.ts) AS lo, LAST(B.ts) AS hi, COUNT(A.*) AS ca, MATCH_NUMBER() AS mn \
             ONE ROW PER MATCH PATTERN ((A | C)+ (B | D)) \
             DEFINE A AS flag = 0, C AS flag = 1, B AS COUNT(A.*) >= 70, D AS COUNT(C.*) >= 90000)",
            split_batches(&gap, 32),
            32,
            &["ts"],
            Some(1),
        )
        .await?;
        assert!(yields > 0);
        assert_eq!(
            (routes(&m), i64_pairs(&out)),
            ((1, 3, true), vec![(256, 415)])
        );

        // ALL ROWS WITH UNMATCHED ROWS preserves every row across ForwardOnly promotion.
        let (out, m, _) = run_probe(
            "SELECT ts, c FROM t MATCH_RECOGNIZE (ORDER BY ts \
             MEASURES CLASSIFIER() AS c ALL ROWS PER MATCH WITH UNMATCHED ROWS \
             PATTERN ((A | C)+ (B | D)) \
             DEFINE A AS flag = 0, C AS flag = 1, B AS COUNT(A.*) >= 90000, D AS COUNT(C.*) >= 90000)",
            split_batches(&alt, 32),
            32,
            &["ts"],
            None,
        )
        .await?;
        let ts = out.column(0).as_primitive::<Int64Type>();
        assert_eq!(routes(&m), (1, 1, true));
        assert_eq!(
            (
                out.num_rows(),
                out.column(1).null_count(),
                ts.value(0),
                ts.value(255)
            ),
            (256, 256, 0, 255)
        );

        // Genuine non-monotone Lane fork miss still retries General and finds the late winner.
        let (out, m, _) = run_probe(
            "SELECT lo, hi FROM t MATCH_RECOGNIZE (ORDER BY ts \
             MEASURES FIRST(A.ts) AS lo, LAST(C.ts) AS hi ONE ROW PER MATCH \
             PATTERN (A+ B+ C) \
             DEFINE A AS flag = 0, B AS flag = 0 AND ts >= 135, C AS flag = 2 AND COUNT(A.*) = 20)",
            split_batches(&nonmono, 32),
            32,
            &["ts"],
            None,
        )
        .await?;
        let (sp, generic, floor) = routes(&m);
        assert!(!floor && sp == 1 && generic > 1);
        assert_eq!(i64_pairs(&out), [(115, 159)]);
        Ok(())
    }

    #[tokio::test(flavor = "current_thread")]
    async fn distinct_readonly_exit_copies_and_diverging_siblings_sql() -> Result<()> {
        use crate::execution::matching::row_loop::types::{
            reset_shared_copy_counts_for_test, shared_copy_counts_for_test,
        };

        let b32 =
            make_r1_batch(32, |i| (0, i as i64, 1, if i % 8 == 0 { 1 } else { 0 }))?;
        let b4 = make_r1_batch(4, |i| (0, i as i64, (i as i32 + 1) * 10, i as i32))?;
        let diverge = "PATTERN (^ (A | C)+ B) DEFINE A AS ts < 3, C AS ts > 0 AND ts < 3, B AS ts = 3 AND COUNT(DISTINCT A.y) = 1";
        let mut tr = Vec::new();
        for (label, batch, tail, budget) in [
            (
                "^A+ B >=31",
                &b32,
                "PATTERN (^ A+ B) DEFINE A AS ts >= 0, B AS COUNT(DISTINCT A.ts) >= 31",
                None,
            ),
            (
                "^A+ B >=32",
                &b32,
                "PATTERN (^ A+ B) DEFINE A AS ts >= 0, B AS COUNT(DISTINCT A.ts) >= 32",
                None,
            ),
            (
                "^(A|C)+ B disjoint",
                &b32,
                "PATTERN (^ (A | C)+ B) DEFINE A AS flag = 0, C AS flag = 1, B AS COUNT(DISTINCT A.y) >= 1000",
                None,
            ),
            ("^(A|C)+ B diverge", &b4, diverge, None),
            ("^(A|C)+ B diverge [budget=1]", &b4, diverge, Some(1)),
        ] {
            reset_shared_copy_counts_for_test();
            let (out, m, pending) = run_probe(
                &mr_lo_hi(tail),
                vec![batch.clone()],
                batch.num_rows(),
                &["ts"],
                budget,
            )
            .await?;
            let (clones, pos_copies) = shared_copy_counts_for_test();
            assert_eq!(m.route_scan_generic.value(), 1, "{label}");
            if budget.is_some() {
                assert!(pending > 0, "{label}: expected forced suspension");
            }
            let mode = if clones == 0 && pos_copies == 0 {
                "no copies"
            } else {
                assert!(clones > 0 && pos_copies > 0, "{label}");
                "forked"
            };
            tr.push(format!("{label} -> {mode} winners={:?}", i64_pairs(&out)));
        }
        assert_eq!(
            tr.join("\n"),
            "\
^A+ B >=31 -> no copies winners=[(0, 31)]
^A+ B >=32 -> no copies winners=[]
^(A|C)+ B disjoint -> no copies winners=[]
^(A|C)+ B diverge -> forked winners=[(0, 3)]
^(A|C)+ B diverge [budget=1] -> forked winners=[(0, 3)]"
        );
        Ok(())
    }

    #[tokio::test]
    async fn forward_only_continuations_bound_descriptors_binds_and_preserve_edge_cases()
    -> Result<()> {
        async fn assert_parity(
            sql: &str,
            full: &RecordBatch,
            sort_cols: &[&str],
            yield_budget: Option<usize>,
            max_replays: usize,
        ) -> Result<(RecordBatch, PatternMetrics, PatternMetrics)> {
            let (got, m, _) =
                run_probe(sql, split_batches(full, 4), 4, sort_cols, yield_budget)
                    .await?;
            let (exp, ref_m, _) = run_probe(
                sql,
                vec![full.clone()],
                full.num_rows().max(1),
                sort_cols,
                None,
            )
            .await?;
            assert_eq!(got, exp, "parity for {sql}");
            assert!(
                m.replay_batches.value() <= max_replays,
                "replays={} > {max_replays} for {sql}",
                m.replay_batches.value()
            );
            Ok((got, m, ref_m))
        }

        // 1. O(H) replay descriptors & binds for AVG, CandidateStart (Int32, nullable,
        // Utf8) and RetainedRow (MIN Utf8), plus an offset-prepared FIRST control.
        let r1_sql = |all: bool, a: &str, b: &str| {
            let (cols, mode) = if all {
                ("ts, n", "ALL ROWS PER MATCH")
            } else {
                ("n", "ONE ROW PER MATCH")
            };
            format!(
                "SELECT {cols} FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES COUNT(*) AS n {mode} AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS {a}, B AS {b})"
            )
        };
        for n in [128usize, 256] {
            let h = n / 4;
            let batch = RecordBatch::try_from_iter([
                (
                    "ts",
                    Arc::new(Int64Array::from_iter_values(0..n as i64)) as ArrayRef,
                ),
                (
                    "y",
                    Arc::new(Int32Array::from_iter_values(
                        (0..n).map(|i| if i + 1 == n { 200 } else { 100 }),
                    )) as ArrayRef,
                ),
                (
                    "ny",
                    Arc::new(Int32Array::from_iter(
                        (0..n).map(|i| (i != 0).then_some(100)),
                    )) as ArrayRef,
                ),
                (
                    "s",
                    Arc::new(StringArray::from_iter_values((0..n).map(|i| match i {
                        0 => "m",
                        i if i == n / 2 => "b",
                        i if i + 1 == n => "z",
                        _ => "p",
                    }))) as ArrayRef,
                ),
            ])?;
            let replay = (1, n, h, 2 * h);
            for (all, b, expected) in [
                (false, "y > AVG(A.y)", (0, 0, 0, h)),
                (true, "y > AVG(A.y)", replay),
                (false, "y > FIRST(A.y)", replay),
                (true, "y > FIRST(A.y)", replay),
                (false, "FIRST(A.ny) IS NULL AND y = 200", replay),
                (false, "FIRST(A.s) = 'm' AND s = 'z'", replay),
                (false, "MIN(A.s) = 'b' AND s = 'z'", replay),
            ] {
                let sql = r1_sql(all, "ts >= 0", b);
                let (got, m, _) =
                    assert_parity(&sql, &batch, &["ts"], None, expected.0).await?;
                assert_eq!(got.num_rows(), if all { n } else { 1 }, "{sql}");
                assert_eq!(
                    (
                        m.replay_batches.value(),
                        m.replay_prepared_rows.value(),
                        m.replay_key_descriptors.value(),
                        m.bound_input_batches.value(),
                    ),
                    expected,
                    "{sql}"
                );
            }
            if n == 128 {
                let offset_ctrl =
                    r1_sql(false, "PREV(y, 1, 100) <= y AND y < 200", "y > FIRST(A.y)");
                let (got, ctrl, _) =
                    assert_parity(&offset_ctrl, &batch, &["ts"], None, h).await?;
                assert_eq!(got.num_rows(), 1);
                assert!(ctrl.replay_batches.value() >= h - 1);
            }
        }

        // 2. Mid-head winners, General+UNMATCHED, partition+offsets, early SKIP table,
        // failed prefix retry, F1 cross-head, zero-replay promotion, Lane empty fallback.
        let gen_b = make_r1_batch(64, |i| {
            (
                0,
                i as i64,
                if i == 33 { 200 } else { 100 },
                i32::from(i == 33),
            )
        })?;
        for (sql, batch, sort_cols, max_rep) in [
            (
                mr_lo_hi("AFTER MATCH SKIP TO NEXT ROW PATTERN (A+ B) DEFINE A AS y = 100, B AS y > AVG(A.y)"),
                make_r1_batch(64, |i| (0, i as i64, if i == 33 || i == 63 { 200 } else { 100 }, 0))?,
                &["ts"][..],
                3,
            ),
            (
                mr_lo_hi("AFTER MATCH SKIP TO LAST A PATTERN (A+ B+ C) DEFINE A AS flag = 0, B AS flag = 1, C AS flag = 2 AND y > AVG(A.y)"),
                make_r1_batch(64, |i| match i {
                    29 | 61 => (0, i as i64, 300, 0),
                    30..=32 | 62 => (0, i as i64, 150, 1),
                    33 | 63 => (0, i as i64, 200, 2),
                    _ => (0, i as i64, 100, 0),
                })?,
                &["ts"][..],
                4,
            ),
            (
                "SELECT ts, c, mn FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES CLASSIFIER() AS c, MATCH_NUMBER() AS mn ALL ROWS PER MATCH WITH UNMATCHED ROWS AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS flag = 0, B AS y = 200 AND COUNT(DISTINCT A.ts) >= 1)".into(),
                gen_b.clone(),
                &["ts"][..],
                2,
            ),
            (
                "SELECT p, lo, hi, py, ny FROM t MATCH_RECOGNIZE (PARTITION BY p ORDER BY ts MEASURES FIRST(ts) AS lo, LAST(ts) AS hi, PREV(y, 2, -1) AS py, NEXT(y, 1, -1) AS ny ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS PREV(y, 1, 100) <= y AND y < 200, B AS y > AVG(A.y) AND NEXT(y, 1, 0) >= 0)".into(),
                make_r1_batch(66, |i| ((i / 22) as i64, (i % 22) as i64, if i % 22 == 21 { 200 } else { 100 }, 0))?,
                &["p", "ts"][..],
                3,
            ),
        ] {
            let (got, _, _) = assert_parity(&sql, &batch, sort_cols, Some(1), max_rep).await?;
            if sort_cols.len() == 2 {
                assert_eq!(got.num_rows(), 3);
            }
        }

        let early = make_r1_batch(48, |i| match i {
            0..=7 | 36..=40 => (0, i as i64, 100, 0),
            8..=34 => (0, i as i64, 100, 1),
            _ => (0, i as i64, 100, 2),
        })?;
        let mut tr = Vec::new();
        for (skip, max_rep) in
            [("PAST LAST ROW", 2), ("TO NEXT ROW", 5), ("TO LAST A", 5)]
        {
            let sql = mr_lo_hi(&format!(
                "AFTER MATCH SKIP {skip} PATTERN (A A+ (B+ C)?) DEFINE A AS flag = 0, B AS flag = 1, C AS flag = 3"
            ));
            let (got, _, _) =
                assert_parity(&sql, &early, &["ts"], Some(1), max_rep).await?;
            tr.push(format!("SKIP {skip} => {:?}", i64_pairs(&got)));
        }

        let fail_retry = make_r1_batch(64, |i| match i {
            0 => (0, 0, 10_000, 0),
            33 => (0, 33, 150, 1),
            _ => (0, i as i64, 100, 0),
        })?;
        for (tag, b_pred) in [
            ("avg", "y > AVG(A.y)"),
            ("first", "y > FIRST(A.y)"),
            ("first_gen", "COUNT(DISTINCT A.ts) >= 1 AND y > FIRST(A.y)"),
            (
                "first_phys",
                "SQRT(CAST(FIRST(A.y) AS DOUBLE)) < SQRT(CAST(y AS DOUBLE))",
            ),
        ] {
            let (got, _, _) = assert_parity(
                &mr_lo_hi(&format!(
                    "AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS flag = 0, B AS {b_pred}"
                )),
                &fail_retry,
                &["ts"],
                Some(1),
                2,
            )
            .await?;
            tr.push(format!("failed_retry[{tag}] => {:?}", i64_pairs(&got)));
        }

        // Cross-head failure at row 123 invokes F1 StaticStartSearch (starts=1) + 2-row EOF tail.
        let f1_b =
            make_r1_batch(128, |i| (0, i as i64, 100, if i >= 123 { 2 } else { 0 }))?;
        let (got, m, _) = assert_parity("SELECT ts FROM t MATCH_RECOGNIZE (ORDER BY ts ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A B+ C) DEFINE A AS flag = 0, B AS flag = 0, C AS flag = 1)", &f1_b, &["ts"], Some(1), 2).await?;
        assert_eq!(
            (
                got.num_rows(),
                m.replay_batches.value(),
                m.replay_prepared_rows.value(),
                m.candidate_starts.value(),
                m.route_scan_specialized.value(),
            ),
            (0, 2, 122, 1, 1)
        );

        // Failure at row 33 promotes to Full without replaying 0..32 (only 1-row EOF tail).
        let promo_b =
            make_r1_batch(36, |i| (0, i as i64, 100, if i < 33 { 0 } else { 2 }))?;
        let (got, m, _) = assert_parity("SELECT ts FROM t MATCH_RECOGNIZE (ORDER BY ts ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+ B) DEFINE A AS flag = 0, B AS flag = 1)", &promo_b, &["ts"], None, 1).await?;
        assert_eq!(
            (
                got.num_rows(),
                m.replay_batches.value(),
                m.replay_prepared_rows.value()
            ),
            (0, 1, 1)
        );

        // Nullable Lane empty fallback keeps exhausted Lane until rebind (spec=64 matches ref).
        let (_, m, ref_m) = assert_parity("SELECT ts, mn FROM t MATCH_RECOGNIZE (ORDER BY ts MEASURES MATCH_NUMBER() AS mn ALL ROWS PER MATCH SHOW EMPTY MATCHES AFTER MATCH SKIP PAST LAST ROW PATTERN ((A+ B)?) DEFINE A AS flag = 0, B AS flag = 2)", &gen_b, &["ts"], Some(1), 4).await?;
        let counts = |p: &PatternMetrics| {
            (
                p.route_scan_specialized.value(),
                p.route_scan_generic.value(),
                p.candidate_starts.value(),
            )
        };
        assert_eq!(counts(&m), (64, 63, 63));
        assert_eq!(counts(&m), counts(&ref_m));

        assert_eq!(
            tr.join("\n"),
            "\
SKIP PAST LAST ROW => [(0, 7), (36, 40)]
SKIP TO NEXT ROW => [(0, 7), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7), (36, 40), (37, 40), (38, 40), (39, 40)]
SKIP TO LAST A => [(0, 7), (36, 40)]
failed_retry[avg] => [(1, 33)]
failed_retry[first] => [(1, 33)]
failed_retry[first_gen] => [(1, 33)]
failed_retry[first_phys] => [(1, 33)]"
        );
        Ok(())
    }
}
