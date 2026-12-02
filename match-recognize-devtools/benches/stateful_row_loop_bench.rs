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

//! Measurements whose DEFINE predicates require candidate history.
mod support;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use datafusion::arrow::array::{
    ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::Result;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{LogicalPlan, col};
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::MatchRecognizeConfig;
use datafusion_match_recognize::internal_bench::{
    MatchCompilerOptions, MatchRecognize, compile_match_program, match_recognize_program,
};
use match_recognize_test_utils::context::setup_datafusion_context_with_mr_config;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;
use tokio::runtime::Runtime;
const DEFERRED_HISTORY_ROWS: usize = 4_096;
const DEFERRED_WIDE_INPUT_COLUMNS: usize = 32;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DeferredHistoryCase {
    CausalShort,
    CausalLong,
    PredicateFanout,
    RootBranchesRetractable,
    SharedBranchesRetractable,
    SharedBranchesFiltered,
    SharedBranchesRebuild,
    ResidualLookahead,
    WideProjected,
}

impl DeferredHistoryCase {
    const ALL: [Self; 9] = [
        Self::CausalShort,
        Self::CausalLong,
        Self::PredicateFanout,
        Self::RootBranchesRetractable,
        Self::SharedBranchesRetractable,
        Self::SharedBranchesFiltered,
        Self::SharedBranchesRebuild,
        Self::ResidualLookahead,
        Self::WideProjected,
    ];

    const fn id(self) -> &'static str {
        match self {
            Self::CausalShort => "causal_short",
            Self::CausalLong => "causal_long_64",
            Self::PredicateFanout => "predicate_fanout_4",
            Self::RootBranchesRetractable => "root_branches_retractable",
            Self::SharedBranchesRetractable => "shared_branches_retractable",
            Self::SharedBranchesFiltered => "shared_branches_filtered",
            Self::SharedBranchesRebuild => "shared_branches_rebuild",
            Self::ResidualLookahead => "residual_lookahead_2",
            Self::WideProjected => "wide_projected_32",
        }
    }

    const fn expected_output_rows(self) -> usize {
        match self {
            Self::CausalShort => DEFERRED_HISTORY_ROWS / 5,
            Self::CausalLong => DEFERRED_HISTORY_ROWS / 65,
            Self::PredicateFanout => DEFERRED_HISTORY_ROWS / 3,
            Self::RootBranchesRetractable => DEFERRED_HISTORY_ROWS / 3,
            Self::SharedBranchesRetractable
            | Self::SharedBranchesFiltered
            | Self::SharedBranchesRebuild => DEFERRED_HISTORY_ROWS / 4,
            Self::ResidualLookahead => DEFERRED_HISTORY_ROWS / 3,
            Self::WideProjected => (DEFERRED_HISTORY_ROWS / 5) * 5,
        }
    }

    fn sql(self) -> String {
        match self {
            Self::CausalShort => causal_history_sql(4),
            Self::CausalLong => causal_history_sql(64),
            Self::PredicateFanout => predicate_fanout_sql(),
            Self::RootBranchesRetractable => branch_history_sql(
                "(A C | B D) E",
                "COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN ord END)",
                ">= 2",
            ),
            Self::SharedBranchesRetractable => branch_history_sql(
                "S (A C | B D) E",
                "COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN ord END)",
                ">= 3",
            ),
            Self::SharedBranchesFiltered => branch_history_sql(
                "S (A C | B D) E",
                "SUM(ord) FILTER (WHERE CLASSIFIER() IN ('A', 'B'))",
                "> 0",
            ),
            Self::SharedBranchesRebuild => branch_history_sql(
                "S (A C | B D) E",
                "APPROX_DISTINCT(CASE WHEN CLASSIFIER() IS NOT NULL THEN ord END)",
                ">= 3",
            ),
            Self::ResidualLookahead => "SELECT match_no
                 FROM deferred_events MATCH_RECOGNIZE (
                   PARTITION BY part
                   ORDER BY ord
                   MEASURES MATCH_NUMBER() AS match_no
                   ONE ROW PER MATCH
                   AFTER MATCH SKIP PAST LAST ROW
                   PATTERN (A B C)
                   DEFINE
                     A AS phase = 'A',
                     B AS phase = 'B'
                          AND NEXT(A.value + MATCH_NUMBER(), 2, 0) > 0,
                     C AS phase = 'C')"
                .to_string(),
            Self::WideProjected => "SELECT *
                 FROM deferred_events MATCH_RECOGNIZE (
                   PARTITION BY part
                   ORDER BY ord
                   MEASURES MATCH_NUMBER() AS match_no
                   ALL ROWS PER MATCH
                   AFTER MATCH SKIP PAST LAST ROW
                   PATTERN (S A{4})
                   DEFINE
                     S AS phase = 'S',
                     A AS phase = 'A'
                          AND SUM(
                            CASE WHEN CLASSIFIER() = 'A' THEN value ELSE 0 END
                          ) >= 0)"
                .to_string(),
        }
    }
}

fn causal_history_sql(history_rows: usize) -> String {
    format!(
        "SELECT match_no
         FROM deferred_events MATCH_RECOGNIZE (
           PARTITION BY part
           ORDER BY ord
           MEASURES MATCH_NUMBER() AS match_no
           ONE ROW PER MATCH
           AFTER MATCH SKIP PAST LAST ROW
           PATTERN (S A{{{history_rows}}})
           DEFINE
             S AS phase = 'S',
             A AS phase = 'A'
                  AND COUNT(
                    CASE WHEN CLASSIFIER() = 'A' THEN 1 END
                  ) <= {history_rows})"
    )
}

fn predicate_fanout_sql() -> String {
    "SELECT match_no
     FROM deferred_events MATCH_RECOGNIZE (
       PARTITION BY part
       ORDER BY ord
       MEASURES MATCH_NUMBER() AS match_no
       ONE ROW PER MATCH
       AFTER MATCH SKIP PAST LAST ROW
       PATTERN (S (A | B | C | D) E)
       DEFINE
         S AS phase = 'S',
         A AS SUM(
                CASE WHEN CLASSIFIER() IS NOT NULL THEN ord ELSE 0 END
              ) < 0,
         B AS SUM(
                CASE WHEN CLASSIFIER() IS NOT NULL THEN ord ELSE 0 END
              ) < 0,
         C AS SUM(
                CASE WHEN CLASSIFIER() IS NOT NULL THEN ord ELSE 0 END
              ) < 0,
         D AS SUM(
                CASE WHEN CLASSIFIER() IS NOT NULL THEN ord ELSE 0 END
              ) > 0)"
        .to_string()
}

fn branch_history_sql(pattern: &str, aggregate: &str, comparison: &str) -> String {
    format!(
        "SELECT match_no
         FROM deferred_events MATCH_RECOGNIZE (
           PARTITION BY part
           ORDER BY ord
           MEASURES MATCH_NUMBER() AS match_no
           ONE ROW PER MATCH
           AFTER MATCH SKIP PAST LAST ROW
           PATTERN ({pattern})
           DEFINE
             C AS {aggregate} {comparison},
             D AS {aggregate} {comparison})"
    )
}

fn deferred_history_batch(case: DeferredHistoryCase) -> Result<RecordBatch> {
    let mut fields = vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int64, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("value", DataType::Int64, false),
    ];
    fields.extend(
        (0..DEFERRED_WIDE_INPUT_COLUMNS - fields.len())
            .map(|index| Field::new(format!("pad_{index:02}"), DataType::Int64, false)),
    );
    let schema = Arc::new(Schema::new(fields));

    let phases = (0..DEFERRED_HISTORY_ROWS)
        .map(|row| match case {
            DeferredHistoryCase::CausalShort | DeferredHistoryCase::WideProjected => {
                if row % 5 == 0 {
                    "S"
                } else {
                    "A"
                }
            }
            DeferredHistoryCase::CausalLong => {
                if row % 65 == 0 {
                    "S"
                } else {
                    "A"
                }
            }
            DeferredHistoryCase::PredicateFanout => {
                if row % 3 == 0 {
                    "S"
                } else {
                    "X"
                }
            }
            DeferredHistoryCase::ResidualLookahead => match row % 3 {
                0 => "A",
                1 => "B",
                _ => "C",
            },
            DeferredHistoryCase::RootBranchesRetractable
            | DeferredHistoryCase::SharedBranchesRetractable
            | DeferredHistoryCase::SharedBranchesFiltered
            | DeferredHistoryCase::SharedBranchesRebuild => {
                if row % 4 == 0 {
                    "S"
                } else {
                    "X"
                }
            }
        })
        .collect::<Vec<_>>();

    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_value(1, DEFERRED_HISTORY_ROWS)),
        Arc::new(Int64Array::from_iter_values(
            (1..=DEFERRED_HISTORY_ROWS)
                .map(|row| i64::try_from(row).expect("Deferred row fits i64")),
        )),
        Arc::new(StringArray::from(phases)),
        Arc::new(Int64Array::from_iter_values(
            (0..DEFERRED_HISTORY_ROWS)
                .map(|row| i64::try_from(row % 97 + 1).expect("Deferred value fits i64")),
        )),
    ];
    while columns.len() < DEFERRED_WIDE_INPUT_COLUMNS {
        let column_index = columns.len();
        columns.push(Arc::new(Int64Array::from_iter_values(
            (0..DEFERRED_HISTORY_ROWS).map(|row| {
                let value = column_index
                    .checked_mul(DEFERRED_HISTORY_ROWS)
                    .and_then(|base| base.checked_add(row))
                    .expect("fixed Deferred padding value must fit usize");
                i64::try_from(value).expect("Deferred padding value fits i64")
            }),
        )));
    }

    Ok(RecordBatch::try_new(schema, columns)?)
}

struct PreparedDeferredHistory {
    case: DeferredHistoryCase,
    runtime: Runtime,
    context: SessionContext,
    logical_plan: LogicalPlan,
}

impl PreparedDeferredHistory {
    fn fresh_plan(&self) -> Arc<dyn ExecutionPlan> {
        self.runtime
            .block_on(
                self.context
                    .state()
                    .create_physical_plan(&self.logical_plan),
            )
            .expect("Deferred-history physical plan must prepare")
    }

    fn execute(&self, plan: Arc<dyn ExecutionPlan>) -> usize {
        self.runtime
            .block_on(collect(plan, self.context.task_ctx()))
            .expect("preflighted Deferred-history plan must execute")
            .iter()
            .map(RecordBatch::num_rows)
            .sum()
    }
}

fn prepare_deferred_history(case: DeferredHistoryCase) -> PreparedDeferredHistory {
    let runtime = Runtime::new().expect("Deferred-history benchmark runtime must build");
    let mut config = MatchRecognizeConfig::default();
    config.limits.yield_slice_micros = 0;
    let (context, logical_plan) = runtime
        .block_on(async {
            let context =
                setup_datafusion_context_with_mr_config(Some(1), config).await?;
            let batch = deferred_history_batch(case)?;
            let table = MemTable::try_new(batch.schema(), vec![vec![batch]])?
                .with_sort_order(vec![vec![col("ord").sort(true, true)]]);
            context.register_table("deferred_events", Arc::new(table))?;
            let logical_plan = context.sql(&case.sql()).await?.logical_plan().clone();
            Ok::<_, datafusion::common::DataFusionError>((context, logical_plan))
        })
        .expect("Deferred-history logical plan must prepare");
    PreparedDeferredHistory {
        case,
        runtime,
        context,
        logical_plan,
    }
}

fn preflight_deferred_history(prepared: &PreparedDeferredHistory) {
    let mut contract = None;
    prepared
        .logical_plan
        .apply(|plan| {
            if let LogicalPlan::Extension(extension) = plan
                && let Some(node) =
                    extension.node.as_any().downcast_ref::<MatchRecognize>()
            {
                if contract.is_some() {
                    return datafusion::common::plan_err!(
                        "multiple MATCH_RECOGNIZE nodes"
                    );
                }
                let routed = compile_match_program(
                    match_recognize_program(node),
                    node.input().schema().as_ref(),
                    MatchCompilerOptions::default(),
                )?;
                contract =
                    Some((routed.deferred().cloned(), node.schema().as_arrow().clone()));
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .expect("Deferred-history compiler contract must be observable");
    let (deferred, output_schema) = contract.expect("no MATCH_RECOGNIZE node");
    let deferred =
        deferred.expect("Deferred-history case must retain a Deferred program");
    assert_eq!(
        deferred.has_lookahead(),
        prepared.case == DeferredHistoryCase::ResidualLookahead,
        "{} changed its lookahead contract",
        prepared.case.id()
    );

    if prepared.case == DeferredHistoryCase::WideProjected {
        let retained_padding = output_schema
            .fields()
            .iter()
            .filter(|field| field.name().starts_with("pad_"))
            .count();
        assert_eq!(
            retained_padding,
            DEFERRED_WIDE_INPUT_COLUMNS - 4,
            "wide output must retain every padding column before matching"
        );
        assert!(
            deferred
                .history_schema()
                .fields()
                .iter()
                .any(|field| field.name() == "value"),
            "wide Deferred history lost its one referenced input value"
        );
        assert!(
            deferred
                .history_schema()
                .fields()
                .iter()
                .all(|field| !field.name().starts_with("pad_")),
            "wide Deferred history retained unreferenced padding"
        );
    }

    if prepared.case == DeferredHistoryCase::PredicateFanout {
        assert_eq!(
            deferred.operations().len(),
            1,
            "fan-out predicates must share one Deferred aggregate operation"
        );
        assert_eq!(
            deferred.predicates().iter().flatten().count(),
            4,
            "fan-out case must retain four Deferred symbol predicates"
        );
    }

    let plan = prepared.fresh_plan();
    let plan_text = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        plan_text.contains("deferred_evaluator=[stateful]"),
        "{} lost its physical Deferred evaluator:\n{plan_text}",
        prepared.case.id()
    );
    assert_eq!(
        prepared.execute(Arc::clone(&plan)),
        prepared.case.expected_output_rows(),
        "{} changed its output oracle",
        prepared.case.id()
    );
    let observation = support::observe_executed_match_plan(plan.as_ref());
    assert_eq!(observation.match_operator_count, 1);
    assert!(
        observation.routes.contains("evaluator.deferred"),
        "{} did not execute Deferred work: {:?}",
        prepared.case.id(),
        observation.routes
    );
}

fn bench_deferred_history(c: &mut Criterion) {
    let mut group = c.benchmark_group("row_loop/deferred_history");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    group.throughput(Throughput::Elements(DEFERRED_HISTORY_ROWS as u64));
    for case in DeferredHistoryCase::ALL {
        group.bench_function(case.id(), |b| {
            let prepared = prepare_deferred_history(case);
            preflight_deferred_history(&prepared);
            b.iter_batched(
                || prepared.fresh_plan(),
                |plan| black_box(prepared.execute(plan)),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group! { name = benches; config = support::criterion(); targets = bench_deferred_history }
criterion_main!(benches);
