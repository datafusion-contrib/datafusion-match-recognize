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

//! Physical static matching and selected-output execution, shared by both builds.
mod support;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use datafusion::arrow::array::{Int32Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::physical_plan::{collect, execution_plan::reset_plan_states};
use datafusion_match_recognize::new_match_recognize_context;
use std::hint::black_box;
use std::sync::Arc;
use tokio::runtime::Runtime;

fn static_row_loop(c: &mut Criterion) {
    let runtime = Runtime::new().unwrap();
    for (name, pattern) in [("terminal", "A+"), ("lane", "A B+"), ("general", "A $")] {
        let context = new_match_recognize_context(
            SessionStateBuilder::new().with_default_features(),
        )
        .unwrap();
        context
            .register_batch(
                "input",
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Field::new(
                        "seq",
                        DataType::Int32,
                        false,
                    )])),
                    vec![Arc::new(Int32Array::from_iter_values(1..=1000))],
                )
                .unwrap(),
            )
            .unwrap();
        let defines = match name {
            "terminal" => "A AS seq > 0",
            "lane" => "A AS seq % 3 = 1, B AS seq % 3 = 2",
            _ => "A AS seq > 0",
        };
        let skip = if name == "terminal" {
            "AFTER MATCH SKIP TO NEXT ROW"
        } else {
            "AFTER MATCH SKIP PAST LAST ROW"
        };
        let sql = format!(
            "SELECT first_seq, n FROM input MATCH_RECOGNIZE (
 ORDER BY seq MEASURES FIRST(seq) AS first_seq, COUNT(*) AS n ONE ROW PER MATCH
 {skip} PATTERN ({pattern}) DEFINE {defines})"
        );
        let plan = runtime.block_on(async {
            context
                .sql(&sql)
                .await
                .unwrap()
                .create_physical_plan()
                .await
                .unwrap()
        });
        let expected = runtime
            .block_on(collect(plan.clone(), context.task_ctx()))
            .unwrap();
        let mut actual_rows = Vec::new();
        for batch in &expected {
            let first = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let count = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            actual_rows.extend(first.iter().zip(count.iter()));
        }
        let mut expected_rows = match name {
            "terminal" => (1..=1_000)
                .map(|first| (Some(first), Some(i64::from(1_001 - first))))
                .collect::<Vec<_>>(),
            "lane" => (0..333)
                .map(|group| (Some(3 * group + 1), Some(2)))
                .collect(),
            _ => vec![(Some(1_000), Some(1))],
        };
        // This query has no output ORDER BY; compare every typed value as a
        // multiset while leaving physical output ordering outside its contract.
        actual_rows.sort_unstable();
        expected_rows.sort_unstable();
        assert_eq!(
            actual_rows, expected_rows,
            "{name}: FIRST(seq) and COUNT(*)"
        );
        let observation = support::observe_executed_match_plan(plan.as_ref());
        let scan = if name == "general" {
            "scan.generic"
        } else {
            "scan.specialized"
        };
        assert!(observation.routes.contains(scan), "{name}: {observation:?}");
        if name == "terminal" {
            assert!(
                observation.routes.contains("path.compact"),
                "{name}: {observation:?}"
            );
        }
        c.bench_function(&format!("row_loop/static/{name}"), |b| {
            b.iter_batched(
                // DataFusion exchanges own one execution's partition
                // channels. Give every iteration fresh physical state.
                || reset_plan_states(Arc::clone(&plan)).unwrap(),
                |fresh| {
                    let batches = runtime
                        .block_on(collect(fresh, context.task_ctx()))
                        .unwrap();
                    black_box(batches);
                },
                BatchSize::SmallInput,
            )
        });
    }
}
criterion_group! { name = benches; config = support::criterion(); targets = static_row_loop }
criterion_main!(benches);
