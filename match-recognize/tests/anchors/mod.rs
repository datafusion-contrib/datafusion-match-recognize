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

//! Packed anchors must preserve candidate starts, publication and demanded errors.

use super::*;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::col;
use futures::StreamExt;

const ANCHORS: [i32; 3] = [256, 513, 770];
const SIZES: [usize; 6] = [1, 2, 3, 7, 64, 8192];
const BOUNDED: &str = "SELECT lo, hi FROM events MATCH_RECOGNIZE (
    ORDER BY seq ASC NULLS LAST MEASURES FIRST(seq) AS lo, LAST(seq) AS hi
    ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A{1,4} (B|C))
    DEFINE A AS pulse >= 0, B AS mark = 1, C AS mark = 2)";

fn register_events(ctx: &SessionContext, batch_size: usize) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int32, false),
        Field::new("mark", DataType::Int32, false),
        Field::new("pulse", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..1024)),
            Arc::new(Int32Array::from_iter_values((0..1024).map(
                |seq| match seq {
                    256 | 770 => 1,
                    513 => 2,
                    _ => 0,
                },
            ))),
            Arc::new(Int32Array::from_iter_values((0..1024).map(|seq| {
                if ANCHORS.iter().any(|&r| (r - 4..=r).contains(&seq)) {
                    1
                } else {
                    (seq * 37 % 13) - 5
                }
            }))),
        ],
    )
    .unwrap();
    // Anchor 256 is the first row after a 256-row open input head. The previous
    // four starts can all match it. Small SQL batch sizes also split these paths.
    let size = batch_size.min(256);
    let batches = (0..batch.num_rows())
        .step_by(size)
        .map(|start| batch.slice(start, size.min(batch.num_rows() - start)))
        .collect();
    let table = MemTable::try_new(schema, vec![batches])
        .unwrap()
        .with_sort_order(vec![vec![col("seq").sort(true, false)]]);
    ctx.register_table("events", Arc::new(table)).unwrap();
}

async fn force_general(ctx: &SessionContext) {
    ctx.sql("SET match_recognize.diagnostics.disable_compact_paths = true")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
}

#[tokio::test]
async fn sparse_disjunction_preserves_every_overlapping_start_across_open_heads() {
    let expected: Vec<_> = ANCHORS
        .iter()
        .flat_map(|&r| (r - 4..r).map(move |start| format!("{start} {r}")))
        .collect();
    let predicates = ["mark = 2", "mark = 2 AND seq > FIRST(A.seq)"];
    for size in SIZES {
        for (disable_anchors, general) in [(false, false), (true, false), (true, true)] {
            let ctx = context_with_absence_options(size, true, disable_anchors, true);
            register_events(&ctx, size);
            if general {
                force_general(&ctx).await;
            }
            for predicate in predicates {
                let sql = BOUNDED.replace("C AS mark = 2", &format!("C AS {predicate}"));
                assert_eq!(
                    rows(&ctx, &sql).await,
                    expected,
                    "size={size} disable_anchors={disable_anchors} general={general} {predicate}"
                );
            }
        }
    }
}

#[tokio::test]
async fn sparse_windows_respect_pattern_semantics_and_unproved_guards() {
    // A General execution provides the reference rows, including classifier
    // order, excluded rows, empty/unmatched publication and match numbering.
    let reference = context_with_absence_options(8192, true, true, true);
    force_general(&reference).await;
    register_events(&reference, 256);
    let all = |pattern: &str, mode: &str, define: &str| {
        format!(
            "SELECT seq, cls, mn FROM events MATCH_RECOGNIZE (ORDER BY seq ASC NULLS LAST
         MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn ALL ROWS PER MATCH {mode}
         PATTERN ({pattern}) DEFINE {define}) ORDER BY mn,seq"
        )
    };
    let defs = "A AS pulse >= 0, B AS mark = 1, C AS mark = 2";
    let queries = [
        // The static disjunction is absent at most rows, but C's OR may
        // succeed on a purely stateful predicate even when its static bit is 0.
        BOUNDED.replace("C AS mark = 2", "C AS mark = 2 OR seq > FIRST(A.seq)"),
        BOUNDED.replace("C AS mark = 2", "C AS seq > FIRST(A.seq)"),
        all("(A? (B|C)){2,}", "WITH UNMATCHED ROWS", defs),
        all("(A? (B|C))?", "SHOW EMPTY MATCHES", defs),
        all(
            "PERMUTE(A, B) ({- C -})",
            "",
            "A AS pulse >= 0, B AS mark != 0, C AS pulse >= 0",
        ),
        all(
            "^ A* (B|C) A* $",
            "",
            "A AS seq >= 0, B AS mark = 1, C AS mark = 2",
        ),
    ];
    for sql in queries {
        let expected = rows(&reference, &sql).await;
        assert!(!expected.is_empty(), "{sql}");
        for size in SIZES {
            let ctx = context_with_absence_options(size, true, false, true);
            register_events(&ctx, size);
            assert_eq!(rows(&ctx, &sql).await, expected, "size={size} {sql}");
        }
    }
}

#[tokio::test]
async fn missing_trailing_anchor_still_demands_errors_on_reached_edges() {
    let query = |start, predicate| {
        format!(
            "SELECT lo FROM events MATCH_RECOGNIZE (ORDER BY seq ASC NULLS LAST
         MEASURES FIRST(seq) AS lo ONE ROW PER MATCH PATTERN (A B C)
         DEFINE A AS seq = {start}, B AS {predicate}, C AS mark = 2)"
        )
    };
    for disabled in [false, true] {
        let ctx = context_with_absence_options(8192, true, disabled, true);
        register_events(&ctx, 256);
        if disabled {
            force_general(&ctx).await;
        }
        for predicate in [
            "10 / (seq - 501) > 0",
            "COUNT(A.*) >= 1 AND 10 / (seq - 501) > 0",
        ] {
            for (start, is_error) in [(500, true), (501, false)] {
                let result = ctx
                    .sql(&query(start, predicate))
                    .await
                    .unwrap()
                    .collect()
                    .await;
                if is_error {
                    let error = result.unwrap_err().to_string();
                    assert!(error.to_lowercase().contains("divide by zero"), "{error}");
                } else {
                    assert!(result.unwrap().iter().all(|b| b.num_rows() == 0));
                }
            }
        }
    }
}

#[tokio::test]
async fn anchor_query_releases_memory_on_completion_drop_and_exhaustion() {
    for limit in [1, 1 << 24] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build()
            .unwrap();
        let ctx = new_match_recognize_context(
            SessionStateBuilder::new()
                .with_default_features()
                .with_runtime_env(Arc::new(runtime))
                .with_config(
                    SessionConfig::new()
                        .with_target_partitions(1)
                        .with_batch_size(64),
                ),
        )
        .unwrap();
        register_events(&ctx, 256);
        // Keep enough matches for a second output batch when cancelling
        // consumption after the first. The sparse disjunction remains required.
        let frame = ctx
            .sql(&BOUNDED.replace("mark = 2", "mark = 0"))
            .await
            .unwrap();
        if limit == 1 {
            let err = frame.collect().await.unwrap_err();
            assert!(
                matches!(
                    err.find_root(),
                    datafusion::error::DataFusionError::ResourcesExhausted(_)
                ),
                "{err}"
            );
        } else {
            let completed = frame.clone().collect().await.unwrap();
            assert!(
                completed
                    .iter()
                    .map(|batch| batch.num_rows())
                    .sum::<usize>()
                    > 64
            );
            assert_eq!(pool.reserved(), 0);
            let mut stream = frame.execute_stream().await.unwrap();
            assert!(stream.next().await.unwrap().unwrap().num_rows() > 0);
            drop(stream);
        }
        assert_eq!(pool.reserved(), 0);
    }
}
