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

//! Static execution must preserve the SQL contract across physical input heads.

#![cfg(feature = "sql")]

use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{Array, Int32Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};

mod anchors;

fn context(batch_size: usize, sequential: bool) -> SessionContext {
    context_with_absence_options(batch_size, sequential, false, false)
}

fn context_with_absence_options(
    batch_size: usize,
    sequential: bool,
    disable_runtime_absence: bool,
    disable_statistics_absence: bool,
) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_batch_size(batch_size)
        .with_target_partitions(2);
    let mut matching = MatchRecognizeConfig::default();
    matching.diagnostics.disable_parallel_no_partition = sequential;
    matching.diagnostics.disable_pattern_optimizer = disable_runtime_absence;
    matching.diagnostics.disable_statistics_absence_pruning = disable_statistics_absence;
    matching.scheduler.parallel_no_partition_min_rows_per_task = 2;
    // Short slices exercise suspension during preparation and output, too.
    matching.limits.yield_slice_micros = 1;
    config.options_mut().extensions.insert(matching);
    new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(config),
    )
    .unwrap()
}

async fn physical_plan_text(ctx: &SessionContext, sql: &str) -> String {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string()
}

async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let batches = tokio::time::timeout(Duration::from_secs(15), async {
        ctx.sql(sql).await.unwrap().collect().await.unwrap()
    })
    .await
    .expect("static execution must make progress");
    batches
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(|row| {
                batch
                    .columns()
                    .iter()
                    .map(|column| {
                        if column.is_null(row) {
                            "NULL".to_owned()
                        } else {
                            array_value_to_string(column.as_ref(), row).unwrap()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
        })
        .collect()
}

#[tokio::test]
async fn all_rows_sql_literal_counts_reuse_sequence_without_a_window() {
    let ctx = context(2, true);
    for (count, uses_value, expected) in [
        ("COUNT(*)", false, ["1 1", "2 2", "3 3"]),
        ("COUNT(7)", false, ["1 1", "2 2", "3 3"]),
        ("COUNT(v)", true, ["1 1", "2 1", "3 2"]),
    ] {
        let sql = format!(
            "WITH t(id,v) AS (VALUES (1,10),(2,NULL),(3,30))
             SELECT id,n FROM t MATCH_RECOGNIZE (
                 ORDER BY id MEASURES {count} AS n
                 ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS TRUE
             ) ORDER BY id"
        );
        let dataframe = ctx.sql(&sql).await.unwrap();
        assert_eq!(dataframe.schema().field(1).data_type(), &DataType::Int64);
        assert!(!dataframe.schema().field(1).is_nullable());
        let plan = dataframe.create_physical_plan().await.unwrap();
        let display = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert!(display.contains("MatchRecognizePatternExec"), "{display}");
        assert_eq!(
            display.contains("StreamingMatchWindowExec"),
            uses_value,
            "{count}: {display}"
        );
        assert_eq!(rows(&ctx, &sql).await, expected, "{count}");
    }
}

#[tokio::test]
async fn settlement_labels_and_amounts_share_packed_symbol_masks() {
    let ctx = context(2, true);
    // Exercise two Arrow types, reversed operands and a NULL between matches.
    ctx.sql(
        "CREATE TABLE invoice_status AS SELECT seq, stage, CAST(amount AS DECIMAL(12,2)) AS amount FROM (VALUES
         (1,'draft',7.00),(2,'billed',5.00),(3,'pending',NULL),
         (4,'sent',150.00),(5,'sent',225.00),(6,'billed',20.50)
         ) t(seq,stage,amount)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let sql = "SELECT seq,role,mn FROM invoice_status MATCH_RECOGNIZE (
        ORDER BY seq MEASURES CLASSIFIER() AS role,MATCH_NUMBER() AS mn
        ALL ROWS PER MATCH PATTERN ((billed|paid)+)
        DEFINE billed AS stage='billed', paid AS CAST(100 AS DECIMAL(12,2)) < amount)
        ORDER BY seq";
    for query in [
        sql.to_owned(),
        sql.replace("stage='billed'", "stage LIKE 'bill%d'"),
    ] {
        let display = physical_plan_text(&ctx, &query).await;
        // The decimal predicate stays packed even when LIKE remains an input
        // Boolean column consumed by the shared classifier.
        assert!(
            display.contains("static_input=PackedComparisons"),
            "{display}"
        );
        assert_eq!(
            rows(&ctx, &query).await,
            ["2 billed 1", "4 paid 2", "5 paid 2", "6 billed 2"]
        );
    }
}

#[tokio::test]
async fn packed_start_and_presence_proofs_stay_inside_each_partition() {
    use datafusion::arrow::array::StringArray;
    let schema = Arc::new(Schema::new(vec![
        Field::new("account", DataType::Int32, false),
        Field::new("seq", DataType::Int32, false),
        Field::new("event", DataType::Utf8, true),
        Field::new("amount", DataType::Int32, true),
    ]));
    let coords: Vec<_> = (0..4)
        .flat_map(|key| (0..130).map(move |seq| (key, seq)))
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(coords.iter().map(|&(p, _)| p))),
            Arc::new(Int32Array::from_iter_values(coords.iter().map(|&(_, r)| r))),
            Arc::new(StringArray::from_iter(coords.iter().map(
                |&(p, r)| match (p, r) {
                    (0, _) | (2, 65 | 129) => Some("open"),
                    (_, 47) => None,
                    _ => Some("hold"),
                },
            ))),
            Arc::new(Int32Array::from_iter(coords.iter().map(|&(p, r)| {
                match (p, r) {
                    (1, _) | (2, 66) | (3, 0) => Some(9),
                    (_, 47) => None,
                    _ => Some(1),
                }
            }))),
        ],
    )
    .unwrap();
    // Each of the first two whole keys is missing a different mandatory
    // symbol. Key 2 crosses a 64-row guard chunk; its final A must not take
    // key 3's B. Small batches split the valid pair across replay windows.
    for size in [1, 1024] {
        let ctx = context_with_absence_options(size, true, false, true);
        ctx.register_table(
            "ledger",
            Arc::new(
                MemTable::try_new(Arc::clone(&schema), vec![vec![batch.clone()]])
                    .unwrap(),
            ),
        )
        .unwrap();
        let sql="SELECT account, first_seq, last_seq FROM ledger MATCH_RECOGNIZE (
            PARTITION BY account ORDER BY seq MEASURES FIRST(seq) AS first_seq,LAST(seq) AS last_seq
            ONE ROW PER MATCH PATTERN (A B) DEFINE A AS event='open',B AS amount=9) ORDER BY account,first_seq";
        let plan = physical_plan_text(&ctx, sql).await;
        assert!(plan.contains("static_input=PackedComparisons"), "{plan}");
        assert_eq!(rows(&ctx, sql).await, ["2 65 66"]);
        let unmatched="SELECT account, COUNT(*) total,COUNT(cls) selected FROM ledger MATCH_RECOGNIZE (
            PARTITION BY account ORDER BY seq MEASURES CLASSIFIER() AS cls
            ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A B)
            DEFINE A AS event='open',B AS amount=9) GROUP BY account ORDER BY account";
        assert_eq!(
            rows(&ctx, unmatched).await,
            ["0 130 0", "1 130 0", "2 130 2", "3 130 0"]
        );
    }
}

#[tokio::test]
async fn packed_text_comparisons_preserve_nulls_and_close_thresholds() {
    let ctx = context(4, true);
    for ty in ["Utf8", "Utf8View"] {
        let sql = format!(
            "WITH t AS (
                SELECT id,arrow_cast(label,'{ty}') AS label FROM (VALUES
                (1,'shipping-001'),(2,NULL),(3,'shipping-001'),(4,'shipping-001'),
                (5,'shipping-002'),(6,''),(7,'é'),(8,'東京')) v(id,label))
             SELECT id,role FROM t MATCH_RECOGNIZE (
                 ORDER BY id MEASURES CLASSIFIER() AS role ALL ROWS PER MATCH
                 PATTERN (exact|lower_label|higher_label|unknown_label)
                 DEFINE exact AS label='shipping-001', lower_label AS label<'shipping-002',
                        higher_label AS 'shipping-002'<=label, unknown_label AS id>0)
             ORDER BY id"
        );
        let plan = physical_plan_text(&ctx, &sql).await;
        assert!(
            plan.contains("static_input=PackedComparisons"),
            "{ty}:\n{plan}"
        );
        assert_eq!(
            rows(&ctx, &sql).await,
            [
                "1 exact",
                "2 unknown_label",
                "3 exact",
                "4 exact",
                "5 higher_label",
                "6 lower_label",
                "7 higher_label",
                "8 higher_label"
            ],
            "{ty}"
        );
    }
}

#[tokio::test]
async fn packed_integer_intervals_include_the_minimum_and_maximum() {
    let ctx = context(2, true);
    let input = "WITH t(id,v) AS (VALUES (1,CAST('-9223372036854775808' AS BIGINT)),
        (2,CAST(-1 AS BIGINT)),(3,CAST('9223372036854775807' AS BIGINT)),(4,NULL))";
    for (pattern, rules, expected) in [
        (
            "present|below_minimum",
            "present AS v>=CAST('-9223372036854775808' AS BIGINT),
             below_minimum AS v<CAST('-9223372036854775808' AS BIGINT)",
            ["1 present", "2 present", "3 present"],
        ),
        (
            "lo|hi|middle",
            "lo AS v=CAST('-9223372036854775808' AS BIGINT), hi AS v=CAST('9223372036854775807' AS BIGINT), middle AS v>=CAST('-9223372036854775808' AS BIGINT)",
            ["1 lo", "2 middle", "3 hi"],
        ),
    ] {
        let sql = format!("{input} SELECT id,role FROM t MATCH_RECOGNIZE (
            ORDER BY id MEASURES CLASSIFIER() AS role ALL ROWS PER MATCH OMIT EMPTY MATCHES
            PATTERN ({pattern}) DEFINE {rules}) ORDER BY id");
        let plan = rows(&ctx, &format!("EXPLAIN {sql}")).await.join("\n");
        assert!(plan.contains("static_input=PackedComparisons"), "{plan}");
        assert_eq!(rows(&ctx, &sql).await, expected);
    }
}

#[tokio::test]
async fn packed_comparisons_treat_both_signs_of_zero_as_equal() {
    let ctx = context(2, true);
    let sql = "WITH t(id, v) AS (VALUES (1,CAST('-0.0' AS DOUBLE)), (2,CAST('0.0' AS DOUBLE)),
        (3,CAST('NaN' AS DOUBLE)), (4,CAST(NULL AS DOUBLE)))
        SELECT id,role FROM t MATCH_RECOGNIZE (ORDER BY id MEASURES CLASSIFIER() AS role
        ALL ROWS PER MATCH PATTERN ((zero_value|higher)+)
        DEFINE zero_value AS v=CAST('-0.0' AS DOUBLE), higher AS v>CAST('Infinity' AS DOUBLE))
        ORDER BY id";
    let display = physical_plan_text(&ctx, sql).await;
    assert!(
        display.contains("static_input=PackedComparisons"),
        "{display}"
    );
    assert_eq!(
        rows(&ctx, sql).await,
        ["1 zero_value", "2 zero_value", "3 higher"]
    );
}

#[tokio::test]
async fn ordered_inventory_offsets_match_independent_window_results() {
    for batch_size in [2, 7] {
        let ctx = context(batch_size, false);
        let setup = "CREATE TABLE receipts AS SELECT seq,
            CASE WHEN seq < 9 THEN 'east' WHEN seq < 17 THEN NULL ELSE 'west' END AS location,
            CAST((seq*13)%19 AS DECIMAL(8,2)) AS price,
            CAST((seq*7)%17 AS DECIMAL(8,2)) AS bid,
            CAST(CASE WHEN seq%7=0 THEN NULL ELSE (seq*5)%11 END AS INTEGER) AS qty,
            CASE WHEN seq%6=0 THEN 'closed' ELSE 'open' END AS state
            FROM range(1,27) AS t(seq)";
        ctx.sql(setup).await.unwrap().collect().await.unwrap();
        let sql = "SELECT seq,action FROM receipts MATCH_RECOGNIZE (
            PARTITION BY location ORDER BY seq DESC MEASURES CLASSIFIER() AS action
            ALL ROWS PER MATCH PATTERN (discount|arrival|missing|closed|ordinary)
            DEFINE discount AS price < PREV(bid,2), arrival AS NEXT(qty,1) > qty,
                   missing AS NEXT(qty,2) IS NULL, closed AS state='closed', ordinary AS TRUE)
            ORDER BY seq";
        let oracle = "SELECT seq, CASE WHEN price < previous_bid THEN 'discount'
            WHEN following_qty > qty THEN 'arrival' WHEN second_qty IS NULL THEN 'missing'
            WHEN state='closed' THEN 'closed' ELSE 'ordinary' END FROM
            (SELECT *,LAG(bid,2) OVER (PARTITION BY location ORDER BY seq DESC) previous_bid,
            LEAD(qty,1) OVER (PARTITION BY location ORDER BY seq DESC) following_qty,
            LEAD(qty,2) OVER (PARTITION BY location ORDER BY seq DESC) second_qty FROM receipts) w ORDER BY seq";
        for (query, reference) in [
            (sql.to_owned(), oracle.to_owned()),
            (
                sql.replace(
                    "price < PREV(bid,2)",
                    "price < PREV(bid,2) AND qty IS NOT NULL",
                ),
                oracle.replace(
                    "price < previous_bid",
                    "price < previous_bid AND qty IS NOT NULL",
                ),
            ),
            (
                sql.replace("PARTITION BY location ", ""),
                oracle.replace("PARTITION BY location ", ""),
            ),
        ] {
            let display = physical_plan_text(&ctx, &query).await;
            assert!(
                display.contains("static_input=PackedNavigation"),
                "{display}"
            );
            assert!(!display.contains("WindowAggExec"), "{display}");
            assert!(!display.contains("HaloChunkExec"), "{display}");
            assert_eq!(
                rows(&ctx, &query).await,
                rows(&ctx, &reference).await,
                "{query}"
            );
        }
    }
}

#[tokio::test]
async fn closed_store_emits_before_open_store_has_enough_following_rows() {
    use datafusion::arrow::datatypes::SchemaRef;
    use datafusion::catalog::streaming::StreamingTable;
    use datafusion::execution::TaskContext;
    use datafusion::logical_expr::col;
    use datafusion::physical_plan::SendableRecordBatchStream;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::streaming::PartitionStream;
    use futures::{StreamExt, stream};

    #[derive(Debug)]
    struct OpenStores {
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
    }
    impl PartitionStream for OpenStores {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }
        fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                stream::iter(self.batches.clone())
                    .then(|batch| async move {
                        // Each requested batch arrives after a real upstream Pending.
                        tokio::task::yield_now().await;
                        Ok(batch)
                    })
                    .chain(stream::pending()),
            ))
        }
    }
    let ctx = context(2, true);
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("store", DataType::Int32, false),
        Field::new("seq", DataType::Int32, false),
    ]));
    let batch = |stores: Vec<i32>, seq: Vec<i32>| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(stores)),
                Arc::new(Int32Array::from(seq)),
            ],
        )
        .unwrap()
    };
    // The first batch ends inside store 0; the next closes stores 0 and 1
    // but offers just one row of store 2. Upstream never reports EOF.
    let source = OpenStores {
        schema: Arc::clone(&schema),
        batches: vec![
            batch(vec![0, 0], vec![1, 2]),
            batch(vec![0, 1, 1, 2], vec![3, 1, 2, 1]),
        ],
    };
    let table = StreamingTable::try_new(schema, vec![Arc::new(source)])
        .unwrap()
        .with_sort_order(vec![
            col("store").sort(true, false),
            col("seq").sort(true, false),
        ]);
    ctx.register_table("stores", Arc::new(table)).unwrap();
    // Views expose an ordinary SQL window (NTH_VALUE stays in WindowAggExec)
    // alongside an absorbable view-wrapped LEAD for comparison with matcher-private NEXT.
    ctx.sql(
        "CREATE VIEW ordered_stores AS SELECT store, seq, NTH_VALUE(seq,101) OVER (
        PARTITION BY store ORDER BY seq ROWS BETWEEN CURRENT ROW AND 100 FOLLOWING
    ) AS following_seq FROM stores",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx.sql("CREATE VIEW ordered_stores_lead AS SELECT store, seq, LEAD(seq,100,CAST(-1 AS INT)) OVER (
        PARTITION BY store ORDER BY seq ROWS BETWEEN CURRENT ROW AND 100 FOLLOWING
    ) AS following_seq FROM stores")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    for (source, predicate, packed) in [
        ("stores", "NEXT(seq,100) IS NULL", true),
        ("stores", "NEXT(seq,100) IS NULL AND seq >= 0", true),
        ("ordered_stores_lead", "following_seq = -1", true),
        ("ordered_stores", "following_seq IS NULL", false),
    ] {
        let sql = format!("SELECT store, seq FROM {source} MATCH_RECOGNIZE (
            PARTITION BY store ORDER BY seq ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS {predicate})");
        let frame = ctx.sql(&sql).await.unwrap();
        let plan = frame.clone().create_physical_plan().await.unwrap();
        let display = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert_eq!(
            display.contains("static_input=PackedNavigation"),
            packed,
            "{display}"
        );
        assert_eq!(display.contains("WindowAggExec"), !packed, "{display}");
        let mut batches = frame.execute_stream().await.unwrap();
        let first_store = tokio::time::timeout(Duration::from_secs(2), async {
            let mut rows = Vec::new();
            while rows.len() < 3 {
                let batch = batches.next().await.unwrap().unwrap();
                for row in 0..batch.num_rows() {
                    rows.push((
                        array_value_to_string(batch.column(0), row).unwrap(),
                        array_value_to_string(batch.column(1), row).unwrap(),
                    ));
                }
            }
            rows
        })
        .await
        .unwrap_or_else(|_| panic!("closed store deferred by the open tail: {display}"));
        assert_eq!(
            &first_store[..3],
            &[
                ("0".into(), "1".into()),
                ("0".into(), "2".into()),
                ("0".into(), "3".into())
            ],
            "{display}"
        );
    }
}

#[tokio::test]
async fn demanded_next_reads_verified_rows_beyond_the_current_head() {
    let ctx = context(1, true);
    rows(
        &ctx,
        "CREATE TABLE readings AS SELECT value AS seq,
        CAST(CASE WHEN value % 7 = 0 THEN NULL WHEN value % 3 = 0 THEN '2024-02-29'
             ELSE '2024-03-01' END AS TIMESTAMP(3)) AS x FROM generate_series(1,17)",
    )
    .await;
    let sql = "SELECT id FROM readings MATCH_RECOGNIZE (ORDER BY seq
        MEASURES FIRST(A.seq) AS id ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
        PATTERN (A+) DEFINE A AS x = CAST('2024-03-01' AS TIMESTAMP(3))
        AND NEXT(x, 1, CAST('2024-03-01' AS TIMESTAMP(3))) = CAST('2024-03-01' AS TIMESTAMP(3)))
        ORDER BY id";
    // Rows 8 and 13 precede a different value and NULL respectively. Only the
    // final row 17 may use the March 1 default.
    assert_eq!(rows(&ctx, sql).await, ["1", "4", "10", "16", "17"]);
}

#[tokio::test]
async fn physical_offsets_release_batches_from_closed_partitions() {
    use datafusion::arrow::array::StringArray;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::logical_expr::col;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .build()
        .unwrap();
    let ctx = new_match_recognize_context(
        SessionStateBuilder::new()
            .with_default_features()
            .with_config(
                SessionConfig::new()
                    .with_batch_size(64)
                    .with_target_partitions(1),
            )
            .with_runtime_env(Arc::new(runtime)),
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("seq", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let text = "x".repeat(2048);
    // Each group has its own large Arrow value buffer. The entire input exceeds
    // the pool, but both directions can resolve once the next key arrives.
    let batches = (0..40)
        .map(|p| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![p; 64])),
                    Arc::new(Int32Array::from_iter_values(0..64)),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                        text.as_str(),
                        64,
                    ))),
                ],
            )
            .unwrap()
        })
        .collect();
    let table = MemTable::try_new(schema, vec![batches])
        .unwrap()
        .with_sort_order(vec![vec![
            col("p").sort(true, false),
            col("seq").sort(true, false),
        ]]);
    ctx.register_table("events", Arc::new(table)).unwrap();
    let sql = "SELECT COUNT(*) FROM events MATCH_RECOGNIZE (
        PARTITION BY p ORDER BY seq ALL ROWS PER MATCH PATTERN (A|B)
        DEFINE A AS PREV(payload,10000) IS NULL,B AS NEXT(payload,10000) IS NOT NULL)";
    let display = physical_plan_text(&ctx, sql).await;
    assert!(
        display.contains("static_input=PackedNavigation"),
        "{display}"
    );
    assert!(
        !display.contains("SortExec") && !display.contains("WindowAggExec"),
        "{display}"
    );
    assert_eq!(rows(&ctx, sql).await, ["2560"]);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn static_greedy_matches_cross_heads_and_reset_partition_numbers() {
    use datafusion::prelude::col;

    for batch_size in [1, 2, 8] {
        let ctx = context(batch_size, true);
        ctx.sql("SET datafusion.execution.target_partitions = 1")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        ctx.sql("SET datafusion.execution.coalesce_batches = false")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int32, false),
            Field::new("seq", DataType::Int32, false),
            Field::new("price", DataType::Int32, false),
        ]));
        // A single SQL partition spans distinct incoming Arrow batches. The
        // second SQL partition starts inside the third batch.
        let mut batches = Vec::new();
        for (p, seq, price) in [
            (vec![1, 1], vec![1, 2], vec![10, 12]),
            (vec![1], vec![3], vec![11]),
            (vec![1, 2], vec![4, 1], vec![13, 20]),
            (vec![2], vec![2], vec![25]),
        ] {
            batches.push(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int32Array::from(p)),
                        Arc::new(Int32Array::from(seq)),
                        Arc::new(Int32Array::from(price)),
                    ],
                )
                .unwrap(),
            );
        }
        let table = MemTable::try_new(schema, vec![batches])
            .unwrap()
            .with_sort_order(vec![vec![
                col("p").sort(true, false),
                col("seq").sort(true, false),
            ]]);
        ctx.register_table("ticks", Arc::new(table)).unwrap();
        let sql = "SELECT p, mn, first_seq, last_seq, n, total FROM ticks
                   MATCH_RECOGNIZE (PARTITION BY p ORDER BY seq
                     MEASURES MATCH_NUMBER() AS mn, FIRST(A.seq) AS first_seq,
                       LAST(A.seq) AS last_seq, COUNT(A.*) AS n, SUM(A.price) AS total
                     ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A+)
                     DEFINE A AS PREV(price) IS NULL OR price >= PREV(price))
                   ORDER BY p, mn";
        assert_eq!(
            rows(&ctx, sql).await,
            ["1 1 1 2 2 22", "1 2 4 4 1 13", "2 1 1 2 2 45"],
            "batch size {batch_size}"
        );
        let analyzed = rows(&ctx, &format!("EXPLAIN ANALYZE {sql}"))
            .await
            .join(" ");
        let (_, matcher) = analyzed
            .split_once("MatchRecognizePatternExec:")
            .expect("missing matcher in EXPLAIN ANALYZE");
        let expected_input_batches = if batch_size == 1 { 6 } else { 4 };
        assert!(
            matcher.contains(&format!("input_batches={expected_input_batches},")),
            "batch size {batch_size}: {analyzed}"
        );
        assert!(!matcher.contains("SortExec"), "{analyzed}");
        assert!(!matcher.contains("SortPreservingMergeExec"), "{analyzed}");
        assert!(!matcher.contains("RepartitionExec"), "{analyzed}");
    }
}

#[tokio::test]
async fn static_overlap_uses_physical_navigation_and_boolean_validity() {
    for batch_size in [1, 2, 8] {
        for sequential in [true, false] {
            let ctx = context(batch_size, sequential);
            assert_eq!(
                rows(
                    &ctx,
                    "WITH input(seq, flag) AS
                       (VALUES (1, true), (2, true), (3, true), (4, CAST(NULL AS BOOLEAN)), (5, true))
                     SELECT mn, seq, cls, prev_seq, next_seq FROM input MATCH_RECOGNIZE (
                       ORDER BY seq MEASURES MATCH_NUMBER() AS mn, CLASSIFIER() AS cls,
                         PREV(seq, 1, -1) AS prev_seq, NEXT(seq, 1, -1) AS next_seq
                       ALL ROWS PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A B)
                       DEFINE A AS flag, B AS flag)
                     ORDER BY mn, seq"
                )
                .await,
                ["1 1 A -1 2", "1 2 B 1 3", "2 2 A 1 3", "2 3 B 2 4"],
                "batch size {batch_size}, sequential {sequential}"
            );
        }
    }
}

#[tokio::test]
async fn static_empty_matches_stay_bounded_to_physical_rows_per_partition() {
    for batch_size in [1, 2, 8] {
        let ctx = context(batch_size, true);
        assert_eq!(
            rows(
                &ctx,
                "WITH input(p, seq) AS (VALUES (1, 1), (1, 2), (2, 1))
                 SELECT p, seq, mn, n FROM input MATCH_RECOGNIZE (
                   PARTITION BY p ORDER BY seq
                   MEASURES MATCH_NUMBER() AS mn, COUNT(*) AS n
                   ALL ROWS PER MATCH SHOW EMPTY MATCHES PATTERN (A*) DEFINE A AS FALSE)
                 ORDER BY p, mn"
            )
            .await,
            ["1 1 1 0", "1 2 2 0", "2 1 1 0"]
        );
        assert_eq!(
            rows(
                &ctx,
                "WITH input(seq) AS (SELECT 1 WHERE FALSE)
                 SELECT COUNT(*) FROM input MATCH_RECOGNIZE (
                   ORDER BY seq MEASURES MATCH_NUMBER() AS mn
                   ONE ROW PER MATCH PATTERN (A*) DEFINE A AS TRUE)"
            )
            .await,
            ["0"]
        );
    }
}

#[tokio::test]
async fn static_exclusion_and_to_last_skip_keep_selected_path_semantics() {
    let ctx = context(1, true);
    assert_eq!(
        rows(
            &ctx,
            "WITH input(seq, a, b) AS
               (VALUES (1, true, true), (2, false, true), (3, true, false))
             SELECT seq, cls, mn FROM input MATCH_RECOGNIZE (
               ORDER BY seq MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
               ALL ROWS PER MATCH OMIT EMPTY MATCHES AFTER MATCH SKIP TO NEXT ROW
               PATTERN ((A | {- B -})+) DEFINE A AS a, B AS b)
             ORDER BY mn, seq"
        )
        .await,
        ["1 A 1", "3 A 1", "3 A 2", "3 A 3"]
    );
    assert_eq!(
        rows(
            &ctx,
            "WITH input(seq) AS (VALUES (1), (2), (3), (4), (5))
             SELECT first_seq, last_seq, n FROM input MATCH_RECOGNIZE (
               ORDER BY seq MEASURES FIRST(seq) AS first_seq, LAST(seq) AS last_seq,
                 COUNT(*) AS n ONE ROW PER MATCH AFTER MATCH SKIP TO LAST B
               PATTERN (A B{1,2}) DEFINE A AS TRUE, B AS TRUE)
             ORDER BY first_seq"
        )
        .await,
        ["1 3 3", "3 5 3"]
    );
}

#[tokio::test]
async fn static_halo_owns_each_bounded_start_once() {
    let sql = "WITH input(seq) AS
        (VALUES (1), (2), (3), (4), (5), (6), (7), (8), (9))
        SELECT first_seq, last_seq, n FROM input MATCH_RECOGNIZE (
          ORDER BY seq MEASURES FIRST(seq) AS first_seq, LAST(seq) AS last_seq,
            COUNT(*) AS n ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
          PATTERN (A B) DEFINE A AS TRUE, B AS TRUE)
        ORDER BY first_seq";
    for sequential in [true, false] {
        let ctx = context(1, sequential);
        let display = physical_plan_text(&ctx, sql).await;
        assert_eq!(display.contains("HaloChunkExec"), !sequential, "{display}");
        assert_eq!(
            rows(&ctx, sql).await,
            [
                "1 2 2", "2 3 2", "3 4 2", "4 5 2", "5 6 2", "6 7 2", "7 8 2", "8 9 2"
            ]
        );
    }
}

#[tokio::test]
async fn static_unmatched_presence_survives_heads_and_key_boundaries() {
    for batch_size in [1, 2, 8] {
        let ctx = context(batch_size, true);
        assert_eq!(
            rows(
                &ctx,
                "WITH input(p, seq, flag) AS
                   (VALUES (1, 1, false), (1, 2, true), (1, 3, true), (1, 4, false),
                           (2, 1, false), (2, 2, true))
                 SELECT p, seq, cls, mn FROM input MATCH_RECOGNIZE (
                   PARTITION BY p ORDER BY seq
                   MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
                   ALL ROWS PER MATCH WITH UNMATCHED ROWS PATTERN (A+) DEFINE A AS flag)
                 ORDER BY p, seq"
            )
            .await,
            [
                "1 1 NULL NULL",
                "1 2 A 1",
                "1 3 A 1",
                "1 4 NULL NULL",
                "2 1 NULL NULL",
                "2 2 A 1"
            ],
            "batch size {batch_size}"
        );
    }
}

#[tokio::test]
async fn static_absence_variants_keep_dense_output_ids_and_partition_anchors() {
    for disable_absence in [false, true] {
        let ctx = context_with_absence_options(1024, true, disable_absence, true);
        let schema = Arc::new(Schema::new(vec![
            Field::new("p", DataType::Int32, false),
            Field::new("seq", DataType::Int32, false),
            Field::new("flag", DataType::Int32, true),
        ]));
        let p = (1..=2)
            .flat_map(|p| std::iter::repeat_n(p, 300))
            .collect::<Vec<_>>();
        let seq = (1..=2).flat_map(|_| 1..=300).collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(p)),
                Arc::new(Int32Array::from(seq)),
                Arc::new(Int32Array::from(vec![None; 600])),
            ],
        )
        .unwrap();
        ctx.register_table(
            "input",
            Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
        )
        .unwrap();
        let expected = (1..=2)
            .flat_map(|p| {
                (0..100).flat_map(move |group| {
                    let first = 3 * group + 1;
                    let first_match = 2 * group + 1;
                    let second_match = 2 * group + 2;
                    [
                        format!("{p} {first} {} 2 0 {first_match}", first + 1),
                        format!("{p} {} {} 1 0 {second_match}", first + 2, first + 2),
                    ]
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rows(
                &ctx,
                "SELECT p, first_seq, last_seq, n, b_count, mn FROM input MATCH_RECOGNIZE (
               PARTITION BY p ORDER BY seq
               MEASURES FIRST(seq) AS first_seq, LAST(seq) AS last_seq,
                 COUNT(*) AS n, COUNT(B.*) AS b_count, MATCH_NUMBER() AS mn
               ONE ROW PER MATCH PATTERN (A B* C | C | DEAD)
               DEFINE A AS seq % 3 = 1, B AS flag = 1, C AS seq % 3 <> 1,
                 DEAD AS FALSE)
             ORDER BY p, first_seq"
            )
            .await,
            expected,
            "runtime absence disabled: {disable_absence}"
        );
        assert_eq!(
            rows(
                &ctx,
                "WITH filtered AS (SELECT * FROM input WHERE seq <= 2)
             SELECT p, first_seq, last_seq, n, mn FROM filtered MATCH_RECOGNIZE (
                 PARTITION BY p ORDER BY seq
                 MEASURES FIRST(seq) AS first_seq, LAST(seq) AS last_seq, COUNT(*) AS n,
                   MATCH_NUMBER() AS mn
                 ONE ROW PER MATCH PATTERN (^ (A B* C | DEAD) $)
                 DEFINE A AS seq = 1, B AS flag = 1, C AS seq = 2,
                   DEAD AS FALSE)
             ORDER BY p"
            )
            .await,
            ["1 1 2 2 1", "2 1 2 2 1"],
            "runtime absence disabled: {disable_absence}"
        );
    }
}

#[tokio::test]
async fn disjoint_delimiters_share_the_ordered_static_scan() {
    let sql = "WITH events(p,ord,ev) AS (VALUES
            (1,1,0),(1,2,9),(1,3,1),(1,4,9),(1,5,2),
            (2,1,0),(2,2,9),(2,3,1),(2,4,9),
            (3,1,0),(3,2,9),(4,1,0),(4,2,CAST(NULL AS INT)),(4,3,1))
        SELECT p,ord,cls FROM events MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY ord MEASURES CLASSIFIER() AS cls ALL ROWS PER MATCH
            PATTERN ((A X* B Y* C) | (A X* B) | A)
            DEFINE A AS ev = 0, X AS ev <> 1, B AS ev = 1, Y AS ev <> 2, C AS ev = 2)
        ORDER BY p,ord";
    let ctx = context_with_absence_options(32, true, true, true);
    assert_eq!(
        rows(&ctx, sql).await,
        [
            "1 1 A", "1 2 X", "1 3 B", "1 4 Y", "1 5 C", "2 1 A", "2 2 X", "2 3 B",
            "3 1 A", "4 1 A",
        ]
    );
    let plan = rows(&ctx, &format!("EXPLAIN ANALYZE {sql}"))
        .await
        .join(" ");
    assert!(plan.contains("route.scan.generic=0,"), "{plan}");
    assert!(plan.contains("matches_emitted=4,"), "{plan}");
}

#[tokio::test]
async fn static_volatile_define_is_called_only_for_reached_transitions() {
    use datafusion::arrow::array::{BooleanArray, Int64Array};
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    use std::sync::Mutex;
    for batch_size in [1, 2, 7, 8192] {
        let ctx = context(batch_size, true);
        let visited = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&visited);
        ctx.register_udf(create_udf(
            "observed_b",
            vec![DataType::Int64],
            DataType::Boolean,
            Volatility::Volatile,
            Arc::new(move |args| {
                let len = match &args[0] {
                    ColumnarValue::Array(array) => array.len(),
                    ColumnarValue::Scalar(_) => 1,
                };
                let values = args[0].clone().into_array(len)?;
                observed.lock().unwrap().extend(
                    values
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .copied(),
                );
                Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                    true;
                    len
                ]))))
            }),
        ));
        let query = |guard| {
            format!(
                "WITH t(seq) AS (VALUES (1),(2),(3),(4))
            SELECT n FROM t MATCH_RECOGNIZE (ORDER BY seq MEASURES COUNT(*) AS n
              ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW PATTERN (A B+)
              DEFINE A AS {guard}, B AS observed_b(seq)) ORDER BY n"
            )
        };
        assert!(rows(&ctx, &query("seq < 0")).await.is_empty());
        assert!(visited.lock().unwrap().is_empty());
        assert_eq!(rows(&ctx, &query("seq < 4")).await, ["2", "3", "4"]);
        assert_eq!(*visited.lock().unwrap(), [2, 3, 4, 3, 4, 4]);
        {
            visited.lock().unwrap().clear();
            let mixed = query("seq < 4")
                .replace("observed_b(seq)", "observed_b(B.seq) AND SUM(B.seq) > 0");
            assert_eq!(rows(&ctx, &mixed).await, ["2", "3", "4"]);
            assert_eq!(*visited.lock().unwrap(), [2, 3, 4, 3, 4, 4]);
        }
        if batch_size == 7 {
            visited.lock().unwrap().clear();
            let names = (0..64)
                .map(|i| format!("S{i}"))
                .collect::<Vec<_>>()
                .join(" ");
            let wide = format!(
                "SELECT n FROM range(1,66) AS t(seq)
                MATCH_RECOGNIZE (ORDER BY seq MEASURES COUNT(*) AS n ONE ROW PER MATCH
                    PATTERN ({names} Z) DEFINE Z AS observed_b(seq))"
            );
            assert_eq!(rows(&ctx, &wide).await, ["65"]);
            assert_eq!(*visited.lock().unwrap(), [65]);
        }
    }
}

#[tokio::test]
async fn static_terminal_repeat_stops_at_each_closed_partition_boundary() {
    for batch_size in [1, 2, 8] {
        let ctx = context(batch_size, true);
        assert_eq!(
            rows(
                &ctx,
                "WITH input(p, seq) AS (VALUES (1, 1), (1, 2), (1, 3), (2, 1), (2, 2))
             SELECT p, mn, first_seq, last_seq, n FROM input MATCH_RECOGNIZE (
               PARTITION BY p ORDER BY seq MEASURES MATCH_NUMBER() AS mn,
                 FIRST(seq) AS first_seq, LAST(seq) AS last_seq, COUNT(*) AS n
               ONE ROW PER MATCH AFTER MATCH SKIP TO NEXT ROW
               PATTERN (A+) DEFINE A AS TRUE)
             ORDER BY p, mn"
            )
            .await,
            [
                "1 1 1 3 3",
                "1 2 2 3 2",
                "1 3 3 3 1",
                "2 1 1 2 2",
                "2 2 2 2 1"
            ]
        );
    }
}

#[tokio::test]
async fn static_prev_preserves_volatile_input_occurrence_locations() {
    use datafusion::arrow::array::{BooleanArray, Int64Array};
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    use std::sync::Mutex;

    for batch_size in [1, 2] {
        let mut bare_traces = None;
        for self_scoped in [false, true] {
            let ctx = context(batch_size, true);
            let locations = Arc::new(Mutex::new(Vec::<(i64, i64)>::new()));
            let observed = Arc::clone(&locations);
            ctx.register_udf(create_udf(
                "observed_volatile",
                vec![DataType::Int64, DataType::Int64],
                DataType::Boolean,
                Volatility::Volatile,
                Arc::new(move |args| {
                    let len = match &args[0] {
                        ColumnarValue::Array(array) => array.len(),
                        ColumnarValue::Scalar(_) => 1,
                    };
                    let values = args[0].clone().into_array(len)?;
                    let markers = args[1].clone().into_array(len)?;
                    let values = values.as_any().downcast_ref::<Int64Array>().unwrap();
                    let markers = markers.as_any().downcast_ref::<Int64Array>().unwrap();
                    observed.lock().unwrap().extend(
                        (0..len).map(|row| (markers.value(row), values.value(row))),
                    );
                    Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                        true;
                        len
                    ]))))
                }),
            ));
            let a = if self_scoped { "A.value" } else { "value" };
            let b = if self_scoped { "B.value" } else { "value" };
            let actual = rows(
                &ctx,
                &format!(
                    "WITH t(value) AS (VALUES (1), (2), (3)) SELECT value FROM t
                 MATCH_RECOGNIZE (
                    ORDER BY value ALL ROWS PER MATCH
                    AFTER MATCH SKIP PAST LAST ROW PATTERN (A|B)
                    DEFINE A AS PREV(observed_volatile({a}, 0)),
                           B AS PREV(observed_volatile({b}, 1)))
                 ORDER BY value"
                ),
            )
            .await;
            assert_eq!(actual, ["2", "3"]);
            let traces = |observations: &[(i64, i64)]| -> [Vec<i64>; 2] {
                std::array::from_fn(|marker| {
                    observations
                        .iter()
                        .filter_map(|&(occurrence, value)| {
                            (occurrence == marker as i64).then_some(value)
                        })
                        .collect()
                })
            };
            let actual = traces(&locations.lock().unwrap());
            locations.lock().unwrap().clear();
            // PREV uses DataFusion's ordinary causal LAG window. That window
            // may evaluate buffered arguments repeatedly, so compare its exact
            // per-occurrence row trace instead of imposing scalar frequency.
            assert_eq!(
                rows(
                    &ctx,
                    "
                WITH t(value) AS (VALUES (1), (2), (3))
                SELECT value,
                  LAG(observed_volatile(value, 0), 1, NULL) OVER (
                    ORDER BY value ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                  LAG(observed_volatile(value, 1), 1, NULL) OVER (
                    ORDER BY value ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                FROM t ORDER BY value"
                )
                .await,
                ["1 NULL NULL", "2 true true", "3 true true"]
            );
            let reference = traces(&locations.lock().unwrap());
            assert_eq!(
                actual, reference,
                "batch size {batch_size}, self-scoped PREV {self_scoped}"
            );
            if let Some(bare) = &bare_traces {
                assert_eq!(&actual, bare, "self PREV must keep the bare PREV trace");
            } else {
                bare_traces = Some(actual);
            }
        }
    }
}

#[tokio::test]
async fn application_scalar_udf_works_in_define_and_measures() {
    use datafusion::arrow::array::Int64Array;
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};

    let ctx = context(2, true);
    ctx.register_udf(create_udf(
        "app.add_fee",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Immutable,
        Arc::new(|args| {
            let arrays = ColumnarValue::values_to_arrays(args)?;
            let values = arrays[0].as_any().downcast_ref::<Int64Array>().unwrap();
            let adjusted: Int64Array =
                values.iter().map(|value| value.map(|v| v + 5)).collect();
            Ok(ColumnarValue::Array(Arc::new(adjusted)))
        }),
    ));
    let input = "WITH t(v) AS (VALUES (1), (2), (3))";
    assert_eq!(
        rows(
            &ctx,
            &format!("{input} SELECT app.add_fee(v) FROM t ORDER BY v")
        )
        .await,
        ["6", "7", "8"],
    );
    assert_eq!(
        rows(
            &ctx,
            &format!(
                "{input} SELECT fee, n FROM t MATCH_RECOGNIZE (
                ORDER BY v MEASURES app.add_fee(FIRST(A.v)) AS fee, COUNT(*) AS n
                ONE ROW PER MATCH PATTERN (A+) DEFINE A AS app.add_fee(v) > 6)"
            ),
        )
        .await,
        ["7 2"],
    );
}

#[tokio::test]
async fn schema_qualified_inputs_do_not_collide_with_pattern_symbols() {
    let ctx = context(2, true);
    rows(&ctx, "CREATE SCHEMA a").await;
    rows(
        &ctx,
        "CREATE TABLE a.events (seq INT, v INT, name VARCHAR) AS VALUES
        (1, 1, ' x '), (2, 0, ' y '), (3, 2, ' x ')",
    )
    .await;
    let ordinary = rows(
        &ctx,
        "SELECT seq, v FROM a.events WHERE a.events.v > 0 ORDER BY seq",
    )
    .await;
    assert_eq!(ordinary, ["1 1", "3 2"]);
    for predicate in ["a.events.v > 0", "TRIM(a.events.name) = 'x'", "A.v > 0"] {
        let sql = format!(
            "SELECT seq, v FROM a.events MATCH_RECOGNIZE (
            ORDER BY seq ALL ROWS PER MATCH PATTERN (A)
            DEFINE A AS {predicate}) ORDER BY seq"
        );
        assert_eq!(rows(&ctx, &sql).await, ordinary, "{predicate}");
    }
}

#[tokio::test]
async fn input_first_windows_keep_the_initial_value_after_batch_pruning() {
    use datafusion::execution::FunctionRegistry;
    use datafusion::logical_expr::col;

    for first in [None, Some(5)] {
        let ctx = context(2, true);
        ctx.sql("SET datafusion.execution.target_partitions = 1")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mr_first = ctx.udwf("first").unwrap().as_ref().clone();
        let mr_last = ctx.udwf("last").unwrap().as_ref().clone();
        ctx.register_udwf(mr_first.with_aliases(["ns.first_edge"]));
        ctx.register_udwf(mr_last.with_aliases(["ns.last_edge"]));
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int32, false),
            Field::new("v", DataType::Int32, true),
        ]));
        let batches = [[first, Some(10)], [Some(20), None]]
            .into_iter()
            .enumerate()
            .map(|(index, values)| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int32Array::from(vec![
                            (index * 2 + 1) as i32,
                            (index * 2 + 2) as i32,
                        ])),
                        Arc::new(Int32Array::from(values.to_vec())),
                    ],
                )
                .unwrap()
            })
            .collect();
        let table = MemTable::try_new(schema, vec![batches])
            .unwrap()
            .with_sort_order(vec![vec![col("seq").sort(true, false)]]);
        ctx.register_table("edge_batches", Arc::new(table)).unwrap();
        for frame in ["", " ROWS BETWEEN CURRENT ROW AND CURRENT ROW"] {
            let first_call =
                format!("ns.first_edge(v) OVER (ORDER BY seq ASC NULLS LAST{frame})");
            let ordinary = format!(
                "SELECT seq, {first_call}, ns.last_edge(v) OVER (ORDER BY seq ASC NULLS LAST{frame}) FROM edge_batches ORDER BY seq ASC NULLS LAST"
            );
            let matched = format!(
                "SELECT seq FROM edge_batches MATCH_RECOGNIZE (
                ORDER BY seq ASC NULLS LAST ALL ROWS PER MATCH PATTERN (A+)
                DEFINE A AS {first_call} IS NULL) ORDER BY seq ASC NULLS LAST"
            );
            for query in [&ordinary, &matched] {
                let display = physical_plan_text(&ctx, query).await;
                assert!(display.contains("BoundedWindowAggExec"), "{display}");
                assert!(!display.contains("SortExec"), "{display}");
            }
            let first_text =
                first.map_or_else(|| "NULL".to_string(), |value| value.to_string());
            let ordinary_expected = [first, Some(10), Some(20), None]
                .into_iter()
                .enumerate()
                .map(|(index, last)| {
                    format!(
                        "{} {first_text} {}",
                        index + 1,
                        last.map_or_else(
                            || "NULL".to_string(),
                            |value| value.to_string()
                        )
                    )
                })
                .collect::<Vec<_>>();
            let matched_expected = if first.is_none() {
                vec!["1", "2", "3", "4"]
            } else {
                vec![]
            };
            let actual_ordinary = rows(&ctx, &ordinary).await;
            let actual_matched = rows(&ctx, &matched).await;
            assert_eq!(
                (actual_ordinary, actual_matched),
                (
                    ordinary_expected,
                    matched_expected
                        .into_iter()
                        .map(str::to_string)
                        .collect::<Vec<_>>()
                ),
                "first={first:?}, frame={frame}"
            );
        }
    }
}

#[tokio::test]
async fn input_prev_windows_preserve_batch_boundaries() {
    assert_shift_windows_across_batches(
        "prev",
        "ns.previous_shift",
        [[10, 20, 30, 40], [-1, 10, 20, 30], [-1, -1, 10, 20]],
    )
    .await;
}

#[tokio::test]
async fn input_next_windows_preserve_batch_boundaries() {
    assert_shift_windows_across_batches(
        "next",
        "ns.following_shift",
        [[10, 20, 30, 40], [20, 30, 40, -1], [30, 40, -1, -1]],
    )
    .await;
}

async fn assert_shift_windows_across_batches(
    window_name: &'static str,
    alias: &'static str,
    shifted_values: [[i64; 4]; 3],
) {
    use datafusion::arrow::array::Int64Array;
    use datafusion::execution::FunctionRegistry;
    use datafusion::logical_expr::col;

    let ctx = context(2, true);
    let window = ctx.udwf(window_name).unwrap().as_ref().clone();
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    ctx.register_udwf(window.with_aliases([alias]));
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let batches = [[10, 20], [30, 40]]
        .into_iter()
        .map(|values| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(values.to_vec()))],
            )
            .unwrap()
        })
        .collect();
    let table = MemTable::try_new(schema, vec![batches])
        .unwrap()
        .with_sort_order(vec![vec![col("v").sort(true, false)]]);
    ctx.register_table("shift_batches", Arc::new(table))
        .unwrap();

    for (offset, shifted) in shifted_values.into_iter().enumerate() {
        let call = format!("{alias}(v, {offset}, -1) OVER (ORDER BY v ASC NULLS LAST)");
        let ordinary = format!(
            "SELECT v, {call} AS shifted FROM shift_batches ORDER BY v ASC NULLS LAST"
        );
        let [at_10, at_20, at_30, at_40] = shifted;
        let matched = format!(
            "SELECT v FROM shift_batches MATCH_RECOGNIZE (
            ORDER BY v ASC NULLS LAST ALL ROWS PER MATCH PATTERN (A+)
            DEFINE A AS {call} = CASE v
                WHEN 10 THEN {at_10} WHEN 20 THEN {at_20}
                WHEN 30 THEN {at_30} WHEN 40 THEN {at_40}
            END) ORDER BY v ASC NULLS LAST"
        );
        for query in [&ordinary, &matched] {
            let display = physical_plan_text(&ctx, query).await;
            assert!(
                display.contains("BoundedWindowAggExec"),
                "{alias}({offset}): {display}"
            );
            assert!(
                !display.contains("SortExec"),
                "ordered batches must reach the window directly: {display}"
            );
        }
        let expected = [10, 20, 30, 40]
            .into_iter()
            .zip(shifted)
            .map(|(value, shifted)| format!("{value} {shifted}"))
            .collect::<Vec<_>>();
        assert_eq!(
            rows(&ctx, &ordinary).await,
            expected,
            "ordinary {alias}({offset})"
        );
        assert_eq!(
            rows(&ctx, &matched).await,
            ["10", "20", "30", "40"],
            "DEFINE {alias}({offset})"
        );
    }
}

#[tokio::test]
async fn running_sums_cover_overlapping_winners_and_nulls_across_batches() {
    const INPUT: &str = "WITH t(p,id,v) AS (VALUES
        (1,1,CAST(NULL AS BIGINT)),(1,2,9),(1,3,NULL),(1,4,4),
        (2,1,9223372036854775807),(2,2,1),(2,3,-1))";
    let query = format!(
        "{INPUT} SELECT p, mn, id, s, bs FROM t MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY id
            MEASURES MATCH_NUMBER() AS mn, SUM(v) AS s, SUM(B.v) AS bs
            ALL ROWS PER MATCH OMIT EMPTY MATCHES AFTER MATCH SKIP TO NEXT ROW
            PATTERN (A B B) DEFINE A AS TRUE, B AS TRUE
         ) ORDER BY p, mn, id"
    );
    // Build the exact three-row winner relation independently and let ordinary
    // DataFusion windows supply both the full and B-only running results.
    let reference = format!(
        "{INPUT}, starts(p,mn) AS (VALUES (1,1),(1,2),(2,1))
        SELECT t.p, mn, id,
               SUM(v) OVER (PARTITION BY t.p,mn ORDER BY id ROWS UNBOUNDED PRECEDING),
               SUM(CASE WHEN id > mn THEN v END) OVER
                 (PARTITION BY t.p,mn ORDER BY id ROWS UNBOUNDED PRECEDING)
        FROM t JOIN starts ON t.p=starts.p AND t.id BETWEEN mn AND mn+2
        ORDER BY t.p, mn, id"
    );
    for batch_size in [1, 3, 16] {
        let ctx = context(batch_size, true);
        let plan = physical_plan_text(&ctx, &query).await;
        assert!(plan.contains("StreamingMatchWindowExec"), "{plan}");
        let actual = rows(&ctx, &query).await;
        assert_eq!(actual, rows(&ctx, &reference).await);
        assert_eq!(actual.len(), 9);
        assert_eq!(actual[7], "2 1 2 -9223372036854775808 1");

        let distinct = query.replace("SUM(v)", "SUM(DISTINCT v)");
        let display = physical_plan_text(&ctx, &distinct).await;
        assert!(display.contains("StreamingMatchWindowExec"), "{display}");
        assert_eq!(rows(&ctx, &distinct).await, actual);

        // Repeat 9 in partition 1's second match (9, NULL, 9) so dropping DISTINCT
        // changes the final running total from 9 to 18.
        let dup_query = query.replace("(1,4,4)", "(1,4,9)");
        let dup_distinct = distinct.replace("(1,4,4)", "(1,4,9)");
        let mut expected_plain = actual.clone();
        expected_plain[5] = "1 2 4 18 9".to_owned();
        let mut expected_distinct = actual;
        expected_distinct[5] = "1 2 4 9 9".to_owned();
        assert_eq!(rows(&ctx, &dup_query).await, expected_plain);
        assert_eq!(rows(&ctx, &dup_distinct).await, expected_distinct);
    }
}

#[tokio::test]
async fn whole_match_running_aggregates_prune_only_the_unused_classifier() {
    let ctx = context(2, true);
    for (measure, needs_classifier, expected) in [
        ("SUM(v)", Some(false), ["1 1", "2 3", "3 6"]),
        ("SUM(v) FILTER (WHERE keep)", None, ["1 1", "2 1", "3 1"]),
        ("SUM(B.v)", Some(false), ["1 NULL", "2 2", "3 5"]),
    ] {
        let sql = format!(
            "WITH t(p,id,v,keep) AS (VALUES
                 (1,1,CAST(1 AS BIGINT),TRUE),(1,2,2,NULL),(1,3,3,FALSE))
             SELECT id,s FROM t MATCH_RECOGNIZE (
                 PARTITION BY p ORDER BY id MEASURES {measure} AS s
                 ALL ROWS PER MATCH OMIT EMPTY MATCHES
                 PATTERN (A B B) DEFINE A AS TRUE, B AS TRUE
             ) ORDER BY id"
        );
        let plan = physical_plan_text(&ctx, &sql).await;
        let matcher = plan
            .lines()
            .find(|line| line.contains("MatchRecognizePatternExec"))
            .unwrap();
        let emitted = matcher
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|name| name == "__mr_classifier");
        if let Some(expected) = needs_classifier {
            assert_eq!(emitted, expected, "{measure}: {plan}");
        }
        assert_eq!(rows(&ctx, &sql).await, expected, "{measure}");
    }
}

#[tokio::test]
async fn contiguous_winners_preserve_typed_values_with_and_without_classifiers() {
    async fn assert_compact(ctx: &SessionContext, sql: &str) {
        let plan = rows(ctx, &format!("EXPLAIN ANALYZE {sql}")).await.join(" ");
        assert!(plan.contains("route.scan.generic=0,"), "{plan}");
        assert!(plan.contains("output.compact_matches=2,"), "{plan}");
    }

    let ctx = context(2, true);
    let input = "WITH purchases(id, kind, units, label) AS (VALUES
        (1,'open',CAST(NULL AS BIGINT),'head'), (2,'line',4,NULL),
        (3,'line',-1,'tail'), (4,'end',99,'ignored'),
        (5,'open',0,NULL), (6,'line',NULL,'last'))";
    let pattern =
        "PATTERN (opened line+) DEFINE opened AS kind='open', line AS kind='line'";
    let measures = "MATCH_NUMBER() AS mn, COUNT(units) AS n, SUM(units) AS total,
                    MIN(units) AS low";
    let all_rows = format!(
        "{input} SELECT id,mn,n,total,low,label
        FROM purchases MATCH_RECOGNIZE (ORDER BY id MEASURES {measures}
            ALL ROWS PER MATCH OMIT EMPTY MATCHES {pattern}) ORDER BY id"
    );
    assert_eq!(
        rows(&ctx, &all_rows).await,
        [
            "1 1 0 NULL NULL head",
            "2 1 1 4 4 NULL",
            "3 1 2 3 -1 tail",
            "5 2 1 0 0 NULL",
            "6 2 1 0 0 last",
        ]
    );

    assert_compact(&ctx, &all_rows).await;

    let with_classifier = format!(
        "{input} SELECT id,cl,n FROM purchases MATCH_RECOGNIZE (
        ORDER BY id MEASURES CLASSIFIER() AS cl, COUNT(line.units) AS n
        ALL ROWS PER MATCH OMIT EMPTY MATCHES {pattern}) ORDER BY id"
    );
    assert_eq!(
        rows(&ctx, &with_classifier).await,
        [
            "1 opened 0",
            "2 line 1",
            "3 line 2",
            "5 opened 0",
            "6 line 0",
        ]
    );

    assert_compact(&ctx, &with_classifier).await;

    for (measures, skip, expected) in [
        ("COUNT(*) AS v", "", ["2", "3"]),
        ("COUNT(*) AS v", "AFTER MATCH SKIP TO LAST line", ["2", "3"]),
        ("LAST(line.label) AS v", "", ["last", "tail"]),
    ] {
        let one_row = format!(
            "{input} SELECT v FROM purchases MATCH_RECOGNIZE (
            ORDER BY id MEASURES {measures} ONE ROW PER MATCH {skip} {pattern}) ORDER BY v"
        );
        assert_eq!(rows(&ctx, &one_row).await, expected);
        assert_compact(&ctx, &one_row).await;
    }
}

#[tokio::test]
async fn named_skip_and_one_row_measures_share_the_accepted_symbol_coordinates() {
    let sql = "WITH input(id,kind,label) AS (VALUES
            (1,'k','head'),(2,'m','m1'),(3,'k',CAST(NULL AS VARCHAR)),
            (4,'m','m2'),(5,'k','speculative'),(6,'m','m3'),(7,'k','tail'),(8,'c','done'))
        SELECT lo,hi,first_label,last_label,marker,k_count,m_count,total,seal
        FROM input MATCH_RECOGNIZE (ORDER BY id
            MEASURES FIRST(K.id) AS lo, LAST(K.id) AS hi, FIRST(K.label) AS first_label,
                     LAST(K.label) AS last_label, LAST(M.label) AS marker,
                     COUNT(K.*) AS k_count, COUNT(M.*) AS m_count, COUNT(*) AS total,
                     FIRST(C.label) AS seal
            ONE ROW PER MATCH AFTER MATCH SKIP TO LAST K
            PATTERN (K M K (M K C)?)
            DEFINE K AS kind='k', M AS kind='m', C AS kind='c')
        ORDER BY lo";
    for batch_size in [2, 32] {
        let ctx = context_with_absence_options(batch_size, true, true, true);
        // Start 1 speculatively consumes rows 4 and 5 but fails C on row 6.
        // Its accepted K is row 3, where the next match starts and completes.
        assert_eq!(
            rows(&ctx, sql).await,
            ["1 3 head NULL m1 2 1 3 NULL", "3 7 NULL tail m3 3 2 6 done",]
        );
        let plan = rows(&ctx, &format!("EXPLAIN ANALYZE {sql}"))
            .await
            .join(" ");
        assert!(plan.contains("output.compact_matches=2,"), "{plan}");

        // Compare complete typed Arrow rows with ordinary path publication.
        let collected = || async {
            let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
            datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches)
                .unwrap()
        };
        let direct = collected().await;
        ctx.sql("SET match_recognize.diagnostics.disable_compact_paths = true")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(direct, collected().await);
    }
}

#[tokio::test]
async fn running_sum_uses_windows_over_winner_rows() {
    let ctx = context(2, true);
    let source = "WITH t(p,id,v) AS (VALUES (1,1,CAST(NULL AS BIGINT)),(1,2,4),(1,3,9),(2,1,3),(2,2,8))
        SELECT s FROM t MATCH_RECOGNIZE (PARTITION BY p ORDER BY id MEASURES SUM(v) AS s
        ALL ROWS PER MATCH OMIT EMPTY MATCHES AFTER MATCH SKIP TO NEXT ROW PATTERN (A A) DEFINE A AS TRUE)";
    let statement = format!("SELECT COUNT(*),SUM(s) FROM ({source})");
    let explain = physical_plan_text(&ctx, &statement).await;
    assert!(explain.contains("StreamingMatchWindowExec"), "{explain}");
    assert_eq!(rows(&ctx, &statement).await, ["6 35"]);
}

#[tokio::test]
async fn typed_running_measures_keep_nullable_symbol_values_across_flushes() {
    let query = "WITH events(id,kind,units,money,reading,label) AS (VALUES
        (1,'open',CAST(2 AS INT),CAST(2.50 AS DECIMAL(12,2)),CAST('-0' AS DOUBLE),'head'),
        (2,'pay',NULL,NULL,CAST('0' AS DOUBLE),'x'),
        (3,'pay',4,CAST(-1.25 AS DECIMAL(12,2)),NULL,NULL),
        (4,'pay',3,CAST(5.00 AS DECIMAL(12,2)),CAST('-1.5' AS DOUBLE),'y'))
        SELECT id, quantity, total, n, low, high, first_label, last_label,
          CAST(reading_total AS VARCHAR) AS displayed
        FROM events MATCH_RECOGNIZE (
            ORDER BY id MEASURES SUM(units) AS quantity, SUM(paid.money) AS total,
              COUNT(paid.units) AS n, MIN(paid.units) AS low, MAX(paid.units) AS high,
              FIRST(paid.label) AS first_label, LAST(paid.label) AS last_label,
              SUM(reading) AS reading_total
            ALL ROWS PER MATCH OMIT EMPTY MATCHES PATTERN (opened paid+)
            DEFINE opened AS kind='open', paid AS kind='pay')
        ORDER BY id";
    for batch_size in [1, 3] {
        let ctx = context(batch_size, true);
        let plan = physical_plan_text(&ctx, query).await;
        assert!(plan.contains("StreamingMatchWindowExec"), "{plan}");
        assert_eq!(
            rows(&ctx, query).await,
            [
                "1 2 NULL 0 NULL NULL NULL NULL 0.0",
                "2 2 NULL 0 NULL NULL x x 0.0",
                "3 6 -1.25 1 4 4 x NULL 0.0",
                "4 9 3.75 2 3 4 x y -1.5",
            ]
        );
    }
}

#[tokio::test]
async fn rejected_basket_extensions_do_not_change_selected_running_measures() {
    let query = "WITH payments(pos, amount) AS (VALUES
        (1,4),(2,6),(3,3),(4,NULL),(5,5),(6,12),(7,1))
        SELECT pos, first_pos, items, charge FROM payments MATCH_RECOGNIZE (
          ORDER BY pos MEASURES FIRST(pack.pos) AS first_pos, COUNT(pack.amount) AS items,
          SUM(pack.amount) AS charge ALL ROWS PER MATCH OMIT EMPTY MATCHES
          PATTERN (pack+) DEFINE pack AS SUM(pack.amount) <= 10) ORDER BY pos";
    for batch in [2, 8192] {
        let ctx = context(batch, true);
        let display = physical_plan_text(&ctx, query).await;
        assert!(display.contains("StreamingMatchWindowExec"), "{display}");
        assert_eq!(
            rows(&ctx, query).await,
            [
                "1 1 1 4", "2 1 2 10", "3 3 1 3", "4 3 1 3", "5 3 2 8", "7 7 1 1"
            ]
        );
    }
}

#[tokio::test]
async fn running_counts_follow_nulls_in_encoded_values() {
    use datafusion::arrow::array::{
        ArrayRef, DictionaryArray, Int8Array, NullArray, RunArray, StringArray,
    };
    use datafusion::arrow::datatypes::{Int8Type, Int16Type};

    // Row 2 has a valid dictionary key that points at a NULL. Row 3 has a NULL key.
    let dict = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![Some(0), Some(1), None, Some(2), Some(0)]),
        Arc::new(StringArray::from(vec![Some("open"), None, Some("closed")])),
    )
    .unwrap();
    let runs = RunArray::<Int16Type>::from_iter([
        Some("skip"),
        None,
        None,
        Some("open"),
        Some("open"),
        None,
    ])
    .slice(1, 5);
    let input = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
        ),
        ("status", Arc::new(dict)),
        ("note", Arc::new(runs)),
        ("missing", Arc::new(NullArray::new(5))),
    ])
    .unwrap();
    let ctx = context(2, true);
    ctx.register_batch("events", input).unwrap();
    let sql = "SELECT id, statuses, notes, missing_values FROM events
        MATCH_RECOGNIZE (ORDER BY id MEASURES COUNT(a.status) AS statuses,
           COUNT(a.note) AS notes, COUNT(a.missing) AS missing_values
           ALL ROWS PER MATCH OMIT EMPTY MATCHES PATTERN (a+) DEFINE a AS TRUE)
        ORDER BY id";
    let display = physical_plan_text(&ctx, sql).await;
    assert!(display.contains("StreamingMatchWindowExec"), "{display}");
    assert_eq!(
        rows(&ctx, sql).await,
        ["1 1 0 0", "2 1 0 0", "3 1 1 0", "4 2 2 0", "5 3 2 0"]
    );
}

#[tokio::test]
async fn excluded_rows_contribute_to_running_measures_before_output_filtering() {
    let ctx = context(1, true);
    let query = "WITH events(id,x) AS (VALUES (1,CAST(NULL AS BIGINT)),(2,5),(3,2))
        SELECT id,s,n FROM events MATCH_RECOGNIZE (ORDER BY id MEASURES
          SUM(x) AS s,COUNT(b.x) AS n
          ALL ROWS PER MATCH OMIT EMPTY MATCHES PATTERN (a ({- b -}) c)
          DEFINE a AS TRUE, b AS TRUE, c AS TRUE) ORDER BY id";
    let plan = physical_plan_text(&ctx, query).await;
    assert!(plan.contains("StreamingMatchWindowExec"), "{plan}");
    assert_eq!(rows(&ctx, query).await, ["1 NULL 0", "3 7 1"]);
}

#[tokio::test]
async fn running_measures_evaluate_avg_expressions_and_generic_accumulators() {
    let query = "WITH events(id, grp, price, qty, tag) AS (VALUES
        (1, 1, CAST(10.00 AS DECIMAL(10,2)), CAST(2 AS BIGINT), 'zeta'),
        (2, 1, CAST(20.00 AS DECIMAL(10,2)), CAST(3 AS BIGINT), 'beta'),
        (3, 1, CAST(0.00 AS DECIMAL(10,2)), CAST(1 AS BIGINT), 'alpha'),
        (4, 1, CAST(30.00 AS DECIMAL(10,2)), CAST(4 AS BIGINT), 'gamma'))
        SELECT id, mn, d_avg, f_avg, expr_sum, min_tag
        FROM events MATCH_RECOGNIZE (
            PARTITION BY grp ORDER BY id
            MEASURES
                MATCH_NUMBER() AS mn,
                AVG(price) AS d_avg,
                AVG(CAST(price AS DOUBLE)) AS f_avg,
                SUM(price * qty) AS expr_sum,
                MIN(tag) AS min_tag
            ALL ROWS PER MATCH WITH UNMATCHED ROWS
            PATTERN (POS+)
            DEFINE POS AS price > 0
        )
        ORDER BY id";
    for batch_size in [1, 3] {
        let ctx = context(batch_size, true);
        let plan = physical_plan_text(&ctx, query).await;
        assert!(plan.contains("BoundedWindowAggExec"), "{plan}");
        assert_eq!(
            rows(&ctx, query).await,
            [
                "1 1 10.000000 10.0 20.00 zeta",
                "2 1 15.000000 15.0 80.00 beta",
                "3 NULL NULL NULL NULL NULL",
                "4 2 30.000000 30.0 120.00 gamma",
            ]
        );
    }

    // Fallible expressions (division by zero on an unmatched row) must NOT be
    // precomputed below MATCH_RECOGNIZE, preserving SQL error timing.
    let fallible = "WITH events(id, price, denom) AS (VALUES
        (1, 10, 2), (2, 0, 0), (3, 20, 4))
        SELECT id, s FROM events MATCH_RECOGNIZE (
            ORDER BY id
            MEASURES SUM(price / denom) AS s
            ALL ROWS PER MATCH OMIT EMPTY MATCHES
            PATTERN (POS+)
            DEFINE POS AS price > 0
        )
        ORDER BY id";
    let ctx = context(2, true);
    let plan = physical_plan_text(&ctx, fallible).await;
    assert!(plan.contains("WindowAggExec"), "{plan}");
    assert_eq!(rows(&ctx, fallible).await, ["1 5", "3 5"]);
}

#[tokio::test]
async fn running_prev_and_next_measures_suppress_buffer_rows_across_modes_and_batches() {
    for (mode, pattern, expected) in [
        (
            "SHOW EMPTY MATCHES",
            "DROP_R RISE_R+",
            vec![
                "1 2 1 100 80 50",
                "1 3 1 50 100 130",
                "1 4 1 80 NULL 230",
                "2 1 1 NULL 30 10",
                "2 2 1 10 NULL 40",
            ],
        ),
        (
            "OMIT EMPTY MATCHES",
            "DROP_R RISE_R+",
            vec![
                "1 2 1 100 80 50",
                "1 3 1 50 100 130",
                "1 4 1 80 NULL 230",
                "2 1 1 NULL 30 10",
                "2 2 1 10 NULL 40",
            ],
        ),
        (
            "WITH UNMATCHED ROWS",
            "DROP_R RISE_R+",
            vec![
                "1 1 NULL NULL NULL NULL",
                "1 2 1 100 80 50",
                "1 3 1 50 100 130",
                "1 4 1 80 NULL 230",
                "2 1 1 NULL 30 10",
                "2 2 1 10 NULL 40",
            ],
        ),
    ] {
        let query = format!(
            "WITH t(p, seq, v) AS (VALUES
                (1, 1, 100), (1, 2, 50), (1, 3, 80), (1, 4, 100),
                (2, 1, 10), (2, 2, 30))
             SELECT p, seq, mn, pv, nv, rs
             FROM t MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq
                MEASURES
                    MATCH_NUMBER() AS mn,
                    PREV(v) AS pv,
                    NEXT(v) AS nv,
                    SUM(v) AS rs
                ALL ROWS PER MATCH {mode}
                PATTERN ({pattern})
                DEFINE
                    DROP_R AS v <= COALESCE(PREV(v), v),
                    RISE_R AS v > PREV(v)
             )
             ORDER BY p, seq"
        );
        for batch_size in [1, 2, 8192] {
            let ctx = context(batch_size, true);
            let plan = physical_plan_text(&ctx, &query).await;
            let above_matcher = plan
                .split("MatchRecognizePatternExec")
                .next()
                .expect("plan contains MatchRecognizePatternExec");
            let expected_window = if mode == "WITH UNMATCHED ROWS" {
                "BoundedWindowAggExec"
            } else {
                "StreamingMatchWindowExec"
            };
            assert!(above_matcher.contains(expected_window), "{mode}: {plan}");
            assert_eq!(
                rows(&ctx, &query).await,
                expected,
                "{mode} batch={batch_size}"
            );
        }
    }
}

#[tokio::test]
async fn empty_and_unmatched_rows_with_non_null_source_keep_sql_measure_values() {
    let ctx = context(1, true);
    for (mode, pattern, expected) in [
        ("SHOW EMPTY MATCHES", "a*", vec!["1 9 1 9", "2 NULL 0 NULL"]),
        (
            "WITH UNMATCHED ROWS",
            "a+",
            vec!["1 9 1 9", "2 NULL NULL NULL"],
        ),
    ] {
        let sql = format!(
            "WITH t(id,x) AS (VALUES (1,CAST(9 AS BIGINT)),(2,0))
             SELECT id,s,n,edge FROM t MATCH_RECOGNIZE (ORDER BY id
             MEASURES SUM(x) AS s, COUNT(a.x) AS n, FIRST(a.x) AS edge
             ALL ROWS PER MATCH {mode} PATTERN ({pattern}) DEFINE a AS x > 0)
             ORDER BY id"
        );
        assert_eq!(rows(&ctx, &sql).await, expected, "{mode}");
        let sum_only = sql.replace("SELECT id,s,n,edge", "SELECT id,s");
        let explanation = physical_plan_text(&ctx, &sum_only).await;
        assert!(
            explanation.contains("StreamingMatchWindowExec"),
            "{explanation}"
        );
        let expected = vec!["1 9", "2 NULL"];
        assert_eq!(rows(&ctx, &sum_only).await, expected, "{mode}");
    }
}

#[tokio::test]
async fn counts_and_comparisons_respect_null_dictionary_values_with_valid_keys() {
    use datafusion::arrow::array::{DictionaryArray, StringArray};
    use datafusion::arrow::datatypes::Int32Type;

    let ctx = context(2, true);
    let labels = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![0, 1, 0]),
        Arc::new(StringArray::from(vec![Some("paid"), None])),
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", labels.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(labels)],
    )
    .unwrap();
    ctx.register_batch("events", batch).unwrap();
    let query = "SELECT id,n FROM events MATCH_RECOGNIZE (
        ORDER BY id MEASURES COUNT(a.label) AS n ALL ROWS PER MATCH
        OMIT EMPTY MATCHES PATTERN (a+) DEFINE a AS TRUE) ORDER BY id";
    assert_eq!(rows(&ctx, query).await, ["1 1", "2 1", "3 2"]);

    let classify = "SELECT id,role FROM events MATCH_RECOGNIZE (
        ORDER BY id MEASURES CLASSIFIER() AS role ALL ROWS PER MATCH
        PATTERN (lower_label|higher_label|unknown_label)
        DEFINE lower_label AS label<'q', higher_label AS label>='q',
               unknown_label AS id>0) ORDER BY id";
    let plan = rows(&ctx, &format!("EXPLAIN {classify}")).await.join("\n");
    assert!(plan.contains("static_input=PackedComparisons"), "{plan}");
    assert_eq!(
        rows(&ctx, classify).await,
        ["1 lower_label", "2 unknown_label", "3 lower_label"]
    );
}

#[tokio::test]
async fn selected_edges_gather_raw_values_from_normalized_float_partitions() {
    let sql = "WITH readings(id,k,kind) AS (VALUES
      (1,0.0::DOUBLE,'open'),(2,'-0'::DOUBLE,'read'),(3,0.0::DOUBLE,'read'),
      (4,'-0'::DOUBLE,'close'),(5,'NaN'::DOUBLE,'open'),(6,'NaN'::DOUBLE,'read'),
      (7,'NaN'::DOUBLE,'close'),(8,NULL::DOUBLE,'open'),(9,NULL::DOUBLE,'read'),
      (10,NULL::DOUBLE,'close'))
      SELECT start_id,CAST(first_key AS VARCHAR),CAST(last_key AS VARCHAR),samples
      FROM readings MATCH_RECOGNIZE (PARTITION BY k ORDER BY id
        MEASURES FIRST(o.id) AS start_id,FIRST(r.k) AS first_key,LAST(r.k) AS last_key,
          COUNT(r.*) AS samples ONE ROW PER MATCH PATTERN (o r+ c)
        DEFINE o AS kind='open',r AS kind='read',c AS kind='close') ORDER BY start_id";
    for batch in [2, 8192] {
        let ctx = context(batch, true);
        let display = physical_plan_text(&ctx, sql).await;
        assert_eq!(display.matches(":DirectEdge").count(), 3, "{display}");
        assert_eq!(
            rows(&ctx, sql).await,
            ["1 -0.0 0.0 2", "5 NaN NaN 1", "8 NULL NULL 1"]
        );
    }
}

#[tokio::test]
async fn running_float_measures_match_datafusion_bits_across_batches() {
    use datafusion::arrow::array::{ArrayRef, Float64Array};

    let ctx = context(2, true);
    let values = Arc::new(Float64Array::from(vec![
        Some(-0.0),
        Some(0.0),
        None,
        Some(-0.0),
        Some(1.0),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        Some(f64::from_bits(0x7ff8_0000_0000_0042)),
        Some(f64::from_bits(0xfff8_0000_0000_0007)),
        Some(f64::from_bits(0x7ff0_0000_0000_0011)),
        Some(2.0),
        Some(f64::from_bits(0xfff0_0000_0000_0012)),
        Some(f64::from_bits(0x7ff8_0000_0000_0013)),
        Some(f64::from_bits(0x7ff0_0000_0000_0014)),
        None,
    ])) as ArrayRef;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("k", DataType::Int32, false),
        Field::new("x", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(0..values.len() as i32)),
            Arc::new(Int32Array::from_iter_values(
                (0..values.len() as i32).map(|i| i / 9),
            )),
            values,
        ],
    )
    .unwrap();
    ctx.register_batch("samples", batch).unwrap();
    for partition in ["", "PARTITION BY k"] {
        let matched = format!(
            "SELECT s,lo,hi FROM samples MATCH_RECOGNIZE ({partition} ORDER BY id
        MEASURES SUM(x) AS s, MIN(x) AS lo, MAX(x) AS hi ALL ROWS PER MATCH
        OMIT EMPTY MATCHES PATTERN(a+) DEFINE a AS TRUE) ORDER BY id"
        );
        let ordinary = format!("SELECT SUM(x) OVER win, MIN(x) OVER win, MAX(x) OVER win
        FROM samples WINDOW win AS ({partition} ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW) ORDER BY id");
        assert!(
            physical_plan_text(&ctx, &matched)
                .await
                .contains("StreamingMatchWindowExec")
        );
        let mut observations = Vec::new();
        for sql in [matched, ordinary] {
            let mut bits = Vec::new();
            for batch in ctx.sql(&sql).await.unwrap().collect().await.unwrap() {
                for row in 0..batch.num_rows() {
                    bits.push(
                        batch
                            .columns()
                            .iter()
                            .enumerate()
                            .map(|(col_idx, column)| {
                                let values = column
                                    .as_any()
                                    .downcast_ref::<Float64Array>()
                                    .unwrap();
                                values.is_valid(row).then(|| {
                                    let value = values.value(row);
                                    // IEEE 754 / Rust leave NaN payload selection on `NaN + NaN`
                                    // unspecified across optimization levels (LLVM may commute
                                    // `fadd` in DataFusion's SlidingSumAccumulator). Preserve
                                    // exact bit checks for signed zeros, infinities, finite sums,
                                    // and MIN/MAX NaN payloads (which follow `total_cmp`), while
                                    // canonicalizing NaN payloads for SUM (column 0).
                                    if col_idx == 0 && value.is_nan() {
                                        f64::NAN.to_bits()
                                    } else {
                                        value.to_bits()
                                    }
                                })
                            })
                            .collect::<Vec<_>>(),
                    );
                }
            }
            observations.push(bits);
        }
        assert_eq!(observations[0], observations[1], "{partition}");
    }
}

#[tokio::test]
async fn direct_ambiguity_in_final_batch_replays_across_input_heads() {
    use datafusion::prelude::col;
    let ctx = context(8, true);
    let schema = Arc::new(Schema::new(vec![Field::new("seq", DataType::Int32, false)]));
    let batches = (0..5)
        .map(|batch| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from_iter_values(
                    batch * 8..(batch + 1) * 8,
                ))],
            )
            .unwrap()
        })
        .collect();
    let table = MemTable::try_new(schema, vec![batches])
        .unwrap()
        .with_sort_order(vec![vec![col("seq").sort(true, false)]]);
    ctx.register_table("ordered_rows", Arc::new(table)).unwrap();
    let sql = "SELECT seq,cls,mn FROM ordered_rows MATCH_RECOGNIZE (
        ORDER BY seq ASC NULLS LAST MEASURES CLASSIFIER() AS cls,MATCH_NUMBER() AS mn
        ALL ROWS PER MATCH PATTERN (A{33} B+ C)
        DEFINE A AS seq < 33, B AS seq >= 33 AND seq <= 38,
               C AS seq >= 38 AND seq <= 39) ORDER BY seq";
    // Row 38 can continue B+ or finish the match as C. Replay chooses the greedy B.
    let expected = (0..33)
        .map(|i| format!("{i} A 1"))
        .chain((33..=38).map(|i| format!("{i} B 1")))
        .chain(["39 C 1".to_string()])
        .collect::<Vec<_>>();
    assert_eq!(rows(&ctx, sql).await, expected);
    let analyzed = rows(&ctx, &format!("EXPLAIN ANALYZE {sql}"))
        .await
        .join(" ");
    assert!(analyzed.contains("input_batches=5,"), "{analyzed}");
    assert!(analyzed.contains("matches_emitted=1,"), "{analyzed}");
}

#[tokio::test]
async fn direct_linear_text_overlap_replays_before_committing_classifiers() {
    let sql = "WITH input(p, ord, v) AS (VALUES
          (1, 1, 'a'), (1, 2, 'b'), (1, 3, 'c1'),
          (2, 1, 'a'), (2, 2, 'b'), (2, 3, 'c1'), (2, 4, 'z'),
          (3, 1, CAST(NULL AS VARCHAR)))
        SELECT p, ord, cls FROM input MATCH_RECOGNIZE (
          PARTITION BY p ORDER BY ord MEASURES CLASSIFIER() AS cls
          ALL ROWS PER MATCH WITH UNMATCHED ROWS AFTER MATCH SKIP TO NEXT ROW
          PATTERN (A B+ C) DEFINE A AS v = 'a', B AS v < 'd', C AS v >= 'c')
        ORDER BY p, ord";
    for batch_size in [1, 3, 128] {
        let ctx = context_with_absence_options(batch_size, true, true, true);
        assert_eq!(
            rows(&ctx, sql).await,
            [
                "1 1 A", "1 2 B", "1 3 C", "2 1 A", "2 2 B", "2 3 B", "2 4 C", "3 1 NULL"
            ],
        );
    }
}

#[tokio::test]
async fn deterministic_define_errors_follow_reached_edges_across_heads() {
    for batch_size in [1, 2, 3, 7, 8192] {
        let ctx = context(batch_size, true);
        for force_general in [false, true] {
            ctx.sql(&format!(
                "SET match_recognize.diagnostics.disable_compact_paths = {force_general}"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
            let query = |predicate: &str| {
                format!(
                "WITH t(seq,den) AS (VALUES (1,0), (2,4), (3,0), (4,2), (5,0), (6,NULL))
                 SELECT lo, hi FROM t MATCH_RECOGNIZE (ORDER BY seq
                   MEASURES FIRST(A.seq) AS lo, LAST(B.seq) AS hi ONE ROW PER MATCH
                   PATTERN (A B) DEFINE A AS seq IN (1,3,5), B AS {predicate}) ORDER BY lo"
            )
            };
            let divide = query("24 / B.den > 3");
            assert_eq!(rows(&ctx, &divide).await, ["1 2", "3 4"]);
            let display = rows(&ctx, &format!("EXPLAIN {divide}")).await.join(" ");
            assert!(
                display.contains("static_input=PackedComparisons")
                    && display.contains("B: Incremental")
                    && display.contains("lane_scan=[generic:evaluator]"),
                "{display}"
            );

            // Reaching exactly the same failing expression must reproduce the
            // underlying SQL kernel error. A false guard suppresses its RHS.
            let reached = divide.replace("(2,4)", "(2,0)");
            let error = ctx
                .sql(&reached)
                .await
                .unwrap()
                .collect()
                .await
                .unwrap_err();
            assert!(
                error.to_string().to_lowercase().contains("divide by zero"),
                "{error}"
            );
            let guarded =
                query("B.den != 0 AND 24 / B.den > 3").replace("(2,4)", "(2,0)");
            assert_eq!(rows(&ctx, &guarded).await, ["3 4"]);
        }
    }
}

#[tokio::test]
async fn fallible_define_prev_next_defers_errors_to_demanded_targets() {
    for batch_size in [1, 2, 8192] {
        let ctx = context(batch_size, true);

        // Unreached zero at id=1 must not fail PREV(10 / v) evaluated only at id=4 (target id=3).
        let unreached_prev = "WITH t(id, v) AS (VALUES (1, 0), (2, 2), (3, 5), (4, 8))
            SELECT lo, hi FROM t MATCH_RECOGNIZE (
                ORDER BY id
                MEASURES FIRST(A.id) AS lo, LAST(B.id) AS hi
                ONE ROW PER MATCH PATTERN (A B)
                DEFINE A AS id = 3, B AS PREV(10 / v) = 2
            ) ORDER BY lo";
        assert_eq!(rows(&ctx, unreached_prev).await, ["3 4"]);

        // Same query in a match-aware DEFINE (mixed with COUNT(B.*)) also avoids unreached errors.
        let match_aware_prev = "WITH t(id, v) AS (VALUES (1, 0), (2, 2), (3, 5), (4, 8))
            SELECT lo, hi FROM t MATCH_RECOGNIZE (
                ORDER BY id
                MEASURES FIRST(A.id) AS lo, LAST(B.id) AS hi
                ONE ROW PER MATCH PATTERN (A B+)
                DEFINE A AS id = 3, B AS COUNT(B.*) <= 2 AND PREV(10 / v) = 2
            ) ORDER BY lo";
        assert_eq!(rows(&ctx, match_aware_prev).await, ["3 4"]);

        // Reached target zero at id=3 must still raise divide by zero.
        let reached_prev = unreached_prev.replace("(3, 5)", "(3, 0)");
        let error = ctx
            .sql(&reached_prev)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err();
        assert!(
            error.to_string().to_lowercase().contains("divide by zero"),
            "{error}"
        );

        // Unreached zero at id=4 must not fail NEXT(10 / v) evaluated only at id=2 (target id=3).
        let unreached_next = "WITH t(id, v) AS (VALUES (1, 8), (2, 8), (3, 5), (4, 0))
            SELECT lo, hi FROM t MATCH_RECOGNIZE (
                ORDER BY id
                MEASURES FIRST(A.id) AS lo, LAST(B.id) AS hi
                ONE ROW PER MATCH PATTERN (A B)
                DEFINE A AS id = 1, B AS NEXT(10 / v) = 2
            ) ORDER BY lo";
        assert_eq!(rows(&ctx, unreached_next).await, ["1 2"]);

        // Out-of-partition target returns typed default (99), while an existing NULL target
        // returns SQL NULL (not the default 99) and never raises on unreached zeros.
        let default_and_null =
            "WITH t(p, id, v) AS (VALUES (1, 1, 0), (2, 1, NULL), (2, 2, 5), (2, 3, 0))
            SELECT p, id FROM t MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY id
                ALL ROWS PER MATCH PATTERN (A)
                DEFINE A AS id IN (1, 2) AND PREV(10 / v, 1, 99) = 99
            ) ORDER BY p, id";
        assert_eq!(rows(&ctx, default_and_null).await, ["1 1", "2 1"]);
    }
}
