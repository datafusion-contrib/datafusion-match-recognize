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

use crate::support::optimizer as support;

mod stateful;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::Constraint;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, collect_partitioned,
    displayable, execution_plan::reset_plan_states, sorts::sort::SortExec,
};
#[allow(unused_imports)]
use datafusion::prelude::ParquetReadOptions;
use datafusion_hash_grouped_order::{GroupEmitOrder, HashGroupedOrderExec};
use std::sync::Arc;
use support::{
    confidence::{find_operator, matcher_metric, run_query_with_plan},
    *,
};

const SORT_PUSHDOWN_EVENTS: &str = "WITH events(customer, ts, price) AS (
    VALUES ('Bob', 2, 50), ('Alice', 1, 30), ('Bob', 1, 40),
           ('Alice', 2, 20), ('Alice', 1, 10), ('Bob', 3, 5)
)";

fn ordering_stages(
    plan: &Arc<dyn ExecutionPlan>,
    below_matcher: bool,
    output: &mut Vec<(bool, String)>,
) {
    let below_matcher = below_matcher || plan.name() == "MatchRecognizePatternExec";
    if let Some(sort) = plan.downcast_ref::<SortExec>() {
        output.push((below_matcher, sort.expr().to_string()));
    } else if below_matcher
        && let Some(group) = plan.downcast_ref::<HashGroupedOrderExec>()
    {
        let order = match group.config().emit_order {
            GroupEmitOrder::PartitionKeyOrder => plan
                .output_ordering()
                .expect("ordered groups advertise the full matcher input ordering")
                .to_string(),
            GroupEmitOrder::Unordered => group
                .output_group_order()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        };
        output.push((true, order));
    }
    for child in plan.children() {
        ordering_stages(child, below_matcher, output);
    }
}

/// Validate this matcher's raw stream, before output filters or sorts can hide
/// replayed context. Preserve physical partitions for ordering; keys are global.
async fn checked_matcher_batches(
    ctx: &SessionContext,
    matcher: &Arc<dyn ExecutionPlan>,
    label: &str,
) -> TestResult<Vec<Vec<RecordBatch>>> {
    let matcher = reset_plan_states(Arc::clone(matcher))?;
    let partitions = timeout(
        QUERY_TIMEOUT,
        collect_partitioned(Arc::clone(&matcher), ctx.task_ctx()),
    )
    .await??;
    let properties = matcher.equivalence_properties();
    let schema = matcher.schema();
    for ordering in properties.oeq_class().iter() {
        let fields = ordering
            .iter()
            .map(|sort| {
                Ok(SortField::new_with_options(
                    sort.expr.data_type(schema.as_ref())?,
                    sort.options,
                ))
            })
            .collect::<datafusion::common::Result<Vec<_>>>()?;
        let converter = RowConverter::new(fields)?;
        for (partition, batches) in partitions.iter().enumerate() {
            let mut previous: Option<OwnedRow> = None;
            for batch in batches {
                let columns = ordering
                    .iter()
                    .map(|sort| sort.expr.evaluate(batch)?.into_array(batch.num_rows()))
                    .collect::<datafusion::common::Result<Vec<_>>>()?;
                let rows = converter.convert_columns(&columns)?;
                for row in rows.iter() {
                    assert!(
                        previous.as_ref().is_none_or(|last| last.row() <= row),
                        "{label}: raw partition {partition} violates {ordering}"
                    );
                    previous = Some(row.owned());
                }
            }
        }
    }
    for constraint in properties.constraints().iter() {
        let (indices, primary) = match constraint {
            Constraint::PrimaryKey(indices) => (indices, true),
            Constraint::Unique(indices) => (indices, false),
        };
        let converter = RowConverter::new(
            indices
                .iter()
                .map(|&index| SortField::new(schema.field(index).data_type().clone()))
                .collect(),
        )?;
        let mut seen = BTreeSet::new();
        for batch in partitions.iter().flatten() {
            let columns = indices
                .iter()
                .map(|&index| Arc::clone(batch.column(index)))
                .collect::<Vec<_>>();
            let rows = converter.convert_columns(&columns)?;
            for (index, row) in rows.iter().enumerate() {
                let has_null = columns.iter().any(|column| column.is_null(index));
                assert!(!primary || !has_null, "{label}: NULL in {constraint:?}");
                // Nullable UNIQUE determinants do not constrain NULL rows.
                if !has_null {
                    assert!(
                        seen.insert(row.as_ref().to_vec()),
                        "{label}: duplicate raw key for {constraint:?}"
                    );
                }
            }
        }
    }
    Ok(partitions)
}

fn assert_matcher_input_is_uncapped(plan: &Arc<dyn ExecutionPlan>) -> TestResult<()> {
    let matcher = find_operator(plan, "MatchRecognizePatternExec").unwrap();
    matcher.children()[0].apply(|input| {
        assert!(
            input.fetch().is_none(),
            "output LIMIT must not cap matcher input\n{}",
            displayable(plan.as_ref()).indent(true)
        );
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

fn assert_matcher_ordering_stages(
    plan: &Arc<dyn ExecutionPlan>,
    above: usize,
    below: usize,
) -> Vec<(bool, String)> {
    let mut sorts = Vec::new();
    ordering_stages(plan, false, &mut sorts);
    assert_eq!(
        sorts.iter().filter(|(below, _)| !below).count(),
        above,
        "unexpected sorts above matcher\n{}",
        displayable(plan.as_ref()).indent(true)
    );
    assert_eq!(
        sorts.iter().filter(|(below, _)| *below).count(),
        below,
        "unexpected ordering stages below matcher\n{}",
        displayable(plan.as_ref()).indent(true)
    );
    sorts
}

#[tokio::test(flavor = "multi_thread")]
async fn matcher_fallback_shares_input_sorts_and_preserves_output_limits()
-> TestResult<()> {
    for partitions in [1, 4] {
        let ctx =
            ConfidenceContextBuilder::new(1, partitions, MatchRecognizeConfig::default())
                .build()
                .await?;
        for (name, columns, measures, expected) in [
            (
                "ordinary",
                "customer, ts, price",
                "",
                vec![
                    "Alice 1 10",
                    "Alice 1 30",
                    "Alice 2 20",
                    "Bob 1 40",
                    "Bob 2 50",
                    "Bob 3 5",
                ],
            ),
            (
                "metadata",
                "customer, ts, price, mn",
                "MEASURES MATCH_NUMBER() AS mn",
                vec![
                    "Alice 1 10 1",
                    "Alice 1 30 1",
                    "Alice 2 20 1",
                    "Bob 1 40 1",
                    "Bob 2 50 1",
                    "Bob 3 5 1",
                ],
            ),
            (
                "SQL projection",
                "price, customer, ts, mn",
                "MEASURES MATCH_NUMBER() AS mn",
                vec![
                    "10 Alice 1 1",
                    "30 Alice 1 1",
                    "20 Alice 2 1",
                    "40 Bob 1 1",
                    "50 Bob 2 1",
                    "5 Bob 3 1",
                ],
            ),
        ] {
            let query = format!(
                "{SORT_PUSHDOWN_EVENTS}
                SELECT {columns} FROM events MATCH_RECOGNIZE (
                    PARTITION BY customer ORDER BY ts {measures}
                    ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS TRUE
                ) ORDER BY customer, ts, price"
            );
            let (rows, plan) = run_query_with_plan(&ctx, &query, name).await?;
            assert_eq!(rows, expected, "{name}, partitions={partitions}");
            let sorts = assert_matcher_ordering_stages(&plan, 0, 1);
            assert_eq!(
                sorts[0].1,
                "customer@0 ASC NULLS LAST, ts@1 ASC NULLS LAST, price@2 ASC NULLS LAST"
            );

            // The generic fallback retains an output cap above the matcher.
            // Assert its observable result and uncapped input, allowing future
            // safe sort/limit implementations to choose a different plan shape.
            let (limited, limited_plan) = run_query_with_plan(
                &ctx,
                &format!("{query} LIMIT 3"),
                &format!("limited {name}"),
            )
            .await?;
            assert_eq!(
                limited,
                expected[..3],
                "limited {name}, partitions={partitions}"
            );
            assert_matcher_input_is_uncapped(&limited_plan)?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn computed_partition_keys_allow_native_aggregate_fusion() -> TestResult<()> {
    use datafusion::arrow::array::{ArrayRef, Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::MemTable;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
    use datafusion::physical_plan::repartition::RepartitionExec;

    for partitions in [2, 4] {
        let ctx = ConfidenceContextBuilder::new(
            8192,
            partitions,
            MatchRecognizeConfig::default(),
        )
        .build()
        .await?;
        let batch = RecordBatch::try_from_iter([
            (
                "sensor",
                Arc::new(StringArray::from(vec![
                    "a", "A", "a", "A", "a", "b", "B", "b",
                ])) as ArrayRef,
            ),
            (
                "seq",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 1, 2, 3])) as ArrayRef,
            ),
            (
                "temperature",
                Arc::new(Int64Array::from(vec![18, 19, 22, 17, 24, 16, 18, 25]))
                    as ArrayRef,
            ),
        ])?;
        // The computed FIRST argument keeps this unbounded measure program in
        // downstream aggregation, where DataFusion can fuse the two stages.
        for (table, nullable) in
            [("nonnull_key_events", false), ("nullable_key_events", true)]
        {
            let batch = batch.clone().with_schema(Arc::new(Schema::new(vec![
                Field::new("sensor", DataType::Utf8, nullable),
                Field::new("seq", DataType::Int64, false),
                Field::new("temperature", DataType::Int64, false),
            ])))?;
            ctx.register_table(
                table,
                Arc::new(MemTable::try_new(
                    batch.schema(),
                    (0..4).map(|part| vec![batch.slice(part * 2, 2)]).collect(),
                )?),
            )?;
            for (prefix, source, key) in [
                (String::new(), table, "upper(sensor)"),
                (
                    format!(
                        "WITH keyed AS (
                            SELECT upper(sensor) AS key, seq, temperature FROM {table})"
                    ),
                    "keyed",
                    "key",
                ),
            ] {
                let query = format!(
                    "{prefix} SELECT start_seq, end_seq, n FROM {source} MATCH_RECOGNIZE (
                    PARTITION BY {key} ORDER BY seq
                    MEASURES FIRST(abs(COLD.seq)) AS start_seq, LAST(WARM.seq) AS end_seq,
                        COUNT(*) AS n
                    ONE ROW PER MATCH PATTERN (COLD+ WARM)
                    DEFINE COLD AS temperature < 20, WARM AS temperature >= 20)"
                );
                let (mut rows, plan) =
                    run_query_with_plan(&ctx, &query, "computed cold edge").await?;
                rows.sort();
                assert_eq!(rows, ["1 3 3", "1 3 3", "4 5 2"], "{table}, {key}");
                let edge_query = query.replace("abs(COLD.seq)", "COLD.seq");
                let (mut edge_rows, edge_plan) =
                    run_query_with_plan(&ctx, &edge_query, "direct cold edge").await?;
                edge_rows.sort();
                assert_eq!(edge_rows, rows);
                assert!(
                    displayable(edge_plan.as_ref())
                        .indent(true)
                        .to_string()
                        .contains(":DirectEdge")
                );
                assert!(find_operator(&edge_plan, "AggregateExec").is_none());
                let text = displayable(plan.as_ref()).indent(true).to_string();
                let matcher = find_operator(&plan, "MatchRecognizePatternExec").unwrap();
                let key_names = |partitioning: &Partitioning| {
                    let Partitioning::Hash(keys, count) = partitioning else {
                        panic!("expected hash partitioning\n{text}");
                    };
                    assert_eq!(*count, partitions, "{text}");
                    assert_eq!(keys.len(), 1, "{text}");
                    keys.iter()
                        .map(|key| {
                            key.downcast_ref::<Column>().unwrap().name().to_owned()
                        })
                        .collect::<Vec<_>>()
                };
                // Prepared key columns retain their identities when projection
                // changes their positions in the matcher output.
                assert_eq!(
                    key_names(matcher.output_partitioning()),
                    key_names(matcher.children()[0].output_partitioning())
                );
                let mut modes = Vec::new();
                plan.apply(|node| {
                    if node.name() == "MatchRecognizePatternExec" {
                        return Ok(TreeNodeRecursion::Jump);
                    }
                    if partitions == 4 {
                        assert!(
                            !node.is::<RepartitionExec>(),
                            "unexpected output exchange\n{text}"
                        );
                    }
                    if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
                        modes.push(*aggregate.mode());
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
                let expected = if partitions == 4 {
                    vec![AggregateMode::SinglePartitioned]
                } else {
                    vec![AggregateMode::FinalPartitioned, AggregateMode::Partial]
                };
                assert_eq!(modes, expected, "{text}");
            }
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn matcher_fallback_preserves_parallel_hash_layout() -> TestResult<()> {
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;

    let ctx = ConfidenceContextBuilder::new(1, 4, MatchRecognizeConfig::default())
        .build()
        .await?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("customer", DataType::Int32, false),
        Field::new("ts", DataType::Int32, false),
        Field::new("price", DataType::Int32, false),
    ]));
    let mut partitions = Vec::new();
    for partition in 0..4 {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from((0..8).collect::<Vec<_>>())),
                Arc::new(Int32Array::from(vec![partition % 2; 8])),
                Arc::new(Int32Array::from(
                    (0..8)
                        .map(|customer| (3 - partition) * 10 + customer)
                        .collect::<Vec<_>>(),
                )),
            ],
        )?;
        partitions.push(vec![batch]);
    }
    ctx.register_table(
        "parallel_sort_events",
        Arc::new(MemTable::try_new(schema, partitions)?),
    )?;
    let query = "SELECT customer, ts, price FROM parallel_sort_events
        MATCH_RECOGNIZE (
            PARTITION BY customer ORDER BY ts
            ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS TRUE
        ) ORDER BY customer, ts, price";
    let expected = (0..8)
        .flat_map(|customer| {
            [
                format!("{customer} 0 {}", 10 + customer),
                format!("{customer} 0 {}", 30 + customer),
                format!("{customer} 1 {customer}"),
                format!("{customer} 1 {}", 20 + customer),
            ]
        })
        .collect::<Vec<_>>();
    let (rows, plan) =
        run_query_with_plan(&ctx, query, "parallel order pushdown").await?;
    assert_eq!(rows, expected);
    let stages = assert_matcher_ordering_stages(&plan, 0, 1);
    assert_eq!(
        stages[0].1,
        "customer@0 ASC NULLS LAST, ts@1 ASC NULLS LAST, price@2 ASC NULLS LAST"
    );
    let matcher = find_operator(&plan, "MatchRecognizePatternExec").unwrap();
    match matcher.properties().output_partitioning() {
        Partitioning::Hash(keys, 4) => {
            assert_eq!(keys.len(), 1);
            let column = keys[0]
                .downcast_ref::<datafusion::physical_expr::expressions::Column>()
                .unwrap();
            assert_eq!((column.name(), column.index()), ("customer", 0));
        }
        other => panic!(
            "expected Hash(customer@0, 4), got {other:?}\n{}",
            displayable(plan.as_ref()).indent(true)
        ),
    }
    assert!(find_operator(&plan, "SortPreservingMergeExec").is_some());

    let (limited, limited_plan) = run_query_with_plan(
        &ctx,
        &format!("{query} LIMIT 3"),
        "parallel order pushdown with limit",
    )
    .await?;
    assert_eq!(limited, expected[..3]);
    assert_matcher_input_is_uncapped(&limited_plan)?;

    // A computed output keeps a projection between the merge and matcher.
    // Removing its local TopK must preserve the scope of the output limit.
    let projected_query = "SELECT customer, ts, price, price + 1 AS marked
        FROM parallel_sort_events MATCH_RECOGNIZE (
            PARTITION BY customer ORDER BY ts
            ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS TRUE
        ) ORDER BY customer, ts, price LIMIT 3";
    let (projected, projected_plan) = run_query_with_plan(
        &ctx,
        projected_query,
        "parallel order pushdown with projection and limit",
    )
    .await?;
    assert_eq!(projected, ["0 0 10 11", "0 0 30 31", "0 1 0 1"]);
    assert_matcher_input_is_uncapped(&projected_plan)?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn matcher_generated_sort_keys_keep_the_required_output_sort() -> TestResult<()> {
    for partitions in [1, 4] {
        let ctx =
            ConfidenceContextBuilder::new(1, partitions, MatchRecognizeConfig::default())
                .build()
                .await?;
        for (columns, measures, rows_per_match, pattern, order, expected) in [
            (
                "customer, n",
                "COUNT(*) AS n",
                "ONE ROW PER MATCH",
                "A{1,2}",
                "customer, n",
                vec!["Alice 1", "Alice 2", "Bob 1", "Bob 2"],
            ),
            (
                "customer, mn",
                "MATCH_NUMBER() AS mn",
                "ONE ROW PER MATCH",
                "A",
                "customer, mn DESC",
                vec!["Alice 3", "Alice 2", "Alice 1", "Bob 3", "Bob 2", "Bob 1"],
            ),
            (
                "customer, label",
                "CLASSIFIER() AS label",
                "ALL ROWS PER MATCH",
                "B A",
                "customer, label",
                vec!["Alice A", "Alice B", "Bob A", "Bob B"],
            ),
        ] {
            let definitions = if pattern == "B A" {
                "A AS TRUE, B AS TRUE"
            } else {
                "A AS TRUE"
            };
            let query = format!(
                "{SORT_PUSHDOWN_EVENTS}
             SELECT {columns} FROM events MATCH_RECOGNIZE (
                 PARTITION BY customer ORDER BY ts MEASURES {measures}
                 {rows_per_match} PATTERN ({pattern})
                 DEFINE {definitions}
             ) ORDER BY {order}"
            );
            let (rows, plan) =
                run_query_with_plan(&ctx, &query, "matching output order").await?;
            assert_eq!(rows, expected, "{query}");
            assert_matcher_ordering_stages(&plan, 1, 1);
        }
    }
    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 SimplifyExpressions rewrites CASE into AND/OR eagerly evaluating fallible branches (fixed in DataFusion 56).
/*
#[tokio::test(flavor = "multi_thread")]
async fn matcher_fallback_preserves_timestamp_order_and_error_scope() -> TestResult<()> {
    for partitions in [1, 4] {
        let ctx =
            ConfidenceContextBuilder::new(1, partitions, MatchRecognizeConfig::default())
                .build()
                .await?;
        // Consuming DESC would produce no A-B match. Literal output therefore
        // observes matching chronology independently of the plan assertions.
        let query = "WITH events(customer, ts, price) AS (
            VALUES ('Alice', 2, 20), ('Bob', 2, 30), ('Alice', 1, 5), ('Bob', 1, 7)
        ) SELECT customer, ts, price FROM events MATCH_RECOGNIZE (
            PARTITION BY customer ORDER BY ts
            ALL ROWS PER MATCH PATTERN (A B)
            DEFINE A AS price < 10, B AS price >= 10
        ) ORDER BY customer, ts DESC, price";
        let (rows, plan) =
            run_query_with_plan(&ctx, query, "descending output order").await?;
        assert_eq!(rows, ["Alice 2 20", "Alice 1 5", "Bob 2 30", "Bob 1 7"]);
        let sorts = assert_matcher_ordering_stages(&plan, 1, 1);
        assert!(sorts[0].1.contains("DESC"), "{sorts:?}");
        assert!(
            !sorts[1].1.is_empty() && !sorts[1].1.contains("DESC"),
            "{sorts:?}"
        );

        let query = "WITH events(customer, ts, price) AS (
            VALUES ('Alice', 1, 0), ('Alice', 1, 2), ('Alice', 1, 5), ('Bob', 1, 0), ('Bob', 1, 1)
        ) SELECT customer, ts, price FROM events MATCH_RECOGNIZE (
            PARTITION BY customer ORDER BY ts
            ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS price <> 0
        ) ORDER BY customer, ts, 10 / price";
        let (rows, plan) =
            run_query_with_plan(&ctx, query, "computed output order").await?;
        assert_eq!(rows, ["Alice 1 5", "Alice 1 2", "Bob 1 1"]);
        assert_matcher_ordering_stages(&plan, 1, 1);
    }
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn optimizer_bound_source_and_plans_are_covered() -> TestResult<()> {
    let baseline_ctx = setup_context(RoundTripConfig::Default).await?;
    for case in roundtrip_cases() {
        let rows = run_query_lines_sorted(&baseline_ctx, case.query, case.name).await?;
        assert_eq!(
            rows,
            sorted_rows(case.expected_rows),
            "unexpected baseline rows for {}",
            case.name
        );
        assert_match_numbers(&rows, case.name, case.match_number_check);

        let explain = explain_text(&baseline_ctx, case.query, case.name).await?;
        assert_plan_fragments(case.name, &explain, case.expected_plan_fragments);
        assert_substrait_roundtrip_matches(&baseline_ctx, case, &rows, false).await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn optimized_bound_source_survives_substrait_roundtrip() -> TestResult<()> {
    let ctx = setup_context(RoundTripConfig::Default).await?;
    let case = RoundTripCase {
        name: "optimized_native_one_row_source",
        query: "SELECT part, match_no, n FROM optimizer_source_events
            MATCH_RECOGNIZE (PARTITION BY part ORDER BY ord
            MEASURES MATCH_NUMBER() AS match_no, COUNT(*) AS n
            ONE ROW PER MATCH PATTERN (A+) DEFINE A AS true)
            WHERE part = 1 ORDER BY part, match_no",
        expected_rows: &["1 1 8"],
        match_number_check: MatchNumberCheck::Dense(DenseCheck {
            key_columns: 1,
            match_number_column: 1,
        }),
        expected_plan_fragments: &[],
    };
    let rows = run_query_lines_sorted(&ctx, case.query, case.name).await?;
    assert_eq!(rows, sorted_rows(case.expected_rows));
    assert_substrait_roundtrip_matches(&ctx, &case, &rows, true).await
}

#[tokio::test(flavor = "multi_thread")]
async fn runtime_absent_symbol_pruning_disabled_outputs_match_default() -> TestResult<()>
{
    use datafusion::arrow::array::{ArrayRef, Int32Array, StringArray};
    use datafusion::datasource::MemTable;
    use datafusion::prelude::col;

    let optimizer_disabled_ctx =
        setup_context(RoundTripConfig::RuntimeAbsentSymbolPruningDisabled).await?;

    for case in roundtrip_cases() {
        let optimizer_disabled_rows = run_query_lines_sorted(
            &optimizer_disabled_ctx,
            case.query,
            &format!("{} runtime_absent_symbol_pruning_disabled", case.name),
        )
        .await?;
        assert_eq!(
            optimizer_disabled_rows,
            sorted_rows(case.expected_rows),
            "runtime absent-symbol pruning disabled output changed for {}",
            case.name
        );
        assert_match_numbers(
            &optimizer_disabled_rows,
            case.name,
            case.match_number_check,
        );

        let disabled_explain = explain_text(
            &optimizer_disabled_ctx,
            case.query,
            &format!(
                "{} runtime_absent_symbol_pruning_disabled explain",
                case.name
            ),
        )
        .await?;
        assert_plan_fragments(
            &format!("{} construction normalization", case.name),
            &disabled_explain,
            case.expected_plan_fragments,
        );
    }

    // Deliver both partitions in one batch: partition 1 is closed and has
    // 64 rows, meeting the coarse-work threshold for a shared collection.
    // B is present globally, but absent throughout partition 1.
    let input = RecordBatch::try_from_iter([
        (
            "part",
            Arc::new(Int32Array::from_iter_values((0..128).map(|i| i / 64 + 1)))
                as ArrayRef,
        ),
        (
            "ord",
            Arc::new(Int32Array::from_iter_values((0..128).map(|i| i % 64 + 1)))
                as ArrayRef,
        ),
        (
            "phase",
            Arc::new(StringArray::from_iter_values(
                (0..128).map(|i| if i == 127 { "B" } else { "A" }),
            )) as ArrayRef,
        ),
    ])?;
    let query = "SELECT part, match_no, n FROM absent_symbol_events MATCH_RECOGNIZE (
        PARTITION BY part ORDER BY ord
        MEASURES MATCH_NUMBER() AS match_no, COUNT(*) AS n
        ONE ROW PER MATCH PATTERN (A+ B)
        DEFINE A AS phase = 'A', B AS phase = 'B'
    ) ORDER BY part, match_no";
    for disabled in [false, true] {
        let mut config = MatchRecognizeConfig::default();
        config.diagnostics.disable_pattern_optimizer = disabled;
        let ctx = ConfidenceContextBuilder::new(256, 1, config)
            .build()
            .await?;
        let table = MemTable::try_new(input.schema(), vec![vec![input.clone()]])?
            .with_sort_order(vec![vec![
                col("part").sort(true, false),
                col("ord").sort(true, false),
            ]]);
        ctx.register_table("absent_symbol_events", Arc::new(table))?;
        let label = format!("closed absent-symbol partition, disabled={disabled}");
        let (rows, plan) = run_query_with_plan(&ctx, query, &label).await?;
        assert_eq!(rows, ["2 1 64"], "{label}");
        let pruned = matcher_metric(plan.as_ref(), "static_absence_pruned_partitions");
        if disabled {
            assert_eq!(pruned, 0, "{label}");
        } else {
            assert!(pruned > 0, "{label}: no absent-symbol partition was pruned");
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn topk_does_not_truncate_distinct_matcher_input() -> TestResult<()> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_parallel_no_partition = true;
    let ctx = ConfidenceContextBuilder::new(8192, 1, config)
        .build()
        .await?;

    let rows = run_query_lines_sorted(
        &ctx,
        DISTINCT_SOURCE_TOPK_QUERY,
        "distinct source TopK results",
    )
    .await?;
    assert_eq!(rows, ["2"]);

    let explain = explain_text(
        &ctx,
        DISTINCT_SOURCE_TOPK_QUERY,
        "distinct source TopK plan",
    )
    .await?;
    let (_, physical_plan) = explain
        .split_once("physical_plan")
        .expect("EXPLAIN should include a physical plan");
    let (_, matcher_input) = physical_plan
        .split_once("MatchRecognizePatternExec:")
        .expect("physical plan should include a MatchRecognizePatternExec");
    assert!(
        matcher_input.contains("AggregateExec:"),
        "matcher input should retain the DISTINCT aggregate\n{explain}"
    );
    assert!(
        !matcher_input.contains("lim=[1]"),
        "TopK must not limit the DISTINCT aggregate below the matcher\n{explain}"
    );

    Ok(())
}

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 does not emit Partitioning::Range for Hive-partitioned scans (added in DataFusion 56).
/*
#[tokio::test(flavor = "multi_thread")]
async fn hive_ranges_survive_matching_without_a_grouping_exchange() -> TestResult<()> {
    let directory = tempfile::tempdir()?;
    for part in 1..=2 {
        let path = directory.path().join(format!("part={part}"));
        std::fs::create_dir(&path)?;
        std::fs::write(path.join("events.json"), "{\"id\":1}\n{\"id\":2}\n")?;
    }
    let ctx = ConfidenceContextBuilder::new(8192, 2, MatchRecognizeConfig::default())
        .build()
        .await?;
    ctx.sql("SET datafusion.optimizer.preserve_file_partitions = 1")
        .await?
        .collect()
        .await?;
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE range_events (id INT, part INT)
         STORED AS JSON PARTITIONED BY (part) LOCATION '{}'",
        directory.path().display()
    ))
    .await?
    .collect()
    .await?;

    // Include an idle physical partition and nullable patterns without terminal empty matches.
    for (pattern, predicate, expected, expected_skew) in [
        ("A+", "id > 0", vec!["1 2", "2 2"], "0%"),
        ("A+", "part = 1", vec!["1 2"], "100%"),
        ("A*", "id > 0", vec!["1 2", "2 2"], "0%"),
        ("A+", "SUM(A.id) > 0", vec!["1 2", "2 2"], "0%"),
    ] {
        let query = format!(
            "SELECT part, COUNT(*) FROM range_events MATCH_RECOGNIZE (
             PARTITION BY part ORDER BY id ALL ROWS PER MATCH
             PATTERN ({pattern}) DEFINE A AS {predicate})
             GROUP BY part ORDER BY part"
        );
        let (rows, plan) = run_query_with_plan(&ctx, &query, pattern).await?;
        assert_eq!(rows, expected, "{query}");
        let matcher = find_operator(&plan, "MatchRecognizePatternExec").unwrap();
        assert!(
            matches!(matcher.output_partitioning(), Partitioning::Range(range)
            if range.partition_count() == 2)
        );
        let text = displayable(plan.as_ref()).indent(false).to_string();
        assert!(!text.contains("RepartitionExec:"), "{text}");
        let metrics = matcher.metrics().unwrap();
        let skew = metrics
            .iter()
            .find(|metric| metric.value().name() == "output_rows_skew")
            .expect("matcher output skew")
            .value()
            .to_string();
        assert_eq!(skew, expected_skew, "{query}");
    }
    Ok(())
}
*/

// Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 LEFT JOIN statistics wrongly preserve right-side null_count=0, folding rightkey IS NULL to empty (fixed in DataFusion 56).
/*
#[tokio::test(flavor = "multi_thread")]
async fn parquet_outer_join_nulls_survive_statistics_pruning() -> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(8192, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    let directory = tempfile::tempdir()?;
    for (name, values) in [("l", "(1), (2), (CAST(NULL AS INT))"), ("r", "(1)")] {
        let path = directory.path().join(format!("{name}.parquet"));
        run_query_lines_sorted(
            &ctx,
            &format!(
                "COPY (SELECT column1 AS k FROM (VALUES {values}))
                TO '{}' STORED AS PARQUET",
                path.display()
            ),
            "write join test_case",
        )
        .await?;
        ctx.register_parquet(name, path.to_str().unwrap(), ParquetReadOptions::default())
            .await?;
    }
    let joined = "SELECT l.k AS leftkey, r.k AS rightkey FROM l LEFT JOIN r ON l.k = r.k";
    assert_eq!(
        run_query_lines_sorted(&ctx, joined, "plain padded join").await?,
        ["1 1", "2 NULL", "NULL NULL"],
    );
    // The right Parquet column has no NULLs; the join introduces two.
    assert_eq!(
        run_query_lines_sorted(
            &ctx,
            &format!(
                "WITH joined AS ({joined}) SELECT n FROM joined MATCH_RECOGNIZE (
                ORDER BY leftkey NULLS LAST MEASURES COUNT(*) AS n
                ONE ROW PER MATCH PATTERN (A+) DEFINE A AS rightkey IS NULL)"
            ),
            "match padded join",
        )
        .await?,
        ["2"],
    );
    Ok(())
}
*/

#[tokio::test(flavor = "multi_thread")]
async fn distinct_input_keys_follow_matcher_row_expansion() -> TestResult<()> {
    let ctx = ConfidenceContextBuilder::new(8192, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (label, matching, neighbor, preserves_key, expected) in [
        (
            "nonoverlapping nonempty",
            "AFTER MATCH SKIP PAST LAST ROW PATTERN(A B)",
            "id",
            true,
            vec!["1 1 1", "2 1 2"],
        ),
        (
            "overlapping",
            "AFTER MATCH SKIP TO NEXT ROW PATTERN(A B)",
            "id",
            false,
            vec!["1 1 1", "2 2 2", "2 1 2", "3 2 3"],
        ),
        (
            "buffered bare PREV context",
            "AFTER MATCH SKIP PAST LAST ROW PATTERN(A)",
            "PREV(id)",
            false,
            vec!["1 1 NULL", "2 2 1", "3 3 2"],
        ),
        (
            "buffered bare NEXT context",
            "AFTER MATCH SKIP PAST LAST ROW PATTERN(A)",
            "NEXT(id)",
            false,
            vec!["1 1 2", "2 2 3", "3 3 NULL"],
        ),
        (
            "buffered PREV context",
            "AFTER MATCH SKIP PAST LAST ROW PATTERN(A)",
            "PREV(12 / id)",
            false,
            vec!["1 1 NULL", "2 2 12", "3 3 6"],
        ),
        (
            "buffered NEXT context",
            "AFTER MATCH SKIP PAST LAST ROW PATTERN(A)",
            "NEXT(12 / id)",
            false,
            vec!["1 1 6", "2 2 4", "3 3 NULL"],
        ),
        (
            "visible empty",
            "SHOW EMPTY MATCHES AFTER MATCH SKIP PAST LAST ROW PATTERN(A*)",
            "id",
            true,
            vec!["1 1 1", "2 1 2", "3 1 3"],
        ),
        (
            "omitted empty",
            "OMIT EMPTY MATCHES AFTER MATCH SKIP PAST LAST ROW PATTERN(A*)",
            "id",
            true,
            vec!["1 1 1", "2 1 2", "3 1 3"],
        ),
    ] {
        let definitions = if matching.contains("A B") {
            "A AS true, B AS true"
        } else {
            "A AS true"
        };
        let query = format!(
            "WITH input AS (
                SELECT DISTINCT column1 AS id FROM (VALUES (1), (2), (2), (3))
            ) SELECT id,mn,neighbor FROM input MATCH_RECOGNIZE (
                ORDER BY id MEASURES MATCH_NUMBER() AS mn, {neighbor} AS neighbor
                ALL ROWS PER MATCH {matching} DEFINE {definitions})
                ORDER BY id,mn DESC"
        );
        let (rows, plan) = run_query_with_plan(&ctx, &query, label).await?;
        assert_eq!(rows, expected, "{label}");
        let matcher = find_operator(&plan, "MatchRecognizePatternExec").unwrap();
        assert!(
            !matcher.children()[0]
                .equivalence_properties()
                .constraints()
                .is_empty(),
            "{label}: DISTINCT input must carry a physical key\n{}",
            displayable(plan.as_ref()).indent(true)
        );
        let constraints = matcher.equivalence_properties().constraints();
        assert_eq!(
            !constraints.is_empty(),
            preserves_key,
            "{label}: unexpected matcher uniqueness\n{}",
            displayable(plan.as_ref()).indent(true)
        );
        if preserves_key {
            let schema = matcher.schema();
            let expected = BTreeSet::from(["id"]);
            for constraint in constraints.iter() {
                let (Constraint::PrimaryKey(indices) | Constraint::Unique(indices)) =
                    constraint;
                let names = indices
                    .iter()
                    .map(|&index| schema.field(index).name().as_str())
                    .collect::<BTreeSet<_>>();
                assert_eq!(names, expected, "{label}: unexpected matcher key columns");
            }
        }
        if neighbor != "id" {
            // These buffered navigation windows consume physical context rows
            // that the final row filter hides.
            let emitted = matcher
                .metrics()
                .expect("executed matcher metrics")
                .iter()
                .filter(|metric| metric.value().name() == "output_rows")
                .map(|metric| metric.value().as_usize())
                .sum::<usize>();
            assert!(
                emitted > rows.len(),
                "{label}: matcher emitted {emitted} rows"
            );
        }
        checked_matcher_batches(&ctx, matcher, label).await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn composite_keys_follow_output_projection_and_virtual_rows() -> TestResult<()> {
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::datasource::MemTable;

    for workers in [1, 2] {
        let ctx =
            ConfidenceContextBuilder::new(1, workers, MatchRecognizeConfig::default())
                .build()
                .await?;
        // Neither column is unique alone. DISTINCT below supplies the physical
        // composite key; MemTable's logical constraints do not reach its scan.
        let batch = RecordBatch::try_from_iter(vec![
            (
                "a",
                Arc::new(Int64Array::from(vec![1, 1, 2, 2])) as ArrayRef,
            ),
            (
                "b",
                Arc::new(Int64Array::from(vec![10, 20, 10, 20])) as ArrayRef,
            ),
        ])?;
        let table = MemTable::try_new(
            batch.schema(),
            vec![vec![batch.slice(0, 2)], vec![batch.slice(2, 2)]],
        )?;
        ctx.register_table("keyed_events", Arc::new(table))?;

        for (label, columns, mode, pattern, predicate, preserves_key, expected) in [
            (
                "reordered complete key",
                "b,a,mn",
                "ALL ROWS PER MATCH",
                "A+",
                "true",
                true,
                vec!["10 1 1", "10 2 1", "20 1 1", "20 2 1"],
            ),
            (
                "partial key",
                "a,mn",
                "ALL ROWS PER MATCH",
                "A+",
                "true",
                false,
                vec!["1 1", "1 1", "2 1", "2 1"],
            ),
            (
                "nullable pattern preserves the complete key",
                "b,a,mn",
                "ALL ROWS PER MATCH SHOW EMPTY MATCHES",
                "A*",
                "true",
                true,
                vec!["10 1 1", "10 2 1", "20 1 1", "20 2 1"],
            ),
            (
                "unmatched rows preserve the complete key",
                "b,a,mn",
                "ALL ROWS PER MATCH WITH UNMATCHED ROWS",
                "A",
                "b = 10",
                true,
                vec!["10 1 1", "10 2 1", "20 1 NULL", "20 2 NULL"],
            ),
        ] {
            let query = format!(
                "WITH input AS (SELECT DISTINCT a,b FROM keyed_events)
                 SELECT {columns} FROM input MATCH_RECOGNIZE (
                    PARTITION BY a ORDER BY b MEASURES MATCH_NUMBER() AS mn
                    {mode} AFTER MATCH SKIP PAST LAST ROW
                    PATTERN ({pattern}) DEFINE A AS {predicate}) ORDER BY {columns}"
            );
            let label = format!("{label}, workers={workers}");
            let (rows, plan) = run_query_with_plan(&ctx, &query, &label).await?;
            assert_eq!(rows, expected, "{label}");
            let matcher = find_operator(&plan, "MatchRecognizePatternExec").unwrap();
            assert_eq!(
                matcher.output_partitioning().partition_count(),
                workers,
                "{label}: exercise actual physical partitions"
            );
            let constraints = matcher.equivalence_properties().constraints();
            assert!(
                !matcher.children()[0]
                    .equivalence_properties()
                    .constraints()
                    .is_empty(),
                "{label}: test_case must supply a physical composite key\n{}",
                displayable(plan.as_ref()).indent(true)
            );
            assert_eq!(
                !constraints.is_empty(),
                preserves_key,
                "{label}: unexpected matcher key propagation\n{}",
                displayable(plan.as_ref()).indent(true)
            );
            if preserves_key {
                let schema = matcher.schema();
                let names = constraints
                    .iter()
                    .map(|constraint| match constraint {
                        Constraint::PrimaryKey(indices) | Constraint::Unique(indices) => {
                            indices
                                .iter()
                                .map(|&index| schema.field(index).name().as_str())
                                .collect::<BTreeSet<_>>()
                        }
                    })
                    .collect::<Vec<_>>();
                let expected = BTreeSet::from(["a", "b"]);
                assert!(
                    names.iter().all(|key| key == &expected),
                    "{label}: unexpected key columns: {names:?}"
                );
            }
            let partitions = checked_matcher_batches(&ctx, matcher, &label).await?;
            assert_eq!(
                partitions
                    .iter()
                    .filter(|batches| batches.iter().any(|batch| batch.num_rows() != 0))
                    .count(),
                workers,
                "{label}: raw checks must exercise every physical partition"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn navigation_context_retains_only_metadata_order() -> TestResult<()> {
    use datafusion::physical_expr::{PhysicalSortExpr, expressions::Column};

    let ctx = ConfidenceContextBuilder::new(8192, 1, MatchRecognizeConfig::default())
        .build()
        .await?;
    for (previous, following, emits_context_rows, raw_ids, expected) in [
        (
            "id",
            "id",
            false,
            vec![1, 2, 3, 4],
            "1 1 1 1 1\n2 2 1 2 2\n3 3 1 3 3\n4 4 1 4 4",
        ),
        (
            "PREV(id,2)",
            "id",
            true,
            vec![1, 1, 2, 1, 2, 3, 2, 3, 4],
            "1 1 1 NULL 1\n2 2 1 NULL 2\n3 3 1 1 3\n4 4 1 2 4",
        ),
        (
            "id",
            "NEXT(id,2)",
            true,
            vec![1, 2, 3, 2, 3, 4, 3, 4, 4],
            "1 1 1 1 3\n2 2 1 2 4\n3 3 1 3 NULL\n4 4 1 4 NULL",
        ),
        (
            "PREV(id)",
            "NEXT(id)",
            true,
            vec![1, 2, 1, 2, 3, 2, 3, 4, 3, 4],
            "1 1 1 NULL 2\n2 2 1 1 3\n3 3 1 2 4\n4 4 1 3 NULL",
        ),
        (
            "PREV(12 / id, 2)",
            "id",
            true,
            vec![1, 1, 2, 1, 2, 3, 2, 3, 4],
            "1 1 1 NULL 1\n2 2 1 NULL 2\n3 3 1 12 3\n4 4 1 6 4",
        ),
        (
            "id",
            "NEXT(12 / id, 2)",
            true,
            vec![1, 2, 3, 2, 3, 4, 3, 4, 4],
            "1 1 1 1 4\n2 2 1 2 3\n3 3 1 3 NULL\n4 4 1 4 NULL",
        ),
        (
            "PREV(12 / id)",
            "NEXT(12 / id)",
            true,
            vec![1, 2, 1, 2, 3, 2, 3, 4, 3, 4],
            "1 1 1 NULL 6\n2 2 1 12 4\n3 3 1 6 3\n4 4 1 4 NULL",
        ),
    ] {
        let query = format!(
            "WITH input(id) AS (VALUES (1),(2),(3),(4))
             SELECT id,mn,seq,previous,following FROM input MATCH_RECOGNIZE (
                ORDER BY id MEASURES MATCH_NUMBER() AS mn,
                MATCH_SEQUENCE_NUMBER() AS seq, {previous} AS previous,
                {following} AS following ALL ROWS PER MATCH
                AFTER MATCH SKIP PAST LAST ROW PATTERN(A) DEFINE A AS true)
             ORDER BY id"
        );
        let label = format!("{previous}, {following}");
        let (rows, plan) = run_query_with_plan(&ctx, &query, &label).await?;
        assert_eq!(rows, expected.lines().collect::<Vec<_>>(), "{label}");
        let matcher = find_operator(&plan, "MatchRecognizePatternExec").unwrap();
        assert_eq!(
            matcher.maintains_input_order(),
            vec![!emits_context_rows],
            "{label}"
        );
        let schema = matcher.schema();
        let indices = ["id", "__mr_match_number", "__mr_match_sequence_number"]
            .map(|name| schema.index_of(name))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let ordering = |index| {
            PhysicalSortExpr::new_default(Arc::new(Column::new(
                schema.field(index).name(),
                index,
            )))
            .nulls_last()
        };
        let properties = matcher.equivalence_properties();
        assert_eq!(
            properties.ordering_satisfy([ordering(indices[0])])?,
            !emits_context_rows,
            "{label}: incorrect input-key ordering claim"
        );
        assert_eq!(
            properties.ordering_satisfy([ordering(indices[1]), ordering(indices[0])])?,
            !emits_context_rows,
            "{label}: within-match input ordering"
        );
        assert!(
            properties.ordering_satisfy([ordering(indices[1]), ordering(indices[2])])?,
            "{label}: generated metadata ordering was lost"
        );
        // Execute the matcher itself: the final SQL filter hides context rows.
        let batches = checked_matcher_batches(&ctx, matcher, &label)
            .await?
            .into_iter()
            .flatten()
            .collect();
        let raw = convert_batches(schema.as_ref(), batches, false)?
            .into_iter()
            .map(|row| {
                let value =
                    |position: usize| row[indices[position]].parse::<i64>().unwrap();
                (value(0), value(1), value(2))
            })
            .collect::<Vec<_>>();
        assert_eq!(
            raw.iter().map(|row| row.0).collect::<Vec<_>>(),
            raw_ids,
            "{label}"
        );
        assert!(
            raw.windows(2)
                .all(|rows| (rows[0].1, rows[0].2) < (rows[1].1, rows[1].2)),
            "{label}: raw metadata is not ordered: {raw:?}"
        );
    }
    Ok(())
}
