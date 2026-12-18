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

use std::sync::Arc;

use crate::config::MatchRecognizeConfig;
use crate::execution::physical::is_match_recognize_exec;
use datafusion::arrow::compute::concat_batches;
use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::physical_expr::LexOrdering;
use datafusion::physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion::physical_plan::execution_plan::{
    replace_children_if_necessary, reset_plan_states,
};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, collect};
use datafusion_hash_grouped_order::{
    GroupEmitOrder, HashGroupedOrderExec, InputOrderHint,
};

use super::optimize;
use crate::optimizer::input_constants::tests::context;

type Plan = Arc<dyn ExecutionPlan>;

fn matcher(plan: &Plan) -> Option<&Plan> {
    if is_match_recognize_exec(plan.as_ref()) {
        Some(plan)
    } else {
        plan.children().into_iter().find_map(matcher)
    }
}

fn group(plan: &Plan) -> Option<&HashGroupedOrderExec> {
    matcher(plan)?.children()[0].downcast_ref()
}

const ROWS: &str = "SELECT p, seq FROM ticks MATCH_RECOGNIZE (
    PARTITION BY p ORDER BY seq ALL ROWS PER MATCH
    AFTER MATCH SKIP PAST LAST ROW PATTERN (A+) DEFINE A AS v > 0)";

#[tokio::test]
async fn grouped_matcher_keeps_sort_over_unbounded_input() -> Result<()> {
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::streaming::StreamingTableExec;
    use datafusion::physical_plan::test::TestPartitionStream;

    let frame = context()?.sql(ROWS).await?.create_physical_plan().await?;
    let base = matcher(&frame).expect("matcher");
    let sorted = base.children()[0];
    let sort = sorted.downcast_ref::<SortExec>().expect("matcher sort");
    let schema = sort.input().schema();
    let source = Arc::new(TestPartitionStream::new_with_batches(vec![
        RecordBatch::new_empty(Arc::clone(&schema)),
    ]));
    let input = StreamingTableExec::try_new(schema, vec![source], None, [], true, None)?;
    let sorted =
        replace_children_if_necessary(Arc::clone(sorted), vec![Arc::new(input)])?;
    let original = replace_children_if_necessary(Arc::clone(base), vec![sorted])?;
    let rewritten = optimize(Arc::clone(&original), &ConfigOptions::default())?;
    assert!(Arc::ptr_eq(&original, &rewritten));
    assert!(rewritten.children()[0].is::<SortExec>());
    Ok(())
}

#[tokio::test]
async fn grouped_matcher_preserves_observed_order_and_result_rows() -> Result<()> {
    let ctx = context()?;
    let cfg = ConfigOptions::default();
    let frame = ctx.sql(ROWS).await?.create_physical_plan().await?;
    let original = matcher(&frame).expect("matcher");
    let ordering = original
        .output_ordering()
        .expect("ordered passthrough columns")
        .clone();
    let observed: Plan = Arc::new(SortPreservingMergeExec::new(
        ordering.clone(),
        Arc::clone(original),
    ));
    let rewritten = optimize(Arc::clone(&observed), &cfg)?;
    assert_eq!(
        group(&rewritten).unwrap().config().emit_order,
        GroupEmitOrder::PartitionKeyOrder
    );
    assert!(
        rewritten
            .equivalence_properties()
            .ordering_satisfy(ordering.iter().cloned())?
    );
    check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;
    let expected = collect(reset_plan_states(observed)?, ctx.task_ctx()).await?;
    let actual = collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?;
    assert_eq!(
        concat_batches(&original.schema(), &actual)?,
        concat_batches(&original.schema(), &expected)?
    );

    let count = ctx
        .sql(&format!("SELECT COUNT(*) FROM ({ROWS})"))
        .await?
        .create_physical_plan()
        .await?;
    let rewritten = optimize(Arc::clone(&count), &cfg)?;
    let g = group(&rewritten).expect("unsorted, key-local input");
    assert_eq!(g.config().emit_order, GroupEmitOrder::Unordered);
    assert!(g.properties().output_ordering().is_none());
    assert!(matcher(&rewritten).unwrap().required_input_ordering()[0].is_none());
    let after_constants =
        crate::optimizer::input_constants::optimize(Arc::clone(&rewritten), &cfg)?;
    assert!(group(&after_constants).is_some());
    assert_eq!(rewritten.schema(), after_constants.schema());
    assert!(Arc::ptr_eq(
        &rewritten,
        &optimize(Arc::clone(&rewritten), &cfg)?
    ));
    check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;
    assert_eq!(
        collect(reset_plan_states(count)?, ctx.task_ctx()).await?,
        collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?
    );
    Ok(())
}

#[tokio::test]
async fn grouped_matcher_checks_linear_suffix_fetch_and_replacements() -> Result<()> {
    let ctx = context()?;
    let cfg = ConfigOptions::default();
    let frame = ctx.sql(ROWS).await?.create_physical_plan().await?;
    let base = matcher(&frame).expect("matcher");
    let sorted = base.children()[0];
    let sort = sorted
        .downcast_ref::<SortExec>()
        .expect("required full sort");
    let raw = sort.input();
    let suffix =
        LexOrdering::new(sort.expr().iter().skip(1).cloned()).expect("sequence ordering");
    let linear: Plan =
        Arc::new(SortExec::new(suffix, Arc::clone(raw)).with_preserve_partitioning(true));
    let ordered = replace_children_if_necessary(Arc::clone(sorted), vec![linear])?;
    let original = replace_children_if_necessary(Arc::clone(base), vec![ordered])?;
    let rewritten = optimize(original, &cfg)?;
    let producer = group(&rewritten).expect("grouped linear input");
    assert_eq!(producer.config().input_order_hint, InputOrderHint::Linear);
    assert!(producer.required_input_ordering()[0].is_some());
    check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;

    let rewritten_child = replace_children_if_necessary(
        Arc::clone(rewritten.children()[0]),
        vec![Arc::clone(raw)],
    )?;
    let rebound =
        replace_children_if_necessary(Arc::clone(&rewritten), vec![rewritten_child])?;
    assert_eq!(
        group(&rebound).unwrap().config().input_order_hint,
        InputOrderHint::Unsorted
    );
    let ordinary =
        replace_children_if_necessary(Arc::clone(&rewritten), vec![Arc::clone(sorted)])?;
    assert!(ordinary.required_input_ordering()[0].is_some());
    for child in [
        Arc::new(
            SortExec::new(sort.expr().clone(), Arc::clone(raw))
                .with_preserve_partitioning(true)
                .with_fetch(Some(2)),
        ) as Plan,
        Arc::new(
            SortExec::new(sort.expr().clone(), Arc::clone(sorted))
                .with_preserve_partitioning(true),
        ) as Plan,
    ] {
        let skip = replace_children_if_necessary(Arc::clone(base), vec![child])?;
        assert!(Arc::ptr_eq(&skip, &optimize(Arc::clone(&skip), &cfg)?));
    }
    if raw.output_partitioning().partition_count() > 1 {
        let coalescing: Plan =
            Arc::new(SortExec::new(sort.expr().clone(), Arc::clone(raw)));
        let skip = replace_children_if_necessary(Arc::clone(base), vec![coalescing])?;
        assert!(Arc::ptr_eq(&skip, &optimize(Arc::clone(&skip), &cfg)?));
    }
    let window = ctx
        .sql("SELECT ROW_NUMBER() OVER (PARTITION BY p ORDER BY seq) FROM ticks")
        .await?
        .create_physical_plan()
        .await?;
    assert!(Arc::ptr_eq(&window, &optimize(Arc::clone(&window), &cfg)?));
    let mut disabled = cfg.clone();
    let mut settings = MatchRecognizeConfig::default();
    settings.diagnostics.disable_hash_grouped_ordering = true;
    disabled.extensions.insert(settings);
    assert!(Arc::ptr_eq(
        &frame,
        &optimize(Arc::clone(&frame), &disabled)?
    ));
    Ok(())
}

#[tokio::test]
async fn values_aliases_above_sort_reach_grouped_input() -> Result<()> {
    let ctx = context()?;
    let wide = ctx
        .sql(
            "WITH input(p, seq, kind) AS (VALUES (2, 2, 3), (1, 2, 9), (1, 1, 4))
           SELECT sum(n) FROM input MATCH_RECOGNIZE (PARTITION BY p ORDER BY seq
           MEASURES COUNT(*) AS n ONE ROW PER MATCH PATTERN (A+) DEFINE A AS kind > 0)",
        )
        .await?
        .create_physical_plan()
        .await?;
    let rewritten = optimize(Arc::clone(&wide), &ConfigOptions::default())?;
    assert!(group(&rewritten).is_some());
    let expected = collect(reset_plan_states(wide)?, ctx.task_ctx()).await?;
    assert_eq!(
        expected,
        collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?
    );
    Ok(())
}

#[tokio::test]
async fn packed_match_aware_predicates_classify_after_grouping() -> Result<()> {
    use datafusion::arrow::array::Int32Array;
    use datafusion::physical_plan::displayable;

    let ctx = context()?;
    let sql = "SELECT p, first_seq, last_seq FROM ticks
        MATCH_RECOGNIZE (PARTITION BY p ORDER BY seq
            MEASURES FIRST(A.seq) AS first_seq, LAST(B.seq) AS last_seq
            ONE ROW PER MATCH PATTERN (A B)
            DEFINE A AS v >= 5, B AS v < 10 AND seq > FIRST(A.seq))
        ORDER BY p, first_seq";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let config = ConfigOptions::default();
    let grouped = optimize(plan, &config)?;
    let narrowed = crate::optimizer::input_constants::optimize(grouped, &config)?;
    let explain = displayable(narrowed.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("static_input=PackedComparisons"),
        "{explain}"
    );
    let grouped = group(&narrowed).expect("grouped matcher");
    let filter = grouped
        .partition_filter()
        .expect("infallible required inputs");
    assert!(
        filter.display_summary().contains("packed_comparisons"),
        "{explain}"
    );
    assert!(
        grouped.input().schema().column_with_name("v").is_some(),
        "{explain}"
    );
    assert!(
        !grouped
            .input()
            .schema()
            .fields()
            .iter()
            .any(|f| f.name().starts_with("__mr_")),
        "{explain}"
    );
    let result = concat_batches(
        &narrowed.schema(),
        &collect(narrowed.clone(), ctx.task_ctx()).await?,
    )?;
    assert_eq!(result.num_rows(), 1);
    for (column, expected) in [1, 1, 2].into_iter().enumerate() {
        assert_eq!(
            result
                .column(column)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            expected
        );
    }
    Ok(())
}

#[tokio::test]
async fn packed_nullable_guard_preserves_reached_candidate_errors() -> Result<()> {
    use datafusion::arrow::array::{Decimal128Array, Float64Array, Int32Array};
    use datafusion::arrow::datatypes::DataType;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::displayable;

    let ctx = context()?;
    let levels =
        Decimal128Array::from(vec![Some(-100), None]).with_precision_and_scale(6, 2)?;
    ctx.register_batch(
        "readings",
        RecordBatch::try_from_iter(vec![
            (
                "p",
                Arc::new(Int32Array::from(vec![0, 1]))
                    as datafusion::arrow::array::ArrayRef,
            ),
            ("ord", Arc::new(Int32Array::from(vec![0, 1]))),
            ("level", Arc::new(levels)),
            ("x", Arc::new(Int32Array::from(vec![0, 0]))),
            ("temperature", Arc::new(Float64Array::from(vec![-0.0, 0.0]))),
        ])?,
    )?;
    // When operands stay live in output, raw packed classification binds them
    // post-order and preserves nullable-guard UNKNOWN -> reached candidate error.
    let sql_packed = "SELECT ord, level, temperature FROM readings MATCH_RECOGNIZE (
        PARTITION BY p ORDER BY ord ALL ROWS PER MATCH PATTERN (A? B)
        DEFINE A AS temperature > CAST(0 AS DOUBLE),
               B AS level > CAST(0 AS DECIMAL(6,2)) AND 10 / FIRST(B.x) > 0)";
    let plan = optimize(
        ctx.sql(sql_packed).await?.create_physical_plan().await?,
        &ConfigOptions::default(),
    )?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("static_input=PackedComparisons"),
        "{explain}"
    );
    assert!(group(&plan).unwrap().partition_filter().is_none());
    let error = collect(plan, ctx.task_ctx()).await.unwrap_err();
    assert!(
        error
            .to_string()
            .to_ascii_lowercase()
            .contains("divide by zero"),
        "{error}"
    );

    // When `level` and `temperature` are predicate-only, narrow pre-exchange
    // Boolean projection drops them before HGO while preserving the nullable
    // 3VL guard so `level = NULL` still reaches the fallible candidate.
    let sql_narrow = "SELECT ord FROM readings MATCH_RECOGNIZE (
        PARTITION BY p ORDER BY ord ALL ROWS PER MATCH PATTERN (A? B)
        DEFINE A AS temperature > CAST(0 AS DOUBLE),
               B AS level > CAST(0 AS DECIMAL(6,2)) AND 10 / FIRST(B.x) > 0)";
    let narrow_plan = optimize(
        ctx.sql(sql_narrow).await?.create_physical_plan().await?,
        &ConfigOptions::default(),
    )?;
    let narrow_group = group(&narrow_plan).expect("HashGroupedOrderExec");
    let narrow_schema = narrow_group.schema();
    assert_eq!(narrow_schema.fields().len(), 5, "{narrow_schema:?}");
    assert!(
        narrow_schema.column_with_name("level").is_none()
            && narrow_schema.column_with_name("temperature").is_none(),
        "narrow Boolean projection should drop predicate-only operands: {narrow_schema:?}"
    );
    let projected_predicates: Vec<_> = narrow_schema
        .fields()
        .iter()
        .filter(|f| f.name().starts_with("__mr_"))
        .collect();
    assert_eq!(projected_predicates.len(), 2, "{narrow_schema:?}");
    assert!(
        projected_predicates
            .iter()
            .all(|f| f.data_type() == &DataType::Boolean),
        "{narrow_schema:?}"
    );
    assert!(narrow_group.partition_filter().is_none());
    let narrow_err = collect(narrow_plan, ctx.task_ctx()).await.unwrap_err();
    assert!(
        narrow_err
            .to_string()
            .to_ascii_lowercase()
            .contains("divide by zero"),
        "{narrow_err}"
    );
    Ok(())
}

#[tokio::test]
async fn grouped_matcher_preserves_order_for_offset_union_and_projected_root()
-> Result<()> {
    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::limit::GlobalLimitExec;
    use datafusion::physical_plan::projection::ProjectionExec;
    use datafusion::physical_plan::streaming::StreamingTableExec;
    use datafusion::physical_plan::test::TestPartitionStream;
    use datafusion::physical_plan::union::UnionExec;

    let ctx = context()?;
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await?
        .collect()
        .await?;
    ctx.register_batch(
        "single_ticks",
        RecordBatch::try_from_iter([
            ("p", Arc::new(Int32Array::from(vec![2, 1, 1])) as ArrayRef),
            ("seq", Arc::new(Int32Array::from(vec![1, 2, 1])) as ArrayRef),
            ("v", Arc::new(Int32Array::from(vec![3, 9, 4])) as ArrayRef),
        ])?,
    )?;
    let cfg = ConfigOptions::default();
    let frame = ctx
        .sql(
            "SELECT p, seq FROM single_ticks MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq ALL ROWS PER MATCH
                AFTER MATCH SKIP PAST LAST ROW PATTERN (A+) DEFINE A AS v > 0)",
        )
        .await?
        .create_physical_plan()
        .await?;
    let original = matcher(&frame).expect("matcher");
    assert_eq!(original.output_partitioning().partition_count(), 1);
    let ordering = original
        .output_ordering()
        .expect("ordered passthrough columns")
        .clone();

    // (a) OFFSET without LIMIT beneath an order-breaking CoalescePartitionsExec.
    let limit: Plan = Arc::new(GlobalLimitExec::new(Arc::clone(original), 1, None));
    assert!(limit.fetch().is_none());
    let offset_plan: Plan = Arc::new(CoalescePartitionsExec::new(limit));
    let rewritten_offset = optimize(offset_plan, &cfg)?;
    assert_eq!(
        group(&rewritten_offset).unwrap().config().emit_order,
        GroupEmitOrder::PartitionKeyOrder
    );
    check_plan_tree_sanity(&rewritten_offset, &cfg.optimizer)?;

    // (b) Asymmetric UnionExec whose meet ordering is narrower than child 0.
    let prefix = LexOrdering::new([ordering[0].clone()]).unwrap();
    let source = Arc::new(TestPartitionStream::new_with_batches(vec![
        RecordBatch::new_empty(original.schema()),
    ]));
    let plain = StreamingTableExec::try_new(
        original.schema(),
        vec![source],
        None,
        [],
        false,
        None,
    )?;
    let narrow_sibling: Plan = Arc::new(SortExec::new(prefix, Arc::new(plain)));
    let union = UnionExec::try_new(vec![Arc::clone(original), narrow_sibling])?;
    assert!(union.output_ordering().is_some());
    assert_eq!(union.maintains_input_order(), vec![false, true]);
    let rewritten_union = optimize(union, &cfg)?;
    assert_eq!(
        group(rewritten_union.children()[0])
            .unwrap()
            .config()
            .emit_order,
        GroupEmitOrder::PartitionKeyOrder
    );
    check_plan_tree_sanity(&rewritten_union, &cfg.optimizer)?;

    // (c) Root projection projecting away an enforced ORDER BY key.
    let seq_idx = original.schema().index_of("seq")?;
    let seq_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("seq", seq_idx));
    let projected: Plan = Arc::new(ProjectionExec::try_new(
        vec![(seq_col, "seq".to_string())],
        Arc::clone(original),
    )?);
    assert!(projected.output_ordering().is_none());
    let rewritten_projected = optimize(projected, &cfg)?;
    assert_eq!(
        group(&rewritten_projected).unwrap().config().emit_order,
        GroupEmitOrder::PartitionKeyOrder
    );
    check_plan_tree_sanity(&rewritten_projected, &cfg.optimizer)?;

    Ok(())
}

#[tokio::test]
async fn upstream_window_feeding_matcher_rewrites_sort_while_downstream_does_not()
-> Result<()> {
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};

    fn find_window(plan: &Plan) -> Option<&Plan> {
        if plan.is::<BoundedWindowAggExec>() || plan.is::<WindowAggExec>() {
            Some(plan)
        } else {
            plan.children().into_iter().find_map(find_window)
        }
    }

    let ctx = context()?;
    let cfg = ConfigOptions::default();

    // Upstream CTE window feeding MATCH_RECOGNIZE on the same partition/order
    // (using ROW_NUMBER(), which stays an upstream window rather than lowering
    // into matcher-owned physical offsets): its SortExec becomes
    // HashGroupedOrderExec(emit=PartitionKeyOrder).
    let upstream_sql = "WITH stepped AS (
            SELECT p, seq, v,
                   ROW_NUMBER() OVER (PARTITION BY p ORDER BY seq) AS rn
            FROM ticks
        )
        SELECT p, seq, v FROM stepped MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq
            ALL ROWS PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (UP+)
            DEFINE UP AS rn > 1 AND v > 0
        )
        ORDER BY p, seq";
    let original = ctx.sql(upstream_sql).await?.create_physical_plan().await?;
    let rewritten = optimize(Arc::clone(&original), &cfg)?;
    let explain = displayable(rewritten.as_ref()).indent(false).to_string();
    let window = find_window(&rewritten).expect("upstream window operator");
    let grouped = window.children()[0]
        .downcast_ref::<HashGroupedOrderExec>()
        .unwrap_or_else(|| {
            panic!("expected HashGroupedOrderExec under window:\n{explain}")
        });
    assert_eq!(
        grouped.config().emit_order,
        GroupEmitOrder::PartitionKeyOrder
    );
    check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;
    let expected = collect(reset_plan_states(original)?, ctx.task_ctx()).await?;
    let actual = collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?;
    assert_eq!(
        concat_batches(&expected[0].schema(), &actual)?,
        concat_batches(&expected[0].schema(), &expected)?
    );

    // Downstream window above MATCH_RECOGNIZE is NOT rewritten by the upstream branch.
    let downstream_sql = "WITH matched AS (
            SELECT p, seq, v FROM ticks MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq
                ALL ROWS PER MATCH
                AFTER MATCH SKIP PAST LAST ROW
                PATTERN (A+)
                DEFINE A AS v > 0
            )
        )
        SELECT p, seq, ROW_NUMBER() OVER (PARTITION BY v ORDER BY seq) AS rn
        FROM matched";
    let original_down = ctx
        .sql(downstream_sql)
        .await?
        .create_physical_plan()
        .await?;
    let rewritten_down = optimize(Arc::clone(&original_down), &cfg)?;
    let down_window = find_window(&rewritten_down).expect("downstream window");
    assert!(
        !down_window.children()[0].is::<HashGroupedOrderExec>(),
        "downstream window above matcher should keep its original sort"
    );
    check_plan_tree_sanity(&rewritten_down, &cfg.optimizer)?;
    Ok(())
}

fn find_streaming_window(plan: &Plan) -> Option<&Plan> {
    if plan.is::<crate::execution::physical::running_window::StreamingMatchWindowExec>() {
        Some(plan)
    } else {
        plan.children().into_iter().find_map(find_streaming_window)
    }
}

async fn roundtrip_window() -> Result<(datafusion::prelude::SessionContext, Plan)> {
    let ctx = context()?;
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await?
        .collect()
        .await?;
    let plan = ctx
        .sql(
            "SELECT p, seq, n FROM ticks MATCH_RECOGNIZE (
            PARTITION BY p ORDER BY seq MEASURES SUM(v) AS n
            ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW
            PATTERN (A+) DEFINE A AS v > 0)",
        )
        .await?
        .create_physical_plan()
        .await?;
    let window =
        Arc::clone(find_streaming_window(&plan).expect("streaming running measure"));
    assert_eq!(window.output_partitioning().partition_count(), 1);
    Ok((ctx, window))
}

fn add_window_roundtrip(
    window: &Plan,
    partitions: usize,
    reversed: bool,
) -> Result<Plan> {
    use datafusion::arrow::compute::SortOptions;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::{Distribution, PhysicalExpr, PhysicalSortExpr};
    use datafusion::physical_plan::Partitioning;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::projection::ProjectionExec;
    use datafusion::physical_plan::repartition::RepartitionExec;

    fn fan_out(input: &Plan) -> Result<Plan> {
        if is_match_recognize_exec(input.as_ref()) {
            assert_eq!(input.output_partitioning().partition_count(), 1);
            let rr: Plan = Arc::new(RepartitionExec::try_new(
                Arc::clone(input),
                Partitioning::RoundRobinBatch(2),
            )?);
            let exprs = rr
                .schema()
                .fields()
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    (
                        Arc::new(Column::new(f.name(), i)) as Arc<dyn PhysicalExpr>,
                        f.name().clone(),
                    )
                })
                .collect::<Vec<_>>();
            return Ok(Arc::new(ProjectionExec::try_new(exprs, rr)?));
        }
        assert!(input.is::<ProjectionExec>() || input.is::<FilterExec>());
        replace_children_if_necessary(
            Arc::clone(input),
            vec![fan_out(input.children()[0])?],
        )
    }
    let input = window.children()[0];
    let requirements = window.required_input_ordering();
    let mut ordering = requirements[0]
        .as_ref()
        .unwrap()
        .first()
        .iter()
        .map(|r| {
            PhysicalSortExpr::new(
                r.expr.clone(),
                r.options.unwrap_or(SortOptions {
                    descending: false,
                    nulls_first: false,
                }),
            )
        })
        .collect::<Vec<_>>();
    assert!(
        input
            .equivalence_properties()
            .ordering_satisfy(ordering.clone())?
    );
    ordering[0].options.descending = reversed;
    let fanout = fan_out(input)?;
    let gathered: Plan = if partitions == 1 {
        Arc::new(CoalescePartitionsExec::new(fanout))
    } else {
        let requirements = window.input_distribution_requirements().into_per_child();
        let Distribution::KeyPartitioned(keys) = &requirements[0] else {
            panic!("keyed running window");
        };
        Arc::new(RepartitionExec::try_new(
            fanout,
            Partitioning::Hash(keys.clone(), partitions),
        )?)
    };
    let sorted: Plan = Arc::new(
        SortExec::new(LexOrdering::new(ordering).unwrap(), gathered)
            .with_preserve_partitioning(partitions > 1),
    );
    replace_children_if_necessary(Arc::clone(window), vec![sorted])
}

#[tokio::test]
async fn roundtrip_collapse_keeps_valid_single_partition_order() -> Result<()> {
    use super::collapse_roundrobin_window_roundtrip;

    let (ctx, window) = roundtrip_window().await?;
    for partitions in [1, 2] {
        let original = add_window_roundtrip(&window, partitions, false)?;
        check_plan_tree_sanity(&original, &ConfigOptions::default().optimizer)?;
        let collapsed = collapse_roundrobin_window_roundtrip(Arc::clone(&original))?;
        assert!(!Arc::ptr_eq(&original, &collapsed));
        assert_eq!(collapsed.output_partitioning().partition_count(), 1);
        assert!(!collapsed.children()[0].is::<SortExec>());
        check_plan_tree_sanity(&collapsed, &ConfigOptions::default().optimizer)?;
        // Hash partition iteration can reorder groups; compare to the original
        // single-partition window whose order the collapsed plan retains.
        let expected =
            collect(reset_plan_states(Arc::clone(&window))?, ctx.task_ctx()).await?;
        let actual = collect(reset_plan_states(collapsed)?, ctx.task_ctx()).await?;
        assert_eq!(
            concat_batches(&window.schema(), &actual)?,
            concat_batches(&window.schema(), &expected)?
        );
    }
    Ok(())
}

#[tokio::test]
async fn roundtrip_collapse_preserves_copartitioned_siblings() -> Result<()> {
    use super::collapse_roundrobin_window_roundtrip;
    use datafusion::common::{JoinType, NullEquality};
    use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
    use datafusion::physical_plan::Partitioning;
    use datafusion::physical_plan::execution_plan::InvariantLevel;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::projection::ProjectionExec;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::union::InterleaveExec;

    let (_, window) = roundtrip_window().await?;
    let left = add_window_roundtrip(&window, 2, false)?;
    let key: Arc<dyn PhysicalExpr> =
        Arc::new(Column::new("p", window.schema().index_of("p")?));
    let right: Plan = Arc::new(RepartitionExec::try_new(
        Arc::clone(&window),
        Partitioning::Hash(vec![key.clone()], 2),
    )?);
    let interleave: Plan =
        Arc::new(InterleaveExec::try_new(vec![left.clone(), right.clone()])?);
    let join: Plan = Arc::new(HashJoinExec::try_new(
        left.clone(),
        right.clone(),
        vec![(key.clone(), key)],
        None,
        &JoinType::Inner,
        None,
        PartitionMode::Partitioned,
        NullEquality::NullEqualsNothing,
        false,
    )?);
    for parent in [interleave, join] {
        // Show why checking only the child requirements is insufficient.
        let peeled = replace_children_if_necessary(
            Arc::clone(&left),
            vec![super::try_peel_roundtrip(left.children()[0])?.unwrap()],
        )?;
        let invalid =
            replace_children_if_necessary(parent.clone(), vec![peeled, right.clone()])?;
        assert!(super::input_requirements_hold(&invalid));
        assert!(
            invalid
                .check_invariants(InvariantLevel::Executable)
                .is_err()
        );

        // Place the invariant-bearing node below the root to require traversal.
        let root: Plan = Arc::new(ProjectionExec::try_new(
            vec![(
                Arc::new(Column::new("p", window.schema().index_of("p")?))
                    as Arc<dyn PhysicalExpr>,
                "p".to_string(),
            )],
            parent,
        )?);
        check_plan_tree_sanity(&root, &ConfigOptions::default().optimizer)?;
        let result = collapse_roundrobin_window_roundtrip(root.clone())?;
        assert!(Arc::ptr_eq(&root, &result));
        check_plan_tree_sanity(&result, &ConfigOptions::default().optimizer)?;
    }
    Ok(())
}

#[tokio::test]
async fn roundtrip_collapse_keeps_reversed_sort_below_projection_and_offset() -> Result<()>
{
    use super::collapse_roundrobin_window_roundtrip;
    use datafusion::arrow::array::Int32Array;
    use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::limit::GlobalLimitExec;
    use datafusion::physical_plan::projection::ProjectionExec;

    let (ctx, window) = roundtrip_window().await?;
    let reversed = add_window_roundtrip(&window, 1, true)?;
    let projected: Plan = Arc::new(ProjectionExec::try_new(
        vec![(
            Arc::new(Column::new("seq", reversed.schema().index_of("seq")?))
                as Arc<dyn PhysicalExpr>,
            "seq".to_string(),
        )],
        reversed.clone(),
    )?);
    let offset: Plan = Arc::new(CoalescePartitionsExec::new(Arc::new(
        GlobalLimitExec::new(reversed, 1, Some(2)),
    )));
    let mut outputs = Vec::new();
    for root in [projected, offset] {
        assert!(root.output_ordering().is_none());
        assert!(super::input_requirements_hold(&root));
        check_plan_tree_sanity(&root, &ConfigOptions::default().optimizer)?;
        let result = collapse_roundrobin_window_roundtrip(root.clone())?;
        assert!(Arc::ptr_eq(&root, &result));
        let batches = collect(reset_plan_states(result.clone())?, ctx.task_ctx()).await?;
        outputs.push(concat_batches(&result.schema(), &batches)?);
    }
    // `p DESC` orders partition 2 (`seq = 1..=4`) ahead of partition 1 (`seq = 1, 2, 4`).
    assert_eq!(
        outputs[0].column(0).as_ref(),
        &Int32Array::from(vec![1, 2, 3, 4, 1, 2, 4])
    );
    let offset_schema = outputs[1].schema();
    assert_eq!(
        outputs[1].column(offset_schema.index_of("p")?).as_ref(),
        &Int32Array::from(vec![2, 2])
    );
    assert_eq!(
        outputs[1].column(offset_schema.index_of("seq")?).as_ref(),
        &Int32Array::from(vec![2, 3])
    );
    Ok(())
}

#[tokio::test]
async fn streaming_window_over_order_preserving_repartition_keeps_ordering_requirement()
-> Result<()> {
    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_expr::Distribution;
    use datafusion::physical_plan::Partitioning;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::repartition::RepartitionExec;

    let ctx = context()?;
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await?
        .collect()
        .await?;
    ctx.register_batch(
        "single_ticks",
        RecordBatch::try_from_iter([
            ("p", Arc::new(Int32Array::from(vec![2, 1, 1])) as ArrayRef),
            ("seq", Arc::new(Int32Array::from(vec![1, 2, 1])) as ArrayRef),
            ("v", Arc::new(Int32Array::from(vec![3, 9, 4])) as ArrayRef),
        ])?,
    )?;
    let cfg = ConfigOptions::default();
    let plan = ctx
        .sql(
            "SELECT p, seq, n FROM single_ticks MATCH_RECOGNIZE (
                PARTITION BY p ORDER BY seq MEASURES SUM(v) AS n
                ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW
                PATTERN (A+) DEFINE A AS v > 0)",
        )
        .await?
        .create_physical_plan()
        .await?;
    let window = Arc::clone(find_streaming_window(&plan).expect("streaming window"));
    let input = window.children()[0];
    assert_eq!(input.output_partitioning().partition_count(), 1);
    let requirements = window.input_distribution_requirements().into_per_child();
    let Distribution::KeyPartitioned(keys) = &requirements[0] else {
        panic!("keyed running window");
    };

    // Place an order-preserving RepartitionExec between the matcher chain and
    // StreamingMatchWindowExec beneath an order-breaking CoalescePartitionsExec.
    // Because `input_uses_unordered_grouped_matcher` does not look past
    // RepartitionExec, `StreamingMatchWindowExec` keeps its ordering requirement
    // and must keep the matcher in `PartitionKeyOrder`.
    let repart: Plan = Arc::new(
        RepartitionExec::try_new(Arc::clone(input), Partitioning::Hash(keys.clone(), 2))?
            .with_preserve_order(),
    );
    assert_eq!(repart.maintains_input_order(), vec![true]);
    let over_repart = replace_children_if_necessary(Arc::clone(&window), vec![repart])?;
    let root: Plan = Arc::new(CoalescePartitionsExec::new(over_repart));
    assert!(root.output_ordering().is_none());
    assert_eq!(root.maintains_input_order(), vec![false]);
    check_plan_tree_sanity(&root, &cfg.optimizer)?;

    let rewritten = optimize(Arc::clone(&root), &cfg)?;
    assert_eq!(
        group(&rewritten).unwrap().config().emit_order,
        GroupEmitOrder::PartitionKeyOrder
    );
    assert!(rewritten.children()[0].required_input_ordering()[0].is_some());
    check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;
    let expected =
        sorted_rows(&collect(reset_plan_states(root)?, ctx.task_ctx()).await?)?;
    assert_eq!(expected.len(), 3);
    assert_eq!(
        sorted_rows(&collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?)?,
        expected
    );

    // Control: without an intervening RepartitionExec, StreamingMatchWindowExec
    // directly over the transparent matcher chain still allows `Unordered`.
    let direct: Plan = Arc::new(CoalescePartitionsExec::new(window));
    assert!(direct.output_ordering().is_none());
    check_plan_tree_sanity(&direct, &cfg.optimizer)?;
    let rewritten_direct = optimize(direct, &cfg)?;
    assert_eq!(
        group(&rewritten_direct).unwrap().config().emit_order,
        GroupEmitOrder::Unordered
    );
    assert!(rewritten_direct.children()[0].required_input_ordering()[0].is_none());
    check_plan_tree_sanity(&rewritten_direct, &cfg.optimizer)?;
    assert_eq!(
        sorted_rows(
            &collect(reset_plan_states(rewritten_direct)?, ctx.task_ctx()).await?
        )?,
        expected
    );
    Ok(())
}

#[tokio::test]
async fn single_partition_one_row_aggregate_collapses_roundrobin_roundtrip_under_small_batches()
-> Result<()> {
    use datafusion::arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::aggregates::{
        AggregateExec, AggregateMode, GroupClusteringMode,
    };
    use datafusion::physical_plan::displayable;
    use datafusion::prelude::SessionConfig;

    let runtime = RuntimeEnvBuilder::new()
        .with_memory_limit(16 * 1024 * 1024, 1.0)
        .build_arc()?;
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(3);
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config)
        .with_runtime_env(runtime);
    let ctx = crate::new_match_recognize_context(state)?;
    let n = 600_i64;
    let labels: StringViewArray = (0..n)
        .map(|i| {
            Some(if i % 3 == 0 {
                "DELIVER IN PERSON"
            } else {
                "TAKE BACK RETURN!"
            })
        })
        .collect();
    ctx.register_batch(
        "items",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from_iter_values(0..n)) as ArrayRef,
            ),
            ("label", Arc::new(labels) as ArrayRef),
        ])?,
    )?;

    let sql = "SELECT mn, first_lbl, next_lbl, d FROM items MATCH_RECOGNIZE (
        ORDER BY ts
        MEASURES
            MATCH_NUMBER() AS mn,
            FIRST(A.label) AS first_lbl,
            NEXT(B.label, 1) AS next_lbl,
            COUNT(DISTINCT A.ts) AS d
        ONE ROW PER MATCH
        PATTERN (B* A)
        DEFINE
            B AS ts % 3 <> 2,
            A AS ts % 3 = 2
    ) ORDER BY mn";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        !rendered.contains("RepartitionExec: partitioning=RoundRobinBatch"),
        "expected no RoundRobinBatch fan-out above 1-partition matcher:\n{rendered}"
    );
    assert!(
        !rendered.contains("mode=FinalPartitioned"),
        "expected single streaming aggregate instead of FinalPartitioned:\n{rendered}"
    );
    let mut found_single_full = false;
    let mut stack = vec![Arc::clone(&plan)];
    while let Some(node) = stack.pop() {
        if let Some(agg) = node.downcast_ref::<AggregateExec>()
            && agg.mode() == &AggregateMode::Single
            && agg.group_clustering_mode() == &GroupClusteringMode::Full
        {
            found_single_full = true;
        }
        for child in node.children() {
            stack.push(Arc::clone(child));
        }
    }
    assert!(
        found_single_full,
        "expected AggregateExec(mode=Single, group_clustering_mode=Full):\n{rendered}"
    );

    let batches = collect(plan, ctx.task_ctx()).await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 200);
    Ok(())
}

#[tokio::test]
async fn aggregate_roundtrip_collapse_keeps_reversed_sort_below_projection_and_offset()
-> Result<()> {
    use super::collapse_roundrobin_window_roundtrip;
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::{PhysicalExpr, PhysicalSortExpr};
    use datafusion::physical_plan::Partitioning;
    use datafusion::physical_plan::aggregates::{
        AggregateExec, AggregateMode, PhysicalGroupBy,
    };
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::limit::GlobalLimitExec;
    use datafusion::physical_plan::projection::ProjectionExec;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::prelude::SessionConfig;

    let ctx = crate::new_match_recognize_context(
        datafusion::execution::SessionStateBuilder::new()
            .with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1)),
    )?;
    ctx.register_batch(
        "items",
        RecordBatch::try_from_iter([
            (
                "ts",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8])) as ArrayRef,
            ),
            (
                "v",
                Arc::new(Int64Array::from(vec![10, 10, 20, 30, 40, 40, 50, 60]))
                    as ArrayRef,
            ),
        ])?,
    )?;
    let base_plan = ctx
        .sql(
            "SELECT mn, total FROM items MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES MATCH_NUMBER() AS mn, COUNT(DISTINCT v) AS total
                ONE ROW PER MATCH
                PATTERN (A A)
                DEFINE A AS v > 0
            )",
        )
        .await?
        .create_physical_plan()
        .await?;
    let orig_agg =
        find_exec::<AggregateExec>(&base_plan).expect("aggregate over matcher");
    assert_eq!(orig_agg.mode(), &AggregateMode::Single);
    let matcher_input = Arc::clone(orig_agg.input());
    assert_eq!(matcher_input.output_partitioning().partition_count(), 1);

    let rr: Plan = Arc::new(RepartitionExec::try_new(
        Arc::clone(&matcher_input),
        Partitioning::RoundRobinBatch(2),
    )?);
    let partial: Plan = Arc::new(AggregateExec::try_new(
        AggregateMode::Partial,
        orig_agg.group_expr().clone(),
        orig_agg.aggr_expr().to_vec(),
        orig_agg.filter_expr().to_vec(),
        rr,
        matcher_input.schema(),
    )?);
    let coalesce: Plan = Arc::new(CoalescePartitionsExec::new(Arc::clone(&partial)));
    // Sort partial groups in descending order on the group key (`mn DESC`).
    let partial_mn_idx = partial.schema().index_of("__mr_match_number")?;
    let reversed_sort: Plan = Arc::new(SortExec::new(
        LexOrdering::new(vec![PhysicalSortExpr {
            expr: Arc::new(Column::new("__mr_match_number", partial_mn_idx)),
            options: datafusion::arrow::compute::SortOptions {
                descending: true,
                nulls_first: true,
            },
        }])
        .unwrap(),
        coalesce,
    ));
    let final_group = PhysicalGroupBy::new_single(
        orig_agg
            .group_expr()
            .output_exprs()
            .into_iter()
            .zip(orig_agg.group_expr().expr())
            .map(|(expr, (_, name))| (expr, name.clone()))
            .collect(),
    );
    let final_agg: Plan = Arc::new(AggregateExec::try_new(
        AggregateMode::Final,
        final_group,
        orig_agg.aggr_expr().to_vec(),
        orig_agg.filter_expr().to_vec(),
        reversed_sort,
        matcher_input.schema(),
    )?);
    assert!(final_agg.output_ordering().is_some());

    // Place a key-dropping ProjectionExec and an OFFSET/LIMIT above `final_agg`
    // so the root exposes no output_ordering while still observing group order.
    let final_mn_idx = final_agg.schema().index_of("__mr_match_number")?;
    let total_idx = final_agg.schema().fields().len() - 1;
    let total_name = final_agg.schema().field(total_idx).name().clone();
    let projected: Plan = Arc::new(ProjectionExec::try_new(
        vec![(
            Arc::new(Column::new(&total_name, total_idx)) as Arc<dyn PhysicalExpr>,
            total_name,
        )],
        Arc::clone(&final_agg),
    )?);
    let offset: Plan = Arc::new(CoalescePartitionsExec::new(Arc::new(
        GlobalLimitExec::new(final_agg, 1, Some(1)),
    )));
    let mut outputs = Vec::new();
    for root in [projected, offset] {
        assert!(root.output_ordering().is_none());
        assert!(super::input_requirements_hold(&root));
        check_plan_tree_sanity(&root, &ConfigOptions::default().optimizer)?;
        let result = collapse_roundrobin_window_roundtrip(Arc::clone(&root))?;
        assert!(
            Arc::ptr_eq(&root, &result),
            "reversed SortExec below Final AggregateExec must not be dropped"
        );
        let batches =
            collect(reset_plan_states(Arc::clone(&result))?, ctx.task_ctx()).await?;
        outputs.push(concat_batches(&result.schema(), &batches)?);
    }
    // `mn DESC` orders matches 4..=1 (`COUNT(DISTINCT v)` = `[2, 1, 2, 1]`),
    // distinct from `mn ASC` (`[1, 2, 1, 2]`), and OFFSET 1 LIMIT 1 yields match 3.
    assert_eq!(
        outputs[0].column(0).as_ref(),
        &Int64Array::from(vec![2, 1, 2, 1])
    );
    assert_eq!(
        outputs[1].column(final_mn_idx).as_ref(),
        &Int64Array::from(vec![3])
    );
    assert_eq!(
        outputs[1].column(total_idx).as_ref(),
        &Int64Array::from(vec![1])
    );
    Ok(())
}

fn find_exec<T: ExecutionPlan + 'static>(plan: &Plan) -> Option<&T> {
    plan.downcast_ref::<T>()
        .or_else(|| plan.children().into_iter().find_map(find_exec::<T>))
}

async fn opt_plan(ctx: &datafusion::prelude::SessionContext, sql: &str) -> Result<Plan> {
    optimize(
        ctx.sql(sql).await?.create_physical_plan().await?,
        &ConfigOptions::default(),
    )
}

fn sorted_rows(
    batches: &[datafusion::arrow::record_batch::RecordBatch],
) -> Result<Vec<String>> {
    let table =
        datafusion::arrow::util::pretty::pretty_format_batches(batches)?.to_string();
    let mut rows: Vec<String> = table
        .lines()
        .filter(|l| l.starts_with('|'))
        .skip(1)
        .map(str::to_owned)
        .collect();
    rows.sort();
    Ok(rows)
}

/// Build one SQL physical plan (`SortExec`) and its HGO rewrite, assert both
/// operators exist as expected, execute both, and verify sorted row parity.
async fn assert_hgo_parity(
    ctx: &datafusion::prelude::SessionContext,
    sql: &str,
) -> Result<(Plan, Plan, datafusion::arrow::record_batch::RecordBatch)> {
    let orig = ctx.sql(sql).await?.create_physical_plan().await?;
    assert!(
        find_exec::<SortExec>(&orig).is_some()
            && find_exec::<HashGroupedOrderExec>(&orig).is_none()
    );
    let hgo = optimize(Arc::clone(&orig), &ConfigOptions::default())?;
    assert!(find_exec::<HashGroupedOrderExec>(&hgo).is_some());
    let orig_batches =
        collect(reset_plan_states(Arc::clone(&orig))?, ctx.task_ctx()).await?;
    let hgo_batches =
        collect(reset_plan_states(Arc::clone(&hgo))?, ctx.task_ctx()).await?;
    assert_eq!(sorted_rows(&hgo_batches)?, sorted_rows(&orig_batches)?);
    let cat = concat_batches(&hgo.schema(), &hgo_batches)?;
    Ok((orig, hgo, cat))
}

#[tokio::test]
async fn narrow_boolean_transport_d22_d23_and_controls() -> Result<()> {
    use datafusion::arrow::array::{
        ArrayRef, Decimal128Array, Int32Array, Int64Array, StringViewArray,
    };
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;
    use datafusion::logical_expr::{SortExpr, col};
    use datafusion::physical_plan::displayable;

    let make_batch = |prices: Vec<i128>, sorted: bool| -> Result<RecordBatch> {
        let n = prices.len();
        let dec = |v: Vec<i128>| -> Result<ArrayRef> {
            Ok(Arc::new(
                Decimal128Array::from(v).with_precision_and_scale(15, 2)?,
            ))
        };
        let shipdates: Vec<i32> = if sorted {
            (0..n as i32).collect()
        } else {
            (0..n as i32).rev().collect()
        };
        let qtys: Vec<i128> = (0..n)
            .map(|i| match if sorted { i % 4 } else { 3 - (i % 4) } {
                0 => 100,
                3 => 5000,
                _ => 1000,
            })
            .collect();
        Ok(RecordBatch::try_from_iter(vec![
            (
                "l_orderkey",
                Arc::new(Int64Array::from_iter_values(1..=n as i64)) as ArrayRef,
            ),
            (
                "l_linenumber",
                Arc::new(Int32Array::from_iter_values(1..=n as i32)),
            ),
            ("l_extendedprice", dec(prices)?),
            (
                "l_linestatus",
                Arc::new(StringViewArray::from_iter_values(
                    (0..n).map(|i| if i < 4 { "F" } else { "O" }),
                )),
            ),
            ("l_shipdate", Arc::new(Int32Array::from(shipdates))),
            ("l_quantity", dec(qtys)?),
            ("l_discount", dec(vec![0; n])?),
            ("l_tax", dec(vec![0; n])?),
            (
                "l_shipinstruct",
                Arc::new(StringViewArray::from(vec!["DELIVER IN PERSON"; n])),
            ),
            (
                "l_shipmode",
                Arc::new(StringViewArray::from(vec!["RAIL"; n])),
            ),
        ])?)
    };

    let ctx = context()?;
    let li_prices = vec![9900, 1400, 1200, 1000, 500, 1200, 1100, 1000];
    ctx.register_batch("li", make_batch(li_prices, false)?)?;

    // 1. D22: 8-field narrow Boolean transport + BooleanColumnsMaskFilter + Lane + HGO/Sort parity.
    let d22_sql = "SELECT l_linestatus, match_no, sym, l_orderkey, l_extendedprice
        FROM li MATCH_RECOGNIZE (
            PARTITION BY l_linestatus ORDER BY l_shipdate, l_orderkey, l_linenumber
            MEASURES MATCH_NUMBER() AS match_no, CLASSIFIER() AS sym
            ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW
            PATTERN (OPEN_MARK STEADY+ RARE_SPIKE)
            DEFINE
                OPEN_MARK AS l_quantity <= 2 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipmode IN ('AIR', 'RAIL', 'SHIP'),
                STEADY AS l_quantity < 50 OR l_discount > 0.00 OR l_tax > 0.00 OR l_shipinstruct <> 'DELIVER IN PERSON' OR l_shipmode <> 'RAIL',
                RARE_SPIKE AS l_quantity = 50 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipinstruct = 'DELIVER IN PERSON' AND l_shipmode = 'RAIL'
        )";
    let (d22_orig, d22_hgo_plan, d22_cat) = assert_hgo_parity(&ctx, d22_sql).await?;
    let d22_explain = displayable(d22_hgo_plan.as_ref()).indent(false).to_string();
    let d22_hgo = group(&d22_hgo_plan).expect("D22 HGO");
    let d22_sort = find_exec::<SortExec>(&d22_orig).expect("D22 Sort");
    assert_eq!(d22_cat.num_rows(), 8, "D22 result rows");
    assert_eq!(d22_hgo.schema().fields().len(), 8, "D22 HGO width");
    assert_eq!(d22_sort.schema().fields().len(), 8, "D22 Sort width");
    assert!(
        d22_hgo
            .partition_filter()
            .unwrap()
            .display_summary()
            .contains("required_bool_cols=[")
    );
    let d22_matcher =
        find_exec::<crate::execution::physical::MatchRecognizePatternExec>(&d22_hgo_plan)
            .expect("D22 MatchRecognizePatternExec");
    assert!(
        d22_matcher
            .program()
            .classification
            .as_ref()
            .and_then(|c| c.lane_column)
            .is_some(),
        "D22 matcher should bind a packed Lane column:\n{d22_explain}"
    );

    // 2. D23: 8-field narrow Boolean transport (no __mr_managed_agg_0), Direct + Registers[Compact], HGO/Sort parity.
    let d23_sql = "SELECT l_linestatus, match_no, first_ok, peak_price
        FROM li MATCH_RECOGNIZE (
            PARTITION BY l_linestatus ORDER BY l_shipdate, l_orderkey, l_linenumber
            MEASURES MATCH_NUMBER() AS match_no, FIRST(l_orderkey) AS first_ok, LAST(BREAK_OUT.l_extendedprice) AS peak_price
            ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
            PATTERN (OPEN_MARK STEADY+ BREAK_OUT)
            DEFINE
                OPEN_MARK AS l_quantity <= 2 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipmode IN ('AIR', 'RAIL', 'SHIP'),
                STEADY AS l_quantity < 50 OR l_discount > 0.00 OR l_tax > 0.00 OR l_shipinstruct <> 'DELIVER IN PERSON' OR l_shipmode <> 'RAIL',
                BREAK_OUT AS l_quantity = 50 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipinstruct = 'DELIVER IN PERSON' AND l_shipmode = 'RAIL'
                    AND l_extendedprice > AVG(STEADY.l_extendedprice)
        )";
    let (d23_orig, d23_hgo_plan, d23_cat) = assert_hgo_parity(&ctx, d23_sql).await?;
    let d23_explain = displayable(d23_hgo_plan.as_ref()).indent(false).to_string();
    let d23_schema = group(&d23_hgo_plan).expect("D23 HGO").schema();
    let d23_sort = find_exec::<SortExec>(&d23_orig).expect("D23 Sort");
    assert_eq!(d23_cat.num_rows(), 1, "D23 result rows");
    assert_eq!(d23_schema.fields().len(), 8, "D23 HGO width");
    assert_eq!(d23_sort.schema().fields().len(), 8, "D23 Sort width");
    assert!(
        !d23_schema
            .fields()
            .iter()
            .any(|f| f.name().contains("__mr_managed_agg_"))
    );
    assert!(
        d23_explain.contains("vm:direct-expr")
            && d23_explain.contains("Registers[Compact]")
    );

    // 3. Control: live raw operands stay on PackedComparisons.
    let live_plan = opt_plan(
        &ctx,
        "SELECT l_linestatus, l_quantity, l_discount, l_tax, l_shipmode FROM li MATCH_RECOGNIZE (
            PARTITION BY l_linestatus ORDER BY l_shipdate, l_orderkey
            ALL ROWS PER MATCH PATTERN (A B)
            DEFINE A AS l_quantity <= 2 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipmode = 'RAIL',
                   B AS l_quantity < 50
        )",
    )
    .await?;
    assert!(
        group(&live_plan)
            .unwrap()
            .partition_filter()
            .unwrap()
            .display_summary()
            .contains("packed_comparisons=")
    );

    // 4. Duplicate Boolean alias across two symbols (`(A B)` -> [("F", 1), ("O", 1)] on both HGO and Sort).
    let (_, _, alias_cat) = assert_hgo_parity(
        &ctx,
        "SELECT l_linestatus, COUNT(*) AS c FROM li MATCH_RECOGNIZE (
            PARTITION BY l_linestatus ORDER BY l_shipdate, l_orderkey
            ONE ROW PER MATCH PATTERN (A B)
            DEFINE A AS l_quantity <= 10 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipmode = 'RAIL',
                   B AS l_quantity <= 10 AND l_discount = 0.00 AND l_tax = 0.00 AND l_shipmode = 'RAIL'
        ) GROUP BY l_linestatus ORDER BY l_linestatus",
    )
    .await?;
    let ks = alias_cat
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let cs = alias_cat
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(
        (0..alias_cat.num_rows())
            .map(|r| (ks.value(r), cs.value(r)))
            .collect::<Vec<_>>(),
        vec![("F", 1), ("O", 1)]
    );

    // 5. Control: presorted input keeps raw PackedComparisons (no pre-exchange Boolean projection).
    let ordered = make_batch(vec![1000, 1200, 1400, 9900], true)?;
    let sort_order = vec![vec![
        SortExpr::new(col("l_linestatus"), true, false),
        SortExpr::new(col("l_shipdate"), true, false),
        SortExpr::new(col("l_orderkey"), true, false),
        SortExpr::new(col("l_linenumber"), true, false),
    ]];
    let pre_ctx = context()?;
    pre_ctx.register_table(
        "li_sorted",
        Arc::new(
            MemTable::try_new(ordered.schema(), vec![vec![ordered]])?
                .with_sort_order(sort_order),
        ),
    )?;
    let pre_explain = displayable(
        pre_ctx
            .sql(&d22_sql.replace("FROM li ", "FROM li_sorted "))
            .await?
            .create_physical_plan()
            .await?
            .as_ref(),
    )
    .indent(false)
    .to_string();
    assert!(
        pre_explain.contains("static_input=PackedComparisons")
            && !pre_explain.contains("__mr_symbol_open_mark")
    );
    Ok(())
}

#[tokio::test]
async fn pre_window_factoring_c28_drops_wide_strings_and_preserves_prev_semantics()
-> Result<()> {
    use datafusion::arrow::array::{
        ArrayRef, DictionaryArray, Float64Array, Int32Array, Int64Array, StringArray,
        StringViewArray,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::physical_plan::windows::BoundedWindowAggExec;

    const C28_DEFINE: &str = "PATTERN (URGENT_LOW HIGH_VAL+)
        DEFINE
            URGENT_LOW AS o_orderpriority IN ('1-URGENT', '2-HIGH')
                AND (o_orderstatus = 'O' OR o_clerk LIKE '%000001%') AND p < 120000.0,
            HIGH_VAL AS o_orderpriority IN ('3-MEDIUM', '4-NOT SPECIFIED', '5-LOW')
                AND p > 180000.0 AND ABS(p - PREV(p)) > 50000.0";

    // Out-of-order 8-row partition; unmatched row d=7 (p=309k) shifts PREV(p) for d=8 (p=320k).
    let ctx = context()?;
    ctx.register_batch(
        "ord",
        RecordBatch::try_from_iter(vec![
            (
                "n_name",
                Arc::new(StringViewArray::from(vec!["FRANCE"; 8])) as ArrayRef,
            ),
            (
                "c_mktsegment",
                Arc::new(StringViewArray::from(vec!["BUILDING"; 8])),
            ),
            (
                "o_orderdate",
                Arc::new(Int32Array::from(vec![8, 4, 1, 6, 3, 7, 2, 5])),
            ),
            (
                "o_orderkey",
                Arc::new(Int64Array::from(vec![8, 4, 1, 6, 3, 7, 2, 5])),
            ),
            (
                "o_orderpriority",
                Arc::new(StringViewArray::from(vec![
                    "3-MEDIUM",
                    "5-LOW",
                    "3-MEDIUM",
                    "4-NOT SPECIFIED",
                    "3-MEDIUM",
                    "1-URGENT",
                    "1-URGENT",
                    "2-HIGH",
                ])),
            ),
            (
                "o_orderstatus",
                Arc::new(StringViewArray::from(vec![
                    "F", "F", "F", "F", "F", "F", "O", "F",
                ])),
            ),
            (
                "o_clerk",
                Arc::new(StringViewArray::from(vec![
                    "Clerk#000009999",
                    "Clerk#000009999",
                    "Clerk#000009999",
                    "Clerk#000009999",
                    "Clerk#000009999",
                    "Clerk#000009999",
                    "Clerk#000001000",
                    "Clerk#000001999",
                ])),
            ),
            (
                "p",
                Arc::new(Float64Array::from(vec![
                    320_000.0, 190_000.0, 250_000.0, 260_000.0, 200_000.0, 309_000.0,
                    100_000.0, 100_000.0,
                ])),
            ),
        ])?,
    )?;
    let hgo_names = |plan: &Plan| -> Vec<String> {
        find_exec::<HashGroupedOrderExec>(plan)
            .expect("HGO")
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    };

    // 1. Canonical C28: drops all 3 wide strings (7 fields), preserves disjointness, PREV(p), & HGO/Sort parity.
    let c28_sql = format!(
        "WITH m AS (SELECT c_mktsegment, high_cnt, sum_p FROM ord MATCH_RECOGNIZE (
            PARTITION BY n_name, c_mktsegment ORDER BY o_orderdate, o_orderkey
            MEASURES COUNT(HIGH_VAL.p) AS high_cnt, SUM(HIGH_VAL.p) AS sum_p
            ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW {C28_DEFINE}
        )) SELECT c_mktsegment, COUNT(*), SUM(high_cnt), SUM(sum_p) FROM m GROUP BY c_mktsegment"
    );
    let (_, c28_hgo, c28_cat) = assert_hgo_parity(&ctx, &c28_sql).await?;
    let names = hgo_names(&c28_hgo);
    assert_eq!(names.len(), 7, "{names:?}");
    assert!(
        ["o_orderpriority", "o_orderstatus", "o_clerk"]
            .iter()
            .all(|c| !names.iter().any(|n| n == c))
    );
    assert!(
        ["n_name", "c_mktsegment", "o_orderdate", "o_orderkey", "p"]
            .iter()
            .all(|c| names.iter().any(|n| n == c))
    );
    assert_eq!(
        c28_cat,
        RecordBatch::try_new(
            c28_cat.schema(),
            vec![
                Arc::new(StringViewArray::from(vec!["BUILDING"])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2])),
                Arc::new(Int64Array::from(vec![2])),
                Arc::new(Float64Array::from(vec![460_000.0])),
            ],
        )?
    );
    let mut found_disjoint = false;
    ctx.sql(&c28_sql)
        .await?
        .into_unoptimized_plan()
        .apply(|node| {
            if let datafusion::logical_expr::LogicalPlan::Extension(ext) = node
                && let Some(mr) =
                    ext.node
                        .as_any()
                        .downcast_ref::<crate::planning::logical::MatchRecognize>()
            {
                found_disjoint =
                    mr.program()
                        .symbol_relationships()
                        .disjoint
                        .iter()
                        .any(|(a, b)| {
                            (a == "HIGH_VAL" && b == "URGENT_LOW")
                                || (a == "URGENT_LOW" && b == "HIGH_VAL")
                        });
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    assert!(found_disjoint);

    // 2. Live measure (`o_clerk`) stays while `o_orderpriority`/`o_orderstatus` drop, with real HGO/Sort parity.
    let live_sql = format!(
        "SELECT c_mktsegment, first_clerk, high_cnt FROM ord MATCH_RECOGNIZE (
            PARTITION BY n_name, c_mktsegment ORDER BY o_orderdate, o_orderkey
            MEASURES FIRST(URGENT_LOW.o_clerk) AS first_clerk, COUNT(HIGH_VAL.p) AS high_cnt
            ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW {C28_DEFINE}
        ) ORDER BY first_clerk"
    );
    let (_, live_hgo, _) = assert_hgo_parity(&ctx, &live_sql).await?;
    let live_names = hgo_names(&live_hgo);
    assert!(live_names.iter().any(|n| n == "o_clerk"));
    assert!(
        !live_names
            .iter()
            .any(|n| n == "o_orderpriority" || n == "o_orderstatus")
    );

    // 3. Volatile predicate in URGENT_LOW blocks hoisting its operands.
    let vol_names = hgo_names(
        &opt_plan(
            &ctx,
            "SELECT c_mktsegment, high_cnt FROM ord MATCH_RECOGNIZE (
                PARTITION BY n_name, c_mktsegment ORDER BY o_orderdate, o_orderkey
                MEASURES COUNT(HIGH_VAL.p) AS high_cnt ONE ROW PER MATCH PATTERN (URGENT_LOW HIGH_VAL+)
                DEFINE
                    URGENT_LOW AS (o_orderstatus = 'O' OR o_clerk LIKE '%000001%') AND random() >= 0.0 AND p < 120000.0,
                    HIGH_VAL AS o_orderpriority IN ('3-MEDIUM', '4-NOT SPECIFIED', '5-LOW') AND p > 180000.0 AND ABS(p - PREV(p)) > 50000.0
            )",
        )
        .await?,
    );
    assert!(
        vol_names.iter().any(|n| n == "o_clerk")
            && vol_names.iter().any(|n| n == "o_orderstatus")
    );

    // 4. Controls: ALL ROWS and ONE ROW reading all 3 strings must NOT widen window HGO past 8 fields.
    for sql in [
        format!(
            "SELECT n_name, c_mktsegment, o_orderdate, o_orderkey, o_orderpriority, o_orderstatus, o_clerk, p
             FROM ord MATCH_RECOGNIZE (PARTITION BY n_name, c_mktsegment ORDER BY o_orderdate, o_orderkey
                 ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW {C28_DEFINE})"
        ),
        format!(
            "SELECT c_mktsegment, p0, s0, c0 FROM ord MATCH_RECOGNIZE (PARTITION BY n_name, c_mktsegment ORDER BY o_orderdate, o_orderkey
                 MEASURES FIRST(o_orderpriority) AS p0, FIRST(o_orderstatus) AS s0, FIRST(o_clerk) AS c0
                 ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW {C28_DEFINE})"
        ),
    ] {
        let plan = opt_plan(&ctx, &sql).await?;
        let win = find_exec::<BoundedWindowAggExec>(&plan).expect("window");
        let window_hgo =
            find_exec::<HashGroupedOrderExec>(win.children()[0]).expect("window HGO");
        assert_eq!(
            window_hgo.schema().fields().len(),
            8,
            "control must not widen window HGO"
        );
    }

    // 5. Non-nullable Dictionary<Int64, Utf8> with NULL values in partial AND prefix (ONE ROW + ALL ROWS).
    let d1 = DictionaryArray::<Int64Type>::try_new(
        Int64Array::from(vec![0_i64, 1, 2]),
        Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])),
    )?;
    let d2 = DictionaryArray::<Int64Type>::try_new(
        Int64Array::from(vec![0_i64, 0, 1]),
        Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
    )?;
    let dict_dt =
        DataType::Dictionary(Box::new(DataType::Int64), Box::new(DataType::Utf8));
    ctx.register_batch(
        "dict_null_vals",
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ord", DataType::Int64, false),
                Field::new("d1", dict_dt.clone(), false),
                Field::new("d2", dict_dt, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1_i64, 2, 3])),
                Arc::new(d1),
                Arc::new(d2),
            ],
        )?,
    )?;
    for sql in [
        "SELECT m_ord FROM dict_null_vals MATCH_RECOGNIZE (ORDER BY ord MEASURES LAST(ord) AS m_ord ONE ROW PER MATCH PATTERN (A) DEFINE A AS d1 = d2 AND ord > PREV(ord))",
        "SELECT ord FROM dict_null_vals MATCH_RECOGNIZE (ORDER BY ord ALL ROWS PER MATCH PATTERN (A) DEFINE A AS d1 = d2 AND ord > PREV(ord))",
    ] {
        let batches = ctx.sql(sql).await?.collect().await?;
        let cat = concat_batches(&batches[0].schema(), &batches)?;
        assert_eq!(
            cat.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values(),
            &[3]
        );
    }
    Ok(())
}

#[tokio::test]
async fn through_alias_projection_skips_lambda_sort_keys() -> Result<()> {
    use datafusion::arrow::array::{ArrayRef, AsArray, Int64Array, ListArray};
    use datafusion::arrow::buffer::OffsetBuffer;
    use datafusion::arrow::datatypes::{DataType, Field, Int64Type};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::projection::ProjectionExec;

    let ctx = context()?;
    let p: ArrayRef = Arc::new(Int64Array::from(vec![2, 1, 1, 1, 2, 1]));
    let ts: ArrayRef = Arc::new(Int64Array::from(vec![1, 1, 2, 1, 1, 1]));
    let arr: ArrayRef = Arc::new(ListArray::try_new(
        Arc::new(Field::new("item", DataType::Int64, false)),
        OffsetBuffer::from_lengths([1; 6]),
        Arc::new(Int64Array::from(vec![50, 30, 5, 10, 40, 20])),
        None,
    )?);
    ctx.register_batch(
        "t",
        RecordBatch::try_from_iter([("p", p), ("ts", ts), ("arr", arr)])?,
    )?;
    let cases = [
        ("v_str", "'tag' AS tag", "tag"),
        ("v_int", "999 AS x", "x"),
        ("v_col", "p AS x", "x"),
    ];
    let mut setup = vec![
        "SET datafusion.execution.target_partitions = 1".to_string(),
        "SET datafusion.sql_parser.enable_subquery_sort_elimination = false".to_string(),
        "SET datafusion.sql_parser.dialect = 'databricks'".to_string(),
    ];
    for (view, extra, _) in cases {
        setup.push(format!(
            "CREATE VIEW {view} AS SELECT p, ts, arr, {extra} FROM \
             (SELECT p, ts, arr FROM t ORDER BY p ASC NULLS LAST, ts ASC NULLS LAST, \
              array_transform(arr, x -> x + 1) ASC NULLS LAST) AS s"
        ));
    }
    setup.push("SET datafusion.sql_parser.dialect = 'generic'".to_string());
    for stmt in &setup {
        ctx.sql(stmt).await?.collect().await?;
    }

    let cfg = ConfigOptions::default();
    for (view, _, col) in cases {
        let sql = format!(
            "SELECT p, ts, pos, arr, {col} FROM {view} MATCH_RECOGNIZE ( \
             PARTITION BY p ORDER BY ts MEASURES COUNT(*) AS pos \
             ALL ROWS PER MATCH PATTERN (A+) DEFINE A AS true) ORDER BY p, pos"
        );
        let orig = ctx.sql(&sql).await?.create_physical_plan().await?;
        let proj = matcher(&orig)
            .unwrap_or_else(|| {
                panic!(
                    "expected matcher in {view}:\n{}",
                    displayable(orig.as_ref()).indent(true)
                )
            })
            .children()[0];
        let proj = proj.downcast_ref::<ProjectionExec>().unwrap_or_else(|| {
            panic!(
                "expected ProjectionExec below matcher in {view}:\n{}",
                displayable(orig.as_ref()).indent(true)
            )
        });
        assert!(
            proj.expr().len() == 4
                && proj
                    .input()
                    .downcast_ref::<SortExec>()
                    .is_some_and(|sort| sort.expr().len() == 3),
            "expected 4-column ProjectionExec -> 3-key SortExec in {view}:\n{}",
            displayable(orig.as_ref()).indent(true)
        );
        let rewritten = optimize(Arc::clone(&orig), &cfg)?;
        assert!(group(&rewritten).is_none() && Arc::ptr_eq(&orig, &rewritten));
        check_plan_tree_sanity(&rewritten, &cfg.optimizer)?;
        let schema = rewritten.schema();
        let expected = collect(reset_plan_states(orig)?, ctx.task_ctx()).await?;
        let actual = collect(reset_plan_states(rewritten)?, ctx.task_ctx()).await?;
        let actual = concat_batches(&schema, &actual)?;
        assert_eq!(actual, concat_batches(&schema, &expected)?, "{view}");
        let col_i64 = |i| actual.column(i).as_primitive::<Int64Type>().values();
        assert_eq!(col_i64(0), &[1, 1, 1, 1, 2, 2], "{view}");
        assert_eq!(col_i64(1), &[1, 1, 1, 2, 1, 1], "{view}");
        assert_eq!(col_i64(2), &[1, 2, 3, 4, 1, 2], "{view}");
        let list = actual.column(3).as_list::<i32>();
        let elems: Vec<i64> = (0..actual.num_rows())
            .map(|i| list.value(i).as_primitive::<Int64Type>().value(0))
            .collect();
        assert_eq!(elems, [10, 20, 30, 5, 40, 50], "{view}");
    }
    Ok(())
}
