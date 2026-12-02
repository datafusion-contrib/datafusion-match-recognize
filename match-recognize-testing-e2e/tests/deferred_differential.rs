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

use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::MatchRecognizeConfig;
use std::collections::{BTreeMap, HashMap};

#[path = "support/confidence.rs"]
mod confidence;

use confidence::{
    BoundedFailureCollector, ConfidenceContextBuilder, ConfidenceTableSetup, TestResult,
    assert_plan_fragments, explain_text, matcher_metric, run_query_lines,
    run_query_lines_sorted, run_query_with_plan, sorted_rows,
    validate_dense_match_numbers, validate_plan_fragments,
};

const BASELINE_BATCH_SIZE: usize = 8192;
const DIFFERENTIAL_BATCH_SIZES: &[usize] = &[1, 2, 3, 4, 7];
const REFERENCE_TABLE: &str = "deferred_reference_events";
const EXHAUSTIVE_TABLE: &str = "deferred_exhaustive_events";
const FUZZ_TABLE: &str = "deferred_fuzz_events";

const CREATE_EVENTS_TABLE: &str = "
CREATE TABLE deferred_diff_events (
    part INT,
    ord INT,
    phase VARCHAR,
    qty INT,
    bucket INT,
    flag BOOLEAN
)";

const INSERT_EVENTS: &str = "
INSERT INTO deferred_diff_events VALUES
    (1, 1, 'A', 1, 1, true),
    (1, 2, 'B', 2, 1, true),
    (1, 3, 'B', 3, 2, false),
    (1, 4, 'C', 1, 2, true),
    (1, 5, 'A', 1, 1, true),
    (1, 6, 'B', 4, 3, true),
    (1, 7, 'B', 5, 4, true),
    (1, 8, 'C', 1, 4, true),
    (2, 1, 'A', 1, 1, true),
    (2, 2, 'B', 3, 1, true),
    (2, 3, 'C', 1, 1, true),
    (2, 4, 'A', 1, 2, true),
    (2, 5, 'B', 6, 2, true),
    (2, 6, 'B', 7, 3, false),
    (2, 7, 'C', 1, 3, true)
";

#[derive(Clone, Copy)]
struct DifferentialCase<Q = &'static str> {
    name: &'static str,
    query: Q,
    expected_rows: &'static [&'static str],
    expected_plan_fragments: &'static [&'static str],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ExecutionVariant {
    name: &'static str,
    batch_size: usize,
    target_partitions: usize,
    mr_config: MrConfigVariant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MrConfigVariant {
    Default,
    NoStaticExtraction,
    NoVmAgg,
    NoManagedAggregates,
}

#[derive(Clone, Copy)]
struct RouteEquivalentGroup {
    name: &'static str,
    variants: &'static [RouteVariant],
}

#[derive(Clone, Copy)]
struct RouteVariant {
    name: &'static str,
    b_define: &'static str,
    c_define: &'static str,
    expected_plan_fragments: &'static [&'static str],
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Event {
    scenario: i32,
    part: i32,
    ord: i32,
    tie: i32,
    phase: Option<&'static str>,
    qty: i32,
    bucket: i32,
    flag: bool,
}

#[derive(Clone, Copy)]
struct ReferenceCase {
    name: &'static str,
    pattern: ReferencePattern,
    route: ReferenceRoute,
}

#[derive(Clone, Copy)]
enum ReferencePattern {
    AbPlusC,
    AbStarC,
    AbOptionalC,
    AbOneOrTwoC,
    ExcludedBOrACPlus,
}

#[derive(Clone, Copy)]
enum ReferenceRoute {
    StaticClassifierB,
    StaticClassifierC,
    IncrementalBRunningSum,
    IncrementalBFilteredSum,
    IncrementalTerminalC,
    StaticOverlap,
}

impl ReferenceRoute {
    fn expected_plan_fragments(self) -> &'static [&'static str] {
        match self {
            Self::StaticClassifierB => &["MatchRecognizePatternExec", "B: Static"],
            Self::StaticClassifierC => &["MatchRecognizePatternExec", "C: Static"],
            Self::IncrementalBRunningSum | Self::IncrementalBFilteredSum => {
                &["MatchRecognizePatternExec", "B: Incremental"]
            }
            Self::IncrementalTerminalC => {
                &["MatchRecognizePatternExec", "C: Incremental"]
            }
            Self::StaticOverlap => &[
                "pattern=[({- B -}|A) C+]",
                "A: Static",
                "B: Static",
                "C: Static",
            ],
        }
    }
}

#[derive(Clone, Copy)]
struct MetamorphicCase {
    name: &'static str,
    base_define: DefineSet,
    rewritten_define: DefineSet,
    expected_plan_fragments: &'static [&'static str],
}

#[derive(Clone, Copy)]
struct DefineSet {
    a: &'static str,
    b: &'static str,
    c: &'static str,
}

impl DefineSet {
    const BASE: Self = Self {
        a: "phase = 'A'",
        b: "phase = 'B'",
        c: "phase = 'C'",
    };
}

/// These wrappers preserve the actual optimized matcher subtree. The full
/// behavioral matrix can therefore own evaluator/layout variants once, while
/// wrapper planning and execution have a small separate witness.
#[tokio::test]
async fn identity_wrappers_preserve_optimized_matcher_programs() -> TestResult<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::LogicalPlan;

    fn matcher(plan: &LogicalPlan) -> datafusion::common::Result<LogicalPlan> {
        let mut found = None;
        plan.apply(|node| {
            if let LogicalPlan::Extension(extension) = node
                && extension.node.name() == "MatchRecognize"
            {
                assert!(found.is_none(), "one matcher expected");
                found = Some(node.clone());
                return Ok(TreeNodeRecursion::Jump);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(found.expect("optimized query must contain its matcher"))
    }

    let context = setup_context_variant(2, 4, MrConfigVariant::Default).await?;
    for name in [
        "contract_incremental_managed_placeholder_projection",
        "contract_deferred_classifier_history_static_extraction",
    ] {
        let case = contract_cases()
            .iter()
            .find(|case| case.name == name)
            .unwrap();
        let direct = context.sql(case.query).await?.into_optimized_plan()?;
        for sql in [
            format!("SELECT * FROM ({}) mr_outer_projection", case.query),
            format!(
                "WITH mr_cte_projection AS ({}) SELECT * FROM mr_cte_projection",
                case.query
            ),
        ] {
            let wrapped = context.sql(&sql).await?.into_optimized_plan()?;
            assert_eq!(
                matcher(&wrapped)?,
                matcher(&direct)?,
                "{name}: optimized matcher input, schema and program"
            );
            assert_eq!(
                run_query_lines_sorted(&context, &sql, name).await?,
                sorted_rows(case.expected_rows),
                "{name}: wrapped result"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn prepared_static_input_binding_survives_output_rewrites() -> TestResult<()> {
    use datafusion::arrow::datatypes::DataType;
    use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
    use datafusion::physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions, collect,
        projection::ProjectionExec,
    };
    use datafusion_sqllogictest::convert_batches;
    use std::sync::Arc;

    const QUERY: &str = "
WITH events AS (
    SELECT qty * 10 AS amplified, phase AS stage, ord AS tick, part AS k
    FROM deferred_diff_events
)
SELECT last_ord + 100 AS stop, match_no, k
FROM events MATCH_RECOGNIZE (
    PARTITION BY k ORDER BY tick
    MEASURES MATCH_NUMBER() AS match_no, LAST(C.tick) AS last_ord
    ONE ROW PER MATCH PATTERN (A B+ C)
    DEFINE A AS stage = 'A',
           B AS stage = 'B' AND amplified > 25
                AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1,
           C AS stage = 'C'
)
ORDER BY k, match_no";

    for mode in [
        MrConfigVariant::Default,
        MrConfigVariant::NoStaticExtraction,
    ] {
        let context = setup_context_variant(1, 4, mode).await?;
        let plan = context.sql(QUERY).await?.create_physical_plan().await?;
        let mut pending = vec![Arc::clone(&plan)];
        let mut matcher = None;
        while let Some(node) = pending.pop() {
            if node.name() == "MatchRecognizePatternExec" {
                assert!(matcher.is_none(), "one matcher expected");
                matcher = Some(Arc::clone(&node));
            }
            pending.extend(node.children().into_iter().cloned());
        }
        let matcher = matcher.expect("physical matcher expected");
        let input = Arc::clone(matcher.children()[0]);
        let input_schema = input.schema();
        let prepared_column = input_schema
            .fields()
            .iter()
            .position(|field| field.name().starts_with("__mr_static_"));
        assert_eq!(
            prepared_column.is_some(),
            mode == MrConfigVariant::Default,
            "prepared columns must belong to the actual matcher child"
        );
        if let Some(index) = prepared_column {
            assert_eq!(input_schema.field(index).data_type(), &DataType::Boolean);
            // An unrelated projection above matching cannot repair a missing
            // prepared child field. Exercise the real rebuild guard directly.
            let kept: Vec<_> = input_schema
                .fields()
                .iter()
                .enumerate()
                .filter(|(column, _)| *column != index)
                .map(|(column, field)| {
                    (
                        Arc::new(Column::new(field.name(), column))
                            as Arc<dyn PhysicalExpr>,
                        field.name().clone(),
                    )
                })
                .collect();
            let missing: Arc<dyn ExecutionPlan> =
                Arc::new(ProjectionExec::try_new(kept, Arc::clone(&input))?);
            let error = Arc::clone(&matcher)
                .replace_children(
                    vec![missing],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )
                .expect_err("removing a prepared field must fail binding");
            assert!(
                error.to_string().contains(
                    "replacement child schema must equal the prepared input schema"
                ),
                "{error}"
            );
            Arc::clone(&matcher).replace_children(
                vec![input],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
        }
        let rows = convert_batches(
            plan.schema().as_ref(),
            collect(plan, context.task_ctx()).await?,
            false,
        )?;
        assert_eq!(
            rows.into_iter()
                .map(|row| row.join(" "))
                .collect::<Vec<_>>(),
            ["108 1 1", "103 1 2", "107 2 2"],
            "{mode:?}: reordered, computed and pruned output"
        );
    }
    Ok(())
}

#[tokio::test]
async fn unreached_optional_tail_does_not_finalize_decimal256_avg() -> TestResult<()> {
    let query = format!(
        "WITH src(part, ord, phase, amount256) AS (VALUES
            (4, 1, 'A', CAST(0 AS DECIMAL(76, 0))),
            (4, 2, 'B', CAST('{}' AS DECIMAL(76, 0))))
        SELECT part, match_no FROM src MATCH_RECOGNIZE (
            PARTITION BY part ORDER BY ord
            MEASURES MATCH_NUMBER() AS match_no ONE ROW PER MATCH
            PATTERN (A B C?) DEFINE A AS phase = 'A', B AS phase = 'B',
            C AS phase = 'C' AND AVG(B.amount256) < 0)",
        "9".repeat(76)
    );
    for variant in [
        MrConfigVariant::Default,
        MrConfigVariant::NoVmAgg,
        MrConfigVariant::NoManagedAggregates,
    ] {
        let ctx = ConfidenceContextBuilder::new(1, 1, variant.config())
            .build()
            .await?;
        assert_eq!(
            run_query_lines(&ctx, &query, "unreached decimal AVG").await?,
            ["4 1"],
            "{variant:?}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn selected_case_errors_on_typed_and_deferred_routes() -> TestResult<()> {
    let case = contract_cases()
        .iter()
        .find(|case| case.name == "contract_case_untaken_error")
        .expect("untaken CASE error control");
    let query = case.query.replace("SUM(B.qty) < 0", "SUM(B.qty) >= 0");
    // Each configuration fails only when the bad branch is selected.
    for variant in [
        MrConfigVariant::Default,
        MrConfigVariant::NoStaticExtraction,
        MrConfigVariant::NoVmAgg,
        MrConfigVariant::NoManagedAggregates,
    ] {
        let ctx = setup_context_variant(1, 1, variant).await?;
        let plan = explain_text(&ctx, &query, "selected CASE route").await?;
        let expected = match variant {
            MrConfigVariant::NoManagedAggregates => &["B: Deferred"][..],
            MrConfigVariant::NoVmAgg => &["B: Incremental", "@B:Accumulator"][..],
            _ => &["B: Incremental", "@B:Registers"][..],
        };
        assert_plan_fragments("selected CASE route", &plan, expected);
        let error = run_query_lines(&ctx, &query, "selected CASE error")
            .await
            .expect_err("selected THEN must divide by zero");
        assert!(
            error.to_string().contains("Divide by zero"),
            "{variant:?}: {error}"
        );
        if matches!(variant, MrConfigVariant::Default) {
            assert!(
                error.to_string().contains("MATCH_RECOGNIZE DEFINE \"B\""),
                "{error}"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn candidate_history_preserves_selected_case_errors_across_input_heads()
-> TestResult<()> {
    let input = (1..=64)
        .map(|ord| format!("({ord}, 1)"))
        .collect::<Vec<_>>()
        .join(",");
    let query = format!(
        "WITH events(ord, qty) AS (VALUES {input})
SELECT first_ord, last_ord, n FROM events MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES FIRST(ord) AS first_ord, LAST(ord) AS last_ord, COUNT(*) AS n
    ONE ROW PER MATCH AFTER MATCH SKIP PAST LAST ROW
    PATTERN (A+ B)
    DEFINE A AS ARRAY_LENGTH(ARRAY_AGG(A.qty)) <= 4,
           B AS (CASE WHEN SUM(B.qty) < 0 AND ord >= 32
                      THEN SUM(B.qty) / (qty - qty) ELSE SUM(B.qty) END) >= 1
) ORDER BY first_ord"
    );
    let expected = (1..=64)
        .step_by(5)
        .map(|first| {
            let last = (first + 4).min(64);
            format!("{first} {last} {}", last - first + 1)
        })
        .collect::<Vec<_>>();
    let selected = query.replace("SUM(B.qty) < 0", "SUM(B.qty) > 0");
    // The error becomes observable on a live candidate after row 32. Exercise
    // one-row input, a head boundary near that row, and a single complete head.
    for batch_size in [1, 31, BASELINE_BATCH_SIZE] {
        let ctx =
            setup_context_variant(batch_size, 1, MrConfigVariant::NoManagedAggregates)
                .await?;
        let plan = explain_text(&ctx, &query, "history CASE routes").await?;
        assert_plan_fragments("history CASE", &plan, &["A: Deferred", "B: Deferred"]);
        assert_eq!(
            run_query_lines(&ctx, &query, "untaken history CASE").await?,
            expected,
            "batch_size={batch_size}"
        );
        let error = run_query_lines(&ctx, &selected, "selected history CASE")
            .await
            .expect_err("selected CASE must divide by zero");
        assert!(
            error.to_string().contains("Divide by zero"),
            "batch_size={batch_size}: {error}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_history_resumes_at_row_and_final_boundaries() -> TestResult<()> {
    let input = (0..1024)
        .map(|ord| format!("({ord}, {})", ord % 97 + 1))
        .collect::<Vec<_>>()
        .join(",");
    let expected = (0..1024)
        .map(|ord| format!("{ord} {} 1", if ord == 0 { "A" } else { "B" }))
        .collect::<Vec<_>>();

    for end_anchor in ["", "$"] {
        let query = format!(
            "WITH events(ord, value) AS (VALUES {input})
SELECT ord, cls, mn FROM events MATCH_RECOGNIZE (
    ORDER BY ord
    MEASURES CLASSIFIER() AS cls, MATCH_NUMBER() AS mn
    ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW
    PATTERN (^ A B+ {end_anchor})
    DEFINE A AS SUM(CASE WHEN CLASSIFIER()='A' THEN value ELSE 0 END)>0,
           B AS SUM(value)>=0
)"
        );
        for slice_micros in [1, 1000] {
            let mut config = MatchRecognizeConfig::default();
            config.limits.yield_slice_micros = slice_micros;
            let context = ConfidenceContextBuilder::new(1024, 1, config)
                .build()
                .await?;
            let label = format!(
                "Deferred history anchor={end_anchor:?} slice_micros={slice_micros}"
            );
            assert_plan_fragments(
                &label,
                &explain_text(&context, &query, &label).await?,
                &["A: Deferred", "B: Incremental"],
            );
            assert_eq!(
                run_query_lines(&context, &query, &label).await?,
                expected,
                "{label}"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn causal_deferred_aggregate_does_not_read_the_following_row() -> TestResult<()> {
    const QUERY: &str = "
WITH input(part, ord, qty) AS (
    VALUES (1, 1, 1), (1, 2, 100)
)
SELECT part, match_no, match_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, FIRST(A.ord) AS match_ord
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (A)
    DEFINE A AS COUNT(DISTINCT qty) = 1
)
ORDER BY part, match_no";
    let expected = ["1 1 1", "1 2 2"];

    for variant in [
        MrConfigVariant::Default,
        MrConfigVariant::NoManagedAggregates,
    ] {
        let context = ConfidenceContextBuilder::new(1, 1, variant.config())
            .build()
            .await?;
        let label = format!("causal Deferred aggregate {variant:?}");
        let rows = run_query_lines(&context, QUERY, &label).await?;
        assert_eq!(rows, expected, "{label}");

        if variant == MrConfigVariant::NoManagedAggregates {
            let explain = explain_text(&context, QUERY, &label).await?;
            assert_plan_fragments(&label, &explain, &["A: Deferred"]);
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn metadata_count_rewrite_and_wrapped_history_routes() -> TestResult<()> {
    const DIRECT: &str = "
WITH input(part, ord, kind) AS (
    VALUES (1, 1, 'A')
)
SELECT part, match_no
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A)
    DEFINE A AS kind = 'A' AND CLASSIFIER() = 'A'
)";
    const EXACT_COUNTS: &str = "
WITH input(part, ord) AS (
    VALUES (1, 1)
)
SELECT part, match_no
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A)
    DEFINE A AS
        COUNT(CLASSIFIER()) = 1
        AND COUNT(MATCH_NUMBER()) = 1
        AND COUNT(MATCH_SEQUENCE_NUMBER()) = 1
        AND COUNT(EXCLUDED()) = 1
)";
    const WRAPPED: &str = "
WITH input(part, ord) AS (
    VALUES (1, 1)
)
SELECT part, match_no
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A)
    DEFINE A AS COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) = 1
)";

    let context = ConfidenceContextBuilder::new(1, 1, MrConfigVariant::Default.config())
        .build()
        .await?;

    assert_eq!(
        run_query_lines(&context, DIRECT, "direct DEFINE CLASSIFIER").await?,
        ["1 1"]
    );
    assert_plan_fragments(
        "direct DEFINE CLASSIFIER",
        &explain_text(&context, DIRECT, "direct DEFINE CLASSIFIER").await?,
        &["A: Static"],
    );

    for (variant, expected_plan_fragments) in [
        (
            MrConfigVariant::Default,
            &["A: Incremental", ":Registers"] as &[&str],
        ),
        (
            MrConfigVariant::NoVmAgg,
            &["A: Incremental", ":Accumulator"],
        ),
        (
            MrConfigVariant::NoManagedAggregates,
            &["A: Deferred", "deferred_evaluator=[stateful]"],
        ),
    ] {
        let context = ConfidenceContextBuilder::new(1, 1, variant.config())
            .build()
            .await?;
        let label = format!("exact metadata COUNT {variant:?}");
        assert_eq!(
            run_query_lines(&context, EXACT_COUNTS, &label).await?,
            ["1 1"]
        );
        assert_plan_fragments(
            &label,
            &explain_text(&context, EXACT_COUNTS, &label).await?,
            expected_plan_fragments,
        );
    }

    assert_eq!(
        run_query_lines(&context, WRAPPED, "wrapped DEFINE metadata").await?,
        ["1 1"]
    );
    assert_plan_fragments(
        "wrapped DEFINE metadata",
        &explain_text(&context, WRAPPED, "wrapped DEFINE metadata").await?,
        &["A: Deferred", "deferred_evaluator=[stateful]"],
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn metadata_counts_match_row_count_in_measures() -> TestResult<()> {
    const QUERY: &str = "
WITH input(part, ord, selected) AS (
    VALUES (1, 1, TRUE), (1, 2, TRUE), (1, 3, FALSE)
)
SELECT
    part,
    match_no,
    classifier_rows,
    match_number_rows,
    sequence_number_rows,
    excluded_rows,
    all_rows
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        COUNT(CLASSIFIER()) AS classifier_rows,
        COUNT(MATCH_NUMBER()) AS match_number_rows,
        COUNT(MATCH_SEQUENCE_NUMBER()) AS sequence_number_rows,
        COUNT(EXCLUDED()) AS excluded_rows,
        COUNT(1) AS all_rows
    ONE ROW PER MATCH
    PATTERN ({- X -}*)
    DEFINE X AS selected
)
ORDER BY part, match_no";

    let context = ConfidenceContextBuilder::new(1, 1, MrConfigVariant::Default.config())
        .build()
        .await?;
    assert_eq!(
        run_query_lines(&context, QUERY, "metadata COUNT measures equivalence").await?,
        ["1 1 2 2 2 2 2", "1 2 0 0 0 0 0", "1 3 0 0 0 0 0"]
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn define_excluded_is_local_only_at_scalar_level() -> TestResult<()> {
    const DIRECT: &str = "
WITH input(part, ord) AS (
    VALUES (1, 1)
)
SELECT part, match_no, was_excluded
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, LAST(EXCLUDED()) AS was_excluded
    ONE ROW PER MATCH
    PATTERN (A | {- A -})
    DEFINE A AS EXCLUDED()
)";
    const AGGREGATE: &str = "
WITH input(part, ord) AS (
    VALUES (1, 1)
)
SELECT part, match_no, was_excluded
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, LAST(EXCLUDED()) AS was_excluded
    ONE ROW PER MATCH
    PATTERN (A | {- A -})
    DEFINE A AS COUNT(CASE WHEN EXCLUDED() THEN 1 END) = 1
)";
    const NAVIGATION: &str = "
WITH input(part, ord) AS (
    VALUES (1, 1)
)
SELECT part, match_no, was_excluded
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no, LAST(EXCLUDED()) AS was_excluded
    ONE ROW PER MATCH
    PATTERN (A | {- A -})
    DEFINE A AS FIRST(EXCLUDED()) = TRUE
)";

    let context = ConfidenceContextBuilder::new(1, 1, MrConfigVariant::Default.config())
        .build()
        .await?;

    assert_eq!(
        run_query_lines(&context, DIRECT, "direct DEFINE EXCLUDED").await?,
        ["1 1 true"]
    );
    let direct_plan = explain_text(&context, DIRECT, "direct DEFINE EXCLUDED").await?;
    assert_plan_fragments("direct DEFINE EXCLUDED", &direct_plan, &["A: Incremental"]);
    assert!(
        !direct_plan.contains("deferred_evaluator=[stateful]"),
        "direct DEFINE EXCLUDED unexpectedly retained Deferred evaluation:\n{direct_plan}"
    );

    for (name, query) in [
        ("aggregate DEFINE EXCLUDED", AGGREGATE),
        ("navigation DEFINE EXCLUDED", NAVIGATION),
    ] {
        assert_eq!(run_query_lines(&context, query, name).await?, ["1 1 true"]);
        assert_plan_fragments(
            name,
            &explain_text(&context, query, name).await?,
            &["A: Deferred", "deferred_evaluator=[stateful]"],
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_lookahead_respects_offset_partition_and_causal_state() -> TestResult<()>
{
    const OFFSET_THREE: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'B', 10), (1, 2, 'A', 20),
           (1, 3, 'X', 30), (1, 4, 'X', 40)
)
SELECT part, b_ord, a_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord, FIRST(A.ord) AS a_ord
    ONE ROW PER MATCH
    PATTERN (B A)
    DEFINE
        B AS kind = 'B',
        A AS kind = 'A' AND NEXT(B.x, 3, -1) = 40
)
ORDER BY part, b_ord";
    const PARTITION_BOUNDARY: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'B', 10), (1, 2, 'A', 20),
           (2, 1, 'X', 99), (3, 1, 'X', 0)
)
SELECT part, b_ord, a_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord, FIRST(A.ord) AS a_ord
    ONE ROW PER MATCH
    PATTERN (B A)
    DEFINE
        B AS kind = 'B',
        A AS kind = 'A' AND NEXT(B.x, 2, -1) = -1
)
ORDER BY part, b_ord";
    const MIXED_CAUSAL_AND_NEXT: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'B', 10), (1, 2, 'A', 20)
)
SELECT part, b_ord, a_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord, FIRST(A.ord) AS a_ord
    ONE ROW PER MATCH
    AFTER MATCH SKIP TO NEXT ROW
    PATTERN (B A)
    DEFINE
        B AS kind = 'B' AND COUNT(DISTINCT x) = 1,
        A AS kind = 'A' AND NEXT(B.x, 1, -1) = 20
)
ORDER BY part, b_ord";
    const ABSENT_ANCHOR: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'B', 5), (1, 2, 'X', 99)
)
SELECT part, b_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH
    PATTERN (A? B)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B' AND NEXT(A.x, 1, 7) = 7
)
ORDER BY part, b_ord";
    const NULL_TARGET: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'A', 10), (1, 2, 'B', NULL)
)
SELECT part, a_ord, b_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.ord) AS a_ord, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH
    PATTERN (A B)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B' AND NEXT(A.x, 1, 7) IS NULL
)
ORDER BY part, a_ord";
    const REPEATED_VALUE_EXPR: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'A', 10), (1, 2, 'B', 20),
           (1, 3, 'A', 30), (1, 4, 'B', 40)
)
SELECT part, start_ord, end_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.ord) AS start_ord, LAST(B.ord) AS end_ord
    ONE ROW PER MATCH
    PATTERN ((A B)+)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B' AND NEXT(A.x * 2, 1, 0) = x * 2
)
ORDER BY part, start_ord";
    const DECIMAL_DOMAINS: &str = "
WITH input(part, ord, kind, d128, d256) AS (
    VALUES
        (1, 1, 'B', CAST(5 AS DECIMAL(20, 2)), CAST(6 AS DECIMAL(50, 2))),
        (1, 2, 'X', CAST(55 AS DECIMAL(20, 2)), CAST(66 AS DECIMAL(50, 2))),
        (2, 1, 'A', CAST(1 AS DECIMAL(20, 2)), CAST(2 AS DECIMAL(50, 2))),
        (2, 2, 'B', CAST(3 AS DECIMAL(20, 2)), CAST(4 AS DECIMAL(50, 2)))
)
SELECT part, b_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH
    PATTERN (A? B)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B'
             AND NEXT(A.d128, 1, CAST(7 AS DECIMAL(20, 2))) =
                 CASE WHEN part = 1 THEN CAST(7 AS DECIMAL(20, 2))
                      ELSE CAST(3 AS DECIMAL(20, 2)) END
             AND NEXT(A.d256, 1, CAST(9 AS DECIMAL(50, 2))) =
                 CASE WHEN part = 1 THEN CAST(9 AS DECIMAL(50, 2))
                      ELSE CAST(4 AS DECIMAL(50, 2)) END
)
ORDER BY part, b_ord";
    const METADATA_VALUE: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'A', 10), (1, 2, 'B', 11)
)
SELECT part, a_ord, b_ord
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.ord) AS a_ord, FIRST(B.ord) AS b_ord
    ONE ROW PER MATCH
    PATTERN (A B)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B' AND NEXT(A.x + MATCH_NUMBER(), 1, 0) = 12
)
ORDER BY part, a_ord";
    const VOLATILE_VALUE: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'A', 10.0), (1, 2, 'B', 11.0)
)
SELECT part
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.ord) AS a_ord
    ONE ROW PER MATCH
    PATTERN (A B)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B' AND NEXT(A.x + random(), 1, 0.0) > 0.0
)";
    const ROW_DEFAULT: &str = "
WITH input(part, ord, kind, x) AS (
    VALUES (1, 1, 'A', 10), (1, 2, 'B', 11)
)
SELECT part
FROM input
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES FIRST(A.ord) AS a_ord
    ONE ROW PER MATCH
    PATTERN (A B)
    DEFINE
        A AS kind = 'A',
        B AS kind = 'B' AND NEXT(A.x, 1, x) > 0
)";

    let context = ConfidenceContextBuilder::new(
        1,
        1,
        MrConfigVariant::NoManagedAggregates.config(),
    )
    .build()
    .await?;
    let deferred_mixed = run_query_lines(
        &context,
        MIXED_CAUSAL_AND_NEXT,
        "Deferred mixed causal and NEXT",
    )
    .await?;
    let default_context =
        ConfidenceContextBuilder::new(1, 1, MrConfigVariant::Default.config())
            .build()
            .await?;
    let default_mixed = run_query_lines(
        &default_context,
        MIXED_CAUSAL_AND_NEXT,
        "managed mixed causal and NEXT",
    )
    .await?;
    assert_eq!(deferred_mixed, ["1 1 2"]);
    assert_eq!(deferred_mixed, default_mixed);

    for (name, query, expected, physical_offsets) in [
        (
            "NEXT offset",
            OFFSET_THREE,
            &["1 1 2"][..],
            Some("physical_offsets=[__mr_expr_0=NEXT(x, 3, -1)]"),
        ),
        (
            "NEXT partition boundary",
            PARTITION_BOUNDARY,
            &["1 1 2"][..],
            Some("physical_offsets=[__mr_expr_0=NEXT(x, 2, -1)]"),
        ),
        (
            "NEXT absent anchor",
            ABSENT_ANCHOR,
            &["1 1"][..],
            Some("physical_offsets=[__mr_expr_0=NEXT(x, 1, 7)]"),
        ),
        (
            "NEXT preserves target NULL",
            NULL_TARGET,
            &["1 1 2"][..],
            Some("physical_offsets=[__mr_expr_0=NEXT(x, 1, 7)]"),
        ),
        (
            "NEXT repeated value expression",
            REPEATED_VALUE_EXPR,
            &["1 1 4"][..],
            None,
        ),
        (
            "NEXT decimal domains",
            DECIMAL_DOMAINS,
            &["1 1", "2 2"][..],
            Some(
                "physical_offsets=[__mr_expr_0=NEXT(d128, 1, 7.00), __mr_expr_1=NEXT(d256, 1, 9.00)]",
            ),
        ),
    ] {
        let deferred =
            run_query_lines(&context, query, &format!("{name} control")).await?;
        let optimized = run_query_lines(&default_context, query, name).await?;
        assert_eq!(deferred, expected, "{name} control output");
        assert_eq!(optimized, deferred, "{name} optimized output");
        let explain = explain_text(&default_context, query, name).await?;
        assert_plan_fragments(name, &explain, &[": Incremental", "__mr_prev_agg"]);
        if let Some(offsets) = physical_offsets {
            assert_plan_fragments(name, &explain, &[offsets]);
            assert!(!explain.contains("WindowAggExec"), "{name}: {explain}");
        } else {
            assert_plan_fragments(name, &explain, &["BoundedWindowAggExec", "lead("]);
        }
        assert!(
            !explain.contains("deferred_evaluator=[stateful]"),
            "{name} unexpectedly retained Deferred evaluation:\n{explain}"
        );
    }

    assert_eq!(
        run_query_lines(&default_context, METADATA_VALUE, "metadata-valued NEXT").await?,
        ["1 1 2"]
    );
    for (name, query) in [
        ("metadata-valued NEXT", METADATA_VALUE),
        ("volatile-valued NEXT", VOLATILE_VALUE),
    ] {
        assert_plan_fragments(
            name,
            &explain_text(&default_context, query, name).await?,
            &["B: Deferred", "deferred_evaluator=[stateful]"],
        );
    }

    let error = explain_text(&default_context, ROW_DEFAULT, "row-dependent NEXT default")
        .await
        .expect_err("row-dependent NEXT defaults must fail during planning");
    assert!(error.to_string().contains(
        "NEXT default must be a constant expression that simplifies to a literal"
    ));

    Ok(())
}

#[test]
fn bounded_failure_collector_aggregates_context_in_case_order() {
    let mut failures = BoundedFailureCollector::new("collector formatting");

    assert!(!failures.check_eq("row mismatch case_a", &["actual"], &["expected"],));
    let captured =
        failures.capture("query case_b", Err::<(), _>("execution failed\ntimed out"));
    assert!(captured.is_none());
    assert!(
        !failures.check("plan fragments case_c", Err::<(), _>("missing B: Deferred"),)
    );

    let error = failures
        .finish()
        .expect_err("collected failures should produce one error");
    assert_eq!(
        error.to_string(),
        "bounded confidence run `collector formatting` recorded 3 failure(s):\n  1. [row mismatch case_a] values differed\n     actual: [\"actual\"]\n     expected: [\"expected\"]\n  2. [query case_b] execution failed\n     timed out\n  3. [plan fragments case_c] missing B: Deferred"
    );
}

#[test]
fn bounded_failure_collector_accepts_an_empty_run() {
    BoundedFailureCollector::new("empty collector")
        .finish()
        .expect("a collector without failures should succeed");
}

#[test]
fn dense_match_number_validation_keeps_ordered_parse_and_density_failures() {
    let rows = ["z nope", "b 2", "a 3", "short"].map(str::to_string);
    let error = validate_dense_match_numbers(&rows, "metadata_order", 1, 1)
        .expect_err("malformed rows must not suppress valid-group density failures");

    assert_eq!(
        error,
        concat!(
            "case metadata_order row \"z nope\" has non-integer match number \"nope\": invalid digit found in string\n",
            "case metadata_order row \"short\" does not contain match-number column 1\n",
            "case metadata_order has non-dense match numbers for key \"a\": {3}\n",
            "case metadata_order has non-dense match numbers for key \"b\": {2}",
        )
    );
}

#[test]
fn route_fragments_require_a_physical_matcher_line() {
    let explain = concat!(
        "ProjectionExec: D: Deferred, B: Incremental{vm:direct-expr}, lead(\n",
        "  MatchRecognizePatternExec: A: Static",
    );
    for route in [
        "D: Deferred",
        "B: Incremental{vm:direct-expr}",
        ": Incremental",
    ] {
        assert!(validate_plan_fragments("route scope", explain, &[route]).is_err());
    }
    assert_plan_fragments("route scope", explain, &["A: Static", "lead("]);
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_fixed_differential_matrix() -> TestResult<()> {
    let cases = cases();
    for batch_size in std::iter::once(BASELINE_BATCH_SIZE)
        .chain(DIFFERENTIAL_BATCH_SIZES.iter().copied())
    {
        let ctx = setup_context_variant(batch_size, 4, MrConfigVariant::Default).await?;
        for case in &cases {
            let rows = run_query_lines(&ctx, &case.query, case.name).await?;
            assert_eq!(
                rows, case.expected_rows,
                "unexpected rows for case {} at batch size {}",
                case.name, batch_size
            );
            if batch_size == 2 {
                let explain = explain_text(&ctx, &case.query, case.name).await?;
                assert_plan_fragments(case.name, &explain, case.expected_plan_fragments);
            }
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_plan_contract_matrix() -> TestResult<()> {
    let cases = contract_cases();
    let plan_ctx = setup_context_variant(2, 4, MrConfigVariant::Default).await?;

    for case in cases {
        let explain = explain_text(&plan_ctx, case.query, case.name).await?;
        assert_plan_fragments(case.name, &explain, case.expected_plan_fragments);
    }

    assert_static_extraction_diagnostic_plan(cases).await?;
    assert_managed_aggregate_fallback_contract(cases).await?;

    for variant in execution_variants() {
        let ctx = setup_context_variant(
            variant.batch_size,
            variant.target_partitions,
            variant.mr_config,
        )
        .await?;

        for case in cases {
            let expected = sorted_rows(case.expected_rows);
            let label = format!("{} {}", case.name, variant.name);
            let rows = run_query_lines_sorted(&ctx, case.query, &label).await?;
            if rows != expected {
                let explain = explain_text(&ctx, case.query, &label).await?;
                panic!(
                    "contract case {} changed under variant {}\nactual: {:?}\nexpected: {:?}\n{}",
                    case.name, variant.name, rows, expected, explain
                );
            }
        }
    }

    Ok(())
}

async fn assert_static_extraction_diagnostic_plan(
    cases: &[DifferentialCase],
) -> TestResult<()> {
    let case = cases
        .iter()
        .find(|case| {
            case.name == "contract_deferred_classifier_history_static_extraction"
        })
        .expect("static extraction contract case must exist");
    let ctx = setup_context_variant(2, 4, MrConfigVariant::NoStaticExtraction).await?;
    let explain = explain_text(&ctx, case.query, "static extraction disabled").await?;

    assert_plan_fragments(
        "static extraction disabled",
        &explain,
        &["MatchRecognizePatternExec", "B: Deferred"],
    );
    assert!(
        !explain.contains("__mr_static_"),
        "disabled static extraction must not leave generated columns in the plan\n{explain}"
    );

    Ok(())
}

async fn assert_managed_aggregate_fallback_contract(
    cases: &[DifferentialCase],
) -> TestResult<()> {
    let case = cases
        .iter()
        .find(|case| case.name == "contract_accepting_deferred_repeat_rollback")
        .expect("accepting Deferred repeat contract case must exist");
    let nonterminal_case = cases
        .iter()
        .find(|case| {
            case.name == "contract_dedup_loser_with_true_deferred_nonterminal_is_restored"
        })
        .expect("nonterminal dedup contract case must exist");
    let expected = sorted_rows(case.expected_rows);

    for (batch_size, target_partitions) in [(1, 4), (2, 1), (3, 4), (8192, 4)] {
        let label = format!(
            "managed aggregate fallback batch={batch_size} partitions={target_partitions}"
        );
        let ctx = setup_context_variant(
            batch_size,
            target_partitions,
            MrConfigVariant::NoManagedAggregates,
        )
        .await?;
        let rows = run_query_lines_sorted(&ctx, case.query, &label).await?;
        assert_eq!(rows, expected, "{label} changed accepting-repeat output");

        if batch_size == 2 {
            for case in [case, nonterminal_case] {
                let explain = explain_text(&ctx, case.query, case.name).await?;
                assert_plan_fragments(
                    case.name,
                    &explain,
                    &[
                        "MatchRecognizePatternExec",
                        "B: Deferred",
                        "deferred_evaluator=[stateful]",
                    ],
                );
                assert!(
                    !explain.contains("__mr_managed_agg_"),
                    "{}: disabled managed extraction left a placeholder in the plan\n{explain}",
                    case.name
                );
            }
        }
    }

    Ok(())
}

fn contract_cases() -> &'static [DifferentialCase] {
    &[
        DifferentialCase {
            name: "contract_coalesce_managed_sum",
            query: "
SELECT part, match_no FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH PATTERN (A B+ C)
    DEFINE A AS phase = 'A',
           B AS phase = 'B' AND COALESCE(SUM(B.qty), 0) >= 1,
           C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &["1 1", "1 2", "2 1", "2 2"],
            expected_plan_fragments: &[
                "B: Incremental{vm:direct-expr}",
                "@B:Registers[Compact]",
            ],
        },
        DifferentialCase {
            name: "contract_case_untaken_error",
            query: "
SELECT part, match_no FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part ORDER BY ord
    MEASURES MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH PATTERN (A B+ C)
    DEFINE A AS phase = 'A',
           B AS phase = 'B' AND (CASE WHEN SUM(B.qty) < 0 THEN SUM(B.qty) / (qty - qty) ELSE SUM(B.qty) END) >= 1,
           C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &["1 1", "1 2", "2 1", "2 2"],
            expected_plan_fragments: &[
                "B: Incremental{vm:fallback:emission}",
                "@B:Registers[Compact]",
            ],
        },
        DifferentialCase {
            name: "contract_deferred_classifier_history_static_extraction",
            query: "
SELECT part, match_no
FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1,
        C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &["1 1", "1 2", "2 1", "2 2"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Deferred",
                "deferred_evaluator=[stateful]",
                "+static_predicate:and(__mr_static_predicate_and_0=",
            ],
        },
        DifferentialCase {
            name: "contract_partition_next_with_local_classifier",
            query: "
WITH events(part, ord, phase) AS (
    VALUES (1, 1, 'A'), (1, 2, 'B')
)
SELECT part, match_no, start_ord, end_ord
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(B.ord) AS end_ord
    ONE ROW PER MATCH
    PATTERN (A B)
    DEFINE
        A AS NEXT(phase, 1, 'X') = 'B' AND CLASSIFIER() = 'A',
        B AS phase = 'B'
)
ORDER BY part, match_no",
            expected_rows: &["1 1 1 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "A: Static"],
        },
        DifferentialCase {
            name: "contract_deferred_lookahead_child_rebuilds_full_history",
            query: "
WITH events(part, ord, phase) AS (
    VALUES
        (1, 1, 'A'),
        (1, 2, 'B'),
        (1, 3, 'B'),
        (1, 4, 'C')
)
SELECT part, match_no, start_ord, end_ord
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(C.ord) AS end_ord
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B'
             AND COALESCE(PREV(ord, 1), -1) < ord
             AND NEXT(A.ord + MATCH_NUMBER(), 1, 0) = 3
             AND CLASSIFIER() = 'B',
        C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &["1 1 1 4"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        },
        DifferentialCase {
            name: "contract_incremental_managed_placeholder_projection",
            query: "
SELECT part, match_no
FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B'
             AND SUM(B.qty) >= 1
             AND CLASSIFIER() IS NOT NULL,
        C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &["1 1", "1 2", "2 1", "2 2"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental",
                "__mr_managed_agg_0",
            ],
        },
        DifferentialCase {
            name: "contract_accepting_deferred_repeat_rollback",
            query: "
SELECT part, match_no, start_ord, end_ord
FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        LAST(B.ord) AS end_ord
    ONE ROW PER MATCH
    PATTERN (A B+)
    DEFINE
        A AS phase = 'A',
        B AS MIN(B.qty) > FIRST(A.qty)
)
ORDER BY part, match_no",
            expected_rows: &["1 1 1 3", "1 2 5 7", "2 1 1 2", "2 2 4 6"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental",
                "__mr_managed_agg_",
            ],
        },
        DifferentialCase {
            name: "contract_dedup_cancelled_candidate_is_not_restored",
            query: "
SELECT part, match_no
FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    PATTERN ((A | C) B)
    DEFINE
        A AS COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1,
        B AS COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) = 0,
        C AS COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1
)
ORDER BY part, match_no",
            expected_rows: &[],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "A: Deferred",
                "B: Deferred",
                "C: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        },
        DifferentialCase {
            name: "contract_dedup_loser_with_true_deferred_ancestor_is_restored",
            query: "
WITH events(part, ord) AS (
    VALUES (1, 1), (1, 2), (1, 3)
)
SELECT part, match_no, a_line, b_line, g_line
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS a_line,
        LAST(B.ord) AS b_line,
        LAST(G.ord) AS g_line
    ONE ROW PER MATCH
    PATTERN (((C D) | (A B)) G)
    DEFINE
        C AS part = 1 AND ord = 1,
        D AS ord = 2 AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) = 0,
        A AS part = 1 AND ord = 1 AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1,
        B AS ord = 2,
        G AS ord = 3
)
ORDER BY part, match_no",
            expected_rows: &["1 1 1 2 3"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "A: Deferred",
                "D: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        },
        DifferentialCase {
            name: "contract_dedup_loser_with_true_deferred_terminal_is_restored",
            query: "
WITH events(part, ord, a_flag, c_flag) AS (
    VALUES (1, 1, true, true), (1, 2, false, false)
)
SELECT part, match_no, c_line, b_line
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(C.ord) AS c_line,
        LAST(B.ord) AS b_line
    ONE ROW PER MATCH
    PATTERN ((A | C) B)
    DEFINE
        A AS a_flag,
        C AS c_flag,
        B AS ord = 2 AND FIRST(C.ord) = 1
)
ORDER BY part, match_no",
            expected_rows: &["1 1 1 2"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental",
                "__mr_managed_agg_",
            ],
        },
        DifferentialCase {
            name: "contract_dedup_loser_with_true_deferred_nonterminal_is_restored",
            query: "
WITH events(part, ord, a_flag, c_flag) AS (
    VALUES
        (1, 1, true, true),
        (1, 2, false, false),
        (1, 3, false, false)
)
SELECT part, match_no, c_line, d_line
FROM events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(C.ord) AS c_line,
        LAST(D.ord) AS d_line
    ONE ROW PER MATCH
    PATTERN ((A | C) B D)
    DEFINE
        A AS a_flag,
        C AS c_flag,
        B AS ord = 2 AND FIRST(C.ord) = 1,
        D AS ord = 3
)
ORDER BY part, match_no",
            expected_rows: &["1 1 1 3"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental",
                "__mr_managed_agg_",
            ],
        },
        DifferentialCase {
            name: "contract_incremental_filtered_first_b_reject",
            query: "
SELECT part, match_no, start_ord, end_ord
FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B'
             AND SUM(B.qty) FILTER (WHERE B.flag AND B.qty > 2) >= 1
             AND CLASSIFIER() IS NOT NULL,
        C AS phase = 'C'
)
ORDER BY part, match_no",
            expected_rows: &["1 1 5 8", "2 1 1 3", "2 2 4 7"],
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental",
                "__mr_managed_agg_0",
            ],
        },
    ]
}

async fn setup_context_variant(
    batch_size: usize,
    target_partitions: usize,
    mr_config: MrConfigVariant,
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(batch_size, target_partitions, mr_config.config())
        .with_table(ConfidenceTableSetup::new(
            "deferred_diff_events",
            CREATE_EVENTS_TABLE,
            INSERT_EVENTS,
        ))
        .build()
        .await
}

async fn setup_generated_context(
    batch_size: usize,
    table_name: &str,
    events: &[Event],
) -> TestResult<SessionContext> {
    setup_generated_context_variant(
        batch_size,
        4,
        MrConfigVariant::Default,
        table_name,
        events,
    )
    .await
}

async fn setup_generated_context_variant(
    batch_size: usize,
    target_partitions: usize,
    mr_config: MrConfigVariant,
    table_name: &str,
    events: &[Event],
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(batch_size, target_partitions, mr_config.config())
        .with_table(ConfidenceTableSetup::new(
            format!("generated deferred {table_name}"),
            create_generated_table_sql(table_name),
            insert_generated_events_sql(table_name, events),
        ))
        .build()
        .await
}

impl MrConfigVariant {
    fn config(self) -> MatchRecognizeConfig {
        let mut config = MatchRecognizeConfig::default();
        match self {
            Self::Default => {}
            Self::NoStaticExtraction => {
                config.diagnostics.disable_static_extraction = true
            }
            Self::NoVmAgg => config.diagnostics.disable_register_aggregate_backend = true,
            Self::NoManagedAggregates => {
                config.diagnostics.disable_managed_aggregates = true;
            }
        }
        config
    }
}

fn execution_variants() -> &'static [ExecutionVariant] {
    &[
        ExecutionVariant {
            name: "batch_1_partitions_4_default",
            batch_size: 1,
            target_partitions: 4,
            mr_config: MrConfigVariant::Default,
        },
        ExecutionVariant {
            name: "batch_2_partitions_1_default",
            batch_size: 2,
            target_partitions: 1,
            mr_config: MrConfigVariant::Default,
        },
        ExecutionVariant {
            name: "batch_8192_partitions_4_default",
            batch_size: BASELINE_BATCH_SIZE,
            target_partitions: 4,
            mr_config: MrConfigVariant::Default,
        },
        ExecutionVariant {
            name: "batch_1_partitions_4_no_static_extraction",
            batch_size: 1,
            target_partitions: 4,
            mr_config: MrConfigVariant::NoStaticExtraction,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_no_vm_agg",
            batch_size: 2,
            target_partitions: 4,
            mr_config: MrConfigVariant::NoVmAgg,
        },
        ExecutionVariant {
            name: "batch_2_partitions_1_no_managed_aggregates",
            batch_size: 2,
            target_partitions: 1,
            mr_config: MrConfigVariant::NoManagedAggregates,
        },
    ]
}

fn create_generated_table_sql(table_name: &str) -> String {
    format!(
        "
CREATE TABLE {table_name} (
    scenario INT,
    part INT,
    ord INT,
    tie INT,
    phase VARCHAR,
    qty INT,
    bucket INT,
    flag BOOLEAN
)"
    )
}

fn insert_generated_events_sql(table_name: &str, events: &[Event]) -> String {
    assert!(
        !events.is_empty(),
        "generated event table must not be empty"
    );

    let values = events
        .iter()
        .map(|event| {
            let phase = event
                .phase
                .map(|phase| format!("'{phase}'"))
                .unwrap_or_else(|| "NULL".to_string());
            format!(
                "({}, {}, {}, {}, {}, {}, {}, {})",
                event.scenario,
                event.part,
                event.ord,
                event.tie,
                phase,
                event.qty,
                event.bucket,
                if event.flag { "true" } else { "false" }
            )
        })
        .collect::<Vec<_>>()
        .join(",\n    ");

    format!(
        "
INSERT INTO {table_name} VALUES
    {values}"
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_reference_comparisons() -> TestResult<()> {
    let events = reference_events();
    let cases = prepare_reference_cases(REFERENCE_TABLE, &events);
    let baseline_ctx =
        setup_generated_context(BASELINE_BATCH_SIZE, REFERENCE_TABLE, &events).await?;
    let plan_ctx = setup_generated_context(2, REFERENCE_TABLE, &events).await?;

    for (case, query, expected) in &cases {
        let rows = run_query_lines(&baseline_ctx, query, case.name).await?;
        assert_eq!(
            &rows, expected,
            "baseline rows did not match independent reference for case {}",
            case.name
        );
        validate_dense_match_numbers(&rows, case.name, 2, 2)?;

        let explain = explain_text(&plan_ctx, query, case.name).await?;
        assert_plan_fragments(case.name, &explain, case.route.expected_plan_fragments());
    }

    let overlap = ReferenceCase {
        name: "reference_static_overlap_scc",
        pattern: ReferencePattern::ExcludedBOrACPlus,
        route: ReferenceRoute::StaticOverlap,
    };
    let query = reference_query(REFERENCE_TABLE, &overlap);
    let (rows, plan) = run_query_with_plan(&plan_ctx, &query, overlap.name).await?;
    assert_eq!(rows, evaluate_reference_case(&events, &overlap));
    let analyze = DisplayableExecutionPlan::with_metrics(plan.as_ref())
        .indent(true)
        .to_string();
    assert_plan_fragments(
        overlap.name,
        &analyze,
        overlap.route.expected_plan_fragments(),
    );
    assert_eq!(
        matcher_metric(plan.as_ref(), "route.scan.generic"),
        0,
        "{analyze}"
    );
    assert!(
        matcher_metric(plan.as_ref(), "route.scan.specialized") > 0,
        "{analyze}"
    );

    for &batch_size in DIFFERENTIAL_BATCH_SIZES {
        let ctx = setup_generated_context(batch_size, REFERENCE_TABLE, &events).await?;
        for (case, query, expected) in &cases {
            let rows = run_query_lines(&ctx, query, case.name).await?;
            assert_eq!(
                &rows, expected,
                "reference mismatch for case {} at batch size {}",
                case.name, batch_size
            );
            validate_dense_match_numbers(&rows, case.name, 2, 2)?;
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_route_equivalence_matrix() -> TestResult<()> {
    const A_DEFINE: &str =
        "phase = 'A' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1";
    let events = fuzz_events();
    let groups = route_equivalent_groups();
    // Every route guard accepts the generated A/B/C runs, whose quantities are positive.
    let expected = evaluate_reference_case(
        &events,
        &ReferenceCase {
            name: "route_equivalence_reference",
            pattern: ReferencePattern::AbPlusC,
            route: ReferenceRoute::StaticClassifierB,
        },
    );
    let plan_ctx = setup_generated_context(2, FUZZ_TABLE, &events).await?;

    let mut queries = Vec::new();
    for group in groups {
        for variant_query in group.variants {
            let query = metamorphic_query(
                FUZZ_TABLE,
                DefineSet {
                    a: A_DEFINE,
                    b: variant_query.b_define,
                    c: variant_query.c_define,
                },
            );
            let explain = explain_text(&plan_ctx, &query, variant_query.name).await?;
            assert_plan_fragments(
                variant_query.name,
                &explain,
                variant_query.expected_plan_fragments,
            );
            queries.push((group.name, variant_query.name, query));
        }
    }

    for variant in execution_variants() {
        let ctx = setup_generated_context_variant(
            variant.batch_size,
            variant.target_partitions,
            variant.mr_config,
            FUZZ_TABLE,
            &events,
        )
        .await?;
        for (group_name, query_name, query) in &queries {
            let label = format!("{group_name} {query_name} {}", variant.name);
            let rows = run_query_lines(&ctx, query, &label).await?;
            assert_eq!(
                rows, expected,
                "{label} differs from the independent reference"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_generated_edge_corpus() -> TestResult<()> {
    let events = edge_corpus_events();
    let cases = prepare_reference_cases(REFERENCE_TABLE, &events);
    let baseline_ctx =
        setup_generated_context(BASELINE_BATCH_SIZE, REFERENCE_TABLE, &events).await?;
    let plan_ctx = setup_generated_context(2, REFERENCE_TABLE, &events).await?;
    let mut failures = BoundedFailureCollector::new("deferred generated edge corpus");

    for (case, query, expected) in &cases {
        let rows = failures.capture(
            format!("baseline query for case {}", case.name),
            run_query_lines(&baseline_ctx, query, case.name).await,
        );
        if let Some(rows) = rows {
            failures.check_eq(
                format!("independent reference rows for case {}", case.name),
                &rows,
                expected,
            );
            failures.check(
                format!("dense match-number invariant for case {}", case.name),
                validate_dense_match_numbers(&rows, case.name, 2, 2),
            );
        }

        let explain = failures.capture(
            format!("plan query for case {}", case.name),
            explain_text(&plan_ctx, query, case.name).await,
        );
        if let Some(explain) = explain {
            failures.check(
                format!("plan fragments for case {}", case.name),
                validate_plan_fragments(
                    case.name,
                    &explain,
                    case.route.expected_plan_fragments(),
                ),
            );
        }
    }

    for &batch_size in &[1, 2, 3] {
        let ctx = setup_generated_context(batch_size, REFERENCE_TABLE, &events).await?;
        for (case, query, expected) in &cases {
            let label = format!("{} batch_size_{batch_size}", case.name);
            let rows = failures.capture(
                format!("edge corpus query for {label}"),
                run_query_lines(&ctx, query, &label).await,
            );
            if let Some(rows) = rows {
                failures.check_eq(
                    format!("independent reference rows for {label}"),
                    &rows,
                    expected,
                );
                failures.check(
                    format!("dense match-number invariant for {label}"),
                    validate_dense_match_numbers(&rows, &label, 2, 2),
                );
            }
        }
    }

    failures.finish()
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_exhaustive_small_reference_corpus() -> TestResult<()> {
    let events = exhaustive_small_events();
    let cases = prepare_reference_cases(EXHAUSTIVE_TABLE, &events);
    let mut failures =
        BoundedFailureCollector::new("deferred exhaustive small reference corpus");

    for variant in exhaustive_execution_variants() {
        let ctx = setup_generated_context_variant(
            variant.batch_size,
            variant.target_partitions,
            variant.mr_config,
            EXHAUSTIVE_TABLE,
            &events,
        )
        .await?;
        for (case, query, expected) in &cases {
            let label = format!("{} {}", case.name, variant.name);
            let rows = failures.capture(
                format!("exhaustive query for {label}"),
                run_query_lines(&ctx, query, &label).await,
            );
            if let Some(rows) = rows {
                failures.check_eq(
                    format!("independent reference rows for {label}"),
                    &rows,
                    expected,
                );
                failures.check(
                    format!("dense match-number invariant for {label}"),
                    validate_dense_match_numbers(&rows, &label, 2, 2),
                );
            }
        }
    }

    failures.finish()
}

fn prepare_reference_cases(
    table_name: &str,
    events: &[Event],
) -> Vec<(ReferenceCase, String, Vec<String>)> {
    reference_cases()
        .iter()
        .map(|&case| {
            (
                case,
                reference_query(table_name, &case),
                evaluate_reference_case(events, &case),
            )
        })
        .collect()
}

fn exhaustive_execution_variants() -> &'static [ExecutionVariant] {
    &[
        ExecutionVariant {
            name: "exhaustive_batch_1_partitions_1_default",
            batch_size: 1,
            target_partitions: 1,
            mr_config: MrConfigVariant::Default,
        },
        ExecutionVariant {
            name: "exhaustive_batch_2_partitions_4_no_static_extraction",
            batch_size: 2,
            target_partitions: 4,
            mr_config: MrConfigVariant::NoStaticExtraction,
        },
        ExecutionVariant {
            name: "exhaustive_batch_3_partitions_2_no_vm_agg",
            batch_size: 3,
            target_partitions: 2,
            mr_config: MrConfigVariant::NoVmAgg,
        },
        ExecutionVariant {
            name: "exhaustive_batch_2_partitions_1_no_managed_aggregates",
            batch_size: 2,
            target_partitions: 1,
            mr_config: MrConfigVariant::NoManagedAggregates,
        },
    ]
}

fn route_equivalent_groups() -> &'static [RouteEquivalentGroup] {
    &[
        RouteEquivalentGroup {
            name: "current_row_define_forms",
            variants: &[
                RouteVariant {
                    name: "qualified_current_row",
                    b_define: "phase = 'B' AND B.qty >= 1",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &["B: Static"],
                },
                RouteVariant {
                    name: "last_current_row",
                    b_define: "phase = 'B' AND LAST(B.qty) >= 1",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &["B: Static"],
                },
                RouteVariant {
                    name: "unqualified_current_row",
                    b_define: "phase = 'B' AND qty >= 1",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &["B: Static"],
                },
            ],
        },
        RouteEquivalentGroup {
            name: "b_symbol_route_equivalence",
            variants: &[
                RouteVariant {
                    name: "b_static_route",
                    b_define: "phase = 'B'",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
                },
                RouteVariant {
                    name: "b_incremental_route",
                    b_define: "phase = 'B' AND SUM(B.qty) >= 1",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &[
                        "MatchRecognizePatternExec",
                        "B: Incremental",
                    ],
                },
                RouteVariant {
                    name: "b_deferred_route",
                    b_define: "phase = 'B' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &[
                        "MatchRecognizePatternExec",
                        "B: Deferred",
                        "deferred_evaluator=[stateful]",
                    ],
                },
                RouteVariant {
                    name: "b_hybrid_route",
                    b_define: "phase = 'B' AND SUM(A.qty) >= 1",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &[
                        "MatchRecognizePatternExec",
                        "B: Hybrid",
                        "deferred_evaluator=[stateful]",
                    ],
                },
            ],
        },
        RouteEquivalentGroup {
            name: "terminal_symbol_route_equivalence",
            variants: &[
                RouteVariant {
                    name: "terminal_static_route",
                    b_define: "phase = 'B'",
                    c_define: "phase = 'C'",
                    expected_plan_fragments: &["MatchRecognizePatternExec", "C: Static"],
                },
                RouteVariant {
                    name: "terminal_deferred_route",
                    b_define: "phase = 'B'",
                    c_define: "phase = 'C' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                    expected_plan_fragments: &[
                        "MatchRecognizePatternExec",
                        "C: Deferred",
                        "deferred_evaluator=[stateful]",
                    ],
                },
                RouteVariant {
                    name: "terminal_hybrid_route",
                    b_define: "phase = 'B'",
                    c_define: "phase = 'C' AND SUM(A.qty) >= 1",
                    expected_plan_fragments: &[
                        "MatchRecognizePatternExec",
                        "C: Hybrid",
                        "deferred_evaluator=[stateful]",
                    ],
                },
            ],
        },
    ]
}

fn reference_cases() -> &'static [ReferenceCase] {
    &[
        ReferenceCase {
            name: "reference_ab_plus_c_static_classifier",
            pattern: ReferencePattern::AbPlusC,
            route: ReferenceRoute::StaticClassifierB,
        },
        ReferenceCase {
            name: "reference_ab_plus_c_incremental_running_sum",
            pattern: ReferencePattern::AbPlusC,
            route: ReferenceRoute::IncrementalBRunningSum,
        },
        ReferenceCase {
            name: "reference_ab_plus_c_terminal_static_classifier",
            pattern: ReferencePattern::AbPlusC,
            route: ReferenceRoute::StaticClassifierC,
        },
        ReferenceCase {
            name: "reference_ab_plus_c_filtered_incremental",
            pattern: ReferencePattern::AbPlusC,
            route: ReferenceRoute::IncrementalBFilteredSum,
        },
        ReferenceCase {
            name: "reference_ab_plus_c_terminal_incremental",
            pattern: ReferencePattern::AbPlusC,
            route: ReferenceRoute::IncrementalTerminalC,
        },
        ReferenceCase {
            name: "reference_ab_star_c_static_classifier_zero_b",
            pattern: ReferencePattern::AbStarC,
            route: ReferenceRoute::StaticClassifierB,
        },
        ReferenceCase {
            name: "reference_ab_optional_c_incremental_running_sum",
            pattern: ReferencePattern::AbOptionalC,
            route: ReferenceRoute::IncrementalBRunningSum,
        },
        ReferenceCase {
            name: "reference_ab_bounded_c_terminal_incremental",
            pattern: ReferencePattern::AbOneOrTwoC,
            route: ReferenceRoute::IncrementalTerminalC,
        },
    ]
}

fn reference_query(table_name: &str, case: &ReferenceCase) -> String {
    let pattern = match case.pattern {
        ReferencePattern::AbPlusC => "A B+ C",
        ReferencePattern::AbStarC => "A B* C",
        ReferencePattern::AbOptionalC => "A B? C",
        ReferencePattern::AbOneOrTwoC => "A B{1,2} C",
        ReferencePattern::ExcludedBOrACPlus => "({- B -} | A) C+",
    };
    let terminal_measure = match case.pattern {
        ReferencePattern::ExcludedBOrACPlus => "LAST",
        _ => "FIRST",
    };
    let (b_define, c_define) = match case.route {
        ReferenceRoute::StaticClassifierB => {
            ("phase = 'B' AND CLASSIFIER() = 'B'", "phase = 'C'")
        }
        ReferenceRoute::StaticClassifierC => {
            ("phase = 'B'", "phase = 'C' AND CLASSIFIER() = 'C'")
        }
        ReferenceRoute::IncrementalBRunningSum => (
            "phase = 'B' AND SUM(B.qty) >= 1 AND CLASSIFIER() IS NOT NULL",
            "phase = 'C'",
        ),
        ReferenceRoute::IncrementalBFilteredSum => (
            "phase = 'B' AND SUM(B.qty) FILTER (WHERE B.flag) >= 1 AND CLASSIFIER() IS NOT NULL",
            "phase = 'C'",
        ),
        ReferenceRoute::IncrementalTerminalC => (
            "phase = 'B'",
            "phase = 'C' AND SUM(B.qty) >= 1 AND CLASSIFIER() = 'C'",
        ),
        ReferenceRoute::StaticOverlap => ("phase = 'A' AND flag", "phase = 'C'"),
    };

    format!(
        "
SELECT scenario, part, match_no, start_ord, start_tie, end_ord, end_tie, b_rows, b_qty
FROM {table_name}
MATCH_RECOGNIZE (
    PARTITION BY scenario, part
    ORDER BY ord, tie
    MEASURES
        MATCH_NUMBER() AS match_no,
        COALESCE(FIRST(A.ord), FIRST(B.ord)) AS start_ord,
        COALESCE(FIRST(A.tie), FIRST(B.tie)) AS start_tie,
        {terminal_measure}(C.ord) AS end_ord,
        {terminal_measure}(C.tie) AS end_tie,
        COUNT(B.*) AS b_rows,
        CAST(COALESCE(SUM(B.qty), 0) AS BIGINT) AS b_qty
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN ({pattern})
    DEFINE
        A AS phase = 'A',
        B AS {b_define},
        C AS {c_define}
)
ORDER BY scenario, part, match_no"
    )
}

fn evaluate_reference_case(events: &[Event], case: &ReferenceCase) -> Vec<String> {
    let mut partitions: BTreeMap<(i32, i32), Vec<&Event>> = BTreeMap::new();
    for event in events {
        partitions
            .entry((event.scenario, event.part))
            .or_default()
            .push(event);
    }

    let mut output = Vec::new();
    for ((scenario, part), mut rows) in partitions {
        rows.sort_by_key(|event| (event.ord, event.tie));
        let mut idx = 0;
        let mut match_no = 1;

        while idx < rows.len() {
            if rows[idx].phase != Some("A") {
                idx += 1;
                continue;
            }

            let start_ord = rows[idx].ord;
            let start_tie = rows[idx].tie;
            let mut pos = idx + 1;
            let mut b_rows = Vec::new();

            while b_rows.len() < case.pattern.max_b()
                && pos < rows.len()
                && reference_b_accepts(case.route, rows[pos], &b_rows)
            {
                b_rows.push(rows[pos]);
                pos += 1;
            }

            let c_start = pos;
            while (pos == c_start
                || matches!(case.pattern, ReferencePattern::ExcludedBOrACPlus))
                && pos < rows.len()
                && reference_c_accepts(case.route, rows[pos], &b_rows)
            {
                pos += 1;
            }

            if b_rows.len() >= case.pattern.min_b() && pos > c_start {
                let selected_b =
                    matches!(case.route, ReferenceRoute::StaticOverlap) && rows[idx].flag;
                let b_qty = if selected_b {
                    rows[idx].qty
                } else {
                    b_rows.iter().map(|event| event.qty).sum::<i32>()
                };
                let b_count = if selected_b { 1 } else { b_rows.len() };
                let end = rows[pos - 1];
                output.push(format!(
                    "{scenario} {part} {match_no} {start_ord} {start_tie} {} {} {} {b_qty}",
                    end.ord,
                    end.tie,
                    b_count
                ));
                match_no += 1;
                idx = pos;
            } else {
                idx += 1;
            }
        }
    }

    // BTreeMap partition order and increasing match_no already match
    // SQL `ORDER BY scenario, part, match_no`.
    output
}

impl ReferencePattern {
    fn min_b(self) -> usize {
        match self {
            Self::AbPlusC => 1,
            Self::AbStarC | Self::AbOptionalC => 0,
            Self::AbOneOrTwoC => 1,
            Self::ExcludedBOrACPlus => 0,
        }
    }

    fn max_b(self) -> usize {
        match self {
            Self::AbPlusC | Self::AbStarC => usize::MAX,
            Self::AbOptionalC => 1,
            Self::AbOneOrTwoC => 2,
            Self::ExcludedBOrACPlus => 0,
        }
    }
}

fn reference_b_accepts(
    route: ReferenceRoute,
    candidate: &Event,
    accepted_b_rows: &[&Event],
) -> bool {
    match route {
        ReferenceRoute::StaticClassifierB
        | ReferenceRoute::StaticClassifierC
        | ReferenceRoute::IncrementalTerminalC => candidate.phase == Some("B"),
        ReferenceRoute::IncrementalBRunningSum => {
            let running_sum = accepted_b_rows.iter().map(|event| event.qty).sum::<i32>()
                + candidate.qty;
            candidate.phase == Some("B") && running_sum >= 1
        }
        ReferenceRoute::IncrementalBFilteredSum => {
            let running_sum = accepted_b_rows
                .iter()
                .filter(|event| event.flag)
                .map(|event| event.qty)
                .sum::<i32>()
                + if candidate.flag { candidate.qty } else { 0 };
            candidate.phase == Some("B") && running_sum >= 1
        }
        ReferenceRoute::StaticOverlap => candidate.phase == Some("A"),
    }
}

fn reference_c_accepts(
    route: ReferenceRoute,
    candidate: &Event,
    accepted_b_rows: &[&Event],
) -> bool {
    match route {
        ReferenceRoute::StaticClassifierB
        | ReferenceRoute::StaticClassifierC
        | ReferenceRoute::IncrementalBRunningSum
        | ReferenceRoute::IncrementalBFilteredSum
        | ReferenceRoute::StaticOverlap => candidate.phase == Some("C"),
        ReferenceRoute::IncrementalTerminalC => {
            let b_qty = accepted_b_rows.iter().map(|event| event.qty).sum::<i32>();
            candidate.phase == Some("C") && b_qty >= 1
        }
    }
}

fn reference_events() -> Vec<Event> {
    let mut events = Vec::new();

    append_sequence(
        &mut events,
        0,
        1,
        &["A", "C", "C", "X", "A", "B", "C", "A", "B", "B", "C"],
    );
    append_sequence(&mut events, 0, 2, &["X", "A", "B", "B", "C", "A", "C", "B"]);
    append_sequence(
        &mut events,
        1,
        1,
        &["B", "A", "B", "C", "A", "B", "B", "B", "C", "X"],
    );
    append_sequence(
        &mut events,
        1,
        2,
        &["A", "C", "A", "B", "C", "X", "A", "B", "B", "C"],
    );
    append_sequence(&mut events, 2, 1, &["X", "A", "B", "X", "C", "A", "B", "C"]);
    append_sequence(
        &mut events,
        2,
        2,
        &["A", "B", "B", "C", "A", "C", "A", "B", "C"],
    );

    events
}

fn edge_corpus_events() -> Vec<Event> {
    vec![
        edge_event((10, 1, 1, 0), Some("A"), (1, 1), true),
        edge_event((10, 1, 1, 1), Some("B"), (1, 1), false),
        edge_event((10, 1, 2, 0), Some("B"), (2, 2), true),
        edge_event((10, 1, 2, 1), Some("C"), (1, 2), true),
        edge_event((10, 1, 3, 0), None, (5, 3), true),
        edge_event((10, 1, 3, 1), Some("A"), (1, 1), true),
        edge_event((10, 1, 4, 0), Some("B"), (3, 3), true),
        edge_event((10, 1, 4, 1), Some("C"), (1, 3), true),
        edge_event((11, 1, 1, 0), Some("X"), (9, 1), true),
        edge_event((11, 1, 1, 1), Some("A"), (1, 1), true),
        edge_event((11, 1, 2, 0), Some("B"), (4, 1), true),
        edge_event((11, 1, 2, 1), Some("D"), (4, 1), true),
        edge_event((11, 1, 3, 0), Some("C"), (1, 1), true),
        edge_event((12, 2, 1, 0), Some("A"), (1, 2), true),
        edge_event((12, 2, 1, 1), Some("B"), (1, 2), true),
        edge_event((12, 2, 2, 0), Some("B"), (1, 3), true),
        edge_event((12, 2, 2, 1), Some("B"), (1, 4), true),
        edge_event((12, 2, 3, 0), Some("C"), (1, 4), true),
        edge_event((13, 2, 1, 0), None, (1, 1), false),
        edge_event((13, 2, 1, 1), Some("A"), (1, 1), true),
        edge_event((13, 2, 2, 0), Some("C"), (1, 1), true),
        edge_event((13, 2, 2, 1), Some("B"), (1, 1), true),
        edge_event((13, 2, 3, 0), Some("A"), (1, 2), true),
        edge_event((13, 2, 3, 1), Some("B"), (2, 2), true),
        edge_event((13, 2, 4, 0), Some("C"), (1, 2), true),
    ]
}

fn edge_event(
    key: (i32, i32, i32, i32),
    phase: Option<&'static str>,
    values: (i32, i32),
    flag: bool,
) -> Event {
    let (scenario, part, ord, tie) = key;
    let (qty, bucket) = values;
    Event {
        scenario,
        part,
        ord,
        tie,
        phase,
        qty,
        bucket,
        flag,
    }
}

fn exhaustive_small_events() -> Vec<Event> {
    let alphabet = [Some("A"), Some("B"), Some("C"), Some("X"), None];
    let mut events = Vec::new();
    let mut scenario = 1000_i32;

    // Length 3 covers every minimal A/B/C outcome under tiny batches. Separate
    // targeted cases cover length-4 bounded repetitions.
    for len in 1..=3 {
        let sequence_count = alphabet.len().pow(len as u32);
        for mut code in 0..sequence_count {
            for pos in 0..len {
                let phase = alphabet[code % alphabet.len()];
                code /= alphabet.len();
                events.push(Event {
                    scenario,
                    part: 1,
                    ord: pos / 2 + 1,
                    tie: pos % 2,
                    phase,
                    qty: ((scenario + pos) % 7) + 1,
                    bucket: ((scenario + pos) % 5) + 1,
                    flag: (scenario + pos) % 3 != 0,
                });
            }
            scenario += 1;
        }
    }

    events
}

fn append_sequence(
    events: &mut Vec<Event>,
    scenario: i32,
    part: i32,
    phases: &[&'static str],
) {
    for (offset, phase) in phases.iter().enumerate() {
        let ordinal = offset as i32 / 2 + 1;
        let tie = offset as i32 % 2;
        events.push(Event {
            scenario,
            part,
            ord: ordinal,
            tie,
            phase: Some(*phase),
            qty: ((scenario * 3 + part * 5 + ordinal) % 7) + 1,
            bucket: ((scenario + part + ordinal) % 4) + 1,
            flag: (scenario + part + ordinal) % 3 != 0,
        });
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn deferred_seeded_metamorphic_sweep() -> TestResult<()> {
    const FILTER_CONTROL_SCENARIO: i32 = 8;
    let mut events = fuzz_events();
    // Both A rows have positive qty. Only the second A passes the filter,
    // even though its B row has a false flag.
    for (ord, phase, qty, flag) in [
        (1, "A", 5, false),
        (2, "B", 2, true),
        (3, "C", 1, true),
        (4, "A", 5, true),
        (5, "B", 3, false),
        (6, "C", 1, true),
    ] {
        events.push(edge_event(
            (FILTER_CONTROL_SCENARIO, 1, ord, 0),
            Some(phase),
            (qty, 1),
            flag,
        ));
    }
    let cases = metamorphic_cases()
        .iter()
        .map(|&case| {
            (
                case,
                metamorphic_query(FUZZ_TABLE, case.base_define),
                metamorphic_query(FUZZ_TABLE, case.rewritten_define),
            )
        })
        .collect::<Vec<_>>();
    let baseline_ctx =
        setup_generated_context(BASELINE_BATCH_SIZE, FUZZ_TABLE, &events).await?;
    let plan_ctx = setup_generated_context(2, FUZZ_TABLE, &events).await?;
    let mut baselines = HashMap::new();
    let mut failures = BoundedFailureCollector::new("deferred seeded metamorphic sweep");

    for (case, base_query, rewritten_query) in &cases {
        let rewritten_label = format!("{}_rewritten", case.name);
        let base_rows = failures.capture(
            format!("baseline base query for case {}", case.name),
            run_query_lines_sorted(&baseline_ctx, base_query, case.name).await,
        );
        let rewritten_rows = failures.capture(
            format!("baseline rewritten query for case {}", case.name),
            run_query_lines_sorted(&baseline_ctx, rewritten_query, &rewritten_label)
                .await,
        );

        if let (Some(base_rows), Some(rewritten_rows)) = (&base_rows, &rewritten_rows) {
            failures.check_eq(
                format!("baseline metamorphic equivalence for case {}", case.name),
                base_rows,
                rewritten_rows,
            );
        }
        if let Some(base_rows) = &base_rows {
            failures.check(
                format!("dense match-number invariant for case {}", case.name),
                validate_dense_match_numbers(base_rows, case.name, 2, 2),
            );
        }
        if let Some(rewritten_rows) = &rewritten_rows {
            failures.check(
                format!("dense match-number invariant for {rewritten_label}"),
                validate_dense_match_numbers(rewritten_rows, &rewritten_label, 2, 2),
            );
        }
        if let Some(base_rows) = base_rows {
            baselines.insert(case.name, base_rows);
        }

        for (label, query) in [("base", base_query), ("rewritten", rewritten_query)] {
            let plan_label = format!("{} {label}", case.name);
            let explain = failures.capture(
                format!("plan query for {plan_label}"),
                explain_text(&plan_ctx, query, &plan_label).await,
            );
            if let Some(explain) = explain {
                failures.check(
                    format!("plan fragments for {plan_label}"),
                    validate_plan_fragments(
                        &plan_label,
                        &explain,
                        case.expected_plan_fragments,
                    ),
                );
            }
        }
    }

    for &batch_size in DIFFERENTIAL_BATCH_SIZES {
        let ctx = setup_generated_context(batch_size, FUZZ_TABLE, &events).await?;
        for (case, base_query, rewritten_query) in &cases {
            let base_label = format!("{} batch_size_{batch_size}", case.name);
            let rewritten_label =
                format!("{}_rewritten batch_size_{batch_size}", case.name);
            let base_rows = failures.capture(
                format!("metamorphic base query for {base_label}"),
                run_query_lines_sorted(&ctx, base_query, &base_label).await,
            );
            let rewritten_rows = failures.capture(
                format!("metamorphic rewritten query for {rewritten_label}"),
                run_query_lines_sorted(&ctx, rewritten_query, &rewritten_label).await,
            );

            if let Some(base_rows) = &base_rows {
                if let Some(baseline) = baselines.get(case.name) {
                    failures.check_eq(
                        format!("baseline differential rows for {base_label}"),
                        base_rows,
                        baseline,
                    );
                } else {
                    failures.record(
                        format!("baseline differential rows for {base_label}"),
                        "baseline rows were unavailable after an earlier query failure",
                    );
                }
                failures.check(
                    format!("dense match-number invariant for {base_label}"),
                    validate_dense_match_numbers(base_rows, &base_label, 2, 2),
                );
            }
            if let (Some(rewritten_rows), Some(base_rows)) = (&rewritten_rows, &base_rows)
            {
                failures.check_eq(
                    format!("metamorphic rewrite equivalence for {base_label}"),
                    rewritten_rows,
                    base_rows,
                );
            }
            if let Some(rewritten_rows) = &rewritten_rows {
                failures.check(
                    format!("dense match-number invariant for {rewritten_label}"),
                    validate_dense_match_numbers(rewritten_rows, &rewritten_label, 2, 2),
                );
            }
        }
    }

    // The route-equivalence corpus has unfiltered Hybrid sums. Exercise FILTER
    // together with Boolean rewrites and each diagnostic at the same geometry,
    // reusing this seeded corpus instead of another expression generator.
    let (case, base_query, rewritten_query) = cases
        .iter()
        .find(|(case, _, _)| case.name == "metamorphic_filtered_hybrid_cross_symbol_sum")
        .unwrap();
    let baseline = baselines.get(case.name);
    let control_prefix = format!("{FILTER_CONTROL_SCENARIO} ");
    let expected_control = format!("{FILTER_CONTROL_SCENARIO} 1 1 4 0 6 0 1 3");
    for variant in [
        MrConfigVariant::Default,
        MrConfigVariant::NoStaticExtraction,
        MrConfigVariant::NoVmAgg,
        MrConfigVariant::NoManagedAggregates,
    ] {
        let Some(ctx) = failures.capture(
            format!("filtered Hybrid setup/{variant:?}"),
            setup_generated_context_variant(3, 1, variant, FUZZ_TABLE, &events).await,
        ) else {
            continue;
        };
        for (form, query) in [("base", base_query), ("rewritten", rewritten_query)] {
            let label = format!("filtered Hybrid {form}/{variant:?}");
            if let Some(rows) = failures.capture(
                format!("{label} execution"),
                run_query_lines_sorted(&ctx, query, &label).await,
            ) {
                let control_rows = rows
                    .iter()
                    .filter(|row| row.starts_with(&control_prefix))
                    .map(String::as_str)
                    .collect::<Vec<_>>();
                failures.check_eq(
                    format!("{label} literal FILTER control"),
                    control_rows.as_slice(),
                    &[expected_control.as_str()],
                );
                if let Some(baseline) = baseline {
                    failures.check_eq(&label, &rows, baseline);
                }
            }
            if let Some(plan) = failures.capture(
                format!("{label} EXPLAIN"),
                explain_text(&ctx, query, &label).await,
            ) {
                let expected = match variant {
                    MrConfigVariant::NoManagedAggregates => &["B: Deferred"][..],
                    MrConfigVariant::NoVmAgg => &["B: Hybrid", "@A:Accumulator"][..],
                    _ => &["B: Hybrid", "@A:Registers"][..],
                };
                failures.check(&label, validate_plan_fragments(&label, &plan, expected));
                match variant {
                    MrConfigVariant::NoStaticExtraction
                        if plan.contains("__mr_static_") =>
                    {
                        failures.record(
                            &label,
                            format!("static extraction remained enabled\n{plan}"),
                        );
                    }
                    MrConfigVariant::NoManagedAggregates
                        if plan.contains("__mr_managed_agg_") =>
                    {
                        failures.record(
                            &label,
                            format!("managed aggregates remained enabled\n{plan}"),
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    failures.finish()
}

fn metamorphic_cases() -> &'static [MetamorphicCase] {
    &[
        MetamorphicCase {
            name: "metamorphic_deferred_classifier_history",
            base_define: DefineSet {
                a: "phase = 'A'",
                b: "phase = 'B' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                c: "phase = 'C'",
            },
            rewritten_define: DefineSet {
                a: "phase = 'A' AND true",
                b: "(phase = 'B' AND true) AND (COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1 OR false)",
                c: "phase = 'C' AND NOT false",
            },
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        },
        MetamorphicCase {
            name: "metamorphic_hybrid_cross_symbol_sum",
            base_define: DefineSet {
                a: "phase = 'A' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                b: "phase = 'B' AND SUM(A.qty) >= 1",
                c: "phase = 'C'",
            },
            rewritten_define: DefineSet {
                a: "(phase = 'A' AND true) AND (COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1 OR false)",
                b: "phase = 'B' AND (SUM(A.qty) >= 1 AND true)",
                c: "phase = 'C' AND NOT false",
            },
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Hybrid",
                "deferred_evaluator=[stateful]",
            ],
        },
        MetamorphicCase {
            name: "metamorphic_filtered_hybrid_cross_symbol_sum",
            base_define: DefineSet {
                a: "phase = 'A' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                b: "phase = 'B' AND SUM(A.qty) FILTER (WHERE A.flag) >= 1",
                c: "phase = 'C'",
            },
            rewritten_define: DefineSet {
                a: "(phase = 'A' AND NOT false) AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                b: "(phase = 'B' AND true) AND (SUM(A.qty) FILTER (WHERE A.flag) >= 1 AND true)",
                c: "phase = 'C' AND true",
            },
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Hybrid",
                "deferred_evaluator=[stateful]",
            ],
        },
        MetamorphicCase {
            name: "metamorphic_terminal_deferred_classifier_history",
            base_define: DefineSet {
                a: "phase = 'A'",
                b: "phase = 'B'",
                c: "phase = 'C' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
            },
            rewritten_define: DefineSet {
                a: "phase = 'A' AND true",
                b: "phase = 'B' AND NOT false",
                c: "(phase = 'C' AND true) AND (COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1 OR false)",
            },
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "C: Deferred",
                "deferred_evaluator=[stateful]",
            ],
        },
        MetamorphicCase {
            name: "metamorphic_terminal_hybrid_cross_symbol_sum",
            base_define: DefineSet {
                a: "phase = 'A' AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                b: "phase = 'B'",
                c: "phase = 'C' AND SUM(A.qty) >= 1",
            },
            rewritten_define: DefineSet {
                a: "(phase = 'A' AND true) AND COUNT(CASE WHEN CLASSIFIER() IS NOT NULL THEN 1 END) >= 1",
                b: "phase = 'B' AND true",
                c: "(phase = 'C' AND true) AND (SUM(A.qty) >= 1 AND true)",
            },
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "C: Hybrid",
                "deferred_evaluator=[stateful]",
            ],
        },
    ]
}

fn metamorphic_query(table_name: &str, define: DefineSet) -> String {
    format!(
        "
SELECT scenario, part, match_no, start_ord, start_tie, end_ord, end_tie, b_rows, b_qty
FROM {table_name}
MATCH_RECOGNIZE (
    PARTITION BY scenario, part
    ORDER BY ord, tie
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(A.tie) AS start_tie,
        FIRST(C.ord) AS end_ord,
        FIRST(C.tie) AS end_tie,
        COUNT(B.*) AS b_rows,
        CAST(COALESCE(SUM(B.qty), 0) AS BIGINT) AS b_qty
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS {},
        B AS {},
        C AS {}
)
ORDER BY scenario, part, match_no",
        define.a, define.b, define.c
    )
}

fn fuzz_events() -> Vec<Event> {
    let mut rng = DeterministicRng::new(0x05EE_D0A1_1CE5);
    let mut events = Vec::new();

    for scenario in 0..8 {
        for part in 1..=2 {
            let mut ord = 1;
            append_fuzz_noise(&mut events, scenario, part, &mut ord, &mut rng);

            for _ in 0..(2 + rng.usize(3)) {
                append_fuzz_event(
                    &mut events,
                    scenario,
                    part,
                    &mut ord,
                    Some("A"),
                    &mut rng,
                );
                for _ in 0..(1 + rng.usize(3)) {
                    append_fuzz_event(
                        &mut events,
                        scenario,
                        part,
                        &mut ord,
                        Some("B"),
                        &mut rng,
                    );
                }
                append_fuzz_event(
                    &mut events,
                    scenario,
                    part,
                    &mut ord,
                    Some("C"),
                    &mut rng,
                );
                append_fuzz_noise(&mut events, scenario, part, &mut ord, &mut rng);
            }
        }
    }

    events
}

fn append_fuzz_noise(
    events: &mut Vec<Event>,
    scenario: i32,
    part: i32,
    ord: &mut i32,
    rng: &mut DeterministicRng,
) {
    for _ in 0..rng.usize(3) {
        let phase = match rng.usize(4) {
            0 => None,
            1 => Some("X"),
            _ => Some("D"),
        };
        append_fuzz_event(events, scenario, part, ord, phase, rng);
    }
}

fn append_fuzz_event(
    events: &mut Vec<Event>,
    scenario: i32,
    part: i32,
    ord: &mut i32,
    phase: Option<&'static str>,
    rng: &mut DeterministicRng,
) {
    let logical_pos = *ord - 1;
    events.push(Event {
        scenario,
        part,
        ord: logical_pos / 2 + 1,
        tie: logical_pos % 2,
        phase,
        qty: 1 + rng.usize(9) as i32,
        bucket: 1 + rng.usize(5) as i32,
        flag: rng.usize(4) != 0,
    });
    *ord += 1;
}

struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    fn usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next() % upper as u64) as usize
    }
}

fn deferred_events_query(
    from: &str,
    measure: (&str, &str),
    after_skip: &str,
    pattern: &str,
    define: DefineSet,
) -> String {
    let (metric_alias, metric_expr) = measure;
    let DefineSet { a, b, c } = define;
    let skip_clause = if after_skip.is_empty() {
        String::new()
    } else {
        format!("\n    {after_skip}")
    };
    format!(
        "
SELECT part, match_no, start_ord, end_ord, {metric_alias}
FROM {from}
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        {metric_expr} AS {metric_alias}
    ONE ROW PER MATCH{skip_clause}
    PATTERN ({pattern})
    DEFINE
        A AS {a},
        B AS {b},
        C AS {c}
)
ORDER BY part, match_no"
    )
}

fn cases() -> Vec<DifferentialCase<String>> {
    const TABLE: &str = "deferred_diff_events";
    const B_ROWS: (&str, &str) = ("b_rows", "COUNT(B.*)");
    const B_QTY: (&str, &str) = ("b_qty", "SUM(B.qty)");
    let std_query = |measure: (&str, &str), define: DefineSet| {
        deferred_events_query(TABLE, measure, "", "A B+ C", define)
    };

    vec![
        DifferentialCase {
            name: "local_classifier_equality",
            query: std_query(
                B_ROWS,
                DefineSet {
                    b: "phase = 'B' AND CLASSIFIER() = 'B'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 2", "1 2 5 8 2", "2 1 1 3 1", "2 2 4 7 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
        },
        DifferentialCase {
            name: "partition_next_with_local_classifier",
            query: std_query(
                B_ROWS,
                DefineSet {
                    a: "phase = 'A' AND CLASSIFIER() = 'A'",
                    b: "phase = 'B' AND NEXT(phase, 1, 'A') <> 'A'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 2", "1 2 5 8 2", "2 1 1 3 1", "2 2 4 7 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "A: Static"],
        },
        DifferentialCase {
            name: "partition_prev_with_local_classifier",
            query: std_query(
                B_ROWS,
                DefineSet {
                    a: "phase = 'A' AND CLASSIFIER() = 'A'",
                    b: "phase = 'B' AND PREV(B.qty, 1, 0) <= qty",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 2", "1 2 5 8 2", "2 1 1 3 1", "2 2 4 7 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "A: Static"],
        },
        DifferentialCase {
            name: "incremental_sum_with_local_classifier",
            query: std_query(
                B_QTY,
                DefineSet {
                    b: "phase = 'B' AND SUM(B.qty) >= 2 AND CLASSIFIER() IS NOT NULL",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 5", "1 2 5 8 9", "2 1 1 3 3", "2 2 4 7 13"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Incremental"],
        },
        DifferentialCase {
            name: "incremental_filtered_sum_with_local_classifier",
            query: std_query(
                ("b_flag_qty", "SUM(B.qty) FILTER (WHERE B.flag)"),
                DefineSet {
                    b: "phase = 'B' AND SUM(B.qty) FILTER (WHERE B.flag) <= 9 AND CLASSIFIER() IS NOT NULL",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 2", "1 2 5 8 9", "2 1 1 3 3", "2 2 4 7 6"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Incremental"],
        },
        DifferentialCase {
            name: "incremental_distinct_count_with_local_classifier",
            query: format!(
                "
WITH events AS (
    SELECT part, ord, phase,
        CASE WHEN part = 1 AND ord = 3 THEN 1 ELSE bucket END AS bucket
    FROM deferred_diff_events
){}",
                deferred_events_query(
                    "events",
                    ("b_buckets", "COUNT(DISTINCT B.bucket)"),
                    "",
                    "A B+ C",
                    DefineSet {
                        b: "phase = 'B' AND COUNT(DISTINCT B.bucket) <= 1 AND CLASSIFIER() IS NOT NULL",
                        ..DefineSet::BASE
                    },
                )
            ),
            expected_rows: &["1 1 1 4 1", "2 1 1 3 1"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Incremental"],
        },
        DifferentialCase {
            name: "terminal_incremental_sum_with_local_classifier",
            query: std_query(
                B_QTY,
                DefineSet {
                    c: "phase = 'C' AND SUM(B.qty) >= 3 AND CLASSIFIER() = 'C'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 5", "1 2 5 8 9", "2 1 1 3 3", "2 2 4 7 13"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "C: Incremental"],
        },
        DifferentialCase {
            name: "terminal_local_classifier_equality",
            query: std_query(
                B_ROWS,
                DefineSet {
                    c: "phase = 'C' AND CLASSIFIER() = 'C'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 2", "1 2 5 8 2", "2 1 1 3 1", "2 2 4 7 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "C: Static"],
        },
        DifferentialCase {
            name: "local_classifier_rejects_all",
            query: std_query(
                B_ROWS,
                DefineSet {
                    b: "phase = 'B' AND CLASSIFIER() = 'A'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &[],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
        },
        DifferentialCase {
            name: "terminal_incremental_threshold_rejects_most_matches",
            query: std_query(
                B_QTY,
                DefineSet {
                    c: "phase = 'C' AND SUM(B.qty) > 9 AND CLASSIFIER() = 'C'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["2 1 4 7 13"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "C: Incremental"],
        },
        DifferentialCase {
            name: "incremental_b_threshold_rejects_late_growth",
            query: std_query(
                B_QTY,
                DefineSet {
                    b: "phase = 'B' AND SUM(B.qty) <= 9 AND CLASSIFIER() IS NOT NULL",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 5", "1 2 5 8 9", "2 1 1 3 3"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Incremental"],
        },
        DifferentialCase {
            name: "bounded_repeat_local_classifier",
            query: deferred_events_query(
                TABLE,
                B_ROWS,
                "",
                "A B{2} C",
                DefineSet {
                    b: "phase = 'B' AND CLASSIFIER() = 'B'",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &["1 1 1 4 2", "1 2 5 8 2", "2 1 4 7 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
        },
        DifferentialCase {
            name: "all_rows_local_classifier",
            query: "
SELECT part, ord, cls, match_no, seq_no
FROM deferred_diff_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        CLASSIFIER() AS cls,
        MATCH_NUMBER() AS match_no,
        MATCH_SEQUENCE_NUMBER() AS seq_no
    ALL ROWS PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND CLASSIFIER() = 'B',
        C AS phase = 'C'
)
ORDER BY part, match_no, seq_no"
                .to_string(),
            expected_rows: &[
                "1 1 A 1 1",
                "1 2 B 1 2",
                "1 3 B 1 3",
                "1 4 C 1 4",
                "1 5 A 2 1",
                "1 6 B 2 2",
                "1 7 B 2 3",
                "1 8 C 2 4",
                "2 1 A 1 1",
                "2 2 B 1 2",
                "2 3 C 1 3",
                "2 4 A 2 1",
                "2 5 B 2 2",
                "2 6 B 2 3",
                "2 7 C 2 4",
            ],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
        },
        DifferentialCase {
            name: "skip_next_incremental_sum_with_local_classifier",
            query: deferred_events_query(
                TABLE,
                B_QTY,
                "AFTER MATCH SKIP TO NEXT ROW",
                "A B+ C",
                DefineSet {
                    a: "phase IN ('A', 'B')",
                    b: "phase = 'B' AND SUM(B.qty) >= 3 AND CLASSIFIER() IS NOT NULL",
                    ..DefineSet::BASE
                },
            ),
            expected_rows: &[
                "1 1 2 4 3",
                "1 2 5 8 9",
                "1 3 6 8 5",
                "2 1 1 3 3",
                "2 2 4 7 13",
                "2 3 5 7 7",
            ],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Incremental"],
        },
        DifferentialCase {
            name: "global_no_partition_local_classifier",
            query: "
SELECT match_no, start_part, start_ord, end_ord, b_rows
FROM deferred_diff_events
MATCH_RECOGNIZE (
    ORDER BY part, ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.part) AS start_part,
        FIRST(A.ord) AS start_ord,
        FIRST(C.ord) AS end_ord,
        COUNT(B.*) AS b_rows
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS phase = 'B' AND CLASSIFIER() = 'B',
        C AS phase = 'C'
)
ORDER BY match_no"
                .to_string(),
            expected_rows: &["1 1 1 4 2", "2 1 5 8 2", "3 2 1 3 1", "4 2 4 7 2"],
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
        },
    ]
}
