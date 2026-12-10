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

//! Helpers shared by the consolidated end-to-end Rust test suites.

#![allow(dead_code)]

use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::{DataFrame, SessionConfig, SessionContext};
use datafusion_match_recognize::MatchRecognizeConfig;
use datafusion_sqllogictest::convert_batches;
use match_recognize_test_utils::context::setup_datafusion_context_with_session_config;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::{Debug, Display};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;

pub(crate) type TestResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

pub(crate) const QUERY_TIMEOUT: Duration = Duration::from_secs(15);

const CREATE_AGGREGATE_MATRIX_TABLE: &str = "
CREATE TABLE aggregate_matrix_events (
    part INT,
    ord INT,
    phase VARCHAR,
    price INT,
    qty INT,
    bucket INT,
    flag BOOLEAN,
    mask INT,
    dec_amount DECIMAL(18, 2)
)";

const INSERT_AGGREGATE_MATRIX_EVENTS: &str = "
INSERT INTO aggregate_matrix_events VALUES
    (1, 1, 'A', 100, 2, 1, true, 1, 100.00),
    (1, 2, 'B', 104, 3, 1, true, 3, 104.25),
    (1, 3, 'B', 109, 4, 2, false, 2, 109.50),
    (1, 4, 'C', 111, 2, 2, true, 7, 111.75),
    (1, 5, 'A', 98, 1, 1, false, 1, 98.00),
    (1, 6, 'B', 103, 2, 3, true, 4, NULL),
    (1, 7, 'C', 105, 1, 3, true, 6, 105.00),
    (1, 8, 'A', 120, 3, 2, true, 8, 120.00),
    (1, 9, 'B', 124, 2, 2, true, 2, 124.00),
    (1, 10, 'B', 128, 2, 4, false, 1, 128.25),
    (1, 11, 'C', 130, 1, 4, true, 3, 130.50),
    (2, 1, 'A', 90, 2, 1, true, 1, 90.00),
    (2, 2, 'B', 95, 3, 1, true, 5, 95.50),
    (2, 3, 'C', 97, 1, 1, false, 4, 97.00),
    (2, 4, 'A', 110, 4, 2, true, 2, 110.00),
    (2, 5, 'B', 115, 3, 2, false, 1, 115.25),
    (2, 6, 'B', 117, 2, 3, true, 7, 117.75),
    (2, 7, 'C', 119, 1, 3, true, 6, NULL),
    (2, 8, 'A', 105, 1, 3, false, 4, 105.00),
    (2, 9, 'C', 107, 1, 4, true, 2, 107.25),
    (3, 1, 'A', 70, 1, 1, true, 1, 70.00),
    (3, 2, 'B', 72, 1, 1, true, 2, 72.00),
    (3, 3, 'B', NULL, 2, 2, false, 4, NULL),
    (3, 4, 'B', 77, 3, 2, true, 8, 77.50),
    (3, 5, 'C', 80, 1, 2, true, 3, 80.00),
    (3, 6, 'A', 85, 2, 3, false, 1, 85.00),
    (3, 7, 'B', 88, 2, 3, true, 5, 88.25),
    (3, 8, 'C', 91, 1, 4, true, 7, 91.00)
";

/// Collects independent failures across a bounded set of test cases.
///
/// If context creation fails, the suite cannot run. Once a context exists, this
/// collector lets every safe case finish and reports all query and assertion
/// failures together.
pub(crate) struct BoundedFailureCollector {
    scope: String,
    failures: Vec<CollectedFailure>,
}

struct CollectedFailure {
    context: String,
    detail: String,
}

impl BoundedFailureCollector {
    pub(crate) fn new(scope: impl Into<String>) -> Self {
        Self {
            scope: scope.into(),
            failures: Vec::new(),
        }
    }

    /// Captures a fallible case value, recording its error with case context.
    pub(crate) fn capture<T, E>(
        &mut self,
        context: impl Into<String>,
        result: Result<T, E>,
    ) -> Option<T>
    where
        E: Display,
    {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.record(context, error);
                None
            }
        }
    }

    /// Records a validation failure while allowing later cases to run.
    pub(crate) fn check<E>(
        &mut self,
        context: impl Into<String>,
        result: Result<(), E>,
    ) -> bool
    where
        E: Display,
    {
        self.capture(context, result).is_some()
    }

    /// Compares two independently produced values without panicking.
    pub(crate) fn check_eq<T>(
        &mut self,
        context: impl Into<String>,
        actual: &T,
        expected: &T,
    ) -> bool
    where
        T: Debug + PartialEq + ?Sized,
    {
        if actual == expected {
            true
        } else {
            self.record(
                context,
                format!("values differed\nactual: {actual:?}\nexpected: {expected:?}"),
            );
            false
        }
    }

    pub(crate) fn record(&mut self, context: impl Into<String>, detail: impl Display) {
        self.failures.push(CollectedFailure {
            context: context.into(),
            detail: detail.to_string(),
        });
    }

    /// Returns one error containing every collected failure in case order.
    pub(crate) fn finish(self) -> TestResult<()> {
        if self.failures.is_empty() {
            Ok(())
        } else {
            Err(Box::new(std::io::Error::other(self.render())))
        }
    }

    fn render(&self) -> String {
        let mut output = format!(
            "bounded confidence run `{}` recorded {} failure(s):",
            self.scope,
            self.failures.len()
        );

        for (index, failure) in self.failures.iter().enumerate() {
            let mut lines = failure.detail.lines();
            let first_line = lines.next().unwrap_or("<no detail>");
            output.push_str(&format!(
                "\n  {}. [{}] {}",
                index + 1,
                failure.context,
                first_line
            ));
            for line in lines {
                output.push_str(&format!("\n     {line}"));
            }
        }

        output
    }
}

/// One table that a confidence suite asks the shared context to create.
///
/// The helper executes the setup statements; each test binary keeps its table
/// schema and rows beside the cases that use them.
pub(crate) struct ConfidenceTableSetup {
    name: String,
    create_sql: String,
    insert_sql: String,
}

impl ConfidenceTableSetup {
    pub(crate) fn new(
        name: impl Into<String>,
        create_sql: impl Into<String>,
        insert_sql: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            create_sql: create_sql.into(),
            insert_sql: insert_sql.into(),
        }
    }
}

/// Build a consistently configured `MATCH_RECOGNIZE` test context.
///
/// Suites provide only their physical variants and local table definitions;
/// the standard provider, planner, function, and optimizer registration stays
/// in one place.
pub(crate) struct ConfidenceContextBuilder {
    batch_size: usize,
    target_partitions: usize,
    match_recognize_config: MatchRecognizeConfig,
    tables: Vec<ConfidenceTableSetup>,
}

impl ConfidenceContextBuilder {
    pub(crate) fn new(
        batch_size: usize,
        target_partitions: usize,
        match_recognize_config: MatchRecognizeConfig,
    ) -> Self {
        Self {
            batch_size,
            target_partitions,
            match_recognize_config,
            tables: Vec::new(),
        }
    }

    pub(crate) fn with_table(mut self, table: ConfidenceTableSetup) -> Self {
        self.tables.push(table);
        self
    }

    pub(crate) async fn build(self) -> TestResult<SessionContext> {
        let mut session_config = SessionConfig::new()
            .with_batch_size(self.batch_size)
            .with_target_partitions(self.target_partitions);
        session_config
            .options_mut()
            .extensions
            .insert(self.match_recognize_config);

        let context =
            setup_datafusion_context_with_session_config(session_config).await?;
        for table in self.tables {
            run_statement(
                &context,
                &table.create_sql,
                &format!("create {} table", table.name),
            )
            .await?;
            run_statement(
                &context,
                &table.insert_sql,
                &format!("insert {} rows", table.name),
            )
            .await?;
        }
        Ok(context)
    }
}

/// Small batches and partitions shared by the temporal and fixed-binary domains.
pub(crate) async fn domain_context(deferred: bool) -> TestResult<SessionContext> {
    let mut config = MatchRecognizeConfig::default();
    config.diagnostics.disable_managed_aggregates = deferred;
    ConfidenceContextBuilder::new(2, 2, config).build().await
}

pub(crate) async fn run_statement(
    context: &SessionContext,
    sql: &str,
    label: &str,
) -> TestResult<()> {
    let df = timeout(QUERY_TIMEOUT, context.sql(sql))
        .await
        .map_err(|_| {
            test_error(format!(
                "{label} planning timed out after {QUERY_TIMEOUT:?}"
            ))
        })??;
    timeout(QUERY_TIMEOUT, df.collect()).await.map_err(|_| {
        test_error(format!("{label} timed out after {QUERY_TIMEOUT:?}"))
    })??;
    Ok(())
}

pub(crate) async fn run_query_lines(
    context: &SessionContext,
    sql: &str,
    case_name: &str,
) -> TestResult<Vec<String>> {
    run_query_with_plan(context, sql, case_name)
        .await
        .map(|(rows, _)| rows)
}

pub(crate) async fn run_query_lines_sorted(
    context: &SessionContext,
    sql: &str,
    case_name: &str,
) -> TestResult<Vec<String>> {
    let mut rows = run_query_lines(context, sql, case_name).await?;
    rows.sort();
    Ok(rows)
}

/// Check literal ordered output and actual Static evaluation in one execution.
/// Static queries use only the Static evaluator across DEFINE diagnostic settings.
pub(crate) async fn assert_static_query(
    context: &SessionContext,
    sql: &str,
    expected: &[&str],
    label: &str,
) -> TestResult<()> {
    let (rows, plan) = run_query_with_plan(context, sql, label).await?;
    assert_eq!(rows, expected, "{label}");
    let (static_reads, candidate_reads, _) = evaluator_read_counts(&plan)?;
    assert!(static_reads > 0, "{label}: no Static predicate evaluation");
    assert_eq!(
        candidate_reads, 0,
        "{label}: match-aware DEFINE evaluator ran"
    );
    Ok(())
}

/// Checks B's Typed route over A's register state and an independent row oracle.
pub(crate) async fn assert_direct_registers(
    native: &SessionContext,
    deferred: &SessionContext,
    sql: &str,
    expected: &[&str],
    label: &str,
) -> TestResult<()> {
    let (mut rows, plan) = run_query_with_plan(native, sql, label).await?;
    rows.sort();
    assert_eq!(rows, sorted_rows(expected), "{label}");
    assert_eq!(
        rows,
        run_query_lines_sorted(deferred, sql, label).await?,
        "{label}: Deferred differs"
    );
    let plan_text = displayable(plan.as_ref()).indent(true).to_string();
    assert_plan_fragments(
        label,
        &plan_text,
        &["B: Incremental{vm:direct-expr}", "@A:Registers"],
    );
    assert!(
        !match_recognize_line(&plan_text).contains("@A:Accumulator"),
        "{label}: unexpected accumulator\n{plan_text}"
    );
    let (_, _, direct_reads) = evaluator_read_counts(&plan)?;
    assert!(
        direct_reads > 0,
        "{label}: direct evaluator was never selected\n{plan_text}"
    );
    Ok(())
}

/// Checks Physical evaluation and exact results with both cache settings.
pub(crate) async fn assert_physical_cache(
    cached: &SessionContext,
    uncached: &SessionContext,
    sql: &str,
    expected: &[&str],
    plan_fragments: &[&str],
    label: &str,
) -> TestResult<()> {
    let (reference, uncached_plan) = run_query_with_plan(uncached, sql, label).await?;
    assert_eq!(reference, expected, "{label}: uncached result");
    let (rows, plan) = run_query_with_plan(cached, sql, label).await?;
    assert_eq!(rows, reference, "{label}: cached result");

    let plan_text = displayable(plan.as_ref()).indent(true).to_string();
    assert_plan_fragments(label, &plan_text, plan_fragments);
    assert!(
        !match_recognize_line(&plan_text).contains("vm:direct-expr"),
        "{label}: unexpected Typed evaluator\n{plan_text}"
    );
    for (mode, plan) in [("cached", plan), ("uncached", uncached_plan)] {
        let fallback = plan.exists(|node| {
            Ok(node
                .metrics()
                .and_then(|m| m.sum_by_name("route.evaluator.fallback"))
                .is_some_and(|value| value.as_usize() > 0))
        })?;
        assert!(
            fallback,
            "{label}: Physical fallback never ran with {mode} settings"
        );
    }
    Ok(())
}

/// Count Static, candidate-dependent, and direct expression evaluations,
/// independently of the displayed plan route.
pub(crate) fn evaluator_read_counts(
    plan: &Arc<dyn ExecutionPlan>,
) -> TestResult<(usize, usize, usize)> {
    let mut static_reads = 0;
    let mut candidate_reads = 0;
    let mut direct_reads = 0;
    plan.apply(|node| {
        if let Some(metrics) = node.metrics() {
            for metric in metrics.iter() {
                match metric.value().name() {
                    "route.evaluator.static" => static_reads += metric.value().as_usize(),
                    "route.evaluator.direct_expr" => {
                        direct_reads += metric.value().as_usize();
                        candidate_reads += metric.value().as_usize();
                    }
                    name if name.starts_with("route.evaluator.") => {
                        candidate_reads += metric.value().as_usize()
                    }
                    _ => {}
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok((static_reads, candidate_reads, direct_reads))
}

/// Sum each named counter across every operator and partition.
pub(crate) fn plan_metric_counts<const N: usize>(
    plan: &dyn ExecutionPlan,
    names: [&str; N],
) -> [usize; N] {
    let mut counts = [0; N];
    if let Some(metrics) = plan.metrics() {
        for metric in metrics.iter() {
            if let Some(index) =
                names.iter().position(|name| *name == metric.value().name())
            {
                counts[index] += metric.value().as_usize();
            }
        }
    }
    for child in plan.children() {
        for (count, child_count) in counts
            .iter_mut()
            .zip(plan_metric_counts(child.as_ref(), names))
        {
            *count += child_count;
        }
    }
    counts
}

pub(crate) fn find_operator<'a>(
    plan: &'a Arc<dyn ExecutionPlan>,
    name: &str,
) -> Option<&'a Arc<dyn ExecutionPlan>> {
    if plan.name() == name {
        return Some(plan);
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_operator(child, name))
}

/// Read a counter aggregated across partitions of the first matcher in plan order.
pub(crate) fn matcher_metric(plan: &dyn ExecutionPlan, name: &str) -> usize {
    const MATCHER: &str = "MatchRecognizePatternExec";
    let matcher = if plan.name() == MATCHER {
        plan
    } else {
        plan.children()
            .into_iter()
            .find_map(|child| find_operator(child, MATCHER))
            .expect("missing MatchRecognizePatternExec")
            .as_ref()
    };
    matcher
        .metrics()
        .and_then(|metrics| metrics.sum_by_name(name))
        .unwrap_or_else(|| panic!("missing matcher metric {name}"))
        .as_usize()
}

/// Return the plan that actually produced the complete rows, so route assertions
/// do not need to plan or execute the same query again through EXPLAIN.
pub(crate) async fn run_query_with_plan(
    context: &SessionContext,
    sql: &str,
    label: &str,
) -> TestResult<(Vec<String>, Arc<dyn ExecutionPlan>)> {
    let (batches, plan) = timeout(QUERY_TIMEOUT, async {
        collect_dataframe_with_plan(context.sql(sql).await?).await
    })
    .await
    .map_err(|_| test_error(format!("{label}: execution timed out")))??;
    let rows = convert_batches(plan.schema().as_ref(), batches, false)?
        .into_iter()
        .map(|row| row.join(" "))
        .collect();
    Ok((rows, plan))
}

/// Collect typed output while retaining the executed plan for route assertions.
pub(crate) async fn collect_dataframe_with_plan(
    dataframe: DataFrame,
) -> datafusion::common::Result<(Vec<RecordBatch>, Arc<dyn ExecutionPlan>)> {
    let task_context = Arc::new(dataframe.task_ctx());
    let plan = dataframe.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), task_context).await?;
    Ok((batches, plan))
}

pub(crate) async fn explain_text(
    context: &SessionContext,
    sql: &str,
    case_name: &str,
) -> TestResult<String> {
    run_query_lines(context, &format!("EXPLAIN {sql}"), case_name)
        .await
        .map(|rows| rows.join("\n"))
}

async fn aggregate_matrix_context() -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(8192, 4, MatchRecognizeConfig::default())
        .with_table(ConfidenceTableSetup::new(
            "aggregate matrix",
            CREATE_AGGREGATE_MATRIX_TABLE,
            INSERT_AGGREGATE_MATRIX_EVENTS,
        ))
        .build()
        .await
}

// Literal (partition, match number, A start, C end, selected-row count)
// associations from the eight disjoint phase segments above. Match numbers
// restart in each partition and count only accepted complete segments.
pub(crate) const AGGREGATE_NONEMPTY_ROWS: &[&str] = &[
    "1 1 1 4 4",
    "1 2 5 7 3",
    "1 3 8 11 4",
    "2 1 1 3 3",
    "2 2 4 7 4",
    "3 1 1 5 5",
    "3 2 6 8 3",
];
pub(crate) const AGGREGATE_ALL_ROWS: &[&str] = &[
    "1 1 1 4 4",
    "1 2 5 7 3",
    "1 3 8 11 4",
    "2 1 1 3 3",
    "2 2 4 7 4",
    "2 3 8 9 2",
    "3 1 1 5 5",
    "3 2 6 8 3",
];
pub(crate) const AGGREGATE_PAIR_ROWS: &[&str] = &["1 1 1 4 4", "1 2 8 11 4", "2 1 4 7 4"];
pub(crate) const AGGREGATE_OPTIONAL_ROWS: &[&str] =
    &["1 1 5 7 3", "2 1 1 3 3", "2 2 8 9 2", "3 1 6 8 3"];
pub(crate) const AGGREGATE_SINGLE_B_ROWS: &[&str] =
    &["1 1 5 7 3", "2 1 1 3 3", "3 1 6 8 3"];
pub(crate) const AGGREGATE_ONE_TWO_B_ROWS: &[&str] = &[
    "1 1 1 4 4",
    "1 2 5 7 3",
    "1 3 8 11 4",
    "2 1 1 3 3",
    "2 2 4 7 4",
    "3 1 6 8 3",
];

fn aggregate_matrix_query(
    pattern: &str,
    after_skip: &str,
    define_b: &str,
    define_c: &str,
) -> String {
    format!(
        "
SELECT part, match_no, start_ord, end_ord, row_count
    FROM aggregate_matrix_events
    MATCH_RECOGNIZE (
        PARTITION BY part
        ORDER BY ord
        MEASURES
            MATCH_NUMBER() AS match_no,
            FIRST(A.ord) AS start_ord,
            LAST(C.ord) AS end_ord,
            COUNT(*) AS row_count
        ONE ROW PER MATCH
        {after_skip}
        PATTERN ({pattern})
        DEFINE
            A AS phase = 'A',
            B AS {define_b},
            C AS {define_c}
    )
ORDER BY part, match_no"
    )
}

#[derive(Clone, Copy)]
pub(crate) struct PatternShape {
    pub(crate) name: &'static str,
    pub(crate) pattern: &'static str,
    pub(crate) after_skip: &'static str,
}

const fn pattern_shape(
    name: &'static str,
    pattern: &'static str,
    after_skip: &'static str,
) -> PatternShape {
    PatternShape {
        name,
        pattern,
        after_skip,
    }
}

pub(crate) const AGGREGATE_MATRIX_SHAPES: [PatternShape; 6] = [
    pattern_shape("one_or_more", "A B+ C", "AFTER MATCH SKIP TO NEXT ROW"),
    pattern_shape("bounded_one_two", "A B{1,2} C", ""),
    pattern_shape("exact_pair", "A B{2} C", "AFTER MATCH SKIP TO NEXT ROW"),
    pattern_shape("optional", "A B? C", ""),
    pattern_shape("zero_or_more", "A B* C", "AFTER MATCH SKIP TO NEXT ROW"),
    pattern_shape("bounded_one_three", "A B{1,3} C", ""),
];

#[derive(Clone, Copy)]
pub(crate) enum MatrixSkipMode {
    Default,
    Shape,
}

#[derive(Clone, Copy)]
pub(crate) enum DefineClause {
    B(&'static str),
    C(&'static str),
    BStep(fn(i64) -> String),
    CStep(fn(i64) -> String),
}

impl DefineClause {
    fn definitions(self, shape_index: usize) -> (String, String) {
        let step = i64::try_from(shape_index).expect("pattern shape index fits i64");
        let (b_extra, c_extra) = match self {
            Self::B(clause) => (Some(clause.to_string()), None),
            Self::C(clause) => (None, Some(clause.to_string())),
            Self::BStep(clause) => (Some(clause(step)), None),
            Self::CStep(clause) => (None, Some(clause(step))),
        };
        let render = |phase, extra: Option<String>| match extra {
            Some(clause) => format!("phase = '{phase}' AND {clause}"),
            None => format!("phase = '{phase}'"),
        };
        (render('B', b_extra), render('C', c_extra))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AggregateMatrixFamily {
    pub(crate) name: &'static str,
    pub(crate) define: DefineClause,
    pub(crate) cases: &'static [(usize, &'static [&'static str])],
    pub(crate) evaluator: &'static str,
    pub(crate) backend: &'static str,
}

impl AggregateMatrixFamily {
    pub(crate) const fn new(
        name: &'static str,
        define: DefineClause,
        cases: &'static [(usize, &'static [&'static str])],
        evaluator: &'static str,
        backend: &'static str,
    ) -> Self {
        Self {
            name,
            define,
            cases,
            evaluator,
            backend,
        }
    }
}

pub(crate) async fn run_aggregate_matrix(
    suite_name: &str,
    skip_mode: MatrixSkipMode,
    families: &[AggregateMatrixFamily],
) -> TestResult<()> {
    let ctx = aggregate_matrix_context().await?;
    let mut failures = Vec::new();

    for family in families {
        for &(shape_index, expected) in family.cases {
            let shape = AGGREGATE_MATRIX_SHAPES[shape_index];
            let case_name = format!("{}__{}", family.name, shape.name);
            let (define_b, define_c) = family.define.definitions(shape_index);
            let after_skip = match skip_mode {
                MatrixSkipMode::Default => "",
                MatrixSkipMode::Shape => shape.after_skip,
            };
            let query =
                aggregate_matrix_query(shape.pattern, after_skip, &define_b, &define_c);
            let (rows, plan) = run_query_with_plan(&ctx, &query, &case_name).await?;
            if rows != expected {
                failures.push(format!(
                    "{case_name}: output {rows:?}, expected {expected:?}"
                ));
            }
            let explain = displayable(plan.as_ref()).indent(true).to_string();
            let (_, candidate_reads, direct_reads) = evaluator_read_counts(&plan)?;
            assert!(
                candidate_reads > 0,
                "{case_name}: candidate-dependent evaluator never ran"
            );
            if family.evaluator.contains("vm:direct-expr") {
                assert!(
                    direct_reads > 0,
                    "{case_name}: planned direct evaluator was never selected"
                );
            }
            let matcher = match_recognize_line(&explain);
            if !matcher.contains(family.evaluator) {
                failures.push(format!(
                    "{case_name}: missing evaluator {:?} in {matcher}",
                    family.evaluator
                ));
            }
            if family.backend == "@B:Registers" && matcher.contains("@B:Accumulator") {
                failures.push(format!(
                    "{case_name}: unexpected accumulator backend for B in {matcher}"
                ));
            }
            if !matcher.contains(family.backend) {
                failures.push(format!(
                    "{case_name}: missing backend {:?} in {matcher}",
                    family.backend
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{suite_name} failures:\n{}",
        failures.join("\n")
    );
    Ok(())
}

pub(crate) fn match_recognize_line(explain: &str) -> &str {
    explain
        .lines()
        .find(|line| line.contains("MatchRecognizePatternExec"))
        .expect("missing MatchRecognizePatternExec in plan")
}

pub(crate) fn assert_plan_fragments(case_name: &str, explain: &str, fragments: &[&str]) {
    validate_plan_fragments(case_name, explain, fragments)
        .unwrap_or_else(|message| panic!("{message}"));
}

pub(crate) fn validate_plan_fragments(
    case_name: &str,
    explain: &str,
    fragments: &[&str],
) -> Result<(), String> {
    let pattern_exec_lines = explain
        .lines()
        .filter(|line| line.contains("MatchRecognizePatternExec"))
        .collect::<Vec<_>>();
    let mut missing = Vec::new();

    for fragment in fragments {
        let found = if is_symbol_route_fragment(fragment) {
            pattern_exec_lines
                .iter()
                .any(|line| line.contains(fragment))
        } else {
            explain.contains(fragment)
        };

        if !found {
            missing.push(*fragment);
        }
    }

    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "case {case_name} physical plan did not contain fragments {missing:?}\n{explain}"
        ))
    }
}

fn is_symbol_route_fragment(fragment: &str) -> bool {
    let Some((_, route)) = fragment.split_once(": ") else {
        return false;
    };
    matches!(
        route.split('{').next(),
        Some("Static" | "Incremental" | "Deferred" | "Hybrid")
    )
}

/// Groups strict integer match numbers, retaining row errors in input order.
/// Valid rows remain available even when other rows fail to parse.
fn collect_match_numbers(
    rows: &[String],
    case_name: &str,
    key_columns: usize,
    match_number_column: usize,
) -> (BTreeMap<String, BTreeSet<i64>>, Vec<String>) {
    let mut by_key = BTreeMap::<String, BTreeSet<i64>>::new();
    let mut failures = Vec::new();

    for row in rows {
        let fields = row.split_whitespace().collect::<Vec<_>>();
        if fields.len() <= match_number_column {
            failures.push(format!(
                "case {case_name} row {row:?} does not contain match-number column {match_number_column}"
            ));
            continue;
        }
        let key = fields
            .iter()
            .take(key_columns)
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        match fields[match_number_column].parse::<i64>() {
            Ok(match_no) => {
                by_key.entry(key).or_default().insert(match_no);
            }
            Err(error) => failures.push(format!(
                "case {case_name} row {row:?} has non-integer match number {:?}: {error}",
                fields[match_number_column]
            )),
        }
    }

    (by_key, failures)
}

/// Reports row errors first, then the first density failure per key in key order.
pub(crate) fn validate_dense_match_numbers(
    rows: &[String],
    case_name: &str,
    key_columns: usize,
    match_number_column: usize,
) -> Result<(), String> {
    let (by_key, mut failures) =
        collect_match_numbers(rows, case_name, key_columns, match_number_column);

    for (key, match_numbers) in by_key {
        for (expected, actual) in (1_i64..).zip(match_numbers.iter().copied()) {
            if actual != expected {
                failures.push(format!(
                    "case {case_name} has non-dense match numbers for key {key:?}: {match_numbers:?}"
                ));
                break;
            }
        }
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

pub(crate) fn sorted_rows(rows: &[&str]) -> Vec<String> {
    let mut rows = rows.iter().map(|row| row.to_string()).collect::<Vec<_>>();
    rows.sort();
    rows
}

pub(crate) fn test_error(message: String) -> Box<dyn Error + Send + Sync> {
    Box::new(std::io::Error::new(std::io::ErrorKind::TimedOut, message))
}
