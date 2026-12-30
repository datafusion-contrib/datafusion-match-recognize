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

//! Runs SQL source snapshot tests for `MATCH_RECOGNIZE`.
//!
//! The `.srt` engine:
//! 1. Discovers SQL source snapshot files.
//! 2. Extracts the SQL from each case.
//! 3. Converts the `MATCH_RECOGNIZE` syntax to the SQL adapter's source model.
//! 4. Compares the rendered model with the expected output.
//!
//! This module is used by the unified SQL test runner. Include
//! wrappers and `CASE_ID` markers reuse the shared parsers in
//! `crate::engines::test_cases`.

use crate::engines::TestCaseRoots;
use crate::engines::common::{FileExecutionResult, TestFile, discover_test_files};
use crate::engines::suite::{SOURCE_SNAPSHOT_TEST_SUITE, run_test_suite};
use crate::engines::test_cases::{
    SourceSnapshotCase, parse_source_snapshot_content, resolve_test_includes,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result, TableReference};
use datafusion::config::ConfigOptions;
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::planner::ContextProvider;
use datafusion::logical_expr::{
    AggregateUDF, HigherOrderUDF, ScalarUDF, TableSource, WindowUDF,
};
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::{
    Select, SetExpr, Statement, TableFactor, TableWithJoins,
};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser as SQLParser;
use datafusion_match_recognize::advanced::register_state;
use datafusion_match_recognize::test_support::{
    build_parsed_match_clause, render_parsed_match_clause,
};
use datafusion_sql_testing::slt::TestStats;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Run all source snapshot files through the shared test_case runner.
pub async fn run_tests(
    options: &super::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    // Enable logging
    env_logger::try_init().ok();

    let test_files = discover_test_files(
        roots.test_root(),
        options,
        SOURCE_SNAPSHOT_TEST_SUITE.extensions,
    )?;
    let complete = options.complete;
    let run_file = move |test_file: TestFile, _, _| async move {
        let path = test_file.path.clone();
        match run_snapshot_test(&test_file, complete) {
            Ok(success) => Ok(FileExecutionResult {
                path,
                success,
                errors: 0,
                failures: Vec::new(),
            }),
            Err(error) => Ok(FileExecutionResult {
                path,
                success: 0,
                errors: 1,
                failures: vec![error.to_string()],
            }),
        }
    };

    run_test_suite(
        SOURCE_SNAPSHOT_TEST_SUITE,
        options,
        roots,
        test_files,
        run_file,
    )
    .await
}

#[derive(Debug, Clone)]
struct SnapshotUnit {
    path: PathBuf,
    snapshot: SourceSnapshotCase,
}

#[derive(Debug, Clone)]
struct CompletedSnapshotUnit {
    case_id: Option<String>,
    header_lines: Vec<String>,
    output_body: String,
}

/// Run a single snapshot test
fn run_snapshot_test(snapshot: &TestFile, complete: bool) -> Result<usize> {
    let snapshot_units = load_snapshot_units(&snapshot.path)?;
    let num_tests = snapshot_units.len();

    if !complete {
        for snapshot_unit in snapshot_units {
            run_snapshot_unit(&snapshot_unit.snapshot, complete)?;
        }
        return Ok(num_tests);
    }

    let mut completed_by_path: BTreeMap<PathBuf, Vec<CompletedSnapshotUnit>> =
        BTreeMap::new();
    let mut path_order: Vec<PathBuf> = Vec::new();

    for snapshot_unit in snapshot_units {
        let output_body = run_snapshot_unit(&snapshot_unit.snapshot, complete)?
            .ok_or_else(|| {
                datafusion::common::DataFusionError::Plan(
                    "Expected completed source snapshot output in --complete mode"
                        .to_string(),
                )
            })?;

        if !completed_by_path.contains_key(&snapshot_unit.path) {
            path_order.push(snapshot_unit.path.clone());
        }

        completed_by_path
            .entry(snapshot_unit.path.clone())
            .or_default()
            .push(CompletedSnapshotUnit {
                case_id: snapshot_unit.snapshot.case_id,
                header_lines: snapshot_unit.snapshot.header_lines,
                output_body,
            });
    }

    for path in path_order {
        let units = completed_by_path.remove(&path).ok_or_else(|| {
            datafusion::common::DataFusionError::Plan(format!(
                "Internal error: missing completed units for '{}'",
                path.display()
            ))
        })?;

        let rendered = render_completed_snapshot(&units);
        fs::write(&path, rendered).map_err(|e| {
            datafusion::common::DataFusionError::Plan(format!(
                "Failed to write snapshot '{}': {}",
                path.display(),
                e
            ))
        })?;
    }

    Ok(num_tests)
}

fn run_snapshot_unit(
    snapshot: &SourceSnapshotCase,
    complete: bool,
) -> Result<Option<String>> {
    let expected_error = snapshot.expectation.error_contains();
    let sql = &snapshot.sql;

    // Parse and adapt to a SQL-source spec snapshot.
    let planner_context = MockPlannerContext::new();
    let table_factor = parse_match_recognize(sql)?;

    let source_result = build_parsed_match_clause(&planner_context, &table_factor);

    let result = match source_result {
        Err(e) if complete => return Ok(Some(format!("{sql}\n----\nERROR: {e}\n"))),
        Err(e) if expected_error.is_some() => {
            let error_msg = e.to_string();
            let expected_err_pattern = expected_error.expect("checked is_some");
            if !error_msg.contains(expected_err_pattern) {
                return Err(datafusion::common::DataFusionError::Plan(format!(
                    "Error message mismatch\n\nExpected error containing: {expected_err_pattern}\n\nActual error: {error_msg}"
                )));
            }
            return Ok(None);
        }
        Err(e) => return Err(e),
        Ok(_) if expected_error.is_some() && !complete => {
            let expected_err_pattern = expected_error.expect("checked is_some");
            return Err(datafusion::common::DataFusionError::Plan(format!(
                "Expected source adaptation to fail with error containing '{expected_err_pattern}', but it succeeded"
            )));
        }
        Ok(result) => result,
    };

    let actual_source = render_parsed_match_clause(&result);
    if complete {
        return Ok(Some(format!("{sql}\n----\n{actual_source}\n")));
    }
    let expected_source = snapshot.expectation.render();
    if actual_source != expected_source {
        return Err(datafusion::common::DataFusionError::Plan(format!(
            "Snapshot mismatch\n\nExpected source_spec:\n{expected_source}\n\nActual source_spec:\n{actual_source}"
        )));
    }
    Ok(None)
}

fn render_completed_snapshot(units: &[CompletedSnapshotUnit]) -> String {
    if units.is_empty() {
        return String::new();
    }

    if units.len() == 1 && units[0].case_id.is_none() && units[0].header_lines.is_empty()
    {
        return units[0].output_body.clone();
    }

    let mut rendered = String::new();
    for (idx, unit) in units.iter().enumerate() {
        if let Some(case_id) = &unit.case_id {
            rendered.push_str("# CASE_ID: ");
            rendered.push_str(case_id);
            rendered.push('\n');
        }
        for header_line in &unit.header_lines {
            rendered.push_str(header_line);
            rendered.push('\n');
        }

        rendered.push_str(unit.output_body.trim_end());
        rendered.push('\n');

        if idx + 1 < units.len() {
            rendered.push('\n');
        }
    }

    rendered
}

fn load_snapshot_units(snapshot_path: &Path) -> Result<Vec<SnapshotUnit>> {
    let resolved = resolve_test_includes(snapshot_path)
        .map_err(|e| datafusion::common::DataFusionError::Plan(e.to_string()))?;

    let mut snapshot_units = Vec::new();
    for leaf_file in resolved.leaf_files {
        let parsed =
            parse_source_snapshot_content(&leaf_file.path, &leaf_file.content)
                .map_err(|e| datafusion::common::DataFusionError::Plan(e.to_string()))?;
        snapshot_units.extend(parsed.cases.into_iter().map(|snapshot| SnapshotUnit {
            path: leaf_file.path.clone(),
            snapshot,
        }));
    }

    Ok(snapshot_units)
}

/// Minimal planner context used by source snapshot tests.
#[derive(Debug)]
struct MockPlannerContext {
    state: SessionState,
}

impl MockPlannerContext {
    fn new() -> Self {
        let ctx = SessionContext::new();
        let mut state = ctx.state();
        // Register MR-specific functions so the source adapter can identify them.
        register_state(&mut state).expect("Failed to register MR functions");
        Self { state }
    }
}

impl ContextProvider for MockPlannerContext {
    fn get_table_source(&self, name: TableReference) -> Result<Arc<dyn TableSource>> {
        Err(DataFusionError::NotImplemented(format!(
            "source-snapshot mock planner cannot resolve table source '{name}'"
        )))
    }

    fn get_function_meta(&self, name: &str) -> Option<Arc<ScalarUDF>> {
        self.state.scalar_functions().get(name).cloned()
    }

    fn get_aggregate_meta(&self, name: &str) -> Option<Arc<AggregateUDF>> {
        self.state.aggregate_functions().get(name).cloned()
    }

    fn get_window_meta(&self, name: &str) -> Option<Arc<WindowUDF>> {
        self.state.window_functions().get(name).cloned()
    }

    fn get_higher_order_meta(&self, name: &str) -> Option<Arc<HigherOrderUDF>> {
        self.state.higher_order_functions().get(name).cloned()
    }

    fn get_variable_type(&self, _var_names: &[String]) -> Option<DataType> {
        None
    }

    fn options(&self) -> &ConfigOptions {
        self.state.config_options()
    }

    fn udf_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn udaf_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn udwf_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn higher_order_function_names(&self) -> Vec<String> {
        self.state
            .higher_order_functions()
            .keys()
            .cloned()
            .collect()
    }
}

/// Parse one statement and return its `MATCH_RECOGNIZE` table factor.
fn parse_match_recognize(sql: &str) -> Result<TableFactor> {
    let dialect = GenericDialect {};
    let statements = SQLParser::parse_sql(&dialect, sql)
        .map_err(|e| datafusion::common::DataFusionError::SQL(Box::new(e), None))?;

    if statements.len() != 1 {
        return Err(datafusion::common::DataFusionError::Plan(
            "Expected exactly one SQL statement".to_string(),
        ));
    }

    let table_factor = extract_table_factor(&statements[0])?;

    if matches!(table_factor, TableFactor::MatchRecognize { .. }) {
        Ok(table_factor)
    } else {
        Err(datafusion::common::DataFusionError::Plan(
            "Expected MATCH_RECOGNIZE table factor".to_string(),
        ))
    }
}

/// Extract TableFactor from a SELECT statement
fn extract_table_factor(statement: &Statement) -> Result<TableFactor> {
    match statement {
        Statement::Query(query) => match query.body.as_ref() {
            SetExpr::Select(select) => {
                let select: &Select = select;
                if select.from.is_empty() {
                    return Err(datafusion::common::DataFusionError::Plan(
                        "No FROM clause found".to_string(),
                    ));
                }
                let table_with_joins: &TableWithJoins = &select.from[0];
                Ok(table_with_joins.relation.clone())
            }
            _ => Err(datafusion::common::DataFusionError::Plan(
                "Expected SELECT statement".to_string(),
            )),
        },
        _ => Err(datafusion::common::DataFusionError::Plan(
            "Expected Query statement".to_string(),
        )),
    }
}

// Command options are defined by the parent engine module.

#[cfg(test)]
mod tests;
