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

//! Standalone runner for `.srt` SQL-adapter source snapshots.
//!
//! Run with:
//! `cargo test -p match-recognize-testing-e2e --test source_snapshots`
//!
//! Set `UPDATE_SNAPSHOTS=1` to update `.srt` expectations in place.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result, TableReference};
use datafusion::config::ConfigOptions;
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::planner::ContextProvider;
use datafusion::logical_expr::{
    AggregateUDF, HigherOrderUDF, ScalarUDF, TableSource, WindowUDF,
};
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::{SetExpr, Statement, TableFactor};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser as SQLParser;
use datafusion_match_recognize::advanced::register_state;
use datafusion_match_recognize::test_support::{
    build_parsed_match_clause, render_parsed_match_clause,
};
use match_recognize_test_utils::engines::test_cases::parse_case_id;

struct SnapshotCase {
    case_id: Option<String>,
    header_lines: Vec<String>,
    sql: String,
    expected_error: Option<String>,
    expected_output: String,
}

struct MockPlannerContext {
    state: SessionState,
}

impl MockPlannerContext {
    fn new() -> Self {
        let ctx = SessionContext::new();
        let mut state = ctx.state();
        register_state(&mut state).expect("register MR functions");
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

fn collect_srt_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_srt_files(&path, out)?;
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("srt") {
            out.push(path);
        }
    }
    Ok(())
}

fn parse_srt_file(path: &Path, content: &str) -> Result<Vec<SnapshotCase>> {
    let lines: Vec<String> = content.lines().map(str::to_string).collect();
    let positions: Vec<(usize, String)> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, line)| parse_case_id(line).map(|id| (idx, id)))
        .collect();

    if positions.is_empty() {
        return Ok(vec![parse_srt_case(path, None, &lines)?]);
    }
    if lines[..positions[0].0]
        .iter()
        .any(|line| !line.trim().is_empty())
    {
        return Err(DataFusionError::Plan(format!(
            "Invalid source snapshot '{}': content before the first CASE_ID",
            path.display()
        )));
    }

    positions
        .iter()
        .enumerate()
        .map(|(i, (start, id))| {
            let end = positions.get(i + 1).map_or(lines.len(), |(idx, _)| *idx);
            parse_srt_case(path, Some(id.clone()), &lines[(start + 1)..end])
        })
        .collect()
}

fn parse_srt_case(
    path: &Path,
    case_id: Option<String>,
    lines: &[String],
) -> Result<SnapshotCase> {
    let label = case_id.as_deref().unwrap_or("<unnamed>");
    let sep = lines
        .iter()
        .position(|line| line.trim() == "----")
        .ok_or_else(|| {
            DataFusionError::Plan(format!(
                "Invalid source snapshot '{}' [{label}]: missing '----' separator",
                path.display()
            ))
        })?;
    let head = &lines[..sep];
    let sql_start = head
        .iter()
        .position(|line| {
            let trimmed = line.trim();
            !trimmed.is_empty() && !trimmed.starts_with('#')
        })
        .ok_or_else(|| {
            DataFusionError::Plan(format!(
                "Invalid source snapshot '{}' [{label}]: missing SQL input",
                path.display()
            ))
        })?;
    let header_lines = head[..sql_start].to_vec();
    let sql = head[sql_start..].join("\n").trim().to_string();
    let expected = lines[(sep + 1)..].join("\n").trim().to_string();

    let (expected_error, expected_output) = if let Some(msg) = expected
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("ERROR:"))
    {
        let msg = msg.trim();
        if msg.is_empty() {
            return Err(DataFusionError::Plan(format!(
                "Invalid source snapshot '{}' [{label}]: ERROR: requires nonempty diagnostic",
                path.display()
            )));
        }
        (Some(msg.to_string()), expected)
    } else {
        (None, expected)
    };

    Ok(SnapshotCase {
        case_id,
        header_lines,
        sql,
        expected_error,
        expected_output,
    })
}

fn parse_match_recognize(sql: &str) -> Result<TableFactor> {
    let statements = SQLParser::parse_sql(&GenericDialect {}, sql)
        .map_err(|e| DataFusionError::SQL(Box::new(e), None))?;
    if statements.len() != 1 {
        return Err(DataFusionError::Plan(
            "Expected exactly one SQL statement".to_string(),
        ));
    }
    let Statement::Query(query) = &statements[0] else {
        return Err(DataFusionError::Plan(
            "Expected Query statement".to_string(),
        ));
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Err(DataFusionError::Plan(
            "Expected SELECT statement".to_string(),
        ));
    };
    let Some(first) = select.from.first() else {
        return Err(DataFusionError::Plan("No FROM clause found".to_string()));
    };
    if matches!(first.relation, TableFactor::MatchRecognize { .. }) {
        Ok(first.relation.clone())
    } else {
        Err(DataFusionError::Plan(
            "Expected MATCH_RECOGNIZE table factor".to_string(),
        ))
    }
}

fn run_srt_file(ctx: &MockPlannerContext, path: &Path, update: bool) -> Result<usize> {
    let content = fs::read_to_string(path)?;
    let cases = parse_srt_file(path, &content)?;
    let mut rendered_cases = Vec::with_capacity(cases.len());

    for case in &cases {
        let label = case.case_id.as_deref().unwrap_or("<unnamed>");
        let table_factor = parse_match_recognize(&case.sql)?;
        let adapted = build_parsed_match_clause(ctx, &table_factor);
        match adapted {
            Err(err) if update => {
                rendered_cases.push(format!("{}\n----\nERROR: {err}", case.sql));
            }
            Err(err) => {
                let actual = err.to_string();
                let Some(expected) = case.expected_error.as_deref() else {
                    return Err(DataFusionError::Plan(format!(
                        "{} [{label}]: unexpected error: {actual}",
                        path.display()
                    )));
                };
                if !actual.contains(expected) {
                    return Err(DataFusionError::Plan(format!(
                        "{} [{label}]: error mismatch\nExpected substring: {expected}\nActual: {actual}",
                        path.display()
                    )));
                }
            }
            Ok(parsed) => {
                if !update && let Some(expected) = case.expected_error.as_deref() {
                    return Err(DataFusionError::Plan(format!(
                        "{} [{label}]: expected error containing '{expected}', but succeeded",
                        path.display()
                    )));
                }
                let actual = render_parsed_match_clause(&parsed);
                if update {
                    rendered_cases.push(format!("{}\n----\n{actual}", case.sql));
                } else if actual != case.expected_output {
                    return Err(DataFusionError::Plan(format!(
                        "{} [{label}]: snapshot mismatch\nExpected:\n{}\n\nActual:\n{actual}",
                        path.display(),
                        case.expected_output
                    )));
                }
            }
        }
    }

    if update {
        let mut out = String::new();
        for (idx, (case, body)) in cases.iter().zip(&rendered_cases).enumerate() {
            if let Some(case_id) = &case.case_id {
                out.push_str("# CASE_ID: ");
                out.push_str(case_id);
                out.push('\n');
            }
            for header in &case.header_lines {
                out.push_str(header);
                out.push('\n');
            }
            out.push_str(body.trim_end());
            out.push('\n');
            if idx + 1 < cases.len() {
                out.push('\n');
            }
        }
        fs::write(path, out)?;
    }

    Ok(cases.len())
}

#[test]
fn all_source_snapshots_match() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_files/source_snapshots");
    let update = std::env::var("UPDATE_SNAPSHOTS").is_ok_and(|v| v == "1");
    let ctx = MockPlannerContext::new();

    let mut files = Vec::new();
    collect_srt_files(&root, &mut files)?;
    assert!(
        !files.is_empty(),
        "expected .srt files under {}",
        root.display()
    );

    let mut total_cases = 0;
    let mut failures = Vec::new();
    for path in &files {
        match run_srt_file(&ctx, path, update) {
            Ok(cases) => total_cases += cases,
            Err(err) => failures.push(err.to_string()),
        }
    }

    assert!(
        failures.is_empty(),
        "{} source snapshot file(s) failed:\n{}",
        failures.len(),
        failures.join("\n\n")
    );
    assert!(
        total_cases > 0,
        "expected source snapshot cases across {} files",
        files.len()
    );
    Ok(())
}

#[test]
fn mock_planner_rejects_table_lookup_and_update_mode_round_trips() -> Result<()> {
    let ctx = MockPlannerContext::new();
    let table_err = match ctx.get_table_source(TableReference::bare("orders")) {
        Ok(_) => panic!("table lookup unexpectedly succeeded"),
        Err(err) => err.to_string(),
    };
    assert!(table_err.contains("source-snapshot mock planner"));
    assert!(table_err.contains("orders"));

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("sample.srt");
    fs::write(
        &path,
        "\
# CASE_ID: RW-TEST-001
# Preserved comment.
SELECT * FROM events MATCH_RECOGNIZE (
  MEASURES A.price AS price
  ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A) DEFINE A AS true
)
----
stale body

# CASE_ID: RW-TEST-002
SELECT * FROM t MATCH_RECOGNIZE (MEASURES LEAD(price) AS next_price PATTERN (B) DEFINE B AS true)
----
ERROR: stale error
",
    )?;
    assert_eq!(run_srt_file(&ctx, &path, true)?, 2);
    assert_eq!(run_srt_file(&ctx, &path, false)?, 2);
    let updated = fs::read_to_string(&path)?;
    assert!(updated.contains("# Preserved comment."));
    assert!(updated.contains("LEAD not allowed in MEASURES"));
    Ok(())
}
