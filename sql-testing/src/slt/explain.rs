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

//! Validation helpers ensuring `EXPLAIN` statements in SQLLogicTests do not
//! silently swallow planning errors (such as `physical_plan_error` rows).

use datafusion::common::format::ExplainFormat;
use datafusion::common::{DataFusionError, Result};
use datafusion::prelude::SessionContext;
use datafusion::sql::parser::Statement as DFStatement;
use datafusion_sqllogictest::DFOutput;
use sqllogictest::DBOutput;

/// Required plan sections for a non-`ANALYZE` `EXPLAIN` query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplainExpectation {
    /// Whether a `logical_plan` section must appear.
    pub require_logical_plan: bool,
    /// Whether a `physical_plan` section must appear.
    pub require_physical_plan: bool,
}

/// Return `true` when `sql` starts with the `EXPLAIN` keyword (skipping leading
/// whitespace, `--` line comments, and nested `/* ... */` block comments).
pub fn starts_with_explain_keyword(sql: &str) -> bool {
    let bytes = sql.as_bytes();
    let mut idx = 0;
    loop {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if bytes[idx..].starts_with(b"--") {
            idx += 2;
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        if bytes[idx..].starts_with(b"/*") {
            idx += 2;
            let mut depth = 1usize;
            while idx < bytes.len() && depth > 0 {
                if bytes[idx..].starts_with(b"/*") {
                    depth += 1;
                    idx += 2;
                } else if bytes[idx..].starts_with(b"*/") {
                    depth -= 1;
                    idx += 2;
                } else {
                    idx += 1;
                }
            }
            if depth > 0 {
                return false;
            }
            continue;
        }
        break;
    }
    let start = idx;
    while idx < bytes.len() && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_')
    {
        idx += 1;
    }
    sql[start..idx].eq_ignore_ascii_case("EXPLAIN")
}

fn is_expanded_plan_line(row: &[String]) -> bool {
    if row.len() != 1 {
        return false;
    }
    let cell = row[0].as_bytes();
    let digits = cell.iter().take_while(|byte| byte.is_ascii_digit()).count();
    digits >= 2 && cell.get(digits) == Some(&b')')
}

fn is_error_plan_type(plan_type: &str) -> bool {
    plan_type == "physical_plan_error"
        || (!plan_type.contains(' ') && plan_type.ends_with("_error"))
}

fn format_missing_plan_detail(last_section: Option<(&str, String)>) -> String {
    match last_section {
        Some((plan_type, body)) if !body.is_empty() => {
            format!(" (last plan section `{plan_type}`: {body})")
        }
        Some((plan_type, _)) => format!(" (last plan section `{plan_type}`)"),
        None => " (no plan rows returned)".to_string(),
    }
}

/// Inspect `EXPLAIN` output rows and fail if any `*_error` section was emitted
/// or a required `logical_plan` / `physical_plan` section is missing.
pub fn validate_explain_rows(
    rows: &[Vec<String>],
    expectation: ExplainExpectation,
) -> Result<()> {
    let mut has_logical_plan = false;
    let mut has_physical_plan = false;
    let mut last_section: Option<(&str, String)> = None;

    let mut idx = 0;
    while idx < rows.len() {
        let row = &rows[idx];
        let Some(plan_type) = row.first().map(String::as_str) else {
            idx += 1;
            continue;
        };
        if is_expanded_plan_line(row) {
            idx += 1;
            continue;
        }
        let body = if row.len() >= 2 {
            idx += 1;
            row[1..].join(" ")
        } else {
            idx += 1;
            let mut lines = Vec::new();
            while idx < rows.len() && is_expanded_plan_line(&rows[idx]) {
                lines.push(rows[idx][0].as_str());
                idx += 1;
            }
            lines.join("\n")
        };

        if is_error_plan_type(plan_type) {
            return Err(DataFusionError::Plan(format!(
                "EXPLAIN reported {plan_type}: {body}"
            )));
        }
        match plan_type {
            "logical_plan" => has_logical_plan = true,
            "physical_plan" => has_physical_plan = true,
            _ => {}
        }
        last_section = Some((plan_type, body));
    }

    if expectation.require_physical_plan && !has_physical_plan {
        let detail = format_missing_plan_detail(last_section);
        return Err(DataFusionError::Plan(format!(
            "EXPLAIN output omitted physical_plan{detail}"
        )));
    }
    if expectation.require_logical_plan && !has_logical_plan {
        let detail = format_missing_plan_detail(last_section);
        return Err(DataFusionError::Plan(format!(
            "EXPLAIN output omitted logical_plan{detail}"
        )));
    }
    Ok(())
}

/// Inspect `sql` against `ctx`'s explain settings and validate `output` when
/// `sql` is a non-`ANALYZE` `EXPLAIN` statement.
pub fn validate_explain_output(
    ctx: &SessionContext,
    sql: &str,
    output: &DFOutput,
) -> Result<()> {
    if !starts_with_explain_keyword(sql) {
        return Ok(());
    }
    let state = ctx.state();
    let dialect = state.config_options().sql_parser.dialect;
    let Ok(DFStatement::Explain(explain)) = state.sql_to_statement(sql, &dialect) else {
        return Ok(());
    };
    if explain.options.analyze {
        return Ok(());
    }
    let explain_config = &state.config_options().explain;
    let format = if explain.options.verbose {
        &ExplainFormat::Indent
    } else {
        explain
            .options
            .format
            .as_ref()
            .unwrap_or(&explain_config.format)
    };
    let expectation = match format {
        ExplainFormat::Indent => ExplainExpectation {
            require_logical_plan: !explain_config.physical_plan_only,
            require_physical_plan: !explain_config.logical_plan_only,
        },
        ExplainFormat::Tree => ExplainExpectation {
            require_logical_plan: false,
            require_physical_plan: true,
        },
        ExplainFormat::PostgresJSON | ExplainFormat::Graphviz => ExplainExpectation {
            require_logical_plan: true,
            require_physical_plan: false,
        },
    };
    let rows = match output {
        DBOutput::Rows { rows, .. } => rows.as_slice(),
        _ => &[],
    };
    validate_explain_rows(rows, expectation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_explain_and_validates_sections_and_errors() {
        fn row(cells: &[&str]) -> Vec<String> {
            cells.iter().map(|&c| c.to_string()).collect()
        }

        for sql in [
            "EXPLAIN SELECT 1",
            "  explain select 1",
            "-- comment\n/* outer /* inner */ */ EXPLAIN FORMAT TREE SELECT 1",
            "EXPLAIN/* comment */ SELECT 1",
            "EXPLAIN(FORMAT TREE) SELECT 1",
        ] {
            assert!(starts_with_explain_keyword(sql), "{sql}");
        }
        for sql in [
            "SELECT 1",
            "-- EXPLAIN\nSELECT 1",
            "\"EXPLAIN\" SELECT 1",
            "EXPLAINED SELECT 1",
            "/* unclosed EXPLAIN SELECT 1",
        ] {
            assert!(!starts_with_explain_keyword(sql), "{sql}");
        }

        let both = ExplainExpectation {
            require_logical_plan: true,
            require_physical_plan: true,
        };
        let logical_only = ExplainExpectation {
            require_logical_plan: true,
            require_physical_plan: false,
        };
        let physical_only = ExplainExpectation {
            require_logical_plan: false,
            require_physical_plan: true,
        };

        validate_explain_rows(
            &[
                row(&["logical_plan"]),
                row(&["01)Projection: Int64(1)"]),
                row(&["02)--EmptyRelation"]),
                row(&["physical_plan", "PlaceholderRowExec"]),
            ],
            both,
        )
        .unwrap();

        validate_explain_rows(
            &[
                row(&["logical_plan after check_error", "SAME TEXT AS ABOVE"]),
                row(&["logical_plan", "Projection: Utf8(\"physical_plan_error\")"]),
                row(&["physical_plan"]),
                row(&["01)ProjectionExec: expr=[physical_plan_error]"]),
            ],
            both,
        )
        .unwrap();

        let err = validate_explain_rows(
            &[
                row(&["logical_plan", "CreateMemoryTable"]),
                row(&["physical_plan_error"]),
                row(&["01)first line"]),
                row(&["02)second line"]),
            ],
            both,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("EXPLAIN reported physical_plan_error")
                && err.contains("01)first line")
                && err.contains("02)second line"),
            "{err}"
        );

        assert!(
            validate_explain_rows(
                &[row(&["logical_plan_error", "bad logical plan"])],
                logical_only,
            )
            .unwrap_err()
            .to_string()
            .contains("logical_plan_error: bad logical plan")
        );

        assert!(
            validate_explain_rows(&[row(&["logical_plan", "EmptyRelation"])], both)
                .unwrap_err()
                .to_string()
                .contains("EXPLAIN output omitted physical_plan")
        );

        assert!(
            validate_explain_rows(
                &[row(&["logical_plan after my_rule", "rule failed"])],
                logical_only,
            )
            .unwrap_err()
            .to_string()
            .contains("EXPLAIN output omitted logical_plan")
        );

        validate_explain_rows(&[row(&["logical_plan", "EmptyRelation"])], logical_only)
            .unwrap();
        validate_explain_rows(
            &[row(&["physical_plan", "PlaceholderRowExec"])],
            physical_only,
        )
        .unwrap();
    }
}
