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

use super::*;
use crate::test_support::test_tree;

#[test]
fn checked_in_corpus_has_unique_case_ids() {
    let test_cases = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../match-recognize-testing-e2e/test_files");
    validate_unique_case_ids(&test_cases).unwrap();
}

#[test]
fn test_case_command_grammar_preserves_ranges_and_unowned_setup() {
    let contents = "\
query I
SELECT COUNT(*) FROM t
----
1

# CASE_ID: XPS-A-001
query TT
EXPLAIN SELECT 1;
----
plan

query I
SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)
----
1

# CASE_ID: XPS-A-002
statement ok
EXPLAIN SELECT 2;
# CASE_ID: EXS-ERR-001
query error expected failure
SELECT invalid_query();
";
    let parsed = parse_test_case_content(Path::new("sample.slt"), contents).unwrap();
    assert_eq!(parsed.case_query("XPS-A-001").unwrap(), "EXPLAIN SELECT 1;");
    assert!(parsed.case_query("XPS-A-002").is_err());
    let command = |header, header_line, sql_range, sql: &str| SqlTestCaseCommand {
        header,
        header_line,
        sql_range,
        sql: sql.into(),
    };
    assert_eq!(
        parsed.unowned_commands,
        [command(
            SqlTestCommandHeader::Query {
                result_types: "I".into()
            },
            0,
            1..2,
            "SELECT COUNT(*) FROM t"
        )]
    );
    assert_eq!(
        parsed.cases,
        [
            SqlTestCase {
                case_id: "XPS-A-001".into(),
                commands: vec![
                    command(
                        SqlTestCommandHeader::Query {
                            result_types: "TT".into()
                        },
                        6,
                        7..8,
                        "EXPLAIN SELECT 1;"
                    ),
                    command(
                        SqlTestCommandHeader::Query {
                            result_types: "I".into()
                        },
                        11,
                        12..13,
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)"
                    )
                ],
            },
            SqlTestCase {
                case_id: "XPS-A-002".into(),
                commands: vec![command(
                    SqlTestCommandHeader::Statement {
                        ok: true,
                        header: "statement ok".into()
                    },
                    17,
                    18..19,
                    "EXPLAIN SELECT 2;"
                )],
            },
            SqlTestCase {
                case_id: "EXS-ERR-001".into(),
                commands: vec![command(
                    SqlTestCommandHeader::Query {
                        result_types: "error expected failure".into()
                    },
                    20,
                    21..22,
                    "SELECT invalid_query();"
                )],
            },
        ]
    );
    let error = parse_test_case_content(
        Path::new("sample.slt"),
        "# CASE_ID: XPS-A-001\nstatement ok\nEXPLAIN SELECT 1\n",
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("statement block is missing terminating ';'")
    );
}

#[test]
fn test_case_command_grammar_ignores_multiline_error_payloads() {
    for header in [
        "statement error",
        "query error",
        "query error retry 2 backoff 1s",
    ] {
        let contents = format!(
            "\
# CASE_ID: ERROR-001
{header}
SELECT broken;
----
diagnostic
query I

# CASE_ID: fake
query I


# CASE_ID: ERROR-002
query error inline regex
SELECT missing;

# CASE_ID: ERROR-003
query I
SELECT 7;
----
7
"
        );
        let parsed = parse_test_case_content(Path::new("sample.slt"), &contents).unwrap();
        let cases = parsed
            .cases
            .iter()
            .map(|case| {
                let sql = case
                    .commands
                    .iter()
                    .map(|command| command.sql.as_str())
                    .collect::<Vec<_>>();
                (case.case_id.as_str(), sql)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            cases,
            [
                ("ERROR-001", vec!["SELECT broken;"]),
                ("ERROR-002", vec!["SELECT missing;"]),
                ("ERROR-003", vec!["SELECT 7;"]),
            ],
            "{header}"
        );
    }
}

#[test]
fn query_keeps_an_indented_result_separator_in_its_sql() {
    let contents = "# CASE_ID: QUERY-001\nquery I\nSELECT\n  ----\n1;\n----\n1\n";
    let parsed = parse_test_case_content(Path::new("sample.slt"), contents).unwrap();
    assert_eq!(parsed.cases[0].commands[0].sql, "SELECT\n  ----\n1;");
}

#[test]
fn statement_terminators_ignore_sql_comments() {
    for sql in [
        "SELECT -- note;\n1;",
        "SELECT 1; -- note",
        "SELECT 1; /* /* ; */ end */",
    ] {
        let contents = format!(
            "# CASE_ID: FIRST-001\nstatement ok\n{sql}\n\
             # CASE_ID: NEXT-001\nstatement ok\nSELECT 2;\n"
        );
        let parsed = parse_test_case_content(Path::new("sample.slt"), &contents).unwrap();
        assert_eq!(parsed.cases.len(), 2, "{sql}");
        assert_eq!(parsed.cases[0].commands[0].sql, sql);
        assert_eq!(parsed.cases[1].case_id, "NEXT-001");
        assert_eq!(parsed.cases[1].commands[0].sql, "SELECT 2;");
    }
}

#[test]
fn test_case_command_grammar_ends_unterminated_error_sql_at_a_blank_line() {
    for header in [
        "query error",
        "query error inline regex",
        "statement error",
        "statement error inline regex",
    ] {
        let contents = format!(
            "# CASE_ID: ERROR-001\n{header}\nSELECT 'unterminated;\n\n\
             # CASE_ID: NEXT-001\nquery I\nSELECT 7;\n----\n7\n"
        );
        let parsed = parse_test_case_content(Path::new("sample.slt"), &contents).unwrap();
        assert_eq!(parsed.cases.len(), 2, "{header}");
        assert_eq!(parsed.cases[0].commands[0].sql, "SELECT 'unterminated;");
        assert_eq!(parsed.cases[1].case_id, "NEXT-001");
        assert_eq!(parsed.cases[1].commands[0].sql, "SELECT 7;");
    }
}

#[test]
fn test_case_command_grammar_keeps_unclosed_sql_until_the_error_payload() {
    let contents = "\
# CASE_ID: ERROR-001
query error
SELECT 'first;
last;
----
diagnostic

query I


# CASE_ID: NEXT-001
statement ok
SELECT 7;
";
    let parsed = parse_test_case_content(Path::new("sample.slt"), contents).unwrap();
    assert_eq!(parsed.cases.len(), 2);
    let commands = &parsed.cases[0].commands;
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0].sql, "SELECT 'first;\nlast;");
    assert_eq!(parsed.cases[1].case_id, "NEXT-001");

    let missing_terminator = contents.replace("last;", "last");
    let error = parse_test_case_content(Path::new("sample.slt"), &missing_terminator)
        .unwrap_err();
    assert!(error.to_string().contains("missing terminating ';'"));
}

#[test]
fn test_case_command_grammar_ignores_case_and_command_headers_inside_sql_strings() {
    let sql = "\
SELECT 'opening quote with an escaped ''quote'';
# CASE_ID: LITERAL-001

query I
----
closing quote';";
    let contents = format!(
        "\
# CASE_ID: QUERY-001
query T
{sql}
----
expected

# CASE_ID: STATEMENT-001
statement ok
{sql}
# CASE_ID: FOLLOW-UP-001
query I
SELECT 7;
----
7
"
    );

    let parsed = parse_test_case_content(Path::new("sample.slt"), &contents).unwrap();
    assert!(parsed.unowned_commands.is_empty());
    let cases = parsed
        .cases
        .iter()
        .map(|case| {
            assert_eq!(case.commands.len(), 1, "{}", case.case_id);
            (case.case_id.as_str(), case.commands[0].sql.as_str())
        })
        .collect::<Vec<_>>();
    assert_eq!(
        cases,
        [
            ("QUERY-001", sql),
            ("STATEMENT-001", sql),
            ("FOLLOW-UP-001", "SELECT 7;"),
        ]
    );

    let tree = test_tree(&[("sample.slt", &contents)]);
    validate_unique_case_ids(tree.path()).unwrap();
}

#[test]
fn inventory_rejects_duplicate_case_ids_across_test_files() {
    let tree = test_tree(&[
        (
            "execution/case.slt",
            "# CASE_ID: SHARED-001\nquery I\nSELECT 1\n----\n1\n",
        ),
        (
            "source_snapshots/case.srt",
            "# CASE_ID: SECOND-001\nSELECT 1\n----\nSELECT 1\n",
        ),
    ]);
    let dir = tree.path();

    validate_unique_case_ids(dir).unwrap();
    let source = dir.join("source_snapshots/case.srt");
    std::fs::write(&source, "# CASE_ID: SHARED-001\nSELECT 1\n----\nSELECT 1\n").unwrap();
    let message = validate_unique_case_ids(dir).unwrap_err().to_string();
    assert!(message.contains("Duplicate CASE_ID 'SHARED-001'"));
    assert!(message.contains("execution/case.slt"));
    assert!(message.contains("source_snapshots/case.srt"));
}
