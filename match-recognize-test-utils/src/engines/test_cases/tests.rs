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

mod derivation;

#[test]
fn checked_in_corpus_preserves_query_ownership_and_metadata() {
    let test_cases = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../match-recognize-testing-e2e/test_files");
    validate_derived_query_corpus(&test_cases).unwrap();
    validate_case_ids_and_dimensions(&test_cases).unwrap();
}

#[test]
fn parses_optional_dimensions_for_queries_and_source_snapshots() {
    let contents = "\
# CASE_ID: EXS-A-001
# DIMENSIONS: feature=define,navigation; evaluator=incremental,hybrid; backend=registers,accumulator; dataset=synthetic; risk=null-boundary
query I
SELECT 1
----
1
";

    let parsed = parse_test_case_content(Path::new("sample.slt"), contents).unwrap();
    let dimensions = parsed.cases[0].metadata.dimensions.as_ref().unwrap();
    assert_eq!(dimensions.features, vec!["define", "navigation"]);
    assert_eq!(
        dimensions.evaluators,
        vec![TestCaseEvaluator::Incremental, TestCaseEvaluator::Hybrid]
    );
    assert_eq!(
        dimensions.backends,
        vec![TestCaseBackend::Registers, TestCaseBackend::Accumulator]
    );
    assert_eq!(dimensions.dataset, TestCaseDataset::Synthetic);
    assert_eq!(dimensions.risks, vec!["null-boundary"]);

    let snapshot = "\
# CASE_ID: RW-A-001
# DIMENSIONS: feature=source-adapter; dataset=tpch; risk=canonicalization
SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)
----
PATTERN
  A
";
    let parsed =
        parse_source_snapshot_content(Path::new("sample.srt"), snapshot).unwrap();
    let dimensions = parsed.cases[0].metadata.dimensions.as_ref().unwrap();
    assert_eq!(dimensions.features, vec!["source-adapter"]);
    assert!(dimensions.evaluators.is_empty());
    assert!(dimensions.backends.is_empty());
    assert_eq!(dimensions.dataset, TestCaseDataset::Tpch);
    assert_eq!(dimensions.risks, vec!["canonicalization"]);
}

#[test]
fn parses_typed_source_snapshot_cases_and_expectations() {
    let snapshot = "\
# CASE_ID: RW-A-001
# QUERY_LOCAL: source adapter boundary
SELECT '----' AS marker
----
rendered output

# CASE_ID: RW-A-002
SELECT invalid_source()
----
ERROR: expected adapter failure
";

    let parsed =
        parse_source_snapshot_content(Path::new("sample.srt"), snapshot).unwrap();
    assert_eq!(parsed.cases.len(), 2);

    let output_case = &parsed.cases[0];
    assert_eq!(output_case.case_id.as_deref(), Some("RW-A-001"));
    assert_eq!(output_case.sql, "SELECT '----' AS marker");
    assert_eq!(
        output_case.metadata.query_local_reason.as_deref(),
        Some("source adapter boundary")
    );
    assert_eq!(
        output_case.expectation,
        SourceSnapshotExpectation::Output("rendered output".to_string())
    );

    let error_case = &parsed.cases[1];
    assert_eq!(error_case.case_id.as_deref(), Some("RW-A-002"));
    assert_eq!(
        error_case.expectation.error_contains(),
        Some("expected adapter failure")
    );
}

#[test]
fn rejects_blank_source_snapshot_error_expectations() {
    for expectation in ["ERROR:", "ERROR: \t\nexpected adapter failure"] {
        let snapshot = format!("# CASE_ID: RW-A-001\nSELECT 1\n----\n{expectation}\n");
        let error = parse_source_snapshot_content(Path::new("sample.srt"), &snapshot)
            .unwrap_err();

        assert_eq!(
            error.to_string(),
            "Invalid source snapshot 'sample.srt' [RW-A-001]: ERROR: expectation requires a nonempty diagnostic on the same line"
        );
    }
}

#[test]
fn malformed_dimensions_and_duplicate_metadata_fail_during_query_parse() {
    for (metadata, expected) in [
        (
            "# DIMENSIONS: evaluator=static; dataset=synthetic",
            "requires feature",
        ),
        (
            "# DIMENSIONS: feature=define; evaluator=unknown; dataset=synthetic",
            "unknown DIMENSIONS evaluator",
        ),
        (
            "# DIMENSIONS: feature=define; backend=unknown; dataset=synthetic",
            "unknown DIMENSIONS backend",
        ),
        (
            "# DIMENSIONS: feature=Bad_Name; dataset=synthetic",
            "use lower-kebab-case",
        ),
        (
            "# DIMENSIONS: feature=define; dataset=warehouse",
            "unknown DIMENSIONS dataset",
        ),
        (
            "# DIMENSIONS: feature=define; dataset=synthetic\n# DIMENSIONS: feature=pattern; dataset=synthetic",
            "duplicate DIMENSIONS metadata",
        ),
        (
            "# QUERY_FROM_CASE: EXS-A-001\n# QUERY_FROM_CASE: EXS-A-002",
            "duplicate QUERY_FROM_CASE metadata",
        ),
    ] {
        let contents =
            format!("# CASE_ID: EXS-A-001\n{metadata}\nquery I\nSELECT 1\n----\n1\n");
        let error =
            parse_test_case_content(Path::new("sample.slt"), &contents).unwrap_err();
        assert!(error.to_string().contains(expected), "{metadata}: {error}");
    }
}

#[test]
fn test_case_command_grammar_preserves_metadata_ranges_and_unowned_setup() {
    let contents = "\
query I
SELECT COUNT(*) FROM t
----
1

# CASE_ID: XPS-A-001
# QUERY_FROM_CASE: EXS-A-001
query TT
EXPLAIN SELECT 1;
----
plan

query I
SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)
----
1

# CASE_ID: XPS-A-002
# QUERY_LOCAL: generated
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
                metadata: QueryOwnershipMetadata {
                    query_from_case: Some("EXS-A-001".into()),
                    ..Default::default()
                },
                commands: vec![
                    command(
                        SqlTestCommandHeader::Query {
                            result_types: "TT".into()
                        },
                        7,
                        8..9,
                        "EXPLAIN SELECT 1;"
                    ),
                    command(
                        SqlTestCommandHeader::Query {
                            result_types: "I".into()
                        },
                        12,
                        13..14,
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)"
                    )
                ],
            },
            SqlTestCase {
                case_id: "XPS-A-002".into(),
                metadata: QueryOwnershipMetadata {
                    query_local_reason: Some("generated".into()),
                    ..Default::default()
                },
                commands: vec![command(
                    SqlTestCommandHeader::Statement {
                        ok: true,
                        header: "statement ok".into()
                    },
                    19,
                    20..21,
                    "EXPLAIN SELECT 2;"
                )],
            },
            SqlTestCase {
                case_id: "EXS-ERR-001".into(),
                metadata: Default::default(),
                commands: vec![command(
                    SqlTestCommandHeader::Query {
                        result_types: "error expected failure".into()
                    },
                    22,
                    23..24,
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
fn test_case_command_grammar_keeps_header_shaped_query_results() {
    let contents = "\
# CASE_ID: TEXT-001
query T
SELECT text
FROM (VALUES ('query I'), ('statement ok'), ('# CASE_ID: TEXT-002'),
             ('# QUERY_LOCAL: report')) AS t(text)
ORDER BY text;
----
# CASE_ID: TEXT-002
# QUERY_LOCAL: report
query I
statement ok

skipif trino
query I
SELECT 42;
----
42

# CASE_ID: TEXT-002
# QUERY_LOCAL: scalar follow-up
query I
SELECT 7;
----
7
";
    let parsed = parse_test_case_content(Path::new("sample.slt"), contents).unwrap();
    assert_eq!(parsed.cases.len(), 2);
    let commands = &parsed.cases[0].commands;
    assert_eq!(commands.len(), 2);
    assert_eq!(commands[0].sql_range, 2..6);
    assert_eq!(commands[1].sql_range, 14..15);
    assert_eq!(commands[1].sql, "SELECT 42;");
    let follow_up = &parsed.cases[1];
    assert_eq!(follow_up.case_id, "TEXT-002");
    assert_eq!(
        follow_up.metadata.query_local_reason.as_deref(),
        Some("scalar follow-up")
    );
    assert_eq!(follow_up.commands[0].sql_range, 21..22);

    let tree = test_tree(&[("test_files/execution/synthetic/sample.slt", contents)]);
    let root = tree.path().join("test_files");
    validate_derived_query_corpus(&root).unwrap();
    validate_case_ids_and_dimensions(&root).unwrap();

    std::fs::write(
        root.join("execution/synthetic/sample.slt"),
        format!("{contents}\n# QUERY_LOCAL: misplaced\n"),
    )
    .unwrap();
    let error = validate_derived_query_corpus(&root)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("query-ownership metadata must belong to one CASE_ID header"),
        "{error}"
    );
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
    validate_case_ids_and_dimensions(tree.path()).unwrap();
}

#[test]
fn include_targets_cover_supported_quotes_and_nonincludes() {
    for (line, expected) in [
        ("include part.srt", Some("part.srt")),
        ("include \"nested/part.srt\"", Some("nested/part.srt")),
        (
            "include '../shared/example.srt'",
            Some("../shared/example.srt"),
        ),
        ("query I", None),
        ("SELECT * FROM t", None),
    ] {
        assert_eq!(parse_include_target(line), expected, "{line}");
    }
}

#[test]
fn rejects_non_include_content_when_any_include_is_present() {
    let tree = test_tree(&[
        ("leaf.slt.part", "query I\nSELECT 1\n----\n1\n"),
        ("wrapper.slt", "query I\nSELECT 0\ninclude leaf.slt.part\n"),
    ]);
    let wrapper = tree.path().join("wrapper.slt");

    let err = resolve_test_includes(&wrapper).unwrap_err();
    assert!(err.to_string().contains("Invalid include-only test_case"));
}

#[test]
fn source_snapshot_parse_errors_identify_file_and_case() {
    let error = parse_source_snapshot_content(
        Path::new("sample.srt"),
        "# CASE_ID: RW-A-001\nSELECT 1\n",
    )
    .unwrap_err();

    assert!(error.to_string().contains("sample.srt"));
    assert!(error.to_string().contains("RW-A-001"));
    assert!(error.to_string().contains("missing '----' separator"));
}

#[test]
fn detects_include_cycles_with_canonical_paths() {
    let tree = test_tree(&[
        ("a.slt", "include nested/b.slt\n"),
        ("nested/b.slt", "include ../a.slt\n"),
    ]);
    let a = tree.path().join("a.slt");

    let err = resolve_test_includes(&a).unwrap_err();
    assert!(err.to_string().contains("Include cycle detected"));
}

#[test]
fn resolves_nested_includes_in_order_and_allows_duplicate_siblings() {
    let first = "query I\nSELECT 1\n----\n1\n";
    let second = "query I\nSELECT 2\n----\n2\n";
    let tree = test_tree(&[
        ("leaf.slt.part", first),
        ("nested/leaf.slt.part", second),
        ("nested/wrapper.slt", "include leaf.slt.part\n"),
        (
            "wrapper.slt",
            "include leaf.slt.part\ninclude nested/wrapper.slt\ninclude ./leaf.slt.part\n",
        ),
    ]);
    let resolved = resolve_test_includes(&tree.path().join("wrapper.slt")).unwrap();
    assert_eq!(
        resolved
            .leaf_files
            .iter()
            .map(|file| file.content.as_str())
            .collect::<Vec<_>>(),
        [first, second, first]
    );
    assert_eq!(
        std::fs::canonicalize(&resolved.leaf_files[0].path).unwrap(),
        std::fs::canonicalize(&resolved.leaf_files[2].path).unwrap()
    );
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

    validate_case_ids_and_dimensions(dir).unwrap();
    let source = dir.join("source_snapshots/case.srt");
    std::fs::write(&source, "# CASE_ID: SHARED-001\nSELECT 1\n----\nSELECT 1\n").unwrap();
    let message = validate_case_ids_and_dimensions(dir)
        .unwrap_err()
        .to_string();
    assert!(message.contains("Duplicate CASE_ID 'SHARED-001'"));
    assert!(message.contains("execution/case.slt"));
    assert!(message.contains("source_snapshots/case.srt"));
    std::fs::write(source, "# CASE_ID: SECOND-001\nSELECT 1\n----\nSELECT 1\n").unwrap();
    std::fs::write(
        dir.join("orphan.slt"),
        "# DIMENSIONS: feature=pattern; dataset=synthetic\nquery I\nSELECT 1\n----\n1\n",
    )
    .unwrap();
    let error = validate_case_ids_and_dimensions(dir).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("DIMENSIONS metadata must appear in a CASE_ID header")
    );
}

#[test]
fn inventory_rejects_dimensions_after_the_case_header() {
    const DIMENSIONS: &str = "# DIMENSIONS: feature=pattern; dataset=synthetic";
    for (path, command) in [
        (
            "after-query.slt",
            format!("query I\nSELECT 1\n----\n1\n\n{DIMENSIONS}\n"),
        ),
        (
            "after-statement.slt.part",
            format!("statement ok\nSELECT 1;\n\n{DIMENSIONS}\n"),
        ),
        (
            "after-sql.srt",
            format!("SELECT 1\n{DIMENSIONS}\n----\nSELECT 1\n"),
        ),
    ] {
        let content = format!("# CASE_ID: CASE-001\n{command}");
        let tree = test_tree(&[(path, &content)]);
        let error = validate_case_ids_and_dimensions(tree.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains(path), "{error}");
        assert!(
            error.contains("DIMENSIONS metadata must appear in a CASE_ID header"),
            "{error}"
        );
    }
}

#[test]
fn inventory_ignores_dimension_shaped_expected_output() {
    let tree = test_tree(&[
        (
            "result.slt",
            "# CASE_ID: SQL-001\nquery T\nSELECT '# DIMENSIONS: feature=pattern; dataset=synthetic';\n----\n# DIMENSIONS: feature=pattern; dataset=synthetic\n",
        ),
        (
            "snapshot.srt",
            "# CASE_ID: SRT-001\nSELECT 1\n----\nSELECT 1\n# DIMENSIONS: expected output text\n",
        ),
    ]);

    validate_case_ids_and_dimensions(tree.path()).unwrap();
}
