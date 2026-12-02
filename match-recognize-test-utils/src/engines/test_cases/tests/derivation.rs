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

use std::collections::HashMap;

use super::*;
use crate::engines::common::parse_test_records;
use sqllogictest::DefaultColumnType;

fn derivation_error(files: &[(&str, &str)], derived: &str) -> String {
    let tree = test_tree(files);
    let mut message = derived_query_sql_by_line(&tree.path().join(derived))
        .unwrap_err()
        .to_string();
    if let Ok(canonical) = tree.path().canonicalize()
        && let Some(canonical) = canonical.to_str()
    {
        message = message.replace(canonical, "<TEMP>");
    }
    message
        .replace(tree.path().to_str().unwrap(), "<TEMP>")
        .replace(std::path::MAIN_SEPARATOR, "/")
}

#[test]
fn plain_external_match_test_case_does_not_require_repository_metadata() {
    let tree = test_tree(&[(
        "custom.slt",
        "query I\n\
         SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n\
         ----\n\
         1\n",
    )]);
    let test_case = tree.path().join("custom.slt");

    assert!(derived_query_sql_by_line(&test_case).unwrap().is_empty());
}

#[test]
fn orphan_placeholders_fail_suite_preparation_and_corpus_validation() {
    for contents in [
        format!(
            "# CASE_ID: EXS-PAT-001\nquery I\n{DERIVED_EXECUTION_QUERY_SQL}\n----\n1\n"
        ),
        format!("statement ok\n{DERIVED_QUERY_SQL}\n"),
    ] {
        let tree = test_tree(&[
            ("test_files/execution/synthetic/orphan.slt.part", &contents),
            (
                "test_files/execution/synthetic/wrapper.slt",
                "include orphan.slt.part\n",
            ),
        ]);
        let root = tree.path().join("test_files");
        for file in ["orphan.slt.part", "wrapper.slt"] {
            let error = parse_test_records::<DefaultColumnType>(
                &root.join("execution/synthetic").join(file),
                false,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("orphan.slt.part:"), "{error}");
            assert!(error.contains("derived query placeholder"), "{error}");
            assert!(error.contains("QUERY_FROM_CASE"), "{error}");
        }
        let error = validate_derived_query_corpus(&root)
            .unwrap_err()
            .to_string();
        assert!(error.contains("orphan.slt.part"), "{error}");
        assert!(error.contains("derived query placeholder"), "{error}");
        assert!(error.contains("QUERY_FROM_CASE"), "{error}");
    }
}

#[test]
fn repository_match_queries_require_individual_case_ownership() {
    for (contents, messages) in [
        (
            "query I\nSELECT * FROM t MATCH_RECOGNIZE /* pattern */ (PATTERN (A) DEFINE A AS true)\n----\n1\n",
            vec!["requires its own stable CASE_ID"],
        ),
        (
            "statement error unterminated string\nSELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS x = 'unterminated;\n",
            vec!["requires its own stable CASE_ID"],
        ),
        (
            "# CASE_ID: EXS-PAT-001\nquery I\nSELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n----\n1\n\nquery I\nSELECT * FROM t MATCH_RECOGNIZE (PATTERN (B) DEFINE B AS true)\n----\n2\n",
            vec![
                "requires its own stable CASE_ID",
                "one CASE_ID may own only one semantic command",
            ],
        ),
    ] {
        let tree = test_tree(&[(
            "test_files/execution/synthetic/clause/pattern/custom.slt",
            contents,
        )]);
        let error = validate_derived_query_corpus(&tree.path().join("test_files"))
            .unwrap_err()
            .to_string();
        for message in messages {
            assert!(error.contains(message), "{error}");
        }
    }
}

#[test]
fn setup_text_does_not_own_a_match_recognize_query() {
    let tree = test_tree(&[(
        "test_files/execution/synthetic/clause/pattern/custom.slt",
        "statement ok\nINSERT INTO input VALUES ('MATCH_RECOGNIZE (');\n",
    )]);
    validate_derived_query_corpus(&tree.path().join("test_files")).unwrap();
}

#[test]
fn cte_named_match_recognize_does_not_own_a_match_recognize_query() {
    let tree = test_tree(&[(
        "test_files/execution/synthetic/clause/pattern/custom.slt",
        concat!(
            "query I\n",
            "WITH match_recognize (n) AS (SELECT 1) SELECT n FROM match_recognize;\n",
            "----\n1\n",
        ),
    )]);
    validate_derived_query_corpus(&tree.path().join("test_files")).unwrap();
}

#[test]
fn explain_materialization_preserves_authored_files_for_both_owner_kinds() {
    let default_owner = "# CASE_ID: EXS-PAT-001\nquery I\nSELECT\n    42;\n----\n42\n";
    let default_authored = format!(
        "# CASE_ID: XPS-PAT-001\n# QUERY_FROM_CASE: EXS-PAT-001\nquery TT rowsort default_plan\n{DERIVED_QUERY_SQL}\n----\nplan\n"
    );
    let explain_sql =
        "EXPLAIN SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true);";
    let sibling_owner = format!(
        "# CASE_ID: XPS-DEF-001\n# QUERY_LOCAL: route matrix base\nquery TT\n{explain_sql}\n----\nplan\n"
    );
    let sibling_authored = format!(
        "# CASE_ID: XPS-DEF-002\n\
         # QUERY_FROM_CASE: XPS-DEF-001\n\
         # QUERY_FROM_FILE: explain/synthetic/clause/define/owner.slt\n\
         query TT nosort sibling_plan\n{DERIVED_QUERY_SQL}\n----\nplan\n\n\
         # CASE_ID: XPS-DEF-003\n\
         # QUERY_FROM_CASE: XPS-DEF-001\n\
         # QUERY_FROM_FILE: explain/synthetic/clause/define/owner.slt\n\
         statement ok\n{DERIVED_QUERY_SQL}\n"
    );
    for (files, path, authored, expected) in [
        (
            vec![
                (
                    "test_files/execution/synthetic/clause/pattern/case.slt",
                    default_owner,
                ),
                (
                    "test_files/explain/synthetic/clause/pattern/case.slt",
                    default_authored.as_str(),
                ),
            ],
            "test_files/explain/synthetic/clause/pattern/case.slt",
            default_authored.as_str(),
            HashMap::from([(3, "EXPLAIN SELECT\n    42;".to_string())]),
        ),
        (
            vec![
                (
                    "test_files/explain/synthetic/clause/define/owner.slt",
                    sibling_owner.as_str(),
                ),
                (
                    "test_files/explain/synthetic/clause/define/derived.slt",
                    sibling_authored.as_str(),
                ),
            ],
            "test_files/explain/synthetic/clause/define/derived.slt",
            sibling_authored.as_str(),
            HashMap::from([(4, explain_sql.to_string()), (12, explain_sql.to_string())]),
        ),
    ] {
        let tree = test_tree(&files);
        let derived = tree.path().join(path);
        assert_eq!(derived_query_sql_by_line(&derived).unwrap(), expected);
        validate_completed_derived_queries(&derived, authored).unwrap();

        std::fs::write(&derived, authored.replacen("query TT ", "query TI ", 1)).unwrap();
        let error = derived_query_sql_by_line(&derived).unwrap_err().to_string();
        assert!(error.contains("requires a textual query"), "{error}");
    }
}

#[test]
fn materializes_non_explain_sql_without_changing_case_contract() {
    let authored = format!(
        "# CASE_ID: TRINO-PAT-001\n\
         # DIMENSIONS: feature=pattern; dataset=synthetic; risk=compatibility\n\
         # QUERY_FROM_CASE: EXS-PAT-001\n\
         # QUERY_FROM_FILE: execution/synthetic/clause/pattern/owner.slt\n\
         query I\n\
         SELECT 7\n\
         ----\n\
         7\n\n\
         skipif substrait\n\
         query TT rowsort\n\
         {DERIVED_EXECUTION_QUERY_SQL}\n\
         ----\n\
         forty-two\n\n\
         # CASE_ID: TRINO-PAT-002\n\
         # QUERY_FROM_CASE: EXS-PAT-001\n\
         # QUERY_FROM_FILE: execution/synthetic/clause/pattern/owner.slt\n\
         query error engine-specific failure\n\
         {DERIVED_EXECUTION_QUERY_SQL}\n"
    );
    let tree = test_tree(&[
        (
            "test_files/execution/synthetic/clause/pattern/owner.slt",
            "# CASE_ID: EXS-PAT-001\nquery I\nSELECT 42\n----\n42\n",
        ),
        (
            "test_files/compatibility/execution/clause/pattern/derived.slt",
            &authored,
        ),
    ]);
    let derived = tree
        .path()
        .join("test_files/compatibility/execution/clause/pattern/derived.slt");

    assert_eq!(
        derived_query_sql_by_line(&derived).unwrap(),
        HashMap::from([
            (11, "SELECT 42".to_string()),
            (19, "SELECT 42;".to_string()),
        ])
    );

    let updated = authored.replace("SELECT 7\n----\n7", "SELECT 7\n----\n8");
    validate_completed_derived_queries(&derived, &updated).unwrap();

    for changed in [
        updated.replacen("query I\nSELECT 7\n----\n8\n\n", "", 1),
        updated.replacen("SELECT 7\n----", "SELECT 42\n----", 1),
        updated.replacen(DERIVED_EXECUTION_QUERY_SQL, "SELECT 42", 1),
    ] {
        let error = validate_completed_derived_queries(&derived, &changed)
            .unwrap_err()
            .to_string();
        assert!(error.contains("TRINO-PAT-001"), "{error}");
        assert!(error.contains("completion changed the commands"), "{error}");
    }
}

#[test]
fn corpus_validation_detects_a_duplicate_in_a_later_case_command() {
    let sql = "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)";
    let tree = test_tree(&[
        (
            "test_files/execution/synthetic/clause/pattern/owner.slt",
            &format!("# CASE_ID: EXS-PAT-001\nquery I\n{sql}\n----\n1\n"),
        ),
        (
            "test_files/execution/synthetic/support/regression/duplicate.slt",
            &format!(
                "# CASE_ID: EXS-REP-001\n\
             query I\n\
             SELECT COUNT(*) FROM t\n\
             ----\n\
             1\n\n\
             query I\n\
             {sql}\n\
             ----\n\
             1\n"
            ),
        ),
    ]);
    let test_root = tree.path().join("test_files");

    let error = validate_derived_query_corpus(&test_root).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("duplicates authored MATCH_RECOGNIZE SQL"));
    assert!(message.contains("EXS-PAT-001"));
    assert!(message.contains("QUERY_FROM_CASE"));
}

#[test]
fn query_ownership_domains_allow_cross_engine_but_reject_same_domain_duplicates() {
    let sql = "SELECT * FROM lineitem MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)";
    let explain =
        "EXPLAIN SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true);";
    for (files, duplicate_owner) in [
        (
            vec![
                (
                    "test_files/execution/tpch/clause/pattern/local.slt",
                    format!("# CASE_ID: EXT-PAT-001\nquery I\n{sql}\n----\n1\n"),
                ),
                (
                    "test_files/compatibility/execution/clause/pattern/trino.slt",
                    format!("# CASE_ID: TCX-PAT-001\nquery I\n{sql}\n----\n1\n"),
                ),
            ],
            None,
        ),
        (
            vec![
                (
                    "test_files/explain/synthetic/clause/define/owner.slt",
                    format!(
                        "# CASE_ID: XPS-DEF-001\n# QUERY_LOCAL: define plan owner\nquery TT\n{explain}\n----\nplan\n"
                    ),
                ),
                (
                    "test_files/explain/synthetic/clause/aggregates/duplicate.slt",
                    format!(
                        "# CASE_ID: XPS-AGG-001\n# QUERY_LOCAL: aggregate plan owner\nstatement ok\n{explain}\n"
                    ),
                ),
            ],
            Some("XPS-DEF-001"),
        ),
    ] {
        let files = files
            .iter()
            .map(|(path, contents)| (*path, contents.as_str()))
            .collect::<Vec<_>>();
        let tree = test_tree(&files);
        let result = validate_derived_query_corpus(&tree.path().join("test_files"));
        if let Some(owner) = duplicate_owner {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("duplicates authored MATCH_RECOGNIZE SQL"));
            assert!(error.contains(owner));
        } else {
            result.unwrap();
        }
    }
}

#[test]
fn derived_query_admission_checks_owner_scope_and_placeholders() {
    for (error, messages) in [
        (
            derivation_error(
                &[(
                    "test_files/execution/synthetic/clause/pattern/derived.slt",
                    &format!(
                        "# CASE_ID: EXS-PAT-002\n# QUERY_FROM_CASE: EXS-PAT-001\nquery I\n{DERIVED_EXECUTION_QUERY_SQL}\n----\n42\n"
                    ),
                )],
                "test_files/execution/synthetic/clause/pattern/derived.slt",
            ),
            vec!["QUERY_FROM_FILE is required for non-explain"],
        ),
        (
            derivation_error(
                &[
                    (
                        "outside.slt",
                        "# CASE_ID: OUTSIDE-001\nquery I\nSELECT 42\n----\n42\n",
                    ),
                    (
                        "test_files/execution/synthetic/clause/pattern/derived.slt",
                        &format!(
                            "# CASE_ID: EXS-PAT-002\n# QUERY_FROM_CASE: OUTSIDE-001\n# QUERY_FROM_FILE: ../outside.slt\nquery I\n{DERIVED_EXECUTION_QUERY_SQL}\n----\n42\n"
                        ),
                    ),
                ],
                "test_files/execution/synthetic/clause/pattern/derived.slt",
            ),
            vec!["must resolve under test_files"],
        ),
        (
            derivation_error(
                &[
                    (
                        "test_files/compatibility/execution/clause/pattern/owner.slt",
                        "# CASE_ID: TRINO-PAT-001\nquery I\nSELECT 42\n----\n42\n",
                    ),
                    (
                        "test_files/explain/synthetic/clause/pattern/derived.slt",
                        &format!(
                            "# CASE_ID: XPS-PAT-001\n# QUERY_FROM_CASE: TRINO-PAT-001\n# QUERY_FROM_FILE: compatibility/execution/clause/pattern/owner.slt\nquery TT\n{DERIVED_QUERY_SQL}\n----\nplan\n"
                        ),
                    ),
                ],
                "test_files/explain/synthetic/clause/pattern/derived.slt",
            ),
            vec!["must resolve under '<TEMP>/test_files/execution'"],
        ),
        (
            derivation_error(
                &[
                    (
                        "test_files/explain/tpch/clause/define/owner.slt",
                        "# CASE_ID: XPT-DEF-001\n# QUERY_LOCAL: TPCH-only plan\nstatement ok\nEXPLAIN SELECT 1;\n",
                    ),
                    (
                        "test_files/explain/synthetic/clause/define/derived.slt",
                        &format!(
                            "# CASE_ID: XPS-DEF-001\n# QUERY_FROM_CASE: XPT-DEF-001\n# QUERY_FROM_FILE: explain/tpch/clause/define/owner.slt\nstatement ok\n{DERIVED_QUERY_SQL}\n"
                        ),
                    ),
                ],
                "test_files/explain/synthetic/clause/define/derived.slt",
            ),
            vec!["sibling explain root '<TEMP>/test_files/explain/synthetic'"],
        ),
        (
            derivation_error(
                &[
                    (
                        "test_files/execution/synthetic/clause/pattern/case.slt",
                        "# CASE_ID: EXS-PAT-001\nquery I\nSELECT 42;\n----\n42\n",
                    ),
                    (
                        "test_files/explain/synthetic/clause/pattern/case.slt",
                        "# CASE_ID: XPS-PAT-001\n# QUERY_FROM_CASE: EXS-PAT-001\nquery TT\nEXPLAIN SELECT 42;\n----\nplan\n",
                    ),
                ],
                "test_files/explain/synthetic/clause/pattern/case.slt",
            ),
            vec!["shared placeholder"],
        ),
    ] {
        for message in messages {
            assert!(error.contains(message), "{error}");
        }
    }
}

#[test]
fn derived_owners_reject_self_links_and_direct_chains() {
    let execution_self = format!(
        "# CASE_ID: EXS-PAT-SELF\n# QUERY_FROM_CASE: EXS-PAT-SELF\n# QUERY_FROM_FILE: execution/synthetic/clause/pattern/self.slt\nquery I\n{DERIVED_EXECUTION_QUERY_SQL}\n----\n42\n"
    );
    let middle = format!(
        "# CASE_ID: EXS-PAT-MIDDLE\n# QUERY_FROM_CASE: EXS-PAT-LEAF\n# QUERY_FROM_FILE: execution/synthetic/clause/pattern/leaf.slt\nquery I\n{DERIVED_EXECUTION_QUERY_SQL}\n----\n42\n"
    );
    let outer = format!(
        "# CASE_ID: EXS-PAT-OUTER\n# QUERY_FROM_CASE: EXS-PAT-MIDDLE\n# QUERY_FROM_FILE: execution/synthetic/clause/pattern/middle.slt\nquery I\n{DERIVED_EXECUTION_QUERY_SQL}\n----\n42\n"
    );
    let explain_self = format!(
        "# CASE_ID: XPS-DEF-SELF\n# QUERY_FROM_CASE: XPS-DEF-SELF\n# QUERY_FROM_FILE: explain/synthetic/clause/define/self.slt\nstatement ok\n{DERIVED_QUERY_SQL}\n"
    );
    for (error, expected) in [
        (
            derivation_error(
                &[(
                    "test_files/execution/synthetic/clause/pattern/self.slt",
                    &execution_self,
                )],
                "test_files/execution/synthetic/clause/pattern/self.slt",
            ),
            "cannot own its own query",
        ),
        (
            derivation_error(
                &[
                    (
                        "test_files/execution/synthetic/clause/pattern/leaf.slt",
                        "# CASE_ID: EXS-PAT-LEAF\nquery I\nSELECT 42;\n----\n42\n",
                    ),
                    (
                        "test_files/execution/synthetic/clause/pattern/middle.slt",
                        &middle,
                    ),
                    (
                        "test_files/execution/synthetic/clause/pattern/outer.slt",
                        &outer,
                    ),
                ],
                "test_files/execution/synthetic/clause/pattern/outer.slt",
            ),
            "is itself derived",
        ),
        (
            derivation_error(
                &[(
                    "test_files/explain/synthetic/clause/define/self.slt",
                    &explain_self,
                )],
                "test_files/explain/synthetic/clause/define/self.slt",
            ),
            "cannot own its own query",
        ),
    ] {
        assert!(error.contains(expected), "{error}");
    }
}
