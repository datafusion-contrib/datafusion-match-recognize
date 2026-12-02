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

//! Focused tests for source-snapshot rewriting and include handling.

use super::{MockPlannerContext, run_snapshot_test};
use crate::engines::common::TestFile;
use crate::test_support::test_tree;
use datafusion::common::TableReference;
use datafusion::logical_expr::planner::ContextProvider;
use std::fs;

#[test]
fn unsupported_snapshot_table_lookup_keeps_context_and_table_name() {
    let context = MockPlannerContext::new();
    let error = match context.get_table_source(TableReference::bare("orders")) {
        Ok(_) => panic!("table lookup unexpectedly succeeded"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("source-snapshot mock planner"));
    assert!(error.contains("orders"));
}

#[test]
fn complete_snapshots_replace_stale_bodies_and_preserve_headers_and_order() {
    let contents = "\
# CASE_ID: RW-TEST-001
# DIMENSIONS: feature=source-adapter; dataset=synthetic; risk=canonicalization
SELECT * FROM events MATCH_RECOGNIZE (
  MEASURES A.price AS price, 'before define after' AS label
  ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A) DEFINE A AS true
)
----
stale first body

# CASE_ID: RW-TEST-002
SELECT * FROM t MATCH_RECOGNIZE (MEASURES LEAD(price) AS next_price PATTERN (B) DEFINE B AS true)
----
ERROR: stale second diagnostic
";
    let tree = test_tree(&[("multi_case.srt", contents)]);
    let snapshot = tree.path().join("multi_case.srt");
    let file = TestFile::new(snapshot.clone(), tree.path()).unwrap();
    assert_eq!(run_snapshot_test(&file, true).unwrap(), 2);
    assert_eq!(
        fs::read_to_string(snapshot).unwrap(),
        "\
# CASE_ID: RW-TEST-001
# DIMENSIONS: feature=source-adapter; dataset=synthetic; risk=canonicalization
SELECT * FROM events MATCH_RECOGNIZE (
  MEASURES A.price AS price, 'before define after' AS label
  ALL ROWS PER MATCH AFTER MATCH SKIP PAST LAST ROW PATTERN (A) DEFINE A AS true
)
----
ROWS PER MATCH
  ALL ROWS PER MATCH SHOW EMPTY MATCHES
AFTER MATCH SKIP
  PAST LAST ROW
PATTERN
  A
SYMBOLS
  A
MEASURES
  price := A.price
  label := 'before define after'
DEFINE
  A := true

# CASE_ID: RW-TEST-002
SELECT * FROM t MATCH_RECOGNIZE (MEASURES LEAD(price) AS next_price PATTERN (B) DEFINE B AS true)
----
ERROR: Error during planning: LEAD not allowed in MEASURES. Use NEXT instead.
"
    );
    assert_eq!(run_snapshot_test(&file, false).unwrap(), 2);
}

#[test]
fn complete_mode_for_include_wrapper_writes_included_leaf() {
    let contents = r#"SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)
----
stale output
"#;
    let tree = test_tree(&[
        ("included.srt", contents),
        ("wrapper.srt", "include included.srt\n"),
    ]);
    let dir = tree.path();
    let wrapper = tree.path().join("wrapper.srt");
    let included = tree.path().join("included.srt");

    let snapshot_file = TestFile::new(wrapper.clone(), dir).expect("valid snapshot file");

    assert_eq!(
        run_snapshot_test(&snapshot_file, true).expect("complete include wrapper"),
        1
    );

    let wrapper_contents = fs::read_to_string(&wrapper).expect("read wrapper");
    let included_contents = fs::read_to_string(&included).expect("read included");
    assert_eq!(wrapper_contents, "include included.srt\n");
    assert!(included_contents.starts_with(
        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n----\n"
    ));
    assert!(!included_contents.contains("stale output"));
    assert_eq!(
        run_snapshot_test(&snapshot_file, false)
            .expect("check completed include wrapper"),
        1
    );
}
