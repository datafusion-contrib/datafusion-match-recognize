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

//! Match-aware DEFINE cases for CLI previews and Trino comparisons.

use crate::cli::Cli;
use clap::Parser;
use serial_test::serial;

pub(crate) const TRINO_RUNNING_AGGREGATES: (&str, &[&[&str]]) = (
    "WITH input(seq, amount) AS (
                 VALUES (1, 2), (2, 3), (3, 7), (4, 1), (5, 4)
             )
             SELECT first_seq, last_seq, total
             FROM input
             MATCH_RECOGNIZE (
                 ORDER BY seq
                 MEASURES FIRST(A.seq) AS first_seq,
                          LAST(A.seq) AS last_seq,
                          SUM(A.amount) AS total
                 ONE ROW PER MATCH
                 AFTER MATCH SKIP PAST LAST ROW
                 PATTERN (A+)
                 DEFINE A AS COUNT(A.*) <= 2 AND SUM(A.amount) <= 6
             )
             ORDER BY first_seq",
    &[&["1", "2", "5"], &["4", "5", "5"]],
);

#[tokio::test(flavor = "multi_thread")]
#[serial]
async fn candidate_history_preview_preserves_global_order() {
    let sql = "WITH t(p, ord, v) AS (VALUES (2, 1, 20), (1, 1, 10), (2, 2, 21), (1, 2, 11)) SELECT p * 10 + mn AS n FROM t MATCH_RECOGNIZE (PARTITION BY p ORDER BY ord MEASURES MATCH_NUMBER() AS mn ONE ROW PER MATCH PATTERN (A) DEFINE A AS ARRAY_LENGTH(ARRAY_AGG(A.v)) >= 1) ORDER BY p DESC, mn DESC";
    let cli = Cli::try_parse_from([
        "mt",
        "run",
        "-e",
        "default",
        "-e",
        "substrait",
        "--max-rows",
        "2",
        "-p",
        "1",
        "-q",
        sql,
    ])
    .unwrap();
    let results = tokio::time::timeout(std::time::Duration::from_secs(60), cli.run())
        .await
        .unwrap()
        .unwrap()
        .into_run()
        .unwrap();
    for engine in ["DataFusion", "Substrait round-trip"] {
        let result = &results.results[engine].queries[0];
        assert!(result.is_success(), "{engine}: {result:?}");
        assert_eq!(result.rows.as_ref().unwrap(), &[vec!["22"], vec!["21"]]);
    }
}
