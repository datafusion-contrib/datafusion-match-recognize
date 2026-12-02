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

//! Shared conversion from the independent precedence model to SQL result rows.

use datafusion_match_recognize::test_support::{EndPolicy, all_matches_with_policy};
use match_recognize_test_utils::fuzzer::PrecedenceCase;

pub(crate) fn expected_rows(case: &PrecedenceCase) -> Vec<String> {
    let mut expected = Vec::new();
    for (partition, rows) in case.partitions.iter().enumerate() {
        let truth = rows
            .iter()
            .map(|flags| {
                flags
                    .iter()
                    .zip(['A', 'B', 'C'])
                    .filter_map(|(set, name)| set.then_some(name))
                    .collect::<String>()
            })
            .collect::<Vec<_>>();
        let truth = truth.iter().map(String::as_str).collect::<Vec<_>>();
        for row in all_matches_with_policy(&case.pattern, &truth, EndPolicy::PartitionEnd)
        {
            let seq = if row.row == rows.len() {
                "NULL".to_string()
            } else {
                (row.row + 1).to_string()
            };
            expected.push(format!(
                "{} {seq} {} {}",
                partition + 1,
                row.match_number,
                row.classifier.as_deref().unwrap_or("NULL")
            ));
        }
    }
    expected.sort();
    expected
}
