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

//! Complete generated SQL results compared with the calibrated raw-pattern model.

use match_recognize_test_utils::engines::{DataFusionEngineFlag, DataFusionEngineFlags};
use match_recognize_test_utils::fuzzer::QueryGenerator;

#[path = "support/confidence.rs"]
mod confidence;
#[path = "support/precedence_oracle.rs"]
mod precedence_oracle;
use confidence::{ConfidenceContextBuilder, TestResult, run_query_lines};
use precedence_oracle::expected_rows;

const VARIANTS: [Option<DataFusionEngineFlag>; 2] =
    [None, Some(DataFusionEngineFlag::NoCpath)];

#[tokio::test(flavor = "multi_thread")]
async fn generated_precedence_matches_reference() -> TestResult<()> {
    for flag in VARIANTS {
        let variant = flag.map(DataFusionEngineFlag::name).unwrap_or("default");
        for batch_size in [1, 3] {
            let ctx = ConfidenceContextBuilder::new(
                batch_size,
                2,
                DataFusionEngineFlags::from_flags(flag).to_mr_config(),
            )
            .build()
            .await?;
            for seed in 0..64 {
                let mut generator = QueryGenerator::new_with_mode(seed, true);
                let sql = generator.generate_query();
                let expected = expected_rows(generator.precedence_case().unwrap());
                let label = format!("seed-{seed}-{variant}-batch-{batch_size}");
                let actual = run_query_lines(&ctx, &sql, &label).await;
                if !actual.as_ref().is_ok_and(|rows| *rows == expected) {
                    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../target/match-recognize-fuzz-corpus/reference");
                    std::fs::create_dir_all(&path)?;
                    std::fs::write(
                        path.join(format!("{label}.sql")),
                        format!(
                            "-- {label}\n-- expected: {expected:?}\n-- actual: {actual:?}\n{sql};\n"
                        ),
                    )?;
                }
                assert_eq!(actual?, expected, "{label}\n{sql}");
            }
        }
    }
    Ok(())
}
