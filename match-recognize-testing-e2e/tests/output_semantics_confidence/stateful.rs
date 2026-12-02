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

use super::support::*;

#[tokio::test(flavor = "multi_thread")]
async fn static_output_is_invariant_under_optional_define_configuration() -> TestResult<()>
{
    // Shared output tests own the complete mode/empty/exclusion table.
    // This one-row summary witness checks that DEFINE settings stay inert.
    let case = ONE_ROW_LOW_STAR_HIGH_PLUS;
    for mode in ["deferred", "accumulator", "without-extraction"] {
        let mut config = MatchRecognizeConfig::default();
        match mode {
            "deferred" => config.diagnostics.disable_managed_aggregates = true,
            "accumulator" => config.diagnostics.disable_register_aggregate_backend = true,
            _ => config.diagnostics.disable_static_extraction = true,
        }
        let context = output_context_builder(2, 4, config).build().await?;
        confidence::assert_static_query(
            &context,
            case.query,
            case.expected_rows,
            &format!("{} under {mode}", case.name),
        )
        .await?;
    }
    Ok(())
}
