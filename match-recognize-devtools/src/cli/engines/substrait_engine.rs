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

//! MATCH_RECOGNIZE-aware Substrait round-trip engine.

use super::*;
use match_recognize_test_utils::engines::substrait::{
    prepare_substrait_plan, prepare_substrait_plan_with_input,
};

#[derive(Default)]
pub struct SubstraitEngine {
    pub(super) ctx: Option<SessionContext>,
}

impl SubstraitEngine {
    #[cfg(test)]
    pub(crate) fn with_context(ctx: SessionContext) -> Self {
        Self { ctx: Some(ctx) }
    }

    pub(super) async fn setup(&mut self, setup: &EngineSetupContext) -> Result<()> {
        let ctx =
            setup_datafusion_context_for_cli(setup, MatchRecognizeConfig::default())?;
        register_tpc_tables(&ctx, setup.dataset, setup.scale_factor).await?;
        self.ctx = Some(ctx);
        Ok(())
    }

    pub(super) async fn execute_query(
        &self,
        sql: &str,
        format: OutputFormat,
        query_name: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> Result<QueryResult> {
        let ctx = self.ctx.as_ref().expect("Engine not initialized");
        let capture_input = matches!(
            &format,
            OutputFormat::Explain {
                options: ExplainRenderOptions {
                    format: ExplainPlanFormat::Text,
                    ..
                },
                ..
            }
        );
        let mut input_json = None;

        let start = Instant::now();
        let plan = async {
            let executable_plan = if capture_input {
                let (plan, input) = prepare_substrait_plan_with_input(ctx, sql).await;
                input_json = input;
                plan?
            } else {
                prepare_substrait_plan(ctx, sql).await?
            };
            ctx.execute_logical_plan(executable_plan)
                .await
                .map_err(anyhow::Error::from)
        };
        let execute = async {
            match &format {
                OutputFormat::Benchmark => {
                    let stream = plan.await?.execute_stream().await?;
                    drain_benchmark_stream(stream, start, query_name).await
                }
                OutputFormat::FullData => {
                    execute_full_data(plan.await?, start, query_name).await
                }
                OutputFormat::Explain { analyze, options } => {
                    execute_physical_explain(
                        plan,
                        start,
                        query_name,
                        *analyze,
                        options,
                        timeout,
                        "Logical Plan after Substrait round-trip",
                    )
                    .await
                }
            }
        };
        let result = with_execution_timeout(&format, timeout, execute).await;
        attach_substrait_input_plan(result, input_json)
    }

    pub(super) fn engine_name(&self) -> &str {
        "Substrait"
    }
}

fn attach_substrait_input_plan(
    result: Result<QueryResult>,
    input_json: Option<String>,
) -> Result<QueryResult> {
    match (result, input_json) {
        (Ok(mut result), Some(input)) => {
            if let Some(output) = result.explain_output.as_mut() {
                *output = format!("Substrait input plan (JSON):\n{input}\n\n{output}");
            }
            Ok(result)
        }
        (Err(error), Some(input)) => Err(error.context(format!(
            "Substrait input plan (JSON):\n{input}\n\nSubstrait import or execution failed"
        ))),
        (result, _) => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn setup_statements_pass_through_before_query_roundtrip() {
        let setup = EngineSetupContext::from_common(&crate::cli::CommonArgs {
            partitions: Some(1),
            ..Default::default()
        });
        let ctx =
            setup_datafusion_context_for_cli(&setup, MatchRecognizeConfig::default())
                .unwrap();
        let engine = SubstraitEngine::with_context(ctx);

        for sql in [
            "CREATE TABLE substrait_setup (part INT, ord INT, metric INT)",
            "INSERT INTO substrait_setup VALUES (1, 1, 5), (1, 2, 15), (1, 3, 20)",
        ] {
            engine
                .execute_query(sql, OutputFormat::FullData, None, None)
                .await
                .unwrap();
        }

        let sql = "SELECT part, start_ord, match_no
                 FROM substrait_setup
                 MATCH_RECOGNIZE (
                     PARTITION BY part
                     ORDER BY ord
                     MEASURES
                         FIRST(A.ord) AS start_ord,
                         MATCH_NUMBER() AS match_no
                     ONE ROW PER MATCH
                     PATTERN (A+)
                     DEFINE A AS metric >= 10
                 )
                 ORDER BY part, match_no";
        let result = engine
            .execute_query(sql, OutputFormat::FullData, None, None)
            .await
            .unwrap();

        assert_eq!(
            result.rows,
            Some(vec![vec!["1".into(), "2".into(), "1".into()]])
        );

        let result = engine
            .execute_query(
                sql,
                OutputFormat::Explain {
                    analyze: true,
                    options: ExplainRenderOptions::default(),
                },
                None,
                None,
            )
            .await
            .unwrap();
        let output = result.explain_output.unwrap();
        let (input, plans) = output
            .strip_prefix("Substrait input plan (JSON):\n")
            .unwrap()
            .split_once("\n\nLogical Plan after Substrait round-trip:\n")
            .unwrap();
        let input: serde_json::Value = serde_json::from_str(input).unwrap();
        assert!(input["relations"].is_array(), "{input}");
        assert!(
            input["expectedTypeUrls"]
                .as_array()
                .unwrap()
                .iter()
                .any(|url| url.as_str().unwrap().ends_with(".MatchRecognizeRel"))
        );
        assert!(plans.contains("Physical Plan with Metrics"), "{plans}");
        assert!(plans.contains("output_rows=1"), "{plans}");
    }

    #[tokio::test]
    async fn non_analyze_text_explain_timeout_leaves_explain_output_none() {
        let format = OutputFormat::Explain {
            analyze: false,
            options: ExplainRenderOptions::default(),
        };
        let timed_out =
            with_execution_timeout(&format, Some(Duration::ZERO), std::future::pending())
                .await;
        let result =
            attach_substrait_input_plan(timed_out, Some("{\"relations\":[]}".into()))
                .unwrap();
        assert!(result.is_timeout());
        assert!(result.explain_output.is_none());

        let populated = Ok(QueryResult::new(Duration::from_millis(5))
            .with_explain_output("Logical Plan after Substrait round-trip:\nProjection"));
        let result =
            attach_substrait_input_plan(populated, Some("{\"relations\":[]}".into()))
                .unwrap();
        assert!(!result.is_timeout());
        assert_eq!(
            result.explain_output.as_deref(),
            Some(
                "Substrait input plan (JSON):\n{\"relations\":[]}\n\nLogical Plan after Substrait round-trip:\nProjection"
            )
        );
    }
}
