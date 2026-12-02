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

//! DataFusion engine construction and configuration application.

use super::*;

pub struct DataFusionEngine {
    pub(super) ctx: Option<SessionContext>,
    mr_config: MatchRecognizeConfig,
}

impl DataFusionEngine {
    #[cfg(test)]
    pub(crate) fn with_context(ctx: SessionContext) -> Self {
        Self {
            ctx: Some(ctx),
            mr_config: MatchRecognizeConfig::default(),
        }
    }

    /// Create a new DataFusionEngine with custom MATCH_RECOGNIZE configuration
    pub fn with_config(mr_config: MatchRecognizeConfig) -> Self {
        Self {
            ctx: None,
            mr_config,
        }
    }

    async fn explain_regular(
        &self,
        ctx: &SessionContext,
        sql: &str,
        query_name: Option<&str>,
    ) -> Result<QueryResult> {
        let start = Instant::now();
        let explain_sql = format!("EXPLAIN {}", sql.trim().trim_end_matches(';'));
        let df = ctx.sql(&explain_sql).await?;
        let batches = df.collect().await?;
        let elapsed = start.elapsed();

        let mut output = String::new();
        for batch in &batches {
            let plan_types = batch.column(0).as_any().downcast_ref::<StringArray>();
            let plans = batch.column(1).as_any().downcast_ref::<StringArray>();

            if let (Some(types), Some(plans)) = (plan_types, plans) {
                for i in 0..types.len() {
                    let plan_type = types.value(i);
                    let plan = plans.value(i);
                    output.push_str(&format!("{plan_type}:\n{plan}\n"));
                }
            }
        }

        Ok(QueryResult::new(elapsed)
            .with_query_name(query_name)
            .with_explain_output(output))
    }

    pub(super) async fn setup(&mut self, setup: &EngineSetupContext) -> Result<()> {
        let ctx = setup_datafusion_context_for_cli(setup, self.mr_config.clone())?;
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

        let start = Instant::now();
        let execute = async {
            if matches!(&format, OutputFormat::Explain { analyze: false, options }
                if options.format == ExplainPlanFormat::Text)
            {
                return self.explain_regular(ctx, sql, query_name).await;
            }
            let plan = async { ctx.sql(sql).await.map_err(anyhow::Error::from) };
            match &format {
                OutputFormat::Benchmark => {
                    let physical_plan = plan.await?.create_physical_plan().await?;
                    let stream = datafusion::physical_plan::execute_stream(
                        Arc::clone(&physical_plan),
                        ctx.task_ctx(),
                    )?;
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
                        "Logical Plan",
                    )
                    .await
                }
            }
        };
        with_execution_timeout(&format, timeout, execute).await
    }

    pub(super) fn engine_name(&self) -> &str {
        "DataFusion"
    }
}
