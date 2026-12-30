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

//! Data generation, engine startup, and cleanup for query commands.
//!
//! Resolve command inputs before calling [`SubcommandSetup::initialize`]. Keep
//! initialization and command work in one result, then pass it to
//! [`SubcommandSetup::finish`] so partial initialization and command failures
//! receive the same cleanup.

use crate::cli::engines::{Engine, EngineSpec, OutputFormat};
use crate::cli::results::BenchmarkResults;
use crate::cli::shared::{
    EngineSetupContext, SetupStatement, ensure_tpc_data_verbose, start_trino_if_needed,
};
use crate::cli::{CommonArgs, EngineArgs};
use anyhow::{Context, Result};
use match_recognize_test_utils::trino_support::ManagedTrino;
use sqllogictest::Condition;
use std::collections::HashMap;
use std::time::Duration;

/// Engine configuration and resources owned by one CLI command.
pub struct SubcommandSetup {
    /// Resolved engine specifications
    pub engine_specs: Vec<EngineSpec>,
    /// Ordered list of engine display names
    pub engine_order: Vec<String>,
    /// Setup context for creating engines
    pub setup_context: EngineSetupContext,
    /// Engines retained before setup, including any partially initialized engine.
    pub initialized_engines: Vec<(String, Engine)>,
    /// Trino endpoint and any ephemeral local JVM started for this command.
    trino_owner: Option<ManagedTrino>,
}

/// Explain why SQLLogicTest conditions skip an engine, if they do.
pub fn condition_skip_reason(
    conditions: &[Condition],
    engine_name: &str,
) -> Option<String> {
    let normalized_engine = engine_name.to_lowercase();
    conditions.iter().find_map(|condition| match condition {
        Condition::SkipIf { label }
            if normalized_engine.contains(&label.to_ascii_lowercase()) =>
        {
            Some(format!("skipif {label}"))
        }
        Condition::OnlyIf { label }
            if !normalized_engine.contains(&label.to_ascii_lowercase()) =>
        {
            Some(format!("onlyif {label} (not matched)"))
        }
        _ => None,
    })
}

/// Execute one ordered test_case statement on every engine allowed by its conditions.
pub async fn execute_setup_statement(
    statement: &SetupStatement,
    engines: &[(String, Engine)],
    timeout: Duration,
) -> Result<()> {
    for (display_name, engine) in engines {
        if condition_skip_reason(&statement.conditions, engine.engine_name()).is_some() {
            continue;
        }

        let result = engine
            .execute_query(
                &statement.sql,
                OutputFormat::FullData,
                Some(&statement.file_name),
                Some(timeout),
            )
            .await
            .with_context(|| {
                format!(
                    "Setup statement in '{}' failed on engine '{display_name}'",
                    statement.file_name
                )
            })?;
        if result.is_timeout() {
            anyhow::bail!(
                "Setup statement in '{}' timed out on engine '{display_name}' after {:.1}s",
                statement.file_name,
                timeout.as_secs_f64()
            );
        }
        if let Some(error) = result.error {
            anyhow::bail!(
                "Setup statement in '{}' failed on engine '{display_name}': {error}\nSQL: {}",
                statement.file_name,
                statement.sql
            );
        }
    }

    Ok(())
}

impl SubcommandSetup {
    /// Resolve engine configuration without acquiring data or processes.
    pub fn new(engine_args: &EngineArgs, common: &CommonArgs) -> Result<Self> {
        let engine_specs = engine_args.resolve_profiles()?;

        if engine_specs.is_empty() {
            anyhow::bail!("No engines specified");
        }
        let engine_order: Vec<String> = engine_specs
            .iter()
            .map(|spec| spec.display_name())
            .collect();

        Ok(Self {
            engine_specs,
            engine_order,
            setup_context: EngineSetupContext::from_common(common),
            initialized_engines: Vec::new(),
            trino_owner: None,
        })
    }

    /// Acquire data and engines, retaining partial setup for [`Self::finish`].
    pub async fn initialize(&mut self) -> Result<()> {
        ensure_tpc_data_verbose(
            self.setup_context.dataset,
            self.setup_context.scale_factor,
        )?;
        if self.engine_specs.iter().any(EngineSpec::requires_trino) {
            let owner = start_trino_if_needed(
                self.setup_context.dataset,
                self.setup_context.scale_factor,
            )
            .await?;
            #[cfg(test)]
            let _ = super::tests::ACQUIRED_TRINO_ENDPOINT
                .try_with(|endpoint| endpoint.set(Some(owner.endpoint().clone())));
            self.setup_context.trino_endpoint = Some(owner.endpoint().clone());
            self.trino_owner = Some(owner);
        }

        println!();
        for spec in &self.engine_specs {
            let engine_name = spec.display_name();
            println!("Setting up {engine_name}...");

            let engine = self.setup_context.create_engine_from_spec(spec)?;
            self.initialized_engines.push((engine_name, engine));
            let (_, engine) = self.initialized_engines.last_mut().unwrap();
            engine.setup(&self.setup_context).await?;
        }
        println!();
        Ok(())
    }

    /// Get engine specs
    pub fn engine_specs(&self) -> &[EngineSpec] {
        &self.engine_specs
    }

    /// Get the setup context
    pub fn context(&self) -> &EngineSetupContext {
        &self.setup_context
    }

    /// Create a `BenchmarkResults` map keyed by engine display name.
    pub fn results_by_engine(&self, prefix: &str) -> HashMap<String, BenchmarkResults> {
        let mut results = HashMap::new();
        for spec in &self.engine_specs {
            let mut benchmark = BenchmarkResults::new(prefix, spec.to_profile_selector());
            benchmark.metadata.engine_version = self
                .initialized_engines
                .iter()
                .find(|(name, _)| name == &spec.display_name())
                .and_then(|(_, engine)| engine.version().map(str::to_owned));
            results.insert(spec.display_name(), benchmark);
        }
        results
    }

    /// Print engine names along with any disabled optimization flags.
    pub fn print_engines(&self) {
        println!("Engines:");
        for spec in &self.engine_specs {
            let mut info = spec.display_name();
            if spec.core == crate::cli::engines::CoreEngine::DataFusion
                && spec.flags.any_set()
            {
                let disabled = spec.flags.disabled_feature_labels();
                if !disabled.is_empty() {
                    info = format!("{} (disabled: {})", info, disabled.join(", "));
                }
            }
            println!("  - {info}");
        }
        println!();
    }

    /// Clean up engines and apply Trino policy without losing the command error.
    pub async fn finish<T>(self, result: Result<T>) -> Result<T> {
        let mut retire_trino = self
            .initialized_engines
            .iter()
            .any(|(_, engine)| engine.requires_trino_retirement());
        for (_, mut engine) in self.initialized_engines {
            if retire_trino && matches!(&engine, Engine::Trino(_)) {
                continue;
            }
            engine.cleanup().await;
            retire_trino |= engine.requires_trino_retirement();
        }

        let cleanup_result = if retire_trino {
            match self.trino_owner {
                Some(mut owner) => {
                    let external_endpoint =
                        (!owner.started_process()).then(|| owner.endpoint().clone());
                    owner.retire_after_timeout();
                    match external_endpoint {
                        None => Ok(()),
                        Some(endpoint) => Err(anyhow::anyhow!(
                            "External Trino endpoint '{endpoint}' timed out; worker termination cannot be verified. Stop this benchmark and restart the external server before reusing it"
                        )),
                    }
                }
                None => Err(anyhow::anyhow!(
                    "Timed-out Trino has no process owner; stop and restart its server before reuse"
                )),
            }
        } else {
            if let Some(owner) = self.trino_owner {
                owner.shutdown();
            }
            Ok(())
        };
        finish_result(result, cleanup_result)
    }
}

fn finish_result<T>(result: Result<T>, cleanup_result: Result<()>) -> Result<T> {
    match (result, cleanup_result) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup_error)) => {
            Err(error.context(format!("Cleanup also failed: {cleanup_error}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use match_recognize_test_utils::trino_support::TrinoEndpoint;

    #[test]
    fn finish_result_preserves_command_and_cleanup_outcomes() {
        assert_eq!(finish_result(Ok(7), Ok(())).unwrap(), 7);
        assert_eq!(
            finish_result::<()>(Err(anyhow::anyhow!("command failed")), Ok(()))
                .unwrap_err()
                .to_string(),
            "command failed"
        );
        assert_eq!(
            finish_result(Ok(()), Err(anyhow::anyhow!("cleanup failed")))
                .unwrap_err()
                .to_string(),
            "cleanup failed"
        );
        let error = finish_result::<()>(
            Err(anyhow::anyhow!("command failed")),
            Err(anyhow::anyhow!("cleanup failed")),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "Cleanup also failed: cleanup failed");
        assert_eq!(error.root_cause().to_string(), "command failed");
    }

    #[test]
    fn setup_and_engine_construction_do_not_acquire_resources() {
        let mut setup = SubcommandSetup::new(
            &EngineArgs {
                profiles: vec!["trino".to_string()],
            },
            &CommonArgs::default(),
        )
        .unwrap();
        assert!(setup.trino_owner.is_none());
        assert!(setup.initialized_engines.is_empty());
        assert!(setup.setup_context.trino_endpoint.is_none());

        setup.setup_context.trino_endpoint =
            Some(TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap());
        let engine = setup
            .setup_context
            .create_engine_from_spec(&setup.engine_specs[0])
            .unwrap();
        assert!(matches!(engine, Engine::Trino(_)));
        assert!(setup.trino_owner.is_none());
        assert!(setup.initialized_engines.is_empty());
    }

    #[test]
    fn duckdb_selection_uses_its_core_name_without_requiring_trino() {
        let setup = SubcommandSetup::new(
            &EngineArgs {
                profiles: vec!["duckdb@native".to_string()],
            },
            &CommonArgs::default(),
        )
        .unwrap();
        assert!(!setup.engine_specs[0].requires_trino());
        let engine = setup
            .setup_context
            .create_engine_from_spec(&setup.engine_specs[0])
            .unwrap();
        assert!(matches!(engine, Engine::DuckDb(_)));
        assert_eq!(engine.engine_name(), "DuckDB");
        assert!(setup.setup_context.trino_endpoint.is_none());
        assert!(setup.trino_owner.is_none());
        for (condition, skipped) in [
            (
                Condition::SkipIf {
                    label: "duckdb".into(),
                },
                true,
            ),
            (
                Condition::OnlyIf {
                    label: "duckdb".into(),
                },
                false,
            ),
            (
                Condition::OnlyIf {
                    label: "datafusion".into(),
                },
                true,
            ),
        ] {
            assert_eq!(
                condition_skip_reason(&[condition], engine.engine_name()).is_some(),
                skipped
            );
        }
    }
}
