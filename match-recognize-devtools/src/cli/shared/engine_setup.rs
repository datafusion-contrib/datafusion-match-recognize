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

//! Shared data and engine setup helpers for matchtool subcommands.

use crate::cli::CommonArgs;
use crate::cli::engines::{
    CoreEngine, DataFusionEngine, DuckDbEngine, Engine, EngineSpec, SubstraitEngine,
    TrinoEngine,
};
use datafusion::execution::memory_pool::MemoryPool;
use match_recognize_test_utils::tpc_data::{
    TpcDataset, ensure_tpc_data, workspace_tpc_data_path,
};
use match_recognize_test_utils::trino_support::{
    ManagedTrino, TrinoEndpoint, TrinoEndpointInput,
};
use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Ensure generated TPC-derived data exists with verbose progress output.
pub fn ensure_tpc_data_verbose(
    dataset: TpcDataset,
    scale_factor: f64,
) -> anyhow::Result<PathBuf> {
    print!("Checking {} data (SF={})...", dataset.label(), scale_factor);
    io::stdout().flush().ok();
    let start = Instant::now();
    ensure_tpc_data(dataset, scale_factor).map_err(|e| anyhow::anyhow!("{e}"))?;
    let data_path = workspace_tpc_data_path(dataset, scale_factor);
    println!(
        " done! ({}) ({:.2}s)\n",
        data_path.display(),
        start.elapsed().as_secs_f64()
    );
    Ok(data_path)
}

/// Common setup context for CLI tools that use engines.
#[derive(Debug, Clone)]
pub struct EngineSetupContext {
    pub dataset: TpcDataset,
    pub partitions: usize,
    pub batch_size: Option<usize>,
    pub(crate) memory_pool: Arc<dyn MemoryPool>,
    pub query_timeout: Duration,
    pub scale_factor: f64,
    pub trino_endpoint: Option<TrinoEndpoint>,
}

impl EngineSetupContext {
    /// Create a setup context from CommonArgs.
    pub fn from_common(common: &CommonArgs) -> Self {
        Self {
            dataset: common.dataset,
            partitions: common.partitions_or_default(),
            batch_size: common.batch_size,
            memory_pool: common.memory_limit.create_pool(),
            query_timeout: Duration::from_secs_f64(common.timeout),
            scale_factor: common.scale_factor,
            trino_endpoint: None,
        }
    }

    /// Construct an engine without initializing its data or session.
    pub fn create_engine_from_spec(&self, spec: &EngineSpec) -> anyhow::Result<Engine> {
        match spec.core {
            CoreEngine::DataFusion => Ok(Engine::DataFusion(
                DataFusionEngine::with_config(spec.flags.to_mr_config()),
            )),
            CoreEngine::Substrait => Ok(Engine::Substrait(SubstraitEngine::default())),
            CoreEngine::DuckDb => Ok(Engine::DuckDb(DuckDbEngine::new())),
            CoreEngine::Trino => {
                let endpoint = self.trino_endpoint.clone().ok_or_else(|| {
                    anyhow::anyhow!(
                        "Trino engine requested without an initialized Trino endpoint"
                    )
                })?;
                // This engine owns and drops its schema on a shared endpoint.
                let schema_name = format!("matchtool_{:032x}", rand::random::<u128>());
                Ok(Engine::Trino(TrinoEngine::with_config(
                    schema_name,
                    endpoint,
                )))
            }
        }
    }
}

pub async fn start_trino_if_needed(
    dataset: TpcDataset,
    scale_factor: f64,
) -> anyhow::Result<ManagedTrino> {
    let start = Instant::now();
    let input = match env::var("TRINO_URI") {
        Ok(uri) => TrinoEndpointInput::External(TrinoEndpoint::try_new(uri)?),
        Err(env::VarError::NotPresent) => {
            let memory_limit =
                crate::cli::trino_memory_for_dataset_scale(dataset, scale_factor);
            println!(
                "Preparing local Trino with a requested memory limit of {memory_limit}."
            );
            TrinoEndpointInput::LocalManaged {
                label: "trino-benchmark".to_string(),
                memory_limit,
            }
        }
        Err(error) => anyhow::bail!("TRINO_URI is not valid Unicode: {error}"),
    };
    let owner = ManagedTrino::acquire(input).await?;
    let action = if owner.started_process() {
        "Started"
    } else {
        "Using"
    };
    println!(
        "{action} Trino at {} ({:.2}s)\n",
        owner.endpoint(),
        start.elapsed().as_secs_f64()
    );

    Ok(owner)
}
