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

//! In-process multi-worker `datafusion-distributed` test cluster harness over
//! `tokio::io::duplex` gRPC channels (zero TCP ports).

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::DataFusionError;
use datafusion::error::Result;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::physical_expr::Partitioning;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::{
    Distribution, ExecutionPlan, ExecutionPlanProperties, collect,
};
use datafusion::prelude::SessionContext;
use datafusion_distributed::{
    BroadcastExec, ChannelResolver, DesiredTaskCountEvent, DesiredTaskCountEventResponse,
    DistributedExt, NetworkBroadcastExec, SessionStateBuilderExt, Worker, WorkerChannel,
    WorkerQueryContext, WorkerResolver, display_plan_ascii, grpc,
};
use futures::future::BoxFuture;
use hyper_util::rt::TokioIo;
use tempfile::TempDir;
use tokio::io::DuplexStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::{Endpoint, Server};
use url::Url;

/// In-memory [`ChannelResolver`] backed by `tokio::io::duplex` gRPC channels.
#[derive(Clone)]
pub struct InMemoryChannelResolver {
    channels: Arc<HashMap<Url, grpc::BoxCloneSyncChannel>>,
}

#[async_trait]
impl ChannelResolver for InMemoryChannelResolver {
    async fn get_worker_client_for_url(
        &self,
        url: &Url,
    ) -> Result<Box<dyn WorkerChannel>, DataFusionError> {
        let channel = self.channels.get(url).ok_or_else(|| {
            DataFusionError::Execution(format!("Unknown in-memory worker URL: {url}"))
        })?;
        Ok(grpc::create_worker_client(channel.clone()))
    }
}

/// In-memory [`WorkerResolver`] returning the cluster's synthetic worker URLs.
#[derive(Clone)]
pub struct InMemoryWorkerResolver {
    urls: Vec<Url>,
}

impl WorkerResolver for InMemoryWorkerResolver {
    fn get_urls(&self) -> Result<Vec<Url>, DataFusionError> {
        Ok(self.urls.clone())
    }
}

/// Configuration for an in-process [`DistributedCluster`].
#[derive(Debug, Clone)]
pub struct ClusterOptions {
    /// Number of isolated in-memory gRPC workers to spawn (default `4`).
    pub num_workers: usize,
    /// Hostname prefix for synthetic worker URLs (`http://{prefix}-{i}:50051`).
    pub worker_host_prefix: String,
    /// Pipe buffer capacity per `tokio::io::duplex` connection (default 2 MiB).
    pub duplex_buffer_bytes: usize,
    /// Optional per-worker [`FairSpillPool`] + dedicated `TempDir` `DiskManager` cap.
    pub memory_limit_bytes: Option<usize>,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            num_workers: 4,
            worker_host_prefix: "worker".to_string(),
            duplex_buffer_bytes: 2 * 1024 * 1024,
            memory_limit_bytes: None,
        }
    }
}

/// Callback hook constructing each worker's [`SessionState`] from the incoming
/// [`WorkerQueryContext`], the cluster's [`InMemoryChannelResolver`], and an
/// optional per-worker spill [`RuntimeEnv`].
pub type WorkerSessionHook = Arc<
    dyn Fn(
            WorkerQueryContext,
            InMemoryChannelResolver,
            Option<Arc<RuntimeEnv>>,
        ) -> BoxFuture<'static, Result<SessionState>>
        + Send
        + Sync,
>;

/// In-process multi-worker `datafusion-distributed` cluster connected over
/// `tokio::io::duplex` gRPC streams. Aborts all worker server tasks and cleans
/// up spill temp directories on [`Drop`].
pub struct DistributedCluster {
    urls: Vec<Url>,
    channels: InMemoryChannelResolver,
    handles: Vec<JoinHandle<()>>,
    _spill_dirs: Vec<TempDir>,
}

impl DistributedCluster {
    /// Spawn `opts.num_workers` isolated gRPC workers configured via `worker_hook`.
    pub fn start(opts: ClusterOptions, worker_hook: WorkerSessionHook) -> Result<Self> {
        let num_workers = opts.num_workers;
        let duplex_buffer_bytes = opts.duplex_buffer_bytes;
        let mut urls = Vec::with_capacity(num_workers);
        let mut channel_map = HashMap::with_capacity(num_workers);
        let mut receivers = Vec::with_capacity(num_workers);
        let mut spill_dirs = Vec::with_capacity(num_workers);
        let mut runtime_envs: Vec<Option<Arc<RuntimeEnv>>> =
            Vec::with_capacity(num_workers);

        for i in 0..num_workers {
            let url =
                Url::parse(&format!("http://{}-{i}:50051", opts.worker_host_prefix))
                    .map_err(|e| {
                        DataFusionError::Execution(format!("worker URL: {e}"))
                    })?;
            let (tx, rx) = mpsc::unbounded_channel::<std::io::Result<DuplexStream>>();
            let channel = Endpoint::from_shared(url.to_string())
                .map_err(|e| DataFusionError::Execution(format!("tonic endpoint: {e}")))?
                .connect_with_connector_lazy(tower::service_fn(move |_| {
                    let tx = tx.clone();
                    async move {
                        let (client, server) = tokio::io::duplex(duplex_buffer_bytes);
                        tx.send(Ok(server)).map_err(|err| {
                            std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                err.to_string(),
                            )
                        })?;
                        Ok::<_, std::io::Error>(TokioIo::new(client))
                    }
                }));
            channel_map.insert(url.clone(), grpc::BoxCloneSyncChannel::new(channel));
            urls.push(url);
            receivers.push(rx);

            if let Some(limit_bytes) = opts.memory_limit_bytes {
                let dir = TempDir::new().map_err(|e| {
                    DataFusionError::Execution(format!("create spill tempdir: {e}"))
                })?;
                let disk_manager = DiskManagerBuilder::default().with_mode(
                    DiskManagerMode::Directories(vec![dir.path().to_path_buf()]),
                );
                let env = Arc::new(
                    RuntimeEnvBuilder::new()
                        .with_memory_pool(Arc::new(FairSpillPool::new(limit_bytes)))
                        .with_disk_manager_builder(disk_manager)
                        .build()?,
                );
                spill_dirs.push(dir);
                runtime_envs.push(Some(env));
            } else {
                runtime_envs.push(None);
            }
        }

        let channels = InMemoryChannelResolver {
            channels: Arc::new(channel_map),
        };
        let mut handles = Vec::with_capacity(num_workers);
        for (rx, runtime_env) in receivers.into_iter().zip(runtime_envs) {
            let resolver = channels.clone();
            let hook = Arc::clone(&worker_hook);
            let worker = Worker::from_session_builder(move |ctx: WorkerQueryContext| {
                let resolver = resolver.clone();
                let runtime_env = runtime_env.clone();
                let hook = Arc::clone(&hook);
                hook(ctx, resolver, runtime_env)
            });
            let incoming = UnboundedReceiverStream::new(rx);
            handles.push(tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(worker.into_worker_server())
                    .serve_with_incoming(incoming)
                    .await;
            }));
        }

        Ok(Self {
            urls,
            channels,
            handles,
            _spill_dirs: spill_dirs,
        })
    }

    /// Return a [`WorkerResolver`] listing this cluster's worker URLs.
    pub fn worker_resolver(&self) -> InMemoryWorkerResolver {
        InMemoryWorkerResolver {
            urls: self.urls.clone(),
        }
    }

    /// Return a [`ChannelResolver`] connected to this cluster's workers.
    pub fn channel_resolver(&self) -> InMemoryChannelResolver {
        self.channels.clone()
    }
}

impl Drop for DistributedCluster {
    fn drop(&mut self) {
        for handle in &self.handles {
            handle.abort();
        }
    }
}

/// Standard coordinator options for distributed E2E parity suites.
#[derive(Debug, Clone)]
pub struct CoordinatorOptions {
    /// Install `datafusion-distributed`'s query planner (set `false` when the
    /// caller already called `.with_distributed_planner()`).
    pub install_distributed_planner: bool,
    /// Optional two-step shuffle fanout threshold (`Some(usize::MAX)` forces
    /// single-phase, `Some(1)` forces two-phase, `None` keeps default).
    pub two_step_threshold: Option<usize>,
    /// Enable broadcast join planning across workers.
    pub broadcast_joins: bool,
    /// Enable AQE dynamic task-count sizing (`dynamic_bytes_per_partition = 1` for tiny fixtures).
    pub dynamic_task_count: bool,
    /// File-scan bytes-per-partition override (default `Some(1)` so small Parquet fixtures split across workers).
    pub file_scan_bytes_per_partition: Option<usize>,
    /// Collect distributed operator metrics for `EXPLAIN ANALYZE`.
    pub metrics_collection: bool,
    /// Install [`distribution_task_count_guard`] on the coordinator.
    pub install_task_count_guard: bool,
}

impl Default for CoordinatorOptions {
    fn default() -> Self {
        Self {
            install_distributed_planner: true,
            two_step_threshold: None,
            broadcast_joins: true,
            dynamic_task_count: false,
            file_scan_bytes_per_partition: Some(1),
            metrics_collection: true,
            install_task_count_guard: true,
        }
    }
}

/// Attach `cluster`'s resolvers, optional distributed query planner, and
/// standard [`CoordinatorOptions`] to an already configured
/// [`SessionStateBuilder`].
pub fn apply_coordinator_options(
    builder: SessionStateBuilder,
    cluster: &DistributedCluster,
    opts: &CoordinatorOptions,
) -> Result<SessionStateBuilder> {
    let mut builder = builder
        .with_distributed_worker_resolver(cluster.worker_resolver())
        .with_distributed_channel_resolver(cluster.channel_resolver());
    if opts.install_distributed_planner {
        builder = builder.with_distributed_planner();
    }
    builder = builder
        .with_distributed_broadcast_joins(opts.broadcast_joins)?
        .with_distributed_metrics_collection(opts.metrics_collection)?;
    if let Some(threshold) = opts.two_step_threshold {
        builder =
            builder.with_distributed_two_step_shuffle_fanout_threshold(threshold)?;
    }
    if opts.install_task_count_guard {
        builder = builder
            .with_distributed_desired_task_count_handler(distribution_task_count_guard);
    }
    if let Some(bytes) = opts.file_scan_bytes_per_partition {
        builder = builder.with_distributed_file_scan_config_bytes_per_partition(bytes)?;
    }
    if opts.dynamic_task_count {
        builder = builder
            .with_distributed_dynamic_task_count(true)?
            .with_distributed_dynamic_bytes_per_partition(1)?;
    }
    Ok(builder)
}

fn is_broadcast_child(child: &dyn ExecutionPlan) -> bool {
    if child.is::<BroadcastExec>() || child.is::<NetworkBroadcastExec>() {
        return true;
    }
    child
        .downcast_ref::<CoalescePartitionsExec>()
        .is_some_and(|coalesce| {
            coalesce.fetch().is_none()
                && (coalesce.input().is::<BroadcastExec>()
                    || coalesce.input().is::<NetworkBroadcastExec>())
        })
}

/// Pin stages containing `SinglePartition` operators (except broadcast-join
/// build children), unshuffled `KeyPartitioned` operators (where DataFusion
/// omitted a local shuffle because the leaf scan has 1 partition), or
/// 1-partition operators with an absorbed global `LIMIT` (`fetch().is_some()`)
/// to a single task so `datafusion-distributed` does not split rows or multiply
/// limits across workers.
pub fn distribution_task_count_guard(
    ev: DesiredTaskCountEvent<'_>,
) -> Option<Result<DesiredTaskCountEventResponse>> {
    let reqs = ev.plan.input_distribution_requirements();
    let needs_single_task =
        reqs.per_child_distributions()
            .zip(ev.plan.children())
            .any(|(dist, child)| match dist {
                Distribution::SinglePartition => !is_broadcast_child(child.as_ref()),
                Distribution::KeyPartitioned(_) => {
                    !matches!(child.output_partitioning(), Partitioning::Hash(_, _))
                }
                Distribution::UnspecifiedDistribution => false,
                #[allow(deprecated)]
                Distribution::HashPartitioned(_) => {
                    !matches!(child.output_partitioning(), Partitioning::Hash(_, _))
                }
            });
    let absorbs_global_limit =
        ev.plan.fetch().is_some() && ev.plan.output_partitioning().partition_count() <= 1;
    (needs_single_task || absorbs_global_limit)
        .then(|| Ok(DesiredTaskCountEventResponse::exactly_one()))
}

/// Execute `sql` on both `single_node` and `distributed`, verify every substring
/// in `expected_plan_substrings` appears in `display_plan_ascii(dist_plan)`,
/// and assert identical formatted output (sorted by line when `sort_lines`).
pub async fn assert_distributed_parity(
    single_node: &SessionContext,
    distributed: &SessionContext,
    sql: &str,
    expected_plan_substrings: &[&str],
    sort_lines: bool,
) -> Result<String> {
    let single_batches = single_node.sql(sql).await?.collect().await?;
    let dist_plan = distributed.sql(sql).await?.create_physical_plan().await?;
    let dist_ascii = display_plan_ascii(dist_plan.as_ref(), false).to_string();
    for needle in expected_plan_substrings {
        assert!(
            dist_ascii.contains(needle),
            "expected `{needle}` in distributed plan:\n{dist_ascii}"
        );
    }
    let dist_batches = collect(dist_plan, distributed.task_ctx()).await?;

    let normalize =
        |batches: &[datafusion::arrow::record_batch::RecordBatch]| -> Result<String> {
            if batches.iter().all(|b| b.num_rows() == 0) {
                return Ok(String::new());
            }
            let formatted = pretty_format_batches(batches)?.to_string();
            if !sort_lines {
                return Ok(formatted);
            }
            let mut lines: Vec<&str> = formatted.lines().collect();
            if lines.len() > 4 {
                let end = lines.len() - 1;
                lines[3..end].sort_unstable();
            }
            Ok(lines.join("\n"))
        };
    let expected = normalize(&single_batches)?;
    let actual = normalize(&dist_batches)?;
    assert_eq!(
        expected, actual,
        "distributed vs single-node mismatch for SQL:\n{sql}\nplan:\n{dist_ascii}"
    );
    Ok(dist_ascii)
}
