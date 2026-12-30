<!--
Licensed under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.

This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.
-->

# `datafusion-sql-testing`

Unpublished (`publish = false`), match-recognize-free internal testing,
benchmarking, distributed E2E, and SQL reference-engine harness for Apache
DataFusion.

## Feature matrix

| Feature | Default | Purpose |
| --- | :---: | --- |
| *(base)* | Yes | `perf` (Linux `perf_event_open`), `rng` (`SplitMix64`), `compare` (`Exact`/`Approx`, `CellKind`, `MaterializedRows`, `append_record_batch_rows`, `append_trino_json_rows`, `batches_to_text_rows`, `normalize`, `ResultDigest`), `contracts` (operator/metric/spill inspection, `BoundedFailureCollector`), `bench` (counterbalanced stats, `CliMemoryLimit`, OOM classification), `staging` |
| `parquet` | No | Parquet single-file and multi-shard writers (`staging::write_parquet`, `write_parquet_shards`) |
| `sqllogictest` | No | Unified `SltRunner` (`run_cli`), `SessionSltDb`, `SqlSession` hook, `run_slt_file`, atomic timeout-safe `complete_slt_file`, `validate_complete_includes`, `ProgressHeartbeat`, task-local `HARNESS_TIMEOUT` helpers, strict/wildcard column validators, `validate_explain_output`, numeric/interval validators, `scratch` (plus `slt::duckdb` / `slt::trino` `AsyncDB` bridges when combined with `engine-duckdb` / `engine-trino`) |
| `distributed` | No | In-process zero-TCP `datafusion-distributed` duplex cluster (`DistributedCluster`, `CoordinatorOptions`, `apply_coordinator_options`, `distribution_task_count_guard`, `assert_distributed_parity`) |
| `engine-process` | No | `JsonLineWorker`, embedded `worker_common.py`, descendant cleanup, and `CgroupMemoryConfig` (`systemd-run --user --scope` OOM containment) |
| `engine-duckdb` | No | Unified `ManagedDuckDb` (standalone embedded Arrow-IPC `duckdb_worker.py`, count-only benchmark mode, `execute`/`execute_with_options`/`reset_or_restart`, configurable `init_sql`/`verify_sql`) |
| `engine-postgres` | No | Unified `ManagedPostgres` (`PostgresConfig::from_install_or_env`, custom `bin`/`lib` directories, `LD_LIBRARY_PATH`, root→`nobody` staging, `statement_timeout`, `COPY` / `copy_reader`) |
| `engine-trino` | No | Lean Trino harness: ephemeral direct-JVM launcher (`TrinoConfig`, `ManagedTrino::start` / `start_ephemeral` / `connect_external` / `retire_after_timeout`), `TRINO_URI` & `TRINO_JAVA_HOME` support, extra catalogs/connectors, `/v1/statement` HTTP client (`TrinoCollectedRows`, `reqwest` without default TLS), and `TrinoEndpoint` |
| `cli` | No | `OutputWriter`, path-alias guard, and ANSI-safe display formatting |
