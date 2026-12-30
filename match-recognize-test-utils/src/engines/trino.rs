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

//! Runs `MATCH_RECOGNIZE` SQL logic tests against Trino using
//! [`datafusion_sql_testing::slt::trino`].
//!
//! Pass `--trino` to select the Trino test engine. Set `TRINO_URI` to point
//! that run to an externally managed server. If the variable is unset,
//! [`ManagedTrino`] handles local server acquisition and cleanup.

use std::sync::Arc;
use std::time::Duration;

use datafusion::common::{DataFusionError, Result};
use datafusion_sql_testing::slt::trino::{TrinoRun, TrinoSltDb};
use datafusion_sql_testing::slt::{FileExecutionResult, TestStats};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use log::info;
use sqllogictest::Validator;
use uuid::Uuid;

use crate::engines::TestCaseRoots;
use crate::engines::common::{
    SqllogictestFileMode, SqllogictestFileRunInput, finish_suite_result,
    run_sqllogictest_file,
};
use crate::engines::discovery::{TestFile, discover_test_files};
use crate::engines::sqllogic::{result_validator, with_numeric_columns};
use crate::engines::suite::run_test_suite;
use crate::tpc_data::{TpcDataset, test_file_tpc_dataset, workspace_root};
use crate::trino_support::{
    ManagedTrino, client::execute_trino_statement, http_client, mr_trino_config,
    quote_trino_identifier, setup_trino_dataset_tables,
};

// -------------------------------------------------------------------------
// Test execution
// -------------------------------------------------------------------------

pub async fn run_tests(
    options: &crate::engines::Options,
    roots: &TestCaseRoots,
) -> Result<TestStats> {
    env_logger::try_init().ok();

    let complete = options.complete;
    let query_timeout = options.timeout;
    let selected_test_files = discover_test_files(roots.test_root(), options)?;
    let setup_requirements = setup_requirements_for_test_files(&selected_test_files)?;
    let owner = initialize_trino(options, setup_requirements.requires_tpcds).await?;
    let lifecycle = Arc::new(TrinoRun::new(owner));
    let schemas = Arc::new(TrinoSuiteSchemas::new(setup_requirements));

    let suite_result = async {
        for dataset in [TpcDataset::Tpch, TpcDataset::Tpcds] {
            if let Some(schema) = schemas.for_dataset(dataset) {
                let scale_factor = dataset.default_scale_factor();
                eprintln!(
                    "Running one-time setup for {} tables (SF {scale_factor})...",
                    dataset.label()
                );
                setup_trino_dataset_tables(
                    dataset,
                    lifecycle.endpoint().as_str(),
                    schema,
                    scale_factor,
                )
                .await?;
            }
        }
        eprintln!("Setup complete!");

        let lifecycle_for_files = Arc::clone(&lifecycle);
        let schemas_for_files = Arc::clone(&schemas);
        let validator = result_validator(options.exact_numerics);
        let run_single =
            move |test_file: TestFile, m: MultiProgress, m_style: ProgressStyle| {
                let lifecycle = Arc::clone(&lifecycle_for_files);
                let schemas = Arc::clone(&schemas_for_files);

                async move {
                    let mode = if complete {
                        SqllogictestFileMode::Complete
                    } else {
                        SqllogictestFileMode::Check
                    };
                    let result = with_numeric_columns(run_file(
                        test_file,
                        validator,
                        m,
                        m_style,
                        mode,
                        query_timeout,
                        Arc::clone(&lifecycle),
                        schemas,
                    ))
                    .await;
                    lifecycle.retire_on_timeout(result).await
                }
            };

        run_test_suite(options, roots, selected_test_files, run_single).await
    }
    .await;
    let suite_result = lifecycle.retire_on_timeout(suite_result).await;
    let suite_result =
        finish_suite_result(suite_result, schemas.cleanup(&lifecycle).await);
    finish_suite_result(suite_result, lifecycle.finish().await)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct TrinoSetupRequirements {
    requires_tpch: bool,
    requires_tpcds: bool,
}

fn setup_requirements_for_test_files(
    files: &[TestFile],
) -> Result<TrinoSetupRequirements> {
    let mut requirements = TrinoSetupRequirements::default();
    for file in files {
        match test_file_tpc_dataset(&file.path, &file.relative_path)? {
            Some(TpcDataset::Tpch) => requirements.requires_tpch = true,
            Some(TpcDataset::Tpcds) => requirements.requires_tpcds = true,
            None => {}
        }
    }
    Ok(requirements)
}

#[derive(Default)]
struct TrinoSuiteSchemas {
    tpch: Option<String>,
    tpcds: Option<String>,
}

impl TrinoSuiteSchemas {
    fn new(requirements: TrinoSetupRequirements) -> Self {
        let id = Uuid::new_v4().simple();
        Self {
            tpch: requirements
                .requires_tpch
                .then(|| format!("mr_suite_{id}_tpch")),
            tpcds: requirements
                .requires_tpcds
                .then(|| format!("mr_suite_{id}_tpcds")),
        }
    }

    fn for_dataset(&self, dataset: TpcDataset) -> Option<&str> {
        match dataset {
            TpcDataset::Tpch => self.tpch.as_deref(),
            TpcDataset::Tpcds => self.tpcds.as_deref(),
        }
    }

    async fn cleanup(&self, lifecycle: &TrinoRun) -> Result<()> {
        if (self.tpch.is_none() && self.tpcds.is_none()) || lifecycle.is_timed_out() {
            return Ok(());
        }
        let client = http_client(30)?;
        let mut cleanup = Ok(());
        for schema in [&self.tpch, &self.tpcds].into_iter().flatten() {
            let result = lifecycle.drop_schema(&client, schema).await;
            cleanup = finish_suite_result(cleanup, result);
        }
        cleanup
    }
}

/// A self-contained file owns its schema, shared by all of its connections.
/// TPC test_cases retain the suite's shared, pre-populated schema.
#[allow(clippy::too_many_arguments)]
async fn run_file(
    test_file: TestFile,
    validator: Validator,
    mp: MultiProgress,
    mp_style: ProgressStyle,
    mode: SqllogictestFileMode,
    query_timeout: Duration,
    lifecycle: Arc<TrinoRun>,
    schemas: Arc<TrinoSuiteSchemas>,
) -> Result<FileExecutionResult> {
    lifecycle.ensure_usable()?;
    let endpoint = lifecycle.endpoint();
    let dataset = test_file_tpc_dataset(&test_file.path, &test_file.relative_path)?;
    let schema_name = match dataset {
        Some(dataset) => schemas
            .for_dataset(dataset)
            .ok_or_else(|| {
                DataFusionError::Internal(format!("missing {dataset:?} suite schema"))
            })?
            .to_owned(),
        None => memory_schema_for_file(),
    };
    info!(
        "Running Trino test_case {} in memory.{schema_name}",
        test_file.relative_path.display()
    );

    let cleanup_client = if dataset.is_none() {
        let client = http_client(30)?;
        execute_trino_statement(
            &client,
            endpoint.as_str(),
            &format!(
                "CREATE SCHEMA memory.{}",
                quote_trino_identifier(&schema_name)
            ),
            &schema_name,
        )
        .await?;
        Some(client)
    } else {
        None
    };

    let connection_schema = schema_name.clone();
    let connection_lifecycle = Arc::clone(&lifecycle);
    let ws_root = workspace_root();
    let make_connection = move |_relative_path, pb: ProgressBar| {
        let schema = connection_schema.clone();
        let lifecycle = Arc::clone(&connection_lifecycle);
        let ws_root = ws_root.clone();
        async move {
            Ok::<_, DataFusionError>(
                TrinoSltDb::connect(schema, query_timeout, lifecycle)
                    .await?
                    .with_workspace_root(ws_root)
                    .with_on_query(move || pb.inc(1)),
            )
        }
    };
    let file_result = run_sqllogictest_file(
        SqllogictestFileRunInput {
            test_file,
            mp,
            mp_style,
            mode,
            validator,
        },
        make_connection,
    )
    .await;

    if let Some(client) = cleanup_client {
        let cleanup_result = lifecycle.drop_schema(&client, &schema_name).await;
        finish_trino_file(file_result, cleanup_result)
    } else {
        file_result
    }
}

fn finish_trino_file(
    result: Result<FileExecutionResult>,
    cleanup: Result<()>,
) -> Result<FileExecutionResult> {
    match (result, cleanup) {
        (Ok(mut file), Err(error)) => {
            file.errors += 1;
            file.failures
                .push(format!("test_case schema cleanup failed: {error}"));
            Ok(file)
        }
        (result, cleanup) => finish_suite_result(result, cleanup),
    }
}

fn memory_schema_for_file() -> String {
    format!("mr_test_case_{}", Uuid::new_v4().simple())
}

async fn initialize_trino(
    options: &crate::engines::Options,
    setup_requires_tpcds: bool,
) -> Result<ManagedTrino> {
    if !options.trino {
        return Err(DataFusionError::Execution(
            "Trino test_case engine requires --trino".to_string(),
        ));
    }

    let memory_limit = managed_trino_memory_limit(setup_requires_tpcds);
    let config = mr_trino_config(memory_limit)
        .map_err(|error| DataFusionError::External(error.into_boxed_dyn_error()))?;
    if let Some(uri) = &config.external_uri {
        info!("Using explicit external Trino endpoint {uri}");
    } else {
        info!(
            "Starting ephemeral Trino instance for sqllogictests (memory: {memory_limit})..."
        );
    }
    let managed = ManagedTrino::start(&config)
        .await
        .map_err(|error| DataFusionError::External(error.into_boxed_dyn_error()))?;
    info!("Trino endpoint ready at {}", managed.endpoint());
    Ok(managed)
}

fn managed_trino_memory_limit(setup_requires_tpcds: bool) -> &'static str {
    if setup_requires_tpcds { "8GB" } else { "6GB" }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::engines::discovery::TestFile;
    use crate::tpc_data::TpcDataset;
    use crate::trino_support::TrinoEndpoint;
    use datafusion::common::{DataFusionError, Result};
    use datafusion_sql_testing::slt::FileExecutionResult;
    use datafusion_sql_testing::slt::trino::TrinoRun;

    use super::{
        TrinoSetupRequirements, TrinoSuiteSchemas, finish_trino_file,
        managed_trino_memory_limit, memory_schema_for_file,
        setup_requirements_for_test_files,
    };

    #[tokio::test]
    async fn cleanup_timeout_stops_suite_even_when_file_aggregates_the_error() {
        let lifecycle = TrinoRun::from_endpoint(
            TrinoEndpoint::try_new("http://127.0.0.1:1").unwrap(),
        );
        let elapsed =
            tokio::time::timeout(std::time::Duration::ZERO, std::future::pending::<()>())
                .await
                .unwrap_err();
        let cleanup = lifecycle
            .retire_on_timeout(Err(DataFusionError::External(Box::new(elapsed))))
            .await;
        let file = finish_trino_file(
            Ok(FileExecutionResult {
                path: PathBuf::from("test_case.slt"),
                success: 1,
                errors: 0,
                failures: vec![],
            }),
            cleanup,
        )
        .unwrap();
        assert_eq!(file.errors, 1);
        assert!(lifecycle.ensure_usable().is_err());
        assert!(lifecycle.finish().await.is_err());
    }

    #[test]
    fn file_cleanup_preserves_validation_failures_and_reports_its_own_error() {
        for existing_errors in [0, 1] {
            let file = FileExecutionResult {
                path: PathBuf::from("test_case.slt"),
                success: 3,
                errors: existing_errors,
                failures: if existing_errors == 0 {
                    vec![]
                } else {
                    vec!["wrong rows".to_owned()]
                },
            };
            let file = finish_trino_file(
                Ok(file),
                Err(DataFusionError::Execution("drop failed".to_owned())),
            )
            .unwrap();
            assert_eq!(file.success, 3);
            assert_eq!(file.errors, existing_errors + 1);
            assert_eq!(file.failures.len(), file.errors);
            if existing_errors != 0 {
                assert_eq!(file.failures[0], "wrong rows");
            }
            assert!(file.failures.last().unwrap().contains("drop failed"));
        }
    }

    #[test]
    fn self_contained_files_get_distinct_safe_schemas() {
        let first = memory_schema_for_file();
        let second = memory_schema_for_file();
        assert_ne!(first, second);
        for name in [first, second] {
            assert!(name.starts_with("mr_test_case_"));
            assert!(name.bytes().all(|byte| byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || byte == b'_'));
        }
    }

    #[tokio::test]
    async fn suite_schemas_cleanup_uses_only_its_own_dataset_names() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let requirements = TrinoSetupRequirements {
            requires_tpch: true,
            requires_tpcds: true,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let lifecycle = TrinoRun::from_endpoint(
            TrinoEndpoint::try_new(format!("http://{}", listener.local_addr().unwrap()))
                .unwrap(),
        );
        let schemas = TrinoSuiteSchemas::new(requirements);
        let neighbor = TrinoSuiteSchemas::new(requirements);
        let names = [TpcDataset::Tpch, TpcDataset::Tpcds].map(|dataset| {
            let name = schemas.for_dataset(dataset).unwrap();
            assert_ne!(Some(name), neighbor.for_dataset(dataset));
            assert!(name.ends_with(dataset.dir_name()));
            name.to_owned()
        });
        assert_ne!(names[0], names[1]);

        let server = async {
            for name in names {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut length = None;
                let mut schema = None;
                loop {
                    let mut line = String::new();
                    assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    let header = line.trim_end().to_ascii_lowercase();
                    if let Some(value) = header.strip_prefix("content-length: ") {
                        length = Some(value.parse::<usize>().unwrap());
                    }
                    if let Some(value) = header.strip_prefix("x-trino-schema: ") {
                        schema = Some(value.to_owned());
                    }
                }
                let mut body = vec![0; length.unwrap()];
                socket.read_exact(&mut body).await.unwrap();
                assert_eq!(schema.as_deref(), Some(name.as_str()));
                assert_eq!(
                    String::from_utf8(body).unwrap(),
                    format!("DROP SCHEMA IF EXISTS memory.\"{name}\" CASCADE")
                );
                socket
                    .get_mut()
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                    .await
                    .unwrap();
            }
        };
        let ((), cleanup) =
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                tokio::join!(server, schemas.cleanup(&lifecycle))
            })
            .await
            .unwrap();
        cleanup.unwrap();
    }

    #[test]
    fn managed_trino_memory_accounts_for_tpcds_setup() {
        assert_eq!(managed_trino_memory_limit(false), "6GB");
        assert_eq!(managed_trino_memory_limit(true), "8GB");
    }

    #[test]
    fn setup_requirements_preserve_mixed_datasets_without_synthetic_imports() -> Result<()>
    {
        let root = tempfile::tempdir()?;
        let tpch_file = tf(root.path(), "compatibility/execution/clause/a.slt", "");
        let tpcds_file = tf(root.path(), "compatibility/execution/tpcds/a.slt", "");
        let synthetic_file = tf(
            root.path(),
            "compatibility/execution/support/a.slt",
            "# TPC_DATASET: none\n",
        );

        let tpcds_only =
            setup_requirements_for_test_files(std::slice::from_ref(&tpcds_file))?;
        assert!(!tpcds_only.requires_tpch);
        assert!(tpcds_only.requires_tpcds);

        let synthetic_only =
            setup_requirements_for_test_files(std::slice::from_ref(&synthetic_file))?;
        assert!(!synthetic_only.requires_tpch);
        assert!(!synthetic_only.requires_tpcds);

        let mixed =
            setup_requirements_for_test_files(&[tpch_file, tpcds_file, synthetic_file])?;
        assert!(mixed.requires_tpch);
        assert!(mixed.requires_tpcds);
        Ok(())
    }

    fn tf(root: &std::path::Path, relative_path: &str, source: &str) -> TestFile {
        let relative_path = PathBuf::from(relative_path);
        let path = root.join(&relative_path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, source).unwrap();
        TestFile {
            path,
            relative_path,
        }
    }
}
