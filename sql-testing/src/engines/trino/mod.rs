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

//! Lean Trino HTTP client and ephemeral direct-JVM lifecycle management for
//! SQL tests, differential fuzzing, and benchmarks.
//!
//! Two connection models are supported:
//! - **Ephemeral local JVM** ([`ManagedTrino::start`] /
//!   [`ManagedTrino::start_ephemeral`]): launches an isolated direct-JVM
//!   `io.trino.server.TrinoServer` from an unpacked Trino installation inside
//!   a temporary run directory and terminates/reaps the child process directly
//!   on [`Drop`], [`ManagedTrino::shutdown`], or
//!   [`ManagedTrino::retire_after_timeout`].
//! - **External server** (`TRINO_URI` / [`ManagedTrino::connect_external`]):
//!   connects to an operator-managed Trino endpoint without spawning or
//!   terminating any local process.

use std::env;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::anyhow;

use crate::compare::EngineQueryResult;

pub mod client;
mod endpoint;
mod ephemeral;

pub use client::{
    TrinoCollectedRows, TrinoColumn, TrinoError, TrinoResponse, create_trino_headers,
    execute_trino_query, execute_trino_statement, http_client, is_trino_timeout,
    json_cell_to_string, quote_trino_identifier, trino_page_row_count,
    walk_trino_statement_pages,
};
pub use endpoint::TrinoEndpoint;

use ephemeral::{EphemeralJvm, is_trino_responding, start_ephemeral_trino};

/// Result alias used by Trino lifecycle operations.
pub type TrinoResult<T = ()> = Result<T, anyhow::Error>;

/// Default minimum Java major version required for Trino 484+.
pub const DEFAULT_REQUIRED_JAVA_MAJOR_VERSION: u32 = 25;

const DIRECT_JAVA_LAUNCHER_JVM_ARGS: &[&str] = &[
    "--add-modules=jdk.incubator.vector",
    "--enable-native-access=ALL-UNNAMED",
    "--sun-misc-unsafe-memory-access=allow",
];

/// Configuration for launching an ephemeral local Trino JVM or connecting to an
/// external server via `external_uri`.
#[derive(Clone, Debug)]
pub struct TrinoConfig {
    /// Unpacked Trino installation directory containing `lib/` and `plugin/`.
    pub install_dir: PathBuf,
    /// JVM heap and Trino memory budget (for example `"4GB"`, `"6GB"`, `"8GB"`).
    pub memory_limit: String,
    /// Minimum Java major version required (`0` skips the version check;
    /// defaults to [`DEFAULT_REQUIRED_JAVA_MAJOR_VERSION`]).
    pub required_java_major: u32,
    /// Connector plugin directories required under `<install_dir>/plugin/<name>/`.
    /// The `"memory"` connector is always required.
    pub required_connectors: Vec<String>,
    /// Extra catalog property files written under `<run_dir>/etc/catalog/<name>.properties`.
    /// The `memory` catalog is always configured automatically.
    pub extra_catalogs: Vec<(String, String)>,
    /// Optional external Trino URL (for example from `TRINO_URI`). When set,
    /// [`ManagedTrino::start`] connects directly without spawning a local JVM.
    pub external_uri: Option<String>,
    /// Optional setup hint appended when `install_dir` or required connectors are missing.
    pub setup_hint: Option<String>,
}

impl TrinoConfig {
    /// Create a default ephemeral Trino configuration for `install_dir` and `memory_limit`.
    pub fn new(install_dir: impl Into<PathBuf>, memory_limit: impl Into<String>) -> Self {
        Self {
            install_dir: install_dir.into(),
            memory_limit: memory_limit.into(),
            required_java_major: DEFAULT_REQUIRED_JAVA_MAJOR_VERSION,
            required_connectors: vec!["memory".to_string()],
            extra_catalogs: Vec::new(),
            external_uri: None,
            setup_hint: None,
        }
    }

    /// Override the minimum required Java major version (`0` skips the version check).
    pub fn with_required_java_major(mut self, major: u32) -> Self {
        self.required_java_major = major;
        self
    }

    /// Declare connector plugin directories required under `<install_dir>/plugin/`.
    pub fn with_required_connectors<I, S>(mut self, connectors: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.required_connectors = connectors.into_iter().map(Into::into).collect();
        self
    }

    /// Register an extra catalog file (`etc/catalog/<name>.properties`).
    pub fn with_extra_catalog(
        mut self,
        name: impl Into<String>,
        properties: impl Into<String>,
    ) -> Self {
        self.extra_catalogs.push((name.into(), properties.into()));
        self
    }

    /// Connect directly to an external Trino URL instead of spawning a local JVM.
    pub fn with_external_uri(mut self, uri: impl Into<String>) -> Self {
        let uri = uri.into();
        if !uri.trim().is_empty() {
            self.external_uri = Some(uri);
        }
        self
    }

    /// Populate `external_uri` from environment variable `env_var` when set and non-empty.
    pub fn with_external_uri_from_env(mut self, env_var: &str) -> TrinoResult<Self> {
        match env::var(env_var) {
            Ok(uri) if !uri.trim().is_empty() => {
                self.external_uri = Some(uri);
                Ok(self)
            }
            Ok(_) | Err(env::VarError::NotPresent) => Ok(self),
            Err(err) => Err(anyhow!("{env_var} is not valid Unicode: {err}")),
        }
    }

    /// Attach an actionable setup hint for missing installation/connector errors.
    pub fn with_setup_hint(mut self, hint: impl Into<String>) -> Self {
        self.setup_hint = Some(hint.into());
        self
    }
}

enum ManagedTrinoLifecycle {
    External,
    Ephemeral(EphemeralJvm),
}

/// Connection details plus any ephemeral local Trino JVM owned by this handle.
///
/// Dropping an owned ephemeral instance terminates and reaps the child JVM and
/// removes its temporary runtime directory automatically. External endpoints
/// (configured via `TRINO_URI` or [`ManagedTrino::connect_external`]) are never
/// terminated on drop, [`ManagedTrino::shutdown`], or
/// [`ManagedTrino::retire_after_timeout`].
pub struct ManagedTrino {
    endpoint: TrinoEndpoint,
    lifecycle: ManagedTrinoLifecycle,
    client: Option<reqwest::Client>,
}

impl ManagedTrino {
    /// Connect to `config.external_uri` if configured, otherwise start an
    /// isolated ephemeral Trino JVM from `config`.
    pub async fn start(config: &TrinoConfig) -> TrinoResult<Self> {
        if let Some(uri) = config.external_uri.as_deref() {
            return Self::connect_external(uri).await;
        }
        start_ephemeral_trino(config).await
    }

    /// Validate and connect to an operator-managed external Trino server.
    pub async fn connect_external(uri: impl Into<String>) -> TrinoResult<Self> {
        let endpoint = TrinoEndpoint::try_new(uri)?;
        let client = http_client(120).map_err(|e| anyhow!("{e}"))?;
        if !is_trino_responding(&client, endpoint.as_str()).await {
            return Err(anyhow!(
                "External Trino endpoint '{endpoint}' is not responding"
            ));
        }
        Ok(Self {
            endpoint,
            lifecycle: ManagedTrinoLifecycle::External,
            client: Some(client),
        })
    }

    /// Start an isolated ephemeral Trino JVM from an already-extracted
    /// `install_dir` (containing `lib/` and `plugin/memory/`).
    pub async fn start_ephemeral(
        install_dir: impl AsRef<Path>,
        memory_limit: &str,
    ) -> TrinoResult<Self> {
        Self::start(&TrinoConfig::new(install_dir.as_ref(), memory_limit)).await
    }

    /// Same as [`Self::start_ephemeral`], allowing a custom minimum Java major
    /// version (`0` skips the version check).
    pub async fn start_ephemeral_with_java_major(
        install_dir: impl AsRef<Path>,
        memory_limit: &str,
        required_java_major: u32,
    ) -> TrinoResult<Self> {
        let cfg = TrinoConfig::new(install_dir.as_ref(), memory_limit)
            .with_required_java_major(required_java_major);
        Self::start(&cfg).await
    }

    /// Return the validated endpoint for this Trino handle.
    pub fn endpoint(&self) -> &TrinoEndpoint {
        &self.endpoint
    }

    /// Return whether this handle currently owns a live local Trino JVM.
    pub fn started_process(&self) -> bool {
        matches!(
            &self.lifecycle,
            ManagedTrinoLifecycle::Ephemeral(jvm) if jvm.is_running()
        )
    }

    /// Execute one SQL statement against `memory.default` and collect all rows.
    pub async fn execute(
        &self,
        sql: &str,
    ) -> datafusion::common::Result<EngineQueryResult> {
        self.execute_in_schema(sql, "default", None).await
    }

    /// Execute one SQL statement against `memory.<schema>` with an optional query
    /// timeout and collect all rows.
    pub async fn execute_in_schema(
        &self,
        sql: &str,
        schema: &str,
        timeout: Option<Duration>,
    ) -> datafusion::common::Result<EngineQueryResult> {
        let client = match &self.client {
            Some(c) => c.clone(),
            None => http_client(120)?,
        };
        execute_trino_query(&client, self.endpoint.as_str(), sql, schema, timeout).await
    }

    /// Directly terminate and reap an owned ephemeral JVM after a query timeout.
    ///
    /// No-op for external `TRINO_URI` endpoints (never kills an external server).
    pub fn retire_after_timeout(&mut self) {
        if let ManagedTrinoLifecycle::Ephemeral(jvm) = &mut self.lifecycle {
            jvm.stop();
        }
    }

    /// Stop and reap the owned local JVM (no-op for external endpoints).
    pub fn shutdown(mut self) {
        self.retire_after_timeout();
    }
}
