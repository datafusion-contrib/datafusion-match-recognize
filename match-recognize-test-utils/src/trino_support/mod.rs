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

//! Shared Trino client, setup, and process management for tests and tools.
//!
//! - **`cli`**: Shared CLI arguments for keeping or stopping Trino
//! - **`client`**: HTTP client utilities, headers, and response types
//! - **`trino`**: Trino download, startup, and shutdown
//! - **`setup`**: Trino schema/data setup
//!
//! The developer CLI and the Trino test engine both use these implementations.

pub mod cli;
pub mod client;
pub mod setup;
pub mod trino;

pub type TrinoResult<T = ()> = Result<T, anyhow::Error>;

// Re-export the types and functions used by tests and developer commands.
pub use cli::TrinoArgs;
pub use client::{
    TrinoColumn, TrinoResponse, create_trino_headers, execute_trino_statement,
    http_client, walk_trino_statement_pages,
};
pub use setup::{quote_trino_identifier, setup_trino_dataset_tables};
pub use trino::{ManagedTrino, TrinoEndpoint, TrinoEndpointInput, force_stop_trino};
