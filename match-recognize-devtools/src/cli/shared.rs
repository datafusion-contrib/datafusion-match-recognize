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

//! Query, engine-setup, output, and formatting helpers for `matchtool`.
//!
//! Helpers are re-exported here from these modules:
//!
//! - `shared/queries.rs`: query selector parsing and test_case query loading
//! - `shared/engine_setup.rs`: generated data, Trino startup, and engine setup context
//! - `shared/output.rs`: stdout/file writers and console summary lines
//! - `shared/format.rs`: timeout-aware result formatting

mod queries;

pub mod engine_setup;
pub mod format;
pub mod output;

pub use engine_setup::{
    EngineSetupContext, ensure_tpc_data_verbose, start_trino_if_needed,
};
pub use format::{format_query_labels, format_ratio_or_timeout, format_time_or_timeout};
pub use queries::{
    BenchmarkPresort, BenchmarkQuery, BenchmarkSuite, BenchmarkSuiteSelection,
    BenchmarkTier, BenchmarkTierFilter, DiagnosticControl, QueryCommand,
    QueryResolutionOptions, QuerySource, SetupStatement, builtin_queries,
    format_query_output_header, resolve_queries_with_options, sanitize_display_label,
    strip_trailing_limit,
};

#[cfg(test)]
mod tests;
