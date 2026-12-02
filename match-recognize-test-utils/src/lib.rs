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

//! Shared helpers for testing `MATCH_RECOGNIZE`.
//!
//! The crate includes test_case parsers, generated-data helpers, the Trino test
//! adapter, and explicit `ManagedTrino` ownership for local-process cleanup.

pub mod context;
pub mod duckdb_support;
pub mod engines;
pub mod fuzzer;
pub mod tpc_data;
pub mod tpcds_tables;
pub mod tpcdsgen;
pub mod tpch_tables;
pub mod tpchgen;
pub mod trino_support;

#[cfg(test)]
mod test_support;
