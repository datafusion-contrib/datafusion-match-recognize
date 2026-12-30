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

//! Unified external SQL reference-engine harnesses (**DuckDB**, **PostgreSQL**,
//! **Trino**) plus generic subprocess worker and cgroup containment primitives.

#[cfg(feature = "engine-process")]
pub mod cgroup;
#[cfg(feature = "engine-duckdb")]
pub mod duckdb;
#[cfg(feature = "engine-postgres")]
pub mod postgres;
#[cfg(feature = "engine-process")]
pub mod process;
#[cfg(feature = "engine-trino")]
pub mod trino;
