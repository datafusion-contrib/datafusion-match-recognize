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

//! Unpublished, match-recognize-free testing, benchmarking, distributed E2E,
//! and SQL reference-engine harness for Apache DataFusion.
//!
//! All heavy dependencies (`sqllogictest`, `datafusion-distributed`, and
//! external SQL engines) are strictly opt-in behind Cargo features so each
//! workspace crate enables only the layers it needs.

pub mod bench;
#[cfg(feature = "cli")]
pub mod cli;
pub mod compare;
pub mod contracts;
#[cfg(feature = "distributed")]
pub mod distributed;
pub mod engines;
pub mod perf;
pub mod rng;
#[cfg(feature = "sqllogictest")]
pub mod slt;
pub mod staging;
