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

//! Reproducible `MATCH_RECOGNIZE` query generation.
//!
//! `generator` performs seeded construction with grammar, rendering, and
//! data-shape helpers. `profile` and `features` provide stable selection and
//! coverage metadata. Trino-compatible generation omits DataFusion-only
//! metadata functions so differential results remain comparable.

mod features;
mod generated;
pub mod generator;
mod profile;

#[cfg(test)]
mod tests;

// Re-export the types used by the CLI and external test helpers.

pub use features::{FeatureTag, PatternMetadata, QueryFeatureTag, QueryMetadata};
pub use generator::{DefineGeneration, PrecedenceCase, QueryGenerator};
pub use profile::FuzzProfile;
