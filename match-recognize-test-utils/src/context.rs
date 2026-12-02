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

//! Creates DataFusion test contexts with `MATCH_RECOGNIZE` enabled.
//!
//! Workspace-relative TPC data paths and generation checks live in
//! [`crate::tpc_data`]. This module focuses on `SessionContext` setup.

use datafusion::common::{DataFusionError, Result};
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_match_recognize::{MatchRecognizeConfig, new_match_recognize_context};

/// Default TPCH scale factor used for testing (0.01 = ~60K rows)
pub const DEFAULT_SCALE_FACTOR: f64 = 0.01;

/// Create a `SessionContext` with `MATCH_RECOGNIZE` support.
///
/// Creates a context with:
/// - MATCH_RECOGNIZE query planner
/// - MATCH_RECOGNIZE relation planner
/// - MATCH_RECOGNIZE-specific functions registered
/// - MATCH_RECOGNIZE optimizer rules (including no-PARTITION BY optimization)
/// - Configurable target partitions (defaults to 4 for consistent test results)
///
/// # Arguments
/// * `partitions` - Number of target partitions for query execution (defaults to 4)
///
/// # Returns
/// A configured SessionContext ready for MATCH_RECOGNIZE queries
///
/// # Example
/// ```no_run
/// use match_recognize_test_utils::context::setup_datafusion_context;
///
/// # async fn example() -> datafusion::common::Result<()> {
/// // Create context with default 4 partitions
/// let ctx = setup_datafusion_context(None).await?;
///
/// // Create context with 8 partitions
/// let ctx = setup_datafusion_context(Some(8)).await?;
/// # Ok(())
/// # }
/// ```
pub async fn setup_datafusion_context(
    partitions: Option<usize>,
) -> Result<SessionContext> {
    setup_datafusion_context_with_mr_config(partitions, MatchRecognizeConfig::default())
        .await
}

/// Create a `SessionContext` with a custom `MATCH_RECOGNIZE` configuration.
///
/// Creates a context with:
/// - MATCH_RECOGNIZE query planner
/// - MATCH_RECOGNIZE relation planner
/// - MATCH_RECOGNIZE-specific functions registered
/// - MATCH_RECOGNIZE optimizer rules (including no-PARTITION BY optimization)
/// - Custom MATCH_RECOGNIZE configuration for controlling optimizations
///
/// # Arguments
/// * `partitions` - Number of target partitions for query execution (defaults to 4)
/// * `mr_config` - MATCH_RECOGNIZE configuration options
///
/// # Returns
/// A configured SessionContext ready for MATCH_RECOGNIZE queries
///
/// # Example
/// ```no_run
/// use match_recognize_test_utils::context::setup_datafusion_context_with_mr_config;
/// use datafusion_match_recognize::MatchRecognizeConfig;
///
/// # async fn example() -> datafusion::common::Result<()> {
/// // Disable runtime absent-symbol pruning for a differential test.
/// let mut mr_config = MatchRecognizeConfig::default();
/// mr_config.diagnostics.disable_pattern_optimizer = true;
/// let ctx = setup_datafusion_context_with_mr_config(Some(4), mr_config).await?;
/// # Ok(())
/// # }
/// ```
pub async fn setup_datafusion_context_with_mr_config(
    partitions: Option<usize>,
    mr_config: MatchRecognizeConfig,
) -> Result<SessionContext> {
    let partitions = partitions.unwrap_or(4);
    let mut config = SessionConfig::new().with_target_partitions(partitions);

    // Register MATCH_RECOGNIZE configuration extension with the provided settings.
    config.options_mut().extensions.insert(mr_config);

    setup_datafusion_context_with_session_config(config).await
}

/// Add `MATCH_RECOGNIZE` to a caller-provided session configuration.
///
/// This is intended for tests that need to vary DataFusion execution settings
/// such as `datafusion.execution.batch_size` while still using the standard
/// MATCH_RECOGNIZE planner, functions, and optimizer registrations.
pub async fn setup_datafusion_context_with_session_config(
    config: SessionConfig,
) -> Result<SessionContext> {
    let builder = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config);
    new_match_recognize_context(builder).map_err(|e| {
        DataFusionError::Execution(format!(
            "Failed to register MATCH_RECOGNIZE extensions: {e}"
        ))
    })
}
