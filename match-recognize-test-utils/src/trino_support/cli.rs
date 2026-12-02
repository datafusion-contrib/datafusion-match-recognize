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

//! Shared CLI options for keeping or stopping a managed Trino process.
//!
//! [`TrinoArgs`] can be flattened into another CLI and applies its cleanup flags
//! to the [`ManagedTrino`] returned during setup.

use crate::trino_support::{ManagedTrino, TrinoResult, force_stop_trino};
use clap::Parser;
use std::io::{self, Write};
use std::time::Instant;

/// Common CLI arguments that decide whether Trino stays running.
///
/// Use `#[command(flatten)]` to include these in your CLI struct:
///
/// ```ignore
/// #[derive(Parser)]
/// struct MyCli {
///     #[command(flatten)]
///     trino: TrinoArgs,
///     // ... other args
/// }
/// ```
#[derive(Parser, Debug, Clone, Default)]
#[command(name = "trino")]
pub struct TrinoArgs {
    /// Keep Trino running after execution for faster consecutive runs
    #[arg(short = 'k', long)]
    pub keep_trino: bool,

    /// Always stop Trino after execution, even when reusing an existing instance
    #[arg(short = 'K', long)]
    pub kill_trino: bool,
}

impl TrinoArgs {
    /// Handle Trino cleanup based on CLI flags, defaulting to stopping Trino
    /// when this command started it.
    ///
    /// `--kill-trino` takes priority over `--keep-trino`; with neither flag, a
    /// locally started Trino process is stopped and a reused or external one is
    /// left running.
    pub async fn cleanup_default_stop(
        &self,
        owner: Option<ManagedTrino>,
    ) -> TrinoResult<()> {
        if self.kill_trino {
            print!("\nKilling Trino (-K)...");
            io::stdout().flush().ok();
            let cleanup_start = Instant::now();
            if let Some(owner) = owner {
                owner.shutdown().await?;
            }
            force_stop_trino().await?;
            println!(" done ({:.2}s)", cleanup_start.elapsed().as_secs_f64());
        } else if self.keep_trino {
            println!("\nKeeping Trino running (--keep-trino)");
            if let Some(owner) = owner {
                owner.keep_running();
            }
        } else if let Some(owner) = owner {
            if owner.started_process() {
                print!("\nStopping Trino...");
                io::stdout().flush().ok();
                let cleanup_start = Instant::now();
                owner.shutdown().await?;
                println!(" done ({:.2}s)", cleanup_start.elapsed().as_secs_f64());
            } else {
                owner.keep_running();
            }
        }
        Ok(())
    }
}
