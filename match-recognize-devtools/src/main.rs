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

//! `matchtool`, the repository contributor and diagnostic CLI.
//!
//! Use the release alias `cargo mt` for normal work and `cargo mtd` while
//! developing the tool. Clap-generated `--help` lists the exact command
//! options.

use anyhow::Result;
use clap::Parser;
use match_recognize_devtools::cli::Cli;

#[tokio::main]
async fn main() -> Result<()> {
    env_logger::init();
    Cli::parse().run_for_terminal().await
}
