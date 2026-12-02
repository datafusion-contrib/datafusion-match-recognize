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

//! Unified runner for `.slt` execution test_cases and `.srt` source snapshots.
//!
//! The selected suite and file extension determine the engine and run mode.

use clap::Parser;
use datafusion::common::Result;
use datafusion::common::instant::Instant;
use indicatif::HumanDuration;
use match_recognize_test_utils::{
    context::DEFAULT_SCALE_FACTOR,
    engines::{
        self, Options, SqltestCliOptions, SqltestsRunMode, SqltestsRunPlan,
        SqltestsSuiteStep, duckdb, resolve_sqltests_run_plan, trino,
    },
    tpc_data::{TpcDataset, test_file_tpc_dataset},
    tpcdsgen::ensure_tpcds_data,
    tpchgen::ensure_tpch_data,
};
use std::path::PathBuf;
use tokio::runtime::Builder;

const LOCAL_TPCDS_SCALE_FACTOR: f64 = 1.0;

/// List all available tests
fn list_tests(options: &Options) -> Result<()> {
    let testing_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let plan = resolve_sqltests_run_plan(&testing_dir, options)?;

    let mut test_names = Vec::new();

    for step in &plan.steps {
        for file in match_recognize_test_utils::engines::common::discover_test_files(
            plan.roots.test_root(),
            &plan.options,
            step.suite().extensions,
        )? {
            test_names.push(file.logical_name());
        }
    }

    // Sort for consistent output
    test_names.sort();

    // Print in cargo test format (to stdout for tool compatibility)
    for name in test_names {
        println!("{name}: test");
    }

    Ok(())
}

pub fn main() -> Result<()> {
    let request = SqltestCliOptions::parse().into_request();
    request.options.validate_mode()?;

    if request.list {
        // List tests and exit (prints to stdout for tool compatibility)
        return list_tests(&request.options);
    }
    let options = request.options;

    let testing_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let plan = resolve_sqltests_run_plan(&testing_dir, &options)?;

    // Trino reads its connectors; source snapshots use a mock planner. Neither
    // needs local generated Parquet. Logic files declare their family/setup.
    if plan.mode != SqltestsRunMode::Trino {
        let (needs_tpch, needs_tpcds) = plan_required_datasets(&plan)?;
        if needs_tpch {
            ensure_tpch_data(DEFAULT_SCALE_FACTOR)?;
        }
        if needs_tpcds {
            ensure_tpcds_data(LOCAL_TPCDS_SCALE_FACTOR)?;
        }
    }

    let start = Instant::now();
    let stats = run_plan(&plan)?;

    // Display unified summary (always show, even if 0 tests)
    eprintln!(
        "Completed {} test{} across {} file{} in {}{}",
        stats.num_tests,
        if stats.num_tests == 1 { "" } else { "s" },
        stats.num_files,
        if stats.num_files == 1 { "" } else { "s" },
        HumanDuration(start.elapsed()),
        plan.summary_suffix()
    );

    Ok(())
}

fn plan_required_datasets(plan: &SqltestsRunPlan) -> Result<(bool, bool)> {
    if !plan.steps.contains(&SqltestsSuiteStep::Logic) {
        return Ok((false, false));
    }

    let (mut needs_tpch, mut needs_tpcds) = (false, false);
    for file in engines::common::discover_test_files(
        plan.roots.test_root(),
        &plan.options,
        &["slt"],
    )? {
        match test_file_tpc_dataset(&file.path, &file.relative_path)? {
            Some(TpcDataset::Tpch) => needs_tpch = true,
            Some(TpcDataset::Tpcds) => needs_tpcds = true,
            None => {}
        }
        if needs_tpch && needs_tpcds {
            break;
        }
    }
    Ok((needs_tpch, needs_tpcds))
}

fn run_plan(plan: &SqltestsRunPlan) -> Result<engines::common::TestStats> {
    let runtime = Builder::new_multi_thread().enable_all().build()?;
    match plan.mode {
        SqltestsRunMode::Trino => {
            runtime.block_on(trino::run_tests(&plan.options, &plan.roots))
        }
        SqltestsRunMode::DuckDb => {
            runtime.block_on(duckdb::run_tests(&plan.options, &plan.roots))
        }
        SqltestsRunMode::Substrait => {
            runtime.block_on(engines::substrait::run_tests(&plan.options, &plan.roots))
        }
        SqltestsRunMode::Mixed => {
            let mut total_tests = 0;
            let mut total_files = 0;

            for step in &plan.steps {
                match step {
                    SqltestsSuiteStep::Logic => {
                        match runtime.block_on(engines::sqllogic::run_tests(
                            &plan.options,
                            &plan.roots,
                        )) {
                            Ok(stats) => {
                                total_tests += stats.num_tests;
                                total_files += stats.num_files;
                            }
                            Err(e) => {
                                eprintln!("SQL logic tests failed: {e}");
                                return Err(e);
                            }
                        }
                    }
                    SqltestsSuiteStep::SourceSnapshot => {
                        match runtime.block_on(engines::source_snapshot::run_tests(
                            &plan.options,
                            &plan.roots,
                        )) {
                            Ok(stats) => {
                                total_tests += stats.num_tests;
                                total_files += stats.num_files;
                            }
                            Err(e) => {
                                eprintln!("SQL source snapshot tests failed: {e}");
                                return Err(e);
                            }
                        }
                    }
                }
            }

            Ok(engines::common::TestStats {
                num_tests: total_tests,
                num_files: total_files,
            })
        }
    }
}
