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

//! Unified runner for `.slt` SQL logic test files across DataFusion, Substrait,
//! Trino, and DuckDB engines.

use clap::Parser;
use datafusion::common::Result;
use datafusion::common::instant::Instant;
use indicatif::HumanDuration;
use match_recognize_test_utils::{
    context::DEFAULT_SCALE_FACTOR,
    engines::{
        self, Options, SqltestCliOptions, SqltestsRunMode, SqltestsRunPlan, duckdb,
        resolve_sqltests_run_plan, trino,
    },
    tpc_data::{TpcDataset, test_file_tpc_dataset},
    tpcdsgen::ensure_tpcds_data,
    tpchgen::ensure_tpch_data,
};
use std::path::PathBuf;
use tokio::runtime::Builder;

const LOCAL_TPCDS_SCALE_FACTOR: f64 = 1.0;

/// List all available `.slt` tests.
fn list_tests(options: &Options) -> Result<()> {
    let testing_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let plan = resolve_sqltests_run_plan(&testing_dir, options)?;

    let mut test_names: Vec<String> =
        engines::common::discover_test_files(plan.roots.test_root(), &plan.options)?
            .into_iter()
            .map(|file| file.relative_display())
            .collect();

    test_names.sort();
    for name in test_names {
        println!("{name}: test");
    }

    Ok(())
}

pub fn main() -> Result<()> {
    let request = SqltestCliOptions::parse().into_request();
    request.options.validate_mode()?;

    if request.list {
        return list_tests(&request.options);
    }
    let options = request.options;

    let testing_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let plan = resolve_sqltests_run_plan(&testing_dir, &options)?;

    // Trino reads its connectors; local engines need generated Parquet for TPC suites.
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
    let (mut needs_tpch, mut needs_tpcds) = (false, false);
    for file in
        engines::common::discover_test_files(plan.roots.test_root(), &plan.options)?
    {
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
        SqltestsRunMode::DataFusion => {
            runtime.block_on(engines::sqllogic::run_tests(&plan.options, &plan.roots))
        }
        SqltestsRunMode::Trino => {
            runtime.block_on(trino::run_tests(&plan.options, &plan.roots))
        }
        SqltestsRunMode::DuckDb => {
            runtime.block_on(duckdb::run_tests(&plan.options, &plan.roots))
        }
        SqltestsRunMode::Substrait => {
            runtime.block_on(engines::substrait::run_tests(&plan.options, &plan.roots))
        }
    }
}
