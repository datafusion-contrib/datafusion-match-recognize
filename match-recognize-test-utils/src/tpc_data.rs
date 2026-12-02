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

//! Shared helpers for repository-local TPC-derived test data.
//!
//! Both datasets use workspace-relative scale directories. TPC-DS stores
//! each cache provenance in its own generation subdirectory.

use std::path::{Path, PathBuf};

use clap::ValueEnum;
use datafusion::common::Result;
use datafusion::prelude::{ParquetReadOptions, SessionContext};

use crate::tpcds_tables::TPCDS_TABLE_NAMES;
use crate::tpch_tables::TEST_TPCH_TABLE_SPECS;

/// Dataset families supported by the local validation harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "kebab-case")]
pub enum TpcDataset {
    /// TPC-H-derived generated data.
    Tpch,
    /// TPC-DS-derived generated data.
    Tpcds,
}

impl TpcDataset {
    /// Scale used by the SQL test engines when registering this dataset.
    pub const fn default_scale_factor(self) -> f64 {
        match self {
            Self::Tpch => crate::context::DEFAULT_SCALE_FACTOR,
            Self::Tpcds => 1.0,
        }
    }

    /// Directory name under `test_files/shared/data`.
    pub const fn dir_name(self) -> &'static str {
        match self {
            Self::Tpch => "tpch",
            Self::Tpcds => "tpcds",
        }
    }

    /// Short label used in progress output.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tpch => "TPC-H",
            Self::Tpcds => "TPC-DS",
        }
    }
}

/// Returns the workspace root directory for workspace-relative data paths.
pub fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("Failed to get workspace root")
        .to_path_buf()
}

/// Returns the root for generated shared test data.
pub fn shared_data_root() -> PathBuf {
    workspace_root()
        .join("match-recognize-testing-e2e")
        .join("test_files")
        .join("shared")
        .join("data")
}

/// Format the scale-factor directory suffix used by generated datasets.
pub fn scale_dir_name(scale_factor: f64) -> String {
    if scale_factor.fract() == 0.0 {
        format!("sf_{scale_factor:.0}")
    } else {
        format!("sf_{scale_factor}")
    }
}

/// Returns `{base_dir}/sf_<scale>` for a generated dataset base.
pub fn scale_data_path(base_dir: &Path, scale_factor: f64) -> PathBuf {
    base_dir.join(scale_dir_name(scale_factor))
}

/// Returns the workspace-relative generated data path for a dataset and scale.
pub fn workspace_tpc_data_path(dataset: TpcDataset, scale_factor: f64) -> PathBuf {
    let base_dir = shared_data_root().join(dataset.dir_name());
    match dataset {
        TpcDataset::Tpcds
            if crate::tpcds_tables::validate_tpcds_scale(scale_factor).is_ok() =>
        {
            crate::tpcdsgen::provenance_data_dir(&base_dir, scale_factor)
                .expect("failed to resolve TPC-DS cache provenance")
        }
        _ => scale_data_path(&base_dir, scale_factor),
    }
}

/// Returns true when a generated dataset directory has all expected table roots.
pub fn generated_tables_exist(data_dir: &Path, table_names: &[&str]) -> bool {
    data_dir.is_dir()
        && table_names
            .iter()
            .all(|table| data_dir.join(format!("{table}.parquet")).exists())
}

/// Ensure local data exists for the selected dataset.
pub fn ensure_tpc_data(dataset: TpcDataset, scale_factor: f64) -> Result<()> {
    match dataset {
        TpcDataset::Tpch => crate::tpchgen::ensure_tpch_data(scale_factor),
        TpcDataset::Tpcds => crate::tpcdsgen::ensure_tpcds_data(scale_factor),
    }
}

/// Returns the registered table names and their Parquet paths in the dataset directory.
pub fn tpc_table_paths(
    dataset: TpcDataset,
    data_dir: &Path,
) -> impl Iterator<Item = (&'static str, PathBuf)> + '_ {
    let names: Vec<_> = match dataset {
        TpcDataset::Tpch => TEST_TPCH_TABLE_SPECS.iter().map(|spec| spec.name).collect(),
        TpcDataset::Tpcds => TPCDS_TABLE_NAMES.to_vec(),
    };
    names
        .into_iter()
        .map(move |name| (name, data_dir.join(format!("{name}.parquet"))))
}

/// Register local Parquet tables for the selected dataset.
///
/// TPC-H registers customer, orders, and lineitem. TPC-DS registers all 24 tables.
///
/// # Example
/// ```no_run
/// use match_recognize_test_utils::tpc_data::{TpcDataset, register_tpc_tables};
/// use datafusion::prelude::SessionContext;
///
/// # async fn example() -> datafusion::common::Result<()> {
/// let ctx = SessionContext::new();
/// register_tpc_tables(&ctx, TpcDataset::Tpch, 0.01).await?;
/// # Ok(())
/// # }
/// ```
pub async fn register_tpc_tables(
    ctx: &SessionContext,
    dataset: TpcDataset,
    scale_factor: f64,
) -> Result<()> {
    let data_path = workspace_tpc_data_path(dataset, scale_factor);
    for (name, table_path) in tpc_table_paths(dataset, &data_path) {
        ctx.register_parquet(
            name,
            table_path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    }

    Ok(())
}

/// Return true when a SQLTests relative path belongs to a TPC-DS shard.
pub fn path_uses_tpcds(path: &Path) -> bool {
    path.components()
        .any(|component| component.as_os_str() == "tpcds")
}

/// Return true when a SQLTests relative path belongs to a TPC-H shard.
pub fn path_uses_tpch(path: &Path) -> bool {
    path.components()
        .any(|component| component.as_os_str() == "tpch")
}

/// Return generated-data requirements from the test_case family's directory.
///
/// Compatibility test_cases historically use TPC-H without a `tpch` component.
/// Self-contained compatibility files explicitly opt out with `TPC_DATASET`.
pub fn dataset_for_test_path(path: &Path) -> Option<TpcDataset> {
    crate::engines::test_location::TestSuiteKind::default_tpc_dataset(path)
}

/// Read a file's optional setup override, before its first case or command.
///
/// This declares setup, rather than guessing dependencies from SQL spelling.
/// The declaration applies to the complete file, including derived SQL/includes.
pub fn test_file_tpc_dataset(
    path: &Path,
    relative_path: &Path,
) -> Result<Option<TpcDataset>> {
    let source = std::fs::read_to_string(path)?;
    let mut declared = false;
    for line in source.lines().map(str::trim) {
        if line.starts_with("# CASE_ID:") || (!line.is_empty() && !line.starts_with('#'))
        {
            break;
        }
        if let Some(value) = line.strip_prefix("# TPC_DATASET:") {
            if declared || value.trim() != "none" {
                return datafusion::common::plan_err!(
                    "{}: TPC_DATASET must be declared once as 'none' before the first case",
                    path.display()
                );
            }
            declared = true;
        }
    }
    Ok(if declared {
        None
    } else {
        dataset_for_test_path(relative_path)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_paths_keep_whole_and_fractional_directory_spellings() {
        for (base, scale, expected) in [
            ("/data/tpch", 1.0, "/data/tpch/sf_1"),
            ("/data/tpcds", 0.01, "/data/tpcds/sf_0.01"),
            ("/data/tpch", 0.1, "/data/tpch/sf_0.1"),
        ] {
            assert_eq!(
                super::scale_data_path(std::path::Path::new(base), scale),
                std::path::Path::new(expected)
            );
        }
    }

    #[test]
    fn test_case_setup_uses_family_and_explicit_override_not_sql_spelling() -> Result<()>
    {
        for (path, expected) in [
            ("execution/synthetic/tpch_named_local_table.slt", None),
            ("source_snapshots/clause/window.srt", None),
            ("execution/tpch/clause/test.slt", Some(TpcDataset::Tpch)),
            ("compatibility/benchmarks/q15.slt", Some(TpcDataset::Tpch)),
            (
                "compatibility/execution/tpcds/test.slt",
                Some(TpcDataset::Tpcds),
            ),
        ] {
            assert_eq!(dataset_for_test_path(Path::new(path)), expected, "{path}");
        }
        let file = tempfile::NamedTempFile::new()?;
        let relative = Path::new("compatibility/execution/support/test.slt");
        for (source, expected) in [
            (
                "# TPC_DATASET: none\n# CASE_ID: A\nquery I\nSELECT 1\n",
                None,
            ),
            ("# CASE_ID: A\nquery I\nSELECT 1\n", Some(TpcDataset::Tpch)),
            // A query comment is not a file-level setup declaration.
            (
                "# CASE_ID: A\n# TPC_DATASET: none\nquery I\nSELECT 1\n",
                Some(TpcDataset::Tpch),
            ),
        ] {
            std::fs::write(file.path(), source)?;
            assert_eq!(test_file_tpc_dataset(file.path(), relative)?, expected);
        }
        for source in [
            "# TPC_DATASET: typo\n",
            "# TPC_DATASET: none\n# TPC_DATASET: none\n",
        ] {
            std::fs::write(file.path(), source)?;
            assert!(test_file_tpc_dataset(file.path(), relative).is_err());
        }
        Ok(())
    }
}
