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

//! Test-file discovery and relative-path / prefix filtering for `.slt` suites.

use super::Options;
use super::test_location::TestSuiteKind;
use crate::tpc_data::path_uses_tpcds;
use datafusion::common::Result;
use datafusion_sqllogictest::read_dir_recursive;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Default directories searched by a DataFusion `.slt` test run.
///
/// TPC-DS stays opt-in through an explicit `tpcds` filter (`cargo sqltest tpcds`).
pub const CLAUSE_FIRST_DEFAULT_FILTER_PREFIXES: &[&str] = &[
    "execution/synthetic",
    "execution/tpch",
    "explain/synthetic",
    "explain/tpch",
    "benchmarks",
    "compatibility/benchmarks",
    "compatibility/execution/clause",
    "compatibility/execution/support",
    "compatibility/explain/clause",
    "compatibility/explain/support",
];

/// Default directories searched by an external compatibility engine run (`--trino` or `--duckdb`).
pub const COMPATIBILITY_DEFAULT_FILTER_PREFIXES: &[&str] = &[
    "benchmarks",
    "compatibility/benchmarks",
    "compatibility/execution/clause",
    "compatibility/execution/support",
    "compatibility/explain/clause",
    "compatibility/explain/support",
];

/// Default directories searched by a Substrait round-trip run.
pub const SUBSTRAIT_DEFAULT_FILTER_PREFIXES: &[&str] = &["execution/synthetic"];

const ROOT_SCOPED_FILTER_COMPONENTS: &[&str] =
    &["benchmarks", "compatibility", "execution", "explain"];

/// Represents a discovered `.slt` test file.
#[derive(Debug)]
pub struct TestFile {
    /// The absolute path to the file.
    pub path: PathBuf,
    /// The relative path of the file under `test_files/` (used for display and matching).
    pub relative_path: PathBuf,
}

impl TestFile {
    pub fn new(path: PathBuf, test_directory: &Path) -> Result<Self> {
        let relative_path = path
            .strip_prefix(test_directory)
            .map(Path::to_path_buf)
            .map_err(|error| {
                datafusion::common::DataFusionError::Execution(format!(
                    "Discovered SQLTests test_case '{}' outside root '{}': {error}",
                    path.display(),
                    test_directory.display()
                ))
            })?;

        Ok(Self {
            path,
            relative_path,
        })
    }

    pub fn has_extension(&self, extension: &str) -> bool {
        self.path.extension() == Some(OsStr::new(extension))
    }

    pub fn relative_display(&self) -> String {
        self.relative_path.to_string_lossy().replace('\\', "/")
    }
}

/// Discover `.slt` test files under `test_directory` using `options`.
pub fn discover_test_files(
    test_directory: &Path,
    options: &Options,
) -> Result<Vec<TestFile>> {
    let effective_filters = effective_content_scope_filters(options);
    let mut files = discover_test_files_with_filters(test_directory, &effective_filters)?;
    if options.substrait {
        files.retain(|file| TestSuiteKind::classify(&file.relative_path).is_execution());
    }
    Ok(files)
}

/// Discover `.slt` test files matching `filters` without injecting suite defaults.
pub fn discover_test_files_with_filters(
    test_directory: &Path,
    filters: &[String],
) -> Result<Vec<TestFile>> {
    let mut files = read_dir_recursive(test_directory)?
        .into_iter()
        .map(|path| TestFile::new(path, test_directory))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|file| file.has_extension("slt"))
        .filter(|file| check_test_file(file, filters))
        .collect::<Vec<_>>();
    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Ok(files)
}

/// Return explicit filters, or the default suite prefixes for the selected engine.
pub fn effective_content_scope_filters(options: &Options) -> Vec<String> {
    let explicit: Vec<String> = options
        .filters
        .iter()
        .map(|filter| filter.trim().to_string())
        .filter(|filter| !filter.is_empty())
        .collect();
    if !explicit.is_empty() {
        return explicit;
    }

    let defaults = if options.substrait {
        SUBSTRAIT_DEFAULT_FILTER_PREFIXES
    } else if options.trino || options.duckdb {
        COMPATIBILITY_DEFAULT_FILTER_PREFIXES
    } else {
        CLAUSE_FIRST_DEFAULT_FILTER_PREFIXES
    };
    defaults
        .iter()
        .map(|prefix| (*prefix).to_string())
        .collect()
}

/// Check whether `file` matches `filters` while keeping TPC-DS opt-in.
pub fn check_test_file(file: &TestFile, filters: &[String]) -> bool {
    let active: Vec<&str> = filters
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|filter| !filter.is_empty())
        .collect();
    if active.is_empty() {
        return true;
    }

    let tpcds = path_uses_tpcds(&file.relative_path);
    active
        .into_iter()
        .filter(|filter| !tpcds || filter_selects_tpcds(filter))
        .any(|filter| matches_filter(&file.path, &file.relative_path, filter))
}

fn matches_filter(path: &Path, relative_path: &Path, filter: &str) -> bool {
    let normalized = filter.trim().replace('\\', "/");
    let normalized = normalized.trim_start_matches("./");
    if normalized.is_empty() {
        return false;
    }

    let rel = relative_path.to_string_lossy().replace('\\', "/");
    let rel = rel.trim_start_matches('/');
    let first = normalized.split('/').next().unwrap_or("");
    if ROOT_SCOPED_FILTER_COMPONENTS.contains(&first) {
        let prefix = normalized.trim_matches('/');
        return rel == prefix || rel.starts_with(&format!("{prefix}/"));
    }

    let full = path.to_string_lossy().replace('\\', "/");
    full.contains(normalized) || rel.contains(normalized)
}

fn filter_selects_tpcds(filter: &str) -> bool {
    filter
        .split(['/', '\\', '_', '-', '.'])
        .any(|token| token.eq_ignore_ascii_case("tpcds"))
}

pub(super) fn substrait_incompatible_filter(filter: &str) -> bool {
    let normalized = filter.trim().replace('\\', "/");
    let trimmed = normalized.trim_start_matches("./");
    if trimmed.ends_with(".srt") {
        return true;
    }
    let suite_rel = trimmed
        .split_once("test_files/")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    ["explain", "source_snapshots", "compatibility", "benchmarks"]
        .iter()
        .any(|suite| suite_rel == *suite || suite_rel.starts_with(&format!("{suite}/")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{test_options, test_tree};

    #[test]
    fn root_scoped_and_substring_filters_match_and_gate_tpcds() {
        let root = test_tree(&[
            ("execution/synthetic/base.slt", ""),
            ("execution/synthetic/stateful.slt", ""),
            (
                "execution/tpcds/clause/define/define__nullable_money.slt",
                "",
            ),
            ("explain/synthetic/base.slt", ""),
            ("compatibility/execution/clause/a.slt", ""),
            (
                "compatibility/execution/tpcds/data_shape/tpcds__decimal_nulls.slt",
                "",
            ),
            ("benchmarks/core/c01.slt", ""),
            ("source_snapshots/smoke/base.srt", ""),
        ]);

        // Default DataFusion run includes .slt defaults and excludes .srt and TPC-DS.
        let defaults = discover_test_files(root.path(), &test_options(&[], 1)).unwrap();
        let rels: Vec<String> = defaults.iter().map(TestFile::relative_display).collect();
        assert_eq!(
            rels,
            [
                "benchmarks/core/c01.slt",
                "compatibility/execution/clause/a.slt",
                "execution/synthetic/base.slt",
                "execution/synthetic/stateful.slt",
                "explain/synthetic/base.slt",
            ]
        );

        // Root-scoped prefix stays under its top-level suite and gates TPC-DS.
        let exec =
            discover_test_files(root.path(), &test_options(&["execution/synthetic"], 1))
                .unwrap();
        assert_eq!(exec.len(), 2);

        let compat = discover_test_files(
            root.path(),
            &test_options(&["compatibility/execution"], 1),
        )
        .unwrap();
        assert_eq!(
            compat
                .iter()
                .map(TestFile::relative_display)
                .collect::<Vec<_>>(),
            ["compatibility/execution/clause/a.slt"]
        );

        // Explicit tpcds token opts into TPC-DS files.
        let tpcds =
            discover_test_files(root.path(), &test_options(&["tpcds"], 1)).unwrap();
        assert_eq!(
            tpcds
                .iter()
                .map(TestFile::relative_display)
                .collect::<Vec<_>>(),
            [
                "compatibility/execution/tpcds/data_shape/tpcds__decimal_nulls.slt",
                "execution/tpcds/clause/define/define__nullable_money.slt",
            ]
        );

        // External compatibility defaults exclude execution/ and explain/.
        let mut trino = test_options(&[], 1);
        trino.trino = true;
        let trino_files = discover_test_files(root.path(), &trino).unwrap();
        assert_eq!(
            trino_files
                .iter()
                .map(TestFile::relative_display)
                .collect::<Vec<_>>(),
            [
                "benchmarks/core/c01.slt",
                "compatibility/execution/clause/a.slt",
            ]
        );

        // Substrait defaults run only execution/synthetic.
        let mut substrait = test_options(&[], 1);
        substrait.substrait = true;
        let substrait_files = discover_test_files(root.path(), &substrait).unwrap();
        assert_eq!(
            substrait_files
                .iter()
                .map(TestFile::relative_display)
                .collect::<Vec<_>>(),
            [
                "execution/synthetic/base.slt",
                "execution/synthetic/stateful.slt",
            ]
        );
    }

    #[test]
    fn tpcds_token_detection_is_boundary_aware() {
        for (selector, expected) in [
            ("tpcds", true),
            ("TPCDS__ALL_ROWS_METADATA", true),
            ("foo-tpcds.slt", true),
            ("execution/tpcds", true),
            ("notpcds", false),
            ("tpcds2", false),
            ("execution/tpch", false),
        ] {
            assert_eq!(filter_selects_tpcds(selector), expected, "{selector:?}");
        }
    }

    #[test]
    fn test_file_rejects_path_outside_test_root() {
        let temp_dir = std::env::temp_dir();
        let outside_path = temp_dir.join("elsewhere/core.slt");
        let test_root = temp_dir.join("mr-test_cases");
        let error = TestFile::new(outside_path, &test_root).unwrap_err();
        assert!(error.to_string().contains("outside root"));
    }
}
