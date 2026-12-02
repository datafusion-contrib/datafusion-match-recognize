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

//! Test-file discovery and content-filter matching helpers.

use super::Options;
use super::test_location::TestSuiteKind;
use crate::tpc_data::path_uses_tpcds;
use datafusion::common::Result;
use datafusion_sqllogictest::read_dir_recursive;
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};

/// Default directories searched by a DataFusion test run.
///
/// When no path or name filter is supplied, the runner uses these prefixes to
/// select the normal execution and explain shards.
/// TPC-DS stays opt-in through an explicit `tpcds` filter (`cargo sqltest tpcds`).
pub const CLAUSE_FIRST_DEFAULT_FILTER_PREFIXES: &[&str] = &[
    "source_snapshots/smoke",
    "source_snapshots/clause",
    "source_snapshots/support",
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
///
/// TPC-DS compatibility shards are intentionally omitted from implicit runs
/// because they use a larger reference schema and are selected explicitly.
pub const COMPATIBILITY_DEFAULT_FILTER_PREFIXES: &[&str] = &[
    "benchmarks",
    "compatibility/benchmarks",
    "compatibility/execution/clause",
    "compatibility/execution/support",
    "compatibility/explain/clause",
    "compatibility/explain/support",
];

/// Default directories searched by a Substrait round-trip run.
///
/// Substrait mode executes only DataFusion SQL logic execution test_cases under
/// `execution/`. It deliberately excludes source snapshots, EXPLAIN shards, and
/// Trino compatibility shards because those do not exercise the intended
/// export/import execution path; explicit `.srt`/source-snapshot/EXPLAIN/
/// compatibility filters are rejected by mode validation, and discovered files
/// are filtered to the `execution/` root as a backstop for substring filters.
///
/// TPC-H test_cases require an explicit filter because many use CTE and projection
/// aliases that the current DataFusion Substrait conversion does not preserve
/// in relation schemas.
pub const SUBSTRAIT_DEFAULT_FILTER_PREFIXES: &[&str] = &["execution/synthetic"];

const ROOT_SCOPED_FILTER_COMPONENTS: &[&str] = &[
    "benchmarks",
    "compatibility",
    "execution",
    "explain",
    "source_snapshots",
];

/// Represents a parsed test file.
#[derive(Debug)]
pub struct TestFile {
    /// The absolute path to the file.
    pub path: PathBuf,
    /// The relative path of the file (used for display).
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

    pub fn logical_name(&self) -> String {
        logical_test_name(&self.relative_path)
    }
}

/// Discover test files from the given directory, applying visibility and content filters.
pub fn discover_test_files(
    test_directory: &Path,
    options: &Options,
    extensions: &[&str],
) -> Result<Vec<TestFile>> {
    let effective_filters = effective_content_scope_filters(options);
    let mut files = discover_test_files_with_exact_filters(
        test_directory,
        &effective_filters,
        extensions,
    )?;
    if options.substrait {
        files.retain(|file| substrait_visible_test_file(&file.relative_path));
    }
    Ok(files)
}

/// Discover test files with exactly the supplied path/logical-name filters.
///
/// Unlike [`discover_test_files`], this helper does not inject SQLTests default
/// scope filters from [`Options`]. Use it for tools that already know their
/// root and filter scope but still need SQLTests extension filtering,
/// root-scoped matching, TPC-DS opt-in behavior, and deterministic ordering.
pub fn discover_test_files_with_exact_filters(
    test_directory: &Path,
    filters: &[String],
    extensions: &[&str],
) -> Result<Vec<TestFile>> {
    let mut files = read_dir_recursive(test_directory)?
        .into_iter()
        .map(|path| TestFile::new(path, test_directory))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|f| {
            extensions.is_empty() || extensions.iter().any(|ext| f.has_extension(ext))
        })
        .filter(|f| check_test_file(f, filters))
        .collect::<Vec<_>>();
    files.sort_by_key(|file| file.logical_name());
    Ok(files)
}

/// Return filters used for file-content matching (path or logical name).
///
/// Extension selectors (`.slt`, `.srt`) are used to choose which engines run
/// and should not broaden path-based filtering.
pub fn active_content_filters(filters: &[String]) -> Vec<&str> {
    filters
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|filter| !matches!(*filter, ".slt" | ".srt"))
        .collect()
}

/// Convert a relative test path to the logical `cargo test` style name.
pub fn logical_test_name(relative_path: &Path) -> String {
    relative_path
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "::")
        .trim_end_matches(".slt")
        .trim_end_matches(".srt")
        .to_string()
}

/// Match a normalized content filter against both the file path and logical test name.
pub fn matches_content_filter(path: &Path, relative_path: &Path, filter: &str) -> bool {
    let filter = filter_file(filter);
    if filter.is_empty() {
        return false;
    }

    if is_root_scoped_filter(filter) {
        return matches_root_scoped_path_filter(relative_path, filter)
            || matches_root_scoped_logical_filter(relative_path, filter);
    }

    path.to_string_lossy().contains(filter)
        || relative_path.to_string_lossy().contains(filter)
        || logical_test_name(relative_path).contains(filter)
}

pub(super) fn normalize_filter(filter: &str) -> String {
    let filter = filter.trim().replace('\\', std::path::MAIN_SEPARATOR_STR);
    let (file, line) = split_filter(&filter);
    let path = Path::new(file);
    if !path
        .components()
        .any(|part| matches!(part, Component::ParentDir | Component::CurDir))
        && !file.split(['/', '\\']).any(|part| part == ".")
    {
        return filter;
    }

    let path = normalize_lexical_path(path);
    let file = if path.as_os_str().is_empty() {
        ".".into()
    } else {
        path.to_string_lossy()
    };
    match line {
        Some(line) => format!("{file}:{line}"),
        None => file.into_owned(),
    }
}

pub(super) fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

pub(super) fn filter_file(filter: &str) -> &str {
    split_filter(filter).0
}

pub(super) fn split_filter(filter: &str) -> (&str, Option<u32>) {
    if let Some((file, line)) = filter.rsplit_once(':')
        && !file.ends_with(':')
        && let Ok(line) = line.parse()
    {
        return (file, Some(line));
    }
    (filter, None)
}

pub(super) fn substrait_incompatible_filter(filter: &str) -> bool {
    let normalized = normalize_filter(filter);
    let (file, _) = split_filter(&normalized);
    let path_filter = file.replace("::", std::path::MAIN_SEPARATOR_STR);
    let path = Path::new(&path_filter);
    if file == ".srt" || path.extension() == Some(OsStr::new("srt")) {
        return true;
    }

    // A selector can name a file from anywhere in the checkout. Only the path
    // below the suite root identifies which kind of test it selects.
    let suite_path = path
        .ancestors()
        .find(|ancestor| ancestor.file_name() == Some(OsStr::new("test_files")))
        .and_then(|root| path.strip_prefix(root).ok())
        .or_else(|| {
            path.is_relative()
                .then(|| path.strip_prefix(".").unwrap_or(path))
        });
    suite_path.is_some_and(|path| {
        ["explain", "source_snapshots", "compatibility", "benchmarks"]
            .iter()
            .any(|&suite| path.starts_with(suite))
    })
}

pub(super) fn is_root_scoped_filter(filter: &str) -> bool {
    first_filter_component(filter)
        .is_some_and(|component| ROOT_SCOPED_FILTER_COMPONENTS.contains(&component))
}

fn first_filter_component(filter: &str) -> Option<&str> {
    filter
        .split(['/', '\\'])
        .next()
        .and_then(|component| component.split("::").next())
        .filter(|component| !component.is_empty())
}

fn matches_root_scoped_path_filter(relative_path: &Path, filter: &str) -> bool {
    let relative_path = relative_path
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/");
    let relative_path = relative_path.trim_start_matches('/');
    let filter = filter.replace('\\', "/");
    let filter = filter.trim_matches('/');

    relative_path == filter || relative_path.starts_with(&format!("{filter}/"))
}

fn matches_root_scoped_logical_filter(relative_path: &Path, filter: &str) -> bool {
    let logical_name = logical_test_name(relative_path);
    let logical_name = logical_name.trim_start_matches("::");
    let filter = filter.replace(['/', '\\'], "::");

    logical_name == filter || logical_name.starts_with(&format!("{filter}::"))
}

/// Normalize selectors and keep only those eligible for this file's dataset.
pub(super) fn eligible_content_filters<'a>(
    relative_path: &Path,
    active_filters: &'a [&str],
) -> impl Iterator<Item = String> + 'a {
    let tpcds = path_uses_tpcds(relative_path);
    active_filters
        .iter()
        .map(|filter| normalize_filter(filter))
        .filter(move |filter| !tpcds || filter_selects_tpcds(filter_file(filter)))
}

fn filter_selects_tpcds(filter: &str) -> bool {
    filter
        .split(['/', '\\', ':', '_', '-', '.'])
        .any(|token| token.eq_ignore_ascii_case("tpcds"))
}

fn substrait_visible_test_file(relative_path: &Path) -> bool {
    TestSuiteKind::classify(relative_path).is_execution()
}

/// Match a set of filters against the file path and logical test name.
pub fn matches_content_filters(
    path: &Path,
    relative_path: &Path,
    filters: &[String],
) -> bool {
    let active_filters = active_content_filters(filters);
    if active_filters.is_empty() {
        return true;
    }

    eligible_content_filters(relative_path, &active_filters)
        .any(|filter| matches_content_filter(path, relative_path, &filter))
}
/// Return explicit filters, or the default filters for the selected mode.
///
/// Rules:
/// - Golden runs reuse their validated filters without adding suite defaults.
/// - `--substrait`: use the default DataFusion execution prefixes when
///   no explicit content filters are provided.
/// - `--trino` / `--duckdb`: use the default compatibility prefixes when no
///   explicit content filters are provided.
/// - Mixed DataFusion mode: use clause-first shard prefixes when
///   no explicit content filters are provided.
/// - TPC-DS shards remain opt-in through an explicit `tpcds` path filter.
pub fn effective_content_scope_filters(options: &Options) -> Vec<String> {
    let mut filters = options.filters.clone();
    if options.exact_scope || !active_content_filters(&filters).is_empty() {
        return filters;
    }

    let defaults = if options.substrait {
        SUBSTRAIT_DEFAULT_FILTER_PREFIXES
    } else if options.trino || options.duckdb {
        COMPATIBILITY_DEFAULT_FILTER_PREFIXES
    } else {
        CLAUSE_FIRST_DEFAULT_FILTER_PREFIXES
    };
    filters.extend(defaults.iter().map(|prefix| (*prefix).to_string()));
    filters
}

/// Check if a test file should be run based on filters.
///
/// Matches against:
/// 1. The file path (e.g., `test_files/execution/synthetic/smoke/core_clauses.slt`)
/// 2. The logical test name (e.g., `execution::synthetic::smoke::core_clauses`)
pub fn check_test_file(file: &TestFile, filters: &[String]) -> bool {
    matches_content_filters(&file.path, &file.relative_path, filters)
}

#[cfg(test)]
mod tests {
    use super::{
        TestFile, check_test_file, discover_test_files, filter_selects_tpcds,
        normalize_filter,
    };
    use crate::test_support::{test_options, test_tree};
    use std::path::PathBuf;

    #[test]
    fn root_scoped_filters_match_normalized_paths_and_logical_names() {
        let root = test_tree(&[
            ("execution/synthetic/base.slt", ""),
            ("execution/synthetic/stateful.slt", ""),
            ("source_snapshots/smoke/base.srt", ""),
            ("source_snapshots/support/helper.srt", ""),
            ("benchmarks/core/c01.slt", ""),
        ]);
        let mut options = test_options(&[], 1);
        let files = discover_test_files(root.path(), &options, &["slt", "srt"]).unwrap();
        assert_eq!(files.len(), 5);
        assert!(
            files
                .iter()
                .any(|file| file.relative_path.starts_with("benchmarks/core"))
        );
        for selector in [
            "execution/synthetic",
            " execution/synthetic ",
            r"execution\synthetic",
            " execution::synthetic ",
        ] {
            options.filters = vec![selector.into()];
            assert_eq!(
                discover_test_files(root.path(), &options, &["slt"])
                    .unwrap()
                    .len(),
                2,
                "{selector:?}"
            );
        }
        for selector in [
            "source_snapshots/smoke",
            " source_snapshots/smoke ",
            r"source_snapshots\smoke",
            " source_snapshots::smoke ",
        ] {
            options.filters = vec![selector.into()];
            assert_eq!(
                discover_test_files(root.path(), &options, &["srt"])
                    .unwrap()
                    .into_iter()
                    .map(|file| file.relative_path)
                    .collect::<Vec<_>>(),
                [PathBuf::from("source_snapshots/smoke/base.srt")],
                "{selector:?}"
            );
        }
        options.filters = vec!["benchmarks".into()];
        assert_eq!(
            discover_test_files(root.path(), &options, &["slt"])
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn test_file_rejects_path_outside_test_root() {
        let temp_dir = std::env::temp_dir();
        let outside_path = temp_dir.join("elsewhere/core.slt");
        let test_root = temp_dir.join("mr-test_cases");
        let error = TestFile::new(outside_path.clone(), &test_root)
            .expect_err("test_case outside root must be rejected");

        assert!(error.to_string().contains("outside root"));
        assert!(
            error
                .to_string()
                .contains(outside_path.to_string_lossy().as_ref())
        );
    }

    #[test]
    fn line_selectors_discover_their_file_without_broadening_its_scope() {
        let root = std::env::temp_dir().join("mr-test_cases");
        let file = TestFile::new(root.join("execution/smoke/core.slt"), &root).unwrap();
        for selector in [
            "execution/smoke/core.slt:9",
            "execution::smoke::core:9",
            "core.slt:9",
        ] {
            assert!(check_test_file(&file, &[selector.to_string()]));
        }
        assert!(!check_test_file(
            &file,
            &["explain/smoke/core.slt:9".to_string()]
        ));
        let numeric = TestFile::new(root.join("execution/smoke/123.slt"), &root).unwrap();
        for selector in ["execution::smoke::123", "execution::smoke::123:9"] {
            assert!(check_test_file(&numeric, &[selector.to_string()]));
        }
    }

    fn test_file(relative_path: &str) -> TestFile {
        TestFile {
            path: PathBuf::from("test_files").join(relative_path.trim_start_matches('/')),
            relative_path: PathBuf::from(relative_path),
        }
    }

    fn filters(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn content_filters_preserve_scope_names_and_dataset_opt_in() {
        let root_tpcds = "execution/tpcds/clause/define/define__nullable_money.slt";
        let nested_tpcds =
            "compatibility/execution/tpcds/data_shape/tpcds__decimal_nulls.slt";
        let snapshot =
            "source_snapshots/clause/rows_per_match/rows_per_match__sample.srt";
        let selected = "execution/synthetic/clause/pattern/pattern__core_variants.slt";
        for (relative, selectors, expected) in [
            (
                "/execution/tpcds/smoke/table_registration__overlap.slt",
                vec!["execution/tpcds"],
                true,
            ),
            (
                "/execution/tpcds/smoke/table_registration__overlap.slt",
                vec!["execution::tpcds"],
                true,
            ),
            (root_tpcds, vec!["execution/tpcds"], true),
            (nested_tpcds, vec!["execution/tpcds"], false),
            (root_tpcds, vec!["tpcds"], true),
            (nested_tpcds, vec!["tpcds"], true),
            ("execution/tpch/query.slt", vec!["tpcds"], false),
            (
                "compatibility/execution/clause/partition_order/partition_order__core_variants.slt",
                vec!["compatibility/execution"],
                true,
            ),
            (nested_tpcds, vec!["compatibility/execution"], false),
            (nested_tpcds, vec!["compatibility/execution/tpcds"], true),
            (selected, vec![".slt", selected], true),
            (
                "execution/synthetic/clause/pattern/pattern__extended_variants.slt",
                vec![".slt", selected],
                false,
            ),
            (
                snapshot,
                vec!["source_snapshots/clause/rows_per_match"],
                true,
            ),
            (
                snapshot,
                vec!["source_snapshots::clause::rows_per_match"],
                true,
            ),
            (snapshot, vec!["rows_per_match__sample"], true),
            (snapshot, vec!["rows_per_match__sample.srt"], true),
            (snapshot, vec![".slt", ".srt", snapshot], true),
            (
                "source_snapshots/other.srt",
                vec![".slt", ".srt", snapshot],
                false,
            ),
        ] {
            assert_eq!(
                check_test_file(&test_file(relative), &filters(&selectors)),
                expected,
                "{relative}: {selectors:?}"
            );
        }
    }

    #[test]
    fn mixed_selectors_only_discover_explicitly_selected_tpcds_shards() {
        let selectors = filters(&[
            "compatibility/execution",
            "compatibility/execution/tpcds/data_shape",
        ]);
        for (relative, expected) in [
            ("compatibility/execution/tpcds/data_shape/a.slt", true),
            ("compatibility/execution/tpcds/support/b.slt", false),
            ("compatibility/execution/support/c.slt", true),
        ] {
            assert_eq!(check_test_file(&test_file(relative), &selectors), expected);
        }
    }

    #[test]
    fn discovery_policy_selects_actual_files_for_each_option() {
        let a = "execution/synthetic/clause/pattern/a.slt";
        let b = "execution/synthetic/clause/pattern/b.slt";
        let compatibility = "compatibility/execution/clause/a.slt";
        let compat_bench = "compatibility/benchmarks/shipment.slt";
        let snapshot = "source_snapshots/clause/a.srt";
        let tree = test_tree(&[
            (a, ""),
            (b, ""),
            (compatibility, ""),
            (compat_bench, ""),
            (snapshot, ""),
            ("execution/custom/excluded.slt", ""),
            ("compatibility/execution/tpcds/excluded.slt", ""),
        ]);
        let mut trino = test_options(&[], 1);
        trino.trino = true;
        let mut duckdb = test_options(&[], 1);
        duckdb.duckdb = true;
        for (label, options, extensions, expected) in [
            (
                "defaults",
                test_options(&[], 1),
                vec!["slt", "srt"],
                vec![compat_bench, compatibility, a, b, snapshot],
            ),
            (
                "Trino",
                trino,
                vec!["slt", "srt"],
                vec![compat_bench, compatibility],
            ),
            (
                "DuckDB",
                duckdb,
                vec!["slt", "srt"],
                vec![compat_bench, compatibility],
            ),
            (
                "explicit file",
                test_options(&[a, ".slt"], 1),
                vec!["slt"],
                vec![a],
            ),
            (
                "extension only",
                test_options(&[".slt"], 1),
                vec!["slt"],
                vec![compat_bench, compatibility, a, b],
            ),
        ] {
            let actual = discover_test_files(tree.path(), &options, &extensions)
                .unwrap()
                .into_iter()
                .map(|file| file.relative_path)
                .collect::<Vec<_>>();
            let expected = expected.into_iter().map(PathBuf::from).collect::<Vec<_>>();
            assert_eq!(actual, expected, "{label}");
        }
    }

    #[test]
    fn curdir_selectors_normalize_for_root_scoped_and_line_discovery() {
        let sep = std::path::MAIN_SEPARATOR_STR;
        for (selector, expected) in [
            ("./execution/synthetic", format!("execution{sep}synthetic")),
            ("execution/./synthetic", format!("execution{sep}synthetic")),
            (
                "./execution/./synthetic/base.slt:9",
                format!("execution{sep}synthetic{sep}base.slt:9"),
            ),
            ("execution/synthetic/.", format!("execution{sep}synthetic")),
            (
                "./a/../execution/synthetic",
                format!("execution{sep}synthetic"),
            ),
            (".", ".".to_string()),
            ("./", ".".to_string()),
            (".slt", ".slt".to_string()),
            (".srt", ".srt".to_string()),
            ("", String::new()),
        ] {
            assert_eq!(normalize_filter(selector), expected, "{selector:?}");
        }

        let root = test_tree(&[
            ("execution/synthetic/base.slt", ""),
            ("execution/synthetic/stateful.slt", ""),
            ("explain/synthetic/base.slt", ""),
        ]);
        for selector in [
            "./execution/synthetic",
            "execution/./synthetic",
            "execution/synthetic/.",
            r".\execution\.\synthetic",
        ] {
            let options = test_options(&[selector], 1);
            let files = discover_test_files(root.path(), &options, &["slt"]).unwrap();
            assert_eq!(files.len(), 2, "{selector:?}");
        }

        let base = test_file("execution/synthetic/base.slt");
        let explain = test_file("explain/synthetic/base.slt");
        for selector in [
            "./execution/synthetic/base.slt:9",
            "execution/./synthetic/base.slt:9",
        ] {
            assert!(
                check_test_file(&base, &filters(&[selector])),
                "{selector:?}"
            );
            assert!(
                !check_test_file(&explain, &filters(&[selector])),
                "{selector:?}"
            );
        }
    }

    #[test]
    fn tpcds_filename_selectors_opt_in_without_broadening_non_tpcds_filters() {
        let decimal_nulls =
            "compatibility/trino/execution/tpcds/data_shape/tpcds__decimal_nulls.slt";
        let dense_streams = "execution/tpcds/clause/after_match_skip/after_match_skip__dense_tpcds_streams.slt";
        let unmatched_streams = "execution/tpcds/clause/rows_per_match/rows_per_match__unmatched_tpcds_streams.slt";
        let bench_part = "benchmarks/tpcds/queries/q08_no_partition_tpcds.slt.part";
        for (relative, selector, expected) in [
            (decimal_nulls, "tpcds__decimal_nulls", true),
            (decimal_nulls, "tpcds__decimal_nulls.slt", true),
            (decimal_nulls, "tpcds__decimal_nulls.slt:9", true),
            (dense_streams, "after_match_skip__dense_tpcds_streams", true),
            (
                unmatched_streams,
                "rows_per_match__unmatched_tpcds_streams.slt",
                true,
            ),
            (bench_part, "q08_no_partition_tpcds.slt.part", true),
            (decimal_nulls, "decimal_nulls", false),
            (dense_streams, "after_match_skip", false),
        ] {
            assert_eq!(
                check_test_file(&test_file(relative), &filters(&[selector])),
                expected,
                "{relative}: {selector:?}"
            );
        }

        for (selector, expected) in [
            ("TPCDS__ALL_ROWS_METADATA", true),
            ("foo-tpcds.slt", true),
            ("execution::tpcds", true),
            ("notpcds", false),
            ("tpcds2", false),
            ("execution/tpch", false),
        ] {
            assert_eq!(filter_selects_tpcds(selector), expected, "{selector:?}");
        }
    }
}
