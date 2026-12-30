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

//! Runs `.slt` test suites with `--complete` preflight and non-interactive heartbeats.

use super::Options;
use super::common::{FileExecutionResult, TestStats, discover_test_files_with_filters};
use super::discovery::{TestFile, effective_content_scope_filters};
use super::test_location::TestSuiteKind;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::{DataFusionError, Result};
use datafusion_sql_testing::slt::print_execution_summary;
use datafusion_sql_testing::slt::scratch::{scratch_file_check, setup_scratch_dir};
use futures::stream::StreamExt;
use indicatif::{HumanDuration, MultiProgress, ProgressDrawTarget, ProgressStyle};
use sqllogictest::{DefaultColumnType, Injected, Record};
use std::fs;
use std::future::Future;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tokio::sync::Notify;
use tokio::time::{Duration, MissedTickBehavior};

const PROGRESS_HEARTBEAT_INTERVAL_SECS: u64 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqltestsRunMode {
    DataFusion,
    Substrait,
    Trino,
    DuckDb,
}

#[derive(Debug, Clone)]
pub struct SqltestsRunPlan {
    pub mode: SqltestsRunMode,
    pub roots: TestCaseRoots,
    pub options: Options,
}

/// Absolute filesystem roots used by one test_case run.
///
/// Keeping both paths in the run plan prevents the engines from deriving
/// scratch locations from the process-wide current directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCaseRoots {
    test_root: PathBuf,
    scratch_root: PathBuf,
}

impl TestCaseRoots {
    pub fn new(test_root: PathBuf, scratch_root: PathBuf) -> Result<Self> {
        ensure_absolute_root("test_case", &test_root)?;
        ensure_absolute_root("scratch", &scratch_root)?;
        Ok(Self {
            test_root,
            scratch_root,
        })
    }

    pub fn test_root(&self) -> &Path {
        &self.test_root
    }

    pub fn scratch_root(&self) -> &Path {
        &self.scratch_root
    }
}

fn ensure_absolute_root(label: &str, root: &Path) -> Result<()> {
    if root.is_absolute() {
        return Ok(());
    }

    Err(DataFusionError::Execution(format!(
        "SQLTests {label} root must be absolute, got '{}'",
        root.display()
    )))
}

impl SqltestsRunPlan {
    pub fn summary_suffix(&self) -> &'static str {
        match self.mode {
            SqltestsRunMode::DataFusion | SqltestsRunMode::Trino => "",
            SqltestsRunMode::DuckDb => " (DuckDB)",
            SqltestsRunMode::Substrait => " (Substrait)",
        }
    }
}

pub fn resolve_sqltests_run_plan(
    testing_dir: &Path,
    options: &Options,
) -> Result<SqltestsRunPlan> {
    ensure_absolute_root("testing", testing_dir)?;
    let test_root = testing_dir.join("test_files");
    let roots = TestCaseRoots::new(test_root.clone(), test_root.join("scratch"))?;
    let mut scoped_options = options.clone();

    if options.complete {
        let is_trino = preflight_complete_selection(&test_root, &mut scoped_options)?;
        if is_trino {
            scoped_options.trino = true;
            return Ok(SqltestsRunPlan {
                mode: SqltestsRunMode::Trino,
                roots,
                options: scoped_options,
            });
        }
        return Ok(SqltestsRunPlan {
            mode: SqltestsRunMode::DataFusion,
            roots,
            options: scoped_options,
        });
    }

    scoped_options.filters = effective_content_scope_filters(&scoped_options);

    let mode = if options.substrait {
        SqltestsRunMode::Substrait
    } else if options.trino {
        SqltestsRunMode::Trino
    } else if options.duckdb {
        SqltestsRunMode::DuckDb
    } else {
        SqltestsRunMode::DataFusion
    };

    Ok(SqltestsRunPlan {
        mode,
        roots,
        options: scoped_options,
    })
}

fn resolve_complete_path(test_root: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    let direct = test_root.join(path);
    if direct.exists() {
        return direct;
    }
    for prefix in ["match-recognize-testing-e2e/test_files", "test_files"] {
        if let Ok(stripped) = path.strip_prefix(prefix) {
            return test_root.join(stripped);
        }
    }
    direct
}

fn validate_complete_target(
    canonical_root: &Path,
    target: &Path,
    suffixes: &[&str],
) -> Result<PathBuf> {
    let canonical_target = fs::canonicalize(target).map_err(|error| {
        DataFusionError::Execution(format!(
            "failed to resolve golden test_case '{}': {error}",
            target.display()
        ))
    })?;
    if !canonical_target.starts_with(canonical_root) {
        return Err(DataFusionError::Execution(format!(
            "golden test_case '{}' escapes test_case root '{}'",
            target.display(),
            canonical_root.display()
        )));
    }
    if !canonical_target
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| suffixes.iter().any(|suffix| name.ends_with(suffix)))
    {
        return Err(DataFusionError::Execution(format!(
            "golden test_case '{}' resolves to an unsupported update target",
            target.display()
        )));
    }
    Ok(canonical_target)
}

/// Validate `--complete` scope, include write-closure, and engine ownership before any writes.
///
/// Returns `true` when the selected scope is owned by the Trino golden oracle.
fn preflight_complete_selection(test_root: &Path, options: &mut Options) -> Result<bool> {
    let requested: Vec<&str> = options
        .filters
        .iter()
        .map(|filter| filter.trim())
        .filter(|filter| !filter.is_empty())
        .collect();
    if requested.is_empty() {
        return Err(DataFusionError::Execution(
            "--complete requires one or more explicit .slt file or directory paths under test_files"
                .to_string(),
        ));
    }

    let canonical_root = fs::canonicalize(test_root).map_err(|error| {
        DataFusionError::Execution(format!(
            "failed to resolve golden test_case root '{}': {error}",
            test_root.display()
        ))
    })?;

    let mut selected_roots = Vec::with_capacity(requested.len());
    let mut normalized_filters = Vec::with_capacity(requested.len());
    for raw in requested {
        let selected_path = resolve_complete_path(test_root, raw);
        let canonical_selected = fs::canonicalize(&selected_path).map_err(|error| {
            DataFusionError::Execution(format!(
                "golden path does not exist: {} ({error})",
                selected_path.display()
            ))
        })?;
        let relative_selected = canonical_selected
            .strip_prefix(&canonical_root)
            .map_err(|_| {
                DataFusionError::Execution(format!(
                    "golden path '{}' must stay under test_case root '{}'",
                    selected_path.display(),
                    canonical_root.display()
                ))
            })?;
        if relative_selected.as_os_str().is_empty() {
            return Err(DataFusionError::Execution(format!(
                "golden path must name a test_case file or a narrower directory below {}",
                canonical_root.display()
            )));
        }

        let metadata = fs::metadata(&canonical_selected).map_err(|error| {
            DataFusionError::Execution(format!(
                "failed to inspect golden path '{}': {error}",
                canonical_selected.display()
            ))
        })?;
        let selected_is_file = metadata.is_file();
        let selected_is_dir = metadata.is_dir();
        if selected_is_file
            && canonical_selected.extension().and_then(|ext| ext.to_str()) != Some("slt")
        {
            return Err(DataFusionError::Execution(format!(
                "golden file must end in .slt: {}",
                canonical_selected.display()
            )));
        }
        if !selected_is_file && !selected_is_dir {
            return Err(DataFusionError::Execution(format!(
                "golden path must be a test_case file or directory: {}",
                canonical_selected.display()
            )));
        }

        let mut filter = relative_selected.to_string_lossy().replace('\\', "/");
        if selected_is_dir {
            filter.push('/');
        }
        selected_roots.push(canonical_selected);
        normalized_filters.push(filter);
    }

    let discovered =
        discover_test_files_with_filters(&canonical_root, &normalized_filters)?;
    let Some((first, rest)) = discovered.split_first() else {
        return Err(DataFusionError::Execution(
            "golden path selects no executable .slt test_cases".to_string(),
        ));
    };

    let uses_trino = |test_case: &TestFile| {
        TestSuiteKind::classify(&test_case.relative_path).uses_trino_golden_oracle()
    };
    let is_trino = uses_trino(first);
    if rest
        .iter()
        .any(|test_case| uses_trino(test_case) != is_trino)
    {
        return Err(DataFusionError::Execution(
            "--complete selects both Trino and DataFusion test_cases. Choose a test_case or narrower directory for one engine."
                .to_string(),
        ));
    }
    if options.trino && !is_trino {
        return Err(DataFusionError::Execution(
            "--trino --complete cannot update DataFusion-owned test_cases; omit --trino"
                .to_string(),
        ));
    }

    for test_case in &discovered {
        let target =
            validate_complete_target(&canonical_root, &test_case.path, &[".slt"])?;
        if !selected_roots
            .iter()
            .any(|selected| target.starts_with(selected))
        {
            return Err(DataFusionError::Execution(format!(
                "golden selector matched test_case '{}' outside its selected subtree",
                target.display()
            )));
        }
        let records = sqllogictest::parse_file::<DefaultColumnType>(&test_case.path)
            .map_err(|error| {
                DataFusionError::Execution(format!(
                    "failed to prepare SQLLogicTest test_case '{}': {error}",
                    test_case.path.display()
                ))
            })?;
        for record in records {
            if let Record::Injected(Injected::BeginInclude(include)) = record {
                validate_complete_target(
                    &canonical_root,
                    Path::new(&include),
                    &[".slt", ".slt.part"],
                )?;
            }
        }
    }

    options.filters = normalized_filters;
    Ok(is_trino)
}

/// Run and report the selected `.slt` files.
pub async fn run_test_suite<RunFile, RunFileFut>(
    options: &Options,
    roots: &TestCaseRoots,
    test_files: Vec<TestFile>,
    run_file: RunFile,
) -> Result<TestStats>
where
    RunFile: Fn(TestFile, MultiProgress, ProgressStyle) -> RunFileFut
        + Clone
        + Send
        + Sync
        + 'static,
    RunFileFut: Future<Output = Result<FileExecutionResult>> + Send + 'static,
{
    let progress = MultiProgress::with_draw_target(ProgressDrawTarget::stderr_with_hz(1));
    let progress_style =
        ProgressStyle::with_template("[{elapsed_precise}] {pos:>5} {msg}").unwrap();

    let scratch_paths: Vec<PathBuf> =
        test_files.iter().map(|file| file.path.clone()).collect();
    let scratch_errors = scratch_file_check(&scratch_paths)?;
    if !scratch_errors.is_empty() {
        eprintln!("Scratch file sanity check failed:");
        for error in &scratch_errors {
            eprintln!("  {error}");
        }

        eprintln!(
            "\nTemporary file check failed. Please ensure that within each test file, any scratch file created is placed under a folder with the same name as the test file (without extension).\nExample: inside `join.slt`, temporary files must be created under `.../scratch/join/`\n"
        );

        return datafusion::common::exec_err!("sqllogictests scratch file check failed");
    }

    for test_file in &test_files {
        setup_scratch_dir(roots.scratch_root(), &test_file.relative_path)?;
    }

    let num_files = test_files.len();
    let completed_files = Arc::new(AtomicUsize::new(0));
    let failed_files = Arc::new(AtomicUsize::new(0));
    let start = Instant::now();

    let heartbeat = if std::io::stderr().is_terminal() {
        None
    } else {
        let heartbeat_stop = Arc::new(Notify::new());
        eprintln!(
            "[sqltests] Running {num_files} SQL logic test file(s); heartbeat every {PROGRESS_HEARTBEAT_INTERVAL_SECS}s"
        );

        Some((
            Arc::clone(&heartbeat_stop),
            spawn_progress_heartbeat(
                num_files,
                Arc::clone(&completed_files),
                Arc::clone(&failed_files),
                Arc::clone(&heartbeat_stop),
                start,
            ),
        ))
    };

    let track_result = |result: Result<FileExecutionResult>| {
        match &result {
            Ok(file_result) if file_result.errors > 0 => {
                failed_files.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "[sqltests] FAILED {}: {}",
                    file_result.path.display(),
                    file_result.failures.first().map_or(
                        "file reported failures without a diagnostic",
                        String::as_str
                    )
                );
            }
            Err(error) => {
                failed_files.fetch_add(1, Ordering::Relaxed);
                eprintln!("[sqltests] FAILED: {error}");
            }
            _ => {}
        }
        completed_files.fetch_add(1, Ordering::Relaxed);
        result
    };

    let results = futures::stream::iter(test_files)
        .map(|test_file| {
            let run_file = run_file.clone();
            let progress = progress.clone();
            let progress_style = progress_style.clone();
            SpawnedTask::spawn(async move {
                run_file(test_file, progress, progress_style).await
            })
            .join()
        })
        .buffer_unordered(options.test_threads.get())
        .map(|result| match result {
            Ok(inner_result) => inner_result,
            Err(e) => Err(DataFusionError::Execution(format!("Join error: {e}"))),
        })
        .map(track_result)
        .collect()
        .await;

    let summary = print_execution_summary(results, roots.test_root(), num_files);

    if let Some((heartbeat_stop, heartbeat)) = heartbeat {
        heartbeat_stop.notify_one();
        if let Err(err) = heartbeat.await {
            eprintln!(
                "[sqltests] WARNING: failed to stop progress heartbeat cleanly: {err}"
            );
        }
    }

    summary
}

fn spawn_progress_heartbeat(
    total_files: usize,
    completed_files: Arc<AtomicUsize>,
    failed_files: Arc<AtomicUsize>,
    stop_signal: Arc<Notify>,
    start: Instant,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker =
            tokio::time::interval(Duration::from_secs(PROGRESS_HEARTBEAT_INTERVAL_SECS));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let _ = ticker.tick().await;

        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    let completed = completed_files.load(Ordering::Relaxed);
                    let failed = failed_files.load(Ordering::Relaxed);
                    eprintln!(
                        "[sqltests] progress: {completed}/{total_files} files complete ({failed} failed), elapsed {}",
                        HumanDuration(start.elapsed())
                    );
                }
                _ = stop_signal.notified() => {
                    break;
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::test_options;

    #[test]
    fn sqltest_run_plan_selects_modes() {
        use SqltestsRunMode::{DataFusion, DuckDb, Substrait, Trino};
        let testing = std::env::temp_dir().join("testing-e2e");
        for (trino, duckdb, substrait, expected) in [
            (false, false, false, DataFusion),
            (true, false, false, Trino),
            (false, true, false, DuckDb),
            (false, false, true, Substrait),
        ] {
            let mut options = test_options(&[], 4);
            options.trino = trino;
            options.duckdb = duckdb;
            options.substrait = substrait;
            let plan = resolve_sqltests_run_plan(&testing, &options).unwrap();
            assert_eq!(plan.mode, expected);
            assert_eq!(plan.roots.test_root(), testing.join("test_files"));
            assert_eq!(
                plan.roots.scratch_root(),
                testing.join("test_files/scratch")
            );
        }
        let error =
            resolve_sqltests_run_plan(Path::new("testing-e2e"), &test_options(&[], 4))
                .unwrap_err()
                .to_string();
        assert!(error.contains("testing root must be absolute"));
        assert!(error.contains("testing-e2e"));
    }

    fn write_test_case(path: &Path) {
        fs::create_dir_all(path.parent().expect("test_case has parent"))
            .expect("create test_case directory");
        fs::write(path, "query I\nSELECT 1;\n----\n1\n").expect("write test_case");
    }

    fn complete_options(filters: &[&str], trino: bool) -> Options {
        let mut options = test_options(filters, 1);
        options.complete = true;
        options.trino = trino;
        options
    }

    #[track_caller]
    fn assert_complete_error(
        testing_dir: &Path,
        filters: &[&str],
        trino: bool,
        expected: &str,
    ) {
        let error =
            resolve_sqltests_run_plan(testing_dir, &complete_options(filters, trino))
                .unwrap_err();
        assert!(error.to_string().contains(expected), "{filters:?}: {error}");
    }

    #[test]
    fn complete_preflight_validates_paths_and_requires_narrow_scope() {
        let temp = tempfile::tempdir().unwrap();
        let testing = temp.path().join("testing");
        let root = testing.join("test_files");
        write_test_case(&root.join("execution/synthetic/smoke/sample.slt"));
        fs::create_dir_all(root.join("empty")).unwrap();
        fs::write(root.join("README.md"), "notes\n").unwrap();
        write_test_case(&temp.path().join("outside.slt"));

        for (filter, expected_filter) in [
            (
                "execution/synthetic/smoke/sample.slt",
                "execution/synthetic/smoke/sample.slt",
            ),
            (
                "match-recognize-testing-e2e/test_files/execution/synthetic/smoke/sample.slt",
                "execution/synthetic/smoke/sample.slt",
            ),
            ("execution/synthetic/smoke", "execution/synthetic/smoke/"),
        ] {
            let plan =
                resolve_sqltests_run_plan(&testing, &complete_options(&[filter], false))
                    .unwrap();
            assert_eq!(plan.mode, SqltestsRunMode::DataFusion);
            assert_eq!(plan.options.filters, vec![expected_filter]);
        }

        assert_complete_error(&testing, &[], false, "requires one or more explicit");
        assert_complete_error(&testing, &["."], false, "narrower directory");
        assert_complete_error(&testing, &["README.md"], false, "must end in .slt");
        assert_complete_error(&testing, &["empty"], false, "selects no executable");
        assert_complete_error(&testing, &["missing.slt"], false, "does not exist");
        assert_complete_error(
            &testing,
            &["../../outside.slt"],
            false,
            "must stay under test_case root",
        );

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                temp.path().join("outside.slt"),
                root.join("escape.slt"),
            )
            .unwrap();
            assert_complete_error(
                &testing,
                &["escape.slt"],
                false,
                "must stay under test_case root",
            );
        }
    }

    #[test]
    fn complete_preflight_infers_trino_and_rejects_mixed_or_wrong_engine() {
        let temp = tempfile::tempdir().unwrap();
        let testing = temp.path().join("testing");
        let root = testing.join("test_files");
        let compat = "compatibility/execution/sample.slt";
        let local = "execution/sample.slt";
        let benchmark = "benchmarks/core/sample.slt";
        for test_path in [compat, local, benchmark] {
            write_test_case(&root.join(test_path));
        }

        for path in [
            compat,
            "compatibility",
            "compatibility/execution",
            benchmark,
        ] {
            let plan =
                resolve_sqltests_run_plan(&testing, &complete_options(&[path], false))
                    .unwrap();
            assert_eq!(plan.mode, SqltestsRunMode::Trino, "{path}");
            assert!(plan.options.trino, "{path}");
        }

        assert_complete_error(
            &testing,
            &[compat, local],
            false,
            "selects both Trino and DataFusion test_cases",
        );
        assert_complete_error(
            &testing,
            &[local],
            true,
            "--trino --complete cannot update DataFusion-owned test_cases",
        );
    }

    #[test]
    fn complete_preflight_validates_include_write_closure() {
        let temp = tempfile::tempdir().unwrap();
        let testing = temp.path().join("testing");
        let root = testing.join("test_files");
        let wrapper = "execution/synthetic/sample.slt";
        let included = "shared/setup.slt.part";
        fs::create_dir_all(root.join(wrapper).parent().unwrap()).unwrap();
        fs::create_dir_all(root.join(included).parent().unwrap()).unwrap();
        fs::write(root.join(included), "statement ok\nSELECT 1;\n").unwrap();
        fs::write(
            root.join(wrapper),
            "include ../../shared/setup.slt.part\n\nquery I\nSELECT 1;\n----\n1\n",
        )
        .unwrap();
        resolve_sqltests_run_plan(&testing, &complete_options(&[wrapper], false))
            .unwrap();

        fs::write(
            testing.join("outside.slt.part"),
            "statement ok\nSELECT 1;\n",
        )
        .unwrap();
        fs::write(root.join(wrapper), "include ../../../outside.slt.part\n").unwrap();
        assert_complete_error(&testing, &[wrapper], false, "escapes test_case root");
    }
}
