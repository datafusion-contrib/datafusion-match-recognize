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

//! Runs test_case suites and reports periodic progress in non-interactive jobs.

use super::Options;
use super::common::{
    FileExecutionResult, TestStats, discover_test_files_with_exact_filters,
    parse_test_records,
};
use super::discovery::{TestFile, effective_content_scope_filters, filter_file};
use super::test_cases::resolve_test_includes;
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

/// Discovery and execution settings for one test_case format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlTestSuite {
    pub label: &'static str,
    pub extensions: &'static [&'static str],
    pub prepare_scratch: bool,
    pub force_sequential: bool,
}

pub const SQL_LOGIC_TEST_SUITE: SqlTestSuite = SqlTestSuite {
    label: "SQL logic",
    extensions: &["slt"],
    prepare_scratch: true,
    force_sequential: false,
};

pub const SOURCE_SNAPSHOT_TEST_SUITE: SqlTestSuite = SqlTestSuite {
    label: "source snapshot",
    extensions: &["srt"],
    prepare_scratch: false,
    // Two wrappers may include the same leaf. Keep completion and comparison
    // deterministic by processing source snapshots in discovery order.
    force_sequential: true,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqltestsRunMode {
    Mixed,
    Substrait,
    Trino,
    DuckDb,
}

#[derive(Debug, Clone)]
pub struct SqltestsRunPlan {
    pub mode: SqltestsRunMode,
    pub steps: Vec<SqltestsSuiteStep>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqltestsSuiteStep {
    Logic,
    SourceSnapshot,
}

impl SqltestsSuiteStep {
    /// Use the same test_case format for discovery, listing, and execution.
    pub fn suite(self) -> SqlTestSuite {
        match self {
            Self::Logic => SQL_LOGIC_TEST_SUITE,
            Self::SourceSnapshot => SOURCE_SNAPSHOT_TEST_SUITE,
        }
    }
}

impl SqltestsRunPlan {
    pub fn summary_suffix(&self) -> &'static str {
        match self.mode {
            SqltestsRunMode::Mixed | SqltestsRunMode::Trino => "",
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
                steps: vec![SqltestsSuiteStep::Logic],
                roots,
                options: scoped_options,
            });
        }
        return Ok(SqltestsRunPlan {
            mode: SqltestsRunMode::Mixed,
            steps: resolve_sqltests_suite_steps(&scoped_options),
            roots,
            options: scoped_options,
        });
    }

    scoped_options.filters = effective_content_scope_filters(&scoped_options);

    if options.substrait {
        return Ok(SqltestsRunPlan {
            mode: SqltestsRunMode::Substrait,
            steps: vec![SqltestsSuiteStep::Logic],
            roots,
            options: scoped_options,
        });
    }

    if options.trino {
        return Ok(SqltestsRunPlan {
            mode: SqltestsRunMode::Trino,
            steps: vec![SqltestsSuiteStep::Logic],
            roots,
            options: scoped_options,
        });
    }

    if options.duckdb {
        return Ok(SqltestsRunPlan {
            mode: SqltestsRunMode::DuckDb,
            steps: vec![SqltestsSuiteStep::Logic],
            roots,
            options: scoped_options,
        });
    }

    Ok(SqltestsRunPlan {
        mode: SqltestsRunMode::Mixed,
        steps: resolve_sqltests_suite_steps(options),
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

fn is_executable_case(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|extension| extension.to_str()),
        Some("slt" | "srt")
    )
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
    if requested.is_empty() || requested.iter().any(|f| matches!(*f, ".slt" | ".srt")) {
        return Err(DataFusionError::Execution(
            "--complete requires one or more explicit .slt/.srt file or directory paths under test_files"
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
        if selected_is_file && !is_executable_case(&canonical_selected) {
            return Err(DataFusionError::Execution(format!(
                "golden file must end in .slt or .srt: {}",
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

    let discovered = discover_test_files_with_exact_filters(
        &canonical_root,
        &normalized_filters,
        &["slt", "srt"],
    )?;
    let Some((first, rest)) = discovered.split_first() else {
        return Err(DataFusionError::Execution(
            "golden path selects no executable .slt or .srt test_cases".to_string(),
        ));
    };

    let uses_trino = |test_case: &TestFile| {
        test_case.has_extension("slt")
            && TestSuiteKind::classify(&test_case.relative_path)
                .uses_trino_golden_oracle()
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
        let target = validate_complete_target(
            &canonical_root,
            &test_case.path,
            &[".slt", ".srt"],
        )?;
        if !selected_roots
            .iter()
            .any(|selected| target.starts_with(selected))
        {
            return Err(DataFusionError::Execution(format!(
                "golden selector matched test_case '{}' outside its selected subtree",
                target.display()
            )));
        }
        if test_case.has_extension("srt") {
            let resolved = resolve_test_includes(&test_case.path).map_err(|error| {
                DataFusionError::Execution(format!(
                    "failed to resolve source-snapshot includes for '{}': {error}",
                    test_case.path.display()
                ))
            })?;
            for leaf in resolved.leaf_files {
                validate_complete_target(&canonical_root, &leaf.path, &[".srt"])?;
            }
        } else {
            let records = parse_test_records::<DefaultColumnType>(&test_case.path, true)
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
    }

    options.filters = normalized_filters;
    options.exact_scope = true;
    Ok(is_trino)
}

pub fn resolve_sqltests_suite_steps(options: &Options) -> Vec<SqltestsSuiteStep> {
    if options.trino || options.duckdb || options.substrait {
        return vec![SqltestsSuiteStep::Logic];
    }

    match select_suite_by_extension(&options.filters) {
        Some(step) => vec![step],
        None => vec![SqltestsSuiteStep::Logic, SqltestsSuiteStep::SourceSnapshot],
    }
}

fn select_suite_by_extension(filters: &[String]) -> Option<SqltestsSuiteStep> {
    if filters.is_empty() {
        return None;
    }

    let filters = filters.iter().map(|filter| filter.trim());
    let explicit_logic = filters.clone().any(|filter| filter == ".slt");
    let explicit_source = filters.clone().any(|filter| filter == ".srt");
    // Bare selectors constrain the format independently of content filters.
    let (logic, source) = if explicit_logic || explicit_source {
        (explicit_logic, explicit_source)
    } else {
        let mut paths = filters.map(filter_file);
        (
            paths.clone().all(|path| path.ends_with(".slt")),
            paths.all(|path| path.ends_with(".srt")),
        )
    };

    match (logic, source) {
        (true, false) => Some(SqltestsSuiteStep::Logic),
        (false, true) => Some(SqltestsSuiteStep::SourceSnapshot),
        _ => None,
    }
}

/// Run and report the selected files for one test_case format.
pub async fn run_test_suite<RunFile, RunFileFut>(
    suite: SqlTestSuite,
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
    let progress_style = ProgressStyle::with_template(
        "[{elapsed_precise}] {bar:40.cyan/blue} {pos:>7}/{len:7} {msg}",
    )
    .unwrap()
    .progress_chars("##-");

    if suite.prepare_scratch {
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

            return datafusion::common::exec_err!(
                "sqllogictests scratch file check failed"
            );
        }

        for test_file in &test_files {
            setup_scratch_dir(roots.scratch_root(), &test_file.relative_path)?;
        }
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
            "[sqltests] Running {num_files} {} test file(s); heartbeat every {}s",
            suite.label, PROGRESS_HEARTBEAT_INTERVAL_SECS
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

    let results = if suite.force_sequential {
        let mut results = Vec::with_capacity(num_files);
        for test_file in test_files {
            let result =
                run_file(test_file, progress.clone(), progress_style.clone()).await;
            results.push(track_result(result));
        }
        results
    } else {
        futures::stream::iter(test_files)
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
            .await
    };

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
    use crate::engines::discovery::discover_test_files;
    use crate::test_support::{test_options, test_tree};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn sqltest_run_plan_selects_modes_and_steps() {
        use SqltestsRunMode::{DuckDb, Mixed, Trino};
        use SqltestsSuiteStep::{Logic, SourceSnapshot};
        let testing = std::env::temp_dir().join("testing-e2e");
        for (filters, trino, duckdb, mode, steps) in [
            (vec![], false, false, Mixed, vec![Logic, SourceSnapshot]),
            (vec![], true, false, Trino, vec![Logic]),
            (vec![], false, true, DuckDb, vec![Logic]),
            (vec![".slt"], false, false, Mixed, vec![Logic]),
            (vec![".srt"], false, false, Mixed, vec![SourceSnapshot]),
            (
                vec!["smoke.srt:12"],
                false,
                false,
                Mixed,
                vec![SourceSnapshot],
            ),
            (
                vec!["smoke.srt.extra"],
                false,
                false,
                Mixed,
                vec![Logic, SourceSnapshot],
            ),
            (
                vec!["base.slt", "source.srt"],
                false,
                false,
                Mixed,
                vec![Logic, SourceSnapshot],
            ),
        ] {
            let mut options = test_options(&filters, 4);
            options.trino = trino;
            options.duckdb = duckdb;
            let plan = resolve_sqltests_run_plan(&testing, &options).unwrap();
            assert_eq!((plan.mode, plan.steps), (mode, steps));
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

    #[test]
    fn explicit_suite_selectors_restrict_content_filters() {
        let logic = "execution/synthetic/example.slt";
        let source = "source_snapshots/smoke/example.srt";
        let test_cases = test_tree(&[
            (&format!("test_files/{logic}"), ""),
            (&format!("test_files/{source}"), ""),
            ("test_files/execution/synthetic/other.slt", ""),
            ("test_files/source_snapshots/smoke/other.srt", ""),
        ]);
        for (filters, expected) in [
            (vec![" .srt ", "example"], vec![source]),
            (vec![".slt", "example"], vec![logic]),
            (vec![".srt", ".slt", "example"], vec![logic, source]),
        ] {
            let plan =
                resolve_sqltests_run_plan(test_cases.path(), &test_options(&filters, 1))
                    .unwrap();
            let files = plan.steps.iter().flat_map(|step| {
                discover_test_files(
                    plan.roots.test_root(),
                    &plan.options,
                    step.suite().extensions,
                )
                .unwrap()
            });
            assert_eq!(
                files.map(|file| file.relative_path).collect::<Vec<_>>(),
                expected.into_iter().map(PathBuf::from).collect::<Vec<_>>(),
                "{filters:?}",
            );
        }
    }

    #[tokio::test]
    async fn source_suite_runs_supplied_files_sequentially_in_order() {
        let options = test_options(&[], 4);
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().to_path_buf();
        let roots = TestCaseRoots::new(root.clone(), root.join("scratch")).unwrap();
        let files = ["z.srt", "a.srt"].map(|name| TestFile {
            path: root.join(name),
            relative_path: PathBuf::from(name),
        });
        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_for_files = Arc::clone(&observed);
        let active = Arc::new(AtomicBool::new(false));

        let stats = run_test_suite(
            SOURCE_SNAPSHOT_TEST_SUITE,
            &options,
            &roots,
            files.into(),
            move |file, _, _| {
                let observed = Arc::clone(&observed_for_files);
                let active = Arc::clone(&active);
                async move {
                    assert!(!active.swap(true, Ordering::SeqCst));
                    observed.lock().unwrap().push(file.relative_path);
                    tokio::task::yield_now().await;
                    active.store(false, Ordering::SeqCst);
                    Ok(FileExecutionResult {
                        path: file.path,
                        success: 1,
                        errors: 0,
                        failures: Vec::new(),
                    })
                }
            },
        )
        .await
        .unwrap();

        assert_eq!(stats.num_files, 2);
        assert_eq!(stats.num_tests, 2);
        assert_eq!(
            *observed.lock().unwrap(),
            vec![PathBuf::from("z.srt"), PathBuf::from("a.srt")]
        );
        assert!(!roots.scratch_root().exists());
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
            assert_eq!(plan.mode, SqltestsRunMode::Mixed);
            assert!(plan.options.exact_scope);
            assert_eq!(plan.options.filters, vec![expected_filter]);
        }

        assert_complete_error(&testing, &[], false, "requires one or more explicit");
        assert_complete_error(
            &testing,
            &[".slt"],
            false,
            "requires one or more explicit",
        );
        assert_complete_error(&testing, &["."], false, "narrower directory");
        assert_complete_error(
            &testing,
            &["README.md"],
            false,
            "must end in .slt or .srt",
        );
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
        let snapshot_path = "source_snapshots/sample.srt";
        for test_path in [compat, local, benchmark] {
            write_test_case(&root.join(test_path));
        }
        let snapshot = root.join(snapshot_path);
        fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        fs::write(&snapshot, "# CASE_ID: SRC-SAMPLE\nSELECT 1;\n----\nmodel\n").unwrap();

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
            assert_eq!(plan.steps, vec![SqltestsSuiteStep::Logic]);
        }

        let plan = resolve_sqltests_run_plan(
            &testing,
            &complete_options(&[snapshot_path], false),
        )
        .unwrap();
        assert_eq!(plan.mode, SqltestsRunMode::Mixed);
        assert!(!plan.options.trino);
        assert_eq!(plan.steps, vec![SqltestsSuiteStep::SourceSnapshot]);

        assert_complete_error(
            &testing,
            &[compat, local],
            false,
            "selects both Trino and DataFusion test_cases",
        );
        assert_complete_error(
            &testing,
            &[snapshot_path],
            true,
            "--trino --complete cannot update DataFusion-owned test_cases",
        );
    }

    #[test]
    fn complete_preflight_handles_directory_ending_in_srt_and_derived_includes() {
        let temp = tempfile::tempdir().unwrap();
        let testing = temp.path().join("testing");
        let root = testing.join("test_files");

        let srt_dir_case = "execution/example.srt/sample.slt";
        write_test_case(&root.join(srt_dir_case));
        write_test_case(&root.join("execution/example.srt-other/other.slt"));
        let plan = resolve_sqltests_run_plan(
            &testing,
            &complete_options(&["execution/example.srt"], false),
        )
        .unwrap();
        assert_eq!(plan.options.filters, vec!["execution/example.srt/"]);
        assert!(plan.steps.contains(&SqltestsSuiteStep::Logic));
        let discovered =
            discover_test_files(plan.roots.test_root(), &plan.options, &["slt"]).unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].relative_path, Path::new(srt_dir_case));

        let scope = "execution/synthetic";
        let owner = format!("{scope}/owner.slt");
        let derived = format!("{scope}/derived.slt");
        let wrapper = format!("{scope}/wrapper.slt");
        fs::create_dir_all(root.join(scope)).unwrap();
        let cases = [
            (
                owner,
                "# CASE_ID: EXS-OWNER\nquery I\nSELECT 17;\n----\n17\n",
            ),
            (
                derived.clone(),
                concat!(
                    "# CASE_ID: EXS-DERIVED\n",
                    "# QUERY_FROM_CASE: EXS-OWNER\n",
                    "# QUERY_FROM_FILE: execution/synthetic/owner.slt\n",
                    "query I\n/* DERIVED_QUERY */ SELECT 1;\n----\n0\n",
                ),
            ),
            (wrapper.clone(), "include derived.slt\n"),
        ];
        for (path, text) in &cases {
            fs::write(root.join(path), text).unwrap();
        }

        resolve_sqltests_run_plan(&testing, &complete_options(&[&derived], false))
            .unwrap();
        for path in [wrapper.as_str(), scope] {
            assert_complete_error(&testing, &[path], false, "directly for completion");
        }
        for (path, text) in cases {
            assert_eq!(fs::read_to_string(root.join(path)).unwrap(), text);
        }
    }

    #[test]
    fn complete_preflight_validates_include_write_closure() {
        for (wrapper, filter, included, valid, outside) in [
            (
                "source_snapshots/selected/wrapper.srt",
                "source_snapshots/selected",
                "source_snapshots/outside/included.srt",
                "include ../outside/included.srt\n",
                "outside.srt",
            ),
            (
                "execution/synthetic/sample.slt",
                "execution/synthetic/sample.slt",
                "shared/setup.slt.part",
                "include ../../shared/setup.slt.part\n\nquery I\nSELECT 1;\n----\n1\n",
                "outside.slt.part",
            ),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let testing = temp.path().join("testing");
            let root = testing.join("test_files");
            fs::create_dir_all(root.join(wrapper).parent().unwrap()).unwrap();
            fs::create_dir_all(root.join(included).parent().unwrap()).unwrap();
            fs::write(root.join(included), "statement ok\nSELECT 1;\n").unwrap();
            if wrapper.ends_with(".srt") {
                fs::write(
                    root.join(included),
                    "# CASE_ID: SRC-INC\nSELECT 1;\n----\nmodel\n",
                )
                .unwrap();
            }
            fs::write(root.join(wrapper), valid).unwrap();
            resolve_sqltests_run_plan(&testing, &complete_options(&[filter], false))
                .unwrap();

            let outside_body = if outside.ends_with(".srt") {
                "# CASE_ID: SRC-OUT\nSELECT 1;\n----\nmodel\n"
            } else {
                "statement ok\nSELECT 1;\n"
            };
            fs::write(testing.join(outside), outside_body).unwrap();
            fs::write(root.join(wrapper), format!("include ../../../{outside}\n"))
                .unwrap();
            assert_complete_error(&testing, &[filter], false, "escapes test_case root");
        }
    }
}
