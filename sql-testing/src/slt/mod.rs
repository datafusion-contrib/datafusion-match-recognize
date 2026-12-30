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

//! Unified SQLLogicTest runner (`SltRunner`) for Apache DataFusion, supporting
//! both standard `SessionContext::sql` and custom SQL session hooks (e.g.,
//! custom DDL interceptors) with libtest-compatible CLI flags, component-safe
//! `--complete` preflight validation, `EXPLAIN` error detection, and optional
//! parallel execution.

pub mod explain;
pub mod numeric;
pub mod scratch;

use std::cell::OnceCell;
use std::collections::HashSet;
use std::future::Future;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result, exec_err};
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::execute_stream;
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion_sqllogictest::{
    DFColumnType, DFOutput, DFSqlLogicTestError, convert_batches, convert_schema_to_types,
};
use futures::stream::{self, StreamExt};
use sqllogictest::{
    AsyncDB, ColumnType, ColumnTypeValidator, DBOutput, Runner, Validator,
};

use self::explain::validate_explain_output;
use self::numeric::{
    BinaryFloatPrecision, normalize_rows_with_precision, result_validator,
    with_numeric_columns,
};

const ERRS_PER_FILE_LIMIT: usize = 10;

tokio::task_local! {
    // The sqllogictest runner can accept or record DB errors as expectations.
    // Preserve harness timeout expiry independently across all connections for a file.
    static HARNESS_TIMEOUT: OnceCell<String>;
}

/// Run `future` inside a task-local timeout-tracking scope so query timeouts
/// recorded via [`with_harness_timeout`] or [`record_harness_timeout`] cannot
/// be swallowed by `sqllogictest` `statement error` / `query error` expectations.
pub async fn scope_harness_timeout<F: Future>(future: F) -> F::Output {
    HARNESS_TIMEOUT.scope(OnceCell::new(), future).await
}

/// Run `query` with a `duration` deadline, recording timeout expiry in the
/// active [`scope_harness_timeout`] scope before returning an error.
pub async fn with_harness_timeout<T>(
    duration: Duration,
    query: impl Future<Output = T>,
) -> Result<T> {
    tokio::time::timeout(duration, query).await.map_err(|_| {
        let error = DataFusionError::Execution(format!(
            "Query timed out after {}s",
            duration.as_secs_f64()
        ));
        record_harness_timeout(&error);
        error
    })
}

/// Record a timeout error in the active [`scope_harness_timeout`] scope,
/// preserving the first timeout message recorded for this file.
pub fn record_harness_timeout(error: &DataFusionError) {
    let _ = HARNESS_TIMEOUT.try_with(|expired| {
        expired.get_or_init(|| error.to_string());
    });
}

/// Return the recorded timeout message for the active [`scope_harness_timeout`]
/// scope, if a query or engine timed out.
pub fn harness_timeout() -> Option<String> {
    HARNESS_TIMEOUT
        .try_with(|expired| expired.get().cloned())
        .ok()
        .flatten()
}

/// Hook executing one SQL statement inside an [`SltRunner`] session.
///
/// Standard DataFusion [`SessionContext`] implements this trait out of the box
/// (delegating to [`SessionContext::sql`]). Callers that intercept custom DDL
/// or session setup wrap [`SessionContext`] in a small newtype overriding
/// [`SqlSession::execute`].
#[async_trait]
pub trait SqlSession: Send {
    /// Execute one SQL statement and return its [`DataFrame`].
    async fn execute(&mut self, sql: &str) -> Result<DataFrame>;

    /// Borrow the underlying [`SessionContext`] for `EXPLAIN` config inspection.
    fn context(&self) -> &SessionContext;
}

#[async_trait]
impl SqlSession for SessionContext {
    async fn execute(&mut self, sql: &str) -> Result<DataFrame> {
        self.sql(sql).await
    }

    fn context(&self) -> &SessionContext {
        self
    }
}

/// Column validator that treats expected `?` as a wildcard column type.
#[allow(clippy::ptr_arg)]
pub fn wildcard_column_validator<T: ColumnType>(
    actual: &Vec<T>,
    expected: &Vec<T>,
) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(actual_column, expected_column)| {
                expected_column.to_char() == '?' || actual_column == expected_column
            })
}

/// Result of executing one `.slt` file.
#[derive(Debug, Clone)]
pub struct FileExecutionResult {
    /// Path to the executed `.slt` file.
    pub path: PathBuf,
    /// Number of successful records or passed files ([`SltRunner`] reports `1`
    /// per passing or updated file).
    pub success: usize,
    /// Number of failed statements/queries.
    pub errors: usize,
    /// Collected failure diagnostics.
    pub failures: Vec<String>,
}

/// Aggregate test execution statistics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TestStats {
    /// Total executed records across all files.
    pub num_tests: usize,
    /// Total executed files.
    pub num_files: usize,
}

/// Parsed libtest-compatible CLI flags for a `harness = false` SQLLogicTest binary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SltCliArgs {
    /// Update `.slt` expectations in place for explicit relative targets.
    pub complete: bool,
    /// List matching `.slt` files without running them.
    pub list: bool,
    /// Relative path or substring filters under `test_files_dir`.
    pub filters: Vec<String>,
}

impl SltCliArgs {
    /// Parse arguments from `std::env::args().skip(1)`, ignoring standard
    /// `cargo test` / libtest flags (`--test-threads`, `--format`, `--nocapture`, etc.).
    pub fn from_env() -> Self {
        Self::parse_iter(std::env::args().skip(1))
    }

    /// Parse arguments from an arbitrary iterator (for unit tests).
    pub fn parse_iter<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut args = iter.into_iter();
        let mut parsed = Self::default();
        while let Some(arg) = args.next() {
            let s = arg.as_ref();
            match s {
                "--complete" => parsed.complete = true,
                "--list" => parsed.list = true,
                "--test-threads" | "--skip" | "--format" | "--color" | "--logfile" => {
                    let _ = args.next();
                }
                other if other.starts_with('-') => {}
                _ => parsed.filters.push(s.to_string()),
            }
        }
        parsed
    }
}

/// Factory creating a fresh [`SqlSession`] for each `.slt` file.
pub type SessionFactory = Arc<dyn Fn() -> Result<Box<dyn SqlSession>> + Send + Sync>;

/// Configuration for the unified [`SltRunner`].
pub struct SltConfig {
    /// Engine name reported to `sqllogictest` (`onlyif` / `skipif` matching).
    pub engine_name: String,
    /// Root directory containing `.slt` files.
    pub test_files_dir: PathBuf,
    /// Optional workspace root used to normalize absolute paths in `EXPLAIN` output.
    pub workspace_root: Option<PathBuf>,
    /// Fresh session factory invoked once per `.slt` file.
    pub session_factory: SessionFactory,
    /// Column type validator (defaults to `sqllogictest::strict_column_validator`).
    pub column_validator: ColumnTypeValidator<DFColumnType>,
    /// Whether numeric comparison requires exact `BigDecimal` equality (`true`)
    /// or allows authored-scale + 1-ULP tolerance (`false`).
    pub exact_numerics: bool,
    /// Fail when DataFusion silently embeds `physical_plan_error` / `*_error`
    /// rows inside `EXPLAIN` output (default `true`).
    pub validate_explain_errors: bool,
    /// Maximum concurrent `.slt` files (default `1` for deterministic output).
    pub concurrency: usize,
    /// Optional per-query execution timeout.
    pub query_timeout: Option<Duration>,
}

impl SltConfig {
    /// Construct a default [`SltConfig`] backed by a standard [`SessionContext`] factory.
    pub fn new(
        engine_name: impl Into<String>,
        test_files_dir: impl Into<PathBuf>,
        session_factory: impl Fn() -> Result<SessionContext> + Send + Sync + 'static,
    ) -> Self {
        Self::with_custom_session(engine_name, test_files_dir, move || {
            Ok(Box::new(session_factory()?))
        })
    }

    /// Construct a default [`SltConfig`] backed by a custom [`SqlSession`] factory.
    pub fn with_custom_session(
        engine_name: impl Into<String>,
        test_files_dir: impl Into<PathBuf>,
        session_factory: impl Fn() -> Result<Box<dyn SqlSession>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            engine_name: engine_name.into(),
            test_files_dir: test_files_dir.into(),
            workspace_root: None,
            session_factory: Arc::new(session_factory),
            column_validator: sqllogictest::strict_column_validator,
            exact_numerics: true,
            validate_explain_errors: true,
            concurrency: 1,
            query_timeout: None,
        }
    }
}

/// [`sqllogictest::AsyncDB`] adapter wrapping any [`SqlSession`] (including
/// DataFusion's [`SessionContext`]) with optional per-query timeouts, `EXPLAIN`
/// error detection, binary-float precision tracking, workspace-root path
/// normalization, and a lightweight per-query callback.
pub struct SessionSltDb {
    session: Box<dyn SqlSession>,
    engine_name: String,
    workspace_root: Option<PathBuf>,
    validate_explain_errors: bool,
    query_timeout: Option<Duration>,
    on_query: Option<Box<dyn FnMut(Duration) + Send>>,
}

impl SessionSltDb {
    /// Construct a new adapter backed by `session` reporting `engine_name`.
    pub fn new(
        session: impl SqlSession + 'static,
        engine_name: impl Into<String>,
    ) -> Self {
        Self::from_boxed(Box::new(session), engine_name)
    }

    /// Construct a new adapter from an already-boxed [`SqlSession`].
    pub fn from_boxed(
        session: Box<dyn SqlSession>,
        engine_name: impl Into<String>,
    ) -> Self {
        Self {
            session,
            engine_name: engine_name.into(),
            workspace_root: None,
            validate_explain_errors: true,
            query_timeout: None,
            on_query: None,
        }
    }

    /// Normalize occurrences of `workspace_root` in returned cells to `"WORKSPACE_ROOT"`.
    pub fn with_workspace_root(mut self, workspace_root: impl Into<PathBuf>) -> Self {
        self.workspace_root = Some(workspace_root.into());
        self
    }

    /// Set an optional workspace root for path normalization.
    pub fn with_optional_workspace_root(
        mut self,
        workspace_root: Option<PathBuf>,
    ) -> Self {
        self.workspace_root = workspace_root;
        self
    }

    /// Enable or disable failing when `EXPLAIN` embeds `*_error` rows (default `true`).
    pub fn with_validate_explain_errors(mut self, enabled: bool) -> Self {
        self.validate_explain_errors = enabled;
        self
    }

    /// Enforce a per-query timeout (recording expiry via [`with_harness_timeout`]).
    pub fn with_query_timeout(mut self, timeout: Duration) -> Self {
        self.query_timeout = Some(timeout);
        self
    }

    /// Set an optional per-query timeout.
    pub fn with_optional_query_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.query_timeout = timeout;
        self
    }

    /// Register a callback invoked after each query finishes with its elapsed duration.
    pub fn with_on_query(
        mut self,
        callback: impl FnMut(Duration) + Send + 'static,
    ) -> Self {
        self.on_query = Some(Box::new(callback));
        self
    }
}

#[async_trait]
impl AsyncDB for SessionSltDb {
    type Error = DFSqlLogicTestError;
    type ColumnType = DFColumnType;

    async fn run(&mut self, sql: &str) -> std::result::Result<DFOutput, Self::Error> {
        let started = Instant::now();
        let exec_fut = async {
            let df = self.session.execute(sql).await?;
            let task_ctx = Arc::new(df.task_ctx());
            let plan = df.create_physical_plan().await?;
            let schema = plan.schema();
            let stream = execute_stream(plan, task_ctx)?;
            let types = convert_schema_to_types(stream.schema().fields());
            let precision = stream
                .schema()
                .fields()
                .iter()
                .map(|field| match field.data_type() {
                    DataType::Float32 => Some(BinaryFloatPrecision::Float32),
                    DataType::Float64 => Some(BinaryFloatPrecision::Float64),
                    _ => None,
                })
                .collect();
            let batches = collect(stream).await?;
            let rows = convert_batches(&schema, batches, false)?;
            if rows.is_empty() && types.is_empty() {
                Ok::<(DFOutput, Vec<Option<BinaryFloatPrecision>>), DFSqlLogicTestError>(
                    (DBOutput::StatementComplete(0), Vec::new()),
                )
            } else {
                Ok((DBOutput::Rows { types, rows }, precision))
            }
        };
        let result = match self.query_timeout {
            Some(limit) => with_harness_timeout(limit, exec_fut).await?,
            None => exec_fut.await,
        };
        if let Some(callback) = &mut self.on_query {
            callback(started.elapsed());
        }
        let (output, precision) = result?;
        if self.validate_explain_errors {
            validate_explain_output(self.session.context(), sql, &output)?;
        }
        Ok(match output {
            DBOutput::Rows { types, rows } => DBOutput::Rows {
                rows: normalize_rows_with_precision(
                    &types,
                    rows,
                    precision,
                    self.workspace_root.as_deref(),
                ),
                types,
            },
            other => other,
        })
    }

    async fn sleep(duration: Duration) {
        tokio::time::sleep(duration).await;
    }

    fn engine_name(&self) -> &str {
        &self.engine_name
    }

    async fn shutdown(&mut self) {}
}

fn collect_slt_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<io::Result<_>>()?;
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_slt_files(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("slt") {
            out.push(p);
        }
    }
    Ok(())
}

/// Resolve `.slt` files under `root` according to `args`, enforcing strict
/// path-containment and existence rules when `args.complete` is enabled.
pub fn select_slt_files(root: &Path, args: &SltCliArgs) -> Result<Vec<PathBuf>> {
    let mut all_files = Vec::new();
    collect_slt_files(root, &mut all_files)?;

    let selected: Vec<PathBuf> = if args.complete {
        if args.filters.is_empty() {
            return exec_err!(
                "--complete requires at least one explicit path under {}",
                root.display()
            );
        }
        let canonical_root = root.canonicalize()?;
        let mut explicit = Vec::new();
        let mut seen = HashSet::new();
        for f in &args.filters {
            let rel_path = Path::new(f);
            let ok_rel = !f.is_empty()
                && rel_path
                    .components()
                    .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
            if !ok_rel {
                return exec_err!(
                    "--complete target '{f}' must stay under {}",
                    root.display()
                );
            }
            let candidate = root.join(rel_path);
            if !candidate.exists() {
                return exec_err!(
                    "--complete target '{f}' not found under {}",
                    root.display()
                );
            }
            if candidate.is_dir() {
                let canonical_dir = candidate.canonicalize()?;
                if !canonical_dir.starts_with(&canonical_root) {
                    return exec_err!(
                        "--complete target '{f}' escapes {}",
                        root.display()
                    );
                }
                let mut dir_files = Vec::new();
                collect_slt_files(&candidate, &mut dir_files)?;
                if dir_files.is_empty() {
                    return exec_err!(
                        "--complete directory '{f}' contains no .slt files"
                    );
                }
                for file in dir_files {
                    let canonical = file.canonicalize()?;
                    if !canonical.starts_with(&canonical_root) {
                        return exec_err!(
                            "--complete target '{}' escapes {}",
                            file.display(),
                            root.display()
                        );
                    }
                    if seen.insert(canonical) {
                        explicit.push(file);
                    }
                }
            } else if candidate.extension().and_then(|s| s.to_str()) == Some("slt") {
                let canonical = candidate.canonicalize()?;
                if !canonical.starts_with(&canonical_root) {
                    return exec_err!(
                        "--complete target '{f}' escapes {}",
                        root.display()
                    );
                }
                if seen.insert(canonical) {
                    explicit.push(candidate);
                }
            } else {
                return exec_err!("--complete target '{f}' must have .slt extension");
            }
        }
        explicit
    } else if args.filters.is_empty() {
        all_files
    } else {
        all_files
            .into_iter()
            .filter(|p| {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .replace('\\', "/");
                args.filters
                    .iter()
                    .any(|f| rel.contains(f.trim_matches('/')))
            })
            .collect()
    };

    if selected.is_empty() {
        return exec_err!(
            "no SQLLogicTest files matched selection under {}",
            root.display()
        );
    }
    Ok(selected)
}

/// Unified SQLLogicTest runner driven by [`SltConfig`].
pub struct SltRunner {
    config: SltConfig,
}

impl SltRunner {
    /// Create a new runner from `config`.
    pub fn new(config: SltConfig) -> Self {
        Self { config }
    }

    /// Execute the runner using `args`, returning [`TestStats`] or an error on failure.
    pub async fn run(&self, args: &SltCliArgs) -> Result<TestStats> {
        let selected = select_slt_files(&self.config.test_files_dir, args)?;

        if args.list {
            for p in &selected {
                let rel = p.strip_prefix(&self.config.test_files_dir).unwrap_or(p);
                println!("{}: test", rel.display());
            }
            return Ok(TestStats {
                num_tests: 0,
                num_files: selected.len(),
            });
        }

        let concurrency = self.config.concurrency.max(1);
        let validator: Validator = result_validator(self.config.exact_numerics);
        let column_validator = self.config.column_validator;
        let complete = args.complete;

        let results: Vec<FileExecutionResult> = stream::iter(selected.iter().cloned())
            .map(|path| {
                let root = self.config.test_files_dir.clone();
                let factory = Arc::clone(&self.config.session_factory);
                let engine_name = self.config.engine_name.clone();
                let workspace_root = self.config.workspace_root.clone();
                let validate_explain_errors = self.config.validate_explain_errors;
                let query_timeout = self.config.query_timeout;

                async move {
                    let rel = path.strip_prefix(&root).unwrap_or(&path);
                    println!("Running {}", rel.display());
                    scope_harness_timeout(with_numeric_columns(async move {
                        let mut runner = Runner::new(move || {
                            let factory = Arc::clone(&factory);
                            let engine_name = engine_name.clone();
                            let workspace_root = workspace_root.clone();
                            async move {
                                let session = factory()?;
                                Ok::<SessionSltDb, DFSqlLogicTestError>(
                                    SessionSltDb::from_boxed(session, engine_name)
                                        .with_optional_workspace_root(workspace_root)
                                        .with_validate_explain_errors(
                                            validate_explain_errors,
                                        )
                                        .with_optional_query_timeout(query_timeout),
                                )
                            }
                        });
                        runner.with_column_validator(column_validator);
                        runner.with_validator(validator);

                        let res = if complete {
                            runner
                                .update_test_file(
                                    &path,
                                    " ",
                                    validator,
                                    sqllogictest::default_normalizer,
                                    column_validator,
                                )
                                .await
                                .map_err(|e| format!("FAILED updating: {e}"))
                        } else {
                            runner
                                .run_file_async(&path)
                                .await
                                .map_err(|e| format!("{e}"))
                        };
                        let res = match (res, harness_timeout()) {
                            (_, Some(timeout_msg)) => Err(timeout_msg),
                            (res, None) => res,
                        };
                        match res {
                            Ok(()) => FileExecutionResult {
                                path,
                                success: 1,
                                errors: 0,
                                failures: Vec::new(),
                            },
                            Err(err) => FileExecutionResult {
                                path,
                                success: 0,
                                errors: 1,
                                failures: vec![err],
                            },
                        }
                    }))
                    .await
                }
            })
            .buffer_unordered(concurrency)
            .collect()
            .await;

        let num_files = results.len();
        print_execution_summary(
            results.into_iter().map(Ok).collect(),
            &self.config.test_files_dir,
            num_files,
        )
    }

    /// Convenience entrypoint for `harness = false` test binaries: parses
    /// `std::env::args()`, runs selected files, and returns an [`ExitCode`] so
    /// the caller's async runtime shuts down cleanly.
    pub async fn run_cli(&self) -> ExitCode {
        let args = SltCliArgs::from_env();
        match self.run(&args).await {
            Ok(stats) => {
                if !args.list {
                    println!("All {} SQLLogicTest file(s) passed.", stats.num_files);
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        }
    }
}

/// Print a formatted summary table for `results` and return [`TestStats`] or an
/// error when any file failed.
pub fn print_execution_summary(
    mut results: Vec<Result<FileExecutionResult>>,
    test_directory: &Path,
    num_files: usize,
) -> Result<TestStats> {
    let mut total_success = 0;
    let mut total_errors = 0;
    let mut failed_files = Vec::new();
    let mut table_rows = Vec::new();

    results.sort_by(|a, b| {
        let path_a = match a {
            Ok(r) => r.path.to_string_lossy(),
            Err(_) => "UNKNOWN".into(),
        };
        let path_b = match b {
            Ok(r) => r.path.to_string_lossy(),
            Err(_) => "UNKNOWN".into(),
        };
        path_a.cmp(&path_b)
    });

    for res in results {
        match res {
            Ok(file_res) => {
                total_success += file_res.success;
                total_errors += file_res.errors;
                let status = if file_res.errors > 0 { "FAIL" } else { "OK" };
                let display_path = file_res
                    .path
                    .strip_prefix(test_directory)
                    .unwrap_or(&file_res.path)
                    .to_string_lossy();
                let path_len = display_path.chars().count();
                let display_path = if path_len > 38 {
                    let suffix: String =
                        display_path.chars().skip(path_len - 35).collect();
                    format!("...{suffix}")
                } else {
                    display_path.to_string()
                };
                table_rows.push((
                    display_path,
                    file_res.success,
                    file_res.errors,
                    status,
                ));
                if file_res.errors > 0 {
                    failed_files.push((file_res.path.clone(), file_res.failures));
                }
            }
            Err(e) => {
                table_rows.push(("UNKNOWN".to_string(), 0, 1, "ERROR"));
                total_errors += 1;
                failed_files.push((PathBuf::from("UNKNOWN"), vec![e.to_string()]));
            }
        }
    }

    if !failed_files.is_empty() {
        println!("\nFailure details:");
        for (path, errors) in &failed_files {
            println!("\nFile: {}", path.display());
            for (i, err) in errors.iter().enumerate() {
                if i >= ERRS_PER_FILE_LIMIT {
                    println!(
                        "... other {} errors in {} not shown ...",
                        errors.len() - ERRS_PER_FILE_LIMIT,
                        path.display()
                    );
                    break;
                }
                println!("{}. {err}", i + 1);
            }
        }
    }

    println!("\n{:-<80}", "");
    println!(
        "{:<40} | {:<10} | {:<10} | {:<10}",
        "File", "Success", "Errors", "Status"
    );
    println!("{:-<80}", "");
    for (display_path, success, errors, status) in table_rows {
        println!("{display_path:<40} | {success:<10} | {errors:<10} | {status:<10}");
    }
    println!("{:-<80}", "");
    println!(
        "{:<40} | {:<10} | {:<10} |",
        "Total", total_success, total_errors
    );
    println!("{:-<80}", "");

    if !failed_files.is_empty() {
        exec_err!("{total_errors} failures")
    } else {
        Ok(TestStats {
            num_tests: total_success,
            num_files,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parser_and_complete_guards() -> Result<()> {
        let parsed = SltCliArgs::parse_iter([
            "--test-threads",
            "4",
            "--nocapture",
            "--complete",
            "execution/smoke.slt",
        ]);
        assert!(parsed.complete);
        assert_eq!(parsed.filters, vec!["execution/smoke.slt"]);

        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("execution"))?;
        std::fs::write(
            dir.path().join("execution/smoke.slt"),
            "query I\nSELECT 1;\n----\n1\n",
        )?;

        // Rejects empty --complete and traversal escapes.
        assert!(
            select_slt_files(
                dir.path(),
                &SltCliArgs {
                    complete: true,
                    list: false,
                    filters: vec![],
                }
            )
            .is_err()
        );
        assert!(
            select_slt_files(
                dir.path(),
                &SltCliArgs {
                    complete: true,
                    list: false,
                    filters: vec!["../outside.slt".into()],
                }
            )
            .is_err()
        );
        let ok = select_slt_files(dir.path(), &parsed)?;
        assert_eq!(ok.len(), 1);

        // Deduplicates overlapping targets preserving first-seen order.
        std::fs::write(
            dir.path().join("execution/other.slt"),
            "query I\nSELECT 2;\n----\n2\n",
        )?;
        let deduped = select_slt_files(
            dir.path(),
            &SltCliArgs {
                complete: true,
                list: false,
                filters: vec![
                    "execution/smoke.slt".into(),
                    "execution".into(),
                    "./execution/smoke.slt".into(),
                ],
            },
        )?;
        assert_eq!(
            deduped,
            vec![
                dir.path().join("execution/smoke.slt"),
                dir.path().join("execution/other.slt"),
            ]
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn complete_rejects_symlink_escaping_root() -> Result<()> {
        let root = tempfile::tempdir()?;
        let outside = tempfile::tempdir()?;
        let target = outside.path().join("secret.slt");
        std::fs::write(&target, "query I\nSELECT 1;\n----\n1\n")?;
        std::os::unix::fs::symlink(&target, root.path().join("escape.slt"))?;
        assert!(
            select_slt_files(
                root.path(),
                &SltCliArgs {
                    complete: true,
                    list: false,
                    filters: vec!["escape.slt".into()],
                }
            )
            .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn runner_propagates_binary_float_precision_for_ulp_tolerance() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("float_ulp.slt"),
            concat!(
                "query RR\n",
                "SELECT CAST(1.005000114440918 AS FLOAT), CAST(32189.065000000002 AS DOUBLE);\n",
                "----\n",
                "1.00 32189.06\n",
            ),
        )?;
        let mut cfg =
            SltConfig::new("datafusion-test", dir.path(), || Ok(SessionContext::new()));
        cfg.exact_numerics = false;
        let runner = SltRunner::new(cfg);
        let stats = runner.run(&SltCliArgs::default()).await?;
        assert_eq!(stats.num_files, 1);

        // Values more than 1 ULP past the rounding boundary must still fail.
        let fail_dir = tempfile::tempdir()?;
        std::fs::write(
            fail_dir.path().join("float_ulp_fail.slt"),
            concat!(
                "query R\n",
                "SELECT CAST(32189.06500000001 AS DOUBLE);\n",
                "----\n",
                "32189.06\n",
            ),
        )?;
        let mut fail_cfg = SltConfig::new("datafusion-test", fail_dir.path(), || {
            Ok(SessionContext::new())
        });
        fail_cfg.exact_numerics = false;
        assert!(
            SltRunner::new(fail_cfg)
                .run(&SltCliArgs::default())
                .await
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn wildcard_column_validation_is_asymmetric_and_checks_length() {
        use sqllogictest::DefaultColumnType::{Any, Integer};
        for (actual, expected, accepted) in [
            (vec![Integer], vec![Any], true),
            (vec![Any], vec![Integer], false),
            (vec![Integer], vec![Integer], true),
            (vec![Integer], vec![], false),
            (vec![], vec![Any], false),
        ] {
            assert_eq!(wildcard_column_validator(&actual, &expected), accepted);
        }
    }

    #[test]
    fn summary_handles_long_unicode_paths() {
        let path = PathBuf::from(format!("{}.slt", "é".repeat(40)));
        let result = FileExecutionResult {
            path,
            success: 2,
            errors: 0,
            failures: Vec::new(),
        };
        let stats = print_execution_summary(vec![Ok(result)], Path::new("."), 1)
            .expect("Unicode paths must not panic during truncation");
        assert_eq!(stats.num_tests, 2);
        assert_eq!(stats.num_files, 1);
    }

    #[tokio::test]
    async fn runner_executes_standard_session_slt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("basic.slt"),
            "query II\nSELECT 1, 2;\n----\n1 2\n",
        )?;
        let runner =
            SltRunner::new(SltConfig::new("datafusion-test", dir.path(), || {
                Ok(SessionContext::new())
            }));
        let stats = runner.run(&SltCliArgs::default()).await?;
        assert_eq!(stats.num_files, 1);
        Ok(())
    }

    #[tokio::test]
    async fn runner_does_not_swallow_query_timeout_as_expected_error() -> Result<()> {
        struct SlowSession(SessionContext);

        #[async_trait]
        impl SqlSession for SlowSession {
            async fn execute(&mut self, _sql: &str) -> Result<DataFrame> {
                std::future::pending::<Result<DataFrame>>().await
            }

            fn context(&self) -> &SessionContext {
                &self.0
            }
        }

        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("timeout.slt"),
            "query error .*\nSELECT 1;\n",
        )?;
        let mut cfg =
            SltConfig::with_custom_session("datafusion-test", dir.path(), || {
                Ok(Box::new(SlowSession(SessionContext::new())))
            });
        cfg.query_timeout = Some(Duration::from_millis(20));
        let err = SltRunner::new(cfg)
            .run(&SltCliArgs::default())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("1 failures"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn session_slt_db_invokes_on_query_and_formats_datafusion_errors() -> Result<()>
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_for_cb = Arc::clone(&ticks);
        let mut db = SessionSltDb::new(SessionContext::new(), "DataFusion")
            .with_on_query(move |_| {
                ticks_for_cb.fetch_add(1, Ordering::Relaxed);
            });

        let DBOutput::Rows { rows, .. } = db.run("SELECT 1").await.unwrap() else {
            panic!("expected rows");
        };
        assert_eq!(rows, vec![vec!["1".to_string()]]);

        let err = db
            .run("SELECT missing_col")
            .await
            .err()
            .expect("missing column must fail")
            .to_string();
        assert!(err.starts_with("DataFusion error:"), "{err}");
        assert_eq!(ticks.load(Ordering::Relaxed), 2);
        Ok(())
    }
}
