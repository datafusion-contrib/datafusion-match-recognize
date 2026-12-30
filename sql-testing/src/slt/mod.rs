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

#[cfg(feature = "engine-duckdb")]
pub mod duckdb;
pub mod explain;
pub mod numeric;
pub mod scratch;
#[cfg(feature = "engine-trino")]
pub mod trino;

use std::cell::OnceCell;
use std::collections::HashSet;
use std::future::Future;
use std::io::{self, IsTerminal, Write};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result, exec_err};
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::execute_stream;
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion_sqllogictest::{
    DFColumnType, DFOutput, DFSqlLogicTestError, convert_batches,
    convert_schema_to_types, value_normalizer,
};
use futures::stream::{self, StreamExt};
use sqllogictest::{
    AsyncDB, ColumnType, ColumnTypeValidator, DBOutput, DefaultColumnType, Injected,
    MakeConnection, Record, Runner, Validator, parse_file, update_record_with_output,
};
use tokio::sync::Notify;
use tokio::time::MissedTickBehavior;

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

/// Execution mode for [`run_slt_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SltFileMode {
    /// Execute the file and assert expectations match.
    Check,
    /// Update expectations in place atomically, discarding writes on timeout.
    Complete,
}

fn file_timeout_error(path: &Path, message: String) -> DataFusionError {
    DataFusionError::Execution(format!("Test file {}: {message}", path.display()))
}

/// Execute or atomically complete a single `.slt` file through `sqllogictest::Runner`
/// inside a [`scope_harness_timeout`] guard.
///
/// In [`SltFileMode::Check`], any recorded harness timeout overrides expected-error
/// matching and returns `Err`. In [`SltFileMode::Complete`], updates to the target
/// file and all included `.slt.part` files are staged to temporary siblings and
/// discarded if a harness timeout occurs.
pub async fn run_slt_file<D, MakeConn, MakeConnFut>(
    path: PathBuf,
    mode: SltFileMode,
    validator: Validator,
    column_validator: ColumnTypeValidator<D::ColumnType>,
    make_connection: MakeConn,
) -> Result<FileExecutionResult>
where
    D: AsyncDB + 'static,
    MakeConn: Fn() -> MakeConnFut + Send + Sync + 'static,
    MakeConnFut:
        Future<Output = std::result::Result<D, <D as AsyncDB>::Error>> + Send + 'static,
{
    let path = path.canonicalize()?;
    let mut runner = Runner::new(make_connection);

    scope_harness_timeout(async {
        match mode {
            SltFileMode::Check => {
                runner.with_column_validator(column_validator);
                runner.with_normalizer(value_normalizer);
                runner.with_validator(validator);
                let run_result = runner.run_file_async(&path).await;
                if let Some(message) = harness_timeout() {
                    return Err(file_timeout_error(&path, message));
                }
                match run_result {
                    Ok(()) => Ok(FileExecutionResult {
                        path,
                        success: 1,
                        errors: 0,
                        failures: Vec::new(),
                    }),
                    Err(err) => Ok(FileExecutionResult {
                        path,
                        success: 0,
                        errors: 1,
                        failures: vec![err.to_string()],
                    }),
                }
            }
            SltFileMode::Complete => {
                complete_slt_file(path, runner, validator, column_validator).await
            }
        }
    })
    .await
}

/// Update `path` (and its included files) atomically, discarding all staged
/// writes if any query triggers a harness timeout.
pub async fn complete_slt_file<D: AsyncDB, M: MakeConnection<Conn = D>>(
    path: PathBuf,
    mut runner: Runner<D, M>,
    validator: Validator,
    column_validator: ColumnTypeValidator<D::ColumnType>,
) -> Result<FileExecutionResult> {
    let records =
        parse_file(&path).map_err(|error| DataFusionError::External(Box::new(error)))?;

    #[derive(Default)]
    struct FileOutput {
        content: String,
        halted: bool,
    }

    let mut stack = vec![FileOutput::default()];
    let mut pending = Vec::new();
    for record in records {
        match record {
            Record::Injected(Injected::BeginInclude(_)) => {
                stack.push(FileOutput::default());
            }
            Record::Injected(Injected::EndInclude(filename)) => {
                pending.push((PathBuf::from(filename), stack.pop().unwrap().content));
            }
            record => {
                let file = stack.last_mut().unwrap();
                let record = if file.halted {
                    record
                } else if matches!(record, Record::Halt { .. }) {
                    file.halted = true;
                    record
                } else {
                    let output = runner.apply_record(record.clone()).await;
                    if let Some(message) = harness_timeout() {
                        return Err(file_timeout_error(&path, message));
                    }
                    update_record_with_output(
                        &record,
                        &output,
                        " ",
                        validator,
                        value_normalizer,
                        column_validator,
                    )
                    .unwrap_or(record)
                };
                use std::fmt::Write as _;
                writeln!(file.content, "{record}")
                    .expect("writing to String cannot fail");
            }
        }
    }
    let content = stack.pop().unwrap().content;
    pending.push((path.clone(), content));
    let staged = pending
        .into_iter()
        .map(|(path, content)| {
            let file = stage_test_file(&path, content.trim_end_matches('\n'))?;
            Ok((path, file))
        })
        .collect::<Result<Vec<_>>>()?;
    for (dest, file) in staged {
        file.persist(dest).map_err(|error| error.error)?;
    }
    Ok(FileExecutionResult {
        path,
        success: 1,
        errors: 0,
        failures: Vec::new(),
    })
}

fn stage_test_file(path: &Path, content: &str) -> Result<tempfile::NamedTempFile> {
    let parent = path.parent().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "Test file has no parent directory: {}",
            path.display()
        ))
    })?;
    let name = path.file_name().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "Test file has no filename: {}",
            path.display()
        ))
    })?;
    let mut file = tempfile::Builder::new()
        .prefix(&format!("{}.complete-", name.to_string_lossy()))
        .tempfile_in(parent)?;
    if !content.is_empty() {
        writeln!(file, "{content}")?;
    }
    file.as_file()
        .set_permissions(std::fs::metadata(path)?.permissions())?;
    Ok(file)
}

/// Combine a suite execution result with a cleanup result without losing either error.
pub fn finish_suite_result<T>(
    suite_result: Result<T>,
    cleanup_result: Result<()>,
) -> Result<T> {
    match (suite_result, cleanup_result) {
        (Ok(stats), Ok(())) => Ok(stats),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup_error)) => Err(DataFusionError::Execution(format!(
            "{error}; test_case cleanup also failed: {cleanup_error}"
        ))),
    }
}

/// Validate that every `include` directive inside `slt_path` resolves to a
/// `.slt` or `.slt.part` file contained inside `canonical_root`.
pub fn validate_complete_includes(canonical_root: &Path, slt_path: &Path) -> Result<()> {
    let records = parse_file::<DefaultColumnType>(slt_path).map_err(|error| {
        DataFusionError::Execution(format!(
            "failed to prepare SQLLogicTest file '{}': {error}",
            slt_path.display()
        ))
    })?;
    for record in records {
        if let Record::Injected(Injected::BeginInclude(include)) = record {
            let include_path = Path::new(&include);
            let canonical_target =
                std::fs::canonicalize(include_path).map_err(|err| {
                    DataFusionError::Execution(format!(
                        "failed to resolve included test file '{}': {err}",
                        include_path.display()
                    ))
                })?;
            if !canonical_target.starts_with(canonical_root) {
                return exec_err!(
                    "included test file '{}' escapes test root '{}'",
                    include_path.display(),
                    canonical_root.display()
                );
            }
            if !canonical_target
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".slt") || name.ends_with(".slt.part"))
            {
                return exec_err!(
                    "included test file '{}' resolves to an unsupported update target",
                    include_path.display()
                );
            }
        }
    }
    Ok(())
}

/// Periodic stderr progress heartbeat for non-interactive CI test runs.
pub struct ProgressHeartbeat {
    stop_signal: Arc<Notify>,
    handle: tokio::task::JoinHandle<()>,
}

impl ProgressHeartbeat {
    /// Start emitting periodic progress lines to stderr when stderr is not a TTY.
    pub fn start_if_non_tty(
        prefix: &'static str,
        suite_label: &'static str,
        interval: Duration,
        total_files: usize,
        completed_files: Arc<AtomicUsize>,
        failed_files: Arc<AtomicUsize>,
        start: Instant,
    ) -> Option<Self> {
        if io::stderr().is_terminal() {
            return None;
        }
        let stop_signal = Arc::new(Notify::new());
        eprintln!(
            "[{prefix}] Running {total_files} {suite_label} test file(s); heartbeat every {}s",
            interval.as_secs()
        );
        let stop_for_task = Arc::clone(&stop_signal);
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            let _ = ticker.tick().await;

            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let completed = completed_files.load(Ordering::Relaxed);
                        let failed = failed_files.load(Ordering::Relaxed);
                        eprintln!(
                            "[{prefix}] progress: {completed}/{total_files} files complete ({failed} failed), elapsed {}",
                            format_elapsed(start.elapsed())
                        );
                    }
                    _ = stop_for_task.notified() => break,
                }
            }
        });
        Some(Self {
            stop_signal,
            handle,
        })
    }

    /// Stop the heartbeat task and wait for clean shutdown.
    pub async fn stop(self) {
        self.stop_signal.notify_one();
        if let Err(err) = self.handle.await {
            eprintln!("WARNING: failed to stop progress heartbeat cleanly: {err}");
        }
    }
}

fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs();
    if secs >= 60 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

/// Resolve `.slt` files under `root` according to `args`, enforcing strict
/// path-containment, include write-closure, and existence rules when
/// `args.complete` is enabled.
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
                    validate_complete_includes(&canonical_root, &canonical)?;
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
                validate_complete_includes(&canonical_root, &canonical)?;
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
        let mode = if args.complete {
            SltFileMode::Complete
        } else {
            SltFileMode::Check
        };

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
                    let display_path = path.clone();
                    let res = with_numeric_columns(run_slt_file(
                        path,
                        mode,
                        validator,
                        column_validator,
                        move || {
                            let factory = Arc::clone(&factory);
                            let engine_name = engine_name.clone();
                            let workspace_root = workspace_root.clone();
                            async move {
                                let session = factory()?;
                                let mut db =
                                    SessionSltDb::from_boxed(session, engine_name)
                                        .with_validate_explain_errors(
                                            validate_explain_errors,
                                        );
                                if let Some(root) = workspace_root {
                                    db = db.with_workspace_root(root);
                                }
                                if let Some(timeout) = query_timeout {
                                    db = db.with_query_timeout(timeout);
                                }
                                Ok::<SessionSltDb, DFSqlLogicTestError>(db)
                            }
                        },
                    ))
                    .await;
                    match res {
                        Ok(file_res) => file_res,
                        Err(err) => FileExecutionResult {
                            path: display_path,
                            success: 0,
                            errors: 1,
                            failures: vec![err.to_string()],
                        },
                    }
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

    #[tokio::test]
    async fn complete_timeout_discards_updates_to_selected_file_and_includes() {
        struct TimeoutDb;

        #[async_trait]
        impl AsyncDB for TimeoutDb {
            type Error = DataFusionError;
            type ColumnType = DefaultColumnType;

            async fn run(&mut self, sql: &str) -> Result<DBOutput<Self::ColumnType>> {
                if sql == "SELECT timeout;" {
                    return with_harness_timeout(Duration::ZERO, std::future::pending())
                        .await;
                }
                Ok(DBOutput::Rows {
                    types: vec![DefaultColumnType::Integer],
                    rows: vec![vec!["7".to_string()]],
                })
            }

            async fn shutdown(&mut self) {}
        }

        let selected = concat!(
            "query I\nSELECT 7;\n----\n0\n\n",
            "include included.slt.part\n\n",
            "query I\nSELECT timeout;\n----\n0\n",
        );
        let included = "query I\nSELECT 7;\n----\n0\n";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("selected.slt");
        let inc_path = dir.path().join("included.slt.part");
        std::fs::write(&path, selected).unwrap();
        std::fs::write(&inc_path, included).unwrap();

        let error = run_slt_file(
            path.clone(),
            SltFileMode::Complete,
            sqllogictest::default_validator,
            wildcard_column_validator,
            || async { Ok(TimeoutDb) },
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("Query timed out"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), selected);
        assert_eq!(std::fs::read_to_string(&inc_path).unwrap(), included);
    }

    #[test]
    fn complete_rejects_include_escaping_root() -> Result<()> {
        let outer = tempfile::tempdir()?;
        let root = outer.path().join("test_files");
        std::fs::create_dir_all(root.join("execution"))?;
        std::fs::write(
            outer.path().join("outside.slt.part"),
            "statement ok\nSELECT 1;\n",
        )?;
        std::fs::write(
            root.join("execution/escape.slt"),
            "include ../../outside.slt.part\n",
        )?;
        let err = select_slt_files(
            &root,
            &SltCliArgs {
                complete: true,
                list: false,
                filters: vec!["execution/escape.slt".into()],
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("escapes test root"), "{err}");
        Ok(())
    }

    #[test]
    fn finish_suite_result_preserves_execution_and_cleanup_errors() {
        let stats = TestStats {
            num_tests: 3,
            num_files: 2,
        };
        let actual = finish_suite_result(Ok(stats.clone()), Ok(())).unwrap();
        assert_eq!((actual.num_tests, actual.num_files), (3, 2));
        let setup_err = || DataFusionError::Execution("setup failed".to_string());
        let cleanup_err = || DataFusionError::Execution("shutdown failed".to_string());
        assert_eq!(
            finish_suite_result::<TestStats>(Err(setup_err()), Ok(()))
                .unwrap_err()
                .to_string(),
            setup_err().to_string()
        );
        assert_eq!(
            finish_suite_result(Ok(stats), Err(cleanup_err()))
                .unwrap_err()
                .to_string(),
            cleanup_err().to_string()
        );
        let both = finish_suite_result::<TestStats>(Err(setup_err()), Err(cleanup_err()))
            .unwrap_err()
            .to_string();
        assert!(both.contains("setup failed"));
        assert!(both.contains("cleanup also failed"));
        assert!(both.contains("shutdown failed"));
    }
}
