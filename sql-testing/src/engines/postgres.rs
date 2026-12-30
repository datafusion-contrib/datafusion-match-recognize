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

//! Ephemeral local PostgreSQL cluster manager and `tokio-postgres` client
//! supporting standard and custom-built PostgreSQL installations.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bytes::Bytes;
use datafusion::common::{Result, exec_datafusion_err, exec_err};
use futures::{SinkExt, TryStreamExt};
use tokio_postgres::{Client, NoTls, SimpleQueryMessage};

use crate::compare::{EngineExecOutcome, EngineQueryResult};
use crate::staging::reserve_local_port;

/// Configuration for launching a temporary local [`ManagedPostgres`] cluster.
#[derive(Debug, Clone)]
pub struct PostgresConfig {
    /// Directory containing `postgres`, `initdb`, and `pg_ctl` binaries.
    pub bin_dir: PathBuf,
    /// Optional adjacent `lib/` directory for `LD_LIBRARY_PATH` (auto-detected if `None`).
    pub lib_dir: Option<PathBuf>,
    /// Optional self-contained install root to copy when running as root
    /// (`nobody` staging). Never auto-derived from `bin_dir.parent()`;
    /// populated by [`PostgresConfig::from_install_or_env`] only when using
    /// `default_install`.
    pub stage_root: Option<PathBuf>,
    /// `max_parallel_workers_per_gather` GUC (default `4`).
    pub parallel_workers: usize,
    /// `shared_buffers` GUC (default `"256MB"`).
    pub shared_buffers: String,
    /// `work_mem` GUC (default `"64MB"`).
    pub work_mem: String,
    /// Extra PostgreSQL `-c key=value` GUC overrides (e.g., `maintenance_work_mem`, `enable_seqscan`).
    pub extra_gucs: Vec<(String, String)>,
    /// Initialization SQL executed immediately after connecting (e.g., `SET timezone = 'UTC'`).
    pub init_sql: Vec<String>,
}

impl PostgresConfig {
    /// Create a default configuration pointing at `bin_dir`.
    pub fn new(bin_dir: impl Into<PathBuf>) -> Self {
        Self {
            bin_dir: bin_dir.into(),
            lib_dir: None,
            stage_root: None,
            parallel_workers: 4,
            shared_buffers: "256MB".to_string(),
            work_mem: "64MB".to_string(),
            extra_gucs: Vec::new(),
            init_sql: Vec::new(),
        }
    }

    /// Resolve a PostgreSQL binary directory from `env_var` (if set and non-empty)
    /// or `default_install` (accepting either an install root containing `bin/`
    /// or the `bin/` directory directly), verifying `postgres`, `initdb`, and
    /// `pg_ctl` exist.
    pub fn from_install_or_env(
        env_var: &str,
        default_install: impl AsRef<Path>,
        setup_hint: &str,
    ) -> Result<Self> {
        let resolve_bin = |base: PathBuf| -> PathBuf {
            if base.join("postgres").is_file() {
                base
            } else if base.join("bin/postgres").is_file() {
                base.join("bin")
            } else if base.file_name().is_some_and(|n| n == "bin") {
                base
            } else {
                base.join("bin")
            }
        };
        let (bin_dir, from_default) =
            match std::env::var_os(env_var).filter(|v| !v.is_empty()) {
                Some(val) => (resolve_bin(PathBuf::from(val)), false),
                None => (resolve_bin(default_install.as_ref().to_path_buf()), true),
            };
        if !["postgres", "initdb", "pg_ctl"]
            .iter()
            .all(|bin| bin_dir.join(bin).is_file())
        {
            return exec_err!(
                "PostgreSQL binaries (`postgres`, `initdb`, `pg_ctl`) not found at {}. Set {env_var} or {setup_hint}",
                bin_dir.display()
            );
        }
        let mut cfg = Self::new(bin_dir);
        if from_default {
            let default_path = default_install.as_ref();
            cfg.stage_root = if default_path.join("bin/postgres").is_file() {
                Some(default_path.to_path_buf())
            } else if default_path.join("postgres").is_file()
                && default_path.file_name().is_some_and(|n| n == "bin")
            {
                default_path.parent().map(Path::to_path_buf)
            } else {
                None
            };
        }
        Ok(cfg)
    }
}

/// Handle to an ephemeral local PostgreSQL cluster. Stops the server cleanly
/// (`pg_ctl -m immediate stop`) and removes its temporary directory on [`Drop`].
pub struct ManagedPostgres {
    client: Client,
    version: String,
    timeout_armed: AtomicBool,
    _cluster: Cluster,
}

struct Cluster {
    bin_dir: PathBuf,
    lib_dir: Option<PathBuf>,
    run_dir: tempfile::TempDir,
    run_as_nobody: bool,
}

impl ManagedPostgres {
    /// Initialize and start a fresh ephemeral PostgreSQL cluster from `cfg`.
    pub async fn start(cfg: &PostgresConfig) -> Result<Self> {
        let mut bin_dir = cfg.bin_dir.clone();
        if !["postgres", "initdb", "pg_ctl"]
            .iter()
            .all(|bin| bin_dir.join(bin).is_file())
        {
            return exec_err!(
                "PostgreSQL binaries (`postgres`, `initdb`, `pg_ctl`) not found at {}",
                bin_dir.display()
            );
        }

        let run_as_nobody = current_uid_is_root();
        let port = reserve_local_port()?;
        let run_dir = tempfile::tempdir()?;
        let data_dir = run_dir.path().join("data");
        let sock_dir = run_dir.path().join("sock");
        let log_file = run_dir.path().join("postgres.log");
        fs::create_dir(&data_dir)?;
        fs::create_dir(&sock_dir)?;

        let mut lib_dir = cfg.lib_dir.clone().or_else(|| {
            bin_dir
                .parent()
                .map(|p| p.join("lib"))
                .filter(|p| p.is_dir())
        });

        if run_as_nobody {
            if let Some(stage_src) =
                resolve_safe_stage_root(cfg.stage_root.as_deref(), &bin_dir)?
            {
                let dest = run_dir.path().join("pgsql");
                if !Command::new("cp")
                    .arg("-a")
                    .arg(&stage_src)
                    .arg(&dest)
                    .status()?
                    .success()
                {
                    return exec_err!(
                        "failed to stage PostgreSQL installation for nobody"
                    );
                }
                bin_dir = dest.join("bin");
                let staged_lib = dest.join("lib");
                lib_dir = staged_lib.is_dir().then_some(staged_lib);
            }
            if !Command::new("chown")
                .args(["-R", "nobody"])
                .arg(run_dir.path())
                .status()?
                .success()
            {
                return exec_err!("failed to assign PostgreSQL directory to nobody");
            }
        }

        let init_out = pg_cmd(run_as_nobody, &bin_dir.join("initdb"), lib_dir.as_deref())
            .args([
                "-D",
                &data_dir.to_string_lossy(),
                "-U",
                "postgres",
                "--encoding=UTF8",
                "--locale=C",
                "--auth=trust",
                "--no-sync",
            ])
            .output()
            .map_err(|e| exec_datafusion_err!("failed to run initdb: {e}"))?;
        if !init_out.status.success() {
            return exec_err!(
                "initdb failed ({}): {}",
                init_out.status,
                String::from_utf8_lossy(&init_out.stderr)
            );
        }

        let mut pg_opts = format!(
            "-p {port} -h 127.0.0.1 -k {} -c fsync=off -c synchronous_commit=off -c shared_buffers={} -c work_mem={} -c max_parallel_workers_per_gather={}",
            shell_single_quote(&sock_dir.to_string_lossy()),
            cfg.shared_buffers,
            cfg.work_mem,
            cfg.parallel_workers
        );
        for (k, v) in &cfg.extra_gucs {
            let _ = write!(pg_opts, " -c {k}={v}");
        }

        let start_out =
            pg_cmd(run_as_nobody, &bin_dir.join("pg_ctl"), lib_dir.as_deref())
                .args([
                    "-D",
                    &data_dir.to_string_lossy(),
                    "-l",
                    &log_file.to_string_lossy(),
                    "-w",
                    "-t",
                    "30",
                    "-o",
                    &pg_opts,
                    "start",
                ])
                .output()
                .map_err(|e| exec_datafusion_err!("failed to run pg_ctl start: {e}"))?;
        if !start_out.status.success() {
            let log = fs::read_to_string(&log_file).unwrap_or_default();
            return exec_err!(
                "pg_ctl start failed ({}): {}\nLog:\n{log}",
                start_out.status,
                String::from_utf8_lossy(&start_out.stderr)
            );
        }

        let cluster = Cluster {
            bin_dir,
            lib_dir,
            run_dir,
            run_as_nobody,
        };
        let dsn = format!(
            "host=127.0.0.1 port={port} user=postgres dbname=postgres connect_timeout=10"
        );
        let (client, connection) = tokio_postgres::connect(&dsn, NoTls)
            .await
            .map_err(|e| exec_datafusion_err!("tokio-postgres connect failed: {e}"))?;
        tokio::spawn(async move {
            let _ = connection.await;
        });

        let ver_row = client
            .simple_query("SELECT version()")
            .await
            .ok()
            .and_then(|msgs| {
                msgs.into_iter().find_map(|m| match m {
                    SimpleQueryMessage::Row(r) => r.get(0).map(ToOwned::to_owned),
                    _ => None,
                })
            })
            .unwrap_or_else(|| "PostgreSQL".to_string());
        let short_ver = ver_row.split(" on ").next().unwrap_or(&ver_row).to_string();

        let pg = Self {
            client,
            version: short_ver,
            timeout_armed: AtomicBool::new(false),
            _cluster: cluster,
        };
        for stmt in &cfg.init_sql {
            pg.batch_execute(stmt).await?;
        }
        Ok(pg)
    }

    /// Reported PostgreSQL server version string.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Borrow the underlying `tokio_postgres::Client` for custom operations.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Execute one SQL query and return all rows + elapsed latency.
    pub async fn execute(&self, sql: &str) -> Result<EngineQueryResult> {
        match self.execute_with_options(sql, true, None).await? {
            EngineExecOutcome::Completed { result, .. } => Ok(result),
            EngineExecOutcome::TimedOut => exec_err!("PostgreSQL query timed out"),
            EngineExecOutcome::Oom => exec_err!("PostgreSQL query ran out of memory"),
        }
    }

    /// Execute one SQL query with optional row retention and `statement_timeout`.
    pub async fn execute_with_options(
        &self,
        sql: &str,
        return_rows: bool,
        timeout_ms: Option<u64>,
    ) -> Result<EngineExecOutcome> {
        let armed_this_call = if let Some(ms) = timeout_ms
            && ms > 0
        {
            self.timeout_armed.store(true, Ordering::SeqCst);
            self.raw_batch_execute(&format!("SET statement_timeout = '{ms}ms'"))
                .await?;
            true
        } else {
            self.clear_armed_timeout().await?;
            false
        };
        let started = Instant::now();
        let mut columns: Vec<String> = Vec::new();
        let mut rows: Vec<Vec<Option<String>>> = Vec::new();
        let mut row_count = 0usize;
        let query_res = async {
            let stream = self.client.simple_query_raw(sql).await?;
            let mut stream = std::pin::pin!(stream);
            while let Some(msg) = stream.try_next().await? {
                match msg {
                    SimpleQueryMessage::RowDescription(desc) => {
                        columns = desc.iter().map(|c| c.name().to_string()).collect();
                    }
                    SimpleQueryMessage::Row(row) => {
                        row_count += 1;
                        if return_rows {
                            rows.push(
                                (0..row.len())
                                    .map(|i| row.get(i).map(ToOwned::to_owned))
                                    .collect(),
                            );
                        }
                    }
                    _ => {}
                }
            }
            Ok::<_, tokio_postgres::Error>(())
        }
        .await;
        let elapsed = started.elapsed();

        if armed_this_call
            && self
                .raw_batch_execute("SET statement_timeout = 0")
                .await
                .is_ok()
        {
            self.timeout_armed.store(false, Ordering::SeqCst);
        }

        if let Err(e) = query_res {
            if e.as_db_error().is_some_and(|d| d.code().code() == "57014") {
                return Ok(EngineExecOutcome::TimedOut);
            }
            let detail = e
                .as_db_error()
                .map(|d| {
                    format!(
                        "{}: {} (detail: {:?})",
                        d.severity(),
                        d.message(),
                        d.detail()
                    )
                })
                .unwrap_or_else(|| e.to_string());
            return exec_err!("PostgreSQL SQL error: {detail}\nSQL: {sql}");
        }

        Ok(EngineExecOutcome::Completed {
            result: EngineQueryResult {
                columns,
                rows,
                elapsed,
            },
            row_count,
        })
    }

    async fn raw_batch_execute(&self, sql: &str) -> Result<()> {
        self.client
            .batch_execute(sql)
            .await
            .map_err(|e| exec_datafusion_err!("PostgreSQL DDL error: {e}\nSQL: {sql}"))
    }

    async fn clear_armed_timeout(&self) -> Result<()> {
        if self.timeout_armed.load(Ordering::SeqCst) {
            self.raw_batch_execute("SET statement_timeout = 0").await?;
            self.timeout_armed.store(false, Ordering::SeqCst);
        }
        Ok(())
    }

    /// Execute one or more DDL/DML statements.
    pub async fn batch_execute(&self, sql: &str) -> Result<()> {
        self.clear_armed_timeout().await?;
        self.raw_batch_execute(sql).await
    }

    /// Stream a local CSV file into PostgreSQL via `COPY ... FROM STDIN`.
    pub async fn copy_csv_file(&self, copy_stmt: &str, csv_path: &Path) -> Result<()> {
        let file = fs::File::open(csv_path).map_err(|e| {
            exec_datafusion_err!("failed to open CSV {}: {e}", csv_path.display())
        })?;
        self.copy_reader(copy_stmt, file, 256 * 1024).await
    }

    /// Stream arbitrary bytes (e.g., PostgreSQL text/TSV COPY payload) into
    /// `copy_stmt` via `COPY ... FROM STDIN`.
    pub async fn copy_bytes(&self, copy_stmt: &str, payload: &[u8]) -> Result<()> {
        self.copy_reader(copy_stmt, payload, 64 * 1024).await
    }

    /// Stream bytes from `reader` into PostgreSQL via `COPY ... FROM STDIN` in
    /// bounded `chunk_size`-byte chunks.
    pub async fn copy_reader(
        &self,
        copy_stmt: &str,
        mut reader: impl std::io::Read,
        chunk_size: usize,
    ) -> Result<()> {
        self.clear_armed_timeout().await?;
        let sink =
            self.client.copy_in(copy_stmt).await.map_err(|e| {
                exec_datafusion_err!("PostgreSQL COPY IN start failed: {e}")
            })?;
        let mut sink = std::pin::pin!(sink);
        let mut buf = vec![0u8; chunk_size.max(1)];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            sink.send(Bytes::copy_from_slice(&buf[..n]))
                .await
                .map_err(|e| {
                    exec_datafusion_err!("PostgreSQL COPY IN chunk failed: {e}")
                })?;
        }
        sink.finish()
            .await
            .map_err(|e| exec_datafusion_err!("PostgreSQL COPY IN finish failed: {e}"))?;
        Ok(())
    }
}

fn is_refused_stage_root(canonical_stage_root: &Path) -> bool {
    const REFUSED: &[&str] = &[
        "/",
        "/usr",
        "/usr/local",
        "/bin",
        "/sbin",
        "/opt",
        "/var",
        "/etc",
        "/lib",
        "/lib64",
        "/System",
    ];
    REFUSED
        .iter()
        .any(|prefix| canonical_stage_root == Path::new(prefix))
}

fn resolve_safe_stage_root(
    stage_root: Option<&Path>,
    bin_dir: &Path,
) -> Result<Option<PathBuf>> {
    let Some(stage_src) = stage_root else {
        return Ok(None);
    };
    if !stage_src.is_dir() {
        return Ok(None);
    }
    let canon_stage = fs::canonicalize(stage_src)?;
    if is_refused_stage_root(&canon_stage) {
        return exec_err!(
            "refusing to stage system directory '{}' for nobody",
            canon_stage.display()
        );
    }
    let canon_bin = fs::canonicalize(bin_dir)?;
    let canon_stage_bin = fs::canonicalize(canon_stage.join("bin")).ok();
    if canon_stage_bin.as_deref() == Some(canon_bin.as_path()) {
        Ok(Some(canon_stage))
    } else {
        Ok(None)
    }
}

fn shell_single_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Escape one text field for PostgreSQL's default tab-delimited `COPY FROM STDIN` format.
pub fn push_pg_copy_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
}

fn current_uid_is_root() -> bool {
    Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .is_some_and(|s| s.trim() == "0")
}

fn pg_cmd(run_as_nobody: bool, bin: &Path, lib_dir: Option<&Path>) -> Command {
    if run_as_nobody {
        let mut cmd = Command::new("runuser");
        cmd.args(["-u", "nobody", "--"]);
        if let Some(lib) = lib_dir {
            cmd.arg("env")
                .arg(format!("LD_LIBRARY_PATH={}", lib.display()));
        }
        cmd.arg(bin);
        cmd
    } else {
        let mut cmd = Command::new(bin);
        if let Some(lib) = lib_dir {
            cmd.env("LD_LIBRARY_PATH", lib);
        }
        cmd
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        let data_dir = self.run_dir.path().join("data");
        let _ = pg_cmd(
            self.run_as_nobody,
            &self.bin_dir.join("pg_ctl"),
            self.lib_dir.as_deref(),
        )
        .args(["-D", &data_dir.to_string_lossy(), "-m", "immediate", "stop"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_pg_copy_special_chars() {
        let mut buf = String::new();
        push_pg_copy_escaped(&mut buf, "a\\b\tc\nd\re");
        assert_eq!(buf, "a\\\\b\\tc\\nd\\re");
    }

    #[test]
    fn stage_root_never_auto_stages_or_copies_system_prefixes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let bin = dir.path().join("bin");
        fs::create_dir(&bin)?;
        for name in ["postgres", "initdb", "pg_ctl"] {
            fs::write(bin.join(name), b"")?;
        }

        // Default install populates stage_root safely.
        let cfg = PostgresConfig::from_install_or_env(
            "DF_SQL_TESTING_NONEXISTENT_PG_ENV_VAR",
            dir.path(),
            "run setup",
        )?;
        assert_eq!(cfg.stage_root.as_deref(), Some(dir.path()));
        assert_eq!(
            resolve_safe_stage_root(cfg.stage_root.as_deref(), &cfg.bin_dir)?,
            Some(fs::canonicalize(dir.path())?)
        );

        // None never auto-derives bin_dir.parent().
        assert_eq!(resolve_safe_stage_root(None, &bin)?, None);

        // Dangerous system prefixes are explicitly refused.
        for prefix in ["/", "/usr", "/usr/local"] {
            let path = Path::new(prefix);
            if path.is_dir() {
                assert!(
                    resolve_safe_stage_root(Some(path), &bin).is_err(),
                    "expected system prefix {prefix} to be refused"
                );
            }
        }

        assert_eq!(
            shell_single_quote("/tmp/my 'dir'/sock"),
            "'/tmp/my '\\''dir'\\''/sock'"
        );
        Ok(())
    }
}
