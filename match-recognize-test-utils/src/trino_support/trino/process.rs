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

//! Local process, PID/port persistence, readiness, and cleanup.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use super::configuration::java_search_path;
use super::*;

const PROCESS_FILE_NAME: &str = ".trino-process";

/// The process birth identifier distinguishes successive uses of one PID.
#[derive(Debug, PartialEq, Eq)]
struct ProcessIdentity {
    pid: u32,
    birth: String,
}

impl ProcessIdentity {
    fn capture(pid: u32) -> TrinoResult<Option<Self>> {
        Ok(process_birth(pid)?.map(|birth| Self { pid, birth }))
    }

    fn is_live(&self) -> TrinoResult<bool> {
        match Self::capture(self.pid)? {
            Some(current) => Ok(&current == self),
            None => {
                // On macOS, proc_pidinfo can return ESRCH while a direct child
                // is still completing kernel teardown before waitpid can reap
                // it. Keep waiting until waitpid reaps it or reports ECHILD.
                #[cfg(target_os = "macos")]
                {
                    Ok(direct_child_still_exiting(self.pid))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Ok(false)
                }
            }
        }
    }

    fn record(&self) -> String {
        format!("{} {}\n", self.pid, self.birth)
    }

    fn is_published(&self, instance_dir: &Path) -> TrinoResult<bool> {
        Ok(read_pid_file(instance_dir)? == Some(self.pid)
            && read_process_record(instance_dir)?.as_deref()
                == Some(self.record().as_str()))
    }
}

pub(super) struct LocalJvm {
    installation: TrinoInstallation,
    identity: ProcessIdentity,
    pub(super) started_process: bool,
}

impl LocalJvm {
    pub(super) async fn stop(&self, timeout: Duration) -> TrinoResult<()> {
        let _startup_lock = self.installation.lock_startup().await?;
        let instance_dir = self.installation.directory();
        let was_published = self.identity.is_published(instance_dir)?;
        // Even if a new JVM has been published, stop only the acquired process.
        terminate_process(&self.identity, timeout).await?;
        if was_published {
            clear_process_files(instance_dir)?;
        }
        Ok(())
    }
}

fn installed_process(instance_dir: &Path) -> TrinoResult<Option<ProcessIdentity>> {
    let Some(record) = read_process_record(instance_dir)? else {
        return Ok(None);
    };
    let Some(pid) = read_pid_file(instance_dir)? else {
        return Ok(None);
    };
    Ok(ProcessIdentity::capture(pid)?.filter(|identity| identity.record() == record))
}

fn read_process_record(instance_dir: &Path) -> TrinoResult<Option<String>> {
    match fs::read_to_string(instance_dir.join(PROCESS_FILE_NAME)) {
        Ok(record) => Ok(Some(record)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn is_missing_procfs_process(error: &std::io::Error) -> bool {
    // A process reaped after open can yield ESRCH while reading its procfs file.
    error.kind() == std::io::ErrorKind::NotFound
        || error.raw_os_error() == Some(libc::ESRCH)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn process_birth(pid: u32) -> TrinoResult<Option<String>> {
    use std::sync::OnceLock;

    static BOOT_ID: OnceLock<String> = OnceLock::new();
    let path = format!("/proc/{pid}/stat");
    let stat = match fs::read(&path) {
        Ok(stat) => stat,
        Err(error) if is_missing_procfs_process(&error) => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("Failed to read {path}"));
        }
    };
    // The command name may contain spaces or parentheses. Field 3 follows the
    // final closing parenthesis, and field 22 is the start time in clock ticks.
    let fields = stat.rsplit(|byte| *byte == b')').next().unwrap_or_default();
    let mut fields = std::str::from_utf8(fields)?.split_ascii_whitespace();
    let state = fields.next();
    if matches!(state, Some("Z" | "X")) {
        reap_child(pid);
        return Ok(None);
    }
    let ticks = fields
        .nth(18)
        .context("Missing start time in Linux process stat")?
        .parse::<u64>()?;
    let boot = BOOT_ID.get_or_init(|| {
        fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .unwrap_or_default()
            .trim()
            .to_owned()
    });
    if !boot.is_empty() {
        return Ok(Some(format!("{boot}:{ticks}")));
    }
    // Android can restrict boot_id. The direct JVM's arguments include a
    // freshly generated node ID, so its command line distinguishes boots.
    let path = format!("/proc/{pid}/cmdline");
    match fs::read(&path) {
        Ok(command) if command.is_empty() => Ok(None),
        Ok(command) => Ok(Some(format!(
            "{}:{ticks}",
            sha256_hex(Sha256::new_with_prefix(command))
        ))),
        Err(error) if is_missing_procfs_process(&error) => Ok(None),
        Err(error) => Err(error).with_context(|| format!("Failed to read {path}")),
    }
}

#[cfg(target_os = "macos")]
fn process_birth(pid: u32) -> TrinoResult<Option<String>> {
    if reap_child(pid) {
        return Ok(None);
    }
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::uninit();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let copied = unsafe {
        libc::proc_pidinfo(
            pid as i32,
            libc::PROC_PIDTBSDINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    if copied != size {
        let error = std::io::Error::last_os_error();
        if copied == 0 || error.raw_os_error() == Some(libc::ESRCH) {
            reap_child(pid);
            return Ok(None);
        }
        return Err(error).with_context(|| format!("Failed to identify Trino PID {pid}"));
    }
    let info = unsafe { info.assume_init() };
    if info.pbi_status == libc::SZOMB {
        reap_child(pid);
        return Ok(None);
    }
    Ok(Some(format!(
        "{}:{}",
        info.pbi_start_tvsec, info.pbi_start_tvusec
    )))
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
fn process_birth(_pid: u32) -> TrinoResult<Option<String>> {
    Err(anyhow!(
        "Local Trino process identity is unsupported on this platform"
    ))
}

fn reap_child(pid: u32) -> bool {
    // A reused JVM usually belongs to another process (ECHILD).
    unsafe {
        libc::waitpid(pid as i32, std::ptr::null_mut(), libc::WNOHANG) == pid as i32
    }
}

#[cfg(target_os = "macos")]
fn direct_child_still_exiting(pid: u32) -> bool {
    // waitpid returns 0 while a direct child has not reached zombie state yet,
    // pid once reaped, and -1 (ECHILD) when not a direct child or already reaped.
    unsafe { libc::waitpid(pid as i32, std::ptr::null_mut(), libc::WNOHANG) == 0 }
}

struct OwnedProcess {
    instance_dir: PathBuf,
    kind: OwnedProcessKind,
}

enum OwnedProcessKind {
    NativeLauncher {
        launcher: PathBuf,
        java_home: PathBuf,
    },
    DirectJava {
        child: tokio::process::Child,
        pid: u32,
    },
}

impl OwnedProcess {
    async fn shutdown(self) -> TrinoResult<()> {
        match self.kind {
            OwnedProcessKind::NativeLauncher {
                launcher,
                java_home,
            } => {
                stop_with_launcher(
                    &launcher,
                    &self.instance_dir,
                    &java_home,
                    Duration::from_secs(30),
                )
                .await?;
            }
            OwnedProcessKind::DirectJava { mut child, pid } => {
                stop_direct_child(&mut child).await?;
                if read_pid_file(&self.instance_dir)? == Some(pid) {
                    remove_pid_file(&self.instance_dir)?;
                }
            }
        }
        Ok(())
    }

    async fn finish_startup<T>(self, result: TrinoResult<T>) -> TrinoResult<(Self, T)> {
        match result {
            Ok(value) => Ok((self, value)),
            Err(error) => {
                let instance_dir = self.instance_dir.clone();
                let cleanup = self
                    .shutdown()
                    .await
                    .and_then(|()| remove_process_record(&instance_dir));
                Err(startup_error(error, cleanup))
            }
        }
    }

    fn publish_identity(&self) -> TrinoResult<ProcessIdentity> {
        if let OwnedProcessKind::DirectJava { pid, .. } = &self.kind {
            return installed_process(&self.instance_dir)?
                .filter(|identity| identity.pid == *pid)
                .context("Direct Java Trino lost its published process identity");
        }
        let pid = read_pid_file(&self.instance_dir)?
            .context("Started Trino did not publish its PID")?;
        write_process_record(&self.instance_dir, pid)
    }

    async fn publish_port(self, port: u16) -> TrinoResult<Self> {
        let result = write_port_file(&self.instance_dir, port);
        let (process, ()) = self.finish_startup(result).await?;
        Ok(process)
    }

    #[cfg(test)]
    async fn publish(self, port: u16) -> TrinoResult<(Self, ProcessIdentity)> {
        let identity = self.publish_identity();
        let (process, identity) = self.finish_startup(identity).await?;
        Ok((process.publish_port(port).await?, identity))
    }
}

fn startup_error(error: anyhow::Error, cleanup: TrinoResult<()>) -> anyhow::Error {
    match cleanup {
        Ok(()) => error.context("Trino startup failed; process cleanup completed"),
        Err(cleanup_error) => cleanup_error.context(format!(
            "Trino startup failed ({error:#}); process cleanup also failed"
        )),
    }
}

fn write_process_record(instance_dir: &Path, pid: u32) -> TrinoResult<ProcessIdentity> {
    let identity = ProcessIdentity::capture(pid)?
        .context("Started Trino exited before its identity was published")?;
    fs::write(instance_dir.join(PROCESS_FILE_NAME), identity.record())?;
    Ok(identity)
}

async fn publish_direct_child(
    instance_dir: &Path,
    mut child: tokio::process::Child,
) -> TrinoResult<(tokio::process::Child, u32)> {
    let pid = child.id().context("Direct Java child has already exited")?;
    if let Err(error) = write_pid_file(instance_dir, pid) {
        // The failed target may belong to someone else; only stop our child.
        return Err(startup_error(error, stop_direct_child(&mut child).await));
    }
    // Publish both files before yielding to the startup delay. Dropping the
    // child handle leaves the detached JVM running for the next startup to find.
    if let Err(error) = write_process_record(instance_dir, pid) {
        let cleanup = stop_direct_child(&mut child)
            .await
            .and_then(|()| remove_pid_file(instance_dir));
        return Err(startup_error(error, cleanup));
    }
    Ok((child, pid))
}

// -------------------------------------------------------------------------
// PID File Utilities
// -------------------------------------------------------------------------

// The native launcher resolves its PID file beneath node.data-dir. Direct
// Java publishes the same metadata so reuse, shutdown and retirement agree.
fn pid_file_path(instance_dir: &Path) -> PathBuf {
    super::configuration::managed_data_dir(instance_dir).join("var/run/launcher.pid")
}

/// Read and validate the PID from Trino's `launcher.pid` file.
fn read_pid_file(instance_dir: &Path) -> TrinoResult<Option<u32>> {
    let pid_path = pid_file_path(instance_dir);
    let contents = match fs::read_to_string(&pid_path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| {
                format!("Failed to read Trino PID file {}", pid_path.display())
            });
        }
    };
    let contents = contents.trim();
    // The native launcher leaves an empty PID file after a successful stop.
    if contents.is_empty() {
        return Ok(None);
    }
    let pid = contents
        .parse::<u32>()
        .with_context(|| format!("Trino PID file {} is malformed", pid_path.display()))?;
    if pid == 0 || i32::try_from(pid).is_err() {
        return Err(anyhow!(
            "Trino PID file {} contains invalid process ID {pid}",
            pid_path.display()
        ));
    }
    Ok(Some(pid))
}

/// Write the PID into Trino's launcher.pid file.
fn write_pid_file(instance_dir: &Path, pid: u32) -> TrinoResult<()> {
    let pid_path = pid_file_path(instance_dir);
    if let Some(parent) = pid_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(pid_path, pid.to_string())?;
    Ok(())
}

/// Remove Trino's launcher.pid file.
fn remove_pid_file(instance_dir: &Path) -> TrinoResult<()> {
    let pid_path = pid_file_path(instance_dir);
    match fs::remove_file(&pid_path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| {
            format!("Failed to remove Trino PID file {}", pid_path.display())
        }),
    }
}

const PROCESS_EXIT_POLL_INTERVAL: Duration = Duration::from_millis(100);
const FORCED_EXIT_TIMEOUT: Duration = Duration::from_secs(10);

async fn stop_direct_child(child: &mut tokio::process::Child) -> TrinoResult<()> {
    match child.try_wait() {
        Ok(Some(_)) => return Ok(()),
        // An explicit force-stop may already have reaped this child. Do not
        // signal its old PID, which can now identify an unrelated process.
        Err(error) if error.raw_os_error() == Some(libc::ECHILD) => return Ok(()),
        Err(error) => {
            return Err(error).context("Failed to check direct Java Trino process");
        }
        Ok(None) => {}
    }
    if let Some(pid) = child.id() {
        signal_process(pid, libc::SIGTERM, "SIGTERM")?;
    }
    let result = match timeout(Duration::from_secs(30), child.wait()).await {
        Ok(result) => result.map(|_| ()),
        Err(_) => timeout(FORCED_EXIT_TIMEOUT, child.kill())
            .await
            .context("Timed out killing and reaping direct Java Trino process")?,
    };
    match result {
        Ok(()) => Ok(()),
        Err(error) if error.raw_os_error() == Some(libc::ECHILD) => Ok(()),
        Err(error) => Err(error).context("Failed to stop direct Java Trino process"),
    }
}

pub(super) async fn wait_for_launcher(
    mut child: tokio::process::Child,
    max_wait: Duration,
    timeout_message: &str,
) -> TrinoResult<std::process::ExitStatus> {
    let error = match timeout(max_wait, child.wait()).await {
        Ok(Ok(status)) => return Ok(status),
        Ok(Err(error)) => anyhow!(error).context("Failed to wait for Trino launcher"),
        Err(_) => anyhow!(timeout_message.to_owned()),
    };
    // Reap the helper before JVM cleanup; a surviving launcher could otherwise
    // publish a new server after the failed startup has been cleaned up.
    match timeout(FORCED_EXIT_TIMEOUT, child.kill()).await {
        Ok(Ok(())) => Err(error),
        Ok(Err(cleanup_error)) => Err(error.context(format!(
            "Failed to stop and reap Trino launcher: {cleanup_error}"
        ))),
        Err(_) => Err(error.context("Timed out stopping and reaping Trino launcher")),
    }
}

/// Check whether a process with the given PID is still running.
///
/// Direct-Java Trino processes are children of the invoking test runner. After
/// a signal they remain visible to `kill(pid, 0)` as zombies until their parent
/// reaps them, so probe `waitpid` first. For reused processes started by an
/// earlier command, `waitpid` reports `ECHILD`, so the ordinary signal probe is
/// still needed.
#[cfg(test)]
fn is_process_running(pid: u32) -> bool {
    let mut status = 0;
    let wait_result = unsafe { libc::waitpid(pid as i32, &mut status, libc::WNOHANG) };
    if wait_result == pid as i32 {
        return false;
    }

    // Use kill(pid, 0) to check if a non-child process exists without sending
    // it a signal. Zombies owned by this process have already been handled by
    // waitpid above.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

fn signal_process(pid: u32, signal: i32, signal_name: &str) -> TrinoResult<bool> {
    if unsafe { libc::kill(pid as i32, signal) } == 0 {
        return Ok(true);
    }

    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::ESRCH) {
        return Ok(false);
    }
    Err(error).with_context(|| format!("Failed to send {signal_name} to Trino PID {pid}"))
}

async fn wait_for_process_exit(
    process: &ProcessIdentity,
    max_wait: Duration,
) -> TrinoResult<bool> {
    let deadline = Instant::now() + max_wait;
    loop {
        if !process.is_live()? {
            return Ok(true);
        }

        let now = Instant::now();
        if now >= deadline {
            return Ok(false);
        }
        sleep(PROCESS_EXIT_POLL_INTERVAL.min(deadline - now)).await;
    }
}

async fn terminate_process(
    process: &ProcessIdentity,
    graceful_timeout: Duration,
) -> TrinoResult<()> {
    let pid = process.pid;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let pidfd = {
        // Open the handle before verifying birth identity. Once verified, it
        // keeps both signals bound to that process even if the PID is recycled.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0) };
        if fd >= 0 {
            // SAFETY: pidfd_open returned a new descriptor that we own.
            Some(unsafe { OwnedFd::from_raw_fd(fd as i32) })
        } else {
            let error = std::io::Error::last_os_error();
            match error.raw_os_error() {
                Some(libc::ESRCH) => return Ok(()),
                Some(libc::ENOSYS) => None,
                _ => {
                    return Err(error).with_context(|| {
                        format!("Failed to open a pidfd for Trino PID {pid}")
                    });
                }
            }
        }
    };

    let signal = |signal: libc::c_int, signal_name: &str| -> TrinoResult<bool> {
        if !process.is_live()? {
            return Ok(false);
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(fd) = &pidfd {
            // A null siginfo pointer requests the kernel's default signal info.
            let result = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    fd.as_raw_fd(),
                    signal,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
            if result == 0 {
                return Ok(true);
            }
            let error = std::io::Error::last_os_error();
            match error.raw_os_error() {
                Some(libc::ESRCH) => return Ok(false),
                Some(libc::ENOSYS) => {
                    if !process.is_live()? {
                        return Ok(false);
                    }
                }
                _ => {
                    return Err(error).with_context(|| {
                        format!("Failed to send {signal_name} to Trino PID {pid}")
                    });
                }
            }
        }
        signal_process(pid, signal, signal_name)
    };

    if !signal(libc::SIGTERM, "SIGTERM")? {
        return Ok(());
    }
    if wait_for_process_exit(process, graceful_timeout).await? {
        return Ok(());
    }

    if !signal(libc::SIGKILL, "SIGKILL")? {
        return Ok(());
    }
    if wait_for_process_exit(process, FORCED_EXIT_TIMEOUT).await? {
        return Ok(());
    }

    Err(anyhow!(
        "Trino PID {pid} remained alive {FORCED_EXIT_TIMEOUT:?} after SIGKILL"
    ))
}

// -------------------------------------------------------------------------
// Port File Utilities
// -------------------------------------------------------------------------

/// Read the last known Trino port from the port file
fn read_port_file(instance_dir: &Path) -> Option<u16> {
    fs::read_to_string(instance_dir.join(PORT_FILE_NAME))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Write the Trino port to the port file
fn write_port_file(instance_dir: &Path, port: u16) -> TrinoResult<()> {
    fs::create_dir_all(instance_dir)?;
    fs::write(instance_dir.join(PORT_FILE_NAME), port.to_string())?;
    Ok(())
}

/// Remove the port file
fn remove_port_file(instance_dir: &Path) -> TrinoResult<()> {
    let port_path = instance_dir.join(PORT_FILE_NAME);
    match fs::remove_file(&port_path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| {
            format!("Failed to remove Trino port file {}", port_path.display())
        }),
    }
}

fn clear_process_files(instance_dir: &Path) -> TrinoResult<()> {
    remove_pid_file(instance_dir)?;
    remove_process_record(instance_dir)?;
    remove_port_file(instance_dir)
}

fn remove_process_record(instance_dir: &Path) -> TrinoResult<()> {
    match fs::remove_file(instance_dir.join(PROCESS_FILE_NAME)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Find a random available port in the ephemeral range
fn find_random_available_port() -> Option<u16> {
    use rand::Rng;
    let mut rng = rand::rng();

    // Try up to 100 random ports
    for _ in 0..100 {
        let port = rng.random_range(PORT_RANGE_START..=PORT_RANGE_END);
        if is_port_available(port) {
            return Some(port);
        }
    }
    None
}

/// Start a Trino instance with automatic port selection.
///
/// This will:
/// 1. Reuse a responding persisted port only when it serves the pinned version
/// 2. Otherwise, pick a random available port, start Trino, and persist the port
///
/// Local acquisitions hold the workspace startup lock through both steps.
pub(super) async fn start_trino_auto_port(
    label_value: &str,
    memory_limit: &str,
) -> TrinoResult<ManagedTrino> {
    start_local_trino(label_value, &load_local_trino(memory_limit)).await
}

async fn start_local_trino(
    label_value: &str,
    local: &LocalTrino,
) -> TrinoResult<ManagedTrino> {
    let startup_lock = local.installation.lock_startup().await?;
    let instance_dir = local.installation.directory();
    // Reuse requires both the pinned version and proof of local process ownership.
    if let Some(persisted_port) = read_port_file(instance_dir) {
        let url = format!("http://127.0.0.1:{persisted_port}");
        if let Some(info) = fetch_trino_info(&url).await {
            if has_pinned_trino_version(&info) {
                let identity = installed_process(instance_dir)?.with_context(|| format!(
                    "Cannot verify local Trino at {url}. Have its operator stop it before managed reuse or use TRINO_URI to connect externally"
                ))?;
                info!(
                    "[trino] reusing existing Trino on persisted port {persisted_port}"
                );
                wait_for_managed_trino_ready(&url, READY_TIMEOUT, &identity).await?;
                return Ok(ManagedTrino {
                    endpoint: TrinoEndpoint::try_new(url)?,
                    local_jvm: Some(LocalJvm {
                        installation: local.installation.clone(),
                        identity,
                        started_process: false,
                    }),
                });
            }

            let observed_version = trino_node_version(&info).unwrap_or("unknown");
            info!(
                "[trino] persisted port {persisted_port} is serving Trino {observed_version}; pinned version {} will be started instead",
                trino_version()
            );
        } else {
            // Port file exists but Trino not responding - stale, pick new port
            info!("[trino] stale port file (port {persisted_port}), selecting new port");
        }
    }

    // Pick a new random port
    let port = find_random_available_port().ok_or_else(|| {
        anyhow!(
            "Could not find an available port in range {PORT_RANGE_START}-{PORT_RANGE_END}"
        )
    })?;

    info!("[trino] selected random port {port}");

    start_trino_on_port(label_value, local, port, &startup_lock).await
}

/// Start a Trino instance on a specific port.
async fn start_trino_on_port(
    label_value: &str,
    local: &LocalTrino,
    port: u16,
    startup_lock: &Arc<fs::File>,
) -> TrinoResult<ManagedTrino> {
    let base_url = format!("http://127.0.0.1:{port}");
    let endpoint = TrinoEndpoint::try_new(&base_url)?;

    if !is_port_available(port) {
        return Err(anyhow!("Selected Trino port {port} is no longer available"));
    }
    info!("Starting Trino for {label_value} at {base_url}");
    let init_start = std::time::Instant::now();
    let process = initialize_trino(local, port, startup_lock).await?;
    let identity = process.publish_identity();
    let (process, identity) = process.finish_startup(identity).await?;
    let init_elapsed = init_start.elapsed().as_secs_f64();
    println!("  Trino process launched ({init_elapsed:.2}s), waiting for JVM...");
    let ready_start = std::time::Instant::now();
    let readiness =
        wait_for_managed_trino_ready(&base_url, READY_TIMEOUT, &identity).await;
    let (process, ()) = process.finish_startup(readiness).await?;
    println!("  JVM ready ({:.2}s)", ready_start.elapsed().as_secs_f64());
    drop(process.publish_port(port).await?);
    Ok(ManagedTrino {
        endpoint,
        local_jvm: Some(LocalJvm {
            installation: local.installation.clone(),
            identity,
            started_process: true,
        }),
    })
}

struct LocalTrino {
    installation: TrinoInstallation,
    artifacts: ArtifactCache,
    configuration: TrinoConfiguration,
}

async fn initialize_trino(
    local: &LocalTrino,
    port: u16,
    startup_lock: &Arc<fs::File>,
) -> TrinoResult<OwnedProcess> {
    let instance_dir = local.installation.directory();

    stop_installed_process(instance_dir).await?;

    local
        .installation
        .prepare(&local.artifacts, startup_lock)
        .await?;
    local
        .artifacts
        .seed_connectors(instance_dir, startup_lock)
        .await?;
    let java_home = local.configuration.write_to(instance_dir, port).await?;

    let launcher_bin = local.installation.launcher();
    if should_use_direct_java_launch() {
        info!("[trino] Android/Termux detected, using direct Java startup");
        let child = spawn_direct_java(instance_dir, &java_home)?;
        let (mut child, pid) = publish_direct_child(instance_dir, child).await?;
        // Fail fast if the JVM exits immediately, before the readiness polling.
        sleep(Duration::from_millis(600)).await;
        let result = child
            .try_wait()
            .map_err(anyhow::Error::from)
            .and_then(|status| match status {
                None => Ok(()),
                Some(status) => Err(anyhow!(
                    "Direct Java Trino process exited early with status {status}. See {}",
                    instance_dir.join("var/log/server.log").display()
                )),
            });
        let (process, ()) = OwnedProcess {
            instance_dir: instance_dir.to_path_buf(),
            kind: OwnedProcessKind::DirectJava { child, pid },
        }
        .finish_startup(result)
        .await?;
        Ok(process)
    } else {
        let process = OwnedProcess {
            instance_dir: instance_dir.to_path_buf(),
            kind: OwnedProcessKind::NativeLauncher {
                launcher: launcher_bin.clone(),
                java_home: java_home.clone(),
            },
        };
        let result =
            start_launcher(&launcher_bin, instance_dir, &java_home, LAUNCH_TIMEOUT).await;
        let (process, ()) = process.finish_startup(result).await?;
        Ok(process)
    }
}

fn load_local_trino(memory_limit: &str) -> LocalTrino {
    let root_dir = workspace_root();

    LocalTrino {
        installation: TrinoInstallation::for_workspace(&root_dir),
        artifacts: ArtifactCache::for_workspace(&root_dir),
        configuration: TrinoConfiguration::new(memory_limit),
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("."))
}

async fn stop_with_launcher(
    launcher: &Path,
    instance_dir: &Path,
    java_home: &Path,
    timeout_secs: Duration,
) -> TrinoResult<()> {
    let mut cmd = Command::new(launcher);
    cmd.current_dir(instance_dir)
        .arg("stop")
        .kill_on_drop(true)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .env("JAVA_HOME", java_home)
        .env(
            "PATH",
            java_search_path(java_home, &env::var_os("PATH").unwrap_or_default()),
        );

    let child = cmd.spawn()?;
    let status = wait_for_launcher(
        child,
        timeout_secs,
        &format!(
            "Timed out stopping Trino with launcher {}",
            launcher.display()
        ),
    )
    .await?;
    if !status.success() {
        return Err(anyhow!(
            "Trino launcher stop failed with status {status} in {}",
            instance_dir.display()
        ));
    }
    Ok(())
}

/// Only a verified birth identifier authorizes a signal from persisted state.
async fn stop_installed_process(instance_dir: &Path) -> TrinoResult<()> {
    if let Some(identity) = installed_process(instance_dir)? {
        info!(
            "[trino] stopping installed Trino process (PID {})",
            identity.pid
        );
        terminate_process(&identity, Duration::from_secs(30)).await?;
    }
    clear_process_files(instance_dir)
}

fn is_port_available(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

async fn wait_for_managed_trino_ready(
    base_url: &str,
    timeout: Duration,
    identity: &ProcessIdentity,
) -> TrinoResult<()> {
    let check_live = || {
        identity.is_live()?.then_some(()).with_context(|| {
            format!("Managed Trino at {base_url} exited during readiness checks")
        })
    };
    // Watch the process while the HTTP probe is pending.
    let watch_process = async {
        loop {
            check_live()?;
            sleep(PROCESS_EXIT_POLL_INTERVAL).await;
        }
    };
    tokio::select! {
        readiness = wait_for_trino_ready_url(base_url, timeout) => {
            readiness?;
            check_live()
        }
        result = watch_process => result,
    }
}

/// Wait for Trino to be ready at the given URL
async fn wait_for_trino_ready_url(base_url: &str, timeout: Duration) -> TrinoResult<()> {
    let client = crate::trino_support::client::http_client_default()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let health_url = format!("{base_url}/v1/info");

    tokio::time::timeout(timeout, async {
        loop {
            if let Ok(resp) = client.get(&health_url).send().await
                && let Ok(body) = resp.json::<serde_json::Value>().await
                && body
                    .get("starting")
                    .and_then(|v| v.as_bool())
                    .map(|b| !b)
                    .unwrap_or(false)
            {
                info!("Trino is ready at {base_url}");
                return;
            }
            sleep(Duration::from_millis(500)).await;
        }
    })
    .await
    .map_err(|_| anyhow!("Timed out waiting for Trino at {base_url} to become ready"))
}

/// Check if Trino is responding at the given URL
pub(super) async fn is_trino_responding(base_url: &str) -> bool {
    fetch_trino_info(base_url).await.is_some_and(|body| {
        // Check if it looks like a Trino response.
        body.get("nodeVersion").is_some() || body.get("starting").is_some()
    })
}

async fn fetch_trino_info(base_url: &str) -> Option<serde_json::Value> {
    let client = crate::trino_support::client::http_client(2).ok()?;
    let health_url = format!("{base_url}/v1/info");
    client
        .get(&health_url)
        .send()
        .await
        .ok()?
        .json::<serde_json::Value>()
        .await
        .ok()
}

fn trino_node_version(info: &serde_json::Value) -> Option<&str> {
    let node_version = info.get("nodeVersion")?;
    node_version.as_str().or_else(|| {
        node_version
            .get("version")
            .and_then(serde_json::Value::as_str)
    })
}

fn has_pinned_trino_version(info: &serde_json::Value) -> bool {
    trino_node_version(info) == Some(trino_version())
}

/// Stop the verified local Trino instance, including a reused one.
///
/// This will stop Trino whether it was started by this process or not.
/// Useful for cleaning up instances left running by `--keep-trino`.
/// Waits for local startup to finish before reading or clearing its metadata.
pub async fn force_stop_trino() -> TrinoResult<()> {
    let installation = TrinoInstallation::for_workspace(&workspace_root());
    force_stop_local_trino(&installation).await
}

async fn force_stop_local_trino(installation: &TrinoInstallation) -> TrinoResult<()> {
    let _startup_lock = installation.lock_startup().await?;
    let instance_dir = installation.directory();
    let persisted_port = read_port_file(instance_dir);
    let persisted_endpoint =
        persisted_port.map(|port| format!("http://127.0.0.1:{port}"));
    let endpoint_was_running = match persisted_endpoint.as_deref() {
        Some(url) => is_trino_responding(url).await,
        None => false,
    };

    if endpoint_was_running && installed_process(instance_dir)?.is_none() {
        return Err(anyhow!(
            "Cannot verify the Trino process at {}. Have its operator stop it",
            persisted_endpoint
                .as_deref()
                .unwrap_or("the persisted endpoint")
        ));
    }
    stop_installed_process(instance_dir).await?;

    if endpoint_was_running
        && let Some(url) = persisted_endpoint.as_deref()
        && is_trino_responding(url).await
    {
        return Err(anyhow!("Trino remained responsive at {url} after shutdown"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn concurrent_start_rechecks_the_endpoint_published_under_lock() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let temp = tempfile::tempdir().unwrap();
        let local = LocalTrino {
            installation: TrinoInstallation::for_workspace(temp.path()),
            artifacts: ArtifactCache::for_workspace(temp.path()),
            configuration: TrinoConfiguration::new("2GB"),
        };
        // A mistaken cold launch fails locally before downloading any artifacts.
        let artifact_dir = local.artifacts.directory();
        fs::create_dir_all(artifact_dir.parent().unwrap()).unwrap();
        fs::write(artifact_dir, b"blocked").unwrap();

        let instance_dir = local.installation.directory();
        fs::create_dir_all(instance_dir).unwrap();
        let startup_lock = local.installation.lock_startup().await.unwrap();
        // Simulate the active starter clearing the installation for extraction.
        fs::remove_dir_all(instance_dir).unwrap();
        let mut contender = std::pin::pin!(start_local_trino("contender", &local));
        assert!(futures::poll!(contender.as_mut()).is_pending());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let body =
                serde_json::json!({"nodeVersion": trino_version(), "starting": false});
            let body = body.to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            while let Ok((socket, _)) = listener.accept().await {
                let mut socket = BufReader::new(socket);
                let mut request = String::new();
                while !request.ends_with("\r\n\r\n") {
                    assert_ne!(socket.read_line(&mut request).await.unwrap(), 0);
                }
                socket
                    .get_mut()
                    .write_all(response.as_bytes())
                    .await
                    .unwrap();
            }
        });
        let (owner, _) = owned_child(instance_dir).await;
        let (owner, _) = owner.publish(port).await.unwrap();
        drop(startup_lock);

        let result = timeout(Duration::from_secs(5), contender).await;
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
        let managed = result.unwrap().unwrap();
        assert_eq!(
            managed.endpoint().as_str(),
            format!("http://127.0.0.1:{port}")
        );
        assert!(!managed.started_process());
        assert_eq!(read_port_file(instance_dir), Some(port));
        owner.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn force_stop_waits_for_startup_to_publish_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let installation = TrinoInstallation::for_workspace(temp.path());
        let startup_lock = installation.lock_startup().await.unwrap();
        let mut stop = std::pin::pin!(force_stop_local_trino(&installation));
        assert!(futures::poll!(stop.as_mut()).is_pending());

        // Publish mock stale metadata without creating a JVM or an endpoint.
        let instance_dir = installation.directory();
        write_pid_file(instance_dir, i32::MAX as u32).unwrap();
        let port_path = instance_dir.join(PORT_FILE_NAME);
        fs::write(&port_path, "invalid port").unwrap();
        assert!(futures::poll!(stop.as_mut()).is_pending());
        assert!(pid_file_path(instance_dir).exists());
        assert!(port_path.exists());

        drop(startup_lock);
        timeout(Duration::from_secs(5), stop)
            .await
            .unwrap()
            .unwrap();
        assert!(!pid_file_path(instance_dir).exists());
        assert!(!port_path.exists());
    }

    #[tokio::test]
    async fn readiness_deadline_covers_a_stalled_http_probe() {
        use tokio::io::AsyncReadExt;
        use tokio::sync::oneshot;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (probe_sent, probe_received) = oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request_line = Vec::new();
            loop {
                let byte = socket.read_u8().await.unwrap();
                if byte == b'\n' {
                    break;
                }
                request_line.push(byte);
            }
            assert!(
                request_line.starts_with(b"GET /v1/info HTTP/"),
                "unexpected request line: {:?}",
                String::from_utf8_lossy(&request_line)
            );
            probe_sent.send(()).unwrap();
            // Keep the connection open without sending response headers.
            std::future::pending::<()>().await;
        });

        let deadline = Duration::from_millis(500);
        let started = Instant::now();
        let result = timeout(
            Duration::from_secs(3),
            wait_for_trino_ready_url(&url, deadline),
        )
        .await;
        let elapsed = started.elapsed();
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
        probe_received
            .await
            .expect("server received the readiness probe");
        let error = result
            .expect("readiness must bound the HTTP probe, not just retry sleeps")
            .unwrap_err();
        assert!(error.to_string().contains("Timed out waiting for Trino"));
        assert!(
            elapsed >= deadline,
            "expected readiness to wait at least {deadline:?}, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn readiness_reports_an_early_child_exit_during_an_http_probe() {
        let temp = tempfile::tempdir().unwrap();
        let mut child = Command::new("sh")
            .args(["-c", "read -r line; exit 1"])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let child_input = child.stdin.take().unwrap();
        let (child, pid) = publish_direct_child(temp.path(), child).await.unwrap();
        let owner = OwnedProcess {
            instance_dir: temp.path().to_path_buf(),
            kind: OwnedProcessKind::DirectJava { child, pid },
        };
        let identity = owner.publish_identity().unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (_socket, _) = listener.accept().await.unwrap();
            // Let the child exit after the readiness probe has connected.
            drop(child_input);
            std::future::pending::<()>().await;
        });

        let readiness = timeout(
            Duration::from_secs(5),
            wait_for_managed_trino_ready(&url, READY_TIMEOUT, &identity),
        )
        .await;
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
        let result = owner
            .finish_startup(
                readiness.expect("readiness should report the child exit promptly"),
            )
            .await;
        let error = format!("{:#}", result.err().unwrap());

        assert!(
            error.contains(&format!(
                "Managed Trino at {url} exited during readiness checks"
            )),
            "{error}"
        );
        assert_eq!(read_pid_file(temp.path()).unwrap(), None);
        assert!(!temp.path().join(PROCESS_FILE_NAME).exists());
    }

    #[tokio::test]
    async fn reused_trino_exit_interrupts_readiness() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let temp = tempfile::tempdir().unwrap();
        let local = LocalTrino {
            installation: TrinoInstallation::for_workspace(temp.path()),
            artifacts: ArtifactCache::for_workspace(temp.path()),
            configuration: TrinoConfiguration::new("2GB"),
        };
        let instance_dir = local.installation.directory();
        let mut child = Command::new("sh")
            .args(["-c", "read -r line; exit 1"])
            .stdin(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let child_input = child.stdin.take().unwrap();
        let (child, pid) = publish_direct_child(instance_dir, child).await.unwrap();
        let owner = OwnedProcess {
            instance_dir: instance_dir.to_path_buf(),
            kind: OwnedProcessKind::DirectJava { child, pid },
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (owner, identity) = owner.publish(port).await.unwrap();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(socket.read_line(&mut request).await.unwrap(), 0);
            }
            let body =
                serde_json::json!({"nodeVersion": trino_version(), "starting": false})
                    .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket
                .get_mut()
                .write_all(response.as_bytes())
                .await
                .unwrap();
            drop(socket);

            // The pinned version probe succeeded. Exit during the readiness probe
            // and keep that request pending to distinguish the liveness check.
            let (_socket, _) = listener.accept().await.unwrap();
            drop(child_input);
            std::future::pending::<()>().await;
        });

        let result =
            timeout(Duration::from_secs(5), start_local_trino("reuse", &local)).await;
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
        let published = identity.is_published(instance_dir).unwrap();
        let persisted_port = read_port_file(instance_dir);
        owner.shutdown().await.unwrap();

        let error = result
            .expect("reuse should report the process exit before the HTTP timeout")
            .err()
            .expect("reuse should fail when the process exits");
        assert!(
            error.to_string().contains("exited during readiness checks"),
            "{error}"
        );
        assert!(published);
        assert_eq!(persisted_port, Some(port));
    }

    #[test]
    fn local_reuse_requires_exact_pinned_node_version() {
        let pinned = serde_json::json!({
            "nodeVersion": { "version": trino_version() }
        });
        let legacy_scalar = serde_json::json!({ "nodeVersion": trino_version() });
        let old = serde_json::json!({ "nodeVersion": { "version": "480" } });
        let snapshot = serde_json::json!({
            "nodeVersion": { "version": format!("{}-SNAPSHOT", trino_version()) }
        });
        let missing = serde_json::json!({ "starting": false });

        assert!(has_pinned_trino_version(&pinned));
        assert!(has_pinned_trino_version(&legacy_scalar));
        assert!(!has_pinned_trino_version(&old));
        assert!(!has_pinned_trino_version(&snapshot));
        assert!(!has_pinned_trino_version(&missing));
    }

    fn sleeping_child() -> tokio::process::Child {
        Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn local child")
    }

    async fn owned_child(instance_dir: &Path) -> (OwnedProcess, u32) {
        let child = sleeping_child();
        let (child, pid) = publish_direct_child(instance_dir, child).await.unwrap();
        (
            OwnedProcess {
                instance_dir: instance_dir.to_path_buf(),
                kind: OwnedProcessKind::DirectJava { child, pid },
            },
            pid,
        )
    }

    #[tokio::test]
    async fn direct_child_can_be_cleaned_up_before_startup_delay() {
        let temp = tempfile::tempdir().unwrap();
        let instance_dir = temp.path();
        let (mut child, pid) = publish_direct_child(instance_dir, sleeping_child())
            .await
            .unwrap();
        let published_pid = installed_process(instance_dir)
            .unwrap()
            .map(|identity| identity.pid);
        if published_pid != Some(pid) {
            stop_direct_child(&mut child).await.unwrap();
        }
        assert_eq!(published_pid, Some(pid));

        // Simulate cancellation at the startup delay by dropping the child handle.
        drop(child);
        stop_installed_process(instance_dir).await.unwrap();
        assert!(!is_process_running(pid));
        assert_eq!(read_pid_file(instance_dir).unwrap(), None);
        assert!(!instance_dir.join(PROCESS_FILE_NAME).exists());
    }

    #[tokio::test]
    async fn failed_pid_publication_stops_child_and_preserves_obstruction() {
        let temp = tempfile::tempdir().unwrap();
        let pid_path = temp.path().join("var/data/var/run/launcher.pid");
        fs::create_dir_all(&pid_path).unwrap();
        let child = sleeping_child();
        let pid = child.id().unwrap();

        let error = publish_direct_child(temp.path(), child).await.unwrap_err();

        assert!(error.to_string().contains("process cleanup completed"));
        assert!(!is_process_running(pid));
        assert!(pid_path.is_dir());
    }

    #[tokio::test]
    async fn failed_port_publication_stops_owned_child() {
        let temp = tempfile::tempdir().unwrap();
        let port_path = temp.path().join(PORT_FILE_NAME);
        fs::create_dir(&port_path).unwrap();
        let (owner, pid) = owned_child(temp.path()).await;

        let error = owner.publish(8080).await.err().unwrap();

        assert!(error.to_string().contains("process cleanup completed"));
        assert!(!is_process_running(pid));
        assert_eq!(read_pid_file(temp.path()).unwrap(), None);
        assert!(!temp.path().join(PROCESS_FILE_NAME).exists());
        assert!(port_path.is_dir());
    }

    #[tokio::test]
    async fn startup_transfers_live_ownership_or_stops_a_failed_child() {
        for ready in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let (owner, pid) = owned_child(temp.path()).await;
            let outcome = if ready {
                Ok(())
            } else {
                Err(anyhow!("readiness probe failed"))
            };
            let result = owner.finish_startup(outcome).await;
            if ready {
                let (owner, ()) = result.unwrap();
                let was_running = is_process_running(pid);
                owner.shutdown().await.unwrap();
                assert!(was_running);
            } else {
                assert!(
                    format!("{:#}", result.err().unwrap())
                        .contains("readiness probe failed")
                );
            }
            assert!(!is_process_running(pid));
            assert_eq!(read_pid_file(temp.path()).unwrap(), None);
        }
    }

    #[tokio::test]
    async fn readiness_error_preserves_launcher_cleanup_failure() {
        let temp = tempfile::tempdir().unwrap();
        let owner = OwnedProcess {
            instance_dir: temp.path().to_path_buf(),
            kind: OwnedProcessKind::NativeLauncher {
                launcher: temp.path().join("missing-launcher"),
                java_home: temp.path().to_path_buf(),
            },
        };
        let error = owner
            .finish_startup(Err::<(), _>(anyhow!("readiness probe failed")))
            .await
            .err()
            .unwrap();
        let error = format!("{error:#}");

        assert!(error.contains("readiness probe failed"), "{error}");
        assert!(error.contains("process cleanup also failed"), "{error}");
        assert!(error.contains("No such file or directory"), "{error}");
    }

    #[tokio::test]
    async fn launcher_timeout_kills_and_reaps_helper() {
        let child = Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();

        let error = wait_for_launcher(child, Duration::ZERO, "launcher timed out")
            .await
            .unwrap_err();

        assert_eq!(error.to_string(), "launcher timed out");
        let mut status = 0;
        assert_eq!(
            unsafe { libc::waitpid(pid as i32, &mut status, libc::WNOHANG) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ECHILD)
        );
    }

    #[tokio::test]
    async fn owned_shutdown_accepts_already_reaped_child() {
        let temp = tempfile::tempdir().unwrap();
        let (owner, pid) = owned_child(temp.path()).await;
        let identity = ProcessIdentity::capture(pid).unwrap().unwrap();
        terminate_process(&identity, Duration::from_secs(1))
            .await
            .unwrap();

        owner.shutdown().await.unwrap();

        assert_eq!(read_pid_file(temp.path()).unwrap(), None);
        assert!(!is_process_running(pid));
    }

    #[tokio::test]
    async fn keep_running_releases_live_process_for_explicit_stop() {
        let temp = tempfile::tempdir().unwrap();
        let installation = TrinoInstallation::for_workspace(temp.path());
        let (owner, pid) = owned_child(installation.directory()).await;
        let (owner, identity) = owner.publish(8080).await.unwrap();
        drop(owner);
        let managed = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
            local_jvm: Some(LocalJvm {
                installation: installation.clone(),
                identity,
                started_process: true,
            }),
        };
        let owned = managed.started_process();

        managed.keep_running();
        let was_running = is_process_running(pid);
        stop_installed_process(installation.directory())
            .await
            .unwrap();

        assert!(owned);
        assert!(was_running);
        assert!(!is_process_running(pid));
    }

    #[tokio::test]
    async fn nonowning_endpoint_shutdown_does_not_stop_local_process() {
        let temp = tempfile::tempdir().unwrap();
        let (owner, pid) = owned_child(temp.path()).await;
        let managed = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
            local_jvm: None,
        };
        let owned = managed.started_process();

        managed.shutdown().await.unwrap();
        let was_running = is_process_running(pid);
        owner.shutdown().await.unwrap();

        assert!(!owned);
        assert!(was_running);
    }

    #[test]
    fn portable_configuration_keeps_plugins_and_shared_pid_under_installation() {
        use super::super::configuration::{
            write_config_properties, write_node_properties,
        };

        let temp = tempfile::Builder::new()
            .prefix("trino-café-")
            .tempdir()
            .unwrap();
        let instance_dir = temp.path();
        fs::create_dir(instance_dir.join("etc")).unwrap();
        write_node_properties(instance_dir).unwrap();
        write_config_properties(instance_dir, 49152, "4GB", "2GB").unwrap();
        let properties =
            fs::read_to_string(instance_dir.join("etc/config.properties")).unwrap();
        assert!(properties.lines().any(|line| line == "plugin.dir=plugin"));

        let properties =
            fs::read_to_string(instance_dir.join("etc/node.properties")).unwrap();
        assert!(
            properties
                .lines()
                .any(|line| line == "node.internal-address=127.0.0.1")
        );
        let data_dir = properties
            .lines()
            .find_map(|line| line.strip_prefix("node.data-dir="))
            .unwrap();
        let native_pid = PathBuf::from(data_dir).join("var/run/launcher.pid");
        assert_eq!(
            native_pid,
            instance_dir.join("var/data/var/run/launcher.pid")
        );
        fs::create_dir_all(native_pid.parent().unwrap()).unwrap();
        fs::write(&native_pid, "42").unwrap();
        assert_eq!(read_pid_file(instance_dir).unwrap(), Some(42));
        remove_pid_file(instance_dir).unwrap();
        assert!(!native_pid.exists());
        write_pid_file(instance_dir, 43).unwrap();
        assert_eq!(fs::read_to_string(native_pid).unwrap(), "43");
    }

    #[test]
    fn pid_file_reader_distinguishes_missing_valid_and_malformed_state() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(read_pid_file(temp.path()).unwrap(), None);

        write_pid_file(temp.path(), 42).unwrap();
        assert_eq!(read_pid_file(temp.path()).unwrap(), Some(42));

        for contents in ["", " \n\t"] {
            fs::write(temp.path().join("var/data/var/run/launcher.pid"), contents)
                .unwrap();
            assert_eq!(read_pid_file(temp.path()).unwrap(), None);
        }

        fs::write(
            temp.path().join("var/data/var/run/launcher.pid"),
            "not-a-pid",
        )
        .unwrap();
        let malformed = read_pid_file(temp.path()).unwrap_err();
        assert!(malformed.to_string().contains("is malformed"));

        for pid in [0, u32::MAX] {
            fs::write(
                temp.path().join("var/data/var/run/launcher.pid"),
                pid.to_string(),
            )
            .unwrap();
            let invalid = read_pid_file(temp.path()).unwrap_err();
            assert!(
                invalid
                    .to_string()
                    .contains(&format!("invalid process ID {pid}"))
            );
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn procfs_missing_process_errors() {
        let error = std::io::Error::from_raw_os_error;
        assert!(is_missing_procfs_process(&error(libc::ENOENT)));
        assert!(is_missing_procfs_process(&error(libc::ESRCH)));
        assert!(!is_missing_procfs_process(&error(libc::EACCES)));
    }

    #[tokio::test]
    async fn process_exit_wait_reaps_sigkilled_direct_child() {
        let child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn child process");
        let pid = child.id();
        let identity = ProcessIdentity::capture(pid).unwrap().unwrap();

        assert!(signal_process(pid, libc::SIGKILL, "SIGKILL").unwrap());
        assert!(
            wait_for_process_exit(&identity, Duration::from_secs(2))
                .await
                .unwrap(),
            "SIGKILLed child should exit before the wait deadline"
        );
        let mut status = 0;
        assert_eq!(
            unsafe { libc::waitpid(pid as i32, &mut status, libc::WNOHANG) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ECHILD)
        );
        drop(child);
    }

    #[tokio::test]
    async fn pid_stop_removes_stale_pid_file_when_process_is_gone() {
        let temp = tempfile::tempdir().unwrap();
        write_pid_file(temp.path(), i32::MAX as u32).unwrap();

        stop_installed_process(temp.path()).await.unwrap();

        assert_eq!(read_pid_file(temp.path()).unwrap(), None);
    }

    #[tokio::test]
    async fn timeout_retirement_stops_owned_and_reused_local_processes() {
        for owns_process in [true, false] {
            let temp = tempfile::tempdir().unwrap();
            let installation = TrinoInstallation::for_workspace(temp.path());
            let instance_dir = installation.directory();
            let (owner, pid) = owned_child(instance_dir).await;
            let (owner, identity) = owner.publish(8080).await.unwrap();
            drop(owner);
            let managed = ManagedTrino {
                endpoint: TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
                local_jvm: Some(LocalJvm {
                    installation: installation.clone(),
                    identity,
                    started_process: owns_process,
                }),
            };
            managed.retire_after_timeout().await.unwrap();
            assert!(!is_process_running(pid));
            assert_eq!(read_pid_file(instance_dir).unwrap(), None);
            assert!(!instance_dir.join(PORT_FILE_NAME).exists());
            assert!(!instance_dir.join(PROCESS_FILE_NAME).exists());
        }
    }

    #[tokio::test]
    async fn timeout_retirement_never_stops_an_external_endpoint() {
        let temp = tempfile::tempdir().unwrap();
        let (owner, pid) = owned_child(temp.path()).await;
        let external = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
            local_jvm: None,
        };
        let error = external.retire_after_timeout().await.unwrap_err();
        assert!(error.to_string().contains("restart the external server"));
        assert!(is_process_running(pid));
        owner.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn timeout_retirement_kills_a_worker_that_ignores_term() {
        use tokio::io::{AsyncBufReadExt, BufReader};
        let temp = tempfile::tempdir().unwrap();
        let installation = TrinoInstallation::for_workspace(temp.path());
        let instance_dir = installation.directory();
        let mut child = Command::new("sh")
            .args(["-c", "trap '' TERM; printf 'ready\\n'; exec sleep 30"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .await
            .unwrap();
        assert_eq!(ready, "ready\n");
        let (child, pid) = publish_direct_child(instance_dir, child).await.unwrap();
        let (process, identity) = OwnedProcess {
            instance_dir: instance_dir.to_path_buf(),
            kind: OwnedProcessKind::DirectJava { child, pid },
        }
        .publish(8080)
        .await
        .unwrap();
        drop(process);
        let managed = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
            local_jvm: Some(LocalJvm {
                installation: installation.clone(),
                identity,
                started_process: true,
            }),
        };
        tokio::time::timeout(Duration::from_secs(5), managed.retire_after_timeout())
            .await
            .unwrap()
            .unwrap();
        assert!(!is_process_running(pid));
        assert_eq!(read_pid_file(instance_dir).unwrap(), None);
    }

    #[tokio::test]
    async fn stale_pid_cleanup_preserves_an_unrelated_live_process() {
        let temp = tempfile::tempdir().unwrap();
        let mut child = Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        for record in [None, Some(format!("{pid} old-process-birth\n"))] {
            write_pid_file(temp.path(), pid).unwrap();
            if let Some(record) = record {
                fs::write(temp.path().join(PROCESS_FILE_NAME), record).unwrap();
            }
            stop_installed_process(temp.path()).await.unwrap();
            assert!(child.try_wait().unwrap().is_none());
            assert!(read_pid_file(temp.path()).unwrap().is_none());
            assert!(!temp.path().join(PROCESS_FILE_NAME).exists());
        }
        child.kill().await.unwrap();
    }

    #[tokio::test]
    async fn timeout_retirement_waits_for_startup_and_preserves_replacement() {
        let temp = tempfile::tempdir().unwrap();
        let installation = TrinoInstallation::for_workspace(temp.path());
        let dir = installation.directory();
        let (original, _) = owned_child(dir).await;
        let (original, identity) = original.publish(8080).await.unwrap();
        let managed = ManagedTrino {
            endpoint: TrinoEndpoint::try_new("http://127.0.0.1:8080").unwrap(),
            local_jvm: Some(LocalJvm {
                installation: installation.clone(),
                identity,
                started_process: false,
            }),
        };

        let startup_lock = installation.lock_startup().await.unwrap();
        let mut retirement = std::pin::pin!(managed.retire_after_timeout());
        assert!(futures::poll!(retirement.as_mut()).is_pending());
        original.shutdown().await.unwrap();
        let (replacement, replacement_pid) = owned_child(dir).await;
        let (replacement, identity) = replacement.publish(8081).await.unwrap();
        drop(startup_lock);

        timeout(Duration::from_secs(5), retirement)
            .await
            .unwrap()
            .unwrap();
        assert!(is_process_running(replacement_pid));
        assert_eq!(read_port_file(dir), Some(8081));
        assert_eq!(installed_process(dir).unwrap(), Some(identity));
        replacement.shutdown().await.unwrap();
    }
}
