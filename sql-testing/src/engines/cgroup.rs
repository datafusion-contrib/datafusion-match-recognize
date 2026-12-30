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

//! Linux `systemd-run --user --scope` cgroup memory containment and OOM exit
//! status classification for external engine subprocesses.

use std::ffi::OsStr;
use std::io;
use std::process::{Command, ExitStatus};

/// Configuration for optional Linux cgroup memory capping via
/// `systemd-run --user --scope`.
#[derive(Debug, Clone)]
pub struct CgroupMemoryConfig {
    /// systemd `MemoryMax` value (e.g., `"4G"`, `"512M"`, or `"off"` to disable).
    pub memory_max: String,
    /// Set `MemorySwapMax=0` so OOM triggers cleanly instead of thrashing swap.
    pub disable_swap: bool,
}

impl Default for CgroupMemoryConfig {
    fn default() -> Self {
        Self {
            memory_max: "4G".to_string(),
            disable_swap: true,
        }
    }
}

impl CgroupMemoryConfig {
    /// True when Linux cgroup scoping should be attempted.
    pub fn enabled(&self) -> bool {
        cfg!(target_os = "linux")
            && !self.memory_max.trim().is_empty()
            && !self.memory_max.eq_ignore_ascii_case("off")
    }

    /// Build a `systemd-run --user --scope` [`Command`] wrapping `program` and
    /// `args` with `MemoryMax` and `OOMPolicy=continue`.
    pub fn build_scoped_command<I, S>(
        &self,
        program: impl AsRef<OsStr>,
        args: I,
    ) -> Command
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut cmd = Command::new("systemd-run");
        cmd.args([
            "--user",
            "--scope",
            "--quiet",
            "-p",
            &format!("MemoryMax={}", self.memory_max),
        ]);
        if self.disable_swap {
            cmd.args(["-p", "MemorySwapMax=0"]);
        }
        cmd.args(["-p", "OOMPolicy=continue", "--"])
            .arg(program)
            .args(args);
        cmd
    }

    /// Try spawning via `systemd-run --user --scope` when enabled, falling back
    /// to spawning `program` directly if `systemd-run` is unavailable.
    pub fn spawn_or_direct<I, S>(
        &self,
        program: impl AsRef<OsStr>,
        args: I,
        configure: impl Fn(&mut Command),
    ) -> io::Result<std::process::Child>
    where
        I: IntoIterator<Item = S> + Clone,
        S: AsRef<OsStr>,
    {
        if self.enabled() {
            let mut scoped = self.build_scoped_command(program.as_ref(), args.clone());
            configure(&mut scoped);
            if let Ok(child) = scoped.spawn() {
                return Ok(child);
            }
        }
        let mut direct = Command::new(program);
        direct.args(args);
        configure(&mut direct);
        direct.spawn()
    }
}

/// Classify whether `status` indicates an OS OOM kill (`SIGKILL`, `SIGABRT`, or
/// shell exit code `137`).
pub fn is_oom_exit_status(status: ExitStatus) -> bool {
    #[cfg(unix)]
    let oom_signal = {
        use std::os::unix::process::ExitStatusExt;
        matches!(status.signal(), Some(6 | 9))
    };
    #[cfg(not(unix))]
    let oom_signal = false;
    status.code() == Some(137) || oom_signal
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    use super::is_oom_exit_status;

    #[test]
    fn classifies_oom_exit_statuses() {
        assert!(is_oom_exit_status(ExitStatus::from_raw(9))); // SIGKILL
        assert!(is_oom_exit_status(ExitStatus::from_raw(6))); // SIGABRT
        assert!(is_oom_exit_status(ExitStatus::from_raw(137 << 8)));
        assert!(!is_oom_exit_status(ExitStatus::from_raw(11))); // SIGSEGV
        assert!(!is_oom_exit_status(ExitStatus::from_raw(101 << 8))); // panic
        assert!(!is_oom_exit_status(ExitStatus::from_raw(0)));
    }
}
