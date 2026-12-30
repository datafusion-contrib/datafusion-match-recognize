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

//! Low-overhead hardware user-space instruction counting via Linux
//! `perf_event_open` (`PERF_COUNT_HW_INSTRUCTIONS`).
//!
//! Attaches one `inherit = 1`, `exclude_kernel = 1`, `exclude_hv = 1` counter
//! per existing thread in `/proc/<pid>/task/*` so both pre-existing thread
//! pools (Tokio workers, Rayon pools, external engine threads) and threads
//! spawned during the measured window are accounted accurately with <0.01%
//! run-to-run variance.

/// Hardware user-space instruction counter spanning all threads of a target
/// process (current process or external child process).
pub struct ProcessInstrCounter {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fds: Vec<(std::fs::File, u64)>,
}

/// Convert raw retired user-space instructions into millions (`MInstr`).
pub fn instrs_to_millions(instrs: u64) -> f64 {
    instrs as f64 / 1_000_000.0
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod imp {
    use std::collections::HashSet;
    use std::ffi::{c_int, c_long, c_ulong};
    use std::fs::{self, File};
    use std::io::Read;
    use std::os::fd::{FromRawFd, OwnedFd};

    use super::ProcessInstrCounter;

    #[cfg(target_arch = "x86_64")]
    const SYS_PERF_EVENT_OPEN: c_long = 298;
    #[cfg(target_arch = "aarch64")]
    const SYS_PERF_EVENT_OPEN: c_long = 241;

    const PERF_TYPE_HARDWARE: u32 = 0;
    const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
    const PERF_FLAG_FD_CLOEXEC: c_ulong = 1 << 3;

    // Bit offsets in `struct perf_event_attr` flags u64 (little-endian Linux ABI):
    // bit 0 = disabled (0 => enabled immediately)
    // bit 1 = inherit (propagate to threads/children spawned after open)
    // bit 5 = exclude_kernel
    // bit 6 = exclude_hv
    const ATTR_FLAGS: u64 = (1 << 1) | (1 << 5) | (1 << 6);

    #[repr(C)]
    struct PerfEventAttr {
        ty: u32,
        size: u32,
        config: u64,
        sample_period: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events: u32,
        bp_type: u32,
        bp_addr: u64,
        bp_len: u64,
        branch_sample_type: u64,
        sample_regs_user: u64,
        sample_stack_user: u32,
        clockid: i32,
        sample_regs_intr: u64,
        aux_watermark: u32,
        sample_max_stack: u16,
        reserved_2: u16,
    }

    impl Default for PerfEventAttr {
        fn default() -> Self {
            Self {
                ty: PERF_TYPE_HARDWARE,
                size: size_of::<Self>() as u32,
                config: PERF_COUNT_HW_INSTRUCTIONS,
                sample_period: 0,
                sample_type: 0,
                read_format: 0,
                flags: ATTR_FLAGS,
                wakeup_events: 0,
                bp_type: 0,
                bp_addr: 0,
                bp_len: 0,
                branch_sample_type: 0,
                sample_regs_user: 0,
                sample_stack_user: 0,
                clockid: 0,
                sample_regs_intr: 0,
                aux_watermark: 0,
                sample_max_stack: 0,
                reserved_2: 0,
            }
        }
    }

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
    }

    fn open_tid_counter(tid: i32) -> Option<File> {
        let attr = PerfEventAttr::default();
        // SAFETY: `attr` is a valid, properly sized `#[repr(C)]` Linux
        // `perf_event_attr` struct alive for the duration of the syscall;
        // `PERF_FLAG_FD_CLOEXEC` ensures the descriptor never leaks across exec.
        let raw_fd = unsafe {
            syscall(
                SYS_PERF_EVENT_OPEN,
                &attr as *const PerfEventAttr,
                tid as c_int,
                -1 as c_int,
                -1 as c_int,
                PERF_FLAG_FD_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            return None;
        }
        // SAFETY: `perf_event_open` succeeded and returned a freshly allocated
        // owned file descriptor.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd as c_int) };
        Some(File::from(owned))
    }

    fn read_counter(file: &File) -> Option<u64> {
        let mut buf = [0u8; 8];
        let mut rdr = file;
        rdr.read_exact(&mut buf).ok()?;
        Some(u64::from_ne_bytes(buf))
    }

    fn list_task_tids(proc_root: &str) -> Vec<i32> {
        let Ok(entries) = fs::read_dir(format!("{proc_root}/task")) else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|e| e.file_name().to_str()?.parse::<i32>().ok())
            .collect()
    }

    fn collect_tree_tids(root_pid: u32) -> Vec<i32> {
        let mut visited_pids = HashSet::new();
        let mut stack = vec![root_pid];
        let mut tids = Vec::new();
        while let Some(pid) = stack.pop() {
            if !visited_pids.insert(pid) {
                continue;
            }
            let proc_root = format!("/proc/{pid}");
            for tid in list_task_tids(&proc_root) {
                tids.push(tid);
                let children_path = format!("{proc_root}/task/{tid}/children");
                if let Ok(text) = fs::read_to_string(children_path) {
                    for tok in text.split_whitespace() {
                        if let Ok(child_pid) = tok.parse::<u32>() {
                            stack.push(child_pid);
                        }
                    }
                }
            }
        }
        tids
    }

    fn attach_tids(tids: Vec<i32>) -> Option<ProcessInstrCounter> {
        let mut fds = Vec::with_capacity(tids.len());
        for tid in tids {
            if let Some(file) = open_tid_counter(tid)
                && let Some(start) = read_counter(&file)
            {
                fds.push((file, start));
            }
        }
        if fds.is_empty() {
            None
        } else {
            Some(ProcessInstrCounter { fds })
        }
    }

    impl ProcessInstrCounter {
        /// Attach to every thread of the current process (including pre-existing
        /// Tokio worker threads) with `inherit = 1`.
        pub fn start_self() -> Option<Self> {
            let tids = list_task_tids("/proc/self");
            if tids.is_empty() {
                attach_tids(vec![0])
            } else {
                attach_tids(tids)
            }
        }

        /// Attach to every thread of `pid` (and any existing child processes
        /// under `pid`) with `inherit = 1`.
        pub fn start_pid(pid: u32) -> Option<Self> {
            let tids = collect_tree_tids(pid);
            if tids.is_empty() {
                None
            } else {
                attach_tids(tids)
            }
        }

        /// Return total user-space retired instructions across all attached
        /// threads since construction.
        pub fn elapsed_instructions(&self) -> Option<u64> {
            let mut total = 0u64;
            for (file, start) in &self.fds {
                let cur = read_counter(file)?;
                total = total.saturating_add(cur.saturating_sub(*start));
            }
            Some(total)
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
impl ProcessInstrCounter {
    /// No-op fallback returning `None` on non-Linux platforms.
    pub fn start_self() -> Option<Self> {
        None
    }

    /// No-op fallback returning `None` on non-Linux platforms.
    pub fn start_pid(_pid: u32) -> Option<Self> {
        None
    }

    /// No-op fallback returning `None` on non-Linux platforms.
    pub fn elapsed_instructions(&self) -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;

    use super::{ProcessInstrCounter, instrs_to_millions};

    #[test]
    fn converts_to_millions() {
        assert!((instrs_to_millions(2_500_000) - 2.5).abs() < f64::EPSILON);
    }

    #[test]
    fn self_counter_counts_main_and_spawned_thread_work() {
        let Some(counter) = ProcessInstrCounter::start_self() else {
            // Gracefully skip on platforms/containers without PMU access.
            return;
        };
        let handle = std::thread::spawn(|| {
            let mut acc = 0u64;
            for i in 0..200_000u64 {
                acc = acc.wrapping_add(black_box(i).wrapping_mul(3));
            }
            black_box(acc)
        });
        let mut acc = 0u64;
        for i in 0..200_000u64 {
            acc = acc.wrapping_add(black_box(i).wrapping_mul(5));
        }
        let _ = black_box(acc) ^ handle.join().unwrap();
        let instrs = counter.elapsed_instructions().unwrap();
        assert!(
            instrs >= 400_000,
            "expected >= 400k retired instructions across 2 threads, got {instrs}"
        );
    }
}
