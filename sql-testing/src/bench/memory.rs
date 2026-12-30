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

//! Parsed CLI memory limit building a shared DataFusion [`MemoryPool`].

use std::fmt::{self, Display};
use std::str::FromStr;
use std::sync::Arc;

use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
};

/// Memory reservation budget shared across DataFusion sessions in a CLI command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CliMemoryLimit(Option<usize>);

impl Default for CliMemoryLimit {
    fn default() -> Self {
        Self(Some(4usize.saturating_mul(1 << 30)))
    }
}

impl Display for CliMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(bytes) if bytes.is_multiple_of(1 << 30) => {
                write!(f, "{}GiB", bytes >> 30)
            }
            Some(bytes) if bytes.is_multiple_of(1 << 20) => {
                write!(f, "{}MiB", bytes >> 20)
            }
            Some(bytes) if bytes.is_multiple_of(1 << 10) => {
                write!(f, "{}KiB", bytes >> 10)
            }
            Some(bytes) => write!(f, "{bytes}"),
            None => f.write_str("unbounded"),
        }
    }
}

impl FromStr for CliMemoryLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("unbounded") {
            return Ok(Self(None));
        }
        let invalid = || {
            format!(
                "expected a positive byte count, KiB/MiB/GiB, or unbounded; got '{value}'"
            )
        };
        let (count, unit) = value.split_at(
            value
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(value.len()),
        );
        let multiplier = match unit.to_ascii_lowercase().as_str() {
            "" | "b" => 1,
            "k" | "kib" => 1 << 10,
            "m" | "mib" => 1 << 20,
            "g" | "gib" => 1 << 30,
            _ => return Err(invalid()),
        };
        let bytes = count
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_mul(multiplier))
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        Ok(Self(Some(bytes)))
    }
}

impl CliMemoryLimit {
    /// Construct a finite budget from `bytes`, or `None` for unbounded.
    pub const fn from_bytes(bytes: Option<usize>) -> Self {
        Self(bytes)
    }

    /// Return the configured byte cap, or `None` when unbounded.
    pub const fn as_bytes(self) -> Option<usize> {
        self.0
    }

    /// Build a DataFusion [`MemoryPool`] enforcing this limit.
    pub fn create_pool(self) -> Arc<dyn MemoryPool> {
        match self.0 {
            Some(bytes) => Arc::new(GreedyMemoryPool::new(bytes)),
            None => Arc::new(UnboundedMemoryPool::default()),
        }
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::MemoryLimit;

    use super::*;

    #[test]
    fn parses_memory_limits_without_rounding_or_overflow() {
        assert!(matches!(
            CliMemoryLimit::default().create_pool().memory_limit(),
            MemoryLimit::Finite(bytes) if bytes == 4usize.saturating_mul(1 << 30)
        ));
        for (input, bytes) in [
            ("1", 1),
            ("8B", 8),
            ("2k", 2048),
            ("2KiB", 2048),
            ("3M", 3 << 20),
            ("2mIb", 2 << 20),
            ("1G", 1 << 30),
        ] {
            let limit = input.parse::<CliMemoryLimit>().unwrap();
            assert_eq!(limit.as_bytes(), Some(bytes), "{input}");
            assert_eq!(limit.to_string().parse::<CliMemoryLimit>().unwrap(), limit);
        }
        for input in [
            "",
            "0",
            "-2",
            "0KiB",
            "1.5GiB",
            "1foo",
            "9999999999999999999GiB",
        ] {
            assert!(input.parse::<CliMemoryLimit>().is_err(), "{input}");
        }
        let unbounded = "unbounded".parse::<CliMemoryLimit>().unwrap();
        assert!(matches!(
            unbounded.create_pool().memory_limit(),
            MemoryLimit::Infinite
        ));
    }
}
