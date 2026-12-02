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

//! Test-suite path classification shared by discovery, dataset inference,
//! SQL derivation, and contributor commands.

use crate::tpc_data::{TpcDataset, path_uses_tpcds, path_uses_tpch};
use std::path::Path;

/// Top-level suite family under `test_files/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestSuiteKind {
    /// DataFusion execution SQL tests (`execution/`).
    Execution,
    /// DataFusion plan tests (`explain/`).
    Explain,
    /// SQL parser / AST source snapshots (`source_snapshots/`).
    SourceSnapshot,
    /// Multi-engine benchmark corpus (`benchmarks/`).
    Benchmark,
    /// Cross-engine compatibility execution, plan, and benchmark suites (`compatibility/`).
    Compatibility,
    /// Other test files (such as ad-hoc paths).
    Other,
}

impl TestSuiteKind {
    /// Classify a path relative to `test_files/`.
    pub fn classify(relative_path: &Path) -> Self {
        if relative_path.starts_with("benchmarks") {
            Self::Benchmark
        } else if relative_path.starts_with("compatibility") {
            Self::Compatibility
        } else if relative_path.starts_with("execution") {
            Self::Execution
        } else if relative_path.starts_with("explain") {
            Self::Explain
        } else if relative_path.starts_with("source_snapshots") {
            Self::SourceSnapshot
        } else {
            Self::Other
        }
    }

    /// True when `cargo sqltest --complete` validates this suite against the Trino reference engine.
    pub fn uses_trino_golden_oracle(self) -> bool {
        matches!(self, Self::Compatibility | Self::Benchmark)
    }

    /// True when this suite belongs to DataFusion execution tests.
    pub fn is_execution(self) -> bool {
        self == Self::Execution
    }

    /// True when DataFusion and Substrait runners compare numeric columns in
    /// this suite without rounding tolerance by default.
    ///
    /// DataFusion-owned `execution/` suites assert exact DataFusion results,
    /// whereas cross-engine `compatibility/` and `benchmarks/` suites apply
    /// authored-scale tolerance unless `--exact-numerics` is passed.
    pub fn requires_exact_numerics(self) -> bool {
        self == Self::Execution
    }

    /// Default TPC dataset inferred from a test's directory path.
    pub fn default_tpc_dataset(relative_path: &Path) -> Option<TpcDataset> {
        if path_uses_tpcds(relative_path) {
            Some(TpcDataset::Tpcds)
        } else if path_uses_tpch(relative_path)
            || matches!(
                Self::classify(relative_path),
                Self::Benchmark | Self::Compatibility
            )
        {
            Some(TpcDataset::Tpch)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_test_suite_kind_golden_oracle_and_dataset() {
        for (path, kind, trino_oracle, execution, exact_numerics, dataset) in [
            (
                "compatibility/explain/tpcds/a.slt",
                TestSuiteKind::Compatibility,
                true,
                false,
                false,
                Some(TpcDataset::Tpcds),
            ),
            (
                "compatibility/benchmarks/shipment_budget.slt",
                TestSuiteKind::Compatibility,
                true,
                false,
                false,
                Some(TpcDataset::Tpch),
            ),
            (
                "benchmarks/core/c01_double_bottom_w_shape.slt.part",
                TestSuiteKind::Benchmark,
                true,
                false,
                false,
                Some(TpcDataset::Tpch),
            ),
            (
                "benchmarks/tpcds/benchmark_shard_01.slt",
                TestSuiteKind::Benchmark,
                true,
                false,
                false,
                Some(TpcDataset::Tpcds),
            ),
            (
                "execution/synthetic/a.slt",
                TestSuiteKind::Execution,
                false,
                true,
                true,
                None,
            ),
            (
                "execution/tpch/a.slt",
                TestSuiteKind::Execution,
                false,
                true,
                true,
                Some(TpcDataset::Tpch),
            ),
            (
                "execution/tpcds/a.slt",
                TestSuiteKind::Execution,
                false,
                true,
                true,
                Some(TpcDataset::Tpcds),
            ),
            (
                "explain/synthetic/a.slt",
                TestSuiteKind::Explain,
                false,
                false,
                false,
                None,
            ),
            (
                "source_snapshots/smoke/a.srt",
                TestSuiteKind::SourceSnapshot,
                false,
                false,
                false,
                None,
            ),
            (
                "adhoc/a.slt",
                TestSuiteKind::Other,
                false,
                false,
                false,
                None,
            ),
        ] {
            let relative = Path::new(path);
            let actual = TestSuiteKind::classify(relative);
            assert_eq!(
                (
                    actual,
                    actual.uses_trino_golden_oracle(),
                    actual.is_execution(),
                    actual.requires_exact_numerics(),
                    TestSuiteKind::default_tpc_dataset(relative),
                ),
                (kind, trino_oracle, execution, exact_numerics, dataset),
                "{path}"
            );
        }
    }
}
