#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

"""Focused checks for job scope, phase outcomes, and reported test totals."""

import json
from pathlib import Path
import tempfile
import textwrap
import unittest

from job_summary import render_summary, test_totals


class JobSummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "rust-test"\n')

    def test_failed_and_skipped_phases_keep_scope_and_diagnostics_visible(self):
        summary = render_summary({
            "CI_TITLE": "Match-aware tests",
            "CI_JOB_STATUS": "failure",
            "CI_SCOPE": "Shared and match-aware SQL; full TPC-DS runs separately.",
            "CI_STEPS_JSON": json.dumps({
                "workspace": {"outcome": "failure"},
                "clippy": {"outcome": "skipped"},
            }),
            "CI_LOG_DIR": ".",
            "CI_ARTIFACT": "match-aware-diagnostics",
            "GITHUB_SHA": "0123456789abcdef",
        }, root=self.root)
        self.assertEqual(summary, textwrap.dedent("""\
            ## Match-aware tests: failure
            Commit `0123456789ab` · Repository pin: Rust `rust-test`
            Scope: Shared and match-aware SQL; full TPC-DS runs separately.

            | Phase | Outcome |
            | --- | --- |
            | workspace | failure |
            | clippy | skipped |

            - Failed phases: workspace.
            - Diagnostics, when produced: `match-aware-diagnostics`.
        """))

    def test_totals_sum_only_reported_rust_and_sql_results(self):
        (self.root / "workspace.log").write_text(
            "test result: ok. 7 passed; 0 failed; 2 ignored; 0 measured\n"
            "test result: \x1b[31mFAILED\x1b[0m. 2 passed; 1 failed; 0 ignored;\n"
            "Unrelated output mentioning 100 tests\n"
        )
        (self.root / "oracle.log").write_text(
            "Completed 9 tests across 2 files in 1 second\n"
        )
        (self.root / "source.log").write_text(
            "[sqltests] Running 1 source snapshot test file(s)\n"
            "Completed 1 test across 1 file in 1 second\n"
        )
        self.assertEqual(test_totals(self.root), ([9, 1, 2], [10, 3]))
        summary = render_summary({
            "CI_LOG_DIR": str(self.root),
            "CI_JOB_STATUS": "success",
            "GITHUB_SHA": "release-sha",
        }, root=self.root)
        self.assertEqual(summary, textwrap.dedent("""\
            ## CI: success
            Commit `release-sha` · Repository pin: Rust `rust-test`
            Scope: See the selected workflow steps.

            - Reported Rust test totals: 9 passed, 1 failed, 2 ignored.
            - Reported SQL test file totals: 10 checks across 3 files.
        """))

    def test_totals_accumulate_nextest_and_doctest_results(self):
        (self.root / "nextest-workspace.log").write_text(
            "     \x1b[1;32mSummary\x1b[0m [  12.345s] 1850 tests run: "
            "\x1b[1;32m1845 passed\x1b[0m, \x1b[1;33m5 skipped\x1b[0m\n"
        )
        (self.root / "nextest-e2e.log").write_text(
            "     Summary [   8.901s] 600 tests run: 598 passed (1 flaky), 1 failed, 2 skipped\n"
        )
        (self.root / "doctests.log").write_text(
            "test result: ok. 14 passed; 0 failed; 1 ignored; 0 measured\n"
        )
        self.assertEqual(test_totals(self.root), ([2457, 1, 8], [0, 0]))

    def test_totals_capture_partial_nextest_summary(self):
        (self.root / "nextest-cancelled.log").write_text(
            "     Summary [   3.210s] 42/600 tests run: 40 passed, 2 failed, 1 skipped\n"
        )
        self.assertEqual(test_totals(self.root), ([40, 2, 1], [0, 0]))


if __name__ == "__main__":
    unittest.main()
