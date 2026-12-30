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

"""Scope decisions must not silently omit Rust or SQL changes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from changed_scope import ScopeDecision, main, scope


class ScopeTest(unittest.TestCase):
    def test_scope_categories_and_composition(self):
        none = ScopeDecision.none()
        full = ScopeDecision.full()
        full_no_msrv = ScopeDecision(True, True, True, True, False)
        sql_only = ScopeDecision(True, True, False, False, False)
        adopters_only = ScopeDecision(False, False, False, True, False)
        non_publishable = ScopeDecision(True, True, True, False, False)

        for paths, expected in [
            # Docs, Markdown anywhere, metadata/legal, lint configs, and non-CI tooling.
            (["README.md", "docs/sql/reference.md", "match-recognize/README.md"], none),
            (["match-recognize/src/nfa/README.md", ".github/dependabot.yml"], none),
            (["LICENSE", "match-recognize/NOTICE", "rustfmt.toml", "ci/scripts/modules/rust_lint.sh"], none),
            ([".github/workflows/release.yml", "deny.toml", "lychee.toml", "ci/scripts/test_release.py", "ci/trino-artifacts-484.sha256"], none),
            # Granular test / adopter / non-publishable crate scopes.
            (["match-recognize-testing-e2e/test_files/execution/a.slt"], sql_only),
            (["match-recognize-testing-e2e/test_files/source_snapshots/a.srt"], sql_only),
            (["ci/external-adopter-smoke/Cargo.toml.in"], adopters_only),
            (["ci/scripts/external_quickstart_smoke.sh"], adopters_only),
            (["match-recognize-devtools/src/main.rs"], non_publishable),
            (["match-recognize-testing-e2e/test_files/data/sample.csv"], non_publishable),
            (["sql-testing/src/lib.rs"], non_publishable),
            # Publishable crates, shared build/CI infra, and fail-closed unknown paths.
            (["match-recognize/src/lib.rs"], full),
            (["Cargo.lock"], full),
            ([".github/actions/rust-build-env/action.yml"], full),
            ([".github/workflows/ci.yml"], full),
            (["ci/scripts/changed_scope.py"], full),
            (["docs/sql/example.sql"], full_no_msrv),
            (["ci/scripts/new_check.py"], full_no_msrv),
            (["new-unknown-format"], full_no_msrv),
            # Mixed categories combine via OR; empty list fails closed.
            (
                ["match-recognize-testing-e2e/test_files/execution/a.slt", "ci/external-adopter-smoke/library.rs"],
                ScopeDecision(True, True, False, True, False),
            ),
            (["README.md", "match-recognize/src/lib.rs"], full),
            ([], full),
        ]:
            with self.subTest(paths=paths):
                self.assertEqual(scope(paths), expected)

    def test_manual_and_missing_history_run_all_gates_but_docs_diff_does_not(self):
        for event_name, payload, returncode, stdout, expected in [
            ("workflow_dispatch", {"before": "base-sha"}, 0, "README.md\n", ScopeDecision.full()),
            ("push", {"before": "base-sha"}, 128, "README.md\n", ScopeDecision.full()),
            ("push", {"before": "base-sha", "forced": True}, 0, "README.md\n", ScopeDecision.full()),
            ("push", {"before": "base-sha"}, 0, "", ScopeDecision.full()),
            ("push", {"before": "base-sha"}, 0, "README.md\n", ScopeDecision.none()),
            (
                "pull_request",
                {"pull_request": {"base": {"sha": "base-sha"}}},
                0,
                "match-recognize-testing-e2e/test_files/execution/a.slt\n",
                ScopeDecision(True, True, False, False, False),
            ),
        ]:
            with self.subTest(
                event=event_name,
                forced=payload.get("forced", False),
                diff_status=returncode,
                stdout=stdout,
            ):
                with tempfile.TemporaryDirectory() as directory:
                    event_path = Path(directory) / "event.json"
                    event_path.write_text(json.dumps(payload))
                    output_path = Path(directory) / "output"
                    with mock.patch.dict(os.environ, {
                        "GITHUB_EVENT_NAME": event_name,
                        "GITHUB_EVENT_PATH": str(event_path),
                        "GITHUB_OUTPUT": str(output_path),
                    }), mock.patch("changed_scope.subprocess.run", return_value=(
                        subprocess.CompletedProcess([], returncode, stdout)
                    )) as run_mock, mock.patch("builtins.print"):
                        main()
                    if payload.get("forced"):
                        run_mock.assert_not_called()
                    self.assertEqual(output_path.read_text(), expected.to_github_output())


if __name__ == "__main__":
    unittest.main()
