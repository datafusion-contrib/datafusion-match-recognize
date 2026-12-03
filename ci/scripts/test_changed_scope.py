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

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from changed_scope import main, scope


class ScopeTest(unittest.TestCase):
    def test_documentation_and_unknown_changes(self):
        for paths, expected in [
            (["README.md", "docs/sql/reference.md", "docs/guide/Makefile"], (False, False)),
            (["docs/workflows/benchmarking.md", "docs/guide/test_build.py"], (False, False)),
            (["docs/guide/pyproject.toml"], (False, False)),
            (["docs/sql/example.sql"], (True, False)),
            (["match-recognize/src/lib.rs"], (True, True)),
            (["Cargo.lock"], (True, True)),
            (["ci/external-adopter-smoke/Cargo.toml.in"], (True, False)),
            (["match-recognize/README.md"], (True, False)),
            (["test_files/new.slt"], (True, False)),
            (["ci/scripts/new_check.py"], (True, False)),
            (["new-unknown-format"], (True, False)),
            # Release / extended / Python-policy tooling validated by Code Quality skips Rust jobs.
            ([".github/workflows/release.yml", ".github/workflows/extended.yml"], (False, False)),
            ([".github/dependabot.yml", "ci/README.md", "ci/scripts/README.md"], (False, False)),
            (["ci/scripts/modules/workspace_packages.py", "ci/scripts/test_release.py"], (False, False)),
            (["ci/scripts/modules/github_workflow_pins.py", "ci/scripts/docs_lint.py"], (False, False)),
            (["ci/scripts/setup_duckdb.sh", "ci/trino-artifacts-484.sha256"], (False, False)),
            # Shared Rust build actions, tool pins, and ci.yml must trigger both Rust and MSRV.
            ([".github/actions/rust-build-env/action.yml"], (True, True)),
            (["ci/tool-versions.env"], (True, True)),
            ([".github/workflows/ci.yml"], (True, True)),
            (["ci/scripts/changed_scope.py"], (True, False)),
            (["ci/scripts/external_quickstart_smoke.sh"], (True, False)),
            (["ci/scripts/free_disk_space.sh"], (True, False)),
        ]:
            with self.subTest(paths=paths):
                self.assertEqual(scope(paths), expected)

    def test_manual_and_missing_history_run_all_gates_but_docs_diff_does_not(self):
        for event_name, payload, returncode, stdout, expected in [
            ("workflow_dispatch", {"before": "base-sha"}, 0, "README.md\n", "true"),
            ("push", {"before": "base-sha"}, 128, "README.md\n", "true"),
            ("push", {"before": "base-sha", "forced": True}, 0, "README.md\n", "true"),
            ("push", {"before": "base-sha", "forced": True}, 0, "", "true"),
            ("push", {"before": "base-sha"}, 0, "", "true"),
            ("push", {"before": "base-sha"}, 0, "README.md\n", "false"),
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
                    self.assertEqual(output_path.read_text(),
                                     f"rust={expected}\nmsrv={expected}\n")


if __name__ == "__main__":
    unittest.main()
