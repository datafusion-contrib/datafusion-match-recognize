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

"""Focused tests for release package inventory, licenses, SemVer, and tracked-file policy."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from modules import (
    github_workflow_pins,
    release_ci_status,
    rust_license_policy,
    rust_package_contents,
    tracked_file_policy,
    workspace_packages,
)


def package(name: str = "example", version: str = "0.55.0") -> dict:
    return {"name": name, "version": version, "publish": None, "dependencies": []}


def ci_run(number: int = 1, **overrides) -> dict:
    return {
        "id": number,
        "run_number": number,
        "head_sha": "release-sha",
        "event": "push",
        "status": "completed",
        "conclusion": "success",
        "html_url": f"https://github.com/example/project/actions/runs/{number}",
        **overrides,
    }


class ReleaseTest(unittest.TestCase):
    def test_ci_prerequisite_selects_exact_commit_and_ordinary_workflow_events(self):
        success = ci_run(2, event="workflow_dispatch")
        runs = [
            ci_run(1, conclusion="failure"), success,
            ci_run(3, event="pull_request"),
            ci_run(4, head_sha="different-commit"),
        ]
        self.assertIs(
            release_ci_status.successful_ci_run(runs, "release-sha"), success
        )
        for excluded in [[], runs[2:], [ci_run(event="schedule")]]:
            with self.subTest(runs=excluded):
                with self.assertRaisesRegex(ValueError, "No ordinary CI run"):
                    release_ci_status.successful_ci_run(excluded, "release-sha")

    def test_ci_prerequisite_rejects_newer_failed_or_unfinished_run(self):
        for status, conclusion in [
            ("completed", "failure"), ("completed", "cancelled"),
            ("in_progress", None), ("queued", None),
        ]:
            with self.subTest(status=status, conclusion=conclusion):
                with self.assertRaisesRegex(ValueError, "CI #2.*release-sha"):
                    release_ci_status.successful_ci_run(
                        [ci_run(), ci_run(2, status=status, conclusion=conclusion)],
                        "release-sha",
                    )

    def test_ci_prerequisite_requires_actual_build_successes_including_reruns(self):
        jobs = [
            {"name": name, "run_attempt": 1, "conclusion": "success"}
            for name in release_ci_status.REQUIRED_JOBS
        ]
        newer = {"name": jobs[1]["name"], "run_attempt": 2, "conclusion": "success"}
        release_ci_status.require_successful_jobs(
            jobs + [newer], "release-sha", "run-url"
        )
        for incomplete in [
            jobs[1:],
            jobs + [{**newer, "conclusion": "skipped"}],
            jobs + [{**newer, "conclusion": "failure"}],
        ]:
            with self.subTest(jobs=incomplete):
                with self.assertRaisesRegex(ValueError, "workflow_dispatch.*exact commit"):
                    release_ci_status.require_successful_jobs(
                        incomplete, "release-sha", "run-url"
                    )

    @mock.patch.object(release_ci_status.subprocess, "run")
    def test_ci_prerequisite_reads_paginated_api_and_writes_summary(self, run):
        runs = [ci_run(head_sha="other-commit"), ci_run(2)]
        jobs = [
            {"name": name, "run_attempt": 1, "conclusion": "success"}
            for name in release_ci_status.REQUIRED_JOBS
        ]
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, records)))
            for records in [runs, jobs]
        ]
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.md"
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}):
                with mock.patch.object(sys, "argv", ["gate", "owner/project", "release-sha"]):
                    with mock.patch.object(sys, "stdout", io.StringIO()) as output:
                        self.assertEqual(release_ci_status.main(), 0)
            expected = (
                "Ordinary CI [#2](https://github.com/example/project/actions/runs/2) "
                "passed for release commit `release-sha`.\n"
            )
            self.assertEqual(summary.read_text(), expected)
            self.assertEqual(output.getvalue(), expected)
        self.assertEqual(
            "\n".join(shlex.join(call.args[0]) for call in run.call_args_list),
            "gh api --method GET --paginate repos/owner/project/actions/workflows/ci.yml/runs "
            "-f per_page=100 --jq '.workflow_runs[] | @json' -f head_sha=release-sha\n"
            "gh api --method GET --paginate repos/owner/project/actions/runs/2/jobs "
            "-f per_page=100 --jq '.jobs[] | @json' -f filter=all",
        )

    @mock.patch.object(release_ci_status.subprocess, "run")
    def test_ci_prerequisite_fails_when_api_cannot_verify_status(self, run):
        run.side_effect = subprocess.CalledProcessError(
            1, ["gh", "api"], stderr="HTTP 403: actions read permission required"
        )
        with mock.patch.object(sys, "argv", ["gate", "owner/project", "release-sha"]):
            with mock.patch.object(sys, "stderr", io.StringIO()) as error:
                self.assertEqual(release_ci_status.main(), 1)
        self.assertEqual(
            error.getvalue(),
            "Cannot verify ordinary CI: HTTP 403: actions read permission required\n",
        )
        run.assert_called_once()

    @mock.patch.object(workspace_packages.subprocess, "run")
    @mock.patch("urllib.request.urlopen")
    def test_valid_registry_crate_runs_semver_check(self, urlopen, run):
        urlopen.return_value = io.BytesIO(
            json.dumps(
                {
                    "crate": {"id": "example"},
                    "versions": [{"num": "0.55.0", "yanked": False}],
                }
            ).encode()
        )

        workspace_packages.semver_check([package(version="0.55.1")], ["--verbose"])

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), workspace_packages.USER_AGENT)
        urlopen.assert_called_once_with(
            request, timeout=workspace_packages.CRATES_IO_TIMEOUT_SECONDS
        )
        run.assert_called_once_with(
            [
                "cargo",
                "semver-checks",
                "--package",
                "example",
                "--all-features",
                "--verbose",
            ],
            check=True,
        )

    @mock.patch.object(workspace_packages.subprocess, "run")
    @mock.patch("urllib.request.urlopen")
    def test_registry_without_lower_or_equal_baseline_skips_semver_check(
        self, urlopen, run
    ):
        for versions in [
            [{"num": "0.56.0", "yanked": False}],
            [{"num": "0.55.0", "yanked": True}],
            [{"num": "0.55.0-rc.1", "yanked": False}],
        ]:
            with self.subTest(versions=versions):
                urlopen.return_value = io.BytesIO(
                    json.dumps(
                        {"crate": {"id": "example"}, "versions": versions}
                    ).encode()
                )
                workspace_packages.semver_check([package(version="0.55.0")], [])
                run.assert_not_called()

    @mock.patch.object(workspace_packages.subprocess, "run")
    @mock.patch("urllib.request.urlopen")
    def test_registry_404_skips_unpublished_crate(self, urlopen, run):
        urlopen.side_effect = urllib.error.HTTPError(
            "https://crates.io/api/v1/crates/example", 404, "missing", {}, None
        )

        workspace_packages.semver_check([package()], [])

        run.assert_not_called()

    @mock.patch("urllib.request.urlopen")
    def test_other_registry_http_error_fails(self, urlopen):
        urlopen.side_effect = urllib.error.HTTPError(
            "https://crates.io/api/v1/crates/example", 503, "unavailable", {}, None
        )

        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            workspace_packages.has_semver_baseline("example", "0.55.0")

    @mock.patch("urllib.request.urlopen")
    def test_malformed_registry_response_fails(self, urlopen):
        urlopen.return_value = io.BytesIO(
            json.dumps({"crate": {"id": "other"}, "versions": []}).encode()
        )

        with self.assertRaisesRegex(RuntimeError, "malformed metadata"):
            workspace_packages.has_semver_baseline("example", "0.55.0")

    def test_publication_selection_keeps_only_publishable_workspace_members(self):
        entries = [("z", None), ("a", ["registry"]), ("private", []), ("dep", None)]
        packages = [
            {"id": name, "name": name, "publish": publish}
            for name, publish in entries
        ]
        data = {"workspace_members": ["z", "a", "private"], "packages": packages}
        members = workspace_packages.workspace_packages(data)
        self.assertEqual(workspace_packages.publishable_names(members), ["a", "z"])
        self.assertEqual(workspace_packages.publishable([]), [])

    def test_empty_publishable_inventory_fails(self):
        with self.assertRaisesRegex(SystemExit, "inventory is empty"):
            workspace_packages.publishable_names([])

    def test_packaged_example_requires_unpacked_packages(self):
        facade = {
            **package("datafusion-match-recognize"),
            "id": "facade",
            "version": "55.0.0",
        }
        data = {
            "target_directory": "/missing",
            "workspace_members": ["facade"],
            "packages": [facade],
        }
        with mock.patch.object(Path, "is_file", return_value=False):
            with mock.patch.object(workspace_packages.subprocess, "run") as run:
                with self.assertRaisesRegex(SystemExit, "publication dry run first"):
                    workspace_packages.packaged_example(data)
                run.assert_not_called()

    def test_packaged_examples_run_with_facade_defaults(self):
        facade = {
            **package("datafusion-match-recognize"),
            "id": "facade",
            "version": "55.0.0",
        }
        data = {
            "target_directory": "/packaged",
            "workspace_members": ["facade"],
            "packages": [facade],
        }
        with mock.patch.object(Path, "is_file", return_value=True):
            with mock.patch.object(workspace_packages.subprocess, "run") as run:
                workspace_packages.packaged_example(data)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(
            [command[-2:] for command in commands],
            [["--example", "quickstart"], ["--example", "running_count"]],
        )
        for command in commands:
            self.assertNotIn("--no-default-features", command)
            self.assertNotIn("--features", command)
            self.assertIn("--manifest-path", command)
            self.assertTrue(any("patch.crates-io.datafusion-match-recognize.path=" in arg
                                for arg in command))

    def test_package_inventory_rejects_omitted_sources_and_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = ["src/optimizer/projection_pushdown.rs", "examples/running_count.rs"]
            for relative in sources:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("// package source\n")
            facade = {
                **package("datafusion-match-recognize"),
                "id": "facade",
                "manifest_path": str(root / "Cargo.toml"),
                "targets": [{"kind": ["example"], "src_path": str(root / sources[1])}],
            }
            data = {"workspace_members": ["facade"], "packages": [facade]}
            with mock.patch.object(rust_package_contents, "cargo_metadata", return_value=data):
                with mock.patch.object(rust_package_contents, "package_file_list") as file_list:
                    file_list.return_value = {"LICENSE", "NOTICE"}
                    stderr = io.StringIO()
                    with mock.patch.object(sys, "argv", ["rust_package_contents.py"]):
                        with mock.patch.object(sys, "stderr", stderr):
                            self.assertEqual(rust_package_contents.main(), 1)
                        for source in sources:
                            self.assertIn(source, stderr.getvalue())
                        file_list.return_value.update(sources)
                        with mock.patch.object(sys, "stdout", io.StringIO()):
                            self.assertEqual(rust_package_contents.main(), 0)

    def test_workflow_permissions_are_read_only(self):
        for permissions, valid in [
            ("permissions:\n  contents: read\n", True),
            ("permissions:\n  contents: read\n  actions: read\n", True),
            ("permissions: write-all\n", False),
            ("permissions:\n  contents: read\n  actions: write\n", False),
            ("permissions: {contents: write}\n", False),
        ]:
            with self.subTest(permissions=permissions):
                with mock.patch.object(Path, "read_text", return_value=permissions):
                    errors = github_workflow_pins.validate_workflow(Path("workflow.yml"))
                self.assertEqual(not errors, valid)

    def test_workflow_oidc_write_permission_is_scoped_to_release_publish_job(self):
        cases = [
            (
                "release.yml",
                "permissions:\n  contents: read\njobs:\n  publish:\n    permissions:\n      contents: read\n      id-token: write\n",
                True,
            ),
            (
                "release.yml",
                "permissions:\n  contents: read\n  id-token: write\njobs:\n  publish:\n    runs-on: ubuntu-24.04\n",
                False,
            ),
            (
                "release.yml",
                "permissions:\n  contents: read\njobs:\n  release-candidate:\n    permissions:\n      contents: read\n      id-token: write\n",
                False,
            ),
            (
                "release.yml",
                "permissions:\n  contents: read\njobs:\n  publish:\n    permissions:\n      contents: write\n      id-token: write\n",
                False,
            ),
            (
                "ci.yml",
                "permissions:\n  contents: read\njobs:\n  publish:\n    permissions:\n      contents: read\n      id-token: write\n",
                False,
            ),
        ]
        for filename, content, valid in cases:
            with self.subTest(filename=filename, content=content):
                with mock.patch.object(Path, "read_text", return_value=content):
                    errors = github_workflow_pins.validate_workflow(Path(filename))
                self.assertEqual(not errors, valid)

    def test_composite_action_pins_require_full_commit_shas(self):
        cases = [
            (
                "runs:\n  using: composite\n  steps:\n    - uses: owner/repo@0123456789abcdef0123456789abcdef01234567\n    - uses: ./.github/actions/helper\n",
                True,
            ),
            (
                "runs:\n  using: composite\n  steps:\n    - uses: owner/repo@v1\n",
                False,
            ),
            (
                "runs:\n  using: composite\n  steps:\n    - uses: owner/repo\n",
                False,
            ),
        ]
        for content, valid in cases:
            with self.subTest(content=content):
                with mock.patch.object(Path, "read_text", return_value=content):
                    errors = github_workflow_pins.validate_action(
                        Path(".github/actions/sample/action.yml")
                    )
                self.assertEqual(not errors, valid)


class LicensePolicyTest(unittest.TestCase):
    @staticmethod
    def dep(license_expr: str | None, package_id: str = "dep") -> dict:
        return {
            "id": package_id,
            "name": "example",
            "version": "1.0.0",
            "license": license_expr,
        }

    def test_spdx_boolean_expressions_and_precedence(self):
        for expr in [
            "MIT OR Apache-2.0 OR LGPL-2.1-or-later",
            "Apache-2.0 WITH LLVM-exception",
            "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
            "MIT/Apache-2.0",
            "Apache-2.0 / MIT",
            "(Apache-2.0 OR MIT) AND BSD-3-Clause",
            "(MIT OR Apache-2.0) AND (LGPL-2.1-or-later OR BSD-3-Clause)",
            "MIT OR Apache-2.0 AND LGPL-2.1-or-later",
        ]:
            with self.subTest(expr=expr):
                self.assertTrue(rust_license_policy.evaluate_license_expression(expr))
                self.assertEqual(
                    rust_license_policy.validate_package(self.dep(expr), set()), []
                )

        for expr in [
            "LGPL-2.1-or-later",
            "MIT AND LGPL-2.1-or-later",
            "LLVM-exception",
            "MIT WITH LLVM-exception",
            "(MIT OR Apache-2.0) AND LGPL-2.1-or-later",
            "(MIT OR Apache-2.0) AND (LGPL-2.1-or-later OR GPL-3.0-only)",
            "LGPL-2.1-or-later OR MIT AND GPL-3.0-only",
        ]:
            with self.subTest(expr=expr):
                self.assertFalse(rust_license_policy.evaluate_license_expression(expr))
                issues = rust_license_policy.validate_package(self.dep(expr), set())
                self.assertEqual(len(issues), 1)
                self.assertIn("not satisfied", issues[0].message)

    def test_empty_and_malformed_spdx_expressions_are_rejected(self):
        for missing in [None, "", "   "]:
            with self.subTest(missing=missing):
                issues = rust_license_policy.validate_package(self.dep(missing), set())
                self.assertEqual(len(issues), 1)
                self.assertEqual(issues[0].message, "missing license metadata")

        for malformed in [
            "",
            "   ",
            "OR",
            "AND",
            "WITH",
            "()",
            "(MIT",
            "MIT)",
            "MIT OR",
            "OR MIT",
            "MIT AND",
            "MIT Apache-2.0",
            "MIT OR (((",
            "GPL-3.0-only AND (((",
            "Apache-2.0 WITH",
            "(Apache-2.0) WITH LLVM-exception",
            "Apache-2.0 WITH LLVM-exception+",
            "Apache-2.0 WITH LLVM-exception WITH Extra",
            "MIT//Apache-2.0",
            "MIT & Apache-2.0",
            "MIT or Apache-2.0",
        ]:
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    rust_license_policy.evaluate_license_expression(malformed)
                if malformed.strip():
                    issues = rust_license_policy.validate_package(
                        self.dep(malformed), set()
                    )
                    self.assertEqual(len(issues), 1)
                    self.assertIn("malformed", issues[0].message)

    def test_workspace_members_require_apache_2_license(self):
        self.assertEqual(
            rust_license_policy.validate_package(self.dep("Apache-2.0", "ws"), {"ws"}),
            [],
        )
        issues = rust_license_policy.validate_package(self.dep("MIT", "ws"), {"ws"})
        self.assertEqual(len(issues), 1)
        self.assertIn("expected 'Apache-2.0'", issues[0].message)


class FilePolicyTest(unittest.TestCase):
    def test_size_boundary_and_forbidden_suffixes(self):
        with mock.patch.object(tracked_file_policy, "ALLOWLIST", {}):
            for size, invalid in [(1_048_576, False), (1_048_577, True)]:
                with self.subTest(size=size):
                    self.assertEqual(
                        bool(tracked_file_policy.validate([("file.bin", size)])), invalid
                    )
            for suffix in ["tar", "tgz", "gz", "zip", "7z", "xz", "zst", "bz2", "PARQUET", "PDF"]:
                path = f"test file.{suffix}"
                with self.subTest(path=path):
                    self.assertTrue(tracked_file_policy.validate([(path, 1)]))

    def test_allowlist_is_exact_and_cannot_be_stale(self):
        with mock.patch.object(
            tracked_file_policy, "ALLOWLIST", {"vendor/asset.gz": "test file"}
        ):
            self.assertEqual(
                tracked_file_policy.validate([("vendor/asset.gz", 2_000_000)]), []
            )
            self.assertTrue(tracked_file_policy.validate([("other/asset.gz", 1)]))
            self.assertIn("stale allowlist entry", tracked_file_policy.validate([])[0])


class FilePolicyIndexTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def repo(self):
        repo = Path(self.temp.name) / "repo"
        self.git(repo.parent, "init", "--quiet", "--initial-branch=main", str(repo))
        return repo

    def git(self, repo, *args, input=None):
        return subprocess.run(
            [
                "git", "-C", str(repo), "-c", "user.name=guard-test",
                "-c", "user.email=guard@example.invalid", "-c", "commit.gpgsign=false",
                "-c", f"core.hooksPath={self.temp.name}/hooks", *args,
            ],
            input=input,
            text=True,
            check=True,
            capture_output=True,
        ).stdout.strip()

    def commit_file(self, repo, path, content="synthetic guard test file"):
        file = repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)
        self.git(repo, "add", "--", path)
        self.git(repo, "commit", "--quiet", "-m", "test file")

    def test_index_and_worktree_sizes_both_apply(self):
        repo = self.repo()
        self.commit_file(repo, "file.bin", "123456789")
        file = repo / "file.bin"
        for content, expected in [("x", 9), ("123456789012", 12)]:
            file.write_text(content)
            self.assertEqual(
                tracked_file_policy.tracked_entries(repo), [("file.bin", expected)]
            )
        file.unlink()
        self.assertEqual(tracked_file_policy.tracked_entries(repo), [("file.bin", 9)])
        file.write_text("large worktree test file")
        self.git(repo, "rm", "--cached", "--force", "file.bin")
        self.assertEqual(tracked_file_policy.tracked_entries(repo), [])

    def test_symlink_target_is_not_followed(self):
        repo = self.repo()
        outside = Path(self.temp.name) / "outside"
        outside.write_text("x" * 1_000)
        (repo / "link").symlink_to(outside)
        self.git(repo, "add", "link")
        self.assertEqual(
            tracked_file_policy.tracked_entries(repo), [("link", len(str(outside).encode()))]
        )

    def test_symlinked_parent_is_rejected(self):
        repo = self.repo()
        self.commit_file(repo, "parent/file.bin")
        (repo / "parent/file.bin").unlink()
        (repo / "parent").rmdir()
        outside = Path(self.temp.name) / "outside"
        outside.mkdir()
        (repo / "parent").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "parent is not a directory"):
            tracked_file_policy.tracked_entries(repo)

    def test_unmerged_index_is_rejected(self):
        repo = self.repo()
        oid = self.git(repo, "hash-object", "-w", "--stdin", input="synthetic test file")
        self.git(repo, "update-index", "--index-info", input=f"100644 {oid} 1\tconflict.txt\n")
        with self.assertRaisesRegex(RuntimeError, "unmerged index entry"):
            tracked_file_policy.tracked_entries(repo)


if __name__ == "__main__":
    unittest.main()
