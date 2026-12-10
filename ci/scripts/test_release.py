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

"""Focused tests for release package inventory, SemVer, CI prerequisite, and tracked-file policy."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

from modules import (
    release_ci_status,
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
        self.assertIs(release_ci_status.successful_ci_run(runs, "release-sha"), success)
        for excluded in ([], runs[2:], [ci_run(event="schedule")]):
            with self.subTest(runs=excluded), self.assertRaisesRegex(ValueError, "No ordinary CI run"):
                release_ci_status.successful_ci_run(excluded, "release-sha")

    def test_ci_prerequisite_rejects_newer_failed_or_unfinished_run(self):
        for status, conclusion in (
            ("completed", "failure"), ("completed", "cancelled"),
            ("in_progress", None), ("queued", None),
        ):
            with self.subTest(status=status, conclusion=conclusion), self.assertRaisesRegex(
                ValueError, "CI #2.*release-sha"
            ):
                release_ci_status.successful_ci_run(
                    [ci_run(), ci_run(2, status=status, conclusion=conclusion)], "release-sha"
                )

    def test_ci_prerequisite_requires_all_jobs_and_rejects_partial_scope(self):
        ci_workflow = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
        ci_jobs = {
            line.split(":", 1)[1].strip()
            for line in ci_workflow.read_text().splitlines()
            if line.startswith("    name:")
        }
        self.assertEqual(set(release_ci_status.REQUIRED_JOBS), ci_jobs)
        jobs = [{"name": n, "run_attempt": 1, "conclusion": "success"} for n in release_ci_status.REQUIRED_JOBS]
        newer = {"name": jobs[1]["name"], "run_attempt": 2, "conclusion": "success"}
        recovered = [newer] + [
            {**j, "conclusion": "failure"} if j["name"] == jobs[1]["name"] else j
            for j in jobs
        ]
        release_ci_status.require_successful_jobs(recovered, "release-sha", "run-url")

        partial = [
            {**j, "conclusion": "skipped" if j["name"] in {"Clippy and Documentation", "Standalone Adopters (Core)", "Public API MSRV"} else "success"}
            for j in jobs
        ]
        msrv_skipped = [
            {**j, "conclusion": "skipped" if j["name"] == "Public API MSRV" else "success"}
            for j in jobs
        ]
        for incomplete in (
            jobs[1:],
            jobs + [{**newer, "conclusion": "skipped"}],
            jobs + [{**newer, "conclusion": "failure"}],
            [{**newer, "conclusion": "failure"}] + jobs,
            partial,
            msrv_skipped,
        ):
            with self.subTest(jobs=incomplete), self.assertRaisesRegex(ValueError, "workflow_dispatch.*exact commit"):
                release_ci_status.require_successful_jobs(incomplete, "release-sha", "run-url")

    @mock.patch.object(release_ci_status.subprocess, "run")
    def test_ci_prerequisite_reads_paginated_api_and_writes_summary(self, run):
        runs = [ci_run(head_sha="other-commit"), ci_run(2)]
        jobs = [{"name": n, "run_attempt": 1, "conclusion": "success"} for n in release_ci_status.REQUIRED_JOBS]
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, records)))
            for records in (runs, jobs)
        ]
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.md"
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}), \
                 mock.patch.object(sys, "argv", ["gate", "owner/project", "release-sha"]), \
                 mock.patch.object(sys, "stdout", io.StringIO()) as output:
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
        run.side_effect = subprocess.CalledProcessError(1, ["gh", "api"], stderr="HTTP 403: forbidden")
        with mock.patch.object(sys, "argv", ["gate", "owner/project", "release-sha"]), \
             mock.patch.object(sys, "stderr", io.StringIO()) as error:
            self.assertEqual(release_ci_status.main(), 1)
        self.assertEqual(error.getvalue(), "Cannot verify ordinary CI: HTTP 403: forbidden\n")

    @mock.patch.object(workspace_packages.subprocess, "run")
    @mock.patch("urllib.request.urlopen")
    def test_semver_check_runs_only_with_valid_baseline(self, urlopen, run):
        urlopen.return_value = io.BytesIO(
            json.dumps({"crate": {"id": "example"}, "versions": [{"num": "0.55.0", "yanked": False}]}).encode()
        )
        workspace_packages.semver_check([package(version="0.55.1")], ["--verbose"])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), workspace_packages.USER_AGENT)
        run.assert_called_once_with(
            ["cargo", "semver-checks", "--package", "example", "--all-features", "--verbose"], check=True
        )

        run.reset_mock()
        for versions in (
            [{"num": "0.56.0", "yanked": False}],
            [{"num": "0.55.0", "yanked": True}],
            [{"num": "0.55.0-rc.1", "yanked": False}],
        ):
            urlopen.return_value = io.BytesIO(
                json.dumps({"crate": {"id": "example"}, "versions": versions}).encode()
            )
            workspace_packages.semver_check([package(version="0.55.0")], [])
            run.assert_not_called()

        urlopen.side_effect = urllib.error.HTTPError("https://crates.io/api/v1/crates/example", 404, "missing", {}, None)
        workspace_packages.semver_check([package()], [])
        run.assert_not_called()

    @mock.patch.object(workspace_packages.subprocess, "run")
    @mock.patch("urllib.request.urlopen")
    def test_semver_baseline_respects_prerelease_precedence(self, urlopen, run):
        for current, published, expected_run in (
            ("0.56.0-rc.1", "0.56.0", False),
            ("0.56.0-rc.1", "0.56.0-rc.2", False),
            ("0.56.0-rc.2", "0.56.0-rc.10", False),
            ("0.56.0-rc.1", "0.56.0-rc.1", True),
            ("0.56.0-rc.1", "0.56.0-alpha.1", True),
            ("0.56.0-rc.10", "0.56.0-rc.2", True),
            ("0.56.0-alpha", "0.56.0-1", True),
        ):
            with self.subTest(current=current, published=published):
                run.reset_mock()
                urlopen.return_value = io.BytesIO(
                    json.dumps({
                        "crate": {"id": "example"},
                        "versions": [{"num": published, "yanked": False}],
                    }).encode()
                )
                workspace_packages.semver_check([package(version=current)], [])
                if expected_run:
                    run.assert_called_once()
                else:
                    run.assert_not_called()

        for invalid in ("0.56.0-", "0.56.0-rc..1"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(RuntimeError, "unsupported SemVer"):
                workspace_packages.parse_semver(invalid)

    @mock.patch("urllib.request.urlopen")
    def test_registry_errors_and_malformed_responses_fail(self, urlopen):
        urlopen.side_effect = urllib.error.HTTPError("https://crates.io/api/v1/crates/example", 503, "down", {}, None)
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            workspace_packages.has_semver_baseline("example", "0.55.0")

        urlopen.side_effect = None
        urlopen.return_value = io.BytesIO(json.dumps({"crate": {"id": "other"}, "versions": []}).encode())
        with self.assertRaisesRegex(RuntimeError, "malformed metadata"):
            workspace_packages.has_semver_baseline("example", "0.55.0")

    def test_publishable_inventory_and_packaged_examples(self):
        packages = [{"id": n, "name": n, "publish": p} for n, p in (("z", None), ("a", ["reg"]), ("priv", []), ("dep", None))]
        members = workspace_packages.workspace_packages({"workspace_members": ["z", "a", "priv"], "packages": packages})
        self.assertEqual(workspace_packages.publishable_names(members), ["a", "z"])
        with self.assertRaisesRegex(SystemExit, "inventory is empty"):
            workspace_packages.publishable_names([])

        facade = {**package("datafusion-match-recognize"), "id": "facade", "version": "55.0.0"}
        data = {"target_directory": "/packaged", "workspace_members": ["facade"], "packages": [facade]}
        with mock.patch.object(Path, "is_file", return_value=False), \
             mock.patch.object(workspace_packages.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "publication dry run first"):
                workspace_packages.packaged_example(data)
            run.assert_not_called()

        with mock.patch.object(Path, "is_file", return_value=True), \
             mock.patch.object(workspace_packages.subprocess, "run") as run:
            workspace_packages.packaged_example(data)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual([c[-2:] for c in commands], [["--example", "quickstart"], ["--example", "running_count"]])
        for cmd in commands:
            self.assertNotIn("--features", cmd)
            self.assertTrue(any("patch.crates-io.datafusion-match-recognize.path=" in arg for arg in cmd))

    def test_package_inventory_rejects_omitted_sources_and_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = ["src/optimizer/projection_pushdown.rs", "examples/running_count.rs"]
            for rel in sources:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// source\n")
            facade = {
                **package("datafusion-match-recognize"),
                "id": "facade",
                "manifest_path": str(root / "Cargo.toml"),
                "targets": [{"kind": ["example"], "src_path": str(root / sources[1])}],
            }
            data = {"workspace_members": ["facade"], "packages": [facade]}
            with mock.patch.object(rust_package_contents, "cargo_metadata", return_value=data), \
                 mock.patch.object(rust_package_contents, "package_file_list", return_value={"LICENSE", "NOTICE"}) as files, \
                 mock.patch.object(sys, "argv", ["rust_package_contents.py"]):
                stderr = io.StringIO()
                with mock.patch.object(sys, "stderr", stderr):
                    self.assertEqual(rust_package_contents.main(), 1)
                for src in sources:
                    self.assertIn(src, stderr.getvalue())
                files.return_value.update(sources)
                with mock.patch.object(sys, "stdout", io.StringIO()):
                    self.assertEqual(rust_package_contents.main(), 0)


class FilePolicyTest(unittest.TestCase):
    def test_size_suffix_and_allowlist_rules(self):
        with mock.patch.object(tracked_file_policy, "ALLOWLIST", {}):
            self.assertEqual(tracked_file_policy.validate([("ok.bin", 1_048_576)]), [])
            self.assertTrue(tracked_file_policy.validate([("big.bin", 1_048_577)]))
            for suffix in ("tar", "gz", "zip", "PARQUET", "PDF"):
                self.assertTrue(tracked_file_policy.validate([(f"a.{suffix}", 1)]))

        with mock.patch.object(tracked_file_policy, "ALLOWLIST", {"vendor/asset.gz": "test"}):
            self.assertEqual(tracked_file_policy.validate([("vendor/asset.gz", 2_000_000)]), [])
            errors = tracked_file_policy.validate([("vendor/asset.gz", 2_000_000), ("other/asset.gz", 1)])
            self.assertEqual(len(errors), 1)
            self.assertIn("other/asset.gz", errors[0])
            self.assertIn("stale allowlist entry", tracked_file_policy.validate([])[0])

    def test_index_worktree_symlink_and_unmerged_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            git = lambda *args, inp=None: subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@x", "-c", "commit.gpgsign=false", *args],
                input=inp, text=True, check=True, capture_output=True,
            ).stdout.strip()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)

            # Index vs worktree max, deletion fallback to index size, and cached removal.
            f = repo / "parent/file.bin"
            f.parent.mkdir()
            f.write_text("123456789")
            git("add", "parent/file.bin")
            f.write_text("x")
            self.assertEqual(tracked_file_policy.tracked_entries(repo), [("parent/file.bin", 9)])
            f.write_text("123456789012")
            self.assertEqual(tracked_file_policy.tracked_entries(repo), [("parent/file.bin", 12)])
            f.unlink()
            self.assertEqual(tracked_file_policy.tracked_entries(repo), [("parent/file.bin", 9)])

            # Symlink target is not followed; symlinked parent is rejected.
            outside = root / "outside"
            outside.write_text("x" * 1_000)
            (repo / "link").symlink_to(outside)
            git("add", "link")
            self.assertIn(("link", len(str(outside).encode())), tracked_file_policy.tracked_entries(repo))

            (repo / "parent").rmdir()
            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            (repo / "parent").symlink_to(outside_dir, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "parent is not a directory"):
                tracked_file_policy.tracked_entries(repo)

            # Unmerged index stage is rejected.
            git("rm", "--cached", "--force", "parent/file.bin", "link")
            oid = git("hash-object", "-w", "--stdin", inp="conflict")
            git("update-index", "--index-info", inp=f"100644 {oid} 1\tconflict.txt\n")
            with self.assertRaisesRegex(RuntimeError, "unmerged index entry"):
                tracked_file_policy.tracked_entries(repo)


if __name__ == "__main__":
    unittest.main()
