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

"""Select expensive CI checks conservatively; unknown changes run Rust checks."""

from __future__ import annotations

from dataclasses import astuple, dataclass
import json
import os
from pathlib import Path
import subprocess


SKIP_BUILD_PATHS = frozenset({
    # Repo metadata, lint-only config/scripts, and non-CI workflows/tooling.
    ".editorconfig",
    ".gitignore",
    ".github/dependabot.yml",
    ".github/workflows/release.yml",
    ".github/workflows/extended.yml",
    "deny.toml",
    "lychee.toml",
    "rustfmt.toml",
    "taplo.toml",
    "licenserc.toml",
    "ci/duckdb-requirements.txt",
    "ci/license/header.txt",
    "ci/scripts/download_trino.sh",
    "ci/scripts/fuzz_differential.sh",
    "ci/scripts/hawkeye_fmt.sh",
    "ci/scripts/job_summary.py",
    "ci/scripts/setup_duckdb.sh",
    "ci/scripts/modules/release_ci_status.py",
    "ci/scripts/modules/rust_coverage.sh",
    "ci/scripts/modules/rust_fmt.sh",
    "ci/scripts/modules/rust_lint.sh",
    "ci/scripts/modules/rust_package_contents.py",
    "ci/scripts/modules/rust_toml_fmt.sh",
    "ci/scripts/modules/tracked_file_policy.py",
    "ci/scripts/modules/workspace_packages.py",
})

NON_PUBLISHABLE_CRATES = (
    "match-recognize-devtools/",
    "match-recognize-test-utils/",
    "match-recognize-testing-e2e/",
)

MSRV_INFRA_PATHS = frozenset({
    ".github/workflows/ci.yml",
    "ci/scripts/changed_scope.py",
    "ci/scripts/modules/rust_msrv.sh",
    "ci/tool-versions.env",
})


@dataclass(frozen=True)
class ScopeDecision:
    rust_tests: bool = False
    sql_tests: bool = False
    clippy_docs: bool = False
    adopters: bool = False
    msrv: bool = False

    @property
    def build_and_test(self) -> bool:
        return any(astuple(self)[:4])

    @classmethod
    def full(cls) -> ScopeDecision:
        return cls(True, True, True, True, True)

    @classmethod
    def none(cls) -> ScopeDecision:
        return cls()

    def __or__(self, other: ScopeDecision) -> ScopeDecision:
        return ScopeDecision(*(a or b for a, b in zip(astuple(self), astuple(other))))

    def to_github_output(self) -> str:
        outputs = (
            ("rust_tests", self.rust_tests),
            ("sql_tests", self.sql_tests),
            ("clippy_docs", self.clippy_docs),
            ("adopters", self.adopters),
            ("build_and_test", self.build_and_test),
            ("msrv", self.msrv),
        )
        return "".join(f"{name}={str(value).lower()}\n" for name, value in outputs)


def scope_for_path(path: str) -> ScopeDecision:
    parsed = Path(path)
    suffix = parsed.suffix

    if (
        suffix == ".md"
        or (path.startswith("docs/") and suffix not in {".rs", ".sql", ".proto"})
        or path.startswith(".github/ISSUE_TEMPLATE/")
        or path in SKIP_BUILD_PATHS
        or parsed.name in {"LICENSE", "NOTICE"}
        or (path.startswith("ci/scripts/test_") and suffix == ".py")
        or (path.startswith("ci/trino-artifacts-") and suffix == ".sha256")
    ):
        return ScopeDecision.none()

    if path.startswith("match-recognize-testing-e2e/test_files/") and path.endswith(
        (".slt", ".slt.part", ".srt")
    ):
        return ScopeDecision(rust_tests=True, sql_tests=True)

    if path.startswith("ci/external-adopter-smoke/") or path == "ci/scripts/external_quickstart_smoke.sh":
        return ScopeDecision(adopters=True)

    if path.startswith(NON_PUBLISHABLE_CRATES):
        return ScopeDecision(rust_tests=True, sql_tests=True, clippy_docs=True)

    msrv = (
        suffix in {".rs", ".toml", ".lock", ".proto"}
        or path.startswith(("rust-toolchain", ".github/actions/"))
        or path in MSRV_INFRA_PATHS
    )
    return ScopeDecision(True, True, True, True, msrv)


def scope(paths: list[str]) -> ScopeDecision:
    if not paths:
        return ScopeDecision.full()
    decision = ScopeDecision.none()
    for path in paths:
        decision |= scope_for_path(path)
    return decision


def main() -> None:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    base = (
        event.get("pull_request", {}).get("base", {}).get("sha")
        if event_name == "pull_request" else event.get("before")
    )
    forced = event_name == "push" and bool(event.get("forced"))
    decision = ScopeDecision.full()
    if not forced and event_name in {"push", "pull_request"} and base and set(base) != {"0"}:
        result = subprocess.run(
            ["git", "diff", "--no-renames", "--name-only", base, "HEAD"],
            capture_output=True, text=True,
        )
        # Missing or empty diffs (e.g. force-pushes or empty commits) run every check.
        if result.returncode == 0 and (paths := result.stdout.splitlines()):
            decision = scope(paths)
    output = decision.to_github_output()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as target:
        target.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
