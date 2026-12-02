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

import json
import os
from pathlib import Path
import subprocess


NON_RUST_CI_PATHS = frozenset({
    ".github/workflows/release.yml",
    ".github/workflows/extended.yml",
    ".github/dependabot.yml",
    "ci/README.md",
    "ci/scripts/README.md",
    "ci/scripts/docs_lint.py",
    "ci/scripts/test_docs_lint.py",
    "ci/scripts/test_release.py",
    "ci/scripts/test_changed_scope.py",
    "ci/scripts/test_job_summary.py",
    "ci/scripts/test_duckdb_worker.py",
    "ci/scripts/modules/workspace_packages.py",
    "ci/scripts/modules/release_ci_status.py",
    "ci/scripts/modules/rust_license_policy.py",
    "ci/scripts/modules/rust_package_contents.py",
    "ci/scripts/modules/github_workflow_pins.py",
    "ci/scripts/modules/tracked_file_policy.py",
    "ci/scripts/setup_duckdb.sh",
    "ci/scripts/download_trino.sh",
    "ci/duckdb-requirements.txt",
})


def scope(paths):
    def documentation(path):
        return (
            path.startswith("docs/") and Path(path).suffix not in {".rs", ".sql", ".proto"}
            or path.endswith(".md") and "/" not in path
            or path.startswith(".github/ISSUE_TEMPLATE/")
            or path == ".github/pull_request_template.md"
        )

    def ci_python_or_other_workflow(path):
        return (
            path in NON_RUST_CI_PATHS
            or path.startswith("ci/trino-artifacts-") and path.endswith(".sha256")
        )

    rust = any(
        not documentation(path) and not ci_python_or_other_workflow(path)
        for path in paths
    )
    msrv = rust and any(
        Path(path).suffix in {".rs", ".toml", ".lock", ".proto"}
        or path.startswith("rust-toolchain")
        or path.startswith(".github/actions/")
        or path in {
            "ci/scripts/modules/rust_msrv.sh",
            "ci/tool-versions.env",
            ".github/workflows/ci.yml",
        }
        for path in paths
    )
    return rust, msrv


def main():
    event_name = os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    base = (
        event.get("pull_request", {}).get("base", {}).get("sha")
        if event_name == "pull_request" else event.get("before")
    )
    forced = event_name == "push" and bool(event.get("forced"))
    rust, msrv = True, True
    if not forced and event_name in {"push", "pull_request"} and base and set(base) != {"0"}:
        result = subprocess.run(
            ["git", "diff", "--no-renames", "--name-only", base, "HEAD"],
            capture_output=True, text=True,
        )
        # Missing or empty diffs (e.g. force-pushes or empty commits) run every check.
        if result.returncode == 0:
            paths = result.stdout.splitlines()
            if paths:
                rust, msrv = scope(paths)
    output = f"rust={str(rust).lower()}\nmsrv={str(msrv).lower()}\n"
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as target:
        target.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
