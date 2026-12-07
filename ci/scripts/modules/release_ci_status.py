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

"""Require successful ordinary CI for the exact release commit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REQUIRED_JOBS = (
    "Code Quality",
    "Build and Test",
    "Rust Tests (Core)",
    "Rust Tests (Tools)",
    "Rust Tests (E2E)",
    "SQL Logic and Snapshot Tests",
    "Clippy and Documentation",
    "Standalone Adopters (Core)",
    "Standalone Adopters (Substrait)",
    "Public API MSRV",
)


def successful_ci_run(runs: list[dict], sha: str) -> dict:
    matching = [
        run for run in runs
        if run["head_sha"] == sha
        and run["event"] in {"push", "workflow_dispatch"}
    ]
    if not matching:
        raise ValueError(
            f"No ordinary CI run found for {sha}. Run ci.yml on this exact "
            "commit through a push or workflow_dispatch before releasing."
        )

    # An earlier success must not hide a newer failed or unfinished run.
    latest = max(matching, key=lambda run: run["run_number"])
    if latest["status"] != "completed" or latest["conclusion"] != "success":
        raise ValueError(
            f"CI #{latest['run_number']} for {sha} is {latest['status']} "
            f"({latest['conclusion'] or 'no conclusion'}): {latest['html_url']}. "
            "The latest ordinary CI run must complete successfully before releasing."
        )
    return latest


def require_successful_jobs(jobs: list[dict], sha: str, run_url: str) -> None:
    # A rerun of failed jobs retains successes from earlier attempts.
    latest = {
        job["name"]: job
        for job in sorted(jobs, key=lambda job: job["run_attempt"])
    }
    states = {
        name: latest[name]["conclusion"] if name in latest else "missing"
        for name in REQUIRED_JOBS
    }
    incomplete = [
        f"{name} ({state or 'not completed'})"
        for name, state in states.items() if state != "success"
    ]
    if incomplete:
        raise ValueError(
            f"Required CI jobs have not passed for {sha}: {', '.join(incomplete)}. "
            "Run ci.yml through workflow_dispatch on this exact commit to force "
            f"the full checks: {run_url}"
        )


def api_records(endpoint: str, collection: str, *fields: str) -> list[dict]:
    response = subprocess.run(
        [
            "gh", "api", "--method", "GET", "--paginate", endpoint,
            "-f", "per_page=100", "--jq", f".{collection}[] | @json", *fields,
        ],
        check=True, text=True, capture_output=True,
    )
    return [json.loads(line) for line in response.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="GitHub owner/repository")
    parser.add_argument("sha", help="Exact release commit SHA")
    args = parser.parse_args()
    try:
        run = successful_ci_run(
            api_records(
                f"repos/{args.repository}/actions/workflows/ci.yml/runs",
                "workflow_runs", "-f", f"head_sha={args.sha}",
            ),
            args.sha,
        )
        require_successful_jobs(
            api_records(
                f"repos/{args.repository}/actions/runs/{run['id']}/jobs",
                "jobs", "-f", "filter=all",
            ),
            args.sha, run["html_url"],
        )
    except subprocess.CalledProcessError as error:
        print(f"Cannot verify ordinary CI: {error.stderr.strip()}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1

    summary = (
        f"Ordinary CI [#{run['run_number']}]({run['html_url']}) "
        f"passed for release commit `{args.sha}`.\n"
    )
    print(summary, end="")
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary_path).open("a") as output:
            output.write(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
