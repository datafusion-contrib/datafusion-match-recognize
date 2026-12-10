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

"""Write a short job summary from explicit step outcomes and captured test logs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[2]
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RUST_RESULT = re.compile(r"test result: .*? (\d+) passed; (\d+) failed; (\d+) ignored;")
NEXTEST_SUMMARY = re.compile(r"Summary \[[^\]]+\] \d+(?:/\d+)? tests? run: (.+)")
NEXTEST_PASSED = re.compile(r"(\d+) passed\b")
NEXTEST_FAILED = re.compile(r"(\d+) failed\b")
NEXTEST_SKIPPED = re.compile(r"(\d+) skipped\b")
SQL_RESULT = re.compile(r"Completed (\d+) tests? across (\d+) files?")


def test_totals(log_dir: Path) -> tuple[list[int], list[int]]:
    rust = [0, 0, 0]
    sql = [0, 0]
    for path in sorted(log_dir.rglob("*.log")):
        with path.open(errors="replace") as log:
            for line in log:
                line = ANSI.sub("", line)
                if match := RUST_RESULT.search(line):
                    rust = [a + int(b) for a, b in zip(rust, match.groups())]
                elif match := NEXTEST_SUMMARY.search(line):
                    detail = match.group(1)
                    counts = [
                        int(m.group(1)) if (m := pattern.search(detail)) else 0
                        for pattern in (NEXTEST_PASSED, NEXTEST_FAILED, NEXTEST_SKIPPED)
                    ]
                    rust = [a + b for a, b in zip(rust, counts)]
                elif match := SQL_RESULT.search(line):
                    sql = [a + int(b) for a, b in zip(sql, match.groups())]
    return rust, sql


def render_summary(environment: dict[str, str], root: Path = ROOT) -> str:
    steps = json.loads(environment.get("CI_STEPS_JSON", "{}"))
    sha = environment.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    rust_pin = tomllib.loads((root / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
    lines = [
        f"## {environment.get('CI_TITLE', 'CI')}: {environment.get('CI_JOB_STATUS', 'unknown')}",
        f"Commit `{sha[:12]}` · Repository pin: Rust `{rust_pin}`",
        f"Scope: {environment.get('CI_SCOPE', 'See the selected workflow steps.')}",
    ]
    if steps:
        lines.extend(["", "| Phase | Outcome |", "| --- | --- |"])
        lines.extend(
            f"| {name} | {step['outcome']} |" for name, step in steps.items()
        )
    rust, sql = test_totals(root / environment.get("CI_LOG_DIR", "target/ci"))
    lines.append("")
    if any(rust):
        lines.append(f"- Reported Rust test totals: {rust[0]} passed, {rust[1]} failed, {rust[2]} ignored.")
    if any(sql):
        lines.append(f"- Reported SQL test file totals: {sql[0]} checks across {sql[1]} files.")
    failed = [name for name, step in steps.items() if step["outcome"] == "failure"]
    if failed:
        lines.append(f"- Failed phases: {', '.join(failed)}.")
    if environment.get("CI_ARTIFACT") and environment.get("CI_JOB_STATUS") != "success":
        lines.append(f"- Diagnostics, when produced: `{environment['CI_ARTIFACT']}`.")
    return "\n".join(lines) + "\n"


def main() -> None:
    summary = render_summary(os.environ)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a") as output:
            output.write(summary)
    else:
        print(summary, end="")


if __name__ == "__main__":
    main()
