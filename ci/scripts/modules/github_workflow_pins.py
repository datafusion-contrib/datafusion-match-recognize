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

"""Check literal workflow pins and least-privilege permission blocks."""

from __future__ import annotations

import re
import sys
from pathlib import Path


WORKFLOW_DIR = Path(".github/workflows")
PINNED_ACTION_REF_RE = re.compile(r"^[0-9a-f]{40}$")
PINNED_UBUNTU_RE = re.compile(r"^ubuntu-\d{2}\.\d{2}$")
KEY_VALUE_RE = re.compile(r"^\s*([A-Za-z0-9_-]+):\s*(.*?)\s*(?:#.*)?$")
# Only allow write permissions where an explicit job-level OIDC flow requires them.
ALLOWED_JOB_WRITE_PERMISSIONS: dict[tuple[str, str], frozenset[str]] = {
    ("release.yml", "publish"): frozenset({"id-token"}),
}


def strip_inline_comment(value: str) -> str:
    return value.split("#", 1)[0].strip().strip("\"'")


def indent_width(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def workflow_files() -> list[Path]:
    return sorted(
        path for path in WORKFLOW_DIR.iterdir() if path.suffix in {".yml", ".yaml"}
    )


def permissions_block(
    lines: list[str],
    start: int,
    block_indent: int,
) -> dict[str, str]:
    permissions: dict[str, str] = {}
    for line in lines[start + 1 :]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if indent_width(line) <= block_indent:
            break
        match = KEY_VALUE_RE.match(line)
        if match:
            permissions[match.group(1)] = strip_inline_comment(match.group(2))
    return permissions


def validate_workflow(path: Path) -> list[str]:
    rel_path = path.relative_to(Path.cwd()) if path.is_absolute() else path
    lines = path.read_text().splitlines()
    errors: list[str] = []
    has_top_level_permissions = False
    in_jobs = False
    job_indent: int | None = None
    current_job: str | None = None

    for index, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = indent_width(line)
        if indent == 0:
            top_key = KEY_VALUE_RE.match(line)
            in_jobs = bool(top_key and top_key.group(1) == "jobs")
            job_indent = None
            current_job = None
        elif in_jobs:
            if job_indent is None:
                job_indent = indent
            if indent == job_indent:
                job_key = KEY_VALUE_RE.match(line)
                current_job = job_key.group(1) if job_key else None

        if re.match(r"^\s*uses:\s*", line) or re.match(r"^\s*-\s+uses:\s*", line):
            action = strip_inline_comment(line.split("uses:", 1)[1])
            if action.startswith("./") or action.startswith("docker://"):
                continue
            if "@" not in action:
                errors.append(f"{rel_path}:{index}: action reference is missing '@'")
                continue
            ref = action.rsplit("@", 1)[1]
            if not PINNED_ACTION_REF_RE.fullmatch(ref):
                errors.append(
                    f"{rel_path}:{index}: action '{action}' must be pinned to a "
                    "40-character commit SHA"
                )

        if re.match(r"^\s*runs-on:\s*", line):
            runner = strip_inline_comment(line.split("runs-on:", 1)[1])
            if runner.startswith("[") or "${{" in runner:
                errors.append(
                    f"{rel_path}:{index}: runner label must be an explicit pinned label"
                )
            elif runner.endswith("-latest") or not PINNED_UBUNTU_RE.fullmatch(runner):
                errors.append(
                    f"{rel_path}:{index}: runner '{runner}' must be a pinned "
                    "ubuntu-YY.MM label"
                )

        if re.match(r"^\s*permissions:\s*", line):
            inline = strip_inline_comment(line.split("permissions:", 1)[1])
            if inline not in {"", "{}"}:
                errors.append(
                    f"{rel_path}:{index}: permissions must use an explicit block"
                )
            block = permissions_block(lines, index - 1, indent)
            if indent == 0:
                has_top_level_permissions = True
                if block.get("contents") != "read":
                    errors.append(
                        f"{rel_path}:{index}: top-level permissions must include "
                        "contents: read"
                    )
            allowed_writes = (
                ALLOWED_JOB_WRITE_PERMISSIONS.get((path.name, current_job), frozenset())
                if in_jobs and job_indent is not None and indent > job_indent and current_job
                else frozenset()
            )
            for permission, value in block.items():
                if value in {"read", "none"}:
                    continue
                if value == "write" and permission in allowed_writes:
                    continue
                errors.append(
                    f"{rel_path}:{index}: {permission}: {value} is not allowed"
                )

    if not has_top_level_permissions:
        errors.append(f"{rel_path}: top-level permissions block is required")

    return errors


def main() -> int:
    errors = [
        error
        for workflow in workflow_files()
        for error in validate_workflow(workflow)
    ]
    if errors:
        print("GitHub workflow pin check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(f"GitHub workflow pin check passed for {len(workflow_files())} workflows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
