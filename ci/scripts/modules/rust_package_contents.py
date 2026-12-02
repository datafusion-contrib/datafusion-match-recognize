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

"""Validate package file lists for publishable workspace crates."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys

if __package__:
    from .workspace_packages import publishable, workspace_packages
else:
    from workspace_packages import publishable, workspace_packages


REQUIRED_PACKAGE_FILES = {"LICENSE", "NOTICE"}


def run_command(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"$ {shlex.join(command)}", file=sys.stderr)
        if result.stdout:
            print(result.stdout, file=sys.stderr, end="")
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        raise SystemExit(result.returncode)
    return result.stdout


def cargo_metadata() -> dict:
    metadata = run_command(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
    )
    return json.loads(metadata)


def package_file_list(package: str, cargo_args: list[str]) -> set[str]:
    command = ["cargo", "package", "--list", "-p", package, *cargo_args]
    return {line.strip() for line in run_command(command).splitlines() if line.strip()}


def main() -> int:
    cargo_args = sys.argv[1:]
    metadata = cargo_metadata()
    packages = sorted(
        publishable(workspace_packages(metadata)), key=lambda package: package["name"]
    )
    missing_by_package: dict[str, list[str]] = {}

    for package in packages:
        root = Path(package["manifest_path"]).parent
        required = REQUIRED_PACKAGE_FILES | {
            path.relative_to(root).as_posix() for path in (root / "src").rglob("*.rs")
        } | {
            Path(target["src_path"]).relative_to(root).as_posix()
            for target in package["targets"]
            if "example" in target["kind"]
        }
        files = package_file_list(package["name"], cargo_args)
        missing = sorted(required - files)
        if missing:
            missing_by_package[package["name"]] = missing

    if missing_by_package:
        print("Package contents check failed:", file=sys.stderr)
        for package, missing in missing_by_package.items():
            print(
                f"- {package}: missing {', '.join(missing)}",
                file=sys.stderr,
            )
        return 1

    print(
        "Package contents check passed for "
        f"{len(packages)} publishable crates."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
