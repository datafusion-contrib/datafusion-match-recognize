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

"""Derive workspace package inventories from Cargo metadata."""

from __future__ import annotations

import json
import subprocess
import sys


CRATES_IO_API = "https://crates.io/api/v1/crates"
CRATES_IO_TIMEOUT_SECONDS = 10
USER_AGENT = (
    "datafusion-match-recognize-release/1.0 "
    "(https://github.com/datafusion-contrib/datafusion-match-recognize)"
)


def metadata() -> dict:
    result = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--locked"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def workspace_packages(data: dict) -> list[dict]:
    members = set(data["workspace_members"])
    return [package for package in data["packages"] if package["id"] in members]


def publishable(packages: list[dict]) -> list[dict]:
    return [package for package in packages if package.get("publish") != []]


def publishable_names(packages: list[dict]) -> list[str]:
    selected = sorted(package["name"] for package in publishable(packages))
    if not selected:
        raise SystemExit("publishable workspace package inventory is empty")
    return selected


def parse_semver(version: str) -> tuple[int, int, int, str]:
    core = version.split("+", 1)[0]
    base, sep, pre = core.partition("-")
    parts = base.split(".")
    if (
        len(parts) != 3
        or not all(part.isascii() and part.isdigit() for part in parts)
        or (sep and any(not ident for ident in pre.split(".")))
    ):
        raise RuntimeError(f"unsupported SemVer version: {version!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]), pre)


def semver_key(
    major: int, minor: int, patch: int, pre: str
) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
    identifiers = (
        tuple(
            (0, int(ident)) if ident.isascii() and ident.isdigit() else (1, ident)
            for ident in pre.split(".")
        )
        if pre
        else ()
    )
    return (major, minor, patch, 0 if pre else 1, identifiers)


def published_versions(name: str) -> list[dict] | None:
    import urllib.error
    import urllib.parse
    import urllib.request

    url = f"{CRATES_IO_API}/{urllib.parse.quote(name, safe='')}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(
            request, timeout=CRATES_IO_TIMEOUT_SECONDS
        ) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise RuntimeError(
            f"crates.io lookup failed for {name}: HTTP {error.code}"
        ) from error
    except (urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(f"crates.io lookup failed for {name}: {error}") from error

    crate = data.get("crate") if isinstance(data, dict) else None
    versions = data.get("versions") if isinstance(data, dict) else None
    if (
        not isinstance(crate, dict)
        or crate.get("id") != name
        or not isinstance(versions, list)
        or not versions
        or not all(
            isinstance(version, dict) and isinstance(version.get("num"), str)
            for version in versions
        )
    ):
        raise RuntimeError(f"crates.io returned malformed metadata for {name}")
    return versions


def has_semver_baseline(name: str, current_version: str) -> bool:
    versions = published_versions(name)
    if versions is None:
        return False
    cur = parse_semver(current_version)
    cur_key = semver_key(*cur)
    cur_pre = cur[3]
    for entry in versions:
        if entry.get("yanked", False):
            continue
        ver = parse_semver(entry["num"])
        # Match cargo-semver-checks: ignore prereleases for stable releases.
        if ver[3] and not cur_pre:
            continue
        if semver_key(*ver) <= cur_key:
            return True
    return False


def semver_check(packages: list[dict], cargo_args: list[str]) -> None:
    selected = sorted(publishable(packages), key=lambda package: package["name"])
    if not selected:
        raise SystemExit("publishable workspace package inventory is empty")
    for package in selected:
        name = package["name"]
        version = package["version"]
        if not has_semver_baseline(name, version):
            print(
                f"Skipping SemVer check for {name}@{version}: "
                "no published non-yanked baseline <= current version",
                file=sys.stderr,
            )
            continue
        subprocess.run(
            [
                "cargo",
                "semver-checks",
                "--package",
                name,
                "--all-features",
                *cargo_args,
            ],
            check=True,
        )


def packaged_example(data: dict) -> None:
    import pathlib

    target = pathlib.Path(data["target_directory"])
    packages = publishable(workspace_packages(data))
    facade = next(p for p in packages if p["name"] == "datafusion-match-recognize")
    command = ["cargo", "run", "--target-dir", str(target)]
    for package in packages:
        path = target / "package" / f"{package['name']}-{package['version']}"
        if not (path / "Cargo.toml").is_file():
            raise SystemExit(f"Run the workspace publication dry run first: missing {path}")
        command.extend(
            ["--config", f"patch.crates-io.{package['name']}.path={json.dumps(str(path))}"]
        )
    manifest = target / "package" / f"{facade['name']}-{facade['version']}" / "Cargo.toml"
    # Pending packages are local; their normalized upstream dependencies stay on crates.io.
    # Cargo updates the unpacked lockfile for these path patches, so do not use --locked.
    command.extend(["--manifest-path", str(manifest)])
    for example in ("quickstart", "running_count"):
        print(f"Packaged example: {example}", flush=True)
        subprocess.run([*command, "--example", example], check=True)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: workspace_packages.py "
            "<publishable|coverage-excludes|version|semver|packaged-example> "
            "[cargo semver-checks args...]"
        )
    command = sys.argv[1]
    if command != "semver" and len(sys.argv) != 2:
        raise SystemExit(f"{command} does not accept additional arguments")
    data = metadata()
    packages = workspace_packages(data)

    if command == "publishable":
        values = publishable_names(packages)
    elif command == "coverage-excludes":
        values = sorted(
            package["name"] for package in packages if package.get("publish") == []
        )
    elif command == "version":
        versions = sorted({package["version"] for package in publishable(packages)})
        if len(versions) != 1:
            raise SystemExit(f"publishable workspace versions differ: {versions}")
        values = versions
    elif command == "semver":
        semver_check(packages, sys.argv[2:])
        return
    elif command == "packaged-example":
        packaged_example(data)
        return
    else:
        raise SystemExit(f"unknown command: {command}")

    print("\n".join(values))


if __name__ == "__main__":
    main()
