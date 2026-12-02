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

"""Reject large tracked files and binary artifacts using index and worktree metadata."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_048_576
BLOCKED_SUFFIXES = {
    ".tar", ".tgz", ".gz", ".zip", ".7z", ".xz", ".zst", ".bz2", ".parquet", ".pdf",
}
ALLOWLIST: dict[str, str] = {}


def validate(entries: list[tuple[str, int]]) -> list[str]:
    """Validate tracked paths and their largest indexed/worktree size."""
    errors = []
    paths = {path for path, _ in entries}
    for path in sorted(ALLOWLIST.keys() - paths):
        errors.append(f"stale allowlist entry: {path!r} is not tracked")
    for path, size in entries:
        if path in ALLOWLIST:
            continue
        if size > MAX_BYTES:
            errors.append(f"{path!r}: {size} bytes exceeds the {MAX_BYTES}-byte limit")
        if Path(path).suffix.lower() in BLOCKED_SUFFIXES:
            errors.append(f"{path!r}: tracked archive, Parquet, or PDF is forbidden")
    return errors


def git(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout


def tracked_entries(repo: Path) -> list[tuple[str, int]]:
    """Inspect staged blobs and tracked worktree files without reading contents.

    Missing or shrunken worktree files cannot hide an oversized indexed blob.
    Staged deletions are absent from the index, and untracked files are ignored.
    Symlinks use their own metadata; targets are never followed. Gitlinks are
    submodule references rather than files owned by this repository.
    """
    repo = Path(os.fsdecode(git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n")))
    indexed = []
    for record in git(repo, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, oid, stage = metadata.split()
        if stage != b"0":
            raise RuntimeError(f"unmerged index entry: {os.fsdecode(path)!r}")
        if mode == b"160000":
            continue
        indexed.append((os.fsdecode(path), oid))
    if not indexed:
        return []

    oids = sorted({oid for _, oid in indexed})
    metadata = git(
        repo,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        input=b"\n".join(oids) + b"\n",
    )
    sizes = {}
    for record in metadata.splitlines():
        fields = record.split()
        if len(fields) != 3 or fields[1] != b"blob":
            raise RuntimeError("index object is not an available blob")
        oid, _, size = fields
        sizes[oid] = int(size)

    entries = []
    for path, oid in indexed:
        size = sizes[oid]
        current = worktree_size(repo, path)
        if current is not None:
            size = max(size, current)
        entries.append((path, size))
    return entries


def worktree_size(repo: Path, path: str) -> int | None:
    """Read metadata without following a symlink in any path component."""
    parts = Path(path).parts
    current = repo
    try:
        for part in parts[:-1]:
            current = current / part
            if not stat.S_ISDIR(current.lstat().st_mode):
                raise RuntimeError(f"tracked worktree parent is not a directory: {path!r}")
        current = (repo / path).lstat()
    except FileNotFoundError:
        return None
    if not (stat.S_ISREG(current.st_mode) or stat.S_ISLNK(current.st_mode)):
        raise RuntimeError(f"tracked worktree path is not a file: {path!r}")
    return current.st_size


def main() -> int:
    if len(sys.argv) > 2:
        print(f"usage: {sys.argv[0]} [repository-root]", file=sys.stderr)
        return 2
    repo = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) == 2
        else Path(__file__).resolve().parents[3]
    )
    try:
        errors = validate(tracked_entries(repo))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"tracked-file policy: {error}", file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f"tracked-file policy: {error}", file=sys.stderr)
        return 1
    print("tracked-file policy: OK (index and worktree metadata checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
