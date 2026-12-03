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
from pathlib import Path
import stat
import subprocess
import sys

MAX_BYTES = 1_048_576
BLOCKED_SUFFIXES = frozenset({
    ".tar", ".tgz", ".gz", ".zip", ".7z", ".xz", ".zst", ".bz2", ".parquet", ".pdf",
})
ALLOWLIST: dict[str, str] = {}


def validate(entries: list[tuple[str, int]]) -> list[str]:
    paths = {path for path, _ in entries}
    errors = [f"stale allowlist entry: {p!r} is not tracked" for p in sorted(ALLOWLIST.keys() - paths)]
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
        ["git", "-C", str(repo), *args], input=input, capture_output=True, check=True
    ).stdout


def worktree_size(repo: Path, path: str) -> int | None:
    if any((repo / p).is_symlink() for p in Path(path).parents if p != Path(".")):
        raise RuntimeError(f"tracked worktree parent is not a directory: {path!r}")
    try:
        st = (repo / path).lstat()
    except FileNotFoundError:
        return None
    except NotADirectoryError as err:
        raise RuntimeError(f"tracked worktree parent is not a directory: {path!r}") from err
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
        raise RuntimeError(f"tracked worktree path is not a file: {path!r}")
    return st.st_size


def tracked_entries(repo: Path) -> list[tuple[str, int]]:
    """Return (path, max(index_size, worktree_size)) without reading blob contents."""
    repo = Path(os.fsdecode(git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n")))
    indexed: list[tuple[str, bytes]] = []
    for record in git(repo, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        meta, raw_path = record.split(b"\t", 1)
        mode, oid, stage = meta.split()
        if stage != b"0":
            raise RuntimeError(f"unmerged index entry: {os.fsdecode(raw_path)!r}")
        if mode != b"160000":
            indexed.append((os.fsdecode(raw_path), oid))
    if not indexed:
        return []

    oids = sorted({oid for _, oid in indexed})
    batch = git(repo, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)", input=b"\n".join(oids) + b"\n")
    sizes: dict[bytes, int] = {}
    for line in batch.splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1] != b"blob":
            raise RuntimeError("index object is not an available blob")
        sizes[fields[0]] = int(fields[2])

    return [
        (path, max(sizes[oid], wt) if (wt := worktree_size(repo, path)) is not None else sizes[oid])
        for path, oid in indexed
    ]


def main() -> int:
    if len(sys.argv) > 2:
        print(f"usage: {sys.argv[0]} [repository-root]", file=sys.stderr)
        return 2
    repo = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else Path(__file__).resolve().parents[3]
    try:
        errors = validate(tracked_entries(repo))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"tracked-file policy: {error}", file=sys.stderr)
        return 1
    if errors:
        print("\n".join(f"tracked-file policy: {e}" for e in errors), file=sys.stderr)
        return 1
    print("tracked-file policy: OK (index and worktree metadata checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
