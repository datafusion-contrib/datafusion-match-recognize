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

"""Lightweight lint checks for Markdown documentation in the worktree."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from functools import cache
from pathlib import Path, PureWindowsPath

REPO_ROOT = Path(__file__).resolve().parents[2]

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
BACKTICK_PATH_RE = re.compile(
    r"`((?:docs|ci|match-recognize[^` ]*|\.cargo)/[^`]+?)`"
)
DATAFUSION_DEPENDENCY_RE = re.compile(
    r'^datafusion\s*=\s*\{[^}\n]*version\s*=\s*"=?(\d+)\.', re.MULTILINE
)
DATAFUSION_RELEASE_RE = re.compile(r"\bDataFusion\s+(\d+)\b")
FENCE_LINE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HTML_COMMENT_START_RE = re.compile(r"^ {0,3}<!--")
LIST_ITEM_RE = re.compile(r"^ {0,3}(?:[-+*]|[0-9]{1,9}[.)]) {1,4}(?=\S)")
THEMATIC_BREAK_RE = re.compile(r"^ {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,})$")


@cache
def repo_paths() -> frozenset[str]:
    """Files known to git and their directories, including untracked work."""
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    paths: set[str] = set()
    for rel in result.stdout.split("\0"):
        if rel:
            path = Path(rel)
            paths.add(path.as_posix())
            paths.update(parent.as_posix() for parent in path.parents)
    return frozenset(paths)


@cache
def is_git_ignored(rel: str) -> bool:
    # Directory-only patterns also need the slash probe when the path is absent.
    for probe in (rel, rel.rstrip("/") + "/"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", "--", probe],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        if result.returncode == 0:
            return True
        if result.returncode != 1:
            result.check_returncode()
    return False


def repo_relative_path(path: Path) -> str | None:
    try:
        return path.relative_to(REPO_ROOT.absolute()).as_posix()
    except ValueError:
        return None


def worktree_markdown_files() -> list[Path]:
    return sorted(
        REPO_ROOT / rel
        for rel in repo_paths()
        if rel.endswith(".md") and (REPO_ROOT / rel).is_file()
    )


def line_no(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


def lint_links(path: Path, text: str) -> list[str]:
    issues: list[str] = []
    for match in LINK_RE.finditer(text):
        target = match.group(1)
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        # Reject POSIX and Windows anchors regardless of the host platform.
        if not PureWindowsPath(rel).anchor:
            # Normalize dot segments without following a symlink out of git's inventory.
            resolved = Path(os.path.abspath(path.parent / rel))
            repo_rel = repo_relative_path(resolved)
            if repo_rel in repo_paths() and resolved.exists():
                continue
        issues.append(
            f"{path.relative_to(REPO_ROOT)}:{line_no(text, match.start())}: broken relative link `{target}`"
        )
    return issues


def lint_backtick_paths(path: Path, text: str) -> list[str]:
    issues: list[str] = []
    for match in BACKTICK_PATH_RE.finditer(text):
        rel = match.group(1).split("#", 1)[0]
        if any(ch in rel for ch in "{}|*") or rel.endswith("."):
            continue
        resolved = Path(os.path.abspath(REPO_ROOT / rel))
        repo_rel = repo_relative_path(resolved)
        valid = repo_rel is not None and (
            (repo_rel in repo_paths() and resolved.exists())
            or is_git_ignored(repo_rel)
        )
        if not valid:
            issues.append(
                f"{path.relative_to(REPO_ROOT)}:{line_no(text, match.start())}: dead repo path reference `{match.group(1)}`"
            )
    return issues


def workspace_datafusion_major() -> int:
    workspace_manifest = (REPO_ROOT / "Cargo.toml").read_text()
    match = DATAFUSION_DEPENDENCY_RE.search(workspace_manifest)
    if match is None:
        raise RuntimeError("could not determine workspace DataFusion major version")
    return int(match.group(1))


def lint_datafusion_release_references(
    path: Path, text: str, expected_major: int
) -> list[str]:
    issues: list[str] = []
    for match in DATAFUSION_RELEASE_RE.finditer(text):
        documented_major = int(match.group(1))
        if documented_major >= expected_major:
            continue
        issues.append(
            f"{path.relative_to(REPO_ROOT)}:{line_no(text, match.start())}: "
            f"stale DataFusion release reference `{match.group(0)}`; "
            f"workspace uses DataFusion {expected_major}"
        )
    return issues


def lint_code_fences(path: Path, text: str) -> list[str]:
    # Track space-indented list items so their fences use the item's text column.
    list_indents = [0]
    opening: tuple[str, int, int] | None = None
    comment_indent: int | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip(" \t"):
            continue
        indentation = len(line) - len(line.lstrip(" "))
        if comment_indent is not None:
            if indentation >= comment_indent:
                if "-->" in line:
                    comment_indent = None
                continue
            # A list item also confines its HTML comment blocks.
            comment_indent = None
        if opening is not None:
            marker, _, indent = opening
            if indentation >= indent:
                closing = FENCE_LINE_RE.match(line[indent:])
                if (
                    closing
                    and closing[1].startswith(marker)
                    and not closing[2].strip(" \t")
                ):
                    opening = None
                continue
            # A dedent ends the list item and its fence before this line.
            opening = None

        while indentation < list_indents[-1]:
            list_indents.pop()
        content = line[list_indents[-1]:]
        while item := LIST_ITEM_RE.match(content):
            if THEMATIC_BREAK_RE.fullmatch(content):
                break
            list_indents.append(list_indents[-1] + item.end())
            content = content[item.end():]

        if HTML_COMMENT_START_RE.match(content):
            if "-->" not in content:
                comment_indent = list_indents[-1]
            continue

        match = FENCE_LINE_RE.match(content)
        if match is None:
            continue
        marker, tail = match.groups()
        # A backtick fence cannot include a backtick in its info string.
        if marker[0] == "~" or "`" not in tail:
            opening = marker, number, list_indents[-1]

    # At EOF, a list fence is also confined to the item that contains it.
    if opening is None or opening[2] != 0:
        return []
    return [
        f"{path.relative_to(REPO_ROOT)}:{opening[1]}: unmatched fenced code block markers"
    ]


def main() -> int:
    repo_paths.cache_clear()
    is_git_ignored.cache_clear()
    issues: list[str] = []
    files = worktree_markdown_files()
    datafusion_major = workspace_datafusion_major()
    for path in files:
        text = path.read_text()
        issues.extend(lint_links(path, text))
        issues.extend(lint_backtick_paths(path, text))
        issues.extend(
            lint_datafusion_release_references(path, text, datafusion_major)
        )
        issues.extend(lint_code_fences(path, text))

    if issues:
        print("docs-lint: found issues", file=sys.stderr)
        for issue in issues:
            print(issue, file=sys.stderr)
        return 1

    print(f"docs-lint: OK ({len(files)} worktree markdown files checked)")
    return 0


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    raise SystemExit(main())
