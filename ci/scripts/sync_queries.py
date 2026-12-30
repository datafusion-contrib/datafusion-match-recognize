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

"""Keep `# SYNC_SQL:` and `# SYNC_EXPLAIN:` SQLLogicTest blocks in sync with owners."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import difflib
from pathlib import Path
import re
import sys


DEFAULT_ROOT = (
    Path(__file__).resolve().parents[2] / "match-recognize-testing-e2e" / "test_files"
)
MR_RE = re.compile(r"\bMATCH_RECOGNIZE\s*\(", re.IGNORECASE)
SYNC_RE = re.compile(r"^#\s*(SYNC_SQL|SYNC_EXPLAIN):\s*(.*)$")
LEGACY_DIRECTIVES = (
    "# QUERY_FROM_CASE:",
    "# QUERY_FROM_FILE:",
    "# QUERY_LOCAL:",
    "# DIMENSIONS:",
)


@dataclass
class SyncDirective:
    kind: str
    target_rel: str
    target_id: str
    line: int


@dataclass
class SltCommand:
    case_id: str | None
    header_line: int
    header: str
    sql_start: int
    sql_end: int
    sql_lines: list[str]
    sync: SyncDirective | None


class _SqlScanner:
    """Track quotes and nested block comments across SQL lines."""

    def __init__(self) -> None:
        self.quote: str | None = None
        self.block_depth = 0

    def at_boundary(self) -> bool:
        return self.quote is None and self.block_depth == 0

    def scan_line(self, line: str) -> None:
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if self.quote is not None:
                if ch == self.quote:
                    if nxt == self.quote:
                        i += 2
                        continue
                    self.quote = None
            elif self.block_depth > 0:
                if ch == "*" and nxt == "/":
                    self.block_depth -= 1
                    i += 2
                    continue
                if ch == "/" and nxt == "*":
                    self.block_depth += 1
                    i += 2
                    continue
            elif ch == "-" and nxt == "-":
                break
            elif ch == "/" and nxt == "*":
                self.block_depth = 1
                i += 2
                continue
            elif ch in ("'", '"'):
                self.quote = ch
            i += 1


def _strip_sql_comments_for_terminator(sql: str) -> tuple[str, bool]:
    """Return (code_without_comments, ends_with_line_comment)."""
    out: list[str] = []
    scanner = _SqlScanner()
    ends_with_line_comment = False
    for line_idx, line in enumerate(sql.splitlines()):
        if line_idx > 0:
            out.append("\n")
        ends_with_line_comment = False
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if scanner.quote is not None:
                out.append(ch)
                if ch == scanner.quote:
                    if nxt == scanner.quote:
                        out.append(nxt)
                        i += 2
                        continue
                    scanner.quote = None
            elif scanner.block_depth > 0:
                if ch == "*" and nxt == "/":
                    scanner.block_depth -= 1
                    i += 2
                    continue
                if ch == "/" and nxt == "*":
                    scanner.block_depth += 1
                    i += 2
                    continue
            elif ch == "-" and nxt == "-":
                ends_with_line_comment = True
                break
            elif ch == "/" and nxt == "*":
                scanner.block_depth = 1
                i += 2
                continue
            else:
                if ch in ("'", '"'):
                    scanner.quote = ch
                out.append(ch)
            i += 1
    return "".join(out), ends_with_line_comment


def _ensure_semicolon(sql: str) -> str:
    code, ends_with_line_comment = _strip_sql_comments_for_terminator(sql)
    if code.rstrip().endswith(";"):
        return sql
    return f"{sql}\n;" if ends_with_line_comment else f"{sql};"


def _header_needs_semicolon(header: str) -> bool:
    tokens = header.split()
    return bool(tokens) and (
        tokens[0] == "statement"
        or (tokens[0] == "query" and len(tokens) >= 2 and tokens[1] == "error")
    )


def _parse_slt_file(rel: str, lines: list[str]) -> tuple[list[SltCommand], list[str]]:
    commands: list[SltCommand] = []
    errors: list[str] = []
    case_id: str | None = None
    pending_sync: SyncDirective | None = None
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith("# CASE_ID:"):
            if pending_sync is not None:
                errors.append(
                    f"{rel}:{pending_sync.line}: {pending_sync.kind} must precede a query or statement command"
                )
                pending_sync = None
            case_id = stripped.split(":", 1)[1].strip() or None
            i += 1
            continue

        if any(stripped.startswith(prefix) for prefix in LEGACY_DIRECTIVES):
            errors.append(
                f"{rel}:{i + 1}: obsolete directive '{stripped}'; use # SYNC_SQL: or # SYNC_EXPLAIN:"
            )
            i += 1
            continue

        sync_match = SYNC_RE.match(stripped)
        if sync_match:
            kind, value = sync_match.group(1), sync_match.group(2).strip()
            if pending_sync is not None:
                errors.append(
                    f"{rel}:{i + 1}: duplicate {kind} directive before command"
                )
            elif "#" not in value:
                errors.append(
                    f"{rel}:{i + 1}: {kind} must use '<relative_path>#<CASE_ID>', got '{value}'"
                )
            else:
                target_rel, target_id = value.split("#", 1)
                target_rel = target_rel.strip().replace("\\", "/")
                target_id = target_id.strip()
                parts = Path(target_rel).parts
                if (
                    not target_rel
                    or not target_id
                    or target_rel.startswith("/")
                    or ".." in parts
                ):
                    errors.append(
                        f"{rel}:{i + 1}: invalid {kind} target '{value}'"
                    )
                else:
                    pending_sync = SyncDirective(kind, target_rel, target_id, i + 1)
            i += 1
            continue

        tokens = stripped.split()
        if tokens and tokens[0] in ("query", "statement"):
            header_line = i + 1
            header = stripped
            is_query = tokens[0] == "query"
            is_error = len(tokens) >= 2 and tokens[1] == "error"
            i += 1
            sql_start = i
            scanner = _SqlScanner()
            if is_query and not is_error:
                while i < n and not (scanner.at_boundary() and lines[i] == "----"):
                    scanner.scan_line(lines[i])
                    i += 1
                sql_end = i
                if i < n and lines[i] == "----":
                    i += 1
                    while i < n and lines[i] != "":
                        i += 1
            else:
                while i < n and lines[i] != "" and not (
                    scanner.at_boundary() and lines[i] == "----"
                ):
                    scanner.scan_line(lines[i])
                    i += 1
                sql_end = i
                if i < n and lines[i] == "----":
                    i += 1
                    prev_empty = False
                    while i < n:
                        empty = lines[i] == ""
                        i += 1
                        if prev_empty and empty:
                            break
                        prev_empty = empty
            commands.append(
                SltCommand(
                    case_id=case_id,
                    header_line=header_line,
                    header=header,
                    sql_start=sql_start,
                    sql_end=sql_end,
                    sql_lines=lines[sql_start:sql_end],
                    sync=pending_sync,
                )
            )
            pending_sync = None
            continue

        i += 1

    if pending_sync is not None:
        errors.append(
            f"{rel}:{pending_sync.line}: {pending_sync.kind} has no following command"
        )
    return commands, errors


def _domain_for(rel: str) -> str | None:
    if rel.startswith(("benchmarks/core/", "benchmarks/diagnostics/")):
        return "compatibility/execution"
    for prefix in ("compatibility/execution", "compatibility/explain"):
        if rel.startswith(prefix + "/"):
            return prefix
    for prefix in ("execution", "explain"):
        if rel.startswith(prefix + "/"):
            parts = rel.split("/")
            if len(parts) >= 2:
                return f"{prefix}/{parts[1]}"
    return None


def _normalize_sql(sql: str) -> str:
    stripped = re.sub(r"--[^\n]*", "", sql)
    return " ".join(stripped.split()).lower()


def _collect_slt_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if "scratch" in path.relative_to(root).parts:
            continue
        if path.name.endswith((".slt", ".slt.part")):
            files.append(path)
    return files


def check_or_fix(root: Path, fix: bool = False) -> tuple[int, list[str]]:
    """Validate (and optionally rewrite) synced SQL blocks under `root`.

    Returns `(fixed_file_count, messages)` where `messages` is non-empty on error/drift.
    """
    messages: list[str] = []
    parsed_files: dict[str, tuple[Path, list[str], bool, list[SltCommand]]] = {}
    owners: dict[tuple[str, str], tuple[list[str], bool]] = {}

    for path in _collect_slt_files(root):
        rel = path.relative_to(root).as_posix()
        raw = path.read_text(encoding="utf-8")
        trailing_nl = raw.endswith("\n")
        lines = raw.splitlines()
        commands, parse_errors = _parse_slt_file(rel, lines)
        messages.extend(parse_errors)
        parsed_files[rel] = (path, lines, trailing_nl, commands)

        by_case: dict[str, list[SltCommand]] = {}
        for cmd in commands:
            sql_text = "\n".join(cmd.sql_lines)
            if "/* DERIVED_QUERY */" in sql_text and not (fix and cmd.sync is not None):
                messages.append(
                    f"{rel}:{cmd.header_line}: stale DERIVED_QUERY placeholder must be replaced with real SQL"
                )
            if cmd.case_id is not None:
                by_case.setdefault(cmd.case_id, []).append(cmd)

        for cid, case_cmds in by_case.items():
            mr_cmds = [c for c in case_cmds if MR_RE.search("\n".join(c.sql_lines))]
            if len(mr_cmds) > 1:
                messages.append(
                    f"{rel}:{mr_cmds[1].header_line}: CASE_ID '{cid}' owns multiple MATCH_RECOGNIZE commands"
                )
                continue
            chosen = mr_cmds[0] if mr_cmds else (case_cmds[0] if len(case_cmds) == 1 else None)
            if chosen is not None:
                owners[(rel, cid)] = (chosen.sql_lines, chosen.sync is not None)

    seen_authored: dict[tuple[str, str], tuple[str, int, str | None]] = {}
    fixed_files = 0

    for rel, (path, lines, trailing_nl, commands) in parsed_files.items():
        domain = _domain_for(rel)
        replacements: list[tuple[int, int, list[str]]] = []

        for cmd in commands:
            if cmd.sync is None:
                if domain is not None:
                    sql_text = "\n".join(cmd.sql_lines).strip()
                    if MR_RE.search(sql_text):
                        key = (domain, _normalize_sql(sql_text))
                        existing = seen_authored.get(key)
                        if existing is not None:
                            other_rel, other_line, other_id = existing
                            messages.append(
                                f"{rel}:{cmd.header_line}: duplicates authored MATCH_RECOGNIZE SQL from "
                                f"{other_rel}:{other_line} ({other_id or 'unnamed'}) in domain '{domain}'; "
                                f"use # SYNC_SQL: or # SYNC_EXPLAIN:"
                            )
                        else:
                            seen_authored[key] = (rel, cmd.header_line, cmd.case_id)
                continue

            sync = cmd.sync
            if sync.target_rel == rel and sync.target_id == cmd.case_id:
                messages.append(
                    f"{rel}:{sync.line}: {sync.kind} cannot reference its own CASE_ID '{cmd.case_id}'"
                )
                continue
            owner = owners.get((sync.target_rel, sync.target_id))
            if owner is None:
                messages.append(
                    f"{rel}:{sync.line}: {sync.kind} target '{sync.target_rel}#{sync.target_id}' not found"
                )
                continue
            owner_sql_lines, owner_is_synced = owner
            if owner_is_synced:
                messages.append(
                    f"{rel}:{sync.line}: chained {sync.kind} target '{sync.target_rel}#{sync.target_id}' is itself synced"
                )
                continue

            expected = "\n".join(owner_sql_lines).strip()
            if sync.kind == "SYNC_EXPLAIN":
                expected = f"EXPLAIN {expected}"
            if _header_needs_semicolon(cmd.header):
                expected = _ensure_semicolon(expected)
            expected_lines = expected.splitlines()

            if cmd.sql_lines != expected_lines:
                if fix:
                    replacements.append((cmd.sql_start, cmd.sql_end, expected_lines))
                else:
                    diff = "".join(
                        difflib.unified_diff(
                            [f"{line}\n" for line in cmd.sql_lines],
                            [f"{line}\n" for line in expected_lines],
                            fromfile=f"{rel}:{cmd.header_line} (actual)",
                            tofile=f"{sync.target_rel}#{sync.target_id} ({sync.kind})",
                        )
                    )
                    messages.append(diff.rstrip("\n"))

        if fix and replacements:
            updated = list(lines)
            for start, end, new_sql in reversed(replacements):
                updated[start:end] = new_sql
            text = "\n".join(updated) + ("\n" if trailing_nl or updated else "")
            path.write_text(text, encoding="utf-8")
            fixed_files += 1

    return fixed_files, messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or sync # SYNC_SQL: / # SYNC_EXPLAIN: blocks in SQLLogicTest files."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Report drift without modifying files (default).")
    mode.add_argument("--fix", action="store_true", help="Rewrite drifted SQL blocks in place.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Path to test_files root.")
    args = parser.parse_args(argv)

    fixed_files, messages = check_or_fix(args.root, fix=args.fix)
    if args.fix and fixed_files:
        print(f"Synced SQL in {fixed_files} file(s).")
    if messages:
        for msg in messages:
            print(msg, file=sys.stderr)
        if not args.fix:
            print(
                "\nRun 'python3 ci/scripts/sync_queries.py --fix' to update drifted SQL blocks.",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
