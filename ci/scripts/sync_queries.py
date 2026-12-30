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
import difflib
from pathlib import Path
import re
import sys

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "match-recognize-testing-e2e/test_files"
MR_RE = re.compile(r"\bMATCH_RECOGNIZE\s*\(", re.IGNORECASE)
SYNC_RE = re.compile(r"^#\s*(SYNC_SQL|SYNC_EXPLAIN):\s*(.*)$")
BOUNDARY_RE = re.compile(r"''|\"\"|--|/\*|\*/|['\"]")
COMMENT_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*.*?\*/", re.DOTALL)
LEGACY = ("# QUERY_FROM_CASE:", "# QUERY_FROM_FILE:", "# QUERY_LOCAL:", "# DIMENSIONS:")


def _ensure_semicolon(sql: str) -> str:
    code = COMMENT_RE.sub(lambda m: m.group(0) if m.group(0)[0] in "'\"" else "", sql)
    if code.rstrip().endswith(";"):
        return sql
    toks = COMMENT_RE.findall(sql.splitlines()[-1])
    return f"{sql}\n;" if toks and toks[-1].startswith("--") else f"{sql};"


def _domain_for(rel: str) -> str | None:
    if rel.startswith(("benchmarks/core/", "benchmarks/diagnostics/", "compatibility/execution/")):
        return "compatibility/execution"
    if rel.startswith("compatibility/explain/"):
        return "compatibility/explain"
    parts = rel.split("/")
    return f"{parts[0]}/{parts[1]}" if len(parts) > 2 and parts[0] in ("execution", "explain") else None


def _parse_slt(rel: str, lines: list[str]) -> tuple[list[tuple], list[str]]:
    cmds, errs, case_id, sync, i, n = [], [], None, None, 0, len(lines)
    while i < n:
        s = lines[i].strip()
        if s.startswith("# CASE_ID:"):
            if sync:
                errs.append(f"{rel}:{sync[3]}: {sync[0]} must precede a command")
                sync = None
            case_id = s.split(":", 1)[1].strip() or None
        elif s.startswith(LEGACY):
            errs.append(f"{rel}:{i + 1}: obsolete directive '{s}'; use # SYNC_SQL: or # SYNC_EXPLAIN:")
        elif m := SYNC_RE.match(s):
            kind, val = m.group(1), m.group(2).strip()
            t_rel, sep, t_id = (x.strip() for x in val.partition("#"))
            t_rel = t_rel.replace("\\", "/")
            if sync or not (sep and t_rel and t_id) or t_rel.startswith("/") or ".." in Path(t_rel).parts:
                errs.append(f"{rel}:{i + 1}: invalid or duplicate {kind} directive '{val}'")
            else:
                sync = (kind, t_rel, t_id, i + 1)
        elif (toks := s.split()) and toks[0] in ("query", "statement"):
            hline, ok_query, i = i + 1, toks[0] == "query" and toks[1:2] != ["error"], i + 1
            start, quote, depth = i, None, 0
            while i < n and not ((quote is None and depth == 0 and lines[i] == "----") or (not ok_query and lines[i] == "")):
                for tok in BOUNDARY_RE.findall(lines[i]):
                    if quote:
                        quote = None if tok == quote else quote
                    elif depth:
                        depth += (tok == "/*") - (tok == "*/")
                    elif tok == "--":
                        break
                    elif tok == "/*":
                        depth = 1
                    elif tok in ("'", '"'):
                        quote = tok
                i += 1
            cmds.append((case_id, hline, toks, start, i, lines[start:i], sync))
            sync = None
            if i < n and lines[i] == "----":
                i, blanks = i + 1, 0
                while i < n and blanks < (1 if ok_query else 2):
                    blanks, i = (blanks + 1 if lines[i] == "" else 0), i + 1
            continue
        i += 1
    if sync:
        errs.append(f"{rel}:{sync[3]}: {sync[0]} has no following command")
    return cmds, errs


def check_or_fix(root: Path, fix: bool = False) -> tuple[int, list[str]]:
    """Validate (and optionally rewrite) synced SQL blocks under `root`."""
    msgs, parsed, owners, seen, fixed = [], {}, {}, {}, 0
    for path in sorted(root.rglob("*.slt*")):
        if not path.is_file() or "scratch" in path.relative_to(root).parts or not path.name.endswith((".slt", ".slt.part")):
            continue
        rel, raw = path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        cmds, errs = _parse_slt(rel, lines)
        msgs.extend(errs)
        parsed[rel] = (path, lines, raw.endswith("\n"), cmds)
        by_case: dict[str, list[tuple]] = {}
        for cmd in cmds:
            if "/* DERIVED_QUERY */" in "\n".join(cmd[5]) and not (fix and cmd[6]):
                msgs.append(f"{rel}:{cmd[1]}: stale DERIVED_QUERY placeholder")
            if cmd[0]:
                by_case.setdefault(cmd[0], []).append(cmd)
        for cid, grp in by_case.items():
            mr = [c for c in grp if MR_RE.search("\n".join(c[5]))]
            if len(mr) > 1:
                msgs.append(f"{rel}:{mr[1][1]}: CASE_ID '{cid}' owns multiple MATCH_RECOGNIZE commands")
            elif chosen := (mr[0] if mr else grp[0] if len(grp) == 1 else None):
                owners[(rel, cid)] = (chosen[5], chosen[6] is not None)

    for rel, (path, lines, trailing_nl, cmds) in parsed.items():
        domain, edits = _domain_for(rel), []
        for cid, hline, toks, start, end, sql_lines, sync in cmds:
            if sync is None:
                sql = "\n".join(sql_lines).strip()
                if domain and MR_RE.search(sql):
                    key = (domain, " ".join(re.sub(r"--[^\n]*", "", sql).split()).lower())
                    if (prev := seen.setdefault(key, (rel, hline, cid))) != (rel, hline, cid):
                        msgs.append(f"{rel}:{hline}: duplicates authored MATCH_RECOGNIZE SQL from {prev[0]}:{prev[1]} ({prev[2] or 'unnamed'}) in domain '{domain}'")
                continue
            kind, t_rel, t_id, sline = sync
            owner = owners.get((t_rel, t_id))
            if t_rel == rel and t_id == cid:
                msgs.append(f"{rel}:{sline}: {kind} cannot reference its own CASE_ID '{cid}'")
            elif owner is None or owner[1]:
                msgs.append(f"{rel}:{sline}: {kind} target '{t_rel}#{t_id}' {'not found' if owner is None else 'is itself synced (chained)'}")
            else:
                expected = "\n".join(owner[0]).strip()
                expected = f"EXPLAIN {expected}" if kind == "SYNC_EXPLAIN" else expected
                if toks[0] == "statement" or toks[:2] == ["query", "error"]:
                    expected = _ensure_semicolon(expected)
                exp_lines = expected.splitlines()
                if sql_lines != exp_lines:
                    if fix:
                        edits.append((start, end, exp_lines))
                    else:
                        msgs.append("".join(difflib.unified_diff([f"{x}\n" for x in sql_lines], [f"{x}\n" for x in exp_lines], fromfile=f"{rel}:{hline}", tofile=f"{t_rel}#{t_id}")).rstrip("\n"))
        if fix and edits:
            updated = list(lines)
            for start, end, new_sql in reversed(edits):
                updated[start:end] = new_sql
            path.write_text("\n".join(updated) + ("\n" if trailing_nl or updated else ""), encoding="utf-8")
            fixed += 1
    return fixed, msgs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check or sync # SYNC_SQL: / # SYNC_EXPLAIN: blocks.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Report drift (default).")
    mode.add_argument("--fix", action="store_true", help="Rewrite drifted SQL blocks in place.")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args(argv)
    fixed, msgs = check_or_fix(args.root, fix=args.fix)
    if args.fix and fixed:
        print(f"Synced SQL in {fixed} file(s).")
    if msgs:
        print("\n".join(msgs), file=sys.stderr)
        if not args.fix:
            print("\nRun 'python3 ci/scripts/sync_queries.py --fix' to update drifted SQL blocks.", file=sys.stderr)
    return 1 if msgs else 0


if __name__ == "__main__":
    raise SystemExit(main())
