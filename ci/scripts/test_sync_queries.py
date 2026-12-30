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

"""Unit tests for ci/scripts/sync_queries.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


def _load_sync_queries():
    script_path = Path(__file__).resolve().with_name("sync_queries.py")
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("sync_queries", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["sync_queries"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = prev


sync_queries = _load_sync_queries()


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


class SyncQueriesTest(unittest.TestCase):
    def test_sync_sql_and_sync_explain_check_and_fix(self) -> None:
        owner_sql = (
            "SELECT * FROM t MATCH_RECOGNIZE (\n"
            "    ORDER BY id\n"
            "    PATTERN (A+)\n"
            "    DEFINE A AS id > 0\n"
            ")"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "execution/synthetic/owner.slt": (
                        f"# CASE_ID: EXS-001\nquery I\n{owner_sql}\n----\n1\n"
                    ),
                    "explain/synthetic/derived.slt": (
                        "# CASE_ID: XPS-001\n"
                        "# SYNC_EXPLAIN: execution/synthetic/owner.slt#EXS-001\n"
                        "# Preserve description comment.\n"
                        "query TT\n"
                        "EXPLAIN SELECT stale;\n"
                        "----\n"
                        "logical_plan\n"
                    ),
                    "compatibility/execution/derived.slt": (
                        "# CASE_ID: TCX-001\n"
                        "# SYNC_SQL: execution/synthetic/owner.slt#EXS-001\n"
                        "statement ok\n"
                        "SELECT stale;\n"
                    ),
                },
            )

            fixed, msgs = sync_queries.check_or_fix(root, fix=False)
            self.assertEqual(fixed, 0)
            self.assertEqual(len(msgs), 2)
            self.assertTrue(any("explain/synthetic/derived.slt:4" in m for m in msgs))
            self.assertTrue(any("compatibility/execution/derived.slt:3" in m for m in msgs))

            fixed, msgs = sync_queries.check_or_fix(root, fix=True)
            self.assertEqual(fixed, 2)
            self.assertEqual(msgs, [])

            self.assertEqual(
                (root / "explain/synthetic/derived.slt").read_text(encoding="utf-8"),
                "# CASE_ID: XPS-001\n"
                "# SYNC_EXPLAIN: execution/synthetic/owner.slt#EXS-001\n"
                "# Preserve description comment.\n"
                "query TT\n"
                f"EXPLAIN {owner_sql}\n"
                "----\n"
                "logical_plan\n",
            )
            self.assertEqual(
                (root / "compatibility/execution/derived.slt").read_text(encoding="utf-8"),
                "# CASE_ID: TCX-001\n"
                "# SYNC_SQL: execution/synthetic/owner.slt#EXS-001\n"
                "statement ok\n"
                f"{owner_sql};\n",
            )

            fixed, msgs = sync_queries.check_or_fix(root, fix=False)
            self.assertEqual((fixed, msgs), (0, []))

    def test_statement_semicolon_preserves_trailing_line_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "execution/synthetic/owner.slt": (
                        "# CASE_ID: EXS-001\n"
                        "query I\n"
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true) -- note\n"
                        "----\n"
                        "1\n"
                    ),
                    "explain/synthetic/stmt.slt": (
                        "# CASE_ID: XPS-001\n"
                        "# SYNC_EXPLAIN: execution/synthetic/owner.slt#EXS-001\n"
                        "statement ok\n"
                        "EXPLAIN SELECT 1;\n"
                    ),
                },
            )
            fixed, msgs = sync_queries.check_or_fix(root, fix=True)
            self.assertEqual((fixed, msgs), (1, []))
            self.assertIn(
                "EXPLAIN SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true) -- note\n;\n",
                (root / "explain/synthetic/stmt.slt").read_text(encoding="utf-8"),
            )

    def test_rejects_missing_chained_self_and_legacy_directives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "execution/synthetic/owner.slt": (
                        "# CASE_ID: EXS-001\n"
                        "query I\n"
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n"
                        "----\n1\n\n"
                        "# CASE_ID: EXS-002\n"
                        "# SYNC_SQL: execution/synthetic/owner.slt#EXS-001\n"
                        "query I\n"
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n"
                        "----\n1\n\n"
                        "# CASE_ID: EXS-003\n"
                        "# SYNC_SQL: execution/synthetic/owner.slt#EXS-002\n"
                        "query I\n"
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n"
                        "----\n1\n\n"
                        "# CASE_ID: EXS-004\n"
                        "# SYNC_SQL: execution/synthetic/owner.slt#MISSING\n"
                        "query I\nSELECT 1\n----\n1\n\n"
                        "# CASE_ID: EXS-005\n"
                        "# SYNC_SQL: execution/synthetic/owner.slt#EXS-005\n"
                        "query I\nSELECT 1\n----\n1\n\n"
                        "# CASE_ID: EXS-006\n"
                        "# QUERY_LOCAL: legacy\n"
                        "query I\nSELECT 1\n----\n1\n"
                    )
                },
            )
            _, msgs = sync_queries.check_or_fix(root, fix=False)
            combined = "\n".join(msgs)
            self.assertIn("is itself synced (chained)", combined)
            self.assertIn("not found", combined)
            self.assertIn("cannot reference its own CASE_ID", combined)
            self.assertIn("obsolete directive '# QUERY_LOCAL: legacy'", combined)

    def test_duplicate_authored_match_recognize_guard_and_sync_exemption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "execution/synthetic/a.slt": (
                        "# CASE_ID: EXS-001\n"
                        "query I\n"
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n"
                        "----\n1\n"
                    ),
                    "execution/synthetic/b.slt": (
                        "# CASE_ID: EXS-002\n"
                        "query I\n"
                        "select   *  from t match_recognize (pattern (a) define a as true) -- dup\n"
                        "----\n1\n"
                    ),
                    # Different domain is allowed.
                    "execution/tpch/c.slt": (
                        "# CASE_ID: EXT-001\n"
                        "query I\n"
                        "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n"
                        "----\n1\n"
                    ),
                },
            )
            _, msgs = sync_queries.check_or_fix(root, fix=False)
            self.assertEqual(len(msgs), 1)
            self.assertIn("duplicates authored MATCH_RECOGNIZE SQL", msgs[0])

            # Adding # SYNC_SQL: resolves the duplicate error.
            (root / "execution/synthetic/b.slt").write_text(
                "# CASE_ID: EXS-002\n"
                "# SYNC_SQL: execution/synthetic/a.slt#EXS-001\n"
                "query I\n"
                "SELECT * FROM t MATCH_RECOGNIZE (PATTERN (A) DEFINE A AS true)\n"
                "----\n1\n",
                encoding="utf-8",
            )
            _, msgs = sync_queries.check_or_fix(root, fix=False)
            self.assertEqual(msgs, [])

    def test_ignores_directive_shaped_text_inside_sql_strings_and_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tree(
                root,
                {
                    "execution/synthetic/literals.slt": (
                        "# CASE_ID: EXS-LIT-001\n"
                        "query T\n"
                        "SELECT '# QUERY_LOCAL: not a directive\n----\n# DIMENSIONS: nope';\n"
                        "----\n"
                        "# QUERY_LOCAL: not a directive\n"
                        "# DIMENSIONS: nope\n"
                    )
                },
            )
            _, msgs = sync_queries.check_or_fix(root, fix=False)
            self.assertEqual(msgs, [])


if __name__ == "__main__":
    unittest.main()
