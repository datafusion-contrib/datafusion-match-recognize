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

"""Exercise the optional live DuckDB worker with its isolated Python environment."""

import base64
import datetime
from decimal import Decimal
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

WORKER = Path(__file__).resolve().parents[2] / (
    "sql-testing/src/engines/duckdb/duckdb_worker.py"
)
SPEC = importlib.util.spec_from_file_location("duckdb_worker", WORKER)
MODULE = importlib.util.module_from_spec(SPEC)
_prev_dont_write_bytecode = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    SPEC.loader.exec_module(MODULE)
finally:
    sys.dont_write_bytecode = _prev_dont_write_bytecode


class DuckDbWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("duckdb") is None:
            raise unittest.SkipTest("Run with target/duckdb/venv/bin/python after setup_duckdb.sh")

    def setUp(self):
        self.worker = MODULE.DuckDbWorker()
        self.addCleanup(lambda: self.worker.connection.close())
        self.worker.setup({"tables": {}, "threads": 2})

    def query(self, sql, mode="full", timeout=10):
        return self.worker.query({
            "sql": sql, "mode": mode, "timeout_seconds": timeout,
        })

    def table(self, response):
        import pyarrow as pa

        self.assertTrue(response["ok"], response)
        return pa.ipc.open_stream(base64.b64decode(response["ipc_base64"])).read_all()

    def test_typed_values_preserve_precision_numeric_text_temporal_and_nulls(self):
        result = self.query("""
            SELECT '001' AS label, 123456789012345678901234567890::HUGEINT AS big,
                   1.2300::DECIMAL(15,4) AS amount, 1.25::DOUBLE AS ratio,
                   true AS flag, NULL::INTEGER AS absent,
                   TIMESTAMP_NS '2024-01-01 00:00:00.123456789' AS nanos,
                   TIMESTAMP '2024-01-01 00:00:00.000100' AS micros,
                   DATE '2024-01-01' AS day,
                   [1, NULL, 3] AS nested, '\\x01\\xff'::BLOB AS binary
        """)
        table = self.table(result)
        self.assertEqual(table["label"].to_pylist(), ["001"])
        self.assertEqual(table["big"].to_pylist(), [Decimal("123456789012345678901234567890")])
        self.assertEqual(table["amount"].to_pylist(), [Decimal("1.2300")])
        self.assertEqual(table["ratio"].to_pylist(), [1.25])
        self.assertEqual(table["flag"].to_pylist(), [True])
        self.assertEqual(table["absent"].to_pylist(), [None])
        self.assertEqual(table["nanos"].cast("int64").to_pylist(), [1704067200123456789])
        self.assertEqual(table["micros"].cast("int64").to_pylist(), [1704067200000100])
        self.assertEqual(table["day"].to_pylist(), [datetime.date(2024, 1, 1)])
        self.assertEqual(table["nested"].to_pylist(), [[1, None, 3]])
        self.assertEqual(table["binary"].to_pylist(), [b"\x01\xff"])
        empty = self.query("SELECT 1.23::DECIMAL(10,2) AS amount WHERE false")
        empty_table = self.table(empty)
        self.assertEqual(empty_table.num_rows, 0)
        self.assertEqual(str(empty_table.schema.field("amount").type), "decimal128(10, 2)")

    def test_match_aware_query_and_statement_state_work_in_all_output_modes(self):
        self.assertTrue(self.query(
            "CREATE TEMP TABLE events AS SELECT * FROM (VALUES (1,2),(2,3),(3,7)) t(ts,v)",
            "benchmark",
        )["ok"])
        sql = """SELECT n FROM events MATCH_RECOGNIZE (
            ORDER BY ts MEASURES COUNT(*) AS n
            ONE ROW PER MATCH PATTERN(A+)
            DEFINE A AS SUM(A.v) <= 5
        )"""
        full = self.query(sql)
        self.assertTrue(full["ok"], full)
        self.assertEqual(self.table(full).to_pylist(), [{"n": 2}])
        self.assertEqual(self.query(sql, "benchmark")["row_count"], 1)
        for mode in ("explain", "analyze"):
            result = self.query(sql, mode)
            self.assertTrue(result["ok"], result)
            self.assertIn("Window", result["explain_output"])

    def test_timeout_and_query_error_do_not_poison_the_persistent_session(self):
        result = self.query(
            "SELECT sum(a.i * b.i) FROM range(100000000) a(i), range(100000000) b(i)",
            "benchmark", 0.02,
        )
        self.assertFalse(result["ok"], result)
        self.assertTrue(result["timed_out"], result)
        self.assertEqual(self.table(self.query("SELECT 7 AS alive")).to_pylist(), [{"alive": 7}])
        result = self.query("SELECT missing FROM no_table")
        self.assertFalse(result["ok"], result)
        self.assertFalse(result["timed_out"], result)
        self.assertEqual(self.table(self.query("SELECT 8 AS alive")).to_pylist(), [{"alive": 8}])

    def test_optional_and_reluctant_quantifiers_use_execute_fallback_while_rejecting_unbound_params(self):
        sql = """
            WITH events(ts, v) AS (VALUES (1, 1), (2, 10), (3, 1))
            SELECT start_ts, n FROM events MATCH_RECOGNIZE (
                ORDER BY ts
                MEASURES FIRST(ts) AS start_ts, COUNT(*) AS n
                ONE ROW PER MATCH
                PATTERN (A B? A*?)
                DEFINE A AS v < 5, B AS v >= 5
            )
            ORDER BY start_ts
        """
        full = self.query(sql, "full")
        self.assertTrue(full["ok"], full)
        self.assertTrue(full["has_result"])
        self.assertEqual(
            self.table(full).to_pylist(),
            [{"start_ts": 1, "n": 2}, {"start_ts": 3, "n": 1}],
        )
        self.assertEqual(full["column_types"], ["INTEGER", "BIGINT"])
        explain = self.query(sql, "explain")
        self.assertTrue(explain["ok"], explain)
        self.assertIn("Window", explain["explain_output"])

        unbound = self.query("SELECT ?", "full")
        self.assertFalse(unbound["ok"], unbound)
        self.assertIn("Values were not provided", unbound["error"])

    def test_reset_isolates_session_tables_and_tracks_has_result(self):
        self.assertTrue(self.query("CREATE TABLE local_t (x INT)", "full")["ok"])
        self.assertTrue(self.query("INSERT INTO local_t VALUES (42)", "full")["ok"])
        self.assertEqual(self.table(self.query("SELECT x FROM local_t")).to_pylist(), [{"x": 42}])
        dropped = self.query("DROP TABLE local_t", "full")
        self.assertTrue(dropped["ok"], dropped)
        noop = self.query("-- comment only", "full")
        self.assertTrue(noop["ok"], noop)
        self.assertFalse(noop["has_result"])

        self.assertTrue(self.query("CREATE TABLE leaked (x INT)", "full")["ok"])
        reset = self.worker.reset({"tables": {}, "threads": 2})
        self.assertTrue(reset["ok"], reset)
        after_reset = self.query("SELECT * FROM leaked", "full")
        self.assertFalse(after_reset["ok"], after_reset)

    def test_ndjson_session_handles_errors_native_output_and_quoted_paths(self):
        with tempfile.TemporaryDirectory(prefix="duckdb's input ") as directory:
            parquet = Path(directory) / "data.parquet"
            parquet_v2 = Path(directory) / "data'2.parquet"
            self.worker.connection.sql("SELECT 11 AS value").write_parquet(str(parquet))
            self.worker.connection.sql("SELECT 22 AS value").write_parquet(str(parquet_v2))
            commands = [
                {"op": "setup", "tables": {"strange\"table": str(parquet)}, "threads": 1},
                {"op": "query", "sql": "SELECT * FROM no_table", "mode": "full"},
                {
                    "op": "query", "mode": "benchmark",
                    "sql": "COPY (SELECT 123 AS answer) TO STDOUT (FORMAT CSV, HEADER)",
                },
                {"op": "query", "sql": 'SELECT * FROM "strange""table"', "mode": "full"},
                {"op": "rebind_table", "name": "strange\"table", "path": str(parquet_v2)},
                {"op": "query", "sql": "SELECT value, 'café' AS label FROM \"strange\"\"table\"", "mode": "full"},
            ]
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "ascii"
            process = subprocess.run(
                [sys.executable, "-u", str(WORKER)],
                input="".join(json.dumps(command, ensure_ascii=False) + "\n" for command in commands),
                capture_output=True, text=True, encoding="utf-8", env=env, timeout=20, check=True,
            )
            results = [json.loads(line) for line in process.stdout.splitlines()]
            self.assertEqual(len(results), len(commands))
            self.assertTrue(results[0]["ok"], results)
            self.assertTrue(results[0]["source_id"], results)
            self.assertFalse(results[1]["ok"], results)
            self.assertTrue(results[2]["ok"], results)
            self.assertIn("answer\n123\n", process.stderr)
            self.assertEqual(self.table(results[3]).to_pylist(), [{"value": 11}])
            self.assertTrue(results[4]["ok"], results)
            self.assertEqual(
                self.table(results[5]).to_pylist(),
                [{"value": 22, "label": "café"}],
            )


class DuckDbWorkerStartupTests(unittest.TestCase):
    def test_startup_failure_reads_first_request_and_replies_with_json_error(self):
        cases = [
            ("ImportError", "simulated missing duckdb"),
            ("OSError", "simulated native duckdb load failure"),
        ]
        for exc_type, message in cases:
            with self.subTest(exc_type=exc_type), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "duckdb.py").write_text(
                    f"raise {exc_type}({message!r})\n", encoding="utf-8"
                )
                env = os.environ.copy()
                env["PYTHONPATH"] = directory
                env.pop("PYTHONSAFEPATH", None)
                process = subprocess.Popen(
                    [sys.executable, "-u", str(WORKER)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
                try:
                    # Worker must stay alive waiting for the first stdin request rather than
                    # exiting immediately and causing the caller's write to fail with BrokenPipeError.
                    with self.assertRaises(subprocess.TimeoutExpired):
                        process.wait(timeout=0.15)
                    request = json.dumps({"op": "setup", "tables": {}, "threads": 1}) + "\n"
                    process.stdin.write(request.encode("utf-8"))
                    process.stdin.flush()
                    exit_code = process.wait(timeout=5)
                    reply_line = process.stdout.readline().decode("utf-8")
                    trailing_stdout = process.stdout.read()
                    stderr = process.stderr.read()
                    self.assertTrue(
                        reply_line.endswith("\n"),
                        stderr.decode("utf-8", errors="replace"),
                    )
                    self.assertEqual(
                        json.loads(reply_line),
                        {"ok": False, "error": message, "timed_out": False},
                    )
                    self.assertEqual(exit_code, 1)
                    self.assertEqual(trailing_stdout, b"")
                    self.assertEqual(stderr, b"")
                finally:
                    if process.poll() is None:
                        process.kill()
                    for pipe in (process.stdin, process.stdout, process.stderr):
                        if pipe is not None:
                            pipe.close()
                    process.wait(timeout=5)


class DuckDbWorkerExecuteApiTests(unittest.TestCase):
    def test_use_execute_api_routes_queries_directly_to_execute_and_resets_default(self):
        class FakeError(Exception):
            pass

        class FakeCursor:
            description = [("v", "INTEGER")]

            def fetchall(self):
                return [(42,)]

        class FakeConnection:
            def __init__(self):
                self.sql_calls = []
                self.execute_calls = []
                self.closed = False

            def execute(self, sql, params=None):
                self.execute_calls.append((sql, params))
                return FakeCursor()

            def sql(self, sql):
                self.sql_calls.append(sql)
                if "pragma_version" in sql:
                    return FakeCursor()
                return FakeCursor()

            def close(self):
                self.closed = True

        class FakeDuckDb:
            __version__ = "0.0.0-test"
            Error = FakeError
            InvalidInputException = FakeError

            def __init__(self):
                self.connections = []

            def connect(self):
                conn = FakeConnection()
                self.connections.append(conn)
                return conn

        fake_duckdb = FakeDuckDb()
        worker = MODULE.DuckDbWorker.__new__(MODULE.DuckDbWorker)
        worker.duckdb = fake_duckdb
        worker.connection = fake_duckdb.connect()
        worker._verified = False
        worker._use_execute_api = False

        setup_resp = worker.setup(
            {
                "tables": {},
                "threads": 2,
                "use_execute_api": True,
                "verify_sql": "SELECT 42",
            }
        )
        self.assertTrue(setup_resp["ok"])
        self.assertTrue(worker._use_execute_api)
        self.assertIn(("SELECT 42", None), worker.connection.execute_calls)
        self.assertNotIn("SELECT 42", worker.connection.sql_calls)

        calls = []
        original_fallback = worker._run_execute_fallback
        original_relation = worker._run_relation
        worker._run_execute_fallback = lambda sql, mode: (
            calls.append(("execute", sql, mode)),
            ({"row_count": 1, "has_result": True}, None, []),
        )[1]
        worker._run_relation = lambda rel, mode: (
            calls.append(("relation", rel, mode)),
            ({"row_count": 1, "has_result": True}, None, []),
        )[1]
        try:
            resp = worker.query({"sql": "SELECT 1", "mode": "benchmark"})
            self.assertTrue(resp["ok"], resp)
            self.assertEqual(calls, [("execute", "SELECT 1", "benchmark")])
            self.assertEqual(
                [q for q in worker.connection.sql_calls if "pragma_version" not in q],
                [],
            )

            # Reset without use_execute_api restores the default relation path,
            # including routing verify_sql via connection.sql().
            reset_resp = worker.reset(
                {"tables": {}, "threads": 2, "verify_sql": "SELECT 99"}
            )
            self.assertTrue(reset_resp["ok"])
            self.assertFalse(worker._use_execute_api)
            self.assertIn("SELECT 99", worker.connection.sql_calls)
            self.assertNotIn(("SELECT 99", None), worker.connection.execute_calls)
            calls.clear()
            resp2 = worker.query({"sql": "SELECT 2", "mode": "benchmark"})
            self.assertTrue(resp2["ok"], resp2)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "relation")
        finally:
            worker._run_execute_fallback = original_fallback
            worker._run_relation = original_relation


if __name__ == "__main__":
    unittest.main()
