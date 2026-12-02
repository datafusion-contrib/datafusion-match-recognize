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

"""Persistent native DuckDB session for matchtool and SQLTests.

The optional Python environment keeps DuckDB out of the extension's Rust build.
Queries drain Arrow batches without rewriting the SQL. Timings exclude process
startup, setup, result formatting and JSON transport.
"""

import base64
import contextlib
import json
import os
import sys
import threading
import time
import warnings

UNBOUND_PARAMETER_ERROR = "Values were not provided for the following parameters"


class DuckDbWorker:
    def __init__(self):
        import duckdb

        self.duckdb = duckdb
        self.connection = duckdb.connect()
        self._verified_match_recognize = False

    def _bind_parquet_view(self, name, path, replace=False):
        identifier = '"' + name.replace('"', '""') + '"'
        literal = "'" + path.replace("'", "''") + "'"
        action = "CREATE OR REPLACE VIEW" if replace else "CREATE VIEW"
        self.connection.execute(
            f"{action} {identifier} AS SELECT * FROM read_parquet({literal})"
        )

    def setup(self, command):
        self.connection.execute("SET threads = ?", [command["threads"]])
        self.connection.execute("SET TimeZone = 'UTC'")
        self.connection.execute("SET enable_progress_bar = false")
        if not self._verified_match_recognize:
            try:
                self.connection.sql(
                    "SELECT * FROM (VALUES (1)) t(x) MATCH_RECOGNIZE ("
                    "MEASURES COUNT(*) AS n PATTERN (A) DEFINE A AS x = 1)"
                ).fetchall()
            except self.duckdb.Error as error:
                raise RuntimeError(
                    "This DuckDB build lacks native MATCH_RECOGNIZE; "
                    "run ci/scripts/setup_duckdb.sh or select a compatible DUCKDB_PYTHON"
                ) from error
            self._verified_match_recognize = True
        for name, path in command["tables"].items():
            self._bind_parquet_view(name, path)
        source_id = self.connection.sql("SELECT source_id FROM pragma_version()").fetchall()[0][0]
        return {"ok": True, "version": self.duckdb.__version__, "source_id": source_id}

    def reset(self, command):
        self.connection.close()
        self.connection = self.duckdb.connect()
        return self.setup(command)

    @staticmethod
    def _drain_result(source, columns, types, mode, suppress_arrow_warning=False):
        if source is None:
            result = {"row_count": 0, "has_result": False}
            if mode == "full":
                import pyarrow as pa

                return result, pa.schema([]), []
            return result, None, []
        if mode in {"explain", "analyze"}:
            # DuckDB EXPLAIN returns (plan kind, plan text), not just text.
            return (
                {"explain_output": "\n".join(str(row[-1]) for row in source.fetchall())},
                None,
                [],
            )
        row_count = 0
        batches = []
        warning_context = (
            warnings.catch_warnings() if suppress_arrow_warning else contextlib.nullcontext()
        )
        with warning_context:
            if suppress_arrow_warning:
                warnings.simplefilter("ignore", UserWarning)
            with source.to_arrow_reader() as reader:
                schema = reader.schema
                for batch in reader:
                    row_count += batch.num_rows
                    if mode == "full":
                        batches.append(batch)
        result = {"row_count": row_count, "has_result": True}
        if mode == "full":
            result.update(columns=columns, column_types=types)
            return result, schema, batches
        return result, None, []

    def _run_relation(self, relation, mode):
        if relation is None:
            return self._drain_result(None, [], [], mode)
        return self._drain_result(
            relation, relation.columns, [str(data_type) for data_type in relation.types], mode
        )

    def _run_execute_fallback(self, sql, mode):
        # DuckDB Python's connection.sql() misparses MATCH_RECOGNIZE `?` quantifiers
        # (X?, *?, +?, ??, {n,m}?) as unbound SQL parameters. connection.execute()
        # parses them properly while still rejecting genuine unbound `SELECT ?`.
        cursor = self.connection.execute(sql)
        if cursor is None or cursor.description is None:
            return self._drain_result(None, [], [], mode)
        columns = [column[0] for column in cursor.description]
        types = [str(column[1]) for column in cursor.description]
        return self._drain_result(cursor, columns, types, mode, suppress_arrow_warning=True)

    def query(self, command):
        mode = command["mode"]
        if mode not in {"benchmark", "full", "explain", "analyze"}:
            raise ValueError(f"Unknown query mode: {mode}")
        sql = command["sql"]
        if mode in {"explain", "analyze"}:
            sql = ("EXPLAIN ANALYZE " if mode == "analyze" else "EXPLAIN ") + sql

        timed_out = threading.Event()

        def interrupt():
            timed_out.set()
            self.connection.interrupt()

        timeout = command.get("timeout_seconds")
        timer = threading.Timer(timeout, interrupt) if timeout is not None else None
        started = time.perf_counter_ns()
        if timer is not None:
            timer.start()
        try:
            try:
                relation = self.connection.sql(sql)
            except self.duckdb.InvalidInputException as error:
                if UNBOUND_PARAMETER_ERROR not in str(error):
                    raise
                result, schema, batches = self._run_execute_fallback(sql, mode)
            else:
                result, schema, batches = self._run_relation(relation, mode)
            elapsed_ns = time.perf_counter_ns() - started
        except Exception as error:
            return {"ok": False, "error": str(error), "timed_out": timed_out.is_set()}
        finally:
            if timer is not None:
                timer.cancel()
                # An interrupt that outlives this request could kill the next one.
                timer.join()

        if timed_out.is_set():
            return {"ok": False, "error": "DuckDB query timed out", "timed_out": True}
        if mode == "full":
            import pyarrow as pa

            # Send native Arrow values to Rust, which uses the same formatter and
            # comparison categories as DataFusion. Serialization is untimed.
            output = pa.BufferOutputStream()
            with pa.ipc.new_stream(output, schema) as writer:
                for batch in batches:
                    writer.write_batch(batch)
            result["ipc_base64"] = base64.b64encode(output.getvalue()).decode("ascii")
        return {"ok": True, "elapsed_ns": elapsed_ns, **result}

    def rebind_table(self, command):
        self._bind_parquet_view(command["name"], command["path"], replace=True)
        return {"ok": True}

    def dispatch(self, command):
        if command["op"] == "setup":
            return self.setup(command)
        if command["op"] == "reset":
            return self.reset(command)
        if command["op"] == "rebind_table":
            return self.rebind_table(command)
        if command["op"] == "query":
            return self.query(command)
        raise ValueError(f"Unknown operation: {command['op']}")


def main(responses):
    worker = None
    try:
        for raw_line in sys.stdin.buffer:
            try:
                if worker is None:
                    worker = DuckDbWorker()
                response = worker.dispatch(json.loads(raw_line.decode("utf-8")))
            except Exception as error:
                response = {"ok": False, "error": str(error), "timed_out": False}
            print(
                json.dumps(response, ensure_ascii=False, allow_nan=False),
                file=responses, flush=True,
            )
            if worker is None:
                return 1
    finally:
        if worker is not None:
            worker.connection.close()
    return 0


if __name__ == "__main__":
    # Keep native output, including progress bars and COPY TO STDOUT, off the reply pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as responses:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.exit(main(responses))
