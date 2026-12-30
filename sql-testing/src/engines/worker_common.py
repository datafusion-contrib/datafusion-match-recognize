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

"""Shared utilities for persistent JSON-line external engine workers."""

import json
import socket
import sys
import threading


def encode_cell(val):
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop_subprocess(proc, tmp=None, terminate_timeout: float = 5.0) -> None:
    try:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=terminate_timeout)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
    finally:
        if tmp is not None:
            try:
                tmp.cleanup()
            except Exception:
                pass


def run_with_timeout_abort(
    timeout_ms,
    abort_fn,
    run_fn,
    return_rows: bool = True,
) -> dict:
    timeout_ms = int(timeout_ms or 0)
    timed_out = False
    done = threading.Event()
    timer = None
    if timeout_ms > 0:

        def _abort():
            nonlocal timed_out
            if done.is_set():
                return
            timed_out = True
            try:
                abort_fn()
            except Exception:
                pass

        timer = threading.Timer(timeout_ms / 1000.0, _abort)
        timer.daemon = True
        timer.start()

    rows_raw = None
    try:
        try:
            cols, rows_raw, row_count, elapsed_ns = run_fn()
        finally:
            done.set()
            if timer is not None:
                timer.cancel()
                timer.join()
    except Exception:
        if timed_out:
            return {"ok": False, "timed_out": True, "error": "query timed out"}
        raise
    else:
        if timed_out:
            return {"ok": False, "timed_out": True, "error": "query timed out"}
        return {
            "ok": True,
            "columns": cols,
            "rows": (
                [[encode_cell(c) for c in r] for r in rows_raw]
                if return_rows and rows_raw is not None
                else []
            ),
            "row_count": row_count,
            "elapsed_nanos": elapsed_ns,
        }
    finally:
        rows_raw = None


def serve_json_lines(handle_request, on_exit=None) -> None:
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = handle_request(req)
            except Exception as exc:
                resp = {"ok": False, "error": str(exc)}
            req = None
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            resp = None
    finally:
        if on_exit is not None:
            on_exit()
