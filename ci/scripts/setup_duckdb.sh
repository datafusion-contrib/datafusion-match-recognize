#!/usr/bin/env bash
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

# Install the optional native DuckDB engine without changing system Python.
set -euo pipefail

RUN_TESTS=false
if [[ $# == 1 && $1 == --test ]]; then
  RUN_TESTS=true
elif [[ $# != 0 ]]; then
  echo "Usage: $0 [--test]" >&2
  echo "Creates target/duckdb/venv using DUCKDB_BOOTSTRAP_PYTHON (default: python3)." >&2
  echo "--test also runs the live worker regression suite in that environment." >&2
  exit 1
fi

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)"
DUCKDB_VENV="$REPO_ROOT/target/duckdb/venv"
DUCKDB_BOOTSTRAP_PYTHON="${DUCKDB_BOOTSTRAP_PYTHON:-python3}"

python_identity() {
  "$1" -c '
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("DuckDB setup requires Python 3.11 or newer")

executable = Path(sys.executable)
# Read a venv symlink from disk because pyvenv.cfg can name another interpreter.
base = executable if executable.is_symlink() else Path(sys._base_executable)
print(f"{base.resolve()} (Python {sys.version.split()[0]})")
'
}

bootstrap_identity="$(python_identity "$DUCKDB_BOOTSTRAP_PYTHON")"
if [[ -e "$DUCKDB_VENV/bin/python" || -L "$DUCKDB_VENV/bin/python" ]]; then
  if ! existing_identity="$(python_identity "$DUCKDB_VENV/bin/python")"; then
    printf 'Cannot start the Python in %s. Move the environment aside before rerunning setup.\n' "$DUCKDB_VENV" >&2
    exit 1
  fi
  if [[ "$existing_identity" != "$bootstrap_identity" ]]; then
    printf 'Existing DuckDB Python: %s\nRequested DuckDB Python: %s\nMove %s aside before switching interpreters.\n' \
      "$existing_identity" "$bootstrap_identity" "$DUCKDB_VENV" >&2
    exit 1
  fi
fi

"$DUCKDB_BOOTSTRAP_PYTHON" -m venv "$DUCKDB_VENV"
"$DUCKDB_VENV/bin/python" -m pip --isolated install \
  --disable-pip-version-check --index-url https://pypi.org/simple \
  --require-hashes --only-binary=:all: --no-deps \
  -r "$REPO_ROOT/ci/duckdb-requirements.txt"

"$DUCKDB_VENV/bin/python" - <<'PY'
import duckdb
import pyarrow

with duckdb.connect() as connection:
    result = connection.execute("""
        SELECT * FROM (VALUES (1, 10), (2, 20), (3, 30)) AS input(ts, value)
        MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES FIRST(A.ts) AS first_ts, LAST(A.ts) AS last_ts, COUNT(*) AS n
            ONE ROW PER MATCH
            PATTERN (A+)
            DEFINE A AS value > 0
        )
    """).fetchall()
    if result != [(1, 3, 3)]:
        raise RuntimeError(f"Unexpected native MATCH_RECOGNIZE result: {result!r}")
    batches = connection.sql("SELECT 1 AS value").to_arrow_reader()
    if sum(batch.num_rows for batch in batches) != 1:
        raise RuntimeError("DuckDB Arrow result draining failed")
    version, revision, _ = connection.execute("PRAGMA version").fetchone()
    print(f"Native DuckDB ready: {version}, revision {revision}, PyArrow {pyarrow.__version__}")
PY

echo "Interpreter: $DUCKDB_VENV/bin/python"

if [[ "$RUN_TESTS" == true ]]; then
  "$DUCKDB_VENV/bin/python" "$SCRIPT_DIR/test_duckdb_worker.py"
fi
