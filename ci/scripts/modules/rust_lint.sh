#!/bin/bash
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

# Feature-independent source checks shared by CI and local contributor runs.

set -e

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)"
# shellcheck source=../../tool-versions.env
. "$ROOT/ci/tool-versions.env"

if ! command -v taplo >/dev/null 2>&1; then
    echo "Installing taplo-cli $TAPLO_VERSION using cargo"
    cargo install --locked "taplo-cli@$TAPLO_VERSION"
fi

run_fmt_check() {
    local fix_cmd="$1"
    shift
    echo "$*"
    if ! "$@"; then
        echo "===================================================="
        echo "Check failed! Run '$fix_cmd' to fix formatting"
        echo "===================================================="
        exit 1
    fi
}

"$ROOT/ci/scripts/hawkeye_fmt.sh"
run_fmt_check "cargo fmt --all" cargo fmt --all -- --check
run_fmt_check "taplo format" taplo format --check
run_fmt_check "python3 ci/scripts/sync_queries.py --fix" python3 -B "$ROOT/ci/scripts/sync_queries.py" --check
