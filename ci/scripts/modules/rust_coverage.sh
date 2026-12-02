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

# Publishable-package Rust-test coverage. This excludes execution of the E2E
# and developer-tool packages; the percentage does not describe the SQL suite.
#
# Outputs:
#   target/coverage/html/index.html - Interactive HTML report
#   target/coverage/coverage.json   - Per-file and overall JSON summaries
#   target/coverage/summary.txt     - Text summary
# Set COVERAGE_OUTPUT_DIR to override the default output directory.

set -euo pipefail

echo "Generating publishable-package Rust-test coverage..."
COVERAGE_OUTPUT_DIR="${COVERAGE_OUTPUT_DIR:-target/coverage}"
mkdir -p "$COVERAGE_OUTPUT_DIR"

# Check for cargo-llvm-cov
if ! command -v cargo-llvm-cov &> /dev/null && ! cargo llvm-cov --version &> /dev/null 2>&1; then
    echo "[ERROR] cargo-llvm-cov not installed"
    echo "        Install the version pinned in ci/tool-versions.env"
    exit 1
fi

EXCLUDE_ARGS=()
excluded_packages=$(ci/scripts/modules/workspace_packages.py coverage-excludes)
while IFS= read -r crate; do
    [[ -z "$crate" ]] && continue
    EXCLUDE_ARGS+=(--exclude "$crate")
done <<< "$excluded_packages"

echo "Running publishable-package Rust tests; E2E and developer-tool tests are excluded."

# Instrument and execute the workspace once.
cargo llvm-cov --workspace "${EXCLUDE_ARGS[@]}" --all-features --locked --no-report

# Render every format from the retained instrumentation data.
cargo llvm-cov report --html --output-dir "$COVERAGE_OUTPUT_DIR"

cargo llvm-cov report --json --summary-only --output-path "$COVERAGE_OUTPUT_DIR/coverage.json"

cargo llvm-cov report > "$COVERAGE_OUTPUT_DIR/summary.txt"

echo ""
cat "$COVERAGE_OUTPUT_DIR/summary.txt"

echo ""
echo "✅ Coverage complete!"
echo "   HTML: $COVERAGE_OUTPUT_DIR/html/index.html"
echo "   JSON: $COVERAGE_OUTPUT_DIR/coverage.json"
echo "   Text: $COVERAGE_OUTPUT_DIR/summary.txt"
