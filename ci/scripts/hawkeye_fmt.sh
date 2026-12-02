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

set -e

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)"
# shellcheck source=../tool-versions.env
. "$ROOT/ci/tool-versions.env"

if command -v hawkeye >/dev/null 2>&1; then
  CMD="$(command -v hawkeye)"
elif [ -x "$HOME/.cargo/bin/hawkeye" ]; then
  CMD="$HOME/.cargo/bin/hawkeye"
else
  echo "hawkeye not found. Install it with 'cargo install --locked hawkeye@$HAWKEYE_VERSION'." >&2
  echo "If already installed, add '$HOME/.cargo/bin' to PATH." >&2
  exit 127
fi

VERSION_OUTPUT="$("$CMD" --version)"
# Hawkeye 6 prints a `version:` line; newer releases use `hawkeye <version>`.
FOUND_VERSION="$(printf '%s\n' "$VERSION_OUTPUT" | awk '$1 == "version:" || $1 == "hawkeye" && NF == 2 { print $2; exit }')"
if [ "$FOUND_VERSION" != "$HAWKEYE_VERSION" ]; then
  echo "hawkeye version '${FOUND_VERSION:-unknown}' does not match pinned version '$HAWKEYE_VERSION'." >&2
  echo "Install it with 'cargo install --locked hawkeye@$HAWKEYE_VERSION'." >&2
  exit 1
fi

echo "$CMD check"
"$CMD" check || {
  echo "===================================================="
  echo "Check failed! Run '$CMD format' to fix formatting"
  echo "===================================================="
  exit 1
}
