#!/bin/sh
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

set -eu

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)"
PINS="$ROOT/ci/tool-versions.env"

: "${GITHUB_ENV:?GITHUB_ENV must name the workflow environment file}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT must name the workflow output file}"

sed '/^[[:space:]]*#/d; /^[[:space:]]*$/d' "$PINS" >>"$GITHUB_ENV"

rust_version="$(
    sed -n 's/^channel = "\([^"]*\)"$/\1/p' "$ROOT/rust-toolchain.toml"
)"
if [ -z "$rust_version" ]; then
    echo "rust-toolchain.toml does not contain one literal channel" >&2
    exit 1
fi

printf 'rust=%s\n' "$rust_version" >>"$GITHUB_OUTPUT"
