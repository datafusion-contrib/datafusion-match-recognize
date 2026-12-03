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

# Check the public facade on the minimum compiler declared by the workspace.
set -euo pipefail
msrv=$(python3 -c 'import pathlib, tomllib; print(tomllib.loads(pathlib.Path("Cargo.toml").read_text())["workspace"]["package"]["rust-version"])')
if ! rustup toolchain list | awk '{print $1}' | grep -q "^${msrv}"; then
    rustup toolchain install "$msrv" --profile minimal
fi
cargo +"$msrv" check --locked -p datafusion-match-recognize --no-default-features
cargo +"$msrv" check --locked -p datafusion-match-recognize --all-features
