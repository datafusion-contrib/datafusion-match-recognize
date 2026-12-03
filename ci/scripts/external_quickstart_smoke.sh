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

if [ "$#" -eq 0 ]; then
    ADAPTERS="programmatic sql substrait sql-substrait"
else
    for adapter in "$@"; do
        case "$adapter" in
            programmatic|sql|substrait|sql-substrait) ;;
            *)
                printf 'Usage: external_quickstart_smoke.sh [programmatic|sql|substrait|sql-substrait ...]\n' >&2
                exit 2
                ;;
        esac
    done
    ADAPTERS="$*"
fi

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)"
TEMPLATE_DIR="$REPO_ROOT/ci/external-adopter-smoke"
# Cargo.toml.in resolves its local dependencies three levels above this app.
# Use a deterministic directory so sccache hits stay consistent across runs.
APP_DIR="$REPO_ROOT/target/external-adopter-smoke/mr-adopter"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/src" "$APP_DIR/examples"
trap 'rm -rf "$APP_DIR"' EXIT

cp "$TEMPLATE_DIR/Cargo.toml.in" "$APP_DIR/Cargo.toml"
cp "$TEMPLATE_DIR/Cargo.lock" "$APP_DIR/Cargo.lock"
cp "$REPO_ROOT/match-recognize/examples/quickstart.rs" "$APP_DIR/examples/"
cp "$REPO_ROOT/match-recognize/examples/running_count.rs" "$APP_DIR/examples/"

: "${CARGO_TARGET_DIR:=$REPO_ROOT/target}"
export CARGO_TARGET_DIR
cp "$TEMPLATE_DIR/library.rs" "$APP_DIR/src/lib.rs"
cp "$TEMPLATE_DIR/stateful.rs" "$APP_DIR/src/stateful.rs"
for adapters in $ADAPTERS; do
    case "$adapters" in
        programmatic) set -- --no-default-features ;;
        sql) set -- ;;
        substrait) set -- --no-default-features --features substrait ;;
        sql-substrait) set -- --features substrait ;;
    esac
    printf 'Standalone consumer: adapters=%s\n' "$adapters"
    cargo test --quiet --locked --manifest-path "$APP_DIR/Cargo.toml" --lib "$@"
    if [ "$adapters" = sql ]; then
        for example in quickstart running_count; do
            cargo run --quiet --locked --manifest-path "$APP_DIR/Cargo.toml" --example "$example"
        done
    fi
    case "$adapters" in
        programmatic)
            graph="$APP_DIR/$adapters-dependencies.txt"
            cargo tree --locked --manifest-path "$APP_DIR/Cargo.toml" --edges normal,build --prefix none "$@" > "$graph"
            if grep -E 'datafusion-sql|sqlparser' "$graph"; then
                printf 'Programmatic installation contains SQL parser dependencies\n' >&2; exit 1
            fi
            ;;
        substrait)
            features_graph="$APP_DIR/$adapters-features.txt"
            cargo tree --locked --manifest-path "$APP_DIR/Cargo.toml" --edges normal,build --format '{p} [{f}]' --prefix none "$@" > "$features_graph"
            if grep -E '^datafusion-match-recognize .*\[([^]]*,)?sql(,[^]]*)?\]( \(\*\))?$' "$features_graph"; then
                printf 'Substrait-only installation enabled the repository sql feature\n' >&2; exit 1
            fi
            # The pinned upstream datafusion-substrait manifest unconditionally
            # enables datafusion/sql. Disabling our SQL adapter cannot remove it.
            printf 'Substrait-only graph: repository sql feature absent; upstream DataFusion SQL dependencies expected\n'
            ;;
    esac
done
