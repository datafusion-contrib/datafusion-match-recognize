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

# Downloads, SHA-256 verifies, and unpacks the pinned Trino server + connectors
# (memory, tpch, tpcds) for matchtool and Trino SQL logic tests.
#
# Environment overrides:
#   TRINO_INSTALL_DIR  Destination install directory (default: target/trino/install)
#   TRINO_ARTIFACT_DIR Pre-seeded/cached archive directory
#                      (default: match-recognize-testing-e2e/test_files/shared/trino-artifacts)

set -euo pipefail

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)"

TRINO_VERSION="$(tr -d '[:space:]' < "$REPO_ROOT/match-recognize-test-utils/trino-version")"
RELEASE_BASE="https://github.com/trinodb/trino/releases/download"
ARTIFACT_DIR="${TRINO_ARTIFACT_DIR:-$REPO_ROOT/match-recognize-testing-e2e/test_files/shared/trino-artifacts}"
INSTALL_DIR="${TRINO_INSTALL_DIR:-$REPO_ROOT/target/trino/install}"
CHECKSUM_FILE="$REPO_ROOT/ci/trino-artifacts-$TRINO_VERSION.sha256"
CONNECTORS=(memory tpch tpcds)

if [ ! -f "$CHECKSUM_FILE" ]; then
  echo "Missing Trino checksum manifest: $CHECKSUM_FILE" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  SHA256_CHECK=(sha256sum -c -)
elif command -v shasum >/dev/null 2>&1; then
  SHA256_CHECK=(shasum -a 256 -c -)
else
  echo "Missing SHA-256 verifier: install sha256sum or shasum" >&2
  exit 1
fi

mkdir -p "$ARTIFACT_DIR" "$(dirname -- "$INSTALL_DIR")"
STAGE_DIR=""
cleanup() {
  rm -f "$ARTIFACT_DIR"/.trino-*-"$TRINO_VERSION".*.$$
  if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf -- "$STAGE_DIR"
  fi
}
trap cleanup EXIT

verify_artifact() {
  local artifact_name=$1
  local artifact_path=$2
  local checksum
  checksum="$(awk -v name="$artifact_name" '$2 == name { print $1 }' "$CHECKSUM_FILE")"
  if [ -z "$checksum" ]; then
    echo "Missing checksum entry for $artifact_name in $CHECKSUM_FILE" >&2
    return 1
  fi
  printf '%s  %s\n' "$checksum" "$artifact_path" | "${SHA256_CHECK[@]}" >/dev/null
}

resolve_artifact() {
  local artifact_name=$1
  local artifact_path="$ARTIFACT_DIR/$artifact_name"
  local artifact_url="$RELEASE_BASE/$TRINO_VERSION/$artifact_name"
  local temp_path="$ARTIFACT_DIR/.$artifact_name.$$"

  if [ -f "$artifact_path" ] && verify_artifact "$artifact_name" "$artifact_path"; then
    echo "  -> $artifact_name (cached, checksum verified)"
    return
  fi

  if [ -f "/opt/trino/$artifact_name" ] && verify_artifact "$artifact_name" "/opt/trino/$artifact_name"; then
    echo "  -> $artifact_name (copied from /opt/trino, checksum verified)"
    cp -- "/opt/trino/$artifact_name" "$temp_path"
    verify_artifact "$artifact_name" "$temp_path"
    mv -f -- "$temp_path" "$artifact_path"
    return
  fi

  if [ -f "$artifact_path" ]; then
    echo "  -> $artifact_name (cached checksum mismatch, re-downloading)"
  else
    echo "  -> $artifact_name (downloading)"
  fi

  rm -f "$temp_path"
  curl -fL "$artifact_url" -o "$temp_path"
  verify_artifact "$artifact_name" "$temp_path"
  mv -f -- "$temp_path" "$artifact_path"
}

echo "Preparing Trino $TRINO_VERSION artifacts in $ARTIFACT_DIR..."

CORE_ARCHIVE="trino-server-core-$TRINO_VERSION.tar.gz"
resolve_artifact "$CORE_ARCHIVE"
for connector in "${CONNECTORS[@]}"; do
  resolve_artifact "trino-$connector-$TRINO_VERSION.zip"
done

install_ready() {
  [ -f "$INSTALL_DIR/.trino-version" ] || return 1
  [ "$(tr -d '[:space:]' < "$INSTALL_DIR/.trino-version")" = "$TRINO_VERSION" ] || return 1
  [ -d "$INSTALL_DIR/lib" ] || return 1
  for connector in "${CONNECTORS[@]}"; do
    [ -d "$INSTALL_DIR/plugin/$connector" ] || return 1
  done
  return 0
}

if install_ready; then
  echo "Trino $TRINO_VERSION installation already up to date at $INSTALL_DIR."
  exit 0
fi

echo "Unpacking Trino $TRINO_VERSION into $INSTALL_DIR..."
STAGE_DIR="$(mktemp -d "$(dirname -- "$INSTALL_DIR")/.trino-install-stage.XXXXXX")"

tar -xzf "$ARTIFACT_DIR/$CORE_ARCHIVE" --strip-components=1 -C "$STAGE_DIR"
mkdir -p "$STAGE_DIR/plugin"
# Remove empty plugin stub directories shipped by server-core so Trino loads cleanly.
find "$STAGE_DIR/plugin" -mindepth 1 -maxdepth 1 -type d -empty -delete

for connector in "${CONNECTORS[@]}"; do
  zip_path="$ARTIFACT_DIR/trino-$connector-$TRINO_VERSION.zip"
  dest_dir="$STAGE_DIR/plugin/$connector"
  python3 -B - "$zip_path" "$dest_dir" <<'PY'
import pathlib, shutil, sys, tempfile, zipfile

zip_path = pathlib.Path(sys.argv[1])
dest_dir = pathlib.Path(sys.argv[2])

with tempfile.TemporaryDirectory(dir=dest_dir.parent) as tmp:
    tmp_path = pathlib.Path(tmp)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            member_path = pathlib.PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe zip entry path: {member.filename}")
            zf.extract(member, tmp_path)
    entries = list(tmp_path.iterdir())
    source = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp_path
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.move(str(source), str(dest_dir))
PY
done

printf '%s\n' "$TRINO_VERSION" > "$STAGE_DIR/.trino-version"
rm -rf -- "$INSTALL_DIR"
mv -- "$STAGE_DIR" "$INSTALL_DIR"
STAGE_DIR=""

echo "Trino $TRINO_VERSION ready at $INSTALL_DIR."
