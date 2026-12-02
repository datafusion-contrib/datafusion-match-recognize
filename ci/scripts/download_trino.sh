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

# Pre-downloads Trino artifacts for CI/offline use.
# These are used by matchtool and Trino compatibility tests.

set -euo pipefail

# Resolve repo root from script location (ci/scripts -> repo root)
SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)"

TRINO_VERSION="$(tr -d '[:space:]' < "$REPO_ROOT/match-recognize-test-utils/trino-version")"
RELEASE_BASE="https://github.com/trinodb/trino/releases/download"
ARTIFACT_DIR="$REPO_ROOT/match-recognize-testing-e2e/test_files/shared/trino-artifacts"
CHECKSUM_FILE="$REPO_ROOT/ci/trino-artifacts-$TRINO_VERSION.sha256"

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

mkdir -p "$ARTIFACT_DIR"
trap 'rm -f "$ARTIFACT_DIR"/.trino-*-"$TRINO_VERSION".*.$$' EXIT

verify_artifact() {
  local artifact_name=$1
  local artifact_path=$2
  local checksum
  checksum="$(awk -v name="$artifact_name" '$2 == name { print $1 }' "$CHECKSUM_FILE")"
  printf '%s  %s\n' "$checksum" "$artifact_path" | "${SHA256_CHECK[@]}"
}

download_and_verify() {
  local artifact_name=$1
  local artifact_path="$ARTIFACT_DIR/$artifact_name"
  local artifact_url="$RELEASE_BASE/$TRINO_VERSION/$artifact_name"
  local temp_path="$ARTIFACT_DIR/.$artifact_name.$$"

  if [ -f "$artifact_path" ]; then
    if verify_artifact "$artifact_name" "$artifact_path"; then
      echo "  -> $artifact_name (cached, checksum verified)"
      return
    fi

    echo "  -> $artifact_name (cached checksum mismatch, re-downloading)"
  else
    echo "  -> $artifact_name"
  fi

  rm -f "$temp_path"
  curl -fL "$artifact_url" -o "$temp_path"
  verify_artifact "$artifact_name" "$temp_path"
  # Stage beside the destination so publishing a verified file is atomic.
  mv -f -- "$temp_path" "$artifact_path"
}

echo "Downloading Trino $TRINO_VERSION artifacts to $ARTIFACT_DIR..."

download_and_verify "trino-server-core-$TRINO_VERSION.tar.gz"
download_and_verify "trino-memory-$TRINO_VERSION.zip"
download_and_verify "trino-tpch-$TRINO_VERSION.zip"
download_and_verify "trino-tpcds-$TRINO_VERSION.zip"

echo "Trino artifacts ready."
