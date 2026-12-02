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

# Script to free up disk space on CI systems when available space is below a threshold.
# Adapted from: https://github.com/apache/flink/blob/02d30ace69dc18555a5085eccf70ee884e73a16e/tools/azure-pipelines/free_disk_space.sh

set -euo pipefail

MIN_FREE_GB="${CI_MIN_FREE_GB:-40}"
avail_gb="$(df -BG --output=avail . | tail -n 1 | tr -dc '0-9')"

echo "CI disk space before cleanup (${avail_gb}G available, threshold ${MIN_FREE_GB}G)"
df -h .

if [ -n "$avail_gb" ] && [ "$avail_gb" -ge "$MIN_FREE_GB" ]; then
  echo "Available disk space (${avail_gb}G) meets threshold (${MIN_FREE_GB}G); skipping cleanup"
  exit 0
fi

echo "Removing large preinstalled SDK directories"
sudo rm -rf \
  /usr/share/dotnet \
  /usr/local/lib/android \
  /opt/ghc \
  /usr/local/.ghcup \
  /opt/hostedtoolcache/CodeQL

echo "CI disk space after cleanup"
df -h .
