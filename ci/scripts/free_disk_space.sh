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

# Script to free up disk space on CI systems.
# Adapted from: https://github.com/apache/flink/blob/02d30ace69dc18555a5085eccf70ee884e73a16e/tools/azure-pipelines/free_disk_space.sh

set -euo pipefail

echo "CI disk space before cleanup"
df -h .

echo "Removing unused runner packages"
sudo apt-get remove -y -qq '^dotnet-.*' || true
sudo apt-get remove -y -qq '^llvm-.*' || true
sudo apt-get remove -y -qq 'php.*' || true
installed_packages=()
for pkg in azure-cli google-cloud-sdk google-cloud-cli google-chrome-stable firefox powershell mono-devel; do
  if [[ "$(dpkg-query -W -f='${Status}\n' "$pkg" 2>/dev/null || true)" == "install ok installed" ]]; then
    installed_packages+=("$pkg")
  fi
done
if [ "${#installed_packages[@]}" -gt 0 ]; then
  sudo apt-get remove -y -qq "${installed_packages[@]}" || true
fi
sudo apt-get autoremove -y -qq
sudo apt-get clean

echo "Removing large directories"
sudo rm -rf /usr/share/dotnet/
sudo rm -rf /usr/local/lib/android/
sudo rm -rf /opt/ghc/
echo "CI disk space after cleanup"
df -h .

