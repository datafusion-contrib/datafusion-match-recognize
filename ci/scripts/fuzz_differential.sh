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

# Seeded local differential fuzzing; build target/release/matchtool first.
set -euo pipefail
mt=${MATCHTOOL:-target/release/matchtool}
grammar=${2:-match-aware}
base=(balanced skip-heavy exclusion-heavy optimizer-heavy boundary-heavy type-surface-heavy metadata-heavy)
case "$grammar" in
  static)
    df=(-e default -e sequential -e datafusion:without-compact-paths -e substrait)
    ;;
  match-aware)
    df=(-e default -e datafusion:deferred-aggregate-evaluation -e 'datafusion:without-compact-paths,without-static-extraction' -e accumulator-backend -e substrait)
    base+=(deferred-heavy)
    ;;
  *) echo "Unknown DEFINE grammar: $grammar" >&2; exit 2 ;;
esac
daily=$(( $(date -u +%s) / 86400 * 10000 ))
case "${1:?usage: fuzz_differential.sh pr|nightly|nightly-trino [static|match-aware]}" in
  pr) seed=1000000; n=60; t=5; eng=("${df[@]}"); prof=("${base[@]}") ;;
  nightly) seed=$daily; n=300; t=15; eng=("${df[@]}"); prof=("${base[@]}" empty-heavy); if [[ "$grammar" == match-aware ]]; then prof+=(path-history-heavy); fi ;;
  nightly-trino) seed=$daily; n=200; t=60; eng=(-e default -e trino); prof=(balanced optimizer-heavy empty-heavy) ;;
  *) echo "unknown mode: $1" >&2; exit 2 ;;
esac
seed=${FUZZ_SEED:-$seed}; n=${FUZZ_ITERATIONS:-$n}; t=${FUZZ_TIMEOUT:-$t}
echo "fuzz start seed: $seed"; status=0
for p in "${prof[@]}"; do
  "$mt" -C -t "$t" fuzz -n "$n" -S "$seed" --profile "$p" --define-generation "$grammar" "${eng[@]}" --allow-timeouts || status=1
done
"$mt" -C -t "$t" fuzz --define-generation "$grammar" -P -n "$n" -S "$seed" "${eng[@]}" --allow-timeouts \
  --require-feature pattern-nested-quantifier --require-feature pattern-nullable-alternative || status=1
exit "$status"
