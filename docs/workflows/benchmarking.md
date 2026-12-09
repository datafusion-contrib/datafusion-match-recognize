# Performance Measurement Guide

This guide explains what each benchmark command measures and how to trace a
performance change to the code that caused it. For command syntax, see the
[contributor CLI reference](../../match-recognize-devtools/src/cli/README.md).

## Measurement layers

Choose the narrowest layer that can answer the question:

| Layer | Command | What it establishes | What it does not establish |
| --- | --- | --- | --- |
| End-to-end SQL | `cargo mt bench` | User-visible latency and output row count for a query and engine profile | Which operator or function caused a difference |
| Plan and operator metrics | `cargo mt explain --analyze` | Physical route, operator work, matcher counters, spills, and output cardinality | A stable wall-clock benchmark or an additive CPU timeline |
| Focused Rust benchmark | `cargo bench -p match-recognize-devtools --bench <target>` | Cost of a prepared compiler or runtime operation | End-to-end query impact |
| Sampled profile | `perf record` or `cargo flamegraph` | Sample-heavy functions and call paths under an optimized run | Deterministic instruction counts |

`cargo mt bench` initializes engines and generated data before timing. A timed
DataFusion iteration covers SQL planning, physical plan execution, and draining
every output batch. Trino iterations include HTTP submission, server execution,
result transfer, and client draining. DuckDB iterations run inside a persistent
worker (excluding interpreter startup, Parquet registration, and JSON
transport). Compare complete typed results and inspect both plans before
reporting a cross-engine speedup; unsupported SQL and mismatched results are
not valid benchmark pairs.

Comparisons use ordinary input registration without pre-sorting or advertised
input ordering so required sorting is included in each engine's measurement.
`cargo mt bench` and `cargo mt explain` (with or without `--analyze`) strip a
trailing `LIMIT <n>` from every resolved query (built-in benchmark queries,
custom `.sql`/`.slt` files, inline SQL, and stdin). Run plain `cargo mt explain`
to inspect the resolved SQL and plan first.

## Locate the bottleneck

Identify which phase dominates before profiling within the matcher:

| Query component | Plans and metrics | Performance interpretation |
| --- | --- | --- |
| Input and ordering | `DataSourceExec`, `SortExec`, `HashGroupedOrderExec`, `SortPreservingMergeExec` | Sorting or scan work can dominate even when matcher counters are unchanged. |
| Physical partitioning | `MatchRecognizePatternExec`, `HaloChunkExec`, `HaloFinalizeExec` | Ordinary execution distributes SQL keys across workers; Halo splits eligible large unpartitioned or keyed partitions into bounded overlapping chunks. |
| Scan executor | `route.scan.specialized`, `route.scan.generic`, `lane_scan=[generic:<reason>]` | Identifies admitted scanners, including General replay after a specialized scan. See [plans and metrics](../explain.md#interpret-work-counts). |
| Predicate evaluation | `defines=[...: Static]`, `route.evaluator.static`, managed aggregate backends and state tiers | Identifies static preparation vs. stateful evaluators (`Incremental` — `Direct` or `Physical`, `Hybrid`, `Deferred`) and aggregate storage (`Registers`, `Accumulator`). |
| Match output | `matches_emitted`, `output_rows`, `output.compact_matches`, `output.materializations` | Distinguishes match expansion, compact publications, and full path reconstructions. |
| `ONE ROW PER MATCH` summaries | `DirectCount`, `DirectEdge`, `DirectSliceAgg`, `DirectRegister`, or downstream `AggregateExec` | Counts, endpoints, and eligible typed value reductions finalize inside the matcher; general measures group selected rows in DataFusion. |

For bounded Halo execution, check `halo_chunks`, `halo_core_rows`, and
`halo_duplicated_rows` on the chunker alongside exchange times, spills, and
output bytes; a single chunk confirms the route but not parallel scaling. See
[matching](../runtime/matching.md), [predicates](../runtime/predicates.md),
[output](../runtime/output.md), [parallel matching](../runtime/parallel_matching.md),
and [resources](../runtime/resources.md).

## Native sort tuning

DataFusion can concatenate buffered batches and sort them in place, or sort
smaller runs and merge them:

```sql
SET datafusion.execution.sort_in_place_threshold_bytes = 67108864;
```

Raising this threshold (or calling
`SessionConfig::with_sort_in_place_threshold_bytes`) can reduce merge work for
multi-column matcher input at the cost of a larger sorting working set; native
memory reservations and spilling still govern execution, and the extension
preserves the host's setting.

## Interpret `EXPLAIN ANALYZE`

- Command duration is end to end; operator `elapsed_compute` values sum across
  concurrent partitions, and parent/child work can overlap.
- `poll_time_max` shows the longest matcher stream poll across partitions,
  including synchronous upstream polling; compare it with matcher
  `elapsed_compute`.
- Compare `input_batches`, `input_rows`, `matches_emitted`, `output_rows`, and
  scanner/evaluator routes before interpreting latency changes.
- DataFusion memory-pool reservations measure tracked allocations, not process
  RSS; compare measurements with the same scope across runs.

## Compare fairly

1. Use the same SQL, dataset, scale, partitions, batch size, engine profile,
   and CPU affinity for both revisions, and build both binaries before timing.
2. Verify complete typed results (not only row counts) with
   `cargo mt run --compare`. Because `run` preserves any trailing `LIMIT <n>`
   (including preview limits in built-in benchmark files), pass SQL without a
   trailing `LIMIT` when verifying the full benchmarked result.
3. Confirm the intended physical route with `EXPLAIN ANALYZE`.
4. Prewarm data generation outside measurement, retain every sample
   (`iteration_times` in benchmark JSON; `elapsed` is only the minimum), and
   reverse comparison order in a second block to detect host drift.
5. Report sample count, median, min/max, absolute time delta, and build
   provenance (commit, features, compiler, settings). On Linux, pair timings
   with `perf stat -e instructions:u,cycles:u` or operator counters to tie
   latency changes to actual work.

Keep raw benchmark JSON, logs, and artifacts under ignored `target/` paths
rather than committing them to the repository.

## Regression gate and query corpus

Run `cargo test -p match-recognize-testing-e2e --test e2e -- upstream_count_ordering:: workload_regressions::`
before benchmarking a runtime change. It checks representative workloads, skew,
ordered `COUNT`, memory exhaustion and recovery, and shared-pool concurrency
without flaky timing thresholds.

Plain `cargo mt bench` runs Core (`C01`–`C48`). Use `--suite diagnostic`
for feature-specific measurements (`D01`–`D23`). Use
`cargo mtd bench --list` to list the suites, groups, and tiers. Compare
latency and correctness within each suite. See the
[benchmark corpus](../../match-recognize-testing-e2e/test_files/benchmarks/README.md).

## Accept an optimization

An optimization must improve an operation used by a class of queries—never
keyed on query numbers, literals, or benchmark-specific pattern fingerprints.
Keep DataFusion authoritative for physical exchange, memory pools, Arrow
kernels, and aggregate implementations rather than duplicating their semantics.
