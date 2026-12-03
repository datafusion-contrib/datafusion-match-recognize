# `datafusion-hash-grouped-order`

[![CI][ci-badge]][ci-workflow]
[![Crates.io][crates-io-badge]][crates-io]
[![docs.rs][docs-rs-badge]][docs-rs]
[![License: Apache-2.0][license-badge]][license]

Standalone, upstream-oriented Apache DataFusion physical operator and engine for
**hash-grouped per-partition ordering** (`PARTITION BY ... ORDER BY ...`) with
optional single-pass whole-partition bitmask pruning, bounded `MemoryPool`
execution, radix hash-partitioned spilling, and cooperative yielding.

Maintained in the [`datafusion-match-recognize`][repo] workspace with **zero
dependency on `datafusion-match-recognize`** so it can be used independently
with DataFusion window functions or custom operators and proposed directly
upstream to Apache DataFusion (`datafusion-physical-plan`).

> [!WARNING]
> **Early preview — not ready for production.**
> Treat the DataFusion `56` release line as experimental; APIs and internal
> execution behavior may still change, and production readiness is not expected
> before DataFusion `57` at the earliest.

## Quick Start

Register [`HashGroupedOrderRule`][optimizer-source] on your DataFusion session
to replace `SortExec([partition_by..., order_by...])` beneath partitioned
`WindowAggExec` and `BoundedWindowAggExec` operators with
[`HashGroupedOrderExec`][exec-source]:

```rust
use std::sync::Arc;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionContext;
use datafusion_hash_grouped_order::HashGroupedOrderRule;

let state = SessionStateBuilder::new()
    .with_default_features()
    .with_physical_optimizer_rule(Arc::new(HashGroupedOrderRule::default()))
    .build();
let ctx = SessionContext::new_with_state(state);
```

Custom physical operators can also register a [`GroupedOrderConsumer`][optimizer-source]
via `HashGroupedOrderRule::default().with_consumer(...)` to opt into
`GroupEmitOrder::Unordered`, `PartitionMaskExtractor` pre-sort pruning, and
zero-boundary-scan grouped batches (`execute_grouped()`).

## Compatibility

This crate depends on the official Apache DataFusion `56.0.0` release from
crates.io (using Arrow `60.2.0` via `datafusion::arrow`). Host applications must
use the matching DataFusion `56` crates.io release line so Rust types agree. See
the repository [status table][workspace-status] for the current toolchain and
minimum supported Rust version (`1.95.0`).

Read the README and Rustdoc from the revision your application pins. Links to
the `main` branch describe current development and may cover a later revision.

## Why this exists

Relational operators with `PARTITION BY p ORDER BY seq` (such as
`MATCH_RECOGNIZE`, `WindowAggExec`, `BoundedWindowAggExec`, and ordered
aggregates) do not require a global sort across distinct values of `p`. Standard
plans nevertheless insert a full `O(N log N)` `SortExec(p, seq)` across every
worker partition.

`HashGroupedOrderExec` replaces that global sort with:

1. **Pass 1 (`O(N)`):** hash-group rows by `p` using DataFusion's native
   `GroupValues` (inheriting typed primitive/byte/multi-column hash tables and
   typed key equality and null grouping), optionally ORing a
   per-partition presence bitmask via a pluggable `PartitionMaskExtractor`.
2. **Whole-partition pruning (`O(G)`):** drop any logical partition whose
   accumulated presence mask does not satisfy `required_mask` *before*
   scattering, sorting, or gathering columns.
3. **Pass 2 (`O(G + N_surviving)`):** prefix-sum and scatter only surviving row
   references into a single contiguous CSR buffer. Fixed-width ordering keys up
   to 384 encoded bits can be extracted sequentially per input batch and stored
   alongside each `RowRef`. If the wider entries exceed the memory budget,
   scatter falls back to 8-byte row references without forcing a spill.
4. **Pass 3 (`O(sum n_g log n_g)` in L1 cache):** sort each surviving partition
   by `order_by` in a reusable L1 scratch buffer (with an `O(n_g)` already-sorted
   fast-skip and `InputOrderHint::Linear` zero-sort mode), then coalesce
   surviving partitions into session-sized `RecordBatch`es alongside explicit
   `PartitionRange` boundaries.

Output gathers retain compact `RowRef` coordinates and expand them only for
columns requiring Arrow `interleave`. With at least four retained batches and
64 output rows, an optional, reusable batch-bucket plan groups reads by source
batch. Primitive columns and inline/shared byte views scatter into the small
output buffer, copying values and validity together. Single-batch primitive
gathers also bypass `interleave`; fragmented byte views retain their sequential
compaction path. Bucket-plan memory is reserved before emission, and a denied
reservation uses the normal gather path. Tiny tails skip bucket construction.

Fixed multi-column sorts pack up to 512 encoded bits into 64-bit words,
including null ranks and sort direction. Wider keys retain the full nullable
representation; equal keys always break ties by arrival-order `RowRef`.

## Key APIs

- [`HashGroupedOrderExec`][exec-source]: DataFusion `ExecutionPlan` supporting
  both standard `execute()` (`SendableRecordBatchStream`) and zero-boundary-scan
  `execute_grouped()` (`SendableGroupedBatchStream` emitting `GroupedBatch` with
  explicit `PartitionRange` slices).
- [`GroupEmitOrder`][config-source]:
  - `Unordered`: emit surviving partitions in hash-group order (zero group-key
    sorting).
  - `PartitionKeyOrder`: sort only the `G` surviving distinct group keys in
    `O(G log G)` so output `EquivalenceProperties` satisfies
    `[partition_by..., order_by...]` natively for drop-in compatibility with
    `WindowAggExec` / `BoundedWindowAggExec` / `SortPreservingMergeExec`.
- [`PartitionMaskExtractor`][filter-source] (`BooleanColumnsMaskFilter`,
  `PackedMaskColumnFilter`): generic NFA-agnostic whole-partition pruning hook.
- [`HashGroupedOrderRule`][optimizer-source] + `GroupedOrderConsumer`
  (`WindowAggConsumer`): standalone `PhysicalOptimizerRule` with a pluggable
  consumer hook—replacing `SortExec(p, seq)` beneath
  `WindowAggExec`/`BoundedWindowAggExec` by default and letting external
  consumers such as `MatchRecognizePatternExec` opt into
  `GroupEmitOrder::Unordered`, `PartitionMaskExtractor` pre-sort pruning, and
  grouped-input mode (`execute_grouped()`) while passing DataFusion's
  `check_plan_tree_sanity` natively.

### Floating partition keys

The standalone constructors fold signed zero and all NaN payloads into one key
per class. The normalized expression is also the distribution and spill-sort
key. Output arrays retain the original floating-point bits. SQL matcher rewrites
reuse the partition expressions already bound by DataFusion planning. Those
expressions fold signed zero and preserve distinct NaN payloads. A consumer
with raw floating keys can keep its original sort when signed zeros are
distinguishable.

## Release Benchmark Harness

Compare `HashGroupedOrderExec` against DataFusion's `SortExec(p, seq)` across
dense `Int64`, 1%-sparse pruned, already-ordered/`Linear`, mixed
`Utf8View`/`Decimal128`, and `Partitioning::Range` workloads on a quiet host:

```bash
cargo bench -p datafusion-hash-grouped-order --bench hash_grouped_vs_sort -- \
  --partitions 200000 --rows-per-partition 50 --workers 8 --warmups 2 --iters 5
```

`cargo bench` defaults to the 10M-row settings above.
`cargo test --workspace --all-targets` runs all five scenarios at smoke scale
(10,000 rows, two workers, one warmup and one retained execution). A direct
invocation without arguments also runs the smoke suite.

Pass `--smoke` to request smoke scale explicitly. For isolated hardware PMU
measurements, run the binary with `--scenario <name> --arm <arm>` under
`perf stat -e instructions:u,cycles:u`. Those benchmark options select the
full-scale defaults unless you override them.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE][license] and
[NOTICE][notice].

[ci-badge]: https://github.com/datafusion-contrib/datafusion-match-recognize/actions/workflows/ci.yml/badge.svg
[ci-workflow]: https://github.com/datafusion-contrib/datafusion-match-recognize/actions/workflows/ci.yml
[crates-io-badge]: https://img.shields.io/crates/v/datafusion-hash-grouped-order.svg
[crates-io]: https://crates.io/crates/datafusion-hash-grouped-order
[docs-rs-badge]: https://img.shields.io/docsrs/datafusion-hash-grouped-order
[docs-rs]: https://docs.rs/datafusion-hash-grouped-order
[license-badge]: https://img.shields.io/crates/l/datafusion-hash-grouped-order.svg
[repo]: https://github.com/datafusion-contrib/datafusion-match-recognize
[workspace-status]: https://github.com/datafusion-contrib/datafusion-match-recognize#status
[config-source]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/src/config.rs
[exec-source]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/src/exec.rs
[filter-source]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/src/filter.rs
[optimizer-source]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/src/optimizer.rs
[license]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/LICENSE
[notice]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/hash-grouped-order/NOTICE
