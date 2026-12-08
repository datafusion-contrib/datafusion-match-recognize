# Match Recognize Execution

This module turns a planned `MATCH_RECOGNIZE` node into a DataFusion physical
operator and executes it over ordered Arrow batches. It maintains the mutable
matching state; semantic planning has already resolved the request before
execution receives the plan.

Applications normally use the public [`datafusion-match-recognize`](../../README.md)
API rather than calling execution internals directly.

## Internal Boundary

| Item | Visibility / Access | Contract |
| --- | --- | --- |
| `MatchRecognizeQueryPlanner` | Public via `advanced::query_planner_with_extensions(...)` | DataFusion query planner recognizing the package's logical node while preserving a host's other physical extension planners. |
| `match_recognize_extension_planner` | Public via `advanced::physical_extension_planner()` | Single physical extension planner for hosts that provide their own outer query planner. |
| `MatchRecognizeConfig` | Public | Session-scoped limits, scheduler settings, and diagnostic overrides. |
| `is_match_recognize_exec` | `pub(crate)` | Identifies this package's physical matcher operator. |

[`physical/planner.rs`](physical/planner.rs), [`../lib.rs`](../lib.rs), and
[`../config.rs`](../config.rs) document the execution entry points, `advanced::`
wrappers, and configuration options. The crate root installs the planner and
configuration together with the rest of the extension.

## Ownership

Execution receives a checked logical program from `planning` and an immutable
automaton from `nfa`. From there, it builds the physical plan and drives mutable
matching state. It does not reinterpret SQL, choose semantic predicate modes, or
parse `PATTERN` syntax. Physical and complete-window absence proofs may compile
a pruned variant while preserving the original symbol domain, pattern
precedence, and output contract.

All programs bind through [`physical/planner/bind.rs`](physical/planner/bind.rs)
and execute through [`stream/stateful_stream.rs`](stream/stateful_stream.rs).
The physical [`classification.rs`](physical/classification.rs) binder prepares
ordered input for the shared [`classification/`](classification/) adapter, which
supplies vectorized `PackedComparisons` / `PackedNavigation` membership for
input-only predicates. For eligible `ThresholdSafe`, non-pruning compact layouts
without offsets, demanded expressions, or neighbor lookups, ordered input stays
narrow through sorting and hash-grouped ordering and widens to the working
schema once at matcher admission, retaining the derived membership columns in
`PartitionedBuffer` and `SharedHistoryBuffer` while a match stays open so replay
skips repeated classification. Other layouts keep their existing placement:
compact inputs with virtual computed fields expand the selected head after
lookahead and replay, scratch-only fields are supplied during fallback
evaluation, and Halo retains its planned transport schema (head reconstruction
and any Boolean bitmap concatenation in
[`matching/collection_batch.rs`](matching/collection_batch.rs) remain separate
from classification).
Demanded expressions and candidate state use the same direct, Lane, and General
pipeline, including retained input, output, memory accounting, and scheduling.

The physical planner can also wrap the matcher in a
[Halo physical plan](../../../docs/runtime/parallel_matching.md#physical-plan)
(chunking and hash distribution below, global match renumbering above when
needed) or push down an immediate physical filter (`synthetic_filter`) to
suppress unmatched rows or empty matches in visible
`ALL ROWS` output while preserving match numbers. See the
[parallel-matching reference](../../../docs/runtime/parallel_matching.md) and
[output reference](../../../docs/runtime/output.md#partition-end-terminal-row).

Causal match-scoped running measures (including `PREV` navigation) and
bounded-lookahead `NEXT(..., k)` windows (`k <= 1024` rows) use the decoupled
[`StreamingMatchWindowExec`](physical/running_window.rs) when their partition,
sequence ordering, frame, and operation qualify. It consumes contiguous matcher
output through projections, filters, and compatible windows, retaining only the
current match across batches (plus at most `k` compacted tail rows for bounded
`NEXT` lookahead). Physical planning binds it before DataFusion's window
distribution and sorting requirements can introduce another exchange.
`WITH UNMATCHED ROWS` qualifies only when every measure mask rejects unmatched
rows and no repartitionable operator (such as `FilterExec` or `ProjectionExec`)
sits between the window and `MatchRecognizePatternExec`; other windows retain
DataFusion's standard execution.

## Source Map

| Directory | Responsibility |
| --- | --- |
| [`src/execution/physical/`](physical/) | Unified physical planning, plan properties and display, and bounded core-and-halo planning |
| [`src/execution/stream/`](stream/) | `RecordBatchStream` adapter and resumable partition driver |
| [`src/execution/storage/`](storage/) | Partition segmentation, multi-batch views, retained history and row gathering, route-specific summary state, and output batches |
| [`src/execution/matching/`](matching/) | Unified candidate scans, shared graph and output contracts, and bound DEFINE predicates |
| [`src/execution/deferred/`](deferred/) | Synchronous candidate history checks |
| [`src/execution/common/`](common/) | Shared progress, memory, and typed runtime helpers |

Deferred checks have three implementation modules: [`compiler.rs`](deferred/compiler.rs)
binds the logical specification, [`history.rs`](deferred/history.rs) owns resumable
source gathering and metadata encoding, and [`runtime.rs`](deferred/runtime.rs)
prepares aggregate inputs and replays candidate prefixes. Each symbol evaluates
only its referenced operations and scalar inputs, with its own lookahead budget.
Prefix replay stays within that symbol, preserving opaque accumulator update
boundaries and caching volatile inputs across forks. History columns are gathered
directly into bounded batches under one memory reservation.

Runtime architecture lives in `docs/runtime/`:
[overview](../../../docs/runtime/README.md),
[streaming](../../../docs/runtime/streaming.md),
[matching](../../../docs/runtime/matching.md),
[predicates](../../../docs/runtime/predicates.md),
[match state](../../../docs/runtime/match_state.md),
[output](../../../docs/runtime/output.md),
[resources](../../../docs/runtime/resources.md), and
[plans and metrics](../../../docs/explain.md).

[`matching/program/build.rs`](matching/program/build.rs) resolves physical row
inputs and managed state readers first, then constructs executable symbols
directly. Each register writer binds its column and coercion and checks its input
domain and extrema output contract in one pass. The final VM program retains
only runtime data; no prepared-symbol DTO or column-patching pass intervenes.

Managed aggregate readers share `StateCellSource` between planned and bound
forms. Physical binding resolves schema columns, checks register ranges and
output types, and stores navigation lookups directly. Direct predicates read
cells on demand, so short-circuited leaves cannot trigger AVG materialization
errors. Only register-only fallback physical-expression evaluation (including `Hybrid`
guards and direct-predicate overflow replay) hydrates scalar scratch from
VM-owned cells; it rejects `AccumulatorOwned` cells (accumulator plans populate
scratch during standard updates) and reports work through `CoarseWorkBatch`.

## Changing Execution

Keep changes aligned with these runtime invariants:

- **Decide at the earliest boundary.** Semantic planning chooses predicate and
  backend routes; [`physical/planner/bind.rs`](physical/planner/bind.rs)
  binds executable output and selects the finalizer;
  [`matching/output_plan.rs`](matching/output_plan.rs) owns the checked output
  contract; `storage/` maintains mutable output state; and the row loop owns
  candidate work.
- **Keep fallback and rollback explicit.** An optimistic Lane capacity miss
  discards its unpublished candidate and restarts General from retained input at
  the same row (keeping that logical partition on General while later partitions
  may retry Lane). Rejected transitions, demanded-predicate errors, and
  preparation failures never expose partial state or output; see
  [matching](../../../docs/runtime/matching.md) and
  [predicates](../../../docs/runtime/predicates.md).
- **Preserve logical partition and retention boundaries.** A changed partition
  key finalizes the prior partition immediately regardless of batch threshold or
  minimum match length, using NULL-aware key equality. Closed partitions may
  share output batches within a physical head, while retention and pruning
  always respect live candidate, lookbehind, and unpublished-output frontiers;
  see [streaming](../../../docs/runtime/streaming.md).
- **Respect cooperative yielding and memory accounting.** Scan loops, path
  reconstruction, packed classification, and output publication operate on
  bounded chunks with resumable cursors. Admit retained buffers and scratch
  allocations to DataFusion `MemoryReservation` before publishing changes, and
  release idle scan/path storage when retiring a head; see
  [resources](../../../docs/runtime/resources.md).
- **Commit output atomically.** Selected output (compact or expanded, including
  direct one-row summaries) stages in private buffers and commits rows, match
  numbers, and the next skip cursor together;
  see [output](../../../docs/runtime/output.md).

## Focused Checks

- Execution unit tests: `cargo test -p datafusion-match-recognize --lib execution::`
- SQL execution tests: `cargo sqltest execution`
- Route and tier selection: `cargo test -p match-recognize-testing-e2e --test e2e route_confidence:: aggregate_tier_confidence::`
- Scheduling and memory lifecycle: `cargo test -p match-recognize-testing-e2e --test e2e workload_regressions::`
