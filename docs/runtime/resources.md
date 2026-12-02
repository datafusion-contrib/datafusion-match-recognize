# Resources and cooperative execution

Matching retains input, candidate paths, selected-output summaries, and unpublished
output across asynchronous polls. The runtime must be able to pause that work,
account for retained memory, and release it safely after completion or failure.

## Cooperation and cancellation

All matching queries, with static or match-aware DEFINEs, use the unified stream
driver with separate governors for storage and scan work. A voluntary yield
saves the exact resume point before returning `Poll::Pending`.

Three session settings control the policy:

| Setting | Behavior |
| --- | --- |
| `match_recognize.limits.yield_slice_micros` | Soft active-work slice. Zero disables voluntary time slicing. |
| `match_recognize.limits.cancellation_poll_interval` | Positive completed-work interval between abort and deadline checks. |
| `match_recognize.limits.execution_deadline_millis` | Optional elapsed deadline. Zero disables the deadline. |

Yielding does not restart the cancellation countdown or extend the deadline.
Disabling voluntary slicing does not disable cancellation checks, the stream's
ready-input guard, or DataFusion's cooperation between output batches.

![The matcher saves its next step, yields with Poll::Pending, and resumes the saved work on a later poll. Candidate paths, retained input and cancellation progress stay live while the execution deadline keeps running.](../diagrams/cooperative-resume.svg)

Arrows show execution order across a voluntary yield. The executor regains
control while the prepared matching work stays in memory; a later poll
continues from the saved step.

The matcher pauses only at boundaries it can resume exactly. Arrow kernels,
DataFusion expressions, UDFs, accumulators, allocations, and destructors are
atomic native calls from its point of view. A soft slice is therefore a target,
not a maximum poll latency. Finite mutations reserve any required state before
publishing changes.

Completed matcher steps, batches, and native calls are the usual boundaries.
Finer suspension is needed when the matcher's own loops multiply the work, for
example by exploring many competing paths for one row. The policy does not
split a vectorized native call into tiny pieces merely to check the clock.
Hot row and transition loops amortize clock reads by sampling every 256
completed work units (not a yield every 256 rows), while native preparation and
output boundaries keep eager deadline checks so an expensive aggregate or batch
still yields once its native call completes. Cancellation and elapsed-deadline
polling retain their independent completed-work countdown. Conversely, an
unlimited sequence of immediately ready input batches still hits an outer
cooperation point, even when each batch is cheap.

The policy distinguishes **Class 1** loops, whose total work can grow with a
partition, match, or competing frontier, from **Class 2** operations bounded by
one configured batch. Class 1 loops retain resumable cursors and process bounded
chunks. Class 2 operations finish synchronously, reporting completed work for
cancellation without retaining intermediate suspension state.

Stream entry slices oversized ordered and grouped input into at most the session
batch size before classification and storage admission, checking the active slice
between chunks. These zero-copy views share a backing reservation: the original
Arrow buffers stay charged until the last retaining input, history, or aliased key
owner releases them. Grouped fragments preserve coverage and the original group
origin; only a fragment reaching the original range end carries its completion
flag. Producer range validation and grouped metadata reservations remain intact.

Single-batch admission records key-comparison work synchronously, then yields
while the input remains private and rechecks cancellation before publication.
Each partition-key expression keeps its native-call safe point. Multi-batch head
selection, replay-key preparation, and head retirement remain cooperative.

Gathering and assembling one bounded output batch is synchronous, including any
copying fallback required by memory admission. Metadata array materialization
sizes variable data and validity, reserves memory, then constructs the array.
Both passes report bounded completed work; validation order is preserved and the
finished array retains its reservation through batch assembly. Errors discard
private arrays and their reservations. The driver checks for yielding between
output batches.

The remaining Class 1 boundaries are:

- **Matcher rows and high-fanout threads:** row boundaries and completed edges or
  skipped symbols retain the candidate, epsilon, symbol, and target cursors.
  `ResumeFrame::{StartRow, Transitions}` and the checkpoint after
  native row preparation preserve exact resumption and rollback. Thread boundaries
  alone cannot bound a row with arbitrarily many symbols and targets.
- **`StaticStartSearch`:** packed-word iterations scan a potentially multi-batch
  partition window. The search retains its cursor and governor checkpoints;
  input slicing does not bound the whole search to one batch.
- **Output emission and `SelectedPathFill`:** compact and expanded `ALL ROWS`
  emission advance in output-batch chunks, including overlapping-match bursts.
  Compact emission prepares at most `rows_until_flush()` rows, retaining presence
  marking and cancellation checks inside the chunk. Selected-path fills process
  at most `max(batch_size, 64)` steps per call; larger paths retain their arena,
  compact, or Lane cursor. Finalization after the last chunk is synchronous.
- **`CompactReductions`:** reductions, offset edges, wide summaries, and long
  compressed cycle words retain bounded resumable work. Direct counts and ordinary
  endpoints with at most 64 summaries and 64 compressed word positions finish
  synchronously with cancellation accounting; a short run list alone does not
  bound a cycle's period.
- **`Deferred` and `PathEquivalenceCheck`:** candidate history verification and
  path-equivalence comparisons retain their unfinished checks. A pending transition
  owns the provisional successor; `FinalizationPhase::{Commit, VerifyingHistory}`
  prevents repeating accepted-edge mutation and preserves rejection/error rollback
  before publication.

The [poll-latency suite](../../match-recognize/tests/yield_policy_latency.rs)
exercises long partitions, high fanout, large `ALL ROWS` matches, overlapping
matches, and monolithic input batches. It checks exact SQL output and reservation
cleanup on completion and stream drop. Its debug regression ceilings are 50 ms
for p99 poll latency and first suspension/drop latency, not a hard real-time
promise or evidence of throughput improvement. The
[input chunk tests](../../match-recognize/src/execution/stream/input_chunk_tests.rs)
cover chunk sizes, shared backing ownership, grouped boundaries, and admission
failure cleanup.

The settings and validation rules are defined in
[`config.rs`](../../match-recognize/src/config.rs). Shared scheduling
logic lives in
[`execution/common/scheduling.rs`](../../match-recognize/src/execution/common/scheduling.rs).

<a id="memory-admission"></a>

## Reserving memory

Long-lived runtime state uses DataFusion memory reservations associated with
its execution partition. The unified stream driver registers
`MatchRowLoopState[partition]`, `MatchHistoryBuffer[partition]`, and
`MatchPreparedPhysicalHead[partition]` for all matching queries, including static
DEFINEs. Only eligible infallible `Never` patterns bypass this driver directly
through `drain_empty_stream`, using one work governor and registering none of
these consumers.

A component reserves memory for retained state and prospective growth on its
owning `MemoryReservation` before publishing changes. If admission fails, the
previous state remains usable.

Each component keeps its reservation for as long as it retains the state:

| State | Lifetime rule |
| --- | --- |
| Accepted input and history | Arrays and metadata are admitted before either retained store exposes them. Shared Arrow buffers are charged by the component that retains them rather than once per view. |
| Prepared heads and continuations | The complete resumable value stays charged until the head or candidate reaches a terminal boundary. |
| Candidate paths and match state | Growing containers admit prospective growth before mutating and reconcile retained capacity on their owning `MemoryReservation`. Fixed-capacity strategies admit their complete slabs before use. |
| Output and summaries | Gathered arrays, accumulator state, ordering scratch, and staged batches remain charged until publication or discard. |
| Parallel chunks | Buffered core-and-halo input, private keys, and coalesced output are admitted before entering their queues. |

Stateful scans allocate and charge traversal marks, stack, and output when
a row-dependent possessive closure first needs them.

Some native operations reveal their retained size only after they return.
Expression results are charged before they become runtime state. Accumulator
growth is measured and reconciled after the native update. Accounting remains
conservative when opaque or shared nested buffers prevent exact attribution.
Matcher-owned input and state do not spill to disk. An exhausted pool fails the
query, even when neighboring DataFusion operators can spill their own state.
Small Rust containers follow DataFusion's untracked-overhead convention, so a
bounded pool is not a bound on process RSS.

## Candidate state and history

Candidate registers, navigation frames, copy-on-write histories, fallback
accumulators, and one-row expression caches remain charged while they retain
state. Fork/rollback/drop must reconcile both payload ownership and allocation
capacity. Fixed Lane layouts reserve the complete payload stride before use.
General scans reconcile the position-history reservation after each transition
segment. The estimate uses rows from the candidate start through the current
row, with absolute coordinates that survive a provider rebind.

The history evaluator is allocated on the first check for a candidate. It
charges gathered rows, prepared inputs, accumulator state and retained
prefixes to the pool. A cooperative yield preserves the reservation with its
unfinished work. Rejecting the proposed edge releases or invalidates its
private state. Completing a start, cancellation or stream drop releases the
candidate's remaining history state.

### Fallback cache and DEFINE controls

The one-row fallback cache has its own memory limits under
`match_recognize.limits.*`, and DEFINE route overrides live under
`match_recognize.diagnostics.*`. Synchronous history checks follow
the shared work policy.
[Configuration, memory, deadline, and cooperation controls](../../match-recognize/src/config.rs)

## Ordered output buffering

The facade's physical optimizer can put `MatchRecognizeBufferExec` below a
multi-partition ordered merge. It lets matching and streaming output aggregation
run ahead in each partition. Known fetch paths and existing buffering or
blocking output stages are excluded.

The adapter enables eager producer buffering with a shared buffering target
(pause threshold) across all `P` merge inputs under unlimited memory pools
(256 MiB target) and under sufficiently large finite pools. For a finite pool of
size `L`, the shared target is `min(256 MiB, L / 8)`, bypassing directly when
the per-partition share (`aggregate / P`) is below 64 KiB. Each partition
receives a guaranteed floor of `min(4 MiB, aggregate / (2 * P))` so one bursting
partition cannot starve siblings, and all partitions share the remaining target
budget. Because each producer checks queued bytes *before* pulling the next
batch, enqueues the whole returned batch, and may pull concurrently with sibling
producers, actual queued bytes can temporarily overshoot this target by
in-flight whole batches. Speculative lookahead pauses whenever total pool usage
reaches 75% of `L`, and a concurrent `try_grow` denial degrades to demand-driven
delivery instead of failing the query. Pools with an unknown memory limit
execute the original child directly. The adapter adds no spill or retry
mechanism; dropping a buffered stream immediately releases its queued
reservations and shared budget (waking blocked sibling producers) and cancels
its producer through DataFusion's task ownership.

## Failure and cleanup

The runtime distinguishes private preparation from published mutation. A
failure during private preparation can discard the new value and leave the old
state intact. A failure after an operation changes retained state is terminal because replay could apply the change twice.

The stream enters a poisoned state after a terminal failure. It stops accepting
input, discards unpublished output, releases candidate owners, and
rejects further work. Cleanup preserves the primary error even when releasing
another component also fails.

Normal completion releases remaining scan, input, and output state before returning `Done`. Dropping a live stream follows the same
ownership boundaries. Only a completed stream may skip terminal cleanup.

Candidate-local cleanup follows the same rule at a smaller scope: a selected
match or failed start becomes public only after paths and scan resources have reached their terminal state. Reusable capacity may
remain allocated for the next candidate, but it no longer owns logical work.

[Candidate state and history](#candidate-state-and-history) have resource owners
for DEFINE accumulators, navigation and history state, and evaluator services.
These owners use the same admission and terminal-cleanup rules.

## Implementation

- [Work governor](../../match-recognize/src/execution/common/work.rs)
- [Scheduling](../../match-recognize/src/execution/common/scheduling.rs)
- [Accounted container growth](../../match-recognize/src/execution/common/memory.rs)
- [Partition candidate scan](../../match-recognize/src/execution/matching/partition_scan.rs)
- [Unified stream cleanup](../../match-recognize/src/execution/stream/stateful_stream.rs)
- [Input and output reservations](../../match-recognize/src/execution/storage/)
