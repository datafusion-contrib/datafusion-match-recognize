# Runtime

The runtime applies a prepared `MatchRecognizePatternExec` to ordered Arrow
batches. It preserves every candidate that can still win, resolves candidates
in SQL precedence order, and publishes only complete output.

The [query lifecycle](../query_lifecycle.md) explains how planning produces
the executable program. At runtime, [streaming](streaming.md) separates the
ordered input into SQL partitions and retains rows that active work can still
read. [Matching](matching.md) advances possible paths through those rows,
compares successful candidates, and selects a match. [Output](output.md) turns
the selected path into rows or summaries for the next DataFusion operator.

For compatible keyed input, the physical optimizer can install
`HashGroupedOrderExec`. It orders rows within each SQL partition and passes
explicit partition boundaries to the shared stream. Already ordered groups can
bypass the within-group sort. A group can span several Arrow batches. The [input ordering guide](../explain.md#ordering-the-matcher-input)
shows how to identify this plan and read its partition-pruning metrics.

Static DEFINEs use prepared Boolean fields or packed membership computed from
ordered Arrow rows. Eligible physical `PREV` and `NEXT` offsets can read those
rows in the matcher. [Static predicate preparation](predicates.md)

Stateful DEFINEs add candidate-specific aggregates and navigation,
local predicates, and synchronous history checks with an optional local guard.
Eligible Lane transitions update the active frame directly. A compact winner
can publish summary values from its selected runs and forward compatible elected
register values. [Candidate state](match_state.md) · [Selected output](output.md)

Two supporting topics apply across that flow:

- [Parallel matching](parallel_matching.md) explains the bounded core-and-halo
  route for splitting a large ordered partition.
- [Resources and cooperation](resources.md) explains yielding, cancellation,
  memory admission, and terminal cleanup.

The runtime does not reinterpret SQL expressions or pattern syntax. Planning fixes
the automaton, predicate bindings, output plan, and execution
policy before the input stream is polled. Unsupported optimizations fall back
to the general implementation.

## Find the code

The execution module groups runtime code by responsibility.

- stream coordination and physical heads in
  [`execution/stream/`](../../match-recognize/src/execution/stream)
- input and output storage in
  [`execution/storage/`](../../match-recognize/src/execution/storage)
- static and stateful candidate matching in
  [`execution/matching/`](../../match-recognize/src/execution/matching)
- synchronous candidate history checks in
  [`execution/deferred/`](../../match-recognize/src/execution/deferred)
- physical plan construction in
  [`execution/physical/`](../../match-recognize/src/execution/physical)
- shared runtime settings in
  [`config.rs`](../../match-recognize/src/config.rs)
