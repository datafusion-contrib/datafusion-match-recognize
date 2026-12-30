# Planning a row-pattern query

Planning resolves the query's meaning, determines which values matching needs,
and prepares an executable program. It does not manage live candidates or
buffer input rows. The [query walkthrough](../query_lifecycle.md) introduces
the stages through one example.

## Bind the source request

SQL adaptation first produces `ParsedMatchClause`. Binding converts input
expression leaves, column references, and cast types to their DataFusion forms,
producing `BoundMatchSpec`. Structured scalar and aggregate calls retain their
names. The recursive expression structure is shared, but SQL parser types stop
at the adapter.

`BoundMatchSource::try_new` canonicalizes and validates the bound request with
its exact logical input and source capabilities. These pieces stay together.
An exporter cannot accidentally pair the saved source with a different input,
and keeping the source does not alter the lowered node's logical identity.
SQL and Substrait both enter through this boundary.

During lowering, the planning context resolves structured scalar and aggregate
function names. Lowering also resolves source metadata, eligible input navigation,
and output dependencies before introducing internal `__mr_*` columns. Shared
validation, semantic normalization, and
[static admission](../runtime/predicates.md) run first. DEFINE predicates that
still depend on candidate state then enter
[candidate-state planning](#plan-candidate-state). Missing support is
reported from residual candidate dependencies rather than SQL keywords. A source
snapshot (`.srt`) records the adapted request before these private columns exist.
It is not rewritten SQL or an execution plan.

The relevant code is in the [SQL adapter](../../match-recognize/src/sql/adapter.rs),
[bound-source types](../../match-recognize/src/planning/source), and
[source lowering](../../match-recognize/src/planning/source_lowering.rs).

## Keep query meaning in the logical node

The logical `MatchRecognize` node records partitioning, ordering, symbol
conditions, pattern preference, row-output mode, restart behavior, and measure
dependencies. Its program has one validated record per symbol.

Static symbols record checked Boolean input bindings and their logical
ownership. Constructors, optimizer rebuilds, and physical binding validate
those facts; a `Static` label alone cannot admit an arbitrary expression.
Candidate payloads and managed extraction belong to
[candidate-state planning](#plan-candidate-state).

The output description distinguishes selected rows from selected summaries.
A summary pairs a stable output ID with its exact aggregate call, including
arguments, filter, ordering, `DISTINCT`, null treatment, and DataFusion coercion.
An empty summary list still means one row per selected match.

### Remove unused values without removing matches

The facade's projection rule handles direct `Projection -> MatchRecognize` and
`Projection -> Limit* -> MatchRecognize` shapes (walking through zero or more
`Limit` nodes placed below `Projection` by `PushDownLimit`).
It can remove unused input columns, metadata, classifier flags, or
complete summary pairs. Surviving summary IDs stay unchanged. Dependencies in
aggregate arguments, filters, and ordering remain available, even when they
are not visible output columns.

A child-schema change remaps visible and private field positions together.
Pruning every visible summary does not turn summary output into row output or
remove its cardinality requirement. Other plan shapes (such as intervening
non-`Limit` operators or other parent operators) retain their full output
description rather than assuming the same proof applies.

[Logical validation](../../match-recognize/src/planning/logical/program.rs)
checks these dependencies. The
[projection rule](../../match-recognize/src/optimizer/projection_pushdown.rs)
contains the rewrite and its focused tests.

For example, given a `ONE ROW PER MATCH` query computing `MIN(seq)`, `MAX(seq)`,
`COUNT(*)`, and `SUM(temperature)`:

- Selecting only `sensor, total` drops the other three summaries while keeping
  `SUM` (`DirectSliceAgg`) in its original summary slot and retaining `seq` and
  `temperature` for ordering and classification.
- Selecting only `sensor` drops all four summaries so `native_one_row` carries
  an empty summary list, while still emitting one row per selected match.

## Prepare physical execution

Construction binds Boolean columns, compiles the ordered pattern, and checks
all input/output references before input is polled. Candidate evaluator and
backend choices apply when a DEFINE uses candidate state. The executable output description
already contains its Arrow schema and finalization route. Runtime partitions
use those bound names and layouts.

The physical input may still be rewritten before execution. Eligible keyed
sorts become `HashGroupedOrderExec`, and the matcher reads explicit partition
ranges. The rewrite can move eligible DEFINE comparisons after ordering and
preserve raw columns for matcher-owned `PREV` and `NEXT` offsets. Input
properties and retained expression bindings determine which rewrites apply.
[Ordering the matcher input](../explain.md#ordering-the-matcher-input)

The related chapters describe the individual decisions:

- [Pattern compilation](patterns.md) defines simplification and the ordered NFA.
- [Static predicate preparation](../runtime/predicates.md) supplies complete Boolean inputs.
- [Candidate state planning](#plan-candidate-state) owns candidate evaluator, state, and backend choices.
- [Output](../runtime/output.md) defines when all summaries run inside the
  matcher and when a downstream `AggregateExec` is required.
- [Parallel matching](../runtime/parallel_matching.md) gives the additional
  bounds, ordering, and size evidence needed to split candidate starts.

Construction begins in shared [DEFINE preparation](../../match-recognize/src/planning/define/preparation.rs)
and the execution module's [unified binder](../../match-recognize/src/execution/physical/planner/bind.rs).
The resulting program is immutable. Mutable state is created for execution,
not shared between independent input streams.

### Physical partitioning

Shared source planning calculates each distinct, nonvolatile computed
`PARTITION BY` expression in a projection before matching. The exchange, sort,
matcher, and downstream grouping reuse its private column; identical occurrences
in `ORDER BY`, `DEFINE`, and `MEASURES` reuse it too. This avoids repeated
calculation and gives DataFusion a common column identity for partitioning.
Original output names and input-column order are preserved, including empty
matches. Each volatile partition or ordering key occurrence also gets an input
column. Calls in `DEFINE` and `MEASURES` retain their own evaluation.

The pinned DataFusion build can treat identical volatile expressions in a
projection as equal and discard sort keys. The query below gets a sort on `a` alone.

```sql
EXPLAIN SELECT a, b
FROM (
    SELECT floor(random() * 2) AS a, floor(random() * 2) AS b
    FROM generate_series(1, 5)
)
ORDER BY a, b;
```

Each volatile key projection carries a private occurrence ID. This keeps
independently evaluated keys distinct in the plan, including when their
expressions simplify to the same form.
[DataFusion projection equivalence code](https://github.com/apache/datafusion/blob/3f197fe0bc6365756bb88ef2e51c01631da913ca/datafusion/physical-expr/src/equivalence/class.rs#L752-L779).

The matcher preserves input hash or range partitioning when every key expression
can be rewritten using unchanged passthrough columns. This includes computed
keys such as `upper(sensor)`. Missing or NULL-padded input values and volatile
expressions prevent reuse. Range boundaries describe partition placement;
output row ordering is derived separately.

This retains the input's existing key expression: `Hash(upper(sensor))` stays
`Hash(upper(sensor))`. It does not turn `Hash(sensor)` into that partitioning;
case folding can merge values from different partitions and require a shuffle.

For example, with `datafusion.optimizer.preserve_file_partitions = 1`, a
Hive-partitioned scan can retain its ranges through matching and avoid a hash
exchange before a downstream `GROUP BY` on the partition key. For patterns that
allow empty matches, input sorting can establish the retained-key proof after
distribution enforcement has already inserted an exchange; that exchange can
remain.

DataFusion owns post-match aggregate phase and exchange placement. Preserved key
identities can let it use a single partitioned aggregate; other plans use local
partial aggregation before exchanging states and combining them. Computed-key
preparation and partitioning metadata make these native choices available.

### Matcher sort pushdown

The matcher declares the input ordering and distribution needed to preserve
matching chronology. Row preservation alone does not establish a mapping
between output sort keys and input columns. DataFusion's validated generic
fallback proposes a child ordering, rebuilds the matcher with recomputed
properties, and checks both the original input requirements and the requested
output ordering. An incorrect positional column mapping is rejected.

For compatible SQL passthrough columns, a requested order can extend
`(customer, ts)` to `(customer, ts, price)` and share the input sort. Sorts over
generated aggregate values, classifier values or descending match numbers
remain above matching when the matcher cannot supply that order. Arbitrary
reordered or gapped programmatic output layouts may also retain an extra sort.
An output LIMIT must not cap matcher input; a separate output TopK can remain
when an additional requested key is not already ordered.

The current matcher uses the default `try_pushdown_sort` implementation and
relies on the validated generic fallback. An explicit hook requires evidence
of additional benefit and correct local TopK behavior across physical
partitions. The [ordering regressions](../../match-recognize-testing-e2e/tests/e2e/optimizer_source_confidence.rs)
check literal results, required sorts, uncapped input and exact hash and range
partitioning, including selective patterns and fallible output sort keys.

## Plan candidate state

Candidate DEFINE planning owns managed aggregate extraction, partial static
extraction, Incremental/Hybrid/Deferred routing, aggregate backend selection,
typed predicate compilation, update-program assembly, and
Deferred history specifications. The planning module organizes these phases by
domain under `match-recognize/src/planning/`.

Complete static preparation is different from partial extraction: static
preparation is required for every static executable, while optional diagnostic
controls may disable extraction of pieces of a stateful expression.
Those controls do not change semantic admission.

Repeated managed aggregates share state only when resolved functions, argument
occurrences, modifiers, coercion, and symbol scope agree. Volatile work prevents
sharing. Registers and Accumulator describe state backends. EXPLAIN shows
`Incremental` for local predicates and `Hybrid` or `Deferred` for synchronous
history checks with or without a local guard.

The resulting immutable payload is validated with its common pattern, ordering,
input, and output contracts. Execution binds it only after every field/state
reference agrees. MEASURES and selected-output accumulators remain common.

- [Planning crate modules](../../match-recognize/src/planning/README.md)
- [Predicate routes](../runtime/predicates.md)
- [Candidate state and register layout](../runtime/match_state.md)
- [Plan display and observations](../explain.md#read-evaluator-and-state-choices)

Use `cargo test -p match-recognize-testing-e2e --test e2e -- route_confidence:: temporal_route_confidence:: fixed_binary_route_confidence:: aggregate_tier_confidence::`
for route/backend selection and
`cargo test -p datafusion-match-recognize --all-features`
for changes spanning VM construction and execution.

## Require evidence for an optimization

Pattern simplification must preserve which match wins, not just which symbol
sequences are accepted. For example, a later subset alternative can be removed
when an earlier superset makes it unreachable. Reversing those alternatives
does not give the same proof.

Different phases have different information:

| Phase | Evidence and permitted change |
| --- | --- |
| Structural normalization | Pattern structure and planner-proven relationships can remove identities and impossible branches. This always runs. |
| Construction-time absence | Exact statistics for the complete canonical static-predicate projection can prove a symbol is never SQL-true. |
| Runtime absence | Static columns over a fresh, complete execution window can prove a symbol is absent from that window. |
| Native aggregate planning | Preserved key identities and distribution requirements let DataFusion select single- or two-phase aggregation. |

### Statistics are proofs, not guesses

Missing or inexact statistics cannot remove a symbol. Neither can ambiguous
input names, volatile expressions, or a failed proof. Statistics must describe
the complete input being checked. `exact_static_symbol_absence` computes them
once for all static symbols, using the session's `StatisticsRegistry` when
available and DataFusion's built-in computation otherwise. It clears min/max
bounds for columns with floating-point leaves because even exact bounds can omit
NaNs. Row and null counts remain available, including for all-null proofs.

Expression relationships use the actual schema and session options. Column
qualifiers remain part of expression identity, and materialized `NEXT` inputs
participate in the analysis. Non-immutable functions, subqueries, and
unsupported expressions leave the relationship unknown.

Relationship literal comparisons use DataFusion's `ExprSimplifier` and its
float totalOrder semantics.

### A runtime proof belongs to one complete window

Runtime absence pruning starts only at a fresh final collection whose provider
covers the complete execution window. Resumed work keeps the graph variant
chosen at its start. This phase does not infer always-true conditions or inspect
stateful predicates.

All variants retain the full dense symbol domain and prepared symbol bindings. The
active graph and sparse static-column view may shrink without renumbering
symbols. Diagnostic settings can independently disable statistics absence
pruning and runtime pattern optimization. They cannot disable structural
normalization or pruning of structural impossibilities.

## Check a planning change

Run commands from the repository root. Use `cargo test -p match-recognize-testing-e2e --test source_snapshots` for adaptation,
`cargo test -p match-recognize-testing-e2e --test e2e -- output_semantics_confidence:: selected_summary_filters::`
for output dependencies, and `cargo sqltest explain` for physical plans. Pattern
compilation has `cargo test -p datafusion-match-recognize --lib nfa::`; facade rewrites
have `cargo test -p match-recognize-testing-e2e --test e2e optimizer_source_confidence::`.

The [statistics proof](../../match-recognize/src/execution/physical/statistical_absence.rs),
[unified executable construction](../../match-recognize/src/execution/matching/program/mod.rs),
and [partitioning metadata](../../match-recognize/src/execution/physical/properties.rs)
are direct starting points for their respective tests.
