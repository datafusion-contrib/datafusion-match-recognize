# Building match output

Output work begins only after precedence selects a path. The matcher then
encodes rows or computes one-row summaries in private storage. The completed
output, match number, and next candidate position become visible together.

SQL-visible output modes and empty-match results are defined in the
[SQL reference](../sql/reference.md). This page explains the runtime mechanisms
behind those results.

<a id="output-transaction"></a>

## Prepare output before making it visible

The executable output plan fixes the visible schema and finalizer before input
is read. For a selected match, the matcher:

1. validates and walks the winning path;
2. derives the next candidate position;
3. gathers the required input rows and metadata;
4. evaluates any matcher-owned summaries;
5. admits the resulting arrays and retained state to the memory pool; and
6. cleans up the completed candidate.

Only then does it transfer staged batches to the driver's pending-output
queue. A failure publishes neither a row prefix nor a new match number or
cursor. [Streaming](streaming.md#publication) explains when the driver can
expose that queue downstream.

Pure-static Lane execution can publish directly from a selected history when the
output needs input rows, generated metadata, row cardinality, or direct counts. It
validates contiguous compressed runs, counts symbol occurrences over each
run's repeating word, and fills output in bounded chunks. Excluded rows still
contribute to counts and sequence positions. Restart targets come from the
actual selected symbols, not from input predicate membership.

`ALL ROWS` running measures use independent windows above the matcher.
[`StreamingMatchWindowExec`](../../match-recognize/src/execution/physical/running_window.rs)
handles causal `ROWS UNBOUNDED PRECEDING` through `CURRENT ROW` measures with
supported aggregates, `FIRST`/`LAST`, or `PREV`, and bounded-lookahead `NEXT`
over `ROWS UNBOUNDED PRECEDING` through `k FOLLOWING` (with physical shift and
logical `LAST` offsets `<= 1024` rows). It follows contiguous matches without
a grouping map, retaining only current aggregate values, bounded navigation
history, and—for `NEXT`—at most `k` compacted tail rows across batches.
Admission proves the partition keys, match number, and ascending match sequence
through intervening projections, filters, and compatible windows before
physical distribution and sorting enforcement. Unmatched rows qualify only when
every mask rejects them. Running `SUM` wraps on overflow for DataFusion parity
(both integer and `Decimal128`), while decimal averaging delegates to
DataFusion's decimal division.

Other measures retain DataFusion's `WindowAggExec` or `BoundedWindowAggExec`.
Each window partitions by match number and the SQL partition keys, so overlapping
winners have independent running values. Rejected candidate extensions and
deferred predicate retries precede publication and do not contribute to these
measures. Navigation windows consume the synthetic buffer rows needed for
`PREV`/`NEXT`; output filtering removes those rows after window evaluation.

Row output appends sequential source references directly from the selected span,
then uses ordinary input gathering. It preserves each selected input value,
including nullable columns and matches crossing source batches, without expanding
the selected history into per-row path steps.

Direct-count summaries can also gather input columns from the ordinary first
selected representative row. This preserves its exact values, classifier and
exclusion metadata without reconstructing the whole path or assuming that the
gathered values are constant throughout the match. All count scopes share the
ordinary count updater, weighted by each compressed word's multiplicity. Programs
containing only total counts use the selected span without a counting pass over
history; mixed total/symbol counts share one pass.

Stateful Lane and its direct batch drivers use the same compact machinery for
both admitted one-row summaries and `ALL ROWS` output (including running
measures) whenever synthetic navigation buffer rows are not emitted. That
includes symbol-target skips (`TO FIRST` and `TO LAST`) while the selected
history stays within the 64-run compact limit; longer histories hand off to
ordinary preparation.

The scanner and retained input stay frozen during preparation. Only scalar
progress crosses a pause; each chunk borrows the selected history again. Once
preparation succeeds, cleanup can discard the scanner: publication retains the
prepared output and cursor, without borrowing that history again. No expanded
path vector is needed. Compact validation admits at
most 64 runs in one call; a longer run list uses ordinary resumable validation.
With unmatched output, compact publication also marks the physical rows
consumed by the winner. PREV/NEXT output context and General scans use
ordinary output, which validates the reconstructed path before preparing it.
`output.compact_matches` counts matches committed through compact publication.

The driver records completion of each buffered partition range once, then owns
its output decision across flushing yields. Completed output no longer carries
the descriptor visit that advanced the scan. For a closed SQL partition,
`PendingPartitionOutput` retains that partition's absolute end across chunked
unmatched staging (`StageUnmatched`) and flushing (`Flush`) yields, so a later
open partition cannot extend this boundary. Deferred checks run synchronously
during candidate transitions.

Closing a logical partition does not require a separate Arrow batch when the
next closed partition is already available in the retained input head. Ordinary
rows and selected summaries can accumulate across those partitions up to their
existing flush thresholds. With unmatched output, the matcher stages
each partition's remaining unmatched rows before advancing to the next key.
For a pattern that must consume input, `SKIP PAST LAST ROW` and zero output
navigation offsets also let it emit each gap before the next winner. An ordered
child then retains its projected input ordering, including null placement. A
final sort on the same partition and order keys can disappear.

## Selected rows and visible rows

An excluded row still belongs to the selected match. For example,
`PATTERN (COLD ({- MIDDLE -}) WARM)` can consume rows 1–3 while listing only
rows 1 and 3 under `ALL ROWS PER MATCH`. Their `MATCH_SEQUENCE_NUMBER()`
values stay 1 and 3; exclusion does not renumber the path.

![A selected match contains COLD at row 1, excluded MIDDLE at row 2, and WARM at row 3. Only rows 1 and 3 appear in the visible output; the selected path determines the next search at row 4.](../diagrams/match-output-visibility.svg)

The arrow shows the default `AFTER MATCH SKIP PAST LAST ROW`: the selected
match ends at row 3, so the next search starts at row 4. The runtime derives
this position from the selected path before output filtering. For this query,
the matcher emits the selected rows with an exclusion flag, and upper output
processing removes the excluded row.

For `ALL ROWS PER MATCH`, an undecorated running `COUNT(*)` or count of a
non-NULL literal reads the selected-row sequence directly. Excluded rows
contribute before output filtering; empty matches count zero. Unmatched rows
retain NULL measure values through their final projection.
This avoids a separate DataFusion window for information already encoded by
the matcher. Value-dependent and symbol-qualified running counts use the
selected-row windows described above; simple Boolean filters can also qualify
for streaming evaluation. `DISTINCT`, aggregate `ORDER BY`, and counts with
fallible or volatile arguments retain ordinary DataFusion window/aggregate
evaluation (explicit `FINAL` modifiers are rejected during SQL parsing; see
[unsupported constructs](../sql/reference.md#unsupported-constructs) and the
[porting guide](../sql/porting.md#rewrite-unsupported-selection-features)).

<a id="partition-end-terminal-row"></a>

## Output at the end of a partition

The matcher exposes one virtual position after the final physical row of a
nonempty logical partition. Named symbols cannot consume that position, but an
end anchor (`$`) and a pattern that accepts without consuming a row can use it.

Physical candidates consume from their own immutable start. A nonempty candidate
can still evaluate `$` at this boundary after consuming the final physical row.
In addition, the collection loop makes one separate zero-width attempt at the
known logical partition end, even after a preceding successful match. The
terminal attempt belongs to the logical partition—not to each physical head or
candidate row—so partition and output state preserve its representative input
and once-only attempt across head boundaries and yields. A nullable pattern can
accept there with or without an end anchor. This differs from
[Trino behavior](../sql/porting.md#compare-complete-results).

An accepted path there has no physical starting row. Visible `ALL ROWS PER MATCH`
output preserves only input columns named directly in `PARTITION BY`; other
input values are null. The private selected-row stream and `ONE ROW PER MATCH`
retain the fields needed to evaluate partition expressions, taking them from
a representative row in the logical partition. Those internal dependencies
preserve computed partition keys without exposing a physical row in the
terminal marker or adding that row to the match.

### Output filters and plan properties

For visible `ALL ROWS` output, the physical optimizer can push down an immediate
filter when it rejects an entire kind of row:

- `WHERE cls IS NOT NULL` on a `CLASSIFIER()` measure suppresses empty matches
  and unmatched rows (empty matches still advance `MATCH_NUMBER()`, so surviving
  rows can have gaps).
- `WHERE mn IS NOT NULL` on a `MATCH_NUMBER()` measure removes unmatched rows
  and keeps empty matches.
- A null-rejecting filter on a non-key input column suppresses just the terminal
  marker while preserving empty matches at physical positions.

`EXPLAIN` shows these choices in `synthetic_filter`. A comparison such as
`qty > 10` still keeps a filter on surviving rows, while an `IS NOT NULL` check
can disappear once every surviving row satisfies it. Dictionary and run-end
encoded columns can contain logical nulls even with a required input field; if a
fused projection returns a dictionary column, it keeps its indexed projection to
preserve Arrow IPC dictionary attributes. Fallible or volatile predicates retain
ordinary evaluation.

Physical plan properties follow the same output bindings:

- **Equivalences and ordering:** When a virtual empty row can appear, input
  ordering, constants, and column equivalences survive only for fields that the
  row retains (other fields can become null). When the physical stream emits
  navigation buffer rows for output `PREV`/`NEXT`, the matcher drops inherited
  input orderings and the input `ORDER BY` suffix while keeping
  match-number/sequence ordering for navigation; native direct summaries
  suppress those buffer rows and therefore retain inherited input ordering
  under `PAST LAST ROW` (for all projected fields when no virtual empty rows
  can appear, and for retained partition-key fields otherwise, subject to
  partition-order preservation). With `ALL ROWS PER MATCH`, no navigation
  buffer rows, and matched rows only, physical rows within each match follow
  `ORDER BY`, so ordered partition keys can be advertised followed by match
  number and projected order columns.
- **Uniqueness:** Input uniqueness constraints survive projection only when the
  skip mode is `PAST LAST ROW`, no virtual empty rows can be emitted, and the
  physical stream emits no navigation buffer rows. Native direct summaries
  suppress navigation buffer rows even with nonzero output `PREV`/`NEXT`
  offsets, so they retain input uniqueness under `PAST LAST ROW` when no
  virtual empty rows can be emitted. `OMIT EMPTY MATCHES` adds no virtual row
  so passthrough value equivalences remain valid, while uniqueness and ordering
  still require the conditions above.

<a id="one-row-summary-admission"></a>
<a id="summary-finalizers"></a>

## Which summaries can run inside the matcher?

Every `ONE ROW PER MATCH` query uses either a **direct in-matcher finalizer**
(producing one summary row directly from the winning match) or **ordinary
DataFusion aggregation** (grouping the matcher's selected rows by partition keys
and match number). Both routes run after match selection and preserve the winner
and `AFTER MATCH SKIP`.

| Summary family | Finalizer | Admitted forms and limits |
| --- | --- | --- |
| Row counts | Direct (`DirectCount` / shared) | `COUNT(*)` and `COUNT(symbol.*)`; an empty descriptor list still publishes one representative row per match. |
| Input endpoints | Direct (`DirectEdge`) | `FIRST`/`LAST` with literal logical offsets `0..=256` (`MAX_DIRECT_EDGE_OFFSET = 256`), physical `PREV`/`NEXT` (checked separately for physical shift bounds and optional literal defaults), and compound `PREV`/`NEXT(FIRST/LAST(...))` over retained match and partition history without emitting synthetic navigation buffer rows. Missing symbols or out-of-bounds targets yield `NULL` or the literal default while preserving in-bounds SQL `NULL`s. Logical offsets `> 256` retain ordinary evaluation. |
| Metadata endpoints | Direct | Bare or `FIRST`/`LAST` `CLASSIFIER()` and `MATCH_SEQUENCE_NUMBER()`. Nonempty bare metadata selects the last assigned row; `FIRST`/`LAST` include excluded rows. For an empty match, bare sequence number is `1` and classifier / explicit `FIRST`/`LAST` metadata are `NULL`. |
| Typed value reductions | Direct (`DirectSliceAgg` / `DirectRegister`) | `SUM`, `MIN`, `MAX`, `AVG`, and `COUNT(column)` on `Int32`, `Int64`, `Float32`, `Float64`, and `Decimal128`, subject to supported result types (`Float32` requires `Float64` results except for `COUNT`; decimal-result `AVG` requires precision at most 25 and nonnegative scale). `SUM`/`MIN`/`MAX`/`AVG` also admit infallible widening casts from `Int32` to `Int64`, and from `Int32`, `Int64`, `Float32`, or `Decimal128` to `Float64`. `DirectRegister` forwards an already-computed `DEFINE` register from a winning candidate; `DirectSliceAgg` reduces assigned rows from the elected match. Both include excluded assignments and skip `NULL`s (empty selection gives `0` for `COUNT` and `NULL` otherwise). |
| General measures | DataFusion aggregate | Any measure list with a user `FILTER`, `DISTINCT`, reduction `ORDER BY`, unsupported type/argument, logical offset `> 256`, or input-column summaries in programmatic plans with unprepared floating-point partition keys. |

Before summary admission, logical planning simplifies several common patterns so
they can use direct finalizers or avoid extra work: plain unqualified
`FIRST`/`LAST`, `MIN`/`MAX`, `BOOL_AND`/`BOOL_OR`, and `BIT_AND`/`BIT_OR` of an
exact partition key reuse that key when every match consumes a row (preserving
float signed-zero semantics by keeping float `MIN`/`MAX` and `FIRST`/`LAST` on
actual selected rows); `COUNT(symbol.key)` lowers to the symbol's row count with
a `NULL`-key guard when needed; an outer query discarding every aggregate value
can request one representative per match (except for float keys); and filtered
aggregates with fallible or volatile sort keys evaluate their filter once to
guard the sort key. See [`planning/measures.rs`](../../match-recognize/src/planning/measures.rs)
and [`planning/logical/output.rs`](../../match-recognize/src/planning/logical/output.rs).

At runtime, compact summaries use one resumable preparation cursor for captured
facts, winning registers, input reductions, and offset endpoints. Typed reductions
stay compact across batch boundaries and work-budget pauses without expanding a
match into rows. Metadata IDs resolve to UTF-8 / `Int64` in bounded chunks at flush.
A direct publisher handles captured facts and inline reductions or history scans
that fit its work budget. It also handles short contiguous `ALL ROWS` spans,
including classified spans with bounded single-symbol runs, when they fit before
the next flush. Larger work and flush boundaries use shared resumable preparation.
Both paths reserve summary columns before appending values and commit match
numbering and the skip cursor only after publication succeeds.

Parallel summary execution adds locality requirements. Those checks are part
of [Halo eligibility](parallel_matching.md#halo-eligibility), not summary
admission itself.

## Implementation

- Output plan and summary selection:
  [`matching/output_plan.rs`](../../match-recognize/src/execution/matching/output_plan.rs)
- Mutable finalization and publication staging:
  [`storage/accumulator.rs`](../../match-recognize/src/execution/storage/accumulator.rs)
  and
  [`storage/output/`](../../match-recognize/src/execution/storage/output)
- Logical summary admission:
  [`logical/program.rs`](../../match-recognize/src/planning/logical/program.rs)
  and
  [`measures.rs`](../../match-recognize/src/planning/measures.rs)
