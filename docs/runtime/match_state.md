# Match state and transition updates

An aggregate in `DEFINE` changes while NFA threads are still competing inside
one candidate scan. For `COUNT(A.*) >= 3`, every active thread needs its own
count. Threads can fork, advance independently, or disappear, so one
query-level DataFusion aggregate cannot hold that state.

Planning chooses an exact state representation before execution reads a row.
Common fixed-size state can live in registers copied with a thread.
Navigation history uses shared copy-on-write storage. Aggregates outside those
forms keep a thread-local DataFusion accumulator. A proved `FIRST` value can
instead read the retained candidate-start row without owned aggregate state.
These choices change storage and execution cost, not SQL results.

A proposed transition keeps its state private until the symbol condition
passes. The predicate can use static input membership, locally maintained
state, or a synchronous history check with an optional local guard.
[Predicate evaluation](predicates.md)

<a id="state-update-programs"></a>

## Updates and predicate evaluation are separate programs

The matcher uses two executable forms:

- A **state-update program** mutates aggregate and navigation state when a
  thread takes a symbol transition.
- A **bound direct predicate** reads the current row and thread state and
  returns a SQL Boolean without mutating either.

One form does not imply the other. A direct predicate can read accumulator-backed
state, register-backed state, a proved input projection, or no managed state. The
[evaluator-selection rules](predicates.md#evaluator-selection) decide how an
expression reads that state. Physical evaluation reads hydrated
register projections, input projections and accumulator results. Several
projections can share one state update.

Planning validates tentative register recipes as one program. Physical
construction then binds row inputs, state cells, navigation, symbol records,
and selected direct predicates. Runtime reads those bindings to find each
writer's inputs and update its state.

<a id="register-admission"></a>

## Register admission is exact

`Registers` requires the exact DataFusion built-in implementation or the
project's validated `PREV` implementation. A same-name custom function does not
qualify. Admission follows normalization and input preparation: safe computed
arguments and `FILTER` expressions can first become prepared input columns.
`DISTINCT`, `FILTER`, ordered arguments, explicit null treatment, semantic
metadata other than `FIRST`/`LAST`/`PREV(CLASSIFIER())`, and unrecognized
argument shapes that remain at that stage retain a DataFusion `Accumulator`.

| Family | Admitted input | State or result boundary |
| --- | --- | --- |
| `COUNT` | Supported wildcard, direct column, alias-wrapped direct column, or supported non-null literal. | `COUNT(column)` uses the validity bitmap for ordinary Arrow arrays and follows encoded rows to determine logical NULLs. |
| `SUM` | One direct numeric column with an exact state representation. | Signed and unsigned integers, Float32/64, and Decimal128 where the selected operation supports them. |
| `MIN`, `MAX` | One direct value column with an exact state representation. | Numeric values above, the temporal word domains in [`words.rs`](../../match-recognize/src/core/vm/words.rs) (`Date32`, `Date64`, `Time32(Second)` / `Time32(Millisecond)`, `Time64(Microsecond)` / `Time64(Nanosecond)`, `Timestamp(_, _)` including timezone-aware, and `Duration(_)`), and string or binary columns (`Utf8`, `LargeUtf8`, `Utf8View`, `Binary`, `LargeBinary`, `BinaryView`, `FixedSizeBinary`) tracked as retained-row coordinates. |
| `AVG` / `MEAN` | One direct numeric column or canonical Float64 coercion. | Value plus count. Decimal128 through precision 25 keeps a decimal sum; wider Decimal128 and Decimal256 retain Accumulator state. |
| `BOOL_AND`, `BOOL_OR` | One direct Boolean column. | Boolean update with SQL null tracking. |
| Variance and standard deviation | Canonical sample or population implementation over one numeric column. | Shared Welford state. |
| Built-in `FIRST_VALUE`, `LAST_VALUE` | One direct value column after exact matcher extraction. | Navigation storage or, for proved leading `FIRST`, the retained candidate-start row. |
| Internal `PREV` | One direct value column with planner-validated mask, offset, and default. | Navigation storage rather than aggregate registers. |

`COVAR_POP`, `COVAR_SAMP`, `CORR`, every `REGR_*` aggregate (including
`REGR_COUNT`), and integer `BIT_AND`, `BIT_OR`, and `BIT_XOR` retain DataFusion
Accumulator state. This state choice still permits a Typed predicate to read
their result. Boolean `BOOL_AND` and `BOOL_OR` retain register support.

Register-backed floating-state aggregates admit primitive numeric and
Decimal128-to-Float64 casts. Decimal256 and nonnumeric cast sources fall back.
For `FixedSizeBinary(1..=16)` and `Decimal256`, `COUNT` (which reads only row
presence or the validity bitmap) and proved leading `FIRST` (`CandidateStart`,
shown as `Registers` in EXPLAIN) qualify for `Registers`; `FixedSizeBinary`
`MIN`/`MAX` also track retained-row coordinates in `Registers`. All other
`FixedSizeBinary` and `Decimal256` value aggregates and managed navigation use
Accumulator state. These backend choices do not remove their SQL support or
force every predicate to use the same evaluator. The authoritative classifier is
[`vm_assembly/recipe.rs`](../../match-recognize/src/planning/vm_assembly/recipe.rs).

Dedicated FixedSizeBinary and Decimal256 value state is an intentional scope
decision pending a concrete workload in a
[GitHub issue](https://github.com/datafusion-contrib/datafusion-match-recognize/issues).
The fallback preserves SQL support; restoring specialized state requires a
workload justification and fresh measurements against then-current dependencies.

The routed aggregate record carries decisions that runtime must not
reconstruct:

| Recorded fact | Runtime use |
| --- | --- |
| `Batch` or `PreviousValue` accumulator input | Select the values presented to a thread-local accumulator. |
| Exact built-in row-counting `COUNT` | Advance once for every accepted row in its symbol scope. |

<a id="candidate-start-projection"></a>

### FIRST can read the candidate-start row

For plain `FIRST` over a supported scalar column, planning can prove that
every match begins with the aggregate's symbol. For example,
`FIRST(DISPATCH.product_id)` and `FIRST(DISPATCH.ts)` in
`PATTERN (DISPATCH OTHER{0,12} RECEIPT)` both read the first physical row. Unqualified `FIRST` can
use the same proof. Optional prefixes or alternatives with different first
symbols do not qualify.

The `CandidateStart` result source records the checked input column and uses
the candidate's absolute start coordinate to read retained input. Numeric and
temporal predicates read the typed Arrow value, and string comparisons borrow
its bytes. A Physical predicate reads the same value. EXPLAIN shows `Registers`
for this projection. It needs no register or navigation storage. A NULL in the
first row stays NULL even when later rows contain a value.

This proof does not extend string navigation generally: non-leading string
`FIRST`, string `LAST`/`PREV`, and calls with explicit null treatment or other
unsupported options retain their ordinary Accumulator path. Disabling the
register aggregate backend also keeps that path.

<a id="aggregate-sharing"></a>

## Compatible work shares state

Planning can reuse one nonvolatile managed aggregate across `DEFINE`
conditions when the complete aggregate expression, implementation identity,
decorators, and update-controlling symbol are equal. Every predicate keeps its
own reference to the canonical dense aggregate ID. Sharing preserves the
predicate's local and history bindings.

Register assembly also combines compatible projections:

- `SUM` and `AVG` projections over the same scope and input share `(sum, count)`
  register state;
- variance and standard-deviation projections share three-word Welford state; and
- compatible navigation histories share storage even when callers use different
  missing-history defaults or request smaller depths from the same ring buffer.

Navigation preparation shares the current-row read when several scopes use
the same column and value domain. Their FIRST/LAST/PREV histories and update
scopes remain separate, including each history's Missing/Null/Value state.

Register sharing keys include the final state kind, update-controlling symbol,
and ordered case-normalized inputs. Custom implementations and different keys
do not share.

<a id="navigation-state"></a>

## Navigation preserves Missing, Null, and Value

Register-backed navigation stores `FIRST` with logical offsets `0..=255`
(`MAX_FIRST_OFFSET = 255`) and `LAST` or causal `PREV` up to depth `<= 31`
(`MAX_PREV_DEPTH = 31`). Supported value domains are Boolean, signed and unsigned
integers, Float32/64, Decimal128, the temporal domains listed in the
[register admission table](#register-admission-is-exact) above, and `CLASSIFIER()`
(`NavigationValueDomain::Classifier`). Proved leading `FIRST` (`CandidateStart`)
also serves `FixedSizeBinary(1..=16)` and `Decimal256` without allocating
navigation storage; other semantic metadata, `FixedSizeBinary`, and `Decimal256`
managed navigation keep their values in DataFusion accumulators.
The register classifier declines unsupported domains or call shapes, offsets or
depths beyond these caps, and retained defaults that do not have the required
literal shape or cannot be cast.
Source lowering is stricter: a row-dependent navigation default is a planning
error, not an Accumulator fallback.

Input-only unqualified and current-symbol `PREV` and `NEXT` can use
`LAG` and `LEAD` windows or matcher-owned physical offsets over the ordered
partition. Eligible other-symbol offsets prepare the shifted value over the
same partition. Causal `PREV(..., 0)` reads that value from the latest accepted
row of its symbol. Deferred `PREV` without row-scoped metadata (`CLASSIFIER()`,
`MATCH_SEQUENCE_NUMBER()`, `EXCLUDED()`) preserves partition-wide lookbehind,
while forms reading row-scoped metadata keep the candidate start as their
backward-navigation boundary.
[Physical offset preparation](predicates.md#source-selection)

Storage is shared according to the requested history:

- `LAST`, `PREV(..., 0)`, and `PREV(..., 1)` use the same last-value storage;
- a depth-one request promotes that storage to retain the preceding value;
- deeper `LAST`/`PREV` requests for the same `(scope, domain, input)` coalesce
  into one circular buffer sized to the maximum requested depth and share one
  update; and
- a default is not part of the storage key.

Navigation returns one of three outcomes:

| Outcome | Meaning |
| --- | --- |
| Missing | The requested position does not exist. Its typed default or SQL null applies. |
| Null | The position exists and stores SQL `NULL`. A default does not replace it. |
| Value | The position exists and stores a typed value. |

The navigation reader keeps those states distinct when it applies a default:

![With a PREV default of -1, an absent position returns -1, an existing position containing SQL NULL returns NULL, and a position containing 42 returns 42.](../diagrams/navigation-outcomes.svg)

Construction casts each default to the authoritative value type once. A
failed cast moves that navigation request away from registers. Target
arithmetic outside the input range produces Missing; it is not malformed
executable data.

Assembly builds navigation input bindings, storage and projections together
in request order. Physical planning derives each symbol's navigation writers
from the scope, domain and input index recorded in the layout. Its source contract is in
[`vm_assembly.rs`](../../match-recognize/src/planning/vm_assembly.rs),
and shared layout types are in
[`core/vm/mod.rs`](../../match-recognize/src/core/vm/mod.rs).

<a id="atomic-assembly"></a>

## Assembly publishes one complete program

Classification either creates a complete register recipe or declines that
route. Assembly considers all recipes, shared state owners, navigation
requirements and input bindings together. If a register or navigation
capacity, binding or layout check fails, planning moves the attempted
register routes to Accumulators as a group.

Each symbol has an ordered list of register writers. A writer identifies the
aggregate that owns the state and, when needed, a bound row input. Unqualified
aggregates advance on every accepted symbol. Two statistical results sharing
one state have one writer. The register layout supplies each owner's exact
type, state slots and optional count slot.

The layout checks storage capacities and indices once. Physical binding resolves
columns and specializes each writer to its storage and row inputs. Direct Arrow
updates and cached-row updates share that single bound writer table.
A nullable argument guards the entire update, including its non-null count.
Navigation writers use the layout's symbol scope and update copy-on-write
history. Both kinds declare the row inputs that execution needs.
See the [writer declarations](../../match-recognize/src/core/vm/mod.rs)
and [physical binding](../../match-recognize/src/execution/matching/program/build.rs).

The bound predicate reads the values produced by these updates.

<a id="register-layout"></a>

## Layout and tiers bound thread state

A register word is one 64-bit storage slot. Every generic thread stores up to
16 register words inline (`MAX_INLINE_REGISTERS = 16`), and programs that need
17..=64 words (`MAX_REGISTERS = 64`) spill the extra slots into a copy-on-write,
memory-accounted `AccountedCowSlice<u64>` frame without growing inline thread
state. Boolean, integer, and floating values occupy one word, Decimal128
occupies two. FixedSizeBinary and Decimal256 have no register or
VM-navigation value domain. Counts and online
statistical state can require additional words. All register-backed aggregate
state for the program must fit within `MAX_REGISTERS`.

General scans use one `ActiveThread` and one `ThreadBuffers` layout. Optional
`SharedAccumulatorSet` storage stays absent for register-only programs and forks
with copy-on-write ownership for accumulator-backed programs. Navigation storage
is allocated lazily on first write (`ActiveThread::nav_mut`), while `VmTier`
governs layout validation, Lane control admission, compact thread equivalence,
EXPLAIN markers, and `route.tier.*` metrics.

`RegisterLayout` pairs each managed aggregate with optional register storage,
its result source, and optional non-null tracking. A navigation-backed value
has no aggregate-register allocation. A candidate-start projection has neither
aggregate-register nor navigation allocation. An accumulator-backed value is
bound directly to its DataFusion accumulator result. The immutable layout
also records row inputs, navigation bindings, and tier.

| Tier | Navigation capacity | Plan marker |
| --- | --- | --- |
| Compact | No navigation slots or deep-`PREV` buffers. | `Registers[Compact]` |
| Standard | Up to 16 navigation slots and up to 16 deep-`PREV` buffers (independent limits). | `Registers` |

Exceeding either limit causes atomic downgrade to Accumulator state. Decimal128
values consume two consecutive slots or buffers, so each limit admits eight
independent Decimal128 values. The limit bounds
register navigation storage; it does not reject SQL queries or cap navigation
managed by DataFusion accumulators. Compact and Standard navigation can coexist
with mixed Registers and Accumulators. Generic and packed matching strategies
use the same validated navigation layout; packing is not another semantic form.

Exact slot and initialization rules are in
[`vm/mod.rs`](../../match-recognize/src/core/vm/mod.rs) and
[`register_layout.rs`](../../match-recognize/src/core/vm/register_layout.rs).

<a id="executable-validation"></a>

## Physical construction rejects incoherent state

The executable program is created only when:

- slot 0 is the empty NFA entry and every user `SymbolId` equals its dense
  table position;
- aggregate backends agree with the owners encoded by their bound state cells;
- aggregate records, state cells, symbol records, and selected predicates have the
  planned cardinalities;
- direct predicate inputs resolve uniquely with the expected Arrow and VM type;
- branches, operands, registers, navigation slots, buffers, depths, and
  aggregate sources are in range; and
- optimized variants retain the base dense symbol domain while their sparse
  static view contains only live row-consuming symbols.

Typed source binding resolves an exact name first and otherwise accepts one
unique case-insensitive match. Register assembly requires unique case-insensitive input names.
Ambiguity moves the complete attempted program away from registers. State updates and predicates cannot silently select
different columns.

The immutable `ExecutableMatchProgram` is shared across physical partitions.
Each stream creates private mutable services from one executable variant.
Cooperative continuation preserves that variant identity.

<a id="transition-update-order"></a>

## A thread transition updates scratch state before it commits

A thread transition performs work in this order:

1. Clone successor state for a fork, temporarily take the source for a
   consuming transition, or move owned accumulator and position history across a
   static non-demanded transition when every remaining sibling edge is a
   read-only terminal exit over pure built-in accumulators (hydrating those
   read-only exits from the parent's primitive aggregate snapshot).
2. Run the closed accumulation program.
3. Pass its work-report boundary.
4. Run the closed navigation program.
5. Pass the final state-update boundary.
6. Evaluate any uncached arguments for aggregates that receive the transition's
   symbol, then update their thread-local DataFusion accumulators. Other
   candidates in the same row can reuse the evaluated arguments.
7. Evaluate the stored symbol condition against the updated successor.

The first accumulator argument or Physical predicate that needs the input
materializes the one-row batch and accounts for the column slices. Later reads
in the same row-processing pass reuse that batch.

Only an accepted verdict commits the successor. A cached rejection can stop
before successor state exists. A later rejection discards the forked scratch
state or restores a temporarily taken source. Update, allocation, work-report,
and predicate failures follow the same rollback rule. If an operation and its
boundary callback both fail, the operation error remains primary.

A cached acceptance reuses the Boolean verdict while applying the required
updates. A volatile expression in a local predicate or Hybrid guard keeps its
candidate-local evaluation and disables verdict reuse for that symbol.
When the matcher uses a volatile managed accumulator, it disables verdict
reuse by match start. Equal aggregate values or equal update histories can
carry different accumulator state, so neither proves thread equivalence.

A synchronous history check includes the proposed symbol. The transition
retains its successor and source across a cooperative yield and resumes
without repeating state updates; only a passing check publishes the successor.

Packed Lane and continuous-cursor scans execute the same update kernels in the
same order; see [continuous Lane](matching.md#continuous-lane) for in-place
single-frame updates and [selected output](output.md) for forwarding winning
registers into `MEASURES`.

The [matching runtime](matching.md) places this transaction inside a candidate
scan and restart.

### Share accumulator state until a path changes it

A fork preserves the source path's accumulator set and initially shares it
with the successor. Before mutating a shared set, the runtime prepares fresh
DataFusion accumulators. It exports the old state and merges it into the new
set. Export can consume an accumulator's state, so the runtime also restores
the source from the exported state. Exclusive state can update in place.

For example, with `COUNT(DISTINCT temperature) <= 2`, proposing a third distinct
temperature raises the count to three; the predicate rejects that row and the
surviving state retains only the first two distinct values.
The [direct source reader](../../match-recognize/src/execution/matching/row_loop/direct_predicate/inputs.rs)
reads the proposed count independently of the accumulator's storage.

See [shared accumulator sets](../../match-recognize/src/execution/matching/row_loop/types/shared_sets.rs)
and [transition evaluation](../../match-recognize/src/execution/matching/row_loop/aggregate_engine/transition_eval.rs)
for the copy-on-write and rollback boundaries.

<a id="state-null-and-errors"></a>

## Null state is not invalid state

`COUNT(*)` is non-null. Nullable register sums, extrema, Boolean aggregates, averages, and variance
projections retain enough count or
population information to return SQL null at the same boundary as DataFusion.
When an input is null, its writer skips the entire update, including both the
running sum and population for `AVG`. Accumulator-backed families preserve
DataFusion's own null and population rules.

Full UInt64 words, Float32/64 bit identity, total floating-point extrema order,
and fixed-width decimal wrapping are preserved by the operations in
[`accumulation.rs`](../../match-recognize/src/execution/matching/row_loop/vm_executor/accumulation.rs) and
[`words.rs`](../../match-recognize/src/core/vm/words.rs).

A valid null aggregate result and Missing navigation are expected SQL states.
A missing generated column, wrong type, bad slot, inconsistent writer, or
unsupported retained default is instead a construction error with context.
Invalid executable data never becomes null, zero, or `false`.

Route and backend names shown in plans are defined in
[Plan display and metrics](../explain.md). Resource and work controls are in
[Runtime resources](resources.md), and operational diagnosis starts in the
[troubleshooting guide](../troubleshooting.md).

<a id="match-state-code"></a>

## Code and tests

| Concern | Owner | Focused evidence |
| --- | --- | --- |
| Recipe classification and atomic assembly | [`recipe.rs`](../../match-recognize/src/planning/vm_assembly/recipe.rs) and [`vm_assembly.rs`](../../match-recognize/src/planning/vm_assembly.rs) | capacity and atomic-downgrade tests in [`typed_route.rs`](../../match-recognize/src/planning/vm_assembly/tests/typed_route.rs) |
| Navigation planning | [`vm_assembly.rs`](../../match-recognize/src/planning/vm_assembly.rs) | focused navigation assembly tests |
| Register writers and storage bounds | [`match-recognize/src/core/vm/`](../../match-recognize/src/core/vm) | tests in [`register_layout.rs`](../../match-recognize/src/core/vm/register_layout.rs) |
| Executable binding | [`build.rs`](../../match-recognize/src/execution/matching/program/build.rs), [`validated_vm.rs`](../../match-recognize/src/execution/matching/program/validated_vm.rs) | direct symbol construction and single-pass writer binding tests |
| Transition execution | [`vm_executor.rs`](../../match-recognize/src/execution/matching/row_loop/vm_executor.rs) and [`aggregate_engine/`](../../match-recognize/src/execution/matching/row_loop/aggregate_engine) | transition and mixed-backend navigation tests |

`cargo test -p datafusion-match-recognize --all-features`
covers the cross-crate state contract.
`cargo test -p match-recognize-testing-e2e --test e2e -- route_confidence:: aggregate_tier_confidence::`
covers aggregate backend and symbol-route selection.

### Shared packed navigation storage

Lane and General use the same `PackedNavigationLayout` and navigation update/read
logic. Each frame stores only the slots and PREV history required by its program.
Two-bit presence tags distinguish missing history from SQL NULL; value words for
missing and NULL entries remain zero. FIRST's pending ordinal counter and the full
PREV history are part of the frame, so equal frames have equal future behavior.

General stores an optional `SharedNavigationFrame` on each thread, using the same
pool-accounted `AccountedCowSlice<T>` as primitive aggregate snapshots. The first
navigation write allocates a zeroed frame; Compact threads never allocate one.
Forks share an `Arc`, and exclusive owners mutate in place without allocation.
A shared mutation admits a fresh copy before replacing ownership, so pool denial
preserves both threads. Dropping the last owner immediately frees the frame and
its reservation, including on rollback or cancellation. Thread dedup compares
and hashes canonical words rather than allocation identity. Lane retains its
own flat navigation bank and uses the same immutable layout and views.
