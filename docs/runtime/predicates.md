# Plan and evaluate DEFINE predicates

A static DEFINE reads ordered input rows and physical offsets. A stateful
DEFINE also reads a candidate's assignments or evolving state. A candidate is
a possible match, including its path and any values needed to test it.
The matcher uses prepared Boolean inputs, packed membership, or predicates
evaluated on demand according to the information each condition needs.

## Information needs determine the mode

The information a condition needs determines how it runs. Read its EXPLAIN
label alongside the input and candidate bindings.

| Information needed | EXPLAIN label | Runtime action |
| --- | --- | --- |
| Static input | `Static` | Read prepared Boolean values or classify ordered input. |
| Demanded input-only predicate | `Incremental` | Evaluate lazily when a candidate tests the symbol. |
| Local candidate state | `Incremental` | Evaluate a bound direct predicate, bound DataFusion expression, or constant. |
| Candidate history with a local guard | `Hybrid` | Evaluate the local guard first. When it cannot decide, check the classified history. |
| Candidate history alone | `Deferred` | Check the classified history before committing the proposed assignment. |

A local expression outside the supported typed operations uses a bound
DataFusion expression.

Aggregate storage is a separate decision. A managed aggregate can use compact
`Registers` or a thread-local DataFusion `Accumulator`. Either backend can
feed a local predicate, and local predicates can also use just the row and
match metadata.

## Determine the required information

Planning validates the source and performs the existing safe normalizations
before selecting a DEFINE mode. This decision is shared by SQL,
programmatic planning, low-level construction, and Substrait import.

| Expression in DEFINE | Preparation |
| --- | --- |
| `price > 10` | Evaluate the ordinary row expression in the input projection. |
| Eligible `PREV(price)` or `NEXT(price)` | Read the ordered partition through `LAG` or `LEAD`, or use matcher-owned offsets when the physical plan supports them. |
| Safe `A.price` or `LAST(A.price)` within `DEFINE A` | Use the existing current-row normalization when it preserves evaluation scope. |
| Scalar `CLASSIFIER()` within `DEFINE A` | Normalize to the defining symbol's literal. |
| `FIRST`/`LAST`/`PREV(CLASSIFIER())` within `DEFINE` | Maintain in managed navigation state (runtime symbol IDs in `Registers` navigation slots, or `Accumulator` fallback beyond register capacity/depth). |
| A condition completely simplified to input-only work | Prepare its normalized result. |
| Residual candidate aggregates, other-symbol history, or match metadata | Evaluate against the evolving candidate state. |

Static membership depends on ordered rows. Infallible predicates can use the
shared vectorized `StaticClassification` adapter after ordering. Fallible and
volatile static predicates retain local candidate evaluators. Nonvolatile,
input-only arithmetic can additionally use a private packed classification cache.
A successful chunk supplies exact membership; a failed chunk remains unavailable
and the original evaluator runs only when a transition tests that symbol.
Checked Int64 arithmetic can read current and shifted leaves directly. Clean
batches can omit offset-column materialization when every offset consumer uses
that cache. Volatile predicates always remain on demand. These local bindings
disable candidate-skipping and Halo proofs so a short partition or trailing tail
cannot hide a reached error. Local binding applies DataFusion type
coercion to the complete expression, including CASE branches and typed NULLs,
without evaluating or simplifying the predicate.

When a static expression cannot move into raw classification, its input
projection or window still computes it. When Lane is enabled, the adapter packs
those Arrow Boolean columns into the membership words used by raw comparisons,
retaining the original Boolean arrays.

Input projections and input windows still own expressions below the matcher.
A volatile argument lowered from `PREV` to `LAG` follows DataFusion's window
evaluation, which can revisit buffered arguments as batches arrive; its
invocation count can therefore differ from an ordinary input projection and
depend on batching. Static admission preserves that evaluation scope.

The [SQL reference](../sql/reference.md) defines the supported syntax.

## Preserve rows and SQL truth

An omitted DEFINE means TRUE. Columns use SQL `IS TRUE`, and Boolean
lookup checks both the Arrow validity and data bits. Packed classification
also sets a symbol's membership bit only when its predicate is SQL TRUE.

Preparation retains every input row. A row satisfying no symbol still affects
adjacency, offsets, partition boundaries, and candidate starts. One row can also
satisfy several symbols; the selected path determines its actual classifier.

The matcher still owns pattern preference, repetition, anchors, exclusion, skip,
and selected paths. Input preparation does not make those decisions.

## Keep output independent of DEFINE evaluation

Static DEFINE support retains aggregate and navigation MEASURES, including
symbol-filtered aggregates, output metadata, and selected-match navigation.
These values are computed for selected matches.
See [output](output.md) for the common finalization and publication contracts.

<a id="static-extraction"></a>

## Match-independent work runs before matching

Planning gives match-independent expressions generated `__mr_static_*`
bindings, following DataFusion's optimized projections (so common subexpression
elimination is preserved and runtime bindings never rebuild from stale
pre-optimization provenance). The physical optimizer can also omit known `NULL`
and Boolean constants from the sort payload and restore them above the sort,
and can classify eligible static comparisons after ordering—including over
[hash-grouped ordered input](../explain.md#ordering-the-matcher-input)—reading
the raw input once per batch.

For eligible `ThresholdSafe` compact layouts that do not use replay-free one-row
pruning and have no offset columns, demanded expressions, or neighbor lookups,
that post-order classification runs once at matcher admission while the upstream
sort or hash-grouped order transport stays narrow. The matcher widens retained
history and the partition buffer to the working schema, trading extra memory
residency while a match remains open (including under shared finite-pool
concurrency) to avoid re-classifying buffered rows during replay. Other layouts
keep their existing placement: compact inputs with virtual computed fields
expand the selected head after lookahead and replay, scratch-only fields are
supplied during fallback evaluation, and Halo retains its planned transport
schema. In all multi-batch cases, head batch reconstruction and any Boolean
bitmap concatenation remain separate from static classification.

The matcher uses packed classification for eligible complete `Static` conditions
and leading `AND` guards, which reject on `FALSE`. Leading `OR` guards
(`BooleanOr`) instead short-circuit on `TRUE` through projected Boolean columns
and `or_passes`; they disable packed eligibility. For either guard, `NULL` leaves
the candidate for ordinary predicate evaluation. Later Boolean terms stay in
original order so short-circuiting skips them after a decisive earlier result.
A shortcut reuses only the Boolean verdict; an accepted transition still applies
every required aggregate and navigation update before committing.

Preparation requires a safety proof for the full expression. Volatile calls
inside `DEFINE` (`random()`, `uuid()`) run on each candidate occurrence that
needs them, and fallible work such as division stays conditional on earlier
terms. For example, in `DEFINE A AS price > 10 AND COUNT(A.*) >= 3`, the input
plan computes `price > 10` while the thread-local count stays in the matching
program. `match_recognize.diagnostics.disable_static_extraction` disables this
predicate extraction (not independently valid input windows).

Planning also normalizes direct `CLASSIFIER()` in `DEFINE A` to `'A'`, routes
`FIRST`/`LAST`/`PREV(CLASSIFIER())` through managed navigation state, and lowers
eligible input-only navigation to input windows (which physical planning can
later absorb as matcher-owned `physical_offsets`).

<a id="source-selection"></a>

## Source selection preserves history meaning

A local expression can read literals, current-row values, extracted static
values, managed aggregate projections, match counters, or admitted direct
navigation. Source selection checks whether those values are available with
the meaning the query requires. Volatile expressions are never shared across
independent evaluations, and exact implementation identity matters: a custom
function with a built-in name does not inherit the built-in route.

### Managed values and local availability

- Managed values bind through fields recorded after DataFusion coercion;
  missing or ambiguous fields fail closed. Backend choice, `DISTINCT`, and
  aggregate provenance do not by themselves narrow direct predicate admission.
  If extraction leaves a raw match-scoped aggregate or window, the complete
  condition remains `Deferred`.
- When every required value is available locally, the plan shows `Incremental`.
  A `Hybrid` condition retains a local guard and the history specification; only
  an inconclusive guard triggers a history check.

### Navigation

| Navigation form | Lowering | Guard / Fallback |
| --- | --- | --- |
| `A.col`, `LAST(A.col)` (offset 0), or unqualified `LAST(col)` (offset 0) in `DEFINE A` | Reads the current proposed row; input-only, nonvolatile forms can bind to static input classification (e.g., `LAST(A.price) > 10` prepares `price > 10`). | `FIRST`, positive-offset `LAST`, other-symbol `LAST`, compound navigation, `MEASURES`, metadata/volatile arguments, and fallible work paired with match state keep candidate/history evaluation. |
| Safe `FIRST`/`LAST` arithmetic and eligible single-arg `SUM`/`AVG`/`MIN`/`MAX`/`COUNT` inputs | Prepares the computed row expression once per input row (sharing identical columns) while keeping ordinary symbol scope, ordering, and NULL/missing-anchor behavior. | Requires the shared input-safety proof below. Safe arguments of single-arg `SUM` and one-arg managed `FIRST`/`LAST` can be prepared even with `FILTER`, `DISTINCT`, ordering, or null treatment; those clauses and aggregate/navigation evaluation remain candidate-local. `AVG`/`MIN`/`MAX`/`COUNT` require plain calls. Moving arithmetic inside `FIRST`/`LAST` excludes filtered, `DISTINCT`, and explicit null-treatment forms; arbitrary UDFs and unproved fallible expressions stay in candidate evaluation. |
| Input-only unqualified or `A`-qualified `PREV`/`NEXT` in `DEFINE A` | Lowers to DataFusion `LAG`/`LEAD` or matcher-owned `physical_offsets` (`static_input=PackedNavigation` when classifying static symbols/guards over neighbors). | Clips to SQL partition bounds and requests lookahead as needed. These input-only rewrites are independent of `disable_managed_aggregates`. |
| Eligible other-symbol `PREV`/`NEXT` | Shifts the value over the same SQL partition/ordering; causal `PREV(..., 0)` reads the shifted value from the latest accepted row of that symbol. | Cross-symbol `NEXT` rewriting requires managed aggregates to be enabled; `PREV` rewriting also runs with `disable_managed_aggregates`. Direct/infallible expressions prepare one shifted column; compound expressions with casts, division, or unknown functions shift each input column plus a row-presence marker and guard evaluation in a candidate `CASE` (evaluating on real targets even with NULL inputs; returning coerced default only when the target is missing). |
| Other-symbol navigation with volatile values/keys or candidate assignments | Remains `Deferred` (`PREV` gathers preceding halo rows up to the logical partition start unless its value references row-scoped metadata `CLASSIFIER()`, `MATCH_SEQUENCE_NUMBER()`, or `EXCLUDED()`, which stay bounded by candidate match start). | Planner validates exact `FIRST`/`LAST`/`PREV` shapes (no typed `NEXT` opcode); malformed masks/params fall back. Row-dependent defaults fail planning. |

<a id="prepare-safe-firstlast-arithmetic"></a>

**Shared input-safety proof:** Eager argument preparation (for `FIRST`/`LAST`,
`physical_offsets`, and single-argument `SUM`, `AVG`, `MIN`, `MAX`, and `COUNT`
including supported `FILTER` `CASE` inputs) admits nested `+`, `-`, `*`, `/`, and
`%` on matching `Float32`/`Float64` widths, wrapping integer `+`/`-`/`*` and integer `%` (nonzero literal
divisor) with lossless coercion of both safe operands to the same integer type,
and `Decimal128` operations/casts whose declared types prove every intermediate
and final result fits within precision 38 with nonnegative scale (accommodating scale alignment, carry digits, and full
multiplication products without losing scale), as well as `Decimal128` casts to signed integers when `scale >= 0` and `10^(precision - scale)` fits the target range. Integer negation after a lossless
cast to a wider signed type is safe when the input cannot equal the target
type's minimum. `SUM`/`AVG` widening resolves
before preparation without changing scalar widths, and backend admission stays
separate (e.g., `Decimal128` `AVG` above precision 25 still uses `Accumulator`).
Integer and decimal division, unproved modulo, lossy integer coercions,
fallible casts, and general temporal arithmetic stay inside matching so skipped
rows never introduce errors.

### Metadata

- Metadata inside an aggregate or navigation call keeps its history meaning,
  except exact built-in non-`DISTINCT` `COUNT(metadata())`, which becomes
  `COUNT(1)` even with `FILTER` or user ordering; those clauses retain their
  ordinary lowering. Wrappers, custom same-name aggregates, and `DISTINCT`
  prevent that rewrite.
- Direct scalar `EXCLUDED()` uses a local Physical evaluator and the current
  edge flag; exclusion inside aggregate or navigation history follows the
  history rule.
- General typed metadata scalar inputs are limited to `MATCH_NUMBER()` and
  `MATCH_SEQUENCE_NUMBER()`. Classifier masks bind qualified navigation;
  classifier strings and exclusion flags are not general typed scalar inputs.

<a id="typed-predicates"></a>

## Typed compilation accepts the whole expression

The planner compiles the complete local DataFusion expression into a typed
tree. Leaves identify a row input, managed value, literal, static result,
metadata or navigation source. Each operation names its operands and checked
result type. DataFusion supplies coercions and result fields. The predicate
reads the proposed row and candidate state and returns a SQL Boolean.
[State updates](match_state.md#state-update-programs) maintain the values it reads.

The [compiler limits](../../match-recognize/src/planning/predicate/mod.rs)
bound source and lowered node counts, literal counts, logical operations and
simultaneously live values. Inserted casts count. A left-associated arithmetic
chain can execute with two live values even when the expression has many terms.
An unsupported expression or one that exceeds a limit retains its complete
DataFusion physical evaluation.

### Supported types and operations

The direct compiler admits Boolean logic, null checks, `IS [NOT] DISTINCT FROM`,
two-argument `COALESCE` (including `CASE WHEN x IS NOT NULL THEN x ELSE y END`),
integer and Float32/Float64 comparisons, same-scale Decimal128 comparisons,
same-type temporal comparisons, and borrowed UTF-8 comparisons and default-escape
`[NOT] LIKE` / `[NOT] ILIKE` across all three Arrow string layouts (including
lossless `Utf8` → `LargeUtf8`/`Utf8View` and `Utf8View` → `LargeUtf8` widening
casts; long patterns and non-ASCII `ILIKE` delegate to Arrow's kernels). Signed
integers (`Int8`–`Int64`) and unsigned integers
(`UInt8`–`UInt64`) support wrapping `+`, `-`, and `*`, widening mixed-width
operands to the wider operand width and wrapping at that width (matching
DataFusion `BinaryExpr`); Float64 uses IEEE arithmetic. Decimal128 supports
`+` and `-` (including mixed-scale operands) when DataFusion's inferred result
scale equals `max(s1, s2)`, and `*` when the inferred result scale equals the
sum of operand scales, checking native `i128` overflow on rescaling and
arithmetic. Signed integers, Float64 and Decimal128 support negation and `ABS`.
Fixed-length temporal arithmetic admits same-unit `Duration` `+`/`-`, naive
`Timestamp` subtraction into `Duration`, naive `Timestamp` `±` `Duration`, and
`Date32`, `Date64`, or naive `Timestamp` `±` calendar-free (`months = 0`)
interval literals.

Integer widening, integer/Float32/Decimal128-to-Float64, Float64-to-Decimal128,
and Decimal128 casts that preserve or increase scale are admitted. Decimal casts
check multiplication and precision bounds. Float32 arithmetic, Decimal256,
FixedSizeBinary, decimal division/remainder (and scale-truncating
multiplication), integer division and remainder, other scalar functions,
calendar-month or timezone-aware temporal offsets, narrowing casts, mixed-domain
comparisons and general conditionals retain the complete Physical evaluator.
This admission boundary does not restrict SQL support.

<a id="numeric-normalization"></a>

## Numeric casts follow DataFusion

The direct stack retains declared types through compilation. Integer `+`, `-`,
and `*` wrap at the wider operand width (matching DataFusion `BinaryExpr`),
while temporal arithmetic remains checked. Decimal arithmetic checks native
`i128` overflow, and decimal casts validate declared precision bounds.
Literal signed negation uses checked scalar semantics, while dynamic signed
negation follows DataFusion's wrapping array kernel. Decimal negation is checked.
Float comparisons preserve DataFusion's total NaN ordering and equal signed
zeros. Decimal-to-Float64 conversion uses the shared single-rounding conversion.

`AND` skips its right operand after FALSE; `OR` skips it after TRUE. NULL is
inconclusive and still demands the right operand. Skipped branches cannot raise
errors, and a null operand never hides errors in another demanded operand.
Each visited source, operator, Boolean guard and final result contributes one
work unit.

<a id="evaluator-selection"></a>

## Physical construction selects one local evaluator

For an `Incremental` condition, physical construction selects once:

1. A bound typed plan becomes `DirectPredicateExpr` (regardless of whether its
   managed state is register-backed, accumulator-backed, mixed, or absent).
2. A complete local expression outside direct admission becomes `Physical`,
   reading hydrated register projections and accumulator results.

Different symbols in one query can use different evaluators. Aggregate-backend
eligibility for `FixedSizeBinary`, `Decimal256`, and string domains (including
`COUNT`, retained-row `MIN`/`MAX`, and proved leading `FIRST` via
`CandidateStart`) is owned canonically by
[register admission](match_state.md#register-admission); a raw string or
`Decimal256` navigation source requiring dedicated VM navigation storage falls
back to Physical evaluation.

[EXPLAIN](../explain.md) prints `Incremental{vm:direct-expr}` and
`+DirectPredicateExpr` for a selected direct predicate, and
`vm:fallback:<reason>` when a complete local predicate uses Physical evaluation
(guard-only `Hybrid` conditions have no VM annotation). For example,
`MIN(B.txt) SIMILAR TO 'x%'` tracks the string minimum in `Registers` and
evaluates `SIMILAR TO` via `Physical`, while `MIN(B.txt) = 'x'` and
`MIN(B.txt) LIKE 'x%'` select `vm:direct-expr` over the same register-backed
minimum. Conversely, `COUNT(DISTINCT ...)` pairs
`Accumulator` state with `vm:direct-expr` when the surrounding comparison is
admitted. String correlation always compares exact values rather than
batch-local dictionary keys.

Binding resolves exact input names first, then one unique case-insensitive
match; ambiguity or inconsistent source/state bindings fail planning.

<a id="kernel-selection"></a>

## One stack evaluates the bound expression

The [physical binder](../../match-recognize/src/execution/matching/row_loop/direct_predicate/binding.rs)
resolves source names and validates their types once. The
[ordered evaluator](../../match-recognize/src/execution/matching/row_loop/direct_predicate/eval.rs)
uses one stack for all admitted values, including borrowed strings, and preserves
left-to-right demand with explicit Boolean guards. Register and navigation
reads avoid temporary Arrow arrays. Strings borrow their original input or
accumulator storage for the synchronous evaluation only.

General NFA, ordinary Lane, and the [continuous Lane](matching.md#continuous-lane)
(direct-linear and inline-multilane) loops execute this same instruction stream.
Direct-row evaluation uses already-bound native columns when its source storage
is available (falling back to ordinary evaluation on missing storage or runtime
errors); ordinary evaluation also supports retained input and accumulator values.
There is no secondary scalar evaluator or domain retry inside a direct predicate.

<a id="deferred-evaluation"></a>

## Evaluating a proposed assignment against its history

The planner binds one history specification for a condition that needs
classified rows outside maintained local state. Its optional local guard can
resolve the condition first. EXPLAIN shows `Deferred` for history alone and
`Hybrid` for history with a guard. Both labels use the same synchronous
evaluator within the candidate scan. The proposed transition remains private
until its condition passes.

The evaluator reads the graph path in input order, including the proposed
row and symbol, gathering only required columns and metadata. A preceding-row
`PREV` lookbehind halo adds available rows back to the logical partition start
for non-row-metadata values (row-scoped metadata stays candidate-bounded), and a
following-row offset adds available rows forward within the same logical
partition. Causal operations see only valid match rows, and lookbehind-only or
lookahead-only operations are isolated from the opposite halo. On first check, the candidate creates its evaluator; when both lookahead and
lookbehind are zero (`halo_free`), each deferred symbol keeps its own live
history state so alternating symbols preserve independent prefixes. Extending
the accepted prefix reuses state and earlier branching rebuilds accumulators
from the applicable saved prefix (retaining evaluated arguments or filters for
volatile/non-undoable aggregates). When a proposed row is excluded from every
operation in a predicate whose operations are all nonvolatile and
grouping-invariant, the live state stays anchored at its parent prefix without
altering saved boundaries so sibling proposals reuse it directly. Nonzero
lookahead or lookbehind disables saved-prefix reuse and rebuilds for each check.

History gathering, expression preparation, aggregate updates and result
evaluation work on bounded slices and preserve progress across cooperative
yields. Only SQL `TRUE` admits the successor; rejection discards the proposed
edge before another transition can observe it.
[Candidate state](matching.md#deferred-reconciliation) describes this publication
boundary.

When `A` is Deferred, `B` references `A` (for example, `SUM(A.temperature)`)
alongside a local temperature condition, and `C` is Static, the planner
classifies `B` as Hybrid. At execution, `A` has already passed when `B` tests
its local guard:

![For three phase-B temperatures, the guard rejects -1, accepts 23 and needs the setup sum at 24. Setup sums of 18 and 0 then give TRUE and FALSE.](../diagrams/hybrid-guard.svg)

A local SQL NULL contributes `Unknown` through `AND`, `OR` and `NOT`. A
conclusive guard can decide B using local values alone; otherwise complete
history evaluation accepts only SQL TRUE. Planning uses a guard only where
short-circuit evaluation preserves semantics, including errors.

Route names and runtime counters are defined in
[Plan display and metrics](../explain.md). The
[troubleshooting guide](../troubleshooting.md) traces an unexpected route from
those observations.

<a id="predicate-code"></a>

## Code and tests

| Concern | Owner | Focused evidence |
| --- | --- | --- |
| Dependency analysis and source preparation | [`define/preparation.rs`](../../match-recognize/src/planning/define/preparation.rs) | focused planning tests in that module |
| Whole-expression typed compilation | [`physical_derivation.rs`](../../match-recognize/src/planning/physical_derivation.rs) and [predicate compiler](../../match-recognize/src/planning/predicate/compile.rs) | [compiler tests](../../match-recognize/src/planning/predicate/tests.rs) |
| Evaluator and kernel binding | [`program/build.rs`](../../match-recognize/src/execution/matching/program/build.rs) and [`direct_predicate/`](../../match-recognize/src/execution/matching/row_loop/direct_predicate) | route-confidence and crate VM tests |
| Deferred history | [`execution/deferred/`](../../match-recognize/src/execution/deferred/) | Deferred differential and evaluator tests |

`cargo test -p match-recognize-testing-e2e --test e2e -- route_confidence:: temporal_route_confidence:: fixed_binary_route_confidence:: aggregate_tier_confidence::`
covers planned route selection.
`cargo test -p datafusion-match-recognize --all-features`
covers the cross-crate typed-predicate contract.
