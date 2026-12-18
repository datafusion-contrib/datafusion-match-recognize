# SQL reference

This reference describes the SQL accepted by the current extension, including
defaults, restricted forms, and known upstream limitations. It is not a
portable subset shared by every `MATCH_RECOGNIZE` implementation.

“Limited” means that only the stated variants are supported. Greedy and
reluctant repetition are supported; possessive input such as `A++` and directly
stacked bounds such as `A{2}{2}` are rejected.

## Clause form and order

`MATCH_RECOGNIZE` follows a named table, view, or CTE in `FROM`:

```sql
FROM <table-view-or-cte> [ [AS] <alias> ]
MATCH_RECOGNIZE (
    [ PARTITION BY <expr> [, ...] ]
    [ ORDER BY <sort-expr> [, ...] ]
    [ MEASURES <expr> [AS] <alias> [, ...] ]
    [ ONE ROW PER MATCH
      | ALL ROWS PER MATCH
          [ SHOW EMPTY MATCHES
          | OMIT EMPTY MATCHES
          | WITH UNMATCHED ROWS ] ]
    [ AFTER MATCH SKIP PAST LAST ROW
      | AFTER MATCH SKIP TO NEXT ROW
      | AFTER MATCH SKIP TO FIRST <symbol>
      | AFTER MATCH SKIP TO LAST <symbol> ]
    PATTERN ( <row-pattern> )
    DEFINE <symbol> AS <condition> [, ...]
)
```

The SQL parser dialect, `datafusion.sql_parser.dialect`, must be `generic`
(the default), `oracle`, or `snowflake`.

The pinned SQL parser rejects a parenthesized derived-table input such as
`FROM (SELECT ...) t MATCH_RECOGNIZE (...)` with
`Expected: end of statement, found: MATCH_RECOGNIZE`. Put the query in a CTE
and match it by name:

```sql
WITH input AS (SELECT 1 AS id)
SELECT * FROM input MATCH_RECOGNIZE (
    ORDER BY id
    ALL ROWS PER MATCH
    PATTERN (A)
    DEFINE A AS true
);
```

`PATTERN` and `DEFINE` are required. A symbol omitted from `DEFINE` has the
condition `TRUE`. Pattern and definition names match by ASCII case-insensitive
comparison and must be unique by that comparison. Pattern-qualified input
columns follow `datafusion.sql_parser.enable_ident_normalization`; quoted
column names preserve their case.

A `WHERE` after the table factor filters matcher output. Put a filter in the
CTE that defines the input when it must remove rows before matching.

### Ordering and output

| Clause or mode | Behavior |
| --- | --- |
| `PARTITION BY` | Optional. One or more expressions create independent match partitions. Without it, the complete input is one partition. |
| `ORDER BY` | Optional. Omitted direction is `ASC`; omitted null placement is `NULLS LAST`, including for `DESC`. Omitted or tied keys leave relative order unspecified. |
| `MEASURES` | Optional. Every measure needs an identifier alias; `AS` is optional. Aliases are unique by ASCII case-insensitive comparison. |
| `ONE ROW PER MATCH` | Default output mode. It returns partition expressions followed by measures. When output columns are derived automatically, at least one `PARTITION BY` expression or `MEASURES` item is required. |
| `ALL ROWS PER MATCH` | Returns partition and ordering input columns, then measures, then remaining input columns. Repeated input columns appear once. |
| `AFTER MATCH SKIP PAST LAST ROW` | Default skip mode. A non-empty match resumes after its final row. |
| `AFTER MATCH SKIP TO NEXT ROW` | A non-empty match resumes one row after its first row, permitting overlap. |
| `AFTER MATCH SKIP TO FIRST/LAST <symbol>` | Limited. The symbol must occur in both the pattern and the selected non-empty match. Its selected row must be after the match's first row; otherwise execution fails rather than looping. |

The bare spelling `AFTER MATCH SKIP TO <symbol>` does not parse. Write
`AFTER MATCH SKIP TO LAST <symbol>` to resume at its last occurrence.

Input column names, input qualifiers, and pattern symbols beginning with the
ASCII case-insensitive prefix `__mr_` are reserved. Alias the input column or
choose another symbol. A pattern symbol may share the input table qualifier
name: `PARTITION BY` and `ORDER BY` bind qualifiers to the input table, while
`DEFINE` and `MEASURES` bind qualifiers to pattern variables. `MATCH_RECOGNIZE`
strips the input table qualifier from output columns when bare output column
names are unique (an outer query qualifies output columns using an alias on the
`MATCH_RECOGNIZE` table factor, if provided).
An unquoted pattern symbol cannot contain `$`: write `B $` for a symbol
followed by the end anchor. A quoted name such as `"B$"` is an ordinary symbol.

### Arrow Union data

Arrow `Union` data is unsupported pending
[upstream issue #11598](https://github.com/apache/arrow-rs/issues/11598), which
tracks inconsistent Union ordering and NULL handling. Planning rejects Union
input columns and Union-typed expressions, including Union types nested in
containers or wrapped in dictionary or run-end encodings. This restriction
applies to SQL, programmatic plans, and Substrait across all query modes,
including data used only as payload or in DEFINEs and MEASURES.
Ordinary SQL `UNION` combines rows and is unaffected.

## Empty and unmatched rows

`ALL ROWS PER MATCH` defaults to `SHOW EMPTY MATCHES`.

| Mode | Behavior |
| --- | --- |
| `SHOW EMPTY MATCHES` | Emits one marker row for a selected empty match. At a physical start position, input columns come from that row. `CLASSIFIER()` is `NULL`, `MATCH_SEQUENCE_NUMBER()` is `1`, `MATCH_NUMBER()` uses the ordinary next number, and navigation and aggregate measures keep their ordinary empty-input results (`COUNT(*)` is `0`; `FIRST` and `LAST` are `NULL`). |
| `OMIT EMPTY MATCHES` | Suppresses the marker but not the semantic match. Visible match numbers can therefore contain gaps. |
| `WITH UNMATCHED ROWS` | Adds unmatched input rows with null measures. It may be combined with exclusion; excluded rows remain hidden. |

Every skip mode advances one position after an empty match so it cannot be
rediscovered indefinitely. On any empty match, input references in `MEASURES`
are null even when the output marker carries input or partition values, while
scalar functions evaluate normally (so `COALESCE(id, 99)` returns `99`).
`PREV` and `NEXT` return null even with a supplied default; defaults still
apply to missing targets in non-empty matches.

### End anchor and empty input

The end anchor `$` denotes the boundary immediately after a partition's final
physical input row. Matching attempts start only at physical input rows: a
consuming match that reaches the final physical row can satisfy a trailing `$`,
but no empty match is attempted after the final physical row (matching Trino,
DuckDB, and Oracle). Every emitted row—matched, empty, or unmatched—therefore
originates from a physical input row.

An empty input creates no logical partition and no candidate position, so it
produces no match, marker, or unmatched row even for a nullable pattern.

## Row patterns

| Feature | Support and restrictions |
| --- | --- |
| Concatenation, grouping, alternation | Supported. Alternatives have written left-to-right priority. |
| Greedy quantifiers | `*`, `+`, `?`, `{n}`, `{n,}`, `{,m}`, and `{n,m}`. Prefer another repetition when both continuing and leaving can succeed. Bounded upper limits must be at least `1` (zero upper-bound forms such as `{0}`, `{0,0}`, and `{,0}` are rejected), and a bounded minimum cannot exceed its maximum. |
| Reluctant quantifiers | Append `?` to any greedy form: `*?`, `+?`, `??`, `{n}?`, `{n,}?`, `{,m}?`, and `{n,m}?`. Prefer leaving the repetition when the rest of the pattern can succeed. The same positive upper-bound and min-le-max rules apply. |
| Partition anchors | `^` and `$` represent the start and end positions of a partition. |
| Exclusion | Limited to one named symbol, such as `{- A -}`. After another pattern element, parenthesize it: `A ({- B -}) C`. Anchors and compound subpatterns cannot be excluded. |
| `PERMUTE` | Limited to named-symbol arguments. The default deduplicated branch limit is 5,040: seven distinct arguments fit; eight expand to 40,320 and are rejected. |
| Explicit empty pattern | No literal empty-pattern syntax is supported. A nullable pattern such as `A*` can still select an empty match. |
| Possessive quantifiers | Rejected, for example `A++`: `MATCH_RECOGNIZE possessive quantifiers are not supported`. `EXPLAIN` may display an optimizer-produced possessive form. |
| Other stacked quantifiers | Rejected, for example `A{2}{2}`: `MATCH_RECOGNIZE pattern cannot apply two quantifiers to one element`. Write `(A{2}){2}` when nested repetition is intended. |

Repetition preference applies at each choice, in the surrounding pattern's
order. For example, `A+? B+` prefers the fewest `A` rows that allow `B+` to
succeed; `B+` still prefers more `B` rows. Reluctance does not request the
shortest complete match or change alternation's left-to-right priority.
`{n}?` consumes exactly `n` copies, just like `{n}`; the suffix makes no
additional repetition optional. Grouped repetitions can combine preferences,
for example `(A+? B)+`.

An exclusion written as `A {- B -} C` fails in sqlparser with
`Expected: quantifier range, found: -`.

Compilation also enforces configurable limits. Defaults are 5,040 deduplicated
`PERMUTE` branches, 250,000 NFA states, 3,000,000 retained epsilon-closure
entries, and 4,000,000 dense transition cells. The corresponding settings are:

- `match_recognize.limits.pattern_max_permute_branches`
- `match_recognize.limits.pattern_max_nfa_states`
- `match_recognize.limits.pattern_max_epsilon_closure_entries`
- `match_recognize.limits.pattern_max_dense_transition_cells`

Exceeding a limit makes pattern compilation fail. No partial pattern is
executed.

## DEFINE support

A `DEFINE` condition can reference the current row, neighboring ordered rows
(`PREV`/`NEXT` or window functions), or the match in progress (running
aggregates, `FIRST`/`LAST`, `CLASSIFIER()`, `MATCH_NUMBER()`,
`MATCH_SEQUENCE_NUMBER()`, and `EXCLUDED()`).

Planning normalizes each `DEFINE` and chooses its execution strategy
automatically: conditions that depend only on ordered input rows run on the
static path (using physical offsets or DataFusion `LAG`/`LEAD` windows), while
conditions that depend on candidate state maintain per-candidate aggregates,
navigation, or history. The [predicate reference](../runtime/predicates.md)
describes how SQL, programmatic planning, and Substrait share admission. All
queries support aggregate and navigation `MEASURES` and output metadata.

A deterministic `DEFINE` over current or neighboring input rows can run on the
static path even when its arithmetic or cast can fail: its error is observable
only when a candidate tests that symbol and SQL Boolean evaluation reaches that
operand. Volatile calls likewise run on demand, while expressions already
evaluated by an upstream projection or window retain that operator's evaluation
scope.

## Candidate aggregates and metadata

A residual aggregate such as `COUNT(A.*) >= 3`, or a residual `MATCH_NUMBER`,
`MATCH_SEQUENCE_NUMBER`, or `EXCLUDED` expression in `DEFINE`, depends on the
proposed path and requires candidate state. Direct scalar `CLASSIFIER` and
eligible self/current-row navigation can normalize to static work. Route
selection and fallback do not change SQL semantics; see the
[predicate reference](../runtime/predicates.md).

Aggregate `ORDER BY` in a history-checked `DEFINE` applies to the rows in the
candidate prefix. An aggregate that requires presorted input rather than
applying `ORDER BY` itself returns a planning error in that position.

## Other-symbol navigation

In `DEFINE B`, `PREV(A.x, k, d)` starts at the latest row assigned to `A` in
the current candidate and moves `k` physical rows back in SQL partition order
(offset `0` reads the latest `A` row). The target can belong to another symbol.
If no `A` row exists or the target lies outside the reachable range, the
default applies; an existing SQL `NULL` stays `NULL`.

Other-symbol `PREV` preserves partition-wide pre-match lookbehind for
input-only expressions, volatile values, volatile partition or ordering keys,
and `MATCH_NUMBER()`. Only forms referencing row-scoped metadata
(`CLASSIFIER()`, `MATCH_SEQUENCE_NUMBER()`, or `EXCLUDED()`) keep
candidate-bounded `PREV` (targets before the candidate start return the
default). `NEXT` reads forward to the end of the SQL partition, and
`PREV`/`NEXT` over row-scoped metadata mask out-of-match halo
`MATCH_SEQUENCE_NUMBER()` and `EXCLUDED()` values to `NULL` (consistent with
`CLASSIFIER()`). Missing history always remains distinct from a reachable row
containing SQL `NULL`. See the [predicate reference](../runtime/predicates.md)
and [state reference](../runtime/match_state.md) for execution details;
`MEASURES` use the shared selected-output implementation.

## Expressions and functions

Ordinary scalar expressions use DataFusion binding, coercion, execution, and
SQL null rules unless this reference states otherwise. This includes `ANY` and
`ALL` comparisons against arrays when their operands are ordinary input
expressions. Expressions inside the clause cannot contain a subquery. The input
can be a CTE or view defined by any query.

Pattern references and match-navigation results support arithmetic, comparisons,
Boolean operators, `IS [NOT] NULL`, `IS [NOT] TRUE/FALSE/UNKNOWN`,
`IS [NOT] DISTINCT FROM`, `BETWEEN`, `IN (...)`, `CASE`, scalar functions,
`FLOOR`/`CEIL`, string concatenation (`||`), bitwise operators (`&`, `|`, `^`),
`CAST` and `::`, `LIKE`, `ILIKE`, `SIMILAR TO`, and `SUBSTRING`.
Other expression forms containing pattern references or MATCH_RECOGNIZE
functions fail with an error naming the clause and unsupported construct.
Ordinary expressions without those constructs retain DataFusion SQL planning.
Structured `SUBSTRING` uses DataFusion's built-in substring function; a quoted
function call such as `"substr"(...)` uses the session registry.

A `DEFINE` condition must be Boolean. Only SQL `TRUE` accepts a row; `FALSE`
and `NULL` reject it. Metadata and match-navigation functions are valid in
`DEFINE` and `MEASURES`, but not in `PARTITION BY` or `ORDER BY`. Only `PREV`
and `NEXT` may directly wrap `FIRST` or `LAST` (compound navigation); all other
nested navigation forms (such as `FIRST(LAST(...))`, `FIRST(PREV(...))`,
`PREV(PREV(...))`, `PREV(FIRST(...) + 1)`, or navigation inside an offset or
default) are rejected. Aggregate arguments, `FILTER` predicates, and aggregate
`ORDER BY` expressions cannot contain navigation calls, including inside scalar
expressions. Use `SUM(A.v)` for a running sum over rows assigned to `A`;
`SUM(LAST(A.v))` and `SUM(B.v) FILTER (WHERE LAST(A.v) = 100)` are rejected in
both `DEFINE` and `MEASURES`. This follows the public [aggregate nesting
rule](https://trino.io/docs/current/sql/match-recognize.html#nesting-of-aggregate-functions).

Within `DEFINE A`, a bare `A.col`, `LAST(A.col)` (or `LAST(A.col, 0)`), or
unqualified `LAST(col)` (or `LAST(col, 0)`) with an input-only, nonvolatile
argument reads the current proposed row. `FIRST`, `LAST` with a positive
logical offset, `LAST` over another symbol, compound navigation, `MEASURES`,
and arguments containing metadata or volatile functions retain their history
meaning. Repeated occurrences of a window or aggregate that reads a volatile
function retain separate evaluations in `DEFINE` and `MEASURES`.

| Function or expression | Support and restrictions |
| --- | --- |
| `CLASSIFIER()` | No arguments. Returns the primary pattern symbol assigned to a matched row. `CLASSIFIER(A)` is rejected. |
| `MATCH_NUMBER()` | No arguments. Match numbering starts at `1` in each partition. |
| `MATCH_SEQUENCE_NUMBER()` | Project extension. No arguments. Numbers rows from `1` within a match. |
| `EXCLUDED()` | Project extension. No arguments. Excluded rows are removed before row-level output, so emitted rows observe `FALSE`. A one-row aggregate measure can count `TRUE` before final exclusion filtering. |
| `PREV(expr [, offset [, default]])`, `NEXT(...)` | One to three arguments. An omitted offset means `1`; `NULL` offsets are rejected; otherwise it must be a non-negative integer literal no greater than `(2^62) - 1`. The omitted default is null. A supplied default must simplify to a constant literal, is coerced to the value type, and cannot depend on an input row or pattern variable. `expr` must reference at least one input column or row-level metadata (`CLASSIFIER()`, `MATCH_SEQUENCE_NUMBER()`, `EXCLUDED()`), and may directly be `FIRST(...)` or `LAST(...)` for compound navigation. |
| `FIRST(expr [, offset])`, `LAST(expr [, offset])` | One or two arguments. An omitted offset means `0`; otherwise it must simplify to a non-null, non-negative exact numeric constant with scale `0` (integer or scale-0 decimal) no greater than `(2^62) - 1`. `expr` must reference at least one input column or row-level metadata (`CLASSIFIER()`, `MATCH_SEQUENCE_NUMBER()`, `EXCLUDED()`). Unqualified and single-symbol-qualified expressions are supported. |
| Registered DataFusion aggregates | Supported in `MEASURES` and `DEFINE`, subject to argument and type rules. Coverage includes count, sum, average, extrema, bitwise and Boolean aggregates, variance and standard deviation, covariance and correlation, and regression families. |
| Aggregate modifiers | `DISTINCT` and `FILTER (WHERE ...)` are supported, subject to the aggregate's rules and single-symbol scope. Aggregate `ORDER BY` is supported in `DEFINE` and `ONE ROW PER MATCH` `MEASURES` (not `ALL ROWS PER MATCH` `MEASURES`) and cannot contain pattern-qualified references. |
| Wildcards | `COUNT(*)` and `COUNT(<symbol>.*)` are supported. No other aggregate accepts a wildcard, and `COUNT(DISTINCT <symbol>.*)` is rejected. |
| Symbol scope | One aggregate or navigation call may refer to at most one pattern symbol. Navigation calls also reject mixing unqualified row references (input columns or `CLASSIFIER()`) with a symbol-qualified reference. |
| DataFusion window functions | Registered window functions and aggregate `OVER` forms are supported in `DEFINE`, including explicit frames. They are rejected in `MEASURES`; named windows are not supported in `DEFINE`. |

Constant navigation defaults are folded with the session's DataFusion options,
including its configured time zone. Compound navigation (`PREV` or `NEXT`
directly wrapping `FIRST` or `LAST`) locates the anchor row using the inner
logical offset among matching rows, then steps physically backward (`PREV`) or
forward (`NEXT`) in SQL partition order. `PREV(LAST(expr, 0), ...)` and
`NEXT(LAST(expr, 0), ...)` follow the same physical-navigation semantics as
`PREV(expr, ...)` and `NEXT(expr, ...)`. When the anchor row does not exist or
the physical step leaves the partition, the navigation returns the supplied
default (or `NULL` when omitted); existing SQL `NULL` values at a reachable
target row remain `NULL`. For candidate-anchored other-symbol navigation
details, see the [predicate reference](../runtime/predicates.md).

### Windows in DEFINE

A `DEFINE` window inherits the matcher `PARTITION BY` and `ORDER BY` when it
omits the corresponding clause, using the matcher's `NULLS LAST` default. When
both window `ORDER BY` and the frame are omitted, the adapter supplies a
whole-partition frame; an explicit window `ORDER BY` keeps its own ordering and
uses DataFusion's default frame when the frame is omitted. Wrappers such as
`TRY_CAST` can contain ordinary input expressions and windows that need no
matcher defaults, while a wrapped window that needs those defaults raises a
planning error.

### Casts and null ordering

DataFusion resolves cast targets, including explicit timestamp and decimal
precision, the session timezone, and the configured string representation.
`CAST`s over matcher expressions reject custom targets with a field name,
non-nullable flag, or metadata, including Arrow extension types supplied by a
registered DataFusion type planner. A cast from `Int64` to a nanosecond
`TIMESTAMP` (`TIMESTAMP` or `TIMESTAMP(9)`) treats its value as seconds,
matching DataFusion SQL (other timestamp precisions use their corresponding
Arrow units); these cast semantics also apply to the Rust and Substrait entry
points.

When aggregate `ORDER BY` omits null placement, it follows
`datafusion.sql_parser.default_null_ordering`, independent of the
`MATCH_RECOGNIZE` clause's `NULLS LAST` default. Aggregate `ORDER BY` does not
change `COUNT`: only nulls in the counted arguments exclude a row, while null
ordering keys do not affect the result for either ordinary aggregation or
matcher-owned summaries.

## Unsupported constructs

| Construct | Current boundary |
| --- | --- |
| Row-pattern recognition in a window definition | Only the `MATCH_RECOGNIZE` table factor is supported. |
| `SUBSET` and union pattern variables | No subset clause or union-symbol type is supported. sqlparser reports `Expected: DEFINE, found: SUBSET`. |
| `RUNNING` and `FINAL` modifiers | Measures have no explicit evaluation-mode modifier. For example, `FINAL LAST(x)` fails with `Expected: PATTERN, found: (`. |
| `INITIAL` and `SEEK` | These search modes are unsupported. |
| `ALL MATCHES` | The extension selects one preferred match at a start. |
| `MATCH_ROW_NUMBER()` | Use the project extension `MATCH_SEQUENCE_NUMBER()` when its semantics fit. |

The [porting guide](porting.md) explains the semantic decisions needed for
these forms. The [production guide](../production_evaluation.md) distinguishes
supported syntax from evidence that a particular workload is ready to deploy.
