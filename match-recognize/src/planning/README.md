# `datafusion_match_recognize::planning`

This module performs SQL-independent semantic planning for `MATCH_RECOGNIZE`.
SQL, Substrait, and custom source adapters supply a `BoundMatchSpec` with bound
input expressions, column references, and Arrow types. Structured scalar and
aggregate calls retain their names; lowering resolves them through the planning
context. Shared planning validates and canonicalizes the request, prepares
computed partition keys and static DEFINE predicates, and builds the DataFusion
logical plan and selected-match output.

DEFINE planning prepares static membership columns and compiles predicates that
read candidate state. See [input preparation](define/preparation.rs),
[managed aggregate extraction](extract.rs),
[static expression extraction](static_extraction.rs),
[typed predicate compilation](predicate/), [VM assembly](vm_assembly.rs),
and [Deferred history inputs](deferred_program.rs).

<a id="boundary"></a>

## Inputs, output, and responsibilities

| Item | Description |
| --- | --- |
| Input | A `BoundMatchSpec`, input `LogicalPlan`, planning context, and source-adapter capabilities |
| Output | A `planning::MatchRecognize` extension node and the final projection or aggregation required by its table output |
| Common planning | Source validation, safe expression normalization, static admission, input windows/Boolean columns, pattern/output contracts, and selected-match summaries |
| Candidate DEFINE planning | Managed aggregate extraction, bound direct predicates, aggregate and navigation layout, and synchronous candidate history specifications |
| Other modules | SQL parsing, Substrait encoding, NFA compilation, physical operators, and mutable runtime state |
| Dependency rule | This module does not depend on `datafusion/sql`, `sqlparser`, or the SQL adapter |

The logical node retains the canonical source request for interchange. Generated
input expressions retain expression-to-column bindings by full expression
equality, allowing export to validate preparation after optimizer rewrites.
Binary-chain canonicalization and lowering preserve operand order using explicit
work stacks.

The [logical program](logical/program.rs) owns the pattern, dense symbol
identities, checked input boundary, and output records. Candidate predicates
use `MatchAwareSymbolPredicate`. When they need extracted expressions or
managed aggregates, `ExecutableMatchProgram` records those definitions. The
[optimizer expression adapter](logical/logical_node.rs) handles partition
keys, sort keys, demanded static predicates, local and history predicates, and
managed aggregates in order.

## Preparing static DEFINEs

A static predicate is independent of candidate assignments and evolving match
state after safe semantic normalization. This includes ordinary input expressions
and eligible input navigation such as `PREV(temperature)`. Logical planning can
prepare that expression with DataFusion `LAG` and a Boolean projection.
Physical planning can bind selected input offsets and comparisons directly over
the ordered rows. Only SQL `TRUE` accepts a row. Rows satisfying no symbol
still remain in the input sequence.

A fallible row predicate belongs to the matcher so a rejected or skipped
transition cannot raise its error. A volatile DEFINE call runs only when tested;
input windows keep their own argument evaluation. Within `DEFINE A`, eligible `A.x` and `LAST(A.x)` can
become current-row expressions. A residual candidate dependency uses stateful evaluation.
The unified DEFINE preparation pipeline preserves this distinction explicitly:
all-static queries retain demanded row predicates for `PackedNavigation` and
other static strategies, while mixed queries use local candidate predicates.
Managed aggregate and static extraction vectors are empty for all-static queries.

COUNT and aggregate predicates retain ordinary candidate evaluation, including
conditions implied by pattern prefixes. DEFINE preparation does not apply
pattern-count bounds or aggregate-specific algebraic simplification.

Input windows, symbol relationship proofs, NFA semantics, output metadata,
aggregate/navigation `MEASURES`, and native selected-match summaries remain
common functionality. Output aggregates run on selected matches.

Output planning reuses prepared partition keys and selected-match state when it
can preserve values, nullability, and empty-match semantics. See
[output planning and summary admission](../../../docs/runtime/output.md#one-row-summary-admission)
for the detailed output and summary-reuse rules.

## Entry points

| API | Use |
| --- | --- |
| `BoundMatchSpec` and `MatchExpr` | Build a parser-independent source request |
| `analyze_match_recognize_requirements` | Inspect normalized DEFINE requirements without constructing the executable matcher |
| `plan_match_recognize_from_source` | Build the complete logical plan |
| `plan_match_recognize_from_source_with_capabilities` | Also enforce source-adapter representation limits |
| `MatchRecognizePlanningContext` | Supply options and scalar/aggregate function lookup |
| `planning::MatchRecognize` | Semantic logical-plan extension node |

`BoundMatchSource` is crate-internal retained-source state carried by
`planning::MatchRecognize` for interchange and validation; it is not publicly
re-exported.

Source-adapter capabilities restrict representable metadata. Complete-plan and node-only planning enforce the same
admission. Low-level static constructors independently check residual
candidate-state dependencies and the exact Boolean input bindings.
Optimizer rebuilding and physical binding preserve that checked boundary.

Node-only helpers omit final output operators and are intended for interchange
where surrounding relations already perform those operations. Ordinary source
adapters should use the complete-plan entry points.

## Build a plan without MATCH_RECOGNIZE SQL

1. Build a `BoundMatchSpec` with bound input expressions, column references, and
   Arrow types. Keep structured scalar and aggregate calls by name. The planner
   derives the output from the row mode, partition keys, input and measures.
2. Call `plan_match_recognize_from_source` with a planning context to resolve
   those calls, validate, prepare, and finalize the request.
3. Execute in a session installed through `datafusion-match-recognize`. Disabling
   its `sql` feature retains programmatic planning and execution.

`DefaultMatchRecognizePlanningContext` resolves built-in aggregates, but does
not look up named scalar UDFs. Use an
already-resolved `BoundMatchExpr::InputExpr` or implement the planning context
for a host registry. The planning function's Rustdoc includes a compiled example.

## Validation

From the workspace root, run `cargo test -p datafusion-match-recognize --lib planning::`.
