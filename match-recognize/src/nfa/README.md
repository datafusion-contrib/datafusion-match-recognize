# Match Recognize NFA

`match-recognize/src/nfa` simplifies checked row-pattern trees and
compiles them into the immutable state machines shared by runtime candidates.

## Inputs, Results, and Responsibilities

| Item | Description |
| --- | --- |
| Input | A shared `Pattern`, optional symbol truth and relationship facts, the complete declared symbol domain, and optional `PatternCompileLimits`. |
| Optimization result | `NormalizedPattern::Ast`, `Epsilon`, or `Never`. |
| Compilation result | A thread-safe `CompiledAutomaton` with dense checked IDs, immutable graph states, and structural metadata used by execution. |
| Implemented here | Pattern simplification, Thompson construction, ordered precedence, `PERMUTE` lowering, compile-cost checks, graph validation, and graph-derived facts. |
| Implemented elsewhere | SQL parsing and binding; `DEFINE` evaluation; output and skip policy; mutable candidates, navigation state, retained rows, and path reconstruction. |

The complete symbol domain remains stable even if optimization removes an
active branch. Slot zero is reserved for the `Empty` program placeholder and
does not represent epsilon edges, which are stored separately. The compiler
builds mutable draft states whose symbol transitions are keyed by name, then
validates the graph and makes it read-only before returning it to callers.

## Read by Need

| Need | Documentation |
| --- | --- |
| Understand the ordered NFA and its compilation rules | [Pattern compilation](../../../docs/planning/patterns.md) |
| Check accepted SQL row-pattern syntax | [SQL reference](../../../docs/sql/reference.md#row-patterns) |
| Understand where NFA compilation occurs in query planning | [Query Lifecycle](../../../docs/planning/README.md#require-evidence-for-an-optimization) |
| Follow mutable candidates after compilation | [Row Loop](../../../docs/runtime/matching.md) |

Module API contracts are in the Rustdoc rooted at [`mod.rs`](mod.rs).

## Source Map

| Path | Responsibility |
| --- | --- |
| [`pattern_optimizer/`](pattern_optimizer/) | Semantic-preserving normalization and relationship-driven simplification. |
| [`compiler.rs`](compiler.rs) | Mutable Thompson draft and explicit choice metadata for execution routing. |
| [`compilation/`](compilation/) | Construct lowering, compile-cost accounting, graph analysis, and validation before returning the immutable graph. |
| [`types/`](types/) | Opaque immutable graph states, transitions, anchors, and checked state IDs. |
| [`reference_tests.rs`](reference_tests.rs) & [`../../tests/pattern_fact_cache_address_reuse.rs`](../../tests/pattern_fact_cache_address_reuse.rs) | Independent optimizer reference checks and an isolated allocator regression for temporary pattern storage reuse. |

The optimizer caches facts only for nodes of its live, immutable input tree.
Facts for temporary patterns are computed afresh, so reusing a freed
temporary's address cannot change a later optimization.

This module owns structural normalization and relationship-driven
simplification (including possessive promotion and anchor pruning),
ordered-closure precedence and explicit choice-routing metadata, and final graph
validation with derived required-symbol masks and positional clauses. The
normative rules for each step live in `docs/planning/patterns.md`:

- [Simplification and normalization](../../../docs/planning/patterns.md#simplification-preserves-selection)
- [Quantifiers and match precedence](../../../docs/planning/patterns.md#quantifiers-and-match-precedence)
- [Validation and compiled-automaton metadata](../../../docs/planning/patterns.md#compiled-automaton)

Run the focused NFA tests (including the allocator-reuse integration test) from
the workspace root:

```bash
cargo test -p datafusion-match-recognize --lib nfa::
cargo test -p datafusion-match-recognize --features test-support --test pattern_fact_cache_address_reuse
```
