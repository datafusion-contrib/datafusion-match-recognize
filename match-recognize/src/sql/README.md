# `datafusion_match_recognize::sql`

This module adapts DataFusion SQL parser nodes for a `MATCH_RECOGNIZE` table
factor into the SQL-independent request consumed by
`match-recognize/src/planning`. Applications normally enable it through
the default `sql` feature of `datafusion-match-recognize`.

<a id="boundary"></a>

## Inputs, Output, and Responsibilities

| Item | Description |
| --- | --- |
| Input | A `TableFactor::MatchRecognize`, its planned input relation, and DataFusion's relation-planning context |
| Intermediate form | `ParsedMatchClause`, whose expression leaves still contain SQL parser types |
| Bound form | `BoundMatchSpec`, with input expressions, column references, and cast types bound; structured function names resolve during shared lowering |
| Output | The logical plan returned by the shared planning module |
| Implemented here | SQL syntax checks, row-pattern conversion, expression adaptation and binding, source rendering, and `RelationPlanner` integration |
| Implemented elsewhere | SQL-independent semantics and output planning, Substrait import/export, physical planning, and execution |

The adapter does not introduce a second semantic planner. SQL and Substrait
both converge on the planning module's bound source model.

The frontend accepts the `generic`, `oracle`, and `snowflake` dialects. The
clause follows a named table, view, or CTE; the pinned SQL parser rejects it
after a parenthesized derived table. Put that query in a CTE and match its name.
Every quantifier accepts a reluctant `?` suffix, including `*?`, `+?`, `??`,
and bounded forms such as `{1,3}?`. Pattern validation rejects other directly
stacked quantifiers and unquoted symbol names containing `$`. Parentheses retain
nested repetition, while a quoted name such as `"B$"` remains an ordinary symbol.
The [SQL reference][support]
records the remaining parser restrictions and accepted spellings.

The adapter sends ordinary SQL expressions to DataFusion's expression planner.
An expression that also refers to pattern fields, navigation, metadata, or
match aggregates needs additional handling. The adapter keeps those parts in
its own expression tree so their meaning is not lost. For example, a
`ONE ROW PER MATCH` measure applies implicit last-value semantics to scalar
leaves, not to the entire mixed expression.

CAST targets are resolved by DataFusion, including the session's string type
and time zone settings. Pattern-qualified column names keep their quoting and
follow the same identifier normalization as ordinary SQL columns. Structured
comparisons, LIKE, SIMILAR TO, casts, and SUBSTRING preserve matcher leaves;
unsupported wrappers around those leaves return a MATCH_RECOGNIZE error.
Structured CASTs accept unnamed, nullable targets without metadata. Custom
targets with other field properties, including Arrow extension types, are
rejected because the shared source model stores datatype targets.

DEFINE windows with injected ordering use the resolved matcher ORDER BY,
including NULLS LAST. They retain any explicit frame and default to a
whole-partition frame. An ORDER BY written inside OVER keeps the ordering and
frame semantics of ordinary DataFusion SQL.
ORDER BY inside an aggregate follows the session's DataFusion null ordering
unless the SQL supplies NULLS FIRST or NULLS LAST.

Binary-expression adaptation uses an explicit work stack and preserves operand
order. Ordinary binary subtrees retain their original SQL shape for delegation
to DataFusion. Source snapshots preserve parentheses around grouped ordinary
operands inside mixed expressions.

At the pinned DataFusion version, `RelationPlannerContext::sql_to_expr` has no
hook for preserving these matcher-specific leaves unchanged. The adapter
therefore delegates ordinary subtrees while handling the surrounding expression
structure itself.

## Entry Points

These entry points are internal (`pub(crate)`) to `datafusion-match-recognize`.

| Internal API | Use |
| --- | --- |
| `MatchRecognizePlanner` | Internal `RelationPlanner` installed by `advanced::register_state` when the `sql` feature is enabled |
| `adapter` | Build, bind, render, or plan the SQL-local source representation |
| `sql_pattern_to_df` | Convert an already-validated SQL row pattern to the shared `Pattern` tree |
| `convert_rows_per_match`, `convert_after_match_skip` | Apply the SQL clause defaults to shared semantic types |

`new_match_recognize_context` is the supported application path. Hosts
performing manual component registration should call `advanced::register_state`
(which registers the functions and, when `sql` is enabled, the SQL relation
planner) as part of the complete [manual registration][manual-registration]
sequence in the [`datafusion-match-recognize` README][crate-root].

## Related Documentation

- [SQL support reference][support] defines the accepted syntax and defaults.
- [Query lifecycle][planning] follows the source representation through
  logical and physical preparation.
- [Code map][boundaries] identifies the crate or module responsible for each
  later stage.

Run `cargo test -p datafusion-match-recognize --lib -- sql:: planning::`
and `cargo sqltest .srt` from the workspace root for the SQL adapter, planning
module, and source snapshots.

[boundaries]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/query_lifecycle.md#find-the-code
[crate-root]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/match-recognize/README.md
[manual-registration]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/match-recognize/README.md#manual-registration
[planning]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/query_lifecycle.md#resolve-names
[support]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/sql/reference.md
