# Troubleshooting

Start with the smallest input and query that still fail. Keep the expected and
actual result, complete error, non-default settings, and dependency revision.
For a planning or performance problem, also keep the physical plan. This makes
it possible to find the first stage that behaves incorrectly instead of
guessing from the final symptom.

## Check the application first

An incompatible DataFusion type usually means the application mixed Git and
crates.io dependencies. A missing physical planner can mean the query ran on
the original session rather than the context returned by the installer.
[Application integration](integration.md) covers these checks and custom
planner composition.

For a query copied from another database, check the [SQL reference](sql/reference.md)
and [porting guide](sql/porting.md). Make input order deterministic before
investigating results that change with batch size or partition count.

## Find the first incorrect stage

Run these commands from the repository root. They select existing focused
suites; none updates expected output.

| Symptom | Inspect | Focused check |
| --- | --- | --- |
| SQL rejection or changed source request | [Binding and source snapshots](planning/README.md#bind-the-source-request) | `cargo test -p match-recognize-testing-e2e --test source_snapshots` |
| Missing, reordered, or mistyped columns | [Logical output and pruning](planning/README.md#keep-query-meaning-in-the-logical-node) | `cargo test -p match-recognize-testing-e2e --test e2e -- output_semantics_confidence:: selected_summary_filters::` |
| Unexpected evaluator or aggregate storage | [Predicate selection](runtime/predicates.md) and [match state](runtime/match_state.md) | `cargo test -p match-recognize-testing-e2e --test e2e -- route_confidence:: temporal_route_confidence:: fixed_binary_route_confidence:: aggregate_tier_confidence::` |
| Invalid state slot, typed operation, or physical binding | [VM construction](runtime/match_state.md) | `cargo test -p datafusion-match-recognize --all-features` |
| Changed physical operator or input requirement | [Physical preparation](planning/README.md#prepare-physical-execution) | `cargo sqltest explain` |
| Wrong acceptance or preferred match | [Pattern compilation](planning/patterns.md), then [matching](runtime/matching.md) | `cargo sqltest execution` |
| Wrong navigation, classifier, or match number | [SQL behavior](sql/reference.md) and [match state](runtime/match_state.md) | `cargo test -p match-recognize-testing-e2e --test e2e navigation_confidence::` |
| Deferred or Hybrid results differ | [History evaluation](runtime/predicates.md) and [candidate resumption](runtime/matching.md) | `cargo test -p match-recognize-testing-e2e --test e2e deferred_differential::` |
| Wrong row count, exclusion, or summary | [Output](runtime/output.md) and [empty-match results](sql/reference.md) | `cargo test -p match-recognize-testing-e2e --test e2e -- output_semantics_confidence:: selected_summary_filters::` |
| Results depend on yields, batches, or parallelism | [Streaming](runtime/streaming.md) and [parallel matching](runtime/parallel_matching.md) | `cargo test -p match-recognize-testing-e2e --test e2e execution_strategy_confidence::` |
| Failed interchange round trip | [Substrait](substrait/README.md) | `cargo test -p datafusion-match-recognize --all-features --lib substrait:: && cargo sqltest --substrait execution/synthetic` |

A source snapshot describes adaptation, not execution. Likewise, a changed
physical plan is not by itself evidence of a changed SQL result. Follow the
[query lifecycle](query_lifecycle.md) and stop at the first incorrect output.

## Investigate a surprising execution choice

Save the query in a SQL file and inspect `MatchRecognizePatternExec`, not just
the logical node. [Plans and metrics](explain.md) explains the command and
display fields.

For a static query, inspect input Boolean preparation, strategy admission,
ordering, and selected-output finalization. [Evaluator diagnosis](#diagnose-define-evaluation)
separates predicate mode, evaluator implementation, and state backend.

## Diagnose DEFINE evaluation

First separate three questions: what information does the condition need,
which evaluator runs it, and where do its aggregates keep state? A typed
predicate can use accumulators. An Incremental condition need not use a typed
predicate. Neither observation alone indicates a bug.

For a surprising Deferred choice, simplify one stateful leaf at a time in a
temporary query. The first replacement that changes the mode identifies a
dependency to inspect. For missing typed execution, check the complete
expression against the supported types, coercions, functions, and source
forms. Unsupported typed forms fall back as a whole.

Diagnostic environments can isolate a choice:

```bash
cargo mt explain -e without-static-extraction -q path/to/query.sql
cargo mt explain -e accumulator-backend -q path/to/query.sql
```

To verify the planned route at execution time, `EXPLAIN ANALYZE` can establish whether the suspected work
actually runs. A zero evaluation count is possible when an earlier condition
rejects every candidate.

## Volatile filters after MATCH_RECOGNIZE

The pinned DataFusion optimizer can push a volatile `WHERE` predicate such as
`RANDOM() < 0.5` below `MATCH_RECOGNIZE`. Filtering the input can remove rows
needed to complete a match. This remains an
[upstream optimizer limitation](https://github.com/apache/datafusion/blob/3f197fe0bc6365756bb88ef2e51c01631da913ca/datafusion/optimizer/src/push_down_filter.rs#L1416-L1479).

To sample matched rows, project the volatile expression with an alias in the
query that reads the matcher, then filter on that alias in an outer query.

```sql
WITH t(i) AS (VALUES (1), (2)),
matches AS (
    SELECT i, RANDOM() AS sample
    FROM t MATCH_RECOGNIZE (
        ORDER BY i
        ALL ROWS PER MATCH
        PATTERN (A A)
        DEFINE A AS TRUE
    )
)
SELECT i FROM matches WHERE sample < 0.5;
```

In `EXPLAIN`, both the `ProjectionExec` that evaluates `random()` and the
`FilterExec` that reads `sample` appear above `MatchRecognizePatternExec`.

## Investigate time or memory

Compare the matcher with its neighboring DataFusion operators before changing
the row loop. Sorting, downstream aggregation, or window evaluation may explain
the time. [Performance measurement](workflows/benchmarking.md) describes comparable
runs, while [resource limits](runtime/resources.md) explains memory accounting,
cooperative work, and cancellation boundaries.

After a fix, rerun the original reproducer and its focused suite. Update golden
output only when the new result is intentional and understood; see
[CONTRIBUTING.md](../CONTRIBUTING.md#validate-the-change) for narrow updates and
review.
