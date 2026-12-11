# DataFusion MATCH_RECOGNIZE

<p align="center">
  <img src="docs/logo/logo.svg" width="440" alt="DataFusion MATCH_RECOGNIZE logo with an atom and a highlighted sequence of rows"/>
</p>

<p align="center">
  <a href="https://github.com/datafusion-contrib/datafusion-match-recognize/actions/workflows/ci.yml"><img src="https://github.com/datafusion-contrib/datafusion-match-recognize/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://crates.io/crates/datafusion-match-recognize"><img src="https://img.shields.io/crates/v/datafusion-match-recognize.svg" alt="Crates.io"/></a>
  <a href="https://docs.rs/datafusion-match-recognize"><img src="https://img.shields.io/docsrs/datafusion-match-recognize" alt="docs.rs"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/crates/l/datafusion-match-recognize.svg" alt="License: Apache-2.0"/></a>
</p>

This project implements SQL `MATCH_RECOGNIZE` for
[Apache DataFusion](https://datafusion.apache.org/), a query engine for Rust
applications. It is maintained under
[`datafusion-contrib`](https://github.com/datafusion-contrib) as a community
extension for Apache DataFusion.

Find ordered sequences such as falling then rising prices, events in a session,
or a failure followed by a recovery. Return one summary per match or the
individual rows in each match.

[Performance](#performance) ·
[Quickstart](#try-it) ·
[Application integration](docs/integration.md) ·
[SQL support](docs/sql/reference.md) ·
[Runtime design and verification](#runtime-design-and-verification) ·
[Workspace layout](#workspace-layout) ·
[Status](#status) ·
[Changelog](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md)

> [!WARNING]
> **Early preview — not ready for production.**
> This is an early public preview of `datafusion-match-recognize`. APIs,
> configuration options, Substrait payloads, and internal execution behavior may
> still change, and the extension has not yet been battle-tested in production
> deployments. Treat the DataFusion `56` release line as experimental; do not
> use it in production before DataFusion `57` at the earliest.

## Capabilities

- **Row patterns.** Use greedy or reluctant repetition, alternation, and
  `^` and `$` anchors. Return `ONE ROW` or `ALL ROWS PER MATCH`, show or omit
  empty matches, include unmatched rows, exclude symbols with `{- A -}`, and
  choose where to resume with `AFTER MATCH SKIP`. Use `PREV`, `NEXT`, `FIRST`,
  `LAST`, `CLASSIFIER()`, `MATCH_NUMBER()`, `MATCH_SEQUENCE_NUMBER()`, and
  aggregate `MEASURES`. [SQL syntax and limits](docs/sql/reference.md)
- **Expressive `DEFINE` conditions.** Compare current and neighboring rows with
  `PREV`, `NEXT`, or window functions, or use running aggregates (`COUNT`, `SUM`,
  `AVG`, `MIN`, `MAX`), `FIRST`, `LAST`, and `CLASSIFIER()` over the match in
  progress.
- **Streaming execution.** Process Arrow batches incrementally with DataFusion
  memory reservations, cooperative yielding, and parallel matching when the
  query permits it.
- **Three entry points.** Use SQL, the Rust planning API, or Substrait plan
  interchange. [Programmatic planning](match-recognize/src/planning/README.md#build-a-plan-without-match_recognize-sql) ·
  [Substrait](docs/substrait/README.md)
- **Validation.** Compare query results with Trino and DuckDB, fuzz generated
  SQL, and check golden plans and results.

## Performance

![Relative query time normalized to DataFusion = 1.0x across Overall (47 queries: 3.5x DuckDB, 35.9x Trino) and 12 workload groups (log scale, lower is better).](docs/diagrams/benchmarks-core-sf1.svg)

Across 47 portable `MATCH_RECOGNIZE` queries, DataFusion is **3.5×** faster
total (**2.9×** geometric mean, faster on 46/47 queries) than DuckDB and
**35.9×** faster total (**39.6×** geometric mean, faster on 47/47 queries) than
Trino.

<details>
<summary>Reproduce locally</summary>

Measured on generated TPC-H data (scale factor 1, 6M-row `lineitem`; not an
official TPC benchmark). Each ratio compares the sum of per-query median (p50)
runtimes across 5 counterbalanced iterations. DataFusion and DuckDB run
embedded over cached Parquet; Trino runs as a local single-node server over its
in-memory catalog. Two queries (`C06`, `C23`) differ by ≤3 rows out of >220k
due to floating-point/decimal rounding and are included in all totals.

```bash
cargo mt bench -e df -e duckdb -e trino --tier portable --counterbalanced -s 1 -n 5
```

See the [benchmark corpus](match-recognize-testing-e2e/test_files/benchmarks/README.md)
and [measurement guide](docs/workflows/benchmarking.md) for prerequisites and
suite details.

</details>

<details>
<summary>How it stays fast</summary>

`datafusion-match-recognize` is built for high throughput on large Arrow
datasets: it avoids global sorts, per-row heap churn, and unnecessary
backtracking wherever the query allows it, while keeping every route inspectable
in `EXPLAIN` and backed by a general fallback:

- **Per-partition ordering and pruning.** For `PARTITION BY` queries,
  `HashGroupedOrderExec` hash-groups rows and sorts per partition instead of
  globally sorting the full input, bypassing sorts on already-ordered groups and
  using pre-sort presence masks and partition row-count bounds to drop
  partitions that cannot match. [EXPLAIN plans](docs/explain.md)
- **Pattern and scanner specialization.** Simplifies eligible patterns
  (possessive promotion from disjoint `DEFINE`s, homogeneous runs,
  unreachable-branch and exact column-statistics absence pruning) and dispatches
  them to direct linear or single-lane scanners instead of general backtracking
  NFA search. [Matching strategies](docs/runtime/matching.md)
- **Compact stateful evaluation.** Evaluates eligible candidate-dependent `DEFINE`
  predicates with typed direct expressions and inline register state, falling
  back to DataFusion `PhysicalExpr` and `Accumulator` backends when needed.
  [Predicates and match state](docs/runtime/predicates.md)
- **Direct output and projection pushdown.** Pushes down projections, narrows
  constant sort payloads, and summarizes eligible `ONE ROW PER MATCH` counts and
  endpoints inside the matcher without full row expansion or downstream
  aggregation. [Output assembly](docs/runtime/output.md)
- **Bounded parallel matching on single-partition inputs.** Splits eligible large
  single-partition inputs into overlapping Halo chunks across DataFusion workers
  while preserving match ownership and global `MATCH_NUMBER()`.
  [Parallel matching](docs/runtime/parallel_matching.md)

For example, `EXPLAIN` on [`quickstart.rs`](match-recognize/examples/quickstart.rs)
shows `HashGroupedOrderExec` replacing a global sort, possessive promotion
(`DOWN++`), `PackedNavigation` absorbing `PREV(price)` without a separate window
operator, and `DirectEdge` computing `FIRST`/`LAST` summaries inside the
matcher:

```text
ProjectionExec: expr=[ticker@0 as ticker, __mr_count_summary_0@2 as start_ts, ...]
  MatchRecognizePatternExec: pattern=[DOWN++ UP+], input_mode=HashGrouped,
    defines=[DOWN: Static, UP: Static], static_input=PackedNavigation,
    selected_summaries=[__mr_count_summary_0=FIRST(DOWN.ts):DirectEdge, ...]
    output={passthrough_columns=[ticker], metadata=[__mr_match_number], native_one_row=[...]}
    HashGroupedOrderExec: partition=[ticker@0], order=[ts@1 ASC NULLS LAST], emit=partition_key_order, input=unsorted
```

Inspect selected routes and operator counters on your own queries with
`EXPLAIN ANALYZE`, benchmark custom SQL with `cargo mt bench -q <file>`, or
verify complete typed results against DuckDB or Trino with
`cargo mt run --compare`.

</details>

## Try It

Find falling prices followed by rising prices in a five-row series.

```sql
WITH ticks(ticker, ts, price) AS (
    VALUES ('ACME', 1, 120),
           ('ACME', 2, 95),
           ('ACME', 3, 90),
           ('ACME', 4, 98),
           ('ACME', 5, 105)
)
SELECT ticker, start_ts, bottom_ts, end_ts
FROM ticks
MATCH_RECOGNIZE (
    PARTITION BY ticker
    ORDER BY ts
    MEASURES
        FIRST(DOWN.ts) AS start_ts,
        LAST(DOWN.ts) AS bottom_ts,
        LAST(UP.ts) AS end_ts
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (DOWN+ UP+)
    DEFINE
        DOWN AS price < PREV(price),
        UP AS price > PREV(price)
)
ORDER BY ticker, start_ts;
```

The query returns one match.

| ticker | start_ts | bottom_ts | end_ts |
| --- | ---: | ---: | ---: |
| ACME | 2 | 3 | 5 |

- `PARTITION BY ticker` searches each ticker separately. `ORDER BY ts` puts
  its rows in time order.
- `DEFINE` gives rows roles. A row can be `DOWN` when its price is lower than
  the preceding row's price, or `UP` when it is higher. `PREV(price)` reads that
  preceding price.
- `PATTERN (DOWN+ UP+)` finds one or more `DOWN` rows followed by one or more
  `UP` rows.
- `MEASURES` selects the values to return. `FIRST` and `LAST` select values
  from the first or last row with the named role in the match.
- `ONE ROW PER MATCH` returns a summary row. `AFTER MATCH SKIP PAST LAST ROW`
  starts the next search after the match ends, so successive matches do not
  overlap.

![Prices 120, 95, 90, 98 and 105 form a falling-then-rising sequence. The first row supplies context. DOWN+ UP+ selects rows 2–5, with start_ts 2, bottom_ts 3 and end_ts 5.](docs/diagrams/row-pattern-overview.svg)

### Use it in Rust

Install the extension when you create the session, then run the SQL above as
`query` in your async function.

```rust
use datafusion::execution::SessionStateBuilder;
use datafusion_match_recognize::new_match_recognize_context;

let builder = SessionStateBuilder::new().with_default_features();
let ctx = new_match_recognize_context(builder)?;
let batches = ctx.sql(query).await?.collect().await?;
```

From the repository root, run the full example. It checks three matches in a
nine-row series. [Quickstart source](match-recognize/examples/quickstart.rs)

```bash
cargo run -p datafusion-match-recognize --example quickstart
```

### Real-world example: SRE alert storm & incident escalation

In production observability, incidents rarely align with fixed tumbling windows.
This query detects an escalating degradation per service in one streaming pass:
a sudden latency jump (`PREV`), at least two degraded minutes within 15 minutes
(`FIRST`) that stay above the initial spike (`MIN >= FIRST`) and within 20% of
their running peak (`>= 0.8 * MAX`) despite brief healthy flickers (`OK*?`),
culminating in either an `OUTAGE` (a down row followed by another down row,
treating a missing next row as down via `NEXT`) or a `PAGE` that breaks the
storm's running `MAX`, `AVG`, and `SUM` thresholds (`CLASSIFIER()` reports
which branch fired):

```sql
SELECT
    service, incident_no, started_at, escalated_at,
    degraded_mins, storm_errors, min_degraded_ms, max_degraded_ms,
    escalation, final_latency_ms
FROM service_metrics
MATCH_RECOGNIZE (
    PARTITION BY service
    ORDER BY ts_min
    MEASURES
        MATCH_NUMBER()           AS incident_no,
        FIRST(SPIKE.ts_min)      AS started_at,
        LAST(ts_min)             AS escalated_at,
        COUNT(DEGRADED.*)        AS degraded_mins,
        SUM(DEGRADED.errors)     AS storm_errors,
        MIN(DEGRADED.latency_ms) AS min_degraded_ms,
        MAX(DEGRADED.latency_ms) AS max_degraded_ms,
        CLASSIFIER()             AS escalation,
        LAST(latency_ms)         AS final_latency_ms
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (SPIKE (OK*? DEGRADED){2,} OK*? (OUTAGE | PAGE))
    DEFINE
        SPIKE    AS latency_ms >= 2 * PREV(latency_ms)
                    AND latency_ms >= 250,
        OK       AS status = 'ok' AND errors < 10 AND latency_ms < 300,
        DEGRADED AS status <> 'down'
                    AND (errors >= 10 OR latency_ms >= 300)
                    AND ts_min - FIRST(SPIKE.ts_min) <= 15
                    AND latency_ms >= 0.8 * MAX(DEGRADED.latency_ms)
                    AND MIN(DEGRADED.latency_ms) >= FIRST(SPIKE.latency_ms),
        OUTAGE   AS status = 'down'
                    AND NEXT(status, 1, 'down') = 'down'
                    AND ts_min - LAST(DEGRADED.ts_min) <= 5,
        PAGE     AS errors >= 50
                    AND latency_ms > MAX(DEGRADED.latency_ms)
                    AND latency_ms >= 1.5 * AVG(DEGRADED.latency_ms)
                    AND SUM(DEGRADED.errors) >= 50
                    AND ts_min - LAST(DEGRADED.ts_min) <= 5
)
ORDER BY service, incident_no;
```

On the three-service sample stream in
[`incident_escalation.rs`](match-recognize/examples/incident_escalation.rs),
`checkout-api` weathers a healthy flicker before paging, `payments-api` enters a
sustained outage, and a receding spike with a one-minute `down` flap on
`search-api` produces no alert:

| service | incident_no | started_at | escalated_at | degraded_mins | storm_errors | min_degraded_ms | max_degraded_ms | escalation | final_latency_ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| checkout-api | 1 | 2 | 7 | 3 | 75 | 340 | 440 | PAGE | 680 |
| payments-api | 1 | 2 | 5 | 2 | 37 | 310 | 380 | OUTAGE | 950 |

```bash
cargo run -p datafusion-match-recognize --example incident_escalation
```

## Runtime design and verification

- **Multi-layered verification.** Pattern compilation, optimizer passes, and
  specialized execution routes are checked via optimized-vs-unoptimized
  diagnostic toggles, an independent brute-force precedence oracle, a seeded SQL
  fuzzer (`cargo mt fuzz`) with test-case minimization, Substrait plan
  round-trips, and full typed result comparisons (values, `NULL`s, classifiers,
  match numbers, and ordering) against Trino and DuckDB.
- **Streaming execution on large partitions.** Ordered partitions with millions
  of rows are matched incrementally as Arrow batches arrive, without
  concatenating a whole partition into memory first. Buffered rows are dropped
  as soon as active matches and `PREV`/`NEXT` lookbacks no longer need them.
  [Streaming input](docs/runtime/streaming.md)
- **No speculative evaluation of fallible or volatile `DEFINE`s.** Static
  pre-evaluation over Arrow batches is guarded by a safety check: expressions
  that can fail (such as division) or are non-deterministic (such as `random()`)
  stay in demand-driven matching so unreachable rows are not evaluated eagerly.
  [DEFINE predicates](docs/runtime/predicates.md)
- **Bounded memory via DataFusion's `MemoryPool`.** Buffered rows, in-flight
  matches, aggregates, and sorting reserve memory from DataFusion's
  `MemoryPool`. Grouping spills to disk when enabled, over-budget queries fail
  with `ResourcesExhausted`, and reservations are released on completion, error,
  or cancellation. [Resource limits](docs/runtime/resources.md)
- **Cooperative scheduling and cancellation.** Long scans and large partitions
  yield regularly so other queries on the same executor keep moving. Canceling
  a query (or hitting `LIMIT`) stops work promptly and cleans up resources.
  [Production evaluation](docs/production_evaluation.md)
- **Concurrent and parallel execution.** Multiple streams share one immutable
  compiled plan without shared mutable state, allowing partitions to run
  concurrently and eligible single-partition inputs to split across workers.
  [Parallel matching](docs/runtime/parallel_matching.md)

## Workspace layout

Only two crates in this workspace are publishable (`datafusion-match-recognize`
and `datafusion-hash-grouped-order`). The other three crates (`publish = false`)
hold test harnesses, fuzzing, benchmarks, the developer CLI, and hundreds of
`.slt`/`.srt` SQL golden test files:

| Crate | Publishable | Role |
| --- | --- | --- |
| [`match-recognize/`](match-recognize/README.md) (`datafusion-match-recognize`) | Yes | SQL adapter, programmatic planner, optimizer passes, NFA compiler, streaming runtime, and optional Substrait codec (plus unit tests, examples, and the `test-support`-gated brute-force precedence oracle) |
| [`hash-grouped-order/`](hash-grouped-order/README.md) (`datafusion-hash-grouped-order`) | Yes | Standalone `HashGroupedOrderExec` operator and physical optimizer rule (zero dependency on `match-recognize`) |
| [`match-recognize-test-utils/`](match-recognize-test-utils/README.md) | No | Shared test harnesses, TPC-H/TPC-DS data generators, seeded SQL fuzzer, and Trino/DuckDB adapters |
| [`match-recognize-testing-e2e/`](match-recognize-testing-e2e/README.md) | No | Integration and differential precedence suites, golden `.slt`/`.srt` SQL tests, and TPC-H / TPC-DS / diagnostic benchmarks |
| [`match-recognize-devtools/`](match-recognize-devtools/README.md) | No | `matchtool` CLI (`cargo mt`) for `run`, `explain`, `bench`, and `fuzz` |

## Status

This repository is a community-maintained extension under
[`datafusion-contrib`](https://github.com/datafusion-contrib) (not an official
Apache Software Foundation release). Both publishable crates are available on
crates.io and docs.rs:

- [`datafusion-match-recognize`](https://crates.io/crates/datafusion-match-recognize)
  ([docs.rs](https://docs.rs/datafusion-match-recognize))
- [`datafusion-hash-grouped-order`](https://crates.io/crates/datafusion-hash-grouped-order)
  ([docs.rs](https://docs.rs/datafusion-hash-grouped-order))

Add `datafusion-match-recognize` alongside the matching official DataFusion `56`
crates.io release in your `Cargo.toml`:

```toml
[dependencies]
datafusion = { version = "56.0.0", default-features = false }
datafusion-match-recognize = "0.56.2"
```

See [Application integration](docs/integration.md) for feature flags, session
setup, and developing against a Git revision or local checkout.

| Requirement | Current baseline |
| --- | --- |
| DataFusion | `56.0.0` (official crates.io release) |
| Rust | Minimum `1.95.0`; this checkout uses `1.99.1`, matching DataFusion's development toolchain |

The extension implements a subset of SQL row-pattern matching; the
[SQL reference](docs/sql/reference.md) lists supported features and limitations.
[Production evaluation](docs/production_evaluation.md) describes checks for
query results, performance, and failure handling on application workloads.

## Development and validation

AI agents have carried out implementation, refactoring, and code review; human
involvement has focused on project direction, design decisions, and evaluation
of results. Changes are gated on the
[verification suite](#runtime-design-and-verification) (brute-force precedence
oracle, seeded differential fuzzer, Trino and DuckDB result parity, Substrait
round-trips, and memory/cancellation regressions).

We thank the contributors to Trino, DuckDB, Apache Flink, and Pondra, and
Bruno Volpato for sharing his [DataFusion prototype](https://github.com/bvolpato/datafusion-match-recognize).
Their work helped us interpret SQL row-pattern semantics, check expected query
results, and choose benchmark workloads.

## Learn more

- [Getting Started](docs/getting_started.md): walk through the Rust quickstart
  and its three matches.
- [Writing row patterns](docs/sql/README.md): express repetition, alternatives,
  overlapping matches, and per-row output.
- [Application integration](docs/integration.md): add the dependencies and
  register the extension in your own DataFusion application.
- [Documentation](docs/README.md): find the SQL reference, implementation guides,
  and production evaluation advice.
- [Changelog](CHANGELOG.md): release notes and DataFusion version history.
- [Contributing](CONTRIBUTING.md): set up development and validate changes.

## License

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
