# Multi-Engine Benchmark Corpus

This directory houses the repository-authored `MATCH_RECOGNIZE` benchmark
corpus executed by `matchtool bench` (and listed with `matchtool bench --list`)
and `sqltests`.

## Suite separation

- [`core/`](core/) (`--suite core`, default): **50** orthogonal cross-engine
  workloads (`C01`–`C50`) across 12 groups (4 queries per group, plus 2
  `ALL ROWS` window canaries `C49` and `C50` in `streaming-and-unmatched`)
  over generated TPC-H tables (`lineitem`, `orders`, `customer`, `part`,
  `partsupp`, `supplier`, `nation`, `region`). All 50 are standard SQL:2016
  queries verified against DataFusion and native DuckDB
  (`--tier duckdb-portable`); 48 (`--tier portable`, all except
  `COUNT(DISTINCT)` `C20` and `MEDIAN` `C49`) also target Trino.
- [`diagnostics/`](diagnostics/) (`--suite diagnostic`): **23** targeted
  optimization diagnostics (`D01`–`D23`) covering packed comparisons/navigation,
  retained static memberships across multi-head threshold replay (`D22`, `D23`),
  hash-grouped ordering, pruning, DirectLinear/Registers/Typed/Direct summaries,
  Halo, compound `ONE ROW` and `DEFINE` navigation (`D12`, `D14`), terminal
  repeat, bounded memory, temporal registers, and an anti-overhead canary
  (`D15`). Each declares a `DIAGNOSTIC_CONTROL` profile for same-binary A/B
  verification via `--auto-control`. Diagnostics are never merged into Core
  summary ratios.
- [`tpcds/queries/`](tpcds/queries/) (`--dataset tpcds`): **16** naturally
  scalable TPC-DS companion queries (`Q01`–`Q16`; 15 `portable` and 1
  `datafusion-only` 3-argument `PREV`/`NEXT` default navigation workload `Q16`;
  avoid hardcoded key range ceilings or trailing `LIMIT` caps; see
  [`sql_test_reference.md`](../sql_test_reference.md#benchmark-query-parts)).

## Core workload groups

The 12 Core groups map to 1 `.slt` shard per group (4 queries each, plus the
`C49` generic-`Accumulator` and `C50` `BoundedWindowAggExec` fallback canaries
in `streaming-and-unmatched`):

| Group | IDs | Coverage |
| --- | --- | --- |
| `nav-and-anchors` | `C01`–`C04` | W-shape `SKIP TO LAST` price reversal (`PREV`), cross-batch multi-step `PREV`/`NEXT` lookbehind/lookahead, 2-arg logical-offset `FIRST`/`LAST`, `^`/`$` boundary runs by `EXTRACT` year/month |
| `pattern-algebra` | `C05`–`C08` | 4-way `PERMUTE`, reluctant `*?`, cyclic branch loops, overlapping greedy backtracking (non-disjoint predicates) |
| `stateful-defines` | `C09`–`C12` | 4-symbol cross-navigation on tiny partitions, `PREV(CLASSIFIER())` in `DEFINE`, non-contiguous symbol navigation with `SKIP TO FIRST`, overlapping stateful running aggregates (`SUM`/`COUNT`/`AVG`/`MAX`) |
| `output-modes` | `C13`–`C16` | Wide join `ALL ROWS` passthrough bandwidth, `ALL ROWS` logical-offset and compound `PREV(FIRST(...))` navigation, `{- ... -}` exclusion with `SKIP TO FIRST`, `SHOW EMPTY` |
| `types-exprs-nulls` | `C17`–`C20` | String scalar functions (`LOWER`/`LIKE`/`SUBSTRING`/`LENGTH`) with string `MIN`/`MAX`, `STDDEV_POP` and non-fastpath `DEFINE`s, nullable keys/`NULLS LAST`, `COUNT(DISTINCT)` (`duckdb-portable`) |
| `scale-skew-stress` | `C21`–`C24` | High-fanout tiny stateful `ALL ROWS` partitions, three massive partitions with long sustained runs (`{10,}`), Zipfian partition skew, late-failing deep prefix traps |
| `ordering-and-streams` | `C25`–`C28` | `VARCHAR` partitions with `DATE DESC` and string `FIRST`, unpartitioned unbounded stateful scans, string dispatch-receipt correlation, multi-table `nation`/`customer` disjunction with `ABS` `PREV` |
| `pipelines-composition` | `C29`–`C32` | Chained `MR -> MR`, dual independently-ordered `MR JOIN MR`, post-filter & unused-measure pruning (`MR -> GROUP BY`), upstream `LAG` window into `MATCH_RECOGNIZE` |
| `streaming-and-unmatched` | `C33`–`C36`, `C49`–`C50` | Running string/date `MIN`/`MAX` and `STDDEV_SAMP`/`VAR_SAMP` (`StreamingMatchWindowExec`), `WITH UNMATCHED ROWS` + `SKIP TO NEXT ROW`, `SHOW EMPTY` synthetic-filter pushdown, running `MEDIAN` (`StreamingMatchWindowExec` generic `Accumulator`, `duckdb-portable`), running expression-arg `SUM(CASE)`/`AVG(p - 80000)` (`BoundedWindowAggExec` fallback canary) |
| `types-predicates-regs` | `C37`–`C40` | `BOOL_AND`/`BOOL_OR` registers, nullable `IS DISTINCT FROM`/`CASE`/`COALESCE`, narrow `SMALLINT`/`INT`/`REAL` widening, >16-slot spilled register file (`SUM`/`AVG` dedup) |
| `nav-temporal-strings` | `C41`–`C44` | Deep logical offsets `LAST(A.p, 10)`/`FIRST(A.p, 5)` (`MAX_PREV_DEPTH=31`), `DATE + INTERVAL` sessionization, `TIMESTAMP + INTERVAL` burst detection, multi-function string `DEFINE` (`UPPER`/`TRIM`/`REPLACE`/`CONCAT`/`LIKE`) |
| `patterns-pruning-motifs` | `C45`–`C48` | Nested bounded quantifiers `((UP{1,3} FLAT{,2}){2,4} DROP)` + widening int arithmetic, live 8-way priority-sensitive alternation, near-zero-match deep rejection (`HashGrouped` pruning + single-batch precheck), 6M-row interval coalescing |

Use full typed results to decide which engine pairs support a latency ratio,
and keep query shapes fixed when comparing engine revisions.

## Cross-engine comparison workloads

- [`compatibility/benchmarks/`](../compatibility/benchmarks/):
  shipment workloads (`shipment_runs.slt` and `shipment_budget.slt`) for
  comparing DataFusion, native DuckDB, and Trino on identical TPC-H data.
  They are opt-in for `cargo mt bench` (pass `-q <path>`, outside built-in
  `--suite` selections) and run by default in `cargo sqltest`, `--trino`, and
  `--duckdb`.

## Running benchmarks

```bash
# Default honest cross-engine Core suite (C01–C50)
cargo mt b -s 1 -n 5

# Cross-engine portable tier (DataFusion, DuckDB, Trino) with AB/BA interleaving
cargo mt b -e df -e duckdb -e trino --tier portable --counterbalanced -s 1 -n 5

# Matcher-isolation mode (materializes and registers pre-sorted Parquet once)
cargo mt b --suite core --presorted -s 1 -n 5

# Diagnostic suite with automatic per-query control pairing
cargo mt b --suite diagnostic --auto-control -s 0.1 -n 5

# List discovered queries and metadata
cargo mtd bench --list
```

These generated inputs are repository-local engineering data, not official TPC
benchmark results.
