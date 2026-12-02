# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version numbers follow `0.<datafusion-major>.<patch>` while pre-1.0 for Apache
DataFusion compatibility alignment (for example, `0.56.x` for DataFusion `56`).

## [0.56.0] - 2026-12-02

Initial public preview of `datafusion-match-recognize` and
`datafusion-hash-grouped-order` for Apache DataFusion `56.0.0`.

### Added

- SQL `MATCH_RECOGNIZE` relation planner, programmatic logical planning API
  (`datafusion_match_recognize::planning`), and optional package-specific
  Substrait plan interchange (`--features substrait`)
- Row-pattern compilation and execution supporting greedy and reluctant
  quantifiers, alternation, `^`/`$` anchors, `ONE ROW` and `ALL ROWS PER MATCH`,
  empty matches, unmatched rows, `{- A -}` exclusions, `AFTER MATCH SKIP`,
  navigation (`PREV`, `NEXT`, `FIRST`, `LAST`), metadata (`CLASSIFIER()`,
  `MATCH_NUMBER()`, `MATCH_SEQUENCE_NUMBER()`), and running/final aggregates
- Streaming execution with DataFusion `MemoryPool` accounting, cooperative
  yielding, specialized linear/single-lane scanners, direct typed predicates
  and register state, native one-row summaries, and bounded Halo parallel
  matching on single-partition inputs
- Standalone `datafusion-hash-grouped-order` crate providing
  `HashGroupedOrderExec` and `HashGroupedOrderRule` for per-partition ordering,
  pre-sort bitmask pruning, and radix hash-partitioned spilling

[0.56.0]: https://github.com/datafusion-contrib/datafusion-match-recognize/releases/tag/v0.56.0
