# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version numbers follow `0.<datafusion-major>.<patch>` while pre-1.0 for Apache
DataFusion compatibility alignment (for example, `0.55.x` for DataFusion `55`
and `0.56.x` for DataFusion `56`).

## [0.55.0] - 2026-12-03

Preview release for the Apache DataFusion `55` line, backported from `0.56.1`.

### Changed

- Target Apache DataFusion `55` (`version = "55"`, tested against `55.3.0` /
  Arrow `59.3.3` / `sqlparser` `0.62.0`, MSRV `1.95.0`) using only top-level
  `datafusion` (plus optional `datafusion-substrait`)
- Include all `0.56.1` fixes and crate-private DataFusion `55` / Arrow `59`
  compatibility shims (`SortPushdown` / `LimitBehavior` guards, leaf-projection
  merge guard, `COALESCE` metadata propagation, `InterleaveExec` rewrite
  rollback, and Arrow `take` null-index handling)

### Known DataFusion `55.3` limitations

- **Guarded `DEFINE` and filtered `MEASURES`:** DataFusion `55.3`'s
  `SimplifyExpressions` pass can rewrite `CASE` into `AND`/`OR` and evaluate
  guarded volatile/fallible branches eagerly (fixed in DataFusion `56`).
- **Substrait (`--features substrait`):** `datafusion-substrait 55.3` lacks
  DataFusion `56`'s window modifier codecs (`FILTER`, `DISTINCT`, `IGNORE NULLS`),
  `OuterReferenceColumn` support, and simple-`CASE` summary normalization.

## [0.56.1] - 2026-12-03

Preview patch release for Apache DataFusion `56.0.0`.

### Changed

- Depend only on top-level `datafusion` (plus optional `datafusion-substrait`),
  removing direct internal `datafusion-*` subcrate dependencies
- Align empty-match boundaries and qualifier scoping with Trino/DuckDB/Oracle
  and deprecate `planning::validate_pattern_qualifiers`
- Refresh crates.io READMEs and documentation

### Fixed

- Tighten SQL validation, Arrow field metadata preservation, encoded `NULL`
  handling, and `--no-default-features` builds
- Improve `ByteView` compaction, cancellation safety, and Substrait round-trip
  coverage (including `IS [NOT] DISTINCT FROM`)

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

[0.55.0]: https://github.com/datafusion-contrib/datafusion-match-recognize/compare/v0.56.1...v0.55.0
[0.56.1]: https://github.com/datafusion-contrib/datafusion-match-recognize/compare/v0.56.0...v0.56.1
[0.56.0]: https://github.com/datafusion-contrib/datafusion-match-recognize/releases/tag/v0.56.0
