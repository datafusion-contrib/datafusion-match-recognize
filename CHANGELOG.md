# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version numbers follow `0.<datafusion-major>.<patch>` while pre-1.0 for Apache
DataFusion compatibility alignment (for example, `0.56.x` for DataFusion `56`).

## [0.56.3] - 2026-12-15

Preview release for Apache DataFusion `56.0.0`.

### Changed

- Enable bounded-memory streaming for stateful register-backed patterns and
  packed `DEFINE` navigation, and admit physical-validity `COUNT(col)` in
  native `ONE ROW PER MATCH` summaries
- Eliminate quadratic scan bottlenecks across direct, streaming, general, and
  deferred execution, and simplify planning, execution, and plan serialization
- Remove the unreachable `MatchRecognizeSpec.output` field,
  `MatchRecognizeOutputContract`, `MatchRecognizeNamedExpression`, and
  `MatchRecognizeSpecError::DuplicateOutputName`; the Substrait importer now
  rejects `output_contract.explicit` immediately (use a projection above the
  matcher)

### Fixed

- Coerce aggregate arguments when aligning Substrait summaries

## [0.56.2] - 2026-12-10

Preview release for Apache DataFusion `56.0.0`.

### Added

- Optional `proto` feature in both `datafusion-hash-grouped-order` and
  `datafusion-match-recognize` for DataFusion 56 physical-plan protobuf
  serialization, plus `advanced::register_functions` and
  `advanced::register_worker_state` for distributed worker sessions
- Substrait support for `LikeExpr` (`LIKE`, `ILIKE`, `SIMILAR TO`) and direct
  SQL `LIKE`/`ILIKE` evaluation

### Changed

- Compact direct-predicate bytecode (`Op` side table) with a register-passed
  `PrimitiveValue` fast path, bounded open-head direct scanning, history-free
  `DirectRegister` winners, and reuse of prepared `DEFINE` expressions in
  native `ONE ROW PER MATCH` summaries
- Streaming history pruning across long static scans (including projected
  columns, `FIRST`/`LAST`, slice aggregates, and general `Lane` patterns),
  `LIMIT` fetch pushdown, parallelized keyed Halo chunking/finalization,
  pre-window static factoring, narrowed Boolean transport, and
  `HashGroupedOrderExec` gather optimizations
- Absorb `COALESCE`, `NOT IN`, flattened CSE casts, and lossless wrapping
  integer arithmetic into packed navigation and direct evaluation routes
- Drop redundant pre-1.0 Substrait wire feature flags
  (`DecodedMatchRecognizeDetail::declares_match_aware_defines` and 8 redundant
  `MATCH_RECOGNIZE_*` / `DATAFUSION_*` feature constants) and remove the
  deprecated `planning::validate_pattern_qualifiers` helper

### Fixed

- Fix `MatchRecognizeConfig` nested `entries()`/`set()` round-tripping,
  streaming memory advertisement, and proto decode bounds/validation
- Fix `PREV`/`NEXT` halo guards, `MATCH_SEQUENCE_NUMBER` sentinels,
  `MATCH_NUMBER` lookbehind, zero-offset REE `FIRST`/`LAST`, 0-column physical
  fallback batches, `HaloQualification` complete-partition gating, `>=64`-symbol
  demand bits, `VmError::Overflow` replay precedence, and `order_by` output
  properties
- Update `serde`, `serde_json` (`1.0.157`), and `sha2` (`0.11.3`) in
  `Cargo.lock`, resolving `RUSTSEC-2026-0649`, `RUSTSEC-2026-0650`, and
  `RUSTSEC-2026-0659`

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

[0.56.3]: https://github.com/datafusion-contrib/datafusion-match-recognize/compare/v0.56.2...v0.56.3
[0.56.2]: https://github.com/datafusion-contrib/datafusion-match-recognize/compare/v0.56.1...v0.56.2
[0.56.1]: https://github.com/datafusion-contrib/datafusion-match-recognize/compare/v0.56.0...v0.56.1
[0.56.0]: https://github.com/datafusion-contrib/datafusion-match-recognize/releases/tag/v0.56.0
