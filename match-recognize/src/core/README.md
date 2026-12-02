# Match Recognize Core

This module (`match-recognize/src/core`) contains dependency-light types shared
by planning, interchange, NFA compilation, functions, and execution. It does not
parse SQL, choose a physical strategy, or own mutable matcher state.

## Module Map

| Module | Shared types and helpers |
| --- | --- |
| `pattern` | Parser-independent pattern tree, normalization outcomes, quantifiers, row-output mode, and skip form |
| `spec` | Programmatic `MATCH_RECOGNIZE` request types |
| `metadata` | Output metadata and generated columns for symbol predicates, managed aggregates, and static extraction |
| `output_spec` | Checked row-stream selections, navigation reach, and schema helpers |
| `coordinates` and `ids` | Physical row coordinates, dense symbol and aggregate identifiers, and compact row offsets |
| [`algebraic`](algebraic/) | Typed aggregate results and candidate-relative position histories |
| [`symbol_eval_mode`](symbol_eval_mode.rs) | Per-symbol DEFINE evaluation modes |
| [`vm`](vm/) | Register and navigation layouts, update instructions, and aggregate projection sources |

Register aggregate state covers `COUNT`, `SUM`, `MIN`, `MAX`, `AVG`
(`Decimal128` `AVG` up to precision 25), Boolean aggregates, and univariate
`VAR`/`STDDEV` over primitive, temporal, and `Decimal128` words, plus
`RetainedRow` `MIN`/`MAX` over `Utf8`/`LargeUtf8`/`Utf8View`,
`Binary`/`LargeBinary`/`BinaryView`, and `FixedSizeBinary`, and proved leading
`FIRST` (`CandidateStart`) including `FixedSizeBinary(1..=16)` and
`Decimal256`. `Decimal128` `AVG` with precision > 25, remaining
`FixedSizeBinary` and `Decimal256` value aggregates (outside bitmap-only
`COUNT`, `RetainedRow` `MIN`/`MAX`, and `CandidateStart` `FIRST`), covariance,
correlation, `REGR_*`, and integer bitwise aggregates retain DataFusion
`Accumulator` state; see the
[register admission rules](../../../docs/runtime/match_state.md#register-admission-is-exact)
for the full boundary table.

VM types and update instructions live in [`vm/mod.rs`](vm/mod.rs), storage
construction and capacity checks in [`vm/register_layout.rs`](vm/register_layout.rs),
and temporal/Decimal128 encodings in [`vm/words.rs`](vm/words.rs). Planning builds
aggregate state and projections together; physical binding resolves schema columns
and checks reader indices against their tables.

The Rustdoc in [`mod.rs`](mod.rs) describes the module API. Add a type
here only when multiple internal subsystems need to share it and its
dependencies stay lightweight. Keep planning assembly in
`match-recognize/src/planning` and mutable matching state in
`match-recognize/src/execution`.

The shared independent [preference model](test_support.rs) is enabled by
`cfg(test)` for crate unit tests, including NFA and execution tests, or by the
non-default `test-support` feature. SQL tests enable that feature through the
regular dependency in
[`match-recognize-testing-e2e/Cargo.toml`](../../../match-recognize-testing-e2e/Cargo.toml).
The model builds its own graph without importing the compiler or runtime.
Recorded Trino answers calibrate physical starts; the repository's
partition-end matching uses an explicit separate policy. Ordinary builds exclude
the model.

The [query lifecycle](../../../docs/query_lifecycle.md#find-the-code) maps the
workspace crates and internal modules.
[Match state](../../../docs/runtime/match_state.md) explains the construction checks
and runtime behavior that use these types. Run
`cargo test -p datafusion-match-recognize --lib core::` for patterns and shared types.
