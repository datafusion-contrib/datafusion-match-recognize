# `match-recognize-testing-e2e`

This private crate contains the end-to-end test file corpus and integration
harness. It tests SQL source adaptation, results, plans, Substrait round trips,
and cross-engine compatibility (Trino and DuckDB). It does not expose a library API.

## Test suites

| Tests | Location |
| --- | --- |
| Add or change a test file | [`test_files/README.md`](test_files/README.md) |
| Unified SQL logic and source-snapshot harness | [`tests/sqltests.rs`](tests/sqltests.rs) |
| Shared confidence-suite assertions and deadlines | [`tests/support/confidence.rs`](tests/support/confidence.rs) |
| Evaluator, aggregate, navigation, output, strategy, and optimizer contracts | `tests/*_confidence.rs` |
| Deferred/Hybrid comparison with the independent bounded evaluator | [`tests/deferred_differential.rs`](tests/deferred_differential.rs) |
| Complete truth-row results for seeded recursive patterns against the calibrated reference | [`tests/precedence_differential.rs`](tests/precedence_differential.rs) |
| Executed aggregate routes against the calibrated precedence reference | [`tests/precedence_routes.rs`](tests/precedence_routes.rs) |
| Shared-pool recovery, overlapping query cleanup, workload skew, and short-query progress | [`tests/workload_regressions.rs`](tests/workload_regressions.rs) |
| Walkthrough examples, executed routes, direct predicate and history controls | `tests/walkthrough_*.rs` and the smoke `walkthrough_*.slt` test files |

The harness delegates test file parsing, DataFusion, Trino, and DuckDB engines,
generated data, and process lifecycle to
[`match-recognize-test-utils`](../match-recognize-test-utils/README.md). Test
policy and cases remain in this crate. Reusable machinery belongs in the shared
crate.

The [test file guide](test_files/README.md) describes authoring and golden
safety via `cargo sqltest`. The
[`cargo mt` reference](../match-recognize-devtools/src/cli/README.md) covers
benchmarking, plan inspection, fuzzing, and cross-engine runs. Substrait shapes
and rejection behavior belong to the [Substrait reference](../docs/substrait/README.md).

Cargo discovers the Rust test targets in `tests/`. Each target covers one
capability, including both static and stateful cases where applicable. Suites
can keep closely related cases in a submodule such as
[`navigation_confidence/stateful.rs`](tests/navigation_confidence/stateful.rs).
Shared helpers and matrices live under `tests/support/`.
