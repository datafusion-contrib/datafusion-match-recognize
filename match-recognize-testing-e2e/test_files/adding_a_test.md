# Add or Change an End-to-End Test file

This guide shows how to add a test case, generate its expected output, and
check the result. Run commands from the workspace root.

## Choose the test suite

Choose by the result being asserted:

| Intended assertion | Location |
| --- | --- |
| Query rows in DataFusion | `execution/<dataset>/` |
| SQL adapter's bound source representation | `source_snapshots/` |
| Logical or physical plan text, or plan compilation | `explain/{synthetic,tpch}/` (TPC-DS plan checks live under `compatibility/explain/tpcds/`) |
| Cross-engine result compatibility | `compatibility/execution/` |
| Cross-engine plan compilation | `compatibility/explain/` |
| Reusable benchmark query | `benchmarks/{core,diagnostics,tpcds/queries}/` (`.slt.part` fragments included by shard `.slt` wrappers in `benchmarks/` and `benchmarks/tpcds/`) |

Within the DataFusion-owned suites (`execution/`, `explain/`, and
`source_snapshots/`), use `smoke` for a small end-to-end example, `clause` for a
SQL language rule, and `support` for a regression or implementation limit.
`compatibility/execution/` and `compatibility/explain/` use `clause`, `support`,
and opt-in `tpcds` (default `cargo sqltest`, `--trino`, and `--duckdb` discovery
excludes any `smoke/` subdirectory under `compatibility/`). Start from the
nearest existing case with the same setup and result shape.

## Add one stable case

Give each `MATCH_RECOGNIZE` query or statement a globally unique `CASE_ID`. Keep the
identifier when expectations change. Place a short description after its
metadata when the SQL alone does not make the assertion clear.

Add `DIMENSIONS` only when a tool or reviewer needs to locate the case by that
behavior. Do not mirror the directory path as tags. The [test file
reference](sql_test_reference.md#optional-coverage-dimensions) defines the exact
fields and values.

For an execution or compatibility result, write the narrowest input and output
that expose the behavior. Use deterministic ordering whenever output order is
observable.

## Reuse SQL instead of copying it

When an explain case describes an existing execution query, name the execution
case as its owner and retain only the explain header and expected output:

```text
# CASE_ID: XPS-EXAMPLE-001
# QUERY_FROM_CASE: EXS-EXAMPLE-001
# QUERY_FROM_FILE: execution/synthetic/clause/example/example__core.slt
query TT
EXPLAIN /* DERIVED_QUERY */ SELECT 1;
----
<expected plan>
```

Use a `statement ok` block with the same placeholder when only successful
planning matters. `QUERY_FROM_FILE` may be omitted only when an explain file's
owner is at the corresponding path below `execution/` (for `explain/`) or
`compatibility/execution/` (for `compatibility/explain/`).

An execution or compatibility case can also reuse another execution query, but
it must supply both `QUERY_FROM_CASE` and the test-files-relative
`QUERY_FROM_FILE`. It uses this placeholder:

```text
/* DERIVED_QUERY */ SELECT 1;
```

If an explain query must remain independently authored, add
`QUERY_LOCAL: <reason>`. Do not create derivation chains. See [SQL ownership and
derivation](sql_test_reference.md#sql-ownership-and-derivation) for the allowed
source locations.

## Check the narrow path

First check exactly the changed file or smallest owning directory:

```bash
cargo sqltest execution/synthetic/clause/example/example__core.slt
```

If a new case has no expectation, or the intended behavior changes it, update
that same path with `--complete`:

```bash
cargo sqltest --complete execution/synthetic/clause/example/example__core.slt
git diff -- match-recognize-testing-e2e/test_files/execution/synthetic/clause/example/example__core.slt
cargo sqltest execution/synthetic/clause/example/example__core.slt
```

`sqltests` enforces narrow explicit-path preflight, runner selection (Trino for
`compatibility/` and `benchmarks/`, DataFusion otherwise), and include
write-closure validation before updating any file. Review every generated row
or plan line. Do not update a broader suite to find the owning expectation.

Use the same check and update sequence with the path to a source snapshot,
stateful test file, or cross-engine compatibility test file.

Benchmark queries under `benchmarks/core/`, `benchmarks/diagnostics/`, and
`benchmarks/tpcds/queries/` are include-only `.slt.part` fragments rather than
standalone executable test files. Passing a `.slt.part` path or those
subdirectories discovers zero executable files during checks and fails
`--complete` preflight. Check and complete edits to those fragments via their
owning parent shard `.slt` wrapper in `benchmarks/` (for `core` and
`diagnostics`, e.g. `benchmarks/benchmark_core_shard_01__c01_c04.slt`) or
`benchmarks/tpcds/` (for TPC-DS queries, e.g.
`benchmarks/tpcds/benchmark_shard_01__q01_q04.slt`).

When implementation or shared setup also changes, run the crate or integration
tests covering the affected behavior (see the
[validation table](../../AGENTS.md#build-test-and-golden-commands)).

The change is ready when the narrow check passes and the diff contains only the
intended case, expectation, and directly shared setup.
