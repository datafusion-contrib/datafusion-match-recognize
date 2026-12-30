# End-to-End Test Files

This directory contains SQL result test files, SQL-source snapshots, plan
expectations, cross-engine compatibility cases, and benchmark query inputs.

Use the page that matches the work:

- [Add or Change an End-to-End Test](adding_a_test.md) is the contributor
  workflow.
- [Test File Format and Layout Reference](sql_test_reference.md) defines file
  kinds, metadata, synced SQL, discovery, and directory semantics.

## Directory map

| Directory | Contents |
| --- | --- |
| `execution/{synthetic,tpch,tpcds}/` | DataFusion result test files, grouped into `smoke`, `clause`, and `support` where applicable |
| `source_snapshots/` | SQL-adapter source snapshots grouped by `smoke`, `clause`, and `support` |
| `explain/{synthetic,tpch}/` | DataFusion logical and physical plan expectations or compile-only checks (TPC-DS plan checks live under `compatibility/explain/tpcds/`) |
| `compatibility/execution/` | Cross-engine result test files (DataFusion, Trino, DuckDB) |
| `compatibility/explain/` | Cross-engine plan compilation test files |
| `compatibility/benchmarks/` | Cross-engine comparison benchmark files (run by default in `cargo sqltest`, `--trino`, and `--duckdb`; opt-in via `-q <path>` in `cargo mt bench`) |
| `benchmarks/{core,diagnostics,tpcds}/` | Core, Diagnostic, and TPC-DS benchmark suites; see [`benchmarks/README.md`](benchmarks/README.md) |
| `shared/setup/` | Checked-in `.slt.part` setup fragments included by multiple suites (search consumers with `rg -l <file> match-recognize-testing-e2e` before editing; fragments shared by compatibility files must reset tables) |
| `shared/data/` | Generated, gitignored, disposable TPC-H (`tpch/sf_<scale>/`) and TPC-DS (`tpcds/sf_<scale>/`) Parquet caches; delete a scale directory to regenerate on next run (engineering data, not official TPC results) |
| `scratch/` | Gitignored per-test runtime scratch root managed and cleared per file stem (`scratch/<file_stem>/`) by `sqltests`; excluded from test discovery |

TPC-H queries under `execution/tpch/support/perf_regressions/` serve both as
exact-result golden tests and standalone `cargo mt bench -q <path>` inputs
(keep source bounds inside the query since `bench` strips trailing `LIMIT`).

`cargo sqltest` runs `.slt` static and stateful cases from one unified layout;
`.srt` source snapshots run via
`cargo test -p match-recognize-testing-e2e --test source_snapshots`. Use test
paths relative to `test_files/` to scope `.slt` golden checks
(`cargo sqltest <path>`) and updates (`cargo sqltest --complete <path>`), with
built-in preflight checks for narrow scope, runner selection, and include write
closure.

Run SQL logic tests through `cargo sqltest` from the workspace root; see
[adding a test](adding_a_test.md) and the
[`cargo mt` CLI reference](../../match-recognize-devtools/src/cli/README.md).
