# `match-recognize-test-utils`

This repository-private crate (`publish = false`) provides the reusable setup,
test file, engine, generated-data, fuzzer, Trino, and DuckDB components shared
by end-to-end tests and `matchtool`. It is not a supported downstream
dependency.

## Modules

| Module | Responsibility |
| --- | --- |
| `context` | Construct DataFusion sessions with the extension and requested test configuration |
| `duckdb_support` | Manage the pinned Python/DuckDB worker process, Parquet registration, and Arrow IPC execution |
| `engines` | Discover and parse test files, resolve suite plans, run SQL logic/source/Substrait/Trino/DuckDB engines, and report results |
| `fuzzer` | Generate seeded, deterministic `MATCH_RECOGNIZE` queries and profile/feature metadata |
| `tpc_data`, `tpch*`, `tpcds*` | Generate, locate, and register deterministic TPC-H and TPC-DS-derived data |
| `trino_support` | Validate endpoints, communicate with Trino, prepare schemas, and own local process lifetime |

The optional `substrait` feature enables the Substrait test file engine. The
crate has no global Trino endpoint or process. Callers
pass a validated endpoint or retain a `ManagedTrino` value and shut its process
down explicitly.

TPC-DS data uses the public [`tpcgen-rs` generator at `cbe3699`](https://github.com/datafusion-contrib/tpcgen-rs/tree/cbe3699dbcc9f528ece7ce8c65a319f3bd79c1dd),
pinned in [`Cargo.toml`](Cargo.toml). It affects repository tests and tooling
only. Supported scales are `0.01` and positive integers. The generator uses
`Trino` mode at `0.01` and `C` mode at integer scales to match Trino's TPC-DS
connector. Each table is written as a single pipe-delimited UTF-8 `.dat` file
before conversion to Parquet.

A cache is reused only when all 24 table roots and `generation.json` match the
generator revision, compatibility mode, Java reference, scale, ordered schema
fingerprint and conversion version. Each provenance has its own
`sf_<scale>/gen_<digest>/` directory, where the digest is the first 16 hex
digits of the SHA-256 hash of the provenance JSON. Generation rechecks the
cache under its lock and publishes the marker with the completed tables.
Older generations retain their Parquet files and presorted data.

## Source Map

| Need | Location |
| --- | --- |
| Test file records, include resolution, ownership metadata, and coverage dimensions | [`src/engines/test_cases.rs`](src/engines/test_cases.rs) |
| Suite selection and engine options | [`src/engines/suite.rs`](src/engines/suite.rs) and [`src/engines/mod.rs`](src/engines/mod.rs) |
| Substrait plan preparation shared by test files and matchtool | [`src/engines/substrait.rs`](src/engines/substrait.rs) |
| Source-snapshot execution | [`src/engines/source_snapshot.rs`](src/engines/source_snapshot.rs) |
| SQL logic, Trino, and DuckDB execution | [`src/engines/sqllogic.rs`](src/engines/sqllogic.rs), [`src/engines/trino.rs`](src/engines/trino.rs), and [`src/engines/duckdb.rs`](src/engines/duckdb.rs) |
| Fuzzer generation profiles, seeds, and corpus rules | [`src/fuzzer/README.md`](src/fuzzer/README.md) |
| Trino endpoint, client, setup, and lifecycle contracts | [`src/trino_support/README.md`](src/trino_support/README.md) |
| Test file layout and authoring rules | [End-to-end test files](../match-recognize-testing-e2e/test_files/README.md) |
| Contributor commands | [`match-recognize-devtools`](../match-recognize-devtools/README.md) |

## Maintenance Rules

- Shared helpers must give repeatable results for the same inputs. Rules specific
  to one test suite stay in that suite's runner or tool.
- Keep libtest argument compatibility in `SqltestCliOptions`. Test file engines
  receive only the `Options` that control test execution.
- Discover each suite once. Its adapter handles setup and cleanup, passing
  selected files and immutable `TrinoEndpoint` values to file tasks.
- Count and execute the same parsed records. Progress counts are estimates
  because records can be skipped. Keep the native runner's conditions separate
  from DataFusion's record filters.
  Derived SQL replaces the body of an authored record while preserving its
  location. Filename selection runs the selected test file's included queries.
  Line selectors use each record's source file and line. Complete mode uses
  the native updater on a sibling copy outside standard `*.slt` include globs
  and restores derived-query placeholders.
- Keep dependencies focused because this crate is linked into many test
  binaries.

Run `cargo test -p match-recognize-test-utils` for changes confined to the
ordinary shared components. Use
`cargo test -p match-recognize-test-utils --features substrait`,
`cargo test -p datafusion-match-recognize --all-features --lib substrait::`, and
`cargo sqltest --substrait execution/synthetic` for the optional Substrait
engine, and use the owning end-to-end or tooling check when behavior crosses a
crate boundary.
