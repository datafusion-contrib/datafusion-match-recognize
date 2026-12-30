# Trino Test-Support Reference

This private module shares Trino endpoint validation, HTTP access, TPC
test-data setup, and ephemeral local-JVM configuration between compatibility
tests and `matchtool`.

| Module | Responsibility |
| --- | --- |
| [`mod.rs`](mod.rs) | Repository `TrinoConfig` (`memory`, `tpch`, `tpcds`), `TRINO_INSTALL_DIR` / `TRINO_URI` resolution, and public re-exports |
| [`setup.rs`](setup.rs) | Memory schemas and the repository's TPC-H or TPC-DS table set |
| [`client.rs`](../../../sql-testing/src/engines/trino/client.rs) | HTTP construction, paginated statement execution, response errors, and comparison rendering |
| [`trino/mod.rs`](../../../sql-testing/src/engines/trino/mod.rs) | Validated `TrinoEndpoint`, `TrinoConfig`, and `ManagedTrino` ephemeral/external lifecycle |
| [`ephemeral.rs`](../../../sql-testing/src/engines/trino/ephemeral.rs) | Direct-JVM launch, `TRINO_JAVA_HOME`/`JAVA_HOME`/`PATH` Java 25+ check, and `/v1/info` readiness polling |

[`mod.rs`](mod.rs) defines the public re-exports. Rustdoc on each reusable item
describes its exact HTTP, rendering, dataset, and API behavior.

## Endpoint ownership

Callers pass a validated `TrinoEndpoint`. There is no global endpoint.
`ManagedTrino::start` either connects to an externally managed server via
`TRINO_URI` or launches an isolated ephemeral JVM from the unpacked local
installation. External endpoints never carry process ownership
(`started_process() == false`) and are never stopped on drop, shutdown, or
timeout. Ephemeral instances own their child `std::process::Child` directly
(`started_process() == true`), terminating and reaping it on `Drop`,
`shutdown`, or `retire_after_timeout`.

Query-command timeouts override normal reuse within a command. Trino can report
a query as FAILED while its matcher workers keep running, so cancellation alone
does not establish cleanup. `retire_after_timeout` terminates and reaps the
owned ephemeral JVM directly. Explicit external `TRINO_URI` endpoints remain
unowned: callers stop further use and fail closed so their operator restarts
them before reuse.

The Trino SQL logic runner shares this retirement decision across file
connections. A timeout during setup, execution, or schema cleanup blocks further
SQL, retires the owned ephemeral JVM before returning, and fails the suite even
if a test file expected an SQL error. Queued files and schema cleanup do not
issue new SQL on the retired endpoint. Each test file suite owns a memory
schema for each TPC dataset it imports, and drops its schemas before releasing
the endpoint after success or an ordinary failure.

## Local lifecycle

Prepare the unpacked Trino installation once with:

```bash
./ci/scripts/download_trino.sh
```

The script reads the pinned release from [`trino-version`](../../trino-version),
downloads or reuses verified archives (checking `TRINO_ARTIFACT_DIR`, default
`match-recognize-testing-e2e/test_files/shared/trino-artifacts/`, and `/opt/trino`),
verifies every SHA-256 against `ci/trino-artifacts-<version>.sha256`, and
unpacks Trino plus the `memory`, `tpch`, and `tpcds` connectors into
`target/trino/install` (override with `TRINO_INSTALL_DIR`).

Launching a local ephemeral JVM requires Java 25+ (resolved from
`TRINO_JAVA_HOME`, `JAVA_HOME`, or `PATH`). Each command creates a fresh
temporary runtime directory with `config.properties` and `memory`/`tpch`/`tpcds`
catalogs on an available localhost port, spawns `io.trino.server.TrinoServer`
directly, waits for `/v1/info` (`starting: false`) and `SELECT 1`, and cleans
up the child process and temp directory on exit.

## Bounded compatibility smoke

The ignored CLI integration tests include exact DataFusion/Trino comparisons
for static DEFINE navigation and stateful running aggregates.
They also analyze the canonical import projections for all 24 TPC-DS tables
against the real connector with `LIMIT 0`. This checks column names and casts,
including upstream spelling differences, without generating or importing the
full dataset. The larger SQL compatibility suites remain separate.

## Repository commands

`cargo mt` query commands (`bench`, `explain`, `fuzz`, `run`) and
`cargo sqltest --trino` start an ephemeral local Trino JVM from
`TRINO_INSTALL_DIR` (default `target/trino/install`) or target an existing
server when `TRINO_URI` is set (for example `TRINO_URI=http://127.0.0.1:8080`).
