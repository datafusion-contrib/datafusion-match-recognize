# Trino Test-Support Reference

This private module shares Trino endpoint validation, HTTP access, test-data
setup, and local-process management between compatibility tests and
`matchtool`.

| Module | Responsibility |
| --- | --- |
| [`client.rs`](client.rs) | HTTP construction, paginated statement execution, response errors, and comparison rendering |
| [`setup.rs`](setup.rs) | Memory schemas and the repository's TPC-H or TPC-DS table set |
| [`trino.rs`](trino.rs) | Validated endpoints plus local artifacts, installation, startup, reuse, and shutdown |
| [`cli.rs`](cli.rs) | Shared `--keep-trino` and `--kill-trino` cleanup policy |

[`mod.rs`](mod.rs) defines the public re-exports. Rustdoc on each reusable item
describes its exact HTTP, rendering, dataset, and API behavior.

## Endpoint ownership

Callers pass a validated `TrinoEndpoint`. There is no global endpoint.
`ManagedTrino::acquire` either checks an externally managed endpoint or starts
or reuses the repository installation. External and reused local servers are
non-owning. Only an acquisition that launched a process reports
`started_process() == true`.

Dropping `ManagedTrino` does not stop a server. Consume it with `shutdown` to
stop only its owned process, or with `keep_running` to leave that process for a
later command. `TrinoArgs` applies command policy: `--kill-trino` takes
priority and reconciles persisted process state, while `--keep-trino`
relinquishes a local owner.

Query-command timeouts override this normal keep/shutdown policy. Trino can
report a query as FAILED while its matcher workers keep running, so cancellation
alone does not establish cleanup. `retire_after_timeout` stops a locally managed
JVM, including one reused from an earlier command, and verifies process exit
with bounded SIGTERM/SIGKILL escalation. Explicit external endpoints remain
unowned: callers stop further use and require their operator to restart them.

The Trino SQL logic runner shares this retirement decision across file
connections. A timeout during setup, execution, or schema cleanup blocks further
SQL, retires the managed JVM before returning, and fails the suite even if a
test file expected an SQL error.
Queued files and schema cleanup do not issue new SQL on the retired endpoint.
Each test file suite owns a memory schema for each TPC dataset it imports. Files
within a suite share that import. The suite drops its schemas before releasing
the endpoint after success or an ordinary failure, including partial setup.
Schemas can remain on an external or reused endpoint after a timeout or abrupt
exit, so an operator may need to remove them.

## Local lifecycle

The manager reads the pinned release from
[`trino-version`](../../trino-version) and requires Java 25. It reuses a
running local endpoint when `/v1/info` matches that release and the recorded
process identity still matches the live JVM. Otherwise it picks an available
port in `49152..=65535`, prepares the installation beneath
`target/trino-helper/trino/` under a workspace lock, starts Trino, and waits
for `/v1/info` to report `starting: false`.

Normal cleanup stops the JVM only when the current acquisition launched it;
explicit `--kill-trino` can also stop a verified reused installation. Internal
launcher selection (Linux/macOS `bin/launcher` vs. direct `TrinoServer` on
Android/Termux) and PID/start-time identity tracking are documented in
[`trino.rs`](trino.rs).

## Failure and shutdown safety

Archive unpacking and filesystem errors are returned from setup before a
launcher is started.

Failures after launch, including PID or port publication and readiness errors,
attempt process cleanup before returning. When cleanup also fails, the error
retains both causes. Directly launched child processes are reaped after graceful
or forced termination.

`force_stop_trino` can stop a process left by `--keep-trino`, including one
started by an earlier command. It removes stale PID and port files only after
process cleanup succeeds. A running JVM without an identity record requires
its operator to stop it before managed reuse.

## Bounded compatibility smoke

The ignored CLI integration tests include exact DataFusion/Trino comparisons
for static DEFINE navigation and stateful running aggregates.
They also analyze the canonical import projections for all 24 TPC-DS tables
against the real connector with `LIMIT 0`. This checks column names and casts,
including upstream spelling differences, without generating or importing the
full dataset. The larger SQL compatibility suites remain separate.

## Verified and offline artifacts

The ignored workspace cache is:

```text
match-recognize-testing-e2e/test_files/shared/trino-artifacts/
```

The cache can hold the pinned server-core archive and the `memory`, `tpch`, and
`tpcds` connector ZIPs. Every cached, pre-seeded, or downloaded artifact is
checked against the versioned checksum manifest under `ci/` before use. An
invalid workspace-cache entry is rejected and stays in place until a verified
replacement is atomically renamed over it (or remains unused if a valid
pre-seeded connector satisfies lookup or fetching fails).

`TRINO_ARTIFACT_DIR` selects a pre-seeded source. Otherwise, `/opt/trino` is
used when present before a download from the pinned GitHub release. The
installer copies the pre-seeded server-core archive into the workspace cache
and stores all downloads there. It reads pre-seeded connector ZIPs in place.
For offline reinstalls, keep the seed location available for any connector ZIP
that is missing from the workspace cache.

The extracted installation is under `target/trino-helper/trino/`, where
`.trino-version` controls reuse. A current installation with its launcher
can restart without the server-core archive.
Each connector is extracted beside its destination and published as a directory
once extraction succeeds. To recover from a partial connector left by an older
run, stop the managed server and remove that connector's directory under
`target/trino-helper/trino/plugin/`. The next managed start installs it again.

An offline image must be seeded while networking is available:

```bash
ci/scripts/download_trino.sh
```

The downloader output still requires checksum verification at runtime. Merely
placing files in either artifact directory does not make them trusted.

## Repository commands

`cargo mt` query commands (`bench`, `explain`, `fuzz`, `run`) and
`cargo sqltest --trino` automatically acquire and clean up the managed local
Trino installation (or target an existing server via `TRINO_URI`). On
`cargo mt`, `-k` / `--keep-trino` keeps a locally started server running for a
later command, and `-K` / `--kill-trino` stops it even when the command reused
it.
