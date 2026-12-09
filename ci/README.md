# Continuous Integration Assets

This directory contains data, templates, and executable support used by the
GitHub Actions workflows in [`.github/workflows/`](../.github/workflows/). The
workflow files define triggers, permissions, jobs, and ordering. Files here
implement the checks those workflows run.

## Asset map

| Path | Contract |
| --- | --- |
| [`scripts/`](scripts/README.md) | CI entry points, focused checks, and release verification |
| [`external-adopter-smoke/`](external-adopter-smoke/) | Standalone Cargo consumer that tests the programmatic, SQL and Substrait adapters and runs the `quickstart` and `running_count` examples |
| [`duckdb-requirements.txt`](duckdb-requirements.txt) | Pinned DuckDB preview and PyArrow versions installed by `scripts/setup_duckdb.sh` |
| [`license/header.txt`](license/header.txt) | Apache source-header template consumed by `scripts/hawkeye_fmt.sh` |
| [`tool-versions.env`](tool-versions.env) | CI tool versions shared by scripts and workflows (the optional local Trino Java version lives in [`trino.rs`](../match-recognize-test-utils/src/trino_support/trino.rs); see [Trino test-support](../match-recognize-test-utils/src/trino_support/README.md#local-lifecycle)) |
| `trino-artifacts-<version>.sha256` | Checksums for the Trino release named by `match-recognize-test-utils/trino-version` |

Trino checksum manifests are version-named. Changing the pinned Trino release
requires both a matching manifest and an update to the runtime pin. The
download script rejects missing or mismatched files.

## Workflow ownership

[`ci.yml`](../.github/workflows/ci.yml) validates pull requests, pushes to `main`
and `release/**` on the upstream repository, branch pushes on forks, and manual
dispatches. Its branch/PR concurrency key cancels superseded runs, and the root
`Code Quality` job gate skips non-`main`/non-`release/**` branch pushes on the
upstream repository so contributors can run CI on their own forks before opening
or updating a pull request without adding upstream push runs.

The fast `Code Quality` job checks workflow security (`zizmor`), documentation
links (`lychee`), Python tooling, source headers, and formatting, and selects
per-worker scope via `changed_scope.py`.
Markdown files anywhere in the repository, legal and lint-config files, and
non-CI Python/release tooling skip Rust build jobs.
`.slt`/`.slt.part`/`.srt`-only edits run only Rust and SQL tests; standalone
adopter-harness edits run only the adopter workers; non-publishable workspace
crate edits skip adopters and MSRV; remaining paths (publishable crates,
shared Rust build actions, and unrecognized paths) conservatively select all
`Build and Test` workers, while `Public API MSRV` runs only on
`.rs`/`.toml`/`.lock`/`.proto` files, `rust-toolchain*`, `.github/actions/**`,
and MSRV infra paths (`ci.yml`, `changed_scope.py`, `rust_msrv.sh`,
`tool-versions.env`)—so unrecognized paths without those extensions skip MSRV.
Manual dispatch, force-pushes, and unavailable or empty diffs select every
ordinary check including `Public API MSRV`.

When build/test checks are in scope, up to seven parallel worker jobs run split
Rust test suites (`Rust Tests (Core)` for `datafusion-hash-grouped-order` and
`datafusion-match-recognize` unit, crate integration, and example tests via
`cargo-nextest` plus doctests, `Rust Tests (Tools)` for
`match-recognize-test-utils` and `match-recognize-devtools` unit, binary,
integration, and example tests via `cargo-nextest` plus doctests, and
`Rust Tests (E2E)` for consolidated E2E integration tests via `cargo-nextest`),
SQL logic and source snapshot tests (`sqltests`), Clippy/Rustdoc/docs.rs builds
(sharing unified `RUSTDOCFLAGS`), and split standalone adopter smoke checks
(`Standalone Adopters (Core)` for `programmatic` + `sql` + examples, and
`Standalone Adopters (Substrait)` for `substrait` + `sql-substrait`). A fan-in
`Build and Test` aggregator job verifies every worker against its requested
scope so branch protection stays unchanged. Shared Rust setup lives in
[`.github/actions/rust-build-env/action.yml`](../.github/actions/rust-build-env/action.yml),
which uses `sccache` (GitHub Actions Cache v2, read-only on `pull_request`
runs), `mold`, prebuilt `protoc`, and a lean Cargo registry archive cache.

[`extended.yml`](../.github/workflows/extended.yml) runs weekly on Monday at
03:17 UTC and on manual dispatch. It selects synthetic Substrait round trips,
TPC-DS DataFusion/EXPLAIN test files, bounded DataFusion/Substrait differential
fuzz campaigns, MSRV builds, and coverage. Seeds and query/campaign
limits appear in its summaries. Coverage measures publishable-package Rust
tests; E2E and developer-tool tests are excluded from that instrumented run.
Fuzzing covers the fetched-merge ordering regression, corrected in DataFusion
`56` by [#27331](https://github.com/apache/datafusion/pull/27331).
Generated SQL is retained for failed cases.

Ordinary jobs publish concise summaries of scope, phase outcomes and reported
test totals. Failed test jobs retain logs and SQL reproductions for seven days.
`sccache` caches per-crate compilation outputs across jobs and workflows, while
`free_disk_space.sh` exits immediately when the runner already meets its free-space
threshold; it is still destructive when invoked below threshold and is not a
local cleanup command.
Prebuilt quality tools (`zizmor`, `taplo`, `lychee`) install directly in seconds;
`hawkeye` uses a small versioned binary cache independent of the workspace dependency graph.

[`release.yml`](../.github/workflows/release.yml) defines two parallel
release-candidate gates (`Release Package Gate` and `Release SemVer Gate`) and
the crates.io publication job. The package gate uses `cargo-deny`
([`deny.toml`](../deny.toml)) for advisories and licenses, `zizmor`, `lychee`,
package-contents checks, Cargo publication dry run, and packaged examples, while
the SemVer gate runs `cargo-semver-checks` in parallel. The package gate first
requires successful `Code Quality`, `Build and Test`, `Public API MSRV`, and
every ordinary build/test worker job (including `docs.rs` builds) on the exact
release commit. If a documentation-only or partial-scope change skipped any
required job, manually dispatch ordinary CI on the release commit. External
comparison engines (Trino and DuckDB) are run locally by contributors and
maintainers rather than in hosted CI. Maintainers follow the
[release publication guide](../docs/workflows/publication_checklist.md).

[`match-recognize-devtools/src/cli/README.md`](../match-recognize-devtools/src/cli/README.md)
and [CONTRIBUTING.md](../CONTRIBUTING.md) summarize the usual local build and
test commands. The [script reference](scripts/README.md) lists focused checks
and CI support commands, including their effects and requirements.

## Toolchain authority

[`rust-toolchain.toml`](../rust-toolchain.toml) selects the Rust toolchain used
by rustup and CI, aligned with the DataFusion `56` development toolchain. The workspace
`rust-version` in [`Cargo.toml`](../Cargo.toml) declares the minimum compiler
supported by downstream crates. These are separate compatibility contracts:
the ordinary build follows the upstream development toolchain, while the
MSRV check reads the minimum directly from the workspace `Cargo.toml`.

`scripts/modules/export_tool_versions.sh` reads the Rust channel from
`rust-toolchain.toml` and exports the remaining pins from `tool-versions.env` to
GitHub Actions. Workflow files must not carry separate copies of those version
numbers.
